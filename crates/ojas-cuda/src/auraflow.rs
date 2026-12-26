//! AuraFlow on CUDA: joint blocks (a text and a picture stream with products of their own, one
//! attention over both) and single blocks (one stream), a SwiGLU feed-forward in each, queries and
//! keys normed per head. The blocks reuse the products, norms and gated sums of the Qwen-Image
//! and SD3 paths; the released heads are 256 wide (`attention_m_mma_bidir_256`).
//! `ojas_diffusion::auraflow` holds the host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use anyhow::{ensure, Result};
use ojas_diffusion::auraflow::{self as host, Config, Step, EPS, HEADS, PATCH, REGISTERS, TIME};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image_v1::{patches, Named};
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::{bidir_entry, mma_bidir_launch};
use crate::ltx::{Dense, LtxGpu};
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

/// A feed-forward of two products read side by side and a third.
struct Mlp {
    fc1: Lin,
    fc2: Lin,
    proj: Lin,
}

/// One stream's products of a joint block.
struct Stream {
    /// The six modulations from the noise level.
    modulation: Lin,
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    mlp: Mlp,
}

enum Block {
    Joint { text: Stream, image: Stream },
    Single(Stream),
}

pub struct AuraFlow {
    config: Config,
    time: [HostLin; 2],
    x_embedder: Dense,
    cond: Lin,
    registers: Vec<f32>,
    positions: Vec<f32>,
    blocks: Vec<Block>,
    final_mod: Lin,
    final_linear: Lin,
}

fn streams(b: &mut Block) -> Vec<(String, &mut Stream)> {
    match b {
        Block::Joint { text, image } => vec![("1".into(), text), ("2".into(), image)],
        Block::Single(s) => vec![("1".into(), s)],
    }
}

impl AuraFlow {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        vec![("t_embedder.mlp.0", a), ("t_embedder.mlp.2", b)].into_iter().map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("init_x_linear", &mut self.x_embedder), adapt::Part::new("cond_seq_linear", &mut self.cond)];
        let double = self.config.double;
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let (layer, joint) = if i < double { (format!("double_layers.{i}"), true) } else { (format!("single_layers.{}", i - double), false) };
            for (who, s) in streams(b) {
                let mlp = if !joint { "mlp" } else if who == "1" { "mlpC" } else { "mlpX" };
                let modulation = if !joint { "modCX" } else if who == "1" { "modC" } else { "modX" };
                let Stream { modulation: md, q, k, v, out: o, mlp: m } = s;
                for (name, l) in [(format!("{modulation}.1"), md), (format!("attn.w{who}q"), q), (format!("attn.w{who}k"), k), (format!("attn.w{who}v"), v), (format!("attn.w{who}o"), o), (format!("{mlp}.c_fc1"), &mut m.fc1), (format!("{mlp}.c_fc2"), &mut m.fc2), (format!("{mlp}.c_proj"), &mut m.proj)] {
                    out.push(adapt::Part::new(format!("{layer}.{name}"), l));
                }
            }
        }
        out.push(adapt::Part::new("modF.1", &mut self.final_mod));
        out.push(adapt::Part::new("final_linear", &mut self.final_linear));
        out
    }
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
}

impl LtxGpu<'_> {
    /// A transformer from its safetensors file, whole or as a checkpoint's `model.diffusion_model.`.
    pub fn load_auraflow(&self, path: &str) -> Result<AuraFlow> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let config = Config::read(&f)?;
        let head = config.head();
        ensure!([64, 72, 96, 128, 256].contains(&head), "heads of {head}: the attention takes 64, 72, 96, 128 or 256");
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let lin = |name: &str| self.qi_lin(&f, name, false);
        let stream = |p: &str, who: &str, modulation: &str, mlp: &str| -> Result<Stream> {
            Ok(Stream {
                modulation: lin(&format!("{p}.{modulation}.1"))?,
                q: lin(&format!("{p}.attn.w{who}q"))?,
                k: lin(&format!("{p}.attn.w{who}k"))?,
                v: lin(&format!("{p}.attn.w{who}v"))?,
                out: lin(&format!("{p}.attn.w{who}o"))?,
                mlp: Mlp { fc1: lin(&format!("{p}.{mlp}.c_fc1"))?, fc2: lin(&format!("{p}.{mlp}.c_fc2"))?, proj: lin(&format!("{p}.{mlp}.c_proj"))? },
            })
        };
        let mut blocks = Vec::new();
        for i in 0..config.double {
            let p = format!("double_layers.{i}");
            blocks.push(Block::Joint { text: stream(&p, "1", "modC", "mlpC")?, image: stream(&p, "2", "modX", "mlpX")? });
        }
        for i in 0..config.single {
            blocks.push(Block::Single(stream(&format!("single_layers.{i}"), "1", "modCX", "mlp")?));
        }
        let shape = f.shape("init_x_linear.weight")?;
        let x_embedder = Dense { w: self.f32(&f.f32("init_x_linear.weight")?)?, bias: self.f32(&f.f32("init_x_linear.bias")?)?, n: shape[0], k: shape[1], lora: vec![] };
        let model = AuraFlow {
            config,
            time: [host_lin("t_embedder.mlp.0")?, host_lin("t_embedder.mlp.2")?],
            x_embedder,
            cond: lin("cond_seq_linear")?,
            registers: f.f32("register_tokens")?,
            positions: f.f32("positional_encoding")?,
            blocks,
            final_mod: lin("modF.1")?,
            final_linear: self.qi_lin(&f, "final_linear", true)?,
        };
        self.sync()?;
        Ok(model)
    }

    /// `n` values of `src` (from element `from`) into `dst` at element `at`.
    fn aura_copy(&self, src: &CuBuf, from: usize, dst: &CuBuf, at: usize, n: usize) -> Result<()> {
        self.k("dit_columns", &[(src, (from * 4) as u64), (dst, (at * 4) as u64)], &[n as u32, 0, n as u32, n as u32], [blocks(n, 256) as u32, 1, 1], [256, 1, 1])
    }

    /// The six modulations of a stream's block as `[6][dim]` f32.
    fn aura_mod(&self, s: &CuBuf, l: &Lin) -> Result<CuBuf> {
        self.wan_mm(s, 1, l)
    }

    /// A LayerNorm without weights on every head of `x` (`rows` of `d`).
    fn aura_head_norm(&self, x: &CuBuf, rows: usize, d: usize, head: usize) -> Result<CuBuf> {
        let zero = self.f32(&vec![0.0; head])?;
        let out = self.alloc(rows * d)?;
        let count = rows * (d / head);
        self.k("dit_norm_adaln", &[(x, 0), (&zero, 0), (&zero, 0), (&out, 0)], &[head as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// Attention over `rows` of queries, keys and values (f32, `d` wide, all the same rows): one group of everything.
    fn aura_attend(&self, q: &CuBuf, k: &CuBuf, v: &CuBuf, rows: usize, d: usize, head: usize) -> Result<CuBuf> {
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let t = rows * d;
            let dst = self.gpu.alloc_bytes((rows + 64) * d * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[t as u32], [blocks(t, 256) as u32, 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let (kh, vh) = (half(k)?, half(v)?);
        let attended = self.alloc(rows * d)?;
        let (grid, block) = mma_bidir_launch(HEADS as u32, rows as u32);
        let scale = (1.0 / (head as f32).sqrt()).to_bits();
        self.k(&bidir_entry(head), &[(q, 0), (&kh, 0), (&vh, 0), (&attended, 0)], &[head as u32, d as u32, rows as u32, 1, scale, HEADS as u32, rows as u32], grid, block)?;
        Ok(attended)
    }

    /// `res += gate_mlp * mlp(modulate(norm(res + gate_msa * a)))`: the attention's result reaches the stream through the feed-forward only.
    fn aura_tail(&self, res: &CuBuf, a: &CuBuf, rows: usize, d: usize, s: &Stream, m: &CuBuf) -> Result<()> {
        let runs = [(0, rows, 0)];
        let mid = self.alloc(rows * d)?;
        self.aura_copy(res, 0, &mid, 0, rows * d)?;
        self.qi_gate(&mid, a, d, &runs, m, 2)?;
        let normed = self.qi_norm_h(&mid, d, &runs, m, 3)?;
        drop(mid);
        let (up, gate) = (self.wan_mm(&normed, rows, &s.mlp.fc1)?, self.wan_mm(&normed, rows, &s.mlp.fc2)?);
        drop(normed);
        let t = rows * s.mlp.fc1.n;
        self.k("dit_silu_mul", &[(&up, 0), (&gate, 0), (&up, 0)], &[t as u32], [blocks(t, 256) as u32, 1, 1], [256, 1, 1])?;
        drop(gate);
        let y = self.qi_mm(&up, rows, &s.mlp.proj)?;
        drop(up);
        self.k("dit_addcmul", &[(res, 0), (&y, 0), (m, (5 * d * 4) as u64)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])
    }

    /// The velocity for the latent at a noise level, `[channels][height][width]`.
    pub fn auraflow_step(&self, m: &AuraFlow, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let (d, head) = (c.dim, c.head());
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        ensure!(!x.context.is_empty() && x.context.len() % c.context == 0, "context rows of {}", c.context);
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let (ni, nt) = (gh * gw, REGISTERS + x.context.len() / c.context);

        // the picture's tokens and their learned positions
        let img = self.dense(&self.f32(&patches(x.latent, c.channels, x.height, x.width))?, &m.x_embedder, ni)?;
        let (table, ones) = (self.f32(&host::positions(&m.positions, c.grid(), d, gh, gw))?, self.f32(&vec![1.0; d])?);
        self.k("dit_addcmul", &[(&img, 0), (&table, 0), (&ones, 0)], &[d as u32, ni as u32, (ni * d) as u32], [blocks(ni * d, 256) as u32, 1, 1], [256, 1, 1])?;

        // the text: the learned rows, then the caption through its product
        let txt = self.alloc(nt * d)?;
        self.aura_copy(&self.f32(&m.registers)?, 0, &txt, 0, REGISTERS * d)?;
        let words = self.qi_mm(&self.f32(x.context)?, nt - REGISTERS, &m.cond)?;
        self.aura_copy(&words, 0, &txt, REGISTERS * d, (nt - REGISTERS) * d)?;
        drop(words);

        // the noise level's embedding
        let mut t = m.time[0].apply(&timestep_embedding(x.sigma * 1000.0, TIME));
        silu(&mut t);
        let mut s = m.time[1].apply(&t);
        silu(&mut s);
        let s = self.wan_half(&self.f32(&s)?, 0, d)?;

        let (runs_t, runs_i) = ([(0, nt, 0)], [(0, ni, 0)]);
        let mut joint: Option<CuBuf> = None;
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            match b {
                Block::Joint { text, image } => {
                    let (mc, mx) = (self.aura_mod(&s, &text.modulation)?, self.aura_mod(&s, &image.modulation)?);
                    let (cn, xn) = (self.qi_norm_h(&txt, d, &runs_t, &mc, 0)?, self.qi_norm_h(&img, d, &runs_i, &mx, 0)?);
                    let rows = nt + ni;
                    let mut parts = Vec::new();
                    for (pick, norm) in [(0, false), (1, false), (2, true)] {
                        let _ = norm;
                        let both = self.alloc(rows * d)?;
                        let (tp, ip) = match pick {
                            0 => (&text.q, &image.q),
                            1 => (&text.k, &image.k),
                            _ => (&text.v, &image.v),
                        };
                        let a = self.wan_mm(&cn, nt, tp)?;
                        self.aura_copy(&a, 0, &both, 0, nt * d)?;
                        let b = self.wan_mm(&xn, ni, ip)?;
                        self.aura_copy(&b, 0, &both, nt * d, ni * d)?;
                        parts.push(both);
                    }
                    drop((cn, xn));
                    let v = parts.pop().unwrap();
                    let k = self.aura_head_norm(&parts.pop().unwrap(), rows, d, head)?;
                    let q = self.aura_head_norm(&parts.pop().unwrap(), rows, d, head)?;
                    let attended = self.aura_attend(&q, &k, &v, rows, d, head)?;
                    drop((q, k, v));
                    let ca = self.wan_mm(&self.wan_half(&attended, 0, nt * d)?, nt, &text.out)?;
                    let xa = self.wan_mm(&self.wan_half(&attended, (nt * d * 4) as u64, ni * d)?, ni, &image.out)?;
                    drop(attended);
                    self.aura_tail(&txt, &ca, nt, d, text, &mc)?;
                    self.aura_tail(&img, &xa, ni, d, image, &mx)?;
                }
                Block::Single(st) => {
                    // the single blocks work on the text rows then the picture's
                    let rows = nt + ni;
                    let cx = match joint.take() {
                        Some(cx) => cx,
                        None => {
                            let cx = self.alloc(rows * d)?;
                            self.aura_copy(&txt, 0, &cx, 0, nt * d)?;
                            self.aura_copy(&img, 0, &cx, nt * d, ni * d)?;
                            cx
                        }
                    };
                    let runs = [(0, rows, 0)];
                    let mc = self.aura_mod(&s, &st.modulation)?;
                    let n = self.qi_norm_h(&cx, d, &runs, &mc, 0)?;
                    let (q, k, v) = (self.wan_mm(&n, rows, &st.q)?, self.wan_mm(&n, rows, &st.k)?, self.wan_mm(&n, rows, &st.v)?);
                    drop(n);
                    let (q, k) = (self.aura_head_norm(&q, rows, d, head)?, self.aura_head_norm(&k, rows, d, head)?);
                    let attended = self.aura_attend(&q, &k, &v, rows, d, head)?;
                    drop((q, k, v));
                    let a = self.qi_mm(&attended, rows, &st.out)?;
                    drop(attended);
                    self.aura_tail(&cx, &a, rows, d, st, &mc)?;
                    joint = Some(cx);
                }
            }
        }
        let img = match joint {
            Some(cx) => {
                let out = self.alloc(ni * d)?;
                self.aura_copy(&cx, nt * d, &out, 0, ni * d)?;
                out
            }
            None => img,
        };

        let last = self.download(&self.wan_mm(&s, 1, &m.final_mod)?, 2 * d)?;
        let (shift, scale) = (self.f32(&last[..d])?, self.f32(&last[d..])?);
        let normed = self.alloc(ni * d)?;
        // the last modulation has no norm before it
        self.k("dit_modulate", &[(&img, 0), (&scale, 0), (&shift, 0), (&normed, 0)], &[d as u32, ni as u32, (ni * d) as u32], [blocks(ni * d, 256) as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.qi_mm(&normed, ni, &m.final_linear)?, ni * m.final_linear.n)?;
        Ok(ojas_diffusion::pixart::unpatch(&out, c.channels, c.channels, x.height, x.width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference implementation's on the model `tools/auraflow/reference.py` writes (`OJAS_AURA_REF`):
    /// `cargo test -p ojas-cuda --release -- --ignored auraflow_step --nocapture`
    #[test]
    #[ignore]
    fn auraflow_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_AURA_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let model = ltx.load_auraflow(&format!("{dir}/aura.safetensors")).unwrap();
        let st = SafeTensors::open(&format!("{dir}/aura_io.safetensors")).unwrap();
        for case in 0..2 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context) = (get("x"), get("context"));
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0], context: &context };
            let e = ojas_diffusion::rel_l2(&ltx.auraflow_step(&model, &step).unwrap(), &get("out"));
            eprintln!("aura case {case}: rel-L2 {e:.2e} against the reference implementation");
            assert!(e < 2e-2, "{case}: {e}");
        }
    }
}
