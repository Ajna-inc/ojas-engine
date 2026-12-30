//! Cosmos-Predict2 (text to image) and Anima on CUDA: a self-attention under a 3-axis split-half turn, a
//! cross-attention over the text rows and a GELU feed-forward in every block, each modulated from the
//! noise level's embedding through the block's own low-rank network plus a vector shared by all of
//! them; queries and keys normed per head (128 wide). Anima's adapter (Qwen3 states and T5 token ids to
//! the rows the blocks read) is run on the CPU once for a prompt and its rows kept on the device.
//! `ojas_diffusion::cosmos2` holds the host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use std::cell::RefCell;
use std::rc::Rc;
use std::hash::{Hash, Hasher};

use anyhow::{ensure, Result};
use ojas_diffusion::cosmos2::{self as host, Config, Step, EPS, PATCH};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image_v1::Named;
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::{bidir_entry, mma_bidir_launch};
use crate::ltx::{Dense, LtxGpu};
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

const ACT_GELU_ERF: u32 = 3;

struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    /// The heads' norm weights less one: the kernel multiplies by one plus.
    q_norm: CuBuf,
    k_norm: CuBuf,
}

struct Block {
    sa: Attn,
    ca: Attn,
    /// The three modulations' two products each: self-attention, cross-attention, feed-forward.
    modulation: [[Lin; 2]; 3],
    up: Lin,
    down: Lin,
}

pub struct Cosmos2 {
    config: Config,
    path: String,
    time: [HostLin; 2],
    time_norm: Vec<f32>,
    x_embedder: Dense,
    blocks: Vec<Block>,
    final_mod: [Lin; 2],
    final_linear: Lin,
    /// Anima: the adapter's rows for the last prompt, by a hash of what made them.
    rows: RefCell<Option<(u64, Rc<CuBuf>)>>,
}

impl Cosmos2 {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        vec![("t_embedder.1.linear_1", a), ("t_embedder.1.linear_2", b)].into_iter().map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("x_embedder.proj.1", &mut self.x_embedder)];
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            for (which, a) in [("self_attn", &mut b.sa), ("cross_attn", &mut b.ca)] {
                let Attn { q, k, v, out: o, .. } = a;
                for (name, l) in [("q_proj", q), ("k_proj", k), ("v_proj", v), ("output_proj", o)] {
                    out.push(adapt::Part::new(format!("{p}.{which}.{name}"), l));
                }
            }
            out.push(adapt::Part::new(format!("{p}.mlp.layer1"), &mut b.up));
            out.push(adapt::Part::new(format!("{p}.mlp.layer2"), &mut b.down));
        }
        out.push(adapt::Part::new("final_layer.linear", &mut self.final_linear));
        out
    }
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
}

impl LtxGpu<'_> {
    /// A transformer from its safetensors file, whole or as a checkpoint's `model.diffusion_model.`.
    pub fn load_cosmos2(&self, path: &str) -> Result<Cosmos2> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let config = Config::read(&f)?;
        let head = config.head();
        ensure!(head == 128 || head == 64, "heads of {head}: the attention takes 64 or 128");
        let lin = |name: &str| self.qi_lin(&f, &config.at(name), false);
        let host_lin = |name: &str| -> Result<HostLin> {
            let name = config.at(name);
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let norm = |name: &str| -> Result<CuBuf> { self.f32(&f.f32(&config.at(name))?.iter().map(|w| w - 1.0).collect::<Vec<_>>()) };
        let attn = |p: &str| -> Result<Attn> {
            Ok(Attn {
                q: lin(&format!("{p}.q_proj"))?,
                k: lin(&format!("{p}.k_proj"))?,
                v: lin(&format!("{p}.v_proj"))?,
                out: lin(&format!("{p}.output_proj"))?,
                q_norm: norm(&format!("{p}.q_norm.weight"))?,
                k_norm: norm(&format!("{p}.k_norm.weight"))?,
            })
        };
        let blocks = (0..config.depth)
            .map(|i| -> Result<Block> {
                let b = format!("blocks.{i}");
                let m = |which: &str| -> Result<[Lin; 2]> { Ok([lin(&format!("{b}.adaln_modulation_{which}.1"))?, lin(&format!("{b}.adaln_modulation_{which}.2"))?]) };
                Ok(Block { sa: attn(&format!("{b}.self_attn"))?, ca: attn(&format!("{b}.cross_attn"))?, modulation: [m("self_attn")?, m("cross_attn")?, m("mlp")?], up: lin(&format!("{b}.mlp.layer1"))?, down: lin(&format!("{b}.mlp.layer2"))? })
            })
            .collect::<Result<Vec<_>>>()?;
        // the patch embedding takes (channels + 1) * 4 values, the last channel the padding mask's
        let shape = f.shape(&config.at("x_embedder.proj.1.weight"))?;
        ensure!(shape[1] % 4 == 0 && shape[0] % 4 == 0, "x_embedder.proj.1 is {shape:?}");
        let x_embedder = Dense { w: self.f32(&f.f32(&config.at("x_embedder.proj.1.weight"))?)?, bias: self.zeros(shape[0])?, n: shape[0], k: shape[1], lora: vec![] };
        let model = Cosmos2 {
            config,
            path: path.to_string(),
            time: [host_lin("t_embedder.1.linear_1")?, host_lin("t_embedder.1.linear_2")?],
            time_norm: f.f32(&config.at("t_embedding_norm.weight"))?,
            x_embedder,
            blocks,
            final_mod: [lin("final_layer.adaln_modulation.1")?, lin("final_layer.adaln_modulation.2")?],
            final_linear: self.qi_lin(&f, &config.at("final_layer.linear"), true)?,
            rows: RefCell::new(None),
        };
        self.sync()?;
        Ok(model)
    }

    /// A modulation: the two products of `s` (the silu of the noise level's embedding, f16), then the shared vector `lora` added.
    fn cs_modulation(&self, pair: &[Lin; 2], s: &CuBuf, lora: &CuBuf) -> Result<CuBuf> {
        let mid = self.wan_half(&self.wan_mm(s, 1, &pair[0])?, 0, pair[0].n)?;
        let out = self.wan_mm(&mid, 1, &pair[1])?;
        let total = pair[1].n;
        self.k("add_inplace", &[(&out, 0), (lora, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// The rows of `x` (`rows` of `heads * head`) normed per head with the weights `w` less one.
    fn cs_head_norm(&self, x: &CuBuf, w: &CuBuf, zero: &CuBuf, rows: usize, heads: usize, head: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * heads * head)?;
        let count = rows * heads;
        self.k("dit_rms_adaln", &[(x, 0), (w, 0), (zero, 0), (&out, 0)], &[head as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn cs_attend(&self, q: &CuBuf, k: &CuBuf, v: &CuBuf, rows: usize, kv_rows: usize, heads: usize, head: usize) -> Result<CuBuf> {
        let d = heads * head;
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let t = kv_rows * d;
            let dst = self.gpu.alloc_bytes((kv_rows + 64) * d * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[t as u32], [blocks(t, 256) as u32, 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let (kh, vh) = (half(k)?, half(v)?);
        let attended = self.alloc(rows * d)?;
        let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
        let scale = (1.0 / (head as f32).sqrt()).to_bits();
        self.k(&bidir_entry(head), &[(q, 0), (&kh, 0), (&vh, 0), (&attended, 0)], &[head as u32, d as u32, kv_rows as u32, 1, scale, heads as u32, rows as u32], grid, block)?;
        Ok(attended)
    }

    /// `x` (`rows` of `d`, f32) normed and modulated by parts 0 (shift) and 1 (scale) of `m`, as f16.
    fn cs_norm(&self, x: &CuBuf, d: usize, rows: usize, m: &CuBuf) -> Result<CuBuf> {
        let out = self.alloc((rows * d).div_ceil(2))?;
        self.k("dit_norm_adaln_h", &[(x, 0), (m, (d * 4) as u64), (m, 0), (&out, 0)], &[d as u32, rows as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// `x += y * gate`, the gate being part 2 of `m`.
    fn cs_gate(&self, x: &CuBuf, y: &CuBuf, d: usize, rows: usize, m: &CuBuf) -> Result<()> {
        self.k("dit_addcmul", &[(x, 0), (y, 0), (m, (2 * d * 4) as u64)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])
    }

    /// The rows the cross-attentions read (f16) and their count: the text as it is, or Anima's adapter's.
    fn cs_context(&self, m: &Cosmos2, x: &Step) -> Result<(Rc<CuBuf>, usize)> {
        let c = m.config;
        if c.adapter == 0 {
            ensure!(!x.context.is_empty() && x.context.len() % c.context == 0, "context rows of {}", c.context);
            let rows = x.context.len() / c.context;
            return Ok((Rc::new(self.wan_half(&self.f32(x.context)?, 0, rows * c.context)?), rows));
        }
        ensure!(!x.ids.is_empty() && !x.context.is_empty() && x.context.len() % c.context == 0, "an adapter needs token ids and rows of {}", c.context);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        x.context.iter().chain(x.ids).for_each(|v| v.to_bits().hash(&mut h));
        let key = h.finish();
        let mut held = m.rows.borrow_mut();
        if held.as_ref().is_none_or(|(k, _)| *k != key) {
            let ix = SafeIndex::open_file(&m.path)?;
            let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
            let rows = host::adapter(&f, &c, x.context, x.ids, &[])?;
            *held = Some((key, Rc::new(self.wan_half(&self.f32(&rows)?, 0, rows.len())?)));
        }
        Ok((held.as_ref().map(|(_, b)| b.clone()).expect("just made"), host::ADAPTER_ROWS))
    }

    /// The velocity for the latent at a noise level, `[channels][height][width]`.
    pub fn cosmos2_step(&self, m: &Cosmos2, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let (d, head, heads) = (c.dim, c.head(), c.heads);
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let n = gh * gw;
        let (context, rows) = self.cs_context(m, x)?;

        // the noise level: its embedding, normed, and the vector every modulation adds to
        let sample = timestep_embedding(x.sigma, d);
        let mut t = m.time[0].apply(&sample);
        silu(&mut t);
        let lora = self.f32(&m.time[1].apply(&t))?;
        let mut emb = sample;
        ojas_diffusion::mmdit::rms_norm(&mut emb, &m.time_norm, EPS);
        silu(&mut emb);
        let s = self.wan_half(&self.f32(&emb)?, 0, d)?;

        let img = self.dense(&self.f32(&host::tokens(x.latent, c.channels, x.height, x.width))?, &m.x_embedder, n)?;
        let (cos, sin) = host::rope(head, c.rope_ratio, gh, gw);
        let per_head = |v: &[f32]| -> Vec<f32> { v.chunks_exact(head / 2).flat_map(|r| std::iter::repeat_n(r, heads).flatten().copied()).collect() };
        let pe = (self.f32(&per_head(&cos))?, self.f32(&per_head(&sin))?);
        let zero = self.f32(&vec![0.0; head])?;
        let turn = |buf: &CuBuf| -> Result<()> {
            let total = n * heads * head / 2;
            self.k("dit_rope_split", &[(buf, 0), (&pe.0, 0), (&pe.1, 0)], &[heads as u32, head as u32, n as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
        };
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            let ms: Vec<CuBuf> = b.modulation.iter().map(|pair| self.cs_modulation(pair, &s, &lora)).collect::<Result<_>>()?;

            let xn = self.cs_norm(&img, d, n, &ms[0])?;
            let q = self.cs_head_norm(&self.wan_mm(&xn, n, &b.sa.q)?, &b.sa.q_norm, &zero, n, heads, head)?;
            let k = self.cs_head_norm(&self.wan_mm(&xn, n, &b.sa.k)?, &b.sa.k_norm, &zero, n, heads, head)?;
            let v = self.wan_mm(&xn, n, &b.sa.v)?;
            drop(xn);
            turn(&q)?;
            turn(&k)?;
            let a = self.cs_attend(&q, &k, &v, n, n, heads, head)?;
            drop((q, k, v));
            let o = self.qi_mm(&a, n, &b.sa.out)?;
            drop(a);
            self.cs_gate(&img, &o, d, n, &ms[0])?;

            let xn = self.cs_norm(&img, d, n, &ms[1])?;
            let q = self.cs_head_norm(&self.wan_mm(&xn, n, &b.ca.q)?, &b.ca.q_norm, &zero, n, heads, head)?;
            drop(xn);
            let k = self.cs_head_norm(&self.wan_mm(&context, rows, &b.ca.k)?, &b.ca.k_norm, &zero, rows, heads, head)?;
            let v = self.wan_mm(&context, rows, &b.ca.v)?;
            let a = self.cs_attend(&q, &k, &v, n, rows, heads, head)?;
            drop((q, k, v));
            let o = self.qi_mm(&a, n, &b.ca.out)?;
            drop(a);
            self.cs_gate(&img, &o, d, n, &ms[1])?;

            let xn = self.cs_norm(&img, d, n, &ms[2])?;
            let h = self.wan_mm(&xn, n, &b.up)?;
            drop(xn);
            let total = n * b.up.n;
            self.k("act_m", &[(&h, 0), (&h, 0)], &[total as u32, ACT_GELU_ERF], [blocks(total, 256) as u32, 1, 1], [256, 1, 1])?;
            let y = self.qi_mm(&h, n, &b.down)?;
            drop(h);
            self.cs_gate(&img, &y, d, n, &ms[2])?;
        }

        // the last layer: shift and scale from the same kind of network, the shared vector's first two parts added
        let mid = self.wan_half(&self.wan_mm(&s, 1, &m.final_mod[0])?, 0, m.final_mod[0].n)?;
        let fm = self.wan_mm(&mid, 1, &m.final_mod[1])?;
        self.k("add_inplace", &[(&fm, 0), (&lora, 0)], &[(2 * d) as u32], [blocks(2 * d, 256), 1, 1], [256, 1, 1])?;
        let normed = self.alloc(n * d)?;
        self.k("dit_norm_adaln", &[(&img, 0), (&fm, (d * 4) as u64), (&fm, 0), (&normed, 0)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.qi_mm(&normed, n, &m.final_linear)?, n * m.final_linear.n)?;
        Ok(host::unpatch(&out, c.channels, x.height, x.width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference pipeline's on the models `tools/cosmos2/reference.py` writes (`OJAS_COSMOS2_REF`):
    /// `cargo test -p ojas-cuda --release -- --ignored cosmos2_step --nocapture`
    #[test]
    #[ignore]
    fn cosmos2_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_COSMOS2_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        for name in ["cosmos2", "anima"] {
            let model = ltx.load_cosmos2(&format!("{dir}/{name}.safetensors")).unwrap();
            let st = SafeTensors::open(&format!("{dir}/{name}_io.safetensors")).unwrap();
            for case in 0..2 {
                let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
                let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
                let (x, context) = (get("x"), get("context"));
                let ids = if name == "anima" { get("ids") } else { vec![] };
                let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0], context: &context, ids: &ids };
                let e = ojas_diffusion::rel_l2(&ltx.cosmos2_step(&model, &step).unwrap(), &get("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e} against the reference pipeline");
                assert!(e < 2e-2, "{name} {case}: {e}");
            }
        }
    }
}
