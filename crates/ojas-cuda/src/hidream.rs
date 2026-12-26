//! HiDream-I1 on CUDA: joint blocks (a picture and a text stream, one attention over both) and single
//! blocks (one stream of the picture's rows, the text's, and the Llama layer the block reads), a
//! mixture of experts as the picture's feed-forward. The blocks reuse the products, norms and gated sums
//! of the Qwen-Image and SD3 paths and FLUX.1's rotation of pairs; a row goes through its two chosen
//! experts only (the gate's choice comes back to the host once a block, a few kilobytes, to list the
//! rows each expert takes). `ojas_diffusion::hidream` holds the host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use anyhow::{ensure, Result};
use ojas_diffusion::hidream::{self as host, Config, Step, EPS, HEAD, PATCH, POOLED, TIME};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image_v1::Named;
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::ltx::{Dense, LtxGpu};
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

/// A feed-forward of two products read side by side and a third.
struct Swiglu {
    w1: Lin,
    w3: Lin,
    w2: Lin,
}

struct Moe {
    /// `[experts][dim]`.
    gate: CuBuf,
    shared: Swiglu,
    experts: Vec<Swiglu>,
}

/// An attention's products and norms of one stream; the norms are the files' weights less one (the kernel multiplies by one plus).
struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
}

struct Joint {
    modulation: Lin,
    image: Attn,
    text: Attn,
    ff_i: Moe,
    ff_t: Swiglu,
}

struct Single {
    modulation: Lin,
    attn: Attn,
    ff: Moe,
}

pub struct HiDream {
    config: Config,
    time: [HostLin; 2],
    pooled: [HostLin; 2],
    x_embedder: Dense,
    /// One per block, then the T5 states'.
    caption: Vec<Lin>,
    double: Vec<Joint>,
    single: Vec<Single>,
    final_mod: HostLin,
    final_linear: Lin,
}

impl HiDream {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        let [c, d] = &mut self.pooled;
        let list = vec![("t_embedder.timestep_embedder.linear_1", a), ("t_embedder.timestep_embedder.linear_2", b), ("p_embedder.pooled_embedder.linear_1", c), ("p_embedder.pooled_embedder.linear_2", d), ("final_layer.adaLN_modulation.1", &mut self.final_mod)];
        list.into_iter().map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("x_embedder.proj", &mut self.x_embedder)];
        for (i, l) in self.caption.iter_mut().enumerate() {
            out.push(adapt::Part::new(format!("caption_projection.{i}.linear"), l));
        }
        fn attn<'a>(out: &mut Vec<adapt::Part<'a>>, p: &str, suffix: &str, a: &'a mut Attn) {
            let Attn { q, k, v, out: o, .. } = a;
            for (name, l) in [("to_q", q), ("to_k", k), ("to_v", v), ("to_out", o)] {
                let name = if name == "to_out" { format!("{p}.attn1.to_out{suffix}") } else { format!("{p}.attn1.{name}{suffix}") };
                out.push(adapt::Part::new(name, l));
            }
        }
        fn swiglu<'a>(out: &mut Vec<adapt::Part<'a>>, p: &str, s: &'a mut Swiglu) {
            let Swiglu { w1, w3, w2 } = s;
            for (name, l) in [("w1", w1), ("w2", w2), ("w3", w3)] {
                out.push(adapt::Part::new(format!("{p}.{name}"), l));
            }
        }
        fn moe<'a>(out: &mut Vec<adapt::Part<'a>>, p: &str, m: &'a mut Moe) {
            swiglu(out, &format!("{p}.shared_experts"), &mut m.shared);
            for (e, x) in m.experts.iter_mut().enumerate() {
                swiglu(out, &format!("{p}.experts.{e}"), x);
            }
        }
        for (i, b) in self.double.iter_mut().enumerate() {
            let p = format!("double_stream_blocks.{i}.block");
            out.push(adapt::Part::new(format!("{p}.adaLN_modulation.1"), &mut b.modulation));
            attn(&mut out, &p, "", &mut b.image);
            attn(&mut out, &p, "_t", &mut b.text);
            moe(&mut out, &format!("{p}.ff_i"), &mut b.ff_i);
            swiglu(&mut out, &format!("{p}.ff_t"), &mut b.ff_t);
        }
        for (i, b) in self.single.iter_mut().enumerate() {
            let p = format!("single_stream_blocks.{i}.block");
            out.push(adapt::Part::new(format!("{p}.adaLN_modulation.1"), &mut b.modulation));
            attn(&mut out, &p, "", &mut b.attn);
            moe(&mut out, &format!("{p}.ff_i"), &mut b.ff);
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
    pub fn load_hidream(&self, path: &str) -> Result<HiDream> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let config = Config::read(&f)?;
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let lin = |name: &str| self.qi_lin(&f, name, false);
        let swiglu = |p: &str| -> Result<Swiglu> { Ok(Swiglu { w1: lin(&format!("{p}.w1"))?, w3: lin(&format!("{p}.w3"))?, w2: lin(&format!("{p}.w2"))? }) };
        let moe = |p: &str| -> Result<Moe> {
            ensure!(config.experts <= 8, "{} experts: the gate takes up to 8", config.experts);
            Ok(Moe {
                gate: self.f32(&f.f32(&format!("{p}.gate.weight"))?)?,
                shared: swiglu(&format!("{p}.shared_experts"))?,
                experts: (0..config.experts).map(|e| swiglu(&format!("{p}.experts.{e}"))).collect::<Result<_>>()?,
            })
        };
        // the norms' weights as the kernel wants them: it multiplies by one plus the table
        let norm = |name: &str| -> Result<CuBuf> { self.f32(&f.f32(name)?.iter().map(|w| w - 1.0).collect::<Vec<_>>()) };
        let attn = |p: &str, suffix: &str| -> Result<Attn> {
            Ok(Attn {
                q: lin(&format!("{p}.to_q{suffix}"))?,
                k: lin(&format!("{p}.to_k{suffix}"))?,
                v: lin(&format!("{p}.to_v{suffix}"))?,
                out: lin(&format!("{p}.to_out{suffix}"))?,
                q_norm: norm(&format!("{p}.q_rms_norm{suffix}.weight"))?,
                k_norm: norm(&format!("{p}.k_rms_norm{suffix}.weight"))?,
            })
        };
        let double = (0..config.double)
            .map(|i| {
                let p = format!("double_stream_blocks.{i}.block");
                Ok(Joint { modulation: lin(&format!("{p}.adaLN_modulation.1"))?, image: attn(&format!("{p}.attn1"), "")?, text: attn(&format!("{p}.attn1"), "_t")?, ff_i: moe(&format!("{p}.ff_i"))?, ff_t: swiglu(&format!("{p}.ff_t"))? })
            })
            .collect::<Result<Vec<_>>>()?;
        let single = (0..config.single)
            .map(|i| {
                let p = format!("single_stream_blocks.{i}.block");
                Ok(Single { modulation: lin(&format!("{p}.adaLN_modulation.1"))?, attn: attn(&format!("{p}.attn1"), "")?, ff: moe(&format!("{p}.ff_i"))? })
            })
            .collect::<Result<Vec<_>>>()?;
        let shape = f.shape("x_embedder.proj.weight")?;
        let x_embedder = Dense { w: self.f32(&f.f32("x_embedder.proj.weight")?)?, bias: self.f32(&f.f32("x_embedder.proj.bias")?)?, n: shape[0], k: shape[1], lora: vec![] };
        let caption = (0..=config.double + config.single).map(|i| lin(&format!("caption_projection.{i}.linear"))).collect::<Result<Vec<_>>>()?;
        let model = HiDream {
            config,
            time: [host_lin("t_embedder.timestep_embedder.linear_1")?, host_lin("t_embedder.timestep_embedder.linear_2")?],
            pooled: [host_lin("p_embedder.pooled_embedder.linear_1")?, host_lin("p_embedder.pooled_embedder.linear_2")?],
            x_embedder,
            caption,
            double,
            single,
            final_mod: host_lin("final_layer.adaLN_modulation.1")?,
            final_linear: self.qi_lin(&f, "final_layer.linear", true)?,
        };
        self.sync()?;
        Ok(model)
    }

    /// `n` values of `src` (from element `from`) into `dst` at element `at`.
    fn hd_copy(&self, src: &CuBuf, from: usize, dst: &CuBuf, at: usize, n: usize) -> Result<()> {
        self.k("dit_columns", &[(src, (from * 4) as u64), (dst, (at * 4) as u64)], &[n as u32, 0, n as u32, n as u32], [blocks(n, 256) as u32, 1, 1], [256, 1, 1])
    }

    /// The queries or keys of `rows` rows, normed over their whole width with the weights `w` less one.
    fn hd_rms(&self, x: &CuBuf, w: &CuBuf, zero: &CuBuf, rows: usize, d: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("dit_rms_adaln", &[(x, 0), (w, 0), (zero, 0), (&out, 0)], &[d as u32, rows as u32, 1e-5f32.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// `silu(x w1) * (x w3)` through `w2` for `rows` rows of f16 `x`.
    fn hd_swiglu(&self, x: &CuBuf, rows: usize, s: &Swiglu) -> Result<CuBuf> {
        let (a, b) = (self.wan_mm(x, rows, &s.w1)?, self.wan_mm(x, rows, &s.w3)?);
        let t = rows * s.w1.n;
        self.k("dit_silu_mul", &[(&a, 0), (&b, 0), (&a, 0)], &[t as u32], [blocks(t, 256) as u32, 1, 1], [256, 1, 1])?;
        drop(b);
        self.qi_mm(&a, rows, &s.w2)
    }

    /// The picture's feed-forward of `rows` rows of `normed` (f32): the shared expert's result for every row, the chosen
    /// experts' for the rows that chose them, each weighted by its probability.
    fn hd_moe(&self, m: &Moe, normed: &CuBuf, rows: usize, d: usize, experts: usize) -> Result<CuBuf> {
        let weights = self.alloc(rows * experts)?;
        self.k("hidream_gate", &[(normed, 0), (&m.gate, 0), (&weights, 0)], &[d as u32, experts as u32, 2], [rows as u32, 1, 1], [256, 1, 1])?;
        let chosen = self.download(&weights, rows * experts)?;
        let out = self.hd_swiglu(&self.wan_half(normed, 0, rows * d)?, rows, &m.shared)?;
        let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        for (e, expert) in m.experts.iter().enumerate() {
            let mine: Vec<(u32, f32)> = (0..rows).filter(|&r| chosen[r * experts + e] > 0.0).map(|r| (r as u32, chosen[r * experts + e])).collect();
            if mine.is_empty() {
                continue;
            }
            let count = mine.len();
            let rows_on = self.gpu.upload_bytes(&bytes(&mine.iter().map(|m| m.0).collect::<Vec<_>>()))?;
            let w = self.f32(&mine.iter().map(|m| m.1).collect::<Vec<_>>())?;
            let sub = self.alloc(count * d)?;
            self.k("hidream_gather_rows", &[(normed, 0), (&rows_on, 0), (&sub, 0)], &[d as u32, (count * d) as u32], [blocks(count * d, 256) as u32, 1, 1], [256, 1, 1])?;
            let y = self.hd_swiglu(&self.wan_half(&sub, 0, count * d)?, count, expert)?;
            self.k("hidream_add_rows", &[(&out, 0), (&y, 0), (&rows_on, 0), (&w, 0)], &[d as u32, (count * d) as u32], [blocks(count * d, 256) as u32, 1, 1], [256, 1, 1])?;
        }
        Ok(out)
    }

    /// The negated velocity for the latent at a noise level, `[channels][height][width]`.
    pub fn hidream_step(&self, m: &HiDream, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let (d, heads) = (c.dim, c.heads());
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        ensure!(!x.context.is_empty() && x.context.len() % 4096 == 0, "T5 rows of 4096");
        let (llama_rows, llama) = x.llama()?;
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let n = gh * gw;
        let blocks_n = c.double + c.single;
        let (t5_rows, s_rows) = (x.context.len() / 4096, llama_rows);
        let initial = t5_rows + s_rows;

        let img = self.dense(&self.f32(&host::patches(x.latent, c.channels, x.height, x.width))?, &m.x_embedder, n)?;

        // the vector of every block's modulation
        let mut t = m.time[0].apply(&timestep_embedding(x.sigma * 1000.0, TIME));
        silu(&mut t);
        let mut vec = m.time[1].apply(&t);
        let mut p = m.pooled[0].apply(&x.pooled[..POOLED]);
        silu(&mut p);
        vec.iter_mut().zip(m.pooled[1].apply(&p)).for_each(|(a, b)| *a += b);
        // every block's modulation and the last layer's read the vector after a SiLU
        silu(&mut vec);
        let s = self.wan_half(&self.f32(&vec)?, 0, d)?;

        // the text: T5 states, then the last block's Llama layer, in the first rows of the text stream; the tail rows
        // take each block's own layer
        let llama_dev = self.f32(llama)?;
        let layer = |b: usize, to: &CuBuf, at: usize| -> Result<()> {
            let from = Config::llama_layer(b) * s_rows * 4096;
            let y = self.wan_mm(&self.wan_half(&llama_dev, (from * 4) as u64, s_rows * 4096)?, s_rows, &m.caption[b])?;
            self.hd_copy(&y, 0, to, at, s_rows * d)
        };
        let rows = n + initial + s_rows;
        let text = self.alloc((initial + s_rows) * d)?;
        let t5 = self.qi_mm(&self.f32(x.context)?, t5_rows, &m.caption[blocks_n])?;
        self.hd_copy(&t5, 0, &text, 0, t5_rows * d)?;
        drop(t5);
        layer(blocks_n - 1, &text, t5_rows * d)?;

        let (cos, sin) = host::positions(gh, gw, initial + s_rows);
        let pe = (self.f32(&cos)?, self.f32(&sin)?);
        let zero = self.f32(&vec![0.0; d])?;
        let t_rows = initial + s_rows;
        let (runs_i, runs_t) = ([(0, n, 0)], [(0, t_rows, 1)]);
        let attend = |q: &CuBuf, k: &CuBuf, v: &CuBuf| -> Result<CuBuf> {
            self.mmdit_rope(q, &pe, heads, HEAD, rows)?;
            self.mmdit_rope(k, &pe, heads, HEAD, rows)?;
            self.mmdit_attention(q, k, v, rows, heads, heads, HEAD, None)
        };

        for (i, b) in m.double.iter().enumerate() {
            self.tick(i, blocks_n)?;
            layer(i, &text, initial * d)?;
            let mm = self.wan_mm(&s, 1, &b.modulation)?;
            let xi = self.qi_norm_h(&img, d, &runs_i, &mm, 0)?;
            let xt = self.qi_norm_h(&text, d, &runs_t, &mm, 0)?;
            let joint = |first: &Lin, second: &Lin| -> Result<CuBuf> {
                let out = self.alloc(rows * d)?;
                let a = self.wan_mm(&xi, n, first)?;
                self.hd_copy(&a, 0, &out, 0, n * d)?;
                let b = self.wan_mm(&xt, t_rows, second)?;
                self.hd_copy(&b, 0, &out, n * d, t_rows * d)?;
                Ok(out)
            };
            let (q, k, v) = (joint(&b.image.q, &b.text.q)?, joint(&b.image.k, &b.text.k)?, joint(&b.image.v, &b.text.v)?);
            drop((xi, xt));
            // the norms are the picture's and the text's own
            let norm = |x: &CuBuf, wi: &CuBuf, wt: &CuBuf| -> Result<CuBuf> {
                let out = self.alloc(rows * d)?;
                let (a, b) = (self.hd_rms_at(x, 0, wi, &zero, n, d)?, self.hd_rms_at(x, n * d, wt, &zero, t_rows, d)?);
                self.hd_copy(&a, 0, &out, 0, n * d)?;
                self.hd_copy(&b, 0, &out, n * d, t_rows * d)?;
                Ok(out)
            };
            let (q, k) = (norm(&q, &b.image.q_norm, &b.text.q_norm)?, norm(&k, &b.image.k_norm, &b.text.k_norm)?);
            let attended = attend(&q, &k, &v)?;
            drop((q, k, v));
            let oi = self.wan_mm(&self.wan_half(&attended, 0, n * d)?, n, &b.image.out)?;
            let ot = self.wan_mm(&self.wan_half(&attended, (n * d * 4) as u64, t_rows * d)?, t_rows, &b.text.out)?;
            drop(attended);
            self.qi_gate(&img, &oi, d, &runs_i, &mm, 2)?;
            self.qi_gate(&text, &ot, d, &runs_t, &mm, 2)?;

            let normed = self.qi_norm(&img, d, &runs_i, &mm, 3)?;
            let y = self.hd_moe(&b.ff_i, &normed, n, d, c.experts)?;
            drop(normed);
            self.k("dit_addcmul", &[(&img, 0), (&y, 0), (&mm, (5 * d * 4) as u64)], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;
            let xt = self.qi_norm_h(&text, d, &runs_t, &mm, 3)?;
            let y = self.hd_swiglu(&xt, t_rows, &b.ff_t)?;
            self.k("dit_addcmul", &[(&text, 0), (&y, 0), (&mm, (11 * d * 4) as u64)], &[d as u32, t_rows as u32, (t_rows * d) as u32], [blocks(t_rows * d, 256) as u32, 1, 1], [256, 1, 1])?;
        }

        // the single blocks: the picture's rows, the text's first rows, and the tail that each block fills with its own layer
        let stream = self.alloc(rows * d)?;
        self.hd_copy(&img, 0, &stream, 0, n * d)?;
        self.hd_copy(&text, 0, &stream, n * d, initial * d)?;
        let runs = [(0, rows, 0)];
        for (i, b) in m.single.iter().enumerate() {
            self.tick(c.double + i, blocks_n)?;
            layer(c.double + i, &stream, (n + initial) * d)?;
            let mm = self.wan_mm(&s, 1, &b.modulation)?;
            let xn = self.qi_norm_h(&stream, d, &runs, &mm, 0)?;
            let (q, k, v) = (self.wan_mm(&xn, rows, &b.attn.q)?, self.wan_mm(&xn, rows, &b.attn.k)?, self.wan_mm(&xn, rows, &b.attn.v)?);
            drop(xn);
            let (q, k) = (self.hd_rms(&q, &b.attn.q_norm, &zero, rows, d)?, self.hd_rms(&k, &b.attn.k_norm, &zero, rows, d)?);
            let attended = attend(&q, &k, &v)?;
            drop((q, k, v));
            let o = self.qi_mm(&attended, rows, &b.attn.out)?;
            drop(attended);
            self.qi_gate(&stream, &o, d, &runs, &mm, 2)?;
            let normed = self.qi_norm(&stream, d, &runs, &mm, 3)?;
            let y = self.hd_moe(&b.ff, &normed, rows, d, c.experts)?;
            drop(normed);
            self.k("dit_addcmul", &[(&stream, 0), (&y, 0), (&mm, (5 * d * 4) as u64)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])?;
        }
        let img = if m.single.is_empty() { img } else {
            let out = self.alloc(n * d)?;
            self.hd_copy(&stream, 0, &out, 0, n * d)?;
            out
        };

        let last = m.final_mod.apply(&vec);
        let (shift, scale) = (self.f32(&last[..d])?, self.f32(&last[d..])?);
        let normed = self.alloc(n * d)?;
        self.k("dit_norm_adaln", &[(&img, 0), (&scale, 0), (&shift, 0), (&normed, 0)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.qi_mm(&normed, n, &m.final_linear)?, n * m.final_linear.n)?;
        let mut out = ojas_diffusion::pixart::unpatch(&out, c.channels, c.channels, x.height, x.width);
        out.iter_mut().for_each(|v| *v = -*v);
        Ok(out)
    }

    /// [`Self::hd_rms`] of the rows from element `at` of `x`.
    fn hd_rms_at(&self, x: &CuBuf, at: usize, w: &CuBuf, zero: &CuBuf, rows: usize, d: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("dit_rms_adaln", &[(x, (at * 4) as u64), (w, 0), (zero, 0), (&out, 0)], &[d as u32, rows as u32, 1e-5f32.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference implementation's on the model `tools/hidream/reference.py` writes (`OJAS_HIDREAM_REF`):
    /// `cargo test -p ojas-cuda --release -- --ignored hidream_step --nocapture`
    #[test]
    #[ignore]
    fn hidream_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_HIDREAM_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let model = ltx.load_hidream(&format!("{dir}/hidream.safetensors")).unwrap();
        let st = SafeTensors::open(&format!("{dir}/hidream_io.safetensors")).unwrap();
        for case in 0..2 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, pooled: &pooled };
            let e = ojas_diffusion::rel_l2(&ltx.hidream_step(&model, &step).unwrap(), &get("out"));
            eprintln!("hidream case {case}: rel-L2 {e:.2e} against the reference implementation");
            assert!(e < 2e-2, "{case}: {e}");
        }
    }
}
