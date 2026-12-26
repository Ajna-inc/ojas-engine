//! PixArt-Alpha and PixArt-Sigma on CUDA: a self-attention, a cross-attention over the T5 caption and
//! a GELU feed-forward in every block, all modulated from one embedding of the noise level by a
//! table of the block's own. The blocks reuse the products, norms and feed-forward of the
//! Qwen-Image and SD3 paths; the heads are 72 wide, so queries, keys and values are laid out in heads
//! of 80 for the tensor-core attention (see `kernels::pixart`). `ojas_diffusion::pixart` holds the
//! host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::pixart::{self as host, Config, Step, EPS, HEADS, PATCH, TIME};
use ojas_diffusion::qwen_image_v1::{patches, Named};
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::{bidir_entry, mma_bidir_launch};
use crate::ltx::{Dense, LtxGpu};
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

struct Block {
    /// `[6][dim]` added to the noise level's modulations: shift, scale and gate of the attention, then of the feed-forward.
    table: Vec<f32>,
    qkv: Lin,
    proj: Lin,
    q: Lin,
    kv: Lin,
    cross_proj: Lin,
    up: Lin,
    down: Lin,
}

pub struct PixArt {
    config: Config,
    time: [HostLin; 2],
    /// Alpha's size and aspect-ratio embedders.
    micro: Option<[[HostLin; 2]; 2]>,
    block_mod: Lin,
    x_embedder: Dense,
    caption: [Lin; 2],
    blocks: Vec<Block>,
    final_table: Vec<f32>,
    final_linear: Lin,
}

impl PixArt {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        let mut out = vec![("t_embedder.mlp.0", a), ("t_embedder.mlp.2", b)];
        if let Some([[c, d], [e, f]]) = &mut self.micro {
            out.extend([("csize_embedder.mlp.0", c), ("csize_embedder.mlp.2", d), ("ar_embedder.mlp.0", e), ("ar_embedder.mlp.2", f)]);
        }
        out.into_iter().map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("x_embedder.proj", &mut self.x_embedder), adapt::Part::new("t_block.1", &mut self.block_mod)];
        let [a, b] = &mut self.caption;
        out.push(adapt::Part::new("y_embedder.y_proj.fc1", a));
        out.push(adapt::Part::new("y_embedder.y_proj.fc2", b));
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            for (name, l) in [("attn.qkv", &mut b.qkv), ("attn.proj", &mut b.proj), ("cross_attn.q_linear", &mut b.q), ("cross_attn.kv_linear", &mut b.kv), ("cross_attn.proj", &mut b.cross_proj), ("mlp.fc1", &mut b.up), ("mlp.fc2", &mut b.down)] {
                out.push(adapt::Part::new(format!("{p}.{name}"), l));
            }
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
    pub fn load_pixart(&self, path: &str) -> Result<PixArt> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let config = Config::read(&f)?;
        let head = config.head();
        ensure!([64, 72, 96, 128].contains(&head), "heads of {head}: the attention takes 64, 72, 96 or 128");
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let lin = |name: &str| self.qi_lin(&f, name, false);
        let blocks = (0..config.depth)
            .map(|i| -> Result<Block> {
                let b = format!("blocks.{i}");
                Ok(Block {
                    table: f.f32(&format!("{b}.scale_shift_table"))?,
                    qkv: lin(&format!("{b}.attn.qkv"))?,
                    proj: lin(&format!("{b}.attn.proj"))?,
                    q: lin(&format!("{b}.cross_attn.q_linear"))?,
                    kv: lin(&format!("{b}.cross_attn.kv_linear"))?,
                    cross_proj: lin(&format!("{b}.cross_attn.proj"))?,
                    up: lin(&format!("{b}.mlp.fc1"))?,
                    down: lin(&format!("{b}.mlp.fc2"))?,
                })
            })
            .map(|b| b.with_context(|| "loading a block"))
            .collect::<Result<Vec<_>>>()?;
        // the patch embedding is a convolution of 2 x 2 over the channels, a matrix of its taps; its width is small
        let shape = f.shape("x_embedder.proj.weight")?;
        let k = shape[1..].iter().product::<usize>();
        ensure!(k % 4 == 0 && shape[0] % 4 == 0, "x_embedder.proj is {shape:?}");
        let x_embedder = Dense { w: self.f32(&f.f32("x_embedder.proj.weight")?)?, bias: self.f32(&f.f32("x_embedder.proj.bias")?)?, n: shape[0], k, lora: vec![] };
        let micro = if config.micro { Some([[host_lin("csize_embedder.mlp.0")?, host_lin("csize_embedder.mlp.2")?], [host_lin("ar_embedder.mlp.0")?, host_lin("ar_embedder.mlp.2")?]]) } else { None };
        let model = PixArt {
            config,
            time: [host_lin("t_embedder.mlp.0")?, host_lin("t_embedder.mlp.2")?],
            micro,
            block_mod: lin("t_block.1")?,
            x_embedder,
            caption: [lin("y_embedder.y_proj.fc1")?, lin("y_embedder.y_proj.fc2")?],
            blocks,
            final_table: f.f32("final_layer.scale_shift_table")?,
            final_linear: self.qi_lin(&f, "final_layer.linear", true)?,
        };
        self.sync()?;
        Ok(model)
    }

    /// Queries of a projection `x` (`rows` of `stride`, the query at `from`) laid out in heads of `hp`.
    fn px_pad(&self, x: &CuBuf, rows: usize, (stride, from): (usize, usize), (hd, hp): (usize, usize), out_rows: usize, half: bool) -> Result<CuBuf> {
        let total = out_rows * HEADS * hp;
        let grid = [blocks(total, 256) as u32, 1, 1];
        if half {
            let out = self.gpu.alloc_bytes(total * 2)?;
            self.k("pixart_pad_heads_half", &[(x, 0), (&out, 0)], &[hd as u32, hp as u32, HEADS as u32, rows as u32, stride as u32, from as u32, total as u32], grid, [256, 1, 1])?;
            return Ok(out);
        }
        // the queries come as their own buffer: a stride of the heads' width, from zero
        debug_assert!(stride == HEADS * hd && from == 0);
        let out = self.alloc(total)?;
        self.k("pixart_pad_heads", &[(x, 0), (&out, 0)], &[hd as u32, hp as u32, HEADS as u32, rows as u32, total as u32], grid, [256, 1, 1])?;
        Ok(out)
    }

    /// Attention of `q` (`rows` of the width `d`) over `keys` and `values` (`total` rows laid out in heads of `hp`).
    #[allow(clippy::too_many_arguments)]
    fn px_attend(&self, q: &CuBuf, rows: usize, keys: &CuBuf, values: &CuBuf, total: usize, (hd, hp): (usize, usize), d: usize) -> Result<CuBuf> {
        let qp = self.px_pad(q, rows, (d, 0), (hd, hp), rows, false)?;
        let wide = self.alloc(rows * HEADS * hp)?;
        let (grid, block) = mma_bidir_launch(HEADS as u32, rows as u32);
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        self.k(&bidir_entry(hp), &[(&qp, 0), (keys, 0), (values, 0), (&wide, 0)], &[hp as u32, (HEADS * hp) as u32, total as u32, 1, scale, HEADS as u32, rows as u32], grid, block)?;
        if hp == hd {
            return Ok(wide);
        }
        let out = self.alloc(rows * d)?;
        self.k("pixart_unpad_heads", &[(&wide, 0), (&out, 0)], &[hd as u32, hp as u32, HEADS as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// The noise estimate for the latent at a timestep, `[channels][height][width]`.
    pub fn pixart_step(&self, m: &PixArt, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let d = c.dim;
        let (hd, hp) = (c.head(), c.head().next_multiple_of(16));
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        ensure!(!x.context.is_empty() && x.context.len() % c.context == 0, "context rows of {}", c.context);
        let (ni, nt) = (x.height / PATCH * (x.width / PATCH), x.context.len() / c.context);
        let runs = [(0, ni, 0)];

        // the picture's tokens and their fixed positions
        let img = self.dense(&self.f32(&patches(x.latent, c.channels, x.height, x.width))?, &m.x_embedder, ni)?;
        let (table, ones) = (self.f32(&host::positions(&c, x.height, x.width))?, self.f32(&vec![1.0; d])?);
        self.k("dit_addcmul", &[(&img, 0), (&table, 0), (&ones, 0)], &[d as u32, ni as u32, (ni * d) as u32], [blocks(ni * d, 256) as u32, 1, 1], [256, 1, 1])?;

        // the noise level's embedding, and the blocks' modulations made from it
        let mut t = m.time[0].apply(&timestep_embedding(x.sigma * 1000.0, TIME));
        silu(&mut t);
        let mut t = m.time[1].apply(&t);
        if let Some([[a, b], [e, f]]) = &m.micro {
            let embed = |first: &HostLin, second: &HostLin, v: f32| {
                let mut h = first.apply(&timestep_embedding(v, TIME));
                silu(&mut h);
                second.apply(&h)
            };
            let [height, width, ratio] = x.micro();
            let size = [height, width].into_iter().flat_map(|v| embed(a, b, v));
            let ratio = embed(e, f, ratio);
            t.iter_mut().zip(size.chain(ratio)).for_each(|(a, b)| *a += b);
        }
        let mut s = t.clone();
        silu(&mut s);
        let t0 = self.download(&self.wan_mm(&self.wan_half(&self.f32(&s)?, 0, d)?, 1, &m.block_mod)?, 6 * d)?;

        // the caption through its two layers
        let y = self.qi_mm(&self.f32(x.context)?, nt, &m.caption[0])?;
        self.wan_gelu(&y, nt * d)?;
        let y = self.qi_mm(&y, nt, &m.caption[1])?;

        let columns = |src: &CuBuf, rows: usize, stride: usize, from: usize| -> Result<CuBuf> {
            let out = self.alloc(rows * d)?;
            let total = rows * d;
            self.k("dit_columns", &[(src, 0), (&out, 0)], &[stride as u32, from as u32, d as u32, total as u32], [blocks(total, 256) as u32, 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            let modulation = self.f32(&b.table.iter().zip(&t0).map(|(a, b)| a + b).collect::<Vec<_>>())?;

            // self-attention over the picture
            let normed = self.qi_norm(&img, d, &runs, &modulation, 0)?;
            let all = self.qi_mm(&normed, ni, &b.qkv)?;
            drop(normed);
            let (q, k, v) = (columns(&all, ni, 3 * d, 0)?, columns(&all, ni, 3 * d, d)?, columns(&all, ni, 3 * d, 2 * d)?);
            drop(all);
            let (kp, vp) = (self.px_pad(&k, ni, (d, 0), (hd, hp), ni + 64, true)?, self.px_pad(&v, ni, (d, 0), (hd, hp), ni + 64, true)?);
            let attended = self.px_attend(&q, ni, &kp, &vp, ni, (hd, hp), d)?;
            drop((q, k, v, kp, vp));
            let out = self.qi_mm(&attended, ni, &b.proj)?;
            self.qi_gate(&img, &out, d, &runs, &modulation, 2)?;

            // cross-attention over the caption: no norm, no gate
            let q = self.qi_mm(&img, ni, &b.q)?;
            let kv = self.qi_mm(&y, nt, &b.kv)?;
            let (kp, vp) = (self.px_pad(&kv, nt, (2 * d, 0), (hd, hp), nt + 64, true)?, self.px_pad(&kv, nt, (2 * d, d), (hd, hp), nt + 64, true)?);
            let attended = self.px_attend(&q, ni, &kp, &vp, nt, (hd, hp), d)?;
            drop((q, kv, kp, vp));
            let out = self.qi_mm(&attended, ni, &b.cross_proj)?;
            self.k("dit_addcmul", &[(&img, 0), (&out, 0), (&ones, 0)], &[d as u32, ni as u32, (ni * d) as u32], [blocks(ni * d, 256) as u32, 1, 1], [256, 1, 1])?;

            self.qi_ff((&b.up, &b.down), &img, (d, c.mlp), &runs, &modulation)?;
        }

        let last: Vec<f32> = m.final_table.iter().zip(t.iter().cycle()).map(|(a, b)| a + b).collect();
        let (shift, scale) = (self.f32(&last[..d])?, self.f32(&last[d..])?);
        let normed = self.alloc(ni * d)?;
        self.k("dit_norm_adaln", &[(&img, 0), (&scale, 0), (&shift, 0), (&normed, 0)], &[d as u32, ni as u32, EPS.to_bits()], [ni as u32, 1, 1], [256, 1, 1])?;
        let written = m.final_linear.n / (PATCH * PATCH);
        let out = self.download(&self.qi_mm(&normed, ni, &m.final_linear)?, ni * m.final_linear.n)?;
        Ok(host::unpatch(&out, written, c.channels, x.height, x.width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference implementation's on the models `tools/pixart/reference.py` writes
    /// (`OJAS_PIXART_REF`): `cargo test -p ojas-cuda --release -- --ignored pixart_step --nocapture`
    #[test]
    #[ignore]
    fn pixart_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_PIXART_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        for name in ["pixart_sigma", "pixart_alpha"] {
            let model = ltx.load_pixart(&format!("{dir}/{name}.safetensors")).unwrap();
            let st = SafeTensors::open(&format!("{dir}/{name}_io.safetensors")).unwrap();
            for case in 0..2 {
                let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
                let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
                let (x, context) = (get("x"), get("context"));
                let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, size: &[] };
                let e = ojas_diffusion::rel_l2(&ltx.pixart_step(&model, &step).unwrap(), &get("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e} against the reference implementation");
                assert!(e < 2e-2, "{name} {case}: {e}");
            }
        }
    }
}
