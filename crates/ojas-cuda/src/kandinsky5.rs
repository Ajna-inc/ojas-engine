//! Kandinsky 5 Image Lite on CUDA: text blocks (a self-attention and a GELU feed-forward) and picture blocks (a self-attention,
//! a cross-attention over the text and a feed-forward), all modulated from one vector of the noise level and the pooled CLIP-L
//! text, queries and keys normed per head, rotated by the picture's (frame, row, column) and the text's position.
//! The blocks reuse the products, norms and gated sums of the Qwen-Image and SD3 paths and FLUX.1's rotation of pairs.
//! `ojas_diffusion::kandinsky5` holds the host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use anyhow::{ensure, Result};
use ojas_diffusion::kandinsky5::{self as host, Config, Step, EPS, HEAD, HEAD_EPS, PATCH};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image_v1::Named;
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::{bidir_entry, mma_bidir_launch};
use crate::ltx::LtxGpu;
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

const ACT_GELU_ERF: u32 = 3;

/// An attention's products (all with biases) and the norms of its heads (the files' weights less one: the kernel multiplies by one plus).
struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
}

struct Ff {
    up: Lin,
    down: Lin,
}

struct TextBlock {
    modulation: Lin,
    attn: Attn,
    ff: Ff,
}

struct PictureBlock {
    modulation: Lin,
    attn: Attn,
    cross: Attn,
    ff: Ff,
}

pub struct Kandinsky5 {
    config: Config,
    time: [HostLin; 2],
    pooled: HostLin,
    pooled_norm: [Vec<f32>; 2],
    text_in: Lin,
    /// The text embedding's LayerNorm: weight less one, bias.
    text_norm: [CuBuf; 2],
    visual_in: Lin,
    text: Vec<TextBlock>,
    picture: Vec<PictureBlock>,
    final_mod: Lin,
    final_linear: Lin,
}

impl Kandinsky5 {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        vec![("time_embeddings.in_layer", a), ("time_embeddings.out_layer", b), ("pooled_text_embeddings.in_layer", &mut self.pooled)]
            .into_iter()
            .map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) })
            .collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("text_embeddings.in_layer", &mut self.text_in), adapt::Part::new("visual_embeddings.in_layer", &mut self.visual_in)];
        fn attn<'a>(out: &mut Vec<adapt::Part<'a>>, p: String, a: &'a mut Attn) {
            let Attn { q, k, v, out: o, .. } = a;
            for (name, l) in [("to_query", q), ("to_key", k), ("to_value", v), ("out_layer", o)] {
                out.push(adapt::Part::new(format!("{p}.{name}"), l));
            }
        }
        fn ff<'a>(out: &mut Vec<adapt::Part<'a>>, p: String, f: &'a mut Ff) {
            out.push(adapt::Part::new(format!("{p}.in_layer"), &mut f.up));
            out.push(adapt::Part::new(format!("{p}.out_layer"), &mut f.down));
        }
        for (i, b) in self.text.iter_mut().enumerate() {
            let p = format!("text_transformer_blocks.{i}");
            out.push(adapt::Part::new(format!("{p}.text_modulation.out_layer"), &mut b.modulation));
            attn(&mut out, format!("{p}.self_attention"), &mut b.attn);
            ff(&mut out, format!("{p}.feed_forward"), &mut b.ff);
        }
        for (i, b) in self.picture.iter_mut().enumerate() {
            let p = format!("visual_transformer_blocks.{i}");
            out.push(adapt::Part::new(format!("{p}.visual_modulation.out_layer"), &mut b.modulation));
            attn(&mut out, format!("{p}.self_attention"), &mut b.attn);
            attn(&mut out, format!("{p}.cross_attention"), &mut b.cross);
            ff(&mut out, format!("{p}.feed_forward"), &mut b.ff);
        }
        out.push(adapt::Part::new("out_layer.modulation.out_layer", &mut self.final_mod));
        out.push(adapt::Part::new("out_layer.out_layer", &mut self.final_linear));
        out
    }
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
}

impl LtxGpu<'_> {
    /// A transformer from its safetensors file, whole or as a checkpoint's `model.diffusion_model.`.
    pub fn load_kandinsky5(&self, path: &str) -> Result<Kandinsky5> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let config = Config::read(&f)?;
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let lin = |name: &str| self.qi_lin(&f, name, false);
        let norm = |name: &str| -> Result<CuBuf> { self.f32(&f.f32(name)?.iter().map(|w| w - 1.0).collect::<Vec<_>>()) };
        let attn = |p: &str| -> Result<Attn> {
            Ok(Attn {
                q: lin(&format!("{p}.to_query"))?,
                k: lin(&format!("{p}.to_key"))?,
                v: lin(&format!("{p}.to_value"))?,
                out: lin(&format!("{p}.out_layer"))?,
                q_norm: norm(&format!("{p}.query_norm.weight"))?,
                k_norm: norm(&format!("{p}.key_norm.weight"))?,
            })
        };
        let ff = |p: &str| -> Result<Ff> { Ok(Ff { up: lin(&format!("{p}.in_layer"))?, down: lin(&format!("{p}.out_layer"))? }) };
        let text = (0..config.text_blocks)
            .map(|i| {
                let p = format!("text_transformer_blocks.{i}");
                Ok(TextBlock { modulation: lin(&format!("{p}.text_modulation.out_layer"))?, attn: attn(&format!("{p}.self_attention"))?, ff: ff(&format!("{p}.feed_forward"))? })
            })
            .collect::<Result<Vec<_>>>()?;
        let picture = (0..config.blocks)
            .map(|i| {
                let p = format!("visual_transformer_blocks.{i}");
                Ok(PictureBlock { modulation: lin(&format!("{p}.visual_modulation.out_layer"))?, attn: attn(&format!("{p}.self_attention"))?, cross: attn(&format!("{p}.cross_attention"))?, ff: ff(&format!("{p}.feed_forward"))? })
            })
            .collect::<Result<Vec<_>>>()?;
        let model = Kandinsky5 {
            config,
            time: [host_lin("time_embeddings.in_layer")?, host_lin("time_embeddings.out_layer")?],
            pooled: host_lin("pooled_text_embeddings.in_layer")?,
            pooled_norm: [f.f32("pooled_text_embeddings.norm.weight")?, f.f32("pooled_text_embeddings.norm.bias")?],
            text_in: lin("text_embeddings.in_layer")?,
            text_norm: [norm("text_embeddings.norm.weight")?, self.f32(&f.f32("text_embeddings.norm.bias")?)?],
            visual_in: lin("visual_embeddings.in_layer")?,
            text,
            picture,
            final_mod: lin("out_layer.modulation.out_layer")?,
            final_linear: self.qi_lin(&f, "out_layer.out_layer", true)?,
        };
        self.sync()?;
        Ok(model)
    }

    /// The rows of `x` (`rows` of `heads * HEAD`) normed per head with the weights `w` less one.
    fn kd_head_norm(&self, x: &CuBuf, w: &CuBuf, zero: &CuBuf, rows: usize, heads: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * heads * HEAD)?;
        let count = rows * heads;
        self.k("dit_rms_adaln", &[(x, 0), (w, 0), (zero, 0), (&out, 0)], &[HEAD as u32, count as u32, HEAD_EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// Attention of `q` (`rows` rows of the model's width, f32) over `kv_rows` rows of keys and values.
    fn kd_attend(&self, q: &CuBuf, k: &CuBuf, v: &CuBuf, rows: usize, kv_rows: usize, heads: usize) -> Result<CuBuf> {
        let d = heads * HEAD;
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let t = kv_rows * d;
            let dst = self.gpu.alloc_bytes((kv_rows + 64) * d * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[t as u32], [blocks(t, 256) as u32, 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let (kh, vh) = (half(k)?, half(v)?);
        let attended = self.alloc(rows * d)?;
        let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
        let scale = (1.0 / (HEAD as f32).sqrt()).to_bits();
        self.k(&bidir_entry(HEAD), &[(q, 0), (&kh, 0), (&vh, 0), (&attended, 0)], &[HEAD as u32, d as u32, kv_rows as u32, 1, scale, heads as u32, rows as u32], grid, block)?;
        Ok(attended)
    }

    /// The self-attention's result for `rows` rows of the normed, modulated `x` (f16).
    #[allow(clippy::too_many_arguments)]
    fn kd_self(&self, a: &Attn, x: &CuBuf, rows: usize, heads: usize, pe: &(CuBuf, CuBuf), zero: &CuBuf) -> Result<CuBuf> {
        let q = self.kd_head_norm(&self.wan_mm(x, rows, &a.q)?, &a.q_norm, zero, rows, heads)?;
        let k = self.kd_head_norm(&self.wan_mm(x, rows, &a.k)?, &a.k_norm, zero, rows, heads)?;
        let v = self.wan_mm(x, rows, &a.v)?;
        self.mmdit_rope(&q, pe, heads, HEAD, rows)?;
        self.mmdit_rope(&k, pe, heads, HEAD, rows)?;
        let attended = self.kd_attend(&q, &k, &v, rows, rows, heads)?;
        self.qi_mm(&attended, rows, &a.out)
    }

    /// `x += gate * ff(modulate(norm(x)))`, the shift, scale and gate being parts `first`, `first + 1`, `first + 2` of the block's modulation.
    fn kd_ff(&self, f: &Ff, x: &CuBuf, rows: usize, d: usize, m: &CuBuf, first: usize) -> Result<()> {
        let runs = [(0, rows, first / 6)];
        let normed = self.qi_norm_h(x, d, &runs, m, first % 6)?;
        let h = self.wan_mm(&normed, rows, &f.up)?;
        drop(normed);
        let t = rows * f.up.n;
        self.k("act_m", &[(&h, 0), (&h, 0)], &[t as u32, ACT_GELU_ERF], [blocks(t, 256) as u32, 1, 1], [256, 1, 1])?;
        let y = self.qi_mm(&h, rows, &f.down)?;
        drop(h);
        self.k("dit_addcmul", &[(x, 0), (&y, 0), (m, ((first + 2) * d * 4) as u64)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])
    }

    /// The velocity for the latent at a noise level, `[channels][height][width]`.
    pub fn kandinsky5_step(&self, m: &Kandinsky5, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let (d, heads) = (c.dim, c.heads());
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        ensure!(!x.context.is_empty() && x.context.len() % c.context == 0 && x.pooled.len() == c.pooled, "text rows of {} and a pooled vector of {}", c.context, c.pooled);
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let (n, words) = (gh * gw, x.context.len() / c.context);

        // the vector of every block's modulation
        let mut t = m.time[0].apply(&timestep_embedding(x.sigma * 1000.0, d));
        silu(&mut t);
        let mut vec = m.time[1].apply(&t);
        let pooled = host::layer_norm_affine(&m.pooled.apply(x.pooled), &m.pooled_norm[0], &m.pooled_norm[1]);
        vec.iter_mut().zip(pooled).for_each(|(a, b)| *a += b);
        silu(&mut vec);
        let s = self.wan_half(&self.f32(&vec)?, 0, c.time)?;

        // the text through its embedding and its blocks
        let zero = self.f32(&vec![0.0; HEAD])?;
        let text = self.alloc(words * d)?;
        let embedded = self.qi_mm(&self.f32(x.context)?, words, &m.text_in)?;
        self.k("dit_norm_adaln", &[(&embedded, 0), (&m.text_norm[0], 0), (&m.text_norm[1], 0), (&text, 0)], &[d as u32, words as u32, EPS.to_bits()], [words as u32, 1, 1], [256, 1, 1])?;
        drop(embedded);
        let pe_text = host::text_positions(words);
        let pe_text = (self.f32(&pe_text.0)?, self.f32(&pe_text.1)?);
        let runs_t = [(0, words, 0)];
        for b in &m.text {
            let mm = self.wan_mm(&s, 1, &b.modulation)?;
            let xn = self.qi_norm_h(&text, d, &runs_t, &mm, 0)?;
            let a = self.kd_self(&b.attn, &xn, words, heads, &pe_text, &zero)?;
            drop(xn);
            self.qi_gate(&text, &a, d, &runs_t, &mm, 2)?;
            self.kd_ff(&b.ff, &text, words, d, &mm, 3)?;
        }
        let text_h = self.wan_half(&text, 0, words * d)?;

        // the picture
        let img = self.qi_mm(&self.f32(&ojas_diffusion::hidream::patches(x.latent, c.channels, x.height, x.width))?, n, &m.visual_in)?;
        let pe = host::picture_positions(gh, gw);
        let pe = (self.f32(&pe.0)?, self.f32(&pe.1)?);
        let runs = [(0, n, 0)];
        for (i, b) in m.picture.iter().enumerate() {
            self.tick(i, m.picture.len())?;
            let mm = self.wan_mm(&s, 1, &b.modulation)?;
            let xn = self.qi_norm_h(&img, d, &runs, &mm, 0)?;
            let a = self.kd_self(&b.attn, &xn, n, heads, &pe, &zero)?;
            drop(xn);
            self.qi_gate(&img, &a, d, &runs, &mm, 2)?;

            // the cross-attention reads the text: parts 3 to 5
            let xn = self.qi_norm_h(&img, d, &runs, &mm, 3)?;
            let q = self.kd_head_norm(&self.wan_mm(&xn, n, &b.cross.q)?, &b.cross.q_norm, &zero, n, heads)?;
            drop(xn);
            let k = self.kd_head_norm(&self.wan_mm(&text_h, words, &b.cross.k)?, &b.cross.k_norm, &zero, words, heads)?;
            let v = self.wan_mm(&text_h, words, &b.cross.v)?;
            let attended = self.kd_attend(&q, &k, &v, n, words, heads)?;
            drop((q, k, v));
            let o = self.qi_mm(&attended, n, &b.cross.out)?;
            drop(attended);
            self.qi_gate(&img, &o, d, &runs, &mm, 5)?;
            self.kd_ff(&b.ff, &img, n, d, &mm, 6)?;
        }

        let last = self.download(&self.wan_mm(&s, 1, &m.final_mod)?, 2 * d)?;
        let (shift, scale) = (self.f32(&last[..d])?, self.f32(&last[d..])?);
        let normed = self.alloc(n * d)?;
        self.k("dit_norm_adaln", &[(&img, 0), (&scale, 0), (&shift, 0), (&normed, 0)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.qi_mm(&normed, n, &m.final_linear)?, n * m.final_linear.n)?;
        Ok(host::unpatch(&out, c.channels, x.height, x.width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference implementation's on the model `tools/kandinsky5/reference.py` writes (`OJAS_KAND_REF`):
    /// `cargo test -p ojas-cuda --release -- --ignored kandinsky5_step --nocapture`
    #[test]
    #[ignore]
    fn kandinsky5_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_KAND_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let model = ltx.load_kandinsky5(&format!("{dir}/kandinsky5.safetensors")).unwrap();
        let st = SafeTensors::open(&format!("{dir}/kandinsky5_io.safetensors")).unwrap();
        for case in 0..2 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, pooled: &pooled };
            let e = ojas_diffusion::rel_l2(&ltx.kandinsky5_step(&model, &step).unwrap(), &get("out"));
            eprintln!("kandinsky5 case {case}: rel-L2 {e:.2e} against the reference implementation");
            assert!(e < 2e-2, "{case}: {e}");
        }
    }
}
