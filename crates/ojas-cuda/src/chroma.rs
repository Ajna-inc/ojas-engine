//! The Chroma transformer on CUDA: FLUX.1's double and single blocks, every one modulated by rows
//! of one network's output (the approximator, run once a step over 344 index rows) in place of
//! modulation linears of their own. `ojas_diffusion::chroma` is the CPU reference, operation for
//! operation. Weights, sums and activations are held as in `crate::flux1`.

use anyhow::{ensure, Result};
use ojas_diffusion::chroma::{self as host, approximator_input, Config, MODS};
use ojas_diffusion::flux1::{self as f1, AXES, PATCH, QK_EPS};
use ojas_formats::safetensors::SafeIndex;

use crate::adapt::Part;
use crate::flux1::Lin;
use crate::ltx::LtxGpu;
use crate::qwen35::blocks;
use crate::CuBuf;

const ACT_GELU_TANH: u32 = 1;

struct Stream {
    qkv: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    proj: Lin,
    up: Lin,
    down: Lin,
}

struct Single {
    linear1: Lin,
    linear2: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
}

pub struct Chroma {
    pub config: Config,
    img_in: Lin,
    txt_in: Lin,
    in_proj: Lin,
    layers: Vec<[Lin; 2]>,
    norms: Vec<CuBuf>,
    out_proj: Lin,
    /// `[picture, caption]` of each double block.
    double: Vec<[Stream; 2]>,
    single: Vec<Single>,
    final_linear: Lin,
}

impl Chroma {
    /// Every matrix by its weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        let mut out: Vec<Part> = vec![Part::new("img_in", &mut self.img_in), Part::new("txt_in", &mut self.txt_in)];
        out.push(Part::new("distilled_guidance_layer.in_proj", &mut self.in_proj));
        for (i, pair) in self.layers.iter_mut().enumerate() {
            for (part, l) in ["in_layer", "out_layer"].into_iter().zip(pair) {
                out.push(Part::new(format!("distilled_guidance_layer.layers.{i}.{part}"), l));
            }
        }
        out.push(Part::new("distilled_guidance_layer.out_proj", &mut self.out_proj));
        for (i, pair) in self.double.iter_mut().enumerate() {
            for (s, b) in ["img", "txt"].into_iter().zip(pair) {
                for (part, l) in [("attn.qkv", &mut b.qkv), ("attn.proj", &mut b.proj), ("mlp.0", &mut b.up), ("mlp.2", &mut b.down)] {
                    out.push(Part::new(format!("double_blocks.{i}.{s}_{part}"), l));
                }
            }
        }
        for (i, b) in self.single.iter_mut().enumerate() {
            for (part, l) in [("linear1", &mut b.linear1), ("linear2", &mut b.linear2)] {
                out.push(Part::new(format!("single_blocks.{i}.{part}"), l));
            }
        }
        out.push(Part::new("final_layer.linear", &mut self.final_linear));
        out
    }
}

/// A caption ready for the blocks: it does not depend on the noise level.
pub struct ChromaText {
    rows: CuBuf,
    words: usize,
}

impl LtxGpu<'_> {
    /// A transformer from its safetensors file.
    pub fn load_chroma(&self, path: &str) -> Result<Chroma> {
        let ix = SafeIndex::open_file(path)?;
        let c = Config::read(&ix)?;
        let p = f1::prefix_of(&ix);
        let outside = |stem: &str| self.f1_lin(&ix, &format!("{p}{stem}"), true);
        let inside = |stem: &str| self.f1_lin(&ix, &format!("{p}{stem}"), false);
        let norm = |stem: &str| -> Result<CuBuf> { self.f32(&host::norm_weight(&ix, p, stem)?) };
        let stream = |i: usize, s: &str| -> Result<Stream> {
            let b = format!("double_blocks.{i}");
            Ok(Stream {
                qkv: inside(&format!("{b}.{s}_attn.qkv"))?,
                q_norm: norm(&format!("{b}.{s}_attn.norm.query_norm"))?,
                k_norm: norm(&format!("{b}.{s}_attn.norm.key_norm"))?,
                proj: inside(&format!("{b}.{s}_attn.proj"))?,
                up: inside(&format!("{b}.{s}_mlp.0"))?,
                down: inside(&format!("{b}.{s}_mlp.2"))?,
            })
        };
        let g = "distilled_guidance_layer";
        let model = Chroma {
            config: c,
            img_in: outside("img_in")?,
            txt_in: outside("txt_in")?,
            in_proj: outside(&format!("{g}.in_proj"))?,
            layers: (0..c.approx_layers).map(|i| Ok([outside(&format!("{g}.layers.{i}.in_layer"))?, outside(&format!("{g}.layers.{i}.out_layer"))?])).collect::<Result<_>>()?,
            norms: (0..c.approx_layers).map(|i| norm(&format!("{g}.norms.{i}"))).collect::<Result<_>>()?,
            out_proj: outside(&format!("{g}.out_proj"))?,
            double: (0..c.double).map(|i| -> Result<[Stream; 2]> { Ok([stream(i, "img")?, stream(i, "txt")?]) }).collect::<Result<_>>()?,
            single: (0..c.single)
                .map(|i| -> Result<Single> {
                    let b = format!("single_blocks.{i}");
                    Ok(Single {
                        linear1: inside(&format!("{b}.linear1"))?,
                        linear2: inside(&format!("{b}.linear2"))?,
                        q_norm: norm(&format!("{b}.norm.query_norm"))?,
                        k_norm: norm(&format!("{b}.norm.key_norm"))?,
                    })
                })
                .collect::<Result<_>>()?,
            final_linear: outside("final_layer.linear")?,
        };
        self.sync()?;
        Ok(model)
    }

    /// The 344 modulation vectors, `[344][hidden]` f32, for a noise level and guidance scale.
    fn chroma_mods(&self, m: &Chroma, sigma: f32, guidance: f32) -> Result<CuBuf> {
        let d = m.config.approx_hidden;
        let total = MODS * d;
        let mut x = self.f1_mm(&self.f32(&approximator_input(sigma, guidance))?, MODS, &m.in_proj)?;
        for (layer, norm) in m.layers.iter().zip(&m.norms) {
            let h = self.alloc(total)?;
            self.mmdit_copy((&x, 0, d), (&h, 0, d), d, MODS)?;
            self.mmdit_rms(&h, 0, norm, &h, MODS, d, QK_EPS)?;
            let h = self.f1_mm(&h, MODS, &layer[0])?;
            self.f1_silu(&h, total)?;
            let h = self.f1_mm(&h, MODS, &layer[1])?;
            self.k("na_add", &[(&x, 0), (&h, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        }
        self.f1_mm(&x, MODS, &m.out_proj)
    }

    /// The caption's rows from the text encoder's states `[tokens][context]`, kept for every
    /// step of a picture.
    pub fn chroma_text(&self, m: &Chroma, context: &[f32]) -> Result<ChromaText> {
        let k = m.config.context;
        ensure!(!context.is_empty() && context.len() % k == 0, "the caption is not {k} wide");
        let words = context.len() / k;
        Ok(ChromaText { rows: self.f1_mm(&self.f32(context)?, words, &m.txt_in)?, words })
    }

    #[allow(clippy::too_many_arguments)]
    fn chroma_double(&self, c: &Config, i: usize, block: &[Stream; 2], (img, images): (&CuBuf, usize), (txt, words): (&CuBuf, usize), mods: &CuBuf, pe: &(CuBuf, CuBuf)) -> Result<()> {
        let (d, m, rows) = (c.hidden, c.mlp, words + images);
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        // caption rows go first in the joint attention
        let streams = [(txt, 1, 0, words), (img, 0, words, images)];
        for &(x, s, first, n) in &streams {
            let (st, r) = (&block[s], c.double_row(i, s));
            let h = self.f1_norm((x, 0), n, d, mods, [r, r + 1])?;
            let qkv = self.f1_mm(&h, n, &st.qkv)?;
            for (j, to) in [&q, &k, &v].into_iter().enumerate() {
                self.mmdit_copy((&qkv, j * d, 3 * d), (to, first * d, d), d, n)?;
            }
            self.mmdit_rms(&q, first * d, &st.q_norm, &q, n * c.heads, c.head, QK_EPS)?;
            self.mmdit_rms(&k, first * d, &st.k_norm, &k, n * c.heads, c.head, QK_EPS)?;
        }
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        for &(x, s, first, n) in streams.iter().rev() {
            let (st, r) = (&block[s], c.double_row(i, s));
            let mine = self.alloc(n * d)?;
            self.mmdit_copy((&attended, first * d, d), (&mine, 0, d), d, n)?;
            let o = self.f1_mm(&mine, n, &st.proj)?;
            self.f1_gated((x, 0), &o, n, d, mods, r + 2)?;
            let h = self.f1_norm((x, 0), n, d, mods, [r + 3, r + 4])?;
            let up = self.f1_mm(&h, n, &st.up)?;
            self.k("act_m", &[(&up, 0), (&up, 0)], &[(n * m) as u32, ACT_GELU_TANH], [blocks(n * m, 256), 1, 1], [256, 1, 1])?;
            let down = self.f1_mm(&up, n, &st.down)?;
            self.f1_gated((x, 0), &down, n, d, mods, r + 5)?;
        }
        Ok(())
    }

    fn chroma_single(&self, c: &Config, i: usize, b: &Single, x: &CuBuf, rows: usize, mods: &CuBuf, pe: &(CuBuf, CuBuf)) -> Result<()> {
        let (d, m) = (c.hidden, c.mlp);
        let (width, r) = (3 * d + m, c.single_row(i));
        let h = self.f1_norm((x, 0), rows, d, mods, [r, r + 1])?;
        let y = self.f1_mm(&h, rows, &b.linear1)?;
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        for (j, to) in [&q, &k, &v].into_iter().enumerate() {
            self.mmdit_copy((&y, j * d, width), (to, 0, d), d, rows)?;
        }
        self.mmdit_rms(&q, 0, &b.q_norm, &q, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rms(&k, 0, &b.k_norm, &k, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        let joined = self.alloc(rows * (d + m))?;
        self.mmdit_copy((&attended, 0, d), (&joined, 0, d + m), d, rows)?;
        let ff = self.alloc(rows * m)?;
        self.mmdit_copy((&y, 3 * d, width), (&ff, 0, m), m, rows)?;
        self.k("act_m", &[(&ff, 0), (&ff, 0)], &[(rows * m) as u32, ACT_GELU_TANH], [blocks(rows * m, 256), 1, 1], [256, 1, 1])?;
        self.mmdit_copy((&ff, 0, m), (&joined, d, d + m), m, rows)?;
        let o = self.f1_mm(&joined, rows, &b.linear2)?;
        self.f1_gated((x, 0), &o, rows, d, mods, r + 2)
    }

    /// The velocity of `latent` (`[channels][height][width]`, sides even) at noise level `sigma`,
    /// for a caption from [`LtxGpu::chroma_text`].
    #[allow(clippy::too_many_arguments)]
    pub fn chroma_step(&self, f: &Chroma, latent: &[f32], height: usize, width: usize, sigma: f32, guidance: f32, text: &ChromaText) -> Result<Vec<f32>> {
        let c = &f.config;
        ensure!(height % PATCH == 0 && width % PATCH == 0, "a latent of {height}x{width}: the sides must be even");
        ensure!(latent.len() == c.channels * height * width && !latent.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent.len(), c.channels);
        ensure!(c.head == AXES.iter().sum::<usize>(), "heads of {}", c.head);
        let (d, words) = (c.hidden, text.words);
        let images = height / PATCH * (width / PATCH);
        let rows = words + images;
        let mods = self.chroma_mods(f, sigma, guidance)?;

        let img = self.f1_mm(&self.f32(&f1::patches(latent, c.channels, height, width))?, images, &f.img_in)?;
        let txt = self.alloc(words * d)?;
        self.mmdit_copy((&text.rows, 0, d), (&txt, 0, d), d, words)?;
        let positions = [f1::text_positions(words), f1::picture_positions(height / PATCH, width / PATCH)].concat();
        let (cos, sin) = ojas_diffusion::mmdit::rope(&positions, &AXES, f1::THETA);
        let pe = (self.f32(&cos)?, self.f32(&sin)?);

        let blocks = f.double.len() + f.single.len();
        for (i, block) in f.double.iter().enumerate() {
            self.tick(i, blocks)?;
            self.chroma_double(c, i, block, (&img, images), (&txt, words), &mods, &pe)?;
        }
        let x = self.alloc(rows * d)?;
        self.mmdit_copy((&txt, 0, d), (&x, 0, d), d, words)?;
        self.mmdit_copy((&img, 0, d), (&x, words * d, d), d, images)?;
        for (i, block) in f.single.iter().enumerate() {
            self.tick(f.double.len() + i, blocks)?;
            self.chroma_single(c, i, block, &x, rows, &mods, &pe)?;
        }

        let r = c.final_row();
        let normed = self.f1_norm((&x, (words * d * 4) as u64), images, d, &mods, [r, r + 1])?;
        let out = self.f1_mm(&normed, images, &f.final_linear)?;
        let out = self.download(&out, images * f.final_linear.n)?;
        Ok(f1::unpatch(&out, c.channels, height, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (&x, &y)| (n + f64::from(x - y).powi(2), d + f64::from(y).powi(2)));
        (n / d).sqrt()
    }

    /// The device against the reference implementation on the tiny model of `tools/chroma/reference.py`
    /// (`OJAS_CHROMA_GOLDEN`): bf16 and E4M3 weights.
    #[test]
    #[ignore = "needs a CUDA device and OJAS_CHROMA_GOLDEN"]
    fn chroma_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_CHROMA_GOLDEN") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let mut wrong = Vec::new();
        for name in ["chroma", "chroma_fp8"] {
            let model = ltx.load_chroma(&format!("{dir}/{name}_model.safetensors")).unwrap();
            let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
            for case in 0..3 {
                let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
                let size = f("size");
                let text = ltx.chroma_text(&model, &f("context")).unwrap();
                let out = ltx.chroma_step(&model, &f("latent"), size[0] as usize, size[1] as usize, f("sigma")[0], f("guidance")[0], &text).unwrap();
                let e = rel_l2(&out, &f("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e}");
                if !(e < 5e-3) {
                    wrong.push(format!("{name} case {case}: {e}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
