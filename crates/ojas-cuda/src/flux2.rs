//! The FLUX.2 transformer (klein) on CUDA: double blocks that keep the caption and the
//! picture apart and attend over both, then single blocks over the two joined. BF16 weights
//! are held in f16. `ojas_diffusion::flux2` is the CPU reference, operation for operation.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::flux2::{self as host, Config, NORM_EPS, QK_EPS, TIME};
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_formats::gguf::Gguf;

use crate::adapt::Part;
use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::qwen35::blocks;
use crate::CuBuf;

/// One stream of a double block.
struct Stream {
    qkv: GpuLin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    proj: GpuLin,
    up: GpuLin,
    down: GpuLin,
}

struct Single {
    linear1: GpuLin,
    linear2: GpuLin,
    q_norm: CuBuf,
    k_norm: CuBuf,
}

pub struct Flux2 {
    pub config: Config,
    img_in: Dense,
    txt_in: GpuLin,
    time: [GpuLin; 2],
    double_mod: [GpuLin; 2],
    single_mod: GpuLin,
    /// `[picture, caption]` of each double block.
    double: Vec<[Stream; 2]>,
    single: Vec<Single>,
    final_mod: GpuLin,
    final_linear: Dense,
}

impl Flux2 {
    /// Every matrix by its weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        let mut out: Vec<Part> = Vec::new();
        out.push(Part::new("img_in", &mut self.img_in));
        out.push(Part::new("txt_in", &mut self.txt_in));
        for (name, l) in ["time_in.in_layer", "time_in.out_layer"].into_iter().zip(&mut self.time) {
            out.push(Part::new(name, l));
        }
        for (name, l) in ["double_stream_modulation_img.lin", "double_stream_modulation_txt.lin"].into_iter().zip(&mut self.double_mod) {
            out.push(Part::new(name, l));
        }
        out.push(Part::new("single_stream_modulation.lin", &mut self.single_mod));
        for (i, pair) in self.double.iter_mut().enumerate() {
            for (s, b) in ["img", "txt"].into_iter().zip(pair) {
                for (part, l) in [("attn.qkv", &mut b.qkv), ("attn.proj", &mut b.proj), ("mlp.0", &mut b.up), ("mlp.2", &mut b.down)] {
                    out.push(Part::new(format!("double_blocks.{i}.{s}_{part}"), l));
                }
            }
        }
        for (i, b) in self.single.iter_mut().enumerate() {
            out.push(Part::new(format!("single_blocks.{i}.linear1"), &mut b.linear1));
            out.push(Part::new(format!("single_blocks.{i}.linear2"), &mut b.linear2));
        }
        out.push(Part::new("final_layer.adaLN_modulation.1", &mut self.final_mod));
        out.push(Part::new("final_layer.linear", &mut self.final_linear));
        out
    }
}

/// A caption ready for the blocks: it does not depend on the noise level.
pub struct Flux2Text {
    rows: CuBuf,
    words: usize,
}

impl LtxGpu<'_> {
    /// Everything the model needs, from its safetensors file opened with
    /// `model.diffusion_model.` stripped.
    pub fn load_flux2(&self, g: &mut Gguf) -> Result<Flux2> {
        let c = Config::from_weights(g)?;
        ensure!(c.head == 64 || c.head == 128, "no attention kernel for heads of {}", c.head);
        let norm = |g: &mut Gguf, n: String| -> Result<CuBuf> { self.f32(&g.read_f32(&n)?) };
        let stream = |g: &mut Gguf, i: usize, s: &str| -> Result<Stream> {
            let p = format!("double_blocks.{i}.{s}");
            Ok(Stream {
                qkv: self.lin(g, &format!("{p}_attn.qkv"))?,
                q_norm: norm(g, format!("{p}_attn.norm.query_norm.scale"))?,
                k_norm: norm(g, format!("{p}_attn.norm.key_norm.scale"))?,
                proj: self.lin(g, &format!("{p}_attn.proj"))?,
                up: self.lin(g, &format!("{p}_mlp.0"))?,
                down: self.lin(g, &format!("{p}_mlp.2"))?,
            })
        };
        let double = (0..c.double)
            .map(|i| Ok([stream(g, i, "img")?, stream(g, i, "txt")?]))
            .enumerate()
            .map(|(i, b): (usize, Result<_>)| b.with_context(|| format!("loading double block {i}")))
            .collect::<Result<_>>()?;
        let single = (0..c.single)
            .map(|i| {
                let p = format!("single_blocks.{i}");
                Ok(Single {
                    linear1: self.lin(g, &format!("{p}.linear1"))?,
                    linear2: self.lin(g, &format!("{p}.linear2"))?,
                    q_norm: norm(g, format!("{p}.norm.query_norm.scale"))?,
                    k_norm: norm(g, format!("{p}.norm.key_norm.scale"))?,
                })
            })
            .collect::<Result<_>>()?;
        let model = Flux2 {
            config: c,
            img_in: self.mmdit_dense(g, "img_in")?,
            txt_in: self.lin(g, "txt_in")?,
            time: [self.lin(g, "time_in.in_layer")?, self.lin(g, "time_in.out_layer")?],
            double_mod: [self.lin(g, "double_stream_modulation_img.lin")?, self.lin(g, "double_stream_modulation_txt.lin")?],
            single_mod: self.lin(g, "single_stream_modulation.lin")?,
            double,
            single,
            final_mod: self.lin(g, "final_layer.adaLN_modulation.1")?,
            final_linear: self.mmdit_dense(g, "final_layer.linear")?,
        };
        self.sync()?;
        Ok(model)
    }

    /// The caption's rows from the text encoder's states `[tokens][context]`, to be kept for
    /// every step of a picture.
    pub fn flux2_text(&self, f: &Flux2, context: &[f32]) -> Result<Flux2Text> {
        let k = f.config.context;
        ensure!(!context.is_empty() && context.len() % k == 0, "the caption is not {k} wide");
        let words = context.len() / k;
        let rows = self.mmdit_mm((&self.f32(context)?, 0), &f.txt_in, words)?;
        Ok(Flux2Text { rows, words })
    }

    /// `layernorm(x) * (1 + scale) + shift`, `x` starting `at` values into its buffer.
    fn flux2_norm(&self, x: &CuBuf, at: usize, scale: &[f32], shift: &[f32], rows: usize) -> Result<CuBuf> {
        let d = scale.len();
        let out = self.alloc(rows * d)?;
        let (scale, shift) = (self.f32(scale)?, self.f32(shift)?);
        self.k("dit_norm_adaln", &[(x, at as u64 * 4), (&scale, 0), (&shift, 0), (&out, 0)], &[d as u32, rows as u32, NORM_EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// One double block on the caption and the picture in place. The modulations are shift,
    /// scale and gate, twice over.
    #[allow(clippy::too_many_arguments)]
    fn flux2_double(&self, c: &Config, block: &[Stream; 2], img: &CuBuf, txt: &CuBuf, images: usize, words: usize, pe: &(CuBuf, CuBuf), img_mod: &[f32], txt_mod: &[f32]) -> Result<()> {
        let (d, m, rows) = (c.hidden, c.mlp, words + images);
        let part = |m: &'_ [f32], i: usize| m[i * d..(i + 1) * d].to_vec();
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        // caption rows go first in the joint attention
        let streams = [(txt, &block[1], txt_mod, 0, words), (img, &block[0], img_mod, words, images)];
        for &(x, s, modulation, first, n) in &streams {
            let h = self.flux2_norm(x, 0, &part(modulation, 1), &part(modulation, 0), n)?;
            let qkv = self.mmdit_mm((&h, 0), &s.qkv, n)?;
            for (i, to) in [&q, &k, &v].into_iter().enumerate() {
                self.mmdit_copy((&qkv, i * d, 3 * d), (to, first * d, d), d, n)?;
            }
            self.mmdit_rms(&q, first * d, &s.q_norm, &q, n * c.heads, c.head, QK_EPS)?;
            self.mmdit_rms(&k, first * d, &s.k_norm, &k, n * c.heads, c.head, QK_EPS)?;
        }
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        for &(x, s, modulation, first, n) in streams.iter().rev() {
            let o = self.mmdit_mm((&attended, (first * d * 4) as u64), &s.proj, n)?;
            self.addcmul(x, &o, &part(modulation, 2), d, n, n)?;
            let h = self.flux2_norm(x, 0, &part(modulation, 4), &part(modulation, 3), n)?;
            let up = self.mmdit_mm((&h, 0), &s.up, n)?;
            let gated = self.alloc(n * m)?;
            self.mmdit_gate((&up, 0, 2 * m), (&gated, 0, m), m, n)?;
            let down = self.mmdit_mm((&gated, 0), &s.down, n)?;
            self.addcmul(x, &down, &part(modulation, 5), d, n, n)?;
        }
        Ok(())
    }

    /// One single block on the joined rows in place; `modulation` is shift, scale, gate.
    fn flux2_single(&self, c: &Config, b: &Single, x: &CuBuf, rows: usize, pe: &(CuBuf, CuBuf), modulation: &[f32]) -> Result<()> {
        let (d, m) = (c.hidden, c.mlp);
        let (shift, rest) = modulation.split_at(d);
        let (scale, gate) = rest.split_at(d);
        let width = 3 * d + 2 * m;
        let h = self.flux2_norm(x, 0, scale, shift, rows)?;
        let y = self.mmdit_mm((&h, 0), &b.linear1, rows)?;
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        for (i, to) in [&q, &k, &v].into_iter().enumerate() {
            self.mmdit_copy((&y, i * d, width), (to, 0, d), d, rows)?;
        }
        self.mmdit_rms(&q, 0, &b.q_norm, &q, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rms(&k, 0, &b.k_norm, &k, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        // the attention and the gated feed-forward side by side into the second projection
        let joined = self.alloc(rows * (d + m))?;
        self.mmdit_copy((&attended, 0, d), (&joined, 0, d + m), d, rows)?;
        self.mmdit_gate((&y, 3 * d, width), (&joined, d, d + m), m, rows)?;
        let o = self.mmdit_mm((&joined, 0), &b.linear2, rows)?;
        self.addcmul(x, &o, gate, d, rows, rows)
    }

    /// The velocity of `latent` (`[channels][height][width]`) at noise level `sigma`, for a
    /// caption from [`LtxGpu::flux2_text`].
    pub fn flux2_step(&self, f: &Flux2, latent: &[f32], height: usize, width: usize, sigma: f32, text: &Flux2Text) -> Result<Vec<f32>> {
        let c = &f.config;
        ensure!(latent.len() == c.channels * height * width && !latent.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent.len(), c.channels);
        let (d, images, words) = (c.hidden, height * width, text.words);
        let rows = words + images;

        // silu of the embedded noise level, which every modulation is made from
        let silu = |v: CuBuf| -> Result<CuBuf> {
            self.k("dit_add_silu", &[(&v, 0), (&v, 0), (&v, 0)], &[0, d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
            Ok(v)
        };
        let embedded = self.f32(&timestep_embedding(sigma * 1000.0, TIME))?;
        let h = silu(self.mmdit_mm((&embedded, 0), &f.time[0], 1)?)?;
        let condition = silu(self.mmdit_mm((&h, 0), &f.time[1], 1)?)?;
        let modulation = |l: &GpuLin| -> Result<Vec<f32>> { self.download(&self.mmdit_mm((&condition, 0), l, 1)?, l.w.n) };
        let (img_mod, txt_mod) = (modulation(&f.double_mod[0])?, modulation(&f.double_mod[1])?);
        let single_mod = modulation(&f.single_mod)?;
        let last = modulation(&f.final_mod)?;

        let img = self.dense(&self.f32(&host::tokens(latent, c.channels))?, &f.img_in, images)?;
        let txt = self.alloc(words * d)?;
        self.mmdit_copy((&text.rows, 0, d), (&txt, 0, d), d, words)?;
        let positions = [host::text_positions(words), host::picture_positions(height, width)].concat();
        let (cos, sin) = c.rope(&positions);
        let pe = (self.f32(&cos)?, self.f32(&sin)?);

        let blocks = f.double.len() + f.single.len();
        for (i, block) in f.double.iter().enumerate() {
            self.tick(i, blocks)?;
            self.flux2_double(c, block, &img, &txt, images, words, &pe, &img_mod, &txt_mod)?;
        }
        let x = self.alloc(rows * d)?;
        self.mmdit_copy((&txt, 0, d), (&x, 0, d), d, words)?;
        self.mmdit_copy((&img, 0, d), (&x, words * d, d), d, images)?;
        for (i, block) in f.single.iter().enumerate() {
            self.tick(f.double.len() + i, blocks)?;
            self.flux2_single(c, block, &x, rows, &pe, &single_mod)?;
        }

        // shift before scale here
        let (shift, scale) = last.split_at(d);
        let normed = self.flux2_norm(&x, words * d, scale, shift, images)?;
        let out = self.download(&self.dense(&normed, &f.final_linear, images)?, images * f.final_linear.n)?;
        Ok(host::latent(&out, f.final_linear.n))
    }
}
