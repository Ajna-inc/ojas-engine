//! The FLUX.1 transformer (dev and schnell) on CUDA: double blocks that keep the caption and
//! the picture apart and attend over both, then single blocks over the two joined, every
//! block modulated from the noise level, the pooled caption and, in dev, the guidance scale.
//! `ojas_diffusion::flux1` is the CPU reference, operation for operation.
//!
//! Weights stay as the file has them, F16 or `F8_E4M3` (a 12B model in fp8 takes 12 GB; in
//! f16 it would not fit beside the text encoder on a 24 GB card). An fp8 weight is widened to
//! f16 times its scale just before the product that reads it. BF16 and F32 weights are held
//! as f16. The residual stream and every activation between products is f32; a product's
//! sums are f32 outside the blocks and f16 inside them (`OJAS_GEMM_EXACT=1` makes all f32).

use anyhow::{ensure, Context, Result};
use ojas_diffusion::flux1::{self as host, Config, AXES, NORM_EPS, PATCH, QK_EPS, TIME};
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_formats::safetensors::SafeIndex;

use crate::adapt::{Adapted, Beside, Part};
use crate::ltx::LtxGpu;
use crate::qwen35::blocks;
use crate::CuBuf;

const ACT_GELU_TANH: u32 = 1;

pub(crate) enum Held {
    F16(CuBuf),
    E4m3 { bytes: CuBuf, scale: f32 },
}

/// A `[n][k]` product and its bias.
pub(crate) struct Lin {
    w: Held,
    bias: CuBuf,
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// The product keeps its sums in f32.
    exact: bool,
    /// Adapters beside the weight (see `crate::adapt`).
    lora: Vec<Beside>,
}

impl Adapted for Lin {
    fn slots(&mut self) -> &mut Vec<Beside> {
        &mut self.lora
    }
    fn size(&self) -> (usize, usize, usize) {
        (self.n, self.k, self.k)
    }
}

struct Stream {
    modulation: Lin,
    qkv: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    proj: Lin,
    up: Lin,
    down: Lin,
}

struct Single {
    modulation: Lin,
    linear1: Lin,
    linear2: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
}

pub struct Flux1 {
    pub config: Config,
    img_in: Lin,
    txt_in: Lin,
    time: [Lin; 2],
    guidance: Option<[Lin; 2]>,
    vector: [Lin; 2],
    /// `[picture, caption]` of each double block.
    double: Vec<[Stream; 2]>,
    single: Vec<Single>,
    final_mod: Lin,
    final_linear: Lin,
}

impl Flux1 {
    /// Every matrix by its weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        let mut out: Vec<Part> = vec![Part::new("img_in", &mut self.img_in), Part::new("txt_in", &mut self.txt_in)];
        for (name, l) in ["time_in.in_layer", "time_in.out_layer"].into_iter().zip(&mut self.time) {
            out.push(Part::new(name, l));
        }
        if let Some(g) = &mut self.guidance {
            for (name, l) in ["guidance_in.in_layer", "guidance_in.out_layer"].into_iter().zip(g) {
                out.push(Part::new(name, l));
            }
        }
        for (name, l) in ["vector_in.in_layer", "vector_in.out_layer"].into_iter().zip(&mut self.vector) {
            out.push(Part::new(name, l));
        }
        for (i, pair) in self.double.iter_mut().enumerate() {
            for (s, b) in ["img", "txt"].into_iter().zip(pair) {
                for (part, l) in [("mod.lin", &mut b.modulation), ("attn.qkv", &mut b.qkv), ("attn.proj", &mut b.proj), ("mlp.0", &mut b.up), ("mlp.2", &mut b.down)] {
                    out.push(Part::new(format!("double_blocks.{i}.{s}_{part}"), l));
                }
            }
        }
        for (i, b) in self.single.iter_mut().enumerate() {
            for (part, l) in [("modulation.lin", &mut b.modulation), ("linear1", &mut b.linear1), ("linear2", &mut b.linear2)] {
                out.push(Part::new(format!("single_blocks.{i}.{part}"), l));
            }
        }
        out.push(Part::new("final_layer.adaLN_modulation.1", &mut self.final_mod));
        out.push(Part::new("final_layer.linear", &mut self.final_linear));
        out
    }
}

/// A caption ready for the blocks: it does not depend on the noise level.
pub struct Flux1Text {
    rows: CuBuf,
    words: usize,
}

impl LtxGpu<'_> {
    pub(crate) fn f1_lin(&self, ix: &SafeIndex, stem: &str, exact: bool) -> Result<Lin> {
        let name = format!("{stem}.weight");
        let &[n, k] = ix.shape(&name)? else { anyhow::bail!("{name} is not a matrix") };
        ensure!(n % 4 == 0 && k % 32 == 0, "{name} is {n}x{k}");
        let w = match ix.dtype(&name)? {
            "F8_E4M3" => Held::E4m3 { bytes: self.gpu.upload_bytes(&ix.read_raw(&name)?)?, scale: ojas_diffusion::wan::weight_scale(ix, stem)? },
            "F16" => Held::F16(self.gpu.upload_bytes(&ix.read_raw(&name)?)?),
            _ => Held::F16(self.gpu.upload_bytes(&host::read(ix, &name)?.into_iter().flat_map(|v| half::f16::from_f32(v).to_le_bytes()).collect::<Vec<u8>>())?),
        };
        let bias = host::read(ix, &format!("{stem}.bias"))?;
        ensure!(bias.len() == n, "{stem}.bias holds {} values for {n} rows", bias.len());
        Ok(Lin { w, bias: self.f32(&bias)?, n, k, exact: exact || crate::conv::exact_sums(), lora: vec![] })
    }

    /// A transformer from its safetensors file.
    pub fn load_flux1(&self, path: &str) -> Result<Flux1> {
        let ix = SafeIndex::open_file(path)?;
        let c = Config::read(&ix)?;
        let p = host::prefix_of(&ix);
        // the products outside the blocks are shared by every token or every block: f32 sums
        let outside = |stem: &str| self.f1_lin(&ix, &format!("{p}{stem}"), true);
        let inside = |stem: &str| self.f1_lin(&ix, &format!("{p}{stem}"), false);
        let norm = |stem: &str| -> Result<CuBuf> { self.f32(&host::read(&ix, &format!("{p}{stem}"))?) };
        let stream = |i: usize, s: &str| -> Result<Stream> {
            let b = format!("double_blocks.{i}");
            Ok(Stream {
                modulation: inside(&format!("{b}.{s}_mod.lin"))?,
                qkv: inside(&format!("{b}.{s}_attn.qkv"))?,
                q_norm: norm(&format!("{b}.{s}_attn.norm.query_norm.scale"))?,
                k_norm: norm(&format!("{b}.{s}_attn.norm.key_norm.scale"))?,
                proj: inside(&format!("{b}.{s}_attn.proj"))?,
                up: inside(&format!("{b}.{s}_mlp.0"))?,
                down: inside(&format!("{b}.{s}_mlp.2"))?,
            })
        };
        let model = Flux1 {
            config: c,
            img_in: outside("img_in")?,
            txt_in: outside("txt_in")?,
            time: [outside("time_in.in_layer")?, outside("time_in.out_layer")?],
            guidance: if c.guidance { Some([outside("guidance_in.in_layer")?, outside("guidance_in.out_layer")?]) } else { None },
            vector: [outside("vector_in.in_layer")?, outside("vector_in.out_layer")?],
            double: (0..c.double).map(|i| -> Result<[Stream; 2]> { Ok([stream(i, "img")?, stream(i, "txt")?]) }).enumerate().map(|(i, b)| b.with_context(|| format!("loading double block {i}"))).collect::<Result<_>>()?,
            single: (0..c.single)
                .map(|i| -> Result<Single> {
                    let b = format!("single_blocks.{i}");
                    Ok(Single {
                        modulation: inside(&format!("{b}.modulation.lin"))?,
                        linear1: inside(&format!("{b}.linear1"))?,
                        linear2: inside(&format!("{b}.linear2"))?,
                        q_norm: norm(&format!("{b}.norm.query_norm.scale"))?,
                        k_norm: norm(&format!("{b}.norm.key_norm.scale"))?,
                    })
                })
                .enumerate()
                .map(|(i, b)| b.with_context(|| format!("loading single block {i}")))
                .collect::<Result<_>>()?,
            final_mod: outside("final_layer.adaLN_modulation.1")?,
            final_linear: outside("final_layer.linear")?,
        };
        self.sync()?;
        Ok(model)
    }

    /// `x[rows][k] · Wᵀ + bias`, `x` f32 from its start.
    pub(crate) fn f1_mm(&self, x: &CuBuf, rows: usize, l: &Lin) -> Result<CuBuf> {
        let (n, k) = (l.n, l.k);
        let xh = self.alloc((rows * k).div_ceil(2))?;
        self.k("copy_f32_half", &[(x, 0), (&xh, 0)], &[(rows * k) as u32], [blocks(rows * k, 256), 1, 1], [256, 1, 1])?;
        let unpacked;
        let w = match &l.w {
            Held::F16(w) => w,
            Held::E4m3 { bytes, scale } => {
                let total = n * k;
                unpacked = self.alloc(total / 2)?;
                self.k("wan_unpack_e4m3", &[(bytes, 0), (&unpacked, 0)], &[scale.to_bits(), total as u32], [blocks(total / 4, 256), 1, 1], [256, 1, 1])?;
                &unpacked
            }
        };
        let y = self.alloc(rows * n)?;
        crate::conv::matmul_half_summed(self.gpu, &xh, w, &y, Some(&l.bias), rows, n, k, l.exact)?;
        self.lora_add(&l.lora, (x, 0), (&y, n), k, rows)?;
        Ok(y)
    }

    pub(crate) fn f1_silu(&self, v: &CuBuf, len: usize) -> Result<()> {
        self.k("dit_add_silu", &[(v, 0), (v, 0), (v, 0)], &[0, len as u32], [blocks(len, 256), 1, 1], [256, 1, 1])
    }

    /// `layernorm(x) * (1 + scale) + shift` of `rows` rows of `d` from byte `at` of `x`, with
    /// shift and scale the parts `[shift, scale]` of the modulation `m`.
    pub(crate) fn f1_norm(&self, (x, at): (&CuBuf, u64), rows: usize, d: usize, m: &CuBuf, [shift, scale]: [usize; 2]) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        let part = |i: usize| (i * d * 4) as u64;
        self.k("dit_norm_adaln", &[(x, at), (m, part(scale)), (m, part(shift)), (&out, 0)], &[d as u32, rows as u32, NORM_EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// `x += y * gate` for the rows from byte `at` of `x`, the gate being part `gate` of `m`.
    pub(crate) fn f1_gated(&self, (x, at): (&CuBuf, u64), y: &CuBuf, rows: usize, d: usize, m: &CuBuf, gate: usize) -> Result<()> {
        let total = rows * d;
        self.k("dit_addcmul", &[(x, at), (y, 0), (m, (gate * d * 4) as u64)], &[d as u32, rows as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// `silu(vec)`: the noise level, the pooled caption and the guidance, embedded and added.
    fn f1_condition(&self, f: &Flux1, sigma: f32, guidance: Option<f32>, pooled: &[f32]) -> Result<CuBuf> {
        let d = f.config.hidden;
        ensure!(pooled.len() == f.config.pooled, "a pooled vector of {} values, {} wanted", pooled.len(), f.config.pooled);
        let embed = |l: &[Lin; 2], x: &[f32]| -> Result<CuBuf> {
            let h = self.f1_mm(&self.f32(x)?, 1, &l[0])?;
            self.f1_silu(&h, d)?;
            self.f1_mm(&h, 1, &l[1])
        };
        let vec = embed(&f.time, &timestep_embedding(sigma * 1000.0, TIME))?;
        match (&f.guidance, guidance) {
            (Some(l), Some(g)) => {
                let g = embed(l, &timestep_embedding(g * 1000.0, TIME))?;
                self.k("na_add", &[(&vec, 0), (&g, 0)], &[d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
            }
            (Some(_), None) => anyhow::bail!("this is a guidance-distilled model (dev): it needs a guidance scale"),
            (None, _) => {}
        }
        let p = embed(&f.vector, pooled)?;
        self.k("na_add", &[(&vec, 0), (&p, 0)], &[d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
        self.f1_silu(&vec, d)?;
        Ok(vec)
    }

    /// The caption's rows from the text encoder's states `[tokens][context]`, kept for every
    /// step of a picture.
    pub fn flux1_text(&self, f: &Flux1, context: &[f32]) -> Result<Flux1Text> {
        let k = f.config.context;
        ensure!(!context.is_empty() && context.len() % k == 0, "the caption is not {k} wide");
        let words = context.len() / k;
        Ok(Flux1Text { rows: self.f1_mm(&self.f32(context)?, words, &f.txt_in)?, words })
    }

    /// One double block on the caption and the picture in place.
    #[allow(clippy::too_many_arguments)]
    fn f1_double(&self, c: &Config, block: &[Stream; 2], (img, images): (&CuBuf, usize), (txt, words): (&CuBuf, usize), vec: &CuBuf, pe: &(CuBuf, CuBuf)) -> Result<()> {
        let (d, m, rows) = (c.hidden, c.mlp, words + images);
        // shift, scale, gate of the attention, then of the feed-forward
        let mods = [self.f1_mm(vec, 1, &block[0].modulation)?, self.f1_mm(vec, 1, &block[1].modulation)?];
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        // caption rows go first in the joint attention
        let streams = [(txt, 1, 0, words), (img, 0, words, images)];
        for &(x, s, first, n) in &streams {
            let st = &block[s];
            let h = self.f1_norm((x, 0), n, d, &mods[s], [0, 1])?;
            let qkv = self.f1_mm(&h, n, &st.qkv)?;
            for (i, to) in [&q, &k, &v].into_iter().enumerate() {
                self.mmdit_copy((&qkv, i * d, 3 * d), (to, first * d, d), d, n)?;
            }
            self.mmdit_rms(&q, first * d, &st.q_norm, &q, n * c.heads, c.head, QK_EPS)?;
            self.mmdit_rms(&k, first * d, &st.k_norm, &k, n * c.heads, c.head, QK_EPS)?;
        }
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        for &(x, s, first, n) in streams.iter().rev() {
            let st = &block[s];
            let mine = self.alloc(n * d)?;
            self.mmdit_copy((&attended, first * d, d), (&mine, 0, d), d, n)?;
            let o = self.f1_mm(&mine, n, &st.proj)?;
            self.f1_gated((x, 0), &o, n, d, &mods[s], 2)?;
            let h = self.f1_norm((x, 0), n, d, &mods[s], [3, 4])?;
            let up = self.f1_mm(&h, n, &st.up)?;
            self.k("act_m", &[(&up, 0), (&up, 0)], &[(n * m) as u32, ACT_GELU_TANH], [blocks(n * m, 256), 1, 1], [256, 1, 1])?;
            let down = self.f1_mm(&up, n, &st.down)?;
            self.f1_gated((x, 0), &down, n, d, &mods[s], 5)?;
        }
        Ok(())
    }

    /// One single block on the joined rows in place.
    fn f1_single(&self, c: &Config, b: &Single, x: &CuBuf, rows: usize, vec: &CuBuf, pe: &(CuBuf, CuBuf)) -> Result<()> {
        let (d, m) = (c.hidden, c.mlp);
        let width = 3 * d + m;
        let modulation = self.f1_mm(vec, 1, &b.modulation)?;
        let h = self.f1_norm((x, 0), rows, d, &modulation, [0, 1])?;
        let y = self.f1_mm(&h, rows, &b.linear1)?;
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        for (i, to) in [&q, &k, &v].into_iter().enumerate() {
            self.mmdit_copy((&y, i * d, width), (to, 0, d), d, rows)?;
        }
        self.mmdit_rms(&q, 0, &b.q_norm, &q, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rms(&k, 0, &b.k_norm, &k, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        // the attention and the activated feed-forward side by side into the second projection
        let joined = self.alloc(rows * (d + m))?;
        self.mmdit_copy((&attended, 0, d), (&joined, 0, d + m), d, rows)?;
        let ff = self.alloc(rows * m)?;
        self.mmdit_copy((&y, 3 * d, width), (&ff, 0, m), m, rows)?;
        self.k("act_m", &[(&ff, 0), (&ff, 0)], &[(rows * m) as u32, ACT_GELU_TANH], [blocks(rows * m, 256), 1, 1], [256, 1, 1])?;
        self.mmdit_copy((&ff, 0, m), (&joined, d, d + m), m, rows)?;
        let o = self.f1_mm(&joined, rows, &b.linear2)?;
        self.f1_gated((x, 0), &o, rows, d, &modulation, 2)
    }

    /// The velocity of `latent` (`[channels][height][width]`, sides even) at noise level
    /// `sigma`, for a caption from [`LtxGpu::flux1_text`].
    #[allow(clippy::too_many_arguments)]
    pub fn flux1_step(&self, f: &Flux1, latent: &[f32], height: usize, width: usize, sigma: f32, guidance: Option<f32>, pooled: &[f32], text: &Flux1Text) -> Result<Vec<f32>> {
        let c = &f.config;
        ensure!(height % PATCH == 0 && width % PATCH == 0, "a latent of {height}x{width}: the sides must be even");
        ensure!(latent.len() == c.channels * height * width && !latent.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent.len(), c.channels);
        ensure!(c.head == AXES.iter().sum::<usize>(), "heads of {}", c.head);
        let (d, words) = (c.hidden, text.words);
        let images = height / PATCH * (width / PATCH);
        let rows = words + images;
        let vec = self.f1_condition(f, sigma, guidance, pooled)?;

        let img = self.f1_mm(&self.f32(&host::patches(latent, c.channels, height, width))?, images, &f.img_in)?;
        let txt = self.alloc(words * d)?;
        self.mmdit_copy((&text.rows, 0, d), (&txt, 0, d), d, words)?;
        let positions = [host::text_positions(words), host::picture_positions(height / PATCH, width / PATCH)].concat();
        let (cos, sin) = c.rope(&positions);
        let pe = (self.f32(&cos)?, self.f32(&sin)?);

        let blocks = f.double.len() + f.single.len();
        for (i, block) in f.double.iter().enumerate() {
            self.tick(i, blocks)?;
            self.f1_double(c, block, (&img, images), (&txt, words), &vec, &pe)?;
        }
        let x = self.alloc(rows * d)?;
        self.mmdit_copy((&txt, 0, d), (&x, 0, d), d, words)?;
        self.mmdit_copy((&img, 0, d), (&x, words * d, d), d, images)?;
        for (i, block) in f.single.iter().enumerate() {
            self.tick(f.double.len() + i, blocks)?;
            self.f1_single(c, block, &x, rows, &vec, &pe)?;
        }

        let last = self.f1_mm(&vec, 1, &f.final_mod)?;
        let normed = self.f1_norm((&x, (words * d * 4) as u64), images, d, &last, [0, 1])?;
        let out = self.f1_mm(&normed, images, &f.final_linear)?;
        let out = self.download(&out, images * f.final_linear.n)?;
        Ok(host::unpatch(&out, c.channels, height, width))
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

    /// The device against the reference implementation on the tiny models of `tools/flux1/reference.py`
    /// (`OJAS_FLUX1_GOLDEN`): bf16 and E4M3 weights, dev and schnell.
    #[test]
    #[ignore = "needs a CUDA device and OJAS_FLUX1_GOLDEN"]
    fn flux1_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_FLUX1_GOLDEN") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let mut wrong = Vec::new();
        for name in ["flux1_dev", "flux1_dev_fp8", "flux1_schnell", "flux1_schnell_fp8"] {
            let model = ltx.load_flux1(&format!("{dir}/{name}_model.safetensors")).unwrap();
            let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
            for case in 0..2 {
                let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
                let size = f("size");
                let guidance = model.config.guidance.then(|| f("guidance")[0]);
                let text = ltx.flux1_text(&model, &f("context")).unwrap();
                let out = ltx.flux1_step(&model, &f("latent"), size[0] as usize, size[1] as usize, f("sigma")[0], guidance, &f("pooled"), &text).unwrap();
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
