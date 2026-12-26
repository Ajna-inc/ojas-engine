//! The MOSS-Image transformer on CUDA: a text adapter of two blocks, then one stream of blocks
//! over the picture's tokens and the caption's, all modulated by one linear layer's rows.
//! Int8 matrices stay int8; the BF16 ones are held in f16. `ojas_diffusion::moss` is the CPU
//! reference, operation for operation.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::moss::{self as host, Config, EPS, HEAD, TIME};
use ojas_formats::gguf::Gguf;

use crate::adapt::Part;
use crate::ltx::{GpuLin, LtxGpu};
use crate::qwen35::blocks;
use crate::CuBuf;

enum Qkv {
    Joined(GpuLin),
    Split { q: GpuLin, k: GpuLin, v: GpuLin },
}

struct Core {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    q_norm: CuBuf,
    k_norm: CuBuf,
    qkv: Qkv,
    out: GpuLin,
}

struct Block {
    core: Core,
    up_gate: GpuLin,
    down: GpuLin,
}

struct TextBlock {
    core: Core,
    /// The norms' weights, on the device (the adapter's norms have no modulation).
    norm1: CuBuf,
    norm2: CuBuf,
    gate: GpuLin,
    up: GpuLin,
    down: GpuLin,
}

pub struct Moss {
    pub config: Config,
    video_embedder: GpuLin,
    text_proj: GpuLin,
    text_blocks: Vec<TextBlock>,
    time: [GpuLin; 2],
    modulation: GpuLin,
    layers: Vec<Block>,
    final_norm: Vec<f32>,
    final_linear: GpuLin,
    head_modulation: GpuLin,
}

impl Core {
    fn parts<'m>(&'m mut self, p: &str, text: bool, out: &mut Vec<Part<'m>>) {
        match &mut self.qkv {
            Qkv::Joined(l) => out.push(Part::new(if text { format!("{p}.qkv") } else { format!("{p}.proj.qkv") }, l)),
            Qkv::Split { q, k, v } => {
                for (n, l) in [("q", q), ("k", k), ("v", v)] {
                    out.push(Part::new(format!("{p}.proj.{n}"), l));
                }
            }
        }
        out.push(Part::new(if text { format!("{p}.proj") } else { format!("{p}.proj.o") }, &mut self.out));
    }
}

impl Moss {
    /// Every matrix by its weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        let mut out: Vec<Part> = vec![Part::new("video_embedder", &mut self.video_embedder), Part::new("text_embedder.proj", &mut self.text_proj)];
        for (name, l) in ["time_embedding.0", "time_embedding.2"].into_iter().zip(&mut self.time) {
            out.push(Part::new(name, l));
        }
        out.push(Part::new("shared_block_modulation", &mut self.modulation));
        out.push(Part::new("video_head_modulation", &mut self.head_modulation));
        out.push(Part::new("final_linear_video", &mut self.final_linear));
        for (i, b) in self.text_blocks.iter_mut().enumerate() {
            let p = format!("text_embedder.blocks.{i}");
            b.core.parts(&p, true, &mut out);
            for (n, l) in [("ffn_gate", &mut b.gate), ("ffn_up", &mut b.up), ("ffn_down", &mut b.down)] {
                out.push(Part::new(format!("{p}.{n}"), l));
            }
        }
        for (i, b) in self.layers.iter_mut().enumerate() {
            let p = format!("layers.{i}");
            b.core.parts(&p, false, &mut out);
            out.push(Part::new(format!("{p}.proj.ffn_up_gate"), &mut b.up_gate));
            out.push(Part::new(format!("{p}.proj.ffn_down"), &mut b.down));
        }
        out
    }
}

/// A caption ready for the blocks: it does not depend on the noise level or the picture.
pub struct MossText {
    rows: CuBuf,
    words: usize,
}

/// `w * (1 + scale) - 1`: with a shift, `rms(x) * w * (1 + scale) + shift` is the one pass
/// `rms(x) * (1 + folded) + shift`.
fn folded(w: &[f32], scale: &[f32]) -> Vec<f32> {
    w.iter().zip(scale).map(|(w, s)| w * (1.0 + s) - 1.0).collect()
}

impl LtxGpu<'_> {
    fn moss_core(&self, g: &mut Gguf, c: &Config, p: &str, text: bool) -> Result<Core> {
        let vector = |g: &mut Gguf, n: &str| g.read_f32(&format!("{p}.{n}.weight"));
        Ok(Core {
            norm1: vector(g, "norm1")?,
            norm2: vector(g, "norm2")?,
            q_norm: self.f32(&vector(g, "q_norm")?)?,
            k_norm: self.f32(&vector(g, "k_norm")?)?,
            qkv: if text {
                Qkv::Joined(self.lin(g, &format!("{p}.qkv"))?)
            } else if c.fused_qkv {
                Qkv::Joined(self.lin(g, &format!("{p}.proj.qkv"))?)
            } else {
                Qkv::Split { q: self.lin(g, &format!("{p}.proj.q"))?, k: self.lin(g, &format!("{p}.proj.k"))?, v: self.lin(g, &format!("{p}.proj.v"))? }
            },
            out: self.lin(g, &if text { format!("{p}.proj") } else { format!("{p}.proj.o") })?,
        })
    }

    /// Everything the model needs, from its safetensors file opened with any prefix stripped.
    pub fn load_moss(&self, g: &mut Gguf) -> Result<Moss> {
        let c = Config::from_weights(g)?;
        let text_blocks = (0..2)
            .map(|i| {
                let p = format!("text_embedder.blocks.{i}");
                let core = self.moss_core(g, &c, &p, true)?;
                Ok(TextBlock {
                    norm1: self.f32(&core.norm1)?,
                    norm2: self.f32(&core.norm2)?,
                    core,
                    gate: self.lin(g, &format!("{p}.ffn_gate"))?,
                    up: self.lin(g, &format!("{p}.ffn_up"))?,
                    down: self.lin(g, &format!("{p}.ffn_down"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let layers = (0..c.layers)
            .map(|i| -> Result<Block> {
                let p = format!("layers.{i}");
                Ok(Block { core: self.moss_core(g, &c, &p, false)?, up_gate: self.lin(g, &format!("{p}.proj.ffn_up_gate"))?, down: self.lin(g, &format!("{p}.proj.ffn_down"))? })
            })
            .enumerate()
            .map(|(i, b)| b.with_context(|| format!("loading layers.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let model = Moss {
            config: c,
            video_embedder: self.lin(g, "video_embedder")?,
            text_proj: self.lin(g, "text_embedder.proj")?,
            text_blocks,
            time: [self.lin(g, "time_embedding.0")?, self.lin(g, "time_embedding.2")?],
            modulation: self.lin(g, "shared_block_modulation")?,
            layers,
            final_norm: g.read_f32("final_norm_video.weight")?,
            final_linear: self.lin(g, "final_linear_video")?,
            head_modulation: self.lin(g, "video_head_modulation")?,
        };
        self.sync()?;
        Ok(model)
    }

    fn moss_rope(&self, c: &Config, x: &CuBuf, pe: &(CuBuf, CuBuf), rows: usize) -> Result<()> {
        let total = rows * c.heads * HEAD / 2;
        self.k("moss_rope_split", &[(x, 0), (&pe.0, 0), (&pe.1, 0)], &[c.heads as u32, rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// `situ(hidden, gate)` of `count` columns of `rows` rows: the halves of a joined projection's rows (`width`
    /// wide) or two buffers.
    fn moss_situ(&self, hidden: (&CuBuf, u64, usize), gate: (&CuBuf, u64, usize), rows: usize, count: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * count)?;
        let total = rows * count;
        self.k("moss_situ", &[(hidden.0, hidden.1), (gate.0, gate.1), (&out, 0)], &[hidden.2 as u32, gate.2 as u32, count as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// The attention of a block over `rows` rows of `h`: q, k, v, the norms, the rotary, the output projection.
    fn moss_attention(&self, c: &Config, b: &Core, h: &CuBuf, rows: usize, pe: &(CuBuf, CuBuf)) -> Result<CuBuf> {
        let d = c.dim;
        let (q, k, v) = match &b.qkv {
            Qkv::Joined(l) => {
                let y = self.mmdit_mm((h, 0), l, rows)?;
                let parts = [self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?];
                for (i, to) in parts.iter().enumerate() {
                    self.mmdit_copy((&y, i * d, 3 * d), (to, 0, d), d, rows)?;
                }
                let [q, k, v] = parts;
                (q, k, v)
            }
            Qkv::Split { q, k, v } => {
                let [q, k, v] = self.mmdit_products(h, [q, k, v], rows)?;
                (q, k, v)
            }
        };
        self.mmdit_rms(&q, 0, &b.q_norm, &q, rows * c.heads, HEAD, EPS)?;
        self.mmdit_rms(&k, 0, &b.k_norm, &k, rows * c.heads, HEAD, EPS)?;
        self.moss_rope(c, &q, pe, rows)?;
        self.moss_rope(c, &k, pe, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, HEAD, None)?;
        self.mmdit_mm((&attended, 0), &b.out, rows)
    }

    /// The caption's rows from the text encoder's last layer `[words][text]`, kept for every step of a picture.
    pub fn moss_text(&self, m: &Moss, context: &[f32]) -> Result<MossText> {
        let c = &m.config;
        ensure!(!context.is_empty() && context.len() % c.text == 0, "the caption is not {} wide", c.text);
        let (d, f, words) = (c.dim, c.ffn, context.len() / c.text);
        // the caption's rows turn by their own positions: frames 0, 1, 2 ...
        let positions = host::positions(words, 1, 1);
        let (cos, sin) = host::rope(&positions[1..]);
        let pe = (self.f32(&cos)?, self.f32(&sin)?);
        let x = self.mmdit_mm((&self.f32(context)?, 0), &m.text_proj, words)?;
        let add = |y: &CuBuf| -> Result<()> { self.k("na_add", &[(&x, 0), (y, 0)], &[(words * d) as u32], [blocks(words * d, 256), 1, 1], [256, 1, 1]) };
        for b in &m.text_blocks {
            let norm = |w: &CuBuf| -> Result<CuBuf> {
                let h = self.alloc(words * d)?;
                self.mmdit_copy((&x, 0, d), (&h, 0, d), d, words)?;
                self.mmdit_rms(&h, 0, w, &h, words, d, EPS)?;
                Ok(h)
            };
            add(&self.moss_attention(c, &b.core, &norm(&b.norm1)?, words, &pe)?)?;
            let y = norm(&b.norm2)?;
            let (gate, up) = (self.mmdit_mm((&y, 0), &b.gate, words)?, self.mmdit_mm((&y, 0), &b.up, words)?);
            let s = self.moss_situ((&up, 0, f), (&gate, 0, f), words, f)?;
            add(&self.mmdit_mm((&s, 0), &b.down, words)?)?;
        }
        Ok(MossText { rows: x, words })
    }

    /// The velocity of `latent` (`[channels][height][width]`) at noise level `sigma`, for a caption from [`LtxGpu::moss_text`].
    pub fn moss_step(&self, m: &Moss, latent: &[f32], height: usize, width: usize, sigma: f32, text: &MossText) -> Result<Vec<f32>> {
        let c = &m.config;
        ensure!(latent.len() == c.channels * height * width && !latent.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent.len(), c.channels);
        let (d, f, words) = (c.dim, c.ffn, text.words);
        let images = height * width;
        let rows = images + words;

        // the noise level's row and the modulation every block shares
        let embedded = self.f32(&timestep_embedding(sigma * 1000.0, TIME))?;
        let h = self.mmdit_mm((&embedded, 0), &m.time[0], 1)?;
        self.k("dit_add_silu", &[(&h, 0), (&h, 0), (&h, 0)], &[0, d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
        let vec = self.mmdit_mm((&h, 0), &m.time[1], 1)?;
        let mods = self.download(&self.mmdit_mm((&vec, 0), &m.modulation, 1)?, 6 * d)?;
        let head = self.download(&self.mmdit_mm((&vec, 0), &m.head_modulation, 1)?, 2 * d)?;
        let part = |i: usize| &mods[i * d..(i + 1) * d];
        let mods_dev = self.f32(&mods)?;
        let gate = |i: usize| (&mods_dev, (i * d * 4) as u64);

        let (cos, sin) = host::rope(&host::positions(words, height, width));
        let pe = (self.f32(&cos)?, self.f32(&sin)?);
        let img = self.mmdit_mm((&self.f32(&host::tokens(latent, c.channels, height, width))?, 0), &m.video_embedder, images)?;
        let x = self.alloc(rows * d)?;
        self.mmdit_copy((&img, 0, d), (&x, 0, d), d, images)?;
        self.mmdit_copy((&text.rows, 0, d), (&x, images * d, d), d, words)?;

        let norm = |w: &[f32], scale: &[f32], shift: &[f32], n: usize| -> Result<CuBuf> {
            let out = self.alloc(n * d)?;
            let (scale, shift) = (self.f32(&folded(w, scale))?, self.f32(shift)?);
            self.k("dit_rms_adaln", &[(&x, 0), (&scale, 0), (&shift, 0), (&out, 0)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        let gated = |y: &CuBuf, g: usize| -> Result<()> {
            let (g, at) = gate(g);
            self.k("dit_addcmul", &[(&x, 0), (y, 0), (g, at)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256), 1, 1], [256, 1, 1])
        };
        for (i, b) in m.layers.iter().enumerate() {
            self.tick(i, m.layers.len())?;
            let h = norm(&b.core.norm1, part(1), part(0), rows)?;
            gated(&self.moss_attention(c, &b.core, &h, rows, &pe)?, 2)?;
            let h = norm(&b.core.norm2, part(4), part(3), rows)?;
            let y = self.mmdit_mm((&h, 0), &b.up_gate, rows)?;
            let s = self.moss_situ((&y, 0, 2 * f), (&y, (f * 4) as u64, 2 * f), rows, f)?;
            gated(&self.mmdit_mm((&s, 0), &b.down, rows)?, 5)?;
        }

        let (shift, scale) = head.split_at(d);
        let normed = norm(&m.final_norm, scale, shift, images)?;
        let out = self.download(&self.mmdit_mm((&normed, 0), &m.final_linear, images)?, images * c.channels)?;
        Ok(host::untokens(&out, c.channels, height, width))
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

    /// The device against the reference implementation on the tiny models of `tools/moss/reference.py` (`OJAS_MOSS_GOLDEN`).
    #[test]
    #[ignore = "needs a CUDA device and OJAS_MOSS_GOLDEN"]
    fn moss_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MOSS_GOLDEN") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut wrong = Vec::new();
        for (name, limit) in [("moss", 5e-3), ("moss_fused", 5e-3), ("moss_int8", 0.03)] {
            let model = ltx.load_moss(&mut Gguf::open_safetensors(&format!("{dir}/{name}.safetensors"), "").unwrap()).unwrap();
            let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
            for case in 0..2 {
                let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
                let size = f("size");
                let text = ltx.moss_text(&model, &f("context")).unwrap();
                let out = ltx.moss_step(&model, &f("latent"), size[0] as usize, size[1] as usize, f("sigma")[0], &text).unwrap();
                let e = rel_l2(&out, &f("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e}");
                if !(e < limit) {
                    wrong.push(format!("{name} case {case}: {e}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
