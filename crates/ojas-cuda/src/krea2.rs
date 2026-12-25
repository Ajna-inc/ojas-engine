//! The Krea-2 transformer on CUDA: a small adapter over the text encoder's layers, then one
//! stream of blocks over the caption and the picture, attention with fewer key heads than
//! query heads and an output gate. The blocks' int8 matrices stay int8; the BF16 ones are
//! held in f16. `ojas_diffusion::krea2` is the CPU reference, operation for operation.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::krea2::{self as host, norm_weight, Config, EPS, PATCH, TIME};
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::mmdit::{grid_positions, Reference};
use ojas_formats::gguf::Gguf;

use crate::adapt::{Held, Part, Small};
use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::mmdit::Groups;
use crate::qwen35::blocks;
use crate::CuBuf;

/// `act_m`'s code for the tanh approximation of GELU.
const ACT_GELU_TANH: u32 = 1;

/// The attention and feed-forward every block has, with the norms in front of them.
struct Core {
    q_norm: CuBuf,
    k_norm: CuBuf,
    wq: GpuLin,
    wk: GpuLin,
    wv: GpuLin,
    gate: GpuLin,
    wo: GpuLin,
    ff_gate: GpuLin,
    ff_up: GpuLin,
    ff_down: GpuLin,
    /// The norms' weights, on the host: a main block folds its scale into them.
    pre_norm: Vec<f32>,
    post_norm: Vec<f32>,
}

struct Block {
    core: Core,
    /// What the block adds to the shared modulation, `[6][hidden]`.
    modulation: Vec<f32>,
}

pub struct Krea2 {
    pub config: Config,
    first: Dense,
    time: [GpuLin; 2],
    time_proj: GpuLin,
    layerwise: Vec<Core>,
    projector: CuBuf,
    refiner: Vec<Core>,
    text_norm: CuBuf,
    text_in: [GpuLin; 2],
    blocks: Vec<Block>,
    last_norm: Vec<f32>,
    last_linear: Dense,
    last_modulation: Vec<f32>,
}

impl Core {
    fn parts<'m>(&'m mut self, p: &str, out: &mut Vec<Part<'m>>) {
        let attention = [("attn.wq", &mut self.wq), ("attn.wk", &mut self.wk), ("attn.wv", &mut self.wv), ("attn.gate", &mut self.gate), ("attn.wo", &mut self.wo)];
        let forward = [("mlp.gate", &mut self.ff_gate), ("mlp.up", &mut self.ff_up), ("mlp.down", &mut self.ff_down)];
        out.extend(attention.into_iter().chain(forward).map(|(name, l)| Part::new(format!("{p}.{name}"), l)));
    }
}

impl Krea2 {
    /// The 12-wide mixer of the text encoder's layers.
    pub(crate) fn small(&mut self) -> Vec<Small<'_>> {
        vec![Small { name: "txtfusion.projector", held: Held::Device(&mut self.projector) }]
    }

    /// Every matrix by its weight's name in the file, but that mixer.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        let mut out: Vec<Part> = Vec::new();
        out.push(Part::new("first", &mut self.first));
        for (name, l) in ["tmlp.0", "tmlp.2"].into_iter().zip(&mut self.time) {
            out.push(Part::new(name, l));
        }
        out.push(Part::new("tproj.1", &mut self.time_proj));
        for (name, l) in ["txtmlp.1", "txtmlp.3"].into_iter().zip(&mut self.text_in) {
            out.push(Part::new(name, l));
        }
        for (i, b) in self.layerwise.iter_mut().enumerate() {
            b.parts(&format!("txtfusion.layerwise_blocks.{i}"), &mut out);
        }
        for (i, b) in self.refiner.iter_mut().enumerate() {
            b.parts(&format!("txtfusion.refiner_blocks.{i}"), &mut out);
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            b.core.parts(&format!("blocks.{i}"), &mut out);
        }
        out.push(Part::new("last.linear", &mut self.last_linear));
        out
    }
}

/// A caption ready for the blocks: it does not depend on the noise level.
pub struct Krea2Text {
    rows: CuBuf,
    words: usize,
}

/// `w * (1 + scale) - 1`: with it and a shift, `rms(x) * w * (1 + scale) + shift` is the one
/// pass `rms(x) * (1 + folded) + shift`.
fn folded(w: &[f32], scale: &[f32]) -> Vec<f32> {
    w.iter().zip(scale).map(|(w, s)| w * (1.0 + s) - 1.0).collect()
}

/// How a block's attention sees the rows.
#[derive(Clone, Copy)]
struct Over<'a> {
    heads: usize,
    kv_heads: usize,
    head: usize,
    pe: Option<&'a (CuBuf, CuBuf)>,
    groups: Option<&'a Groups>,
}

/// A block's six modulation rows for a noise level's `shared` ones: its own added in, the norms'
/// weights folded into the two scales, in the order `krea_block` reads them.
fn block_modulation(core: &Core, own: &[f32], shared: &[f32]) -> Vec<f32> {
    let d = core.pre_norm.len();
    let sum: Vec<f32> = shared.iter().zip(own).map(|(a, b)| a + b).collect();
    let row = |i: usize| &sum[i * d..(i + 1) * d];
    [folded(&core.pre_norm, row(0)), row(1).to_vec(), row(2).to_vec(), folded(&core.post_norm, row(3)), row(4).to_vec(), row(5).to_vec()].concat()
}

impl LtxGpu<'_> {
    fn krea_core(&self, g: &mut Gguf, p: &str) -> Result<Core> {
        Ok(Core {
            q_norm: self.f32(&norm_weight(g, &format!("{p}.attn.qknorm.qnorm"))?)?,
            k_norm: self.f32(&norm_weight(g, &format!("{p}.attn.qknorm.knorm"))?)?,
            wq: self.lin(g, &format!("{p}.attn.wq"))?,
            wk: self.lin(g, &format!("{p}.attn.wk"))?,
            wv: self.lin(g, &format!("{p}.attn.wv"))?,
            gate: self.lin(g, &format!("{p}.attn.gate"))?,
            wo: self.lin(g, &format!("{p}.attn.wo"))?,
            ff_gate: self.lin(g, &format!("{p}.mlp.gate"))?,
            ff_up: self.lin(g, &format!("{p}.mlp.up"))?,
            ff_down: self.lin(g, &format!("{p}.mlp.down"))?,
            pre_norm: norm_weight(g, &format!("{p}.prenorm"))?,
            post_norm: norm_weight(g, &format!("{p}.postnorm"))?,
        })
    }

    /// Everything the model needs, from its safetensors file opened with
    /// `model.diffusion_model.` stripped.
    pub fn load_krea2(&self, g: &mut Gguf) -> Result<Krea2> {
        let c = Config::from_weights(g)?;
        ensure!(c.head == 64 || c.head == 128, "no attention kernel for heads of {}", c.head);
        let cores = |g: &mut Gguf, name: &str| -> Result<Vec<Core>> { (0..2).map(|i| self.krea_core(g, &format!("txtfusion.{name}.{i}"))).collect() };
        let layers = (0..c.layers)
            .map(|i| {
                let core = self.krea_core(g, &format!("blocks.{i}")).with_context(|| format!("loading blocks.{i}"))?;
                Ok(Block { core, modulation: g.read_f32(&format!("blocks.{i}.mod.lin"))? })
            })
            .collect::<Result<_>>()?;
        let model = Krea2 {
            config: c,
            first: self.mmdit_dense(g, "first")?,
            time: [self.lin(g, "tmlp.0")?, self.lin(g, "tmlp.2")?],
            time_proj: self.lin(g, "tproj.1")?,
            layerwise: cores(g, "layerwise_blocks")?,
            projector: self.f32(&g.read_f32("txtfusion.projector.weight")?)?,
            refiner: cores(g, "refiner_blocks")?,
            text_norm: self.f32(&norm_weight(g, "txtmlp.0")?)?,
            text_in: [self.lin(g, "txtmlp.1")?, self.lin(g, "txtmlp.3")?],
            blocks: layers,
            last_norm: norm_weight(g, "last.norm")?,
            last_linear: self.mmdit_dense(g, "last.linear")?,
            last_modulation: g.read_f32("last.modulation.lin")?,
        };
        self.sync()?;
        Ok(model)
    }

    fn gelu(&self, x: &CuBuf, n: usize) -> Result<()> {
        self.k("act_m", &[(x, 0), (x, 0)], &[n as u32, ACT_GELU_TANH], [blocks(n, 256), 1, 1], [256, 1, 1])
    }

    /// `rms(x) * (1 + scale) + shift` over rows of `scale`'s width, `x` starting `at` values
    /// into its buffer.
    fn krea_norm(&self, x: &CuBuf, at: usize, scale: &[f32], shift: &[f32], rows: usize) -> Result<CuBuf> {
        let d = scale.len();
        let out = self.alloc(rows * d)?;
        let (scale, shift) = (self.f32(scale)?, self.f32(shift)?);
        self.k("dit_rms_adaln", &[(x, at as u64 * 4), (&scale, 0), (&shift, 0), (&out, 0)], &[d as u32, rows as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn krea_attention(&self, b: &Core, x: &CuBuf, rows: usize, over: Over) -> Result<CuBuf> {
        let Over { heads, kv_heads, head, pe, groups } = over;
        let [q, k, v, gate] = self.mmdit_products(x, [&b.wq, &b.wk, &b.wv, &b.gate], rows)?;
        self.mmdit_rms(&q, 0, &b.q_norm, &q, rows * heads, head, EPS)?;
        self.mmdit_rms(&k, 0, &b.k_norm, &k, rows * kv_heads, head, EPS)?;
        if let Some(pe) = pe {
            self.mmdit_rope(&q, pe, heads, head, rows)?;
            self.mmdit_rope(&k, pe, kv_heads, head, rows)?;
        }
        let out = self.mmdit_attention(&q, &k, &v, rows, heads, kv_heads, head, groups)?;
        let total = rows * heads * head;
        self.k("mmdit_sigmoid_mul", &[(&out, 0), (&gate, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        self.mmdit_mm((&out, 0), &b.wo, rows)
    }

    fn krea_feed_forward(&self, b: &Core, x: &CuBuf, rows: usize) -> Result<CuBuf> {
        let [a, up] = self.mmdit_products(x, [&b.ff_gate, &b.ff_up], rows)?;
        let t = rows * b.ff_gate.w.n;
        self.k("dit_silu_mul", &[(&a, 0), (&up, 0), (&a, 0)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        self.mmdit_mm((&a, 0), &b.ff_down, rows)
    }

    /// One block on `x` in place. `runs` are consecutive rows and their modulation: where six
    /// rows are on the device, `[pre scale (with the norm's weight folded in), shift, gate, post
    /// scale (folded), shift, gate]`, starting at a value of a buffer (see [`block_modulation`]);
    /// the text adapter has none.
    fn krea_block(&self, b: &Core, x: &CuBuf, runs: &[(usize, Option<(&CuBuf, usize)>)], over: Over) -> Result<()> {
        let d = b.pre_norm.len();
        let rows = runs.iter().map(|(n, _)| n).sum();
        let normed = |w: &[f32], scale: usize| -> Result<CuBuf> {
            let out = self.alloc(rows * d)?;
            let mut first = 0;
            for &(n, m) in runs {
                let at = (first * d * 4) as u64;
                match m {
                    Some((buf, base)) => {
                        let part = |i: usize| (buf, ((base + i * d) * 4) as u64);
                        self.k("dit_rms_adaln", &[(x, at), part(scale), part(scale + 1), (&out, at)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
                    }
                    None => {
                        let (scale, shift) = (self.f32(&folded(w, &vec![0.0; d]))?, self.f32(&vec![0.0; d])?);
                        self.k("dit_rms_adaln", &[(x, at), (&scale, 0), (&shift, 0), (&out, at)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
                    }
                }
                first += n;
            }
            Ok(out)
        };
        let gated = |y: &CuBuf, gate: usize| -> Result<()> {
            let mut first = 0;
            for &(n, m) in runs {
                let (at, total) = ((first * d * 4) as u64, n * d);
                match m {
                    Some((buf, base)) => self.k("dit_addcmul", &[(x, at), (y, at), (buf, ((base + gate * d) * 4) as u64)], &[d as u32, n as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?,
                    None => self.k("dit_addcmul", &[(x, at), (y, at), (&self.f32(&vec![1.0; d])?, 0)], &[d as u32, n as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?,
                }
                first += n;
            }
            Ok(())
        };
        let h = normed(&b.pre_norm, 0)?;
        gated(&self.krea_attention(b, &h, rows, over)?, 2)?;
        let h = normed(&b.post_norm, 3)?;
        gated(&self.krea_feed_forward(b, &h, rows)?, 5)
    }

    /// The caption's rows from the text encoder's states `[tokens][text_layers * text]`, to
    /// be kept for every step of a picture.
    pub fn krea2_text(&self, m: &Krea2, context: &[f32]) -> Result<Krea2Text> {
        let c = &m.config;
        ensure!(!context.is_empty() && context.len() % (c.text_layers * c.text) == 0, "the caption is not {}x{} wide", c.text_layers, c.text);
        let words = context.len() / (c.text_layers * c.text);
        // one token's layers attend among themselves
        let taken = words * c.text_layers;
        let x = self.f32(context)?;
        let groups = self.mmdit_groups(taken, c.text_layers)?;
        let own = Over { heads: c.text_heads, kv_heads: c.text_kv_heads, head: c.head, pe: None, groups: Some(&groups) };
        for b in &m.layerwise {
            self.krea_block(b, &x, &[(taken, None)], own)?;
        }
        let mixed = self.alloc(words * c.text)?;
        let total = words * c.text;
        self.k("mmdit_layer_mix", &[(&x, 0), (&m.projector, 0), (&mixed, 0)], &[c.text as u32, c.text_layers as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let all = Over { groups: None, ..own };
        for b in &m.refiner {
            self.krea_block(b, &mixed, &[(words, None)], all)?;
        }
        self.mmdit_rms(&mixed, 0, &m.text_norm, &mixed, words, c.text, EPS)?;
        let h = self.mmdit_mm((&mixed, 0), &m.text_in[0], words)?;
        self.gelu(&h, words * c.hidden)?;
        let rows = self.mmdit_mm((&h, 0), &m.text_in[1], words)?;
        Ok(Krea2Text { rows, words })
    }

    /// The velocity of `latent` (`[channels][height][width]`, sizes even) at noise level
    /// `sigma`, for a caption from [`LtxGpu::krea2_text`].
    pub fn krea2_step(&self, m: &Krea2, latent: &[f32], height: usize, width: usize, sigma: f32, text: &Krea2Text) -> Result<Vec<f32>> {
        self.krea2_step_beside(m, latent, height, width, sigma, text, &[], false)
    }

    /// [`Self::krea2_step`] with reference pictures beside the one being made; with `clean`
    /// they are modulated as at noise level zero.
    #[allow(clippy::too_many_arguments)]
    pub fn krea2_step_beside(&self, m: &Krea2, latent: &[f32], height: usize, width: usize, sigma: f32, text: &Krea2Text, references: &[Reference], clean: bool) -> Result<Vec<f32>> {
        let c = &m.config;
        for (len, h, w) in references.iter().map(|r| (r.latent.len(), r.height, r.width)).chain([(latent.len(), height, width)]) {
            ensure!(h % PATCH == 0 && w % PATCH == 0 && len > 0 && len == c.channels * h * w, "a latent of {len} values is not {}x{h}x{w} with even sides", c.channels);
        }
        let tokens = |h: usize, w: usize| h / PATCH * (w / PATCH);
        let (d, words, target) = (c.hidden, text.words, tokens(height, width));
        let beside: usize = references.iter().map(|r| tokens(r.height, r.width)).sum();
        let (images, rows) = (target + beside, words + target + beside);

        // the noise level's row, and the modulation the blocks share
        let level = |sigma: f32| -> Result<(Vec<f32>, Vec<f32>)> {
            let embedded = self.f32(&timestep_embedding(sigma * 1000.0, TIME))?;
            let h = self.mmdit_mm((&embedded, 0), &m.time[0], 1)?;
            self.gelu(&h, d)?;
            let t = self.mmdit_mm((&h, 0), &m.time[1], 1)?;
            let time = self.download(&t, d)?;
            self.gelu(&t, d)?;
            Ok((time, self.download(&self.mmdit_mm((&t, 0), &m.time_proj, 1)?, 6 * d)?))
        };
        let (time, shared) = level(sigma)?;
        let zero = if clean && beside > 0 { Some(level(0.0)?.1) } else { None };

        let mut patches = host::patchify(latent, c.channels, height, width);
        let mut positions = host::positions(words, height, width);
        for r in references {
            patches.extend(host::patchify(r.latent, c.channels, r.height, r.width));
            positions.extend(grid_positions(r.height / PATCH, r.width / PATCH, r.at));
        }
        let picture = self.dense(&self.f32(&patches)?, &m.first, images)?;
        let x = self.alloc(rows * d)?;
        self.mmdit_copy((&text.rows, 0, d), (&x, 0, d), d, words)?;
        self.mmdit_copy((&picture, 0, d), (&x, words * d, d), d, images)?;
        let (cos, sin) = c.rope(&positions);
        let pe = (self.f32(&cos)?, self.f32(&sin)?);
        let over = Over { heads: c.heads, kv_heads: c.kv_heads, head: c.head, pe: Some(&pe), groups: None };
        // every block's modulation, made on the host and sent once: the blocks read parts of it
        let runs = 1 + usize::from(zero.is_some());
        let mut every = Vec::with_capacity(m.blocks.len() * runs * 6 * d);
        for b in &m.blocks {
            for shared in std::iter::once(&shared).chain(zero.as_ref()) {
                every.extend(block_modulation(&b.core, &b.modulation, shared));
            }
        }
        let every = self.f32(&every)?;
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            let at = |run: usize| Some((&every, (i * runs + run) * 6 * d));
            match &zero {
                Some(_) => self.krea_block(&b.core, &x, &[(words + target, at(0)), (beside, at(1))], over)?,
                None => self.krea_block(&b.core, &x, &[(rows, at(0))], over)?,
            }
        }

        let (own_scale, own_shift) = m.last_modulation.split_at(d);
        let scale: Vec<f32> = time.iter().zip(own_scale).map(|(a, b)| a + b).collect();
        let shift: Vec<f32> = time.iter().zip(own_shift).map(|(a, b)| a + b).collect();
        let normed = self.krea_norm(&x, words * d, &folded(&m.last_norm, &scale), &shift, target)?;
        let out = self.download(&self.dense(&normed, &m.last_linear, target)?, target * m.last_linear.n)?;
        Ok(host::unpatchify(&out, c.channels, height, width))
    }
}
