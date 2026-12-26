//! The Z-Image transformer on CUDA: a caption stream and a picture stream, each refined on its
//! own and then run together through the main blocks. It shares the int8 products, norms and
//! attention kernels of the LTX path. `ojas_diffusion::zimage` holds the host side.

use std::cell::RefCell;

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::zimage::{self as host, Config, TOKEN};
use ojas_formats::gguf::Gguf;

use crate::kernels::attn_bidir::mma_bidir_launch;
use crate::adapt::{Held, Part, Small};
use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::qwen35::blocks;
use crate::control::ZRun;
use ojas_diffusion::control::Family as ControlFamily;
use crate::{CuBuf, Recorded};

/// Width of the noise level's sinusoidal embedding.
const TIME: usize = 256;
const NORM_EPS: f32 = 1e-5;

pub(crate) struct Block {
    pub(crate) qkv: GpuLin,
    pub(crate) out: GpuLin,
    pub(crate) q_norm: CuBuf,
    pub(crate) k_norm: CuBuf,
    pub(crate) w1: GpuLin,
    pub(crate) w2: GpuLin,
    pub(crate) w3: GpuLin,
    pub(crate) attention_norm1: CuBuf,
    pub(crate) attention_norm2: CuBuf,
    pub(crate) ffn_norm1: CuBuf,
    pub(crate) ffn_norm2: CuBuf,
    /// Scales and gates from the noise level; the text refiners have none.
    pub(crate) modulation: Option<GpuLin>,
    /// Width of a head and the number of key/value heads (the query heads fill the width).
    pub(crate) head: usize,
    pub(crate) kv_heads: usize,
}

impl Block {
    /// The model's width.
    pub(crate) fn dim(&self) -> usize {
        self.out.w.n
    }
}

pub struct ZImage {
    /// The model's width, and that of the text encoder's hidden states.
    pub(crate) dim: usize,
    text: usize,
    /// What sets this model apart from the others of the family.
    cfg: Config,
    time: [HostLin; 2],
    caption_norm: CuBuf,
    caption: Dense,
    picture: Dense,
    caption_pad: Vec<f32>,
    picture_pad: Vec<f32>,
    context_refiner: Vec<Block>,
    noise_refiner: Vec<Block>,
    pub(crate) layers: Vec<Block>,
    final_modulation: HostLin,
    final_linear: Dense,
    /// The step recorded for the sizes the last steps had; see [`StepGraph`].
    graph: RefCell<Option<StepGraph>>,
}

/// A step's launches recorded once and replayed: what changes from step to step (the noise
/// level, the picture's tokens) is written into buffers the recording reads, so a replay is one
/// launch where the step was some thousands, and none of them waits for the device. The first
/// step of a size runs as it always does, the second is recorded and replayed, the rest are
/// replayed. The matrices are the recording's: whatever changes them (adapters) drops it.
struct StepGraph {
    words: usize,
    height: usize,
    width: usize,
    /// What the recording reads: the caption's states, the picture's tokens, the embedded noise
    /// level, the final norm's scale, the pad rows, zeros and ones, the rotary tables.
    caption: CuBuf,
    patches: CuBuf,
    t: CuBuf,
    scale: CuBuf,
    pads: (CuBuf, CuBuf),
    zero: CuBuf,
    one: CuBuf,
    pe: [(CuBuf, CuBuf); 3],
    /// What it writes: the velocity's rows.
    out: CuBuf,
    recorded: Option<Recorded>,
}

impl ZImage {
    /// What a noise level makes of the model's time network: the embedding the blocks' modulations
    /// are made from (after a SiLU in Lumina 2) and the scale of the final norm. The model is given
    /// how much of the picture there is, `1 - sigma`.
    fn time_inputs(&self, sigma: f32) -> (Vec<f32>, Vec<f32>) {
        let mut h = self.time[0].apply(&timestep_embedding((1.0 - sigma) * self.cfg.time_scale, TIME));
        silu(&mut h);
        let embedded = self.time[1].apply(&h);
        let mut condition = embedded.clone();
        silu(&mut condition);
        let scale = self.final_modulation.apply(&condition);
        (if self.cfg.silu_modulation { condition } else { embedded }, scale)
    }

    /// The padding rows of a stream: `rows - count` of the pad token, or one row of zeros when it has none.
    fn pad_rows(&self, pad: &[f32], count: usize, rows: usize) -> Vec<f32> {
        if pad.is_empty() { vec![0.0; self.dim] } else { pad.repeat((rows - count).max(1)) }
    }
}

/// Steps replayed from a recording unless `OJAS_DIT_GRAPH=0`; the recording cannot time the
/// kernels one by one, so `OJAS_CUDA_PROFILE` turns it off.
fn graphs_on() -> bool {
    std::env::var("OJAS_DIT_GRAPH").map_or(true, |v| v != "0") && std::env::var_os("OJAS_CUDA_PROFILE").is_none()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl ZImage {
    /// Whether an adapter is beside any of the matrices (see `Flux2::adapted`).
    fn adapted(&self) -> bool {
        let blocks = self.context_refiner.iter().chain(&self.noise_refiner).chain(&self.layers);
        blocks.flat_map(|b| [&b.qkv, &b.out, &b.w1, &b.w2, &b.w3].into_iter().chain(b.modulation.as_ref())).any(|l| !l.lora.is_empty())
            || !self.caption.lora.is_empty()
            || !self.picture.lora.is_empty()
            || !self.final_linear.lora.is_empty()
    }

    /// The noise level's matrices, which are applied on the host.
    pub(crate) fn small(&mut self) -> Vec<Small<'_>> {
        self.graph.get_mut().take();
        let [a, b] = &mut self.time;
        [("t_embedder.mlp.0", a), ("t_embedder.mlp.2", b), ("final_layer.adaLN_modulation.1", &mut self.final_modulation)].map(|(name, l)| Small { name, held: Held::Host(&mut l.w) }).into()
    }

    /// The matrices held on the device by their weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        self.graph.get_mut().take();
        let mut out: Vec<Part> = Vec::new();
        out.push(Part::new("cap_embedder.1", &mut self.caption));
        out.push(Part::new("x_embedder", &mut self.picture));
        for (stack, blocks) in [("context_refiner", &mut self.context_refiner), ("noise_refiner", &mut self.noise_refiner), ("layers", &mut self.layers)] {
            for (i, b) in blocks.iter_mut().enumerate() {
                let p = format!("{stack}.{i}");
                let always = [("attention.qkv", &mut b.qkv), ("attention.out", &mut b.out), ("feed_forward.w1", &mut b.w1), ("feed_forward.w2", &mut b.w2), ("feed_forward.w3", &mut b.w3)];
                out.extend(always.into_iter().map(|(name, l)| Part::new(format!("{p}.{name}"), l)));
                if let Some(l) = &mut b.modulation {
                    out.push(Part::new(format!("{p}.adaLN_modulation.{}", if self.cfg.silu_modulation { 1 } else { 0 }), l));
                }
            }
        }
        out.push(Part::new("final_layer.linear", &mut self.final_linear));
        out
    }
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

impl<'a> LtxGpu<'a> {
    fn z_block(&self, g: &mut Gguf, p: &str, modulated: bool, silu: bool) -> Result<Block> {
        let norm = |g: &mut Gguf, n: &str| -> Result<CuBuf> { self.f32(&g.read_f32(&format!("{p}.{n}.weight"))?) };
        let head = g.read_f32(&format!("{p}.attention.q_norm.weight"))?.len();
        let qkv = self.lin(g, &format!("{p}.attention.qkv"))?;
        let out = self.lin(g, &format!("{p}.attention.out"))?;
        ensure!(head > 0 && qkv.w.n > out.w.k && (qkv.w.n - out.w.k) % (2 * head) == 0, "{p}: a joined projection of {} rows, heads of {head}, a query width of {}", qkv.w.n, out.w.k);
        let kv_heads = (qkv.w.n - out.w.k) / (2 * head);
        Ok(Block {
            qkv,
            out,
            head,
            kv_heads,
            q_norm: norm(g, "attention.q_norm")?,
            k_norm: norm(g, "attention.k_norm")?,
            w1: self.lin(g, &format!("{p}.feed_forward.w1"))?,
            w2: self.lin(g, &format!("{p}.feed_forward.w2"))?,
            w3: self.lin(g, &format!("{p}.feed_forward.w3"))?,
            attention_norm1: norm(g, "attention_norm1")?,
            attention_norm2: norm(g, "attention_norm2")?,
            ffn_norm1: norm(g, "ffn_norm1")?,
            ffn_norm2: norm(g, "ffn_norm2")?,
            modulation: modulated.then(|| self.lin(g, &format!("{p}.adaLN_modulation.{}", if silu { 1 } else { 0 }))).transpose()?,
        })
    }

    fn z_dense(&self, g: &mut Gguf, prefix: &str) -> Result<Dense> {
        let l = HostLin::load(g, prefix)?;
        ensure!(l.k % 4 == 0 && l.n % 4 == 0, "{prefix} is {}x{}", l.n, l.k);
        let bias = l.bias.unwrap_or_else(|| vec![0.0; l.n]);
        Ok(Dense { w: self.f32(&l.w)?, bias: self.f32(&bias)?, n: l.n, k: l.k, lora: vec![] })
    }

    /// Everything the model needs, from its safetensors file opened with no prefix stripped.
    pub fn load_zimage(&self, g: &mut Gguf) -> Result<ZImage> {
        let (text, dim) = ojas_diffusion::convrot::shape(g, "cap_embedder.1")?;
        // Lumina-Image 2's blocks modulate after a SiLU: `adaLN_modulation.1`; Z-Image's have no SiLU: `.0`
        let silu = g.tensors.contains_key("noise_refiner.0.adaLN_modulation.1.weight");
        let head = g.read_f32("layers.0.attention.q_norm.weight")?.len();
        let (_, qkv_rows) = ojas_diffusion::convrot::shape(g, "layers.0.attention.qkv")?;
        let cfg = Config::from_shapes(head, qkv_rows, dim, silu)?;
        let stack = |g: &mut Gguf, name: &str, modulated: bool| -> Result<Vec<Block>> {
            let n = (0..).take_while(|i| g.tensors.contains_key(&format!("{name}.{i}.attention.qkv.weight"))).count();
            ensure!(n > 0, "no {name}.0.attention.qkv.weight: not a Z-Image transformer");
            (0..n).map(|i| self.z_block(g, &format!("{name}.{i}"), modulated, silu).with_context(|| format!("loading {name}.{i}"))).collect()
        };
        let model = ZImage {
            dim,
            text,
            cfg,
            time: [HostLin::load(g, "t_embedder.mlp.0")?, HostLin::load(g, "t_embedder.mlp.2")?],
            caption_norm: self.f32(&g.read_f32("cap_embedder.0.weight")?)?,
            caption: self.z_dense(g, "cap_embedder.1")?,
            picture: self.z_dense(g, "x_embedder")?,
            caption_pad: if cfg.multiple > 1 { g.read_f32("cap_pad_token")? } else { vec![] },
            picture_pad: if cfg.multiple > 1 { g.read_f32("x_pad_token")? } else { vec![] },
            context_refiner: stack(g, "context_refiner", false)?,
            noise_refiner: stack(g, "noise_refiner", true)?,
            layers: stack(g, "layers", true)?,
            final_modulation: HostLin::load(g, "final_layer.adaLN_modulation.1")?,
            final_linear: self.z_dense(g, "final_layer.linear")?,
            graph: RefCell::new(None),
        };
        self.sync()?;
        Ok(model)
    }

    fn z_rms(&self, x: &CuBuf, weight: &CuBuf, rows: usize, width: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * width)?;
        self.k("rmsnorm_m", &[(x, 0), (weight, 0), (&out, 0)], &[width as u32, NORM_EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn z_attention(&self, b: &Block, x: &CuBuf, rows: usize, pe: &(CuBuf, CuBuf)) -> Result<CuBuf> {
        let (dim, head, kv_heads) = (b.dim(), b.head, b.kv_heads);
        // the query's width (the heads fill the model's width) and the key's and value's
        let (heads, kv) = (dim / head, kv_heads * head);
        let joined = self.alloc(rows * (dim + 2 * kv))?;
        self.mm(x, &b.qkv, &joined, rows)?;
        let part = |from: usize, width: usize| -> Result<CuBuf> {
            let out = self.alloc(rows * width)?;
            let t = rows * width;
            self.k("dit_columns", &[(&joined, 0), (&out, 0)], &[(dim + 2 * kv) as u32, from as u32, width as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        // the query and key norms are over one head
        let (q, k, v) = (part(0, dim)?, part(dim, kv)?, part(dim + kv, kv)?);
        let (q, k) = (self.z_rms(&q, &b.q_norm, rows * heads, head)?, self.z_rms(&k, &b.k_norm, rows * kv_heads, head)?);
        for (buf, n) in [(&q, heads), (&k, kv_heads)] {
            let t = rows * n * head / 2;
            self.k("dit_rope_pairs", &[(buf, 0), (&pe.0, 0), (&pe.1, 0)], &[n as u32, head as u32, rows as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        }
        // K and V as f16, with the slack the tiled attention kernels read into
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let t = rows * kv;
            let dst = self.gpu.alloc_bytes((rows + 64) * kv * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let (kh, vh) = (half(&k)?, half(&v)?);
        let attended = self.alloc(rows * dim)?;
        let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
        let scale = 1.0 / (head as f32).sqrt();
        // the kernel reads each key/value head for `group` query heads
        self.k(&crate::kernels::attn_bidir::bidir_entry(head), &[(&q, 0), (&kh, 0), (&vh, 0), (&attended, 0)], &[head as u32, kv as u32, rows as u32, (heads / kv_heads) as u32, scale.to_bits(), heads as u32, rows as u32], grid, block)?;
        let out = self.alloc(rows * dim)?;
        self.mm(&attended, &b.out, &out, rows)?;
        Ok(out)
    }

    fn z_feed_forward(&self, b: &Block, x: &CuBuf, rows: usize) -> Result<CuBuf> {
        let dim = b.dim();
        let hidden = b.w1.w.n;
        let (a, gate) = (self.alloc(rows * hidden)?, self.alloc(rows * hidden)?);
        self.mm_shared(x, &[(&b.w1, &a), (&b.w3, &gate)], rows)?;
        let t = rows * hidden;
        self.k("dit_silu_mul", &[(&a, 0), (&gate, 0), (&a, 0)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        let y = self.alloc(rows * dim)?;
        self.mm(&a, &b.w2, &y, rows)?;
        Ok(y)
    }

    /// The block's modulations for a noise level embedded as `t`, on the device: `[scale and gate
    /// of the attention, scale and gate of the feed-forward]`, the gates through tanh.
    fn z_modulation(&self, b: &Block, t: &CuBuf) -> Result<Option<CuBuf>> {
        let Some(lin) = &b.modulation else { return Ok(None) };
        let dim = b.dim();
        let out = self.alloc(4 * dim)?;
        self.mm(t, lin, &out, 1)?;
        for gate in [1, 3] {
            self.k("dit_tanh", &[(&out, (gate * dim * 4) as u64)], &[dim as u32], [blocks(dim, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(Some(out))
    }

    /// One block, adding to `x` (`rows` of the model's width) in place.
    pub(crate) fn z_forward(&self, b: &Block, x: &CuBuf, rows: usize, pe: &(CuBuf, CuBuf), t: &CuBuf) -> Result<()> {
        let dim = b.dim();
        let (zero, one) = (self.f32(&vec![0.0; dim])?, self.f32(&vec![1.0; dim])?);
        self.z_forward_with(b, x, rows, pe, t, (&zero, &one))
    }

    /// [`Self::z_forward`] with the zeros and ones a recorded step keeps ready.
    fn z_forward_with(&self, b: &Block, x: &CuBuf, rows: usize, pe: &(CuBuf, CuBuf), t: &CuBuf, (zero, one): (&CuBuf, &CuBuf)) -> Result<()> {
        let dim = b.dim();
        let m = self.z_modulation(b, t)?;
        // part `i` of the modulations; without them the rows are left as they are
        let scaled = |y: CuBuf, i: usize| -> Result<CuBuf> {
            let Some(m) = &m else { return Ok(y) };
            let out = self.alloc(rows * dim)?;
            let t = rows * dim;
            self.k("dit_modulate", &[(&y, 0), (m, (i * dim * 4) as u64), (zero, 0), (&out, 0)], &[dim as u32, rows as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        let gated = |h: &CuBuf, i: usize| -> Result<()> {
            let (gate, at) = m.as_ref().map_or((one, 0), |m| (m, (i * dim * 4) as u64));
            let t = rows * dim;
            self.k("dit_addcmul", &[(x, 0), (h, 0), (gate, at)], &[dim as u32, rows as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])
        };
        let h = scaled(self.z_rms(x, &b.attention_norm1, rows, dim)?, 0)?;
        let h = self.z_rms(&self.z_attention(b, &h, rows, pe)?, &b.attention_norm2, rows, dim)?;
        gated(&h, 1)?;
        let h = scaled(self.z_rms(x, &b.ffn_norm1, rows, dim)?, 2)?;
        let h = self.z_rms(&self.z_feed_forward(b, &h, rows)?, &b.ffn_norm2, rows, dim)?;
        gated(&h, 3)
    }

    pub(crate) fn z_rope(&self, cfg: &Config, positions: &[[u32; 3]]) -> Result<(CuBuf, CuBuf)> {
        let (cos, sin) = host::rope_with(cfg, positions);
        Ok((self.f32(&cos)?, self.f32(&sin)?))
    }

    /// Rows of the model's width: the `count` tokens embedded, then the rows of `pad` (the pad
    /// token) up to `rows`.
    fn z_embed(&self, tokens: &CuBuf, with: &Dense, count: usize, rows: usize, pad: &CuBuf) -> Result<CuBuf> {
        let dim = with.n;
        let embedded = self.dense(tokens, with, count)?;
        let out = self.alloc(rows * dim)?;
        self.mmdit_copy((&embedded, 0, dim), (&out, 0, dim), dim, count)?;
        if rows > count {
            self.mmdit_copy((pad, 0, dim), (&out, count * dim, dim), dim, rows - count)?;
        }
        Ok(out)
    }

    /// The velocity of `latent` (`[16][height][width]`) at noise level `sigma` in `[0, 1]`,
    /// for a caption's hidden states `[tokens][text width]`. Sizes are even.
    pub fn zimage_step(&self, z: &ZImage, latent: &[f32], height: usize, width: usize, sigma: f32, caption: &[f32]) -> Result<Vec<f32>> {
        self.zimage_step_with(z, latent, height, width, sigma, caption, &[])
    }

    /// [`Self::zimage_step`] with control files. Without one (or all of strength zero) the step is
    /// the recorded one; with, it runs launch by launch.
    #[allow(clippy::too_many_arguments)]
    pub fn zimage_step_with(&self, z: &ZImage, latent: &[f32], height: usize, width: usize, sigma: f32, caption: &[f32], controls: &[ZRun]) -> Result<Vec<f32>> {
        if controls.iter().any(|c| c.strength != 0.0) {
            return self.z_step_controlled(z, latent, height, width, sigma, caption, controls);
        }
        ensure!(height % 2 == 0 && width % 2 == 0 && height * width > 0 && latent.len() == host::CHANNELS * height * width, "a latent of {} values is not 16x{height}x{width}", latent.len());
        ensure!(!caption.is_empty() && caption.len() % z.text == 0, "the caption is not {} wide", z.text);
        let (words, patches) = (caption.len() / z.text, height / 2 * (width / 2));
        let (text_rows, picture_rows) = (z.cfg.padded(words), z.cfg.padded(patches));
        let rows = text_rows + picture_rows;

        let (embedded, scale) = z.time_inputs(sigma);
        let tokens = host::patchify(latent, height, width);

        let mut slot = z.graph.borrow_mut();
        let fits = |g: &StepGraph| (g.words, g.height, g.width) == (words, height, width);
        if !slot.as_ref().is_some_and(fits) || !graphs_on() || z.adapted() {
            slot.take();
            // run as it always did: the buffers are made for the one step
            let g = self.z_buffers(z, words, height, width, caption, &tokens, &embedded, &scale)?;
            self.z_body(z, &g, true)?;
            let out = self.download(&g.out, rows * TOKEN)?;
            if graphs_on() && !z.adapted() {
                *slot = Some(g);
            }
            return Ok(Self::z_velocity(&out, text_rows, patches, height, width));
        }
        let g = slot.as_mut().expect("fits");
        self.gpu.write_bytes(&mut g.caption, 0, &bytes(caption))?;
        self.gpu.write_bytes(&mut g.patches, 0, &bytes(&tokens))?;
        self.gpu.write_bytes(&mut g.t, 0, &bytes(&embedded))?;
        self.gpu.write_bytes(&mut g.scale, 0, &bytes(&scale))?;
        match &g.recorded {
            Some(r) => self.gpu.replay(r)?,
            None => {
                let g = &*g;
                let made = self.gpu.capture(&mut |_| self.z_body(z, g, false))?;
                let Some(r) = made else { anyhow::bail!("recording the step made no graph") };
                self.gpu.replay(&r)?;
                slot.as_mut().expect("there").recorded = Some(r);
            }
        }
        let g = slot.as_ref().expect("there");
        let out = self.download(&g.out, rows * TOKEN)?;
        Ok(Self::z_velocity(&out, text_rows, patches, height, width))
    }

    /// The picture's rows of what a step made, as the latent's velocity: the model predicts the
    /// direction from noise to picture, and the velocity is its opposite.
    fn z_velocity(out: &[f32], text_rows: usize, patches: usize, height: usize, width: usize) -> Vec<f32> {
        let picture = &out[text_rows * TOKEN..(text_rows + patches) * TOKEN];
        let negated: Vec<f32> = picture.iter().map(|v| -v).collect();
        host::unpatchify(&negated, height, width)
    }

    /// The buffers of a step of these sizes, with this step's inputs in them.
    #[allow(clippy::too_many_arguments)]
    fn z_buffers(&self, z: &ZImage, words: usize, height: usize, width: usize, caption: &[f32], tokens: &[f32], embedded: &[f32], scale: &[f32]) -> Result<StepGraph> {
        let patches = height / 2 * (width / 2);
        let cfg = &z.cfg;
        let (text_rows, picture_rows) = (cfg.padded(words), cfg.padded(patches));
        let text_at = host::caption_positions_with(cfg, words);
        let picture_at = host::picture_positions_with(cfg, words, height, width);
        let pad = |pad: &[f32], count: usize, rows: usize| -> Result<CuBuf> { self.f32(&z.pad_rows(pad, count, rows)) };
        Ok(StepGraph {
            words,
            height,
            width,
            caption: self.f32(caption)?,
            patches: self.f32(tokens)?,
            t: self.f32(embedded)?,
            scale: self.f32(scale)?,
            pads: (pad(&z.caption_pad, words, text_rows)?, pad(&z.picture_pad, patches, picture_rows)?),
            zero: self.f32(&vec![0.0; z.dim])?,
            one: self.f32(&vec![1.0; z.dim])?,
            pe: [self.z_rope(cfg, &text_at)?, self.z_rope(cfg, &picture_at)?, self.z_rope(cfg, &[text_at, picture_at].concat())?],
            out: self.alloc((text_rows + picture_rows) * TOKEN)?,
            recorded: None,
        })
    }

    /// The step's launches, from the buffers `g` holds to its `out`. With `tick` false nothing in
    /// it waits for the device, so it can be recorded.
    fn z_body(&self, z: &ZImage, g: &StepGraph, tick: bool) -> Result<()> {
        let (words, patches) = (g.words, g.height / 2 * (g.width / 2));
        ensure!(TOKEN == z.picture.k, "the picture embedding takes {} values", z.picture.k);
        let (text_rows, picture_rows) = (z.cfg.padded(words), z.cfg.padded(patches));
        let ones = (&g.zero, &g.one);

        let normed = self.z_rms(&g.caption, &z.caption_norm, words, z.text)?;
        let text = self.z_embed(&normed, &z.caption, words, text_rows, &g.pads.0)?;
        let picture = self.z_embed(&g.patches, &z.picture, patches, picture_rows, &g.pads.1)?;
        for b in &z.context_refiner {
            self.z_forward_with(b, &text, text_rows, &g.pe[0], &g.t, ones)?;
        }
        for b in &z.noise_refiner {
            self.z_forward_with(b, &picture, picture_rows, &g.pe[1], &g.t, ones)?;
        }

        let rows = text_rows + picture_rows;
        let x = self.alloc(rows * z.dim)?;
        self.mmdit_copy((&text, 0, z.dim), (&x, 0, z.dim), z.dim, text_rows)?;
        self.mmdit_copy((&picture, 0, z.dim), (&x, text_rows * z.dim, z.dim), z.dim, picture_rows)?;
        for (i, b) in z.layers.iter().enumerate() {
            if tick {
                self.tick(i, z.layers.len())?;
            }
            self.z_forward_with(b, &x, rows, &g.pe[2], &g.t, ones)?;
        }

        let normed = self.alloc(rows * z.dim)?;
        self.k("dit_norm_adaln", &[(&x, 0), (&g.scale, 0), (&g.zero, 0), (&normed, 0)], &[z.dim as u32, rows as u32, 1e-6f32.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        let velocity = self.dense(&normed, &z.final_linear, rows)?;
        self.mmdit_copy((&velocity, 0, TOKEN), (&g.out, 0, TOKEN), TOKEN, rows)
    }

    /// A step with control files (not recorded): each adds to the main stream as its blocks come.
    #[allow(clippy::too_many_arguments)]
    fn z_step_controlled(&self, z: &ZImage, latent: &[f32], height: usize, width: usize, sigma: f32, caption: &[f32], controls: &[ZRun]) -> Result<Vec<f32>> {
        ensure!(height % 2 == 0 && width % 2 == 0 && height * width > 0 && latent.len() == host::CHANNELS * height * width, "a latent of {} values is not 16x{height}x{width}", latent.len());
        ensure!(!caption.is_empty() && caption.len() % z.text == 0, "the caption is not {} wide", z.text);
        let (words, patches) = (caption.len() / z.text, height / 2 * (width / 2));
        let (text_rows_, picture_rows_) = (z.cfg.padded(words), z.cfg.padded(patches));
        let controls: Vec<&ZRun> = controls.iter().filter(|c| c.strength != 0.0).collect();
        for c in controls.iter() {
            ensure!(c.tokens.len() == patches * c.model.token(), "a control picture of {} values for a latent of {patches} tokens of {}", c.tokens.len(), c.model.token());
            ensure!(c.model.dim == z.dim, "a control file for a model {} wide, this one is {} wide", c.model.dim, z.dim);
            c.model.info.check_for(ControlFamily::ZImage, z.dim, z.layers.len())?;
        }

        let (embedded, scale) = z.time_inputs(sigma);
        let t = self.f32(&embedded)?;

        let normed = self.z_rms(&self.f32(caption)?, &z.caption_norm, words, z.text)?;
        let text = self.z_embed(&normed, &z.caption, words, text_rows_, &self.f32(&z.pad_rows(&z.caption_pad, words, text_rows_))?)?;
        ensure!(TOKEN == z.picture.k, "the picture embedding takes {} values", z.picture.k);
        let picture = self.z_embed(&self.f32(&host::patchify(latent, height, width))?, &z.picture, patches, picture_rows_, &self.f32(&z.pad_rows(&z.picture_pad, patches, picture_rows_))?)?;

        let (text_rows, picture_rows) = (text_rows_, picture_rows_);
        let text_at = host::caption_positions_with(&z.cfg, words);
        let picture_at = host::picture_positions_with(&z.cfg, words, height, width);
        let (text_pe, picture_pe) = (self.z_rope(&z.cfg, &text_at)?, self.z_rope(&z.cfg, &picture_at)?);
        // the control streams start from their own pictures' tokens; the real tokens only, with no padding
        let control_pe = if controls.is_empty() { None } else { Some(self.z_rope(&z.cfg, &picture_at[..patches])?) };
        let mut streams = Vec::with_capacity(controls.len());
        for c in controls.iter() {
            let stream = self.dense(&self.f32(c.tokens)?, &c.model.embed, patches)?;
            if !c.model.info.refiner_control {
                // the first union refines its stream on its own before the control blocks
                for b in &c.model.refiner {
                    self.z_forward(&b.block, &stream, patches, control_pe.as_ref().expect("controls"), &t)?;
                }
            }
            streams.push(stream);
        }
        for b in &z.context_refiner {
            self.z_forward(b, &text, text_rows, &text_pe, &t)?;
        }
        // what the first control block of the refiner adds to: the picture as it entered
        let entered = if controls.iter().any(|c| c.model.info.refiner_control) { Some(self.f32(&self.download(&picture, patches * z.dim)?)?) } else { None };
        for (i, b) in z.noise_refiner.iter().enumerate() {
            self.z_forward(b, &picture, picture_rows, &picture_pe, &t)?;
            for (c, stream) in controls.iter().zip(streams.iter_mut()) {
                if let (true, Some(cb), Some(entered)) = (c.model.info.refiner_control, c.model.refiner.get(i), &entered) {
                    let skip = self.z_control_block_step(cb, stream, entered, patches, control_pe.as_ref().expect("controls"), &t, z.dim)?;
                    self.add_scaled(&picture, 0, &skip, patches, z.dim, c.strength)?;
                }
            }
        }

        let rows = text_rows + picture_rows;
        let mut joined = self.download(&text, text_rows * z.dim)?;
        joined.extend(self.download(&picture, picture_rows * z.dim)?);
        let x = self.f32(&joined)?;
        // the picture rows as the layers take them in, for the first control block's `before_proj`
        let entered = if controls.is_empty() { None } else { Some(self.f32(&joined[text_rows * z.dim..(text_rows + patches) * z.dim])?) };
        let all_pe = self.z_rope(&z.cfg, &[text_at, picture_at].concat())?;
        for (i, b) in z.layers.iter().enumerate() {
            self.tick(i, z.layers.len())?;
            self.z_forward(b, &x, rows, &all_pe, &t)?;
            for (c, stream) in controls.iter().zip(streams.iter_mut()) {
                let spacing = c.model.info.spacing(z.layers.len())?;
                let j = i / spacing;
                if i % spacing == 0 && j < c.model.layers.len() {
                    let skip = self.z_control_block_step(&c.model.layers[j], stream, entered.as_ref().expect("controls"), patches, control_pe.as_ref().expect("controls"), &t, z.dim)?;
                    self.add_scaled(&x, text_rows, &skip, patches, z.dim, c.strength)?;
                }
            }
        }

        let normed = self.alloc(rows * z.dim)?;
        self.k("dit_norm_adaln", &[(&x, 0), (&self.f32(&scale)?, 0), (&self.f32(&vec![0.0; z.dim])?, 0), (&normed, 0)], &[z.dim as u32, rows as u32, 1e-6f32.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.dense(&normed, &z.final_linear, rows)?, rows * TOKEN)?;
        let picture = &out[text_rows * TOKEN..(text_rows + patches) * TOKEN];
        // the model predicts the direction from noise to picture; the velocity is its opposite
        let negated: Vec<f32> = picture.iter().map(|v| -v).collect();
        Ok(host::unpatchify(&negated, height, width))
    }
}
