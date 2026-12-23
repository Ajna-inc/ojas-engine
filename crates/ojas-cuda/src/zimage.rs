//! The Z-Image transformer on CUDA: a caption stream and a picture stream, each refined on its
//! own and then run together through the main blocks. It shares the int8 products, norms and
//! attention kernels of the LTX path. `ojas_diffusion::zimage` holds the host side.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::zimage::{self as host, padded, TOKEN};
use ojas_formats::gguf::Gguf;

use crate::kernels::attn_bidir::mma_bidir_launch;
use crate::adapt::{Held, Part, Small};
use crate::ltx::{By, Dense, GpuLin, LtxGpu};
use crate::qwen35::blocks;
use crate::CuBuf;

const HEAD: usize = 128;
/// Width of the embedded noise level.
const TIME: usize = 256;
const NORM_EPS: f32 = 1e-5;

struct Block {
    qkv: GpuLin,
    out: GpuLin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    w1: GpuLin,
    w2: GpuLin,
    w3: GpuLin,
    attention_norm1: CuBuf,
    attention_norm2: CuBuf,
    ffn_norm1: CuBuf,
    ffn_norm2: CuBuf,
    /// Scales and gates from the noise level; the text refiners have none.
    modulation: Option<GpuLin>,
}

impl Block {
    /// The model's width.
    fn dim(&self) -> usize {
        self.out.w.n
    }
}

pub struct ZImage {
    /// The model's width, and that of the text encoder's hidden states.
    dim: usize,
    text: usize,
    time: [HostLin; 2],
    caption_norm: CuBuf,
    caption: Dense,
    picture: Dense,
    caption_pad: Vec<f32>,
    picture_pad: Vec<f32>,
    context_refiner: Vec<Block>,
    noise_refiner: Vec<Block>,
    layers: Vec<Block>,
    final_modulation: HostLin,
    final_linear: Dense,
}

impl ZImage {
    /// The noise level's matrices, which are applied on the host.
    pub(crate) fn small(&mut self) -> Vec<Small<'_>> {
        let [a, b] = &mut self.time;
        [("t_embedder.mlp.0", a), ("t_embedder.mlp.2", b), ("final_layer.adaLN_modulation.1", &mut self.final_modulation)].map(|(name, l)| Small { name, held: Held::Host(&mut l.w) }).into()
    }

    /// The matrices held on the device by their weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        let mut out: Vec<Part> = Vec::new();
        out.push(Part::new("cap_embedder.1", &mut self.caption));
        out.push(Part::new("x_embedder", &mut self.picture));
        for (stack, blocks) in [("context_refiner", &mut self.context_refiner), ("noise_refiner", &mut self.noise_refiner), ("layers", &mut self.layers)] {
            for (i, b) in blocks.iter_mut().enumerate() {
                let p = format!("{stack}.{i}");
                let always = [("attention.qkv", &mut b.qkv), ("attention.out", &mut b.out), ("feed_forward.w1", &mut b.w1), ("feed_forward.w2", &mut b.w2), ("feed_forward.w3", &mut b.w3)];
                out.extend(always.into_iter().map(|(name, l)| Part::new(format!("{p}.{name}"), l)));
                if let Some(l) = &mut b.modulation {
                    out.push(Part::new(format!("{p}.adaLN_modulation.0"), l));
                }
            }
        }
        out.push(Part::new("final_layer.linear", &mut self.final_linear));
        out
    }
}

/// The four modulations of one block, for every row.
struct Modulation {
    scale_attention: Vec<f32>,
    gate_attention: Vec<f32>,
    scale_ff: Vec<f32>,
    gate_ff: Vec<f32>,
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

impl<'a> LtxGpu<'a> {
    fn z_block(&self, g: &mut Gguf, p: &str, modulated: bool) -> Result<Block> {
        let norm = |g: &mut Gguf, n: &str| -> Result<CuBuf> { self.f32(&g.read_f32(&format!("{p}.{n}.weight"))?) };
        Ok(Block {
            qkv: self.lin(g, &format!("{p}.attention.qkv"))?,
            out: self.lin(g, &format!("{p}.attention.out"))?,
            q_norm: norm(g, "attention.q_norm")?,
            k_norm: norm(g, "attention.k_norm")?,
            w1: self.lin(g, &format!("{p}.feed_forward.w1"))?,
            w2: self.lin(g, &format!("{p}.feed_forward.w2"))?,
            w3: self.lin(g, &format!("{p}.feed_forward.w3"))?,
            attention_norm1: norm(g, "attention_norm1")?,
            attention_norm2: norm(g, "attention_norm2")?,
            ffn_norm1: norm(g, "ffn_norm1")?,
            ffn_norm2: norm(g, "ffn_norm2")?,
            modulation: modulated.then(|| self.lin(g, &format!("{p}.adaLN_modulation.0"))).transpose()?,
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
        ensure!(dim % HEAD == 0, "a Z-Image model {dim} wide does not divide into heads of {HEAD}");
        let stack = |g: &mut Gguf, name: &str, modulated: bool| -> Result<Vec<Block>> {
            let n = (0..).take_while(|i| g.tensors.contains_key(&format!("{name}.{i}.attention.qkv.weight"))).count();
            ensure!(n > 0, "no {name}.0.attention.qkv.weight: not a Z-Image transformer");
            (0..n).map(|i| self.z_block(g, &format!("{name}.{i}"), modulated).with_context(|| format!("loading {name}.{i}"))).collect()
        };
        let model = ZImage {
            dim,
            text,
            time: [HostLin::load(g, "t_embedder.mlp.0")?, HostLin::load(g, "t_embedder.mlp.2")?],
            caption_norm: self.f32(&g.read_f32("cap_embedder.0.weight")?)?,
            caption: self.z_dense(g, "cap_embedder.1")?,
            picture: self.z_dense(g, "x_embedder")?,
            caption_pad: g.read_f32("cap_pad_token")?,
            picture_pad: g.read_f32("x_pad_token")?,
            context_refiner: stack(g, "context_refiner", false)?,
            noise_refiner: stack(g, "noise_refiner", true)?,
            layers: stack(g, "layers", true)?,
            final_modulation: HostLin::load(g, "final_layer.adaLN_modulation.1")?,
            final_linear: self.z_dense(g, "final_layer.linear")?,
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
        let (dim, heads) = (b.dim(), b.dim() / HEAD);
        let joined = self.alloc(rows * 3 * dim)?;
        self.mm(x, &b.qkv, &joined, rows)?;
        let part = |i: usize| -> Result<CuBuf> {
            let out = self.alloc(rows * dim)?;
            let t = rows * dim;
            self.k("dit_columns", &[(&joined, 0), (&out, 0)], &[(3 * dim) as u32, (i * dim) as u32, dim as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        // the query and key norms are over one head
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);
        let (q, k) = (self.z_rms(&q, &b.q_norm, rows * heads, HEAD)?, self.z_rms(&k, &b.k_norm, rows * heads, HEAD)?);
        for buf in [&q, &k] {
            let t = rows * dim / 2;
            self.k("dit_rope_pairs", &[(buf, 0), (&pe.0, 0), (&pe.1, 0)], &[heads as u32, HEAD as u32, rows as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        }
        // K and V as f16, with the slack the tiled attention kernels read into
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let t = rows * dim;
            let dst = self.gpu.alloc_bytes((rows + 64) * dim * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let (kh, vh) = (half(&k)?, half(&v)?);
        let attended = self.alloc(rows * dim)?;
        let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
        let scale = 1.0 / (HEAD as f32).sqrt();
        self.k(&format!("attention_m_mma_bidir_{HEAD}"), &[(&q, 0), (&kh, 0), (&vh, 0), (&attended, 0)], &[HEAD as u32, dim as u32, rows as u32, 1, scale.to_bits(), heads as u32, rows as u32], grid, block)?;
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

    /// The block's modulations for a noise level embedded as `t`.
    fn z_modulation(&self, b: &Block, t: &CuBuf) -> Result<Option<Modulation>> {
        let Some(lin) = &b.modulation else { return Ok(None) };
        let dim = b.dim();
        let out = self.alloc(4 * dim)?;
        self.mm(t, lin, &out, 1)?;
        let mut all = self.download(&out, 4 * dim)?;
        let mut gate_ff = all.split_off(3 * dim);
        let scale_ff = all.split_off(2 * dim);
        let mut gate_attention = all.split_off(dim);
        for g in gate_attention.iter_mut().chain(&mut gate_ff) {
            *g = g.tanh();
        }
        Ok(Some(Modulation { scale_attention: all, gate_attention, scale_ff, gate_ff }))
    }

    /// One block, adding to `x` (`rows` of the model's width) in place.
    fn z_forward(&self, b: &Block, x: &CuBuf, rows: usize, pe: &(CuBuf, CuBuf), t: &CuBuf) -> Result<()> {
        let dim = b.dim();
        let m = self.z_modulation(b, t)?;
        let zero = vec![0.0; dim];
        let one = vec![1.0; dim];
        let scaled = |y: CuBuf, scale: Option<&Vec<f32>>| -> Result<CuBuf> {
            match scale {
                Some(scale) => self.modulate(&y, scale, &zero, dim, rows, rows),
                None => Ok(y),
            }
        };
        let h = scaled(self.z_rms(x, &b.attention_norm1, rows, dim)?, m.as_ref().map(|m| &m.scale_attention))?;
        let h = self.z_rms(&self.z_attention(b, &h, rows, pe)?, &b.attention_norm2, rows, dim)?;
        self.addcmul(x, &h, m.as_ref().map_or(&one, |m| &m.gate_attention), dim, rows, By::Run(rows))?;
        let h = scaled(self.z_rms(x, &b.ffn_norm1, rows, dim)?, m.as_ref().map(|m| &m.scale_ff))?;
        let h = self.z_rms(&self.z_feed_forward(b, &h, rows)?, &b.ffn_norm2, rows, dim)?;
        self.addcmul(x, &h, m.as_ref().map_or(&one, |m| &m.gate_ff), dim, rows, By::Run(rows))
    }

    fn z_rope(&self, positions: &[[u32; 3]]) -> Result<(CuBuf, CuBuf)> {
        let (cos, sin) = host::rope(positions);
        Ok((self.f32(&cos)?, self.f32(&sin)?))
    }

    /// Rows of the model's width: the embedded tokens, then the pad token up to `rows`.
    fn z_embed(&self, tokens: &CuBuf, with: &Dense, count: usize, pad: &[f32]) -> Result<CuBuf> {
        let dim = with.n;
        let rows = padded(count);
        let mut out = self.download(&self.dense(tokens, with, count)?, count * dim)?;
        for _ in count..rows {
            out.extend_from_slice(pad);
        }
        self.f32(&out)
    }

    /// The velocity of `latent` (`[16][height][width]`) at noise level `sigma` in `[0, 1]`,
    /// for a caption's hidden states `[tokens][text width]`. Sizes are even.
    pub fn zimage_step(&self, z: &ZImage, latent: &[f32], height: usize, width: usize, sigma: f32, caption: &[f32]) -> Result<Vec<f32>> {
        ensure!(height % 2 == 0 && width % 2 == 0 && height * width > 0 && latent.len() == host::CHANNELS * height * width, "a latent of {} values is not 16x{height}x{width}", latent.len());
        ensure!(!caption.is_empty() && caption.len() % z.text == 0, "the caption is not {} wide", z.text);
        let (words, patches) = (caption.len() / z.text, height / 2 * (width / 2));

        // the noise level: the model is given how much of the picture there is
        let mut h = z.time[0].apply(&timestep_embedding((1.0 - sigma) * 1000.0, TIME));
        silu(&mut h);
        let embedded = z.time[1].apply(&h);
        let t = self.f32(&embedded)?;

        let normed = self.z_rms(&self.f32(caption)?, &z.caption_norm, words, z.text)?;
        let text = self.z_embed(&normed, &z.caption, words, &z.caption_pad)?;
        ensure!(TOKEN == z.picture.k, "the picture embedding takes {} values", z.picture.k);
        let picture = self.z_embed(&self.f32(&host::patchify(latent, height, width))?, &z.picture, patches, &z.picture_pad)?;

        let (text_rows, picture_rows) = (padded(words), padded(patches));
        let text_at = host::caption_positions(words);
        let picture_at = host::picture_positions(words, height, width);
        let (text_pe, picture_pe) = (self.z_rope(&text_at)?, self.z_rope(&picture_at)?);
        for b in &z.context_refiner {
            self.z_forward(b, &text, text_rows, &text_pe, &t)?;
        }
        for b in &z.noise_refiner {
            self.z_forward(b, &picture, picture_rows, &picture_pe, &t)?;
        }

        let rows = text_rows + picture_rows;
        let mut joined = self.download(&text, text_rows * z.dim)?;
        joined.extend(self.download(&picture, picture_rows * z.dim)?);
        let x = self.f32(&joined)?;
        let all_pe = self.z_rope(&[text_at, picture_at].concat())?;
        for (i, b) in z.layers.iter().enumerate() {
            self.tick(i, z.layers.len())?;
            self.z_forward(b, &x, rows, &all_pe, &t)?;
        }

        let mut condition = embedded.clone();
        silu(&mut condition);
        let scale = z.final_modulation.apply(&condition);
        let normed = self.alloc(rows * z.dim)?;
        self.k("dit_norm_adaln", &[(&x, 0), (&self.f32(&scale)?, 0), (&self.f32(&vec![0.0; z.dim])?, 0), (&normed, 0)], &[z.dim as u32, rows as u32, 1e-6f32.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.dense(&normed, &z.final_linear, rows)?, rows * TOKEN)?;
        let picture = &out[text_rows * TOKEN..(text_rows + patches) * TOKEN];
        // the model predicts the direction from noise to picture; the velocity is its opposite
        let negated: Vec<f32> = picture.iter().map(|v| -v).collect();
        Ok(host::unpatchify(&negated, height, width))
    }
}
