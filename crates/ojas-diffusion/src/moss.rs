//! The MOSS-Image transformer and the CPU reference of one denoising step. The device pass is
//! `ojas_cuda::moss`; the reference implementation's `moss_image/model.py` is the reference for both.
//!
//! One stream of blocks over the picture's tokens (a token is one latent pixel of 128 channels:
//! FLUX.2's autoencoder, already packed), then the caption's, then the reference pictures'.
//! Every block takes its modulation from one linear layer over the noise level's embedding that
//! all blocks share; the norms are RMS norms whose weights multiply the modulated scale, the
//! rotary turns split halves of a head over four axes (reference index, frame, row, column), and the
//! feed-forward is a soft-capped gated activation of the two halves of one projection. A
//! small adapter of two blocks without modulation maps the text encoder's states first.

use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;

use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{add_gated, attention, rms_norm, silu, Lin};

/// Width of the embedded noise level.
pub const TIME: usize = 256;
pub const EPS: f32 = 1e-6;
/// Every head is this wide; the four rotary axes take a quarter each.
pub const HEAD: usize = 128;
const THETA: f64 = 10000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub dim: usize,
    pub ffn: usize,
    pub heads: usize,
    pub layers: usize,
    /// Width of a caption row (the text encoder's last layer).
    pub text: usize,
    /// Latent channels (128 in the released model).
    pub channels: usize,
    pub fused_qkv: bool,
}

impl Config {
    pub fn from_weights(g: &Gguf) -> Result<Config> {
        Config::read_shapes(g)
    }

    fn read_shapes(g: &Gguf) -> Result<Config> {
        // dims are (inputs, outputs) as `shape_of` reads them
        let shape = |name: &str| -> Result<(usize, usize)> {
            let d = &g.tensors.get(name).with_context(|| format!("no tensor {name}: not a MOSS-Image transformer"))?.dims;
            ensure!(d.len() == 2, "{name} is {d:?}");
            Ok((d[0] as usize, d[1] as usize))
        };
        let (k, n) = shape("shared_block_modulation.weight")?;
        ensure!(n == 6 * k, "shared_block_modulation is {k}x{n}");
        let dim = k;
        let ffn = shape("layers.0.proj.ffn_up_gate.weight")?.1 / 2;
        let layers = (0..).take_while(|i| g.tensors.contains_key(&format!("layers.{i}.proj.ffn_down.weight"))).count();
        ensure!(layers > 0 && dim % HEAD == 0, "{layers} blocks, {dim} wide");
        Ok(Config {
            dim,
            ffn,
            heads: dim / HEAD,
            layers,
            text: shape("text_embedder.proj.weight")?.0,
            channels: shape("video_embedder.weight")?.0,
            fused_qkv: g.tensors.contains_key("layers.0.proj.qkv.weight"),
        })
    }

    /// `(cos, sin)` `[tokens][64]` for tokens at (reference, frame, row, column): the four axes
    /// of 32 take 16 frequencies each, one after the other.
    pub fn rope(&self, positions: &[[f32; 4]]) -> (Vec<f32>, Vec<f32>) {
        rope(positions)
    }
}

/// See [`Config::rope`].
pub fn rope(positions: &[[f32; 4]]) -> (Vec<f32>, Vec<f32>) {
    let axis = HEAD / 4;
    let omega: Vec<(usize, f64)> = (0..4).flat_map(|a| (0..axis / 2).map(move |i| (a, 1.0 / THETA.powf((2 * i) as f64 / axis as f64)))).collect();
    let (mut cos, mut sin) = (Vec::with_capacity(positions.len() * HEAD / 2), Vec::with_capacity(positions.len() * HEAD / 2));
    for p in positions {
        for &(a, w) in &omega {
            let angle = f64::from(p[a]) * w;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

/// The tokens' positions: the picture's `height * width` first, rows and columns centred on
/// zero and the frame after the caption's; then the caption's, frames `0..words`.
pub fn positions(words: usize, height: usize, width: usize) -> Vec<[f32; 4]> {
    let centre = |i: usize, n: usize| i as f32 - (n as f32 - 1.0) / 2.0;
    let mut out: Vec<[f32; 4]> = (0..height * width).map(|i| [0.0, words as f32, centre(i / width, height), centre(i % width, width)]).collect();
    out.extend((0..words).map(|i| [0.0, i as f32, 0.0, 0.0]));
    out
}

/// A latent `[channels][height][width]` as `[height * width][channels]`.
pub fn tokens(latent: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let n = height * width;
    (0..n).flat_map(|t| (0..channels).map(move |c| latent[c * n + t])).collect()
}

/// The inverse of [`tokens`].
pub fn untokens(rows: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let n = height * width;
    (0..channels * n).map(|i| rows[(i % n) * channels + i / n]).collect()
}

/// Turn each head's split halves in place (element `i` pairs with `i + head / 2`); `x` is
/// `[rows][heads * head]` and `(cos, sin)` `[rows][head / 2]`.
pub fn apply_rope_split(x: &mut [f32], (cos, sin): &(Vec<f32>, Vec<f32>), heads: usize) {
    let half = HEAD / 2;
    for (t, row) in x.chunks_exact_mut(heads * HEAD).enumerate() {
        for h in row.chunks_exact_mut(HEAD) {
            for i in 0..half {
                let (a, b, c, s) = (h[i], h[i + half], cos[t * half + i], sin[t * half + i]);
                h[i] = c * a - s * b;
                h[i + half] = s * a + c * b;
            }
        }
    }
}

/// `4 tanh(gate / 4) * sigmoid(gate) * 25 tanh(hidden / 25)`
pub fn situ(hidden: f32, gate: f32) -> f32 {
    4.0 * (gate / 4.0).tanh() / (1.0 + (-gate).exp()) * (25.0 * (hidden / 25.0).tanh())
}

/// `rms(x) * w * (1 + scale) + shift`, the same scale and shift for every row.
pub fn rms_adaln(x: &[f32], w: &[f32], scale: &[f32], shift: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    rms_norm(&mut out, w, EPS);
    for row in out.chunks_exact_mut(w.len()) {
        for (i, v) in row.iter_mut().enumerate() {
            *v = *v * (1.0 + scale[i]) + shift[i];
        }
    }
    out
}

/// `[rows][from .. from + count]` of rows `width` wide.
fn columns(x: &[f32], width: usize, from: usize, count: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| r[from..from + count].iter().copied()).collect()
}

/// The attention and the feed-forward, which both kinds of block share.
struct Core {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    qkv: Qkv,
    out: Lin,
}

enum Qkv {
    Joined(Lin),
    Split { q: Lin, k: Lin, v: Lin },
}

impl Qkv {
    fn apply(&self, x: &[f32], d: usize) -> [Vec<f32>; 3] {
        match self {
            Qkv::Joined(l) => {
                let y = l.apply(x);
                [columns(&y, 3 * d, 0, d), columns(&y, 3 * d, d, d), columns(&y, 3 * d, 2 * d, d)]
            }
            Qkv::Split { q, k, v } => [q.apply(x), k.apply(x), v.apply(x)],
        }
    }
}

struct Block {
    core: Core,
    up_gate: Lin,
    down: Lin,
}

/// The adapter's block: biases everywhere, and a feed-forward of three matrices.
struct TextBlock {
    core: Core,
    gate: Lin,
    up: Lin,
    down: Lin,
}

pub struct Model {
    pub config: Config,
    video_embedder: Lin,
    text_proj: Lin,
    text_blocks: Vec<TextBlock>,
    time: [Lin; 2],
    modulation: Lin,
    layers: Vec<Block>,
    final_norm: Vec<f32>,
    final_linear: Lin,
    head_modulation: Lin,
}

fn vector(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    g.read_f32(name)
}

impl Core {
    fn attend(&self, c: &Config, x: &[f32], pe: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let d = c.dim;
        let [mut q, mut k, v] = self.qkv.apply(x, d);
        rms_norm(&mut q, &self.q_norm, EPS);
        rms_norm(&mut k, &self.k_norm, EPS);
        apply_rope_split(&mut q, pe, c.heads);
        apply_rope_split(&mut k, pe, c.heads);
        self.out.apply(&attention(&q, &k, &v, c.heads, c.heads, HEAD, 0))
    }
}

impl Model {
    pub fn load(g: &mut Gguf) -> Result<Model> {
        let c = Config::read_shapes(g)?;
        let core = |g: &mut Gguf, p: &str, text: bool| -> Result<Core> {
            Ok(Core {
                norm1: vector(g, &format!("{p}.norm1.weight"))?,
                norm2: vector(g, &format!("{p}.norm2.weight"))?,
                q_norm: vector(g, &format!("{p}.q_norm.weight"))?,
                k_norm: vector(g, &format!("{p}.k_norm.weight"))?,
                qkv: if text {
                    Qkv::Joined(Lin::load(g, &format!("{p}.qkv"))?)
                } else if c.fused_qkv {
                    Qkv::Joined(Lin::load(g, &format!("{p}.proj.qkv"))?)
                } else {
                    Qkv::Split { q: Lin::load(g, &format!("{p}.proj.q"))?, k: Lin::load(g, &format!("{p}.proj.k"))?, v: Lin::load(g, &format!("{p}.proj.v"))? }
                },
                out: Lin::load(g, &if text { format!("{p}.proj") } else { format!("{p}.proj.o") })?,
            })
        };
        let text_blocks = (0..2)
            .map(|i| {
                let p = format!("text_embedder.blocks.{i}");
                Ok(TextBlock { core: core(g, &p, true)?, gate: Lin::load(g, &format!("{p}.ffn_gate"))?, up: Lin::load(g, &format!("{p}.ffn_up"))?, down: Lin::load(g, &format!("{p}.ffn_down"))? })
            })
            .collect::<Result<_>>()?;
        let layers = (0..c.layers)
            .map(|i| {
                let p = format!("layers.{i}");
                Ok(Block { core: core(g, &p, false)?, up_gate: Lin::load(g, &format!("{p}.proj.ffn_up_gate"))?, down: Lin::load(g, &format!("{p}.proj.ffn_down"))? })
            })
            .collect::<Result<_>>()?;
        Ok(Model {
            config: c,
            video_embedder: Lin::load(g, "video_embedder")?,
            text_proj: Lin::load(g, "text_embedder.proj")?,
            text_blocks,
            time: [Lin::load(g, "time_embedding.0")?, Lin::load(g, "time_embedding.2")?],
            modulation: Lin::load(g, "shared_block_modulation")?,
            layers,
            final_norm: vector(g, "final_norm_video.weight")?,
            final_linear: Lin::load(g, "final_linear_video")?,
            head_modulation: Lin::load(g, "video_head_modulation")?,
        })
    }

    /// The caption's rows `[words][dim]` through the adapter; `pe` are the caption's own rotary rows.
    pub fn text(&self, context: &[f32], pe: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let c = &self.config;
        let mut x = self.text_proj.apply(context);
        for b in &self.text_blocks {
            let h = {
                let mut h = x.clone();
                rms_norm(&mut h, &b.core.norm1, EPS);
                h
            };
            let a = b.core.attend(c, &h, pe);
            x.iter_mut().zip(a).for_each(|(x, a)| *x += a);
            let mut y = x.clone();
            rms_norm(&mut y, &b.core.norm2, EPS);
            let (gate, up) = (b.gate.apply(&y), b.up.apply(&y));
            let s: Vec<f32> = up.iter().zip(&gate).map(|(&h, &g)| situ(h, g)).collect();
            let f = b.down.apply(&s);
            x.iter_mut().zip(f).for_each(|(x, f)| *x += f);
        }
        x
    }

    /// The velocity of `latent_in` (`[channels][height][width]`) at noise level `sigma` for the
    /// caption's states `[words][text]`.
    pub fn step(&self, latent_in: &[f32], height: usize, width: usize, sigma: f32, context: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        ensure!(latent_in.len() == c.channels * height * width && !latent_in.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent_in.len(), c.channels);
        ensure!(!context.is_empty() && context.len() % c.text == 0, "the caption is not {} wide", c.text);
        let (d, f) = (c.dim, c.ffn);
        let words = context.len() / c.text;
        let images = height * width;

        let mut vec = self.time[0].apply(&timestep_embedding(sigma * 1000.0, TIME));
        silu(&mut vec);
        let vec = self.time[1].apply(&vec);
        let mods = self.modulation.apply(&vec);
        let part = |i: usize| &mods[i * d..(i + 1) * d];
        let head = self.head_modulation.apply(&vec);
        let (head_shift, head_scale) = head.split_at(d);

        let positions = positions(words, height, width);
        let pe = c.rope(&positions);
        let text_pe = (pe.0[images * HEAD / 2..].to_vec(), pe.1[images * HEAD / 2..].to_vec());
        let img = self.video_embedder.apply(&tokens(latent_in, c.channels, height, width));
        let mut x = [img, self.text(context, &text_pe)].concat();

        for b in &self.layers {
            let h = rms_adaln(&x, &b.core.norm1, part(1), part(0));
            let a = b.core.attend(c, &h, &pe);
            add_gated(&mut x, &a, part(2));
            let h = rms_adaln(&x, &b.core.norm2, part(4), part(3));
            let y = b.up_gate.apply(&h);
            let s: Vec<f32> = y.chunks_exact(2 * f).flat_map(|r| (0..f).map(|i| situ(r[i], r[f + i]))).collect();
            add_gated(&mut x, &b.down.apply(&s), part(5));
        }

        let normed = rms_adaln(&x[..images * d], &self.final_norm, head_scale, head_shift);
        Ok(untokens(&self.final_linear.apply(&normed), c.channels, height, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_come_back() {
        let x: Vec<f32> = (0..3 * 4 * 5).map(|i| i as f32).collect();
        let t = tokens(&x, 3, 4, 5);
        assert_eq!(&t[..3], [0.0, 20.0, 40.0]);
        assert_eq!(untokens(&t, 3, 4, 5), x);
    }

    #[test]
    fn positions_centre_the_grid() {
        let p = positions(2, 2, 3);
        assert_eq!(p[0], [0.0, 2.0, -0.5, -1.0]);
        assert_eq!(p[5], [0.0, 2.0, 0.5, 1.0]);
        assert_eq!(p[6], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(p[7], [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn the_cap_keeps_large_values_finite() {
        assert!(situ(1e6, 1e6).is_finite());
        assert!((situ(0.0, 3.0)).abs() < 1e-12);
    }
}
