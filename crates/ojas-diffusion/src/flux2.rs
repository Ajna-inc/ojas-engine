//! The FLUX.2 transformer (klein): the latent as tokens, the positions, and the CPU
//! reference of one denoising step. The device pass is `ojas_cuda::flux2`; the reference implementation's
//! `flux/model.py` and `flux/layers.py` are the reference for both.

use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;

use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{add_gated, apply_rope, attention, layer_norm_mod, rms_norm, rope, shape_of, silu, Lin};

/// Width of the embedded noise level.
pub const TIME: usize = 256;
/// The q/k norm's epsilon: the reference framework's default for single precision.
pub const QK_EPS: f32 = f32::EPSILON;
pub const NORM_EPS: f32 = 1e-6;
const THETA: f64 = 2000.0;

/// The model's shape, read from its weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub head: usize,
    /// Width inside the feed-forward, after the gate has halved it.
    pub mlp: usize,
    /// Width of the text encoder's states (klein: three Qwen3 layers side by side).
    pub context: usize,
    /// Latent channels; a token is one latent pixel.
    pub channels: usize,
    pub double: usize,
    pub single: usize,
}

impl Config {
    pub fn from_weights(g: &Gguf) -> Result<Self> {
        let (channels, hidden) = shape_of(g, "img_in")?;
        let context = shape_of(g, "txt_in")?.0;
        let head = g.tensors.get("single_blocks.0.norm.query_norm.scale").context("no single_blocks.0.norm.query_norm.scale: not a FLUX.2 transformer")?.dims[0] as usize;
        let count = |prefix: &str, of: &str| (0..).take_while(|i| g.tensors.contains_key(&format!("{prefix}.{i}.{of}"))).count();
        let (double, single) = (count("double_blocks", "img_attn.qkv.weight"), count("single_blocks", "linear1.weight"));
        ensure!(double > 0 && single > 0 && hidden % head == 0, "{double} double and {single} single blocks, {hidden} wide in heads of {head}");
        let mlp = shape_of(g, "double_blocks.0.img_mlp.2")?.0;
        ensure!(shape_of(g, "single_blocks.0.linear1")?.1 == 3 * hidden + 2 * mlp, "single_blocks.0.linear1 does not hold q, k, v and a gated feed-forward");
        Ok(Config { hidden, heads: hidden / head, head, mlp, context, channels, double, single })
    }

    /// Rotary axes (reference index, row, column, text token): a quarter of a head each.
    pub fn axes(&self) -> [usize; 4] {
        [self.head / 4; 4]
    }

    pub fn rope(&self, positions: &[[u32; 4]]) -> (Vec<f32>, Vec<f32>) {
        rope(positions, &self.axes(), THETA)
    }
}

/// The caption's positions: only the last axis counts.
pub fn text_positions(tokens: usize) -> Vec<[u32; 4]> {
    (0..tokens).map(|i| [0, 0, 0, i as u32]).collect()
}

/// The picture's positions, row by row.
pub fn picture_positions(height: usize, width: usize) -> Vec<[u32; 4]> {
    (0..height * width).map(|i| [0, (i / width) as u32, (i % width) as u32, 0]).collect()
}

/// A latent `[channels][height][width]` as `[height * width][channels]`.
pub fn tokens(latent: &[f32], channels: usize) -> Vec<f32> {
    let pixels = latent.len() / channels;
    (0..latent.len()).map(|i| latent[(i % channels) * pixels + i / channels]).collect()
}

/// The inverse of [`tokens`].
pub fn latent(tokens: &[f32], channels: usize) -> Vec<f32> {
    let pixels = tokens.len() / channels;
    (0..tokens.len()).map(|i| tokens[(i % pixels) * channels + i / pixels]).collect()
}

/// One stream of a double block.
struct Stream {
    qkv: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    proj: Lin,
    up: Lin,
    down: Lin,
}

struct Single {
    linear1: Lin,
    linear2: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

pub struct Model {
    pub config: Config,
    img_in: Lin,
    txt_in: Lin,
    time: [Lin; 2],
    /// FLUX.2 dev's guidance embedding, added to the noise level's when a guidance is given.
    guidance: Option<[Lin; 2]>,
    double_mod: [Lin; 2],
    single_mod: Lin,
    double: Vec<[Stream; 2]>,
    single: Vec<Single>,
    final_mod: Lin,
    final_linear: Lin,
}

/// `[rows][from .. from + count]` of rows `width` wide.
fn columns(x: &[f32], width: usize, from: usize, count: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| r[from..from + count].iter().copied()).collect()
}

/// `silu(x[..half]) * x[half..]` over each row of `2 * half`, from column `from`.
fn gated(x: &[f32], width: usize, from: usize, half: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| (0..half).map(move |i| r[from + i] / (1.0 + (-r[from + i]).exp()) * r[from + half + i])).collect()
}

impl Model {
    pub fn load(g: &mut Gguf) -> Result<Self> {
        let c = Config::from_weights(g)?;
        let stream = |g: &mut Gguf, i: usize, s: &str| -> Result<Stream> {
            let p = format!("double_blocks.{i}.{s}");
            Ok(Stream {
                qkv: Lin::load(g, &format!("{p}_attn.qkv"))?,
                q_norm: g.read_f32(&format!("{p}_attn.norm.query_norm.scale"))?,
                k_norm: g.read_f32(&format!("{p}_attn.norm.key_norm.scale"))?,
                proj: Lin::load(g, &format!("{p}_attn.proj"))?,
                up: Lin::load(g, &format!("{p}_mlp.0"))?,
                down: Lin::load(g, &format!("{p}_mlp.2"))?,
            })
        };
        let double = (0..c.double).map(|i| Ok([stream(g, i, "img")?, stream(g, i, "txt")?])).collect::<Result<_>>()?;
        let single = (0..c.single)
            .map(|i| {
                let p = format!("single_blocks.{i}");
                Ok(Single {
                    linear1: Lin::load(g, &format!("{p}.linear1"))?,
                    linear2: Lin::load(g, &format!("{p}.linear2"))?,
                    q_norm: g.read_f32(&format!("{p}.norm.query_norm.scale"))?,
                    k_norm: g.read_f32(&format!("{p}.norm.key_norm.scale"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Model {
            config: c,
            img_in: Lin::load(g, "img_in")?,
            txt_in: Lin::load(g, "txt_in")?,
            time: [Lin::load(g, "time_in.in_layer")?, Lin::load(g, "time_in.out_layer")?],
            guidance: if g.tensors.contains_key("guidance_in.in_layer.weight") { Some([Lin::load(g, "guidance_in.in_layer")?, Lin::load(g, "guidance_in.out_layer")?]) } else { None },
            double_mod: [Lin::load(g, "double_stream_modulation_img.lin")?, Lin::load(g, "double_stream_modulation_txt.lin")?],
            single_mod: Lin::load(g, "single_stream_modulation.lin")?,
            double,
            single,
            final_mod: Lin::load(g, "final_layer.adaLN_modulation.1")?,
            final_linear: Lin::load(g, "final_layer.linear")?,
        })
    }

    /// The velocity of `latent_in` (`[channels][height][width]`) at noise level `sigma`, for
    /// the text encoder's states `[tokens][context]` (the reference implementation pads them to 512 tokens).
    pub fn step(&self, latent_in: &[f32], height: usize, width: usize, sigma: f32, context: &[f32]) -> Result<Vec<f32>> {
        self.step_guided(latent_in, height, width, sigma, None, context)
    }

    /// [`Self::step`] with the guidance value of the distilled-guidance models (FLUX.2 dev).
    pub fn step_guided(&self, latent_in: &[f32], height: usize, width: usize, sigma: f32, guidance: Option<f32>, context: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        ensure!(latent_in.len() == c.channels * height * width && !latent_in.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent_in.len(), c.channels);
        ensure!(!context.is_empty() && context.len() % c.context == 0, "the caption is not {} wide", c.context);
        let (d, m, head) = (c.hidden, c.mlp, c.head);
        let words = context.len() / c.context;

        let mut h = self.time[0].apply(&timestep_embedding(sigma * 1000.0, TIME));
        silu(&mut h);
        let mut vec = self.time[1].apply(&h);
        if let (Some([a, b]), Some(guidance)) = (&self.guidance, guidance) {
            let mut h = a.apply(&timestep_embedding(guidance * 1000.0, TIME));
            silu(&mut h);
            vec.iter_mut().zip(b.apply(&h)).for_each(|(v, g)| *v += g);
        }
        silu(&mut vec);
        // shift, scale, gate, twice over for a double block
        let img_mod = self.double_mod[0].apply(&vec);
        let txt_mod = self.double_mod[1].apply(&vec);
        let single_mod = self.single_mod.apply(&vec);

        let mut img = self.img_in.apply(&tokens(latent_in, c.channels));
        let mut txt = self.txt_in.apply(context);
        let text_at = text_positions(words);
        let pe = c.rope(&[text_at, picture_positions(height, width)].concat());

        for block in &self.double {
            let part = |modulation: &'_ [f32], i: usize| modulation[i * d..(i + 1) * d].to_vec();
            // text rows go first in the joint attention
            let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
            for (x, s, modulation) in [(&txt, &block[1], &txt_mod), (&img, &block[0], &img_mod)] {
                let qkv = s.qkv.apply(&layer_norm_mod(x, &part(modulation, 1), &part(modulation, 0), NORM_EPS));
                let mut sq = columns(&qkv, 3 * d, 0, d);
                let mut sk = columns(&qkv, 3 * d, d, d);
                rms_norm(&mut sq, &s.q_norm, QK_EPS);
                rms_norm(&mut sk, &s.k_norm, QK_EPS);
                q.extend(sq);
                k.extend(sk);
                v.extend(columns(&qkv, 3 * d, 2 * d, d));
            }
            apply_rope(&mut q, &pe, c.heads, head);
            apply_rope(&mut k, &pe, c.heads, head);
            let out = attention(&q, &k, &v, c.heads, c.heads, head, 0);
            let (txt_out, img_out) = out.split_at(words * d);
            for (x, s, modulation, out) in [(&mut img, &block[0], &img_mod, img_out), (&mut txt, &block[1], &txt_mod, txt_out)] {
                add_gated(x, &s.proj.apply(out), &part(modulation, 2));
                let up = s.up.apply(&layer_norm_mod(x, &part(modulation, 4), &part(modulation, 3), NORM_EPS));
                add_gated(x, &s.down.apply(&gated(&up, 2 * m, 0, m)), &part(modulation, 5));
            }
        }

        let mut x = [txt, img].concat();
        let (shift, rest) = single_mod.split_at(d);
        let (scale, gate) = rest.split_at(d);
        for block in &self.single {
            let y = block.linear1.apply(&layer_norm_mod(&x, scale, shift, NORM_EPS));
            let w = 3 * d + 2 * m;
            let (mut q, mut k, v) = (columns(&y, w, 0, d), columns(&y, w, d, d), columns(&y, w, 2 * d, d));
            rms_norm(&mut q, &block.q_norm, QK_EPS);
            rms_norm(&mut k, &block.k_norm, QK_EPS);
            apply_rope(&mut q, &pe, c.heads, head);
            apply_rope(&mut k, &pe, c.heads, head);
            let out = attention(&q, &k, &v, c.heads, c.heads, head, 0);
            let ff = gated(&y, w, 3 * d, m);
            let joined: Vec<f32> = out.chunks_exact(d).zip(ff.chunks_exact(m)).flat_map(|(a, f)| a.iter().chain(f).copied()).collect();
            add_gated(&mut x, &block.linear2.apply(&joined), gate);
        }

        // shift before scale here
        let last = self.final_mod.apply(&vec);
        let (shift, scale) = last.split_at(d);
        let out = self.final_linear.apply(&layer_norm_mod(&x[words * d..], scale, shift, NORM_EPS));
        Ok(latent(&out, self.final_linear.n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_one_latent_pixel() {
        let x: Vec<f32> = (0..3 * 2 * 4).map(|i| i as f32).collect();
        let t = tokens(&x, 3);
        assert_eq!(&t[..3], [x[0], x[8], x[16]]);
        assert_eq!(latent(&t, 3), x);
    }

    #[test]
    fn positions_of_text_and_picture() {
        assert_eq!(text_positions(2)[1], [0, 0, 0, 1]);
        assert_eq!(picture_positions(2, 3)[4], [0, 1, 1, 0]);
    }
}
