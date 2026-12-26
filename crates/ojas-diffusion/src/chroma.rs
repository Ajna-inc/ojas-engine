//! The Chroma transformer: FLUX.1's double and single blocks with their modulation linears
//! taken out. One small network (the "approximator") makes all of the modulations from the noise
//! level, the guidance scale and an index; the reference implementation's `chroma/model.py` is the reference. The
//! device pass is `ojas_cuda::chroma`.
//!
//! Differences from FLUX.1 (`crate::flux1`): no pooled CLIP vector and no guidance embedder (the
//! guidance scale goes through the approximator and is 0 in practice; classifier-free guidance is
//! real), no per-block modulation weights, no final modulation linear; every block takes its
//! shift, scale and gate from the rows of the approximator's output.
//!
//! The approximator reads 344 rows, one per modulation vector: 3 for each single block, 6 for the
//! picture and 6 for the caption of each double block, and 2 for the last layer's shift and
//! scale, which are the last two rows of the 344 whatever the depth.

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;

use crate::flux1::{columns, gelu_tanh, patches, picture_positions, prefix_of, read, text_positions, unpatch, Lin, AXES, NORM_EPS, PATCH, QK_EPS, THETA};
use crate::mmdit::{add_gated, apply_rope, attention, layer_norm_mod, rms_norm, rope, silu};

/// Rows of the approximator's output.
pub const MODS: usize = 344;
/// Widths of the embedded noise level, guidance and index.
pub const TIME: usize = 16;
pub const INDEX: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub head: usize,
    pub mlp: usize,
    /// Width of a caption row (T5-XXL's states).
    pub context: usize,
    pub channels: usize,
    pub double: usize,
    pub single: usize,
    /// The approximator's width and depth.
    pub approx_hidden: usize,
    pub approx_layers: usize,
}

impl Config {
    pub fn read(ix: &SafeIndex) -> Result<Config> {
        let p = prefix_of(ix);
        let shape = |n: &str| -> Result<Vec<usize>> { Ok(ix.shape(&format!("{p}{n}.weight"))?.to_vec()) };
        let img_in = shape("img_in").context("not a Chroma transformer")?;
        ensure!(img_in.len() == 2 && img_in[1] % (PATCH * PATCH) == 0, "img_in is {img_in:?}");
        let hidden = img_in[0];
        let q = |stem: &str| ["scale", "weight"].into_iter().find_map(|s| ix.shape(&format!("{p}{stem}.{s}")).ok().map(|v| v[0]));
        let head = q("single_blocks.0.norm.query_norm").context("not a Chroma transformer: no qk norm in single block 0")?;
        ensure!(head == AXES.iter().sum::<usize>() && hidden % head == 0, "heads of {head}: Chroma has heads of {}", AXES.iter().sum::<usize>());
        let count = |stem: &str, of: &str| (0..).take_while(|i| ix.contains(&format!("{p}{stem}.{i}.{of}"))).count();
        let (double, single) = (count("double_blocks", "img_attn.qkv.weight"), count("single_blocks", "linear1.weight"));
        ensure!(double > 0 && single > 0, "{double} double and {single} single blocks");
        let approx_layers = count("distilled_guidance_layer.layers", "in_layer.weight");
        ensure!(approx_layers > 0, "no distilled_guidance_layer: not Chroma");
        let in_proj = shape("distilled_guidance_layer.in_proj")?;
        ensure!(in_proj[1] == 2 * TIME + INDEX, "the approximator reads {} values, Chroma's reads {}", in_proj[1], 2 * TIME + INDEX);
        ensure!(shape("distilled_guidance_layer.out_proj")?[0] == hidden, "the approximator makes vectors of {}, not {hidden}", shape("distilled_guidance_layer.out_proj")?[0]);
        ensure!(3 * single + 12 * double + 2 <= MODS, "{single} single and {double} double blocks need more than {MODS} modulations");
        Ok(Config {
            hidden,
            heads: hidden / head,
            head,
            mlp: shape("double_blocks.0.img_mlp.0")?[0],
            context: shape("txt_in")?[1],
            channels: img_in[1] / (PATCH * PATCH),
            double,
            single,
            approx_hidden: in_proj[0],
            approx_layers,
        })
    }

    /// Row of the modulation of a single block: its shift, then scale, then gate.
    pub fn single_row(&self, i: usize) -> usize {
        3 * i
    }
    /// Row of the attention modulation of a double block's picture (`stream` 0) or caption (1);
    /// the feed-forward's follows, three rows on.
    pub fn double_row(&self, i: usize, stream: usize) -> usize {
        3 * self.single + 6 * i + stream * 6 * self.double
    }
    /// Rows of the last layer's shift and scale.
    pub fn final_row(&self) -> usize {
        MODS - 2
    }
}

/// The approximator's inputs, one row each: the embedded noise level and guidance scale (both as
/// The reference implementation embeds them, times 1000) and the embedded index, `[344][2 * 16 + 32]`.
pub fn approximator_input(sigma: f32, guidance: f32) -> Vec<f32> {
    let head = [embed(sigma * 1000.0, TIME), embed(guidance * 1000.0, TIME)].concat();
    (0..MODS).flat_map(|i| head.iter().copied().chain(embed(i as f32 * 1000.0, INDEX))).collect()
}

/// The reference implementation's `timestep_embedding` of an already scaled `t`: cosines then sines, in the order of its float32 arithmetic.
pub fn embed(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let log = -(10000.0f64.ln() as f32);
    let freq = |i: usize| (log * i as f32 / half as f32).exp();
    (0..half).map(|i| (t * freq(i)).cos()).chain((0..half).map(|i| (t * freq(i)).sin())).collect()
}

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
    in_proj: Lin,
    layers: Vec<[Lin; 2]>,
    norms: Vec<Vec<f32>>,
    out_proj: Lin,
    double: Vec<[Stream; 2]>,
    single: Vec<Single>,
    final_linear: Lin,
}

/// A norm's weight, which the files call `scale` (or `weight`).
pub fn norm_weight(ix: &SafeIndex, p: &str, stem: &str) -> Result<Vec<f32>> {
    let name = ["scale", "weight"].into_iter().map(|s| format!("{p}{stem}.{s}")).find(|n| ix.contains(n)).with_context(|| format!("no {stem}.scale"))?;
    read(ix, &name)
}

impl Model {
    pub fn load(ix: &SafeIndex) -> Result<Model> {
        let c = Config::read(ix)?;
        let p = prefix_of(ix);
        let lin = |stem: &str| Lin::load(ix, p, stem);
        let norm = |stem: &str| norm_weight(ix, p, stem);
        let stream = |i: usize, s: &str| -> Result<Stream> {
            let b = format!("double_blocks.{i}");
            Ok(Stream {
                qkv: lin(&format!("{b}.{s}_attn.qkv"))?,
                q_norm: norm(&format!("{b}.{s}_attn.norm.query_norm"))?,
                k_norm: norm(&format!("{b}.{s}_attn.norm.key_norm"))?,
                proj: lin(&format!("{b}.{s}_attn.proj"))?,
                up: lin(&format!("{b}.{s}_mlp.0"))?,
                down: lin(&format!("{b}.{s}_mlp.2"))?,
            })
        };
        let g = "distilled_guidance_layer";
        Ok(Model {
            config: c,
            img_in: lin("img_in")?,
            txt_in: lin("txt_in")?,
            in_proj: lin(&format!("{g}.in_proj"))?,
            layers: (0..c.approx_layers).map(|i| Ok([lin(&format!("{g}.layers.{i}.in_layer"))?, lin(&format!("{g}.layers.{i}.out_layer"))?])).collect::<Result<_>>()?,
            norms: (0..c.approx_layers).map(|i| norm(&format!("{g}.norms.{i}"))).collect::<Result<_>>()?,
            out_proj: lin(&format!("{g}.out_proj"))?,
            double: (0..c.double).map(|i| Ok([stream(i, "img")?, stream(i, "txt")?])).collect::<Result<_>>()?,
            single: (0..c.single)
                .map(|i| {
                    let b = format!("single_blocks.{i}");
                    Ok(Single { linear1: lin(&format!("{b}.linear1"))?, linear2: lin(&format!("{b}.linear2"))?, q_norm: norm(&format!("{b}.norm.query_norm"))?, k_norm: norm(&format!("{b}.norm.key_norm"))? })
                })
                .collect::<Result<_>>()?,
            final_linear: lin("final_layer.linear")?,
        })
    }

    /// The 344 modulation vectors, `[344][hidden]`, for a noise level and a guidance scale.
    pub fn modulations(&self, sigma: f32, guidance: f32) -> Vec<f32> {
        let mut x = self.in_proj.apply(&approximator_input(sigma, guidance));
        for (layer, norm) in self.layers.iter().zip(&self.norms) {
            let mut h = x.clone();
            rms_norm(&mut h, norm, QK_EPS);
            let mut h = layer[0].apply(&h);
            silu(&mut h);
            let h = layer[1].apply(&h);
            x.iter_mut().zip(h).for_each(|(x, h)| *x += h);
        }
        self.out_proj.apply(&x)
    }

    /// The velocity of `latent_in` (`[channels][height][width]`, sides even) at noise level `sigma`
    /// for the caption's states `[tokens][context]`.
    pub fn step(&self, latent_in: &[f32], height: usize, width: usize, sigma: f32, guidance: f32, context: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        ensure!(height % PATCH == 0 && width % PATCH == 0, "a latent of {height}x{width}: the sides must be even");
        ensure!(latent_in.len() == c.channels * height * width && !latent_in.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent_in.len(), c.channels);
        ensure!(!context.is_empty() && context.len() % c.context == 0, "the caption is not {} wide", c.context);
        let (d, m, head) = (c.hidden, c.mlp, c.head);
        let words = context.len() / c.context;
        let mods = self.modulations(sigma, guidance);
        let row = |r: usize| mods[r * d..(r + 1) * d].to_vec();

        let mut img = self.img_in.apply(&patches(latent_in, c.channels, height, width));
        let mut txt = self.txt_in.apply(context);
        let (cos, sin) = rope(&[text_positions(words), picture_positions(height / PATCH, width / PATCH)].concat(), &AXES, THETA);
        let pe = (cos, sin);

        for (i, block) in self.double.iter().enumerate() {
            // shift, scale, gate of the attention, then of the feed-forward: rows of the picture, then of the caption
            let part = |s: usize, j: usize| row(c.double_row(i, s) + j);
            let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
            for (s, x) in [(1, &txt), (0, &img)] {
                let st = &block[s];
                let qkv = st.qkv.apply(&layer_norm_mod(x, &part(s, 1), &part(s, 0), NORM_EPS));
                let mut sq = columns(&qkv, 3 * d, 0, d);
                let mut sk = columns(&qkv, 3 * d, d, d);
                rms_norm(&mut sq, &st.q_norm, QK_EPS);
                rms_norm(&mut sk, &st.k_norm, QK_EPS);
                q.extend(sq);
                k.extend(sk);
                v.extend(columns(&qkv, 3 * d, 2 * d, d));
            }
            apply_rope(&mut q, &pe, c.heads, head);
            apply_rope(&mut k, &pe, c.heads, head);
            let out = attention(&q, &k, &v, c.heads, c.heads, head, 0);
            let (txt_out, img_out) = out.split_at(words * d);
            for (s, x, out) in [(0, &mut img, img_out), (1, &mut txt, txt_out)] {
                let st = &block[s];
                add_gated(x, &st.proj.apply(out), &part(s, 2));
                let mut up = st.up.apply(&layer_norm_mod(x, &part(s, 4), &part(s, 3), NORM_EPS));
                gelu_tanh(&mut up);
                add_gated(x, &st.down.apply(&up), &part(s, 5));
            }
        }

        let mut x = [txt, img].concat();
        for (i, block) in self.single.iter().enumerate() {
            let r = c.single_row(i);
            let (shift, scale, gate) = (row(r), row(r + 1), row(r + 2));
            let y = block.linear1.apply(&layer_norm_mod(&x, &scale, &shift, NORM_EPS));
            let w = 3 * d + m;
            let (mut q, mut k, v) = (columns(&y, w, 0, d), columns(&y, w, d, d), columns(&y, w, 2 * d, d));
            rms_norm(&mut q, &block.q_norm, QK_EPS);
            rms_norm(&mut k, &block.k_norm, QK_EPS);
            apply_rope(&mut q, &pe, c.heads, head);
            apply_rope(&mut k, &pe, c.heads, head);
            let out = attention(&q, &k, &v, c.heads, c.heads, head, 0);
            let mut ff = columns(&y, w, 3 * d, m);
            gelu_tanh(&mut ff);
            let joined: Vec<f32> = out.chunks_exact(d).zip(ff.chunks_exact(m)).flat_map(|(a, f)| a.iter().chain(f).copied()).collect();
            add_gated(&mut x, &block.linear2.apply(&joined), &gate);
        }

        let (shift, scale) = (row(c.final_row()), row(c.final_row() + 1));
        let out = self.final_linear.apply(&layer_norm_mod(&x[words * d..], &scale, &shift, NORM_EPS));
        Ok(unpatch(&out, c.channels, height, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modulation_rows_tile_the_vectors() {
        let c = Config { hidden: 8, heads: 1, head: 128, mlp: 32, context: 8, channels: 16, double: 19, single: 38, approx_hidden: 8, approx_layers: 1 };
        // 38 single blocks of 3, then 19 double blocks of 6 for the picture, then of the caption, then two
        assert_eq!(c.single_row(37) + 3, 114);
        assert_eq!(c.double_row(0, 0), 114);
        assert_eq!(c.double_row(18, 0) + 6, 114 + 114);
        assert_eq!(c.double_row(0, 1), 114 + 114);
        assert_eq!(c.double_row(18, 1) + 6, 342);
        assert_eq!(c.final_row(), 342);
    }

    #[test]
    fn index_zero_embeds_to_cos_one_sin_zero() {
        let e = embed(0.0, INDEX);
        assert!(e[..16].iter().all(|&v| v == 1.0) && e[16..].iter().all(|&v| v == 0.0));
        assert_eq!(approximator_input(0.5, 0.0).len(), MODS * (2 * TIME + INDEX));
    }
}
