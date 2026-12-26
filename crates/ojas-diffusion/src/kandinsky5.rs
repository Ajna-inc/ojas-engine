//! Kandinsky 5 Image Lite: 2 text blocks and 50 picture blocks of width 2560 (20 heads of 128; rotary 32/48/48 over
//! the picture's (frame, row, column), the text's own over its position), a self-attention, a cross-attention over the
//! text and a GELU feed-forward in each picture block, all with biases, queries and keys normed per head, modulated
//! from one vector of the noise level and the pooled CLIP-L text. A CPU reference of the whole pass after the reference implementation's
//! `ldm/kandinsky5/model.py` (one frame, no concatenated conditioning picture); the device pass is
//! `ojas_cuda::kandinsky5`.
//!
//! The head norms' epsilon is that of the dtype the reference implementation runs the model in (its norm gives none): float32's
//! 1.19e-7 here. A noise level is the sampler's sigma (the timestep is 1000 times it); the model predicts the flow's velocity.

use anyhow::{ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{apply_rope, attention, layer_norm_mod, rms_norm, rope, silu};
use crate::qwen_image_v1::{lin, Named};

pub const PATCH: usize = 2;
pub const HEAD: usize = 128;
pub const AXES: [usize; 3] = [32, 48, 48];
pub const THETA: f64 = 10000.0;
/// Of LayerNorm's, and of the norms of the heads.
pub const EPS: f32 = 1e-5;
pub const HEAD_EPS: f32 = f32::EPSILON;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub time: usize,
    pub text_blocks: usize,
    pub blocks: usize,
    /// Latent channels.
    pub channels: usize,
    /// Width of a text row, and of the pooled vector.
    pub context: usize,
    pub pooled: usize,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let embed = f.shape("visual_embeddings.in_layer.weight").context("not a Kandinsky 5 transformer")?;
        let dim = embed[0];
        // the Lite image model; the video models rotate by scaled positions and take other axes
        ensure!(dim == 2560 && embed[1] % (PATCH * PATCH) == 0, "a Kandinsky 5 of width {dim} and patches of {} values: only the image model (2560) is supported", embed[1]);
        let count = |p: &str, probe: &str| (0..).take_while(|i| f.has(&format!("{p}.{i}.{probe}"))).count();
        Ok(Config {
            dim,
            time: f.shape("time_embeddings.in_layer.weight")?[0],
            text_blocks: count("text_transformer_blocks", "text_modulation.out_layer.weight"),
            blocks: count("visual_transformer_blocks", "visual_modulation.out_layer.weight"),
            channels: embed[1] / (PATCH * PATCH),
            context: f.shape("text_embeddings.in_layer.weight")?[1],
            pooled: f.shape("pooled_text_embeddings.in_layer.weight")?[1],
        })
    }

    pub fn heads(&self) -> usize {
        self.dim / HEAD
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// The sampler's sigma, 0 to 1.
    pub sigma: f32,
    /// Text states `[tokens][context]`.
    pub context: &'a [f32],
    /// The pooled CLIP-L vector.
    pub pooled: &'a [f32],
}

/// Rotation of the picture's rows: (frame 0, row, column), and of the text's rows over their positions.
pub fn picture_positions(gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let at: Vec<[u32; 3]> = (0..gh * gw).map(|i| [0, (i / gw) as u32, (i % gw) as u32]).collect();
    rope(&at, &AXES, THETA)
}

pub fn text_positions(rows: usize) -> (Vec<f32>, Vec<f32>) {
    let at: Vec<[u32; 1]> = (0..rows).map(|i| [i as u32]).collect();
    rope(&at, &[HEAD], THETA)
}

/// The tokens of a final layer's output (a patch's values as channel, row, column) as the latent's `[channels][height][width]`.
pub fn unpatch(tokens: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = vec![0.0; channels * height * width];
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for c in 0..channels {
            for p in 0..PATCH {
                for q in 0..PATCH {
                    out[(c * height + i * PATCH + p) * width + j * PATCH + q] = tokens[t * channels * 4 + c * 4 + p * PATCH + q];
                }
            }
        }
    }
    out
}

/// LayerNorm with weight and bias.
pub fn layer_norm_affine(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let zero = vec![0.0; w.len()];
    let mut n = layer_norm_mod(x, &zero, &zero, EPS);
    for row in n.chunks_exact_mut(w.len()) {
        row.iter_mut().zip(w.iter().zip(b)).for_each(|(v, (w, b))| *v = *v * w + b);
    }
    n
}

pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm_erf(x / std::f32::consts::SQRT_2))
}

/// The error function, in f64 (the Maclaurin series for small arguments, a continued fraction of erfc for large ones): far below f32's rounding.
fn libm_erf(x: f32) -> f32 {
    let x = x as f64;
    let t = x.abs();
    let value = if t < 2.5 {
        let (mut term, mut sum, mut n) = (t, t, 0.0);
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -t * t / n;
            sum += term / (2.0 * n + 1.0);
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        let mut f = 0.0;
        for k in (1..=60).rev() {
            f = k as f64 / 2.0 / (t + f);
        }
        1.0 - (-t * t).exp() / std::f64::consts::PI.sqrt() / (t + f)
    };
    (if x < 0.0 { -value } else { value }) as f32
}

fn part(m: &[f32], dim: usize, k: usize) -> &[f32] {
    &m[k * dim..(k + 1) * dim]
}

/// `res + gate * y`, the gate the same for every row.
fn gated(res: &[f32], y: &[f32], gate: &[f32]) -> Vec<f32> {
    res.iter().zip(y).enumerate().map(|(i, (r, y))| r + y * gate[i % gate.len()]).collect()
}

/// `layernorm(x) * (1 + scale) + shift` over rows of the width of `scale`.
fn modulate(x: &[f32], shift: &[f32], scale: &[f32]) -> Vec<f32> {
    layer_norm_mod(x, scale, shift, EPS)
}

/// A normed and (when `pe` is given) rotated projection of `x`: the queries or keys of an attention.
fn head_projection(f: &Named, p: &str, which: &str, norm: &str, x: &[f32], pe: Option<&(Vec<f32>, Vec<f32>)>, c: &Config) -> Result<Vec<f32>> {
    let mut v = lin(f, &format!("{p}.{which}"), x)?;
    rms_norm(&mut v, &f.f32(&format!("{p}.{norm}.weight"))?, HEAD_EPS);
    if let Some(pe) = pe {
        apply_rope(&mut v, pe, c.heads(), HEAD);
    }
    Ok(v)
}

fn self_attention(f: &Named, p: &str, x: &[f32], pe: &(Vec<f32>, Vec<f32>), c: &Config) -> Result<Vec<f32>> {
    let q = head_projection(f, p, "to_query", "query_norm", x, Some(pe), c)?;
    let k = head_projection(f, p, "to_key", "key_norm", x, Some(pe), c)?;
    let v = lin(f, &format!("{p}.to_value"), x)?;
    lin(f, &format!("{p}.out_layer"), &attention(&q, &k, &v, c.heads(), c.heads(), HEAD, 0))
}

fn feed_forward(f: &Named, p: &str, x: &[f32]) -> Result<Vec<f32>> {
    let mut h = lin(f, &format!("{p}.in_layer"), x)?;
    h.iter_mut().for_each(|v| *v = gelu(*v));
    lin(f, &format!("{p}.out_layer"), &h)
}

/// The velocity for the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let d = c.dim;
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    ensure!(!x.context.is_empty() && x.context.len() % c.context == 0 && x.pooled.len() == c.pooled, "text rows of {} and a pooled vector of {}", c.context, c.pooled);
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let n = gh * gw;

    // the noise level and the pooled text make the vector every block's modulation reads
    let mut t = lin(f, "time_embeddings.in_layer", &timestep_embedding(x.sigma * 1000.0, d))?;
    silu(&mut t);
    let mut vec = lin(f, "time_embeddings.out_layer", &t)?;
    let pooled = layer_norm_affine(&lin(f, "pooled_text_embeddings.in_layer", x.pooled)?, &f.f32("pooled_text_embeddings.norm.weight")?, &f.f32("pooled_text_embeddings.norm.bias")?);
    vec.iter_mut().zip(pooled).for_each(|(a, b)| *a += b);
    let mut s = vec.clone();
    silu(&mut s);

    let mut text = layer_norm_affine(&lin(f, "text_embeddings.in_layer", x.context)?, &f.f32("text_embeddings.norm.weight")?, &f.f32("text_embeddings.norm.bias")?);
    let text_pe = text_positions(text.len() / d);
    for i in 0..c.text_blocks {
        let p = format!("text_transformer_blocks.{i}");
        let m = lin(f, &format!("{p}.text_modulation.out_layer"), &s)?;
        let a = self_attention(f, &format!("{p}.self_attention"), &modulate(&text, part(&m, d, 0), part(&m, d, 1)), &text_pe, &c)?;
        text = gated(&text, &a, part(&m, d, 2));
        let y = feed_forward(f, &format!("{p}.feed_forward"), &modulate(&text, part(&m, d, 3), part(&m, d, 4)))?;
        text = gated(&text, &y, part(&m, d, 5));
    }

    let mut img = lin(f, "visual_embeddings.in_layer", &crate::hidream::patches(x.latent, c.channels, x.height, x.width))?;
    let pe = picture_positions(gh, gw);
    for i in 0..c.blocks {
        let p = format!("visual_transformer_blocks.{i}");
        let m = lin(f, &format!("{p}.visual_modulation.out_layer"), &s)?;
        let a = self_attention(f, &format!("{p}.self_attention"), &modulate(&img, part(&m, d, 0), part(&m, d, 1)), &pe, &c)?;
        img = gated(&img, &a, part(&m, d, 2));
        // cross-attention over the text: no rotation
        let xn = modulate(&img, part(&m, d, 3), part(&m, d, 4));
        let cp = format!("{p}.cross_attention");
        let q = head_projection(f, &cp, "to_query", "query_norm", &xn, None, &c)?;
        let k = head_projection(f, &cp, "to_key", "key_norm", &text, None, &c)?;
        let v = lin(f, &format!("{cp}.to_value"), &text)?;
        let a = lin(f, &format!("{cp}.out_layer"), &attention(&q, &k, &v, c.heads(), c.heads(), HEAD, 0))?;
        img = gated(&img, &a, part(&m, d, 5));
        let y = feed_forward(f, &format!("{p}.feed_forward"), &modulate(&img, part(&m, d, 6), part(&m, d, 7)))?;
        img = gated(&img, &y, part(&m, d, 8));
    }

    let m = lin(f, "out_layer.modulation.out_layer", &s)?;
    let out = lin(f, "out_layer.out_layer", &modulate(&img, part(&m, d, 0), part(&m, d, 1)))?;
    Ok(unpatch(&out, c.channels, x.height, x.width))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn gelu_is_the_exact_one() {
        // reference values of x * Phi(x)
        for (x, want) in [(0.0f32, 0.0f32), (1.0, 0.841_344_75), (-1.0, -0.158_655_25), (3.0, 2.995_949), (-0.5, -0.154_268_75)] {
            assert!((gelu(x) - want).abs() < 2e-6, "{x}: {} against {want}", gelu(x));
        }
    }

    #[test]
    fn outputs_are_channel_row_column() {
        // one token of 2 channels: values (c, p, q) in order come out as each channel's 2 x 2 block
        let t: Vec<f32> = (0..8).map(|i| i as f32).collect();
        assert_eq!(unpatch(&t, 2, 2, 2), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    /// `tools/kandinsky5/reference.py` writes the directory: `OJAS_KAND_REF=<dir>`.
    #[test]
    fn reference_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_KAND_REF") else { return };
        let ix = SafeIndex::open_file(format!("{dir}/kandinsky5.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        let st = SafeTensors::open(&format!("{dir}/kandinsky5_io.safetensors")).unwrap();
        for case in 0..2 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, pooled: &pooled };
            let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
            eprintln!("kandinsky5 case {case}: rel-L2 {e:.2e}");
            assert!(e < 2e-3, "{case}: {e}");
        }
    }
}
