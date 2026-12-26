//! PixArt-Alpha and PixArt-Sigma: 28 blocks of 1152 wide (16 heads of 72), each a self-attention
//! and a cross-attention over the T5 caption and a GELU feed-forward, modulated from one
//! embedding of the noise level by a per-block table (adaLN-single). A CPU reference of the
//! whole pass after the reference implementation's `ldm/pixart/pixartms.py` (`PixArtMS` with no key/value
//! compression, as the reference implementation builds it); the device pass is `ojas_cuda::pixart`.
//!
//! The model predicts noise (epsilon) and, beside it, a variance that the reference implementation leaves out: a step's
//! result is the first `channels` of the 2 x `channels` the final layer writes. Alpha adds the
//! picture's size and aspect ratio to the noise level's embedding; Sigma does not.
//!
//! A noise level here is `timestep / 1000` (the model takes the discrete step, 0 to 999).

use anyhow::{ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::ltx::ops::gelu_tanh;
use crate::mmdit::{add_gated, attention, layer_norm_mod, silu};
use crate::qwen_image_v1::{lin, patches, Named};

pub const PATCH: usize = 2;
pub const HEADS: usize = 16;
pub const EPS: f32 = 1e-6;
pub const TIME: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub depth: usize,
    /// Latent channels in; the final layer writes twice as many (the second half is not used).
    pub channels: usize,
    /// Width of a caption row.
    pub context: usize,
    pub mlp: usize,
    /// Alpha: the size and aspect ratio embedded beside the noise level.
    pub micro: bool,
    /// The positions' spacing, as the reference implementation derives it from a `pos_embed` buffer a file may hold; none:
    /// from the latent's size.
    pub interpolation: Option<usize>,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let proj = f.shape("x_embedder.proj.weight").context("not a PixArt transformer")?;
        ensure!(proj.len() == 4 && proj[2] == PATCH && proj[3] == PATCH, "x_embedder.proj is {proj:?}");
        let dim = proj[0];
        let depth = (0..).take_while(|i| f.has(&format!("blocks.{i}.attn.qkv.weight"))).count();
        ensure!(depth > 0 && dim % HEADS == 0, "{depth} blocks of width {dim}");
        let interpolation = if f.has("pos_embed") {
            let table = f.shape("pos_embed")?;
            let side = (table[1] as f64).sqrt() as usize * PATCH;
            Some(side / (512 / 8))
        } else {
            None
        };
        Ok(Config {
            dim,
            depth,
            channels: proj[1],
            context: f.shape("y_embedder.y_proj.fc1.weight")?[1],
            mlp: f.shape("blocks.0.mlp.fc1.weight")?[0],
            micro: f.has("csize_embedder.mlp.0.weight") && f.has("ar_embedder.mlp.0.weight"),
            interpolation,
        })
    }

    pub fn head(&self) -> usize {
        self.dim / HEADS
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// The timestep over 1000.
    pub sigma: f32,
    /// `[tokens][context]`.
    pub context: &'a [f32],
    /// Alpha: the picture's height and width in pixels and its aspect ratio, as the conditioning gives them; none (empty):
    /// eight times the latent's sides and their ratio, as the reference implementation fills them in.
    pub size: &'a [f32],
}

impl Step<'_> {
    /// Height and width in pixels, and the aspect ratio, of an Alpha step.
    pub fn micro(&self) -> [f32; 3] {
        match self.size {
            [h, w, r] => [*h, *w, *r],
            _ => [(self.height * 8) as f32, (self.width * 8) as f32, self.height as f32 / self.width as f32],
        }
    }
}

/// Python's `round` of a float to a whole number: halves go to the even one.
fn round(x: f64) -> f64 {
    x.round_ties_even()
}

/// A row of the 1-d sine and cosine table at position `p`: `dim` values, sines first.
fn sincos(dim: usize, p: f64, out: &mut Vec<f32>) {
    let half = dim / 2;
    let omega: Vec<f64> = (0..half).map(|i| 1.0 / 10000f64.powf(i as f64 / half as f64)).collect();
    out.extend(omega.iter().map(|w| (p * w).sin() as f32));
    out.extend(omega.iter().map(|w| (p * w).cos() as f32));
}

/// The fixed positions of an `h x w` grid of patches `[h * w][dim]` for a latent of `height x width`:
/// the columns' first, then the rows'; the grid is stretched to a 64-multiple base size.
pub fn positions(c: &Config, height: usize, width: usize) -> Vec<f32> {
    let (h, w) = (height / PATCH, width / PATCH);
    let c_res = (height + width) / 2;
    let interpolation = c.interpolation.map_or_else(|| round(c_res as f64 / 64.0), |i| i as f64);
    let base = (round(c_res as f64 / 64.0) as usize * 64) / PATCH;
    let at = |i: usize, n: usize| i as f64 / (n as f64 / base as f64) / interpolation;
    let mut out = Vec::with_capacity(h * w * c.dim);
    for i in 0..h {
        for j in 0..w {
            sincos(c.dim / 2, at(j, w), &mut out);
            sincos(c.dim / 2, at(i, h), &mut out);
        }
    }
    out
}

/// The embedding of a list of numbers, each on its own through a two-layer network, joined:
/// Alpha's picture size and aspect ratio.
fn size_embedding(f: &Named, name: &str, values: &[f32]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for &v in values {
        let mut h = lin(f, &format!("{name}.mlp.0"), &timestep_embedding(v, TIME))?;
        silu(&mut h);
        out.extend(lin(f, &format!("{name}.mlp.2"), &h)?);
    }
    Ok(out)
}

/// The tokens of a final layer's output (patch row, patch column, `channels` values; twice the
/// channels the latent has) as the latent's `[channels][height][width]`, the extra half left out.
pub fn unpatch(tokens: &[f32], written: usize, channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = vec![0.0; channels * height * width];
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for p in 0..PATCH {
            for q in 0..PATCH {
                for c in 0..channels {
                    out[(c * height + i * PATCH + p) * width + j * PATCH + q] = tokens[t * written * 4 + (p * PATCH + q) * written + c];
                }
            }
        }
    }
    out
}

fn columns(x: &[f32], width: usize, from: usize, count: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| r[from..from + count].iter().copied()).collect()
}

/// The noise estimate for the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let d = c.dim;
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    ensure!(!x.context.is_empty() && x.context.len() % c.context == 0, "context rows of {}", c.context);
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let tokens = gh * gw;

    let mut h = lin(f, "x_embedder.proj", &patches(x.latent, c.channels, x.height, x.width))?;
    h.iter_mut().zip(positions(&c, x.height, x.width)).for_each(|(a, b)| *a += b);

    let mut t = lin(f, "t_embedder.mlp.0", &timestep_embedding(x.sigma * 1000.0, TIME))?;
    silu(&mut t);
    let mut t = lin(f, "t_embedder.mlp.2", &t)?;
    if c.micro {
        let [height, width, ratio] = x.micro();
        let size = size_embedding(f, "csize_embedder", &[height, width])?;
        let ratio = size_embedding(f, "ar_embedder", &[ratio])?;
        t.iter_mut().zip(size.into_iter().chain(ratio)).for_each(|(a, b)| *a += b);
    }
    let mut s = t.clone();
    silu(&mut s);
    let t0 = lin(f, "t_block.1", &s)?;

    let mut y = lin(f, "y_embedder.y_proj.fc1", x.context)?;
    y.iter_mut().for_each(|v| *v = gelu_tanh(*v));
    let y = lin(f, "y_embedder.y_proj.fc2", &y)?;

    let heads = HEADS;
    let head = c.head();
    for i in 0..c.depth {
        let b = format!("blocks.{i}");
        let table = f.f32(&format!("{b}.scale_shift_table"))?;
        let m: Vec<f32> = table.iter().zip(&t0).map(|(a, b)| a + b).collect();
        let part = |k: usize| &m[k * d..(k + 1) * d];

        let n = layer_norm_mod(&h, part(1), part(0), EPS);
        let all = lin(f, &format!("{b}.attn.qkv"), &n)?;
        let (q, k, v) = (columns(&all, 3 * d, 0, d), columns(&all, 3 * d, d, d), columns(&all, 3 * d, 2 * d, d));
        let a = lin(f, &format!("{b}.attn.proj"), &attention(&q, &k, &v, heads, heads, head, 0))?;
        add_gated(&mut h, &a, part(2));

        let q = lin(f, &format!("{b}.cross_attn.q_linear"), &h)?;
        let kv = lin(f, &format!("{b}.cross_attn.kv_linear"), &y)?;
        let (k, v) = (columns(&kv, 2 * d, 0, d), columns(&kv, 2 * d, d, d));
        let a = lin(f, &format!("{b}.cross_attn.proj"), &attention(&q, &k, &v, heads, heads, head, 0))?;
        h.iter_mut().zip(a).for_each(|(a, b)| *a += b);

        let n = layer_norm_mod(&h, part(4), part(3), EPS);
        let mut up = lin(f, &format!("{b}.mlp.fc1"), &n)?;
        up.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        add_gated(&mut h, &lin(f, &format!("{b}.mlp.fc2"), &up)?, part(5));
    }

    let table = f.f32("final_layer.scale_shift_table")?;
    let m: Vec<f32> = table.iter().zip(t.iter().cycle()).map(|(a, b)| a + b).collect();
    let out = lin(f, "final_layer.linear", &layer_norm_mod(&h, &m[d..], &m[..d], EPS))?;
    let written = out.len() / tokens / 4;
    Ok(unpatch(&out, written, c.channels, x.height, x.width))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn the_extra_half_of_the_output_is_left_out() {
        // one token of 2 x 2 patches, 2 values written for each of 1 channel kept
        let t: Vec<f32> = (0..2 * 4).map(|i| i as f32).collect();
        assert_eq!(unpatch(&t, 2, 1, 2, 2), vec![0.0, 2.0, 4.0, 6.0]);
    }

    #[test]
    fn positions_start_with_the_columns_sines() {
        let c = Config { dim: 16, depth: 1, channels: 4, context: 8, mlp: 64, micro: false, interpolation: None };
        let p = positions(&c, 64, 64);
        assert_eq!(p.len(), 32 * 32 * 16);
        // the first patch is at zero: sines 0, cosines 1, in both halves
        assert_eq!(&p[..16], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    }

    /// `tools/pixart/reference.py` writes the directory: `OJAS_PIXART_REF=<dir>`.
    #[test]
    fn reference_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_PIXART_REF") else { return };
        for name in ["pixart_sigma", "pixart_alpha"] {
            let ix = SafeIndex::open_file(format!("{dir}/{name}.safetensors")).unwrap();
            let f = Named { ix: &ix, prefix: "" };
            let st = SafeTensors::open(&format!("{dir}/{name}_io.safetensors")).unwrap();
            for case in 0..2 {
                let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
                let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
                let (x, context) = (get("x"), get("context"));
                let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, size: &[] };
                let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e}");
                assert!(e < 2e-3, "{name} {case}: {e}");
            }
        }
    }
}
