//! OmniGen2 (text to image): a Lumina-style transformer of width 2520 (21 heads of 120 over 7 key/value heads, rotary
//! 40/40/40), 2 refiner blocks for the text (no modulation) and 2 for the picture (modulated), then 32 blocks over the
//! text rows followed by the picture's. A CPU reference of the whole pass after the reference implementation's the reference implementation
//! without reference pictures; the device pass is `ojas_cuda::omnigen2`.
//!
//! A block's attention and feed-forward results are normed before they are added (RMS norms with weights), the
//! modulated blocks scale the norm of the attention's input and the feed-forward's by what the noise level says and
//! gate the results through tanh. The caption's rows all count: a padded caption is not supported (the nodes cut it first).
//!
//! The model predicts the negated velocity of a flow; it is given `1 - sigma` times 1000 as its noise level.

use anyhow::{ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{apply_rope, Reference, attention, layer_norm_mod, rms_norm, rope, silu};
use crate::qwen_image_v1::{lin, Named};

pub const PATCH: usize = 2;
pub const AXES: [usize; 3] = [40, 40, 40];
pub const THETA: f64 = 10000.0;
pub const EPS: f32 = 1e-5;
pub const TIME: usize = 256;
/// The reference pipeline's detection fixes these for the released model.
pub const TIME_SCALE: f32 = 1000.0;
pub const HEADS: usize = 21;
pub const KV_HEADS: usize = 7;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub refiners: usize,
    pub layers: usize,
    pub channels: usize,
    /// Width of a caption row.
    pub context: usize,
    pub heads: usize,
    pub kv_heads: usize,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let embed = f.shape("x_embedder.weight").context("not an OmniGen2 transformer")?;
        let dim = embed[0];
        let count = |p: &str| (0..).take_while(|i| f.has(&format!("{p}.{i}.attn.to_q.weight"))).count();
        let head = f.shape("layers.0.attn.norm_q.weight")?[0];
        ensure!(dim % head == 0 && head % 2 == 0 && AXES.iter().sum::<usize>() == head, "heads of {head}: the model rotates 40 + 40 + 40 values");
        let kv = f.shape("layers.0.attn.to_k.weight")?[0] / head;
        Ok(Config { dim, refiners: count("noise_refiner"), layers: count("layers"), channels: embed[1] / (PATCH * PATCH), context: f.shape("time_caption_embed.caption_embedder.1.weight")?[1], heads: dim / head, kv_heads: kv })
    }

    pub fn head(&self) -> usize {
        self.dim / self.heads
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// The sampler's sigma, 0 to 1.
    pub sigma: f32,
    /// Caption rows `[tokens][context]`.
    pub context: &'a [f32],
    /// Reference pictures (at most 5), clean latents of the model's channels; `at` is not read: they are placed as the reference pipeline does,
    /// each after the caption and the pictures before it, by the longer side of its grid of tokens.
    pub references: &'a [Reference<'a>],
}

/// The most reference pictures the released model has an index embedding for.
pub const MAX_REFERENCES: usize = 5;

/// Rotation of the caption's rows (their position on all three axes), then each reference picture's (the place after the
/// caption and the references before it, row, column; the place moves on by the longer side of the picture's grid of
/// tokens) and the picture's own (the place after all of them, row, column).
pub fn positions_with(words: usize, refs: &[(usize, usize)], gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let mut at: Vec<[u32; 3]> = (0..words).map(|i| [i as u32; 3]).collect();
    let mut shift = words as u32;
    for &(h, w) in refs {
        at.extend((0..h * w).map(|i| [shift, (i / w) as u32, (i % w) as u32]));
        shift += h.max(w) as u32;
    }
    at.extend((0..gh * gw).map(|i| [shift, (i / gw) as u32, (i % gw) as u32]));
    rope(&at, &AXES, THETA)
}

/// [`positions_with`] without reference pictures.
pub fn positions(words: usize, gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    positions_with(words, &[], gh, gw)
}

/// The reference pictures' tokens before the refiner: `[rows][dim]` through `ref_image_patch_embedder` with the picture's
/// index embedding added to each of its rows; the grids of tokens in `(rows, columns)`.
pub fn reference_rows(f: &Named, c: &Config, refs: &[Reference]) -> Result<(Vec<f32>, Vec<(usize, usize)>)> {
    ensure!(refs.len() <= MAX_REFERENCES, "{} reference pictures, the model has an index for {MAX_REFERENCES}", refs.len());
    let index = f.f32("image_index_embedding").context("this file has no reference-picture tensors (image_index_embedding)")?;
    let (mut rows, mut grids) = (Vec::new(), Vec::new());
    for (j, r) in refs.iter().enumerate() {
        ensure!(r.height % PATCH == 0 && r.width % PATCH == 0 && r.latent.len() == c.channels * r.height * r.width, "reference {j}: {} values are not {}x{}x{}", r.latent.len(), c.channels, r.height, r.width);
        let mut e = lin(f, "ref_image_patch_embedder", &crate::hidream::patches(r.latent, c.channels, r.height, r.width))?;
        e.chunks_exact_mut(c.dim).for_each(|row| row.iter_mut().zip(&index[j * c.dim..(j + 1) * c.dim]).for_each(|(a, b)| *a += b));
        rows.extend(e);
        grids.push((r.height / PATCH, r.width / PATCH));
    }
    Ok((rows, grids))
}

fn rms(f: &Named, name: &str, x: &mut [f32]) -> Result<()> {
    rms_norm(x, &f.f32(&format!("{name}.weight"))?, EPS);
    Ok(())
}

/// The attention of a block over its rows: queries from `x`, keys and values from it too.
fn attend(f: &Named, p: &str, x: &[f32], pe: &(Vec<f32>, Vec<f32>), c: &Config) -> Result<Vec<f32>> {
    let (mut q, mut k, v) = (lin(f, &format!("{p}.to_q"), x)?, lin(f, &format!("{p}.to_k"), x)?, lin(f, &format!("{p}.to_v"), x)?);
    let head = c.head();
    rms(f, &format!("{p}.norm_q"), &mut q)?;
    rms(f, &format!("{p}.norm_k"), &mut k)?;
    apply_rope(&mut q, pe, c.heads, head);
    apply_rope(&mut k, &(pe.0.clone(), pe.1.clone()), c.kv_heads, head);
    lin(f, &format!("{p}.to_out.0"), &attention(&q, &k, &v, c.heads, c.kv_heads, head, 0))
}

fn feed_forward(f: &Named, p: &str, x: &[f32]) -> Result<Vec<f32>> {
    let mut a = lin(f, &format!("{p}.linear_1"), x)?;
    let b = lin(f, &format!("{p}.linear_3"), x)?;
    silu(&mut a);
    a.iter_mut().zip(b).for_each(|(a, b)| *a *= b);
    lin(f, &format!("{p}.linear_2"), &a)
}

/// One block over `x` with the rotation `pe`; `temb` is the noise level's embedding for a modulated block.
fn block(f: &Named, p: &str, x: &mut Vec<f32>, pe: &(Vec<f32>, Vec<f32>), temb: Option<&[f32]>, c: &Config) -> Result<()> {
    let d = c.dim;
    let (normed, gates) = match temb {
        Some(t) => {
            let mut s = t.to_vec();
            silu(&mut s);
            let m = lin(f, &format!("{p}.norm1.linear"), &s)?;
            let mut n = x.clone();
            rms(f, &format!("{p}.norm1.norm"), &mut n)?;
            n.iter_mut().enumerate().for_each(|(i, v)| *v *= 1.0 + m[i % d]);
            (n, Some((m[d..2 * d].iter().map(|g| g.tanh()).collect::<Vec<_>>(), m[2 * d..3 * d].to_vec(), m[3 * d..].iter().map(|g| g.tanh()).collect::<Vec<_>>())))
        }
        None => {
            let mut n = x.clone();
            rms(f, &format!("{p}.norm1"), &mut n)?;
            (n, None)
        }
    };
    let mut a = attend(f, &format!("{p}.attn"), &normed, pe, c)?;
    rms(f, &format!("{p}.norm2"), &mut a)?;
    for (i, (x, a)) in x.iter_mut().zip(a).enumerate() {
        *x += a * gates.as_ref().map_or(1.0, |g| g.0[i % d]);
    }
    let mut n = x.clone();
    rms(f, &format!("{p}.ffn_norm1"), &mut n)?;
    if let Some(g) = &gates {
        n.iter_mut().enumerate().for_each(|(i, v)| *v *= 1.0 + g.1[i % d]);
    }
    let mut y = feed_forward(f, &format!("{p}.feed_forward"), &n)?;
    rms(f, &format!("{p}.ffn_norm2"), &mut y)?;
    for (i, (x, y)) in x.iter_mut().zip(y).enumerate() {
        *x += y * gates.as_ref().map_or(1.0, |g| g.2[i % d]);
    }
    Ok(())
}

/// The negated velocity for the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let d = c.dim;
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    ensure!(!x.context.is_empty() && x.context.len() % c.context == 0, "caption rows of {}", c.context);
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let words = x.context.len() / c.context;
    let (refs, grids) = if x.references.is_empty() { (Vec::new(), Vec::new()) } else { reference_rows(f, &c, x.references)? };
    let ref_rows: usize = grids.iter().map(|g| g.0 * g.1).sum();
    let pe = positions_with(words, &grids, gh, gw);
    let half = c.head() / 2;
    let slice = |from: usize, rows: usize| (pe.0[from * half..(from + rows) * half].to_vec(), pe.1[from * half..(from + rows) * half].to_vec());

    // the noise level's embedding (1024 wide), and the caption through its norm and product
    let mut t = lin(f, "time_caption_embed.timestep_embedder.linear_1", &timestep_embedding((1.0 - x.sigma) * TIME_SCALE, TIME))?;
    silu(&mut t);
    let temb = lin(f, "time_caption_embed.timestep_embedder.linear_2", &t)?;
    let mut text = x.context.to_vec();
    rms(f, "time_caption_embed.caption_embedder.0", &mut text)?;
    let mut text = lin(f, "time_caption_embed.caption_embedder.1", &text)?;

    for i in 0..c.refiners {
        block(f, &format!("context_refiner.{i}"), &mut text, &slice(0, words), None, &c)?;
    }
    let mut img = lin(f, "x_embedder", &crate::hidream::patches(x.latent, c.channels, x.height, x.width))?;
    for i in 0..c.refiners {
        block(f, &format!("noise_refiner.{i}"), &mut img, &slice(words + ref_rows, gh * gw), Some(&temb), &c)?;
    }
    let mut refs = refs;
    if ref_rows > 0 {
        // the references' own refiner blocks attend over all of the references together
        for i in 0..c.refiners {
            block(f, &format!("ref_image_refiner.{i}"), &mut refs, &slice(words, ref_rows), Some(&temb), &c)?;
        }
    }
    let mut all = [text, refs, img].concat();
    for i in 0..c.layers {
        block(f, &format!("layers.{i}"), &mut all, &pe, Some(&temb), &c)?;
    }

    let mut s = temb.clone();
    silu(&mut s);
    let e = lin(f, "norm_out.linear_1", &s)?;
    let zero = vec![0.0; d];
    let mut out = layer_norm_mod(&all[(words + ref_rows) * d..], &zero, &zero, 1e-6);
    out.iter_mut().enumerate().for_each(|(i, v)| *v *= 1.0 + e[i % d]);
    let out = lin(f, "norm_out.linear_2", &out)?;
    let mut out = crate::pixart::unpatch(&out, c.channels, c.channels, x.height, x.width);
    out.iter_mut().for_each(|v| *v = -*v);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn the_caption_rows_count_up_on_every_axis_and_the_picture_starts_after_them() {
        let (cos, _) = positions(2, 1, 2);
        // head 120: 60 pairs a row; row 1 of the caption turns by 1 on every axis, the picture's second column by 1 on the last
        assert_eq!(cos.len(), 4 * 60);
        assert_eq!(cos[0], 1.0);
        assert!((cos[60] - 1.0f32.cos()).abs() < 1e-6 && (cos[60 + 20] - 1.0f32.cos()).abs() < 1e-6);
    }

    /// `tools/omnigen2/reference.py` writes the directory: `OJAS_OMNI_REF=<dir>`.
    #[test]
    fn reference_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_OMNI_REF") else { return };
        let ix = SafeIndex::open_file(format!("{dir}/omnigen2.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        let st = SafeTensors::open(&format!("{dir}/omnigen2_io.safetensors")).unwrap();
        for case in 0..4 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context) = (get("x"), get("context"));
            let data: Vec<(Vec<f32>, Vec<usize>)> = (0..).map_while(|j| st.shape(&format!("{case}.ref{j}")).ok().map(|s| (get(&format!("ref{j}")), s.to_vec()))).collect();
            let refs: Vec<Reference> = data.iter().map(|(l, s)| Reference { latent: l, height: s[1], width: s[2], at: [0; 3] }).collect();
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0], context: &context, references: &refs };
            let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
            eprintln!("omnigen2 case {case}: rel-L2 {e:.2e}");
            assert!(e < 2e-3, "{case}: {e}");
        }
    }
}
