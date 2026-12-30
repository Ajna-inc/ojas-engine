//! AuraFlow (v0.1 to v0.3): a few joint blocks (text and picture streams with their own weights, one
//! attention over both) and many single blocks (one stream: the text rows, then the picture's),
//! all with bias-free products, a SwiGLU feed-forward and a LayerNorm without weights on every
//! head of the queries and keys; learned positions for the picture, 8 learned register rows in front of the
//! text. A CPU reference of the whole pass after the reference implementation's the reference implementation; the device
//! pass is `ojas_cuda::auraflow`.
//!
//! The blocks are not the usual ones: the attention's gated result is added to the block's input, and the
//! feed-forward reads that sum, normalised and modulated; the block's output adds the
//! feed-forward's gated result to the input again, so the attention's result reaches the output only through
//! the feed-forward. (`x = xres + gate_mlp * mlp(modulate(norm(xres + gate_msa * attn))`.)
//!
//! The model predicts the flow's velocity; a noise level is the sampler's sigma (0 to 1).

use anyhow::{ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{attention, layer_norm_mod, silu};
use crate::qwen_image_v1::{lin, patches, Named};

pub const PATCH: usize = 2;
/// The reference pipeline builds every AuraFlow with 12 heads; the files do not say.
pub const HEADS: usize = 12;
pub const EPS: f32 = 1e-5;
pub const TIME: usize = 256;
/// Learned rows in front of the text.
pub const REGISTERS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    /// Joint blocks and single blocks.
    pub double: usize,
    pub single: usize,
    pub channels: usize,
    /// Width of a text row.
    pub context: usize,
    /// Positions' rows; the learned grid is `sqrt(max_seq)` on a side.
    pub max_seq: usize,
    /// Hidden width of every feed-forward.
    pub hidden: usize,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let init = f.shape("init_x_linear.weight").context("not an AuraFlow transformer")?;
        let dim = init[0];
        let count = |p: &str, probe: &str| (0..).take_while(|i| f.has(&format!("{p}.{i}.{probe}"))).count();
        let (double, single) = (count("double_layers", "attn.w1q.weight"), count("single_layers", "attn.w1q.weight"));
        ensure!(double + single > 0 && dim % HEADS == 0, "{double} + {single} blocks of width {dim}");
        let pos = f.shape("positional_encoding")?;
        ensure!(pos.len() == 3 && pos[2] == dim && (pos[1] as f64).sqrt().fract() == 0.0, "positional_encoding is {pos:?}");
        let hidden = if double > 0 { f.shape("double_layers.0.mlpX.c_fc1.weight")?[0] } else { f.shape("single_layers.0.mlp.c_fc1.weight")?[0] };
        Ok(Config { dim, double, single, channels: init[1] / (PATCH * PATCH), context: f.shape("cond_seq_linear.weight")?[1], max_seq: pos[1], hidden })
    }

    pub fn head(&self) -> usize {
        self.dim / HEADS
    }

    /// Side of the learned grid of positions.
    pub fn grid(&self) -> usize {
        (self.max_seq as f64).sqrt() as usize
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// The sampler's sigma, 0 to 1.
    pub sigma: f32,
    /// `[tokens][context]`.
    pub context: &'a [f32],
}

/// The learned positions as the picture's `h x w` grid of patches needs them: the learned square, stretched
/// (bilinearly, half-pixel centres) when the grid's larger side exceeds it, and the middle `h x w` of it.
pub fn positions(table: &[f32], side: usize, dim: usize, h: usize, w: usize) -> Vec<f32> {
    let max = h.max(w);
    let (grid, cur): (std::borrow::Cow<[f32]>, usize) = if max > side { (stretch(table, side, max, dim).into(), max) } else { (table.into(), side) };
    let (from_h, from_w) = ((cur - h) / 2, (cur - w) / 2);
    let mut out = Vec::with_capacity(h * w * dim);
    for i in 0..h {
        for j in 0..w {
            out.extend_from_slice(&grid[((from_h + i) * cur + from_w + j) * dim..][..dim]);
        }
    }
    out
}

/// A `side x side` grid of rows of `dim` as a `to x to` one, bilinear with half-pixel centres.
fn stretch(grid: &[f32], side: usize, to: usize, dim: usize) -> Vec<f32> {
    let scale = side as f32 / to as f32;
    let at = |d: usize| {
        let s = ((d as f32 + 0.5) * scale - 0.5).max(0.0);
        let i0 = (s.floor() as usize).min(side - 1);
        (i0, (i0 + 1).min(side - 1), s - i0 as f32)
    };
    let mut out = vec![0.0; to * to * dim];
    for i in 0..to {
        let (y0, y1, fy) = at(i);
        for j in 0..to {
            let (x0, x1, fx) = at(j);
            let row = |y: usize, x: usize| &grid[(y * side + x) * dim..][..dim];
            for (k, o) in out[(i * to + j) * dim..][..dim].iter_mut().enumerate() {
                let top = row(y0, x0)[k] * (1.0 - fx) + row(y0, x1)[k] * fx;
                let bottom = row(y1, x0)[k] * (1.0 - fx) + row(y1, x1)[k] * fx;
                *o = top * (1.0 - fy) + bottom * fy;
            }
        }
    }
    out
}

/// A LayerNorm without weights on each head of `x` (rows of `heads * head`).
pub fn head_norm(x: &[f32], head: usize) -> Vec<f32> {
    let zero = vec![0.0; head];
    layer_norm_mod(x, &zero, &zero, EPS)
}

/// `modulate(x, shift, scale)` for rows of `x`.
fn modulate(x: &[f32], shift: &[f32], scale: &[f32]) -> Vec<f32> {
    layer_norm_mod(x, scale, shift, EPS)
}

fn swiglu(f: &Named, p: &str, x: &[f32]) -> Result<Vec<f32>> {
    let mut a = lin(f, &format!("{p}.c_fc1"), x)?;
    let b = lin(f, &format!("{p}.c_fc2"), x)?;
    silu(&mut a);
    a.iter_mut().zip(b).for_each(|(a, b)| *a *= b);
    lin(f, &format!("{p}.c_proj"), &a)
}

/// The block's six modulations from the noise level's embedding: `lin(silu(cond))` in six parts of `dim`.
fn six(f: &Named, name: &str, cond: &[f32]) -> Result<Vec<f32>> {
    let mut s = cond.to_vec();
    silu(&mut s);
    lin(f, name, &s)
}

/// The `[rows][dim]` queries, keys and values of a stream through its three products, the queries and keys normed.
fn qkv(f: &Named, p: &str, who: &str, x: &[f32], head: usize) -> Result<[Vec<f32>; 3]> {
    let q = lin(f, &format!("{p}.w{who}q"), x)?;
    let k = lin(f, &format!("{p}.w{who}k"), x)?;
    let v = lin(f, &format!("{p}.w{who}v"), x)?;
    Ok([head_norm(&q, head), head_norm(&k, head), v])
}

fn part(m: &[f32], dim: usize, k: usize) -> &[f32] {
    &m[k * dim..(k + 1) * dim]
}

/// `res + gate * y`, the gate the same for every row.
fn gated(res: &[f32], y: &[f32], gate: &[f32]) -> Vec<f32> {
    res.iter().zip(y).enumerate().map(|(i, (r, y))| r + y * gate[i % gate.len()]).collect()
}

/// The velocity for the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let (d, head) = (c.dim, c.head());
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    ensure!(!x.context.is_empty() && x.context.len() % c.context == 0, "context rows of {}", c.context);
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);

    let mut img = lin(f, "init_x_linear", &patches(x.latent, c.channels, x.height, x.width))?;
    let pos = positions(&f.f32("positional_encoding")?, c.grid(), d, gh, gw);
    img.iter_mut().zip(pos).for_each(|(a, b)| *a += b);

    let mut txt = f.f32("register_tokens")?;
    txt.extend(lin(f, "cond_seq_linear", x.context)?);
    let nt = txt.len() / d;

    let mut t = lin(f, "t_embedder.mlp.0", &timestep_embedding(x.sigma * 1000.0, TIME))?;
    silu(&mut t);
    let cond = lin(f, "t_embedder.mlp.2", &t)?;

    for i in 0..c.double {
        let p = format!("double_layers.{i}");
        let (mc, mx) = (six(f, &format!("{p}.modC.1"), &cond)?, six(f, &format!("{p}.modX.1"), &cond)?);
        let cn = modulate(&txt, part(&mc, d, 0), part(&mc, d, 1));
        let xn = modulate(&img, part(&mx, d, 0), part(&mx, d, 1));
        let [cq, ck, cv] = qkv(f, &format!("{p}.attn"), "1", &cn, head)?;
        let [xq, xk, xv] = qkv(f, &format!("{p}.attn"), "2", &xn, head)?;
        let join = |a: &[f32], b: &[f32]| [a, b].concat();
        let a = attention(&join(&cq, &xq), &join(&ck, &xk), &join(&cv, &xv), HEADS, HEADS, head, 0);
        let (ca, xa) = a.split_at(nt * d);
        let ca = lin(f, &format!("{p}.attn.w1o"), ca)?;
        let xa = lin(f, &format!("{p}.attn.w2o"), xa)?;
        let c_mid = gated(&txt, &ca, part(&mc, d, 2));
        let c_mlp = swiglu(f, &format!("{p}.mlpC"), &modulate(&c_mid, part(&mc, d, 3), part(&mc, d, 4)))?;
        txt = gated(&txt, &c_mlp, part(&mc, d, 5));
        let x_mid = gated(&img, &xa, part(&mx, d, 2));
        let x_mlp = swiglu(f, &format!("{p}.mlpX"), &modulate(&x_mid, part(&mx, d, 3), part(&mx, d, 4)))?;
        img = gated(&img, &x_mlp, part(&mx, d, 5));
    }

    if c.single > 0 {
        let mut cx = [txt.as_slice(), img.as_slice()].concat();
        for i in 0..c.single {
            let p = format!("single_layers.{i}");
            let m = six(f, &format!("{p}.modCX.1"), &cond)?;
            let n = modulate(&cx, part(&m, d, 0), part(&m, d, 1));
            let [q, k, v] = qkv(f, &format!("{p}.attn"), "1", &n, head)?;
            let a = lin(f, &format!("{p}.attn.w1o"), &attention(&q, &k, &v, HEADS, HEADS, head, 0))?;
            let mid = gated(&cx, &a, part(&m, d, 2));
            let y = swiglu(f, &format!("{p}.mlp"), &modulate(&mid, part(&m, d, 3), part(&m, d, 4)))?;
            cx = gated(&cx, &y, part(&m, d, 5));
        }
        img = cx[nt * d..].to_vec();
    }

    let mut s = cond.clone();
    silu(&mut s);
    let m = lin(f, "modF.1", &s)?;
    // the last modulation has no norm before it
    let (shift, scale) = (part(&m, d, 0), part(&m, d, 1));
    let img: Vec<f32> = img.iter().enumerate().map(|(i, v)| v * (1.0 + scale[i % d]) + shift[i % d]).collect();
    let out = lin(f, "final_linear", &img)?;
    Ok(crate::pixart::unpatch(&out, c.channels, c.channels, x.height, x.width))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn positions_take_the_middle_of_the_learned_square() {
        // a 4 x 4 square of rows of one value, the picture 2 x 2 patches: rows 1..3, columns 1..3
        let table: Vec<f32> = (0..16).map(|i| i as f32).collect();
        assert_eq!(positions(&table, 4, 1, 2, 2), vec![5.0, 6.0, 9.0, 10.0]);
    }

    #[test]
    fn a_larger_picture_stretches_the_square() {
        let table: Vec<f32> = (0..4).map(|i| i as f32).collect();
        let p = positions(&table, 2, 1, 4, 4);
        assert_eq!(p.len(), 16);
        // the corners keep the square's corners; the middle lies between
        assert_eq!((p[0], p[3], p[12], p[15]), (0.0, 1.0, 2.0, 3.0));
        assert!(p[5] > 0.0 && p[5] < 3.0);
    }

    /// `tools/auraflow/reference.py` writes the directory: `OJAS_AURA_REF=<dir>`.
    #[test]
    fn reference_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_AURA_REF") else { return };
        let ix = SafeIndex::open_file(format!("{dir}/aura.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        let st = SafeTensors::open(&format!("{dir}/aura_io.safetensors")).unwrap();
        for case in 0..2 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context) = (get("x"), get("context"));
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0], context: &context };
            let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
            eprintln!("aura case {case}: rel-L2 {e:.2e}");
            assert!(e < 2e-3, "{case}: {e}");
        }
    }
}
