//! Hunyuan-DiT: 28 blocks (width 1408 in the released v1 files, 16 heads of 88), each a self-attention, a cross-attention
//! over the joined CLIP and T5 rows and a GELU feed-forward, with the blocks after the middle taking a "long skip" from
//! the matching block before it (concatenated, normed and projected back). Queries and keys are layer-normed per head
//! and rotated by the picture tokens' 2-D positions; a block's only modulation is a shift added after its first norm,
//! made from the noise level's embedding plus an embedding of the pooled T5 text and the image size. A CPU reference
//! of the whole pass after the reference implementation's the reference implementation (`HunYuanDiT`); the device pass is `ojas_cuda::hydit`.
//!
//! The model predicts noise (epsilon) and a variance the reference pipeline leaves out: the first `channels` of the final layer's
//! `2 x channels` are the result. A noise level here is `timestep / 1000`.
//!
//! Text: the reference pipeline's encoders (a bilingual CLIP and mT5) feed it. The interface takes the 77 CLIP rows of 1024 widened with
//! zeros to 2048 and then the 256 T5 rows of 2048 as the caption (333 rows of 2048), and as the pooled input the six size
//! values (height, width, target height, target width, crop top, crop left: those of pixels), then the CLIP mask (77) and the
//! T5 mask (256) as ones and zeros.

use anyhow::{ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::ltx::ops::gelu_tanh;
use crate::mmdit::{attention, layer_norm_mod, silu};
use crate::qwen_image_v1::{lin, patches, Named};

pub const PATCH: usize = 2;
pub const EPS: f32 = 1e-6;
pub const CLIP_ROWS: usize = 77;
pub const T5_ROWS: usize = 256;
pub const CLIP_WIDTH: usize = 1024;
pub const T5_WIDTH: usize = 2048;
/// The pooled input: six size values and the two masks.
pub const POOLED: usize = 6 + CLIP_ROWS + T5_ROWS;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub channels: usize,
    /// The final layer writes twice the channels (noise and variance).
    pub written: usize,
    pub mlp: usize,
    pub size_cond: bool,
    /// A learned style row (`style_embedder`, one row: id 0) joins the pooled vector, as the reference pipeline does for `use_style_cond`.
    pub style: bool,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let proj = f.shape("x_embedder.proj.weight").context("not a Hunyuan-DiT transformer")?;
        ensure!(proj.len() == 4 && proj[2] == PATCH && proj[3] == PATCH, "x_embedder.proj is {proj:?}");
        let dim = proj[0];
        let depth = (0..).take_while(|i| f.has(&format!("blocks.{i}.attn1.Wqkv.weight"))).count();
        ensure!(depth > 1 && f.has("pooler.q_proj.weight"), "{depth} blocks");
        let extra = f.shape("extra_embedder.0.weight")?[1];
        let style = f.has("style_embedder.weight");
        let base = 1024 + if style { dim } else { 0 };
        ensure!(extra == base || extra == base + 6 * 256, "extra_embedder takes {extra} values (the pooled text, {} for the style row, 1536 for the sizes)", if style { dim } else { 0 });
        let head = f.shape("blocks.0.attn1.q_norm.weight")?[0];
        ensure!(dim % head == 0, "heads of {head} in {dim}");
        let heads = dim / head;
        Ok(Config { dim, depth, heads, channels: proj[1], written: f.shape("final_layer.linear.weight").map_or(0, |s| s[0] / (PATCH * PATCH)), mlp: f.shape("blocks.0.mlp.fc1.weight")?[0], size_cond: extra > base, style })
    }

    pub fn head(&self) -> usize {
        self.dim / self.heads
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    pub sigma: f32,
    /// `[CLIP_ROWS + T5_ROWS][2048]`.
    pub context: &'a [f32],
    /// Size values and masks, `POOLED` of them.
    pub pooled: &'a [f32],
    /// A ControlNet's outputs (`control_reference`, already scaled by its strength), one for each block that takes a skip:
    /// the last is added to the first skip taken. Empty for none.
    pub controls: &'a [Vec<f32>],
}

/// LayerNorm with weight and bias over rows of `w`'s width.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let zero = vec![0.0; w.len()];
    let mut n = layer_norm_mod(x, &zero, &zero, EPS);
    for row in n.chunks_exact_mut(w.len()) {
        row.iter_mut().zip(w.iter().zip(b)).for_each(|(v, (w, b))| *v = *v * w + b);
    }
    n
}

fn ln(f: &Named, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    Ok(layer_norm(x, &f.f32(&format!("{name}.weight"))?, &f.f32(&format!("{name}.bias"))?))
}

/// Python's `round`: halves to even.
fn round(x: f64) -> f64 {
    x.round_ties_even()
}

/// The turn of every picture token, `(cos, sin)` each `[tokens][head]` (a value for each of the head's elements, each
/// pair's value repeated twice): the first half of a head is turned by the column, the second by the row. The grid is
/// fitted into a base square of 32 patches.
pub fn rope(head: usize, th: usize, tw: usize) -> (Vec<f32>, Vec<f32>) {
    let (base_h, base_w) = (32.0, 32.0);
    let (r, tr) = (th as f64 / tw as f64, base_h / base_w);
    let (rh, rw) = if r > tr { (base_h, round(base_h / th as f64 * tw as f64)) } else { (round(base_w / tw as f64 * th as f64), base_w) };
    let (top, left) = (round((base_h - rh) / 2.0), round((base_w - rw) / 2.0));
    let (h0, h1, w0, w1) = (top, top + rh, left, left + rw);
    let line = |a: f64, b: f64, n: usize| -> Vec<f32> { (0..n).map(|i| (a + (b - a) * i as f64 / n as f64) as f32).collect() };
    let (gh, gw) = (line(h0, h1, th), line(w0, w1, tw));
    let dim = head / 2;
    let freqs: Vec<f32> = (0..dim / 2).map(|i| (1.0 / 10000f64.powf((2 * i) as f64 / dim as f64)) as f32).collect();
    let (mut cos, mut sin) = (Vec::with_capacity(th * tw * head), Vec::with_capacity(th * tw * head));
    for i in 0..th {
        for j in 0..tw {
            for pos in [gw[j], gh[i]] {
                for &f in &freqs {
                    let a = pos * f;
                    cos.extend([a.cos(); 2]);
                    sin.extend([a.sin(); 2]);
                }
            }
        }
    }
    (cos, sin)
}

/// Turn every head of `x` (`[rows][heads * head]`) over adjacent pairs by `(cos, sin)` (`[rows][head]`).
pub fn turn(x: &mut [f32], heads: usize, head: usize, cos: &[f32], sin: &[f32]) {
    for (r, row) in x.chunks_exact_mut(heads * head).enumerate() {
        for h in 0..heads {
            let p = &mut row[h * head..(h + 1) * head];
            for i in 0..head / 2 {
                let (a, b, c, s) = (p[2 * i], p[2 * i + 1], cos[r * head + 2 * i], sin[r * head + 2 * i]);
                p[2 * i] = a * c - b * s;
                p[2 * i + 1] = b * c + a * s;
            }
        }
    }
}

/// The final tokens (patch row, column, then channel, over `written` channels) as `[channels][height][width]`, the extra half left out.
pub fn unpatch(out: &[f32], written: usize, channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut y = vec![0.0; channels * height * width];
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for p in 0..PATCH {
            for q in 0..PATCH {
                for c in 0..channels {
                    y[(c * height + i * PATCH + p) * width + j * PATCH + q] = out[t * written * 4 + (p * PATCH + q) * written + c];
                }
            }
        }
    }
    y
}

/// Per-head layer norm of `x` with the weights and bias `{name}.weight`, `{name}.bias` (one head wide).
fn head_norm(f: &Named, name: &str, x: &mut [f32]) -> Result<()> {
    let w = f.f32(&format!("{name}.weight"))?;
    let b = f.f32(&format!("{name}.bias"))?;
    let n = layer_norm(x, &w, &b);
    x.copy_from_slice(&n);
    Ok(())
}

/// The meta values' embedding: `[6 * 256]`.
pub fn meta_embedding(meta: &[f32]) -> Vec<f32> {
    meta.iter().flat_map(|&v| timestep_embedding(v, 256)).collect()
}

/// The pooled T5 vector `[1024]`: attention of the mean row over the rows, from `pooler.*`.
pub fn pool(f: &Named, t5: &[f32]) -> Result<Vec<f32>> {
    let pos = f.f32("pooler.positional_embedding")?;
    let width = T5_WIDTH;
    let rows = pos.len() / width - 1;
    let t5 = &t5[..rows * width];
    let mut x = vec![0.0f32; width];
    for r in t5.chunks_exact(width) {
        x.iter_mut().zip(r).for_each(|(a, b)| *a += b / rows as f32);
    }
    x.extend_from_slice(t5);
    x.iter_mut().zip(&pos).for_each(|(a, b)| *a += b);
    let q = lin(f, "pooler.q_proj", &x[..width])?;
    let k = lin(f, "pooler.k_proj", &x)?;
    let v = lin(f, "pooler.v_proj", &x)?;
    let a = attention(&q, &k, &v, 8, 8, width / 8, 0);
    lin(f, "pooler.c_proj", &a)
}

/// The text rows `[CLIP_ROWS + T5_ROWS][1024]` the blocks read, from the packed caption and the masks.
pub fn text_rows(f: &Named, context: &[f32], masks: &[f32]) -> Result<Vec<f32>> {
    ensure!(context.len() == (CLIP_ROWS + T5_ROWS) * T5_WIDTH && masks.len() == CLIP_ROWS + T5_ROWS, "the caption is {} values, the masks {}", context.len(), masks.len());
    let clip: Vec<f32> = context[..CLIP_ROWS * T5_WIDTH].chunks_exact(T5_WIDTH).flat_map(|r| r[..CLIP_WIDTH].iter().copied()).collect();
    let mut up = lin(f, "mlp_t5.0", &context[CLIP_ROWS * T5_WIDTH..])?;
    silu(&mut up);
    let t5 = lin(f, "mlp_t5.2", &up)?;
    let padding = f.f32("text_embedding_padding")?;
    let mut rows = Vec::with_capacity((CLIP_ROWS + T5_ROWS) * CLIP_WIDTH);
    rows.extend_from_slice(&clip);
    rows.extend_from_slice(&t5);
    for r in 0..CLIP_ROWS + T5_ROWS {
        if masks[r] == 0.0 {
            rows[r * CLIP_WIDTH..(r + 1) * CLIP_WIDTH].copy_from_slice(&padding[r * CLIP_WIDTH..(r + 1) * CLIP_WIDTH]);
        }
    }
    Ok(rows)
}

/// The vector `c` every block's shift and the last layer read: the noise level's embedding plus the pooled text's and size's.
pub fn vector(f: &Named, c: &Config, step: &Step) -> Result<Vec<f32>> {
    let mut t = lin(f, "t_embedder.mlp.0", &timestep_embedding(step.sigma * 1000.0, 256))?;
    silu(&mut t);
    let mut t = lin(f, "t_embedder.mlp.2", &t)?;
    let mut extra = pool(f, &step.context[CLIP_ROWS * T5_WIDTH..])?;
    if c.size_cond {
        extra.extend(meta_embedding(&step.pooled[..6]));
    }
    if c.style {
        extra.extend_from_slice(&f.f32("style_embedder.weight")?[..c.dim]);
    }
    let mut e = lin(f, "extra_embedder.0", &extra)?;
    silu(&mut e);
    let e = lin(f, "extra_embedder.2", &e)?;
    t.iter_mut().zip(e).for_each(|(a, b)| *a += b);
    Ok(t)
}

fn columns(x: &[f32], width: usize, from: usize, count: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| r[from..from + count].iter().copied()).collect()
}

/// One block's self attention, cross attention over the text and feed-forward, added to `h` (after the skip, if it had one).
fn run_block(f: &Named, c: &Config, i: usize, h: &mut Vec<f32>, s: &[f32], text: &[f32], (cos, sin): (&[f32], &[f32])) -> Result<()> {
    let (d, head, heads) = (c.dim, c.head(), c.heads);
    let b = format!("blocks.{i}");
    let shift = lin(f, &format!("{b}.default_modulation.1"), s)?;
    let mut n = ln(f, &format!("{b}.norm1"), h)?;
    n.chunks_exact_mut(d).for_each(|r| r.iter_mut().zip(&shift).for_each(|(a, b)| *a += b));
    let all = lin(f, &format!("{b}.attn1.Wqkv"), &n)?;
    let (mut q, mut k, v) = (columns(&all, 3 * d, 0, d), columns(&all, 3 * d, d, d), columns(&all, 3 * d, 2 * d, d));
    head_norm(f, &format!("{b}.attn1.q_norm"), &mut q)?;
    head_norm(f, &format!("{b}.attn1.k_norm"), &mut k)?;
    turn(&mut q, heads, head, cos, sin);
    turn(&mut k, heads, head, cos, sin);
    let a = lin(f, &format!("{b}.attn1.out_proj"), &attention(&q, &k, &v, heads, heads, head, 0))?;
    h.iter_mut().zip(a).for_each(|(a, b)| *a += b);

    let n = ln(f, &format!("{b}.norm3"), h)?;
    let mut q = lin(f, &format!("{b}.attn2.q_proj"), &n)?;
    let kv = lin(f, &format!("{b}.attn2.kv_proj"), text)?;
    let (mut k, v) = (columns(&kv, 2 * d, 0, d), columns(&kv, 2 * d, d, d));
    head_norm(f, &format!("{b}.attn2.q_norm"), &mut q)?;
    head_norm(f, &format!("{b}.attn2.k_norm"), &mut k)?;
    turn(&mut q, heads, head, cos, sin);
    let a = lin(f, &format!("{b}.attn2.out_proj"), &attention(&q, &k, &v, heads, heads, head, 0))?;
    h.iter_mut().zip(a).for_each(|(a, b)| *a += b);

    let n = ln(f, &format!("{b}.norm2"), h)?;
    let mut up = lin(f, &format!("{b}.mlp.fc1"), &n)?;
    up.iter_mut().for_each(|v| *v = gelu_tanh(*v));
    let down = lin(f, &format!("{b}.mlp.fc2"), &up)?;
    h.iter_mut().zip(down).for_each(|(a, b)| *a += b);
    Ok(())
}

/// The reference implementation on the CPU: the picture's latent and the hint's (`hint`, the same shape, from the hint
/// picture through the VAE) are embedded by the network's own `x_embedder`, the hint through `before_proj` and added; the
/// blocks (no skips) run and each one's output goes through its `after_proj_list.{i}`. The text path is the model's;
/// the network takes no size values. Returns one `[tokens][dim]` output a block, not yet scaled by a strength.
pub fn control_reference(f: &Named, x: &Step, hint: &[f32]) -> Result<Vec<Vec<f32>>> {
    let c = Config::read(f)?;
    ensure!(!c.size_cond, "the ControlNet's extra_embedder takes size values, which its forward never passes");
    ensure!(f.has("before_proj.weight") && f.has("after_proj_list.0.weight"), "not a Hunyuan-DiT ControlNet");
    ensure!(hint.len() == x.latent.len(), "a hint of {} values for a latent of {}", hint.len(), x.latent.len());
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let text = text_rows(f, x.context, &x.pooled[6..])?;
    let cvec = vector(f, &c, x)?;
    let (cos, sin) = rope(c.head(), gh, gw);
    let mut s = cvec;
    silu(&mut s);
    let mut h = lin(f, "x_embedder.proj", &patches(x.latent, c.channels, x.height, x.width))?;
    let cond = lin(f, "before_proj", &lin(f, "x_embedder.proj", &patches(hint, c.channels, x.height, x.width))?)?;
    h.iter_mut().zip(cond).for_each(|(a, b)| *a += b);
    let mut out = Vec::with_capacity(c.depth);
    for i in 0..c.depth {
        run_block(f, &c, i, &mut h, &s, &text, (&cos, &sin))?;
        out.push(lin(f, &format!("after_proj_list.{i}"), &h)?);
    }
    Ok(out)
}

/// The noise estimate for the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let (d, head, heads) = (c.dim, c.head(), c.heads);
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    ensure!(x.pooled.len() == POOLED, "{} pooled values, {POOLED} wanted", x.pooled.len());
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let tokens = gh * gw;
    let text = text_rows(f, x.context, &x.pooled[6..])?;
    let cvec = vector(f, &c, x)?;
    let (cos, sin) = rope(head, gh, gw);

    let mut h = lin(f, "x_embedder.proj", &patches(x.latent, c.channels, x.height, x.width))?;
    let mut skips: Vec<Vec<f32>> = Vec::new();
    let half = c.depth / 2;
    let mut s = cvec.clone();
    silu(&mut s);
    let mut controls: Vec<&Vec<f32>> = x.controls.iter().collect();
    for i in 0..c.depth {
        let b = format!("blocks.{i}");
        if i > half {
            let mut skip = skips.pop().context("a skip")?;
            if !x.controls.is_empty() {
                let control = controls.pop().context("fewer controls than skips")?;
                ensure!(control.len() == skip.len(), "a control of {} values for rows of {}", control.len(), skip.len());
                skip.iter_mut().zip(control).for_each(|(a, b)| *a += b);
            }
            let cat: Vec<f32> = h.chunks_exact(d).zip(skip.chunks_exact(d)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect();
            h = lin(f, &format!("{b}.skip_linear"), &ln(f, &format!("{b}.skip_norm"), &cat)?)?;
        }
        run_block(f, &c, i, &mut h, &s, &text, (&cos, &sin))?;
        if i + 1 < half {
            skips.push(h.clone());
        }
    }
    ensure!(controls.is_empty(), "{} controls left over: a ControlNet for a deeper model", controls.len());

    let m = lin(f, "final_layer.adaLN_modulation.1", &s)?;
    let out = lin(f, "final_layer.linear", &layer_norm_mod(&h, &m[d..], &m[..d], EPS))?;
    debug_assert_eq!(out.len(), tokens * PATCH * PATCH * c.written);
    Ok(unpatch(&out, c.written, c.channels, x.height, x.width))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn a_square_grid_fills_the_base_square() {
        let (cos, _) = rope(8, 32, 32);
        // the first token is at the origin: every angle zero
        assert!(cos[..8].iter().all(|&c| c == 1.0));
        assert_eq!(cos.len(), 32 * 32 * 8);
    }

    /// `tools/hydit/reference.py` writes the directory: `OJAS_HYDIT_REF=<dir>`.
    #[test]
    fn reference_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_HYDIT_REF") else { return };
        let open = |name: &str| SafeIndex::open_file(format!("{dir}/{name}.safetensors")).unwrap();
        let (plain, style, control) = (open("hydit"), open("hydit_style"), open("hydit_control"));
        let st = SafeTensors::open(&format!("{dir}/hydit_io.safetensors")).unwrap();
        // cases 0, 1: the model; 2, 3: with the ControlNet's outputs at strength 0.7; 4, 5: with the style row
        for case in 0..6 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
            let main = Named { ix: if case >= 4 { &style } else { &plain }, prefix: "" };
            let mut step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, pooled: &pooled, controls: &[] };
            let controls: Vec<Vec<f32>> = if (2..4).contains(&case) {
                let hint = get("hint");
                let mut c = control_reference(&Named { ix: &control, prefix: "" }, &step, &hint).unwrap();
                c.iter_mut().for_each(|v| v.iter_mut().for_each(|a| *a *= 0.7));
                c
            } else {
                vec![]
            };
            step.controls = &controls;
            let e = crate::rel_l2(&reference(&main, &step).unwrap(), &get("out"));
            eprintln!("hydit case {case} ({} controls, style {}): rel-L2 {e:.2e}", controls.len(), case >= 4);
            assert!(e < 2e-3, "{case}: {e}");
        }
    }
}
