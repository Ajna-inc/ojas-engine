//! Stable Diffusion 3 and 3.5 (Medium, Large, Large Turbo): the MMDiT with a text stream and
//! a picture stream per block, one joint attention over the text rows and then the picture
//! rows, and no rotary tables (the picture's places are a learned table, cropped to the
//! picture). A CPU reference of the whole pass after the reference implementation's
//! the reference implementation; the device pass is `ojas_cuda::sd3`.
//!
//! Heads are 64 wide and a model's width is 64 times its depth. 3.5 Medium's picture stream
//! has a second, picture-only attention in its first blocks ("dual attention"); in every
//! model the last text block only makes keys and values.
//!
//! Latents are `[channels][height][width]`; a token is a 2x2 patch in, and a 2x2 patch out
//! with the channels last (the two orders the reference pipeline's patch embedding and `unpatchify` use).

use anyhow::{ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::ltx::ops::gelu_tanh;
use crate::mmdit::{attention, layer_norm_mod, rms_norm, silu};
use crate::qwen_image_v1::{lin, patches, Named};

pub const HEAD: usize = 64;
pub const PATCH: usize = 2;
pub const EPS: f32 = 1e-6;
pub const TIME: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub heads: usize,
    pub depth: usize,
    pub channels: usize,
    /// Width of a context row, and of the pooled vector.
    pub context: usize,
    pub pooled: usize,
    /// The learned positions' grid is this many patches on a side.
    pub grid: usize,
    pub mlp: usize,
    /// Queries and keys are normed (3.5), by RMS.
    pub qk_norm: bool,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let proj = f.shape("x_embedder.proj.weight").context("not an SD3 transformer")?;
        ensure!(proj.len() == 4 && proj[2] == PATCH && proj[3] == PATCH, "x_embedder.proj is {proj:?}");
        let dim = proj[0];
        let depth = (0..).take_while(|i| f.has(&format!("joint_blocks.{i}.x_block.attn.qkv.weight"))).count();
        ensure!(depth > 0 && dim % HEAD == 0 && depth <= dim / HEAD, "{depth} blocks of width {dim}: SD3's width is {HEAD} times its depth (a ControlNet has fewer blocks)");
        let table = f.shape("pos_embed")?;
        let grid = (table[1] as f64).sqrt().round() as usize;
        ensure!(table.len() == 3 && grid * grid == table[1] && table[2] == dim, "pos_embed is {table:?}");
        Ok(Config {
            dim,
            heads: dim / HEAD,
            depth,
            channels: proj[1],
            context: f.shape("context_embedder.weight")?[1],
            pooled: f.shape("y_embedder.mlp.0.weight")?[1],
            grid,
            mlp: f.shape("joint_blocks.0.x_block.mlp.fc1.weight")?[0],
            qk_norm: f.has("joint_blocks.0.x_block.attn.ln_q.weight"),
        })
    }

    /// Whether picture block `i` has the second attention.
    pub fn dual(f: &Named, i: usize) -> bool {
        f.has(&format!("joint_blocks.{i}.x_block.attn2.qkv.weight"))
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// Noise level in `[0, 1]`.
    pub sigma: f32,
    /// `[tokens][context]`.
    pub context: &'a [f32],
    /// The two CLIP encoders' pooled states joined.
    pub pooled: &'a [f32],
}

/// The learned positions of an `h x w` grid of patches: the centre of the table.
pub fn positions(f: &Named, c: &Config, h: usize, w: usize) -> Result<Vec<f32>> {
    ensure!(h <= c.grid && w <= c.grid, "a picture of {h}x{w} patches, the table has {}", c.grid);
    let table = f.f32("pos_embed")?;
    let (top, left) = ((c.grid - h) / 2, (c.grid - w) / 2);
    let mut out = Vec::with_capacity(h * w * c.dim);
    for i in 0..h {
        for j in 0..w {
            let at = ((top + i) * c.grid + left + j) * c.dim;
            out.extend_from_slice(&table[at..at + c.dim]);
        }
    }
    Ok(out)
}

/// Tokens whose values are ordered patch row, patch column, channel, as the final layer
/// writes them, as `[channels][height][width]`.
pub fn unpatch(tokens: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = vec![0.0; tokens.len()];
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for p in 0..PATCH {
            for q in 0..PATCH {
                for c in 0..channels {
                    out[(c * height + i * PATCH + p) * width + j * PATCH + q] = tokens[t * channels * 4 + (p * PATCH + q) * channels + c];
                }
            }
        }
    }
    out
}

fn columns(x: &[f32], width: usize, from: usize, count: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| r[from..from + count].iter().copied()).collect()
}

/// `x + gate * y` row by row, one gate.
fn gated(x: &mut [f32], y: &[f32], gate: &[f32]) {
    for (x, (y, g)) in x.iter_mut().zip(y.iter().zip(gate.iter().cycle())) {
        *x += y * g;
    }
}

/// q, k and v of a stream's rows from the file's fused `qkv`, with the queries' and keys' norms.
fn qkv(f: &Named, c: &Config, p: &str, x: &[f32]) -> Result<[Vec<f32>; 3]> {
    let d = c.dim;
    let all = lin(f, &format!("{p}.qkv"), x)?;
    let (mut q, mut k, v) = (columns(&all, 3 * d, 0, d), columns(&all, 3 * d, d, d), columns(&all, 3 * d, 2 * d, d));
    if c.qk_norm {
        rms_norm(&mut q, &f.f32(&format!("{p}.ln_q.weight"))?, EPS);
        rms_norm(&mut k, &f.f32(&format!("{p}.ln_k.weight"))?, EPS);
    }
    Ok([q, k, v])
}

/// The velocity of the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    run(f, x, &[], None)?.0.context("the model's output")
}

/// [`reference`] with a ControlNet's addends (scaled by its strength), one for each of the first blocks.
pub fn reference_controlled(f: &Named, x: &Step, controls: &[Vec<f32>]) -> Result<Vec<f32>> {
    run(f, x, controls, None)?.0.context("the model's output")
}

/// The reference implementation (SD3's own ControlNet class: the main model's blocks, a hint embedder `pos_embed_input` and a
/// linear after each block, no final layer; the pooled vector is zeroed): the outputs for the main model's blocks. `hint` is a
/// latent `[channels][height][width]` of the picture's size. Each block's output is repeated `main depth / blocks` times (one less
/// for the last block), as the reference pipeline does.
pub fn control_outputs(f: &Named, x: &Step, hint: &[f32]) -> Result<Vec<Vec<f32>>> {
    let (_, taps) = run(f, x, &[], Some(hint))?;
    let c = Config::read(f)?;
    let blocks = taps.len();
    let mut out = Vec::new();
    for (i, t) in taps.iter().enumerate() {
        let o = lin(f, &format!("controlnet_blocks.{i}"), t)?;
        let mut count = (c.dim / HEAD) / blocks;
        if i == blocks - 1 {
            count -= 1;
        }
        for _ in 0..count {
            out.push(o.clone());
        }
    }
    Ok(out)
}

/// The reference implementation the reference implementation, the SD3.5 Large ControlNets of Stability): a stack of picture-only
/// blocks (adaLN, self attention, feed-forward) over the picture's tokens plus the hint's, the conditioning vector from the timestep
/// and the pooled text (through a second vector embedder in the files with `orig_y_embedder`, whose blocks then all read the first
/// tokens), and a linear after each block. Returns each block's output repeated `ceil(main_double / blocks)` times, not yet scaled
/// by a strength: the reference implementation. `hint` is a latent `[hint channels][height][width]` of the picture's size.
pub fn embedder_outputs(f: &Named, x: &Step, hint: &[f32], main_double: usize) -> Result<Vec<Vec<f32>>> {
    let shape = f.shape("x_embedder.proj.weight").context("not a ControlNetEmbedder")?;
    ensure!(shape.len() == 4 && shape[2] == PATCH && shape[3] == PATCH, "x_embedder.proj is {shape:?}");
    let (d, channels) = (shape[0], shape[1]);
    let blocks = (0..).take_while(|i| f.has(&format!("transformer_blocks.{i}.attn.qkv.weight"))).count();
    ensure!(blocks > 0 && d % HEAD == 0 && f.has("controlnet_blocks.0.weight"), "{blocks} blocks of width {d}");
    let cin = f.shape("pos_embed_input.proj.weight")?[1];
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == channels * x.height * x.width, "a latent of {} values is not {channels}x{}x{}", x.latent.len(), x.height, x.width);
    ensure!(hint.len() == cin * x.height * x.width, "a hint of {} values is not {cin}x{}x{}", hint.len(), x.height, x.width);
    let double = f.has("orig_y_embedder.mlp.0.weight");
    let c = Config { dim: d, heads: d / HEAD, depth: blocks, channels, context: 0, pooled: 0, grid: 0, mlp: 4 * d, qk_norm: f.has("transformer_blocks.0.attn.ln_q.weight") };
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);

    let mut img = lin(f, "x_embedder.proj", &patches(x.latent, channels, x.height, x.width))?;
    if !double {
        img.iter_mut().zip(sincos_positions(d, gw, gh)).for_each(|(a, b)| *a += b);
    }
    let mut vec = lin(f, "t_embedder.mlp.0", &timestep_embedding(x.sigma * 1000.0, TIME))?;
    silu(&mut vec);
    let mut vec = lin(f, "t_embedder.mlp.2", &vec)?;
    let embed = |name: &str, v: &[f32]| -> Result<Vec<f32>> {
        let mut a = lin(f, &format!("{name}.mlp.0"), v)?;
        silu(&mut a);
        lin(f, &format!("{name}.mlp.2"), &a)
    };
    let y = if double { embed("y_embedder", &embed("orig_y_embedder", x.pooled)?)? } else { embed("y_embedder", x.pooled)? };
    vec.iter_mut().zip(y).for_each(|(a, b)| *a += b);
    img.iter_mut().zip(lin(f, "pos_embed_input.proj", &patches(hint, cin, x.height, x.width))?).for_each(|(a, b)| *a += b);
    let mut cond = vec;
    silu(&mut cond);

    let repeat = main_double.div_ceil(blocks);
    let mut out = Vec::with_capacity(blocks * repeat);
    for i in 0..blocks {
        let p = format!("transformer_blocks.{i}");
        let m = lin(f, &format!("{p}.adaLN_modulation.1"), &cond)?;
        let part = |k: usize| m[k * d..(k + 1) * d].to_vec();
        let [q, k, v] = qkv(f, &c, &format!("{p}.attn"), &layer_norm_mod(&img, &part(1), &part(0), EPS))?;
        let mut h = img.clone();
        gated(&mut h, &lin(f, &format!("{p}.attn.proj"), &attention(&q, &k, &v, c.heads, c.heads, HEAD, 0))?, &part(2));
        let mut a = lin(f, &format!("{p}.mlp.fc1"), &layer_norm_mod(&h, &part(4), &part(3), EPS))?;
        a.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        gated(&mut h, &lin(f, &format!("{p}.mlp.fc2"), &a)?, &part(5));
        let o = lin(f, &format!("controlnet_blocks.{i}"), &h)?;
        if !double {
            img = h;
        }
        for _ in 0..repeat {
            out.push(o.clone());
        }
    }
    Ok(out)
}

/// The reference implementation of a `w x h` grid of patches: the width's half first, then the height's, each half sines
/// then cosines, over a grid that runs from `center - magnitude` to `center + magnitude` (scaled by the grid's aspect on the longer side).
fn sincos_positions(dim: usize, w: usize, h: usize) -> Vec<f32> {
    let small = h.min(w) as f64;
    let (val_h, val_w) = (h as f64 / small * 7.5, w as f64 / small * 7.5);
    let line = |n: usize, val: f64| -> Vec<f64> { (0..n).map(|i| if n == 1 { -val + 7.5 } else { (-val + 7.5) + (2.0 * val) * i as f64 / (n - 1) as f64 }).collect() };
    let (rows, cols) = (line(h, val_h), line(w, val_w));
    let half = dim / 2;
    let one = |pos: f64| -> Vec<f32> {
        let n = half / 2;
        let angle = |j: usize| pos * (1.0 / 10000f64.powf(j as f64 / n as f64));
        (0..n).map(|j| angle(j).sin() as f32).chain((0..n).map(|j| angle(j).cos() as f32)).collect()
    };
    let mut out = Vec::with_capacity(h * w * dim);
    for r in &rows {
        for cl in &cols {
            out.extend(one(*cl));
            out.extend(one(*r));
        }
    }
    out
}

fn run(f: &Named, x: &Step, controls: &[Vec<f32>], hint: Option<&[f32]>) -> Result<(Option<Vec<f32>>, Vec<Vec<f32>>)> {
    let c = Config::read(f)?;
    let mut taps: Vec<Vec<f32>> = Vec::new();
    let d = c.dim;
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    ensure!(!x.context.is_empty() && x.context.len() % c.context == 0 && x.pooled.len() == c.pooled, "context rows of {} and a pooled vector of {}", c.context, c.pooled);
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let words = x.context.len() / c.context;

    let mut img = lin(f, "x_embedder.proj", &patches(x.latent, c.channels, x.height, x.width))?;
    img.iter_mut().zip(positions(f, &c, gh, gw)?).for_each(|(a, b)| *a += b);
    if let Some(hint) = hint {
        let cin = f.shape("pos_embed_input.proj.weight")?[1];
        ensure!(hint.len() == cin * x.height * x.width, "a hint of {} values is not {cin}x{}x{}", hint.len(), x.height, x.width);
        let add = lin(f, "pos_embed_input.proj", &patches(hint, cin, x.height, x.width))?;
        img.iter_mut().zip(add).for_each(|(a, b)| *a += b);
    }
    let zero_pooled = vec![0.0f32; c.pooled];
    let pooled: &[f32] = if hint.is_some() { &zero_pooled } else { x.pooled };
    let mut vec = lin(f, "t_embedder.mlp.0", &timestep_embedding(x.sigma * 1000.0, TIME))?;
    silu(&mut vec);
    let mut vec = lin(f, "t_embedder.mlp.2", &vec)?;
    let mut y = lin(f, "y_embedder.mlp.0", pooled)?;
    silu(&mut y);
    vec.iter_mut().zip(lin(f, "y_embedder.mlp.2", &y)?).for_each(|(a, b)| *a += b);
    let mut cond = vec.clone();
    silu(&mut cond);
    let mut txt = lin(f, "context_embedder", x.context)?;

    for i in 0..c.depth {
        let (cb, xb) = (format!("joint_blocks.{i}.context_block"), format!("joint_blocks.{i}.x_block"));
        let last = !f.has(&format!("{cb}.mlp.fc1.weight"));
        let dual = Config::dual(f, i);
        let part = |m: &[f32], k: usize| m[k * d..(k + 1) * d].to_vec();
        let img_mod = lin(f, &format!("{xb}.adaLN_modulation.1"), &cond)?;
        let txt_mod = lin(f, &format!("{cb}.adaLN_modulation.1"), &cond)?;

        let [tq, tk, tv] = qkv(f, &c, &format!("{cb}.attn"), &layer_norm_mod(&txt, &part(&txt_mod, 1), &part(&txt_mod, 0), EPS))?;
        let img_n = layer_norm_mod(&img, &part(&img_mod, 1), &part(&img_mod, 0), EPS);
        let [iq, ik, iv] = qkv(f, &c, &format!("{xb}.attn"), &img_n)?;
        let join = |a: &[f32], b: &[f32]| [a, b].concat();
        let out = attention(&join(&tq, &iq), &join(&tk, &ik), &join(&tv, &iv), c.heads, c.heads, HEAD, 0);
        let (out_txt, out_img) = out.split_at(words * d);

        let mut attn2 = None;
        if dual {
            let n2 = layer_norm_mod(&img, &part(&img_mod, 7), &part(&img_mod, 6), EPS);
            let [q, k, v] = qkv(f, &c, &format!("{xb}.attn2"), &n2)?;
            attn2 = Some(lin(f, &format!("{xb}.attn2.proj"), &attention(&q, &k, &v, c.heads, c.heads, HEAD, 0))?);
        }
        gated(&mut img, &lin(f, &format!("{xb}.attn.proj"), out_img)?, &part(&img_mod, 2));
        if let Some(a) = &attn2 {
            gated(&mut img, a, &part(&img_mod, 8));
        }
        let mlp = |p: &str, h: &[f32]| -> Result<Vec<f32>> {
            let mut a = lin(f, &format!("{p}.mlp.fc1"), h)?;
            a.iter_mut().for_each(|v| *v = gelu_tanh(*v));
            lin(f, &format!("{p}.mlp.fc2"), &a)
        };
        let y = mlp(&xb, &layer_norm_mod(&img, &part(&img_mod, 4), &part(&img_mod, 3), EPS))?;
        gated(&mut img, &y, &part(&img_mod, 5));
        if let Some(add) = controls.get(i) {
            ensure!(add.len() == img.len(), "a control of {} values for {} picture values", add.len(), img.len());
            img.iter_mut().zip(add).for_each(|(a, b)| *a += b);
        }
        if hint.is_some() {
            taps.push(img.clone());
        }
        if last {
            break;
        }
        gated(&mut txt, &lin(f, &format!("{cb}.attn.proj"), out_txt)?, &part(&txt_mod, 2));
        let y = mlp(&cb, &layer_norm_mod(&txt, &part(&txt_mod, 4), &part(&txt_mod, 3), EPS))?;
        gated(&mut txt, &y, &part(&txt_mod, 5));
    }

    if hint.is_some() {
        return Ok((None, taps));
    }
    let emb = lin(f, "final_layer.adaLN_modulation.1", &cond)?;
    let (shift, scale) = emb.split_at(d);
    let out = lin(f, "final_layer.linear", &layer_norm_mod(&img, scale, shift, EPS))?;
    Ok((Some(unpatch(&out, c.channels, x.height, x.width)), taps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn channels_come_last_in_the_output_patches() {
        // one token: values ordered (row, column, channel)
        let t: Vec<f32> = (0..2 * 4).map(|i| i as f32).collect();
        let x = unpatch(&t, 2, 2, 2);
        assert_eq!(x, vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]);
    }

    /// `tools/sd3/reference.py` writes the directory: `OJAS_SD3_REF=<dir>`.
    #[test]
    fn reference_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_SD3_REF") else { return };
        for name in ["sd3_large", "sd3_medium"] {
            let ix = SafeIndex::open_file(format!("{dir}/{name}.safetensors")).unwrap();
            let f = Named { ix: &ix, prefix: "" };
            let st = SafeTensors::open(&format!("{dir}/{name}_io.safetensors")).unwrap();
            for case in 0..2 {
                let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
                let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
                let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
                let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("sigma")[0], context: &context, pooled: &pooled };
                let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e}");
                assert!(e < 2e-3, "{name} {case}: {e}");
            }
        }
    }
}
