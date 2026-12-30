//! Qwen-Image (the original, and its Edit variants): the host side of the double-stream
//! transformer and a CPU reference of the whole pass. the reference pipeline's the reference implementation
//! is what it follows; the device pass is `ojas_cuda::qwen_image_v1`.
//!
//! The model: a text stream (the encoder's rows, RMS-normed and projected) and a picture
//! stream (2x2 patches of a 16-channel latent) go through 60 double blocks, each with its own
//! modulation, attention projections and feed-forward per stream, and one joint attention over
//! the text rows followed by the picture rows (the target's, then every reference's). Weights
//! may be float, bf16 or `F8_E4M3` with a scale a tensor.
//!
//! Latents are `[channels][height][width]`; a token is a 2x2 patch, its values ordered
//! channel, row, column.

use anyhow::{ensure, Context, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};
use ojas_formats::safetensors::SafeIndex;

use crate::ltx::embed::timestep_embedding;
use crate::ltx::ops::gelu_tanh;
use crate::mmdit::{add_gated, apply_rope, attention, layer_norm_mod, rms_norm, silu, threads};

pub const HEAD: usize = 128;
pub const PATCH: usize = 2;
const AXES: [usize; 3] = [16, 56, 56];
const THETA: f64 = 10_000.0;
pub const EPS: f32 = 1e-6;
pub const TIME: usize = 256;

/// The sizes, read from the file.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    /// Latent channels (a token has `channels * 4` values).
    pub channels: usize,
    /// Width of the text encoder's hidden states.
    pub text: usize,
    /// Inner width of the feed-forwards.
    pub hidden: usize,
}

/// A file's tensors under the prefix its names carry.
pub struct Named<'a> {
    pub ix: &'a SafeIndex,
    pub prefix: &'a str,
}

impl Named<'_> {
    /// The prefix in front of the names of a file ("model.diffusion_model." in whole
    /// checkpoints, none in the diffusion-model files).
    pub fn prefix_of(ix: &SafeIndex) -> &'static str {
        ["model.diffusion_model.net.", "diffusion_model.net.", "net.", "model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.names().any(|n| n.starts_with(p))).unwrap_or("")
    }
    pub fn name(&self, n: &str) -> String {
        format!("{}{n}", self.prefix)
    }
    pub fn has(&self, n: &str) -> bool {
        self.ix.contains(&self.name(n))
    }
    pub fn shape(&self, n: &str) -> Result<Vec<usize>> {
        Ok(self.ix.shape(&self.name(n))?.to_vec())
    }
    pub fn f32(&self, n: &str) -> Result<Vec<f32>> {
        read_any(self.ix, &self.name(n)).with_context(|| format!("reading {n}"))
    }
}

/// A tensor as f32 whatever it is stored as. `F8_E4M3` is the fp8 value times the scale
/// `<layer>.scale_weight` or `<layer>.weight_scale` when the file has one, else 1: the
/// diffusion-model files the reference pipeline ships for this model have fp8 in every tensor, norms and biases
/// included, with no scales.
pub fn read_any(ix: &SafeIndex, name: &str) -> Result<Vec<f32>> {
    if ix.dtype(name)? != "F8_E4M3" {
        return ix.read_f32(name);
    }
    let scale = match name.strip_suffix(".weight") {
        Some(stem) => crate::wan::weight_scale(ix, stem)?,
        None => 1.0,
    };
    Ok(ix.read_raw(name)?.into_iter().map(|b| crate::wan::e4m3(b) * scale).collect())
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let img = f.shape("img_in.weight").context("not a Qwen-Image transformer")?;
        let txt = f.shape("txt_in.weight")?;
        let (dim, patched) = (img[0], img[1]);
        let layers = (0..).take_while(|i| f.has(&format!("transformer_blocks.{i}.img_mod.1.weight"))).count();
        ensure!(layers > 0 && dim % HEAD == 0 && patched % (PATCH * PATCH) == 0, "not a Qwen-Image transformer");
        let hidden = f.shape("transformer_blocks.0.img_mlp.net.0.proj.weight")?[0];
        Ok(Config { dim, heads: dim / HEAD, layers, channels: patched / (PATCH * PATCH), text: txt[1], hidden })
    }
}

/// A latent `[channels][height][width]` and its sides.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// A reference's place: picture index, row offset and column offset (in latent pixels, as
    /// The reference pipeline's reference methods give them). Not read for the target.
    pub at: [i32; 3],
}

/// One denoising step's inputs.
pub struct Step<'a> {
    pub target: Picture<'a>,
    /// Noise level in `[0, 1]`.
    pub sigma: f32,
    /// `[tokens][text width]`.
    pub context: &'a [f32],
    pub references: &'a [Picture<'a>],
    /// Modulate the references as at noise level zero (Qwen-Image-Edit 2511).
    pub zero_references: bool,
}

pub fn check(c: &Config, x: &Step) -> Result<()> {
    for p in x.references.iter().chain([&x.target]) {
        ensure!(p.height * p.width > 0 && p.height % PATCH == 0 && p.width % PATCH == 0, "a latent of {}x{}: sides must be multiples of {PATCH}", p.height, p.width);
        ensure!(p.latent.len() == c.channels * p.height * p.width, "a latent of {} values is not {}x{}x{}", p.latent.len(), c.channels, p.height, p.width);
    }
    ensure!(!x.context.is_empty() && x.context.len() % c.text == 0, "the context is not {} wide", c.text);
    Ok(())
}

/// Where the rows of the joint sequence come from, and their places. Text first, then the
/// target's tokens, then each reference's.
pub struct Sequence {
    pub text: usize,
    /// Token counts of the pictures, the target first.
    pub pictures: Vec<usize>,
    pub rows: usize,
    /// Rows before the first reference.
    pub target_end: usize,
    positions: Vec<[f64; 3]>,
}

impl Sequence {
    /// `sides` are the latents' `(height, width)` and places, the target first.
    pub fn new(text: usize, sides: &[(usize, usize, [i32; 3])]) -> Sequence {
        let grid = |&(h, w, _): &(usize, usize, [i32; 3])| (h / PATCH, w / PATCH);
        let (th, tw) = grid(&sides[0]);
        let start = (tw / 2).max(th / 2);
        let mut positions: Vec<[f64; 3]> = (0..text).map(|i| [(start + i) as f64; 3]).collect();
        let mut pictures = Vec::new();
        for (n, side) in sides.iter().enumerate() {
            let (h, w) = grid(side);
            let [index, row, column] = if n == 0 { [0; 3] } else { side.2 };
            // The reference pipeline shifts a reference by half the offset, rounded, in tokens
            let (row, column) = (((row + 1) / 2) as f64, ((column + 1) / 2) as f64);
            let (ho, wo) = ((h / 2) as f64 - row, (w / 2) as f64 - column);
            positions.extend((0..h * w).map(|j| [f64::from(index), (j / w) as f64 - ho, (j % w) as f64 - wo]));
            pictures.push(h * w);
        }
        let rows = positions.len();
        Sequence { text, target_end: text + pictures[0], pictures, rows, positions }
    }

    /// Per-row `(cos, sin)`, each `[rows][64]`.
    pub fn rope(&self) -> (Vec<f32>, Vec<f32>) {
        let half = HEAD / 2;
        let (mut cos, mut sin) = (vec![0.0f32; self.rows * half], vec![0.0f32; self.rows * half]);
        for (row, position) in self.positions.iter().enumerate() {
            let mut at = row * half;
            for (&dim, &p) in AXES.iter().zip(position) {
                for i in 0..dim / 2 {
                    let angle = p / THETA.powf((2 * i) as f64 / dim as f64);
                    (cos[at], sin[at]) = (angle.cos() as f32, angle.sin() as f32);
                    at += 1;
                }
            }
        }
        (cos, sin)
    }
}

/// `[channels][height][width]` as `[(height/2) * (width/2)][channels * 4]`, a token's values
/// ordered channel, row, column.
pub fn patches(latent: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = Vec::with_capacity(latent.len());
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for c in 0..channels {
            for p in 0..PATCH {
                for q in 0..PATCH {
                    out.push(latent[(c * height + i * PATCH + p) * width + j * PATCH + q]);
                }
            }
        }
    }
    out
}

/// The inverse of [`patches`].
pub fn unpatch(tokens: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = vec![0.0; tokens.len()];
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for c in 0..channels {
            for p in 0..PATCH {
                for q in 0..PATCH {
                    out[(c * height + i * PATCH + p) * width + j * PATCH + q] = tokens[t * channels * 4 + (c * PATCH + p) * PATCH + q];
                }
            }
        }
    }
    out
}

/// The noise level's embedding, `[dim]`.
pub fn time_embedding(f: &Named, sigma: f32) -> Result<Vec<f32>> {
    let mut t = lin(f, "time_text_embed.timestep_embedder.linear_1", &timestep_embedding(sigma * 1000.0, TIME))?;
    silu(&mut t);
    lin(f, "time_text_embed.timestep_embedder.linear_2", &t)
}

/// `x · Wᵀ + b` of the matrix `<prefix>.weight`.
pub fn lin(f: &Named, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
    let w = f.f32(&format!("{prefix}.weight"))?;
    let bias = if f.has(&format!("{prefix}.bias")) { Some(f.f32(&format!("{prefix}.bias"))?) } else { None };
    let n = f.shape(&format!("{prefix}.weight"))?[0];
    let (k, rows) = (w.len() / n, x.len() / (w.len() / n));
    let mut out = vec![0.0; rows * n];
    gemm_nt(x, &w, bias.as_deref(), rows, k, n, Act::None, threads(), &mut out);
    Ok(out)
}

fn norm_weight(f: &Named, name: &str) -> Result<Vec<f32>> {
    f.f32(name)
}

/// The velocity of the target latent, on the CPU, one tensor loaded at a time.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    run(f, x, &[], None, None).map(|o| o.expect("the model's output"))
}

/// The main blocks of the model, with a ControlNet's addends (`controls[i]`, `[tokens][dim]`, added to the target's rows after
/// block `i`), or as a ControlNet when `hint` is given (`[channels][height][width]`: its `controlnet_x_embedder` rows join the
/// picture's, and each block's picture rows go to `taps`; no output is made).
fn run(f: &Named, x: &Step, controls: &[Vec<f32>], hint: Option<&[f32]>, mut taps: Option<&mut Vec<Vec<f32>>>) -> Result<Option<Vec<f32>>> {
    let c = Config::read(f)?;
    check(&c, x)?;
    let d = c.dim;
    let sides: Vec<(usize, usize, [i32; 3])> = [&x.target].into_iter().chain(x.references).map(|p| (p.height, p.width, p.at)).collect();
    let seq = Sequence::new(x.context.len() / c.text, &sides);
    let pe = seq.rope();

    let mut text = x.context.to_vec();
    rms_norm(&mut text, &norm_weight(f, "txt_norm.weight")?, EPS);
    let mut text = lin(f, "txt_in", &text)?;
    let mut image = Vec::with_capacity((seq.rows - seq.text) * d);
    for p in [&x.target].into_iter().chain(x.references) {
        image.extend(lin(f, "img_in", &patches(p.latent, c.channels, p.height, p.width))?);
    }
    if let Some(hint) = hint {
        ensure!(x.references.is_empty() && hint.len() == x.target.latent.len(), "a hint of {} values for a latent of {}", hint.len(), x.target.latent.len());
        let add = lin(f, "controlnet_x_embedder", &patches(hint, c.channels, x.target.height, x.target.width))?;
        image.iter_mut().zip(add).for_each(|(a, b)| *a += b);
    }

    let temb = time_embedding(f, x.sigma)?;
    let zero = if x.zero_references && !x.references.is_empty() { Some(time_embedding(f, 0.0)?) } else { None };
    let (n_target, n_images) = (seq.pictures[0], image.len() / d);
    let silu_of = |v: &[f32]| {
        let mut v = v.to_vec();
        silu(&mut v);
        v
    };
    let cond = silu_of(&temb);
    let cond_zero = zero.as_deref().map(silu_of);

    for i in 0..c.layers {
        let p = format!("transformer_blocks.{i}");
        let img_mod = lin(f, &format!("{p}.img_mod.1"), &cond)?;
        let img_mod_zero = cond_zero.as_ref().map(|z| lin(f, &format!("{p}.img_mod.1"), z)).transpose()?;
        let txt_mod = lin(f, &format!("{p}.txt_mod.1"), &cond)?;
        let part = |m: &[f32], k: usize| m[k * d..(k + 1) * d].to_vec();
        // the picture rows: those before the references take `img_mod`, the references the zero's
        let by_rows = |h: &[f32], half: usize, norm: bool| -> Vec<f32> {
            let _ = norm;
            let (shift, scale) = (half * 3, half * 3 + 1);
            let mut out = layer_norm_mod(&h[..n_target * d], &part(&img_mod, scale), &part(&img_mod, shift), EPS);
            let rest = &h[n_target * d..];
            let m = img_mod_zero.as_deref().unwrap_or(&img_mod);
            out.extend(layer_norm_mod(rest, &part(m, scale), &part(m, shift), EPS));
            out
        };
        let img_n = by_rows(&image, 0, true);
        let txt_n = layer_norm_mod(&text, &part(&txt_mod, 1), &part(&txt_mod, 0), EPS);

        let proj = |name: &str, h: &[f32]| lin(f, &format!("{p}.attn.{name}"), h);
        let (mut iq, mut ik, iv) = (proj("to_q", &img_n)?, proj("to_k", &img_n)?, proj("to_v", &img_n)?);
        let (mut tq, mut tk, tv) = (proj("add_q_proj", &txt_n)?, proj("add_k_proj", &txt_n)?, proj("add_v_proj", &txt_n)?);
        rms_norm(&mut iq, &norm_weight(f, &format!("{p}.attn.norm_q.weight"))?, EPS);
        rms_norm(&mut ik, &norm_weight(f, &format!("{p}.attn.norm_k.weight"))?, EPS);
        rms_norm(&mut tq, &norm_weight(f, &format!("{p}.attn.norm_added_q.weight"))?, EPS);
        rms_norm(&mut tk, &norm_weight(f, &format!("{p}.attn.norm_added_k.weight"))?, EPS);
        let join = |a: &[f32], b: &[f32]| [a, b].concat();
        let (mut q, mut k, v) = (join(&tq, &iq), join(&tk, &ik), join(&tv, &iv));
        apply_rope(&mut q, &pe, c.heads, HEAD);
        apply_rope(&mut k, &pe, c.heads, HEAD);
        let o = attention(&q, &k, &v, c.heads, c.heads, HEAD, 0);
        let (o_txt, o_img) = o.split_at(seq.text * d);
        let img_attn = proj("to_out.0", o_img)?;
        let txt_attn = proj("to_add_out", o_txt)?;

        let gated = |h: &mut [f32], y: &[f32], m: &[f32], m_zero: Option<&[f32]>, k: usize, first: usize| {
            let (a, b) = h.split_at_mut(first * d);
            add_gated(a, &y[..first * d], &part(m, k));
            add_gated(b, &y[first * d..], &part(m_zero.unwrap_or(m), k));
        };
        gated(&mut image, &img_attn, &img_mod, img_mod_zero.as_deref(), 2, n_target);
        add_gated(&mut text, &txt_attn, &part(&txt_mod, 2));

        let img_n = by_rows(&image, 1, false);
        let txt_n = layer_norm_mod(&text, &part(&txt_mod, 4), &part(&txt_mod, 3), EPS);
        let ff = |stream: &str, h: &[f32]| -> Result<Vec<f32>> {
            let mut a = lin(f, &format!("{p}.{stream}_mlp.net.0.proj"), h)?;
            a.iter_mut().for_each(|v| *v = gelu_tanh(*v));
            lin(f, &format!("{p}.{stream}_mlp.net.2"), &a)
        };
        let y = ff("img", &img_n)?;
        gated(&mut image, &y, &img_mod, img_mod_zero.as_deref(), 5, n_target);
        let y = ff("txt", &txt_n)?;
        add_gated(&mut text, &y, &part(&txt_mod, 5));
        let _ = n_images;
        if let Some(add) = controls.get(i) {
            ensure!(add.len() <= n_target * d, "a control of {} values for {} picture rows", add.len(), n_target);
            image.iter_mut().zip(add).for_each(|(a, b)| *a += b);
        }
        if let Some(t) = taps.as_deref_mut() {
            t.push(image[..n_target * d].to_vec());
        }
    }
    if hint.is_some() {
        return Ok(None);
    }

    let emb = lin(f, "norm_out.linear", &cond)?;
    let (scale, shift) = emb.split_at(d);
    let normed = layer_norm_mod(&image[..n_target * d], scale, shift, EPS);
    let out = lin(f, "proj_out", &normed)?;
    Ok(Some(unpatch(&out, c.channels, x.target.height, x.target.width)))
}

/// [`reference`] with a ControlNet's addends (scaled by its strength).
pub fn reference_controlled(f: &Named, x: &Step, controls: &[Vec<f32>]) -> Result<Vec<f32>> {
    run(f, x, controls, None, None).map(|o| o.expect("the model's output"))
}

/// The main model's block count a Qwen-Image ControlNet's outputs are spread over.
pub const MAIN_LAYERS: usize = 60;

/// The reference implementation (InstantX's union ControlNet): one linear after each of its blocks, each output repeated to
/// cover the main model's 60. `control` is its own file, `x` the target with no references and `hint` a latent of the same shape.
pub fn control_outputs(control: &Named, x: &Step, hint: &[f32]) -> Result<Vec<Vec<f32>>> {
    let c = Config::read(control)?;
    let mut taps = Vec::new();
    run(control, x, &[], Some(hint), Some(&mut taps))?;
    let outs = taps.iter().enumerate().map(|(i, t)| lin(control, &format!("controlnet_blocks.{i}"), t)).collect::<Result<Vec<_>>>()?;
    let repeat = MAIN_LAYERS.div_ceil(c.layers);
    Ok(outs.into_iter().flat_map(|o| std::iter::repeat(o).take(repeat)).take(MAIN_LAYERS).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_go_back_to_the_latent() {
        let x: Vec<f32> = (0..3 * 4 * 6).map(|i| i as f32).collect();
        assert_eq!(unpatch(&patches(&x, 3, 4, 6), 3, 4, 6), x);
        // the first token holds the 2x2 corner of each channel
        assert_eq!(patches(&x, 3, 4, 6)[..8], [0.0, 1.0, 6.0, 7.0, 24.0, 25.0, 30.0, 31.0]);
    }

    #[test]
    fn places_follow_the_text_and_centre_on_each_picture() {
        let s = Sequence::new(3, &[(4, 6, [0; 3]), (2, 2, [1, 0, 0])]);
        assert_eq!((s.rows, s.target_end), (3 + 6 + 1, 9));
        // the text starts at the larger half of the target's grid, 3 / 2
        assert_eq!(s.positions[0], [1.0; 3]);
        assert_eq!(s.positions[3], [0.0, -1.0, -1.0]);
        assert_eq!(s.positions[9], [1.0, -0.0, -0.0]);
    }

    /// The CPU pass against the reference pipeline's, on a tiny model with random weights: the directory
    /// `tools/qwen_image/reference.py` writes, as `OJAS_QWEN_IMAGE1_REF`.
    #[test]
    fn reference_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_QWEN_IMAGE1_REF") else { return };
        let ix = SafeIndex::open_file(format!("{dir}/weights.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        let st = ojas_formats::safetensors::SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in ["t2i", "edit", "zero"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let picture = |n: &str| {
                let s = st.shape(&format!("{case}.{n}")).unwrap();
                (get(n), s[1], s[2])
            };
            let (x, h, w) = picture("x");
            let refs: Vec<_> = (0..).map(|i| format!("ref{i}")).take_while(|n| st.shape(&format!("{case}.{n}")).is_ok()).map(|n| picture(&n)).collect();
            let references: Vec<Picture> = refs.iter().enumerate().map(|(i, (l, h, w))| Picture { latent: l, height: *h, width: *w, at: [i as i32 + 1, 0, 0] }).collect();
            let context = get("context");
            let step = Step { target: Picture { latent: &x, height: h, width: w, at: [0; 3] }, sigma: get("sigma")[0], context: &context, references: &references, zero_references: case == "zero" };
            let (ours, theirs) = (reference(&f, &step).unwrap(), get("out"));
            let error = crate::rel_l2(&ours, &theirs);
            eprintln!("{case}: rel-L2 {error:.6}");
            assert!(error < 2e-3, "{case}: {error}");
        }
    }
}
