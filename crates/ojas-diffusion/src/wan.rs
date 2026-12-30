//! Wan 2.x video transformers: the file's shape, the latent as tokens and back, the rotary
//! tables, the noise level's modulations, and a CPU reference of the whole forward pass. The
//! blocks run on the device (`ojas_cuda::wan`); the reference implementation is the reference.
//!
//! Weights are F16, or `F8_E4M3` with one scale a tensor (`<layer>.scale_weight`): the weight
//! is the fp8 value times the scale. The `scale_input` such files also carry is for hardware
//! that multiplies in fp8; a product with float activations does not use it.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;

use crate::ltx::block::Lin;
use crate::ltx::embed::timestep_embedding;
use crate::ltx::ops::{gelu_tanh, rms_norm};

/// The side of the square of latent pixels in one token; a token is one latent frame deep.
pub const PATCH: usize = 2;
/// Values in one attention head.
pub const HEAD: usize = 128;
/// Epsilon of every norm in the model.
pub const EPS: f32 = 1e-6;
const THETA: f64 = 10000.0;

/// The 14B text-to-video pair: the high-noise expert runs while the noise level is at least
/// this, the low-noise expert from there down.
pub const T2V_BOUNDARY: f32 = 0.875;

/// How many of the steps `sigmas` (their levels and the last one's end) belong to the
/// high-noise expert.
pub fn switch_step(sigmas: &[f32], boundary: f32) -> usize {
    let steps = sigmas.len().saturating_sub(1);
    sigmas[..steps].iter().position(|&s| s < boundary).unwrap_or(steps)
}

/// The model's shape, read from its file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WanConfig {
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub ffn: usize,
    /// Latent channels in (a model that takes a picture has it concatenated here) and out.
    pub in_dim: usize,
    pub out_dim: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    /// Wan 2.1 image-to-video and first-last-frame models, Fun camera 1.1: tokens of CLIP vision features the model takes
    /// (257 of one picture, or what `img_emb.emb_pos` holds), 0 for a model without a picture encoder.
    pub img_tokens: usize,
    /// Channels of the reference picture's latent that `ref_conv` takes (MagRef, Fun reference), 0 without one.
    pub ref_in: usize,
    /// VACE: the extra blocks (`vace_blocks`) and the channels of the second video they embed, 0 without them.
    pub vace_layers: usize,
    pub vace_in: usize,
    /// Fun camera: the channels of a camera-pose video the control adapter takes (24), 0 without one.
    pub camera_in: usize,
}

/// Width of a CLIP vision feature (ViT-H).
pub const CLIP_DIM: usize = 1280;
/// Tokens of the features of one picture: a class token and 16 x 16 patches.
pub const CLIP_TOKENS: usize = 257;
/// Epsilon of the picture encoder's layer norms (the reference framework's default).
const LAYER_NORM_EPS: f32 = 1e-5;

/// Noise levels of `steps` flow steps, evenly spaced and then moved towards noise by
/// `shift`: from 1 down to 0, `steps + 1` values.
pub fn flow_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    (0..=steps)
        .map(|i| {
            let t = 1.0 - i as f32 / steps as f32;
            shift * t / (1.0 + (shift - 1.0) * t)
        })
        .collect()
}

/// What a file may hold for a matrix beside its weight and bias: the scales of fp8, and
/// The reference pipeline's note of the format.
const BESIDE: [&str; 4] = ["scale_weight", "weight_scale", "scale_input", "comfy_quant"];

impl WanConfig {
    /// Every tensor of a transformer of this shape.
    pub fn tensors(&self) -> BTreeMap<String, Vec<usize>> {
        let (dim, token) = (self.dim, PATCH * PATCH);
        let mut out = BTreeMap::new();
        let mut lin = |name: String, shape: Vec<usize>| {
            out.insert(format!("{name}.bias"), vec![shape[0]]);
            out.insert(format!("{name}.weight"), shape);
        };
        lin("patch_embedding".into(), vec![dim, self.in_dim, 1, PATCH, PATCH]);
        lin("text_embedding.0".into(), vec![dim, self.text_dim]);
        lin("text_embedding.2".into(), vec![dim, dim]);
        lin("time_embedding.0".into(), vec![dim, self.freq_dim]);
        lin("time_embedding.2".into(), vec![dim, dim]);
        lin("time_projection.1".into(), vec![6 * dim, dim]);
        lin("head.head".into(), vec![token * self.out_dim, dim]);
        for i in 0..self.layers {
            for part in ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"] {
                lin(format!("blocks.{i}.{part}"), vec![dim, dim]);
            }
            lin(format!("blocks.{i}.ffn.0"), vec![self.ffn, dim]);
            lin(format!("blocks.{i}.ffn.2"), vec![dim, self.ffn]);
        }
        if self.img_tokens > 0 {
            lin("img_emb.proj.1".into(), vec![CLIP_DIM, CLIP_DIM]);
            lin("img_emb.proj.3".into(), vec![dim, CLIP_DIM]);
            // the layer norms: a weight and a bias of one width
            lin("img_emb.proj.0".into(), vec![CLIP_DIM]);
            lin("img_emb.proj.4".into(), vec![dim]);
            for i in 0..self.layers {
                lin(format!("blocks.{i}.cross_attn.k_img"), vec![dim, dim]);
                lin(format!("blocks.{i}.cross_attn.v_img"), vec![dim, dim]);
            }
        }
        let mut later = Vec::new();
        if self.ref_in > 0 {
            lin("ref_conv".into(), vec![dim, self.ref_in, PATCH, PATCH]);
        }
        if self.vace_layers > 0 {
            lin("vace_patch_embedding".into(), vec![dim, self.vace_in, 1, PATCH, PATCH]);
            for i in 0..self.vace_layers {
                for part in ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"] {
                    lin(format!("vace_blocks.{i}.{part}"), vec![dim, dim]);
                }
                lin(format!("vace_blocks.{i}.ffn.0"), vec![self.ffn, dim]);
                lin(format!("vace_blocks.{i}.ffn.2"), vec![dim, self.ffn]);
                lin(format!("vace_blocks.{i}.after_proj"), vec![dim, dim]);
                if i == 0 {
                    lin("vace_blocks.0.before_proj".into(), vec![dim, dim]);
                }
                for norm in ["self_attn.norm_q", "self_attn.norm_k", "cross_attn.norm_q", "cross_attn.norm_k", "norm3"] {
                    later.push((format!("vace_blocks.{i}.{norm}.weight"), vec![dim]));
                }
                later.push((format!("vace_blocks.{i}.norm3.bias"), vec![dim]));
                later.push((format!("vace_blocks.{i}.modulation"), vec![1, 6, dim]));
            }
        }
        if self.camera_in > 0 {
            lin("control_adapter.conv".into(), vec![dim, self.camera_in * 64, PATCH, PATCH]);
            for conv in ["conv1", "conv2"] {
                lin(format!("control_adapter.residual_blocks.0.{conv}"), vec![dim, dim, 3, 3]);
            }
        }
        out.extend(later);
        let norms: &[&str] = if self.img_tokens > 0 { &["cross_attn.norm_k_img"] } else { &[] };
        for i in 0..self.layers {
            for norm in ["self_attn.norm_q", "self_attn.norm_k", "cross_attn.norm_q", "cross_attn.norm_k"].iter().chain(norms) {
                out.insert(format!("blocks.{i}.{norm}.weight"), vec![dim]);
            }
            out.insert(format!("blocks.{i}.norm3.weight"), vec![dim]);
            out.insert(format!("blocks.{i}.norm3.bias"), vec![dim]);
            out.insert(format!("blocks.{i}.modulation"), vec![1, 6, dim]);
        }
        out.insert("head.modulation".into(), vec![1, 2, dim]);
        out
    }

    /// That the file holds every tensor of the model in its shape: before minutes of reading.
    pub fn require(&self, ix: &SafeIndex) -> Result<()> {
        for (name, shape) in self.tensors() {
            ensure!(ix.shape(&name)? == shape, "{name} is {:?}, not {shape:?}", ix.shape(&name)?);
        }
        Ok(())
    }

    /// The shape of the model in a file. A file with a tensor that has no place in the model
    /// is another model, and is refused.
    pub fn read(ix: &SafeIndex) -> Result<Self> {
        let dims = |name: &str, n: usize| -> Result<Vec<usize>> {
            let s = ix.shape(name)?.to_vec();
            ensure!(s.len() == n, "{name} is {s:?}");
            Ok(s)
        };
        let patch = dims("patch_embedding.weight", 5)?;
        ensure!(patch[2..] == [1, PATCH, PATCH], "patches of {:?}", &patch[2..]);
        let dim = patch[0];
        ensure!(dim % HEAD == 0, "a width of {dim} is not heads of {HEAD}");
        let layers = (0..).take_while(|i| ix.contains(&format!("blocks.{i}.modulation"))).count();
        ensure!(layers > 0, "no blocks: not a Wan transformer");
        // a picture encoder; a file that adds a position table to its tokens (first and last frame) says how many there are
        let img_tokens = if ix.contains("img_emb.proj.0.bias") {
            if ix.contains("img_emb.emb_pos") { dims("img_emb.emb_pos", 3)?[1] } else { CLIP_TOKENS }
        } else {
            0
        };
        let config = WanConfig {
            dim,
            heads: dim / HEAD,
            layers,
            ffn: dims("blocks.0.ffn.0.weight", 2)?[0],
            in_dim: patch[1],
            out_dim: dims("head.head.weight", 2)?[0] / (PATCH * PATCH),
            text_dim: dims("text_embedding.0.weight", 2)?[1],
            freq_dim: dims("time_embedding.0.weight", 2)?[1],
            img_tokens,
            ref_in: if ix.contains("ref_conv.weight") { dims("ref_conv.weight", 4)?[1] } else { 0 },
            vace_layers: (0..).take_while(|i| ix.contains(&format!("vace_blocks.{i}.modulation"))).count(),
            vace_in: if ix.contains("vace_patch_embedding.weight") { dims("vace_patch_embedding.weight", 5)?[1] } else { 0 },
            camera_in: if ix.contains("control_adapter.conv.weight") { dims("control_adapter.conv.weight", 4)?[1] / 64 } else { 0 },
        };
        let known = config.tensors();
        let has_place = |name: &str| {
            let beside = || BESIDE.iter().any(|b| name.strip_suffix(b).is_some_and(|stem| known.get(&format!("{stem}weight")).is_some_and(|s| s.len() > 1)));
            name == "scaled_fp8" || known.contains_key(name) || (config.img_tokens > 0 && name == "img_emb.emb_pos") || beside()
        };
        if let Some(name) = ix.names().filter(|n| !has_place(n)).min() {
            match variant_of(name) {
                Some(kind) => anyhow::bail!("{name}: this is {kind}, which has parts beyond a Wan transformer's (see docs/COMFYUI_STATUS.md, \"Wan family\"); only text-to-video, image-to-video (a picture or a control video as channels, or CLIP vision features) and first-last-frame files are supported"),
                None => anyhow::bail!("{name} has no place in a Wan transformer of {layers} blocks: this is another kind of Wan model"),
            }
        }
        Ok(config)
    }
}

/// A Wan transformer's file: the names as the reference pipeline's network has them, whether the file's carry `model.diffusion_model.` (the
/// repackaged Wan 2.1 files do) or `diffusion_model.` or not.
pub fn open(path: &str) -> Result<SafeIndex> {
    let ix = SafeIndex::open_file(path)?;
    let prefix = ["model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.names().any(|n| n.starts_with(p)));
    Ok(match prefix {
        Some(prefix) => ix.without_prefix(prefix),
        None => ix,
    })
}

/// The kind of Wan model a tensor that has no place in a plain one belongs to, by the reference pipeline's own way of telling them apart.
pub fn variant_of(name: &str) -> Option<&'static str> {
    const KINDS: [(&str, &str); 11] = [
        ("vace_", "Wan VACE (extra blocks on a second video input)"),
        ("control_adapter.", "Wan Fun camera (a camera-pose adapter convolution added to the tokens)"),
        ("casual_audio_encoder.", "Wan 2.2 speech-to-video (audio encoder, injector blocks, motion frames)"),
        ("audio_proj.", "Wan HuMo (audio projection and audio attention in the blocks)"),
        ("face_adapter.", "Wan 2.2 Animate (face encoder and face adapter blocks)"),
        ("pose_patch_embedding.", "Wan 2.2 Animate (a pose video embedding)"),
        ("patch_embedding_pose.", "Wan SCAIL (a pose video embedding)"),
        ("patch_embedding_mask.", "Wan SCAIL 2 (a mask embedding)"),
        ("patch_embedding_global.", "Wan Dancer (a second patch embedding)"),
        ("lq_proj_in.", "Wan Relay video super-resolution (low-quality frame projection)"),
        ("ref_conv.", "Wan with a reference-image convolution (MagRef, Fun reference): reference tokens in front of the clip"),
    ];
    KINDS.iter().find(|(prefix, _)| name.starts_with(prefix)).map(|(_, kind)| *kind)
}

/// An `F8_E4M3` byte: a sign, 4 exponent bits biased by 7, 3 of mantissa; only `S.1111.111`
/// is not a number, and there is no infinity.
pub fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from(b >> 3 & 15), f32::from(b & 7));
    sign * match e {
        0 => m / 512.0,
        15 if m == 7.0 => f32::NAN,
        _ => (1.0 + m / 8.0) * 2.0f32.powi(e - 7),
    }
}

/// The `F8_E4M3` byte nearest `x` (ties to even), as the reference framework's `float8_e4m3fn` converts it:
/// past 464 (the midpoint above 448) the result is NaN, there is no infinity.
pub fn to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a.is_nan() || a > 464.0 {
        return 0x7f | sign;
    }
    // Subnormals and normals alike are multiples of 2^(e-10) with e the larger of the
    // exponent and 1; round the multiple to even.
    let e = if a == 0.0 { 1 } else { (a.log2().floor() as i32).clamp(-6, 8) };
    let unit = 2.0f32.powi(e - 3);
    let q = a / unit; // exact: a power of two scales
    let mut n = q.floor();
    let r = q - n;
    if r > 0.5 || (r == 0.5 && n % 2.0 == 1.0) {
        n += 1.0;
    }
    let v = n * unit;
    if v == 0.0 {
        return sign;
    }
    // Re-split v, which may have carried into the next binade.
    let e2 = (v.log2().floor() as i32).clamp(-6, 8);
    let m = (v / 2.0f32.powi(e2 - 3)) as i32; // 8..=15 for a normal, 0..=7 for a subnormal
    let byte = if v < 2.0f32.powi(-6) { m as u8 } else { (((e2 + 7) as u8) << 3) | (m as u8 - 8) };
    byte | sign
}

/// The scale of an fp8 weight `<prefix>.weight`; 1 for a file that has none.
pub fn weight_scale(ix: &SafeIndex, prefix: &str) -> Result<f32> {
    for name in [format!("{prefix}.scale_weight"), format!("{prefix}.weight_scale")] {
        if ix.contains(&name) {
            let s = ix.read_f32(&name)?;
            ensure!(s.len() == 1, "{name} holds {} values: one scale a tensor is supported", s.len());
            return Ok(s[0]);
        }
    }
    Ok(1.0)
}

/// A tensor as f32, an fp8 weight times its scale.
pub fn read(ix: &SafeIndex, name: &str) -> Result<Vec<f32>> {
    if ix.dtype(name)? != "F8_E4M3" {
        return ix.read_f32(name);
    }
    let prefix = name.strip_suffix(".weight").with_context(|| format!("{name}: an fp8 tensor that is not a weight"))?;
    let scale = weight_scale(ix, prefix)?;
    Ok(ix.read_raw(name)?.into_iter().map(|b| e4m3(b) * scale).collect())
}

/// A latent `[channels][frames][height][width]` as `[tokens][row]`, a token's numbers ordered
/// channel, patch row, patch column, each token's row padded with zeros to `row`.
pub fn patchify(x: &[f32], channels: usize, frames: usize, height: usize, width: usize, row: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = vec![0.0; frames * gh * gw * row];
    for c in 0..channels {
        for f in 0..frames {
            for y in 0..height {
                for i in 0..width {
                    let token = (f * gh + y / PATCH) * gw + i / PATCH;
                    out[token * row + (c * PATCH + y % PATCH) * PATCH + i % PATCH] = x[((c * frames + f) * height + y) * width + i];
                }
            }
        }
    }
    out
}

/// The model's output `[tokens][4 * channels]` as a latent. Unlike its input, a token is
/// ordered patch row, patch column, channel.
pub fn unpatchify(tokens: &[f32], channels: usize, frames: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let row = PATCH * PATCH * channels;
    let mut out = vec![0.0; channels * frames * height * width];
    for c in 0..channels {
        for f in 0..frames {
            for y in 0..height {
                for i in 0..width {
                    let token = (f * gh + y / PATCH) * gw + i / PATCH;
                    out[((c * frames + f) * height + y) * width + i] = tokens[token * row + ((y % PATCH) * PATCH + i % PATCH) * channels + c];
                }
            }
        }
    }
    out
}

/// Per-token `(cos, sin)`, each `[tokens][64]`, over a grid of tokens in frame, row, column
/// order. A head's values turn in adjacent pairs, the three axes taking consecutive runs.
pub fn rope(frames: usize, rows: usize, columns: usize) -> (Vec<f32>, Vec<f32>) {
    let side = 2 * (HEAD / 6);
    let axes = [HEAD - 2 * side, side, side];
    let tokens = frames * rows * columns;
    let (mut cos, mut sin) = (Vec::with_capacity(tokens * HEAD / 2), Vec::with_capacity(tokens * HEAD / 2));
    for t in 0..tokens {
        let position = [t / (rows * columns), t / columns % rows, t % columns];
        for (&dim, &p) in axes.iter().zip(&position) {
            for i in 0..dim / 2 {
                let angle = p as f64 / THETA.powf((2 * i) as f64 / dim as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    (cos, sin)
}

/// What the time embedding is given for noise levels in `[0, 1]`, one row each.
pub fn time_inputs(sigmas: &[f32], freq_dim: usize) -> Vec<f32> {
    sigmas.iter().flat_map(|&s| timestep_embedding(s * 1000.0, freq_dim)).collect()
}

/// `N` modulation tables, each `[levels][dim]`: the block's own `[N][dim]` table added to what
/// each noise level gives, `[levels][N][dim]` or, for the head, one `[levels][dim]` for both.
pub fn tables<const N: usize>(own: &[f32], given: &[f32], dim: usize, shared: bool) -> [Vec<f32>; N] {
    let stride = if shared { dim } else { N * dim };
    std::array::from_fn(|n| {
        let at = if shared { 0 } else { n * dim };
        given.chunks_exact(stride).flat_map(|level| own[n * dim..(n + 1) * dim].iter().zip(&level[at..at + dim]).map(|(a, b)| a + b)).collect()
    })
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

/// Layer norm over rows of `dim`, then `* scale + shift` of the row's level.
fn norm_modulate(x: &[f32], scale: impl Fn(usize, usize) -> f32, shift: impl Fn(usize, usize) -> f32, dim: usize) -> Vec<f32> {
    norm_modulate_eps(x, scale, shift, dim, EPS)
}

fn norm_modulate_eps(x: &[f32], scale: impl Fn(usize, usize) -> f32, shift: impl Fn(usize, usize) -> f32, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (r, row) in x.chunks_exact(dim).enumerate() {
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        out.extend(row.iter().enumerate().map(|(i, v)| (v - mean) * inv * scale(r, i) + shift(r, i)));
    }
    out
}

fn rotate(x: &mut [f32], (cos, sin): &(Vec<f32>, Vec<f32>), heads: usize) {
    let half = HEAD / 2;
    for (row, (c, s)) in x.chunks_exact_mut(heads * HEAD).zip(cos.chunks_exact(half).zip(sin.chunks_exact(half))) {
        for head in row.chunks_exact_mut(HEAD) {
            for (i, pair) in head.chunks_exact_mut(2).enumerate() {
                let (a, b) = (pair[0], pair[1]);
                (pair[0], pair[1]) = (c[i] * a - s[i] * b, s[i] * a + c[i] * b);
            }
        }
    }
}

fn attention(q: &[f32], k: &[f32], v: &[f32], heads: usize) -> Vec<f32> {
    let width = heads * HEAD;
    let (rows, keys) = (q.len() / width, k.len() / width);
    let mut out = vec![0.0; rows * width];
    let mut score = vec![0.0f32; keys];
    for r in 0..rows {
        for h in 0..heads {
            let query = &q[r * width + h * HEAD..][..HEAD];
            for (t, s) in score.iter_mut().enumerate() {
                *s = query.iter().zip(&k[t * width + h * HEAD..][..HEAD]).map(|(a, b)| a * b).sum::<f32>() / (HEAD as f32).sqrt();
            }
            let most = score.iter().fold(f32::MIN, |a, &b| a.max(b));
            let sum: f32 = score.iter().map(|s| (s - most).exp()).sum();
            for (t, s) in score.iter().enumerate() {
                let p = (s - most).exp() / sum;
                for (o, x) in out[r * width + h * HEAD..][..HEAD].iter_mut().zip(&v[t * width + h * HEAD..][..HEAD]) {
                    *o += p * x;
                }
            }
        }
    }
    out
}

/// The CPU reference: the whole model in f32, its weights read as they are needed. For small
/// configurations; it is what the device's forward pass is checked against.
pub struct Reference {
    pub config: WanConfig,
    ix: SafeIndex,
}

impl Reference {
    pub fn open(path: &str) -> Result<Self> {
        let ix = open(path)?;
        Ok(Reference { config: WanConfig::read(&ix)?, ix })
    }

    fn lin(&self, prefix: &str) -> Result<Lin> {
        let name = format!("{prefix}.weight");
        let s = self.ix.shape(&name)?.to_vec();
        ensure!(s.len() >= 2, "{name} is {s:?}");
        let (n, k) = (s[0], s[1..].iter().product());
        Ok(Lin { w: read(&self.ix, &name)?, bias: Some(read(&self.ix, &format!("{prefix}.bias"))?), n, k })
    }

    fn apply(&self, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self.lin(prefix)?.apply(x))
    }

    fn attend(&self, p: &str, x: &[f32], context: Option<&[f32]>, pe: Option<&(Vec<f32>, Vec<f32>)>, picture: Option<&[f32]>) -> Result<Vec<f32>> {
        let heads = self.config.heads;
        let mut q = self.apply(&format!("{p}.q"), x)?;
        let mut k = self.apply(&format!("{p}.k"), context.unwrap_or(x))?;
        let v = self.apply(&format!("{p}.v"), context.unwrap_or(x))?;
        rms_norm(&mut q, &read(&self.ix, &format!("{p}.norm_q.weight"))?, EPS);
        rms_norm(&mut k, &read(&self.ix, &format!("{p}.norm_k.weight"))?, EPS);
        if let Some(pe) = pe {
            rotate(&mut q, pe, heads);
            rotate(&mut k, pe, heads);
        }
        let mut attended = attention(&q, &k, &v, heads);
        if let Some(tokens) = picture {
            let mut k = self.apply(&format!("{p}.k_img"), tokens)?;
            rms_norm(&mut k, &read(&self.ix, &format!("{p}.norm_k_img.weight"))?, EPS);
            let v = self.apply(&format!("{p}.v_img"), tokens)?;
            attended.iter_mut().zip(attention(&q, &k, &v, heads)).for_each(|(a, b)| *a += b);
        }
        self.apply(&format!("{p}.o"), &attended)
    }

    /// The picture encoder's tokens for CLIP vision features `[tokens][1280]`, `[tokens][dim]`.
    pub fn picture(&self, clip: &[f32]) -> Result<Vec<f32>> {
        picture_tokens(&self.ix, &self.config, clip)
    }

    /// The velocity of `latent` (`[in_dim][frames][height][width]`) at noise level `sigmas`
    /// (one for all, or one a latent frame), for a caption's hidden states `[tokens][text_dim]`.
    pub fn forward(&self, latent: &[f32], frames: usize, height: usize, width: usize, sigmas: &[f32], caption: &[f32]) -> Result<Vec<f32>> {
        self.forward_with(latent, frames, height, width, sigmas, caption, &[])
    }

    /// [`Self::forward`] of a model with a picture encoder, given the CLIP vision features of the picture(s), `[tokens][1280]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with(&self, latent: &[f32], frames: usize, height: usize, width: usize, sigmas: &[f32], caption: &[f32], clip: &[f32]) -> Result<Vec<f32>> {
        self.forward_extras(latent, frames, height, width, sigmas, caption, clip, &Extras::default())
    }

    /// One block's work on `x` (`[tokens][dim]`) from the file's tensors named `p.*`.
    #[allow(clippy::too_many_arguments)]
    fn block(&self, p: &str, x: &mut [f32], e0: &[f32], context: &[f32], pe: &(Vec<f32>, Vec<f32>), picture: Option<&[f32]>, per_level: usize) -> Result<()> {
        let dim = self.config.dim;
        let own = read(&self.ix, &format!("{p}.modulation"))?;
        let [shift, scale, gate, ff_shift, ff_scale, ff_gate] = tables::<6>(&own, e0, dim, false);
        let at = |t: &[f32], r: usize, i: usize| t[r / per_level * dim + i];
        let add = |x: &mut [f32], y: &[f32], gate: &[f32]| {
            for (g, (a, b)) in x.iter_mut().zip(y).enumerate() {
                *a += b * at(gate, g / dim, g % dim);
            }
        };

        let h = norm_modulate(x, |r, i| 1.0 + at(&scale, r, i), |r, i| at(&shift, r, i), dim);
        add(x, &self.attend(&format!("{p}.self_attn"), &h, None, Some(pe), None)?, &gate);

        let (w, b) = (read(&self.ix, &format!("{p}.norm3.weight"))?, read(&self.ix, &format!("{p}.norm3.bias"))?);
        let h = norm_modulate(x, |_, i| w[i], |_, i| b[i], dim);
        let y = self.attend(&format!("{p}.cross_attn"), &h, Some(context), None, picture)?;
        x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);

        let h = norm_modulate(x, |r, i| 1.0 + at(&ff_scale, r, i), |r, i| at(&ff_shift, r, i), dim);
        let mut up = self.apply(&format!("{p}.ffn.0"), &h)?;
        up.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        add(x, &self.apply(&format!("{p}.ffn.2"), &up)?, &ff_gate);
        Ok(())
    }

    /// The camera adapter's tokens `[tokens][dim]` for a camera-pose video `[camera_in][frames][8 * height][8 * width]`: what the reference pipeline's
    /// `WanCamAdapter` adds to the tokens after the patch embedding. It depends on the camera only, so it is made once for a clip.
    pub fn camera_addend(&self, camera: &[f32], frames: usize, height: usize, width: usize) -> Result<Vec<f32>> {
        let c = &self.config;
        ensure!(c.camera_in > 0, "this file has no camera adapter");
        let (ph, pw) = (height * 8, width * 8);
        ensure!(camera.len() == c.camera_in * frames * ph * pw, "a camera video of {} values is not {}x{frames}x{ph}x{pw}", camera.len(), c.camera_in);
        let (gh, gw, dim) = (height / PATCH, width / PATCH, c.dim);
        let conv = self.lin("control_adapter.conv")?;
        let (c1, c2) = (self.lin("control_adapter.residual_blocks.0.conv1")?, self.lin("control_adapter.residual_blocks.0.conv2")?);
        let mut out = Vec::with_capacity(frames * gh * gw * dim);
        for f in 0..frames {
            // pixel unshuffle by 8 (channel c * 64 + row * 8 + column), then the 2x2 convolution as a product over patches
            let mut row = vec![0.0; gh * gw * c.camera_in * 64 * PATCH * PATCH];
            for ch in 0..c.camera_in {
                for y in 0..ph {
                    for x in 0..pw {
                        let (uc, uy, ux) = (ch * 64 + (y % 8) * 8 + x % 8, y / 8, x / 8);
                        let (token, inside) = ((uy / PATCH) * gw + ux / PATCH, (uy % PATCH) * PATCH + ux % PATCH);
                        row[token * (c.camera_in * 64 * 4) + uc * 4 + inside] = camera[((ch * frames + f) * ph + y) * pw + x];
                    }
                }
            }
            let x = conv.apply(&row);
            let h: Vec<f32> = threeby3(&c1, &x, gh, gw, dim)?.into_iter().map(|v| v.max(0.0)).collect();
            let y = threeby3(&c2, &h, gh, gw, dim)?;
            out.extend(x.iter().zip(&y).map(|(a, b)| a + b));
        }
        Ok(out)
    }

    /// The step of a model with more than a plain Wan model has: a reference picture's tokens in front of the clip, a camera adapter's
    /// tokens added, VACE's blocks on a second video.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_extras(&self, latent: &[f32], frames: usize, height: usize, width: usize, sigmas: &[f32], caption: &[f32], clip: &[f32], extras: &Extras) -> Result<Vec<f32>> {
        let c = &self.config;
        check(c, latent, frames, height, width, sigmas, caption)?;
        ensure!(clip.len() == c.img_tokens * CLIP_DIM, "{} CLIP vision values; this model takes {} tokens of {CLIP_DIM}", clip.len(), c.img_tokens);
        check_extras(c, extras, frames, height, width, sigmas.len())?;
        let picture = if clip.is_empty() { None } else { Some(self.picture(clip)?) };
        let dim = c.dim;
        let (gh, gw) = (height / PATCH, width / PATCH);

        let mut x = self.apply("patch_embedding", &patchify(latent, c.in_dim, frames, height, width, c.in_dim * PATCH * PATCH))?;
        if let Some(addend) = extras.addend {
            x.iter_mut().zip(addend).for_each(|(a, b)| *a += b);
        }
        let mut hidden = self.apply("text_embedding.0", caption)?;
        hidden.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let context = self.apply("text_embedding.2", &hidden)?;

        let mut h = self.apply("time_embedding.0", &time_inputs(sigmas, c.freq_dim))?;
        silu(&mut h);
        let e = self.apply("time_embedding.2", &h)?;
        let mut h = e.clone();
        silu(&mut h);
        let e0 = self.apply("time_projection.1", &h)?;

        // the reference picture's tokens go in front, as one more frame of the grid
        let ahead = if extras.reference.is_some() { gh * gw } else { 0 };
        if let Some(r) = extras.reference {
            let mut tokens = self.apply("ref_conv", &patchify(r, c.ref_in, 1, height, width, c.ref_in * PATCH * PATCH))?;
            tokens.extend(x);
            x = tokens;
        }
        let tokens = x.len() / dim;
        let per_level = tokens / sigmas.len();
        let pe = rope(frames + usize::from(ahead > 0), gh, gw);

        // VACE: one stream of tokens a second video, through its own blocks that feed the main ones
        let x_orig = x.clone();
        let mut streams: Vec<Vec<f32>> = extras
            .vace
            .iter()
            .map(|v| self.apply("vace_patch_embedding", &patchify(v.context, c.vace_in, frames, height, width, c.vace_in * PATCH * PATCH)))
            .collect::<Result<_>>()?;
        let every = if c.vace_layers > 0 { c.layers / c.vace_layers } else { 0 };

        for i in 0..c.layers {
            self.block(&format!("blocks.{i}"), &mut x, &e0, &context, &pe, picture.as_deref(), per_level)?;
            if every > 0 && i % every == 0 && i / every < c.vace_layers {
                let ii = i / every;
                for (stream, v) in streams.iter_mut().zip(extras.vace) {
                    if ii == 0 {
                        let before = self.apply("vace_blocks.0.before_proj", stream)?;
                        *stream = before.iter().zip(&x_orig).map(|(a, b)| a + b).collect();
                    }
                    self.block(&format!("vace_blocks.{ii}"), stream, &e0, &context, &pe, None, per_level)?;
                    let skip = self.apply(&format!("vace_blocks.{ii}.after_proj"), stream)?;
                    x.iter_mut().zip(&skip).for_each(|(a, b)| *a += b * v.strength);
                }
            }
        }

        let [shift, scale] = tables::<2>(&read(&self.ix, "head.modulation")?, &e, dim, true);
        let h = norm_modulate(&x[ahead * dim..], |r, i| 1.0 + scale[r / per_level * dim + i], |r, i| shift[r / per_level * dim + i], dim);
        let out = self.apply("head.head", &h)?;
        Ok(unpatchify(&out, c.out_dim, frames, height, width))
    }
}

/// What a step of the models beyond plain Wan is given besides the latent and the caption.
#[derive(Default, Clone, Copy)]
pub struct Extras<'a> {
    /// The reference picture's latent `[ref_in][height][width]` (one frame, the clip's size): its tokens go in front of the clip's, in the
    /// place of one more frame, and give nothing back.
    pub reference: Option<&'a [f32]>,
    /// Tokens `[frames * grid][dim]` added to the clip's after the patch embedding: the camera adapter's, from `camera_addend`.
    pub addend: Option<&'a [f32]>,
    /// VACE: the second videos, each with its strength.
    pub vace: &'a [Vace<'a>],
}

/// A VACE input: the control video, its mask and the reference pictures, `[vace_in][frames][height][width]`, and how much of what the
/// extra blocks make goes into the main ones.
#[derive(Clone, Copy)]
pub struct Vace<'a> {
    pub context: &'a [f32],
    pub strength: f32,
}

/// That the extras are what the model takes.
pub fn check_extras(c: &WanConfig, e: &Extras, frames: usize, height: usize, width: usize, levels: usize) -> Result<()> {
    if let Some(r) = e.reference {
        ensure!(c.ref_in > 0, "this model has no reference convolution");
        ensure!(r.len() == c.ref_in * height * width, "a reference of {} values is not {}x{height}x{width}", r.len(), c.ref_in);
        ensure!(levels == 1, "a reference picture with {levels} noise levels");
    }
    if let Some(a) = e.addend {
        ensure!(c.camera_in > 0, "this model has no camera adapter");
        ensure!(a.len() == frames * (height / PATCH) * (width / PATCH) * c.dim, "{} camera values are not {frames} frames of tokens", a.len());
        ensure!(e.reference.is_none(), "a reference picture with a camera adapter");
    }
    ensure!(c.vace_layers == 0 || !e.vace.is_empty(), "a VACE model needs a second video (zeros for none)");
    ensure!(e.vace.is_empty() || c.vace_layers > 0, "this model has no VACE blocks");
    ensure!(c.vace_layers == 0 || c.img_tokens == 0, "VACE with a picture encoder is not supported");
    for v in e.vace {
        ensure!(v.context.len() == c.vace_in * frames * height * width && v.strength.is_finite(), "a VACE video of {} values is not {}x{frames}x{height}x{width}", v.context.len(), c.vace_in);
    }
    Ok(())
}

/// A 3x3 convolution of padding 1 over a grid of tokens `[gh * gw][dim]` as a product over their neighbourhoods
/// (the weight `[dim][dim][3][3]`, flattened `[dim][dim * 9]`, channel then row then column).
fn threeby3(l: &Lin, x: &[f32], gh: usize, gw: usize, dim: usize) -> Result<Vec<f32>> {
    ensure!(l.k == dim * 9 && l.n == dim, "a 3x3 convolution of {}x{}", l.n, l.k);
    let mut rows = vec![0.0; gh * gw * dim * 9];
    for y in 0..gh {
        for xx in 0..gw {
            let out = &mut rows[(y * gw + xx) * dim * 9..(y * gw + xx + 1) * dim * 9];
            for dy in 0..3 {
                for dx in 0..3 {
                    let (sy, sx) = (y as isize + dy as isize - 1, xx as isize + dx as isize - 1);
                    if sy < 0 || sx < 0 || sy >= gh as isize || sx >= gw as isize {
                        continue;
                    }
                    let src = &x[(sy as usize * gw + sx as usize) * dim..][..dim];
                    for (ch, v) in src.iter().enumerate() {
                        out[ch * 9 + dy * 3 + dx] = *v;
                    }
                }
            }
        }
    }
    Ok(l.apply(&rows))
}

/// What the picture encoder (`img_emb`) makes of CLIP vision features `[tokens][1280]`: layer norm, a linear layer, GELU, a linear layer to
/// the model's width, layer norm; after the position table's rows are added where the file has one. `[tokens][dim]`, f32.
pub fn picture_tokens(ix: &SafeIndex, c: &WanConfig, clip: &[f32]) -> Result<Vec<f32>> {
    ensure!(c.img_tokens > 0, "this model has no picture encoder");
    ensure!(clip.len() == c.img_tokens * CLIP_DIM, "{} CLIP vision values; this model takes {} tokens of {CLIP_DIM}", clip.len(), c.img_tokens);
    let lin = |prefix: &str| -> Result<Lin> {
        let name = format!("{prefix}.weight");
        let s = ix.shape(&name)?.to_vec();
        Ok(Lin { w: read(ix, &name)?, bias: Some(read(ix, &format!("{prefix}.bias"))?), n: s[0], k: s[1] })
    };
    let norm = |x: &[f32], prefix: &str, width: usize| -> Result<Vec<f32>> {
        let (w, b) = (read(ix, &format!("{prefix}.weight"))?, read(ix, &format!("{prefix}.bias"))?);
        Ok(norm_modulate_eps(x, |_, i| w[i], |_, i| b[i], width, LAYER_NORM_EPS))
    };
    let mut x = clip.to_vec();
    if ix.contains("img_emb.emb_pos") {
        x.iter_mut().zip(read(ix, "img_emb.emb_pos")?).for_each(|(a, b)| *a += b);
    }
    let mut h = lin("img_emb.proj.1")?.apply(&norm(&x, "img_emb.proj.0", CLIP_DIM)?);
    h.iter_mut().for_each(|v| *v = crate::textenc::clip::gelu(*v));
    norm(&lin("img_emb.proj.3")?.apply(&h), "img_emb.proj.4", c.dim)
}

/// That a step's inputs have the sizes the model takes.
pub fn check(c: &WanConfig, latent: &[f32], frames: usize, height: usize, width: usize, sigmas: &[f32], caption: &[f32]) -> Result<()> {
    ensure!(
        frames > 0 && height > 0 && width > 0 && height % PATCH == 0 && width % PATCH == 0 && latent.len() == c.in_dim * frames * height * width,
        "a latent of {} values is not {}x{frames}x{height}x{width} with even sides",
        latent.len(),
        c.in_dim
    );
    ensure!(sigmas.len() == 1 || sigmas.len() == frames, "{} noise levels for {frames} latent frames", sigmas.len());
    ensure!(!caption.is_empty() && caption.len() % c.text_dim == 0, "the caption is not {} wide", c.text_dim);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_kinds_of_wan_model_are_named() {
        assert_eq!(variant_of("vace_blocks.0.before_proj.weight").unwrap().split(' ').nth(1), Some("VACE"));
        assert!(variant_of("control_adapter.conv.weight").unwrap().contains("camera"));
        assert!(variant_of("casual_audio_encoder.encoder.final_linear.weight").unwrap().contains("speech"));
        assert!(variant_of("face_adapter.fuser_blocks.0.k_norm.weight").unwrap().contains("Animate"));
        assert_eq!(variant_of("blocks.0.self_attn.q.weight"), None);
    }

    #[test]
    fn flow_steps_run_from_noise_to_none_and_linger_at_noise() {
        assert_eq!(flow_sigmas(4, 1.0), [1.0, 0.75, 0.5, 0.25, 0.0]);
        let s = flow_sigmas(4, 5.0);
        assert_eq!((s[0], s[4]), (1.0, 0.0));
        assert!((s[2] - 2.5 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn the_experts_take_turns_at_the_boundary() {
        // the 4-step schedule: two steps each
        let s = flow_sigmas(4, 5.0);
        assert_eq!(switch_step(&s, T2V_BOUNDARY), 2, "{s:?}");
        // the level at the boundary is still the high-noise expert's
        assert_eq!(switch_step(&[1.0, 0.875, 0.5, 0.0], 0.875), 2);
        assert_eq!((switch_step(&s, 0.0), switch_step(&s, 2.0), switch_step(&[], 0.5)), (4, 0, 0));
    }

    fn file(name: &str, more: &[(&str, &str, usize)]) -> std::path::PathBuf {
        let c = WanConfig { dim: 128, heads: 1, layers: 1, ffn: 256, in_dim: 16, out_dim: 16, text_dim: 64, freq_dim: 32, img_tokens: 0, ref_in: 0, vace_layers: 0, vace_in: 0, camera_in: 0 };
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = c.tensors().into_iter().map(|(n, s)| (n, "F16", s.clone(), vec![0; 2 * s.iter().product::<usize>()])).collect();
        tensors.extend(more.iter().map(|&(n, t, len)| (n.to_string(), t, vec![len], vec![0; len * ojas_formats::safetensors::dtype_size(t).unwrap()])));
        let borrowed: Vec<_> = tensors.iter().map(|(n, t, s, d)| (n.as_str(), *t, s.clone(), d.clone())).collect();
        let path = std::env::temp_dir().join(format!("ojas-wan-{name}-{}.safetensors", std::process::id()));
        std::fs::write(&path, ojas_formats::safetensors::serialize(&borrowed)).unwrap();
        path
    }

    #[test]
    fn a_tensor_without_a_place_is_refused_by_name() {
        let good = file("good", &[("scaled_fp8", "F8_E4M3", 0), ("blocks.0.ffn.2.scale_weight", "F32", 1), ("head.head.scale_input", "F32", 1)]);
        let ix = SafeIndex::open_file(&good).unwrap();
        let c = WanConfig::read(&ix).unwrap();
        assert_eq!((c.in_dim, c.out_dim, c.layers), (16, 16, 1));
        c.require(&ix).unwrap();
        assert!(WanConfig { layers: 2, ..c }.require(&ix).is_err());
        for name in ["blocks.0.cross_attn.k_img.weight", "vace_patch_embedding.weight", "blocks.0.norm3.scale_weight", "blocks.7.modulation"] {
            let bad = file("bad", &[(name, "F16", 4)]);
            let e = WanConfig::read(&SafeIndex::open_file(&bad).unwrap()).unwrap_err().to_string();
            assert!(e.contains(name), "{e}");
            std::fs::remove_file(bad).unwrap();
        }
        std::fs::remove_file(good).unwrap();
    }

    #[test]
    fn a_whole_checkpoints_prefix_is_taken_off() {
        // the repackaged Wan 2.1 files carry `model.diffusion_model.` before every name
        let plain = file("plain", &[]);
        let names: Vec<(String, String, Vec<usize>, Vec<u8>)> = ojas_formats::safetensors::SafeTensors::open(plain.to_str().unwrap())
            .unwrap()
            .names()
            .map(|n| (format!("model.diffusion_model.{n}"), "F16".to_string(), vec![1usize], vec![0u8; 2]))
            .collect();
        let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = names.iter().map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.clone(), b.clone())).collect();
        let path = std::env::temp_dir().join(format!("ojas-wan-prefixed-{}.safetensors", std::process::id()));
        std::fs::write(&path, ojas_formats::safetensors::serialize(&borrowed)).unwrap();
        let ix = open(path.to_str().unwrap()).unwrap();
        assert!(ix.contains("patch_embedding.weight") && !ix.contains("model.diffusion_model.patch_embedding.weight"));
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(plain).unwrap();
    }

    /// The headers of released transformers, their weights not read:
    /// `OJAS_WAN_HEADERS=<file>:<file> cargo test -p ojas-diffusion --release -- --ignored wan_headers`
    #[test]
    #[ignore = "needs released files (OJAS_WAN_HEADERS)"]
    fn released_wan_headers_fit() {
        for path in std::env::var("OJAS_WAN_HEADERS").expect("OJAS_WAN_HEADERS").split(':') {
            let ix = open(path).unwrap();
            let c = WanConfig::read(&ix).unwrap();
            c.require(&ix).unwrap();
            let scaled = ix.names().filter(|n| ix.dtype(n).unwrap() == "F8_E4M3" && *n != "scaled_fp8").inspect(|n| {
                let scale = format!("{}.scale_weight", n.strip_suffix(".weight").unwrap());
                assert!(ix.get(&scale).is_some_and(|t| t.numel() == 1), "{scale}");
            });
            eprintln!("{path}: {} tensors, {} in fp8 with a scale each; {c:?}", ix.len(), scaled.count());
        }
    }

    #[test]
    fn fp8_matches_torch_bit_for_bit() {
        let g = include_bytes!("../tests/data/fp8_e4m3.bin");
        let word = |i: usize| u32::from_le_bytes(g[i * 4..i * 4 + 4].try_into().unwrap());
        for b in 0..=255u8 {
            let (got, want) = (e4m3(b).to_bits(), word(b as usize));
            assert!(got == want || (e4m3(b).is_nan() && f32::from_bits(want).is_nan()), "byte {b:#04x}: {got:#x} vs {want:#x}");
        }
        let n = word(256) as usize;
        let xs = |i: usize| f32::from_bits(word(257 + i));
        let enc = &g[(257 + n) * 4..];
        assert_eq!(enc.len(), n);
        for i in 0..n {
            assert_eq!(to_e4m3(xs(i)), enc[i], "{} encodes to {:#04x}, reference {:#04x}", xs(i), to_e4m3(xs(i)), enc[i]);
        }
        // Every byte survives decode then encode.
        for b in 0..=255u8 {
            if !e4m3(b).is_nan() {
                let back = to_e4m3(e4m3(b));
                assert!(back == b || (b & 0x7f == 0 && back & 0x7f == 0), "byte {b:#04x} came back {back:#04x}");
            }
        }
    }

    #[test]
    fn fp8_values() {
        assert_eq!((e4m3(0), e4m3(0x38), e4m3(0xb8), e4m3(0x7e), e4m3(1)), (0.0, 1.0, -1.0, 448.0, 1.0 / 512.0));
        assert_eq!((e4m3(0x07), e4m3(0x08)), (7.0 / 512.0, 1.0 / 64.0));
        assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
    }

    #[test]
    fn tokens_and_positions() {
        let x: Vec<f32> = (0..2 * 2 * 4 * 2).map(|i| i as f32).collect();
        let t = patchify(&x, 2, 2, 4, 2, 10);
        // the first token: channel 0's four pixels, then channel 1's, then the padding
        assert_eq!(&t[..10], [0.0, 1.0, 2.0, 3.0, 16.0, 17.0, 18.0, 19.0, 0.0, 0.0]);
        // the output is ordered pixel first
        let out: Vec<f32> = (0..4).flat_map(|k| (0..8).map(move |i| (k * 8 + i) as f32)).collect();
        assert_eq!(unpatchify(&out, 2, 2, 4, 2)[..4], [0.0, 2.0, 4.0, 6.0]);
        let (cos, sin) = rope(2, 1, 1);
        assert_eq!(cos.len(), 2 * 64);
        assert!(cos[..64].iter().all(|&c| c == 1.0) && sin[..64].iter().all(|&s| s == 0.0));
        // the second frame turns the first 22 pairs only
        assert!((cos[64] - 1.0f32.cos()).abs() < 1e-7 && cos[64 + 22..].iter().all(|&c| c == 1.0));
    }

    /// The CPU reference against the reference pipeline's own outputs on tiny models: make them with
    /// `scripts/wan_reference.py <pipeline> <dir>`, then
    /// `OJAS_WAN_TINY=<dir> cargo test -p ojas-diffusion --release -- wan --nocapture`
    #[test]
    fn reference_matches_comfyui() {
        use ojas_formats::safetensors::SafeTensors;
        let Ok(dir) = std::env::var("OJAS_WAN_TINY") else { return };
        for tag in ["f16", "fp8"] {
            let model = Reference::open(&format!("{dir}/wan_{tag}.safetensors")).unwrap();
            let r = SafeTensors::open(&format!("{dir}/wan_{tag}.ref.safetensors")).unwrap();
            let f = |n: &str| r.f32(n).unwrap();
            let shape = r.shape("latent").unwrap().to_vec();
            let out = model.forward(&f("latent"), shape[1], shape[2], shape[3], &f("sigmas"), &f("caption")).unwrap();
            let want = f("out");
            assert_eq!(out.len(), want.len());
            let num: f32 = out.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum();
            let error = (num / want.iter().map(|v| v * v).sum::<f32>()).sqrt();
            eprintln!("{tag}: rel-L2 {error:.6} against the reference pipeline");
            assert!(error < 1e-3, "{tag}: {error}");
        }
    }

    /// The CPU reference on one file against the dump of `tools/wan/dump_step.py ... step`:
    /// `OJAS_WAN` and `OJAS_WAN_REF`, and in `OJAS_WAN_CASES` how many of its cases (all).
    #[test]
    #[ignore = "needs a transformer and its dump; minutes for a released one"]
    fn a_dumped_step_matches_on_the_host() {
        use ojas_formats::safetensors::SafeTensors;
        let var = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("{n}"));
        let (model, r) = (Reference::open(&var("OJAS_WAN")).unwrap(), SafeTensors::open(&var("OJAS_WAN_REF")).unwrap());
        let caption = r.f32("caption").unwrap();
        let cases = std::env::var("OJAS_WAN_CASES").map_or(usize::MAX, |v| v.parse().unwrap());
        for i in (0..cases).take_while(|i| r.shape(&format!("latent{i}")).is_ok()) {
            let f = |n: &str| r.f32(&format!("{n}{i}")).unwrap();
            let s = r.shape(&format!("latent{i}")).unwrap();
            let (out, want) = (model.forward(&f("latent"), s[1], s[2], s[3], &f("sigmas"), &caption).unwrap(), f("out"));
            let error = (out.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / want.iter().map(|v| v * v).sum::<f32>()).sqrt();
            eprintln!("case {i} {s:?}: rel-L2 {error:.2e}");
            assert!(error < 1e-3, "case {i}: {error}");
        }
    }

    /// An expert's file with its adapter merged in, as float32.
    fn merged(model: &str, lora: &str, to: &std::path::Path) {
        let ix = SafeIndex::open_file(model).unwrap();
        let known = WanConfig::read(&ix).unwrap().tensors();
        let sites = known.iter().filter(|(_, s)| s.len() > 1).filter_map(|(n, s)| Some((n.strip_suffix(".weight")?.to_string(), (s[0], s[1..].iter().product())))).collect();
        let mut placed: BTreeMap<String, _> = crate::placing::place(&crate::lora::LoraFile::open(lora).unwrap(), &sites, &[]).unwrap().into_iter().map(|p| (format!("{}.weight", p.weight), p.adapter)).collect();
        assert!(!placed.is_empty());
        let tensors: Vec<_> = known
            .into_iter()
            .map(|(name, shape)| {
                let mut w = read(&ix, &name).unwrap();
                if let Some(a) = placed.remove(&name) {
                    let change = a.delta(w.len()).unwrap();
                    w.iter_mut().zip(change).for_each(|(w, d)| *w += d);
                }
                (name, shape, w)
            })
            .collect();
        ojas_formats::safetensors::write_f32(to, &tensors).unwrap();
    }

    /// The two experts by turns, without and with their adapters, against the reference pipeline's sampler:
    /// files and command as in `reference_matches_comfyui`.
    #[test]
    fn two_experts_match_comfyui() {
        use ojas_formats::safetensors::SafeTensors;
        let Ok(dir) = std::env::var("OJAS_WAN_TINY") else { return };
        let r = SafeTensors::open(&format!("{dir}/wan_pair.ref.safetensors")).unwrap();
        let f = |n: &str| r.f32(n).unwrap();
        let (shape, sigmas, guidance) = (r.shape("noise").unwrap().to_vec(), f("sigmas"), f("guidance")[0]);
        assert_eq!(sigmas, flow_sigmas(4, 5.0));
        let split = switch_step(&sigmas, T2V_BOUNDARY);
        for adapted in [false, true] {
            let mut x = f("noise");
            for (name, steps) in [("high", 0..split), ("low", split..sigmas.len() - 1)] {
                let mut path = format!("{dir}/wan_{name}.safetensors");
                let whole = std::env::temp_dir().join(format!("ojas-wan-{name}-merged-{}.safetensors", std::process::id()));
                if adapted {
                    merged(&path, &format!("{dir}/wan_{name}.lora.safetensors"), &whole);
                    path = whole.to_str().unwrap().to_string();
                }
                let model = Reference::open(&path).unwrap();
                for i in steps {
                    let run = |caption: &str| model.forward(&x, shape[1], shape[2], shape[3], &sigmas[i..=i], &f(caption)).unwrap();
                    let (yes, no) = (run("positive"), run("negative"));
                    let by = sigmas[i + 1] - sigmas[i];
                    x.iter_mut().zip(yes.iter().zip(&no)).for_each(|(x, (y, n))| *x += (n + guidance * (y - n)) * by);
                }
                if adapted {
                    std::fs::remove_file(whole).unwrap();
                }
            }
            let want = f(if adapted { "adapted" } else { "out" });
            let error = (x.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / want.iter().map(|v| v * v).sum::<f32>()).sqrt();
            eprintln!("two experts, adapters {adapted}: rel-L2 {error:.6} against the reference pipeline");
            assert!(error < 1e-3, "{error}");
        }
    }
}
