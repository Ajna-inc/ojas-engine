//! RoPE frequency tables for the dense decoders, shared by the CPU and CUDA runners so that
//! the two read one definition of the file's rotary settings.
//!
//! A row at position `p` rotates the pair `i` (of `n_rot / 2`) by the angle `p * inv_freq[i]`.
//! Which two elements form the pair is the architecture's: NeoX models pair `i` with
//! `i + n_rot/2`, Llama's permuted GGUF weights pair `2i` with `2i + 1`.
//!
//! `inv_freq[i]` is `base^(-2i / n_rot)`, then divided by the file's per-pair factor when it
//! carries `rope_freqs.weight` (Llama 3.x writes its long-context smoothing there), then by a
//! linear scaling factor where the layer type is scaled. Scaling types the runners do not
//! implement are refused rather than ignored. `yarn` (Qwen2.5 and Llama long-context files) blends the
//! stretched and the plain frequency per pair by a ramp between two correction dimensions and
//! scales cosine and sine by `attn_factor * (1 + 0.1 ln factor)`.
use anyhow::{bail, Result};
use ojas_formats::gguf::{Gguf, Meta};

/// The rotation of one kind of layer.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTable {
    /// Rotated elements of a head (`rope.dimension_count`, at most the head size).
    pub n_rot: usize,
    pub neox: bool,
    /// `n_rot / 2` angular frequencies per position.
    pub inv_freq: Vec<f32>,
    /// What cosine and sine are multiplied by (Phi-3's long-context attention factor); 1 otherwise.
    pub mscale: f32,
}

/// `{arch}.rope.scaling.type` as the file spells it, `none` when absent.
pub fn scaling_type(g: &Gguf, arch: &str) -> String {
    match g.meta.get(&format!("{arch}.rope.scaling.type")) {
        Some(Meta::Str(s)) => s.clone(),
        _ => "none".to_string(),
    }
}

/// The table for a layer with rotary base `base`. `scaled`: the file's linear scaling factor
/// applies to this layer type (Gemma 3 scales its global layers only).
///
/// `context`: the sequence length the runner serves, which picks Phi-3's short or long factor
/// table (`longrope`) by whether it exceeds the file's original context; the CPU decoder
/// passes 0 and so takes the short table, right up to that original context.
pub fn table(g: &mut Gguf, arch: &str, head_dim: usize, base: f32, neox: bool, scaled: bool, context: usize) -> Result<RopeTable> {
    let n_rot = g.meta_u32(&format!("{arch}.rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim);
    if n_rot == 0 || n_rot > head_dim || n_rot % 2 != 0 {
        bail!("{arch}: rope.dimension_count {n_rot} does not fit a head of {head_dim}");
    }
    let factor = g.meta_f32(&format!("{arch}.rope.scaling.factor")).unwrap_or(1.0);
    let ty = scaling_type(g, arch);
    let yarn = ty == "yarn" && scaled;
    let longrope = ty == "longrope" || (arch == "phi3" && g.tensors.contains_key("rope_factors_short.weight"));
    let linear = match ty.as_str() {
        _ if longrope => 1.0,
        "yarn" => 1.0,
        "none" | "" => 1.0,
        "linear" => if scaled { factor } else { 1.0 },
        // llama3-style smoothing is baked into rope_freqs.weight by the converter
        "llama3" if g.tensors.contains_key("rope_freqs.weight") => 1.0,
        other => bail!("{arch}: rope scaling type '{other}' is not implemented"),
    };
    let orig = g.meta_u32(&format!("{arch}.rope.scaling.original_context_length")).unwrap_or(0) as usize;
    let factor_tensor = if longrope {
        Some(if context > orig && g.tensors.contains_key("rope_factors_long.weight") { "rope_factors_long.weight" } else { "rope_factors_short.weight" })
    } else if g.tensors.contains_key("rope_freqs.weight") { Some("rope_freqs.weight") } else { None };
    let factors = if let Some(name) = factor_tensor {
        let f = g.read_f32(name)?;
        if f.len() != n_rot / 2 {
            bail!("{name} has {} entries for {} rotated pairs", f.len(), n_rot / 2);
        }
        Some(f)
    } else { None };
    let mut mscale = if longrope { g.meta_f32(&format!("{arch}.rope.scaling.attn_factor")).unwrap_or(1.0) } else { 1.0 };
    let mut freqs = inv_freq(base, n_rot, factors.as_deref(), linear);
    if yarn {
        if orig == 0 || factor <= 0.0 { bail!("{arch}: yarn scaling needs rope.scaling.original_context_length and a factor"); }
        let beta_fast = g.meta_f32(&format!("{arch}.rope.scaling.yarn_beta_fast")).unwrap_or(32.0);
        let beta_slow = g.meta_f32(&format!("{arch}.rope.scaling.yarn_beta_slow")).unwrap_or(1.0);
        let attn = g.meta_f32(&format!("{arch}.rope.scaling.yarn_attn_factor")).unwrap_or(1.0);
        freqs = yarn_freqs(&freqs, base, n_rot, factor, orig, beta_fast, beta_slow);
        mscale = attn * (1.0 + 0.1 * factor.ln());
    }
    Ok(RopeTable { n_rot, neox, inv_freq: freqs, mscale })
}

/// `base^(-2i/n_rot)` per pair, divided by `factors[i]` and by `linear`.
pub fn inv_freq(base: f32, n_rot: usize, factors: Option<&[f32]>, linear: f32) -> Vec<f32> {
    (0..n_rot / 2).map(|i| {
        let mut f = 1.0f32 / base.powf(2.0 * i as f32 / n_rot as f32);
        if let Some(ff) = factors { f /= ff[i]; }
        if linear != 1.0 { f *= 1.0 / linear; }
        f
    }).collect()
}

/// The frequencies of `plain` (per pair, unscaled) after YaRN: pair `i` keeps its frequency where its wavelength
/// is short against the file's original context, takes `plain / factor` where it is long, and blends in between.
pub fn yarn_freqs(plain: &[f32], base: f32, n_rot: usize, factor: f32, orig: usize, beta_fast: f32, beta_slow: f32) -> Vec<f32> {
    let dim = |beta: f32| n_rot as f32 * (orig as f32 / (beta * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln());
    let low = dim(beta_fast).floor().max(0.0);
    let high = dim(beta_slow).ceil().min(n_rot as f32 - 1.0);
    plain.iter().enumerate().map(|(i, &extra)| {
        let interp = extra / factor;
        let ramp = 1.0 - ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
        interp * (1.0 - ramp) + extra * ramp
    }).collect()
}

impl RopeTable {
    /// Rotate one head of `v` (`head_dim` elements; elements past `n_rot` stay) to position `pos`.
    pub fn apply(&self, v: &mut [f32], pos: usize) {
        let half = self.n_rot / 2;
        for i in 0..half {
            let (s, c) = (pos as f32 * self.inv_freq[i]).sin_cos();
            let (s, c) = (s * self.mscale, c * self.mscale);
            let (a, b) = if self.neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
            let (x0, x1) = (v[a], v[b]);
            v[a] = x0 * c - x1 * s;
            v[b] = x0 * s + x1 * c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_table_is_the_textbook_one() {
        let t = inv_freq(10000.0, 8, None, 1.0);
        assert_eq!(t.len(), 4);
        assert_eq!(t[0], 1.0);
        assert!((t[1] - 0.1).abs() < 1e-6 && (t[3] - 0.001).abs() < 1e-6);
    }

    #[test]
    fn factors_divide_and_linear_scales() {
        let t = inv_freq(10000.0, 4, Some(&[1.0, 8.0]), 4.0);
        assert_eq!(t[0], 0.25);
        assert!((t[1] - 0.01 / 8.0 / 4.0).abs() < 1e-9);
    }

    #[test]
    fn yarn_keeps_fast_pairs_and_stretches_slow_ones() {
        let base = 10000.0f32;
        let plain = inv_freq(base, 128, None, 1.0);
        let y = yarn_freqs(&plain, base, 128, 4.0, 4096, 32.0, 1.0);
        // the first pairs turn many times within the original context: untouched
        assert_eq!(y[0], plain[0]);
        // the last ones turn less than once: divided by the factor
        assert!((y[63] - plain[63] / 4.0).abs() < 1e-9);
        // in between, a blend: never above the plain frequency nor below the stretched one
        assert!(y.iter().zip(&plain).all(|(a, b)| *a <= *b * 1.000001 && *a >= *b / 4.0 * 0.999999));
        // the blend steps down monotonically in the ratio to the plain one
        let r: Vec<f32> = y.iter().zip(&plain).map(|(a, b)| a / b).collect();
        assert!(r.windows(2).all(|w| w[1] <= w[0] + 1e-6));
    }

    #[test]
    fn interleaved_and_split_pairs_differ_only_in_which_elements_pair() {
        let split = RopeTable { n_rot: 4, neox: true, inv_freq: vec![1.0, 0.5], mscale: 1.0 };
        let inter = RopeTable { neox: false, ..split.clone() };
        let (mut a, mut b) = ([1.0f32, 2.0, 3.0, 4.0], [1.0f32, 3.0, 2.0, 4.0]);
        split.apply(&mut a, 3);
        inter.apply(&mut b, 3);
        assert!((a[0] - b[0]).abs() < 1e-6 && (a[2] - b[1]).abs() < 1e-6);
        assert!((a[1] - b[2]).abs() < 1e-6 && (a[3] - b[3]).abs() < 1e-6);
    }
}
