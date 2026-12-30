//! CLIP's text towers: CLIP-L (SD 1.5, SDXL) and OpenCLIP's bigG (SDXL). Where a file keeps
//! their tensors, and the forward pass on the CPU that the device one (`ojas_cuda::clip`) is
//! checked against. The architecture is that of OpenAI's CLIP and of `open_clip` (both MIT).
//!
//! Tensors go by their Hugging Face names: `text_model.encoder.layers.{i}.` with
//! `self_attn.{q,k,v,out}_proj`, `mlp.fc1`, `mlp.fc2`, `layer_norm1` and `layer_norm2`.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{ensure, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};
use ojas_formats::safetensors::SafeIndex;

use super::reference::attention;
use crate::mmdit::threads;
use crate::source::{Place, Source};

pub const EPS: f32 = 1e-5;
/// Width of an attention head, in every CLIP text tower in use.
pub const HEAD: usize = 64;
/// The end token, whose row is the pooled state.
pub const END: u32 = 49407;

/// The parts of a layer that are a matrix and a bias.
pub const LINEARS: [&str; 6] = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"];

pub fn layer(i: usize) -> String {
    format!("text_model.encoder.layers.{i}")
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    pub layers: usize,
    pub d: usize,
    pub ffn: usize,
    /// the most tokens a run takes
    pub positions: usize,
    /// `x sigmoid(1.702 x)` for the GELU, in the towers OpenAI trained
    pub quick: bool,
}

/// What a tower gives for a window of tokens.
pub struct Encoded {
    /// `[tokens][d]`: the state asked for
    pub hidden: Vec<f32>,
    /// the end token's row of the last state, normalised, through the projection if there is one
    pub pooled: Vec<f32>,
}

/// Which state [`Encoded::hidden`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tap {
    /// layers left out at the end
    pub skip: usize,
    /// through the final norm
    pub normed: bool,
}

/// SDXL reads the next-to-last layer as it is.
pub const SDXL: Tap = Tap { skip: 1, normed: false };
/// SD 1.5 reads the last layer through the final norm.
pub const SD15: Tap = Tap { skip: 0, normed: true };

/// The tower's tensors in `file` under `prefix`, in Hugging Face's layout or `open_clip`'s.
pub fn source(file: Arc<SafeIndex>, prefix: &str) -> Result<Source> {
    let mut places = HashMap::new();
    let in_file = |n: &str| format!("{prefix}{n}");
    if file.contains(&in_file("transformer.resblocks.0.attn.in_proj_weight")) {
        for (ours, theirs) in [
            ("text_model.embeddings.token_embedding.weight", "token_embedding.weight"),
            ("text_model.embeddings.position_embedding.weight", "positional_embedding"),
            ("text_model.final_layer_norm.weight", "ln_final.weight"),
            ("text_model.final_layer_norm.bias", "ln_final.bias"),
        ] {
            places.insert(ours.to_string(), Place::whole(in_file(theirs)));
        }
        if file.contains(&in_file("text_projection")) {
            places.insert("text_projection.weight".into(), Place { name: in_file("text_projection"), rows: None, turned: true });
        }
        for i in 0.. {
            let theirs = in_file(&format!("transformer.resblocks.{i}"));
            let joined = format!("{theirs}.attn.in_proj_weight");
            if !file.contains(&joined) {
                break;
            }
            let d = file.shape(&joined)?[1];
            for kind in ["weight", "bias"] {
                for (part, q) in ["q", "k", "v"].iter().enumerate() {
                    let place = Place { name: format!("{theirs}.attn.in_proj_{kind}"), rows: Some(part * d..(part + 1) * d), turned: false };
                    places.insert(format!("{}.self_attn.{q}_proj.{kind}", layer(i)), place);
                }
                for (ours, name) in [("self_attn.out_proj", "attn.out_proj"), ("mlp.fc1", "mlp.c_fc"), ("mlp.fc2", "mlp.c_proj"), ("layer_norm1", "ln_1"), ("layer_norm2", "ln_2")] {
                    places.insert(format!("{}.{ours}.{kind}", layer(i)), Place::whole(format!("{theirs}.{name}.{kind}")));
                }
            }
        }
    } else {
        for name in file.names() {
            match name.strip_prefix(prefix) {
                // a buffer some files carry
                Some(n) if n.ends_with("position_ids") => {}
                Some(n) if n.starts_with("text_model.") || n == "text_projection.weight" => drop(places.insert(n.to_string(), Place::whole(name.as_str()))),
                _ => {}
            }
        }
    }
    ensure!(!places.is_empty(), "no CLIP text tower under {prefix:?}");
    Source::new(file, places)
}

pub fn shape(w: &Source) -> Result<Shape> {
    let layers = w.count("text_model.encoder.layers");
    ensure!(layers > 0, "a text tower without layers");
    let fc1 = w.shape(&format!("{}.mlp.fc1.weight", layer(0)))?;
    let (ffn, d) = (fc1[0], fc1[1]);
    ensure!(d % HEAD == 0, "a tower {d} wide is not made of heads of {HEAD}");
    let positions = w.shape("text_model.embeddings.position_embedding.weight")?[0];
    // OpenAI's tower is 768 wide; open_clip's are wider and were trained with the real GELU
    let open_clip = w.place(&format!("{}.self_attn.q_proj.weight", layer(0)))?.rows.is_some();
    Ok(Shape { layers, d, ffn, positions, quick: d <= 768 && !open_clip })
}

/// What adapter files call the tower's layers, and the layers' names. `number` is the tower's
/// place in the model: 1 or 2 in SDXL; the only one, SD 1.5's, is 1.
pub fn adapter_names(w: &Source, number: usize) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for name in w.names() {
        let Some(stem) = name.strip_suffix(".weight") else { continue };
        let flat = stem.replace('.', "_");
        let mut add = |alias: String| drop(out.insert(alias, stem.to_string()));
        add(format!("lora_te{number}_{flat}"));
        if number == 1 {
            add(format!("lora_te_{flat}"));
            add(format!("text_encoder.{stem}"));
            add(format!("clip_l.transformer.{stem}"));
        } else {
            add(format!("text_encoder_{number}.{stem}"));
            add(format!("clip_g.transformer.{stem}"));
        }
    }
    out
}

/// The rows the encoder starts from: each token's embedding and its position's.
pub fn embed(w: &Source, table: &[f32], ids: &[u32]) -> Result<Vec<f32>> {
    let at = w.f32("text_model.embeddings.position_embedding.weight")?;
    let d = w.shape("text_model.embeddings.position_embedding.weight")?[1];
    ensure!(!ids.is_empty() && ids.len() * d <= at.len(), "{} tokens, the encoder takes {}", ids.len(), at.len() / d);
    let mut out = Vec::with_capacity(ids.len() * d);
    for (i, &id) in ids.iter().enumerate() {
        let row = table.get(id as usize * d..(id as usize + 1) * d);
        let row = row.ok_or_else(|| anyhow::anyhow!("token id {id} is outside the {} embeddings", table.len() / d))?;
        out.extend(row.iter().zip(&at[i * d..]).map(|(a, b)| a + b));
    }
    Ok(out)
}

/// The row [`Encoded::pooled`] is read from.
pub fn end_row(ids: &[u32]) -> usize {
    ids.iter().position(|&i| i == END).unwrap_or(ids.len() - 1)
}

pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let inv = 1.0 / (row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32 + eps).sqrt();
        out.extend(row.iter().enumerate().map(|(i, v)| (v - mean) * inv * w[i] + b[i]));
    }
    out
}

fn linear(w: &Source, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let shape = w.shape(&format!("{name}.weight"))?;
    let (n, k, m) = (shape[0], shape[1], x.len() / shape[1]);
    let bias = w.has(&format!("{name}.bias")).then(|| w.f32(&format!("{name}.bias"))).transpose()?;
    let mut out = vec![0.0; m * n];
    gemm_nt(x, &w.f32(&format!("{name}.weight"))?, bias.as_deref(), m, k, n, Act::None, threads(), &mut out);
    Ok(out)
}

fn norm(w: &Source, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    Ok(layer_norm(x, &w.f32(&format!("{name}.weight"))?, &w.f32(&format!("{name}.bias"))?, EPS))
}

/// The reference: one window of tokens through the tower; the pooled state goes through the projection if the
/// tower has one.
pub fn encode(w: &Source, ids: &[u32], tap: Tap) -> Result<Encoded> {
    encode_with(w, ids, tap, true)
}

/// [`encode`] with the choice of the projection: FLUX.1 and SD3 read CLIP-L's pooled state as the final norm leaves
/// it (`project` false), the other towers' through their projection.
pub fn encode_with(w: &Source, ids: &[u32], tap: Tap, project: bool) -> Result<Encoded> {
    let s = shape(w)?;
    ensure!(tap.skip < s.layers, "{} layers left out of {}", tap.skip, s.layers);
    let n = ids.len();
    let mut x = embed(w, &w.f32("text_model.embeddings.token_embedding.weight")?, ids)?;
    let mut hidden = Vec::new();
    for i in 0..s.layers {
        let p = layer(i);
        let h = norm(w, &format!("{p}.layer_norm1"), &x)?;
        let [mut q, k, v] = ["q", "k", "v"].map(|part| linear(w, &format!("{p}.self_attn.{part}_proj"), &h));
        q.iter_mut().flatten().for_each(|v| *v /= (HEAD as f32).sqrt());
        let heads = s.d / HEAD;
        let a = attention(&q?, &k?, &v?, None, n, heads, heads, HEAD, n, true);
        let a = linear(w, &format!("{p}.self_attn.out_proj"), &a)?;
        x.iter_mut().zip(&a).for_each(|(x, a)| *x += a);
        let h = norm(w, &format!("{p}.layer_norm2"), &x)?;
        let mut h = linear(w, &format!("{p}.mlp.fc1"), &h)?;
        h.iter_mut().for_each(|v| *v = if s.quick { *v / (1.0 + (-1.702 * *v).exp()) } else { gelu(*v) });
        let h = linear(w, &format!("{p}.mlp.fc2"), &h)?;
        x.iter_mut().zip(&h).for_each(|(x, h)| *x += h);
        if i + 1 + tap.skip == s.layers {
            hidden = if tap.normed { norm(w, "text_model.final_layer_norm", &x)? } else { x.clone() };
        }
    }
    let last = &x[end_row(ids) * s.d..][..s.d];
    let mut pooled = norm(w, "text_model.final_layer_norm", last)?;
    if project && w.has("text_projection.weight") {
        pooled = linear(w, "text_projection", &pooled)?;
    }
    Ok(Encoded { hidden, pooled })
}

/// The exact GELU, `x Phi(x)`.
pub fn gelu(x: f32) -> f32 {
    x * 0.5 * erfc(-f64::from(x) * std::f64::consts::FRAC_1_SQRT_2) as f32
}

/// The complementary error function, to 1.2e-7 of its value (Numerical Recipes' `erfcc`).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    const C: [f64; 10] = [-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277];
    let p = C.iter().rev().fold(0.0, |s, c| s * t + c);
    let r = t * (-z * z + p).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

#[cfg(test)]
mod tests {
    use ojas_formats::safetensors::SafeTensors;

    use super::*;

    #[test]
    fn gelu_is_exact_enough() {
        for (x, want) in [(0.0, 0.0), (1.0, 0.841_344_75), (-1.0, -0.158_655_25), (3.0, 2.995_950_3), (-3.0, -0.004_049_694)] {
            assert!((gelu(x) - want).abs() < 1e-6, "{x}: {}", gelu(x));
        }
    }

    /// Every case of the folder `tools/unet/reference.py` writes (`OJAS_UNET_REF`).
    #[test]
    #[ignore = "needs the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn the_towers_match_the_published_modules() {
        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        for (case, tap) in [("clip_l", SDXL), ("clip_g", SDXL), ("clip_sd15", SD15)] {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let file = Arc::new(SafeIndex::open_file(format!("{dir}/{case}.safetensors")).unwrap());
            let w = source(file, "te.").unwrap();
            let ids: Vec<u32> = r.f32("ids").unwrap().iter().map(|&v| v as u32).collect();
            let got = encode(&w, &ids, tap).unwrap();
            for (what, got, want) in [("hidden", got.hidden, r.f32("hidden").unwrap()), ("pooled", got.pooled, r.f32("pooled").unwrap())] {
                let e = crate::rel_l2(&got, &want);
                eprintln!("{case} {what}: rel-L2 {e:.2e}");
                assert!(e < 1e-5, "{case} {what}: {e}");
            }
        }
    }
}
