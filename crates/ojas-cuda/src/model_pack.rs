//! Models stored the way the card uses them, so that opening one reads the bytes it will upload and
//! quantises nothing.
//!
//! `ojas pack-model` writes them. A packed Whisper model is a GGUF with the same keys and tokenizer as the
//! one it was made from: each matrix the card holds in 8 bits is stored as `<name>#q8` (I8) with its row
//! scales `<name>#q8s` (F32), made by the code that quantises at load ([`q8_rows`]), so a run on a pack is
//! bit-identical to one that quantises. The decoder's matrices and the token table are also kept as F16, as
//! the card holds them; the encoder's are not (the encoder runs in 8 bits, so `OJAS_STT_F16=1` needs the
//! original file). A model of audio tokens is a flat file ([`ojas_formats::flat`]); see [`crate::tts_llm`].

use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;
use ojas_formats::gguf_write::{write_gguf_with, TensorSpec};
use std::path::Path;

/// 8-bit rows of `w` (rows of `k` values): the value over its row's largest magnitude scaled to 127,
/// rounded, and the scale of each row.
pub(crate) fn q8_rows(w: &[f32], k: usize) -> (Vec<u8>, Vec<f32>) {
    let n = w.len() / k;
    let (mut q, mut sc) = (Vec::with_capacity(w.len()), Vec::with_capacity(n));
    for row in w.chunks_exact(k) {
        let mx = row.iter().fold(0f32, |a, v| a.max(v.abs()));
        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        sc.push(s);
        q.extend(row.iter().map(|v| (v / s).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    (q, sc)
}

/// The 8-bit rows of the tensors `names` laid one after another (as rows of `k`) and their scales: from a pack's
/// `#q8` tensors when it has them, else quantised from the weights.
pub(crate) fn q8_weights(g: &mut Gguf, names: &[String], k: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    let (mut q, mut sc) = (Vec::new(), Vec::new());
    for name in names {
        if g.tensors.contains_key(&format!("{name}#q8")) {
            let (_, ty, bytes) = g.read_tensor_raw(&format!("{name}#q8"))?;
            ensure!(ty == 24, "{name}#q8 is not 8-bit");
            q.extend(bytes);
            sc.extend(g.read_f32(&format!("{name}#q8s"))?);
        } else {
            let w = crate::qwen35::read_f32_tensor(g, name)?;
            let (a, b) = q8_rows(&w, k);
            q.extend(a);
            sc.extend(b);
        }
    }
    Ok((q, sc))
}

/// Whether the Whisper model in `g` is a pack.
pub(crate) fn is_packed(g: &Gguf) -> bool { g.tensors.keys().any(|n| n.ends_with("#q8")) }

enum Plan { Copy(String), Half(String), Q8(String), Scale(String) }

/// How a tensor of a Whisper model is stored in a pack: (as 8-bit rows, as f16).
fn kept_as(name: &str) -> (bool, bool) {
    let part = |p: &str| ["attn_q", "attn_k", "attn_v", "attn_o", "fc1", "fc2"].iter().any(|m| p == format!("{m}.weight"))
        || ["xattn_q", "xattn_k", "xattn_v", "xattn_o"].iter().any(|m| p == format!("{m}.weight"));
    let mut it = name.splitn(3, '.');
    match (it.next(), it.next().and_then(|n| n.parse::<usize>().ok()), it.next()) {
        (Some("enc"), Some(_), Some(p)) if part(p) => (true, false),
        (Some("dec"), Some(_), Some(p)) if part(p) => (true, true),
        _ if name == "dec.tok_embd" => (true, true),
        _ => (false, false),
    }
}

/// Writes the pack of the Whisper model `src` to `dst`.
pub fn pack_whisper(src: &Path, dst: &Path) -> Result<()> {
    let mut g = Gguf::open(src.to_str().context("path")?)?;
    ensure!(g.arch() == "whisper", "{}: not a Whisper model", src.display());
    ensure!(!is_packed(&g), "{} is already a pack", src.display());
    let mut order: Vec<(String, u32, Vec<u64>, u64)> = g.tensors.iter().map(|(n, t)| (n.clone(), t.ggml_type, t.dims.clone(), t.rel_offset)).collect();
    order.sort_by_key(|t| t.3);
    let (mut specs, mut plans) = (Vec::new(), Vec::new());
    for (name, ty, dims, _) in order {
        ensure!(ty == 0 || ty == 1, "{name}: stored as type {ty}; packs are made from F32 or F16 models");
        let (q8, half) = kept_as(&name);
        if q8 {
            ensure!(dims.len() == 2, "{name}: {dims:?}");
            specs.push(TensorSpec { name: format!("{name}#q8"), dims: dims.clone(), ggml_type: 24 });
            plans.push(Plan::Q8(name.clone()));
            specs.push(TensorSpec { name: format!("{name}#q8s"), dims: vec![dims[1]], ggml_type: 0 });
            plans.push(Plan::Scale(name.clone()));
        }
        if half {
            specs.push(TensorSpec { name: name.clone(), dims, ggml_type: 1 });
            plans.push(Plan::Half(name));
        } else if !q8 {
            specs.push(TensorSpec { name: name.clone(), dims, ggml_type: ty });
            plans.push(Plan::Copy(name));
        }
    }
    let mut last: Option<(String, Vec<u8>, Vec<f32>)> = None;
    write_gguf_with(src, dst, &[], &specs, |i| {
        let mut quantised = |g: &mut Gguf, name: &str| -> Result<()> {
            if last.as_ref().is_none_or(|l| l.0 != name) {
                let k = g.tensors[name].dims[0] as usize;
                let (q, s) = q8_rows(&crate::qwen35::read_f32_tensor(g, name)?, k);
                last = Some((name.to_string(), q, s));
            }
            Ok(())
        };
        Ok(match &plans[i] {
            Plan::Copy(n) => g.read_tensor_raw(n)?.2,
            Plan::Half(n) => crate::qwen35::read_f32_tensor(&mut g, n)?.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect(),
            Plan::Q8(n) => { quantised(&mut g, n)?; last.as_ref().unwrap().1.clone() }
            Plan::Scale(n) => { quantised(&mut g, n)?; last.as_ref().unwrap().2.iter().flat_map(|s| s.to_le_bytes()).collect() }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_matrices_the_card_holds_in_8_bits_are_the_ones_a_pack_quantises() {
        assert_eq!(kept_as("enc.31.fc2.weight"), (true, false));
        assert_eq!(kept_as("dec.3.xattn_k.weight"), (true, true));
        assert_eq!(kept_as("dec.tok_embd"), (true, true));
        for small in ["enc.0.fc1.bias", "enc.conv1.weight", "dec.pos", "mel_filters", "enc.0.attn_ln.weight", "dec_ln.weight"] {
            assert_eq!(kept_as(small), (false, false), "{small}");
        }
    }

    #[test]
    fn rows_are_scaled_by_their_largest_value() {
        let (q, s) = q8_rows(&[1.0, -2.0, 0.5, 0.0, 0.0, 0.0], 3);
        assert_eq!(s, vec![2.0 / 127.0, 1.0]);
        assert_eq!(q.iter().map(|&b| b as i8).collect::<Vec<_>>(), vec![64, -127, 32, 0, 0, 0]);
    }
}
