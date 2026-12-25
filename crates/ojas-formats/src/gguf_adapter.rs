//! Low-rank adapters in GGUF, as a reference engine's `convert_lora_to_gguf.py` writes them.
//!
//! `general.type` is `adapter`, `adapter.type` is `lora`, `adapter.lora.alpha` the alpha, and
//! every adapted weight `T` has two tensors, `T.lora_a` (GGUF dims `[k, r]`, that is `r` rows of
//! `k`) and `T.lora_b` (dims `[r, n]`, `n` rows of `r`), so the update of the weight `[n][k]` is
//! `scale * B * A` with `scale = user_scale * alpha / r` (just `user_scale` when alpha is 0).
//! Quantised adapter tensors are widened to f32 on reading: adapters are small.

use crate::gguf::{Gguf, Meta};
use anyhow::{bail, Result};
use std::collections::BTreeMap;

/// The pair of one weight.
#[derive(Clone, Debug)]
pub struct AdapterPair {
    /// Name of the base weight tensor, for example `blk.3.attn_q.weight`.
    pub base: String,
    pub n: usize,
    pub k: usize,
    pub rank: usize,
    /// `[rank][k]`.
    pub a: Vec<f32>,
    /// `[n][rank]`.
    pub b: Vec<f32>,
}

#[derive(Debug)]
pub struct GgufAdapter {
    /// `general.architecture` of the model the adapter was made for.
    pub arch: String,
    pub alpha: f32,
    pub pairs: Vec<AdapterPair>,
    /// Norm-weight tensors, which a reference engine skips too and which are not applied here.
    pub skipped: Vec<String>,
}

impl AdapterPair {
    /// Multiplier of `B * A` for a user-chosen strength.
    pub fn scale(&self, alpha: f32, user_scale: f32) -> f32 {
        if alpha != 0.0 { user_scale * alpha / self.rank as f32 } else { user_scale }
    }
}

impl GgufAdapter {
    pub fn open(path: &str) -> Result<GgufAdapter> {
        let mut g = Gguf::open(path)?;
        g.sidecars = false;
        let text = |g: &Gguf, key: &str| match g.meta.get(key) {
            Some(Meta::Str(s)) => s.clone(),
            _ => String::new(),
        };
        let kind = text(&g, "general.type");
        if kind != "adapter" {
            bail!("expected general.type to be 'adapter', got '{kind}'");
        }
        let ty = text(&g, "adapter.type");
        if ty != "lora" {
            bail!("expected adapter.type to be 'lora', got '{ty}'");
        }
        let alpha = g.meta_f32("adapter.lora.alpha").unwrap_or(0.0);
        let arch = g.arch();

        let mut names: Vec<String> = g.tensors.keys().cloned().collect();
        names.sort();
        let mut halves: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
        let mut skipped = Vec::new();
        for name in names {
            if let Some(base) = name.strip_suffix(".lora_a") {
                halves.entry(base.to_string()).or_default().0 = Some(name.clone());
            } else if let Some(base) = name.strip_suffix(".lora_b") {
                halves.entry(base.to_string()).or_default().1 = Some(name.clone());
            } else if name.ends_with("_norm.weight") {
                skipped.push(name);
            } else {
                bail!("adapter tensor '{name}' has an unexpected suffix");
            }
        }
        let mut pairs = Vec::new();
        for (base, (a, b)) in halves {
            let (Some(a), Some(b)) = (a, b) else { bail!("adapter pair for '{base}' is missing one component") };
            if base.ends_with("token_embd.weight") {
                bail!("an adapter on the token embedding ('{base}') is not supported");
            }
            let (da, db) = (g.tensors[&a].dims.clone(), g.tensors[&b].dims.clone());
            if da.len() != 2 || db.len() != 2 || da[1] != db[0] {
                bail!("'{base}': lora_a {da:?} and lora_b {db:?} do not share a rank (an adapter from an old finetune is not supported)");
            }
            let (k, rank, n) = (da[0] as usize, da[1] as usize, db[1] as usize);
            pairs.push(AdapterPair { base, n, k, rank, a: g.read_f32(&a)?, b: g.read_f32(&b)? });
        }
        Ok(GgufAdapter { arch, alpha, pairs, skipped })
    }

    /// The pair for a base tensor name.
    pub fn pair(&self, base: &str) -> Option<&AdapterPair> {
        self.pairs.iter().find(|p| p.base == base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// A GGUF with string/float metadata and f32 tensors `(name, dims, data)`.
    fn write(path: &std::path::Path, strs: &[(&str, &str)], alpha: Option<f32>, tensors: &[(&str, Vec<u64>, Vec<f32>)]) {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&((strs.len() + alpha.is_some() as usize) as u64).to_le_bytes());
        for (k, v) in strs {
            put_str(&mut out, k);
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(&mut out, v);
        }
        if let Some(a) = alpha {
            put_str(&mut out, "adapter.lora.alpha");
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&a.to_le_bytes());
        }
        let mut off = 0u64;
        for (name, dims, data) in tensors {
            put_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            off += (data.len() * 4) as u64;
            off = off.div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, data) in tensors {
            for v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        std::fs::File::create(path).unwrap().write_all(&out).unwrap();
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("ojas-gguf-adapter-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn reads_pairs_alpha_and_orientation() {
        let p = tmp("ok.gguf");
        // weight [n=3][k=4], rank 2: lora_a dims [k, r] = [4, 2], lora_b dims [r, n] = [2, 3]
        let a: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..6).map(|i| 10.0 + i as f32).collect();
        write(
            &p,
            &[("general.type", "adapter"), ("adapter.type", "lora"), ("general.architecture", "llama")],
            Some(8.0),
            &[("blk.0.attn_q.weight.lora_a", vec![4, 2], a.clone()), ("blk.0.attn_q.weight.lora_b", vec![2, 3], b.clone()), ("blk.0.attn_norm.weight", vec![4], vec![1.0; 4])],
        );
        let ad = GgufAdapter::open(p.to_str().unwrap()).unwrap();
        assert_eq!((ad.arch.as_str(), ad.alpha), ("llama", 8.0));
        assert_eq!(ad.skipped, vec!["blk.0.attn_norm.weight".to_string()]);
        let pr = ad.pair("blk.0.attn_q.weight").unwrap();
        assert_eq!((pr.n, pr.k, pr.rank), (3, 4, 2));
        assert_eq!((&pr.a, &pr.b), (&a, &b));
        assert_eq!(pr.scale(ad.alpha, 0.5), 0.5 * 8.0 / 2.0);
        assert_eq!(pr.scale(0.0, 0.5), 0.5);
    }

    #[test]
    fn refuses_what_it_cannot_apply() {
        let p = tmp("bad.gguf");
        let head = [("general.type", "adapter"), ("adapter.type", "lora"), ("general.architecture", "llama")];
        // not an adapter
        write(&p, &[("general.type", "model")], None, &[("x.lora_a", vec![2, 2], vec![0.0; 4])]);
        assert!(GgufAdapter::open(p.to_str().unwrap()).unwrap_err().to_string().contains("adapter"));
        // one half only
        write(&p, &head, Some(1.0), &[("x.weight.lora_a", vec![2, 2], vec![0.0; 4])]);
        assert!(GgufAdapter::open(p.to_str().unwrap()).unwrap_err().to_string().contains("missing"));
        // ranks that do not agree
        write(&p, &head, Some(1.0), &[("x.weight.lora_a", vec![2, 2], vec![0.0; 4]), ("x.weight.lora_b", vec![3, 2], vec![0.0; 6])]);
        assert!(GgufAdapter::open(p.to_str().unwrap()).unwrap_err().to_string().contains("rank"));
        // an unknown tensor
        write(&p, &head, Some(1.0), &[("x.weight", vec![2], vec![0.0; 2])]);
        assert!(GgufAdapter::open(p.to_str().unwrap()).unwrap_err().to_string().contains("suffix"));
        // the token embedding is flipped in a reference engine's layout and not handled
        write(&p, &head, Some(1.0), &[("token_embd.weight.lora_a", vec![2, 2], vec![0.0; 4]), ("token_embd.weight.lora_b", vec![2, 2], vec![0.0; 4])]);
        assert!(GgufAdapter::open(p.to_str().unwrap()).unwrap_err().to_string().contains("token embedding"));
    }
}
