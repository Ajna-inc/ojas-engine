//! Where the modules of an adapter file go in a model: every module is matched to a weight of
//! the model's file and its shape checked, before anything is sent to a device. A file that
//! does not fit as a whole is refused; an adapter that is applied in part is worse than none.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};

use crate::lora::{Factors, LoraFile};

/// The weights an adapter may change: the name in the model's file without `.weight`, and
/// its size `(n, k)`.
pub type Sites = BTreeMap<String, (usize, usize)>;

/// Another name for some rows of a weight.
#[derive(Clone, Debug)]
pub struct Alias {
    pub name: String,
    pub weight: String,
    pub first: usize,
    pub rows: usize,
}

/// The low-rank factors of one module, and the rows of the weight they change.
#[derive(Clone, Debug)]
pub struct Placed {
    pub weight: String,
    pub first: usize,
    pub factors: Factors,
}

/// The names adapters use for the parts of a joined `qkv` weight and its output, where the
/// model's file has `<block>.qkv` and `<block>.out`: `<block>.to_q`, `to_k`, `to_v`, `to_out.0`.
pub fn split_attention(sites: &Sites) -> Vec<Alias> {
    let mut out = Vec::new();
    for (weight, &(n, _)) in sites {
        if let Some(block) = weight.strip_suffix(".qkv") {
            let rows = n / 3;
            out.extend(["to_q", "to_k", "to_v"].iter().enumerate().map(|(i, part)| Alias { name: format!("{block}.{part}"), weight: weight.clone(), first: i * rows, rows }));
        } else if let Some(block) = weight.strip_suffix(".out") {
            out.push(Alias { name: format!("{block}.to_out.0"), weight: weight.clone(), first: 0, rows: n });
        }
    }
    out
}

/// Every module of `file` on its weight.
pub fn place(file: &LoraFile, sites: &Sites, aliases: &[Alias]) -> Result<Vec<Placed>> {
    if !file.unused.is_empty() {
        let shown: Vec<&str> = file.unused.iter().take(5).map(String::as_str).collect();
        bail!("{} tensors of the adapter have names that are not understood, for example: {}", file.unused.len(), shown.join(", "));
    }
    ensure!(!file.modules.is_empty(), "the file holds no adapter");
    let names: Vec<String> = sites.keys().chain(aliases.iter().map(|a| &a.name)).map(|n| format!("{n}.weight")).collect();
    let found = file.resolve(&names.iter().map(String::as_str).collect::<Vec<_>>());
    found.require_all()?;
    let mut out = Vec::with_capacity(found.matched.len());
    for m in &found.matched {
        let module = m.module_name;
        ensure!(m.module.bias_diff.is_none(), "{module} changes a bias, which is not supported");
        let adapter = m.module.weight.as_ref().with_context(|| format!("{module} holds nothing to apply"))?;
        if let crate::lora::Adapter::Lora(p) = adapter {
            ensure!(p.reshape.is_none(), "{module} changes the size of its weight (reshape_weight), which is not supported");
        }
        let Some(factors) = adapter.factors()? else {
            bail!("{module} is of the kind '{}': only low-rank adapters (LoRA) are supported here", adapter.kind());
        };
        let name = m.model_key.strip_suffix(".weight").unwrap_or(&m.model_key);
        let (weight, first, rows) = match aliases.iter().find(|a| a.name == name) {
            Some(a) if !sites.contains_key(name) => (a.weight.as_str(), a.first, a.rows),
            _ => (name, 0, sites[name].0),
        };
        let k = sites[weight].1;
        ensure!(factors.n == rows && factors.k == k, "{module} is made for a {}x{} weight, {name} is {rows}x{k}: the adapter is for another model", factors.n, factors.k);
        ensure!(factors.rank > 0 && factors.up.len() == rows * factors.rank && factors.down.len() == factors.rank * k, "{module}: its two factors do not agree on the rank");
        out.push(Placed { weight: weight.to_string(), first, factors });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{Adapter, LoraParts, Module, Tensor};

    fn lora(n: usize, k: usize, r: usize) -> Module {
        let t = |a, b| Tensor::new(vec![a, b], vec![0.5; a * b]).unwrap();
        Module { weight: Some(Adapter::Lora(LoraParts { up: t(n, r), down: t(r, k), mid: None, alpha: None, reshape: None })), bias_diff: None }
    }

    fn file(modules: Vec<(&str, Module)>) -> LoraFile {
        LoraFile { modules: modules.into_iter().map(|(n, m)| (n.to_string(), m)).collect(), unused: vec![] }
    }

    fn sites() -> Sites {
        [("layers.0.attention.qkv".to_string(), (12, 4)), ("layers.0.attention.out".to_string(), (4, 4))].into()
    }

    #[test]
    fn parts_of_a_joined_weight_land_on_their_rows() {
        let s = sites();
        let f = file(vec![
            ("diffusion_model.layers.0.attention.to_k", lora(4, 4, 2)),
            ("lora_unet_layers_0_attention_to_v", lora(4, 4, 2)),
            ("layers.0.attention.to_out.0", lora(4, 4, 2)),
            ("layers.0.attention.qkv", lora(12, 4, 1)),
        ]);
        let mut placed: Vec<_> = place(&f, &s, &split_attention(&s)).unwrap().into_iter().map(|p| (p.weight, p.first, p.factors.n)).collect();
        placed.sort();
        let (qkv, out) = ("layers.0.attention.qkv".to_string(), "layers.0.attention.out".to_string());
        assert_eq!(placed, [(out, 0, 4), (qkv.clone(), 0, 12), (qkv.clone(), 4, 4), (qkv, 8, 4)]);
    }

    #[test]
    fn what_does_not_fit_is_refused_with_its_name() {
        let s = sites();
        let says = |f: LoraFile, words: &str| {
            let e = format!("{:#}", place(&f, &s, &[]).unwrap_err());
            assert!(e.contains(words), "{e}");
        };
        says(file(vec![("layers.7.attention.qkv", lora(12, 4, 1))]), "layers.7.attention.qkv");
        says(file(vec![("layers.0.attention.to_q", lora(4, 4, 1))]), "layers.0.attention.to_q");
        says(file(vec![("layers.0.attention.qkv", lora(12, 8, 1))]), "another model");
        says(file(vec![]), "no adapter");
        let bias = Module { bias_diff: Some(Tensor::new(vec![4], vec![0.0; 4]).unwrap()), ..lora(4, 4, 1) };
        says(file(vec![("layers.0.attention.out", bias)]), "bias");
        let diff = Module { weight: Some(Adapter::Diff(Tensor::new(vec![4, 4], vec![0.0; 16]).unwrap())), bias_diff: None };
        says(file(vec![("layers.0.attention.out", diff)]), "'diff'");
        says(LoraFile { unused: vec!["odd.key".into()], ..file(vec![("layers.0.attention.out", lora(4, 4, 1))]) }, "odd.key");
        // factors that disagree on the rank
        let mut torn = lora(4, 4, 2);
        if let Some(Adapter::Lora(p)) = &mut torn.weight {
            p.up = Tensor::new(vec![4, 3], vec![0.0; 12]).unwrap();
        }
        says(file(vec![("layers.0.attention.out", torn)]), "rank");
    }
}
