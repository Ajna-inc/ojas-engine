//! Where the modules of an adapter file go in a model: every module is matched to a weight of
//! the model's file and its shape checked, before anything is sent to a device. A file that
//! does not fit as a whole is refused; an adapter that is applied in part is worse than none.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};

use crate::lora::{Adapter, LoraFile};
use crate::update;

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
    /// The two halves of the rows are the other way round under this name.
    pub swap: bool,
}

/// One module of an adapter file, and the rows of the weight it changes.
#[derive(Clone, Debug)]
pub struct Placed {
    pub weight: String,
    pub first: usize,
    pub rows: usize,
    pub adapter: Adapter,
    /// See [`Alias::swap`].
    pub swap: bool,
    /// DoRA's magnitudes, one a row or one a column.
    pub dora: Option<Vec<f32>>,
    pub by_row: bool,
}

/// Collects the other names of a model's weights; names of weights it does not have are left out.
struct Names<'s> {
    sites: &'s Sites,
    out: Vec<Alias>,
}

impl Names<'_> {
    /// `name` for `parts` of the `of` equal parts of the rows of `weight`, from part `first`.
    fn part(&mut self, name: String, weight: &str, (first, parts, of): (usize, usize, usize)) {
        if let Some(&(n, _)) = self.sites.get(weight) {
            let rows = n / of;
            self.out.push(Alias { name, weight: weight.to_string(), first: first * rows, rows: parts * rows, swap: false });
        }
    }
    fn whole(&mut self, name: String, weight: &str) {
        self.part(name, weight, (0, 1, 1));
    }
    fn thirds(&mut self, block: &str, names: [&str; 3], weight: &str) {
        for (i, name) in names.into_iter().enumerate() {
            self.part(format!("{block}.{name}"), weight, (i, 1, 3));
        }
    }
}

/// What stands between `before` and `after` in the names of the weights that have both.
fn between<'s>(sites: &'s Sites, before: &'s str, after: &'s str) -> impl Iterator<Item = &'s str> {
    sites.keys().filter_map(move |w| w.strip_prefix(before)?.strip_suffix(after))
}

/// Z-Image: the separate attention projections and the names of the reference library layout.
pub fn zimage_names(sites: &Sites) -> Vec<Alias> {
    let mut to = Names { sites, out: Vec::new() };
    for block in between(sites, "", ".attention.qkv") {
        let (qkv, out) = (format!("{block}.attention.qkv"), format!("{block}.attention.out"));
        match (sites.get(&qkv), sites.get(&out)) {
            // Lumina-Image 2: fewer key/value heads than query heads, so the three parts differ in size
            (Some(&(rows, _)), Some(&(_, query))) if rows != 3 * query && rows > query && (rows - query) % 2 == 0 => {
                let kv = (rows - query) / 2;
                for (name, first, size) in [("to_q", 0, query), ("to_k", query, kv), ("to_v", query + kv, kv)] {
                    to.out.push(Alias { name: format!("{block}.attention.{name}"), weight: qkv.clone(), first, rows: size, swap: false });
                }
            }
            _ => to.thirds(&format!("{block}.attention"), ["to_q", "to_k", "to_v"], &qkv),
        }
        to.whole(format!("{block}.attention.to_out.0"), &format!("{block}.attention.out"));
        to.whole(format!("{block}.attention.to_out"), &format!("{block}.attention.out"));
    }
    for part in ["final_layer.linear", "final_layer.adaLN_modulation.1", "x_embedder"] {
        let name = part.split_once('.').map_or(format!("all_{part}.2-1"), |(first, rest)| format!("all_{first}.2-1.{rest}"));
        to.whole(name, part);
    }
    to.out
}

/// FLUX.2: the names of the reference library layout.
pub fn flux2_names(sites: &Sites) -> Vec<Alias> {
    let mut to = Names { sites, out: Vec::new() };
    for i in between(sites, "double_blocks.", ".img_attn.qkv") {
        let (from, block) = (format!("transformer_blocks.{i}"), format!("double_blocks.{i}"));
        to.thirds(&from, ["attn.to_q", "attn.to_k", "attn.to_v"], &format!("{block}.img_attn.qkv"));
        to.thirds(&from, ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"], &format!("{block}.txt_attn.qkv"));
        for (name, weight) in [("attn.to_out.0", "img_attn.proj"), ("attn.to_out", "img_attn.proj"), ("attn.to_add_out", "txt_attn.proj")] {
            to.whole(format!("{from}.{name}"), &format!("{block}.{weight}"));
        }
        for (ff, mlp) in [("ff", "img_mlp"), ("ff_context", "txt_mlp")] {
            for (name, part) in [("linear_in", 0), ("net.0.proj", 0), ("linear_out", 2), ("net.2", 2)] {
                to.whole(format!("{from}.{ff}.{name}"), &format!("{block}.{mlp}.{part}"));
            }
        }
    }
    for i in between(sites, "single_blocks.", ".linear1") {
        let (from, block) = (format!("single_transformer_blocks.{i}"), format!("single_blocks.{i}"));
        let (joined, out) = (format!("{block}.linear1"), format!("{block}.linear2"));
        to.whole(format!("{from}.attn.to_qkv_mlp_proj"), &joined);
        for name in ["attn.to_out", "attn.to_out.0", "proj_out"] {
            to.whole(format!("{from}.{name}"), &out);
        }
        // the first rows of the joined weight are q, k and v, each as wide as the model
        let (rows, width) = sites[&joined];
        if rows >= 3 * width {
            let mut some = |name: String, first: usize, rows: usize| to.out.push(Alias { name, weight: joined.clone(), first, rows, swap: false });
            some(format!("{block}.linear1_qkv"), 0, 3 * width);
            for (at, name) in ["to_q", "to_k", "to_v"].into_iter().enumerate() {
                some(format!("{from}.attn.{name}"), at * width, width);
            }
        }
    }
    let ends = [
        ("x_embedder", "img_in"),
        ("context_embedder", "txt_in"),
        ("time_text_embed.timestep_embedder.linear_1", "time_in.in_layer"),
        ("time_text_embed.timestep_embedder.linear_2", "time_in.out_layer"),
        ("time_guidance_embed.timestep_embedder.linear_1", "time_in.in_layer"),
        ("time_guidance_embed.timestep_embedder.linear_2", "time_in.out_layer"),
        ("double_stream_modulation_img.linear", "double_stream_modulation_img.lin"),
        ("double_stream_modulation_txt.linear", "double_stream_modulation_txt.lin"),
        ("single_stream_modulation.linear", "single_stream_modulation.lin"),
        ("proj_out", "final_layer.linear"),
        ("norm_out.linear", "final_layer.adaLN_modulation.1"),
    ];
    for (name, weight) in ends {
        to.whole(name.to_string(), weight);
        if name == "norm_out.linear" {
            // that layout writes the scale before the shift
            to.out.iter_mut().filter(|a| a.name == name).for_each(|a| a.swap = true);
        }
    }
    to.out
}

/// FLUX.1: the names of the reference library layout (the file's own names and the flat spelling of them need no alias).
pub fn flux1_names(sites: &Sites) -> Vec<Alias> {
    let mut to = Names { sites, out: Vec::new() };
    for i in between(sites, "double_blocks.", ".img_attn.qkv") {
        let (from, block) = (format!("transformer_blocks.{i}"), format!("double_blocks.{i}"));
        to.thirds(&from, ["attn.to_q", "attn.to_k", "attn.to_v"], &format!("{block}.img_attn.qkv"));
        to.thirds(&from, ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"], &format!("{block}.txt_attn.qkv"));
        for (name, weight) in [("attn.to_out.0", "img_attn.proj"), ("attn.to_out", "img_attn.proj"), ("attn.to_add_out", "txt_attn.proj"), ("norm1.linear", "img_mod.lin"), ("norm1_context.linear", "txt_mod.lin")] {
            to.whole(format!("{from}.{name}"), &format!("{block}.{weight}"));
        }
        for (ff, mlp) in [("ff", "img_mlp"), ("ff_context", "txt_mlp")] {
            for (name, part) in [("net.0.proj", 0), ("net.2", 2)] {
                to.whole(format!("{from}.{ff}.{name}"), &format!("{block}.{mlp}.{part}"));
            }
        }
    }
    for i in between(sites, "single_blocks.", ".linear1") {
        let (from, block) = (format!("single_transformer_blocks.{i}"), format!("single_blocks.{i}"));
        let (joined, out) = (format!("{block}.linear1"), format!("{block}.linear2"));
        to.whole(format!("{from}.proj_out"), &out);
        to.whole(format!("{from}.norm.linear"), &format!("{block}.modulation.lin"));
        // linear1 holds q, k and v (each as wide as the model), then the feed-forward's first layer
        if let Some(&(rows, width)) = sites.get(&joined) {
            let mut some = |name: String, first: usize, rows: usize| to.out.push(Alias { name, weight: joined.clone(), first, rows, swap: false });
            for (at, name) in ["to_q", "to_k", "to_v"].into_iter().enumerate() {
                some(format!("{from}.attn.{name}"), at * width, width);
            }
            some(format!("{from}.proj_mlp"), 3 * width, rows - 3 * width);
        }
    }
    let ends = [
        ("x_embedder", "img_in"),
        ("context_embedder", "txt_in"),
        ("time_text_embed.timestep_embedder.linear_1", "time_in.in_layer"),
        ("time_text_embed.timestep_embedder.linear_2", "time_in.out_layer"),
        ("time_text_embed.guidance_embedder.linear_1", "guidance_in.in_layer"),
        ("time_text_embed.guidance_embedder.linear_2", "guidance_in.out_layer"),
        ("time_text_embed.text_embedder.linear_1", "vector_in.in_layer"),
        ("time_text_embed.text_embedder.linear_2", "vector_in.out_layer"),
        ("proj_out", "final_layer.linear"),
        ("norm_out.linear", "final_layer.adaLN_modulation.1"),
    ];
    for (name, weight) in ends {
        to.whole(name.to_string(), weight);
        if name == "norm_out.linear" {
            // that layout writes the scale before the shift
            to.out.iter_mut().filter(|a| a.name == name).for_each(|a| a.swap = true);
        }
    }
    to.out
}

/// Krea-2: the names of the reference library layout.
pub fn krea2_names(sites: &Sites) -> Vec<Alias> {
    let mut to = Names { sites, out: Vec::new() };
    for block in between(sites, "", ".attn.wq") {
        let from = match block.strip_prefix("txtfusion.") {
            Some(rest) => format!("text_fusion.{rest}"),
            None => format!("transformer_{block}"),
        };
        let parts = [("attn.to_q", "attn.wq"), ("attn.to_k", "attn.wk"), ("attn.to_v", "attn.wv"), ("attn.to_gate", "attn.gate"), ("attn.to_out.0", "attn.wo"), ("attn.to_out", "attn.wo"), ("ff.gate", "mlp.gate"), ("ff.up", "mlp.up"), ("ff.down", "mlp.down")];
        for (name, weight) in parts {
            to.whole(format!("{from}.{name}"), &format!("{block}.{weight}"));
        }
    }
    let ends = [
        ("img_in", "first"),
        ("time_embed.linear_1", "tmlp.0"),
        ("time_embed.linear_2", "tmlp.2"),
        ("time_mod_proj", "tproj.1"),
        ("txt_in.linear_1", "txtmlp.1"),
        ("txt_in.linear_2", "txtmlp.3"),
        ("text_fusion.projector", "txtfusion.projector"),
        ("final_layer.linear", "last.linear"),
    ];
    for (name, weight) in ends {
        to.whole(name.to_string(), weight);
    }
    to.out
}

/// Qwen-Image 2.1: the two halves of the feed-forward's joined weight.
pub fn qwen_image_names(sites: &Sites) -> Vec<Alias> {
    let mut to = Names { sites, out: Vec::new() };
    for block in between(sites, "", ".img_mlp.gate_up") {
        let weight = format!("{block}.img_mlp.gate_up");
        to.part(format!("{block}.img_mlp.gate_layer"), &weight, (0, 1, 2));
        to.part(format!("{block}.img_mlp.proj"), &weight, (1, 1, 2));
    }
    to.out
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
        let name = m.model_key.strip_suffix(".weight").unwrap_or(&m.model_key);
        let (weight, first, rows, swap) = match aliases.iter().find(|a| a.name == name) {
            Some(a) if !sites.contains_key(name) => (a.weight.as_str(), a.first, a.rows, a.swap),
            _ => (name, 0, sites[name].0, false),
        };
        let k = sites[weight].1;
        let (n, wide) = update::size(adapter).with_context(|| format!("{module} cannot be applied"))?;
        ensure!((n, wide) == (rows, k), "{module} is made for a {n}x{wide} weight, {name} is {rows}x{k}: the adapter is for another model");
        // like the reference pipeline: as many entries as rows in the first dimension is a magnitude a row
        let by_row = m.module.dora.as_ref().is_some_and(|d| d.shape.first() == Some(&rows));
        if let Some(d) = &m.module.dora {
            let want = if by_row { rows } else { k };
            ensure!(d.data.len() == want, "{module}: a dora_scale of {:?} for a {rows}x{k} weight", d.shape);
        }
        out.push(Placed { weight: weight.to_string(), first, rows, adapter: adapter.clone(), swap, dora: m.module.dora.as_ref().map(|d| d.data.clone()), by_row });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{LoraParts, Module, Tensor};

    fn lora(n: usize, k: usize, r: usize) -> Module {
        let t = |a, b| Tensor::new(vec![a, b], vec![0.5; a * b]).unwrap();
        Module { weight: Some(Adapter::Lora(LoraParts { up: t(n, r), down: t(r, k), mid: None, alpha: None, reshape: None })), ..Default::default() }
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
        let mut placed: Vec<_> = place(&f, &s, &zimage_names(&s)).unwrap().into_iter().map(|p| (p.weight, p.first, p.rows)).collect();
        placed.sort();
        let (qkv, out) = ("layers.0.attention.qkv".to_string(), "layers.0.attention.out".to_string());
        assert_eq!(placed, [(out, 0, 4), (qkv.clone(), 0, 12), (qkv.clone(), 4, 4), (qkv, 8, 4)]);
    }

    #[test]
    fn grouped_key_value_heads_split_the_joined_weight_unevenly() {
        // Lumina-Image 2: 24 query heads and 8 key/value heads of 96: 2304 + 768 + 768 rows
        let s: Sites = [("layers.0.attention.qkv".to_string(), (3840, 2304)), ("layers.0.attention.out".to_string(), (2304, 2304))].into();
        let mut parts: Vec<_> = zimage_names(&s).into_iter().filter(|a| a.weight.ends_with("qkv")).map(|a| (a.name, a.first, a.rows)).collect();
        parts.sort();
        assert_eq!(parts, [
            ("layers.0.attention.to_k".to_string(), 2304, 768),
            ("layers.0.attention.to_q".to_string(), 0, 2304),
            ("layers.0.attention.to_v".to_string(), 3072, 768),
        ]);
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
        let set = Module { weight: Some(Adapter::Set(Tensor::new(vec![4, 4], vec![0.0; 16]).unwrap())), ..Default::default() };
        says(file(vec![("layers.0.attention.out", set)]), "set_weight");
        let dora = Module { dora: Some(Tensor::new(vec![1, 3], vec![1.0; 3]).unwrap()), ..lora(4, 4, 1) };
        says(file(vec![("layers.0.attention.out", dora)]), "dora_scale");
        says(LoraFile { unused: vec!["odd.key".into()], ..file(vec![("layers.0.attention.out", lora(4, 4, 1))]) }, "odd.key");
        // factors that disagree on the rank
        let mut torn = lora(4, 4, 2);
        if let Some(Adapter::Lora(p)) = &mut torn.weight {
            p.up = Tensor::new(vec![4, 3], vec![0.0; 12]).unwrap();
        }
        says(file(vec![("layers.0.attention.out", torn)]), "rank");
    }
    #[test]
    fn the_reference_names_of_every_model() {
        let sites = |all: &[(&str, usize, usize)]| -> Sites { all.iter().map(|&(name, n, k)| (name.to_string(), (n, k))).collect() };
        let has = |aliases: &[Alias], name: &str, weight: &str, first: usize, rows: usize| {
            let a = aliases.iter().find(|a| a.name == name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!((a.weight.as_str(), a.first, a.rows, a.swap), (weight, first, rows, name == "norm_out.linear"), "{name}");
        };
        let s = sites(&[("double_blocks.3.img_attn.qkv", 12, 4), ("double_blocks.3.txt_attn.qkv", 12, 4), ("double_blocks.3.txt_mlp.2", 4, 12), ("single_blocks.0.linear1", 36, 4), ("single_blocks.0.linear2", 4, 16), ("final_layer.adaLN_modulation.1", 8, 4)]);
        let a = flux2_names(&s);
        has(&a, "transformer_blocks.3.attn.to_v", "double_blocks.3.img_attn.qkv", 8, 4);
        has(&a, "transformer_blocks.3.attn.add_k_proj", "double_blocks.3.txt_attn.qkv", 4, 4);
        has(&a, "transformer_blocks.3.ff_context.linear_out", "double_blocks.3.txt_mlp.2", 0, 4);
        has(&a, "single_transformer_blocks.0.attn.to_qkv_mlp_proj", "single_blocks.0.linear1", 0, 36);
        has(&a, "single_transformer_blocks.0.attn.to_k", "single_blocks.0.linear1", 4, 4);
        has(&a, "single_transformer_blocks.0.attn.to_out", "single_blocks.0.linear2", 0, 4);
        has(&a, "norm_out.linear", "final_layer.adaLN_modulation.1", 0, 8);
        assert!(a.iter().all(|a| a.name != "proj_out"), "a weight that is not there");
        let s = sites(&[("blocks.1.attn.wq", 4, 4), ("blocks.1.mlp.up", 12, 4), ("txtfusion.refiner_blocks.0.attn.wq", 4, 4), ("txtfusion.projector", 1, 12)]);
        let a = krea2_names(&s);
        has(&a, "transformer_blocks.1.ff.up", "blocks.1.mlp.up", 0, 12);
        has(&a, "text_fusion.refiner_blocks.0.attn.to_q", "txtfusion.refiner_blocks.0.attn.wq", 0, 4);
        has(&a, "text_fusion.projector", "txtfusion.projector", 0, 1);
        let a = qwen_image_names(&sites(&[("transformer_blocks.0.img_mlp.gate_up", 24, 4)]));
        has(&a, "transformer_blocks.0.img_mlp.proj", "transformer_blocks.0.img_mlp.gate_up", 12, 12);
        let a = zimage_names(&sites(&[("x_embedder", 4, 4), ("final_layer.linear", 4, 4)]));
        has(&a, "all_x_embedder.2-1", "x_embedder", 0, 4);
        has(&a, "all_final_layer.2-1.linear", "final_layer.linear", 0, 4);
    }

    #[test]
    fn flux1_reference_names_land_on_the_rows_of_the_joined_weights() {
        // a model 4 wide: linear1 holds q, k, v and the feed-forward's 16
        let s: Sites = [("single_blocks.0.linear1", (28, 4)), ("single_blocks.0.linear2", (4, 20)), ("double_blocks.1.img_attn.qkv", (12, 4)), ("double_blocks.1.txt_attn.qkv", (12, 4)), ("final_layer.linear", (8, 4))]
            .into_iter()
            .map(|(n, v)| (n.to_string(), v))
            .collect();
        let f = file(vec![
            ("transformer.single_transformer_blocks.0.attn.to_v", lora(4, 4, 1)),
            ("transformer.single_transformer_blocks.0.proj_mlp", lora(16, 4, 1)),
            ("transformer.single_transformer_blocks.0.proj_out", lora(4, 20, 1)),
            ("transformer.transformer_blocks.1.attn.to_k", lora(4, 4, 1)),
            ("transformer.transformer_blocks.1.attn.add_q_proj", lora(4, 4, 1)),
            ("lora_unet_double_blocks_1_img_attn_qkv", lora(12, 4, 1)),
            ("transformer.proj_out", lora(8, 4, 1)),
        ]);
        let mut placed: Vec<_> = place(&f, &s, &flux1_names(&s)).unwrap().into_iter().map(|p| (p.weight, p.first, p.rows)).collect();
        placed.sort();
        let w = |n: &str| n.to_string();
        assert_eq!(
            placed,
            [
                (w("double_blocks.1.img_attn.qkv"), 0, 12),
                (w("double_blocks.1.img_attn.qkv"), 4, 4),
                (w("double_blocks.1.txt_attn.qkv"), 0, 4),
                (w("final_layer.linear"), 0, 8),
                (w("single_blocks.0.linear1"), 8, 4),
                (w("single_blocks.0.linear1"), 12, 16),
                (w("single_blocks.0.linear2"), 0, 4),
            ]
        );
    }
}
