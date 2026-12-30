//! The text encoders of several files on the host against the reference implementation, `SD3ClipModel`, `SDXLClipModel`
//! and `SD1ClipModel` on the files `scripts/textenc_set_reference.py` writes (`OJAS_TE_SET_REF`). The forward passes are
//! slow: build with `--release`.

use std::collections::HashMap;

use ojas_diffusion::rel_l2;
use ojas_diffusion::textenc::set::{compose, HostSet, Parts, Prompts, Recipe};
use ojas_formats::safetensors::SafeTensors;
use ojas_tokenize::ClipTokenizer;

fn windows(v: &serde_json::Value) -> Vec<Vec<(u32, f32)>> {
    v.as_array().unwrap().iter().map(|w| w.as_array().unwrap().iter().map(|t| (t[0].as_u64().unwrap() as u32, t[1].as_f64().unwrap() as f32)).collect()).collect()
}

#[test]
#[ignore = "needs OJAS_TE_SET_REF"]
fn sets_match_comfyui() {
    let Ok(dir) = std::env::var("OJAS_TE_SET_REF") else { return };
    let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
    let golden = SafeTensors::open(&format!("{dir}/golden.safetensors")).unwrap();
    let merges = format!("{dir}/merges.txt");
    let tokenizer = ClipTokenizer::open(&merges).unwrap();
    let mut sets: HashMap<String, HostSet> = HashMap::new();
    let mut wrong = Vec::new();
    for case in &cases {
        let name = case["case"].as_str().unwrap();
        // the encoders inside a checkpoint are the card's to read (`ojas-cuda textset`)
        if name.starts_with("ckpt-") {
            continue;
        }
        let recipe = Recipe::from_name(case["recipe"].as_str().unwrap()).unwrap();
        let files: Vec<String> = case["files"].as_array().unwrap().iter().map(|f| format!("{dir}/{}.safetensors", f.as_str().unwrap())).collect();
        let key = format!("{}:{}", recipe.name(), files.join(","));
        if !sets.contains_key(&key) {
            let refs: Vec<&str> = files.iter().map(String::as_str).collect();
            sets.insert(key.clone(), HostSet::open(recipe, &refs, Some(&merges), Some(&format!("{dir}/spiece.model"))).unwrap());
        }
        let set = sets.get_mut(&key).unwrap();
        // CLIP's tokens, with their weights
        for (tower, pad, tokens) in [("l", 49407, &case["l_tokens"]), ("g", 0, &case["g_tokens"])] {
            if tokens.as_array().map_or(true, |t| t.is_empty()) {
                continue;
            }
            let p = case["prompts"][if tower == "l" { "l" } else { "g" }].as_str().unwrap();
            // the nodes follow the shorter prompt with windows of an empty one
            let (stock, ours) = (windows(tokens), tokenizer.prompt(p, pad).unwrap());
            if stock.len() < ours.len() || stock[..ours.len()] != ours[..] {
                wrong.push(format!("{name}: {tower} tokens differ from the reference pipeline's"));
            }
        }
        let pr = &case["prompts"];
        let out = compose(recipe, set as &mut dyn Parts, &Prompts { l: pr["l"].as_str().unwrap(), g: pr["g"].as_str().unwrap(), t5: pr["t5"].as_str().unwrap() }).unwrap();
        let shape: Vec<usize> = case["rows"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        if (out.rows, out.width) != (shape[0], shape[1]) || out.pooled.len() != case["pooled"].as_u64().unwrap() as usize {
            wrong.push(format!("{name}: {} rows of {}, pooled {}; the reference pipeline {shape:?}", out.rows, out.width, out.pooled.len()));
            continue;
        }
        let (rows, pooled) = (rel_l2(&out.data, &golden.f32(&format!("{name}.rows")).unwrap()), rel_l2(&out.pooled, &golden.f32(&format!("{name}.pooled")).unwrap()));
        eprintln!("{name}: rows rel-L2 {rows:.2e}, pooled {pooled:.2e}");
        if rows > 2e-4 || pooled > 2e-4 {
            wrong.push(format!("{name}: rows {rows}, pooled {pooled}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
