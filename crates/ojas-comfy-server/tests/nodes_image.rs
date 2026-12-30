//! Picture, mask and latent nodes against the recorded output of a stock install
//! (tools/record_nodes.py): every case of the fixture is run through our node and compared.
use ojas_comfy_server::engine::mock::Mock;
use ojas_comfy_server::testing::{env, run_node, Events};
use ojas_comfy_server::value::*;
use serde_json::Value as J;
use std::sync::Arc;

fn tensor(j: &J) -> (Vec<usize>, Vec<f32>) {
    (j["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect(), j["data"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
}

fn image_value(j: &J) -> Value {
    let (s, d) = tensor(j);
    Value::Image(Arc::new(Image { data: d, b: s[0], h: s[1], w: s[2], c: s[3] }))
}

/// A recorded input as one of our values.
fn value(node: &str, k: &str, j: &J) -> Value {
    if j.is_object() && j.get("samples").is_some() {
        let (s, d) = tensor(&j["samples"]);
        return Value::Latent(Arc::new(Latent::new(d, s[0], s[1], 1, s[2], s[3])));
    }
    if j.is_object() {
        let (s, d) = tensor(j);
        if k == "mask" {
            return Value::Mask(Arc::new(Image { data: d, b: s[0], h: s[1], w: s[2], c: 1 }));
        }
        return image_value(j);
    }
    let _ = node;
    Value::from_json(j).unwrap()
}

fn compare(case: &J, got: &[Value]) -> Result<(), String> {
    let want = case["outputs"].as_array().unwrap();
    if got.len() != want.len() {
        return Err(format!("{} outputs, want {}", got.len(), want.len()));
    }
    for (g, w) in got.iter().zip(want) {
        let (gshape, gdata): (Vec<usize>, Vec<f32>) = match g {
            Value::Image(i) => (vec![i.b, i.h, i.w, i.c], i.data.clone()),
            Value::Mask(m) => (vec![m.b, m.h, m.w], m.data.clone()),
            Value::Latent(l) => (if l.t > 1 { vec![l.b, l.c, l.t, l.h, l.w] } else { vec![l.b, l.c, l.h, l.w] }, l.data.clone()),
            Value::Int(i) => {
                if (*i as f64) != w.as_f64().unwrap() {
                    return Err(format!("int {i} vs {w}"));
                }
                continue;
            }
            _ => return Err("an output of another kind".into()),
        };
        let (ws, wd) = tensor(w);
        if gshape != ws {
            return Err(format!("shape {gshape:?}, want {ws:?}"));
        }
        let tol = if case["inputs"].get("upscale_method").map(|m| m == "lanczos").unwrap_or(false) { 0.015 } else { 2e-4 };
        let worst = gdata.iter().zip(&wd).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        if worst > tol {
            return Err(format!("worst difference {worst}"));
        }
    }
    Ok(())
}

#[test]
fn every_recorded_case_matches() {
    let cases: Vec<J> = serde_json::from_str(include_str!("fixtures/nodes_image.json")).unwrap();
    let dir = std::env::temp_dir().join(format!("ocs-img-{}", std::process::id()));
    let e = env(&dir, &[]);
    let ev = Events::new();
    let mut failures = vec![];
    let mut per_node: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for case in &cases {
        let node = case["node"].as_str().unwrap();
        let inputs: Vec<(&str, Value)> = case["inputs"].as_object().unwrap().iter().map(|(k, v)| (k.as_str(), value(node, k, v))).collect();
        let r = run_node(&Mock, &e, &ev, node, inputs);
        let entry = per_node.entry(node.to_string()).or_default();
        entry.0 += 1;
        match r.map_err(|e| format!("{e:#}")).and_then(|o| compare(case, &o.values)) {
            Ok(()) => entry.1 += 1,
            Err(m) => failures.push(format!("{node} {:?}: {m}", case["inputs"].as_object().unwrap().iter().filter(|(_, v)| !v.is_object()).collect::<Vec<_>>())),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    for (n, (t, ok)) in &per_node {
        println!("{n}: {ok}/{t}");
    }
    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), cases.len(), failures.join("\n"));
}
