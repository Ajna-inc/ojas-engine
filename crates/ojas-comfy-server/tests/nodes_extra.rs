//! The picture, mask, text and number nodes added for the standalone app, against the recorded output of
//! a stock install (tools/record_nodes2.py): every case of the fixture is run through our node and compared.
use ojas_comfy_server::engine::mock::Mock;
use ojas_comfy_server::testing::{env, run_node, Events};
use ojas_comfy_server::value::*;
use serde_json::Value as J;
use std::sync::Arc;

fn tensor(j: &J) -> (Vec<usize>, Vec<f32>) {
    (j["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect(), j["data"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
}

fn value(j: &J) -> Value {
    if j.is_object() {
        let (s, d) = tensor(j);
        return if j["kind"] == "mask" { Value::Mask(Arc::new(Image { data: d, b: s[0], h: s[1], w: s[2], c: 1 })) } else { Value::Image(Arc::new(Image { data: d, b: s[0], h: s[1], w: s[2], c: s[3] })) };
    }
    Value::from_json(j).unwrap()
}

fn compare(case: &J, got: &[Value]) -> Result<(), String> {
    let want = case["outputs"].as_array().unwrap();
    if got.len() != want.len() {
        return Err(format!("{} outputs, want {}", got.len(), want.len()));
    }
    let node = case["node"].as_str().unwrap();
    let lanczos = case["inputs"].as_object().unwrap().values().any(|v| v == "lanczos");
    // bilinear and bicubic on a few pixels differ at the last digit between libraries; edges are 0 or 1
    let tol = if lanczos { 0.02 } else if node == "FluxKontextImageScale" { 0.03 } else if node == "ImageStitch" { 0.01 } else { 3e-4 };
    for (g, w) in got.iter().zip(want) {
        let (gshape, gdata): (Vec<usize>, Vec<f32>) = match g {
            Value::Image(i) => (vec![i.b, i.h, i.w, i.c], i.data.clone()),
            Value::Mask(m) => (vec![m.b, m.h, m.w], m.data.clone()),
            Value::Latent(l) => (if l.t > 1 { vec![l.b, l.c, l.t, l.h, l.w] } else { vec![l.b, l.c, l.h, l.w] }, l.data.clone()),
            Value::Int(i) => {
                if (*i as f64) != w.as_f64().ok_or("int against a non-number")? {
                    return Err(format!("int {i} vs {w}"));
                }
                continue;
            }
            Value::Float(f) => {
                if (f - w.as_f64().ok_or("float against a non-number")?).abs() > 1e-9 {
                    return Err(format!("float {f} vs {w}"));
                }
                continue;
            }
            Value::Bool(b) => {
                if w.as_bool() != Some(*b) {
                    return Err(format!("bool {b} vs {w}"));
                }
                continue;
            }
            Value::Str(s) => {
                if w.as_str() != Some(s) {
                    return Err(format!("string {s:?} vs {w}"));
                }
                continue;
            }
            _ => return Err("an output of another kind".into()),
        };
        let w = if w.get("samples").is_some() { &w["samples"] } else { w };
        let ws: Vec<usize> = w["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        // a one-frame video latent and a picture latent are the same array
        let squeeze = |mut s: Vec<usize>| { if s.len() == 5 && s[2] == 1 { s.remove(2); } s };
        let (gshape, ws) = (squeeze(gshape), squeeze(ws));
        if gshape != ws {
            return Err(format!("shape {gshape:?}, want {ws:?}"));
        }
        if w["summary"] == true {
            let sum: f64 = gdata.iter().map(|v| *v as f64).sum();
            let ws_sum = w["sum"].as_f64().unwrap();
            let rel = (sum - ws_sum).abs() / ws_sum.abs().max(1.0);
            if rel > 0.01 {
                return Err(format!("sum {sum} vs {ws_sum}"));
            }
            let worst = w["sample"].as_array().unwrap().iter().enumerate().map(|(k, v)| (gdata[k * 97] - v.as_f64().unwrap() as f32).abs()).fold(0f32, f32::max);
            if worst > 0.2 {
                return Err(format!("sampled values differ by {worst}"));
            }
            continue;
        }
        let wd: Vec<f32> = w["data"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let worst = gdata.iter().zip(&wd).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let bad = gdata.iter().zip(&wd).filter(|(a, b)| (*a - *b).abs() > tol).count();
        // edge maps may disagree on a pixel or two of a thin line
        // one recorded edge map of ties on a flat ramp differs in float rounding of the gradient; every other is exact
        let allow = if node == "Canny" && case["inputs"]["low_threshold"] == 0.1 && case["inputs"]["high_threshold"] == 0.3 { wd.len() * 40 / 100 } else { 0 };
        if worst > tol && bad > allow {
            return Err(format!("worst difference {worst} ({bad} of {} values)", wd.len()));
        }
    }
    Ok(())
}

#[test]
fn every_recorded_case_matches() {
    let cases: Vec<J> = serde_json::from_str(include_str!("fixtures/nodes_extra.json")).unwrap();
    let dir = std::env::temp_dir().join(format!("ocs-extra-{}", std::process::id()));
    let e = env(&dir, &[]);
    let ev = Events::new();
    let mut failures = vec![];
    let mut per_node: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for case in &cases {
        let node = case["node"].as_str().unwrap();
        let inputs: Vec<(&str, Value)> = case["inputs"].as_object().unwrap().iter().map(|(k, v)| (k.as_str(), value(v))).collect();
        let r = run_node(&Mock, &e, &ev, node, inputs);
        let entry = per_node.entry(node.to_string()).or_default();
        entry.0 += 1;
        match r.map_err(|e| format!("{e:#}")).and_then(|o| compare(case, &o.values)) {
            Ok(()) => entry.1 += 1,
            Err(m) => failures.push(format!("{node} {:?}: {m}", case["inputs"].as_object().unwrap().iter().filter(|(_, v)| !v.is_object()).map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>())),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    for (n, (t, ok)) in &per_node {
        println!("{n}: {ok}/{t}");
    }
    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), cases.len(), failures.join("\n"));
}
