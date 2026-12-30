//! Prompt graphs: validation, ordering, the cache and execution.
//!
//! A prompt is `{node_id: {class_type, inputs: {name: literal | [node_id, output_index]}}}`.
//! Execution walks back from the output nodes (depth first, inputs in order), so a node runs
//! after everything it reads. A node's cache key is a hash of its class, its literals and the keys
//! of its inputs, so an unchanged subgraph is not run again (and a changed seed re-runs only what
//! is downstream of it).

use crate::nodes::{Ctx, Env, Inputs, NodeOut, Spec};
use crate::value::Value;
use anyhow::Result;
use serde_json::{json, Map, Value as Json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub struct Cached {
    pub values: Vec<Value>,
    pub ui: Option<Json>,
}

#[derive(Default)]
pub struct Cache {
    pub entries: HashMap<String, Arc<Cached>>,
}

pub struct Validated {
    pub outputs: Vec<String>,
    pub node_errors: Json,
}

pub struct Rejection {
    pub error: Json,
    pub node_errors: Json,
}

fn is_link(v: &Json) -> Option<(&str, usize)> {
    let a = v.as_array()?;
    if a.len() == 2 {
        if let (Some(id), Some(i)) = (a[0].as_str(), a[1].as_u64()) {
            return Some((id, i as usize));
        }
    }
    None
}

fn input_specs(def: &Json) -> Vec<(String, Json, bool)> {
    let mut v = vec![];
    for (sec, req) in [("required", true), ("optional", false)] {
        if let Some(m) = def["input"][sec].as_object() {
            let order: Vec<&str> = def["input_order"][sec].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
            for k in order {
                if let Some(spec) = m.get(k) {
                    v.push((k.to_string(), spec.clone(), req));
                }
            }
        }
    }
    v
}

fn node_err(kind: &str, message: &str, details: &str, extra: Json) -> Json {
    json!({"type": kind, "message": message, "details": details, "extra_info": extra})
}

/// Checks the prompt like the reference server does: unknown classes are a hard error; each output
/// node's subgraph is checked for missing inputs, out-of-range values, unknown choices and
/// mismatched link types. Outputs whose subgraph is invalid are dropped when others are valid.
pub fn validate(prompt: &Json, reg: &BTreeMap<&'static str, Spec>, env: &Env) -> Result<Validated, Rejection> {
    let Some(nodes) = prompt.as_object() else {
        return Err(Rejection { error: node_err("invalid_prompt", "Cannot execute because the prompt is not an object", "", json!({})), node_errors: json!({}) });
    };
    for (id, n) in nodes {
        let class = n.get("class_type").and_then(|c| c.as_str()).unwrap_or("");
        if !reg.contains_key(class) {
            return Err(Rejection {
                error: node_err("missing_node_type", &format!("Node '{class}' not found. The custom node may not be installed."), &format!("Node ID '#{id}'"), json!({"node_id": id, "class_type": class, "node_title": class})),
                node_errors: json!({}),
            });
        }
    }
    let defs: HashMap<&str, Json> = reg.iter().map(|(k, s)| (*k, (s.def)(env))).collect();
    let outputs: Vec<String> = nodes.iter().filter(|(_, n)| defs[n["class_type"].as_str().unwrap()]["output_node"].as_bool() == Some(true)).map(|(k, _)| k.clone()).collect();
    let mut outputs = outputs;
    outputs.sort_by_key(|k| k.parse::<u64>().unwrap_or(u64::MAX));
    if outputs.is_empty() {
        return Err(Rejection {
            error: node_err("prompt_no_outputs", "Prompt has no outputs", "", json!({})),
            node_errors: json!({}),
        });
    }
    let mut node_errors = Map::new();
    let mut good = vec![];
    for out in &outputs {
        let mut errs: Map<String, Json> = Map::new();
        let mut seen = HashSet::new();
        check_node(out, nodes, &defs, reg, &mut errs, &mut seen, out);
        if errs.is_empty() {
            good.push(out.clone());
        } else {
            for (k, v) in errs {
                node_errors.insert(k, v);
            }
        }
    }
    if good.is_empty() {
        return Err(Rejection { error: node_err("prompt_outputs_failed_validation", "Prompt outputs failed validation", "", json!({})), node_errors: Json::Object(node_errors) });
    }
    Ok(Validated { outputs: good, node_errors: Json::Object(node_errors) })
}

fn check_node(id: &str, nodes: &Map<String, Json>, defs: &HashMap<&str, Json>, reg: &BTreeMap<&'static str, Spec>, errs: &mut Map<String, Json>, seen: &mut HashSet<String>, output: &str) {
    if !seen.insert(id.to_string()) {
        return;
    }
    let Some(n) = nodes.get(id) else { return };
    let class = n["class_type"].as_str().unwrap_or("");
    let Some(def) = defs.get(class) else { return };
    let inputs = n.get("inputs").and_then(|i| i.as_object()).cloned().unwrap_or_default();
    let mut errors = vec![];
    for (name, spec, required) in input_specs(def) {
        let ty = &spec[0];
        // a growing input or a dynamic choice arrives as `name.sub` keys; the match-type socket is `name` itself
        let grows = inputs.keys().any(|k| k.starts_with(&format!("{name}.")));
        let Some(v) = inputs.get(&name) else {
            if required && !grows {
                errors.push(node_err("required_input_missing", "Required input is missing", &name, json!({"input_name": name})));
            }
            continue;
        };
        if let Some((up, idx)) = is_link(v) {
            let Some(un) = nodes.get(up) else {
                errors.push(node_err("bad_linked_input", "Bad linked input, must be a length-2 list of [node_id, slot_index]", &name, json!({"input_name": name, "linked_node": up})));
                continue;
            };
            let uclass = un["class_type"].as_str().unwrap_or("");
            let outs = defs.get(uclass).map(|d| d["output"].as_array().cloned().unwrap_or_default()).unwrap_or_default();
            let got = outs.get(idx).and_then(|o| o.as_str()).unwrap_or("");
            if let Some(want) = ty.as_str() {
                let any = |t: &str| matches!(t, "*" | "COMFY_MATCHTYPE_V3" | "COMFY_AUTOGROW_V3" | "COMFY_DYNAMICCOMBO_V3");
                // a socket may take several types at once ("FLOAT,INT")
                if !any(want) && got != want && !any(got) && !want.split(',').any(|w| w == got) {
                    errors.push(node_err("return_type_mismatch", "Return type mismatch between linked nodes", &name, json!({"input_name": name, "received_type": got, "linked_node": up, "required_type": want})));
                    continue;
                }
            }
            check_node(up, nodes, defs, reg, errs, seen, output);
            if errs.contains_key(up) {
                // the error is reported on the upstream node; this one depends on it
                continue;
            }
            continue;
        }
        let opts = spec.get(1).cloned().unwrap_or(json!({}));
        match ty {
            Json::Array(list) => {
                if !list.iter().any(|o| o == v) {
                    let shown: Vec<String> = list.iter().take(20).map(|o| o.as_str().map(String::from).unwrap_or(o.to_string())).collect();
                    errors.push(node_err("value_not_in_list", &format!("Value not in list: {name}: '{}' not in [{}]", v.as_str().unwrap_or(&v.to_string()), shown.join(", ")), "", json!({"input_name": name, "input_config": spec, "received_value": v})));
                }
            }
            Json::String(t) if t == "INT" || t == "FLOAT" => {
                let Some(x) = v.as_f64() else {
                    errors.push(node_err("invalid_input_type", &format!("Failed to convert an input value to a {t} value"), &name, json!({"input_name": name, "received_value": v})));
                    continue;
                };
                if let Some(min) = opts["min"].as_f64() {
                    if x < min {
                        errors.push(node_err("value_smaller_than_min", &format!("Value {x} smaller than min of {min}: {name}"), "", json!({"input_name": name, "input_config": spec, "received_value": v})));
                    }
                }
                if let Some(max) = opts["max"].as_f64() {
                    if x > max {
                        errors.push(node_err("value_bigger_than_max", &format!("Value {x} bigger than max of {max}: {name}"), "", json!({"input_name": name, "input_config": spec, "received_value": v})));
                    }
                }
            }
            Json::String(t) if t == "STRING" && !v.is_string() => {
                errors.push(node_err("invalid_input_type", "Failed to convert an input value to a STRING value", &name, json!({"input_name": name, "received_value": v})));
            }
            _ => {}
        }
    }
    if !errors.is_empty() {
        errs.insert(id.to_string(), json!({"errors": errors, "dependent_outputs": [output], "class_type": class}));
    }
}

pub struct Run<'a> {
    pub reg: &'a BTreeMap<&'static str, Spec>,
    pub env: &'a Env,
    pub engine: &'a dyn crate::engine::Engine,
    pub prompt: &'a Json,
    pub extra: &'a Json,
    pub prompt_id: &'a str,
    pub interrupted: &'a AtomicBool,
    pub emit: &'a dyn Fn(&str, Json),
    /// Sends a binary WebSocket frame to the client that queued the prompt.
    pub emit_bin: &'a dyn Fn(Vec<u8>),
}

pub enum Outcome {
    Success { outputs: Map<String, Json> },
    Failed { node: String, class: String, message: String, interrupted: bool, executed: Vec<String> },
}

fn signature(id: &str, nodes: &Map<String, Json>, reg: &BTreeMap<&'static str, Spec>, env: &Env, memo: &mut HashMap<String, String>) -> String {
    if let Some(s) = memo.get(id) {
        return s.clone();
    }
    let n = &nodes[id];
    let class = n["class_type"].as_str().unwrap_or("");
    let mut h = Sha256::new();
    h.update(class.as_bytes());
    let inputs: BTreeMap<String, Json> = n["inputs"].as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
    if let Some(stamp) = reg.get(class).and_then(|s| s.stamp) {
        let map: HashMap<String, Json> = inputs.clone().into_iter().collect();
        h.update(stamp(env, &map).as_bytes());
    }
    for (k, v) in &inputs {
        h.update(k.as_bytes());
        if let Some((up, idx)) = is_link(v) {
            if nodes.contains_key(up) {
                h.update(b"L");
                h.update(signature(up, nodes, reg, env, memo).as_bytes());
                h.update(idx.to_le_bytes());
                continue;
            }
        }
        h.update(b"V");
        h.update(v.to_string().as_bytes());
    }
    let s = format!("{:x}", h.finalize());
    memo.insert(id.to_string(), s.clone());
    s
}

/// Runs the output nodes `outputs`. Entries of `cache` that this prompt did not touch are dropped
/// afterwards, so the cache holds what the latest prompt needed (and its models stay loaded).
pub fn run(r: &Run, outputs: &[String], cache: &mut Cache) -> Outcome {
    let nodes = r.prompt.as_object().unwrap();
    let mut memo = HashMap::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut order: Vec<String> = vec![];
    let mut cached_ids: Vec<String> = vec![];
    let mut visited = HashSet::new();
    fn visit(id: &str, nodes: &Map<String, Json>, r: &Run, memo: &mut HashMap<String, String>, cache: &Cache, visited: &mut HashSet<String>, order: &mut Vec<String>, cached: &mut Vec<String>, used: &mut HashSet<String>) {
        if !visited.insert(id.to_string()) {
            return;
        }
        let sig = signature(id, nodes, r.reg, r.env, memo);
        used.insert(sig.clone());
        if cache.entries.contains_key(&sig) {
            // the walk stops here, but what this node was made from stays cached too
            mark_used(id, nodes, r, memo, used);
            cached.push(id.to_string());
            return;
        }
        if let Some(inputs) = nodes[id]["inputs"].as_object() {
            for v in inputs.values() {
                if let Some((up, _)) = is_link(v) {
                    if nodes.contains_key(up) {
                        visit(up, nodes, r, memo, cache, visited, order, cached, used);
                    }
                }
            }
        }
        order.push(id.to_string());
    }
    fn mark_used(id: &str, nodes: &Map<String, Json>, r: &Run, memo: &mut HashMap<String, String>, used: &mut HashSet<String>) {
        used.insert(signature(id, nodes, r.reg, r.env, memo));
        if let Some(inputs) = nodes[id]["inputs"].as_object() {
            for v in inputs.values() {
                if let Some((up, _)) = is_link(v) {
                    if nodes.contains_key(up) {
                        mark_used(up, nodes, r, memo, used);
                    }
                }
            }
        }
    }
    for o in outputs {
        visit(o, nodes, r, &mut memo, cache, &mut visited, &mut order, &mut cached_ids, &mut used);
    }
    let mut sorted_cached = cached_ids.clone();
    sorted_cached.sort_by_key(|k| k.parse::<u64>().unwrap_or(u64::MAX));
    (r.emit)("execution_cached", json!({"nodes": sorted_cached, "prompt_id": r.prompt_id, "timestamp": crate::now_ms()}));

    let clips: std::cell::RefCell<Vec<Arc<crate::value::Clip>>> = Default::default();
    let release_text = || {
        for c in clips.borrow().iter() {
            c.handle.lock().unwrap().take();
        }
    };
    let mut outs = Map::new();
    let mut finished: Vec<String> = vec![];
    let mut state = Map::new();
    let progress_state = |state: &Map<String, Json>| (r.emit)("progress_state", json!({"prompt_id": r.prompt_id, "nodes": state}));
    let node_state = |id: &str, value: f64, max: f64, st: &str| {
        json!({"value": value, "max": max, "state": st, "node_id": id, "prompt_id": r.prompt_id, "display_node_id": id, "parent_node_id": null, "real_node_id": id})
    };
    // cached output nodes still report their output
    for id in &cached_ids {
        let sig = &memo[id];
        let c = &cache.entries[sig];
        state.insert(id.clone(), node_state(id, 1.0, 1.0, "finished"));
        if let Some(ui) = &c.ui {
            outs.insert(id.clone(), ui.clone());
            (r.emit)("executed", json!({"node": id, "display_node": id, "output": ui, "prompt_id": r.prompt_id}));
        }
    }
    if !cached_ids.is_empty() {
        progress_state(&state);
    }
    for id in &order {
        let class = nodes[id]["class_type"].as_str().unwrap_or("").to_string();
        state.insert(id.clone(), node_state(id, 0.0, 1.0, "running"));
        progress_state(&state);
        (r.emit)("executing", json!({"node": id, "display_node": id, "prompt_id": r.prompt_id}));
        let spec = &r.reg[class.as_str()];
        // resolve inputs
        let mut inputs: HashMap<String, Value> = HashMap::new();
        let ins = nodes[id]["inputs"].as_object().cloned().unwrap_or_default();
        for (k, v) in &ins {
            if let Some((up, idx)) = is_link(v) {
                if nodes.contains_key(up) {
                    let usig = &memo[up];
                    match cache.entries.get(usig).and_then(|c| c.values.get(idx)) {
                        Some(val) => {
                            inputs.insert(k.clone(), val.clone());
                        }
                        None => return Outcome::Failed { node: id.clone(), class, message: format!("the output {idx} of node {up} is not available"), interrupted: false, executed: finished },
                    }
                    continue;
                }
            }
            if let Some(val) = Value::from_json(v) {
                inputs.insert(k.clone(), val);
            }
        }
        let progress = |value: u64, max: u64| {
            (r.emit)("progress", json!({"value": value, "max": max, "prompt_id": r.prompt_id, "node": id}));
        };
        // binary frames: type 4 is a preview picture with the node it belongs to, type 3 a line of text
        let preview = |jpeg: &[u8]| {
            let meta = json!({"node_id": id, "display_node_id": id, "parent_node_id": null, "real_node_id": id, "prompt_id": r.prompt_id, "image_type": "image/jpeg"}).to_string();
            let mut f = Vec::with_capacity(8 + meta.len() + jpeg.len());
            f.extend_from_slice(&4u32.to_be_bytes());
            f.extend_from_slice(&(meta.len() as u32).to_be_bytes());
            f.extend_from_slice(meta.as_bytes());
            f.extend_from_slice(jpeg);
            (r.emit_bin)(f);
        };
        let text = |t: &str| {
            let mut f = Vec::with_capacity(8 + id.len() + t.len());
            f.extend_from_slice(&3u32.to_be_bytes());
            f.extend_from_slice(&(id.len() as u32).to_be_bytes());
            f.extend_from_slice(id.as_bytes());
            f.extend_from_slice(t.as_bytes());
            (r.emit_bin)(f);
        };
        let ctx = Ctx { engine: r.engine, env: r.env, prompt_id: r.prompt_id, node_id: id, prompt: r.prompt, extra: r.extra, interrupted: r.interrupted, progress: &progress, release_text: &release_text, preview: &preview, text: &text };
        let result: Result<NodeOut> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (spec.run)(&ctx, &Inputs(inputs)))).unwrap_or_else(|_| Err(anyhow::anyhow!("the node panicked")));
        match result {
            Ok(out) => {
                if let Some(ui) = &out.ui {
                    outs.insert(id.clone(), ui.clone());
                    (r.emit)("executed", json!({"node": id, "display_node": id, "output": ui, "prompt_id": r.prompt_id}));
                }
                for v in &out.values {
                    if let Value::Clip(c) = v {
                        clips.borrow_mut().push(c.clone());
                    }
                }
                state.insert(id.clone(), node_state(id, 1.0, 1.0, "finished"));
                progress_state(&state);
                cache.entries.insert(memo[id].clone(), Arc::new(Cached { values: out.values, ui: out.ui }));
                finished.push(id.clone());
            }
            Err(e) => {
                let message = format!("{e:#}");
                let interrupted = message == "interrupted";
                cache.entries.retain(|k, _| used.contains(k));
                return Outcome::Failed { node: id.clone(), class, message, interrupted, executed: finished };
            }
        }
    }
    cache.entries.retain(|k, _| used.contains(k));
    Outcome::Success { outputs: outs }
}
