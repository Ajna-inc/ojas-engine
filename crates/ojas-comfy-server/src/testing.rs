//! Running one node directly, for the tests: its inputs by name, no graph, the stand-in engine.

use crate::engine::Engine;
use crate::nodes::{registry, Ctx, Env, Inputs, NodeOut};
use crate::value::Value;
use anyhow::Result;
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

/// An environment over a scratch folder with model files `models/<folder>/<file>`.
pub fn env(dir: &std::path::Path, files: &[(&str, &str)]) -> Env {
    let mut models: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for (folder, file) in files {
        let d = dir.join("models").join(folder);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(file), b"x").unwrap();
        models.entry(folder.to_string()).or_default().push(d);
    }
    for sub in ["input", "output", "temp"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    Env { output: dir.join("output"), input: dir.join("input"), temp: dir.join("temp"), models }
}

pub struct Events {
    pub previews: std::sync::Mutex<Vec<Vec<u8>>>,
    pub texts: std::sync::Mutex<Vec<String>>,
    pub progress: std::sync::Mutex<Vec<(u64, u64)>>,
}

impl Events {
    pub fn new() -> Events {
        Events { previews: Default::default(), texts: Default::default(), progress: Default::default() }
    }
}

pub fn run_node(engine: &dyn Engine, env: &Env, ev: &Events, class: &str, inputs: Vec<(&str, Value)>) -> Result<NodeOut> {
    let reg = registry();
    let spec = reg.get(class).unwrap_or_else(|| panic!("no node {class}"));
    let interrupted = AtomicBool::new(false);
    let prompt = json!({});
    let progress = |v: u64, m: u64| ev.progress.lock().unwrap().push((v, m));
    let release = || {};
    let preview = |b: &[u8]| ev.previews.lock().unwrap().push(b.to_vec());
    let text = |t: &str| ev.texts.lock().unwrap().push(t.to_string());
    let ctx = Ctx { engine, env, prompt_id: "p", node_id: "1", prompt: &prompt, extra: &prompt, interrupted: &interrupted, progress: &progress, release_text: &release, preview: &preview, text: &text };
    (spec.run)(&ctx, &Inputs(inputs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()))
}
