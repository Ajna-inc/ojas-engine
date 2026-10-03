//! Time leakage between a training json and test frames: for every test frame (`camera`, `utc_ms`), the
//! gap in seconds to the nearest training frame of the same camera name. Prints, per test set (the
//! first folder of `file_name`), the share of test frames with a training neighbour within 1, 10, 60,
//! 300 s and the minimum gap. Frames from different cameras never count (recorder loops aside).
//!
//! `leak_check <train.json> <test.json>`
use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() == 3, "leak_check <train.json> <test.json>");
    let tr: Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let te: Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    let cam = |i: &Value| -> String { i["camera"].as_str().unwrap_or("?").split('@').next().unwrap().to_string() };
    let mut by: HashMap<String, Vec<i64>> = HashMap::new();
    for i in tr["images"].as_array().unwrap() { if let Some(t) = i["utc_ms"].as_i64() { by.entry(cam(i)).or_default().push(t); } }
    for v in by.values_mut() { v.sort(); }
    let mut sets: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for i in te["images"].as_array().unwrap() {
        let t = i["utc_ms"].as_i64().unwrap();
        let gap = by.get(&cam(i)).map(|v| v.iter().map(|x| (x - t).abs()).min().unwrap() as f64 / 1000.0).unwrap_or(f64::INFINITY);
        sets.entry(i["file_name"].as_str().unwrap().split('/').next().unwrap().to_string()).or_default().push(gap);
    }
    for (s, g) in sets {
        let n = g.len() as f64;
        let w = |lim: f64| 100.0 * g.iter().filter(|x| **x <= lim).count() as f64 / n;
        println!("{s:<14} {:>4} frames  within 1s {:4.1}%  10s {:4.1}%  60s {:4.1}%  300s {:4.1}%  min gap {:.1}s", g.len(), w(1.0), w(10.0), w(60.0), w(300.0), g.iter().cloned().fold(f64::INFINITY, f64::min));
    }
    Ok(())
}
