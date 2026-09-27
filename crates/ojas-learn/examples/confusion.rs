//! Class confusion of a detector against labelled frames: which class each labelled object is given.
//!
//! Detections at score ≥ `score` are matched to labelled boxes one to one, class-agnostic, greedily
//! by IoU (highest-scoring detection first, IoU ≥ `iou`). For every labelled class it prints how its
//! objects were called (a row of the confusion matrix, as % of that class), how many were missed,
//! and the detections of each class that matched no labelled object. Crowd / ignore entries are
//! skipped. Category names come from the labelled file; a detection category it does not list is
//! printed as `#<id>` (e.g. `person` of a 16-class model scored on a 14-class set).
//!
//! `confusion <labels.json> <dets.json> [score 0.4] [iou 0.5] [class name to show in full]`
use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = (a[0] + a[2]).min(b[0] + b[2]);
    let y1 = (a[1] + a[3]).min(b[1] + b[3]);
    let i = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)
}

fn bbox(v: &Value) -> [f64; 4] {
    let b: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    [b[0], b[1], b[2], b[3]]
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 3, "confusion <labels.json> <dets.json> [score 0.4] [iou 0.5] [class]");
    let score: f64 = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0.4);
    let min_iou: f64 = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0.5);
    let gt: Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let dets: Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    let names: BTreeMap<i64, String> = gt["categories"].as_array().unwrap().iter().map(|c| (c["id"].as_i64().unwrap(), c["name"].as_str().unwrap().to_string())).collect();
    let name = |c: i64| names.get(&c).cloned().unwrap_or_else(|| format!("#{c}"));
    let images: std::collections::HashSet<i64> = gt["images"].as_array().unwrap().iter().map(|i| i["id"].as_i64().unwrap()).collect();

    let mut g: HashMap<i64, Vec<([f64; 4], i64)>> = HashMap::new();
    for x in gt["annotations"].as_array().unwrap() {
        if x["iscrowd"].as_i64().unwrap_or(0) == 1 || x.get("ignore").is_some_and(|v| !v.is_null() && v != &Value::Bool(false) && v != &Value::from(0)) {
            continue;
        }
        g.entry(x["image_id"].as_i64().unwrap()).or_default().push((bbox(&x["bbox"]), x["category_id"].as_i64().unwrap()));
    }
    let mut d: HashMap<i64, Vec<([f64; 4], i64, f64)>> = HashMap::new();
    for x in dets.as_array().unwrap() {
        let s = x["score"].as_f64().unwrap_or(0.0);
        let id = x["image_id"].as_i64().unwrap();
        if s >= score && images.contains(&id) {
            d.entry(id).or_default().push((bbox(&x["bbox"]), x["category_id"].as_i64().unwrap(), s));
        }
    }

    // confusion[labelled][called], missed[labelled], unmatched[called]
    let mut conf: BTreeMap<i64, BTreeMap<i64, usize>> = BTreeMap::new();
    let mut missed: BTreeMap<i64, usize> = BTreeMap::new();
    let mut unmatched: BTreeMap<i64, usize> = BTreeMap::new();
    let empty_g = vec![];
    for id in &images {
        let gl = g.get(id).unwrap_or(&empty_g);
        let mut dl = d.remove(id).unwrap_or_default();
        dl.sort_by(|x, y| y.2.total_cmp(&x.2));
        let mut used = vec![false; gl.len()];
        for (b, c, _) in &dl {
            let best = gl.iter().enumerate().filter(|(j, _)| !used[*j]).map(|(j, (gb, _))| (j, iou(*b, *gb))).filter(|(_, v)| *v >= min_iou).max_by(|x, y| x.1.total_cmp(&y.1));
            match best {
                Some((j, _)) => {
                    used[j] = true;
                    *conf.entry(gl[j].1).or_default().entry(*c).or_default() += 1;
                }
                None => *unmatched.entry(*c).or_default() += 1,
            }
        }
        for (j, (_, c)) in gl.iter().enumerate() {
            if !used[j] {
                *missed.entry(*c).or_default() += 1;
            }
        }
    }

    println!("score ≥ {score}, IoU ≥ {min_iou}: how each labelled class was called (% of its labelled objects)\n");
    println!("{:<16} {:>6} {:>8} {:>7}  top confusions", "labelled", "n", "correct", "missed");
    for (&c, cn) in &names {
        let row = conf.get(&c).cloned().unwrap_or_default();
        let found: usize = row.values().sum();
        let n = found + missed.get(&c).copied().unwrap_or(0);
        if n == 0 {
            continue;
        }
        let pct = |k: usize| 100.0 * k as f64 / n as f64;
        let mut wrong: Vec<(i64, usize)> = row.iter().filter(|(k, _)| **k != c).map(|(k, v)| (*k, *v)).collect();
        wrong.sort_by(|x, y| y.1.cmp(&x.1));
        let top: Vec<String> = wrong.iter().take(3).map(|(k, v)| format!("{} {:.1}%", name(*k), pct(*v))).collect();
        println!("{:<16} {:>6} {:>7.1}% {:>6.1}%  {}", cn, n, pct(row.get(&c).copied().unwrap_or(0)), pct(missed.get(&c).copied().unwrap_or(0)), top.join(", "));
    }
    if let Some(show) = a.get(5) {
        if let Some((&c, _)) = names.iter().find(|(_, n)| n.as_str() == show) {
            println!("\n{show} in full:");
            let row = conf.get(&c).cloned().unwrap_or_default();
            let n: usize = row.values().sum::<usize>() + missed.get(&c).copied().unwrap_or(0);
            let mut all: Vec<(i64, usize)> = row.into_iter().collect();
            all.sort_by(|x, y| y.1.cmp(&x.1));
            for (k, v) in all {
                println!("  called {:<16} {:>5}  {:>5.1}%", name(k), v, 100.0 * v as f64 / n.max(1) as f64);
            }
            println!("  missed                  {:>5}  {:>5.1}%", missed.get(&c).copied().unwrap_or(0), 100.0 * missed.get(&c).copied().unwrap_or(0) as f64 / n.max(1) as f64);
        }
    }
    println!("\ndetections that matched no labelled object, by called class:");
    let line: Vec<String> = unmatched.iter().map(|(k, v)| format!("{} {v}", name(*k))).collect();
    println!("  {}", line.join(", "));
    Ok(())
}
