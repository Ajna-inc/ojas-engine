//! Re-weight a COCO training set without touching any file or image: write a new json whose frames are
//! picked by rule (duplicates get new ids, same `file_name`, same boxes and `unlabelled_cats`).
//!
//! Frames are classed by `source` (Gujarat folder) or, without a Gujarat source, as replay (UVH / BMD).
//!   - `night`  : source under `grid26/` or `tiers_night/`; kept `NIGHT_KEEP`-th (default 1 = all); a frame
//!                of a view listed in `HARD_VIEWS` (comma list of `camera` names) is written `HARD_REPEAT` times.
//!   - `day`    : any other Gujarat frame; every `DAY_EVERY`-th kept (default 1).
//!   - `replay` : every `REPLAY_EVERY`-th kept (default 1).
//! Any kept frame that carries a box of a class in `RARE_CLASSES` (comma ids) is written `RARE_REPEAT`
//! times in total instead (if larger than its other repeat). Ids renumbered from 1.
//!
//! `coco_resample <in.json> <out.json>`
use std::collections::HashSet;

use serde_json::{json, Value};

fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
fn env_list(k: &str) -> Vec<String> { std::env::var(k).unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect() }

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() == 3, "coco_resample <in.json> <out.json>");
    let d: Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let (night_keep, day_every, replay_every) = (env_usize("NIGHT_KEEP", 1), env_usize("DAY_EVERY", 1), env_usize("REPLAY_EVERY", 1));
    let (hard_repeat, rare_repeat) = (env_usize("HARD_REPEAT", 1), env_usize("RARE_REPEAT", 1));
    let hard: HashSet<String> = env_list("HARD_VIEWS").into_iter().collect();
    let rare: HashSet<i64> = env_list("RARE_CLASSES").iter().map(|s| s.parse().unwrap()).collect();
    let mut with_rare: HashSet<i64> = HashSet::new();
    let mut boxes: std::collections::HashMap<i64, Vec<&Value>> = Default::default();
    for an in d["annotations"].as_array().unwrap() {
        let id = an["image_id"].as_i64().unwrap();
        if rare.contains(&an["category_id"].as_i64().unwrap()) { with_rare.insert(id); }
        boxes.entry(id).or_default().push(an);
    }
    let (mut n, mut cnt) = ([0usize; 3], [0usize; 3]); // seen / written for night, day, replay
    let (mut imgs, mut anns) = (vec![], vec![]);
    for im in d["images"].as_array().unwrap() {
        let src = im["source"].as_str().unwrap_or("");
        let gujarat = ["/day/", "/morning5/", "/grid26/", "/tiers_night/"].iter().any(|p| src.contains(p));
        let night = src.contains("/grid26/") || src.contains("/tiers_night/");
        let k = if night { 0 } else if gujarat { 1 } else { 2 };
        let every = [night_keep, day_every, replay_every][k];
        n[k] += 1;
        if (n[k] - 1) % every != 0 { continue; }
        let id = im["id"].as_i64().unwrap();
        let mut rep = 1;
        if night && hard.contains(im["camera"].as_str().unwrap_or("")) { rep = rep.max(hard_repeat); }
        if with_rare.contains(&id) && gujarat { rep = rep.max(rare_repeat); }
        for _ in 0..rep {
            let nid = imgs.len() as i64 + 1;
            let mut j = im.clone();
            j["id"] = json!(nid);
            imgs.push(j);
            for an in boxes.get(&id).into_iter().flatten() {
                let mut b = (*an).clone();
                b["id"] = json!(anns.len() as i64 + 1);
                b["image_id"] = json!(nid);
                anns.push(b);
            }
            cnt[k] += 1;
        }
    }
    let mut out = d.clone();
    out["images"] = json!(imgs);
    out["annotations"] = json!(anns);
    out["info"]["resample"] = json!({"night": [n[0], cnt[0]], "day": [n[1], cnt[1]], "replay": [n[2], cnt[2]]});
    std::fs::write(&a[2], serde_json::to_vec(&out)?)?;
    println!("night {} -> {}, day {} -> {}, replay {} -> {}; {} frames, {} boxes", n[0], cnt[0], n[1], cnt[1], n[2], cnt[2], imgs.len(), anns.len());
    Ok(())
}
