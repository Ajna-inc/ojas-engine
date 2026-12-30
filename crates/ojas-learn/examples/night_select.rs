//! Night round 6: choose frames of the unused Gujarat night footage (`grid26` + `tiers_night`).
//!
//! The recorder clock is not the scene clock (a looping VOD, gaps, and many cameras burn in no clock
//! at all), so leakage is guarded by recorder time and frame index, and as a last net by picture:
//!   * no frame within `GAP` s (default 120) of a test frame of the same camera folder, in either store;
//!   * no frame within `INDEX` (default 30) positions of a test frame in the camera's utc-sorted list;
//!   * no frame whose 32x32 luma signature is within 0.012 (the sampler's "same scene" threshold) of
//!     a test frame of the same camera folder (a replay of the same moment at another recorder time);
//!   * none within `MIN_S` (default 4) s of a frame of an earlier training round (r4), or of each other.
//!
//! `night_select cands <out_dir>`            -> candidates.json (COCO image list, every frame that passes, 4 s thinned)
//! `night_select pick <out_dir> <n> <low.dets.json>` -> frames.json (n frames), picked.tsv (per camera)
//!   Weights: `plan.tsv` of grid_r4 gives the names and drops the cameras it dropped; per-camera weight
//!   WEIGHTS="name=w,..." (default 1; the weakest night people views get 2). Half of a camera's quota is
//!   spread evenly in time, half goes to the frames with most low-score people (0.15..0.4) in `low.dets.json`
//!   (class 15 of the production model; the file is the `dump_detections.py` output at score floor 0.1).
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

const ROOT: &str = "/media/vinay/Seagate Bac/dev-cache/gujarat-dataset";

#[derive(Clone)]
struct F {
    uuid: String,
    store: &'static str,
    utc: i64,
    path: String,
}

fn rd(p: &str) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap()
}
fn uuid_of(path: &str) -> String {
    std::path::Path::new(path).parent().and_then(|p| p.file_name()).unwrap().to_string_lossy().to_string()
}
fn sig(path: &str) -> anyhow::Result<Vec<f32>> {
    let im = image::open(path)?.to_luma8();
    let (w, h) = im.dimensions();
    let mut s = vec![0f32; 1024];
    for y in 0..32u32 {
        for x in 0..32u32 {
            let (x0, x1, y0, y1) = (x * w / 32, (x + 1) * w / 32, y * h / 32, (y + 1) * h / 32);
            let mut t = 0u64;
            for yy in (y0..y1).step_by(4) {
                for xx in (x0..x1).step_by(4) {
                    t += im.get_pixel(xx, yy)[0] as u64;
                }
            }
            let n = ((y1 - y0 + 3) / 4 * ((x1 - x0 + 3) / 4)) as f32;
            s[(y * 32 + x) as usize] = t as f32 / n / 255.0;
        }
    }
    Ok(s)
}
fn sdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
}
fn names() -> HashMap<String, (String, i64)> {
    let mut m = HashMap::new();
    for l in std::fs::read_to_string(format!("{ROOT}/grid_r4/plan.tsv")).unwrap().lines() {
        if l.starts_with('#') {
            continue;
        }
        let c: Vec<&str> = l.split('\t').collect();
        if c.len() >= 3 {
            m.insert(c[0].to_string(), (c[1].to_string(), c[2].parse().unwrap_or(0)));
        }
    }
    m
}
fn load_frames() -> Vec<F> {
    let mut v = vec![];
    for (store, d) in [("grid26", "grid26"), ("tiers_night", "tiers_night")] {
        for l in std::fs::read_to_string(format!("{ROOT}/{d}/frames.jsonl")).unwrap().lines() {
            let j: Value = serde_json::from_str(l).unwrap();
            let path = j["path"].as_str().unwrap().to_string();
            v.push(F { uuid: uuid_of(&path), store, utc: j["utc_ms"].as_i64().unwrap(), path });
        }
    }
    v
}
/// (folder, utc_ms, path) of every test frame: the night test set, both day sets, review gold, person gold.
fn test_frames() -> Vec<(String, i64, String)> {
    let mut v = vec![];
    for f in ["gujarat_train/test_night.json", "gujarat_train/test_day.json", "gujarat_train/test_day_new.json", "labels/gold_frames.json", "person_r0/gold_frames.json", "grid_r4/test_frames.json", "review_gold/reviewed_gold.json", "morning5/test_frames.json"] {
        let j = rd(&format!("{ROOT}/{f}"));
        for im in j["images"].as_array().unwrap() {
            let p = im["source"].as_str().or(im["file_name"].as_str()).unwrap().to_string();
            let p = if p.starts_with('/') { p } else { format!("{ROOT}/{p}") };
            v.push((uuid_of(&p), im["utc_ms"].as_i64().unwrap_or(0), p));
        }
    }
    v.sort();
    v.dedup();
    v
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 3, "night_select cands|pick <out_dir> ...");
    let out = &a[2];
    std::fs::create_dir_all(out)?;
    let env_i = |k: &str, d: i64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (gap, idx, min_s) = (env_i("GAP", 120) * 1000, env_i("INDEX", 30) as usize, env_i("MIN_S", 4) * 1000);
    let r4_s = env_i("R4_S", 4) * 1000;
    let nm = names();
    match a[1].as_str() {
        "cands" => {
            let frames = load_frames();
            let tests = test_frames();
            let train: Vec<(String, i64)> = rd(&format!("{ROOT}/grid_r4/round_frames.json"))["images"].as_array().unwrap().iter().map(|im| (uuid_of(im["file_name"].as_str().unwrap()), im["utc_ms"].as_i64().unwrap())).collect();
            let mut by: BTreeMap<String, Vec<&F>> = BTreeMap::new();
            for f in &frames {
                by.entry(f.uuid.clone()).or_default().push(f);
            }
            let mut cands: Vec<Value> = vec![];
            let mut stats = String::new();
            let mut id = 6_000_000i64;
            for (u, mut fs) in by {
                let (name, cap) = nm.get(&u).cloned().unwrap_or((u.clone(), 0));
                fs.sort_by_key(|f| (f.utc, f.store));
                let tut: Vec<i64> = tests.iter().filter(|t| t.0 == u).map(|t| t.1).collect();
                let tpaths: HashSet<&str> = tests.iter().filter(|t| t.0 == u).map(|t| t.2.as_str()).collect();
                let tidx: Vec<usize> = fs.iter().enumerate().filter(|(_, f)| tpaths.contains(f.path.as_str())).map(|(i, _)| i).collect();
                let trut: Vec<i64> = train.iter().filter(|t| t.0 == u).map(|t| t.1).collect();
                let tsig: Vec<Vec<f32>> = tests.iter().filter(|t| t.0 == u).filter_map(|t| sig(&t.2).ok()).collect();
                let (mut n_gap, mut n_idx, mut n_sig, mut n_tr, mut n_thin, mut kept) = (0, 0, 0, 0, 0, 0);
                let mut last = -1_000_000_000_000_000i64;
                for (i, f) in fs.iter().enumerate() {
                    if cap == 0 {
                        break;
                    }
                    if tut.iter().any(|t| (t - f.utc).abs() < gap) {
                        n_gap += 1;
                        continue;
                    }
                    if tidx.iter().any(|&t| t.abs_diff(i) <= idx) {
                        n_idx += 1;
                        continue;
                    }
                    if trut.iter().any(|t| (t - f.utc).abs() < r4_s) {
                        n_tr += 1;
                        continue;
                    }
                    if f.utc - last < min_s {
                        n_thin += 1;
                        continue;
                    }
                    if !tsig.is_empty() {
                        let s = sig(&f.path)?;
                        if tsig.iter().any(|t| sdiff(t, &s) < 0.012) {
                            n_sig += 1;
                            continue;
                        }
                    }
                    last = f.utc;
                    kept += 1;
                    cands.push(json!({"id": id, "file_name": f.path, "camera": name, "uuid": u, "store": f.store, "utc_ms": f.utc, "width": 1920, "height": 1080}));
                    id += 1;
                }
                stats += &format!("{name:<24} frames {:>5} tests {:>3} | drop: <120s {n_gap:>4} idx {n_idx:>4} same-picture {n_sig:>3} near r4 {n_tr:>4} <4s {n_thin:>5} | kept {kept:>5}{}\n", fs.len(), tut.len(), if cap == 0 { "  (plan.tsv cap 0: not used)" } else { "" });
            }
            print!("{stats}");
            std::fs::write(format!("{out}/candidates.txt"), &stats)?;
            let cats = rd(&format!("{ROOT}/grid_r4/round_frames.json"))["categories"].clone();
            println!("{} candidates", cands.len());
            std::fs::write(format!("{out}/candidates.json"), serde_json::to_string(&json!({"images": cands, "categories": cats, "annotations": []}))?)?;
        }
        "pick" => {
            let n: usize = a[3].parse()?;
            let c = rd(&format!("{out}/candidates.json"));
            let dets = rd(&a[4]);
            // low-score person count per image (production class 15, 0.15 <= score < 0.4)
            let mut low: HashMap<i64, f64> = HashMap::new();
            for d in dets.as_array().unwrap() {
                let s = d["score"].as_f64().unwrap_or(0.0);
                if d["category_id"].as_i64() == Some(15) && (0.15..0.4).contains(&s) {
                    *low.entry(d["image_id"].as_i64().unwrap()).or_default() += 1.0;
                }
            }
            let mut w: HashMap<String, f64> = HashMap::new();
            let def = "visat-teen-rasta-night=2,janpath-t=2,chimanbhai-night=2,visat-t-p2-rlvd=1.5,st-bus-depot=1.5,suvidhapark-p3-rlvd=1.5,rambaugh-ptz-night=1.5,cn-vidyalaya-p2-rlvd=1.5,madhuram-bypass-day=0.3,one-center-day=0.3,ir-empty-road=0.2,toll-plaza-lane9=0.5";
            for kv in std::env::var("WEIGHTS").unwrap_or(def.to_string()).split(',') {
                if let Some((k, v)) = kv.split_once('=') {
                    w.insert(k.to_string(), v.parse()?);
                }
            }
            let mut by: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
            for im in c["images"].as_array().unwrap() {
                by.entry(im["camera"].as_str().unwrap().to_string()).or_default().push(im);
            }
            // water-filling of n over cameras by weight, each capped by what it has
            let mut quota: BTreeMap<String, usize> = BTreeMap::new();
            let mut left = n as f64;
            let mut open: Vec<String> = by.keys().cloned().collect();
            while left > 0.5 && !open.is_empty() {
                let tw: f64 = open.iter().map(|k| w.get(k).copied().unwrap_or(1.0)).sum();
                let mut full = vec![];
                for k in &open {
                    let share = left * w.get(k).copied().unwrap_or(1.0) / tw;
                    let room = (by[k].len() - quota.get(k).copied().unwrap_or(0)) as f64;
                    if share >= room {
                        full.push(k.clone());
                    }
                }
                if full.is_empty() {
                    for k in &open {
                        let share = left * w.get(k).copied().unwrap_or(1.0) / tw;
                        *quota.entry(k.clone()).or_default() += share.floor() as usize;
                    }
                    break;
                }
                for k in &full {
                    let room = by[k].len() - quota.get(k).copied().unwrap_or(0);
                    *quota.entry(k.clone()).or_default() += room;
                    left -= room as f64;
                    open.retain(|x| x != k);
                }
            }
            let mut picked: Vec<Value> = vec![];
            let mut tsv = String::from("camera\tavailable\tquota\tpicked\tlow_person_frames\n");
            for (cam, mut ims) in by {
                ims.sort_by_key(|im| im["utc_ms"].as_i64().unwrap());
                let q = quota.get(&cam).copied().unwrap_or(0).min(ims.len());
                let even = q / 2;
                let mut chosen: HashSet<usize> = HashSet::new();
                for i in 0..even {
                    chosen.insert((((i as f64 + 0.5) * ims.len() as f64 / even.max(1) as f64) as usize).min(ims.len() - 1));
                }
                let mut rank: Vec<usize> = (0..ims.len()).filter(|i| !chosen.contains(i)).collect();
                rank.sort_by(|&x, &y| low.get(&ims[y]["id"].as_i64().unwrap()).copied().unwrap_or(0.0).partial_cmp(&low.get(&ims[x]["id"].as_i64().unwrap()).copied().unwrap_or(0.0)).unwrap().then(x.cmp(&y)));
                let mut r = rank.into_iter();
                // top by low-person count, then fill any remainder evenly
                while chosen.len() < q {
                    match r.next() {
                        Some(i) => {
                            chosen.insert(i);
                        }
                        None => break,
                    }
                }
                let nl = chosen.iter().filter(|&&i| low.get(&ims[i]["id"].as_i64().unwrap()).copied().unwrap_or(0.0) > 0.0).count();
                tsv += &format!("{cam}\t{}\t{q}\t{}\t{nl}\n", ims.len(), chosen.len());
                picked.extend(chosen.into_iter().map(|i| ims[i].clone()));
            }
            picked.sort_by_key(|im| im["id"].as_i64().unwrap());
            print!("{tsv}");
            println!("{} frames", picked.len());
            std::fs::write(format!("{out}/picked.tsv"), &tsv)?;
            std::fs::write(format!("{out}/frames.json"), serde_json::to_string(&json!({"images": picked, "categories": c["categories"], "annotations": []}))?)?;
        }
        _ => anyhow::bail!("cands|pick"),
    }
    Ok(())
}
