//! Precision / recall / F1 of one detector group against a labelled COCO set at a sweep of score
//! thresholds, per set (file_name folder), per camera, with 95 % bootstrap intervals (frames are
//! resampled, so the correlation inside a frame is kept), and a random sample of the boxes that a
//! lower threshold adds, as contact sheets for review by eye.
//!
//! `threshold_sweep <labels.json> <dets.json> <person|vehicle|vehicle-strict> [lo 0.20 hi 0.50 step 0.05]
//!                  [sample <set> <band_lo> <band_hi> <n> <seed> <out_prefix> <image_root> [fp-only]]`
//! `fp-only` samples only boxes that match no label (to see how many of them are real, unlabelled people).
//!
//! Matching: detections of the group at >= threshold, highest score first, each takes the unmatched
//! label of the group with the best IoU >= 0.5 (one to one). `vehicle` ignores the class (any of the 14
//! vehicle classes matches); `vehicle-strict` needs the same class. A detection with no label that lies
//! >= 50 % inside an `iscrowd` (unsure / ignore) region of the group is neither right nor wrong.
//! Recall `R60` counts only labels >= 60 px tall.
use std::collections::{BTreeMap, HashMap};

use image::{imageops, Rgb, RgbImage};
use serde_json::Value;

type B = [f64; 4];

fn iou(a: B, b: B) -> f64 {
    let (ix, iy) = (inter_w(a, b), inter_h(a, b));
    let i = ix * iy;
    i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)
}
fn inter_w(a: B, b: B) -> f64 { ((a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0])).max(0.0) }
fn inter_h(a: B, b: B) -> f64 { ((a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1])).max(0.0) }
fn bbox(v: &Value) -> B {
    let b: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    [b[0], b[1], b[2], b[3]]
}

#[derive(Default, Clone, Copy)]
struct C { tp: f64, fp: f64, fneg: f64, tp60: f64, n60: f64 }
impl C {
    fn add(&mut self, o: &C) { self.tp += o.tp; self.fp += o.fp; self.fneg += o.fneg; self.tp60 += o.tp60; self.n60 += o.n60; }
    fn p(&self) -> f64 { 100.0 * self.tp / (self.tp + self.fp).max(1.0) }
    fn r(&self) -> f64 { 100.0 * self.tp / (self.tp + self.fneg).max(1.0) }
    fn r60(&self) -> f64 { 100.0 * self.tp60 / self.n60.max(1.0) }
    fn f1(&self) -> f64 { let (p, r) = (self.p(), self.r()); if p + r == 0.0 { 0.0 } else { 2.0 * p * r / (p + r) } }
}

struct Det { s: f64, c: i64, b: B }
struct Frame { set: String, cam: String, file: String, src: Option<String>, gt: Vec<(i64, B)>, crowd: Vec<B>, dets: Vec<Det> }

/// Matching of one frame at one threshold. Returns the counts and, per detection (score-sorted order of
/// `f.dets` restricted to >= thr), whether it is a true positive, a false positive or ignored (None).
fn match_frame(f: &Frame, thr: f64, strict: bool) -> (C, Vec<(usize, Option<bool>)>) {
    let mut used = vec![false; f.gt.len()];
    let mut c = C::default();
    let mut st = vec![];
    for (di, d) in f.dets.iter().enumerate() {
        if d.s < thr { break; } // dets are sorted by score, descending
        let mut best: Option<(usize, f64)> = None;
        for (k, (gc, gb)) in f.gt.iter().enumerate() {
            if used[k] || (strict && *gc != d.c) { continue; }
            let v = iou(d.b, *gb);
            if v >= 0.5 && best.map_or(true, |(_, bv)| v > bv) { best = Some((k, v)); }
        }
        if let Some((k, _)) = best { used[k] = true; c.tp += 1.0; st.push((di, Some(true))); }
        else if f.crowd.iter().any(|cb| inter_w(d.b, *cb) * inter_h(d.b, *cb) >= 0.5 * d.b[2] * d.b[3]) { st.push((di, None)); }
        else { c.fp += 1.0; st.push((di, Some(false))); }
    }
    for (k, (_, gb)) in f.gt.iter().enumerate() {
        if !used[k] { c.fneg += 1.0; }
        if gb[3] >= 60.0 { c.n60 += 1.0; if used[k] { c.tp60 += 1.0; } }
    }
    (c, st)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

fn pct(v: &mut Vec<f64>, q: f64) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q).round() as usize] }

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 4, "threshold_sweep <labels.json> <dets.json> <person|vehicle|vehicle-strict> [lo hi step] [sample ...]");
    let mode = a[3].as_str();
    let strict = mode == "vehicle-strict";
    let in_group = |c: i64| if mode == "person" { c == 15 } else { (1..=14).contains(&c) };
    let (lo, hi, step): (f64, f64, f64) = (
        a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.20),
        a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.50),
        a.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.05),
    );
    let thrs: Vec<f64> = (0..).map(|i| lo + step * i as f64).take_while(|t| *t <= hi + 1e-9).collect();
    let gt: Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let dets: Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    let mut frames: BTreeMap<i64, Frame> = BTreeMap::new();
    for i in gt["images"].as_array().unwrap() {
        let f = i["file_name"].as_str().unwrap().to_string();
        frames.insert(i["id"].as_i64().unwrap(), Frame {
            set: f.split('/').next().unwrap().to_string(), cam: i["camera"].as_str().unwrap_or("?").to_string(),
            src: i["source"].as_str().map(|s| s.to_string()), file: f, gt: vec![], crowd: vec![], dets: vec![] });
    }
    for an in gt["annotations"].as_array().unwrap() {
        let c = an["category_id"].as_i64().unwrap();
        if !in_group(c) { continue; }
        let f = frames.get_mut(&an["image_id"].as_i64().unwrap()).unwrap();
        if an["iscrowd"].as_i64().unwrap_or(0) == 1 { f.crowd.push(bbox(&an["bbox"])) } else { f.gt.push((c, bbox(&an["bbox"]))) }
    }
    for d in dets.as_array().unwrap() {
        let c = d["category_id"].as_i64().unwrap();
        if !in_group(c) { continue; }
        if let Some(f) = frames.get_mut(&d["image_id"].as_i64().unwrap()) { f.dets.push(Det { s: d["score"].as_f64().unwrap(), c, b: bbox(&d["bbox"]) }); }
    }
    for f in frames.values_mut() { f.dets.sort_by(|x, y| y.s.partial_cmp(&x.s).unwrap()); }

    // per frame, per threshold counts
    let ids: Vec<i64> = frames.keys().cloned().collect();
    let counts: HashMap<i64, Vec<C>> = ids.iter().map(|id| (*id, thrs.iter().map(|t| match_frame(&frames[id], *t, strict).0).collect())).collect();
    let sets: Vec<String> = { let mut s: Vec<String> = frames.values().map(|f| f.set.clone()).collect(); s.sort(); s.dedup(); s };
    println!("group {mode}, IoU >= 0.5, {} frames, labels in group {}\n", frames.len(), frames.values().map(|f| f.gt.len()).sum::<usize>());

    let mut rng = Rng(0x9E3779B97F4A7C15);
    println!("set            thr    P % [95 % CI]        R % [95 % CI]        R60 %    F1 %     TP     FP     FN");
    for s in &sets {
        let fid: Vec<i64> = ids.iter().filter(|i| &frames[*i].set == s).cloned().collect();
        for (ti, t) in thrs.iter().enumerate() {
            let mut tot = C::default();
            for id in &fid { tot.add(&counts[id][ti]); }
            let (mut ps, mut rs) = (vec![], vec![]);
            for _ in 0..1000 {
                let mut c = C::default();
                for _ in 0..fid.len() { c.add(&counts[&fid[rng.below(fid.len())]][ti]); }
                ps.push(c.p()); rs.push(c.r());
            }
            println!("{s:<14} {t:.2}  {:5.1} [{:4.1},{:4.1}]   {:5.1} [{:4.1},{:4.1}]   {:5.1}   {:5.1}  {:6.0} {:6.0} {:6.0}",
                tot.p(), pct(&mut ps.clone(), 0.025), pct(&mut ps, 0.975), tot.r(), pct(&mut rs.clone(), 0.025), pct(&mut rs, 0.975), tot.r60(), tot.f1(), tot.tp, tot.fp, tot.fneg);
        }
        println!();
    }
    // night - day precision difference per threshold (bootstrap, both sets resampled independently)
    if sets.len() > 1 {
        let (nset, dset) = ("test_night", "test_day");
        let nf: Vec<i64> = ids.iter().filter(|i| frames[*i].set == nset).cloned().collect();
        let df: Vec<i64> = ids.iter().filter(|i| frames[*i].set == dset).cloned().collect();
        if !nf.is_empty() && !df.is_empty() {
            println!("night precision at t minus day precision at 0.40 (points; bootstrap 95 % CI)");
            let t40 = thrs.iter().position(|t| (t - 0.40).abs() < 1e-9);
            if let Some(t40) = t40 {
                for (ti, t) in thrs.iter().enumerate() {
                    let agg = |fs: &Vec<i64>, ti: usize, rng: &mut Rng, boot: bool| { let mut c = C::default(); for k in 0..fs.len() { let id = if boot { fs[rng.below(fs.len())] } else { fs[k] }; c.add(&counts[&id][ti]); } c };
                    let d0 = agg(&nf, ti, &mut rng, false).p() - agg(&df, t40, &mut rng, false).p();
                    let mut v: Vec<f64> = (0..1000).map(|_| agg(&nf, ti, &mut rng, true).p() - agg(&df, t40, &mut rng, true).p()).collect();
                    println!("  {t:.2}: {d0:+5.1} [{:+5.1}, {:+5.1}]", pct(&mut v.clone(), 0.025), pct(&mut v, 0.975));
                }
                println!();
            }
        }
    }

    // per camera: P / R at four thresholds
    let pick: Vec<usize> = [0.25, 0.30, 0.35, 0.40].iter().filter_map(|x| thrs.iter().position(|t| (t - x).abs() < 1e-9)).collect();
    println!("by view (labels >= 30), P / R at {}", pick.iter().map(|i| format!("{:.2}", thrs[*i])).collect::<Vec<_>>().join(" | "));
    let mut cams: BTreeMap<(String, String), Vec<i64>> = BTreeMap::new();
    for id in &ids { cams.entry((frames[id].set.clone(), frames[id].cam.clone())).or_default().push(*id); }
    for ((s, cam), fid) in &cams {
        let mut per: Vec<C> = vec![C::default(); thrs.len()];
        for id in fid { for ti in 0..thrs.len() { per[ti].add(&counts[id][ti]); } }
        let n = per[0].tp + per[0].fneg;
        if n < 30.0 { continue; }
        println!("{s:<13} {cam:<26} frames {:>3} labels {:>4} | {}", fid.len(), n,
            pick.iter().map(|i| format!("{:5.1}/{:5.1}", per[*i].p(), per[*i].r())).collect::<Vec<_>>().join(" | "));
    }

    // sample of the boxes a lower threshold adds
    if let Some(p) = a.iter().position(|x| x == "sample") {
        let (set, blo, bhi): (&str, f64, f64) = (&a[p + 1], a[p + 2].parse()?, a[p + 3].parse()?);
        let (n, seed): (usize, u64) = (a[p + 4].parse()?, a[p + 5].parse()?);
        let (prefix, root) = (&a[p + 6], &a[p + 7]);
        let fp_only = a.iter().any(|x| x == "fp-only");
        let mut pool: Vec<(i64, usize, Option<bool>)> = vec![];
        for (id, f) in &frames {
            if f.set != set { continue; }
            let (_, st) = match_frame(f, blo, strict);
            for (di, s) in st { if f.dets[di].s < bhi && (!fp_only || s == Some(false)) { pool.push((*id, di, s)); } }
        }
        let band_tp = pool.iter().filter(|x| x.2 == Some(true)).count();
        let band_fp = pool.iter().filter(|x| x.2 == Some(false)).count();
        println!("\nband [{blo}, {bhi}) in {set}: {} boxes, {band_tp} match a label, {band_fp} do not, {} fall in an ignore region", pool.len(), pool.len() - band_tp - band_fp);
        let mut r = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) | 1);
        for i in (1..pool.len()).rev() { let j = r.below(i + 1); pool.swap(i, j); }
        pool.truncate(n);
        let (tw, th, cols, per_sheet) = (300u32, 400u32, 5u32, 20usize);
        let mut tsv = String::from("sheet\tcell\tgold\tscore\th_px\tcamera\tfile\n");
        for (si, chunk) in pool.chunks(per_sheet).enumerate() {
            let rows = (chunk.len() as u32 + cols - 1) / cols;
            let mut sheet = RgbImage::from_pixel(cols * tw, rows * th, Rgb([20, 20, 20]));
            for (k, (id, di, st)) in chunk.iter().enumerate() {
                let f = &frames[id];
                let b = f.dets[*di].b;
                let path = f.src.clone().unwrap_or_else(|| format!("{root}/{}", f.file));
                let im = match image::open(&path) { Ok(i) => i.to_rgb8(), Err(e) => { eprintln!("{path}: {e}"); continue } };
                let (cx, cy) = (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0);
                let half = (b[3].max(b[2]) * 1.8) / 2.0 + 24.0;
                let (x0, y0) = ((cx - half).max(0.0) as u32, (cy - half).max(0.0) as u32);
                let w = ((2.0 * half) as u32).min(im.width() - x0);
                let hh = ((2.0 * half) as u32).min(im.height() - y0);
                let mut crop = imageops::crop_imm(&im, x0, y0, w, hh).to_image();
                let (bx, by, bw, bh) = ((b[0] - x0 as f64) as i64, (b[1] - y0 as f64) as i64, b[2] as i64, b[3] as i64);
                for t in 0..2i64 {
                    for x in bx..bx + bw { for y in [by + t, by + bh - t] { if x >= 0 && y >= 0 && (x as u32) < crop.width() && (y as u32) < crop.height() { crop.put_pixel(x as u32, y as u32, Rgb([255, 255, 0])) } } }
                    for y in by..by + bh { for x in [bx + t, bx + bw - t] { if x >= 0 && y >= 0 && (x as u32) < crop.width() && (y as u32) < crop.height() { crop.put_pixel(x as u32, y as u32, Rgb([255, 255, 0])) } } }
                }
                for (_, g) in f.gt.iter() { // labelled boxes in green
                    let (gx, gy, gw, gh) = ((g[0] - x0 as f64) as i64, (g[1] - y0 as f64) as i64, g[2] as i64, g[3] as i64);
                    if gx + gw < 0 || gy + gh < 0 || gx > crop.width() as i64 || gy > crop.height() as i64 { continue; }
                    for x in gx..gx + gw { for y in [gy, gy + gh] { if x >= 0 && y >= 0 && (x as u32) < crop.width() && (y as u32) < crop.height() { crop.put_pixel(x as u32, y as u32, Rgb([0, 255, 0])) } } }
                    for y in gy..gy + gh { for x in [gx, gx + gw] { if x >= 0 && y >= 0 && (x as u32) < crop.width() && (y as u32) < crop.height() { crop.put_pixel(x as u32, y as u32, Rgb([0, 255, 0])) } } }
                }
                let r = imageops::resize(&crop, tw - 4, th - 4, imageops::FilterType::Triangle);
                imageops::replace(&mut sheet, &r, ((k as u32 % cols) * tw + 2) as i64, ((k as u32 / cols) * th + 2) as i64);
                tsv += &format!("{si}\t{k}\t{}\t{:.3}\t{:.0}\t{}\t{}\n", match st { Some(true) => "label", Some(false) => "none", None => "ignore" }, f.dets[*di].s, b[3], f.cam, f.file);
            }
            sheet.save(format!("{prefix}_{si}.jpg"))?;
        }
        std::fs::write(format!("{prefix}.tsv"), tsv)?;
        println!("sheets {prefix}_*.jpg (cell = row-major, 5 per row), key {prefix}.tsv (read it only after reviewing)");
    }
    Ok(())
}
