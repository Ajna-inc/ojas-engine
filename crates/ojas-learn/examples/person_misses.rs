//! Where a detector misses one category (default `person`, id 15) on a labelled COCO set: recall by
//! set (file_name folder), by object height, by view (camera), and what each miss lost to — a
//! detection of that category below the score threshold ("low"), a detection of another class on it,
//! or nothing. Optionally a contact sheet of the biggest misses of one set, labelled box in green.
//!
//! `person_misses <labels.json> <dets.json> [score 0.4] [cat 15] [min_h 60] [sheet.jpg set image_root n 24]`
use std::collections::{BTreeMap, HashMap};

use image::{imageops, Rgb, RgbImage};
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

#[derive(Default, Clone)]
struct Tally { n: usize, hit: usize, low: usize, other: usize, none: usize }
impl Tally {
    fn pct(&self, x: usize) -> f64 { 100.0 * x as f64 / self.n.max(1) as f64 }
    fn row(&self) -> String { format!("{:>6}  recall {:5.1}%  | misses: low-score {:4.1}%  other class {:4.1}%  nothing {:4.1}%", self.n, self.pct(self.hit), self.pct(self.low), self.pct(self.other), self.pct(self.none)) }
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 3, "person_misses <labels.json> <dets.json> [score 0.4] [cat 15] [min_h 60] [sheet.jpg set image_root n]");
    let score: f64 = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0.4);
    let cat: i64 = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(15);
    let min_h: f64 = a.get(5).map(|s| s.parse()).transpose()?.unwrap_or(60.0);
    let gt: Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let dets: Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    let mut imgs: HashMap<i64, (String, String, String)> = HashMap::new(); // id -> (set, camera, file)
    for i in gt["images"].as_array().unwrap() {
        let f = i["file_name"].as_str().unwrap().to_string();
        imgs.insert(i["id"].as_i64().unwrap(), (f.split('/').next().unwrap().to_string(), i["camera"].as_str().unwrap_or("?").to_string(), f));
    }
    let mut g: HashMap<i64, Vec<[f64; 4]>> = HashMap::new();
    for an in gt["annotations"].as_array().unwrap() {
        if an["category_id"].as_i64() == Some(cat) && an["iscrowd"].as_i64().unwrap_or(0) == 0 { g.entry(an["image_id"].as_i64().unwrap()).or_default().push(bbox(&an["bbox"])); }
    }
    let mut d: HashMap<i64, Vec<(f64, i64, [f64; 4])>> = HashMap::new();
    for x in dets.as_array().unwrap() { d.entry(x["image_id"].as_i64().unwrap()).or_default().push((x["score"].as_f64().unwrap(), x["category_id"].as_i64().unwrap(), bbox(&x["bbox"]))); }

    let bins = [(0.0, 30.0, "<30 px"), (30.0, 60.0, "30-60"), (60.0, 100.0, "60-100"), (100.0, 1e9, ">=100")];
    let mut by_set: BTreeMap<String, Tally> = BTreeMap::new();
    let mut by_set_bin: BTreeMap<(String, usize), Tally> = BTreeMap::new();
    let mut by_cam: BTreeMap<(String, String), Tally> = BTreeMap::new();
    let mut misses: Vec<(f64, String, [f64; 4], i64)> = vec![]; // height, set, box, image id
    let mut ids: Vec<i64> = g.keys().cloned().collect();
    ids.sort();
    for id in ids {
        let (set, cam, _) = &imgs[&id];
        let mut ds = d.get(&id).cloned().unwrap_or_default();
        ds.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        let mut used = vec![false; ds.len()];
        // greedy one-to-one: detections of the category at >= score first
        let mut gts = g[&id].clone();
        gts.sort_by(|x, y| (y[2] * y[3]).partial_cmp(&(x[2] * x[3])).unwrap());
        for b in gts {
            let mut best: Option<(usize, f64)> = None;
            for (k, (s, c, bb)) in ds.iter().enumerate() {
                if used[k] || *c != cat || *s < score { continue; }
                let v = iou(b, *bb);
                if v >= 0.5 && best.map_or(true, |(_, bv)| v > bv) { best = Some((k, v)); }
            }
            let h = b[3];
            let bi = bins.iter().position(|(lo, hi, _)| h >= *lo && h < *hi).unwrap();
            let mut t = Tally { n: 1, ..Default::default() };
            if let Some((k, _)) = best { used[k] = true; t.hit = 1; }
            else {
                let near: Vec<&(f64, i64, [f64; 4])> = ds.iter().filter(|(_, _, bb)| iou(b, *bb) >= 0.5).collect();
                if near.iter().any(|(s, c, _)| *c == cat && *s < score && *s >= 0.05) { t.low = 1 }
                else if near.iter().any(|(s, c, _)| *c != cat && *s >= score) { t.other = 1 }
                else { t.none = 1 }
                misses.push((h, set.clone(), b, id));
            }
            for tt in [by_set.entry(set.clone()).or_default(), by_set_bin.entry((set.clone(), bi)).or_default(), by_cam.entry((set.clone(), cam.clone())).or_default()] {
                tt.n += t.n; tt.hit += t.hit; tt.low += t.low; tt.other += t.other; tt.none += t.none;
            }
        }
    }
    println!("category {cat}, score >= {score}, IoU >= 0.5\n");
    for (s, t) in &by_set { println!("{s:<14} {}", t.row()); }
    println!("\nby height (box h, px)");
    for ((s, bi), t) in &by_set_bin { println!("{s:<14} {:<7} {}", bins[*bi].2, t.row()); }
    println!("\nby view, worst recall first, >= 40 people");
    let mut cams: Vec<_> = by_cam.iter().filter(|(_, t)| t.n >= 40).collect();
    cams.sort_by(|x, y| x.1.pct(x.1.hit).partial_cmp(&y.1.pct(y.1.hit)).unwrap());
    for ((s, c), t) in cams { println!("{s:<14} {c:<28} {}", t.row()); }

    if a.len() >= 9 {
        let (out, set, root, n) = (&a[6], &a[7], &a[8], a.get(9).map(|v| v.parse::<usize>().unwrap()).unwrap_or(24));
        let mut m: Vec<_> = misses.into_iter().filter(|m| &m.1 == set && m.0 >= min_h).collect();
        m.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        // spread over views: at most 2 per image
        let mut per: HashMap<i64, usize> = HashMap::new();
        m.retain(|x| { let c = per.entry(x.3).or_default(); *c += 1; *c <= 2 });
        let step = (m.len() / n.max(1)).max(1);
        let pick: Vec<_> = m.iter().step_by(step).take(n).collect();
        let (tw, th, cols) = (240u32, 320u32, 8u32);
        let rows = (pick.len() as u32 + cols - 1) / cols;
        let mut sheet = RgbImage::from_pixel(cols * tw, rows.max(1) * th, Rgb([20, 20, 20]));
        println!("\nsheet: {} of {} misses >= {min_h} px in {set}", pick.len(), m.len());
        for (k, (h, _, b, id)) in pick.iter().enumerate() {
            let f = &gt["images"].as_array().unwrap().iter().find(|i| i["id"].as_i64() == Some(*id)).unwrap()["source"];
            let path = f.as_str().map(|s| s.to_string()).unwrap_or_else(|| format!("{root}/{}", imgs[id].2));
            let im = match image::open(&path) { Ok(i) => i.to_rgb8(), Err(e) => { eprintln!("{path}: {e}"); continue } };
            let pad = 0.6;
            let (cx, cy) = (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0);
            let half = (b[3].max(b[2]) * (1.0 + pad)) / 2.0 + 20.0;
            let (x0, y0) = ((cx - half).max(0.0) as u32, (cy - half).max(0.0) as u32);
            let w = ((2.0 * half) as u32).min(im.width() - x0);
            let hh = ((2.0 * half) as u32).min(im.height() - y0);
            let mut crop = imageops::crop_imm(&im, x0, y0, w, hh).to_image();
            for t in 0..2u32 { // green box
                let (bx, by, bw, bh) = ((b[0] - x0 as f64) as i64, (b[1] - y0 as f64) as i64, b[2] as i64, b[3] as i64);
                for x in bx..bx + bw { for y in [by + t as i64, by + bh - t as i64] { if x >= 0 && y >= 0 && (x as u32) < crop.width() && (y as u32) < crop.height() { crop.put_pixel(x as u32, y as u32, Rgb([0, 255, 0])) } } }
                for y in by..by + bh { for x in [bx + t as i64, bx + bw - t as i64] { if x >= 0 && y >= 0 && (x as u32) < crop.width() && (y as u32) < crop.height() { crop.put_pixel(x as u32, y as u32, Rgb([0, 255, 0])) } } }
            }
            let r = imageops::resize(&crop, tw, th, imageops::FilterType::Triangle);
            imageops::replace(&mut sheet, &r, ((k as u32 % cols) * tw) as i64, ((k as u32 / cols) * th) as i64);
            println!("  cell {k:>2}: h {:>4.0}px  {}  {}", h, imgs[id].1, imgs[id].2);
        }
        sheet.save(out)?;
    }
    Ok(())
}
