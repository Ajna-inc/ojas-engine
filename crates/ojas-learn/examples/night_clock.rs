//! Scene clock of the Gujarat grid frames: the burnt-in `DD-MM-YYYY  HH:MM:SS` overlay is the only
//! true scene time (the recorder's utc_ms is the time of recording a looping VOD, not of the scene).
//!
//! `night_clock crops <frames.jsonl> <out.jpg> [per_cam 1]`
//!     one row per camera: the top-left strip of `per_cam` frames, to find where the overlay is.
use image::{imageops, GenericImageView, Rgb, RgbImage};
use serde_json::Value;
use std::collections::BTreeMap;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 4, "night_clock crops <frames.jsonl> <out.jpg> [per_cam]");
    match a[1].as_str() {
        "crops" => {
            let per: usize = a.get(4).map(|v| v.parse().unwrap()).unwrap_or(1);
            let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for l in std::fs::read_to_string(&a[2])?.lines() {
                let v: Value = serde_json::from_str(l)?;
                by.entry(v["camera"].as_str().unwrap().to_string()).or_default().push(v["path"].as_str().unwrap().to_string());
            }
            let (w, h) = (960u32, 120u32);
            let mut sheet = RgbImage::from_pixel(w * per as u32, h * by.len() as u32, Rgb([0, 0, 0]));
            for (r, (cam, ps)) in by.iter().enumerate() {
                println!("{r:>2} {cam} {}", ps.len());
                for k in 0..per {
                    let img = image::open(&ps[(k * ps.len() / per).min(ps.len() - 1)])?.to_rgb8();
                    let c = img.view(0, 0, w.min(img.width()), h.min(img.height())).to_image();
                    imageops::overlay(&mut sheet, &c, (k as u32 * w) as i64, (r as u32 * h) as i64);
                }
            }
            sheet.save(&a[3])?;
        }
        _ => anyhow::bail!("unknown mode"),
    }
    Ok(())
}
