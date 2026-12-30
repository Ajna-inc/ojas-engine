//! `Segmenter` on a random-weight YOLO11n-seg (`scripts/seg_reference.py` writes the export, the
//! reference-runtime outputs for two pictures and Ultralytics' own instance masks):
//!   * the raw head and prototype outputs agree with the reference runtime (relative L2),
//!   * the masks of 14 fixed anchors equal Ultralytics' `process_mask` (IoU).
//! `OJAS_SEG_TINY=<dir>` (skips without it); `OJAS_SEG_GPU=1` also runs the CUDA backend (hold the card lock).

use std::path::PathBuf;

use ojas_vision::{Device, DetectorCfg, Frame, Runtime, RuntimeCfg};

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut n, mut d) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        n += f64::from(x - y).powi(2);
        d += f64::from(*y).powi(2);
    }
    (n / d.max(1e-30)).sqrt()
}

fn floats(p: PathBuf) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn check(device: Device, tol_raw: f64, min_iou: f64) {
    let Some(dir) = std::env::var_os("OJAS_SEG_TINY").map(PathBuf::from) else { return };
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
    let rt = Runtime::new(RuntimeCfg { threads: None, device }).unwrap();
    let cfg = DetectorCfg { conf: 0.3, iou: 0.7, ..DetectorCfg::default() };
    let mut seg = rt.segmenter(dir.join("tiny-seg.onnx").to_str().unwrap(), cfg).unwrap();
    for name in ["sq", "wide"] {
        let m = &meta[name];
        let (w, h) = (m["w"].as_u64().unwrap() as usize, m["h"].as_u64().unwrap() as usize);
        let rgb = std::fs::read(dir.join(format!("{name}.rgb"))).unwrap();
        let frame = Frame::Rgb8 { w, h, data: &rgb };
        let (pred, proto, lb) = seg.forward(&frame).unwrap();
        let (e_pred, e_proto) = (floats(dir.join(format!("{name}.pred"))), floats(dir.join(format!("{name}.proto"))));
        let (r0, r1) = (rel_l2(&pred, &e_pred), rel_l2(&proto, &e_proto));
        println!("{device:?} {name}: head rel-L2 {r0:.2e}, prototypes rel-L2 {r1:.2e}, letterbox scale {} pad {},{}", lb.scale, lb.pad_x, lb.pad_y);
        assert!(r0 < tol_raw && r1 < tol_raw, "raw outputs differ: {r0} {r1}");
        let theirs = m["dets"].as_array().unwrap();
        let (nm, nc, anchors) = (m["shape1"][1].as_u64().unwrap() as usize, m["shape0"][1].as_u64().unwrap() as usize - 4 - m["shape1"][1].as_u64().unwrap() as usize, m["shape0"][2].as_u64().unwrap() as usize);
        let (mh, mw) = (m["shape1"][2].as_u64().unwrap() as usize, m["shape1"][3].as_u64().unwrap() as usize);
        let (mut found, mut worst, mut mean) = (0usize, 1.0f64, 0.0f64);
        for (i, t) in theirs.iter().enumerate() {
            let b: Vec<f32> = t["box_lb"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let det = ojas_vision::yolo::Detection { class: t["cls"].as_u64().unwrap() as u16, score: 1.0, x0: b[0], y0: b[1], x1: b[2], y1: b[3], keypoints: None };
            let o = ojas_vision::seg::instance(&pred, nc, nm, anchors, &proto, mh, mw, t["anchor"].as_u64().unwrap() as usize, det, &lb);
            found += 1;
            let tm = std::fs::read(dir.join(format!("{name}.mask{i}"))).unwrap();
            let (mut inter, mut uni) = (0usize, 0usize);
            for y in 0..h {
                for x in 0..w {
                    let t = tm[y * w + x] != 0;
                    let u = x >= o.x0 && x < o.x0 + o.w && y >= o.y0 && y < o.y0 + o.h && o.mask[(y - o.y0) * o.w + (x - o.x0)] != 0;
                    inter += usize::from(t && u);
                    uni += usize::from(t || u);
                }
            }
            let iou = if uni == 0 { 1.0 } else { inter as f64 / uni as f64 };
            worst = worst.min(iou);
            mean += iou;
        }
        println!("{device:?} {name}: {found} instance masks, IoU against Ultralytics mean {:.4} worst {:.4}", mean / found.max(1) as f64, worst);
        assert!(worst > min_iou, "a mask differs: IoU {worst}");
    }
}

#[test]
fn host_matches_reference() {
    check(Device::Cpu, 1e-4, 0.9);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs the card"]
fn card_matches_reference() {
    if std::env::var_os("OJAS_SEG_GPU").is_some() {
        check(Device::Cuda(0), 2e-2, 0.8);
    }
}
