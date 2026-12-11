//! The combined person network (search, re-identification and pose heatmaps from one pass)
//! through the public `Model` API, CPU against the GPU, on a folder of person crops (jpg/png).
//! Prints the CPU-vs-GPU agreement (cosine of the two vectors, keypoint pixels) and ms per crop.
//!
//! `combined_check <combined.onnx> <crop dir> [crops 64]`   (`OJAS_GATE_DEVICE=cuda:0`)
use ojas_vision::model::{ModelKind, Output, TensorHead, TensorSpec};
use ojas_vision::pre::{OcrNorm, Window};
use ojas_vision::{Device, Frame, Runtime, RuntimeCfg};

fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
}

fn parts(o: &Output) -> (&[f32], &[f32], &[[f32; 3]]) {
    match o {
        Output::Multi(v) => match (&v[0], &v[1], &v[2]) {
            (Output::Vector(s), Output::Vector(r), Output::Keypoints(k)) => (s, r, k),
            _ => panic!("unexpected parts"),
        },
        _ => panic!("expected Multi"),
    }
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 3, "combined_check <combined.onnx> <crop dir> [crops]");
    let n: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(64);
    let mut files: Vec<_> = std::fs::read_dir(&a[2])?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("jpg" | "png"))).collect();
    files.sort();
    files.truncate(n);
    let crops: Vec<(usize, usize, Vec<u8>)> = files.iter().map(|f| image::open(f).map(|i| i.to_rgb8())).collect::<Result<Vec<_>, _>>()?.into_iter().map(|c| (c.width() as usize, c.height() as usize, c.into_raw())).collect();
    let frames: Vec<Frame> = crops.iter().map(|(w, h, d)| Frame::Rgb8 { w: *w, h: *h, data: d }).collect();
    let spec = TensorSpec { width: 224, height: 224, norm: OcrNorm::Signed, window: Window::Stretch, head: TensorHead::Combined { heat_h: 64, heat_w: 32 }, ..Default::default() };
    let gpu = match std::env::var("OJAS_GATE_DEVICE").unwrap_or_else(|_| "cuda:0".into()) {
        d if d.starts_with("vulkan") => Device::Vulkan(d.split_once(':').and_then(|(_, i)| i.parse().ok()).unwrap_or(0)),
        d => Device::Cuda(d.split_once(':').and_then(|(_, i)| i.parse().ok()).unwrap_or(0)),
    };
    let run = |device: Device| -> anyhow::Result<(Vec<Output>, f64, &'static str)> {
        let rt = Runtime::new(RuntimeCfg { device, ..Default::default() })?;
        let mut m = rt.model(&a[1], ModelKind::Tensor(spec))?;
        let backend = m.backend();
        m.run(&frames[..frames.len().min(8)])?; // build kernels
        let t = std::time::Instant::now();
        let out = m.run(&frames)?;
        Ok((out, t.elapsed().as_secs_f64() * 1e3 / frames.len() as f64, backend))
    };
    let (c, c_ms, _) = run(Device::Cpu)?;
    println!("{} crops; CPU {c_ms:.1} ms a crop", frames.len());
    // OJAS_DUMP=<prefix>: the CPU answers as raw f32 (<prefix>.search, .reid, .kp) and the file names in order
    if let Ok(prefix) = std::env::var("OJAS_DUMP") {
        let (mut sv, mut rv, mut kv) = (vec![], vec![], vec![]);
        for o in &c {
            let (s, r, k) = parts(o);
            sv.extend_from_slice(s);
            rv.extend_from_slice(r);
            kv.extend(k.iter().flatten());
        }
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(format!("{prefix}.search"), bytes(&sv))?;
        std::fs::write(format!("{prefix}.reid"), bytes(&rv))?;
        std::fs::write(format!("{prefix}.kp"), bytes(&kv))?;
        std::fs::write(format!("{prefix}.files"), files.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>().join("\n"))?;
        println!("dumped {}", frames.len());
        return Ok(());
    }
    let (g, g_ms, backend) = run(gpu)?;
    let (mut ms, mut mr, mut far, mut kn, mut wk) = (1.0f32, 1.0f32, 0usize, 0usize, 0.0f32);
    for (x, y) in c.iter().zip(&g) {
        let ((s1, r1, k1), (s2, r2, k2)) = (parts(x), parts(y));
        ms = ms.min(cos(s1, s2));
        mr = mr.min(cos(r1, r2));
        for (p, q) in k1.iter().zip(k2) {
            if p[2] > 0.05 {
                kn += 1;
                let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
                wk = wk.max(d);
                if d > 2.0 {
                    far += 1;
                }
            }
        }
    }
    println!("{backend} {g_ms:.2} ms a crop at the GPU's batch; worst cosine search {ms:.4}, reid {mr:.4}; keypoints {kn} confident, {far} moved > 2 px (max {wk:.1} px)");
    Ok(())
}
