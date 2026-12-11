//! A DETR export with a non-square input (`[1,3,H,W]`) on the CPU and a GPU: the detections should agree.
//! `detr_hw_check <model.onnx> <frame.rgb> <w> <h> [cuda:0]`
use ojas_vision::{DetectorCfg, Device, Frame, Runtime, RuntimeCfg};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let rgb = std::fs::read(&a[2])?;
    let (w, h): (usize, usize) = (a[3].parse()?, a[4].parse()?);
    let frame = Frame::Rgb8 { w, h, data: &rgb };
    let mut results = vec![];
    let mut devices = vec![("cpu", Device::Cpu)];
    #[cfg(feature = "cuda")]
    if let Some(d) = a.get(5) {
        devices.push(("cuda", Device::Cuda(d.trim_start_matches("cuda:").parse()?)));
    }
    for (name, device) in devices {
        let rt = Runtime::new(RuntimeCfg { threads: Some(8), device })?;
        let mut det = rt.detector(&a[1], DetectorCfg { conf: 0.4, ..Default::default() })?;
        println!("{name}: head {} input (h, w) {:?} backend {}", det.head(), det.input_hw(), det.backend());
        let d = det.run(&[frame])?.remove(0);
        println!("{name}: {} detections", d.len());
        for x in d.iter().take(6) {
            println!("  class {} score {:.3} box [{:.1} {:.1} {:.1} {:.1}]", x.class, x.score, x.x0, x.y0, x.x1, x.y1);
        }
        results.push(d);
    }
    if results.len() == 2 {
        let (c, g) = (&results[0], &results[1]);
        let mut worst = 0f32;
        let mut matched = 0;
        for x in c {
            if let Some(y) = g.iter().find(|y| y.class == x.class && (y.x0 - x.x0).abs() < 20.0 && (y.y0 - x.y0).abs() < 20.0) {
                matched += 1;
                worst = worst.max((y.x0 - x.x0).abs()).max((y.x1 - x.x1).abs()).max((y.y0 - x.y0).abs()).max((y.y1 - x.y1).abs());
            }
        }
        println!("cpu {} gpu {}: {} matched, worst corner deviation {:.2} px", c.len(), g.len(), matched, worst);
    }
    Ok(())
}
