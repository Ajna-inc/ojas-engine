//! SD3's ControlNet class the reference implementation against the reference pipeline on tiny random weights (`tools/sd3/reference_control.py`).
//! `OJAS_SD3_CONTROL_REF=<dir> cargo test -p ojas-diffusion --release --test sd3_control -- --nocapture`

use ojas_diffusion::qwen_image_v1::Named;
use ojas_diffusion::sd3::{self, Step};
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

#[test]
fn control_matches_comfyui() {
    let Ok(dir) = std::env::var("OJAS_SD3_CONTROL_REF") else { return };
    let (m, c) = (SafeIndex::open_file(format!("{dir}/model.safetensors")).unwrap(), SafeIndex::open_file(format!("{dir}/control.safetensors")).unwrap());
    let (model, control) = (Named { ix: &m, prefix: "" }, Named { ix: &c, prefix: "" });
    let g = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
    for case in 0..2 {
        let f = |n: &str| g.f32(&format!("{case}.{n}")).unwrap();
        let s = g.shape(&format!("{case}.x")).unwrap().to_vec();
        let (x, context, pooled) = (f("x"), f("context"), f("pooled"));
        let step = Step { latent: &x, height: s[1], width: s[2], sigma: f("sigma")[0], context: &context, pooled: &pooled };
        let outs = sd3::control_outputs(&control, &step, &f("hint")).unwrap();
        assert_eq!(outs.len() as f32, f("n")[0]);
        let worst = outs.iter().enumerate().map(|(i, o)| ojas_diffusion::rel_l2(o, &f(&format!("o.{i}")))).fold(0f64, f64::max);
        let scaled: Vec<Vec<f32>> = outs.iter().map(|o| o.iter().map(|a| a * 0.6).collect()).collect();
        let e = ojas_diffusion::rel_l2(&sd3::reference_controlled(&model, &step, &scaled).unwrap(), &f("out"));
        eprintln!("sd3 control case {case}: {} outputs {worst:.2e}, model with control {e:.2e}", outs.len());
        assert!(worst < 1e-4 && e < 1e-4, "case {case}: {worst} {e}");
    }
}
