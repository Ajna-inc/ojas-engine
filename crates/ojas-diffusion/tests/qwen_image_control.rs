//! Qwen-Image's ControlNet (`QwenImageControlNetModel`, the union class) against the reference pipeline on tiny random weights
//! (`tools/qwen_image/reference_control.py`): the outputs, and the model with them added at strength 0.7.
//! `OJAS_QWEN_CONTROL_REF=<dir> cargo test -p ojas-diffusion --release --test qwen_image_control -- --nocapture`

use ojas_diffusion::qwen_image_v1::{self as q, Named, Picture, Step};
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

#[test]
fn control_matches_comfyui() {
    let Ok(dir) = std::env::var("OJAS_QWEN_CONTROL_REF") else { return };
    let (m, c) = (SafeIndex::open_file(format!("{dir}/weights.safetensors")).unwrap(), SafeIndex::open_file(format!("{dir}/control.safetensors")).unwrap());
    let (model, control) = (Named { ix: &m, prefix: "" }, Named { ix: &c, prefix: "" });
    let g = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
    for case in 0..2 {
        let f = |n: &str| g.f32(&format!("{case}.{n}")).unwrap();
        let s = g.shape(&format!("{case}.x")).unwrap().to_vec();
        let (x, context) = (f("x"), f("context"));
        let step = Step { target: Picture { latent: &x, height: s[1], width: s[2], at: [0; 3] }, sigma: f("sigma")[0], context: &context, references: &[], zero_references: false };
        let outs = q::control_outputs(&control, &step, &f("hint")).unwrap();
        assert_eq!(outs.len(), q::MAIN_LAYERS);
        let mut worst = 0f64;
        for i in 0..2 {
            worst = worst.max(ojas_diffusion::rel_l2(&outs[i * (q::MAIN_LAYERS / 2)], &f(&format!("in.{i}"))));
        }
        let scaled: Vec<Vec<f32>> = outs.iter().map(|o| o.iter().map(|a| a * 0.7).collect()).collect();
        let e = ojas_diffusion::rel_l2(&q::reference_controlled(&model, &step, &scaled).unwrap(), &f("out"));
        eprintln!("qwen control case {case}: outputs {worst:.2e}, model with control {e:.2e}");
        assert!(worst < 1e-4 && e < 1e-4, "case {case}: {worst} {e}");
    }
}
