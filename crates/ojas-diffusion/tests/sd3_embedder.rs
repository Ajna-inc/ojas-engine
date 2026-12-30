//! SD3.5's `ControlNetEmbedder` the reference implementation against the reference pipeline on tiny random weights (`tools/sd3/reference_embedder.py`),
//! in both layouts. `OJAS_SD3_EMBEDDER_REF=<dir> cargo test -p ojas-diffusion --release --test sd3_embedder -- --nocapture`

use ojas_diffusion::qwen_image_v1::Named;
use ojas_diffusion::sd3::{self, Step};
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

#[test]
fn embedder_matches_comfyui() {
    let Ok(dir) = std::env::var("OJAS_SD3_EMBEDDER_REF") else { return };
    let g = SafeTensors::open(&format!("{dir}/embedder_io.safetensors")).unwrap();
    for case in 0..4 {
        let f = |n: &str| g.f32(&format!("{case}.{n}")).unwrap();
        let double = f("double")[0] != 0.0;
        let ix = SafeIndex::open_file(format!("{dir}/embedder_{}.safetensors", if double { "double" } else { "plain" })).unwrap();
        let s = g.shape(&format!("{case}.x")).unwrap().to_vec();
        let (x, pooled) = (f("x"), f("pooled"));
        let step = Step { latent: &x, height: s[1], width: s[2], sigma: f("sigma")[0], context: &[], pooled: &pooled };
        let outs = sd3::embedder_outputs(&Named { ix: &ix, prefix: "" }, &step, &f("hint"), 5).unwrap();
        assert_eq!(outs.len() as f32, f("n")[0]);
        let worst = outs.iter().enumerate().map(|(i, o)| ojas_diffusion::rel_l2(o, &f(&format!("o.{i}")))).fold(0f64, f64::max);
        eprintln!("sd3 embedder case {case} (second vector embedder: {double}): {} outputs {worst:.2e}", outs.len());
        assert!(worst < 1e-4, "case {case}: {worst}");
    }
}
