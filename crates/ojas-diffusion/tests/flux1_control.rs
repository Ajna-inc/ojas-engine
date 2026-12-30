//! FLUX.1's ControlNet (`ControlNetFlux`, latent hint) against the reference pipeline's class on tiny random weights
//! (`tools/flux1/reference_control.py`): the network's own outputs, and the model's output with them added at strength 0.8.
//! `OJAS_FLUX_CONTROL_REF=<dir> cargo test -p ojas-diffusion --release --test flux1_control -- --nocapture`

use ojas_diffusion::flux1::{self, Controls};
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn control_matches_comfyui() {
    let Ok(dir) = std::env::var("OJAS_FLUX_CONTROL_REF") else { return };
    let open = |n: &str| SafeIndex::open_file(format!("{dir}/control_{n}.safetensors")).unwrap();
    let (model_ix, union_ix, plain_ix, xlabs_ix) = (open("model"), open("union"), open("plain"), open("xlabs"));
    let model = flux1::Model::load(&model_ix).unwrap();
    let nets = [flux1::ControlNet::load(&union_ix).unwrap(), flux1::ControlNet::load(&plain_ix).unwrap(), flux1::ControlNet::load(&xlabs_ix).unwrap()];
    let g = SafeTensors::open(&format!("{dir}/control_golden.safetensors")).unwrap();
    for (case, which) in [0usize, 0, 1, 0, 2, 2].into_iter().enumerate() {
        let f = |n: &str| g.f32(&format!("{case}.{n}")).unwrap();
        let size = f("size");
        let (h, w) = (size[0] as usize, size[1] as usize);
        let mode = f("mode")[0];
        let types: Vec<usize> = if mode >= 0.0 { vec![mode as usize] } else { vec![] };
        let c = nets[which].outputs(&f("latent"), h, w, &f("hint"), f("sigma")[0], Some(f("guidance")[0]), &f("pooled"), &f("context"), &types).unwrap();
        // the first output of each list, and the repeats' last
        let mut worst = 0f32;
        for (name, list) in [("input", &c.input), ("output", &c.output)] {
            for (i, got) in list.iter().enumerate() {
                let want = g.f32(&format!("{case}.{name}.{i}")).unwrap();
                worst = worst.max(rel_l2(got, &want));
            }
        }
        let scaled = Controls { input: c.input.iter().map(|v| v.iter().map(|a| a * 0.8).collect()).collect(), output: c.output.iter().map(|v| v.iter().map(|a| a * 0.8).collect()).collect() };
        let out = model.step_controlled(&f("latent"), h, w, f("sigma")[0], Some(f("guidance")[0]), &f("pooled"), &f("context"), &[], &scaled).unwrap();
        let e = rel_l2(&out, &f("out"));
        eprintln!("flux control case {case} (mode {mode}): outputs {worst:.2e}, model with control {e:.2e}");
        assert!(worst < 1e-4 && e < 1e-4, "case {case}: {worst} {e}");
    }
}
