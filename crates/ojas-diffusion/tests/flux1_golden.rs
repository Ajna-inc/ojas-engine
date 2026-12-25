//! The CPU reference of the FLUX.1 transformer against the reference implementation's module, on the tiny random
//! models `tools/flux1/reference.py` writes (bf16 and E4M3 weights, dev and schnell):
//! `OJAS_FLUX1_GOLDEN=<dir> cargo test -p ojas-diffusion --release --test flux1_golden -- --nocapture`
//! Without the variable the test passes without running.

use ojas_diffusion::flux1;
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

#[test]
fn flux1_matches_reference() {
    let Ok(dir) = std::env::var("OJAS_FLUX1_GOLDEN") else { return };
    for name in ["flux1_dev", "flux1_dev_fp8", "flux1_schnell", "flux1_schnell_fp8"] {
        let ix = SafeIndex::open_file(format!("{dir}/{name}_model.safetensors")).unwrap();
        let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
        let model = flux1::Model::load(&ix).unwrap();
        assert_eq!(model.config.guidance, name.contains("dev"));
        for case in 0..2 {
            let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
            let (size, sigma) = (f("size"), f("sigma")[0]);
            let guidance = model.config.guidance.then(|| f("guidance")[0]);
            let out = model.step(&f("latent"), size[0] as usize, size[1] as usize, sigma, guidance, &f("pooled"), &f("context")).unwrap();
            let e = rel_l2(&out, &f("out"));
            eprintln!("{name} case {case}: rel-L2 {e:.2e}");
            assert!(e < 1e-4, "{name} case {case}: {e}");
        }
    }
}
