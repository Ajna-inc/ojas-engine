//! The CPU references of the FLUX.2 and Krea-2 transformers against the reference implementation's modules, on the
//! tiny random models `tools/mmdit/reference.py tiny` writes:
//! `OJAS_MMDIT_GOLDEN=<dir> cargo test -p ojas-diffusion --release --test mmdit_golden -- --nocapture`
//! Without the variable both tests pass without running.

use ojas_diffusion::{flux2, krea2};
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn open(dir: &str, name: &str) -> (Gguf, SafeTensors) {
    let model = Gguf::open_safetensors(&format!("{dir}/{name}_model.safetensors"), "model.diffusion_model.").unwrap();
    (model, SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap())
}

#[test]
fn flux2_matches_reference() {
    let Ok(dir) = std::env::var("OJAS_MMDIT_GOLDEN") else { return };
    let (mut g, golden) = open(&dir, "flux2");
    let model = flux2::Model::load(&mut g).unwrap();
    for case in 0..2 {
        let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
        let (size, sigma) = (f("size"), f("sigma")[0]);
        let out = model.step(&f("latent"), size[0] as usize, size[1] as usize, sigma, &f("context")).unwrap();
        let e = rel_l2(&out, &f("out"));
        eprintln!("flux2 case {case}: rel-L2 {e:.2e}");
        assert!(e < 1e-4, "{e}");
    }
}

#[test]
fn krea2_matches_reference() {
    let Ok(dir) = std::env::var("OJAS_MMDIT_GOLDEN") else { return };
    // the int8 model's activations are quantised here and not in the reference implementation's float32 run
    for (name, text_limit, limit) in [("krea2", 1e-4, 1e-4), ("krea2_int8", 1e-4, 0.05)] {
        let (mut g, golden) = open(&dir, name);
        let model = krea2::Model::load(&mut g).unwrap();
        for case in 0..2 {
            let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
            let (size, sigma) = (f("size"), f("sigma")[0]);
            let text = model.text(&f("context")).unwrap();
            let et = rel_l2(&text, &f("text"));
            let out = model.step(&f("latent"), size[0] as usize, size[1] as usize, sigma, &text).unwrap();
            let e = rel_l2(&out, &f("out"));
            eprintln!("{name} case {case}: text rel-L2 {et:.2e}, velocity rel-L2 {e:.2e}");
            assert!(et < text_limit && e < limit, "text {et}, velocity {e}");
        }
    }
}
