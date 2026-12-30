//! The CPU reference of the FLUX.1 variants (Kontext's reference pictures, Fill's 96 input channels, a longer caption as
//! Redux makes it) against the reference pipeline's module on tiny models, from `tools/flux1/variants.py`:
//! `OJAS_FLUX1_VARIANTS=<dir> cargo test -p ojas-diffusion --release --test flux1_variants -- --nocapture`
//! Without the variable the test passes without running.

use ojas_diffusion::flux1;
use ojas_diffusion::mmdit::Reference;
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

#[test]
fn flux1_variants_match_comfyui() {
    let Ok(dir) = std::env::var("OJAS_FLUX1_VARIANTS") else { return };
    for (name, cases) in [("flux1_kontext", 4), ("flux1_fill", 2), ("flux1_redux", 1)] {
        let ix = SafeIndex::open_file(format!("{dir}/{name}_model.safetensors")).unwrap();
        let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
        let model = flux1::Model::load(&ix).unwrap();
        assert_eq!(model.config.out_channels, 16);
        assert_eq!(model.config.channels, if name == "flux1_fill" { 96 } else { 16 });
        for case in 0..cases {
            let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
            let size = f("size");
            let (h, w) = (size[0] as usize, size[1] as usize);
            let n = f("nrefs")[0] as usize;
            let latents: Vec<Vec<f32>> = (0..n).map(|i| f(&format!("ref{i}"))).collect();
            let refs: Vec<Reference> = (0..n)
                .map(|i| {
                    let shape = golden.shape(&format!("{case}.ref{i}")).unwrap().to_vec();
                    let at = f(&format!("at{i}"));
                    Reference { latent: &latents[i], height: shape[1], width: shape[2], at: [at[0] as u32, at[1] as u32, at[2] as u32] }
                })
                .collect();
            let out = model.step_beside(&f("latent"), h, w, f("sigma")[0], Some(f("guidance")[0]), &f("pooled"), &f("context"), &refs).unwrap();
            let e = rel_l2(&out, &f("out"));
            eprintln!("{name} case {case} ({n} references): rel-L2 {e:.2e}");
            assert!(e < 5e-3, "{name} case {case}: {e}");
            if n > 0 {
                // the references change the answer: without them it is not the reference pipeline's
                let bare = model.step_beside(&f("latent"), h, w, f("sigma")[0], Some(f("guidance")[0]), &f("pooled"), &f("context"), &[]).unwrap();
                assert!(rel_l2(&bare, &f("out")) > 20.0 * e, "{name} case {case}: the references changed nothing");
            }
        }
    }
}
