//! The FLUX.2 CPU reference against the reference implementation on tiny models in the shapes of the other released
//! sizes (heads of 128; FLUX.2 dev's guidance embedding), written by `tools/mmdit/flux2_variants.py`:
//! `OJAS_FLUX2_VARIANTS=<dir> cargo test -p ojas-diffusion --release --test flux2_variants -- --nocapture`

use ojas_diffusion::flux2;
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

#[test]
fn other_sizes_match_reference() {
    let Ok(dir) = std::env::var("OJAS_FLUX2_VARIANTS") else { return };
    for name in ["flux2_wide", "flux2_guided"] {
        let mut g = Gguf::open_safetensors(&format!("{dir}/{name}_model.safetensors"), "model.diffusion_model.").unwrap();
        let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
        let model = flux2::Model::load(&mut g).unwrap();
        for case in 0..2 {
            let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
            let (size, sigma, guidance) = (f("size"), f("sigma")[0], f("guidance")[0]);
            let guidance = (guidance >= 0.0).then_some(guidance);
            let out = model.step_guided(&f("latent"), size[0] as usize, size[1] as usize, sigma, guidance, &f("context")).unwrap();
            let e = ojas_diffusion::rel_l2(&out, &f("out"));
            eprintln!("{name} case {case}: rel-L2 {e:.2e}");
            assert!(e < 1e-4, "{name} {case}: {e}");
        }
    }
}
