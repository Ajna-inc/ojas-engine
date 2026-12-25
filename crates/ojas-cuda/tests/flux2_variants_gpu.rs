//! The FLUX.2 pass on the card for tiny models in the shapes of the other released sizes
//! (`tools/mmdit/flux2_variants.py`): heads of 128, and FLUX.2 dev's guidance embedding.
//! `OJAS_FLUX2_VARIANTS=<dir> cargo test -p ojas-cuda --release --test flux2_variants_gpu -- --ignored --nocapture`

use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

#[test]
#[ignore]
fn other_sizes_match_reference_on_the_card() {
    let Ok(dir) = std::env::var("OJAS_FLUX2_VARIANTS") else { return };
    let mut gpu = CudaGpu::new(0).unwrap();
    let dit = LtxGpu::new(&mut gpu).unwrap();
    for name in ["flux2_wide", "flux2_guided"] {
        let mut g = Gguf::open_safetensors(&format!("{dir}/{name}_model.safetensors"), "model.diffusion_model.").unwrap();
        let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
        let f = dit.load_flux2(&mut g).unwrap();
        for case in 0..2 {
            let get = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
            let (size, sigma, guidance) = (get("size"), get("sigma")[0], get("guidance")[0]);
            let guidance = (guidance >= 0.0).then_some(guidance);
            let text = dit.flux2_text(&f, &get("context")).unwrap();
            let out = dit.flux2_step_guided(&f, &get("latent"), size[0] as usize, size[1] as usize, sigma, guidance, &text, &[], false).unwrap();
            let e = ojas_diffusion::rel_l2(&out, &get("out"));
            eprintln!("{name} case {case}: rel-L2 {e:.2e}");
            assert!(e < 0.02, "{name} {case}: {e}");
        }
    }
}
