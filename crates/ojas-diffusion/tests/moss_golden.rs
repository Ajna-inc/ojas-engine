//! The CPU reference of the MOSS-Image transformer against the reference implementation's module on the tiny models
//! `tools/moss/reference.py` writes (`OJAS_MOSS_GOLDEN` is its output directory). Skipped without it.
use ojas_diffusion::moss::Model;
use ojas_diffusion::rel_l2;
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

#[test]
fn moss_matches_reference() {
    let Ok(dir) = std::env::var("OJAS_MOSS_GOLDEN") else { return };
    for name in ["moss", "moss_fused", "moss_int8"] {
        let model = Model::load(&mut Gguf::open_safetensors(&format!("{dir}/{name}.safetensors"), "").unwrap()).unwrap();
        let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
        for case in 0..2 {
            let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
            let size = f("size");
            let out = model.step(&f("latent"), size[0] as usize, size[1] as usize, f("sigma")[0], &f("context")).unwrap();
            let e = rel_l2(&out, &f("out"));
            eprintln!("{name} case {case}: rel-L2 {e:.2e}");
            assert!(e <= 0.02, "{name} case {case}: {e}");
        }
    }
}
