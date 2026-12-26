//! The CPU reference against the reference implementation's own `Chroma` on the tiny model of `tools/chroma/reference.py`
//! (`OJAS_CHROMA_GOLDEN` is the directory it wrote). Skipped without it.
use ojas_diffusion::chroma::Model;
use ojas_diffusion::rel_l2;
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

#[test]
fn chroma_matches_reference() {
    let Ok(dir) = std::env::var("OJAS_CHROMA_GOLDEN") else { return };
    for name in ["chroma", "chroma_fp8"] {
        let model = Model::load(&SafeIndex::open_file(&format!("{dir}/{name}_model.safetensors")).unwrap()).unwrap();
        let golden = SafeTensors::open(&format!("{dir}/{name}_golden.safetensors")).unwrap();
        for case in 0..3 {
            let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
            let size = f("size");
            let out = model.step(&f("latent"), size[0] as usize, size[1] as usize, f("sigma")[0], f("guidance")[0], &f("context")).unwrap();
            let e = rel_l2(&out, &f("out"));
            eprintln!("{name} case {case}: rel-L2 {e:.2e}");
            assert!(e <= 0.02, "{name} case {case}: {e}");
        }
    }
}
