//! The T2I-Adapter against the reference implementation on tiny random weights (`tools/t2i_adapter/reference.py`).
//! `OJAS_T2I_REF=<dir> cargo test -p ojas-diffusion --release --test t2i_adapter -- --nocapture`

use ojas_diffusion::t2i_adapter::Adapter;
use ojas_formats::safetensors::{SafeIndex, SafeTensors};

#[test]
fn adapter_matches_comfyui() {
    let Ok(dir) = std::env::var("OJAS_T2I_REF") else { return };
    let io = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
    for name in ["xl_conv", "xl_pool", "sd_conv", "sd_pool"] {
        let ix = SafeIndex::open_file(format!("{dir}/{name}.safetensors")).unwrap();
        let net = Adapter::load(&ix).unwrap();
        let s = io.shape(&format!("{name}.hint")).unwrap().to_vec();
        let f = net.features(&io.f32(&format!("{name}.hint")).unwrap(), s[0], s[1], s[2]).unwrap();
        let (mut worst, mut seen) = (0f64, 0);
        for (i, feat) in f.input.iter().enumerate() {
            let want = io.f32(&format!("{name}.in.{i}")).ok();
            assert_eq!(feat.is_some(), want.is_some(), "{name} input {i}");
            if let (Some((got, _)), Some(want)) = (feat, want) {
                worst = worst.max(ojas_diffusion::rel_l2(got, &want));
                seen += 1;
            }
        }
        for (i, (got, _)) in f.middle.iter().enumerate() {
            worst = worst.max(ojas_diffusion::rel_l2(got, &io.f32(&format!("{name}.mid.{i}")).unwrap()));
            seen += 1;
        }
        eprintln!("t2i {name}: {seen} features, worst rel-L2 {worst:.2e}");
        assert!(worst < 1e-4, "{name}: {worst}");
    }
}
