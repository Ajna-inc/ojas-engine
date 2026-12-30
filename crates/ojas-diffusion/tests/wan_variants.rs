//! The CPU reference of the Wan variants (a reference picture's tokens in front, the camera adapter, VACE's extra blocks) against the reference pipeline's
//! `WanModel`, `CameraWanModel` and `VaceWanModel` on tiny models from `scripts/wan_variants.py`:
//! `OJAS_WAN_VARIANTS=<dir> cargo test -p ojas-diffusion --release --test wan_variants -- --nocapture`
//! Without the variable the test passes without running.

use ojas_diffusion::wan::{Extras, Reference, Vace};
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

#[test]
fn wan_variants_match_comfyui() {
    let Ok(dir) = std::env::var("OJAS_WAN_VARIANTS") else { return };
    for tag in ["ref", "cam", "vace"] {
        let path = format!("{dir}/wan_{tag}.safetensors");
        let model = Reference::open(&path).unwrap();
        let r = SafeTensors::open(&format!("{dir}/wan_{tag}.ref.safetensors")).unwrap();
        let f = |n: &str| r.f32(n).unwrap();
        let shape = r.shape("latent").unwrap().to_vec();
        let (frames, height, width) = (shape[1], shape[2], shape[3]);
        let (latent, sigmas, caption, want) = (f("latent"), f("sigmas"), f("caption"), f("out"));
        let clip = if r.shape("clip").is_ok() { f("clip") } else { vec![] };
        let (reference, camera, vace) = (r.shape("reference").is_ok().then(|| f("reference")), r.shape("camera").is_ok().then(|| f("camera")), r.shape("vace").is_ok().then(|| f("vace")));
        let strength = if r.shape("strength").is_ok() { f("strength") } else { vec![] };
        let addend = camera.as_ref().map(|c| model.camera_addend(c, frames, height, width).unwrap());
        let per = vace.as_ref().map_or(0, |v| v.len() / strength.len());
        let streams: Vec<Vace> = (0..strength.len()).map(|i| Vace { context: &vace.as_ref().unwrap()[i * per..(i + 1) * per], strength: strength[i] }).collect();
        let extras = Extras { reference: reference.as_deref(), addend: addend.as_deref(), vace: &streams };
        let out = model.forward_extras(&latent, frames, height, width, &sigmas, &caption, &clip, &extras).unwrap();
        let e = rel_l2(&out, &want);
        eprintln!("{tag}: rel-L2 {e:.2e}");
        assert!(e < 5e-3, "{tag}: {e}");
        // each extra changes the answer: without it the output is not the reference pipeline's (a VACE model cannot run without its video)
        if tag != "vace" {
            let bare = model.forward_extras(&latent, frames, height, width, &sigmas, &caption, &clip, &Extras::default()).unwrap();
            assert!(rel_l2(&bare, &want) > 20.0 * e, "{tag}: the extra changed nothing");
        }
    }
}
