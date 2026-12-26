//! The LTX 2.3 video autoencoder on the host against the reference implementation's `VideoVAE` (tiny weights, `tools/ltx/vae23_reference.py`).
//! `OJAS_LTX23_VAE=<dir of the script's output> cargo test -p ojas-diffusion --release --test ltx23_vae_golden -- --nocapture`
//! Without the variable the tests pass without running.

use ojas_diffusion::ltx::vae23::{Clip, Vae};
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn clip(io: &SafeTensors, name: &str) -> Clip {
    let s = io.shape(name).unwrap().to_vec();
    Clip::new(s[1], s[2], s[3], s[4], io.f32(name).unwrap())
}

#[test]
fn decoder_and_encoder_match_reference() {
    let Ok(dir) = std::env::var("OJAS_LTX23_VAE") else { return };
    let vae = Vae::open(&format!("{dir}/vae23.safetensors")).unwrap();
    let io = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
    let want = clip(&io, "pixels");
    let got = vae.decode(&clip(&io, "z")).unwrap();
    assert_eq!((got.c, got.f, got.h, got.w), (want.c, want.f, want.h, want.w));
    let d = rel_l2(&got.data, &want.data);
    eprintln!("decode {:?}: rel-L2 {d:.2e}", (got.c, got.f, got.h, got.w));
    let want = clip(&io, "latent");
    let got = vae.encode(&clip(&io, "x")).unwrap();
    assert_eq!((got.c, got.f, got.h, got.w), (want.c, want.f, want.h, want.w));
    let e = rel_l2(&got.data, &want.data);
    eprintln!("encode {:?}: rel-L2 {e:.2e}", (got.c, got.f, got.h, got.w));
    assert!(d < 0.02 && e < 0.02);
}
