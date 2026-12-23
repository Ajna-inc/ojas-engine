//! Through the C functions, as a caller has them. The device test needs the small checkpoint
//! that this writes (on the CPU):
//!
//! ```text
//! python -I tools/unet/reference.py tiny <the reference implementation> <dir>
//! OJAS_UNET_REF=<dir> cargo test -p ojas-ffi -- --ignored sd:: --test-threads=1 --nocapture
//! ```

use super::*;
use ojas_formats::safetensors::{serialize, SafeTensors};
use std::ffi::CString;

fn last_error() -> String {
    unsafe { CStr::from_ptr(crate::ojas_last_error()) }.to_str().unwrap().to_string()
}

fn c(s: &str) -> CString {
    CString::new(s).unwrap()
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (n, d) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
    (n / d).sqrt()
}

/// A handle that is closed at the end of its scope.
struct Open(*mut OjasSd);

impl Open {
    fn new(path: &str) -> Open {
        let p = unsafe { ojas_sd_open(c(path).as_ptr(), 0) };
        assert!(!p.is_null(), "{}", last_error());
        Open(p)
    }
    fn info(&self) -> OjasSdInfo {
        let mut out = std::mem::MaybeUninit::uninit();
        assert_eq!(unsafe { ojas_sd_info(self.0, out.as_mut_ptr()) }, 0);
        unsafe { out.assume_init() }
    }
    fn step(&self, latent: &[f32], [batch, height, width]: [usize; 3], timesteps: &[f32], context: &[f32]) -> Option<Vec<f32>> {
        assert_eq!(timesteps.len(), batch);
        let mut noise = vec![0.0; latent.len()];
        let s = OjasSdStep {
            latent: latent.as_ptr(), latent_len: latent.len(), batch, height, width, timesteps: timesteps.as_ptr(),
            context: context.as_ptr(), context_len: context.len(), vector: std::ptr::null(), vector_len: 0, noise: noise.as_mut_ptr(), noise_len: noise.len(),
        };
        (unsafe { ojas_sd_step(self.0, &s) } == 0).then_some(noise)
    }
    fn encode(&self, ids: &[u32], weights: &[f32]) -> Vec<f32> {
        let mut tokens = 0;
        let size = unsafe { ojas_sd_encode(self.0, ids.as_ptr(), weights.as_ptr(), ids.len(), &mut tokens) };
        assert!(size > 0, "{}", last_error());
        let mut rows = vec![0.0; size as usize];
        assert_eq!(unsafe { ojas_sd_take_text(self.0, rows.as_mut_ptr(), rows.len(), std::ptr::null_mut(), 0) }, 0, "{}", last_error());
        rows
    }
    fn loras(&self, loras: &[(&str, f32, f32)]) -> c_int {
        let paths: Vec<CString> = loras.iter().map(|l| c(l.0)).collect();
        let paths: Vec<*const c_char> = paths.iter().map(|p| p.as_ptr()).collect();
        let (unet, text): (Vec<f32>, Vec<f32>) = loras.iter().map(|l| (l.1, l.2)).unzip();
        unsafe { ojas_sd_set_loras(self.0, paths.as_ptr(), unet.as_ptr(), text.as_ptr(), loras.len()) }
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        unsafe { ojas_sd_close(self.0) }
    }
}

#[test]
fn wrong_calls_say_why() {
    unsafe {
        assert!(ojas_sd_open(std::ptr::null(), 0).is_null());
        assert!(ojas_sd_open(c("/nowhere.safetensors").as_ptr(), 0).is_null());
        assert!(last_error().contains("nowhere"), "{}", last_error());
        assert_eq!(ojas_sd_load(std::ptr::null(), 1), -1);
        assert_eq!(last_error(), "no model");
        ojas_sd_close(std::ptr::null_mut());
    }
    assert!(part(3).is_err() && part(-1).is_err());
    assert!(product(&[usize::MAX, 2]).is_err());
}

#[test]
#[ignore = "needs a CUDA device and the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
fn a_checkpoint_matches_the_reference() {
    let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
    let r = SafeTensors::open(&format!("{dir}/checkpoint_sd15.ref.safetensors")).unwrap();
    let f = |n: &str| r.f32(n).unwrap();
    let close = |what: &str, got: &[f32], want: &[f32]| {
        let e = rel_l2(got, want);
        eprintln!("{what}: rel-L2 {e:.2e}");
        assert!(e < 3e-3, "{what}: {e}");
    };
    let m = Open::new(&format!("{dir}/checkpoint_sd15.safetensors"));
    let i = m.info();
    assert_eq!(unsafe { CStr::from_ptr(i.architecture.as_ptr()) }.to_str().unwrap(), "sd15");
    assert_eq!((i.context_width, i.vector_width, i.loaded), (768, 0, [0; 3]));
    assert!(i.weight_bytes.iter().all(|b| *b > 0));

    let ids: Vec<u32> = f("ids").iter().map(|v| *v as u32).collect();
    let even = vec![1.0; 77];
    let text: Vec<f32> = ids.chunks_exact(77).flat_map(|i| m.encode(i, &even)).collect();
    close("text", &text, &f("text"));
    assert_eq!(m.info().loaded, [1, 0, 0]);

    let sigma = f("sigma")[0];
    let x = f("x");
    let one: Vec<f32> = x.iter().map(|v| v / (sigma * sigma + 1.0).sqrt()).collect();
    let step = |m: &Open| m.step(&one.repeat(2), [2, 16, 24], &[600.0; 2], &text).unwrap_or_else(|| panic!("{}", last_error()));
    let noise = step(&m);
    let clean: Vec<f32> = noise.iter().enumerate().map(|(i, e)| x[i % x.len()] - sigma * e).collect();
    close("clean latents", &clean, &f("clean"));

    // refused, and the model still works
    assert!(m.step(&one, [1, 16, 24], &[1000.0], &text[..77 * 768]).is_none());
    assert!(last_error().contains("0 to 999"), "{}", last_error());
    assert!(m.step(&one, [1, 16, 24], &[1.0], &text[..100]).is_none());

    let mut pixels = vec![0.0; 3 * 128 * 192];
    let z = f("z").iter().map(|v| v / 0.18215).collect::<Vec<_>>();
    assert_eq!(unsafe { ojas_sd_decode(m.0, z.as_ptr(), 16, 24, pixels.as_mut_ptr(), pixels.len()) }, 0, "{}", last_error());
    close("picture", &pixels, &f("pixels"));
    let mut latent = vec![0.0; 4 * 16 * 24];
    let image = f("image");
    assert_eq!(unsafe { ojas_sd_encode_picture(m.0, image.as_ptr(), 128, 192, latent.as_mut_ptr(), latent.len()) }, 0, "{}", last_error());
    close("latent of a picture", &latent, &f("latent").iter().map(|v| v / 0.18215).collect::<Vec<_>>());

    // a LoRA on one layer of the UNet and one of the text encoder, in kohya's names
    let ramp = |n: usize, k: f32| (0..n).flat_map(|i| (((i * 37 % 101) as f32 / 101.0 - 0.5) * k).to_le_bytes()).collect::<Vec<u8>>();
    let unet = "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_k";
    let te = "lora_te_text_model_encoder_layers_0_self_attn_q_proj";
    let (ud, uu, td, tu) = (format!("{unet}.lora_down.weight"), format!("{unet}.lora_up.weight"), format!("{te}.lora_down.weight"), format!("{te}.lora_up.weight"));
    let tensors = [(ud.as_str(), "F32", vec![4, 768], ramp(4 * 768, 0.5)), (uu.as_str(), "F32", vec![64, 4], ramp(64 * 4, 2.0)), (td.as_str(), "F32", vec![4, 768], ramp(4 * 768, 0.5)), (tu.as_str(), "F32", vec![768, 4], ramp(768 * 4, 2.0))];
    let folder = std::env::temp_dir().join(format!("ojas-sd-test-{}", std::process::id()));
    std::fs::create_dir(&folder).unwrap();
    let (good, bad) = (folder.join("good.safetensors"), folder.join("bad.safetensors"));
    std::fs::write(&good, serialize(&tensors)).unwrap();
    std::fs::write(&bad, serialize(&[("lora_unet_no_such_layer.lora_down.weight", "F32", vec![4, 8], ramp(32, 1.0)), ("lora_unet_no_such_layer.lora_up.weight", "F32", vec![8, 4], ramp(32, 1.0))])).unwrap();
    let (good, bad) = (good.to_str().unwrap().to_string(), bad.to_str().unwrap().to_string());
    assert_eq!(unsafe { ojas_sd_check_lora(m.0, c(&good).as_ptr()) }, 2, "{}", last_error());
    assert_eq!(unsafe { ojas_sd_check_lora(m.0, c(&bad).as_ptr()) }, -1);
    assert_eq!(m.loras(&[(&good, 1.0, 0.0)]), 0, "{}", last_error());
    let moved = step(&m);
    assert!(rel_l2(&moved, &noise) > 1e-3, "the LoRA changes nothing");
    assert_eq!(m.encode(&ids[..77], &even), text[..77 * 768], "the text encoder's strength was 0");
    // refused: the one before stays
    assert_eq!(m.loras(&[(&bad, 1.0, 1.0)]), -1);
    assert_eq!(step(&m), moved);
    assert_eq!(m.loras(&[(&good, 0.0, 1.0)]), 0, "{}", last_error());
    assert_eq!(step(&m), noise);
    assert!(rel_l2(&m.encode(&ids[..77], &even), &text[..77 * 768]) > 1e-3);

    // off the device and back, with the LoRAs held
    assert_eq!(m.loras(&[(&good, 1.0, 0.0)]), 0);
    for (part, bytes) in i.weight_bytes.iter().enumerate() {
        assert_eq!(unsafe { ojas_sd_unload(m.0, part as c_int) }, *bytes as i64);
        assert_eq!(unsafe { ojas_sd_unload(m.0, part as c_int) }, 0);
    }
    assert_eq!(m.info().loaded, [0; 3]);
    assert_eq!(step(&m), moved);
    assert_eq!(m.loras(&[]), 0);
    assert_eq!(step(&m), noise);
    std::fs::remove_dir_all(folder).unwrap();
}
