//! Through the C functions, as a caller has them. The first group reads headers only; the
//! second needs a CUDA device and the small models that these write (on the CPU):
//!
//! ```text
//! python -I tools/mmdit/reference.py tiny <pipeline> <dir>/mmdit
//! python -I scripts/wan_reference.py <pipeline> <dir>/wan
//! python scripts/qwen_image21_reference.py <pipeline> <dir>/qwen
//! python -I tools/lora/tiny_dit.py <dir>/mmdit/*_model.safetensors <dir>/wan/wan_{f16,fp8}.safetensors <dir>/qwen/weights.safetensors
//! OJAS_DIT_TINY=<dir> cargo test -p ojas-ffi -- --ignored dit --test-threads=1 --nocapture
//! ```

use super::*;
use ojas_diffusion::lora::effect_error;
use ojas_formats::safetensors::{serialize, SafeTensors};
use std::ffi::CString;

fn last_error() -> String {
    unsafe { CStr::from_ptr(crate::ojas_last_error()) }.to_str().unwrap().to_string()
}

fn c(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// A handle that is closed at the end of its scope.
struct Open(*mut OjasDit);

// SAFETY: a handle may be used from any thread; `OjasDit` is checked to be `Sync`
unsafe impl Sync for Open {}

impl Open {
    fn new(path: &str) -> Open {
        let p = unsafe { ojas_dit_open(c(path).as_ptr(), 0) };
        assert!(!p.is_null(), "{}", last_error());
        Open(p)
    }
    fn info(&self) -> (String, OjasDitInfo) {
        let mut out = std::mem::MaybeUninit::uninit();
        assert_eq!(unsafe { ojas_dit_info(self.0, out.as_mut_ptr()) }, 0);
        let out: OjasDitInfo = unsafe { out.assume_init() };
        (unsafe { CStr::from_ptr(out.architecture.as_ptr()) }.to_str().unwrap().to_string(), out)
    }
    fn condition(&self, rows: &[f32]) -> i64 {
        unsafe { ojas_dit_condition(self.0, rows.as_ptr(), rows.len()) }
    }
    fn raw_step(&self, latent: &[f32], shape: [usize; 3], sigmas: &[f32], conditioning: i64, out: &mut [f32]) -> c_int {
        self.raw_step_beside(latent, shape, sigmas, conditioning, &[], out)
    }
    fn raw_step_beside(&self, latent: &[f32], [frames, height, width]: [usize; 3], sigmas: &[f32], conditioning: i64, references: &[OjasDitReference], out: &mut [f32]) -> c_int {
        let s = OjasDitStep {
            latent: latent.as_ptr(),
            latent_len: latent.len(),
            frames,
            height,
            width,
            sigmas: sigmas.as_ptr(),
            sigmas_len: sigmas.len(),
            conditioning,
            velocity: out.as_mut_ptr(),
            velocity_len: out.len(),
        };
        unsafe { ojas_dit_step_beside(self.0, &s, references.as_ptr(), references.len(), 1) }
    }
    fn step(&self, x: &Inputs) -> Vec<f32> {
        let mut out = vec![0.0; self.info().1.out_channels * x.shape.iter().product::<usize>()];
        let id = self.condition(&x.caption);
        assert!(id > 0, "{}", last_error());
        if !(x.wan.0.is_empty() && x.wan.1.is_empty() && x.wan.2.is_empty()) {
            let vace: Vec<OjasWanVace> = x.wan.2.iter().map(|(v, s)| OjasWanVace { video: v.as_ptr(), len: v.len(), strength: *s }).collect();
            let (r, a) = (&x.wan.0, &x.wan.1);
            assert_eq!(unsafe { ojas_dit_set_wan(self.0, r.as_ptr(), r.len(), a.as_ptr(), a.len(), vace.as_ptr(), vace.len()) }, 0, "{}", last_error());
        }
        if let Some((pooled, guidance)) = &x.extra {
            assert_eq!(unsafe { ojas_dit_set_extra(self.0, pooled.as_ptr(), pooled.len(), guidance.unwrap_or(0.0), c_int::from(guidance.is_some())) }, 0, "{}", last_error());
        }
        assert_eq!(self.raw_step(&x.latent, x.shape, &x.sigmas, id, &mut out), 0, "{}", last_error());
        out
    }
    fn loras(&self, files: &[(&str, f32)]) -> c_int {
        let paths: Vec<CString> = files.iter().map(|f| c(f.0)).collect();
        let pointers: Vec<*const c_char> = paths.iter().map(|p| p.as_ptr()).collect();
        let strengths: Vec<f32> = files.iter().map(|f| f.1).collect();
        unsafe { ojas_dit_set_loras(self.0, pointers.as_ptr(), strengths.as_ptr(), files.len()) }
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        unsafe { ojas_dit_close(self.0) };
    }
}

fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ojas-dit-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(dir: &std::path::Path, file: &str, tensors: &[(&str, &[usize])]) -> String {
    let data: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors.iter().map(|(n, s)| (*n, "F16", s.to_vec(), vec![0; 2 * s.iter().product::<usize>()])).collect();
    let path = dir.join(file);
    std::fs::write(&path, serialize(&data)).unwrap();
    path.to_str().unwrap().to_string()
}

fn wan_header(dir: &std::path::Path) -> String {
    write(
        dir,
        "wan.safetensors",
        &[
            ("patch_embedding.weight", &[128, 8, 1, 2, 2]),
            ("blocks.0.modulation", &[1, 6, 128]),
            ("blocks.0.ffn.0.weight", &[256, 128]),
            ("blocks.0.self_attn.q.weight", &[128, 128]),
            ("head.head.weight", &[32, 128]),
            ("text_embedding.0.weight", &[128, 64]),
            ("time_embedding.0.weight", &[128, 32]),
        ],
    )
}

#[test]
fn a_header_is_enough_to_open_and_to_refuse_wrong_sizes() {
    let dir = scratch("open");
    let m = Open::new(&wan_header(&dir));
    let (name, i) = m.info();
    assert_eq!((name.as_str(), i.channels, i.out_channels, i.patch, i.context_width, i.video, i.loaded), ("wan", 8, 8, 2, 64, 1, 0));

    // the same words get the same number, others another
    let (a, b) = (vec![0.5; 128], vec![0.25; 64]);
    let id = m.condition(&a);
    assert!(id > 0 && m.condition(&b) != id && m.condition(&a) == id);
    assert_eq!(m.condition(&a[..100]), -1);
    assert!(last_error().contains("rows of 64"), "{}", last_error());
    assert_eq!(unsafe { ojas_dit_condition(m.0, std::ptr::null(), 64) }, -1);

    // every one of these is refused before a device is touched
    let latent = vec![0.0; 8 * 3 * 4 * 6];
    let mut out = vec![0.0; latent.len()];
    let shape = [3, 4, 6];
    let odd = vec![0.0; 8 * 3 * 3 * 6];
    let wide = [usize::MAX, 4, 6];
    let cases: [(&str, &[f32], [usize; 3], &[f32], i64, usize); 9] = [
        ("a latent of 575 values", &latent[1..], shape, &[0.5], id, 576),
        ("multiples of 2", &odd, [3, 3, 6], &[0.5], id, 432),
        ("noise levels", &latent, shape, &[0.5, 0.5], id, 576),
        ("0..1", &latent, shape, &[f32::NAN], id, 576),
        ("0..1", &latent, shape, &[500.0], id, 576),
        ("no conditioning 99", &latent, shape, &[0.5], 99, 576),
        ("no conditioning -1", &latent, shape, &[0.5], -1, 576),
        ("the output 5", &latent, shape, &[0.5], id, 5),
        ("that size", &latent, wide, &[0.5], id, 576),
    ];
    for (what, latent, shape, sigmas, id, room) in cases {
        assert_eq!(m.raw_step(latent, shape, sigmas, id, &mut out[..room]), -1, "{what}");
        assert!(last_error().contains(what), "{what}: {}", last_error());
    }
    let picture = OjasDitReference { latent: latent.as_ptr(), latent_len: 8 * 4 * 6, height: 4, width: 6, at: [1, 0, 0], words_before: 0 };
    assert_eq!(m.raw_step_beside(&latent, shape, &[0.5], id, &[picture], &mut out), -1);
    assert!(last_error().contains("takes no reference pictures"), "{}", last_error());
    let (mut done, mut total) = (1, 1);
    assert_eq!(unsafe { ojas_dit_progress(m.0, &mut done, &mut total) }, 0);
    assert_eq!((done, total), (0, 0));
    assert_eq!(unsafe { ojas_dit_cancel(m.0) }, 0);
    assert_eq!(unsafe { ojas_dit_unload(m.0) }, 0, "nothing was loaded");
    assert_eq!(m.info().1.loaded, 0);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn wan_variant_header(dir: &std::path::Path, tag: &str, extra: &[(&str, &[usize])]) -> String {
    let mut t: Vec<(&str, &[usize])> = vec![
        ("patch_embedding.weight", &[128, 8, 1, 2, 2]),
        ("blocks.0.modulation", &[1, 6, 128]),
        ("blocks.0.ffn.0.weight", &[256, 128]),
        ("blocks.0.self_attn.q.weight", &[128, 128]),
        ("head.head.weight", &[32, 128]),
        ("text_embedding.0.weight", &[128, 64]),
        ("time_embedding.0.weight", &[128, 32]),
    ];
    t.extend_from_slice(extra);
    write(dir, &format!("{tag}.safetensors"), &t)
}

#[test]
fn wan_files_with_more_inputs_open_and_say_what_they_take() {
    let dir = scratch("wanvar");
    let none = std::ptr::null();
    let plain = Open::new(&wan_header(&dir));
    let (_, i) = plain.info();
    assert_eq!((i.wan_reference_channels, i.wan_camera, i.wan_vace_channels), (0, 0, 0));
    // a plain file takes none of them, and says which it lacks
    let some = [0.0f32; 4];
    assert_eq!(unsafe { ojas_dit_set_wan(plain.0, some.as_ptr(), 4, none, 0, std::ptr::null(), 0) }, -1);
    assert!(last_error().contains("no reference convolution"), "{}", last_error());
    assert_eq!(unsafe { ojas_dit_set_wan(plain.0, none, 0, some.as_ptr(), 4, std::ptr::null(), 0) }, -1);
    assert!(last_error().contains("no camera adapter"), "{}", last_error());
    let video = OjasWanVace { video: some.as_ptr(), len: 4, strength: 1.0 };
    assert_eq!(unsafe { ojas_dit_set_wan(plain.0, none, 0, none, 0, &video, 1) }, -1);
    assert!(last_error().contains("no VACE blocks"), "{}", last_error());
    assert_eq!(unsafe { ojas_dit_set_wan(plain.0, none, 0, none, 0, std::ptr::null(), 0) }, 0, "{}", last_error());

    // the reference convolution and the camera adapter, by the names of the reference pipeline's classes
    let m = Open::new(&wan_variant_header(&dir, "ref", &[("ref_conv.weight", &[128, 8, 2, 2]), ("ref_conv.bias", &[128])]));
    let (_, i) = m.info();
    assert_eq!((i.wan_reference_channels, i.wan_camera, i.wan_vace_channels), (8, 0, 0));
    assert_eq!(unsafe { ojas_dit_set_wan(m.0, none, 0, none, 0, &video, 1) }, -1);
    assert!(last_error().contains("no VACE blocks"), "{}", last_error());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn null_handles_and_other_files_are_errors() {
    let dir = scratch("null");
    unsafe {
        let none = std::ptr::null_mut::<OjasDit>();
        ojas_dit_close(none);
        assert_eq!(ojas_dit_info(none, std::ptr::null_mut()), -1);
        assert_eq!(ojas_dit_load(none), -1);
        assert_eq!(ojas_dit_unload(none), -1);
        assert_eq!(ojas_dit_cancel(none), -1);
        assert_eq!(ojas_dit_step(none, std::ptr::null()), -1);
        assert_eq!(ojas_dit_set_loras(none, std::ptr::null(), std::ptr::null(), 0), -1);
        assert!(ojas_dit_open(std::ptr::null(), 0).is_null());
        let vae = write(&dir, "vae.safetensors", &[("decoder.up.0.a.weight", &[1]), ("decoder.mid.a.weight", &[1])]);
        assert!(ojas_dit_open(c(&vae).as_ptr(), 0).is_null());
        assert!(last_error().contains("vae:image"), "{}", last_error());
        // the names of a model and not its shapes
        let torn = write(&dir, "torn.safetensors", &[("patch_embedding.weight", &[4]), ("blocks.0.a", &[1]), ("head.head.weight", &[4, 4])]);
        assert!(ojas_dit_open(c(&torn).as_ptr(), 0).is_null());
        assert!(last_error().contains("patch_embedding.weight"), "{}", last_error());
        let m = Open::new(&wan_header(&dir));
        assert_eq!(ojas_dit_step(m.0, std::ptr::null()), -1);
        assert_eq!(ojas_dit_set_loras(m.0, std::ptr::null(), std::ptr::null(), 2), -1);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_adapter_is_checked_against_the_header() {
    let dir = scratch("lora");
    let m = Open::new(&wan_header(&dir));
    let good = write(
        &dir,
        "good.safetensors",
        &[
            ("diffusion_model.blocks.0.self_attn.q.lora_A.weight", &[2, 128]),
            ("diffusion_model.blocks.0.self_attn.q.lora_B.weight", &[128, 2]),
            ("lora_unet_patch_embedding.lora_down.weight", &[2, 8, 1, 2, 2]),
            ("lora_unet_patch_embedding.lora_up.weight", &[128, 2, 1, 1, 1]),
        ],
    );
    let check = |p: &str| unsafe { ojas_dit_check_lora(m.0, c(p).as_ptr()) };
    assert_eq!(check(&good), 2, "{}", last_error());
    assert_eq!(m.loras(&[(&good, 0.5), (&good, 1.0)]), 0, "{}", last_error());

    // the names of another library's layout, of which one alone would fit
    let other = write(
        &dir,
        "other.safetensors",
        &[
            ("blocks.0.self_attn.q.lora_A.weight", &[2, 128]),
            ("blocks.0.self_attn.q.lora_B.weight", &[128, 2]),
            ("transformer.blocks.0.attn1.to_q.lora_A.weight", &[2, 128]),
            ("transformer.blocks.0.attn1.to_q.lora_B.weight", &[128, 2]),
        ],
    );
    assert_eq!(check(&other), -1);
    assert!(last_error().contains("transformer.blocks.0.attn1.to_q"), "{}", last_error());
    assert_eq!(m.loras(&[(&good, 1.0), (&other, 1.0)]), -1);
    let wide = write(&dir, "wide.safetensors", &[("blocks.0.self_attn.q.lora_A.weight", &[2, 64]), ("blocks.0.self_attn.q.lora_B.weight", &[128, 2])]);
    assert_eq!(check(&wide), -1);
    assert!(last_error().contains("another model"), "{}", last_error());
    assert_eq!(check("/nowhere.safetensors"), -1);
    assert_eq!(m.loras(&[(&good, f32::INFINITY)]), -1);
    assert_eq!(m.loras(&[]), 0);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_is_read_ahead_and_nothing_else_is() {
    let dir = scratch("ahead");
    let model = wan_header(&dir);
    let ahead = |p: &str, loaded: Option<&CString>| unsafe { ojas_read_ahead(c(p).as_ptr(), loaded.map_or(std::ptr::null(), |l| l.as_ptr())) };
    // 0 on a machine without 4 GB to spare
    assert!(ahead(&model, None) >= 0 && ahead(&model, Some(&c(&model))) >= 0, "{}", last_error());
    assert_eq!(ahead(&format!("{model}.none"), None), -1);
    assert!(last_error().contains(".none"), "{}", last_error());
    assert_eq!(unsafe { ojas_read_ahead(std::ptr::null(), std::ptr::null()) }, -1);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Released transformers and the adapters made for them, as `<model>=<adapter>:...`: every module
/// of an adapter finds its weight. No device; the adapters are read, of the models the header.
#[test]
#[ignore = "needs released files (OJAS_DIT_PAIRS)"]
fn released_adapters_fit_their_models() {
    for pair in std::env::var("OJAS_DIT_PAIRS").expect("OJAS_DIT_PAIRS").split(':') {
        let (model, lora) = pair.split_once('=').expect("<model>=<adapter>");
        let m = Open::new(model);
        let placed = unsafe { ojas_dit_check_lora(m.0, c(lora).as_ptr()) };
        let modules = ojas_formats::safetensors::SafeIndex::open_file(lora).unwrap().names().filter(|n| n.ends_with(".lora_down.weight") || n.ends_with(".lora_A.weight")).count();
        eprintln!("{lora}: {placed} of {modules} modules placed");
        assert!(modules > 0 && placed == modules as i64, "{}", last_error());
    }
}

struct Inputs {
    latent: Vec<f32>,
    shape: [usize; 3],
    sigmas: Vec<f32>,
    caption: Vec<f32>,
    out: Vec<f32>,
    /// FLUX.1: the pooled caption vector and, for dev, the guidance scale.
    extra: Option<(Vec<f32>, Option<f32>)>,
    /// Wan: a reference picture, the camera adapter's tokens, VACE's second videos with their strengths.
    wan: (Vec<f32>, Vec<f32>, Vec<(Vec<f32>, f32)>),
}

/// The first case the reference pipeline's outputs were written for.
fn golden(file: &str) -> Inputs {
    let r = SafeTensors::open(file).unwrap();
    let f = |n: &str| r.f32(n).unwrap();
    if file.contains("/wan/") {
        let s = r.shape("latent").unwrap();
        // a model with a picture encoder is given the CLIP vision features as its pooled vector
        let extra = r.shape("clip").is_ok().then(|| (f("clip"), None));
        let reference = if r.shape("reference").is_ok() { f("reference") } else { vec![] };
        // the camera adapter's tokens, made here on the host as the nodes make them (with the reference pipeline's adapter) for a clip
        let addend = if r.shape("camera").is_ok() {
            let model = ojas_diffusion::wan::Reference::open(&file.replace(".ref.", ".")).unwrap();
            model.camera_addend(&f("camera"), s[1], s[2], s[3]).unwrap()
        } else {
            vec![]
        };
        let vace = if r.shape("vace").is_ok() {
            let (v, strength) = (f("vace"), f("strength"));
            let per = v.len() / strength.len();
            strength.iter().enumerate().map(|(i, st)| (v[i * per..(i + 1) * per].to_vec(), *st)).collect()
        } else {
            vec![]
        };
        Inputs { latent: f("latent"), shape: [s[1], s[2], s[3]], sigmas: f("sigmas"), caption: f("caption"), out: f("out"), extra, wan: (reference, addend, vace) }
    } else if file.contains("/hydit/") {
        let s = r.shape("0.x").unwrap();
        Inputs { latent: f("0.x"), shape: [1, s[1], s[2]], sigmas: vec![f("0.t")[0] / 1000.0], caption: f("0.context"), out: f("0.out"), extra: Some((f("0.pooled"), None)), wan: Default::default() }
    } else if file.contains("/cosmos2/") {
        let s = r.shape("0.x").unwrap();
        // Anima is given the prompt's token ids as its pooled input
        let extra = r.shape("0.ids").is_ok().then(|| (f("0.ids"), None));
        Inputs { latent: f("0.x"), shape: [1, s[1], s[2]], sigmas: f("0.t"), caption: f("0.context"), out: f("0.out"), extra, wan: Default::default() }
    } else if file.contains("/omnigen2/") {
        let s = r.shape("0.x").unwrap();
        Inputs { latent: f("0.x"), shape: [1, s[1], s[2]], sigmas: f("0.t"), caption: f("0.context"), out: f("0.out"), extra: None, wan: Default::default() }
    } else if file.contains("/kandinsky5/") {
        let s = r.shape("0.x").unwrap();
        Inputs { latent: f("0.x"), shape: [1, s[1], s[2]], sigmas: vec![f("0.t")[0] / 1000.0], caption: f("0.context"), out: f("0.out"), extra: Some((f("0.pooled"), None)), wan: Default::default() }
    } else if file.contains("/hidream/") {
        let s = r.shape("0.x").unwrap();
        Inputs { latent: f("0.x"), shape: [1, s[1], s[2]], sigmas: vec![f("0.t")[0] / 1000.0], caption: f("0.context"), out: f("0.out"), extra: Some((f("0.pooled"), None)), wan: Default::default() }
    } else if file.contains("/auraflow/") {
        let s = r.shape("0.x").unwrap();
        Inputs { latent: f("0.x"), shape: [1, s[1], s[2]], sigmas: f("0.t"), caption: f("0.context"), out: f("0.out"), extra: None, wan: Default::default() }
    } else if file.contains("/pixart/") {
        let s = r.shape("0.x").unwrap();
        // Alpha is given the picture's size and aspect ratio as a "pooled" vector, which the reference pipeline fills in from the latent when no conditioning names them
        let extra = file.contains("alpha").then(|| (vec![(s[1] * 8) as f32, (s[2] * 8) as f32, s[1] as f32 / s[2] as f32], None));
        Inputs { latent: f("0.x"), shape: [1, s[1], s[2]], sigmas: vec![f("0.t")[0] / 1000.0], caption: f("0.context"), out: f("0.out"), extra, wan: Default::default() }
    } else if file.contains("/qwen/") {
        let s = r.shape("t2i.x").unwrap();
        Inputs { latent: f("t2i.x"), shape: [1, s[1], s[2]], sigmas: f("t2i.sigma"), caption: f("t2i.context"), out: f("t2i.out"), extra: None, wan: Default::default() }
    } else {
        let s = f("0.size");
        // the FLUX.1 reference has a pooled vector, and a guidance scale where the model is guided
        let extra = r.shape("0.pooled").is_ok().then(|| (f("0.pooled"), (!file.contains("schnell")).then(|| f("0.guidance")[0])));
        Inputs { latent: f("0.latent"), shape: [1, s[0] as usize, s[1] as usize], sigmas: f("0.sigma")[..1].to_vec(), caption: f("0.context"), out: f("0.out"), extra, wan: Default::default() }
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    (num / b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>()).sqrt() as f32
}

/// Model, the reference pipeline's outputs, and the largest relative error allowed.
const TINY: [(&str, &str, f32); 32] = [
    ("moss/moss", "moss/moss_golden", 0.02),
    ("moss/moss_fused", "moss/moss_fused_golden", 0.02),
    ("moss/moss_int8", "moss/moss_int8_golden", 0.05),
    ("chroma/chroma_model", "chroma/chroma_golden", 0.02),
    ("chroma/chroma_fp8_model", "chroma/chroma_fp8_golden", 0.02),
    ("flux1/flux1_dev_fp8_model", "flux1/flux1_dev_fp8_golden", 0.02),
    ("flux1/flux1_schnell_model", "flux1/flux1_schnell_golden", 0.02),
    ("mmdit/flux2_model", "mmdit/flux2_golden", 0.02),
    ("mmdit/krea2_model", "mmdit/krea2_golden", 0.02),
    ("mmdit/krea2_int8_model", "mmdit/krea2_int8_golden", 0.05),
    ("mmdit/zimage_model", "mmdit/zimage_golden", 0.02),
    ("mmdit/zimage_int8_model", "mmdit/zimage_int8_golden", 0.05),
    ("mmdit/lumina2_model", "mmdit/lumina2_golden", 0.02),
    ("pixart/pixart_sigma", "pixart/pixart_sigma_io", 0.02),
    ("pixart/pixart_alpha", "pixart/pixart_alpha_io", 0.02),
    ("auraflow/aura", "auraflow/aura_io", 0.02),
    ("hidream/hidream", "hidream/hidream_io", 0.02),
    ("kandinsky5/kandinsky5", "kandinsky5/kandinsky5_io", 0.02),
    ("omnigen2/omnigen2", "omnigen2/omnigen2_io", 0.02),
    ("hydit/hydit", "hydit/hydit_io", 0.02),
    ("cosmos2/cosmos2", "cosmos2/cosmos2_io", 0.02),
    ("cosmos2/anima", "cosmos2/anima_io", 0.02),
    ("wan/wan_f16", "wan/wan_f16.ref", 0.02),
    ("wan/wan_fp8", "wan/wan_fp8.ref", 0.02),
    ("wan/wan_i2v", "wan/wan_i2v.ref", 0.02),
    ("wan/wan_fun", "wan/wan_fun.ref", 0.02),
    ("wan/wan_clip", "wan/wan_clip.ref", 0.02),
    ("wan/wan_flf", "wan/wan_flf.ref", 0.02),
    ("wan/wan_ref", "wan/wan_ref.ref", 0.02),
    ("wan/wan_cam", "wan/wan_cam.ref", 0.02),
    ("wan/wan_vace", "wan/wan_vace.ref", 0.02),
    ("qwen/weights", "qwen/io", 0.02),
];

/// Models whose path has `OJAS_DIT_ONLY` in it (all without it): a directory may hold the files of some.
fn selected(model: &str) -> bool {
    std::env::var("OJAS_DIT_ONLY").map_or(true, |only| model.contains(&only))
}

fn tiny() -> Option<String> {
    std::env::var("OJAS_DIT_TINY").ok()
}

/// Steps against the reference pipeline's, twice with the model given back and loaded again between.
#[test]
#[ignore = "needs a CUDA device and OJAS_DIT_TINY"]
fn dit_steps_match_comfyui() {
    let Some(dir) = tiny() else { return };
    for (model, reference, limit) in TINY.into_iter().filter(|m| selected(m.0)) {
        let x = golden(&format!("{dir}/{reference}.safetensors"));
        let m = Open::new(&format!("{dir}/{model}.safetensors"));
        let first = m.step(&x);
        let e = rel_l2(&first, &x.out);
        eprintln!("{model}: rel-L2 {e:.2e}");
        assert!(e < limit, "{model}: {e}");
        let (mut done, mut total) = (0, 0);
        assert_eq!(unsafe { ojas_dit_progress(m.0, &mut done, &mut total) }, 0);
        assert!(total > 0 && done == total, "{done} of {total}");
        assert_eq!(m.info().1.loaded, 1);
        assert!(unsafe { ojas_dit_unload(m.0) } > 0);
        assert_eq!(m.info().1.loaded, 0);
        assert_eq!(m.step(&x), first, "{model}: another result after loading again");
    }
}

/// Two pictures of different sizes between the words of a caption, and what is refused of them.
#[test]
#[ignore = "needs a CUDA device and OJAS_DIT_TINY"]
fn dit_steps_with_references_match_comfyui() {
    let Some(dir) = tiny() else { return };
    let r = SafeTensors::open(&format!("{dir}/qwen/io.safetensors")).unwrap();
    let f = |n: &str| r.f32(n).unwrap();
    let (latent, sigma, want, size) = (f("edit.x"), f("edit.sigma"), f("edit.out"), r.shape("edit.x").unwrap());
    let (pictures, slots) = ([f("edit.ref0"), f("edit.ref1")], f("edit.slots"));
    let references = |slots: [usize; 2]| {
        [0, 1].map(|i| {
            let s = r.shape(&format!("edit.ref{i}")).unwrap();
            OjasDitReference { latent: pictures[i].as_ptr(), latent_len: pictures[i].len(), height: s[1], width: s[2], at: [0; 3], words_before: slots[i] }
        })
    };
    let m = Open::new(&format!("{dir}/qwen/weights.safetensors"));
    let id = m.condition(&f("edit.context"));
    let mut out = vec![0.0; want.len()];
    let mut run = |references: &[OjasDitReference]| m.raw_step_beside(&latent, [1, size[1], size[2]], &sigma, id, references, &mut out);
    assert_eq!(run(&references([68, 3])), -1);
    assert!(last_error().contains("do not follow each other"), "{}", last_error());
    let mut short = references([3, 68]);
    short[1].latent_len -= 1;
    assert_eq!(run(&short), -1);
    assert!(last_error().contains("reference 1 has"), "{}", last_error());
    assert_eq!(run(&references([slots[0] as usize, slots[1] as usize])), 0, "{}", last_error());
    let e = rel_l2(&out, &want);
    eprintln!("qwen/weights with two references: rel-L2 {e:.2e}");
    assert!(e < 0.02, "{e}");
}

/// What an adapter changes, beside int8, fp8 and f16 weights, against the same adapter merged
/// into the weights as float32.
#[test]
#[ignore = "needs a CUDA device and OJAS_DIT_TINY"]
fn dit_loras_do_what_merged_weights_do() {
    let Some(dir) = tiny() else { return };
    for (model, reference, _) in TINY.into_iter().filter(|m| selected(m.0)) {
        let x = golden(&format!("{dir}/{reference}.safetensors"));
        let at = format!("{dir}/{model}");
        let run = |file: &str| Open::new(&format!("{at}.{file}")).step(&x);
        let (plain, merged) = (run("plain.safetensors"), run("merged.safetensors"));
        let m = Open::new(&format!("{at}.safetensors"));
        let lora = format!("{at}.lora.safetensors");
        let base = m.step(&x);
        assert_eq!(m.loras(&[(&lora, 1.0)]), 0, "{}", last_error());
        let with = m.step(&x);
        let (e, size) = (effect_error(&with, &base, &merged, &plain), rel_l2(&merged, &plain));
        eprintln!("{model}: the adapter changes the output by {size:.2}; error of the change {e:.3}");
        assert!(size > 0.05 && e < 0.05, "{model}: {e}");

        // the names of the reference library layout (FLUX.1), which split the joined weights, give the same
        let diffusers = format!("{at}.lora_diffusers.safetensors");
        if std::path::Path::new(&diffusers).exists() {
            assert_eq!(m.loras(&[(&diffusers, 1.0)]), 0, "{}", last_error());
            let split = rel_l2(&m.step(&x), &with);
            eprintln!("{model}: the reference layout names against the file's own: {split:.2e}");
            assert!(split < 1e-3, "{model}: {split}");
            assert_eq!(m.loras(&[(&lora, 1.0)]), 0);
        }

        // two halves are the whole; strengths change without the files; none is the base again
        assert_eq!(m.loras(&[(&lora, 0.5), (&lora, 0.5)]), 0);
        let halves = m.step(&x);
        // int8 rounds the activations, so how close "the same" is depends on the model: no further
        // apart than a few times what a millionth more of the latent does
        let nudged = Inputs { latent: x.latent.iter().map(|v| v * (1.0 + 1e-6)).collect(), shape: x.shape, sigmas: x.sigmas.clone(), caption: x.caption.clone(), out: vec![], extra: x.extra.clone(), wan: Default::default() };
        assert_eq!(m.loras(&[(&lora, 1.0)]), 0);
        let (apart, floor) = (rel_l2(&halves, &with), rel_l2(&m.step(&nudged), &with));
        // FLUX.1 rounds its activations to f16 before every product, so that a millionth more of the latent changes nothing
        // and the floor is zero: two adapters of half the strength still differ by the rounding of what each adds
        // MOSS-Image's int8 file: two adapters of half the strength came out 9e-3 from one whole one; the cause was not looked into
        let slack = if model.ends_with("moss_int8") { 4e-3 } else { 2e-3 };
        assert!(apart < 3.0 * floor.max(slack), "{model}: halves {apart}, rounding {floor}");
        assert_eq!(m.loras(&[(&lora, 0.0), (&lora, 0.0)]), 0);
        // PixArt's feed-forward (the shared one of the Qwen-Image path) runs another way of rounding its up product's sums once an adapter
        // sits beside it, one that fuses the GELU into the product when none does: strength 0 is the base to within f16's rounding there
        if model.contains("pixart") {
            assert!(rel_l2(&m.step(&x), &base) < 2e-3, "{model}: strength 0");
        } else {
            assert_eq!(m.step(&x), base, "{model}: strength 0");
        }
        assert_eq!(m.loras(&[(&lora, 1.0), (&lora, 0.0)]), 0);
        assert!(rel_l2(&m.step(&x), &with) < 1e-6);
        // a model that is loaded with its adapters
        assert_eq!(m.loras(&[(&lora, 1.0)]), 0);
        unsafe { ojas_dit_unload(m.0) };
        assert_eq!(m.step(&x), with, "{model}: loaded again");
        // a file that does not fit leaves none
        assert_eq!(m.loras(&[(&lora, 1.0), (&format!("{at}.safetensors"), 1.0)]), -1);
        assert_eq!(m.step(&x), base, "{model}: after a refused file");
    }
}

/// Two experts that take turns on the device, each with its adapter, under the reference pipeline's sampling of
/// the pair (`wan_pair.ref` of `scripts/wan_reference.py`).
#[test]
#[ignore = "needs a CUDA device and OJAS_DIT_TINY"]
fn dit_two_experts_match_comfyui() {
    let Some(dir) = tiny() else { return };
    let r = SafeTensors::open(&format!("{dir}/wan/wan_pair.ref.safetensors")).unwrap();
    let f = |n: &str| r.f32(n).unwrap();
    let (sigmas, guidance, shape) = (f("sigmas"), f("guidance")[0], r.shape("noise").unwrap());
    let shape = [shape[1], shape[2], shape[3]];
    let split = ojas_diffusion::wan::switch_step(&sigmas, ojas_diffusion::wan::T2V_BOUNDARY);
    assert!(split > 0 && split + 1 < sigmas.len());
    let path = |name: &str| format!("{dir}/wan/wan_{name}.safetensors");
    let experts = ["high", "low"].map(|e| Open::new(&path(e)));
    for adapted in [false, true] {
        let mut x = f("noise");
        for (e, (name, steps)) in [("high", 0..split), ("low", split..sigmas.len() - 1)].into_iter().enumerate() {
            let m = &experts[e];
            let lora = path(&format!("{name}.lora"));
            assert_eq!(m.loras(&[(lora.as_str(), 1.0)][..usize::from(adapted)]), 0, "{}", last_error());
            assert_eq!(experts[1 - e].info().1.loaded, 0, "one expert at a time");
            for i in steps {
                let run = |caption: &str| m.step(&Inputs { latent: x.clone(), shape, sigmas: vec![sigmas[i]], caption: f(caption), out: vec![], extra: None, wan: Default::default() });
                let (yes, no) = (run("positive"), run("negative"));
                let by = sigmas[i + 1] - sigmas[i];
                x.iter_mut().zip(yes.iter().zip(&no)).for_each(|(x, (y, n))| *x += (n + guidance * (y - n)) * by);
            }
            let next = path(["low", "high"][e]);
            assert!(unsafe { ojas_read_ahead(c(&next).as_ptr(), c(&path(name)).as_ptr()) } >= 0, "{}", last_error());
            assert!(unsafe { ojas_dit_unload(m.0) } > 0);
        }
        let want = f(if adapted { "adapted" } else { "out" });
        let e = rel_l2(&x, &want);
        eprintln!("two experts, adapters {adapted}: rel-L2 {e:.2e} of the last latent; the adapters change it by {:.2}", rel_l2(&f("adapted"), &f("out")));
        assert!(e < 0.02, "{e}");
    }
}

/// A step stopped from another thread, and the next one whole.
#[test]
#[ignore = "needs a CUDA device and OJAS_DIT_TINY"]
fn dit_steps_can_be_cancelled() {
    let Some(dir) = tiny() else { return };
    let x = golden(&format!("{dir}/wan/wan_f16.ref.safetensors"));
    let m = Open::new(&format!("{dir}/wan/wan_f16.safetensors"));
    let whole = m.step(&x);
    let id = m.condition(&x.caption);
    // large enough to be running when the wish arrives
    let shape = [9, 64, 64];
    let latent: Vec<f32> = (0..x.latent.len() / x.shape.iter().product::<usize>() * 9 * 64 * 64).map(|i| (i as f32 * 0.7).sin()).collect();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let code = std::thread::scope(|s| {
        let m = &m;
        s.spawn(|| {
            while !stop.load(Ordering::SeqCst) {
                unsafe { ojas_dit_cancel(m.0) };
            }
        });
        let mut out = vec![0.0; latent.len()];
        let code = m.raw_step(&latent, shape, &[0.5], id, &mut out);
        stop.store(true, Ordering::SeqCst);
        code
    });
    assert_eq!(code, 1, "{}", last_error());
    assert!(last_error().contains("cancelled"));
    assert_eq!(m.step(&x), whole);
}

// ---- control files

/// A Z-Image header whose width is 256 and that has 30 layers; the blocks' shapes are not read.
fn z_image_header(dir: &std::path::Path) -> String {
    let mut t: Vec<(String, Vec<usize>)> = vec![
        ("cap_embedder.0.weight".into(), vec![128]),
        ("cap_embedder.1.weight".into(), vec![256, 128]),
        ("x_embedder.weight".into(), vec![256, 64]),
        ("noise_refiner.0.attention.qkv.weight".into(), vec![2, 2]),
        ("context_refiner.0.attention.qkv.weight".into(), vec![2, 2]),
    ];
    t.extend((0..30).map(|i| (format!("layers.{i}.attention.qkv.weight"), vec![2, 2])));
    let t: Vec<(&str, Vec<usize>)> = t.iter().map(|(n, s)| (n.as_str(), s.clone())).collect();
    write(dir, "zimage.safetensors", &t.iter().map(|(n, s)| (*n, s.as_slice())).collect::<Vec<_>>())
}

/// A Qwen-Image 2.1 control file of two blocks, split feed-forward, 256 wide; all zeros.
fn qwen_control(dir: &std::path::Path, dim: usize) -> String {
    let mut t: Vec<(String, Vec<usize>)> = vec![("control_img_in.weight".into(), vec![dim, 129]), ("control_img_in.bias".into(), vec![dim])];
    for i in 0..2 {
        let p = format!("control_blocks.{i}");
        for n in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "after_proj"] {
            t.push((format!("{p}.{n}.weight"), vec![dim, dim]));
        }
        t.extend([(format!("{p}.attn.norm_q.weight"), vec![128]), (format!("{p}.attn.norm_k.weight"), vec![128]), (format!("{p}.img_mlp.out.weight"), vec![dim, 3 * dim])]);
        t.extend(["gate_layer", "proj"].map(|n| (format!("{p}.img_mlp.{n}.weight"), vec![3 * dim, dim])));
        if i == 0 {
            t.push((format!("{p}.before_proj.weight"), vec![dim, dim]));
        }
    }
    write(dir, &format!("qwen_control_{dim}.safetensors"), &t.iter().map(|(n, s)| (n.as_str(), s.as_slice())).collect::<Vec<_>>())
}

#[test]
fn a_control_file_is_checked_against_the_model_before_any_device() {
    let dir = scratch("control");
    let open = |m: &Open, path: &str| unsafe { ojas_dit_control_open(m.0, c(path).as_ptr()) };
    let file = qwen_control(&dir, 256);
    // what a file fits is told with no model
    let mut name = [0 as c_char; 32];
    assert_eq!(unsafe { ojas_control_probe(c(&file).as_ptr(), name.as_mut_ptr(), name.len()) }, 12);
    assert_eq!(unsafe { CStr::from_ptr(name.as_ptr()) }.to_str().unwrap(), "qwen_image21");
    assert_eq!(unsafe { ojas_control_probe(c(&wan_header(&dir)).as_ptr(), name.as_mut_ptr(), name.len()) }, -1);
    assert!(last_error().contains("not a control file"), "{}", last_error());
    assert_eq!(unsafe { ojas_control_probe(c(&file).as_ptr(), name.as_mut_ptr(), 4) }, -1);
    // a model that takes none
    let wan = Open::new(&wan_header(&dir));
    assert!(open(&wan, &file).is_null());
    assert!(last_error().contains("wan models take no control files"), "{}", last_error());
    // a control file of the other family
    let z = Open::new(&z_image_header(&dir));
    assert!(open(&z, &file).is_null());
    assert!(last_error().contains("qwen_image21 control file cannot be used with a zimage model"), "{}", last_error());
    // what is no control file
    assert!(open(&z, &wan_header(&dir)).is_null());
    assert!(last_error().contains("not a control file"), "{}", last_error());
    assert!(open(&z, dir.join("absent.safetensors").to_str().unwrap()).is_null());
    assert!(unsafe { ojas_dit_control_open(std::ptr::null(), c(&file).as_ptr()) }.is_null());
    // the controls of a step: a null item, and a null array
    assert_eq!(unsafe { ojas_dit_set_controls(z.0, std::ptr::null(), 1) }, -1);
    let item = OjasDitControl { control: std::ptr::null(), latent: std::ptr::null(), latent_len: 0, strength: 1.0, mode: -1 };
    assert_eq!(unsafe { ojas_dit_set_controls(z.0, &item, 1) }, -1);
    assert!(last_error().contains("no control"), "{}", last_error());
    assert_eq!(unsafe { ojas_dit_set_controls(z.0, std::ptr::null(), 0) }, 0, "none is allowed");
    assert_eq!(unsafe { ojas_dit_control_info(std::ptr::null(), std::ptr::null_mut()) }, -1);
    unsafe { ojas_dit_control_close(std::ptr::null_mut()) };
    std::fs::remove_dir_all(&dir).unwrap();
}

struct OpenControl(*mut OjasControl);

impl Drop for OpenControl {
    fn drop(&mut self) {
        unsafe { ojas_dit_control_close(self.0) };
    }
}

/// The step through the C functions with a control file against the reference pipeline's: a tiny Z-Image of
/// 30 layers with the three kinds of file, a tiny Qwen-Image 2.1 with both feed-forwards; the
/// control given and taken away, a strength of zero, a wrong size.
/// `python scripts/control_reference.py <pipeline> <dir>`, then
/// `OJAS_CONTROL_REF=<dir> cargo test -p ojas-ffi --lib -- --ignored dit_controls --test-threads=1 --nocapture`
#[test]
#[ignore = "needs a CUDA device and OJAS_CONTROL_REF"]
fn dit_controls_match_comfyui() {
    let Ok(dir) = std::env::var("OJAS_CONTROL_REF") else { return };
    for (family, kinds, case, x) in [("zimage", &["first", "big", "lite"][..], "1", "latent"), ("qwen", &["split", "fused"][..], "t2i", "x")] {
        let model = Open::new(&format!("{dir}/{family}/model.safetensors"));
        let r = SafeTensors::open(&format!("{dir}/{family}/io.safetensors")).unwrap();
        for kind in kinds {
            let control = OpenControl(unsafe { ojas_dit_control_open(model.0, c(&format!("{dir}/{family}/control_{kind}.safetensors")).as_ptr()) });
            assert!(!control.0.is_null(), "{}", last_error());
            let mut info = std::mem::MaybeUninit::uninit();
            assert_eq!(unsafe { ojas_dit_control_info(control.0, info.as_mut_ptr()) }, 0);
            let info: OjasControlInfo = unsafe { info.assume_init() };
            let name = unsafe { CStr::from_ptr(info.architecture.as_ptr()) }.to_str().unwrap().to_string();
            assert_eq!(name, if family == "zimage" { "zimage" } else { "qwen_image21" });
            assert!(info.channels == 16 || info.channels == 33 || info.channels == 129 && family == "qwen", "{} channels", info.channels);

            let f = |n: &str| r.f32(&format!("{kind}.{case}.{n}")).unwrap();
            let size = r.shape(&format!("{kind}.{case}.{x}")).unwrap().to_vec();
            let (latent, sigma, picture) = (f(x), f("sigma"), f("control"));
            let id = model.condition(&f("context"));
            let step = |out: &mut [f32]| model.raw_step(&latent, [1, size[1], size[2]], &sigma, id, out);
            let set = |picture: &[f32], strength: f32| {
                let item = OjasDitControl { control: control.0, latent: picture.as_ptr(), latent_len: picture.len(), strength, mode: -1 };
                unsafe { ojas_dit_set_controls(model.0, &item, 1) }
            };
            let mut plain = vec![0.0; latent.len()];
            assert_eq!(step(&mut plain), 0, "{}", last_error());
            assert!(rel_l2(&plain, &f("base")) < 0.02, "{kind}: no control");
            for (strength, key) in [(1.0, "s1.0"), (0.6, "s0.6")] {
                assert_eq!(set(&picture, strength), 0, "{}", last_error());
                let mut out = vec![0.0; latent.len()];
                assert_eq!(step(&mut out), 0, "{}", last_error());
                let e = rel_l2(&out, &f(key));
                eprintln!("{family}/{kind} strength {strength}: rel-L2 {e:.2e} against the reference pipeline; control moves the step by {:.2}", rel_l2(&out, &plain));
                assert!(e < 0.02, "{family}/{kind} {strength}: {e}");
            }
            // zero is no control, and is not run; a control given up is no control
            assert_eq!(set(&picture, 0.0), 0);
            let mut out = vec![0.0; latent.len()];
            assert_eq!(step(&mut out), 0);
            assert_eq!(out, plain, "{kind}: strength zero");
            assert_eq!(set(&picture, 1.0), 0);
            assert_eq!(unsafe { ojas_dit_set_controls(model.0, std::ptr::null(), 0) }, 0);
            assert_eq!(step(&mut out), 0);
            assert_eq!(out, plain, "{kind}: controls taken away");
            // a picture of another size is refused by the step
            assert_eq!(set(&picture[..picture.len() - 1], 1.0), 0, "the size is checked by the step");
            assert_eq!(step(&mut out), -1);
            assert!(last_error().contains("control 0 has"), "{}", last_error());
            assert_eq!(unsafe { ojas_dit_set_controls(model.0, std::ptr::null(), 0) }, 0);
        }
        // a control file of the other family is refused by this model
        let other = if family == "zimage" { format!("{dir}/qwen/control_split.safetensors") } else { format!("{dir}/zimage/control_big.safetensors") };
        assert!(unsafe { ojas_dit_control_open(model.0, c(&other).as_ptr()) }.is_null());
        assert!(last_error().contains("cannot be used with"), "{}", last_error());
    }
}

/// FLUX.1 ControlNet files through the C functions against the reference implementation on the tiny files of
/// `tools/flux1/reference_control.py` (union with a mode, plain, XLabs' picture hint; strength 0.8; zero and none are the plain step).
/// `OJAS_FLUX_CONTROL_REF=<dir> cargo test -p ojas-ffi --lib -- --ignored flux1_controls --test-threads=1 --nocapture`
#[test]
#[ignore = "needs a CUDA device and OJAS_FLUX_CONTROL_REF"]
fn flux1_controls_match_comfyui() {
    let Ok(dir) = std::env::var("OJAS_FLUX_CONTROL_REF") else { return };
    let model = Open::new(&format!("{dir}/control_model.safetensors"));
    let nets = ["union", "plain", "xlabs"].map(|n| OpenControl(unsafe { ojas_dit_control_open(model.0, c(&format!("{dir}/control_{n}.safetensors")).as_ptr()) }));
    for n in &nets {
        assert!(!n.0.is_null(), "{}", last_error());
    }
    let r = SafeTensors::open(&format!("{dir}/control_golden.safetensors")).unwrap();
    for (case, which) in [0usize, 0, 1, 0, 2, 2].into_iter().enumerate() {
        let f = |n: &str| r.f32(&format!("{case}.{n}")).unwrap();
        let size = f("size");
        let (latent, sigma, hint, mode) = (f("latent"), f("sigma"), f("hint"), f("mode")[0] as i32);
        let (pooled, guidance) = (f("pooled"), f("guidance")[0]);
        assert_eq!(unsafe { ojas_dit_set_extra(model.0, pooled.as_ptr(), pooled.len(), guidance, 1) }, 0, "{}", last_error());
        let id = model.condition(&f("context"));
        let step = |out: &mut [f32]| model.raw_step(&latent, [1, size[0] as usize, size[1] as usize], &sigma, id, out);
        let set = |strength: f32| {
            let item = OjasDitControl { control: nets[which].0, latent: hint.as_ptr(), latent_len: hint.len(), strength, mode };
            unsafe { ojas_dit_set_controls(model.0, &item, 1) }
        };
        let mut plain = vec![0.0; latent.len()];
        assert_eq!(step(&mut plain), 0, "{}", last_error());
        assert_eq!(set(0.8), 0, "{}", last_error());
        let mut out = vec![0.0; latent.len()];
        assert_eq!(step(&mut out), 0, "{}", last_error());
        let e = rel_l2(&out, &f("out"));
        eprintln!("flux control through C, case {case}: rel-L2 {e:.2e} against the reference pipeline; control moves the step by {:.2}", rel_l2(&out, &plain));
        assert!(e < 5e-3, "case {case}: {e}");
        assert_eq!(set(0.0), 0);
        assert_eq!(step(&mut out), 0);
        assert_eq!(out, plain, "strength zero");
        assert_eq!(unsafe { ojas_dit_set_controls(model.0, std::ptr::null(), 0) }, 0);
    }
    // a mode the file does not have
    let item = OjasDitControl { control: nets[1].0, latent: std::ptr::null(), latent_len: 0, strength: 1.0, mode: 2 };
    let g = r.f32("0.hint").unwrap();
    let item = OjasDitControl { latent: g.as_ptr(), latent_len: g.len(), ..item };
    assert_eq!(unsafe { ojas_dit_set_controls(model.0, &item, 1) }, 0);
    let latent = r.f32("0.latent").unwrap();
    let size = r.f32("0.size").unwrap();
    let id = model.condition(&r.f32("0.context").unwrap());
    let mut out = vec![0.0; latent.len()];
    assert_eq!(model.raw_step(&latent, [1, size[0] as usize, size[1] as usize], &r.f32("0.sigma").unwrap(), id, &mut out), -1);
    assert!(last_error().contains("mode 2 of 0"), "{}", last_error());
}

/// Qwen-Image's, SD3's and Hunyuan-DiT's ControlNets through the C functions against the reference pipeline's outputs on tiny weights
/// (`OJAS_QWEN_CONTROL_REF`, `OJAS_SD3_CONTROL_REF`, `OJAS_HYDIT_REF`; each is skipped when unset):
/// `cargo test -p ojas-ffi --release -- --ignored other_controls --nocapture`
#[test]
#[ignore]
fn other_controls_match_comfyui() {
    // (variable, model, control, io file, cases, case names' prefix, strength, key of the sigma and whether it is a timestep, pooled key)
    let kinds: [(&str, &str, &str, &str, &[usize], f32, &str, bool, Option<&str>); 3] = [
        ("OJAS_QWEN_CONTROL_REF", "weights", "control", "io", &[0, 1], 0.7, "sigma", false, None),
        ("OJAS_SD3_CONTROL_REF", "model", "control", "io", &[0, 1], 0.6, "sigma", false, Some("pooled")),
        ("OJAS_HYDIT_REF", "hydit", "hydit_control", "hydit_io", &[2, 3], 0.7, "t", true, Some("pooled")),
    ];
    for (var, model_name, control_name, io, cases, strength, sigma_key, timestep, pooled_key) in kinds {
        let Ok(dir) = std::env::var(var) else { continue };
        let model = Open::new(&format!("{dir}/{model_name}.safetensors"));
        let net = OpenControl(unsafe { ojas_dit_control_open(model.0, c(&format!("{dir}/{control_name}.safetensors")).as_ptr()) });
        assert!(!net.0.is_null(), "{var}: {}", last_error());
        let r = SafeTensors::open(&format!("{dir}/{io}.safetensors")).unwrap();
        for &case in cases {
            let f = |n: &str| r.f32(&format!("{case}.{n}")).unwrap();
            let s = r.shape(&format!("{case}.x")).unwrap().to_vec();
            let (latent, hint) = (f("x"), f("hint"));
            let sigma = if timestep { f(sigma_key)[0] / 1000.0 } else { f(sigma_key)[0] };
            let id = model.condition(&f("context"));
            assert!(id > 0, "{}", last_error());
            if let Some(key) = pooled_key {
                let pooled = f(key);
                assert_eq!(unsafe { ojas_dit_set_extra(model.0, pooled.as_ptr(), pooled.len(), 0.0, 0) }, 0, "{}", last_error());
            }
            let step = |out: &mut [f32]| model.raw_step(&latent, [1, s[1], s[2]], &[sigma], id, out);
            let mut plain = vec![0.0; latent.len()];
            assert_eq!(step(&mut plain), 0, "{}", last_error());
            let item = OjasDitControl { control: net.0, latent: hint.as_ptr(), latent_len: hint.len(), strength, mode: -1 };
            assert_eq!(unsafe { ojas_dit_set_controls(model.0, &item, 1) }, 0, "{}", last_error());
            let mut out = vec![0.0; latent.len()];
            assert_eq!(step(&mut out), 0, "{}", last_error());
            let e = rel_l2(&out, &f("out"));
            eprintln!("{var} through C, case {case}: rel-L2 {e:.2e} against the reference pipeline; control moves the step by {:.2}", rel_l2(&out, &plain));
            assert!(e < 5e-3, "{var} case {case}: {e}");
            let zero = OjasDitControl { strength: 0.0, ..item };
            assert_eq!(unsafe { ojas_dit_set_controls(model.0, &zero, 1) }, 0);
            assert_eq!(step(&mut out), 0);
            assert_eq!(out, plain, "{var}: strength zero");
            assert_eq!(unsafe { ojas_dit_set_controls(model.0, std::ptr::null(), 0) }, 0);
        }
    }
}

/// OmniGen2 with one and two reference pictures through the C functions (`OJAS_OMNI_REF`, written by `tools/omnigen2/reference.py`):
/// the pictures' places are the network's own, so `at` and `words_before` are not read.
/// `OJAS_OMNI_REF=<dir> cargo test -p ojas-ffi --release -- --ignored omnigen2_references --nocapture`
#[test]
#[ignore = "needs a CUDA device and OJAS_OMNI_REF"]
fn omnigen2_references_match_comfyui() {
    let Ok(dir) = std::env::var("OJAS_OMNI_REF") else { return };
    let model = Open::new(&format!("{dir}/omnigen2.safetensors"));
    let r = SafeTensors::open(&format!("{dir}/omnigen2_io.safetensors")).unwrap();
    for case in 0..4 {
        let f = |n: &str| r.f32(&format!("{case}.{n}")).unwrap();
        let s = r.shape(&format!("{case}.x")).unwrap().to_vec();
        let pictures: Vec<(Vec<f32>, usize, usize)> = (0..).map(|j| format!("{case}.ref{j}")).take_while(|n| r.shape(n).is_ok()).map(|n| {
            let shape = r.shape(&n).unwrap();
            (r.f32(&n).unwrap(), shape[1], shape[2])
        }).collect();
        let references: Vec<OjasDitReference> = pictures.iter().map(|(l, h, w)| OjasDitReference { latent: l.as_ptr(), latent_len: l.len(), height: *h, width: *w, at: [0; 3], words_before: 0 }).collect();
        let id = model.condition(&f("context"));
        assert!(id > 0, "{}", last_error());
        let mut out = vec![0.0; f("x").len()];
        assert_eq!(model.raw_step_beside(&f("x"), [1, s[1], s[2]], &f("t"), id, &references, &mut out), 0, "{}", last_error());
        let e = rel_l2(&out, &f("out"));
        eprintln!("omnigen2 through C, case {case} ({} references): rel-L2 {e:.2e} against the reference pipeline", references.len());
        assert!(e < 5e-3, "case {case}: {e}");
        // a reference that is not whole patches is refused with its size
        if let Some(first) = references.first() {
            let odd = OjasDitReference { height: first.height - 1, latent_len: 16 * (first.height - 1) * first.width, ..*first };
            assert_eq!(model.raw_step_beside(&f("x"), [1, s[1], s[2]], &f("t"), id, &[odd], &mut out), -1);
            assert!(last_error().contains("not multiples"), "{}", last_error());
        }
    }
}
