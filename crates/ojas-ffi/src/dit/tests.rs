//! Through the C functions, as a caller has them. The first group reads headers only; the
//! second needs a CUDA device and the small models that these write (on the CPU):
//!
//! ```text
//! python -I tools/mmdit/reference.py tiny <the reference implementation> <dir>/mmdit
//! python -I scripts/wan_reference.py <the reference implementation> <dir>/wan
//! python scripts/qwen_image21_reference.py <the reference implementation> <dir>/qwen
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
        let mut out = vec![0.0; x.latent.len()];
        let id = self.condition(&x.caption);
        assert!(id > 0, "{}", last_error());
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
}

/// The first case the reference implementation's outputs were written for.
fn golden(file: &str) -> Inputs {
    let r = SafeTensors::open(file).unwrap();
    let f = |n: &str| r.f32(n).unwrap();
    if file.contains("/wan/") {
        let s = r.shape("latent").unwrap();
        Inputs { latent: f("latent"), shape: [s[1], s[2], s[3]], sigmas: f("sigmas"), caption: f("caption"), out: f("out") }
    } else if file.contains("/qwen/") {
        let s = r.shape("t2i.x").unwrap();
        Inputs { latent: f("t2i.x"), shape: [1, s[1], s[2]], sigmas: f("t2i.sigma"), caption: f("t2i.context"), out: f("t2i.out") }
    } else {
        let s = f("0.size");
        Inputs { latent: f("0.latent"), shape: [1, s[0] as usize, s[1] as usize], sigmas: f("0.sigma")[..1].to_vec(), caption: f("0.context"), out: f("0.out") }
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    (num / b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>()).sqrt() as f32
}

/// Model, the reference implementation's outputs, and the largest relative error allowed.
const TINY: [(&str, &str, f32); 8] = [
    ("mmdit/flux2_model", "mmdit/flux2_golden", 0.02),
    ("mmdit/krea2_model", "mmdit/krea2_golden", 0.02),
    ("mmdit/krea2_int8_model", "mmdit/krea2_int8_golden", 0.05),
    ("mmdit/zimage_model", "mmdit/zimage_golden", 0.02),
    ("mmdit/zimage_int8_model", "mmdit/zimage_int8_golden", 0.05),
    ("wan/wan_f16", "wan/wan_f16.ref", 0.02),
    ("wan/wan_fp8", "wan/wan_fp8.ref", 0.02),
    ("qwen/weights", "qwen/io", 0.02),
];

fn tiny() -> Option<String> {
    std::env::var("OJAS_DIT_TINY").ok()
}

/// Steps against the reference implementation's, twice with the model given back and loaded again between.
#[test]
#[ignore = "needs a CUDA device and OJAS_DIT_TINY"]
fn dit_steps_match_reference() {
    let Some(dir) = tiny() else { return };
    for (model, reference, limit) in TINY {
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
fn dit_steps_with_references_match_reference() {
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
    for (model, reference, _) in TINY {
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

        // two halves are the whole; strengths change without the files; none is the base again
        assert_eq!(m.loras(&[(&lora, 0.5), (&lora, 0.5)]), 0);
        let halves = m.step(&x);
        // int8 rounds the activations, so how close "the same" is depends on the model: no further
        // apart than a few times what a millionth more of the latent does
        let nudged = Inputs { latent: x.latent.iter().map(|v| v * (1.0 + 1e-6)).collect(), shape: x.shape, sigmas: x.sigmas.clone(), caption: x.caption.clone(), out: vec![] };
        assert_eq!(m.loras(&[(&lora, 1.0)]), 0);
        let (apart, floor) = (rel_l2(&halves, &with), rel_l2(&m.step(&nudged), &with));
        assert!(apart < 3.0 * floor, "{model}: halves {apart}, rounding {floor}");
        assert_eq!(m.loras(&[(&lora, 0.0), (&lora, 0.0)]), 0);
        assert_eq!(m.step(&x), base, "{model}: strength 0");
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

/// Two experts that take turns on the device, each with its adapter, under the reference implementation's sampling of
/// the pair (`wan_pair.ref` of `scripts/wan_reference.py`).
#[test]
#[ignore = "needs a CUDA device and OJAS_DIT_TINY"]
fn dit_two_experts_match_reference() {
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
                let run = |caption: &str| m.step(&Inputs { latent: x.clone(), shape, sigmas: vec![sigmas[i]], caption: f(caption), out: vec![] });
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
