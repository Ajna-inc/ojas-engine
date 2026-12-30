//! The FLUX.2 and Krea-2 transformers on the GPU. The tiny models and their the reference pipeline outputs
//! come from `tools/mmdit/reference.py tiny <pipeline> <dir>`:
//! `OJAS_MMDIT_GOLDEN=<dir> cargo test -p ojas-cuda --release --test mmdit_gpu -- --ignored --nocapture --test-threads=1`
//! A released checkpoint is checked the same way against `reference.py real ...`'s dump:
//! `OJAS_FLUX2_MODEL` / `OJAS_KREA2_MODEL` name the safetensors file and `OJAS_MMDIT_DUMP`
//! the directory holding `flux2_dump.safetensors` / `krea2_dump.safetensors`.
//! A test whose variables are not set passes without running.

use std::time::Instant;

use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn weights(path: &str) -> Gguf {
    Gguf::open_safetensors(path, "model.diffusion_model.").unwrap()
}

/// Every case of `file` through `step`, each twice: the second is the time without the first
/// call's kernel compiles.
fn check(file: &str, limit: f32, mut step: impl FnMut(&[f32], usize, usize, f32, &[f32]) -> Vec<f32>) {
    let golden = SafeTensors::open(file).unwrap();
    for case in (0..).take_while(|c| golden.shape(&format!("{c}.out")).is_ok()) {
        let f = |n: &str| golden.f32(&format!("{case}.{n}")).unwrap();
        let (latent, context, size, sigma, expected) = (f("latent"), f("context"), f("size"), f("sigma")[0], f("out"));
        let mut run = || step(&latent, size[0] as usize, size[1] as usize, sigma, &context);
        // a transformer that records its step runs the first of a size as it always does, records
        // the second and replays the third: every one must be right, and the same
        let first = run();
        let e = rel_l2(&first, &expected);
        assert!(e < limit, "first step: rel-L2 {e}");
        let again = run();
        let start = Instant::now();
        let out = run();
        let seconds = start.elapsed().as_secs_f64();
        let e = rel_l2(&out, &expected);
        let apart = rel_l2(&again, &first).max(rel_l2(&out, &first));
        eprintln!("{file} case {case}: rel-L2 {e:.2e}, {seconds:.3} s a step, steps differ by {apart:.1e}");
        assert!(e < limit, "rel-L2 {e}");
        assert!(rel_l2(&again, &expected) < limit, "second step");
        assert!(apart < 1e-5, "the steps of one input differ by {apart}");
    }
}

fn flux2(model: &str, file: &str) {
    let mut gpu = CudaGpu::new(0).unwrap();
    let dit = LtxGpu::new(&mut gpu).unwrap();
    let start = Instant::now();
    let f = dit.load_flux2(&mut weights(model)).unwrap();
    eprintln!("{model}: loaded in {:.1} s", start.elapsed().as_secs_f64());
    check(file, 0.02, |latent, h, w, sigma, context| {
        let text = dit.flux2_text(&f, context).unwrap();
        dit.flux2_step(&f, latent, h, w, sigma, &text).unwrap()
    });
}

fn krea2(model: &str, file: &str, limit: f32) {
    let mut gpu = CudaGpu::new(0).unwrap();
    let dit = LtxGpu::new(&mut gpu).unwrap();
    let start = Instant::now();
    let k = dit.load_krea2(&mut weights(model)).unwrap();
    eprintln!("{model}: loaded in {:.1} s", start.elapsed().as_secs_f64());
    check(file, limit, |latent, h, w, sigma, context| {
        let text = dit.krea2_text(&k, context).unwrap();
        dit.krea2_step(&k, latent, h, w, sigma, &text).unwrap()
    });
}

fn zimage(model: &str, file: &str, limit: f32) {
    let mut gpu = CudaGpu::new(0).unwrap();
    let dit = LtxGpu::new(&mut gpu).unwrap();
    let start = Instant::now();
    let z = dit.load_zimage(&mut weights(model)).unwrap();
    eprintln!("{model}: loaded in {:.1} s", start.elapsed().as_secs_f64());
    check(file, limit, |latent, h, w, sigma, context| dit.zimage_step(&z, latent, h, w, sigma, context).unwrap());
}

#[test]
#[ignore]
fn zimage_tiny() {
    let Ok(dir) = std::env::var("OJAS_MMDIT_GOLDEN") else { return };
    for (name, limit) in [("zimage", 0.02), ("zimage_int8", 0.05)] {
        zimage(&format!("{dir}/{name}_model.safetensors"), &format!("{dir}/{name}_golden.safetensors"), limit);
    }
}

#[test]
#[ignore]
fn flux2_tiny() {
    let Ok(dir) = std::env::var("OJAS_MMDIT_GOLDEN") else { return };
    flux2(&format!("{dir}/flux2_model.safetensors"), &format!("{dir}/flux2_golden.safetensors"));
}

/// Blocks streamed from the file (int8 rows kept in host memory, uploaded for each step) give the very steps resident ones do, and
/// both are within int8's distance of the reference pipeline's.
#[test]
#[ignore]
fn flux2_tiny_streamed_blocks_equal_resident_ones() {
    use ojas_cuda::flux2::{block_bytes, Keep};
    let Ok(dir) = std::env::var("OJAS_MMDIT_GOLDEN") else { return };
    let model = format!("{dir}/flux2_model.safetensors");
    let golden = SafeTensors::open(&format!("{dir}/flux2_golden.safetensors")).unwrap();
    let mut gpu = CudaGpu::new(0).unwrap();
    let dit = LtxGpu::new(&mut gpu).unwrap();
    ojas_cuda::ltx::set_int8_at_load(true);
    let config = ojas_diffusion::flux2::Config::from_weights(&weights(&model)).unwrap();
    let (double, single) = block_bytes(&config);
    eprintln!("{} double and {} single blocks, {double} and {single} bytes each as int8", config.double, config.single);
    // all, none, one double block and some singles, and every double with one single
    let cases = [Keep::All, Keep::Bytes(0), Keep::Bytes(double + single), Keep::Bytes(config.double as u64 * double + single)];
    let mut first: Option<Vec<f32>> = None;
    for keep in cases {
        let f = dit.load_flux2_keeping(&mut weights(&model), &model, "model.diffusion_model.", keep).unwrap();
        let f_ = |n: &str| golden.f32(&format!("0.{n}")).unwrap();
        let (latent, context, size, sigma, expected) = (f_("latent"), f_("context"), f_("size"), f_("sigma")[0], f_("out"));
        let text = dit.flux2_text(&f, &context).unwrap();
        // twice: the second step uses the host copies made by the first
        let a = dit.flux2_step(&f, &latent, size[0] as usize, size[1] as usize, sigma, &text).unwrap();
        let b = dit.flux2_step(&f, &latent, size[0] as usize, size[1] as usize, sigma, &text).unwrap();
        let e = rel_l2(&a, &expected);
        eprintln!("{keep:?}: rel-L2 {e:.2e} against the reference pipeline, the second step differs by {:.1e}", rel_l2(&b, &a));
        assert!(e < 0.05, "{keep:?}: {e}");
        assert_eq!(a, b, "{keep:?}: the second step");
        match &first {
            None => first = Some(a),
            Some(first) => assert_eq!(&a, first, "{keep:?}: streamed blocks differ from resident ones"),
        }
    }
    ojas_cuda::ltx::set_int8_at_load(false);
}

#[test]
#[ignore]
fn krea2_tiny() {
    let Ok(dir) = std::env::var("OJAS_MMDIT_GOLDEN") else { return };
    for (name, limit) in [("krea2", 0.02), ("krea2_int8", 0.05)] {
        krea2(&format!("{dir}/{name}_model.safetensors"), &format!("{dir}/{name}_golden.safetensors"), limit);
    }
}

#[test]
#[ignore]
fn flux2_checkpoint() {
    let (Ok(model), Ok(dir)) = (std::env::var("OJAS_FLUX2_MODEL"), std::env::var("OJAS_MMDIT_DUMP")) else { return };
    flux2(&model, &format!("{dir}/flux2_dump.safetensors"));
}

#[test]
#[ignore]
fn krea2_checkpoint() {
    let (Ok(model), Ok(dir)) = (std::env::var("OJAS_KREA2_MODEL"), std::env::var("OJAS_MMDIT_DUMP")) else { return };
    krea2(&model, &format!("{dir}/krea2_dump.safetensors"), 0.1);
}
