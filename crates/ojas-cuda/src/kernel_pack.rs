//! What a kernel pack holds: every source a model can ask Ojas's own driver for, so that a run
//! needs no compiler (see `kernel_cache`, `OJAS_KERNEL_PACK`).
//!
//! Sources come from three places. The families are fixed (the speech models' Whisper kernels are one of them; the
//! text-to-speech, audio-codec and audio-token kernels are one source each, added below). The matrix multiplies joined to the
//! convolution kernels are one fixed int8 source, and a half source for each shape with a general one
//! behind it, which is what a pack has. The driver's zeroing kernel is `own.rs`'s, and whoever
//! makes the pack passes it. Not in a pack, because they are made for one shape and nothing stands
//! in for them: the convolutions of the vision models (`conv::ConvPlan`, `ojas-vision`'s joined
//! steps). The wide tile of the UNet and the autoencoders (`vae::Tile`) is also made for a shape; without it the
//! 128-row tile runs, slower.
//! `OJAS_CUDA_WATCHDOG` and `OJAS_NVRTC_OPTS` change every kernel and need the compiler.

use crate::{conv, kernel_cache, kernels};
use anyhow::{Context, Result};
use std::path::Path;

/// Half multiplies that have a kernel of their own in a pack, `(n, k, bias)`: those of every block of the
/// released transformers with half weights, FLUX.2 klein 4B and Wan 2.2 5B. The general kernel takes 6 to 13%
/// longer for them (measured on a 3090 Ti); it does the layers outside the blocks and LoRAs of every rank.
const HALF_SHAPES: [(usize, usize, bool); 8] = [
    (3072, 3072, false), (9216, 3072, false), (3072, 9216, false), (27648, 3072, false), (3072, 12288, false),
    (3072, 3072, true), (14336, 3072, true), (3072, 14336, true),
];

/// (name, source) of everything in a pack but the driver's zeroing kernel.
pub fn sources() -> Vec<(String, String)> {
    let mut all: Vec<(String, String)> = kernels::families().map(|(name, source)| (format!("family {name}"), source.to_string())).collect();
    all.sort();
    all.push(("int8 convolution".into(), kernels::q8::source()));
    all.push(("int8 matmul".into(), conv::matmul_int8_source()));
    all.push(("half matmul".into(), conv::matmul_half_source(None, false).0));
    for (n, k, bias) in HALF_SHAPES {
        all.push((format!("half matmul {n} x {k}, bias {bias}"), conv::matmul_half_source(Some((n, k, bias)), false).0));
    }
    all.push(("half matmul, f32 sums".into(), conv::matmul_half_source(None, true).0));
    // the speech models: one source each, whatever the shape (the Whisper kernels are the `whisper`
    // family above)
    all.push(("text to speech".into(), crate::tts_kernels::SRC.to_string()));
    all.push(("audio codec".into(), crate::snac_kernels::SRC.to_string()));
    all.push(("audio-token language model".into(), crate::tts_llm_kernels::SRC.to_string()));
    // the same kernels with the rotation in 32-bit floats, which the Rumik model asks for
    all.push(("audio-token language model, 32-bit rotation".into(), format!("#define ROPE_F32 1\n{}", crate::tts_llm_kernels::SRC)));
    // the Mimi codec (built on the codec source above), the MioCodec decoder, and the Qwen3 head norms
    all.push(("audio codec, Mimi".into(), format!("{}\n{}", crate::snac_kernels::SRC, crate::mimi_kernels::SRC)));
    all.push(("audio codec, Mio".into(), crate::miocodec_kernels::SRC.to_string()));
    all.push(("audio-token language model, head norms".into(), crate::tts_mio_kernels::SRC.to_string()));
    all
}

/// Whether the source called `name` is made for cards of `arch` ("sm_86"). The NVFP4 kernels use
/// instructions of compute capability 12.0 and refuse to compile for anything older; a card without
/// them runs none of the models that need them.
pub fn suits(name: &str, arch: &str) -> bool {
    let capability: u32 = arch.trim_start_matches("sm_").trim_end_matches(|c: char| c.is_ascii_alphabetic()).parse().unwrap_or(0);
    capability >= 120 || !name.starts_with("family nv4")
}

/// Compiles what the pack in `dir` lacks of `sources` for `arch` ("sm_86"), or takes it from the cache.
pub fn write(dir: &Path, sources: &[(String, String)], arch: &str) -> Result<()> {
    let include = crate::device::include_paths();
    for (name, source) in sources {
        kernel_cache::write_pack(dir, source, arch, &include).with_context(|| name.clone())?;
    }
    Ok(())
}

/// The names of `sources` that the pack in `dir` does not have.
pub fn missing<'a>(dir: &Path, sources: &'a [(String, String)], arch: &str) -> Vec<&'a str> {
    sources.iter().filter(|(_, source)| !kernel_cache::in_pack(dir, source, arch)).map(|(name, _)| name.as_str()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nvfp4_kernels_are_for_sm_120_only() {
        assert!(!suits("family nv4", "sm_86") && !suits("family nv4_step", "sm_89") && !suits("family nv4", "sm_90"));
        assert!(suits("family nv4", "sm_120") && suits("family nv4", "sm_120a"));
        assert!(suits("family gemv", "sm_86") && suits("int8 matmul", "sm_89"));
    }

    /// The crate's files, without their tests.
    fn code() -> Vec<(String, String)> {
        fn walk(dir: &Path, out: &mut Vec<(String, String)>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    let code = text.split("\n#[cfg(test)]\nmod ").next().unwrap().to_string();
                    out.push((path.strip_prefix(env!("CARGO_MANIFEST_DIR")).unwrap().display().to_string(), code));
                }
            }
        }
        let mut out = Vec::new();
        walk(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut out);
        walk(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../ojas-ffi/src"), &mut out);
        out.sort();
        out
    }

    /// Every place that asks for a kernel by its source. A new one fails here until its sources are
    /// in `sources`, or have something in the pack to stand in for them, or are said above to need the compiler.
    #[test]
    fn every_way_to_a_kernel_is_accounted_for() {
        let known = [
            ("src/conv.rs", "kept_pipeline(intern(matmul_int8_source())", 1),
            // for a shape, then the general one
            ("src/conv.rs", "kept_pipeline(intern(source), &entry)", 5),
            ("src/conv.rs", "kept_pipeline(intern(general), &entry)", 1),
            // the transposed-weight multiply of the Qwen-Image speed work: made by the compiler, not in a pack yet
            ("src/conv.rs", "kept_pipeline(intern(format!(\"#define OJAS_TN_MATMUL", 1),
            ("src/conv.rs", "kept_pipeline(intern(crate::kernels::q8::source())", 2),
            // the speech models' own kernels (text to speech, the audio codec, the audio-token language
            // model): one source each, in `sources`
            ("src/snac.rs", "kept_pipeline(SRC, e)", 1),
            ("src/tts.rs", "kept_pipeline(SRC, e)", 1),
            ("src/tts_llm.rs", "kept_pipeline(&src, e)", 1),
            ("src/tts_llm.rs", "kept_pipeline(MIO_SRC, \"mio_qknorm\")", 1),
            ("src/mimi.rs", "kept_pipeline(&src, e)", 1),
            ("src/miocodec.rs", "kept_pipeline(SRC, e)", 1),
            // the 128-row tile stands in
            ("src/vae.rs", "kept_pipeline(&source, &entry)", 1),
            // the device's own plumbing
            ("src/device.rs", "kept_pipeline(source, entry)", 1),
            ("src/device.rs", "kept_pipeline(&self", 1),
            ("src/device.rs", "generated_pipeline(&self", 1),
        ];
        let calls = |text: &str| text.matches("kept_pipeline(").count() + text.matches("generated_pipeline(").count();
        for (file, text) in code() {
            let text = if file.ends_with("kernel_pack.rs") { String::new() } else { text };
            let mut expected = 0;
            for (_, call, times) in known.iter().filter(|(f, ..)| *f == file) {
                assert_eq!(text.matches(call).count(), *times, "{file}: {call}");
                expected += times;
            }
            assert_eq!(calls(&text), expected, "{file} asks for a kernel in a new way: is its source in a kernel pack?");
            // uncached, so in no pack
            assert!(!text.contains("gpu.pipeline("), "{file} compiles a kernel that no cache keeps");
        }
    }

    /// Whatever the models' shapes are, what their multiplies ask for is in a pack or has its general kernel there.
    #[test]
    fn the_multiplies_are_in_the_pack() {
        let pack: std::collections::HashSet<String> = sources().into_iter().map(|(_, source)| source).collect();
        assert_eq!(pack.len(), sources().len(), "a source twice");
        assert!(pack.contains(&conv::matmul_int8_source()));
        for exact in [false, true] {
            let (general, entry) = conv::matmul_half_source(None, exact);
            assert!(pack.contains(&general));
            for shape in [(3840, 3840, false), (16, 3072, false), (7, 32, true)] {
                let (_, same) = conv::matmul_half_source(Some(shape), exact);
                assert_eq!(entry, same);
            }
            // the shape is left to the launch
            for name in ["N", "K", "kpad", "iimg", "oimg", "cin", "has_bias"] {
                assert!(!general.contains(&format!("    {name} = (int)")), "{name}");
            }
        }
    }

    /// Every family a model's code names is one the pack is made from.
    #[test]
    fn every_family_asked_for_exists() {
        for (file, text) in code() {
            for rest in text.split("ensure_family(\"").skip(1) {
                let name = rest.split('"').next().unwrap();
                assert!(kernels::family_source(name).is_some(), "{file}: {name}");
            }
        }
    }

    /// The two families of the dense runner through NVRTC for the cards it runs on and the next one, to machine code and
    /// no further: no card is needed. A quick check of what `every_source_compiles_for_the_other_architecture` does for all.
    #[test]
    #[ignore = "needs libnvrtc (CUDA_PATH)"]
    fn dense_runner_families_compile_for_both_architectures() {
        let include = crate::device::include_paths();
        let mut failed = Vec::new();
        for arch in ["sm_86", "sm_120a"] {
            for family in ["gemm_q", "dense"] {
                let source = kernels::family_source(family).expect("a family");
                match crate::compile_cubin(source, arch, &include) {
                    Ok(binary) => eprintln!("ok {family} {arch} ({} bytes)", binary.len()),
                    Err(e) => failed.push(format!("{family} {arch}: {e:#}")),
                }
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// The `deepseek41_attn` family (tensor-core attention, indexer, top-k) through NVRTC for the card it runs on and the
    /// next one, to machine code and no further: no card is needed.
    #[test]
    #[ignore = "needs libnvrtc (CUDA_PATH)"]
    fn deepseek41_attention_compiles_for_both_architectures() {
        let include = crate::device::include_paths();
        let mut failed = Vec::new();
        for arch in ["sm_86", "sm_120a"] {
            let source = kernels::family_source("deepseek41_attn").expect("a family");
            match crate::compile_cubin(source, arch, &include) {
                Ok(binary) => eprintln!("ok deepseek41_attn {arch} ({} bytes)", binary.len()),
                Err(e) => failed.push(format!("deepseek41_attn {arch}: {e:#}")),
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// Every source of a pack through NVRTC for another card's architecture (`OJAS_COMPILE_ARCH`, "sm_120a" by default),
    /// to its machine code and no further: nothing is loaded and no card is needed, so a branch can be checked for the
    /// architecture it cannot yet run on. Run it again with `OJAS_CUDA_OVERLAP=1` for the launches that overlap.
    #[test]
    #[ignore = "needs libnvrtc (CUDA_PATH); takes minutes"]
    fn every_source_compiles_for_the_other_architecture() {
        let arch = std::env::var("OJAS_COMPILE_ARCH").unwrap_or_else(|_| "sm_120a".into());
        let include = crate::device::include_paths();
        let all = sources();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let Some((name, source)) = all.get(i) else { break };
                    match crate::compile_cubin(source, &arch, &include) {
                        Ok(binary) => eprintln!("ok {name} ({} bytes)", binary.len()),
                        Err(e) => { eprintln!("FAILED {name}"); failed.lock().unwrap().push(format!("{name}: {e:#}")) }
                    }
                });
            }
        });
        let failed = failed.into_inner().unwrap();
        eprintln!("{} sources for {arch}, {} failed", all.len(), failed.len());
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }
}
