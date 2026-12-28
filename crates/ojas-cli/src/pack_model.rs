//! `ojas pack-model` — write a speech model in the form the card loads fastest (see `ojas_cuda::model_pack`).
//!
//! ```text
//! ojas pack-model whisper <model.gguf> <out.gguf>
//! ojas pack-model tts-llm <model dir> <out.ojpk> --tts-quant int4|int4e|int8 [--tts-weights calibrated.safetensors] [--tts-device cpu]
//! ojas pack-model kokoro  <model dir> <out.ojpk>
//! ojas pack-model snac    <codec dir> <out.ojpk>
//! ```
//!
//! A run finds a flat pack (`.ojpk`) in `OJAS_PACK_DIR` or beside the model, named `kokoro`, `snac_24khz`
//! or `<model dir name>.<quant>`; a packed Whisper model is served by its path like any GGUF.

use crate::flags::RunOpts;
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::Instant;

pub fn pack_model(kind: &str, src: &str, out: &str, opts: &RunOpts) -> Result<()> {
    let (src, out) = (Path::new(src), Path::new(out));
    let t0 = Instant::now();
    match kind {
        "kokoro" => {
            let pth = src.join("kokoro-v1_0.pth");
            ojas_cpu::cpu_tts::Weights::from_pickle(&pth)?.write_pack(&pth, out)?;
        }
        "snac" => ojas_cpu::snac::SnacWeights::from_pickle(src)?.write_pack(src, out)?,
        #[cfg(feature = "cuda")]
        "whisper" => ojas_cuda::model_pack::pack_whisper(src, out)?,
        "tts-llm" => {
            use ojas_cpu::tts_lm::Quant;
            let quant = match opts.tts_quant.as_deref() {
                Some("int8") => Quant::Int8,
                Some("int4") => Quant::Int4,
                Some("int4e") => Quant::Int4Edges,
                _ => bail!("pack-model tts-llm needs --tts-quant int8, int4 or int4e"),
            };
            let (lo, rows) = if crate::tts_mio::is_mio(src) {
                (crate::tts_mio::IM_END, crate::tts_mio::AUDIO_BASE + crate::tts_mio::CODES - crate::tts_mio::IM_END)
            } else {
                use crate::tts_llm::{AUDIO_BASE, BOOK, SOS};
                (SOS, AUDIO_BASE + 7 * BOOK - SOS)
            };
            let weights = opts.tts_weights.as_deref().map(Path::new);
            // the host's packs are made with `--tts-device cpu` (or by a build without the card path)
            if crate::speech_dev::Dev::of(opts)? == crate::speech_dev::Dev::Cpu {
                if weights.is_some() {
                    bail!("--tts-weights holds weights for the card's four-bit layout; make that pack without --tts-device cpu");
                }
                ojas_cpu::tts_lm::pack_checkpoint(src, quant, lo, rows, out)?;
            } else {
                #[cfg(feature = "cuda")]
                ojas_cuda::tts_llm::pack_checkpoint_with(src, quant, lo, rows, out, weights)?;
            }
        }
        #[cfg(not(feature = "cuda"))]
        "whisper" => bail!("this build has no CUDA support; the card's packed Whisper model needs a build with --features cuda (the host reads the original file)"),
        other => bail!("pack-model: {other}? kokoro, snac, whisper or tts-llm"),
    }
    let bytes = std::fs::metadata(out).with_context(|| out.display().to_string())?.len();
    println!("{}: {:.2} GB in {:.1} s", out.display(), bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
    let _ = opts;
    Ok(())
}
