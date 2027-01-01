//! The int4 Zipformer packs of the `tinyasr` library (Apache-2.0, vendored under `third_party/tinyasr`) as a speech-to-text
//! engine for `ojas transcribe` and `ojas serve`. A pack is read as published (`.tzf` or `.tzf.gz`): no conversion step.

use anyhow::{Context, Result};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// True for the files this module reads.
pub(crate) fn is_pack(path: &str) -> bool {
    path.ends_with(".tzf") || path.ends_with(".tzf.gz")
}

fn read_maybe_gz(path: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
    if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(&bytes[..]).read_to_end(&mut out).with_context(|| format!("{}: not a valid gzip file", path.display()))?;
        Ok(out)
    } else {
        Ok(bytes)
    }
}

/// Runs the encoder of `models` on the first card. An input the card cannot take (more than 40 s of features) or a card
/// that fails mid-way falls back to the CPU encoder for that call.
#[cfg(feature = "cuda")]
fn put_on_card(models: &mut tinyasr::Models) -> Result<String> {
    let weights = models.encoder_weights().context("this pack's encoder is not a Zipformer: only those run on the card")?;
    let gpu = std::sync::Arc::new(ojas_cuda::tinyasr::TinyAsrGpu::spawn(0, &weights)?);
    let device = gpu.device.clone();
    let warned = std::sync::atomic::AtomicBool::new(false);
    models.set_encoder_hook(Some(std::sync::Arc::new(move |feats: &[f32], t: usize, lang: usize| match gpu.encode(feats, t, lang) {
        Ok(r) => Some(r),
        Err(e) => {
            if !warned.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("tinyasr: the card could not take an input ({e:#}); using the CPU encoder for it");
            }
            None
        }
    })));
    Ok(device)
}

#[cfg(not(feature = "cuda"))]
fn put_on_card(_: &mut tinyasr::Models) -> Result<String> {
    anyhow::bail!("this build has no CUDA backend (build with --features cuda)")
}

fn put_on_card_if_any(models: &mut tinyasr::Models) -> Option<String> {
    #[cfg(feature = "cuda")]
    if ojas_cuda::CudaGpu::device_count().is_ok_and(|n| n > 0) {
        return match put_on_card(models) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("tinyasr: no encoder on the card ({e:#}); running on the CPU");
                None
            }
        };
    }
    let _ = models;
    None
}

/// The voice-activity model: `OJAS_VAD`, else `silero_vad.onnx[.gz]` beside the pack.
fn vad_path(pack: &Path) -> Result<PathBuf> {
    if let Ok(p) = std::env::var("OJAS_VAD") {
        return Ok(PathBuf::from(p));
    }
    let dir = pack.parent().unwrap_or(Path::new("."));
    for name in ["silero_vad.onnx", "silero_vad.onnx.gz"] {
        if dir.join(name).is_file() {
            return Ok(dir.join(name));
        }
    }
    anyhow::bail!("no voice-activity model: put silero_vad.onnx(.gz) beside {} or set OJAS_VAD", pack.display())
}

/// One recognizer: a pack with its voice-activity model.
pub(crate) struct Tiny {
    models: tinyasr::Models,
    pub(crate) name: String,
    pub(crate) langs: Vec<String>,
    pub(crate) threads: usize,
    /// Utterances up to `direct_max` samples go through one pass (`Models::recognize_utterance`): no voice-activity model
    /// and no end-of-turn check. For callers that end-point themselves. `OJAS_TINYASR_DIRECT=1` turns it on.
    direct: bool,
    direct_max: usize,
    /// The card the encoder runs on, when it does.
    pub(crate) card: Option<String>,
}

/// Why a recognition stopped short.
pub(crate) enum Stop {
    /// The deadline passed between two pieces.
    OutOfTime,
    /// The language is not one the pack has, or none was given for a pack with several.
    Language(String),
}

impl Tiny {
    /// Loads a pack. `Cuda` puts its encoder on the card and fails if it cannot; `Auto` does so where there is a card
    /// and the build has the CUDA backend, and otherwise runs on the CPU; `Cpu` never touches a card.
    pub(crate) fn load(path: &str, device: crate::backend::Device) -> Result<Tiny> {
        use crate::backend::Device;
        let pack = Path::new(path);
        let (asr, vad) = (read_maybe_gz(pack)?, read_maybe_gz(&vad_path(pack)?)?);
        let mut models = tinyasr::Models::load(tinyasr::Files { asr: &asr, vad: &vad }).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
        anyhow::ensure!(device != Device::Metal, "a tinyasr pack has no Metal backend: use --device cpu or cuda");
        let card = match device {
            Device::Cuda => Some(put_on_card(&mut models).with_context(|| format!("{path}: the encoder on the card"))?),
            Device::Auto => put_on_card_if_any(&mut models),
            _ => None,
        };
        let threads = std::env::var("OJAS_THREADS").ok().and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(if card.is_some() { 1 } else { 4 })));
        models.set_threads(threads);
        let langs = models.langs().iter().map(|l| (*l).to_string()).collect();
        let name = pack.file_name().map_or_else(|| path.to_string(), |n| n.to_string_lossy().trim_end_matches(".gz").trim_end_matches(".tzf").to_string());
        let direct = std::env::var("OJAS_TINYASR_DIRECT").is_ok_and(|v| v == "1");
        let direct_max = std::env::var("OJAS_TINYASR_DIRECT_MAX_S").ok().and_then(|v| v.parse::<f32>().ok()).map_or(8 * 16000, |s| (s * 16000.0) as usize);
        Ok(Tiny { models, name, langs, threads, card, direct, direct_max })
    }

    /// Recognize utterances in one pass when they are short (see `direct`); longer audio keeps the full pipeline.
    pub(crate) fn set_direct(&mut self, on: bool) {
        self.direct = on;
    }

    /// The language to recognize in: the one asked for, else the pack's only one.
    fn language(&self, asked: Option<&str>) -> Result<String, Stop> {
        match asked {
            Some(l) => Ok(l.to_string()),
            None if self.langs.len() == 1 => Ok(self.langs[0].clone()),
            None => Err(Stop::Language(format!("this model has several languages ({}); send one as \"language\"", self.langs.join(", ")))),
        }
    }

    /// Recognize 16 kHz mono samples; one `(start, end, text)` per sentence, the language it was heard in.
    pub(crate) fn run(&self, pcm: &[f32], asked: Option<&str>, deadline: Option<Instant>) -> Result<(String, Vec<(f32, f32, String)>), Stop> {
        let lang = self.language(asked)?;
        if self.direct && pcm.len() <= self.direct_max {
            let words = self.models.recognize_utterance(pcm, &lang, tinyasr::DEFAULT_BEAM).map_err(Stop::Language)?;
            let mut text = String::new();
            for w in &words {
                if !text.is_empty() && !w.join {
                    text.push(' ');
                }
                text.push_str(&w.text);
            }
            let seg = match (words.first(), words.last()) {
                (Some(a), Some(b)) => vec![(a.start, b.end, text)],
                _ => vec![],
            };
            return Ok((lang, seg));
        }
        let mut tr = tinyasr::Transcription::new(&self.models, &lang, tinyasr::DEFAULT_BEAM).map_err(Stop::Language)?;
        tr.push(pcm);
        tr.finish();
        let mut out = vec![];
        for piece in tr {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(Stop::OutOfTime);
            }
            let mut text = String::new();
            for w in &piece {
                if !text.is_empty() && !w.join {
                    text.push(' ');
                }
                text.push_str(&w.text);
            }
            if let (Some(first), Some(last)) = (piece.first(), piece.last()) {
                out.push((first.start, last.end, text));
            }
        }
        Ok((lang, out))
    }
}
