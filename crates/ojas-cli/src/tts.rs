//! `ojas tts` — Kokoro-82M text to speech: text (or phonemes with `--raw`) to a 24 kHz WAV file.
//!
//! The model directory holds `config.json`, `kokoro-v1_0.pth`, `voices/<name>.pt` and, for
//! text input, `lexicon.tsv` (see `docs/TTS_KOKORO.md`). Long text is cut into pieces of at most
//! 510 phonemes at sentence ends; the audio of the pieces is joined in order.

use crate::flags::RunOpts;
use anyhow::{bail, Context, Result};
use ojas_cpu::cpu_tts::{Kokoro, Noise, Voice};
use ojas_cpu::tts_g2p::{chunks, G2p, MAX_PHONEMES};
use std::path::Path;
use std::time::Instant;

pub const SAMPLE_RATE: u32 = 24_000;

/// 16-bit mono PCM in a RIFF container.
pub fn wav_bytes(samples: &[f32]) -> Vec<u8> {
    let data: Vec<u8> = samples.iter().flat_map(|&s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect();
    let mut w = Vec::with_capacity(44 + data.len());
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    w.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(&data);
    w
}

pub fn tts(dir: &str, text: Option<&str>, opts: &RunOpts) -> Result<()> {
    let dir = Path::new(dir);
    let text = match (text, &opts.prompt_file) {
        (Some(t), _) => t.to_string(),
        (None, Some(f)) => std::fs::read_to_string(f).with_context(|| f.clone())?,
        (None, None) => bail!("usage: ojas tts <model dir> <text> [--voice NAME] [--out FILE.wav] [--tts-device cpu|cuda] [--tts-speed X] [--raw]"),
    };
    let t0 = Instant::now();
    let pieces: Vec<String> = if opts.raw {
        text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect()
    } else {
        let g = G2p::load(&dir.join("lexicon.tsv"))?;
        chunks(&g.phonemes(&text), MAX_PHONEMES)
    };
    let model = Kokoro::load(dir)?;
    let voice = Voice::load(&dir.join("voices").join(format!("{}.pt", opts.voice.as_deref().unwrap_or("af_heart"))))?;
    let load = t0.elapsed().as_secs_f64();
    let device = opts.tts_device.as_deref().unwrap_or("cpu");
    let mut synth: Box<dyn FnMut(&[usize], &[f32]) -> Result<Vec<f32>>> = match device {
        "cpu" => Box::new(|ids, style| model.forward(ids, style, opts.tts_speed, Noise::Seed(1), None)),
        other => bail!("--tts-device {other}: not available in this build"),
    };
    let t1 = Instant::now();
    let mut audio: Vec<f32> = vec![];
    let mut first = None;
    for p in &pieces {
        let ids = model.cfg.ids(p);
        let n = ids.len() - 2;
        let a = synth(&ids, voice.style(n))?;
        first.get_or_insert(t1.elapsed().as_secs_f64());
        audio.extend(a);
    }
    let total = t1.elapsed().as_secs_f64();
    let secs = audio.len() as f64 / f64::from(SAMPLE_RATE);
    let out = opts.out.clone().unwrap_or_else(|| "tts.wav".into());
    std::fs::write(&out, wav_bytes(&audio)).with_context(|| out.clone())?;
    eprintln!(
        "tts {device}: {} pieces, {secs:.2} s of audio in {total:.3} s (first audio {:.3} s, {:.1}x real time), load {load:.2} s -> {out}",
        pieces.len(),
        first.unwrap_or(0.0),
        secs / total.max(1e-9)
    );
    Ok(())
}
