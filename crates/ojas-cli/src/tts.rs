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
        _ if opts.batch.is_some() => String::new(),
        (Some(t), _) => t.to_string(),
        (None, Some(f)) => std::fs::read_to_string(f).with_context(|| f.clone())?,
        (None, None) => bail!("usage: ojas tts <model dir> <text> [--voice NAME] [--out FILE.wav] [--tts-device cpu|cuda] [--tts-speed X] [--raw]"),
    };
    let t0 = Instant::now();
    let g2p = if opts.raw { None } else { Some(G2p::load(&dir.join("lexicon.tsv"))?) };
    let pieces: Vec<String> = if opts.raw {
        text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect()
    } else {
        chunks(&g2p.as_ref().expect("loaded above").phonemes(&text), MAX_PHONEMES)
    };
    let model = Kokoro::load(dir)?;
    let voice = Voice::load(&dir.join("voices").join(format!("{}.pt", opts.voice.as_deref().unwrap_or("af_heart"))))?;
    let load = t0.elapsed().as_secs_f64();
    let device = opts.tts_device.as_deref().unwrap_or("cpu");
    #[cfg(feature = "cuda")]
    let card = if device == "cuda" { Some(ojas_cuda::tts::CudaKokoro::new(dir)?) } else { None };
    let mut synth: Box<dyn FnMut(&[usize], &[f32]) -> Result<Vec<f32>> + '_> = match device {
        "cpu" => Box::new(|ids, style| model.forward(ids, style, opts.tts_speed, Noise::Seed(1), None)),
        #[cfg(feature = "cuda")]
        "cuda" => {
            let card = card.as_ref().expect("opened above");
            Box::new(move |ids, style| card.forward(ids, style, opts.tts_speed, &Noise::Seed(1), None))
        }
        other => bail!("--tts-device {other}: not available in this build"),
    };
    if let Some(f) = &opts.batch {
        // One JSON job per line (id, text); the audio of each goes to `<out>/<id>.wav` and one result line is printed.
        let out_dir = opts.out.clone().unwrap_or_else(|| "tts-out".into());
        std::fs::create_dir_all(&out_dir).with_context(|| out_dir.clone())?;
        for (n, line) in std::fs::read_to_string(f).with_context(|| f.clone())?.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line).with_context(|| format!("{f}:{}", n + 1))?;
            let id = v["id"].as_str().map_or_else(|| format!("job{n}"), String::from);
            let text = v["text"].as_str().with_context(|| format!("{f}:{}: no text", n + 1))?;
            let ph = if opts.raw { text.to_string() } else { g2p.as_ref().expect("loaded above").phonemes(text) };
            let pieces: Vec<String> = if opts.raw { text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect() } else { chunks(&ph, MAX_PHONEMES) };
            let t1 = Instant::now();
            let mut audio: Vec<f32> = vec![];
            let mut joins = vec![];
            for p in &pieces {
                let ids = model.cfg.ids(p);
                let a = synth(&ids, voice.style(ids.len() - 2))?;
                joins.push(audio.len());
                audio.extend(a);
            }
            let total = t1.elapsed().as_secs_f64();
            let path = format!("{out_dir}/{id}.wav");
            std::fs::write(&path, wav_bytes(&audio)).with_context(|| path.clone())?;
            println!(
                "{}",
                serde_json::json!({"id": id, "wav": path, "audio_s": audio.len() as f64 / f64::from(SAMPLE_RATE), "pieces": pieces.len(), "phonemes": ph.chars().count(), "joins": &joins[1..], "total_s": total})
            );
        }
        return Ok(());
    }
    // OJAS_TTS_REPEAT=n times n further passes over the same text (warm runs) and reports the median.
    if let Some(n) = std::env::var("OJAS_TTS_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()) {
        let mut times = vec![];
        let mut secs = 0.0;
        for _ in 0..n + 1 {
            let t = Instant::now();
            let mut len = 0usize;
            for p in &pieces {
                let ids = model.cfg.ids(p);
                len += synth(&ids, voice.style(ids.len() - 2))?.len();
            }
            times.push(t.elapsed().as_secs_f64());
            secs = len as f64 / f64::from(SAMPLE_RATE);
        }
        times.remove(0);
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        eprintln!("tts {device} warm: {secs:.2} s of audio, median {med:.4} s of {n}, {:.1}x real time", secs / med);
    }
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
