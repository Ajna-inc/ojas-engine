//! Whisper on the card over a list of clips with one load of the model, the way `ojas serve` decodes them
//! (language token, no-speech token, timestamps on request), one JSON line per clip.
//!
//! ```text
//! cargo run --release -p ojas-cuda --example stt_batch -- <whisper.gguf> <jobs.jsonl>
//! ```
//!
//! A job is `{"id": "...", "file": "clip.f32", "lang": "hi" | "auto", "timestamps": true}`; clips are 16 kHz
//! mono little-endian f32. The answer holds the text, the language the decode used, the segments with their
//! times and scores, and the wall time of the decode. `OJAS_STT_F16`, `OJAS_STT_CROSS16` and the other
//! `OJAS_STT_*` switches act as they do in the server.

use anyhow::{Context, Result};
use ojas_cpu::whisper_decode::{transcribe_on, DecodeOpts, SpeechModel};
use ojas_cuda::CudaWhisper;
use ojas_formats::gguf::Gguf;
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (model, jobs) = (a.first().context("usage: stt_batch <whisper.gguf> <jobs.jsonl>")?, a.get(1).context("jobs file")?);
    let g = Gguf::open(model)?;
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let text = |ids: &[u32]| String::from_utf8_lossy(&ids.iter().flat_map(|t| bpe.decode_bytes(*t as usize)).collect::<Vec<u8>>()).into_owned();
    let find = |name: &str| (0..bpe.len()).find(|&i| bpe.decode(i) == name).map(|i| i as u32);
    let cuda = CudaWhisper::load(0, &mut Gguf::open(model)?)?;
    let mt = cuda.meta();
    let all: Vec<u32> = (mt.sot + 1..mt.transcribe).collect();
    let (sot_prev, no_speech) = (find("<|startofprev|>"), find("<|nospeech|>").or_else(|| find("<|nocaptions|>")));
    let mut first = true;
    for (n, line) in std::fs::read_to_string(jobs)?.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let j: serde_json::Value = serde_json::from_str(line).with_context(|| format!("{jobs}:{}", n + 1))?;
        let file = j["file"].as_str().context("file")?;
        let lang = j["lang"].as_str().unwrap_or("auto");
        let language = if lang == "auto" { None } else { Some(find(&format!("<|{lang}|>")).with_context(|| format!("no language token {lang}"))?) };
        let langs: Vec<u32> = if language.is_none() { all.clone() } else { Vec::new() };
        let bytes = std::fs::read(file).with_context(|| file.to_string())?;
        let pcm: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let timestamps = j["timestamps"].as_bool().unwrap_or(false) || pcm.len() > 480_000;
        let opts = DecodeOpts { language, languages: &langs, mixed: None, prompt: &[], sot_prev, no_speech, timestamps, temperature: 0.0, deadline: None };
        if first {
            transcribe_on(&cuda, &pcm[..pcm.len().min(48_000)], &opts)?;
            first = false;
        }
        let t = Instant::now();
        let tr = transcribe_on(&cuda, &pcm, &opts)?.context("deadline")?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let used = tr.language.and_then(|l| bpe.decode(l as usize).strip_prefix("<|").and_then(|s| s.strip_suffix("|>")).map(String::from));
        let segs: Vec<_> = tr
            .segments
            .iter()
            .map(|s| serde_json::json!({"start": s.start, "end": s.end, "text": text(&s.tokens), "tokens": s.tokens.len(), "temperature": s.temperature, "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob}))
            .collect();
        let full: String = tr.segments.iter().map(|s| text(&s.tokens)).collect::<Vec<_>>().join("");
        println!("{}", serde_json::json!({"id": j["id"], "audio_s": pcm.len() as f64 / 16000.0, "ms": ms, "language": used, "windows": tr.windows, "text": full.trim(), "segments": segs}));
    }
    Ok(())
}
