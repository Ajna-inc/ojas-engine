//! Decode code sequences with the MioCodec decoder on the card, with the utterance's own group-norm statistics
//! or the fixed ones, and write one 24 kHz wave file per input.
//!
//! ```sh
//! mio_decode CODEC_DIR own|fixed|stream|stream-fixed VOICE OUT_DIR CODES.json...
//! ```
//! `stream` cuts the codes into pieces as a live stream does and decodes them with running statistics (`MIO_GN`: a file of other fixed statistics; `PRIOR` codes of
//! prior weight in the environment variable `MIO_PRIOR`, default 25); `stream-fixed` does the same with the fixed statistics.
//! `MIO_NOPRIME` keeps the pooled statistics instead of priming on the voice; `MIO_PRIME` primes with the listed code files.
//! `VOICE` is a built-in voice name or a file of 128 numbers; each `CODES.json` holds `{"codes": [...]}`.

use anyhow::{ensure, Context, Result};
use ojas_cpu::miocodec::{builtin_voice, Joiner, Plan};
use ojas_cuda::miocodec::{CudaMio, GnMode};
use std::path::Path;

fn write_wav(path: &Path, pcm: &[f32]) -> Result<()> {
    let data: Vec<u8> = pcm.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect();
    let mut b = Vec::with_capacity(44 + data.len());
    b.extend(b"RIFF");
    b.extend((36 + data.len() as u32).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(24000u32.to_le_bytes());
    b.extend(48000u32.to_le_bytes());
    b.extend(2u16.to_le_bytes());
    b.extend(16u16.to_le_bytes());
    b.extend(b"data");
    b.extend((data.len() as u32).to_le_bytes());
    b.extend(data);
    std::fs::write(path, b).with_context(|| path.display().to_string())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    ensure!(a.len() >= 5, "mio_decode CODEC_DIR own|fixed VOICE OUT_DIR CODES.json...");
    let mode = a[1].as_str();
    ensure!(["own", "fixed", "stream", "stream-fixed"].contains(&mode), "mode {mode}: own, fixed, stream or stream-fixed");
    let prior: f32 = std::env::var("MIO_PRIOR").ok().and_then(|v| v.parse().ok()).unwrap_or(25.0);
    let voice = match builtin_voice(&a[2]) {
        Some(v) => v,
        None => std::fs::read_to_string(&a[2])?.split(|c: char| !(c.is_ascii_digit() || "-+.eE".contains(c))).filter_map(|x| x.parse().ok()).collect(),
    };
    let mut codec = CudaMio::new(Path::new(&a[0]))?;
    let override_stats = ["MIO_GN", "MIO_PRIME", "MIO_NOPRIME"].iter().any(|v| std::env::var(v).is_ok());
    if override_stats {
        codec.set_voice_only(&voice)?;
    } else {
        codec.set_voice(&voice)?;
    }
    if let Ok(f) = std::env::var("MIO_GN") {
        // fixed statistics from a file of 16 lines (a mean line and a variance line for each of the eight norms)
        let nums: Vec<Vec<f32>> = std::fs::read_to_string(&f)?.lines().map(|l| l.split_whitespace().filter_map(|v| v.parse().ok()).collect()).collect();
        codec.set_fixed(&nums.chunks(2).map(|p| (p[0].clone(), p[1].clone())).collect::<Vec<_>>())?;
    }
    if let Ok(list) = std::env::var("MIO_PRIME") {
        // fixed statistics measured on this voice, by decoding the codes of the listed files (comma separated) as one utterance
        let mut prime = vec![];
        for f in list.split(',') {
            let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f)?)?;
            prime.extend(j["codes"].as_array().context("codes")?.iter().filter_map(|v| v.as_u64().map(|x| x as u32)));
        }
        let stats = codec.own_stats(&prime)?;
        codec.set_fixed(&stats)?;
    }
    std::fs::create_dir_all(&a[3])?;
    for f in &a[4..] {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f)?)?;
        let codes: Vec<u32> = j["codes"].as_array().context("codes")?.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect();
        let pcm = match mode {
            "own" => codec.decode_with(&codes, GnMode::Own)?,
            "fixed" => codec.decode_with(&codes, GnMode::Fixed)?,
            _ => {
                codec.reset_running()?;
                let (mut j, mut out) = (Joiner::new(Plan::default()), vec![]);
                for have in 1..=codes.len() {
                    while let Some(pc) = j.next(have, have == codes.len()) {
                        let m = if mode == "stream" { GnMode::Running { lo: pc.from - pc.a, hi: pc.to - pc.a, prior } } else { GnMode::Fixed };
                        out.extend(j.push(pc, &codec.decode_with(&codes[pc.a..pc.b], m)?));
                    }
                }
                out
            }
        };
        let stem = Path::new(f).file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        write_wav(&Path::new(&a[3]).join(format!("{stem}.wav")), &pcm)?;
        println!("{stem}: {} codes, {:.2} s", codes.len(), pcm.len() as f64 / 24000.0);
    }
    Ok(())
}
