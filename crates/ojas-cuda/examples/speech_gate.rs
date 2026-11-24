//! A speech model's encoder on CUDA against the CPU model, pass or fail.
//!
//! ```text
//! cargo run --release -p ojas-cuda --example speech_gate -- <speech.gguf> [audio.f32] [min cosine]
//! ```
//!
//! `audio.f32` is 16 kHz mono PCM as little-endian f32
//! (`ffmpeg -i in.wav -f f32le -ar 16000 -ac 1 audio.f32`); its first 30 s are used.
//! Without one the input is a generated signal, tones under noise: it exercises the
//! arithmetic but holds no speech, so the token comparison is then printed, not judged.
//!
//! Two comparisons over one window:
//!
//! * the frames of `CudaSpeechEncoder::encode` over the CPU stem's output against
//!   `CpuWhisper::encoder_forward` with f32 weights. The CPU model otherwise holds its
//!   weights in 8 bits a row, which is no reference, so this sets `OJAS_WHISPER_F32`
//!   while it loads the oracle;
//! * the tokens the CPU decoder, loaded as `ojas serve` loads it, writes greedily from
//!   each set of frames.
//!
//! Pass: every frame's cosine at or above the floor (0.999 unless given) and, for real
//! audio, the same tokens.

use anyhow::{ensure, Context, Result};
use ojas_cpu::CpuWhisper;
use ojas_cuda::CudaSpeechEncoder;
use ojas_formats::gguf::Gguf;

const SAMPLE_RATE: usize = 16_000;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt()).max(1e-30)
}

/// Ten seconds of three gliding tones under noise, the same every run.
fn generated() -> Vec<f32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    (0..10 * SAMPLE_RATE).map(|i| {
        let t = i as f32 / SAMPLE_RATE as f32;
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let noise = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        let tone = |f: f32, glide: f32| (std::f32::consts::TAU * (f + glide * t) * t).sin();
        0.2 * tone(180.0, 6.0) + 0.15 * tone(740.0, -11.0) + 0.1 * tone(2100.0, 23.0) + 0.02 * noise
    }).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 2, "usage: speech_gate <speech.gguf> [audio.f32] [min cosine]");
    let model = a[1].as_str();
    let floor: f64 = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0.999);
    let pcm: Vec<f32> = match a.get(2) {
        Some(file) => {
            let bytes = std::fs::read(file).with_context(|| format!("reading {file}"))?;
            bytes.chunks_exact(4).take(30 * SAMPLE_RATE).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        }
        None => generated(),
    };
    ensure!(!pcm.is_empty(), "the audio file holds no samples");

    std::env::set_var("OJAS_WHISPER_F32", "1");
    let oracle = CpuWhisper::load(&mut Gguf::open(model)?)?;
    std::env::remove_var("OJAS_WHISPER_F32");
    let d = oracle.d;
    let mel = oracle.log_mel(&pcm);
    let stem = oracle.conv_stem(&mel);
    let t = std::time::Instant::now();
    let want = oracle.encoder_forward(&mel);
    let cpu_s = t.elapsed().as_secs_f64();
    drop(oracle);

    let enc = CudaSpeechEncoder::load(0, &mut Gguf::open(model)?)?;
    enc.encode(&stem)?;
    let t = std::time::Instant::now();
    let got = enc.encode(&stem)?;
    let cuda_s = t.elapsed().as_secs_f64();
    println!("{} encoder blocks of width {d}, {} frames, gemm {:?}: CUDA {:.1} ms (second pass), CPU f32 {cpu_s:.1} s",
        enc.layers(), stem.len() / d, enc.gemm(), cuda_s * 1e3);
    drop(enc);
    ensure!(got.len() == want.len(), "the encoder returned {} values, the oracle {}", got.len(), want.len());

    let cos: Vec<f64> = got.chunks_exact(d).zip(want.chunks_exact(d)).map(|(g, w)| cosine(g, w)).collect();
    let (min, mean) = (cos.iter().cloned().fold(f64::MAX, f64::min), cos.iter().sum::<f64>() / cos.len() as f64);
    let diff = got.iter().zip(&want).map(|(&g, &w)| (g as f64 - w as f64).abs()).fold(0.0, f64::max);
    let peak = want.iter().map(|w| w.abs() as f64).fold(0.0, f64::max);
    println!("frames against the CPU oracle: cosine min {min:.7} mean {mean:.7}, largest difference {diff:.3e} (largest value {peak:.3})");
    let mut ok = min >= floor && got.iter().all(|v| v.is_finite());

    let g = Gguf::open(model)?;
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let cpu = CpuWhisper::load(&mut Gguf::open(model)?)?;
    let tokens = |frames: &[f32]| {
        cpu.attach_encoded(frames);
        cpu.decode_transcript()
    };
    let (from_cpu, from_cuda) = (tokens(&want), tokens(&got));
    let text = |ids: &[u32]| String::from_utf8_lossy(&ids.iter().flat_map(|t| bpe.decode_bytes(*t as usize)).collect::<Vec<u8>>()).into_owned();
    let same = from_cpu == from_cuda;
    println!("decoded from the oracle's frames ({} tokens): {:?}", from_cpu.len(), text(&from_cpu));
    println!("decoded from the CUDA frames   ({} tokens): {:?}", from_cuda.len(), text(&from_cuda));
    match a.get(2) {
        Some(_) => {
            println!("tokens {}", if same { "agree" } else { "differ" });
            ok &= same;
        }
        None => println!("tokens {} (generated signal: not judged)", if same { "agree" } else { "differ" }),
    }
    println!("{} (cosine floor {floor})", if ok { "PASS" } else { "FAIL" });
    if !ok { std::process::exit(1); }
    Ok(())
}
