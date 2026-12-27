//! A Whisper model entirely on CUDA against the CPU model, clip by clip.
//!
//! ```text
//! cargo run --release -p ojas-cuda --example whisper_gate -- <whisper.gguf> <clip.f32>... \
//!     [--cpu] [--ctx N] [--lang en] [--runs 3] [--mel] [--mixed]
//! ```
//!
//! Clips are 16 kHz mono little-endian f32 (`ffmpeg -i in.wav -f f32le -ar 16000 -ac 1 clip.f32`).
//! For each clip one JSON line per backend: the tokens, the text, and the time from the
//! end of the audio to the final text (median of `--runs` warm runs). `--cpu` also runs the
//! CPU model with f32 weights as the oracle and reports whether the tokens are the same;
//! `--mel` compares the card's log-mel with the host's.
//! `--mixed` adds the model's code-mixed marker after the language token. `<whisper.gguf>` may also be a
//! Hugging Face Whisper checkpoint folder, which is read as it is.

use anyhow::{ensure, Context, Result};
use ojas_cpu::whisper_decode::{transcribe_on, DecodeOpts, SpeechModel};
use ojas_cpu::CpuWhisper;
use ojas_cuda::CudaWhisper;
use ojas_formats::gguf::Gguf;
use std::time::Instant;

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// User + system CPU time of this process so far, milliseconds (clock ticks of 10 ms).
fn cpu_ms() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let tail = stat.rsplit(')').next().unwrap_or("");
    let f: Vec<&str> = tail.split_whitespace().collect();
    let t = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    (t(11) + t(12)) * 10.0
}

fn fastest(v: &[f64]) -> f64 { v.iter().cloned().fold(f64::MAX, f64::min) }

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| a.iter().any(|x| x == f);
    let opt = |f: &str| a.iter().position(|x| x == f).and_then(|i| a.get(i + 1)).cloned();
    let model = a.first().context("usage: whisper_gate <whisper.gguf> <clip.f32>...")?.clone();
    let mut clips: Vec<String> = Vec::new();
    let mut i = 1;
    while i < a.len() {
        match a[i].as_str() {
            "--lang" | "--runs" | "--mel-out" | "--ctx" | "--spec" => i += 2,
            s if s.starts_with("--") => i += 1,
            s => { clips.push(s.to_string()); i += 1; }
        }
    }
    let runs: usize = opt("--runs").map(|s| s.parse()).transpose()?.unwrap_or(3);
    let lang = opt("--lang").unwrap_or_else(|| "en".into());
    let g = Gguf::open_speech(&model)?;
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let text = |ids: &[u32]| String::from_utf8_lossy(&ids.iter().flat_map(|t| bpe.decode_bytes(*t as usize)).collect::<Vec<u8>>()).into_owned();
    let find = |name: &str| (0..bpe.len()).find(|&i| bpe.decode(i) == name).map(|i| i as u32);
    let language = if lang == "auto" { None } else { Some(find(&format!("<|{lang}|>")).with_context(|| format!("no language token {lang}"))?) };
    let cuda = CudaWhisper::load(0, &mut Gguf::open_speech(&model)?)?;
    let ctx: usize = opt("--ctx").map(|s| s.parse()).transpose()?.unwrap_or(0);
    cuda.set_context_step(ctx);
    let mt = cuda.meta();
    let langs: Vec<u32> = if language.is_none() { (mt.sot + 1..mt.transcribe).collect() } else { Vec::new() };
    let mixed = if flag("--mixed") { g.meta_u32("whisper.token.mixedcode") } else { None };
    let opts = DecodeOpts { language, languages: &langs, mixed, prompt: &[], sot_prev: None, no_speech: None, timestamps: false, temperature: 0.0, deadline: None };
    if let Some(out) = opt("--mel-out") {
        let bytes = std::fs::read(&clips[0])?;
        let pcm: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mel = cuda.log_mel(&pcm)?;
        std::fs::write(&out, mel.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    let cpu = if flag("--cpu") || flag("--mel") {
        std::env::set_var("OJAS_WHISPER_F32", "1");
        let m = CpuWhisper::load(&mut Gguf::open_speech(&model)?)?;
        std::env::remove_var("OJAS_WHISPER_F32");
        Some(m)
    } else { None };
    eprintln!("ids: sot {} eot {} transcribe {} no_timestamps {} ts_begin {} language {:?} vocab {}", mt.sot, mt.eot, mt.transcribe, mt.no_timestamps, mt.ts_begin, language, mt.vocab);
    println!("{{\"event\":\"loaded\",\"vram_bytes\":{},\"ctx\":{}}}", cuda.vram_bytes(), ctx);
    for clip in &clips {
        let bytes = std::fs::read(clip).with_context(|| format!("reading {clip}"))?;
        let pcm: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        ensure!(!pcm.is_empty(), "{clip} is empty");
        let secs = pcm.len() as f64 / 16000.0;
        let run = |m: &dyn SpeechModel| -> Result<(Vec<u32>, f64)> {
            let t = Instant::now();
            let tr = transcribe_on(m, &pcm, &opts)?.context("deadline")?;
            let toks: Vec<u32> = tr.segments.iter().flat_map(|s| s.tokens.iter().copied()).collect();
            Ok((toks, t.elapsed().as_secs_f64() * 1e3))
        };
        let (gpu_tokens, _) = run(&cuda)?;

        // --spec K: the same greedy decode through verify passes of K rows. The draft is the plain decode's own tokens with every
        // fifth one made wrong, so the pass has to reject; the result must still be the plain decode, token for token.
        if let Some(k) = opt("--spec").map(|v| v.parse::<usize>()).transpose()? {
            let mut prefix = vec![mt.sot];
            prefix.extend(language);
            prefix.extend(mixed);
            prefix.extend([mt.transcribe, mt.no_timestamps]);
            let want: Vec<u32> = gpu_tokens.clone();
            let mut best = (f64::MAX, 0usize, Vec::new());
            for _ in 0..runs.max(2) {
                cuda.encode_window(&pcm[..pcm.len().min(480000)], None)?;
                cuda.sync()?;
                let t = Instant::now();
                ensure!(cuda.prefill(&prefix)?, "prefill did not run");
                let mut got = vec![cuda.greedy_run(1, mt.eot)?[0].0];
                let mut passes = 0usize;
                while !got.contains(&mt.eot) && got.len() < 440 {
                    let pos = prefix.len() + got.len() - 1;
                    if pos + k > mt.n_text_ctx { break; }
                    let mut toks = vec![*got.last().unwrap()];
                    for j in 0..k - 1 {
                        let idx = got.len() + j;
                        let t = want.get(idx).copied().unwrap_or(mt.eot);
                        toks.push(if idx % 5 == 3 { t.wrapping_add(1) % mt.vocab as u32 } else { t });
                    }
                    let picks = cuda.verify(&toks, pos)?;
                    passes += 1;
                    let mut a = 0;
                    while a < k - 1 && picks[a].0 == toks[a + 1] { a += 1; }
                    got.extend(picks[..=a].iter().map(|p| p.0));
                }
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if ms < best.0 { best = (ms, passes, got); }
            }
            if let Some(e) = best.2.iter().position(|&t| t == mt.eot) { best.2.truncate(e); }
            println!("{}", serde_json::json!({"file": clip, "spec_rows": k, "spec_ms_min": best.0, "passes": best.1, "tokens": best.2.len(), "same_as_plain": best.2 == want, "first_diff": best.2.iter().zip(&want).position(|(a, b)| a != b), "plain_len": want.len()}));
        }
        let mut times = Vec::new();
        let (cpu0, wall0) = (cpu_ms(), Instant::now());
        for _ in 0..runs { times.push(run(&cuda)?.1); }
        let cpu_per_run = (cpu_ms() - cpu0) / runs as f64;
        let wall_per_run = wall0.elapsed().as_secs_f64() * 1e3 / runs as f64;
        // stages of one window: encode (mel, stem, encoder, cross keys), first step
        let (mut enc_ms, mut first_ms) = (Vec::new(), Vec::new());
        for _ in 0..runs {
            let t = Instant::now();
            cuda.encode_window(&pcm[..pcm.len().min(480000)], None)?;
            cuda.sync()?;
            enc_ms.push(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            cuda.step(mt.sot, 0, true)?;
            first_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        // audio pushed in 100 ms chunks as it would arrive; the time counted is from the end
        // of the last chunk to the text, the card having worked on the rest meanwhile
        let mut stream_ms = Vec::new();
        let mut stream_tokens = Vec::new();
        for _ in 0..runs {
            let mut u = ojas_cpu::whisper_decode::Utterance::new();
            for chunk in pcm.chunks(1600) { u.push(&cuda, chunk)?; }
            cuda.sync()?;
            let t = Instant::now();
            let tr = u.finish(&cuda, &opts)?.context("deadline")?;
            stream_ms.push(t.elapsed().as_secs_f64() * 1e3);
            stream_tokens = tr.segments.iter().flat_map(|s| s.tokens.iter().copied()).collect::<Vec<u32>>();
        }
        println!("{}", serde_json::json!({"file": clip, "backend": "cuda", "audio_s": secs, "cpu_ms_per_run": cpu_per_run, "wall_ms_per_run": wall_per_run, "ms_min": fastest(&times), "ms": median(&mut times),
            "stream_end_ms": median(&mut stream_ms), "stream_same": stream_tokens == gpu_tokens,
            "encode_ms_min": fastest(&enc_ms), "encode_ms": median(&mut enc_ms), "step_ms": median(&mut first_ms), "tokens": gpu_tokens, "text": text(&gpu_tokens)}));
        if let Some(cpu) = &cpu {
            if flag("--mel") {
                let want = cpu.log_mel(&pcm[..pcm.len().min(480000)]);
                let got = cuda.log_mel(&pcm[..pcm.len().min(480000)])?;
                let diff = want.iter().zip(&got).map(|(w, g)| (w - g).abs()).fold(0.0f32, f32::max);
                println!("{}", serde_json::json!({"file": clip, "mel_max_abs_diff": diff}));
            }
            if flag("--cpu") {
                let t = Instant::now();
                let (cpu_tokens, _) = run(cpu)?;
                println!("{}", serde_json::json!({"file": clip, "backend": "cpu_f32", "audio_s": secs, "ms": t.elapsed().as_secs_f64() * 1e3,
                    "tokens": cpu_tokens, "text": text(&cpu_tokens), "same_tokens": cpu_tokens == gpu_tokens}));
            }
        }
    }
    Ok(())
}
