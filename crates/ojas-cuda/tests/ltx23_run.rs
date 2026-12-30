//! A clip with sound from the released LTX 2.3 distilled one-file checkpoint (fp8 or bf16, quantised to int8 as it is read),
//! Gemma 3 12B as the text encoder, one sampling stage of 8 steps (no latent upscaler), both decoders.
//!
//! `OJAS_LTX23_FILE=<checkpoint> OJAS_LTX23_GEMMA=<gemma_3_12B_it file> OJAS_LTX23_OUT=<clip.avi> \
//!  cargo test -p ojas-cuda --release --test ltx23_run -- --ignored --nocapture`
//! Optional: `OJAS_LTX23_PROMPT`, `OJAS_LTX23_WIDTH` (512), `_HEIGHT` (320), `_FRAMES` (25), `_FPS` (24), `_SEED`, `OJAS_LTX23_TILE`
//! (video decode in latent frames, default whole clip). Each stage's time and the process's peak host memory are printed.

use std::time::Instant;

use ojas_cuda::ltx::{LtxGpu, ProjectionFile, SAMPLE_RATE};
use ojas_cuda::textenc::TextEncoder;
use ojas_cuda::CudaGpu;
use ojas_diffusion::ltx::model::StepIn;
use ojas_diffusion::ltx::sampler::{self, Noise, STAGE1_SIGMAS};
use ojas_diffusion::ltx::vae23::Clip;
use ojas_diffusion::textenc::{prompt, Target, Tokenizer};

fn peak_ram_gb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|l| l.split_whitespace().next()?.parse::<f64>().ok()).unwrap_or(0.0) / 1048576.0
}

fn card_gb() -> f64 {
    let out = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok();
    out.and_then(|o| String::from_utf8(o.stdout).ok()?.trim().parse::<f64>().ok()).unwrap_or(0.0) / 1024.0
}

#[test]
#[ignore]
fn ltx23_clip_from_the_released_file() {
    let var = |n: &str| std::env::var(n).ok();
    let (Some(file), Some(gemma), Some(out)) = (var("OJAS_LTX23_FILE"), var("OJAS_LTX23_GEMMA"), var("OJAS_LTX23_OUT")) else { return };
    let num = |n: &str, d: usize| var(n).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (width, height, frames, fps, seed) = (num("OJAS_LTX23_WIDTH", 512), num("OJAS_LTX23_HEIGHT", 320), num("OJAS_LTX23_FRAMES", 25), num("OJAS_LTX23_FPS", 24), num("OJAS_LTX23_SEED", 7) as u64);
    let words = var("OJAS_LTX23_PROMPT").unwrap_or_else(|| "A red kite flying over a green hill on a windy day, birds singing".into());
    let started = Instant::now();
    let mut clock = Instant::now();
    let mut lap = |what: &str| {
        eprintln!("{what}: {:.1} s (peak host RAM so far {:.1} GB, card now {:.1} GB)", clock.elapsed().as_secs_f64(), peak_ram_gb(), card_gb());
        clock = Instant::now();
    };

    let mut gpu = CudaGpu::new(0).unwrap();
    let ltx = LtxGpu::for_wan(&mut gpu).unwrap();

    // text: Gemma 3 12B at every layer, then the feature projections of the checkpoint
    let features = {
        let mut enc = TextEncoder::open(&gemma).unwrap();
        let tok = enc.gemma_spiece().unwrap();
        let made = prompt(Target::Gemma3All, &Tokenizer::Gemma(&tok), &words).unwrap();
        let held = ltx.hold_text_layers(&mut enc, 6 << 30).unwrap();
        eprintln!("{held} Gemma layers held on the card");
        let (states, width) = ltx.encode_prompt(&enc, Target::Gemma3All, &made).unwrap();
        let attended = made.real.saturating_sub(made.from.max(made.start)).min(made.rows);
        let d = enc.shape().d;
        let projection = ProjectionFile::open(&file).unwrap();
        let tail = &states[(made.rows - attended) * width..];
        let out = ltx.project_ltx(&projection, tail, attended, width / d, d).unwrap();
        drop(enc);
        ltx.release_pool().unwrap();
        out
    };
    lap("text encoded and projected");

    let mut t = ltx.open_transformer(&file).unwrap();
    lap("transformer opened");
    ltx.transformer_load(&mut t).unwrap();
    lap(&format!("transformer on the card ({} of its blocks, {:.1} GB)", t.resident() / 1, t.resident() as f64 / 1e9));
    let context = ltx.transformer_context(&mut t, &features).unwrap();
    lap("connectors");

    let f = (frames - 1) / 8 + 1;
    let (h, w) = (height / 32, width / 32);
    let t_audio = ((frames as f64 / fps as f64) * 25.0).round().max(1.0) as usize;
    let mut noise = Noise::new(seed);
    let mut video = noise.fill(128 * f * h * w);
    let mut audio = noise.fill(8 * t_audio * 16);
    let mut steps = Vec::new();
    sampler::sample(&mut video, &mut audio, &STAGE1_SIGMAS, &mut noise, |v, a, sigma| {
        let begin = Instant::now();
        let x = StepIn { video: v, video_shape: [f, h, w], audio: a, audio_shape: [8, t_audio, 16], sigma, context: &context, fps: fps as f32, first_frame: 1.0, layout: Default::default() };
        let r = ltx.transformer_step(&mut t, &x);
        steps.push(begin.elapsed().as_secs_f64());
        r
    })
    .unwrap();
    eprintln!("step times: {steps:.1?}");
    lap("8 sampling steps");

    // the transformer leaves the card before the decoders
    ltx.transformer_unload(&mut t, u64::MAX).unwrap();
    drop(t);
    ltx.release_pool().unwrap();

    let audio_decoder = ltx.load_audio_decoder(&file).unwrap();
    let wave = ltx.decode_audio(&audio_decoder, &audio, t_audio).unwrap();
    lap("audio decoded");

    let vae = ltx.load_video_vae23(&file).unwrap();
    let z = Clip::new(128, f, h, w, video);
    let px = ltx.decode_video23(&vae, &z).unwrap();
    lap("video decoded (whole clip on the card)");
    if let Some(t) = var("OJAS_LTX23_TILE") {
        // "height,width,overlap" in latent cells: the tiled decode against the whole one
        let n: Vec<usize> = t.split(',').map(|v| v.parse().unwrap()).collect();
        let tiled = ltx.decode_video23_tiled(&vae, &z, [n[0], n[1]], n[2]).unwrap();
        lap(&format!("video decoded in tiles of {}x{} cells, overlap {}", n[0], n[1], n[2]));
        let mse = px.data.iter().zip(&tiled.data).map(|(a, b)| ((a - b) as f64 * 127.5).powi(2)).sum::<f64>() / px.data.len() as f64;
        eprintln!("tiled against whole: rms {:.2} of 255, PSNR {:.1} dB", mse.sqrt(), 10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10());
    }
    let (frames_out, n) = (px.f, px.f * px.h * px.w);
    let mut rgb = vec![0u8; 3 * n];
    for i in 0..n {
        for k in 0..3 {
            rgb[3 * i + k] = ((px.data[k * n + i] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    let avi = ojas_diffusion::avi::encode(&rgb, px.w, px.h, fps as u32, &wave, SAMPLE_RATE as u32, 92).unwrap();
    std::fs::write(&out, avi).unwrap();
    let mean = rgb.iter().map(|&v| v as f64).sum::<f64>() / rgb.len() as f64;
    let spread = (rgb.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / rgb.len() as f64).sqrt();
    eprintln!("{frames_out} frames of {}x{}, pixel mean {mean:.1} spread {spread:.1}; {} audio samples; total {:.1} s, peak host RAM {:.1} GB", px.w, px.h, wave.len() / 2, started.elapsed().as_secs_f64(), peak_ram_gb());
}
