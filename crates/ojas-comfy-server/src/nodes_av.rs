//! LTX audio-video glue and the sound nodes: the joint latent of picture and sound, the empty sound
//! latent, the shifted schedule, loading and saving sound. The semantics are those of ComfyUI's public
//! node documentation and of recorded outputs of a stock install (`tools/record_av.py`,
//! `tests/av.rs`); no ComfyUI code is used.
//!
//! Sound is decoded by `Engine::decode_audio`: only the stand-in engine has one (a tone, not speech),
//! a real engine refuses by name. Likewise the latent upsampler and the first-frame conditioning of a
//! video latent are run by the stand-in only: the sampler keeps one noise mask per picture, not one per frame.

use crate::nodes::*;
use crate::resample::Method;
use crate::value::*;
use anyhow::{bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::sync::{Arc, Mutex};

macro_rules! recorded {
    ($n:literal) => {
        |_: &Env| rec($n)
    };
}

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "LTXVSeparateAVLatent", def: recorded!("LTXVSeparateAVLatent"), run: run_separate, stamp: None },
        Spec { name: "LTXVConcatAVLatent", def: recorded!("LTXVConcatAVLatent"), run: run_concat, stamp: None },
        Spec { name: "LTXVEmptyLatentAudio", def: recorded!("LTXVEmptyLatentAudio"), run: run_empty_audio, stamp: None },
        Spec { name: "LTXVAudioVAELoader", def: def_audio_vae, run: run_audio_vae, stamp: Some(stamp_ckpt) },
        Spec { name: "LTXVAudioVAEDecode", def: recorded!("LTXVAudioVAEDecode"), run: run_audio_decode, stamp: None },
        Spec { name: "VAEDecodeAudio", def: recorded!("VAEDecodeAudio"), run: run_audio_decode, stamp: None },
        Spec { name: "LoadAudio", def: def_load_audio, run: run_load_audio, stamp: Some(stamp_audio) },
        Spec { name: "SaveAudioAdvanced", def: recorded!("SaveAudioAdvanced"), run: run_save_audio, stamp: None },
        Spec { name: "LTXVScheduler", def: recorded!("LTXVScheduler"), run: run_ltx_scheduler, stamp: None },
        Spec { name: "LTXVCropGuides", def: recorded!("LTXVCropGuides"), run: run_crop_guides, stamp: None },
        Spec { name: "LTXAVTextEncoderLoader", def: def_av_text, run: run_av_text, stamp: Some(stamp_ckpt) },
        Spec { name: "LatentUpscaleModelLoader", def: def_up_loader, run: run_up_loader, stamp: Some(stamp_ckpt) },
        Spec { name: "LTXVLatentUpsampler", def: recorded!("LTXVLatentUpsampler"), run: run_upsampler, stamp: None },
        Spec { name: "LTXVImgToVideoInplace", def: recorded!("LTXVImgToVideoInplace"), run: run_img_inplace, stamp: None },
        Spec { name: "TrimVideoLatent", def: recorded!("TrimVideoLatent"), run: run_trim, stamp: None },
        Spec { name: "SolidMask", def: recorded!("SolidMask"), run: run_solid, stamp: None },
        Spec { name: "SetFirstSigma", def: recorded!("SetFirstSigma"), run: run_first_sigma, stamp: None },
        Spec { name: "LTXVPreprocess", def: recorded!("LTXVPreprocess"), run: run_preprocess, stamp: None },
    ]
}

fn stamp_ckpt(env: &Env, inputs: &std::collections::HashMap<String, Json>) -> String {
    let mut s = String::new();
    for (k, v) in inputs {
        let folder = match k.as_str() {
            "ckpt_name" => "checkpoints",
            "text_encoder" => "text_encoders",
            "model_name" => "latent_upscale_models",
            _ => continue,
        };
        if let Some(Ok(m)) = v.as_str().map(|n| env.resolve(folder, n).and_then(|p| Ok(std::fs::metadata(p)?))) {
            s += &format!("{}:{:?}", m.len(), m.modified().ok());
        }
    }
    s
}

// ---- the joint latent ---------------------------------------------------------------------------

fn want_latent<'a>(i: &'a Inputs, k: &str) -> Result<&'a Arc<Latent>> {
    match i.get(k)? {
        Value::Latent(l) => Ok(l),
        _ => bail!("{k} is not a latent"),
    }
}

fn copy_latent(l: &Latent) -> Latent {
    Latent { data: l.data.clone(), b: l.b, c: l.c, t: l.t, h: l.h, w: l.w, noise_mask: l.noise_mask.clone(), audio: l.audio.clone(), audio_only: l.audio_only }
}

fn run_concat(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (v, a) = (want_latent(i, "video_latent")?, want_latent(i, "audio_latent")?);
    ensure!(a.audio_only, "audio_latent is not a sound's latent (LTXVEmptyLatentAudio or an audio encoder makes one)");
    ensure!(v.audio.is_none() && !v.audio_only, "video_latent already carries a sound");
    ensure!(v.b == a.b, "the video latent has {} items, the audio latent {}", v.b, a.b);
    let mut out = copy_latent(v);
    out.audio = Some(Arc::new(Latent { audio: None, ..copy_latent(a) }));
    NodeOut::v(vec![Value::Latent(Arc::new(out))])
}

fn run_separate(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let av = want_latent(i, "av_latent")?;
    let Some(a) = &av.audio else { bail!("av_latent has no sound: it is not a joint audio-video latent (LTXVConcatAVLatent makes one)") };
    let video = Latent { audio: None, ..copy_latent(av) };
    NodeOut::v(vec![Value::Latent(Arc::new(video)), Value::Latent(a.clone())])
}

/// Latent frames of sound a second.
pub const AUDIO_LATENTS_PER_SECOND: f64 = 25.0;
pub const AUDIO_CHANNELS: usize = 8;
pub const AUDIO_BINS: usize = 16;

fn run_empty_audio(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let frames = i.int("frames_number")? as f64;
    let fps = i.float("frame_rate")?;
    ensure!(fps > 0.0, "a frame rate of {fps}");
    // the number of latent frames of the length of the clip; the audio autoencoder of the public LTX release
    // takes 16 kHz sound, 160 samples a mel frame and 4 mel frames a latent frame
    let n = ((frames / fps) * AUDIO_LATENTS_PER_SECOND).round().max(1.0) as usize;
    let b = i.int("batch_size")? as usize;
    let lat = Latent { audio_only: true, ..Latent::new(vec![0.0; b * AUDIO_CHANNELS * n * AUDIO_BINS], b, AUDIO_CHANNELS, n, AUDIO_BINS, 1) };
    NodeOut::v(vec![Value::Latent(Arc::new(lat))])
}

/// The LTX sigma schedule: linear from 1 to 0, shifted by a value that grows with the number of tokens
/// (1024 tokens: `base_shift`, 4096: `max_shift`), optionally stretched so the last non-zero sigma is `terminal`.
pub fn ltx_sigmas(steps: usize, max_shift: f64, base_shift: f64, stretch: bool, terminal: f64, tokens: usize) -> Vec<f32> {
    let mm = (max_shift - base_shift) / (4096.0 - 1024.0);
    let shift = tokens as f64 * mm + (base_shift - mm * 1024.0);
    let e = shift.exp() as f32;
    // single precision throughout, as the values are consumed (a large latent's shift is so big that the
    // first sigmas round to 1)
    // torch.linspace(1, 0, steps + 1): from both ends towards the middle
    let step = -1.0f32 / steps as f32;
    let mut s: Vec<f32> = (0..=steps).map(|k| if k < (steps + 1) / 2 { 1.0 + step * k as f32 } else { 0.0 - step * (steps - k) as f32 }).collect();
    for v in &mut s {
        if *v != 0.0 {
            *v = e / (e + (1.0 / *v - 1.0));
        }
    }
    if stretch {
        let last = s.iter().rev().find(|v| **v != 0.0).map(|v| 1.0 - v);
        if let Some(last) = last {
            let scale = last / (1.0 - terminal as f32);
            for v in s.iter_mut().filter(|v| **v != 0.0) {
                *v = 1.0 - (1.0 - *v) / scale;
            }
        }
    }
    s
}

fn run_ltx_scheduler(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let tokens = match i.0.get("latent") {
        Some(Value::Latent(l)) => l.t * l.h * l.w,
        _ => 4096,
    };
    let stretch = matches!(i.0.get("stretch"), Some(Value::Bool(true)));
    let s = ltx_sigmas(i.int("steps")? as usize, i.float("max_shift")?, i.float("base_shift")?, stretch, i.float("terminal")?, tokens);
    NodeOut::v(vec![Value::Sigmas(Arc::new(s))])
}

fn run_crop_guides(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // the guide frames LTXVAddGuide appends are not made by this server (the node is not implemented), so
    // a latent here has none to cut off
    let (Value::Cond(p), Value::Cond(n)) = (i.get("positive")?, i.get("negative")?) else { bail!("conditioning of the wrong type") };
    let l = want_latent(i, "latent")?;
    NodeOut::v(vec![Value::Cond(p.clone()), Value::Cond(n.clone()), Value::Latent(l.clone())])
}

// ---- loaders ------------------------------------------------------------------------------------

fn def_audio_vae(env: &Env) -> Json {
    rec_choices(rec("LTXVAudioVAELoader"), "ckpt_name", env.list("checkpoints"))
}
fn run_audio_vae(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let path = ctx.env.resolve("checkpoints", i.str("ckpt_name")?)?;
    NodeOut::v(vec![Value::Handle(Arc::new(Handle { ty: "VAE", path, tag: "audio".into() }))])
}

fn def_av_text(env: &Env) -> Json {
    rec_choices(rec_choices(rec("LTXAVTextEncoderLoader"), "ckpt_name", env.list("checkpoints")), "text_encoder", env.list("text_encoders"))
}
fn run_av_text(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let path = ctx.env.resolve("text_encoders", i.str("text_encoder")?)?;
    let ckpt = ctx.env.resolve("checkpoints", i.str("ckpt_name")?)?;
    NodeOut::v(vec![Value::Clip(Arc::new(Clip { path, extra: vec![ckpt], target: "ltxav".into(), handle: Mutex::new(None) }))])
}

fn def_up_loader(env: &Env) -> Json {
    rec_choices(rec("LatentUpscaleModelLoader"), "model_name", env.list("latent_upscale_models"))
}
fn run_up_loader(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let path = ctx.env.resolve("latent_upscale_models", i.str("model_name")?)?;
    NodeOut::v(vec![Value::Handle(Arc::new(Handle { ty: "LATENT_UPSCALE_MODEL", path, tag: String::new() }))])
}

// ---- sound ----------------------------------------------------------------------------------------

fn run_audio_decode(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let l = want_latent(i, "samples")?;
    let vae = if i.0.contains_key("audio_vae") { "audio_vae" } else { "vae" };
    let path = match i.get(vae)? {
        Value::Handle(h) => h.path.clone(),
        Value::Vae(v) => v.path.clone(),
        _ => bail!("{vae} is not an audio autoencoder"),
    };
    // a joint latent is decoded by its sound part
    let lat: &Latent = if let Some(a) = &l.audio { a } else { l };
    ensure!(lat.audio_only || lat.h == AUDIO_BINS, "the latent is not a sound's: it has {} channels of {}x{}", lat.c, lat.h, lat.w);
    (ctx.release_text)();
    NodeOut::v(vec![Value::Audio(Arc::new(ctx.engine.decode_audio(&path, lat)?))])
}

const AUDIO_EXT: &[&str] = &["wav", "flac", "mp3", "ogg", "opus", "m4a", "aac"];

fn def_load_audio(env: &Env) -> Json {
    let mut out = vec![];
    walk(&env.input, &env.input, &mut out, &|p| p.extension().and_then(|e| e.to_str()).map_or(false, |e| AUDIO_EXT.contains(&e.to_lowercase().as_str())));
    out.sort();
    rec_choices(rec("LoadAudio"), "audio", out)
}
fn stamp_audio(env: &Env, inputs: &std::collections::HashMap<String, Json>) -> String {
    inputs.get("audio").and_then(|v| v.as_str()).and_then(|n| std::fs::metadata(env.input.join(n)).ok()).map_or(String::new(), |m| format!("{}:{:?}", m.len(), m.modified().ok()))
}

/// A WAV file (PCM of 8, 16, 24 or 32 bits, or 32-bit float), whatever the extension of its name.
pub fn decode_wav(b: &[u8]) -> Result<Audio> {
    ensure!(b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a WAV file (only WAV is read; FLAC, MP3, Ogg and AAC are not)");
    let (mut fmt, mut data) = (None, None);
    let mut p = 12;
    while p + 8 <= b.len() {
        let len = u32::from_le_bytes(b[p + 4..p + 8].try_into()?) as usize;
        let end = (p + 8 + len).min(b.len());
        match &b[p..p + 4] {
            b"fmt " => fmt = Some(&b[p + 8..end]),
            b"data" => data = Some(&b[p + 8..end]),
            _ => {}
        }
        p = end + (len & 1);
    }
    let (Some(f), Some(d)) = (fmt, data) else { bail!("a WAV file without fmt or data") };
    ensure!(f.len() >= 16, "a short fmt chunk");
    let tag = u16::from_le_bytes(f[0..2].try_into()?);
    let ch = u16::from_le_bytes(f[2..4].try_into()?) as usize;
    let rate = u32::from_le_bytes(f[4..8].try_into()?);
    let bits = u16::from_le_bytes(f[14..16].try_into()?) as usize;
    ensure!(ch >= 1, "no channels");
    let bytes = bits / 8;
    ensure!(matches!((tag, bits), (1, 8) | (1, 16) | (1, 24) | (1, 32) | (3, 32) | (0xFFFE, 16) | (0xFFFE, 24) | (0xFFFE, 32)), "WAV format {tag} with {bits} bits is not read");
    let n = d.len() / (bytes * ch);
    let mut out = vec![0f32; ch * n];
    for s in 0..n {
        for c in 0..ch {
            let o = (s * ch + c) * bytes;
            let v = match (tag, bits) {
                (_, 8) => (d[o] as f32 - 128.0) / 128.0,
                (_, 16) => i16::from_le_bytes([d[o], d[o + 1]]) as f32 / 32768.0,
                (_, 24) => (i32::from_le_bytes([0, d[o], d[o + 1], d[o + 2]]) >> 8) as f32 / 8388608.0,
                (3, _) => f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]),
                _ => i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as f32 / 2147483648.0,
            };
            out[c * n + s] = v;
        }
    }
    Ok(Audio { data: out, b: 1, channels: ch, samples: n, rate })
}

fn run_load_audio(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let name = i.str("audio")?;
    ensure!(!name.contains(".."), "a file name with '..'");
    let a = decode_wav(&std::fs::read(ctx.env.input.join(name))?).map_err(|e| anyhow::anyhow!("{name}: {e:#}"))?;
    NodeOut::v(vec![Value::Audio(Arc::new(a))])
}

fn crc8(b: &[u8]) -> u8 {
    b.iter().fold(0u8, |mut c, &x| {
        c ^= x;
        for _ in 0..8 {
            c = if c & 0x80 != 0 { (c << 1) ^ 0x07 } else { c << 1 };
        }
        c
    })
}
fn crc16(b: &[u8]) -> u16 {
    b.iter().fold(0u16, |mut c, &x| {
        c ^= (x as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x8005 } else { c << 1 };
        }
        c
    })
}

/// A FLAC file of 16-bit sound with every block stored verbatim (valid FLAC, no compression).
pub fn encode_flac(a: &Audio) -> Result<Vec<u8>> {
    ensure!(a.channels >= 1 && a.channels <= 8, "FLAC takes 1 to 8 channels");
    let block = 4096usize;
    let total = a.samples;
    let pcm = |c: usize, s: usize| -> i16 { (a.data[c * a.samples + s].clamp(-1.0, 1.0) * 32767.0).round() as i16 };
    let mut out = b"fLaC".to_vec();
    // STREAMINFO, the last metadata block
    out.extend([0x80, 0, 0, 34]);
    out.extend((block as u16).to_be_bytes());
    out.extend((block as u16).to_be_bytes());
    out.extend([0, 0, 0, 0, 0, 0]);
    let packed: u64 = ((a.rate as u64 & 0xFFFFF) << 44) | (((a.channels as u64 - 1) & 7) << 41) | (15u64 << 36) | (total as u64 & 0xF_FFFF_FFFF);
    out.extend(packed.to_be_bytes());
    out.extend([0u8; 16]);
    let mut frame_no = 0u32;
    let mut s0 = 0;
    while s0 < total {
        let n = block.min(total - s0);
        let mut f = vec![0xFF, 0xF8];
        // block size in 16 bits after the frame number, rate from STREAMINFO, independent channels, 16 bits
        f.push(0x70);
        f.push(((a.channels as u8 - 1) << 4) | 0b1000);
        // the frame number as a UTF-8 style code
        let fnum = frame_no;
        if fnum < 0x80 {
            f.push(fnum as u8);
        } else if fnum < 0x800 {
            f.extend([0xC0 | (fnum >> 6) as u8, 0x80 | (fnum & 0x3F) as u8]);
        } else if fnum < 0x10000 {
            f.extend([0xE0 | (fnum >> 12) as u8, 0x80 | ((fnum >> 6) & 0x3F) as u8, 0x80 | (fnum & 0x3F) as u8]);
        } else {
            f.extend([0xF0 | (fnum >> 18) as u8, 0x80 | ((fnum >> 12) & 0x3F) as u8, 0x80 | ((fnum >> 6) & 0x3F) as u8, 0x80 | (fnum & 0x3F) as u8]);
        }
        f.extend(((n - 1) as u16).to_be_bytes());
        f.push(crc8(&f));
        for c in 0..a.channels {
            f.push(0x02);
            for s in s0..s0 + n {
                f.extend(pcm(c, s).to_be_bytes());
            }
        }
        let crc = crc16(&f);
        f.extend(crc.to_be_bytes());
        out.extend(f);
        frame_no += 1;
        s0 += n;
    }
    Ok(out)
}

fn run_save_audio(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Audio(a) = i.get("audio")? else { bail!("audio is not a sound") };
    let format = i.str("format").unwrap_or("flac");
    ensure!(format == "flac", "the format {format} is not written by this server (only flac is: no MP3 or Opus encoder is linked)");
    let prefix = i.str("filename_prefix")?;
    ensure!(!prefix.contains(".."), "a prefix with '..'");
    let (sub, base) = match prefix.rsplit_once('/') {
        Some((s, b)) => (s.to_string(), b.to_string()),
        None => (String::new(), prefix.to_string()),
    };
    let dir = ctx.env.output.join(&sub);
    std::fs::create_dir_all(&dir)?;
    let mut files = vec![];
    let per = a.channels * a.samples;
    for b in 0..a.b.max(1) {
        let item = Audio { data: a.data[b * per..(b + 1) * per].to_vec(), b: 1, channels: a.channels, samples: a.samples, rate: a.rate };
        let name = format!("{base}_{:05}_.flac", next_counter(&dir, &base));
        std::fs::write(dir.join(&name), encode_flac(&item)?)?;
        files.push(json!({"filename": name, "subfolder": sub, "type": "output"}));
    }
    Ok(NodeOut { values: vec![], ui: Some(json!({"audio": files})) })
}

// ---- upsampler, first-frame conditioning, preprocessing ----------------------------------------------

fn run_upsampler(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let l = want_latent(i, "samples")?;
    let Value::Handle(h) = i.get("upscale_model")? else { bail!("upscale_model is not a latent upscale model") };
    ensure!(ctx.engine.is_stand_in(), "the latent upsampler {} is not run by the {} engine yet", h.path.display(), ctx.engine.name());
    // two times in each direction, nearest
    let (nh, nw) = (l.h * 2, l.w * 2);
    let mut data = vec![0f32; l.b * l.c * l.t * nh * nw];
    for p in 0..l.b * l.c * l.t {
        for y in 0..nh {
            for x in 0..nw {
                data[(p * nh + y) * nw + x] = l.data[(p * l.h + y / 2) * l.w + x / 2];
            }
        }
    }
    NodeOut::v(vec![Value::Latent(Arc::new(Latent { audio: l.audio.clone(), ..Latent::new(data, l.b, l.c, l.t, nh, nw) }))])
}

fn run_img_inplace(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let l = want_latent(i, "latent")?;
    if matches!(i.0.get("bypass"), Some(Value::Bool(true))) {
        return NodeOut::v(vec![Value::Latent(l.clone())]);
    }
    ensure!(ctx.engine.is_stand_in(), "first-frame conditioning of a video latent is not run by the {} engine yet (the sampler keeps one noise mask a picture, not one a frame)", ctx.engine.name());
    let (Value::Image(img), Value::Vae(vae)) = (i.get("image")?, i.get("vae")?) else { bail!("image or vae of the wrong type") };
    let strength = i.float("strength")? as f32;
    let codec = crate::nodes_model::vae_of(ctx, vae)?;
    let (_, scale, _) = codec.info();
    let one = Image { data: img.data[..img.h * img.w * img.c].to_vec(), b: 1, h: img.h, w: img.w, c: img.c };
    let fit = crate::nodes_image::scale_image(&one, Method::Bilinear, l.w * scale, l.h * scale, true);
    let enc = crate::nodes_model::encode_pictures(codec.as_ref(), &fit)?;
    ensure!(enc.c == l.c && enc.h == l.h && enc.w == l.w, "the picture gives a latent of {}x{}x{}, the video latent is {}x{}x{}", enc.c, enc.h, enc.w, l.c, l.h, l.w);
    let mut data = l.data.clone();
    for b in 0..l.b {
        for c in 0..l.c {
            for p in 0..l.h * l.w {
                let k = ((b * l.c + c) * l.t) * l.h * l.w + p;
                data[k] = data[k] * (1.0 - strength) + enc.data[c * l.h * l.w + p] * strength;
            }
        }
    }
    NodeOut::v(vec![Value::Latent(Arc::new(Latent { data, ..copy_latent(l) }))])
}

fn run_preprocess(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // the stock node runs each picture through a lossy video codec at the given strength; this server has
    // none linked, so the pictures pass unchanged (the strength is read and not applied)
    let Value::Image(img) = i.get("image")? else { bail!("image is not a picture") };
    NodeOut::v(vec![Value::Image(img.clone())])
}

fn run_trim(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // drops the first frames (a negative amount counts from the end, as a slice does); an empty result is an error
    let l = want_latent(i, "samples")?;
    let t = i.int("trim_amount")?;
    let start = if t < 0 { l.t as i64 + t } else { t };
    ensure!(start >= 0 && (start as usize) < l.t, "cannot trim {t} frames from a latent of {}", l.t);
    let start = start as usize;
    let nt = l.t - start;
    let mut data = Vec::with_capacity(l.b * l.c * nt * l.h * l.w);
    for p in 0..l.b * l.c {
        let base = p * l.t * l.h * l.w;
        data.extend_from_slice(&l.data[base + start * l.h * l.w..base + l.t * l.h * l.w]);
    }
    NodeOut::v(vec![Value::Latent(Arc::new(Latent { noise_mask: l.noise_mask.clone(), audio: l.audio.clone(), ..Latent::new(data, l.b, l.c, nt, l.h, l.w) }))])
}

fn run_solid(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (w, h) = (i.int("width")? as usize, i.int("height")? as usize);
    NodeOut::v(vec![Value::Mask(Arc::new(Image { data: vec![i.float("value")? as f32; w * h], b: 1, h, w, c: 1 }))])
}

fn run_first_sigma(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Sigmas(s) = i.get("sigmas")? else { bail!("sigmas is not a sigma list") };
    let mut v = s.as_ref().clone();
    ensure!(!v.is_empty(), "no sigmas");
    v[0] = i.float("sigma")? as f32;
    NodeOut::v(vec![Value::Sigmas(Arc::new(v))])
}
