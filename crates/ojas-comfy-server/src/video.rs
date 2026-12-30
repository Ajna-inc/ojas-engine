//! Video files without a codec library: Motion-JPEG in an AVI container, with 16-bit PCM sound.
//!
//! A pure-Rust H.264/VP9/AV1 encoder of useful quality does not exist, and the choices that do
//! (OpenH264, FFmpeg's LGPL build) are binaries a user would have to install. This container is
//! the one every picture tool can read (FFmpeg, VLC, Blender) and the one written here byte for byte
//! from the AVI and WAVEFORMATEX layouts; browsers do not play it, so the app's video preview goes
//! through the frames, not the file. A different codec slots in behind `encode`/`decode`.

use crate::value::{Audio, Image};
use anyhow::{bail, ensure, Result};

fn u32le(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn u16le(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn chunk(fcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = fcc.to_vec();
    u32le(&mut v, body.len() as u32);
    v.extend_from_slice(body);
    if body.len() % 2 == 1 {
        v.push(0);
    }
    v
}
fn list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut inner = kind.to_vec();
    inner.extend_from_slice(body);
    chunk(b"LIST", &inner)
}

pub fn jpeg_frame(img: &Image, b: usize, quality: u8) -> Result<Vec<u8>> {
    ensure!(img.c >= 3, "a picture of {} channels", img.c);
    let n = img.h * img.w;
    let mut rgb = Vec::with_capacity(n * 3);
    for p in 0..n {
        for c in 0..3 {
            rgb.push((img.data[(b * n + p) * img.c + c] * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
        }
    }
    let mut out = vec![];
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality).encode(&rgb, img.w as u32, img.h as u32, image::ExtendedColorType::Rgb8)?;
    Ok(out)
}

/// The sound as little-endian 16-bit samples interleaved over the channels of its first batch item.
fn pcm16(a: &Audio) -> Vec<u8> {
    let mut out = Vec::with_capacity(a.samples * a.channels * 2);
    for s in 0..a.samples {
        for c in 0..a.channels {
            let v = (a.data[c * a.samples + s].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

pub fn encode_avi(frames: &Image, fps: f64, audio: Option<&Audio>, quality: u8) -> Result<Vec<u8>> {
    ensure!(frames.b >= 1, "a video of no frames");
    ensure!(fps > 0.0, "a frame rate of {fps}");
    let (w, h) = (frames.w as u32, frames.h as u32);
    let jpegs: Vec<Vec<u8>> = (0..frames.b).map(|b| jpeg_frame(frames, b, quality)).collect::<Result<_>>()?;
    let (rate_n, rate_d) = ((fps * 1000.0).round() as u32, 1000u32);
    let pcm = audio.map(pcm16);
    let block = audio.map_or(0, |a| a.channels as u32 * 2);

    let mut hdrl = vec![];
    let mut avih = vec![];
    u32le(&mut avih, (1_000_000.0 / fps).round() as u32); // microseconds per frame
    u32le(&mut avih, 0);
    u32le(&mut avih, 0);
    u32le(&mut avih, 0x10); // has an index
    u32le(&mut avih, frames.b as u32);
    u32le(&mut avih, 0);
    u32le(&mut avih, if audio.is_some() { 2 } else { 1 });
    u32le(&mut avih, 1 << 20);
    u32le(&mut avih, w);
    u32le(&mut avih, h);
    for _ in 0..4 {
        u32le(&mut avih, 0);
    }
    hdrl.extend(chunk(b"avih", &avih));

    let mut strh = b"vidsMJPG".to_vec();
    u32le(&mut strh, 0);
    u16le(&mut strh, 0);
    u16le(&mut strh, 0);
    u32le(&mut strh, 0);
    u32le(&mut strh, rate_d);
    u32le(&mut strh, rate_n);
    u32le(&mut strh, 0);
    u32le(&mut strh, frames.b as u32);
    u32le(&mut strh, 1 << 20);
    u32le(&mut strh, 0xffff_ffff);
    u32le(&mut strh, 0);
    for v in [0u16, 0, w as u16, h as u16] {
        u16le(&mut strh, v);
    }
    let mut strf = vec![];
    u32le(&mut strf, 40);
    u32le(&mut strf, w);
    u32le(&mut strf, h);
    u16le(&mut strf, 1);
    u16le(&mut strf, 24);
    strf.extend_from_slice(b"MJPG");
    u32le(&mut strf, w * h * 3);
    for _ in 0..4 {
        u32le(&mut strf, 0);
    }
    let mut strl = chunk(b"strh", &strh);
    strl.extend(chunk(b"strf", &strf));
    hdrl.extend(list(b"strl", &strl));

    if let (Some(a), Some(p)) = (audio, &pcm) {
        let mut strh = b"audsPCM ".to_vec();
        u32le(&mut strh, 0);
        u16le(&mut strh, 0);
        u16le(&mut strh, 0);
        u32le(&mut strh, 0);
        u32le(&mut strh, block);
        u32le(&mut strh, a.rate * block);
        u32le(&mut strh, 0);
        u32le(&mut strh, (p.len() as u32) / block);
        u32le(&mut strh, 1 << 16);
        u32le(&mut strh, 0xffff_ffff);
        u32le(&mut strh, block);
        for _ in 0..4 {
            u16le(&mut strh, 0);
        }
        let mut wf = vec![];
        u16le(&mut wf, 1);
        u16le(&mut wf, a.channels as u16);
        u32le(&mut wf, a.rate);
        u32le(&mut wf, a.rate * block);
        u16le(&mut wf, block as u16);
        u16le(&mut wf, 16);
        let mut strl = chunk(b"strh", &strh);
        strl.extend(chunk(b"strf", &wf));
        hdrl.extend(list(b"strl", &strl));
    }

    // the frames, each followed by the sound that plays during it
    let mut movi = b"movi".to_vec();
    let mut idx = vec![];
    let total_samples = pcm.as_ref().map_or(0, |p| p.len() / block as usize);
    let mut given = 0usize;
    for (k, j) in jpegs.iter().enumerate() {
        let off = movi.len() as u32;
        movi.extend(chunk(b"00dc", j));
        idx.extend_from_slice(b"00dc");
        u32le(&mut idx, 0x10);
        u32le(&mut idx, off);
        u32le(&mut idx, j.len() as u32);
        if let (Some(a), Some(p)) = (audio, &pcm) {
            let upto = if k + 1 == jpegs.len() { total_samples } else { ((k + 1) as f64 * a.rate as f64 / fps).round() as usize }.min(total_samples);
            if upto > given {
                let bytes = &p[given * block as usize..upto * block as usize];
                let off = movi.len() as u32;
                movi.extend(chunk(b"01wb", bytes));
                idx.extend_from_slice(b"01wb");
                u32le(&mut idx, 0x10);
                u32le(&mut idx, off);
                u32le(&mut idx, bytes.len() as u32);
                given = upto;
            }
        }
    }
    let mut body = b"AVI ".to_vec();
    body.extend(list(b"hdrl", &hdrl));
    body.extend(chunk(b"LIST", &movi));
    body.extend(chunk(b"idx1", &idx));
    let mut out = b"RIFF".to_vec();
    u32le(&mut out, body.len() as u32);
    out.extend(body);
    Ok(out)
}

pub struct Decoded {
    pub frames: Image,
    pub fps: f64,
    pub audio: Option<Audio>,
}

pub fn is_avi(bytes: &[u8]) -> bool {
    bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI "
}

pub fn decode_avi(bytes: &[u8]) -> Result<Decoded> {
    ensure!(is_avi(bytes), "not an AVI file (this server reads Motion-JPEG AVI; other codecs need a codec library it does not ship)");
    let riff_end = 8 + u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    // (type, handler, scale, rate) per stream, in order; the frames and sound by stream number
    let mut streams: Vec<(Vec<u8>, Vec<u8>, u32, u32)> = vec![];
    let mut wave: Option<(u16, u32, u16)> = None; // channels, rate, bits
    let mut jpegs: Vec<&[u8]> = vec![];
    let mut pcm: Vec<u8> = vec![];
    fn walk<'a>(
        bytes: &'a [u8], mut p: usize, end: usize, streams: &mut Vec<(Vec<u8>, Vec<u8>, u32, u32)>, wave: &mut Option<(u16, u32, u16)>, jpegs: &mut Vec<&'a [u8]>, pcm: &mut Vec<u8>,
    ) -> Result<()> {
        while p + 8 <= end {
            let id = &bytes[p..p + 4];
            let size = u32::from_le_bytes(bytes[p + 4..p + 8].try_into().unwrap()) as usize;
            let body = p + 8;
            ensure!(body + size <= bytes.len(), "a truncated chunk");
            if id == b"LIST" {
                walk(bytes, body + 4, body + size, streams, wave, jpegs, pcm)?;
            } else if id == b"strh" && size >= 28 {
                let rd = |o: usize| u32::from_le_bytes(bytes[body + o..body + o + 4].try_into().unwrap());
                streams.push((bytes[body..body + 4].to_vec(), bytes[body + 4..body + 8].to_vec(), rd(20), rd(24)));
            } else if id == b"strf" && streams.last().map_or(false, |s| s.0 == b"auds") && size >= 16 {
                let rd16 = |o: usize| u16::from_le_bytes(bytes[body + o..body + o + 2].try_into().unwrap());
                let format = rd16(0);
                if format != 1 {
                    bail!("sound of format {format} (only 16-bit PCM is read)");
                }
                *wave = Some((rd16(2), u32::from_le_bytes(bytes[body + 4..body + 8].try_into().unwrap()), rd16(14)));
            } else if id[2] == b'd' && id[3] == b'c' || id[2] == b'd' && id[3] == b'b' {
                if id[..2] == *b"00" {
                    jpegs.push(&bytes[body..body + size]);
                }
            } else if id[2] == b'w' && id[3] == b'b' && id[..2] == *b"01" {
                pcm.extend_from_slice(&bytes[body..body + size]);
            }
            p = body + size + (size & 1);
        }
        Ok(())
    }
    walk(bytes, 12, bytes.len().min(riff_end), &mut streams, &mut wave, &mut jpegs, &mut pcm)?;
    let v = streams.iter().find(|s| s.0 == b"vids").ok_or_else(|| anyhow::anyhow!("an AVI without a video stream"))?;
    ensure!(v.1 == b"MJPG" || v.1 == b"mjpg" || v.1 == b"jpeg", "an AVI with the codec '{}' (Motion-JPEG is the one this server reads)", String::from_utf8_lossy(&v.1));
    ensure!(!jpegs.is_empty(), "an AVI without frames");
    let fps = if v.2 > 0 { v.3 as f64 / v.2 as f64 } else { 25.0 };
    let (mut data, mut dims) = (vec![], (0usize, 0usize));
    for j in &jpegs {
        let img = image::load_from_memory_with_format(j, image::ImageFormat::Jpeg)?.to_rgb8();
        let d = (img.height() as usize, img.width() as usize);
        if dims == (0, 0) {
            dims = d;
        }
        ensure!(d == dims, "frames of different sizes");
        data.extend(img.as_raw().iter().map(|v| *v as f32 / 255.0));
    }
    let frames = Image { data, b: jpegs.len(), h: dims.0, w: dims.1, c: 3 };
    let audio = match wave {
        Some((ch, rate, 16)) if !pcm.is_empty() && ch > 0 => {
            let ch = ch as usize;
            let samples = pcm.len() / 2 / ch;
            let mut d = vec![0f32; ch * samples];
            for s in 0..samples {
                for c in 0..ch {
                    let o = (s * ch + c) * 2;
                    d[c * samples + s] = i16::from_le_bytes([pcm[o], pcm[o + 1]]) as f32 / 32768.0;
                }
            }
            Some(Audio { data: d, b: 1, channels: ch, samples, rate })
        }
        _ => None,
    };
    Ok(Decoded { frames, fps, audio })
}

/// A short gradient clip, for tests and the conformance runner's placeholder inputs.
pub fn placeholder_clip(w: usize, h: usize, frames: usize, fps: f64) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(frames * w * h * 3);
    for f in 0..frames {
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[x as f32 / w as f32, y as f32 / h as f32, f as f32 / frames.max(1) as f32]);
            }
        }
    }
    encode_avi(&Image { data, b: frames, h, w, c: 3 }, fps, None, 90)
}
