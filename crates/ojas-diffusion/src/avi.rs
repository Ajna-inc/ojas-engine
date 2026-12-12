//! A Motion-JPEG + PCM video file (AVI), so a clip with sound needs no external encoder.

use anyhow::{ensure, Result};
use image::codecs::jpeg::JpegEncoder;

fn chunk(out: &mut Vec<u8>, id: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(id);
    out.extend((body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
}

fn list(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(b"LIST");
    out.extend((body.len() as u32 + 4).to_le_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `rgb` holds the frames back to back, `audio` interleaved stereo in -1..1.
pub fn encode(rgb: &[u8], width: usize, height: usize, fps: u32, audio: &[f32], sample_rate: u32, quality: u8) -> Result<Vec<u8>> {
    let size = width * height * 3;
    ensure!(width > 0 && height > 0 && fps > 0, "empty video");
    ensure!(!rgb.is_empty() && rgb.len().is_multiple_of(size), "{} bytes are not {width}x{height} frames", rgb.len());
    let frames = rgb.len() / size;
    // one JPEG per frame, a share of the frames per core
    let pictures: Vec<&[u8]> = rgb.chunks_exact(size).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = pictures.len().div_ceil(threads).max(1);
    let jpegs = std::thread::scope(|s| {
        let jobs: Vec<_> = pictures
            .chunks(share)
            .map(|part| {
                s.spawn(move || {
                    part.iter()
                        .map(|f| {
                            let mut j = Vec::new();
                            JpegEncoder::new_with_quality(&mut j, quality).encode(f, width as u32, height as u32, image::ExtendedColorType::Rgb8)?;
                            Ok(j)
                        })
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().expect("a JPEG thread panicked")).collect::<Result<Vec<_>>>()
    })?
    .concat();
    let pcm: Vec<u8> = audio.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect();
    let samples = audio.len() / 2;
    let biggest = jpegs.iter().map(Vec::len).max().unwrap_or(0) as u32;

    // movie data: each frame followed by its share of the sound
    let mut movi = Vec::new();
    let mut index = Vec::new();
    let mut sent = 0;
    for (i, j) in jpegs.iter().enumerate() {
        let mut put = |id: &[u8; 4], body: &[u8]| {
            index.extend_from_slice(id);
            // offsets count from the `movi` fourcc
            index.extend(words(&[0x10, movi.len() as u32 + 4, body.len() as u32]));
            chunk(&mut movi, id, body);
        };
        put(b"00dc", j);
        let upto = if i + 1 == frames { samples } else { ((i + 1) * sample_rate as usize / fps as usize).min(samples) };
        if upto > sent {
            put(b"01wb", &pcm[sent * 4..upto * 4]);
            sent = upto;
        }
    }

    let mut hdrl = Vec::new();
    let (w, h) = (width as u32, height as u32);
    let avih = [1_000_000 / fps, biggest.saturating_mul(fps), 0, 0x10, frames as u32, 0, 2, biggest, w, h, 0, 0, 0, 0];
    chunk(&mut hdrl, b"avih", &words(&avih));
    let stream = |head: Vec<u8>, format: Vec<u8>, hdrl: &mut Vec<u8>| {
        let mut l = Vec::new();
        chunk(&mut l, b"strh", &head);
        chunk(&mut l, b"strf", &format);
        list(hdrl, b"strl", &l);
    };
    let mut video = b"vidsMJPG".to_vec();
    video.extend(words(&[0, 0, 0, 1, fps, 0, frames as u32, biggest, u32::MAX, 0, 0, w | (h << 16)]));
    let mut bitmap = words(&[40, w, h]);
    bitmap.extend([1u16, 24].iter().flat_map(|v| v.to_le_bytes()));
    bitmap.extend_from_slice(b"MJPG");
    bitmap.extend(words(&[size as u32, 0, 0, 0, 0]));
    stream(video, bitmap, &mut hdrl);
    let mut sound = b"auds".to_vec();
    sound.extend(words(&[1, 0, 0, 0, 1, sample_rate, 0, samples as u32, sample_rate, u32::MAX, 4, 0, 0]));
    // PCM, 2 channels, rate, bytes per second, block align 4, 16 bits
    let mut wave: Vec<u8> = [1u16, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
    wave.extend(words(&[sample_rate, sample_rate * 4]));
    wave.extend([4u16, 16].iter().flat_map(|v| v.to_le_bytes()));
    stream(sound, wave, &mut hdrl);

    let mut body = b"AVI ".to_vec();
    list(&mut body, b"hdrl", &hdrl);
    list(&mut body, b"movi", &movi);
    chunk(&mut body, b"idx1", &index);
    ensure!(body.len() < u32::MAX as usize, "file too large for AVI");
    let mut out = b"RIFF".to_vec();
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_container_declares_its_own_sizes() {
        let rgb = vec![128u8; 16 * 16 * 3 * 3];
        let audio = vec![0.25f32; 2 * 6000];
        let v = super::encode(&rgb, 16, 16, 24, &audio, 48_000, 90).unwrap();
        assert_eq!(&v[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(v[4..8].try_into().unwrap()) as usize, v.len() - 8);
        assert_eq!(v.windows(4).filter(|w| *w == b"00dc").count(), 6, "3 frames, each indexed once");
        assert!(super::encode(&rgb[1..], 16, 16, 24, &audio, 48_000, 90).is_err());
    }
}
