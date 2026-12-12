//! `ojas video`: a text prompt to a clip with sound, with the LTX-2.5 distilled model.

use anyhow::Result;

use crate::flags::RunOpts;

#[cfg(not(feature = "cuda"))]
pub fn video(_dir: &str, _prompt: Option<&str>, _o: &RunOpts) -> Result<()> {
    anyhow::bail!("`ojas video` needs a CUDA build (--features cuda)")
}

#[cfg(feature = "cuda")]
pub fn video(dir: &str, prompt: Option<&str>, o: &RunOpts) -> Result<()> {
    use anyhow::{ensure, Context};
    use ojas_cuda::ltx::{Clip, LtxFiles, LtxGpu, Picture, SAMPLE_RATE};

    let prompt = prompt.map(str::to_string).or_else(|| o.prompt.clone()).context("video needs a prompt")?;
    let mut files = Vec::new();
    collect(std::path::Path::new(dir), 2, &mut files)?;
    files.sort();
    // the first file whose name holds every word
    let find = |words: &[&str], ext: &str| -> Option<&String> {
        files.iter().find(|f| {
            let name = f.rsplit('/').next().unwrap_or(f).to_lowercase();
            name.ends_with(ext) && words.iter().all(|w| name.contains(w))
        })
    };
    let need = |words: &[&str], ext: &str| find(words, ext).with_context(|| format!("no {ext} file named like {words:?} under {dir}"));
    let transformer = match &o.dit {
        Some(p) => p.clone(),
        None => find(&["ltx", "q4_k"], ".gguf").or_else(|| find(&["ltx", "transformer"], ".gguf")).context("no transformer .gguf found; name one with --dit")?.clone(),
    };
    let text = need(&["gemma", "ltx"], ".safetensors")?;
    let upscaler = need(&["upscaler"], ".safetensors")?;
    let video_vae = need(&["video-vae"], ".safetensors")?;
    let audio_vae = need(&["audio-vae"], ".safetensors")?;

    let size = o.size.as_deref().unwrap_or("1280x704");
    let (w, h) = size.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).context("--size is WIDTHxHEIGHT")?;
    let clip = Clip { width: w, height: h, frames: o.frames.unwrap_or(121), fps: o.fps.unwrap_or(24), seed: u64::from(o.sample.seed) };
    ensure!(clip.width % 64 == 0 && clip.height % 64 == 0, "width and height must be multiples of 64");
    ensure!(clip.frames % 8 == 1, "--frames must be 8k + 1");
    let out = o.out.as_deref().unwrap_or("video.avi");

    ensure!(o.images.len() <= 1, "video starts from one --image");
    let picture = o
        .images
        .first()
        .map(|p| -> Result<Picture> {
            // by content: the extension is often wrong
            let img = image::ImageReader::open(p).and_then(|r| r.with_guessed_format()).with_context(|| format!("opening {p}"))?.decode().with_context(|| format!("decoding {p}"))?.to_rgb8();
            Ok(Picture { half: planes(&img, w / 2, h / 2)?, full: planes(&img, w, h)? })
        })
        .transpose()?;

    let start = std::time::Instant::now();
    let mut gpu = ojas_cuda::CudaGpu::new(0)?;
    let ltx = LtxGpu::new(&mut gpu)?;
    let features = ltx.encode_text(text, &prompt)?;
    eprintln!("text encoded: {:.1} s", start.elapsed().as_secs_f64());
    let model = LtxFiles { transformer: &transformer, upscaler, video_vae, audio_vae };
    let g = ltx.generate(&model, &features, picture.as_ref(), &clip, &mut |l| eprintln!("{l}"))?;
    let avi = ojas_diffusion::avi::encode(&g.rgb, clip.width, clip.height, clip.fps, &g.audio, SAMPLE_RATE as u32, 92)?;
    std::fs::write(out, avi).with_context(|| format!("writing {out}"))?;
    eprintln!("{out}: {} frames of {}x{} in {:.1} s", clip.frames, clip.width, clip.height, start.elapsed().as_secs_f64());
    Ok(())
}

/// The picture cropped to the clip's shape and scaled, `[3, h, w]` in -1..1. The model was
/// trained on frames out of compressed video, so it goes through one JPEG round trip.
#[cfg(feature = "cuda")]
fn planes(img: &image::RgbImage, w: usize, h: usize) -> Result<Vec<f32>> {
    let (iw, ih) = (u64::from(img.width()), u64::from(img.height()));
    // centre crop to the target's aspect ratio
    let (cw, ch) = if iw * h as u64 > ih * w as u64 { (ih * w as u64 / h as u64, ih) } else { (iw, iw * h as u64 / w as u64) };
    let cut = image::imageops::crop_imm(img, ((iw - cw) / 2) as u32, ((ih - ch) / 2) as u32, cw.max(1) as u32, ch.max(1) as u32).to_image();
    let sized = image::imageops::resize(&cut, w as u32, h as u32, image::imageops::FilterType::Lanczos3);
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 90).encode_image(&sized)?;
    let back = image::load_from_memory(&jpeg)?.to_rgb8();
    let mut out = vec![0.0f32; 3 * w * h];
    for (i, p) in back.pixels().enumerate() {
        for k in 0..3 {
            out[k * w * h + i] = f32::from(p.0[k]) / 127.5 - 1.0;
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn collect(dir: &std::path::Path, depth: usize, out: &mut Vec<String>) -> Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            if depth > 0 {
                collect(&p, depth - 1, out)?;
            }
        } else if let Some(s) = p.to_str() {
            out.push(s.to_string());
        }
    }
    Ok(())
}
