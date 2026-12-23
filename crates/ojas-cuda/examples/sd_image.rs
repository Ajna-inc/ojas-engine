//! A picture from a prompt with an SD 1.5 or SDXL checkpoint.
//!
//! sd_image <checkpoint> <CLIP's merges.txt> <out.png> "<prompt>"
//!     [--negative T] [--size WxH] [--steps N] [--guidance G] [--seed N]
//!     [--sampler dpmpp_2m|euler] [--schedule karras|normal] [--lora FILE[:strength]]...
//!     [--noise FILE] [--save FILE]
//!
//! `--noise` takes the starting noise from the tensor `noise` of a safetensors file (what
//! `tools/unet/reference.py picture` writes) instead of the seed; `--save` writes the last latent
//! and the pixels to one.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use ojas_cuda::stable_diffusion::{Condition, Framing, Kind, Latents, Part, StableDiffusion};
use ojas_cuda::CudaGpu;
use ojas_diffusion::lora::LoraFile;
use ojas_diffusion::ltx::sampler::Noise;
use ojas_diffusion::unet::{euler, karras, Multistep};
use ojas_formats::safetensors::{write_f32, SafeTensors};

fn main() -> Result<()> {
    let mut plain = Vec::new();
    let (mut negative, mut size, mut steps, mut guidance, mut seed) = (String::new(), None, 30usize, 7.0f32, 1u64);
    let (mut sampler, mut schedule, mut loras, mut given, mut save) = ("dpmpp_2m".to_string(), "karras".to_string(), Vec::new(), None, None);
    let mut rest = std::env::args().skip(1);
    while let Some(arg) = rest.next() {
        let Some(name) = arg.strip_prefix("--") else {
            plain.push(arg);
            continue;
        };
        let value = rest.next().with_context(|| format!("--{name} needs a value"))?;
        match name {
            "negative" => negative = value,
            "size" => {
                let (w, h) = value.split_once('x').context("--size is WxH")?;
                size = Some((w.parse::<usize>()?, h.parse::<usize>()?));
            }
            "steps" => steps = value.parse()?,
            "guidance" => guidance = value.parse()?,
            "seed" => seed = value.parse()?,
            "sampler" => sampler = value,
            "schedule" => schedule = value,
            "lora" => {
                let (file, strength) = value.rsplit_once(':').and_then(|(f, s)| Some((f, s.parse::<f32>().ok()?))).unwrap_or((&value, 1.0));
                loras.push((Arc::new(LoraFile::open(file)?), strength, strength));
            }
            "noise" => given = Some(value),
            "save" => save = Some(value),
            _ => bail!("no option --{name}"),
        }
    }
    let Ok([checkpoint, merges, out, prompt]) = <[String; 4]>::try_from(plain) else {
        bail!("usage: sd_image <checkpoint> <merges.txt> <out.png> \"<prompt>\" [options]");
    };
    ensure!(steps > 0 && ["dpmpp_2m", "euler"].contains(&sampler.as_str()) && ["karras", "normal"].contains(&schedule.as_str()), "no such sampler or schedule, or no steps");

    let mut gpu = CudaGpu::new(0)?;
    let t = Instant::now();
    let mut sd = StableDiffusion::open(&mut gpu, &checkpoint, Some(&merges))?;
    let side = if sd.kind == Kind::Sdxl { 1024 } else { 512 };
    let (width, height) = size.unwrap_or((side, side));
    ensure!(width > 0 && height > 0 && width % 8 == 0 && height % 8 == 0, "{width}x{height}: sides are multiples of 8");
    eprintln!("{:?}, opened in {:.2} s", sd.kind, t.elapsed().as_secs_f32());
    if !loras.is_empty() {
        sd.set_loras(&loras)?;
    }
    let t = Instant::now();
    [Part::Text, Part::UNet, Part::Autoencoder].into_iter().try_for_each(|p| sd.load(p))?;
    eprintln!("loaded in {:.2} s", t.elapsed().as_secs_f32());

    let t = Instant::now();
    let texts = [sd.encode(&prompt)?, sd.encode(&negative)?];
    eprintln!("two prompts in {:.3} s", t.elapsed().as_secs_f32());
    let framing = Framing::whole(height as u32, width as u32);
    let conditions = texts.each_ref().map(|text| Condition { text, framing });

    let sigmas = if schedule == "karras" { karras(steps, sd.schedule.min(), sd.schedule.max()) } else { sd.schedule.normal(steps) };
    let (h, w) = (height / 8, width / 8);
    let mut noise = match &given {
        Some(file) => SafeTensors::open(file)?.f32("noise")?,
        None => Noise::new(seed).fill(4 * h * w),
    };
    ensure!(noise.len() == 4 * h * w, "{} values of noise for a latent of 4x{h}x{w}", noise.len());
    // the first level is the most noise the model knows: its input there has a deviation of one
    noise.iter_mut().for_each(|v| *v *= (1.0 + sigmas[0] * sigmas[0]).sqrt());
    let mut x = Latents { data: noise, n: 1, h, w };
    let (mut multistep, mut times) = (Multistep::default(), Vec::new());
    for level in sigmas.windows(2) {
        let t = Instant::now();
        let clean = sd.denoise(&x, level[0], &conditions)?;
        let guided: Vec<f32> = clean[0].iter().zip(&clean[1]).map(|(c, u)| u + guidance * (c - u)).collect();
        match sampler.as_str() {
            "euler" => euler(&mut x.data, &guided, level[0], level[1]),
            _ => multistep.step(&mut x.data, guided, level[0], level[1]),
        }
        times.push(t.elapsed().as_secs_f64());
    }
    let total: f64 = times.iter().sum();
    let first = times[0];
    times.sort_by(f64::total_cmp);
    eprintln!("{steps} steps in {total:.2} s: the first {first:.4}, median {:.4}, least {:.4}", times[times.len() / 2], times[0]);

    let t = Instant::now();
    let picture = sd.decode(&x)?.remove(0);
    eprintln!("decoded in {:.3} s", t.elapsed().as_secs_f32());
    let bytes: Vec<u8> = picture.interleaved().iter().map(|v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    image::RgbImage::from_raw(width as u32, height as u32, bytes).context("the picture's size")?.save(&out)?;
    if let Some(file) = save {
        let scale = sd.latent_scale();
        let z: Vec<f32> = x.data.iter().map(|v| v / scale).collect();
        write_f32(Path::new(&file), &[("latent".into(), vec![1, 4, h, w], x.data), ("z".into(), vec![1, 4, h, w], z), ("pixels".into(), vec![3, height, width], picture.data)])?;
    }
    Ok(())
}
