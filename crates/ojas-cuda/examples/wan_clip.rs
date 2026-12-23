//! A clip from a prompt (and, if asked, a starting picture) with Wan 2.2 TI2V-5B: text
//! encoder, transformer, autoencoder, one at a time on the device.
//!
//! wan_clip <text encoder> <transformer> <autoencoder> <out dir> "<prompt>"
//!     [--negative T] [--size WxH] [--frames N] [--steps N] [--shift S] [--guidance G]
//!     [--seed N] [--image PICTURE]
//!
//! Writes the frames as PNG, `clip.avi`, `inputs.safetensors` (what the sampler was given, for
//! `tools/wan/dump_step.py ... clip`) and `latent.safetensors` (`latent`, and `first`, the first
//! step's guided velocity). Sides are multiples of 32, frames 4n + 1.

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::textenc::TextEncoder;
use ojas_cuda::vae::CudaVae;
use ojas_cuda::CudaGpu;
use ojas_diffusion::ltx::sampler::Noise;
use ojas_diffusion::textenc::{prompt, Target, Tokenizer};
use ojas_diffusion::vae::latent::{denormalize, normalize, WAN22_MEAN, WAN22_STD};
use ojas_diffusion::vae::{Planar, Shape, Vae};
use ojas_diffusion::wan::flow_sigmas;
use ojas_formats::safetensors::write_f32;

const NEGATIVE: &str = "blurry, low quality, distorted, watermark, text, static";
const FPS: u32 = 24;

struct Args {
    files: [String; 4],
    prompt: String,
    negative: String,
    width: usize,
    height: usize,
    frames: usize,
    steps: usize,
    shift: f32,
    guidance: f32,
    seed: u64,
    image: Option<String>,
}

fn args() -> Result<Args> {
    let mut plain = Vec::new();
    let mut a = Args { files: Default::default(), prompt: String::new(), negative: NEGATIVE.into(), width: 480, height: 256, frames: 17, steps: 20, shift: 5.0, guidance: 5.0, seed: 1, image: None };
    let mut rest = std::env::args().skip(1);
    while let Some(arg) = rest.next() {
        let Some(name) = arg.strip_prefix("--") else {
            plain.push(arg);
            continue;
        };
        let value = rest.next().with_context(|| format!("--{name} needs a value"))?;
        match name {
            "negative" => a.negative = value,
            "size" => {
                let (w, h) = value.split_once('x').context("--size is WxH")?;
                (a.width, a.height) = (w.parse()?, h.parse()?);
            }
            "frames" => a.frames = value.parse()?,
            "steps" => a.steps = value.parse()?,
            "shift" => a.shift = value.parse()?,
            "guidance" => a.guidance = value.parse()?,
            "seed" => a.seed = value.parse()?,
            "image" => a.image = Some(value),
            _ => bail!("no option --{name}"),
        }
    }
    let Ok([encoder, transformer, autoencoder, out, prompt]) = <[String; 5]>::try_from(plain) else {
        bail!("usage: wan_clip <text encoder> <transformer> <autoencoder> <out dir> \"<prompt>\" [options]");
    };
    (a.files, a.prompt) = ([encoder, transformer, autoencoder, out], prompt);
    ensure!(a.width > 0 && a.height > 0 && a.width % 32 == 0 && a.height % 32 == 0, "{}x{}: sides are multiples of 32", a.width, a.height);
    ensure!(a.frames % 4 == 1 && a.steps > 0, "{} frames are not 4n + 1, or no steps", a.frames);
    Ok(a)
}

/// The picture scaled to cover the clip and cut to it, as one frame in -1..1.
fn picture(path: &str, width: usize, height: usize) -> Result<Planar> {
    let img = image::open(path).with_context(|| format!("opening {path}"))?;
    let img = img.resize_to_fill(width as u32, height as u32, image::imageops::FilterType::Lanczos3).to_rgb8();
    let shape = Shape::new(1, height, width, 3);
    let values: Vec<f32> = img.into_raw().iter().map(|&v| f32::from(v) / 127.5 - 1.0).collect();
    Ok(Planar::from_interleaved(&values, shape))
}

fn main() -> Result<()> {
    let a = args()?;
    let [encoder, transformer, autoencoder, out] = &a.files;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    let mut gpu = CudaGpu::new(0)?;

    let clock = Instant::now();
    // what the encoder's layers may take, 2 GB left for its activations
    let room = (gpu.mem_info()?.0 as u64).saturating_sub(2_000_000_000);
    let (positive, negative) = {
        let ltx = LtxGpu::new(&mut gpu)?;
        let mut e = TextEncoder::open(encoder)?;
        // every prompt reads each layer: from the device, not from the file again
        ltx.hold_text_layers(&mut e, room)?;
        let spiece = e.spiece()?;
        let tokenizer = Tokenizer::Umt5(&spiece);
        let encode = |text: &str| -> Result<Vec<f32>> { Ok(ltx.encode_prompt(&e, Target::Wan, &prompt(Target::Wan, &tokenizer, text)?)?.0) };
        (encode(&a.prompt)?, encode(&a.negative)?)
    };
    gpu.release_pool_memory()?;
    println!("two prompts encoded in {:.2?}, the file's reading included", clock.elapsed());

    let shape = Shape::new((a.frames - 1) / 4 + 1, a.height / 16, a.width / 16, 48);
    let start = match &a.image {
        None => None,
        Some(path) => {
            let clock = Instant::now();
            let b = CudaVae::new(&mut gpu)?;
            let vae = Vae::load(&b, autoencoder, false, true)?;
            let moments = vae.encode(&b, &picture(path, a.width, a.height)?)?;
            let mut z = vae.latent_of(&moments, None)?;
            normalize(&mut z, &WAN22_MEAN, &WAN22_STD)?;
            println!("picture encoded in {:.2?}, loading included", clock.elapsed());
            Some(z)
        }
    };
    gpu.release_pool_memory()?;

    let noise = Noise::new(a.seed).fill(shape.len());
    let sigmas = flow_sigmas(a.steps, a.shift);
    let dims = vec![shape.c, shape.t, shape.h, shape.w];
    let words = |v: &[f32]| vec![v.len() / 4096, 4096];
    let mut inputs = vec![
        ("noise".to_string(), dims.clone(), noise.clone()),
        ("positive".to_string(), words(&positive), positive.clone()),
        ("negative".to_string(), words(&negative), negative.clone()),
        ("sigmas".to_string(), vec![sigmas.len()], sigmas.clone()),
        ("guidance".to_string(), vec![1], vec![a.guidance]),
    ];
    if let Some(z) = &start {
        inputs.push(("start".to_string(), vec![shape.c, 1, shape.h, shape.w], z.data.clone()));
    }
    write_f32(&out.join("inputs.safetensors"), &inputs)?;

    // the picture's latent frame stays as it is, at noise level 0
    let plane = shape.h * shape.w;
    let hold = |x: &mut [f32]| {
        if let Some(z) = &start {
            for (to, from) in x.chunks_exact_mut(shape.t * plane).zip(z.data.chunks_exact(plane)) {
                to[..plane].copy_from_slice(from);
            }
        }
    };
    let mut x = noise;
    let mut first = Vec::new();
    {
        let ltx = LtxGpu::for_wan(&mut gpu)?;
        let clock = Instant::now();
        let model = ltx.load_wan(transformer)?;
        println!("transformer loaded in {:.2?}", clock.elapsed());
        let mut times = Vec::new();
        hold(&mut x);
        for pair in sigmas.windows(2) {
            let clock = Instant::now();
            let mut levels = vec![pair[0]; if start.is_some() { shape.t } else { 1 }];
            if start.is_some() {
                levels[0] = 0.0;
            }
            let step = |caption: &[f32]| ltx.wan_step(&model, &x, shape.t, shape.h, shape.w, &levels, caption);
            let (yes, mut v) = (step(&positive)?, step(&negative)?);
            v.iter_mut().zip(&yes).for_each(|(n, y)| *n += a.guidance * (y - *n));
            ensure!(v.iter().all(|v| v.is_finite()), "the transformer's output at noise level {} is not finite", pair[0]);
            x.iter_mut().zip(&v).for_each(|(x, v)| *x += v * (pair[1] - pair[0]));
            hold(&mut x);
            times.push(clock.elapsed().as_secs_f64());
            if first.is_empty() {
                first = v;
            }
        }
        let first_step = times[0];
        times.sort_by(f64::total_cmp);
        println!("{} steps, two passes each: median {:.3} s, first {first_step:.3} s", a.steps, times[times.len() / 2]);
    }
    gpu.release_pool_memory()?;
    write_f32(&out.join("latent.safetensors"), &[("latent".to_string(), dims.clone(), x.clone()), ("first".to_string(), dims, first)])?;

    let mut z = Planar::new(x, shape)?;
    denormalize(&mut z, &WAN22_MEAN, &WAN22_STD)?;
    let pixels = {
        let b = CudaVae::new(&mut gpu)?;
        let vae = Vae::load(&b, autoencoder, true, false)?;
        let clock = Instant::now();
        let pixels = vae.decode(&b, &z)?;
        println!("decoded {:?} in {:.2?}", pixels.shape, clock.elapsed());
        pixels
    };
    let s = pixels.shape;
    write_f32(&out.join("pixels.safetensors"), &[("pixels".to_string(), vec![s.c, s.t, s.h, s.w], pixels.data.clone())])?;
    let rgb: Vec<u8> = pixels.interleaved().iter().map(|v| ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8).collect();
    for (i, frame) in rgb.chunks_exact(s.h * s.w * 3).enumerate() {
        image::save_buffer(out.join(format!("frame{i:03}.png")), frame, s.w as u32, s.h as u32, image::ExtendedColorType::Rgb8)?;
    }
    std::fs::write(out.join("clip.avi"), ojas_diffusion::avi::encode(&rgb, s.w, s.h, FPS, &[], 48_000, 92)?)?;
    println!("{} frames in {}", s.t, out.display());
    Ok(())
}
