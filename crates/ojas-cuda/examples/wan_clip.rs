//! A clip from a prompt with Wan 2.2: text encoder, transformer, autoencoder, one at a time on
//! the device. The model is TI2V-5B, which can also start from a picture, or the 14B
//! text-to-video pair, of which the high-noise expert makes the first steps and the low-noise
//! one the rest.
//!
//! wan_clip <text encoder> <transformer> <autoencoder> <out dir> "<prompt>"
//!     [--negative T] [--size WxH] [--frames N] [--steps N] [--shift S] [--guidance G]
//!     [--seed N] [--image PICTURE] [--lora FILE[@STRENGTH]] [--words FILE]
//!     [--low TRANSFORMER [--low-lora FILE[@STRENGTH]] [--low-guidance G] [--boundary B | --switch N]]
//!
//! With --low the first transformer is the high-noise expert; it runs while the noise level is at
//! least B (0.875), or for N steps. At a guidance of 1 the negative prompt is not used. A text to
//! video model has other defaults (832x480, 81 frames, 20 steps, shift 8, guidance 3.5), and with
//! --lora those of the 4-step adapters (4 steps, shift 5, guidance 1). --words keeps the encoded
//! prompts in a file: it is read if it exists, whatever the prompts, and else written. With
//! --steps 0 nothing but that is done.
//!
//! Writes the frames as PNG, `clip.avi`, `inputs.safetensors` (what the sampler was given, for
//! `tools/wan/dump_step.py ... clip`) and `latent.safetensors` (`latent`, and `first`, the first
//! step's guided velocity). Sides are multiples of 32 (14B: 16), frames 4n + 1.

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use ojas_cuda::dit::{Dit, Info, Kind, StepIn};
use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::read_ahead;
use ojas_cuda::textenc::TextEncoder;
use ojas_cuda::vae::CudaVae;
use ojas_cuda::CudaGpu;
use ojas_diffusion::lora::LoraFile;
use ojas_diffusion::ltx::sampler::Noise;
use ojas_diffusion::placing::place;
use ojas_diffusion::textenc::{prompt, Target, Tokenizer};
use ojas_diffusion::vae::latent::{denormalize, normalize, WAN21_MEAN, WAN21_STD, WAN22_MEAN, WAN22_STD};
use ojas_diffusion::vae::{Planar, Shape, Vae};
use ojas_diffusion::wan::{flow_sigmas, switch_step, T2V_BOUNDARY};
use ojas_formats::safetensors::{write_f32, SafeTensors};

const NEGATIVE: &str = "blurry, low quality, distorted, watermark, text, static";

/// A transformer, its adapter with a strength, and the guidance of its steps.
struct Expert {
    info: Info,
    lora: Option<(String, f32)>,
    guidance: f32,
}

struct Args {
    encoder: String,
    autoencoder: String,
    out: String,
    prompt: String,
    negative: String,
    /// One, or the high-noise and the low-noise one.
    experts: Vec<Expert>,
    width: usize,
    height: usize,
    frames: usize,
    seed: u64,
    image: Option<String>,
    words: Option<String>,
    sigmas: Vec<f32>,
    /// Steps of the first expert.
    split: usize,
}

fn args() -> Result<Args> {
    let mut plain = Vec::new();
    let mut given = std::collections::HashMap::new();
    let mut rest = std::env::args().skip(1);
    const NAMES: [&str; 15] = ["negative", "size", "frames", "steps", "shift", "guidance", "seed", "image", "lora", "words", "low", "low-lora", "low-guidance", "boundary", "switch"];
    while let Some(arg) = rest.next() {
        let Some(name) = arg.strip_prefix("--") else {
            plain.push(arg);
            continue;
        };
        ensure!(NAMES.contains(&name), "no option --{name}");
        let value = rest.next().with_context(|| format!("--{name} needs a value"))?;
        given.insert(name.to_string(), value);
    }
    let Ok([encoder, transformer, autoencoder, out, prompt]) = <[String; 5]>::try_from(plain) else {
        bail!("usage: wan_clip <text encoder> <transformer> <autoencoder> <out dir> \"<prompt>\" [options]");
    };
    let mut take = |name: &str| given.remove(name);
    fn number<T: std::str::FromStr>(name: &str, value: Option<String>, other: T) -> Result<T> {
        value.map_or(Ok(other), |v| v.parse().map_err(|_| anyhow::anyhow!("--{name} {v}")))
    }
    let lora = |value: Option<String>| -> Result<Option<(String, f32)>> {
        let Some(v) = value else { return Ok(None) };
        Ok(Some(match v.rsplit_once('@').and_then(|(file, s)| Some((file.to_string(), s.parse().ok()?))) {
            Some(split) => split,
            None => (v, 1.0),
        }))
    };
    let open = |path: &str| Info::read(Kind::Wan, path).with_context(|| format!("reading {path}"));

    let info = open(&transformer)?;
    let first_lora = lora(take("lora"))?;
    let large = info.out_channels == 16;
    let ((width, height), frames, steps, shift, guidance) = match (large, first_lora.is_some()) {
        (false, _) => ((480, 256), 17, 20, 5.0, 5.0),
        (true, false) => ((832, 480), 81, 20, 8.0, 3.5),
        (true, true) => ((832, 480), 81, 4, 5.0, 1.0),
    };
    let (width, height) = match take("size") {
        None => (width, height),
        Some(v) => {
            let (w, h) = v.split_once('x').context("--size is WxH")?;
            (w.parse()?, h.parse()?)
        }
    };
    let frames = number("frames", take("frames"), frames)?;
    let steps: usize = number("steps", take("steps"), steps)?;
    let sigmas = flow_sigmas(steps, number("shift", take("shift"), shift)?);
    let guidance = number("guidance", take("guidance"), guidance)?;
    let mut experts = vec![Expert { info, lora: first_lora, guidance }];
    let mut split = steps;
    if let Some(low) = take("low") {
        let low = Expert { info: open(&low)?, lora: lora(take("low-lora"))?, guidance: number("low-guidance", take("low-guidance"), guidance)? };
        let sizes = |i: &Info| (i.channels, i.out_channels, i.context);
        ensure!(sizes(&low.info) == sizes(&experts[0].info), "the two experts do not take the same latents and prompts");
        experts.push(low);
        let boundary = number("boundary", take("boundary"), T2V_BOUNDARY)?;
        split = number("switch", take("switch"), switch_step(&sigmas, boundary))?.min(steps);
    }
    let a = Args {
        encoder,
        autoencoder,
        out,
        prompt,
        negative: take("negative").unwrap_or_else(|| NEGATIVE.into()),
        experts,
        width,
        height,
        frames,
        seed: number("seed", take("seed"), 1)?,
        image: take("image"),
        words: take("words"),
        sigmas,
        split,
    };
    if let Some(name) = given.keys().next() {
        bail!("--{name} is for a pair of experts: it goes with --low");
    }
    let info = &a.experts[0].info;
    ensure!(info.channels == info.out_channels && matches!(info.channels, 16 | 48), "a transformer of {} channels in and {} out is not run here", info.channels, info.out_channels);
    ensure!(a.image.is_none() || !large, "only the 5B model starts from a picture");
    let side = if large { 16 } else { 32 };
    ensure!(a.width > 0 && a.height > 0 && a.width % side == 0 && a.height % side == 0, "{}x{}: sides are multiples of {side}", a.width, a.height);
    ensure!(a.frames % 4 == 1, "{} frames are not 4n + 1", a.frames);
    ensure!(steps > 0 || a.words.is_some(), "no steps, and no --words to write");
    // an adapter that does not fit is found now, not after a minute of reading
    for e in &a.experts {
        ensure!(e.lora.as_ref().is_none_or(|l| Path::new(&l.0).is_file()), "no file {:?}", e.lora);
    }
    Ok(a)
}

/// The hidden states of the prompt and of the negative one, from the file of `--words` if it is there.
fn words(gpu: &mut CudaGpu, a: &Args) -> Result<(Vec<f32>, Vec<f32>)> {
    if let Some(path) = a.words.as_ref().filter(|p| Path::new(p).exists()) {
        let r = SafeTensors::open(path)?;
        println!("prompts from {path}");
        return Ok((r.f32("positive")?, r.f32("negative")?));
    }
    let clock = Instant::now();
    // what the encoder's layers may take, 2 GB left for its activations
    let room = (gpu.mem_info()?.0 as u64).saturating_sub(2_000_000_000);
    let (positive, negative) = {
        let ltx = LtxGpu::new(gpu)?;
        let mut e = TextEncoder::open(&a.encoder)?;
        // every prompt reads each layer: from the device, not from the file again
        ltx.hold_text_layers(&mut e, room)?;
        let spiece = e.spiece()?;
        let tokenizer = Tokenizer::Umt5(&spiece);
        let encode = |text: &str| -> Result<Vec<f32>> { Ok(ltx.encode_prompt(&e, Target::Wan, &prompt(Target::Wan, &tokenizer, text)?)?.0) };
        (encode(&a.prompt)?, encode(&a.negative)?)
    };
    gpu.release_pool_memory()?;
    println!("two prompts encoded in {:.2?}, the file's reading included", clock.elapsed());
    if let Some(path) = &a.words {
        let width = a.experts[0].info.context;
        let entry = |n: &str, v: &[f32]| (n.to_string(), vec![v.len() / width, width], v.to_vec());
        write_f32(Path::new(path), &[entry("positive", &positive), entry("negative", &negative)])?;
    }
    Ok((positive, negative))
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
    let out = Path::new(&a.out);
    std::fs::create_dir_all(out)?;
    let mut gpu = CudaGpu::new(0)?;
    let (positive, negative) = words(&mut gpu, &a)?;
    if a.sigmas.len() < 2 {
        return Ok(());
    }

    let channels = a.experts[0].info.channels;
    // pixels a latent pixel, the autoencoder's statistics, frames a second
    let (scale, mean, std, fps): (usize, &[f32], &[f32], u32) = if channels == 16 { (8, &WAN21_MEAN, &WAN21_STD, 16) } else { (16, &WAN22_MEAN, &WAN22_STD, 24) };
    let shape = Shape::new((a.frames - 1) / 4 + 1, a.height / scale, a.width / scale, channels);
    let start = match &a.image {
        None => None,
        Some(path) => {
            let clock = Instant::now();
            let b = CudaVae::new(&mut gpu)?;
            let vae = Vae::load(&b, &a.autoencoder, false, true)?;
            let moments = vae.encode(&b, &picture(path, a.width, a.height)?)?;
            let mut z = vae.latent_of(&moments, None)?;
            normalize(&mut z, mean, std)?;
            println!("picture encoded in {:.2?}, loading included", clock.elapsed());
            Some(z)
        }
    };
    gpu.release_pool_memory()?;

    let noise = Noise::new(a.seed).fill(shape.len());
    let sigmas = &a.sigmas;
    let dims = vec![shape.c, shape.t, shape.h, shape.w];
    let words = |v: &[f32]| vec![v.len() / a.experts[0].info.context, a.experts[0].info.context];
    let mut inputs = vec![
        ("noise".to_string(), dims.clone(), noise.clone()),
        ("positive".to_string(), words(&positive), positive.clone()),
        ("negative".to_string(), words(&negative), negative.clone()),
        ("sigmas".to_string(), vec![sigmas.len()], sigmas.clone()),
        ("guidance".to_string(), vec![1], vec![a.experts[0].guidance]),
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
    hold(&mut x);
    let mut turns = vec![0..a.split, a.split..sigmas.len() - 1];
    turns.truncate(a.experts.len());
    for (n, (e, steps)) in a.experts.iter().zip(turns).enumerate().filter(|(_, (_, steps))| !steps.is_empty()) {
        let clock = Instant::now();
        let ahead = read_ahead::finish(e.info.path.as_ref())?;
        let waited = clock.elapsed();
        let adapters = match &e.lora {
            Some((path, strength)) => vec![(place(&LoraFile::open(path)?, &e.info.sites, &e.info.aliases).with_context(|| path.clone())?, *strength)],
            None => vec![],
        };
        let mut model = Dit::load(&mut gpu, &e.info, None)?;
        model.set_adapters(&adapters)?;
        drop(adapters);
        println!("{} loaded in {:.2?}, {waited:.2?} of it waiting for the disk; {:.1} GB were read ahead", e.info.path, clock.elapsed(), ahead as f64 / 1e9);
        if let Some(next) = a.experts.get(n + 1).filter(|_| steps.end < sigmas.len() - 1) {
            let started = read_ahead::start(next.info.path.as_ref(), Some(e.info.path.as_ref()))?;
            println!("the next expert's file: {started:?}");
        }
        let mut times = Vec::new();
        for i in steps {
            let (level, end) = (sigmas[i], sigmas[i + 1]);
            let clock = Instant::now();
            let mut levels = vec![level; if start.is_some() { shape.t } else { 1 }];
            if start.is_some() {
                levels[0] = 0.0;
            }
            let mut step = |caption: &[f32], id: u64| {
                model.step(&StepIn { latent: &x, frames: shape.t, height: shape.h, width: shape.w, sigmas: &levels, caption, id, pooled: &[], guidance: None, references: &[], controls: &[], clean: false, wan: Default::default() })
            };
            let mut v = step(&positive, 0)?;
            if e.guidance != 1.0 {
                v.iter_mut().zip(&step(&negative, 1)?).for_each(|(y, n)| *y = n + e.guidance * (*y - n));
            }
            ensure!(v.iter().all(|v| v.is_finite()), "the transformer's output at noise level {level} is not finite");
            x.iter_mut().zip(&v).for_each(|(x, v)| *x += v * (end - level));
            hold(&mut x);
            times.push(clock.elapsed().as_secs_f64());
            if first.is_empty() {
                first = v;
            }
        }
        model.close()?;
        let first_step = times[0];
        times.sort_by(f64::total_cmp);
        let passes = if e.guidance == 1.0 { "one pass" } else { "two passes" };
        println!("{} steps, {passes} each: median {:.3} s, first {first_step:.3} s", times.len(), times[times.len() / 2]);
    }
    gpu.release_pool_memory()?;
    write_f32(&out.join("latent.safetensors"), &[("latent".to_string(), dims.clone(), x.clone()), ("first".to_string(), dims, first)])?;

    let mut z = Planar::new(x, shape)?;
    denormalize(&mut z, mean, std)?;
    let pixels = {
        let b = CudaVae::new(&mut gpu)?;
        let vae = Vae::load(&b, &a.autoencoder, true, false)?;
        let clock = Instant::now();
        let pixels = vae.decode(&b, &z)?;
        println!("decoded {:?} in {:.2?}", pixels.shape, clock.elapsed());
        pixels
    };
    let s = pixels.shape;
    // for comparisons of small clips; a long one's would be a gigabyte
    if pixels.data.len() < 50_000_000 {
        write_f32(&out.join("pixels.safetensors"), &[("pixels".to_string(), vec![s.c, s.t, s.h, s.w], pixels.data.clone())])?;
    }
    let rgb: Vec<u8> = pixels.interleaved().iter().map(|v| ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8).collect();
    for (i, frame) in rgb.chunks_exact(s.h * s.w * 3).enumerate() {
        image::save_buffer(out.join(format!("frame{i:03}.png")), frame, s.w as u32, s.h as u32, image::ExtendedColorType::Rgb8)?;
    }
    std::fs::write(out.join("clip.avi"), ojas_diffusion::avi::encode(&rgb, s.w, s.h, fps, &[], 48_000, 92)?)?;
    println!("{} frames in {}", s.t, out.display());
    Ok(())
}
