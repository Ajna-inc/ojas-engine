//! Text features to a clip with sound: the two sampling stages around the latent upscaler,
//! then both decoders. The transformer leaves the device before decoding starts.

use anyhow::{ensure, Result};
use ojas_diffusion::ltx::model::StepIn;
use ojas_diffusion::ltx::sampler::{self, Noise, STAGE1_SIGMAS, STAGE2_SIGMAS};

use super::session::Session;
use super::LtxGpu;

const CHANNELS: usize = 128;
const AUDIO_CHANNELS: usize = 8;
const AUDIO_BINS: usize = 16;

/// Free device memory the tiled video decode wants.
const DECODE_ROOM: usize = 8 << 30;

pub struct Clip {
    pub width: usize,
    pub height: usize,
    /// whole frames per second, as asked
    pub frames: usize,
    pub fps: u32,
    pub seed: u64,
}

/// The picture a clip starts from, `[3, height, width]` in -1..1 at both stage sizes.
pub struct Picture {
    /// half the clip's size
    pub half: Vec<f32>,
    pub full: Vec<f32>,
}

/// How far each stage holds the first frame to the picture: the distilled workflow lets the
/// half-size stage move it and pins it after upscaling.
const HOLD: [f32; 2] = [0.7, 1.0];

/// The first frame of a channel-major latent `[channels, f, h, w]`, `plane = h * w`.
fn first_frame(x: &mut [f32], plane: usize, frames: usize, mut each: impl FnMut(&mut f32, usize)) {
    for (c, channel) in x.chunks_exact_mut(plane * frames).enumerate() {
        for (i, v) in channel[..plane].iter_mut().enumerate() {
            each(v, c * plane + i);
        }
    }
}

pub struct Generated {
    /// frames back to back, 8-bit RGB
    pub rgb: Vec<u8>,
    /// interleaved stereo at [`super::SAMPLE_RATE`]
    pub audio: Vec<f32>,
}

impl LtxGpu<'_> {
    /// One clip. `context` is [`LtxGpu::prompt_context`]'s; `log` receives one line per phase.
    pub fn generate(&self, s: &mut Session, context: &[f32], picture: Option<&Picture>, clip: &Clip, log: &mut dyn FnMut(String)) -> Result<Generated> {
        let Clip { width, height, frames, fps, seed } = *clip;
        ensure!(width % 64 == 0 && height % 64 == 0 && width > 0 && height > 0, "width and height must be multiples of 64");
        ensure!(frames % 8 == 1, "frames must be 8k + 1");
        ensure!(fps > 0, "fps must be positive");
        let f = (frames - 1) / 8 + 1;
        // 25 audio latents per second
        let t_audio = ((frames as f64 / fps as f64) * 25.0).round().max(1.0) as usize;
        let (h1, w1) = (height / 64, width / 64);
        let (h2, w2) = (2 * h1, 2 * w1);
        let mut noise = Noise::new(seed);
        let mut clock = std::time::Instant::now();
        let mut lap = |log: &mut dyn FnMut(String), what: &str| {
            log(format!("{what}: {:.1} s", clock.elapsed().as_secs_f64()));
            // nothing unless OJAS_CUDA_PROFILE is set
            self.profile.report(self.gpu, what);
            clock = std::time::Instant::now();
        };

        for b in &mut s.blocks {
            self.restore(b)?;
        }
        let (mean, std) = (s.video.mean.clone(), s.video.std.clone());

        let start = picture
            .map(|p| -> Result<[Vec<f32>; 2]> { Ok([self.encode_picture(&s.encoder, &p.half, width / 2, height / 2)?, self.encode_picture(&s.encoder, &p.full, width, height)?]) })
            .transpose()?;
        if start.is_some() {
            lap(log, "picture encoded");
        }

        let mut video = noise.fill(CHANNELS * f * h1 * w1);
        let mut audio = noise.fill(AUDIO_CHANNELS * t_audio * AUDIO_BINS);
        {
            let (host, ends, c) = (&s.host, &s.ends, &s.config);
            let blocks: Vec<&super::LtxBlock> = s.blocks.iter().map(|b| &b.item).collect();
            // `image` and its strength: the model sees the first frame blended towards the
            // picture at a lower noise level, and its prediction is blended the same way
            let mut run = |video: &mut Vec<f32>, audio: &mut Vec<f32>, shape: [usize; 3], sigmas: &[f32], noise: &mut Noise, image: Option<(&[f32], f32)>| {
                let plane = shape[1] * shape[2];
                sampler::sample(video, audio, sigmas, noise, |v, a, sigma| {
                    let mut fed = v.to_vec();
                    let free = image.map_or(1.0, |(_, hold)| 1.0 - hold);
                    if let Some((image, _)) = image {
                        first_frame(&mut fed, plane, shape[0], |x, i| *x = free * *x + (1.0 - free) * image[i]);
                    }
                    let x = StepIn {
                        video: &fed,
                        video_shape: shape,
                        audio: a,
                        audio_shape: [AUDIO_CHANNELS, t_audio, AUDIO_BINS],
                        sigma,
                        context,
                        fps: fps as f32,
                        first_frame: free,
                        layout: Default::default(),
                    };
                    let (mut velocity, audio) = self.denoise(host, ends, c, &blocks, &x)?;
                    if let Some((image, _)) = image {
                        // the velocity that takes the sampler's own state to the blended result
                        first_frame(&mut velocity, plane, shape[0], |out, i| {
                            let at = shape[0] * plane * (i / plane) + i % plane;
                            let clean = free * (fed[at] - sigma * *out) + (1.0 - free) * image[i];
                            *out = (v[at] - clean) / sigma;
                        });
                    }
                    Ok::<_, anyhow::Error>((velocity, audio))
                })
            };
            run(&mut video, &mut audio, [f, h1, w1], &STAGE1_SIGMAS, &mut noise, start.as_ref().map(|s| (&s[0][..], HOLD[0])))?;
            lap(log, "stage 1 (8 steps)");

            sampler::unnormalize(&mut video, &mean, &std);
            let mut up = self.upscale(&s.upscaler, &video, [f, h1, w1])?;
            sampler::normalize(&mut up, &mean, &std);
            lap(log, "latent upscaled");

            if let Some(s) = &start {
                first_frame(&mut up, h2 * w2, f, |x, i| *x = s[1][i]);
            }
            video = sampler::renoise(&up, STAGE2_SIGMAS[0], &mut noise);
            audio = sampler::renoise(&audio, STAGE2_SIGMAS[0], &mut noise);
            run(&mut video, &mut audio, [f, h2, w2], &STAGE2_SIGMAS, &mut noise, start.as_ref().map(|s| (&s[1][..], HOLD[1])))?;
            ends.forget();
            lap(log, "stage 2 (3 steps)");
        }
        self.sync()?;

        let wave = self.decode_audio(&s.audio, &audio, t_audio)?;
        lap(log, "audio decoded");

        let moved = self.make_room(s, DECODE_ROOM)?;
        if moved > 0 {
            lap(log, &format!("{moved} blocks moved to host memory"));
        }
        let d = &s.video;
        sampler::unnormalize(&mut video, &d.mean, &d.std);
        let pixel_noise = noise.fill_wide(3 * frames * height * width);
        // latent tiles of 704 px and 41 frames, about 12 GB at the peak. Smaller ones
        // visibly soften frames: the decoder's deep stages need the context
        let px = self.decode_video_tiled(d, &video, [f, h2, w2], &pixel_noise, [6, 22, 22], [2, 4, 4]);
        // also after a failed decode: the next clip needs the memory back
        self.gpu.release_pool_memory()?;
        let px = px?;
        lap(log, "video decoded");
        let n = frames * height * width;
        let mut rgb = vec![0u8; 3 * n];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let share = n.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (t, part) in rgb.chunks_mut(3 * share).enumerate() {
                let px = &px;
                scope.spawn(move || {
                    for (i, p) in part.chunks_exact_mut(3).enumerate() {
                        for (k, v) in p.iter_mut().enumerate() {
                            *v = ((px[k * n + t * share + i] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        }
                    }
                });
            }
        });
        Ok(Generated { rgb, audio: wave })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ltx::LtxFiles;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// Writes a clip to `OJAS_LTX_OUT`, from the text features in `OJAS_LTX_FEATURES`
    /// (a safetensors file with tensor `out`).
    #[test]
    #[ignore]
    fn generates_a_clip() {
        let var = |n: &str| std::env::var(n).ok();
        let num = |n: &str, d: usize| var(n).and_then(|v| v.parse().ok()).unwrap_or(d);
        let (Some(transformer), Some(upscaler), Some(video_vae), Some(audio_vae), Some(text_encoder), Some(features), Some(out)) =
            (var("OJAS_LTX_GGUF"), var("OJAS_LTX_UPSCALER"), var("OJAS_LTX_VAE"), var("OJAS_LTX_AUDIO_VAE"), var("OJAS_LTX_TEXT"), var("OJAS_LTX_FEATURES"), var("OJAS_LTX_OUT"))
        else {
            return;
        };
        let features = SafeTensors::open(&features).unwrap().f32("out").unwrap();
        let mut clip = Clip { width: num("OJAS_LTX_WIDTH", 512), height: num("OJAS_LTX_HEIGHT", 320), frames: num("OJAS_LTX_FRAMES", 25), fps: 24, seed: num("OJAS_LTX_SEED", 1234) as u64 };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let files = LtxFiles { transformer: &transformer, upscaler: &upscaler, video_vae: &video_vae, audio_vae: &audio_vae, text_encoder: &text_encoder, enhancer: None };
        let mut log = |l: String| eprintln!("{l}");
        let mut session = ltx.load_session(&files, &mut log).unwrap();
        let context = ltx.context_from_features(&mut session, &features).unwrap();
        let start = std::time::Instant::now();
        let g = ltx.generate(&mut session, &context, None, &clip, &mut log).unwrap();
        eprintln!("first clip: {:.1} s", start.elapsed().as_secs_f64());
        // a second clip on the loaded models, another seed
        clip.seed += 1;
        let start = std::time::Instant::now();
        ltx.generate(&mut session, &context, None, &clip, &mut log).unwrap();
        eprintln!("second clip: {:.1} s", start.elapsed().as_secs_f64());
        let avi = ojas_diffusion::avi::encode(&g.rgb, clip.width, clip.height, clip.fps, &g.audio, crate::ltx::SAMPLE_RATE as u32, 92).unwrap();
        std::fs::write(&out, avi).unwrap();
    }
}
