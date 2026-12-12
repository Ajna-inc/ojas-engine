//! Text features to a clip with sound: the two sampling stages around the latent upscaler,
//! then both decoders. The transformer leaves the device before decoding starts.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::model::{self, StepIn};
use ojas_diffusion::ltx::sampler::{self, Noise, STAGE1_SIGMAS, STAGE2_SIGMAS};
use ojas_diffusion::ltx::LtxConfig;
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

use super::{LtxBlock, LtxGpu};

const CHANNELS: usize = 128;
const AUDIO_CHANNELS: usize = 8;
const AUDIO_BINS: usize = 16;

/// The model's four files.
pub struct LtxFiles<'a> {
    pub transformer: &'a str,
    pub upscaler: &'a str,
    pub video_vae: &'a str,
    pub audio_vae: &'a str,
}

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
    /// `features` is the text encoder's `[tokens][6144]`. `log` receives one line per phase.
    pub fn generate(&self, files: &LtxFiles, features: &[f32], picture: Option<&Picture>, clip: &Clip, log: &mut dyn FnMut(String)) -> Result<Generated> {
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
            clock = std::time::Instant::now();
        };

        let stats = SafeTensors::open(files.video_vae).with_context(|| format!("opening {}", files.video_vae))?;
        let mean = stats.f32("per_channel_statistics.mean-of-means")?;
        let std = stats.f32("per_channel_statistics.std-of-means")?;
        drop(stats);

        let start = picture
            .map(|p| -> Result<[Vec<f32>; 2]> {
                let e = self.load_video_encoder(files.video_vae)?;
                Ok([self.encode_picture(&e, &p.half, width / 2, height / 2)?, self.encode_picture(&e, &p.full, width, height)?])
            })
            .transpose()?;
        if start.is_some() {
            lap(log, "picture encoded");
        }

        let mut video = noise.fill(CHANNELS * f * h1 * w1);
        let mut audio = noise.fill(AUDIO_CHANNELS * t_audio * AUDIO_BINS);
        {
            let mut g = Gguf::open(files.transformer)?;
            let c = LtxConfig::from_gguf(&g)?;
            let context = self.connect(&mut g, &c, features)?;
            lap(log, "text connectors");
            let host = model::Host::load(&mut g, &c)?;
            let blocks: Vec<LtxBlock> = (0..c.layers).map(|i| self.load_block(&mut g, i, &c)).collect::<Result<_>>()?;
            lap(log, "transformer loaded");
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
                        context: &context,
                        fps: fps as f32,
                        first_frame: free,
                    };
                    let (mut velocity, audio) = self.denoise(&host, &c, &blocks, &x)?;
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

            let upscaler = self.load_upscaler(files.upscaler)?;
            sampler::unnormalize(&mut video, &mean, &std);
            let mut up = self.upscale(&upscaler, &video, [f, h1, w1])?;
            sampler::normalize(&mut up, &mean, &std);
            drop(upscaler);
            lap(log, "latent upscaled");

            if let Some(s) = &start {
                first_frame(&mut up, h2 * w2, f, |x, i| *x = s[1][i]);
            }
            video = sampler::renoise(&up, STAGE2_SIGMAS[0], &mut noise);
            audio = sampler::renoise(&audio, STAGE2_SIGMAS[0], &mut noise);
            run(&mut video, &mut audio, [f, h2, w2], &STAGE2_SIGMAS, &mut noise, start.as_ref().map(|s| (&s[1][..], HOLD[1])))?;
            lap(log, "stage 2 (3 steps)");
        }
        self.sync()?;

        let wave = {
            let d = self.load_audio_decoder(files.audio_vae)?;
            self.decode_audio(&d, &audio, t_audio)?
        };
        lap(log, "audio decoded");

        let d = self.load_video_decoder(files.video_vae)?;
        sampler::unnormalize(&mut video, &d.mean, &d.std);
        let pixel_noise = noise.fill(3 * frames * height * width);
        // latent tiles of 512 px and 41 frames
        let px = self.decode_video_tiled(&d, &video, [f, h2, w2], &pixel_noise, [6, 16, 16], [2, 3, 3])?;
        lap(log, "video decoded");
        let n = frames * height * width;
        let mut rgb = vec![0u8; 3 * n];
        for k in 0..3 {
            for i in 0..n {
                rgb[i * 3 + k] = ((px[k * n + i] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        Ok(Generated { rgb, audio: wave })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;

    /// Writes a clip to `OJAS_LTX_OUT`, from the text features in `OJAS_LTX_FEATURES`
    /// (a safetensors file with tensor `out`).
    #[test]
    #[ignore]
    fn generates_a_clip() {
        let var = |n: &str| std::env::var(n).ok();
        let num = |n: &str, d: usize| var(n).and_then(|v| v.parse().ok()).unwrap_or(d);
        let (Some(transformer), Some(upscaler), Some(video_vae), Some(audio_vae), Some(features), Some(out)) =
            (var("OJAS_LTX_GGUF"), var("OJAS_LTX_UPSCALER"), var("OJAS_LTX_VAE"), var("OJAS_LTX_AUDIO_VAE"), var("OJAS_LTX_FEATURES"), var("OJAS_LTX_OUT"))
        else {
            return;
        };
        let features = SafeTensors::open(&features).unwrap().f32("out").unwrap();
        let clip = Clip { width: num("OJAS_LTX_WIDTH", 512), height: num("OJAS_LTX_HEIGHT", 320), frames: num("OJAS_LTX_FRAMES", 25), fps: 24, seed: num("OJAS_LTX_SEED", 1234) as u64 };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let files = LtxFiles { transformer: &transformer, upscaler: &upscaler, video_vae: &video_vae, audio_vae: &audio_vae };
        let start = std::time::Instant::now();
        let g = ltx.generate(&files, &features, None, &clip, &mut |l| eprintln!("{l}")).unwrap();
        eprintln!("total: {:.1} s", start.elapsed().as_secs_f64());
        let avi = ojas_diffusion::avi::encode(&g.rgb, clip.width, clip.height, clip.fps, &g.audio, crate::ltx::SAMPLE_RATE as u32, 92).unwrap();
        std::fs::write(&out, avi).unwrap();
    }
}
