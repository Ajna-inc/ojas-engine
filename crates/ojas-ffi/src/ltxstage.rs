//! The stages of LTX-2.5 around the transformer (text encoder, latent upscaler, video and audio
//! decoders) through the C interface. One thread per handle owns the stage's device state until
//! the handle is closed.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_cuda::ltx::{AudioDecoder, LtxGpu, TextEncoder, Upscaler, VideoDecoder, VideoEncoder, VideoVae23};
use ojas_diffusion::ltx::vae23::Clip;
use ojas_cuda::CudaGpu;
use ojas_diffusion::ltx::sampler::{self, Noise};
use ojas_formats::safetensors::SafeTensors;

use super::{copy, guard};

const CHANNELS: usize = 128;

enum Stage {
    Text(TextEncoder),
    Upscaler(Upscaler, Vec<f32>, Vec<f32>),
    Video(VideoDecoder),
    Audio(AudioDecoder),
    Encoder(VideoEncoder),
    /// LTX 2.3's convolutional autoencoder, decoding
    Video23(VideoVae23),
    /// and encoding a picture
    Encoder23(VideoVae23),
}

/// Whether `path` holds LTX 2.3's convolutional video autoencoder (its tensors are named `vae.decoder.up_blocks...` in a
/// one-file checkpoint, `decoder.up_blocks...` in a file of its own) and not 2.5's diffusion decoder.
fn is_conv_vae(path: &str) -> Result<bool> {
    let st = SafeTensors::open_prefixed(path, "vae.")?;
    Ok(st.shape("decoder.up_blocks.0.res_blocks.0.conv1.conv.weight").is_ok())
}

enum Input {
    Prompt(String),
    Latent { values: Vec<f32>, shape: [usize; 3], seed: u64 },
}

fn open_stage(g: &LtxGpu, kind: &str, path: &str, stats: Option<&str>) -> Result<Stage> {
    Ok(match kind {
        "text" => Stage::Text(TextEncoder::open(path)?),
        "upscaler" => {
            // the upscaler works on latents before the autoencoder's normalisation
            let stats = stats.context("the upscaler needs the video autoencoder's file for the latent statistics")?;
            let st = SafeTensors::open_prefixed(stats, "vae.")?;
            let mean = st.f32("per_channel_statistics.mean-of-means")?;
            let std = st.f32("per_channel_statistics.std-of-means")?;
            Stage::Upscaler(g.load_upscaler(path)?, mean, std)
        }
        "video" if is_conv_vae(path)? => Stage::Video23(g.load_video_vae23(path)?),
        "video" => Stage::Video(g.load_video_decoder(path)?),
        "audio" => Stage::Audio(g.load_audio_decoder(path)?),
        "encoder" if is_conv_vae(path)? => Stage::Encoder23(g.load_video_vae23(path)?),
        "encoder" => Stage::Encoder(g.load_video_encoder(path)?),
        _ => bail!("no LTX stage called {kind}"),
    })
}

fn run_stage(g: &LtxGpu, stage: &Stage, input: Input) -> Result<(Vec<f32>, [usize; 3])> {
    let plain = |v: Result<Vec<f32>>| v.map(|v| (v, [0; 3]));
    match (stage, input) {
        (Stage::Text(e), Input::Prompt(prompt)) => plain(g.encode_text(e, &prompt)),
        (Stage::Upscaler(u, mean, std), Input::Latent { mut values, shape, .. }) => {
            ensure!(values.len() == CHANNELS * shape.iter().product::<usize>(), "a latent of another size");
            sampler::unnormalize(&mut values, mean, std);
            let mut up = g.upscale(u, &values, shape)?;
            sampler::normalize(&mut up, mean, std);
            Ok((up, u.output_shape(shape)))
        }
        (Stage::Video(d), Input::Latent { mut values, shape, seed }) => {
            let [f, h, w] = shape;
            ensure!(f > 0 && values.len() == CHANNELS * f * h * w, "a latent of another size");
            sampler::unnormalize(&mut values, &d.mean, &d.std);
            let noise = Noise::new(seed).fill_wide(3 * (8 * f - 7) * (h * 32) * (w * 32));
            // latent tiles of 704 px and 41 frames, as the pipeline decodes
            plain(g.decode_video_tiled(d, &values, shape, &noise, [6, 22, 22], [2, 4, 4]))
        }
        // 2.3's decoder takes the normalised latent and does its own statistics
        (Stage::Video23(v), Input::Latent { values, shape: [f, h, w], .. }) => {
            ensure!(f > 0 && values.len() == CHANNELS * f * h * w, "a latent of another size");
            let px = g.decode_video23(v, &Clip::new(CHANNELS, f, h, w, values))?;
            Ok((px.data, [px.f, px.h, px.w]))
        }
        (Stage::Audio(d), Input::Latent { values, shape, .. }) => plain(g.decode_audio(d, &values, shape[0])),
        // the input is a picture, `[3, height, width]` in -1..1
        (Stage::Encoder(e), Input::Latent { values, shape, .. }) => plain(g.encode_picture(e, &values, shape[2], shape[1])),
        (Stage::Encoder23(v), Input::Latent { values, shape, .. }) => {
            let (h, w) = (shape[1], shape[2]);
            ensure!(h % 32 == 0 && w % 32 == 0 && values.len() == 3 * h * w, "a picture of another size");
            let z = g.encode_video23(v, &Clip::new(3, 1, h, w, values))?;
            Ok((z.data, [z.f, z.h, z.w]))
        }
        _ => bail!("this stage does not take that input"),
    }
}

type Job = Box<dyn FnOnce(&LtxGpu, &Stage) + Send>;

pub struct OjasLtxStage {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    /// the last result, until the caller takes it
    out: Vec<f32>,
    /// `[frames, height, width]` of the result, where it has them (the upscaler's, the autoencoders'), else zeros
    shape: [usize; 3],
}

impl OjasLtxStage {
    fn open(kind: String, path: String, stats: Option<String>, device: usize) -> Result<OjasLtxStage> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas-ltx-stage".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            {
                match LtxGpu::new(&mut gpu).and_then(|g| open_stage(&g, &kind, &path, stats.as_deref()).map(|s| (g, s))) {
                    Ok((g, stage)) => {
                        let _ = ready.send(Ok(()));
                        for job in inbox {
                            job(&g, &stage);
                        }
                    }
                    Err(e) => drop(ready.send(Err(e))),
                }
            }
            // the stage is gone: give its memory back; there is nothing to report to
            let _ = gpu.release_pool_memory();
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasLtxStage { jobs: Some(jobs), worker: Some(worker), out: Vec::new(), shape: [0; 3] })
    }

    fn run(&mut self, input: Input) -> Result<i64> {
        let (answer, answered) = mpsc::channel::<Result<(Vec<f32>, [usize; 3])>>();
        let job: Job = Box::new(move |g, s| {
            let out = catch_unwind(AssertUnwindSafe(|| run_stage(g, s, input))).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
            let _ = answer.send(out);
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        (self.out, self.shape) = answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))??;
        Ok(self.out.len() as i64)
    }
}

impl Drop for OjasLtxStage {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// # Safety
/// `p` is null or a NUL-terminated string.
unsafe fn text(p: *const c_char) -> Result<Option<String>> {
    Ok(if p.is_null() { None } else { Some(CStr::from_ptr(p).to_str()?.to_string()) })
}

/// Opens a stage: `kind` is "text", "upscaler", "video" or "audio". `stats` is the video
/// autoencoder's file for the upscaler, else null.
///
/// # Safety
/// The strings are NUL-terminated or null.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_stage_open(kind: *const c_char, path: *const c_char, stats: *const c_char, device: c_int) -> *mut OjasLtxStage {
    guard(std::ptr::null_mut(), || {
        let (Some(kind), Some(path)) = (text(kind)?, text(path)?) else { bail!("open needs a kind and a path") };
        ensure!(device >= 0, "a negative device");
        Ok(Box::into_raw(Box::new(OjasLtxStage::open(kind, path, text(stats)?, device as usize)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_stage_close(p: *mut OjasLtxStage) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// The text encoder's features of `prompt`, `[tokens][6144]`; returns their length in values,
/// or -1. Read them with [`ojas_ltx_stage_take`].
///
/// # Safety
/// `p` is an open handle and `prompt` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_stage_text(p: *mut OjasLtxStage, prompt: *const c_char) -> i64 {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        let prompt = text(prompt)?.ok_or_else(|| anyhow!("no prompt"))?;
        h.run(Input::Prompt(prompt))
    })
}

/// Runs a latent through the stage; returns the result's length in values, or -1.
/// The upscaler and the video decoder take `[128, frames, height, width]`; the audio decoder
/// takes `[8, frames, 16]` (`height` and `width` ignored). `seed` is the video decoder's noise.
///
/// # Safety
/// `p` is an open handle and `latent` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_stage_run(p: *mut OjasLtxStage, latent: *const f32, len: usize, frames: usize, height: usize, width: usize, seed: u64) -> i64 {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        let values = copy(latent, len)?;
        h.run(Input::Latent { values, shape: [frames, height, width], seed })
    })
}

/// # Safety
/// `p` is an open handle and `out` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_stage_take(p: *mut OjasLtxStage, out: *mut f32, len: usize) -> c_int {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        ensure!(!out.is_null() && len == h.out.len(), "the result has {} values, asked for {len}", h.out.len());
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&std::mem::take(&mut h.out));
        Ok(0)
    })
}

/// The shape `[frames, height, width]` of the last result of the upscaler or of an autoencoder (three values written to
/// `out`; the channels are 128 for a latent and 3 for pixels): zeros for the stages that have none.
///
/// # Safety
/// `p` is an open handle and `out` holds 3 values.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_stage_shape(p: *mut OjasLtxStage, out: *mut usize) -> c_int {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        ensure!(!out.is_null(), "no place for the shape");
        std::slice::from_raw_parts_mut(out, 3).copy_from_slice(&h.shape);
        Ok(0)
    })
}
