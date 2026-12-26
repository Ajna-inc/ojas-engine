//! The pieces of MiniMax-H3 around its transformer through the C interface: the text encoder (with
//! the vision tower and the prompt cache), the video encoder and decoder (the causal one and the
//! non-causal "Sol" one) and the audio encoder and decoder. One thread per handle owns the stage's
//! device state until the handle is closed. `include/ojas.h` is the contract.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_cuda::ltx::{LtxGpu, MinimaxAudioDecoder, MinimaxAudioEncoder};
use ojas_cuda::minimax::MiniMax;
use ojas_cuda::minimax_video::MinimaxVideoDecoder;
use ojas_cuda::minimax_video_enc::MinimaxVideoEncoder;
use ojas_cuda::minimax_video_sol::MinimaxSolDecoder;
use ojas_cuda::textenc::TextEncoder;
use ojas_cuda::CudaGpu;
use ojas_diffusion::minimax::Step;
use ojas_diffusion::minimax_audio::AudioVae;
use ojas_diffusion::minimax_video::{Config, Video, VideoDecoder};
use ojas_diffusion::minimax_video_enc::VideoEncoder;
use ojas_diffusion::minimax_video_sol::{SolConfig, SolDecoder};
use ojas_diffusion::textenc::cache::PromptCache;
use ojas_diffusion::textenc::vision::Vision;
use ojas_diffusion::textenc::Picture;

use super::{copy, guard};

enum Stage {
    VideoDecoder(VideoDecoder, MinimaxVideoDecoder),
    SolDecoder(SolDecoder, MinimaxSolDecoder),
    VideoEncoder(VideoEncoder, MinimaxVideoEncoder),
    AudioDecoder(MinimaxAudioDecoder),
    AudioEncoder(AudioVae, MinimaxAudioEncoder),
    /// The transformer: its blocks stay on the card or wait in pinned memory between steps.
    Dit(RefCell<MiniMax>),
    Text { encoder: TextEncoder, vision: Option<Vision>, cache: Option<PromptCache>, file: String },
}

struct PictureIn {
    index: usize,
    grid: [usize; 3],
    patches: Vec<f32>,
}

/// One denoising step of the transformer without conditioning pictures or sounds.
struct DitStep {
    video: Vec<f32>,
    shape: [usize; 3],
    audio: Vec<f32>,
    audio_tokens: usize,
    sigma: f32,
    shift_video: f32,
    shift_audio: f32,
    text: Vec<f32>,
    tags: Option<Vec<u8>>,
    /// the sampler's sigmas, for a model with stacked output heads
    schedule: Vec<f32>,
}

enum Input {
    /// the transformer's width (the refined text's)
    DitWidth,
    DitText(Vec<f32>),
    DitStep(DitStep),
    Tensor { values: Vec<f32>, dims: [usize; 3] },
    Text { ids: Vec<u32>, pictures: Vec<PictureIn> },
}

#[derive(Default)]
struct Output {
    values: Vec<f32>,
    shape: [usize; 4],
    tags: Vec<u8>,
    /// the text answer came from the cache
    cached: bool,
}

/// `key=value,key=value` options.
struct Options(Vec<(String, String)>);

impl Options {
    fn new(text: Option<String>) -> Options {
        Options(text.unwrap_or_default().split(',').filter_map(|p| p.split_once('=')).map(|(k, v)| (k.trim().to_string(), v.trim().to_string())).collect())
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    fn number(&self, key: &str, default: usize) -> Result<usize> {
        self.get(key).map_or(Ok(default), |v| v.parse().with_context(|| format!("option {key}={v}")))
    }
}

fn open_stage(g: &LtxGpu, kind: &str, path: &str, o: &Options) -> Result<Stage> {
    Ok(match kind {
        "video_decoder" => {
            let c = Config { heads: o.number("heads", Config::RELEASED.heads)?, dim_head: o.number("dim_head", Config::RELEASED.dim_head)?, tile: o.number("tile", Config::RELEASED.tile)?, tile_overlap: o.number("overlap", Config::RELEASED.tile_overlap)? };
            Stage::VideoDecoder(VideoDecoder::tiling(path, c)?, g.load_minimax_video_decoder(path, c)?)
        }
        "sol_decoder" => {
            let r = SolConfig::RELEASED;
            let c = SolConfig { heads: o.number("heads", r.heads)?, dim_head: o.number("dim_head", r.dim_head)?, window: o.number("window", r.window)?, block: o.number("block", r.block)?, time_shift: o.number("time_shift", r.time_shift)?, frames_to_trim: o.number("trim", r.frames_to_trim)? };
            Stage::SolDecoder(SolDecoder::tiling(path, c)?, g.load_minimax_sol_decoder(path, c)?)
        }
        "video_encoder" => Stage::VideoEncoder(VideoEncoder::tiling(path, o.number("tile", 256)?, o.number("overlap", 64)?)?, g.load_minimax_video_encoder(path)?),
        "audio_decoder" => Stage::AudioDecoder(g.load_minimax_audio_decoder(path)?),
        "audio_encoder" => Stage::AudioEncoder(AudioVae::open(path)?, g.load_minimax_audio_encoder(path)?),
        "dit" => {
            let mut m = g.open_minimax(path)?;
            if let Some(bytes) = o.get("budget_bytes") {
                m.set_budget(Some(bytes.parse().context("budget_bytes")?));
            }
            Stage::Dit(RefCell::new(m))
        }
        "text" => {
            let mut encoder = TextEncoder::open(path)?;
            ensure!(!encoder.is_umt5(), "{path} is not a Qwen encoder");
            if let Some(bytes) = o.get("hold_bytes") {
                g.hold_text_layers(&mut encoder, bytes.parse().context("hold_bytes")?)?;
            }
            // the tower is in the same file, unless the options say there is none
            let vision = if o.get("vision") == Some("none") {
                None
            } else {
                let taps: Vec<usize> = match o.get("taps") {
                    Some(t) => t.split(':').map(|v| v.parse()).collect::<std::result::Result<_, _>>().context("taps")?,
                    None => vec![8, 16, 24],
                };
                let prefix = o.get("vision_prefix").unwrap_or("visual.");
                Some(Vision::open(path, prefix, o.number("vision_heads", 16)?, &taps)?)
            };
            let cache = o.get("cache").map(PromptCache::new);
            Stage::Text { encoder, vision, cache, file: path.to_string() }
        }
        _ => bail!("no MiniMax-H3 stage called {kind}"),
    })
}

fn run_stage(g: &LtxGpu, stage: &Stage, input: Input) -> Result<Output> {
    Ok(match (stage, input) {
        (Stage::Dit(m), Input::DitWidth) => Output { shape: [m.borrow().config().dim, 1, 1, 1], ..Default::default() },
        (Stage::Dit(m), Input::DitText(states)) => {
            let out = g.minimax_text(&mut m.borrow_mut(), &states)?;
            let d = m.borrow().config().dim;
            Output { shape: [out.len() / d, d, 1, 1], values: out, ..Default::default() }
        }
        (Stage::Dit(m), Input::DitStep(s)) => {
            let [t, h, w] = s.shape;
            let tags = s.tags.as_deref();
            ensure!(tags.map_or(true, |t| t.len() * m.borrow().config().dim == s.text.len()), "a tag for every text row");
            let step = Step {
                video: &s.video,
                shape: s.shape,
                audio: &s.audio,
                audio_tokens: s.audio_tokens,
                sigma: s.sigma,
                shift_video: s.shift_video,
                shift_audio: s.shift_audio,
                text: &s.text,
                text_tags: tags,
                keyframes: &[],
                references: &[],
                cond_video: &[],
                cond_audio: &[],
                visual_aug: ojas_diffusion::minimax::VISUAL_COND_TIMESTEP,
                audio_aug: ojas_diffusion::minimax::AUDIO_COND_TIMESTEP,
                schedule: &s.schedule,
            };
            let (mut v, a) = g.minimax_step(&mut m.borrow_mut(), &step)?;
            ensure!(v.len() == 24 * t * h * w, "a video velocity of {} values", v.len());
            let (nv, na) = (v.len(), a.len());
            v.extend(a);
            Output { shape: [nv, na, 1, 1], values: v, ..Default::default() }
        }
        (Stage::VideoDecoder(host, net), Input::Tensor { values, dims: [t, h, w] }) => {
            ensure!(values.len() == 24 * t * h * w && t > 0, "a latent of another size");
            let out = host.decode_with(&Video { shape: [24, t, h, w], data: values }, &mut |tile| g.minimax_video_tile(net, tile))?;
            Output { shape: out.shape, values: out.data, ..Default::default() }
        }
        (Stage::SolDecoder(host, net), Input::Tensor { values, dims: [t, h, w] }) => {
            ensure!(values.len() == 24 * t * h * w && t > 0, "a latent of another size");
            let out = host.decode_with(&Video { shape: [24, t, h, w], data: values }, &mut |z| g.minimax_sol_run(net, z))?;
            Output { shape: out.shape, values: out.data, ..Default::default() }
        }
        (Stage::VideoEncoder(host, net), Input::Tensor { values, dims: [f, h, w] }) => {
            ensure!(values.len() == 3 * f * h * w && f > 0, "pixels of another size");
            let out = host.encode_with(&Video { shape: [3, f, h, w], data: values }, &mut |tile| g.minimax_video_tile_moments(net, tile))?;
            Output { shape: out.shape, values: out.data, ..Default::default() }
        }
        (Stage::AudioDecoder(net), Input::Tensor { values, dims: [frames, ..] }) => {
            let out = g.decode_minimax_audio(net, &values, frames)?;
            Output { shape: [2, frames * 800, 1, 1], values: out, ..Default::default() }
        }
        (Stage::AudioEncoder(host, net), Input::Tensor { values, dims: [len, ..] }) => {
            ensure!(values.len() == 2 * len && len > 0, "audio of another size");
            let out = host.encode_with(&values, len, &mut |x| g.encode_minimax_audio_conv(net, &x.data))?;
            let frames = len.div_ceil(800);
            Output { shape: [out.len() / (2 * frames), 2, frames, 1], values: out, ..Default::default() }
        }
        (Stage::Text { encoder, vision, cache, file }, Input::Text { ids, pictures }) => {
            let d = encoder.width();
            let mut spliced = Vec::new();
            for p in pictures {
                let v = vision.as_ref().context("this file has no vision tower")?;
                let f = v.encode(&p.patches, p.grid)?;
                ensure!(f.width == d, "the tower makes rows of {} for a model of {d}", f.width);
                spliced.push(Picture { index: p.index, rows: f.merged, grid: p.grid, deepstack: f.deepstack });
            }
            let (entry, cached) = g.encode_minimax(encoder, &ids, &spliced, cache.as_ref().map(|c| (c, file.as_str())))?;
            Output { shape: [entry.rows, entry.width, 1, 1], values: entry.values, tags: entry.tags, cached }
        }
        _ => bail!("this stage does not take that input"),
    })
}

type Job = Box<dyn FnOnce(&LtxGpu, &Stage) + Send>;

pub struct OjasMmStage {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    out: Output,
    /// what `ojas_mm_dit_set_schedule` was given
    schedule: Vec<f32>,
    /// the transformer's width, once asked for
    width: usize,
}

impl OjasMmStage {
    fn open(kind: String, path: String, options: Option<String>, device: usize) -> Result<OjasMmStage> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas-mm-stage".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            {
                let o = Options::new(options);
                match LtxGpu::new(&mut gpu).and_then(|g| open_stage(&g, &kind, &path, &o).map(|s| (g, s))) {
                    Ok((g, stage)) => {
                        let _ = ready.send(Ok(()));
                        for job in inbox {
                            job(&g, &stage);
                        }
                    }
                    Err(e) => drop(ready.send(Err(e))),
                }
            }
            let _ = gpu.release_pool_memory();
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasMmStage { jobs: Some(jobs), worker: Some(worker), out: Output::default(), schedule: Vec::new(), width: 0 })
    }

    fn run(&mut self, input: Input) -> Result<i64> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |g, s| {
            let out = catch_unwind(AssertUnwindSafe(|| run_stage(g, s, input))).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
            let _ = answer.send(out);
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        self.out = answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))??;
        Ok(self.out.values.len() as i64)
    }
}

impl Drop for OjasMmStage {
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

/// Opens a stage: `kind` is "text", "video_decoder", "sol_decoder", "video_encoder", "audio_decoder" or
/// "audio_encoder". `options` is `key=value,...` (null for the released models' shapes): `heads`, `dim_head`,
/// `tile`, `overlap` for the video stages, `window`, `block`, `time_shift`, `trim` for the Sol decoder,
/// `cache` (a folder), `hold_bytes`, `taps` (`8:16:24`), `vision_heads`, `vision_prefix` and `vision=none` for the text.
///
/// # Safety
/// The strings are NUL-terminated or null.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_stage_open(kind: *const c_char, path: *const c_char, options: *const c_char, device: c_int) -> *mut OjasMmStage {
    guard(std::ptr::null_mut(), || {
        let (Some(kind), Some(path)) = (text(kind)?, text(path)?) else { bail!("open needs a kind and a path") };
        ensure!(device >= 0, "a negative device");
        Ok(Box::into_raw(Box::new(OjasMmStage::open(kind, path, text(options)?, device as usize)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_stage_close(p: *mut OjasMmStage) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// Runs a tensor through the stage and returns the result's length in values, or -1; the result's shape is
/// [`ojas_mm_stage_shape`], its values [`ojas_mm_stage_take`]. What `values` is, with `d0 d1 d2`:
/// the video decoders `[24][frames][h][w]` (normalised latents; d0 d1 d2 = frames h w), the video encoder
/// `[3][frames][h][w]` in -1..1 (the same), the audio decoder `[32][2][frames]` (d0 = frames), the audio
/// encoder `[2][samples]` at 32 kHz (d0 = samples).
///
/// # Safety
/// `p` is an open handle and `values` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_stage_run(p: *mut OjasMmStage, values: *const f32, len: usize, d0: usize, d1: usize, d2: usize) -> i64 {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        let values = copy(values, len)?;
        h.run(Input::Tensor { values, dims: [d0, d1, d2] })
    })
}

/// The text stage on token ids (the places of a picture's rows hold any id): `count` pictures, each with the
/// index of its first row, its patch grid (`grid[3 * i..]` = t h w) and its patches `[t h w][1536]` (the
/// preprocessing of the reference implementation). Returns `rows * width` values; the shape, values, adaLN tags and whether the
/// prompt cache answered are read with the other calls.
///
/// # Safety
/// `ids` holds `n` ids, `at` `count` indices, `grid` `3 * count` values and `patches` `count` arrays of `t h w * 1536` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_stage_text(p: *mut OjasMmStage, ids: *const u32, n: usize, count: usize, at: *const usize, grid: *const usize, patches: *const *const f32) -> i64 {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        ensure!(!ids.is_null() && n > 0, "no tokens");
        let ids = std::slice::from_raw_parts(ids, n).to_vec();
        let mut pictures = Vec::new();
        for i in 0..count {
            let g = std::slice::from_raw_parts(grid.add(3 * i), 3);
            let grid = [g[0], g[1], g[2]];
            let len = grid.iter().product::<usize>() * 1536;
            pictures.push(PictureIn { index: *at.add(i), grid, patches: copy(*patches.add(i), len)? });
        }
        h.run(Input::Text { ids, pictures })
    })
}

/// The shape of the last result: four sizes (unused ones are 1).
///
/// # Safety
/// `p` is an open handle and `out` holds four values.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_stage_shape(p: *mut OjasMmStage, out: *mut usize) -> c_int {
    guard(-1, || {
        let h = p.as_ref().ok_or_else(|| anyhow!("no stage"))?;
        ensure!(!out.is_null(), "a null array");
        std::slice::from_raw_parts_mut(out, 4).copy_from_slice(&h.out.shape);
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle and `out` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_stage_take(p: *mut OjasMmStage, out: *mut f32, len: usize) -> c_int {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        ensure!(!out.is_null() && len == h.out.values.len(), "the result has {} values, asked for {len}", h.out.values.len());
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&std::mem::take(&mut h.out.values));
        Ok(0)
    })
}

/// The text stage's adaLN tag of every row, one byte each (0 over a vision block). `cached` is set to 1
/// when the prompt cache answered.
///
/// # Safety
/// `p` is an open handle, `out` holds `len` bytes and `cached` is null or one int.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_stage_tags(p: *mut OjasMmStage, out: *mut u8, len: usize, cached: *mut c_int) -> c_int {
    guard(-1, || {
        let h = p.as_ref().ok_or_else(|| anyhow!("no stage"))?;
        ensure!(!out.is_null() && len == h.out.tags.len(), "{} tags, asked for {len}", h.out.tags.len());
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&h.out.tags);
        if !cached.is_null() {
            *cached = c_int::from(h.out.cached);
        }
        Ok(0)
    })
}

/// The transformer stage ("dit"; options `budget_bytes`): the token refiner on `rows` rows of the text encoder's
/// states (`rows * 5120` values); returns `rows * 5376` values.
///
/// # Safety
/// `states` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_dit_text(p: *mut OjasMmStage, states: *const f32, len: usize) -> i64 {
    guard(-1, || {
        let h = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        h.run(Input::DitText(copy(states, len)?))
    })
}

/// One step of the transformer stage: the video latent `[24][t][h][w]` and the audio latent `[32][2][audio_tokens]`
/// at noise level `sigma` (the video's; the audio's follows from the two shifts), the refined text
/// `[text_rows][width]` (5376 for the released model) with one adaLN tag a row (`tags` null: all text). The result holds the video velocity,
/// then the audio velocity; `ojas_mm_stage_shape` gives their lengths in `out[0]` and `out[1]`.
///
/// # Safety
/// All arrays hold what the sizes say.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_dit_step(
    p: *mut OjasMmStage, video: *const f32, t: usize, h: usize, w: usize, audio: *const f32, audio_tokens: usize, sigma: f32, shift_video: f32, shift_audio: f32,
    text: *const f32, text_rows: usize, tags: *const u8,
) -> i64 {
    guard(-1, || {
        let s = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        ensure!(text_rows > 0 && t * h * w > 0, "an empty step");
        ensure!(audio_tokens == 0 || !audio.is_null(), "an audio latent that is null");
        let tags = if tags.is_null() { None } else { Some(std::slice::from_raw_parts(tags, text_rows).to_vec()) };
        if s.width == 0 {
            s.run(Input::DitWidth)?;
            s.width = s.out.shape[0];
        }
        let text = copy(text, text_rows * s.width)?;
        s.run(Input::DitStep(DitStep {
            video: copy(video, 24 * t * h * w)?,
            shape: [t, h, w],
            audio: if audio_tokens == 0 { Vec::new() } else { copy(audio, 64 * audio_tokens)? },
            audio_tokens,
            sigma,
            shift_video,
            shift_audio,
            text,
            tags,
            schedule: s.schedule.clone(),
        }))
    })
}

/// The sampler's whole noise schedule (`n` sigmas, decreasing, as the reference implementation's `sample_sigmas`), for the stage of a model whose
/// output heads are stacked (MiniMax-H3-Image): each step reads which of the heads' grid intervals it spans from it.
/// `n` 0 clears it. A stage of a single-head model ignores it.
///
/// # Safety
/// `sigmas` holds `n` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_mm_dit_set_schedule(p: *mut OjasMmStage, sigmas: *const f32, n: usize) -> c_int {
    guard(-1, || {
        let s = p.as_mut().ok_or_else(|| anyhow!("no stage"))?;
        s.schedule = if n == 0 { Vec::new() } else { copy(sigmas, n)? };
        Ok(0)
    })
}
