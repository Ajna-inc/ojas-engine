//! Ojas as a shared library: a C interface for programs that run the rest of a pipeline
//! themselves. `include/ojas.h` is the contract.
//!
//! All of a model's device state lives on one thread the library owns, so the caller may use
//! any of its own threads. Arrays are copied across the boundary.

mod dit;
mod sd;
mod vae;
mod zimage;
mod ltxstage;
mod probe;

use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, ensure, Result};
use ojas_cuda::ltx::{LtxGpu, Transformer};
use ojas_cuda::CudaGpu;
use ojas_diffusion::ltx::model::{Layout, StepIn};

mod textenc;
pub use probe::*;
pub use textenc::*;

type Job = Box<dyn FnOnce(&LtxGpu, &mut Transformer) + Send>;

pub struct OjasLtx {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    /// the last context, until the caller takes it
    context: Vec<f32>,
}

#[repr(C)]
pub struct OjasStep {
    pub video: *const f32,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub audio: *const f32,
    pub audio_channels: usize,
    pub audio_tokens: usize,
    pub audio_bins: usize,
    pub context: *const f32,
    pub context_len: usize,
    pub sigma: f32,
    pub fps: f32,
    pub first_frame: f32,
}

/// Masks and keyframes of a step: see [`Layout`].
#[repr(C)]
pub struct OjasStepLayout {
    pub shares: *const f32,
    pub shares_len: usize,
    pub guides: *const f32,
    pub guide_tokens: usize,
    pub stills_first: usize,
    pub stills_count: usize,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// Run `f`, turning its error or panic into `failed` and the thread's last error.
fn guard<T>(failed: T, f: impl FnOnce() -> Result<T>) -> T {
    let out = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
    out.unwrap_or_else(|e| {
        let text = format!("{e:#}").replace('\0', " ");
        LAST_ERROR.with(|last| *last.borrow_mut() = CString::new(text).unwrap_or_default());
        failed
    })
}

impl OjasLtx {
    fn open(path: String, device: usize) -> Result<OjasLtx> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            let opened = LtxGpu::new(&mut gpu).and_then(|ltx| ltx.open_transformer(&path).map(|t| (ltx, t)));
            match opened {
                Ok((ltx, mut transformer)) => {
                    let _ = ready.send(Ok(()));
                    for job in inbox {
                        job(&ltx, &mut transformer);
                    }
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasLtx { jobs: Some(jobs), worker: Some(worker), context: Vec::new() })
    }

    /// `f` on the library's thread.
    fn call<R: Send + 'static>(&self, f: impl FnOnce(&LtxGpu, &mut Transformer) -> Result<R> + Send + 'static) -> Result<R> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |ltx, t| {
            let out = catch_unwind(AssertUnwindSafe(|| f(ltx, t))).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
            let _ = answer.send(out);
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
    }
}

impl Drop for OjasLtx {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The handle behind `p`.
///
/// # Safety
/// `p` is null or came from [`ojas_ltx_open`] and was not closed.
unsafe fn handle<'a>(p: *mut OjasLtx) -> Result<&'a mut OjasLtx> {
    p.as_mut().ok_or_else(|| anyhow!("no model"))
}

/// # Safety
/// `data` points to `len` values.
unsafe fn copy(data: *const f32, len: usize) -> Result<Vec<f32>> {
    ensure!(!data.is_null(), "a null array");
    Ok(std::slice::from_raw_parts(data, len).to_vec())
}

/// The last error on this thread; valid until the next failing call on it.
#[no_mangle]
pub extern "C" fn ojas_last_error() -> *const c_char {
    LAST_ERROR.with(|last| last.borrow().as_ptr())
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_open(path: *const c_char, device: c_int) -> *mut OjasLtx {
    guard(std::ptr::null_mut(), || {
        ensure!(!path.is_null() && device >= 0, "open needs a path and a device");
        let path = CStr::from_ptr(path).to_str()?.to_string();
        Ok(Box::into_raw(Box::new(OjasLtx::open(path, device as usize)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_close(p: *mut OjasLtx) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// # Safety
/// `p` is an open handle and the outputs are writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_info(p: *mut OjasLtx, video_width: *mut usize, audio_width: *mut usize, size: *mut u64, resident: *mut u64) -> c_int {
    guard(-1, || {
        let (v, a, all, on) = handle(p)?.call(|_, t| {
            let (v, a) = t.widths();
            Ok((v, a, t.size(), t.resident()))
        })?;
        ensure!(![video_width, audio_width].contains(&std::ptr::null_mut()) && !size.is_null() && !resident.is_null(), "a null output");
        (*video_width, *audio_width, *size, *resident) = (v, a, all, on);
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_load(p: *mut OjasLtx) -> c_int {
    guard(-1, || {
        handle(p)?.call(|ltx, t| ltx.transformer_load(t))?;
        Ok(0)
    })
}

/// Frees at least `bytes` if that much is loaded; returns what was freed, or -1.
///
/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_unload(p: *mut OjasLtx, bytes: u64) -> i64 {
    guard(-1, || Ok(handle(p)?.call(move |ltx, t| ltx.transformer_unload(t, bytes))? as i64))
}

/// Connects the text features; returns the context's length in values, or -1. Read it with
/// [`ojas_ltx_take_context`].
///
/// # Safety
/// `p` is an open handle and `features` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_context(p: *mut OjasLtx, features: *const f32, len: usize) -> i64 {
    guard(-1, || {
        let features = copy(features, len)?;
        let h = handle(p)?;
        h.context = h.call(move |ltx, t| ltx.transformer_context(t, &features))?;
        Ok(h.context.len() as i64)
    })
}

/// # Safety
/// `p` is an open handle and `out` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_take_context(p: *mut OjasLtx, out: *mut f32, len: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        if out.is_null() || len != h.context.len() {
            bail!("the context has {} values, asked for {len}", h.context.len());
        }
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&std::mem::take(&mut h.context));
        Ok(0)
    })
}

/// One denoising step: writes the velocity of both latents, each shaped as its input.
///
/// # Safety
/// `p` is an open handle, `step`'s arrays hold what its shape says, and the outputs hold as
/// much as the latents.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_step(p: *mut OjasLtx, step: *const OjasStep, video_out: *mut f32, audio_out: *mut f32) -> c_int {
    ojas_ltx_step_with(p, step, std::ptr::null(), video_out, audio_out)
}

/// [`ojas_ltx_step`] with noise levels a frame or a token, and with latent frames that stand
/// elsewhere than after each other.
///
/// # Safety
/// As [`ojas_ltx_step`]; `layout` is null or its arrays hold `shares_len` values and
/// `guide_tokens` times six.
#[no_mangle]
pub unsafe extern "C" fn ojas_ltx_step_with(p: *mut OjasLtx, step: *const OjasStep, layout: *const OjasStepLayout, video_out: *mut f32, audio_out: *mut f32) -> c_int {
    guard(-1, || {
        let s = step.as_ref().ok_or_else(|| anyhow!("no step"))?;
        ensure!(!video_out.is_null() && !audio_out.is_null(), "a null output");
        let shape = [s.frames, s.height, s.width];
        let audio_shape = [s.audio_channels, s.audio_tokens, s.audio_bins];
        let (sigma, fps, first_frame) = (s.sigma, s.fps, s.first_frame);
        // the model's latents have 128 channels; `denoise` checks the lengths against it
        let video = copy(s.video, 128 * shape.iter().product::<usize>())?;
        let audio = copy(s.audio, audio_shape.iter().product())?;
        let context = copy(s.context, s.context_len)?;
        let (mut shares, mut guides, mut stills) = (vec![], vec![], (0, 0));
        if let Some(l) = layout.as_ref() {
            if l.shares_len > 0 {
                shares = copy(l.shares, l.shares_len)?;
            }
            if l.guide_tokens > 0 {
                let len = l.guide_tokens.checked_mul(6).ok_or_else(|| anyhow!("{} guide tokens", l.guide_tokens))?;
                guides = copy(l.guides, len)?.chunks_exact(6).map(|g| [g[0], g[1], g[2], g[3], g[4], g[5]]).collect();
            }
            stills = (l.stills_first, l.stills_count);
        }
        let lens = (video.len(), audio.len());
        let (v, a) = handle(p)?.call(move |ltx, t| {
            let x = StepIn { video: &video, video_shape: shape, audio: &audio, audio_shape, sigma, context: &context, fps, first_frame, layout: Layout { shares: &shares, guides: &guides, stills } };
            ltx.transformer_step(t, &x)
        })?;
        ensure!((v.len(), a.len()) == lens, "the step returned other shapes");
        std::slice::from_raw_parts_mut(video_out, v.len()).copy_from_slice(&v);
        std::slice::from_raw_parts_mut(audio_out, a.len()).copy_from_slice(&a);
        Ok(0)
    })
}
