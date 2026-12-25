//! SD 1.5 and SDXL checkpoints through the C interface: the UNet's steps, the text encoders and
//! the autoencoder of one file behind one handle.
//!
//! A handle is made from the file's header alone. A part goes to the device when it is first
//! used and leaves it with `ojas_sd_unload`; the thread that owns the device state ends with the
//! last part.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_cuda::stable_diffusion::{check_lora, About, Kind, Latents, Part, StableDiffusion, Term, Text};
use ojas_cuda::CudaGpu;
use ojas_diffusion::lora::LoraFile;
use ojas_diffusion::unet::{Control, Input};
use ojas_diffusion::vae::{Planar, Shape};

use super::{copy, guard};

const PARTS: [Part; 3] = [Part::Text, Part::UNet, Part::Autoencoder];
/// Tokens of a text encoder's window.
const WINDOW: usize = 77;

type Job = Box<dyn FnOnce(&mut StableDiffusion) + Send>;
type Loaded = Arc<[AtomicBool; 3]>;

fn open_with<'a>(gpu: &'a mut CudaGpu, path: &str, loras: &[Lora]) -> Result<StableDiffusion<'a>> {
    let mut sd = StableDiffusion::open(gpu, path, None)?;
    set_loras(&mut sd, loras)?;
    Ok(sd)
}

/// The thread that owns the device state.
struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn start(path: String, device: usize, loaded: Loaded, loras: Vec<Lora>) -> Result<Worker> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let thread = std::thread::Builder::new().name("ojas-sd".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            // a panic while opening would otherwise reach the caller without its reason
            let gpu = &mut gpu;
            let open = move || {
                // moved, not borrowed again: the model keeps it
                let gpu = gpu;
                open_with(gpu, &path, &loras)
            };
            let mut sd = match catch_unwind(AssertUnwindSafe(open)).unwrap_or_else(|_| Err(anyhow!("ojas panicked while opening"))) {
                Ok(sd) => sd,
                Err(e) => return drop(ready.send(Err(e))),
            };
            let _ = ready.send(Ok(()));
            for job in inbox {
                job(&mut sd);
            }
            // the handle is closing or has no part left: there is nothing to report to
            for (part, flag) in PARTS.into_iter().zip(loaded.iter()) {
                let _ = sd.release(part);
                flag.store(false, Ordering::SeqCst);
            }
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(Worker { jobs: Some(jobs), thread: Some(thread) })
    }

    fn call<R: Send + 'static>(&self, loaded: &Loaded, f: impl FnOnce(&mut StableDiffusion) -> Result<R> + Send + 'static) -> Result<R> {
        let (answer, answered) = mpsc::channel();
        let loaded = loaded.clone();
        let job: Job = Box::new(move |sd| {
            let out = catch_unwind(AssertUnwindSafe(|| f(sd))).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
            PARTS.into_iter().zip(loaded.iter()).for_each(|(part, flag)| flag.store(sd.has(part), Ordering::SeqCst));
            let _ = answer.send(out);
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A LoRA's file and its strengths on the UNet and the text encoders. The size and time tell a
/// file written anew.
#[derive(Clone)]
struct Lora {
    path: String,
    stamp: (u64, Option<std::time::SystemTime>),
    file: Arc<LoraFile>,
    unet: f32,
    text: f32,
}

impl PartialEq for Lora {
    fn eq(&self, o: &Lora) -> bool {
        Arc::ptr_eq(&self.file, &o.file) && self.unet == o.unet && self.text == o.text
    }
}

fn set_loras(sd: &mut StableDiffusion, loras: &[Lora]) -> Result<()> {
    let loras: Vec<_> = loras.iter().map(|l| (l.file.clone(), l.unet, l.text)).collect();
    sd.set_loras(&loras).map(drop)
}

pub struct OjasSd {
    path: String,
    device: usize,
    about: About,
    loaded: Loaded,
    /// What the next call runs with; those of an open model are the same.
    loras: Mutex<Vec<Lora>>,
    worker: Mutex<Option<Worker>>,
    /// The last text, until the caller takes it.
    text: Mutex<Option<Text>>,
    /// How many ControlNets are open: the device state stays for them.
    controls: std::sync::atomic::AtomicUsize,
    /// The last ControlNet's residuals, until the caller takes them.
    residuals: Mutex<Option<Vec<(Vec<f32>, [usize; 3])>>>,
}

/// The contract lets any thread call with the same handle.
const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<OjasSd>()
};

/// The value, also after a panic while it was held: every change to these is made whole.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl OjasSd {
    fn open(path: String, device: usize) -> Result<OjasSd> {
        let about = About::read(&path)?;
        Ok(OjasSd { path, device, about, loaded: Arc::default(), loras: Mutex::default(), worker: Mutex::default(), text: Mutex::default(), controls: Default::default(), residuals: Mutex::default() })
    }

    fn call<R: Send + 'static>(&self, f: impl FnOnce(&mut StableDiffusion) -> Result<R> + Send + 'static) -> Result<R> {
        let mut worker = lock(&self.worker);
        if worker.is_none() {
            let loras = lock(&self.loras).clone();
            *worker = Some(Worker::start(self.path.clone(), self.device, self.loaded.clone(), loras)?);
        }
        worker.as_ref().context("just opened")?.call(&self.loaded, f)
    }

    fn holds(&self, part: usize) -> bool {
        self.loaded[part].load(Ordering::SeqCst)
    }

    fn unload(&self, part: usize) -> Result<u64> {
        let mut worker = lock(&self.worker);
        let Some(w) = worker.as_ref() else { return Ok(0) };
        let was = self.holds(part);
        w.call(&self.loaded, move |sd| sd.release(PARTS[part]))?;
        if (0..PARTS.len()).all(|p| !self.holds(p)) && self.controls.load(Ordering::SeqCst) == 0 {
            *worker = None;
        }
        Ok(if was { self.about.bytes[part] } else { 0 })
    }

    /// Exactly these from the next call on; on an error those before stay.
    fn set_loras(&self, wanted: &[(String, f32, f32)]) -> Result<()> {
        let worker = lock(&self.worker);
        let mut held = lock(&self.loras);
        let mut next: Vec<Lora> = Vec::with_capacity(wanted.len());
        for (path, unet, text) in wanted {
            ensure!(unet.is_finite() && text.is_finite(), "{path}: strengths of {unet} and {text}");
            let meta = std::fs::metadata(path).with_context(|| path.clone())?;
            let stamp = (meta.len(), meta.modified().ok());
            let known = next.iter().chain(held.iter()).find(|l| l.path == *path && l.stamp == stamp).map(|l| l.file.clone());
            let file = match known {
                Some(f) => f,
                None => {
                    let f = Arc::new(LoraFile::open(path)?);
                    // here, so that a file that does not fit is found now and not in a step
                    check_lora(&self.path, &f).with_context(|| format!("the adapter {path} cannot be used with this model"))?;
                    f
                }
            };
            next.push(Lora { path: path.clone(), stamp, file, unet: *unet, text: *text });
        }
        if *held == next {
            return Ok(());
        }
        if let Some(w) = worker.as_ref() {
            let loras = next.clone();
            w.call(&self.loaded, move |sd| set_loras(sd, &loras))?;
        }
        *held = next;
        Ok(())
    }
}

/// What a checkpoint is; see `ojas.h`.
#[repr(C)]
pub struct OjasSdInfo {
    pub architecture: [c_char; 32],
    pub context_width: usize,
    pub vector_width: usize,
    pub loaded: [c_int; 3],
    pub weight_bytes: [u64; 3],
    /// channels of the latent the UNet takes (4; inpainting 9, editing 8)
    pub channels_in: usize,
    /// bit 0: the noise estimate is a velocity (`v_pred`); bit 1: zero terminal SNR (`ztsnr`)
    pub flags: usize,
}

#[repr(C)]
pub struct OjasSdStep {
    pub latent: *const f32,
    pub latent_len: usize,
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    pub timesteps: *const f32,
    pub context: *const f32,
    pub context_len: usize,
    pub vector: *const f32,
    pub vector_len: usize,
    pub noise: *mut f32,
    pub noise_len: usize,
}

/// # Safety
/// `p` is null or came from [`ojas_sd_open`] and was not closed.
unsafe fn handle<'a>(p: *const OjasSd) -> Result<&'a OjasSd> {
    p.as_ref().ok_or_else(|| anyhow!("no model"))
}

/// # Safety
/// `p` is null or a NUL-terminated string.
unsafe fn string(p: *const c_char) -> Result<String> {
    ensure!(!p.is_null(), "a null string");
    Ok(CStr::from_ptr(p).to_str()?.to_string())
}

fn part(part: c_int) -> Result<usize> {
    usize::try_from(part).ok().filter(|p| *p < PARTS.len()).with_context(|| format!("no part {part}"))
}

/// The values of a shape, or an error if they pass a `usize`.
fn product(sides: &[usize]) -> Result<usize> {
    sides.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).ok_or_else(|| anyhow!("a shape of {sides:?}"))
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_open(path: *const c_char, device: c_int) -> *mut OjasSd {
    guard(std::ptr::null_mut(), || {
        ensure!(device >= 0, "open needs a device");
        Ok(Box::into_raw(Box::new(OjasSd::open(string(path)?, device as usize)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed, and no other call on it is running.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_close(p: *mut OjasSd) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// # Safety
/// `p` is an open handle and `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_info(p: *const OjasSd, out: *mut OjasSdInfo) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(!out.is_null(), "a null output");
        let mut architecture = [0 as c_char; 32];
        let name = match h.about.kind {
            Kind::Sd15 => "sd15",
            Kind::Sd2 => "sd2",
            Kind::Sdxl => "sdxl",
            Kind::Refiner => "sdxl_refiner",
        };
        for (to, from) in architecture.iter_mut().zip(name.bytes()) {
            *to = from as c_char;
        }
        let loaded = std::array::from_fn(|i| c_int::from(h.holds(i)));
        out.write(OjasSdInfo { architecture, context_width: h.about.context, vector_width: h.about.vector, loaded, weight_bytes: h.about.bytes, channels_in: h.about.channels, flags: usize::from(h.about.v_pred) | usize::from(h.about.zsnr) << 1 });
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_load(p: *const OjasSd, which: c_int) -> c_int {
    guard(-1, || {
        let which = PARTS[part(which)?];
        handle(p)?.call(move |sd| sd.load(which)).map(|()| 0)
    })
}

/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_unload(p: *const OjasSd, which: c_int) -> i64 {
    guard(-1, || Ok(handle(p)?.unload(part(which)?)? as i64))
}

/// # Safety
/// `p` is an open handle and `step`'s arrays hold as much as it says, `timesteps` one a batch
/// entry.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_step(p: *const OjasSd, step: *const OjasSdStep) -> c_int {
    guard(-1, || run_step(handle(p)?, step.as_ref().ok_or_else(|| anyhow!("no step"))?, None))
}

/// [`ojas_sd_step`] with what a ControlNet or an adapter adds: `count` residuals, the first
/// `inputs` after the input blocks, then one after the middle block, then one for each output
/// block, each `[batch][channels][height][width]` of the feature it joins. A length of 0 (the
/// pointer may then be null) leaves a place without one.
///
/// # Safety
/// As [`ojas_sd_step`]; `residuals` and `lens` hold `count` entries.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_step_control(p: *const OjasSd, step: *const OjasSdStep, residuals: *const *const f32, lens: *const usize, count: usize, inputs: usize) -> c_int {
    guard(-1, || {
        ensure!(count > inputs && !lens.is_null() && !residuals.is_null(), "control for {count} places with {inputs} before the middle one");
        let mut all = Vec::with_capacity(count);
        for i in 0..count {
            let len = *lens.add(i);
            all.push(if len == 0 { Vec::new() } else { copy(*residuals.add(i), len)? });
        }
        run_step(handle(p)?, step.as_ref().ok_or_else(|| anyhow!("no step"))?, Some((all, inputs)))
    })
}

fn run_step(h: &OjasSd, s: &OjasSdStep, control: Option<(Vec<Vec<f32>>, usize)>) -> Result<c_int> {
    let (batch, height, width) = (s.batch, s.height, s.width);
    let want = product(&[batch, 4, height, width])?;
    let given = product(&[batch, h.about.channels, height, width])?;
    ensure!(want > 0 && s.latent_len == given && s.noise_len == want, "{batch} latents of {}x{height}x{width} are {given} values, not {}; the output holds {} of {want}", h.about.channels, s.latent_len, s.noise_len);
    ensure!(!s.noise.is_null(), "a null output");
    let row = product(&[batch, h.about.context])?;
    ensure!(s.context_len > 0 && s.context_len % row == 0, "a text of {} values for {batch} latents, {} to a row", s.context_len, h.about.context);
    let vector = product(&[batch, h.about.vector])?;
    ensure!(s.vector_len == vector, "a vector of {} values, the model takes {vector}", s.vector_len);
    let (latent, steps, context) = (unsafe { copy(s.latent, given)? }, unsafe { copy(s.timesteps, batch)? }, unsafe { copy(s.context, s.context_len)? });
    ensure!(steps.iter().all(|t| (0.0..=999.0).contains(t)), "timesteps of {steps:?}, not 0 to 999");
    let vector = if vector > 0 { Some(unsafe { copy(s.vector, vector)? }) } else { None };
    let noise = h.call(move |sd| {
        let input = Input { latent: &latent, batch, height, width, steps: &steps, context: &context, vector: vector.as_deref() };
        match &control {
            None => sd.predict(&input),
            Some((all, inputs)) => {
                fn some(v: &Vec<f32>) -> Option<&[f32]> {
                    (!v.is_empty()).then_some(&v[..])
                }
                let control = Control { input: all[..*inputs].iter().map(|v| some(v)).collect(), middle: some(&all[*inputs]), output: all[inputs + 1..].iter().map(|v| some(v)).collect() };
                sd.predict_with(&input, Some(&control))
            }
        }
    })?;
    ensure!(noise.len() == want, "the step returned {} values", noise.len());
    unsafe { std::slice::from_raw_parts_mut(s.noise, want) }.copy_from_slice(&noise);
    Ok(0)
}

/// One residual a step adds on the device: entry `index` of set `set` (what `ojas_sd_control_run_device` gave), times
/// `scale`, at place `place` (the input blocks' from 0, then the middle block's, then the output blocks').
#[repr(C)]
pub struct OjasSdTerm {
    pub place: usize,
    pub set: i64,
    pub index: usize,
    pub scale: f32,
}

/// [`ojas_sd_step`] with residuals that stay on the card: `places` places (`inputs` before the middle block's, as for
/// `ojas_sd_step_control`), each the sum of its terms; a place without a term is left alone.
///
/// # Safety
/// As [`ojas_sd_step`]; `terms` holds `count` entries.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_step_control_device(p: *const OjasSd, step: *const OjasSdStep, places: usize, inputs: usize, terms: *const OjasSdTerm, count: usize) -> c_int {
    guard(-1, || {
        ensure!(places > inputs && (count == 0 || !terms.is_null()), "control for {places} places with {inputs} before the middle one");
        let terms = (0..count)
            .map(|i| {
                let t = &*terms.add(i);
                Ok(Term { place: t.place, set: u64::try_from(t.set).context("no such set of residuals")?, index: t.index, scale: t.scale })
            })
            .collect::<Result<Vec<_>>>()?;
        let (h, s) = (handle(p)?, step.as_ref().ok_or_else(|| anyhow!("no step"))?);
        let (batch, height, width) = (s.batch, s.height, s.width);
        let want = product(&[batch, 4, height, width])?;
        let given = product(&[batch, h.about.channels, height, width])?;
        ensure!(want > 0 && s.latent_len == given && s.noise_len == want, "{batch} latents of {}x{height}x{width} are {given} values, not {}; the output holds {} of {want}", h.about.channels, s.latent_len, s.noise_len);
        ensure!(!s.noise.is_null(), "a null output");
        let row = product(&[batch, h.about.context])?;
        ensure!(s.context_len > 0 && s.context_len % row == 0, "a text of {} values for {batch} latents, {} to a row", s.context_len, h.about.context);
        let vector = product(&[batch, h.about.vector])?;
        ensure!(s.vector_len == vector, "a vector of {} values, the model takes {vector}", s.vector_len);
        let (latent, steps, context) = (copy(s.latent, given)?, copy(s.timesteps, batch)?, copy(s.context, s.context_len)?);
        ensure!(steps.iter().all(|t| (0.0..=999.0).contains(t)), "timesteps of {steps:?}, not 0 to 999");
        let vector = if vector > 0 { Some(copy(s.vector, vector)?) } else { None };
        let noise = h.call(move |sd| {
            let input = Input { latent: &latent, batch, height, width, steps: &steps, context: &context, vector: vector.as_deref() };
            sd.predict_device(&input, places, inputs, &terms)
        })?;
        ensure!(noise.len() == want, "the step returned {} values", noise.len());
        std::slice::from_raw_parts_mut(s.noise, want).copy_from_slice(&noise);
        Ok(0)
    })
}

/// As [`ojas_sd_control_run`], but the residuals stay on the card: returns the number of their set (or -1), which
/// `ojas_sd_step_control_device` reads and `ojas_sd_control_release` lets go of; `shapes` receives each residual's
/// channels, height and width (3 values each, `count` of them: what the ControlNet's open gave).
/// The hint is kept as what the ControlNet makes of it under `hint_key`: a call with the same key and sides may give a
/// null `hint` (and `hint_len` 0) to use it again.
///
/// # Safety
/// As [`ojas_sd_control_run`]; `shapes` holds `3 count` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_control_run_device(p: *const OjasSd, id: i64, step: *const OjasSdStep, hint: *const f32, hint_len: usize, hint_key: u64, shapes: *mut usize, count: usize) -> i64 {
    guard(-1, || {
        let (h, s) = (handle(p)?, step.as_ref().ok_or_else(|| anyhow!("no step"))?);
        let id = usize::try_from(id).context("no such ControlNet")?;
        ensure!(!shapes.is_null(), "a null output");
        let (batch, height, width) = (s.batch, s.height, s.width);
        let want = product(&[batch, 4, height, width])?;
        ensure!(want > 0 && s.latent_len == want, "{batch} latents of 4x{height}x{width} are {want} values, not {}", s.latent_len);
        let hint = if hint.is_null() || hint_len == 0 {
            None
        } else {
            ensure!(hint_len == product(&[batch, 3, 8 * height, 8 * width])?, "a hint of {hint_len} values, not {batch} pictures of 3x{}x{}", 8 * height, 8 * width);
            Some(copy(hint, hint_len)?)
        };
        let row = product(&[batch, h.about.context])?;
        ensure!(s.context_len > 0 && s.context_len % row == 0, "a text of {} values for {batch} latents, {} to a row", s.context_len, h.about.context);
        let vector = product(&[batch, h.about.vector])?;
        ensure!(s.vector_len == vector, "a vector of {} values, the model takes {vector}", s.vector_len);
        let (latent, steps, context) = (copy(s.latent, want)?, copy(s.timesteps, batch)?, copy(s.context, s.context_len)?);
        ensure!(steps.iter().all(|t| (0.0..=999.0).contains(t)), "timesteps of {steps:?}, not 0 to 999");
        let vector = if vector > 0 { Some(copy(s.vector, vector)?) } else { None };
        let (set, found) = h.call(move |sd| {
            let input = Input { latent: &latent, batch, height, width, steps: &steps, context: &context, vector: vector.as_deref() };
            sd.control_run_device(id, &input, hint.as_deref(), hint_key)
        })?;
        ensure!(found.len() == count, "the ControlNet gives {} residuals, not {count}", found.len());
        let shapes = std::slice::from_raw_parts_mut(shapes, 3 * count);
        for (i, f) in found.iter().enumerate() {
            shapes[3 * i..3 * i + 3].copy_from_slice(f);
        }
        Ok(set as i64)
    })
}

/// Copies residual `index` of a set to the host, `[batch][channels][height][width]`; `shape` receives its channels, height
/// and width. `len` is its number of values.
///
/// # Safety
/// `p` is an open handle; `out` holds `len` values and `shape` 3.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_control_fetch(p: *const OjasSd, set: i64, index: usize, out: *mut f32, len: usize, shape: *mut usize) -> c_int {
    guard(-1, || {
        let set = u64::try_from(set).context("no such set of residuals")?;
        ensure!(!out.is_null() && !shape.is_null(), "a null output");
        let (values, s) = handle(p)?.call(move |sd| sd.fetch_residual(set, index))?;
        ensure!(values.len() == len, "the residual is {} values, the output {len}", values.len());
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&values);
        std::slice::from_raw_parts_mut(shape, 3).copy_from_slice(&s);
        Ok(0)
    })
}

/// Lets go of a set of residuals `ojas_sd_control_run_device` made.
///
/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_control_release(p: *const OjasSd, set: i64) -> c_int {
    guard(-1, || {
        let set = u64::try_from(set).context("no such set of residuals")?;
        handle(p)?.call(move |sd| sd.free_set(set))?;
        Ok(0)
    })
}

/// Puts the ControlNet of the file at `path` on the device. Returns its number (or -1) and, in `count`, how many
/// residuals it gives; `bytes` receives what its weights take there. It stays until `ojas_sd_control_close`, or
/// until every part of the model has been unloaded.
///
/// # Safety
/// `p` is an open handle, `path` a NUL-terminated string, `count` and `bytes` writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_control_open(p: *const OjasSd, path: *const c_char, count: *mut usize, bytes: *mut u64) -> i64 {
    guard(-1, || {
        let (h, path) = (handle(p)?, string(path)?);
        ensure!(!count.is_null() && !bytes.is_null(), "a null output");
        let (id, n, size) = h.call(move |sd| sd.open_control(&path))?;
        h.controls.fetch_add(1, Ordering::SeqCst);
        *count = n;
        *bytes = size;
        Ok(id as i64)
    })
}

/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_control_close(p: *const OjasSd, id: i64) -> c_int {
    guard(-1, || {
        let id = usize::try_from(id).context("no such ControlNet")?;
        let h = handle(p)?;
        h.call(move |sd| sd.close_control(id))?;
        h.controls.fetch_sub(1, Ordering::SeqCst);
        // with nothing else on the device the thread can end
        if (0..PARTS.len()).all(|part| !h.holds(part)) && h.controls.load(Ordering::SeqCst) == 0 {
            *lock(&h.worker) = None;
        }
        Ok(0)
    })
}

/// Runs ControlNet `id` for the latents of `step` (4 channels, divided by sqrt(sigma^2 + 1) as for `ojas_sd_step`;
/// `noise` is not used) and a hint `[batch, 3, 8 height, 8 width]` in 0..1. Returns the values of all its residuals,
/// which `ojas_sd_control_take` gives.
///
/// # Safety
/// As [`ojas_sd_step`]; `hint` holds `hint_len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_control_run(p: *const OjasSd, id: i64, step: *const OjasSdStep, hint: *const f32, hint_len: usize) -> i64 {
    guard(-1, || {
        let (h, s) = (handle(p)?, step.as_ref().ok_or_else(|| anyhow!("no step"))?);
        let id = usize::try_from(id).context("no such ControlNet")?;
        let (batch, height, width) = (s.batch, s.height, s.width);
        let want = product(&[batch, 4, height, width])?;
        ensure!(want > 0 && s.latent_len == want, "{batch} latents of 4x{height}x{width} are {want} values, not {}", s.latent_len);
        ensure!(hint_len == product(&[batch, 3, 8 * height, 8 * width])?, "a hint of {hint_len} values, not {batch} pictures of 3x{}x{}", 8 * height, 8 * width);
        let row = product(&[batch, h.about.context])?;
        ensure!(s.context_len > 0 && s.context_len % row == 0, "a text of {} values for {batch} latents, {} to a row", s.context_len, h.about.context);
        let vector = product(&[batch, h.about.vector])?;
        ensure!(s.vector_len == vector, "a vector of {} values, the model takes {vector}", s.vector_len);
        let (latent, steps, context, hint) = (copy(s.latent, want)?, copy(s.timesteps, batch)?, copy(s.context, s.context_len)?, copy(hint, hint_len)?);
        ensure!(steps.iter().all(|t| (0.0..=999.0).contains(t)), "timesteps of {steps:?}, not 0 to 999");
        let vector = if vector > 0 { Some(copy(s.vector, vector)?) } else { None };
        let out = h.call(move |sd| {
            let input = Input { latent: &latent, batch, height, width, steps: &steps, context: &context, vector: vector.as_deref() };
            sd.control_residuals(id, &input, &hint)
        })?;
        let total = out.iter().map(|(v, _)| v.len()).sum::<usize>();
        *lock(&h.residuals) = Some(out);
        Ok(total as i64)
    })
}

/// Copies the residuals of the last `ojas_sd_control_run`, one after the other, and for each its channels, height and
/// width into `shapes` (3 values each, `count` of them).
///
/// # Safety
/// `p` is an open handle; `out` holds `len` values and `shapes` `3 count`.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_control_take(p: *const OjasSd, out: *mut f32, len: usize, shapes: *mut usize, count: usize) -> c_int {
    guard(-1, || {
        let mut held = lock(&handle(p)?.residuals);
        let all = held.as_ref().context("no residuals to take")?;
        let total = all.iter().map(|(v, _)| v.len()).sum::<usize>();
        ensure!(!out.is_null() && !shapes.is_null() && len == total && count == all.len(), "the residuals are {} values in {} pieces, the output {len} in {count}", total, all.len());
        let (out, shapes) = (std::slice::from_raw_parts_mut(out, len), std::slice::from_raw_parts_mut(shapes, 3 * count));
        let mut at = 0;
        for (i, (v, s)) in all.iter().enumerate() {
            out[at..at + v.len()].copy_from_slice(v);
            at += v.len();
            shapes[3 * i..3 * i + 3].copy_from_slice(s);
        }
        *held = None;
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle; `ids` and `weights` hold `len` values and `tokens` is writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_encode(p: *const OjasSd, ids: *const u32, weights: *const f32, len: usize, tokens: *mut usize) -> i64 {
    ojas_sd_encode_layer(p, ids, weights, len, -1, tokens)
}

/// [`ojas_sd_encode`] reading the text encoders' state `skip` layers short of their last (the
/// model's own if `skip` is negative): the reference implementation's `CLIP Set Last Layer` of -2 is 1 here.
///
/// # Safety
/// As [`ojas_sd_encode`].
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_encode_layer(p: *const OjasSd, ids: *const u32, weights: *const f32, len: usize, skip: i64, tokens: *mut usize) -> i64 {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(!ids.is_null() && !tokens.is_null(), "a null array");
        let towers = h.about.kind.tower_count();
        ensure!(len > 0 && len % (towers * WINDOW) == 0, "{len} tokens are not windows of {WINDOW} for {towers} text encoders");
        let (ids, weights) = (std::slice::from_raw_parts(ids, len), copy(weights, len)?);
        // 49407 is the end token, the last of the vocabulary
        ensure!(ids.iter().all(|i| *i <= 49407) && weights.iter().all(|w| w.is_finite()), "a token or a weight out of range");
        let skip = usize::try_from(skip).ok();
        let all: Vec<(u32, f32)> = ids.iter().copied().zip(weights).collect();
        let windows: Vec<Vec<_>> = all.chunks_exact(len / towers).map(|t| t.chunks_exact(WINDOW).map(<[_]>::to_vec).collect()).collect();
        let text = h.call(move |sd| sd.encode_windows_at(&windows, skip))?;
        *tokens = text.tokens;
        let size = text.rows.len() as i64;
        *lock(&h.text) = Some(text);
        Ok(size)
    })
}

/// # Safety
/// `p` is an open handle; `rows` holds `len` values and `pooled` `pooled_len`, or that is 0.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_take_text(p: *const OjasSd, rows: *mut f32, len: usize, pooled: *mut f32, pooled_len: usize) -> c_int {
    guard(-1, || {
        let mut held = lock(&handle(p)?.text);
        let text = held.as_ref().context("no text to take")?;
        let other = text.pooled.as_deref().unwrap_or_default();
        ensure!(!rows.is_null() && len == text.rows.len(), "the text is {} values, the output {len}", text.rows.len());
        ensure!(pooled_len == other.len() && (pooled_len == 0 || !pooled.is_null()), "the pooled text is {} values, the output {pooled_len}", other.len());
        std::slice::from_raw_parts_mut(rows, len).copy_from_slice(&text.rows);
        if pooled_len > 0 {
            std::slice::from_raw_parts_mut(pooled, pooled_len).copy_from_slice(other);
        }
        *held = None;
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle; `latent` holds `4 h w` values and `pixels` `len`.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_decode(p: *const OjasSd, latent: *const f32, h: usize, w: usize, pixels: *mut f32, len: usize) -> c_int {
    guard(-1, || {
        let want = product(&[3, 64, h, w])?;
        ensure!(want > 0 && len == want && !pixels.is_null(), "the picture is {want} values, the output {len}");
        let mut z = copy(latent, 4 * h * w)?;
        let picture = handle(p)?.call(move |sd| {
            let scale = sd.latent_scale();
            z.iter_mut().for_each(|v| *v *= scale);
            sd.decode(&Latents { data: z, n: 1, h, w })?.pop().context("no picture")
        })?;
        ensure!(picture.data.len() == want, "the decoder returned {} values", picture.data.len());
        std::slice::from_raw_parts_mut(pixels, want).copy_from_slice(&picture.data);
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle; `pixels` holds `3 height width` values and `latent` `len`.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_encode_picture(p: *const OjasSd, pixels: *const f32, height: usize, width: usize, latent: *mut f32, len: usize) -> c_int {
    guard(-1, || {
        ensure!(height > 0 && width > 0 && height % 8 == 0 && width % 8 == 0, "a picture of {height}x{width}: its sides are multiples of 8");
        let want = product(&[4, height / 8, width / 8])?;
        ensure!(len == want && !latent.is_null(), "the latent is {want} values, the output {len}");
        let x = copy(pixels, product(&[3, height, width])?)?;
        let z = handle(p)?.call(move |sd| {
            let mut z = sd.encode_image(&Planar::new(x, Shape::new(1, height, width, 3))?, None)?.data;
            let scale = sd.latent_scale();
            z.iter_mut().for_each(|v| *v /= scale);
            Ok(z)
        })?;
        ensure!(z.len() == want, "the encoder returned {} values", z.len());
        std::slice::from_raw_parts_mut(latent, want).copy_from_slice(&z);
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle and `path` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_check_lora(p: *const OjasSd, path: *const c_char) -> i64 {
    guard(-1, || {
        let path = string(path)?;
        let layers = check_lora(&handle(p)?.path, &LoraFile::open(&path)?).with_context(|| format!("the adapter {path} cannot be used with this model"))?;
        if layers == 0 {
            bail!("the adapter {path} changes nothing in this model");
        }
        Ok(layers as i64)
    })
}

/// # Safety
/// `p` is an open handle; the arrays hold `count` strings and values, or `count` is 0.
#[no_mangle]
pub unsafe extern "C" fn ojas_sd_set_loras(p: *const OjasSd, paths: *const *const c_char, unet: *const f32, text: *const f32, count: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(count == 0 || !paths.is_null() && !unet.is_null() && !text.is_null(), "a null array");
        let wanted = (0..count).map(|i| Ok((string(*paths.add(i))?, *unet.add(i), *text.add(i)))).collect::<Result<Vec<_>>>()?;
        h.set_loras(&wanted)?;
        Ok(0)
    })
}

#[cfg(test)]
mod tests;
