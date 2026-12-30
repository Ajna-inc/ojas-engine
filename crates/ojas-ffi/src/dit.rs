//! One C interface for the picture and video transformers; `include/ojas.h` is the contract.
//!
//! A handle is made from the file's header alone. The weights go to the device on the first
//! step or `ojas_dit_load`, on a thread of their own, and leave it with `ojas_dit_unload`;
//! captions and the list of adapters stay with the handle. `ojas_dit_cancel` and
//! `ojas_dit_progress` may be called while a step runs on another thread.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use anyhow::{anyhow, ensure, Context, Result};
use ojas_cuda::dit::{Beside, Cancelled, ControlIn, Dit, Info, Kind, StepIn, WanIn, Watch};
use ojas_cuda::read_ahead::{self, Started};
use ojas_cuda::CudaGpu;
use ojas_diffusion::control::{ControlInfo, Family};
use ojas_diffusion::lora::LoraFile;
use ojas_diffusion::mmdit::Reference;
use ojas_diffusion::placing::{place, Placed};

use super::{copy, guard};

/// Captions a handle keeps; the ones not used for longest go first.
const CAPTIONS: usize = 16;

type Job = Box<dyn FnOnce(&mut Dit) + Send>;

/// The thread that owns a model's device state.
struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn start(info: Info, device: usize, watch: Arc<Watch>, adapters: Vec<Adapter>) -> Result<Worker> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let thread = std::thread::Builder::new().name("ojas-dit".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            let load = || -> Result<Dit> {
                let placed = place_all(&info, &adapters)?;
                let mut dit = Dit::load(&mut gpu, &info, Some(watch))?;
                if !placed.is_empty() {
                    dit.set_adapters(&placed)?;
                }
                Ok(dit)
            };
            // a panic while loading would otherwise reach the caller without its reason
            match catch_unwind(AssertUnwindSafe(load)).unwrap_or_else(|_| Err(anyhow!("ojas panicked while loading"))) {
                Ok(mut dit) => {
                    let _ = ready.send(Ok(()));
                    for job in inbox {
                        job(&mut dit);
                    }
                    // the handle is closing: there is nothing to report to
                    let _ = dit.close();
                }
                Err(e) => {
                    let _ = gpu.release_pool_memory();
                    drop(ready.send(Err(e)));
                }
            }
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while loading"))??;
        Ok(Worker { jobs: Some(jobs), thread: Some(thread) })
    }

    fn call<R: Send + 'static>(&self, f: impl FnOnce(&mut Dit) -> Result<R> + Send + 'static) -> Result<R> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |dit| {
            let out = catch_unwind(AssertUnwindSafe(|| f(dit))).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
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

/// An adapter's file and its strength. The size and time tell a file written anew.
#[derive(Clone, Debug, PartialEq)]
struct Adapter {
    path: String,
    strength: f32,
    stamp: (u64, Option<std::time::SystemTime>),
}

impl Adapter {
    fn new(path: String, strength: f32) -> Result<Adapter> {
        ensure!(strength.is_finite(), "{path}: a strength of {strength}");
        let meta = std::fs::metadata(&path).with_context(|| path.clone())?;
        Ok(Adapter { stamp: (meta.len(), meta.modified().ok()), path, strength })
    }
}

fn read_adapter(info: &Info, path: &str) -> Result<Vec<Placed>> {
    let read = || {
        // not beside the reading of a model from the same disk
        read_ahead::finish(info.path.as_ref())?;
        place(&LoraFile::open(path)?, &info.sites, &info.aliases)
    };
    read().with_context(|| format!("the adapter {path} cannot be used with this {} model", info.kind.name()))
}

fn place_all(info: &Info, adapters: &[Adapter]) -> Result<Vec<(Vec<Placed>, f32)>> {
    adapters.iter().map(|a| Ok((read_adapter(info, &a.path)?, a.strength))).collect()
}

#[derive(Default)]
struct Captions {
    next: u64,
    /// The last used last.
    held: Vec<(u64, Arc<Vec<f32>>)>,
}

impl Captions {
    /// The number of a caption with this content, the one it had before if it is held.
    fn add(&mut self, rows: &[f32]) -> u64 {
        // as bits, so that equal means the same bytes
        let same = |held: &[f32]| held.len() == rows.len() && held.iter().zip(rows).all(|(a, b)| a.to_bits() == b.to_bits());
        let entry = match self.held.iter().position(|(_, held)| same(held)) {
            Some(i) => self.held.remove(i),
            None => {
                if self.held.len() == CAPTIONS {
                    self.held.remove(0);
                }
                self.next += 1;
                (self.next, Arc::new(rows.to_vec()))
            }
        };
        let id = entry.0;
        self.held.push(entry);
        id
    }

    fn get(&mut self, id: i64) -> Result<Arc<Vec<f32>>> {
        let i = self.held.iter().position(|(held, _)| i64::try_from(*held) == Ok(id)).with_context(|| format!("no conditioning {id}: it was never given, or {CAPTIONS} others were used since"))?;
        let entry = self.held.remove(i);
        let rows = entry.1.clone();
        self.held.push(entry);
        Ok(rows)
    }
}

/// A step's inputs, copied for the thread that runs it.
struct Inputs {
    latent: Vec<f32>,
    /// Frames, height, width.
    size: [usize; 3],
    sigmas: Vec<f32>,
    caption: Arc<Vec<f32>>,
    id: u64,
    /// Latent, height and width, place, rows of the caption before it.
    pictures: Vec<(Vec<f32>, [usize; 2], [u32; 3], usize)>,
    clean: bool,
    controls: Vec<Control>,
    /// FLUX.1: the pooled caption vector and the guidance scale, from `ojas_dit_set_extra`.
    pooled: Vec<f32>,
    guidance: Option<f32>,
    /// Wan: what `ojas_dit_set_wan` gave.
    wan: WanState,
}

/// A Wan file's extra inputs as set for the steps that follow; the arrays are shared by every step.
#[derive(Clone, Default)]
struct WanState {
    reference: Option<Arc<Vec<f32>>>,
    addend: Option<Arc<Vec<f32>>>,
    vace: Vec<(Arc<Vec<f32>>, f32)>,
}

/// A control file and the latent it is given, as set for the steps that follow.
#[derive(Clone)]
struct Control {
    info: Arc<ControlInfo>,
    latent: Arc<Vec<f32>>,
    strength: f32,
    mode: i32,
}

impl Inputs {
    fn with<R>(&self, f: impl FnOnce(&StepIn) -> R) -> R {
        let references: Vec<Beside> = self
            .pictures
            .iter()
            .map(|(latent, [height, width], at, words_before)| Beside { picture: Reference { latent, height: *height, width: *width, at: *at }, words_before: *words_before })
            .collect();
        let [frames, height, width] = self.size;
        let controls: Vec<ControlIn> = self.controls.iter().map(|c| ControlIn { info: &c.info, latent: &c.latent, strength: c.strength, mode: c.mode }).collect();
        let vace: Vec<(&[f32], f32)> = self.wan.vace.iter().map(|(v, s)| (v.as_slice(), *s)).collect();
        let wan = WanIn { reference: self.wan.reference.as_deref().map(Vec::as_slice), addend: self.wan.addend.as_deref().map(Vec::as_slice), vace: &vace };
        f(&StepIn { wan, latent: &self.latent, frames, height, width, sigmas: &self.sigmas, caption: &self.caption, id: self.id, pooled: &self.pooled, guidance: self.guidance, references: &references, controls: &controls, clean: self.clean })
    }
}

pub struct OjasDit {
    info: Info,
    device: usize,
    watch: Arc<Watch>,
    captions: Mutex<Captions>,
    /// The pooled vector and guidance scale of the next steps (FLUX.1).
    extra: Mutex<(Vec<f32>, Option<f32>)>,
    /// The reference, camera tokens and second videos of the next steps (Wan).
    wan: Mutex<WanState>,
    /// What the next step runs with; those of a loaded model are the same.
    adapters: Mutex<Vec<Adapter>>,
    /// What the next steps run with.
    controls: Mutex<Vec<Control>>,
    worker: Mutex<Option<Worker>>,
    loaded: AtomicBool,
}

/// The contract lets any thread call with the same handle.
const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<OjasDit>()
};

/// The value, also after a panic while it was held: every change to these is made whole.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl OjasDit {
    fn open(path: &str, device: usize) -> Result<OjasDit> {
        let found = crate::probe::probe_file(path)?;
        let kind = found.strip_prefix("diffusion:").and_then(Kind::from_name);
        let kind = kind.with_context(|| format!("{path} holds '{found}', which is not a transformer this interface opens ({})", Kind::ALL.map(Kind::name).join(", ")))?;
        let info = Info::read(kind, path).with_context(|| format!("reading the {} model {path}", kind.name()))?;
        Ok(OjasDit {
            info,
            device,
            watch: Arc::default(),
            captions: Mutex::default(),
            extra: Mutex::default(),
            wan: Mutex::default(),
            adapters: Mutex::default(),
            controls: Mutex::default(),
            worker: Mutex::default(),
            loaded: AtomicBool::new(false),
        })
    }

    /// `f` with the model on the device, loading it first if it is not there.
    fn with<R>(&self, f: impl FnOnce(&Worker) -> Result<R>) -> Result<R> {
        let mut worker = lock(&self.worker);
        if worker.is_none() {
            let adapters = lock(&self.adapters).clone();
            *worker = Some(Worker::start(self.info.clone(), self.device, self.watch.clone(), adapters)?);
            self.loaded.store(true, Ordering::SeqCst);
        }
        f(worker.as_ref().context("just loaded")?)
    }

    fn unload(&self) -> u64 {
        let was = lock(&self.worker).take();
        self.loaded.store(false, Ordering::SeqCst);
        was.map_or(0, |_| self.info.bytes)
    }

    /// Exactly these adapters from the next step on. On an error there are none.
    fn set_adapters(&self, wanted: Vec<Adapter>) -> Result<()> {
        let worker = lock(&self.worker);
        let mut held = lock(&self.adapters);
        if *held == wanted {
            return Ok(());
        }
        let same_files = held.len() == wanted.len() && held.iter().zip(&wanted).all(|(a, b)| a.path == b.path && a.stamp == b.stamp);
        let before = std::mem::take(&mut *held);
        let done = (|| match worker.as_ref() {
            Some(w) => {
                let strengths: Vec<f32> = wanted.iter().map(|a| a.strength).collect();
                if same_files && w.call(move |dit| dit.set_strengths(&strengths))? {
                    return Ok(());
                }
                let placed = place_all(&self.info, &wanted)?;
                w.call(move |dit| dit.set_adapters(&placed))
            }
            // read now, so that a file that does not fit is found here and not in a step
            None if !same_files => place_all(&self.info, &wanted).map(drop),
            None => Ok(()),
        })();
        match done {
            Ok(()) => *held = wanted,
            Err(e) => {
                if let (Some(w), false) = (worker.as_ref(), before.is_empty()) {
                    w.call(|dit| dit.set_adapters(&[]))?;
                }
                return Err(e);
            }
        }
        Ok(())
    }
}

/// What a model is; see `ojas.h`.
#[repr(C)]
pub struct OjasDitInfo {
    pub architecture: [c_char; 32],
    pub channels: usize,
    pub out_channels: usize,
    pub patch: usize,
    pub context_width: usize,
    pub video: c_int,
    pub loaded: c_int,
    pub weight_bytes: u64,
    pub pooled_width: usize,
    pub guided: c_int,
    pub wan_reference_channels: usize,
    pub wan_camera: c_int,
    pub wan_vace_channels: usize,
}

#[repr(C)]
pub struct OjasDitStep {
    pub latent: *const f32,
    pub latent_len: usize,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub sigmas: *const f32,
    pub sigmas_len: usize,
    pub conditioning: i64,
    pub velocity: *mut f32,
    pub velocity_len: usize,
}

/// A reference picture; see `ojas.h`.
#[repr(C)]
pub struct OjasDitReference {
    pub latent: *const f32,
    pub latent_len: usize,
    pub height: usize,
    pub width: usize,
    pub at: [u32; 3],
    pub words_before: usize,
}

/// # Safety
/// `p` is null or came from [`ojas_dit_open`] and was not closed.
unsafe fn handle<'a>(p: *const OjasDit) -> Result<&'a OjasDit> {
    p.as_ref().ok_or_else(|| anyhow!("no model"))
}

/// # Safety
/// `p` is null or a NUL-terminated string.
unsafe fn text(p: *const c_char) -> Result<String> {
    ensure!(!p.is_null(), "a null string");
    Ok(CStr::from_ptr(p).to_str()?.to_string())
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_open(path: *const c_char, device: c_int) -> *mut OjasDit {
    guard(std::ptr::null_mut(), || {
        ensure!(device >= 0, "open needs a device");
        Ok(Box::into_raw(Box::new(OjasDit::open(&text(path)?, device as usize)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed, and no other call on it is running.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_close(p: *mut OjasDit) {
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
pub unsafe extern "C" fn ojas_dit_info(p: *const OjasDit, out: *mut OjasDitInfo) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(!out.is_null(), "a null output");
        let i = &h.info;
        let mut architecture = [0 as c_char; 32];
        // the names are short: the last byte stays zero
        for (to, from) in architecture[..31].iter_mut().zip(i.kind.name().bytes()) {
            *to = from as c_char;
        }
        out.write(OjasDitInfo {
            architecture,
            channels: i.channels,
            out_channels: i.out_channels,
            patch: i.patch,
            context_width: i.context,
            video: c_int::from(i.video),
            loaded: c_int::from(h.loaded.load(Ordering::SeqCst)),
            weight_bytes: i.bytes,
            pooled_width: i.pooled,
            guided: c_int::from(i.guided),
            wan_reference_channels: i.wan_inputs[0],
            wan_camera: c_int::from(i.wan_inputs[1] > 0),
            wan_vace_channels: i.wan_inputs[2],
        });
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_load(p: *const OjasDit) -> c_int {
    guard(-1, || handle(p)?.with(|_| Ok(0)))
}

/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_unload(p: *const OjasDit) -> i64 {
    guard(-1, || Ok(handle(p)?.unload() as i64))
}

/// # Safety
/// `path` is a NUL-terminated string; `loaded` is one, or null.
#[no_mangle]
pub unsafe extern "C" fn ojas_read_ahead(path: *const c_char, loaded: *const c_char) -> c_int {
    guard(-1, || {
        let loaded = if loaded.is_null() { None } else { Some(text(loaded)?) };
        let started = read_ahead::start(text(path)?.as_ref(), loaded.as_deref().map(std::path::Path::new))?;
        Ok(c_int::from(started == Started::Reading))
    })
}

/// # Safety
/// `p` is an open handle and `context` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_condition(p: *const OjasDit, context: *const f32, len: usize) -> i64 {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(!context.is_null(), "a null array");
        let rows = std::slice::from_raw_parts(context, len);
        h.info.check_caption(rows)?;
        let id = lock(&h.captions).add(rows);
        Ok(id as i64)
    })
}

/// # Safety
/// `p` is an open handle and `pooled` holds `len` values (or `len` is 0).
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_set_extra(p: *const OjasDit, pooled: *const f32, len: usize, guidance: f32, has_guidance: c_int) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(len == 0 || !pooled.is_null(), "a null array");
        ensure!(h.info.pooled_fits(len), "{}: a pooled vector of {len} values, {} wanted", h.info.kind.name(), h.info.pooled_wanted());
        ensure!(has_guidance == 0 || h.info.guided, "{} has no guidance embedding: it takes no guidance scale", h.info.kind.name());
        ensure!(has_guidance == 0 || guidance.is_finite(), "a guidance scale of {guidance}");
        *lock(&h.extra) = (copy(pooled, len)?, (has_guidance != 0).then_some(guidance));
        Ok(0)
    })
}

/// A second video of VACE and how much of what its blocks make goes into the main ones; see `ojas.h`.
#[repr(C)]
pub struct OjasWanVace {
    pub video: *const f32,
    pub len: usize,
    pub strength: f32,
}

/// # Safety
/// `p` is an open handle; `reference` holds `reference_len` values, `addend` `addend_len`, and `vace` `vace_count` of them with
/// arrays as long as they say (or the lengths are 0).
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_set_wan(p: *const OjasDit, reference: *const f32, reference_len: usize, addend: *const f32, addend_len: usize, vace: *const OjasWanVace, vace_count: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(h.info.kind == Kind::Wan, "{} takes no Wan inputs", h.info.kind.name());
        ensure!((reference_len == 0 || !reference.is_null()) && (addend_len == 0 || !addend.is_null()) && (vace_count == 0 || !vace.is_null()), "a null array");
        let [ref_in, camera, vace_in, _] = h.info.wan_inputs;
        ensure!(reference_len == 0 || ref_in > 0, "this Wan file has no reference convolution");
        ensure!(addend_len == 0 || camera > 0, "this Wan file has no camera adapter");
        ensure!(vace_count == 0 || vace_in > 0, "this Wan file has no VACE blocks");
        let mut state = WanState::default();
        if reference_len > 0 {
            state.reference = Some(Arc::new(copy(reference, reference_len)?));
        }
        if addend_len > 0 {
            state.addend = Some(Arc::new(copy(addend, addend_len)?));
        }
        for i in 0..vace_count {
            let v = &*vace.add(i);
            ensure!(v.len == 0 || !v.video.is_null(), "a null array");
            ensure!(v.strength.is_finite(), "VACE video {i} has a strength of {}", v.strength);
            state.vace.push((Arc::new(copy(v.video, v.len)?), v.strength));
        }
        // lengths are checked against the latent's size by the step, which knows it
        *lock(&h.wan) = state;
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle and `step`'s arrays hold as much as it says.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_step(p: *const OjasDit, step: *const OjasDitStep) -> c_int {
    ojas_dit_step_beside(p, step, std::ptr::null(), 0, 0)
}

/// # Safety
/// As [`ojas_dit_step`]; `references` holds `count` of them with arrays as long as they say, or
/// `count` is 0.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_step_beside(p: *const OjasDit, step: *const OjasDitStep, references: *const OjasDitReference, count: usize, clean: c_int) -> c_int {
    let mut stopped = false;
    let failed = guard(-1, || {
        let h = handle(p)?;
        let s = step.as_ref().ok_or_else(|| anyhow!("no step"))?;
        ensure!(!s.velocity.is_null(), "a null output");
        let (latent, sigmas) = (copy(s.latent, s.latent_len)?, copy(s.sigmas, s.sigmas_len)?);
        let (frames, height, width, id) = (s.frames, s.height, s.width, s.conditioning);
        let caption = lock(&h.captions).get(id)?;
        ensure!(count == 0 || !references.is_null(), "a null array");
        let mut pictures = Vec::with_capacity(count);
        for i in 0..count {
            let r = &*references.add(i);
            pictures.push((copy(r.latent, r.latent_len)?, [r.height, r.width], r.at, r.words_before));
        }
        let (pooled, guidance) = lock(&h.extra).clone();
        let controls = lock(&h.controls).clone();
        let wan = lock(&h.wan).clone();
        let inputs = Inputs { latent, size: [frames, height, width], sigmas, caption, id: id as u64, pictures, clean: clean != 0, controls, pooled, guidance, wan };
        inputs.with(|x| h.info.check(x))?;
        // `check` has multiplied these out against the latent's length
        let want = h.info.out_channels * frames * height * width;
        ensure!(s.velocity_len == want, "the velocity is {want} values, the output {}", s.velocity_len);
        h.watch.reset();
        let v = h.with(|w| {
            w.call(move |dit| inputs.with(|x| dit.step(x)))
        });
        if let Err(e) = &v {
            stopped = e.is::<Cancelled>();
        }
        let v = v?;
        ensure!(v.len() == want, "the step returned {} values", v.len());
        std::slice::from_raw_parts_mut(s.velocity, want).copy_from_slice(&v);
        Ok(0)
    });
    if stopped {
        1
    } else {
        failed
    }
}

/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_cancel(p: *const OjasDit) -> c_int {
    guard(-1, || {
        handle(p)?.watch.cancel();
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle and the outputs are writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_progress(p: *const OjasDit, done: *mut usize, total: *mut usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(!done.is_null() && !total.is_null(), "a null output");
        (*done, *total) = h.watch.progress();
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle and `path` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_check_lora(p: *const OjasDit, path: *const c_char) -> i64 {
    guard(-1, || Ok(read_adapter(&handle(p)?.info, &text(path)?)?.len() as i64))
}

/// # Safety
/// `p` is an open handle; `paths` and `strengths` hold `count` strings and values, or `count`
/// is 0.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_set_loras(p: *const OjasDit, paths: *const *const c_char, strengths: *const f32, count: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(count == 0 || !paths.is_null() && !strengths.is_null(), "a null array");
        let adapters = (0..count).map(|i| Adapter::new(text(*paths.add(i))?, *strengths.add(i))).collect::<Result<_>>()?;
        h.set_adapters(adapters)?;
        Ok(0)
    })
}

/// A control file that was checked against a model; see `ojas.h`.
pub struct OjasControl {
    info: Arc<ControlInfo>,
}

/// What a control file is; see `ojas.h`.
#[repr(C)]
pub struct OjasControlInfo {
    pub architecture: [c_char; 32],
    pub channels: usize,
    pub blocks: usize,
    pub refiner_blocks: usize,
    /// Whether the file's own 2.1 kind adds to the model's noise refiner too (Z-Image).
    pub refiner_control: c_int,
    pub weight_bytes: u64,
}

/// A control for the next steps; see `ojas.h`.
#[repr(C)]
pub struct OjasDitControl {
    pub control: *const OjasControl,
    pub latent: *const f32,
    pub latent_len: usize,
    pub strength: f32,
    /// FLUX.1 union ControlNets: the control type of the file's mode list (`-1`: none).
    pub mode: c_int,
}

/// # Safety
/// `p` is an open handle and `path` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_control_open(p: *const OjasDit, path: *const c_char) -> *mut OjasControl {
    guard(std::ptr::null_mut(), || {
        let h = handle(p)?;
        let path = text(path)?;
        let family = match h.info.kind {
            Kind::ZImage => Family::ZImage,
            Kind::QwenImage21 => Family::QwenImage21,
            Kind::Flux1 => Family::Flux1,
            Kind::QwenImage => Family::QwenImage,
            Kind::Sd3 => Family::Sd3,
            Kind::HunyuanDit => Family::HunyuanDit,
            k => anyhow::bail!("{} models take no control files (Z-Image, Qwen-Image, Qwen-Image 2.1, FLUX.1, SD3 and Hunyuan-DiT do)", k.name()),
        };
        // not beside the reading of a model from the same disk
        read_ahead::finish(h.info.path.as_ref())?;
        let info = ControlInfo::read(&path)?;
        info.check_for(family, h.info.dim, h.info.layers)?;
        Ok(Box::into_raw(Box::new(OjasControl { info: Arc::new(info) })))
    })
}

/// What a control file fits, from its header alone and with no model: "zimage" or "qwen_image21".
///
/// # Safety
/// `path` is a NUL-terminated string and `out` holds `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn ojas_control_probe(path: *const c_char, out: *mut c_char, cap: usize) -> c_int {
    guard(-1, || crate::probe::give(ControlInfo::read(&text(path)?)?.family.name(), out, cap))
}

/// # Safety
/// `c` is null or came from [`ojas_dit_control_open`] and was not closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_control_close(c: *mut OjasControl) {
    if !c.is_null() {
        guard((), || {
            drop(Box::from_raw(c));
            Ok(())
        });
    }
}

/// # Safety
/// `c` is an open control and `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_control_info(c: *const OjasControl, out: *mut OjasControlInfo) -> c_int {
    guard(-1, || {
        let c = c.as_ref().ok_or_else(|| anyhow!("no control"))?;
        ensure!(!out.is_null(), "a null output");
        let mut architecture = [0 as c_char; 32];
        for (to, from) in architecture[..31].iter_mut().zip(c.info.family.name().bytes()) {
            *to = from as c_char;
        }
        out.write(OjasControlInfo { architecture, channels: c.info.channels, blocks: c.info.blocks, refiner_blocks: c.info.refiner, refiner_control: c_int::from(c.info.refiner_control), weight_bytes: c.info.bytes });
        Ok(0)
    })
}

/// # Safety
/// `p` is an open handle; `items` holds `count` controls whose arrays are as long as they say,
/// or `count` is 0.
#[no_mangle]
pub unsafe extern "C" fn ojas_dit_set_controls(p: *const OjasDit, items: *const OjasDitControl, count: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(count == 0 || !items.is_null(), "a null array");
        let mut wanted = Vec::with_capacity(count);
        for i in 0..count {
            let it = &*items.add(i);
            let control = it.control.as_ref().ok_or_else(|| anyhow!("control {i}: no control"))?;
            ensure!(it.strength.is_finite(), "control {i}: a strength of {}", it.strength);
            wanted.push(Control { info: control.info.clone(), latent: Arc::new(copy(it.latent, it.latent_len)?), strength: it.strength, mode: it.mode });
        }
        *lock(&h.controls) = wanted;
        Ok(0)
    })
}

#[cfg(test)]
mod tests;
