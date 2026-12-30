//! The engine behind the nodes. `Engine` is what the nodes need; `ffi::Ffi` is the real one (the
//! `ojas-ffi` shared library, opened at run time so the server starts without any NVIDIA library
//! and says what is missing), `mock::Mock` is a deterministic stand-in for tests.

use crate::value::{Audio, Latent};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, Default)]
pub struct DitInfo {
    /// "zimage", "flux2", "krea2", "qwen_image21", "qwen_image", "sd3", "wan", "sdxl", ...
    pub arch: String,
    pub channels: usize,
    pub out_channels: usize,
    pub patch: usize,
    pub context_width: usize,
    pub video: bool,
    pub pooled_width: usize,
    pub guided: bool,
    pub weight_bytes: u64,
}

/// A picture the model sees beside the one it makes (reference latent), `[channels][h][w]` after the
/// latent format.
pub struct RefPic<'a> {
    pub latent: &'a [f32],
    pub h: usize,
    pub w: usize,
    /// Its place in the order of the references (1-based).
    pub index: usize,
}

pub struct StepReq<'a> {
    /// `[channels][frames][h][w]` after the latent format.
    pub latent: &'a [f32],
    pub frames: usize,
    pub h: usize,
    pub w: usize,
    pub sigma: f32,
    /// The model's own time axis (a discrete table index for the Stable Diffusion UNets).
    pub timestep: f32,
    pub context: &'a [f32],
    pub pooled: Option<&'a [f32]>,
    pub guidance: Option<f32>,
    pub refs: &'a [RefPic<'a>],
    /// The size of the picture in pixels (the vector SDXL conditions on).
    pub pixels: (usize, usize),
    /// ControlNets active at this step (only for a model that says it takes them, `Dit::takes_controls`).
    pub controls: &'a [ControlReq<'a>],
}

/// One ControlNet at one step: its file, the hint `[3][8 h][8 w]` in 0..1 and its strength.
pub struct ControlReq<'a> {
    pub path: &'a Path,
    pub hint: &'a [f32],
    pub strength: f32,
}

/// A LoRA file with its strength for the transformer and for the text encoder.
pub type Lora = (PathBuf, f32, f32);

pub trait Dit: Send + Sync {
    fn info(&self) -> DitInfo;
    /// The model's output for the request: the velocity of a flow model, the noise of an epsilon one.
    fn step(&self, r: &StepReq) -> Result<Vec<f32>>;
    /// Makes exactly these adapters.
    fn set_loras(&self, loras: &[Lora]) -> Result<()>;
    /// Stops a running step.
    fn cancel(&self) {}
    /// True if `StepReq::controls` is carried out (else the sampler refuses a ControlNet by name).
    fn takes_controls(&self) -> bool {
        false
    }
}

pub struct Encoded {
    pub data: Vec<f32>,
    pub rows: usize,
    pub width: usize,
    pub pooled: Option<Vec<f32>>,
}

pub trait Text: Send + Sync {
    /// Hidden states of the attended rows (and the pooled vector some models take).
    fn encode(&self, prompt: &str) -> Result<Encoded>;
    /// The same with a prompt for each part of an encoder of several files (CLIPTextEncodeFlux, CLIPTextEncodeSD3): CLIP-L's,
    /// CLIP-G's and T5's. An encoder of one file reads the T5 prompt, or CLIP-L's if that is empty.
    fn encode_parts(&self, clip_l: &str, clip_g: &str, t5xxl: &str) -> Result<Encoded> {
        let _ = clip_g;
        self.encode(if t5xxl.is_empty() { clip_l } else { t5xxl })
    }
    /// The same with pictures the encoder looks at: each as (grid `[t, h, w]`, patches `[t*h*w][1176]`).
    fn encode_pictures(&self, prompt: &str, pictures: &[([usize; 3], Vec<f32>)]) -> Result<Encoded> {
        let _ = (prompt, pictures);
        anyhow::bail!("this text encoder does not take pictures")
    }
}

pub trait VaeCodec: Send + Sync {
    /// (latent channels, spatial scale, time scale)
    fn info(&self) -> (usize, usize, usize);
    /// Latent `[z][frames][h][w]` to pixels `[3][1 + ts (frames - 1)][h * scale][w * scale]` in -1..1.
    fn decode(&self, latent: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>>;
    /// Pixels `[3][frames][H][W]` in -1..1 to the latent `[z][(frames - 1) / ts + 1][H / scale][W / scale]`.
    fn encode(&self, pixels: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>>;
}

pub trait Upscaler: Send + Sync {
    fn scale(&self) -> usize;
    /// `[h][w][3]` in 0..1 to `[h * scale][w * scale][3]`.
    fn run(&self, pixels: &[f32], h: usize, w: usize) -> Result<Vec<f32>>;
}

pub trait Engine: Send + Sync {
    /// A diffusion model file (a transformer file, or a Stable Diffusion checkpoint).
    fn open_dit(&self, path: &Path) -> Result<Arc<dyn Dit>>;
    fn open_text(&self, path: &Path, target: &str) -> Result<Arc<dyn Text>>;
    /// A text encoder made of several files (FLUX.1's T5 and CLIP-L, HiDream's four).
    fn open_text_set(&self, paths: &[PathBuf], target: &str) -> Result<Arc<dyn Text>> {
        let _ = paths;
        anyhow::bail!("a text encoder of several files ({target}) is not run by the {} engine yet", self.name())
    }
    /// Writes text from a prompt with the language model of a text-encoder file (`TextGenerateV2`).
    fn generate(&self, path: &Path, prompt: &str, max_tokens: usize) -> Result<String> {
        let _ = (path, prompt, max_tokens);
        anyhow::bail!("text generation is not run by the {} engine yet", self.name())
    }
    /// A sound from a latent with an audio autoencoder's file (`[b][8][tokens][16]`; 25 latent frames a second).
    fn decode_audio(&self, path: &Path, lat: &Latent) -> Result<Audio> {
        let _ = (path, lat);
        anyhow::bail!("audio autoencoders are not run by the {} engine yet", self.name())
    }
    /// True for the deterministic test engine: nodes whose effect the real sampler does not carry out yet
    /// (ControlNet, model patches) are accepted by it, so that a graph's wiring can be checked end to end.
    fn is_stand_in(&self) -> bool {
        false
    }
    fn open_vae(&self, path: &Path) -> Result<Arc<dyn VaeCodec>>;
    fn open_upscaler(&self, path: &Path) -> Result<Arc<dyn Upscaler>>;
    /// "role:architecture" of a file from its header (`ojas_probe_file`).
    fn probe(&self, path: &Path) -> Result<String>;
    fn name(&self) -> String;
}

pub mod ffi {
    use super::*;
    use anyhow::{anyhow, bail, ensure};
    use libloading::{Library, Symbol};
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::sync::Mutex;

    type Open2 = unsafe extern "C" fn(*const c_char, c_int) -> *mut c_void;
    type Close = unsafe extern "C" fn(*mut c_void);

    pub struct Ffi {
        lib: Arc<Library>,
        tokenizer_dir: Option<PathBuf>,
        clip_merges: Option<PathBuf>,
        device: i32,
        version: String,
        sd_open: Mutex<HashMap<PathBuf, Arc<Sd>>>,
    }

    impl Ffi {
        pub fn open(lib_path: &Path, tokenizer_dir: Option<PathBuf>, device: i32) -> Result<Ffi> {
            // SAFETY: loading the engine library runs its initialisers; it is our own library.
            let lib = unsafe { Library::new(lib_path) }.map_err(|e| anyhow!("cannot load {}: {e}", lib_path.display()))?;
            let version = unsafe {
                let v: Symbol<unsafe extern "C" fn() -> *const c_char> = lib.get(b"ojas_version\0")?;
                CStr::from_ptr(v()).to_string_lossy().into_owned()
            };
            let clip_merges = std::env::var_os("OJAS_CLIP_MERGES").map(PathBuf::from);
            Ok(Ffi { lib: Arc::new(lib), tokenizer_dir, clip_merges, device, version, sd_open: Mutex::new(HashMap::new()) })
        }

        /// The CLIP merges file of the Stable Diffusion tokenizers (`--clip-merges` or OJAS_CLIP_MERGES).
        /// The tokenizer directory and the merges file, as the text sets take them (a ':' list).
        fn token_list(&self) -> String {
            [self.tokenizer_dir.as_deref(), self.clip_merges.as_deref()].into_iter().flatten().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>().join(":")
        }

        pub fn set_clip_merges(&mut self, p: PathBuf) {
            self.clip_merges = Some(p);
        }
    }

    fn last_error(lib: &Library) -> String {
        unsafe {
            match lib.get::<unsafe extern "C" fn() -> *const c_char>(b"ojas_last_error\0") {
                Ok(f) => {
                    let p = f();
                    if p.is_null() { "unknown engine error".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
                }
                Err(_) => "unknown engine error".into(),
            }
        }
    }

    // A handle is used from one node at a time (the executor is single threaded), but the engine
    // runs each handle on its own thread, so sharing the pointer is sound.
    struct Handle {
        lib: Arc<Library>,
        ptr: *mut c_void,
        closer: &'static [u8],
    }
    unsafe impl Send for Handle {}
    unsafe impl Sync for Handle {}
    impl Drop for Handle {
        fn drop(&mut self) {
            unsafe {
                if let Ok(c) = self.lib.get::<Close>(self.closer) {
                    c(self.ptr);
                }
            }
        }
    }
    impl Handle {
        fn err(&self) -> String {
            last_error(&self.lib)
        }
    }

    fn cstr(p: &Path) -> Result<CString> {
        Ok(CString::new(p.to_string_lossy().as_bytes())?)
    }

    fn name_of(bytes: &[c_char]) -> String {
        let b: Vec<u8> = bytes.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
        String::from_utf8_lossy(&b).into_owned()
    }

    // ---- the transformers ------------------------------------------------------------------

    #[repr(C)]
    struct CDitInfo {
        architecture: [c_char; 32],
        channels: usize,
        out_channels: usize,
        patch: usize,
        context_width: usize,
        video: c_int,
        loaded: c_int,
        weight_bytes: u64,
        pooled_width: usize,
        guided: c_int,
    }
    #[repr(C)]
    struct CDitStep {
        latent: *const f32,
        latent_len: usize,
        frames: usize,
        height: usize,
        width: usize,
        sigmas: *const f32,
        sigmas_len: usize,
        conditioning: i64,
        velocity: *mut f32,
        velocity_len: usize,
    }
    #[repr(C)]
    struct CDitRef {
        latent: *const f32,
        latent_len: usize,
        height: usize,
        width: usize,
        at: [u32; 3],
        words_before: usize,
    }

    struct FfiDit {
        h: Handle,
        info: DitInfo,
    }

    impl Dit for FfiDit {
        fn info(&self) -> DitInfo {
            self.info.clone()
        }
        fn step(&self, r: &StepReq) -> Result<Vec<f32>> {
            let i = &self.info;
            ensure!(r.latent.len() == i.channels * r.frames * r.h * r.w, "a latent of {} values for {} channels of {}x{}x{}", r.latent.len(), i.channels, r.frames, r.h, r.w);
            ensure!(r.context.len() % i.context_width.max(1) == 0, "a conditioning of {} values for rows of {}", r.context.len(), i.context_width);
            unsafe {
                let cond: Symbol<unsafe extern "C" fn(*const c_void, *const f32, usize) -> i64> = self.h.lib.get(b"ojas_dit_condition\0")?;
                let id = cond(self.h.ptr, r.context.as_ptr(), r.context.len());
                ensure!(id >= 0, "{}", self.h.err());
                if i.pooled_width > 0 || i.guided {
                    let extra: Symbol<unsafe extern "C" fn(*const c_void, *const f32, usize, f32, c_int) -> c_int> = self.h.lib.get(b"ojas_dit_set_extra\0")?;
                    let pooled = r.pooled.unwrap_or(&[]);
                    ensure!(pooled.len() == i.pooled_width, "this model takes a pooled vector of {} values, the conditioning has {}", i.pooled_width, pooled.len());
                    let g = r.guidance.unwrap_or(if i.arch == "flux1" { 3.5 } else { 4.0 });
                    if extra(self.h.ptr, pooled.as_ptr(), pooled.len(), g, i.guided as c_int) != 0 {
                        bail!("{}", self.h.err());
                    }
                }
                let mut out = vec![0f32; i.out_channels * r.frames * r.h * r.w];
                let sig = [r.sigma];
                let step = CDitStep { latent: r.latent.as_ptr(), latent_len: r.latent.len(), frames: r.frames, height: r.h, width: r.w, sigmas: sig.as_ptr(), sigmas_len: 1, conditioning: id, velocity: out.as_mut_ptr(), velocity_len: out.len() };
                let code = if r.refs.is_empty() {
                    let f: Symbol<unsafe extern "C" fn(*const c_void, *const CDitStep) -> c_int> = self.h.lib.get(b"ojas_dit_step\0")?;
                    f(self.h.ptr, &step)
                } else {
                    let refs: Vec<CDitRef> = r.refs.iter().map(|p| CDitRef { latent: p.latent.as_ptr(), latent_len: p.latent.len(), height: p.h, width: p.w, at: [(p.index * 10) as u32, 0, 0], words_before: r.context.len() / i.context_width.max(1) }).collect();
                    let f: Symbol<unsafe extern "C" fn(*const c_void, *const CDitStep, *const CDitRef, usize, c_int) -> c_int> = self.h.lib.get(b"ojas_dit_step_beside\0")?;
                    f(self.h.ptr, &step, refs.as_ptr(), refs.len(), 0)
                };
                match code {
                    0 => Ok(out),
                    1 => bail!("interrupted"),
                    _ => bail!("{}", self.h.err()),
                }
            }
        }
        fn set_loras(&self, loras: &[Lora]) -> Result<()> {
            let paths: Vec<CString> = loras.iter().map(|l| cstr(&l.0)).collect::<Result<_>>()?;
            let ptrs: Vec<*const c_char> = paths.iter().map(|p| p.as_ptr()).collect();
            let strengths: Vec<f32> = loras.iter().map(|l| l.1).collect();
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *const *const c_char, *const f32, usize) -> c_int> = self.h.lib.get(b"ojas_dit_set_loras\0")?;
                if f(self.h.ptr, ptrs.as_ptr(), strengths.as_ptr(), loras.len()) != 0 {
                    bail!("{}", self.h.err());
                }
            }
            Ok(())
        }
        fn cancel(&self) {
            unsafe {
                if let Ok(f) = self.h.lib.get::<unsafe extern "C" fn(*const c_void) -> c_int>(b"ojas_dit_cancel\0") {
                    f(self.h.ptr);
                }
            }
        }
    }

    // ---- Stable Diffusion checkpoints -------------------------------------------------------

    #[repr(C)]
    struct CSdInfo {
        architecture: [c_char; 32],
        context_width: usize,
        vector_width: usize,
        loaded: [c_int; 3],
        weight_bytes: [u64; 3],
        channels_in: usize,
        flags: usize,
    }
    #[repr(C)]
    struct CSdStep {
        latent: *const f32,
        latent_len: usize,
        batch: usize,
        height: usize,
        width: usize,
        timesteps: *const f32,
        context: *const f32,
        context_len: usize,
        vector: *const f32,
        vector_len: usize,
        noise: *mut f32,
        noise_len: usize,
    }

    /// One open checkpoint, shared by the UNet, the text encoders and the autoencoder.
    struct Sd {
        h: Handle,
        arch: String,
        context_width: usize,
        vector_width: usize,
        channels_in: usize,
        weight_bytes: u64,
        /// ControlNet files opened on this checkpoint: (id, residual places).
        controls: Mutex<HashMap<PathBuf, (i64, usize)>>,
    }

    impl Sd {
        fn towers(&self) -> usize {
            if self.arch == "sdxl" { 2 } else { 1 }
        }

        /// The id and the number of residual places of a ControlNet file, opened on first use.
        fn control(&self, path: &Path) -> Result<(i64, usize)> {
            let mut open = self.controls.lock().map_err(|_| anyhow!("a poisoned lock"))?;
            if let Some(c) = open.get(path) {
                return Ok(*c);
            }
            let p = cstr(path)?;
            let (mut count, mut bytes) = (0usize, 0u64);
            let id = unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *const c_char, *mut usize, *mut u64) -> i64> = self.h.lib.get(b"ojas_sd_control_open\0")?;
                f(self.h.ptr, p.as_ptr(), &mut count, &mut bytes)
            };
            ensure!(id >= 0, "{}", self.h.err());
            open.insert(path.to_path_buf(), (id, count));
            Ok((id, count))
        }
    }

    struct SdDit(Arc<Sd>);

    /// ComfyUI's sinusoidal embedding of one number into 256 values (cosines, then sines).
    fn embed256(v: f32) -> Vec<f32> {
        let half = 128;
        let mut out = vec![0f32; 256];
        for k in 0..half {
            let f = (-(10000f32).ln() * k as f32 / half as f32).exp();
            let a = v * f;
            out[k] = a.cos();
            out[half + k] = a.sin();
        }
        out
    }

    impl Dit for SdDit {
        fn info(&self) -> DitInfo {
            let s = &self.0;
            DitInfo { arch: s.arch.clone(), channels: s.channels_in, out_channels: 4, patch: 1, context_width: s.context_width, video: false, pooled_width: s.vector_width.saturating_sub(1536), guided: false, weight_bytes: s.weight_bytes }
        }
        fn step(&self, r: &StepReq) -> Result<Vec<f32>> {
            let s = &self.0;
            ensure!(r.frames == 1, "a picture model takes one frame");
            // the UNet reads the latent divided by sqrt(sigma^2 + 1)
            let k = 1.0 / (r.sigma * r.sigma + 1.0).sqrt();
            let x: Vec<f32> = r.latent.iter().map(|v| v * k).collect();
            let mut vector = vec![];
            if s.vector_width > 0 {
                let pooled = r.pooled.ok_or_else(|| anyhow!("{} needs the pooled text vector", s.arch))?;
                vector.extend_from_slice(pooled);
                let (ph, pw) = r.pixels;
                for v in [ph as f32, pw as f32, 0.0, 0.0, ph as f32, pw as f32] {
                    vector.extend(embed256(v));
                }
                ensure!(vector.len() == s.vector_width, "a vector of {} values, the model takes {}", vector.len(), s.vector_width);
            }
            let mut out = vec![0f32; r.latent.len()];
            let ts = [r.timestep];
            let step = CSdStep { latent: x.as_ptr(), latent_len: x.len(), batch: 1, height: r.h, width: r.w, timesteps: ts.as_ptr(), context: r.context.as_ptr(), context_len: r.context.len(), vector: if vector.is_empty() { std::ptr::null() } else { vector.as_ptr() }, vector_len: vector.len(), noise: out.as_mut_ptr(), noise_len: out.len() };
            if r.controls.is_empty() {
                unsafe {
                    let f: Symbol<unsafe extern "C" fn(*const c_void, *const CSdStep) -> c_int> = s.h.lib.get(b"ojas_sd_step\0")?;
                    if f(s.h.ptr, &step) != 0 {
                        bail!("{}", s.h.err());
                    }
                }
                return Ok(out);
            }
            // each ControlNet gives residuals for the places of the UNet (the input blocks', then the middle block's);
            // they are scaled by the strength and summed over the nets
            let mut sums: Vec<Vec<f32>> = vec![];
            for c in r.controls {
                let (id, places) = s.control(c.path)?;
                let mut shapes = vec![0usize; 3 * places];
                let total = unsafe {
                    let run: Symbol<unsafe extern "C" fn(*const c_void, i64, *const CSdStep, *const f32, usize) -> i64> = s.h.lib.get(b"ojas_sd_control_run\0")?;
                    run(s.h.ptr, id, &step, c.hint.as_ptr(), c.hint.len())
                };
                ensure!(total >= 0, "{}", s.h.err());
                let mut all = vec![0f32; total as usize];
                unsafe {
                    let take: Symbol<unsafe extern "C" fn(*const c_void, *mut f32, usize, *mut usize, usize) -> c_int> = s.h.lib.get(b"ojas_sd_control_take\0")?;
                    if take(s.h.ptr, all.as_mut_ptr(), all.len(), shapes.as_mut_ptr(), places) != 0 {
                        bail!("{}", s.h.err());
                    }
                }
                let mut at = 0;
                for k in 0..places {
                    let len = shapes[3 * k] * shapes[3 * k + 1] * shapes[3 * k + 2];
                    if sums.len() <= k {
                        sums.push(vec![0f32; len]);
                    }
                    ensure!(sums[k].len() == len, "two ControlNets give residuals of different sizes at place {k}");
                    for (a, b) in sums[k].iter_mut().zip(&all[at..at + len]) {
                        *a += b * c.strength;
                    }
                    at += len;
                }
            }
            let ptrs: Vec<*const f32> = sums.iter().map(|v| v.as_ptr()).collect();
            let lens: Vec<usize> = sums.iter().map(|v| v.len()).collect();
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *const CSdStep, *const *const f32, *const usize, usize, usize) -> c_int> = s.h.lib.get(b"ojas_sd_step_control\0")?;
                if f(s.h.ptr, &step, ptrs.as_ptr(), lens.as_ptr(), sums.len(), sums.len() - 1) != 0 {
                    bail!("{}", s.h.err());
                }
            }
            Ok(out)
        }
        fn takes_controls(&self) -> bool {
            true
        }
        fn set_loras(&self, loras: &[Lora]) -> Result<()> {
            let s = &self.0;
            let paths: Vec<CString> = loras.iter().map(|l| cstr(&l.0)).collect::<Result<_>>()?;
            let ptrs: Vec<*const c_char> = paths.iter().map(|p| p.as_ptr()).collect();
            let (unet, text): (Vec<f32>, Vec<f32>) = (loras.iter().map(|l| l.1).collect(), loras.iter().map(|l| l.2).collect());
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *const *const c_char, *const f32, *const f32, usize) -> c_int> = s.h.lib.get(b"ojas_sd_set_loras\0")?;
                if f(s.h.ptr, ptrs.as_ptr(), unet.as_ptr(), text.as_ptr(), loras.len()) != 0 {
                    bail!("{}", s.h.err());
                }
            }
            Ok(())
        }
    }

    struct SdText {
        sd: Arc<Sd>,
        tok: ojas_tokenize::clip::ClipTokenizer,
    }

    impl Text for SdText {
        fn encode(&self, prompt: &str) -> Result<Encoded> {
            let s = &self.sd;
            // CLIP-L pads with the end token, CLIP-G (SDXL's second encoder) with zero
            let mut ids = vec![];
            let mut weights = vec![];
            for pad in if s.towers() == 2 { vec![self.tok.end(), 0] } else { vec![self.tok.end()] } {
                for w in self.tok.prompt(prompt, pad)? {
                    for (i, wt) in w {
                        ids.push(i);
                        weights.push(wt);
                    }
                }
            }
            unsafe {
                let enc: Symbol<unsafe extern "C" fn(*const c_void, *const u32, *const f32, usize, *mut usize) -> i64> = s.h.lib.get(b"ojas_sd_encode\0")?;
                let mut tokens = 0usize;
                let n = enc(s.h.ptr, ids.as_ptr(), weights.as_ptr(), ids.len(), &mut tokens);
                ensure!(n >= 0, "{}", s.h.err());
                let mut rows = vec![0f32; n as usize];
                let pooled_len = s.vector_width.saturating_sub(1536);
                let mut pooled = vec![0f32; pooled_len];
                let take: Symbol<unsafe extern "C" fn(*const c_void, *mut f32, usize, *mut f32, usize) -> c_int> = s.h.lib.get(b"ojas_sd_take_text\0")?;
                if take(s.h.ptr, rows.as_mut_ptr(), rows.len(), pooled.as_mut_ptr(), pooled_len) != 0 {
                    bail!("{}", s.h.err());
                }
                Ok(Encoded { rows: tokens, width: s.context_width, data: rows, pooled: if pooled_len > 0 { Some(pooled) } else { None } })
            }
        }
    }

    struct SdVae(Arc<Sd>);

    impl VaeCodec for SdVae {
        fn info(&self) -> (usize, usize, usize) {
            (4, 8, 1)
        }
        fn decode(&self, latent: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>> {
            ensure!(frames == 1 && latent.len() == 4 * h * w, "a latent of {} values for 4x{h}x{w}", latent.len());
            let mut out = vec![0f32; 3 * h * w * 64];
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *const f32, usize, usize, *mut f32, usize) -> c_int> = self.0.h.lib.get(b"ojas_sd_decode\0")?;
                if f(self.0.h.ptr, latent.as_ptr(), h, w, out.as_mut_ptr(), out.len()) != 0 {
                    bail!("{}", self.0.h.err());
                }
            }
            Ok(out)
        }
        fn encode(&self, pixels: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>> {
            ensure!(frames == 1 && h % 8 == 0 && w % 8 == 0, "a picture of {h}x{w}");
            let mut out = vec![0f32; 4 * (h / 8) * (w / 8)];
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *const f32, usize, usize, *mut f32, usize) -> c_int> = self.0.h.lib.get(b"ojas_sd_encode_picture\0")?;
                if f(self.0.h.ptr, pixels.as_ptr(), h, w, out.as_mut_ptr(), out.len()) != 0 {
                    bail!("{}", self.0.h.err());
                }
            }
            Ok(out)
        }
    }

    // ---- text encoders, autoencoders, upscalers -------------------------------------------------

    struct FfiText {
        h: Handle,
        /// opened with `ojas_text_open_set` (or a CLIP target): the call that gives the pooled vector too
        set: bool,
    }

    impl FfiText {
        /// `ojas_text_encode_set` and the takes after it.
        fn encode_set(&self, l: &str, g: &str, t: &str) -> Result<Encoded> {
            let (l, g, t) = (CString::new(l)?, CString::new(g)?, CString::new(t)?);
            let (mut rows, mut width, mut attended, mut pooled_width) = (0usize, 0usize, 0usize, 0usize);
            unsafe {
                let enc: Symbol<unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *const c_char, *mut usize, *mut usize, *mut usize, *mut usize) -> i64> = self.h.lib.get(b"ojas_text_encode_set\0")?;
                let n = enc(self.h.ptr, l.as_ptr(), g.as_ptr(), t.as_ptr(), &mut rows, &mut width, &mut attended, &mut pooled_width);
                if n < 0 {
                    bail!("{}", self.h.err());
                }
                let mut data = vec![0f32; n as usize];
                let take: Symbol<unsafe extern "C" fn(*mut c_void, *mut f32, usize) -> c_int> = self.h.lib.get(b"ojas_text_take\0")?;
                if take(self.h.ptr, data.as_mut_ptr(), data.len()) != 0 {
                    bail!("{}", self.h.err());
                }
                let mut pooled = vec![0f32; pooled_width];
                if pooled_width > 0 {
                    let take: Symbol<unsafe extern "C" fn(*mut c_void, *mut f32, usize) -> c_int> = self.h.lib.get(b"ojas_text_take_pooled\0")?;
                    if take(self.h.ptr, pooled.as_mut_ptr(), pooled.len()) != 0 {
                        bail!("{}", self.h.err());
                    }
                }
                ensure!(width > 0 && data.len() == rows * width, "the encoder returned an odd shape");
                data.truncate(attended * width);
                Ok(Encoded { data, rows: attended, width, pooled: if pooled.is_empty() { None } else { Some(pooled) } })
            }
        }
    }

    impl Text for FfiText {
        fn encode_pictures(&self, prompt: &str, pictures: &[([usize; 3], Vec<f32>)]) -> Result<Encoded> {
            self.encode_with_pictures(prompt, pictures)
        }
        fn encode_parts(&self, clip_l: &str, clip_g: &str, t5xxl: &str) -> Result<Encoded> {
            if self.set {
                self.encode_set(clip_l, clip_g, t5xxl)
            } else {
                self.encode(if t5xxl.is_empty() { clip_l } else { t5xxl })
            }
        }
        fn encode(&self, prompt: &str) -> Result<Encoded> {
            if self.set {
                return self.encode_set(prompt, prompt, prompt);
            }
            let p = CString::new(prompt)?;
            let (mut rows, mut width, mut attended) = (0usize, 0usize, 0usize);
            unsafe {
                let enc: Symbol<unsafe extern "C" fn(*mut c_void, *const c_char, *mut usize, *mut usize, *mut usize) -> i64> = self.h.lib.get(b"ojas_text_encode\0")?;
                let n = enc(self.h.ptr, p.as_ptr(), &mut rows, &mut width, &mut attended);
                if n < 0 {
                    bail!("{}", self.h.err());
                }
                let mut data = vec![0f32; n as usize];
                let take: Symbol<unsafe extern "C" fn(*mut c_void, *mut f32, usize) -> c_int> = self.h.lib.get(b"ojas_text_take\0")?;
                if take(self.h.ptr, data.as_mut_ptr(), data.len()) != 0 {
                    bail!("{}", self.h.err());
                }
                ensure!(width > 0 && data.len() == rows * width, "the encoder returned an odd shape");
                data.truncate(attended * width);
                Ok(Encoded { data, rows: attended, width, pooled: None })
            }
        }
    }

    impl FfiText {
        fn encode_with_pictures(&self, prompt: &str, pictures: &[([usize; 3], Vec<f32>)]) -> Result<Encoded> {
            let p = CString::new(prompt)?;
            let grids: Vec<usize> = pictures.iter().flat_map(|(g, _)| g.iter().copied()).collect();
            let patches: Vec<f32> = pictures.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            let (mut rows, mut width, mut attended) = (0usize, 0usize, 0usize);
            unsafe {
                let enc: Symbol<unsafe extern "C" fn(*mut c_void, *const c_char, usize, *const f32, *const usize, *mut usize, *mut usize, *mut usize) -> i64> = self.h.lib.get(b"ojas_text_encode_pictures\0")?;
                let n = enc(self.h.ptr, p.as_ptr(), pictures.len(), patches.as_ptr(), grids.as_ptr(), &mut rows, &mut width, &mut attended);
                if n < 0 {
                    bail!("{}", self.h.err());
                }
                let mut data = vec![0f32; n as usize];
                let take: Symbol<unsafe extern "C" fn(*mut c_void, *mut f32, usize) -> c_int> = self.h.lib.get(b"ojas_text_take\0")?;
                if take(self.h.ptr, data.as_mut_ptr(), data.len()) != 0 {
                    bail!("{}", self.h.err());
                }
                ensure!(width > 0 && data.len() == rows * width, "the encoder returned an odd shape");
                data.truncate(attended * width);
                Ok(Encoded { data, rows: attended, width, pooled: None })
            }
        }
    }

    struct FfiVae {
        h: Handle,
        z: usize,
        scale: usize,
        ts: usize,
    }

    impl VaeCodec for FfiVae {
        fn info(&self) -> (usize, usize, usize) {
            (self.z, self.scale, self.ts)
        }
        fn decode(&self, latent: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>> {
            ensure!(latent.len() == self.z * frames * h * w, "the autoencoder has {} latent channels, got {} values for {frames}x{h}x{w}", self.z, latent.len());
            let of = 1 + self.ts * (frames - 1);
            let mut out = vec![0f32; 3 * of * h * self.scale * w * self.scale];
            unsafe {
                let dec: Symbol<unsafe extern "C" fn(*mut c_void, *const f32, usize, usize, usize, *mut f32, usize) -> c_int> = self.h.lib.get(b"ojas_vae_decode\0")?;
                if dec(self.h.ptr, latent.as_ptr(), frames, h, w, out.as_mut_ptr(), out.len()) != 0 {
                    bail!("{}", self.h.err());
                }
            }
            Ok(out)
        }
        fn encode(&self, pixels: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>> {
            ensure!(h % self.scale == 0 && w % self.scale == 0, "a picture of {h}x{w} for an autoencoder of scale {}", self.scale);
            ensure!((frames - 1) % self.ts.max(1) == 0, "{frames} frames for a time scale of {}", self.ts);
            let lf = (frames - 1) / self.ts.max(1) + 1;
            let mut out = vec![0f32; self.z * lf * (h / self.scale) * (w / self.scale)];
            unsafe {
                let enc: Symbol<unsafe extern "C" fn(*mut c_void, *const f32, usize, usize, usize, *const f32, *mut f32, usize) -> c_int> = self.h.lib.get(b"ojas_vae_encode\0")?;
                if enc(self.h.ptr, pixels.as_ptr(), frames, h, w, std::ptr::null(), out.as_mut_ptr(), out.len()) != 0 {
                    bail!("{}", self.h.err());
                }
            }
            Ok(out)
        }
    }

    struct FfiUpscaler {
        h: Handle,
        scale: usize,
    }

    impl Upscaler for FfiUpscaler {
        fn scale(&self) -> usize {
            self.scale
        }
        fn run(&self, pixels: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
            let mut out = vec![0f32; h * w * 3 * self.scale * self.scale];
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*mut c_void, *const f32, usize, usize, usize, usize, *mut f32, usize) -> c_int> = self.h.lib.get(b"ojas_upscaler_run\0")?;
                if f(self.h.ptr, pixels.as_ptr(), h, w, 0, 32, out.as_mut_ptr(), out.len()) != 0 {
                    bail!("{}", self.h.err());
                }
            }
            Ok(out)
        }
    }

    impl Ffi {
        fn sd(&self, path: &Path) -> Result<Arc<Sd>> {
            let mut open = self.sd_open.lock().unwrap();
            if let Some(s) = open.get(path) {
                return Ok(s.clone());
            }
            let p = cstr(path)?;
            let ptr = unsafe { self.lib.get::<Open2>(b"ojas_sd_open\0")?(p.as_ptr(), self.device) };
            ensure!(!ptr.is_null(), "{}", last_error(&self.lib));
            let h = Handle { lib: self.lib.clone(), ptr, closer: b"ojas_sd_close\0" };
            let mut info: CSdInfo = unsafe { std::mem::zeroed() };
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *mut CSdInfo) -> c_int> = self.lib.get(b"ojas_sd_info\0")?;
                if f(h.ptr, &mut info) != 0 {
                    bail!("{}", h.err());
                }
            }
            let sd = Arc::new(Sd { arch: name_of(&info.architecture), context_width: info.context_width, vector_width: info.vector_width, channels_in: info.channels_in, weight_bytes: info.weight_bytes.iter().sum(), controls: Mutex::new(HashMap::new()), h });
            open.insert(path.to_path_buf(), sd.clone());
            Ok(sd)
        }
    }

    impl Engine for Ffi {
        fn probe(&self, path: &Path) -> Result<String> {
            let p = cstr(path)?;
            let mut buf = vec![0u8; 256];
            let n = unsafe { self.lib.get::<unsafe extern "C" fn(*const c_char, *mut u8, usize) -> c_int>(b"ojas_probe_file\0")?(p.as_ptr(), buf.as_mut_ptr(), buf.len()) };
            ensure!(n >= 0, "{}", last_error(&self.lib));
            buf.truncate(n as usize);
            Ok(String::from_utf8_lossy(&buf).into_owned())
        }

        fn open_dit(&self, path: &Path) -> Result<Arc<dyn Dit>> {
            let p = cstr(path)?;
            let ptr = unsafe { self.lib.get::<Open2>(b"ojas_dit_open\0")?(p.as_ptr(), self.device) };
            if ptr.is_null() {
                // a Stable Diffusion checkpoint is opened by its own call
                let first = last_error(&self.lib);
                return match self.sd(path) {
                    Ok(sd) => Ok(Arc::new(SdDit(sd))),
                    Err(_) => bail!("{first}"),
                };
            }
            let h = Handle { lib: self.lib.clone(), ptr, closer: b"ojas_dit_close\0" };
            let mut c: CDitInfo = unsafe { std::mem::zeroed() };
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_void, *mut CDitInfo) -> c_int> = self.lib.get(b"ojas_dit_info\0")?;
                if f(h.ptr, &mut c) != 0 {
                    bail!("{}", h.err());
                }
            }
            let info = DitInfo { arch: name_of(&c.architecture), channels: c.channels, out_channels: c.out_channels, patch: c.patch, context_width: c.context_width, video: c.video != 0, pooled_width: c.pooled_width, guided: c.guided != 0, weight_bytes: c.weight_bytes };
            Ok(Arc::new(FfiDit { h, info }))
        }

        fn open_text(&self, path: &Path, target: &str) -> Result<Arc<dyn Text>> {
            if target == "sd" {
                let merges = self.clip_merges.clone().ok_or_else(|| anyhow!("the CLIP merges file is not set (--clip-merges, or OJAS_CLIP_MERGES)"))?;
                let tok = ojas_tokenize::clip::ClipTokenizer::open(&merges.to_string_lossy())?;
                return Ok(Arc::new(SdText { sd: self.sd(path)?, tok }));
            }
            // a CLIP file alone is an encoder of one file made as the sets are; a checkpoint that carries its encoders is told
            // from a T5 file by the library
            if matches!(target, "clip-l" | "clip-g") {
                return self.open_text_set(&[path.to_path_buf()], target);
            }
            let tok_list = self.token_list();
            let p = cstr(path)?;
            let t = CString::new(target)?;
            // the list the sets take: a checkpoint's text encoders may need CLIP's merges too
            let tok = match (&self.tokenizer_dir, tok_list.is_empty()) {
                (Some(_), false) if matches!(target, "flux1" | "sd3") => Some(CString::new(tok_list)?),
                (Some(d), _) => Some(cstr(d)?),
                _ => None,
            };
            let ptr = unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, c_int) -> *mut c_void> = self.lib.get(b"ojas_text_open\0")?;
                f(p.as_ptr(), tok.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()), t.as_ptr(), self.device)
            };
            ensure!(!ptr.is_null(), "{}", last_error(&self.lib));
            // the set call also serves a handle of one file, and a checkpoint's encoders come back as a set
            let set = matches!(target, "flux1" | "sd3") && unsafe { self.lib.get::<unsafe extern "C" fn()>(b"ojas_text_encode_set\0") }.is_ok();
            Ok(Arc::new(FfiText { h: Handle { lib: self.lib.clone(), ptr, closer: b"ojas_text_close\0" }, set }))
        }

        fn open_text_set(&self, paths: &[PathBuf], target: &str) -> Result<Arc<dyn Text>> {
            ensure!(matches!(target, "flux1" | "sd3" | "sdxl" | "clip-l" | "clip-g"), "a text encoder of several files for '{target}' is not run by the {} engine yet (flux, sd3 and sdxl are)", self.name());
            ensure!(unsafe { self.lib.get::<unsafe extern "C" fn()>(b"ojas_text_open_set\0") }.is_ok(), "the library ({}) has no ojas_text_open_set: text encoders of several files need interface 10", self.version);
            // CLIP's list of merges and the T5 SentencePiece model, from the tokenizer directory and the merges option
            let tok = CString::new(self.token_list())?;
            let files = paths.iter().map(|p| cstr(p)).collect::<Result<Vec<_>>>()?;
            let ptrs: Vec<*const c_char> = files.iter().map(|c| c.as_ptr()).collect();
            let recipe = CString::new(target)?;
            let ptr = unsafe {
                let f: Symbol<unsafe extern "C" fn(*const *const c_char, usize, *const c_char, *const c_char, c_int) -> *mut c_void> = self.lib.get(b"ojas_text_open_set\0")?;
                f(ptrs.as_ptr(), ptrs.len(), tok.as_ptr(), recipe.as_ptr(), self.device)
            };
            ensure!(!ptr.is_null(), "{}", last_error(&self.lib));
            Ok(Arc::new(FfiText { h: Handle { lib: self.lib.clone(), ptr, closer: b"ojas_text_close\0" }, set: true }))
        }

        fn open_vae(&self, path: &Path) -> Result<Arc<dyn VaeCodec>> {
            if self.probe(path).map_or(false, |k| k.starts_with("checkpoint")) {
                return Ok(Arc::new(SdVae(self.sd(path)?)));
            }
            let p = cstr(path)?;
            let ptr = unsafe {
                let f: Symbol<unsafe extern "C" fn(*const c_char, c_int, c_int) -> *mut c_void> = self.lib.get(b"ojas_vae_open\0")?;
                f(p.as_ptr(), self.device, 1)
            };
            ensure!(!ptr.is_null(), "{}", last_error(&self.lib));
            let h = Handle { lib: self.lib.clone(), ptr, closer: b"ojas_vae_close\0" };
            let (mut z, mut scale, mut ts, mut colours) = (0usize, 0usize, 0usize, 0usize);
            unsafe {
                let info: Symbol<unsafe extern "C" fn(*mut c_void, *mut usize, *mut usize, *mut usize, *mut usize) -> c_int> = self.lib.get(b"ojas_vae_info\0")?;
                if info(h.ptr, &mut z, &mut scale, &mut ts, &mut colours) != 0 {
                    bail!("{}", h.err());
                }
            }
            ensure!(colours == 3, "a {colours}-channel autoencoder output");
            Ok(Arc::new(FfiVae { h, z, scale, ts: ts.max(1) }))
        }

        fn open_upscaler(&self, path: &Path) -> Result<Arc<dyn Upscaler>> {
            let p = cstr(path)?;
            let ptr = unsafe { self.lib.get::<Open2>(b"ojas_upscaler_open\0")?(p.as_ptr(), self.device) };
            ensure!(!ptr.is_null(), "{}", last_error(&self.lib));
            let h = Handle { lib: self.lib.clone(), ptr, closer: b"ojas_upscaler_close\0" };
            let (mut scale, mut a, mut b, mut c, mut d, mut e) = (0usize, 0usize, 0usize, 0usize, 0usize, 0u64);
            unsafe {
                let f: Symbol<unsafe extern "C" fn(*mut c_void, *mut usize, *mut usize, *mut usize, *mut usize, *mut usize, *mut u64) -> c_int> = self.lib.get(b"ojas_upscaler_info\0")?;
                if f(h.ptr, &mut scale, &mut a, &mut b, &mut c, &mut d, &mut e) != 0 {
                    bail!("{}", h.err());
                }
            }
            Ok(Arc::new(FfiUpscaler { h, scale }))
        }

        fn name(&self) -> String {
            format!("ojas {}", self.version)
        }
    }
}

pub mod mock {
    use super::*;
    use anyhow::bail;

    /// Deterministic stand-ins: the transformer predicts a velocity that pulls the latent towards
    /// a value set by the context; the decoder maps channels to colours. For protocol and node tests.
    /// The family of a model file is read from its name (`zimage`, `flux2`, `krea2`, `qwen_image21`,
    /// `qwen_image`, `sd3`, `wan22`, `wan`, `sdxl`, `sd15`).
    pub struct Mock;

    const FAMILIES: &[(&str, &str, usize, usize, usize)] = &[
        // name in the file, architecture, channels, context width, out channels
        ("zimage", "zimage", 16, 2560, 16),
        ("z_image", "zimage", 16, 2560, 16),
        // the families the engine has beyond the first set (the context widths follow `text_width` below)
        ("hunyuanvideo1.5", "hunyuan_video15", 32, 3584, 32),
        ("hunyuan_video_t2v", "hunyuan_video", 16, 4096, 16),
        ("capybara", "hunyuan_video15", 32, 3584, 32),
        ("hidream", "hidream", 16, 4096, 16),
        ("anima", "anima", 16, 1024, 16),
        ("boogu", "boogu", 16, 4096, 16),
        ("ernie", "ernie", 128, 3072, 128),
        ("kandinsky5", "kandinsky5", 16, 3584, 16),
        ("lens", "lens", 128, 2880, 128),
        ("longcat", "longcat", 16, 3584, 16),
        ("moss_image", "moss", 128, 4096, 128),
        ("ming_image", "ming_image", 16, 3584, 16),
        ("newbie", "lumina2", 16, 3840, 16),
        ("chroma", "chroma", 16, 4096, 16),
        ("firered", "qwen_image", 16, 3584, 16),
        ("omnigen2", "omnigen2", 16, 3584, 16),
        ("pixeldit", "pixeldit", 3, 2304, 3),
        ("netayume", "lumina2", 16, 2304, 16),
        ("ltx-2", "ltxav", 128, 3840, 128),
        ("ltx-video", "ltxv", 128, 4096, 128),
        ("fill", "flux1", 33, 4096, 16),
        ("14b", "wan", 16, 4096, 16),
        ("flux2", "flux2", 128, 7680, 128),
        ("krea2", "krea2", 16, 2560, 16),
        ("qwen_image21", "qwen_image21", 64, 3584, 64),
        ("qwen_image", "qwen_image", 16, 3584, 16),
        ("sd3", "sd3", 16, 4096, 16),
        ("wan22", "wan", 48, 4096, 48),
        ("wan", "wan", 16, 4096, 16),
        ("sdxl", "sdxl", 4, 2048, 4),
        ("flux", "flux1", 16, 4096, 16),
        ("sd15", "sd15", 4, 768, 4),
    ];

    /// The file name in lower case, with the usual spellings of the same family made one.
    fn lname(path: &Path) -> String {
        let n = path.file_name().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        n.replace("flux-2", "flux2").replace("flux_2", "flux2").replace("sd_xl", "sdxl").replace("sd3.5", "sd3").replace("v1-5", "sd15").replace("wan2.2", "wan22").replace("wan2_2", "wan22")
    }

    /// The row width of a text encoder from its file name, for the encoders of the families above.
    fn text_width(n: &str) -> Option<usize> {
        const W: &[(&str, usize)] = &[("qwen_3_06b", 1024), ("qwen3vl_8b", 4096), ("qwen3vl_32b", 5120), ("ministral", 3072), ("gpt_oss", 2880), ("qwen3.5", 4096), ("qwen3.8", 5120), ("gemma_2_2b", 2304), ("gemma_3", 3840), ("ling_mini", 3584), ("netayume", 2304), ("t5xxl", 4096)];
        W.iter().find(|(k, _)| n.contains(k)).map(|(_, w)| *w)
    }

    fn family_of(path: &Path) -> (&'static str, usize, usize, usize) {
        let n = lname(path);
        for (key, arch, c, w, o) in FAMILIES {
            if n.contains(key) {
                return (arch, *c, *w, *o);
            }
        }
        ("zimage", 16, 2560, 16)
    }

    struct MockDit(DitInfo);
    struct MockText(usize);
    struct MockVae(usize, usize, usize);
    struct MockUp;

    impl Dit for MockDit {
        fn info(&self) -> DitInfo {
            self.0.clone()
        }
        fn takes_controls(&self) -> bool {
            true
        }
        fn step(&self, r: &StepReq) -> Result<Vec<f32>> {
            if r.context.len() % self.0.context_width.max(1) != 0 {
                bail!("a conditioning of {} values for rows of {}", r.context.len(), self.0.context_width);
            }
            let c = r.context.iter().take(64).sum::<f32>() / 64.0;
            let extra = r.guidance.unwrap_or(0.0) * 0.01 + r.refs.len() as f32 * 0.01 + r.controls.iter().map(|c| c.hint.iter().sum::<f32>() / c.hint.len().max(1) as f32 * c.strength * 0.01).sum::<f32>();
            Ok(r.latent.iter().map(|x| x - c.tanh() + extra).collect())
        }
        fn set_loras(&self, _: &[Lora]) -> Result<()> {
            Ok(())
        }
    }
    impl Text for MockText {
        fn encode(&self, prompt: &str) -> Result<Encoded> {
            let rows = 4;
            let width = self.0;
            let seed = prompt.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
            let data = (0..rows * width).map(|i| (((seed.wrapping_add(i as u32)).wrapping_mul(2654435761) >> 8) % 1000) as f32 / 1000.0 - 0.5).collect();
            Ok(Encoded { data, rows, width, pooled: None })
        }
    }
    impl VaeCodec for MockVae {
        fn info(&self) -> (usize, usize, usize) {
            (self.0, self.1, self.2)
        }
        fn decode(&self, latent: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>> {
            let (z, s, ts) = (self.0, self.1, self.2);
            let of = 1 + ts * (frames - 1);
            let (oh, ow) = (h * s, w * s);
            let mut out = vec![0f32; 3 * of * oh * ow];
            for c in 0..3 {
                for f in 0..of {
                    let lf = (f / ts).min(frames - 1);
                    for y in 0..oh {
                        for x in 0..ow {
                            out[((c * of + f) * oh + y) * ow + x] = latent[((c % z * frames + lf) * h + y / s) * w + x / s].tanh();
                        }
                    }
                }
            }
            Ok(out)
        }
        fn encode(&self, pixels: &[f32], frames: usize, h: usize, w: usize) -> Result<Vec<f32>> {
            let (z, s, ts) = (self.0, self.1, self.2);
            let lf = (frames - 1) / ts + 1;
            let (lh, lw) = (h / s, w / s);
            let mut out = vec![0f32; z * lf * lh * lw];
            for c in 0..z {
                for f in 0..lf {
                    for y in 0..lh {
                        for x in 0..lw {
                            out[((c * lf + f) * lh + y) * lw + x] = pixels[(((c % 3) * frames + f * ts) * h + y * s) * w + x * s];
                        }
                    }
                }
            }
            Ok(out)
        }
    }
    impl Upscaler for MockUp {
        fn scale(&self) -> usize {
            2
        }
        fn run(&self, p: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
            let mut out = vec![0f32; h * w * 12];
            for y in 0..h * 2 {
                for x in 0..w * 2 {
                    for c in 0..3 {
                        out[(y * w * 2 + x) * 3 + c] = p[((y / 2) * w + x / 2) * 3 + c];
                    }
                }
            }
            Ok(out)
        }
    }
    impl Engine for Mock {
        fn open_dit(&self, p: &Path) -> Result<Arc<dyn Dit>> {
            let (arch, c, w, o) = family_of(p);
            Ok(Arc::new(MockDit(DitInfo { arch: arch.into(), channels: c, out_channels: o, patch: 2, context_width: w, video: ["wan", "hunyuan_video", "hunyuan_video15", "ltxv", "ltxav"].contains(&arch), pooled_width: 0, guided: false, weight_bytes: 1 })))
        }
        fn open_text(&self, p: &Path, target: &str) -> Result<Arc<dyn Text>> {
            let n = lname(p);
            let width = if let Some(w) = text_width(&n) { w } else if target == "flux1" || target == "sd3" { 4096 } else if target.starts_with("flux2") || n.contains("flux2") { 7680 } else if target == "wan" { 4096 } else if target.starts_with("qwen-image") { 3584 } else if let Some(w) = text_width(&n) { w } else if n.contains("qwen_2") || n.contains("qwen_image") { 3584 } else if n.contains("umt5") { 4096 } else if n.contains("sdxl") { 2048 } else { 2560 };
            Ok(Arc::new(MockText(width)))
        }
        fn open_text_set(&self, paths: &[PathBuf], target: &str) -> Result<Arc<dyn Text>> {
            // the families that read T5 rows take 4096 wide; the rest follow the first file's name
            let n = lname(&paths[0]);
            let width = if let Some(w) = text_width(&n).or(if n.contains("qwen_2") { Some(3584) } else { None }) {
                w
            } else if ["flux", "sd3", "hunyuan", "hidream"].iter().any(|k| target.contains(k) || n.contains(k)) {
                4096
            } else {
                2560
            };
            Ok(Arc::new(MockText(width)))
        }
        fn is_stand_in(&self) -> bool {
            true
        }
        fn decode_audio(&self, _: &Path, lat: &Latent) -> Result<Audio> {
            // a tone whose pitch follows each latent frame's mean: 960 samples a frame at 24 kHz
            let per = lat.per();
            let mut data = vec![];
            for b in 0..lat.b {
                for t in 0..lat.t {
                    let m = (0..lat.c * lat.h).map(|k| lat.data[b * per + (k / lat.h * lat.t + t) * lat.h + k % lat.h]).sum::<f32>() / (lat.c * lat.h) as f32;
                    data.extend((0..960).map(|s| 0.1 * ((s as f32) * (0.05 + 0.02 * m.tanh())).sin()));
                }
            }
            Ok(Audio { data, b: lat.b, channels: 1, samples: lat.t * 960, rate: 24000 })
        }
        fn generate(&self, _: &Path, prompt: &str, max_tokens: usize) -> Result<String> {
            // a fixed rewrite, so that a graph that feeds the text on can be followed
            let words: Vec<&str> = prompt.split_whitespace().take(max_tokens.max(1)).collect();
            Ok(format!("A detailed scene of {}", words.join(" ")))
        }
        fn open_vae(&self, p: &Path) -> Result<Arc<dyn VaeCodec>> {
            let n = lname(p);
            Ok(Arc::new(if n.contains("flux2") || n.contains("small_decoder") {
                MockVae(128, 16, 1)
            } else if n.contains("hunyuanvideo15") || n.contains("hunyuanvideo1.5") {
                MockVae(32, 16, 4)
            } else if n.contains("hunyuan_video") {
                MockVae(16, 8, 4)
            } else if n.contains("ltx") {
                MockVae(128, 32, 8)
            } else if n.contains("wan22") || n.contains("wan2.2") {
                MockVae(48, 16, 4)
            } else if n.contains("wan") {
                MockVae(16, 8, 4)
            } else if n.contains("sdxl") || n.contains("sd15") {
                MockVae(4, 8, 1)
            } else {
                MockVae(16, 8, 1)
            }))
        }
        fn open_upscaler(&self, _: &Path) -> Result<Arc<dyn Upscaler>> {
            Ok(Arc::new(MockUp))
        }
        fn probe(&self, p: &Path) -> Result<String> {
            let n = lname(p);
            Ok(if n.contains("gemma") {
                "text_encoder:gemma".into()
            } else if n.contains("qwen_3") {
                "text_encoder:qwen3".into()
            } else if n.contains("qwen") {
                "text_encoder:qwen25vl".into()
            } else if n.contains("umt5") {
                "text_encoder:umt5".into()
            } else {
                "unknown".into()
            })
        }
        fn name(&self) -> String {
            "mock".into()
        }
    }
}
