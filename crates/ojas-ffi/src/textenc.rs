//! The text encoders through the C interface; `include/ojas.h` is the contract.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::textenc::TextEncoder;
use ojas_cuda::CudaGpu;
use ojas_diffusion::textenc::gemma::GemmaTokenizer;
use ojas_diffusion::textenc::{prompt, prompt_with_pictures, vision25, Picture, QwenTokenizer, Target, Tokenizer};
use ojas_tokenize::Unigram;

use crate::guard;

struct Loaded {
    encoder: TextEncoder,
    target: Target,
    qwen: Option<QwenTokenizer>,
    spiece: Option<Unigram>,
    gemma: Option<GemmaTokenizer>,
}

type Job = Box<dyn FnOnce(&LtxGpu, &mut Loaded) + Send>;

pub struct OjasText {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    /// the last prompt's features, until the caller takes them
    features: Vec<f32>,
}

impl OjasText {
    fn open(path: String, tokenizer: Option<String>, target: Target, device: usize) -> Result<OjasText> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas-text".into()).spawn(move || {
            let loaded = || -> Result<Loaded> {
                let encoder = TextEncoder::open(&path)?;
                ensure!(encoder.is_umt5() == target.is_t5() && encoder.is_gemma() == target.is_gemma(), "{} does not run on this encoder", target.name());
                if encoder.is_gemma() {
                    // the file carries its SentencePiece model
                    ensure!(target.runs_on(&encoder.shape()), "{} does not run on this encoder: it is not the stack that model is trained on", target.name());
                    let gemma = Some(encoder.gemma_spiece()?);
                    return Ok(Loaded { encoder, target, qwen: None, spiece: None, gemma });
                }
                ensure!(encoder.is_umt5() || target.runs_on(&encoder.shape()), "{} does not run on this encoder: it is not the stack that model is trained on", target.name());
                // a T5-XXL file has no SentencePiece model of its own: the tokenizer argument is
                // a `spiece.model` file then
                let spiece = if !encoder.is_umt5() {
                    None
                } else if encoder.has_spiece() {
                    Some(encoder.spiece()?)
                } else {
                    let path = tokenizer.as_deref().context("this T5 file has no SentencePiece model: pass spiece.model as the tokenizer")?;
                    Some(ojas_diffusion::textenc::weights::Weights::spiece_file(path)?)
                };
                let qwen = match spiece {
                    Some(_) => None,
                    None => Some(QwenTokenizer::open(&tokenizer.context("a Qwen encoder needs a tokenizer directory")?)?),
                };
                Ok(Loaded { encoder, target, qwen, spiece, gemma: None })
            };
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            match LtxGpu::for_wan(&mut gpu).and_then(|ltx| Ok((ltx, loaded()?))) {
                Ok((ltx, mut loaded)) => {
                    let _ = ready.send(Ok(()));
                    for job in inbox {
                        job(&ltx, &mut loaded);
                    }
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasText { jobs: Some(jobs), worker: Some(worker), features: Vec::new() })
    }

    /// `f` on the encoder's thread.
    fn call<R: Send + 'static>(&self, f: impl FnOnce(&LtxGpu, &mut Loaded) -> Result<R> + Send + 'static) -> Result<R> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |ltx, l| {
            let out = catch_unwind(AssertUnwindSafe(|| f(ltx, l))).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
            let _ = answer.send(out);
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
    }
}

impl Drop for OjasText {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// # Safety
/// `p` is null or came from [`ojas_text_open`] and was not closed.
unsafe fn handle<'a>(p: *mut OjasText) -> Result<&'a mut OjasText> {
    p.as_mut().ok_or_else(|| anyhow!("no encoder"))
}

/// # Safety
/// `p` is a NUL-terminated string.
unsafe fn text(p: *const c_char) -> Result<String> {
    ensure!(!p.is_null(), "a null string");
    Ok(CStr::from_ptr(p).to_str()?.to_string())
}

/// # Safety
/// `path` and `target` are NUL-terminated strings; `tokenizer_dir` is one or null.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_open(path: *const c_char, tokenizer_dir: *const c_char, target: *const c_char, device: c_int) -> *mut OjasText {
    guard(std::ptr::null_mut(), || {
        ensure!(device >= 0, "a device");
        let name = text(target)?;
        let target = Target::from_name(&name).with_context(|| format!("no target {name:?}"))?;
        let tokenizer = if tokenizer_dir.is_null() { None } else { Some(text(tokenizer_dir)?) };
        Ok(Box::into_raw(Box::new(OjasText::open(text(path)?, tokenizer, target, device as usize)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_close(p: *mut OjasText) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// Keeps the layers that fit `bytes` on the device (0 gives them all back); returns how
/// many, or -1.
///
/// # Safety
/// `p` is an open handle.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_hold(p: *mut OjasText, bytes: u64) -> i64 {
    guard(-1, || Ok(handle(p)?.call(move |ltx, l| ltx.hold_text_layers(&mut l.encoder, bytes))? as i64))
}

/// Encodes a prompt; returns the number of values, or -1. `attended` is the rows (the leading ones, or for a
/// left-padded Gemma 3 read the trailing ones)
/// that are not padding.
///
/// # Safety
/// `p` is an open handle, `prompt_text` a NUL-terminated string, the outputs writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_encode(p: *mut OjasText, prompt_text: *const c_char, rows: *mut usize, width: *mut usize, attended: *mut usize) -> i64 {
    guard(-1, || {
        ensure!(!rows.is_null() && !width.is_null() && !attended.is_null(), "a null output");
        let words = text(prompt_text)?;
        let h = handle(p)?;
        let (features, shape) = h.call(move |ltx, l| {
            let tokenizer = match (&l.spiece, &l.qwen, &l.gemma) {
                (Some(t), _, _) => Tokenizer::Umt5(t),
                (None, Some(t), _) => Tokenizer::Qwen(t),
                (None, None, Some(t)) => Tokenizer::Gemma(t),
                (None, None, None) => bail!("no tokenizer"),
            };
            let made = prompt(l.target, &tokenizer, &words)?;
            let (features, width) = ltx.encode_prompt(&l.encoder, l.target, &made)?;
            Ok((features, (made.rows, width, made.real.saturating_sub(made.from.max(made.start)).min(made.rows))))
        })?;
        h.features = features;
        (*rows, *width, *attended) = shape;
        Ok(h.features.len() as i64)
    })
}

/// Encodes a prompt with pictures (Qwen-Image-Edit): `patches` holds each picture's flattened patches one after the
/// other (`process_qwen2vl_images`: `t * h * w` rows of 1176 values) and `grids` its `[t, h, w]`, three numbers a
/// picture. Returns the number of values, or -1; the outputs are as for [`ojas_text_encode`].
///
/// # Safety
/// `p` is an open handle, `prompt_text` a NUL-terminated string, `grids` holds `3 * count` numbers and `patches` the
/// values they name, the outputs writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_encode_pictures(p: *mut OjasText, prompt_text: *const c_char, count: usize, patches: *const f32, grids: *const usize,
                                                   rows: *mut usize, width: *mut usize, attended: *mut usize) -> i64 {
    guard(-1, || {
        ensure!(!rows.is_null() && !width.is_null() && !attended.is_null() && (count == 0 || (!patches.is_null() && !grids.is_null())), "a null output");
        let words = text(prompt_text)?;
        let grids: Vec<[usize; 3]> = (0..count).map(|i| [*grids.add(3 * i), *grids.add(3 * i + 1), *grids.add(3 * i + 2)]).collect();
        let sizes: Vec<usize> = grids.iter().map(|g| g.iter().product::<usize>() * vision25::PATCH_VALUES).collect();
        let patches: Vec<f32> = std::slice::from_raw_parts(patches, sizes.iter().sum()).to_vec();
        let h = handle(p)?;
        let (features, shape) = h.call(move |ltx, l| {
            let Some(tokenizer) = &l.qwen else { bail!("no tokenizer") };
            ensure!(l.target.sectioned_positions(), "{} does not take pictures", l.target.name());
            let d = l.encoder.shape().d;
            let (mut at, mut tower) = (0, Vec::new());
            for (grid, size) in grids.iter().zip(&sizes) {
                let rows = ltx.encode_vision25(&l.encoder, &patches[at..at + size], *grid)?;
                tower.push((rows, *grid));
                at += size;
            }
            let rows_of: Vec<usize> = tower.iter().map(|(r, _)| r.len() / d).collect();
            let (made, places) = prompt_with_pictures(l.target, tokenizer, &words, &rows_of)?;
            // Qwen-Image reads one picture; the others are left unused
            let pictures: Vec<Picture> = tower.into_iter().zip(places).map(|((rows, grid), index)| Picture { index, rows, grid, deepstack: Vec::new() }).collect();
            let (features, width) = ltx.encode_prompt_pictures(&l.encoder, l.target, &made, &pictures)?;
            Ok((features, (made.rows, width, made.real.saturating_sub(made.from).min(made.rows))))
        })?;
        h.features = features;
        (*rows, *width, *attended) = shape;
        Ok(h.features.len() as i64)
    })
}

/// # Safety
/// `p` is an open handle and `out` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_take(p: *mut OjasText, out: *mut f32, len: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        if out.is_null() || len != h.features.len() {
            bail!("the features have {} values, asked for {len}", h.features.len());
        }
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&std::mem::take(&mut h.features));
        Ok(0)
    })
}
