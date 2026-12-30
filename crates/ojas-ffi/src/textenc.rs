//! The text encoders through the C interface; `include/ojas.h` is the contract.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_cuda::ltx::{LtxGpu, ProjectionFile};
use ojas_cuda::textenc::TextEncoder;
use ojas_cuda::textset::TextSet;
use ojas_diffusion::textenc::set::{Prompts, Recipe};
use ojas_cuda::CudaGpu;
use ojas_diffusion::textenc::gemma::GemmaTokenizer;
use ojas_diffusion::textenc::{prompt, prompt_with_pictures, vision25, Picture, QwenTokenizer, Target, Tokenizer};
use ojas_tokenize::Unigram;

use crate::guard;

/// What a handle holds: one encoder file, or a set of files made into one encoder.
struct Loaded {
    single: Option<Single>,
    set: Option<TextSet>,
}

impl Loaded {
    fn single(&mut self) -> Result<&mut Single> {
        self.single.as_mut().ok_or_else(|| anyhow!("this handle is an encoder of several files: use ojas_text_encode_set"))
    }
}

struct Single {
    encoder: TextEncoder,
    target: Target,
    qwen: Option<QwenTokenizer>,
    spiece: Option<Unigram>,
    gemma: Option<GemmaTokenizer>,
    /// LTX 2.3's feature projections: what `gemma3-all` returns is then their output
    projection: Option<ProjectionFile>,
}

type Job = Box<dyn FnOnce(&LtxGpu, &mut Loaded) + Send>;

pub struct OjasText {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    /// the last prompt's features, until the caller takes them
    features: Vec<f32>,
    /// the pooled vector of the last prompt of an encoder of several files
    pooled: Vec<f32>,
    is_set: bool,
}

impl OjasText {
    fn open(path: String, tokenizer: Option<String>, target: Target, device: usize) -> Result<OjasText> {
        OjasText::start(device, move |_| Ok(Loaded { single: Some(OjasText::open_single(path, tokenizer, target)?), set: None }))
    }

    /// Several files made into one encoder.
    fn open_set(paths: Vec<String>, tokenizer: Option<String>, recipe: Recipe, device: usize) -> Result<OjasText> {
        let mut t = OjasText::start(device, move |ltx| {
            let merges = tokenizer.as_deref().and_then(|t| locate(t, &["merges.txt", "bpe_simple_vocab_16e6.txt"]));
            let spiece = tokenizer.as_deref().and_then(|t| locate(t, &["spiece.model"]));
            let files: Vec<&str> = paths.iter().map(String::as_str).collect();
            Ok(Loaded { single: None, set: Some(TextSet::open(ltx, recipe, &files, merges.as_deref(), spiece.as_deref())?) })
        })?;
        t.is_set = true;
        Ok(t)
    }

    fn open_single(path: String, tokenizer: Option<String>, target: Target) -> Result<Single> {
        let encoder = TextEncoder::open(&path)?;
        ensure!(encoder.is_umt5() == target.is_t5() && encoder.is_gemma() == target.is_gemma(), "{} does not run on this encoder", target.name());
        if encoder.is_gemma() {
            // the file carries its SentencePiece model
            ensure!(target.runs_on(&encoder.shape()), "{} does not run on this encoder: it is not the stack that model is trained on", target.name());
            let gemma = Some(encoder.gemma_spiece()?);
            return Ok(Single { encoder, target, qwen: None, spiece: None, gemma, projection: None });
        }
        ensure!(encoder.is_umt5() || target.runs_on(&encoder.shape()), "{} does not run on this encoder: it is not the stack that model is trained on", target.name());
        // a T5-XXL file has no SentencePiece model of its own: the tokenizer argument is
        // a `spiece.model` file then
        let spiece = if !encoder.is_umt5() {
            None
        } else if encoder.has_spiece() {
            Some(encoder.spiece()?)
        } else {
            let given = tokenizer.as_deref().context("this T5 file has no SentencePiece model: pass spiece.model as the tokenizer")?;
            // the file itself, or a directory (or ':' list) that holds spiece.model
            let path = locate(given, &["spiece.model"]).unwrap_or_else(|| given.to_string());
            Some(ojas_diffusion::textenc::weights::Weights::spiece_file(&path)?)
        };
        let qwen = match spiece {
            Some(_) => None,
            None => Some(QwenTokenizer::open(&tokenizer.context("a Qwen encoder needs a tokenizer directory")?)?),
        };
        Ok(Single { encoder, target, qwen, spiece, gemma: None, projection: None })
    }

    /// The worker thread, with the card and what `load` makes of it.
    fn start(device: usize, load: impl FnOnce(&LtxGpu) -> Result<Loaded> + Send + 'static) -> Result<OjasText> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas-text".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            match LtxGpu::for_wan(&mut gpu).and_then(|ltx| Ok((load(&ltx)?, ltx))) {
                Ok((mut loaded, ltx)) => {
                    let _ = ready.send(Ok(()));
                    for job in inbox {
                        job(&ltx, &mut loaded);
                    }
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasText { jobs: Some(jobs), worker: Some(worker), features: Vec::new(), pooled: Vec::new(), is_set: false })
    }

    fn is_set(&self) -> bool {
        self.is_set
    }

    /// Runs the encoder of several files on `prompts`; the rows wait for [`ojas_text_take`], the pooled vector for
    /// [`ojas_text_take_pooled`]. `pooled_width` receives the pooled vector's length.
    unsafe fn encode_parts(&mut self, prompts: Prompts, rows: *mut usize, width: *mut usize, attended: *mut usize, pooled_width: Option<*mut usize>) -> Result<i64> {
        let owned = (prompts.l.to_string(), prompts.g.to_string(), prompts.t5.to_string());
        let out = self.call(move |ltx, l| {
            let set = l.set.as_mut().ok_or_else(|| anyhow!("this handle is an encoder of one file"))?;
            set.encode(ltx, &Prompts { l: &owned.0, g: &owned.1, t5: &owned.2 })
        })?;
        (*rows, *width, *attended) = (out.rows, out.width, out.attended);
        if let Some(w) = pooled_width {
            *w = out.pooled.len();
        }
        self.features = out.data;
        self.pooled = out.pooled;
        Ok(self.features.len() as i64)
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
        let tokenizer = if tokenizer_dir.is_null() { None } else { Some(text(tokenizer_dir)?) };
        // CLIP-L or bigG alone is an encoder of one file made as the sets are
        // as is a FLUX.1 or SD3 checkpoint that carries its encoders
        let path_text = text(path)?;
        let carries = matches!(name.as_str(), "flux1" | "sd3") && ojas_formats::safetensors::SafeIndex::open_file(&path_text).map_or(false, |f| f.names().any(|n| n.starts_with("text_encoders.")));
        if let Some(recipe) = Recipe::from_name(&name).filter(|r| carries || matches!(r, Recipe::ClipL | Recipe::ClipG)) {
            return Ok(Box::into_raw(Box::new(OjasText::open_set(vec![path_text], tokenizer, recipe, device as usize)?)));
        }
        let target = Target::from_name(&name).with_context(|| format!("no target {name:?}"))?;
        Ok(Box::into_raw(Box::new(OjasText::open(path_text, tokenizer, target, device as usize)?)))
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
    guard(-1, || {
        Ok(handle(p)?.call(move |ltx, l| match (&mut l.single, &mut l.set) {
            (Some(s), _) => ltx.hold_text_layers(&mut s.encoder, bytes),
            // the CLIP towers are small and stay on the card; the T5 stack is what the budget is for
            (None, Some(set)) => match &mut set.t5 {
                Some((encoder, _)) => ltx.hold_text_layers(encoder, bytes),
                None => Ok(0),
            },
            _ => bail!("an empty handle"),
        })? as i64)
    })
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
        if h.is_set() {
            // one prompt for every part, as the reference pipeline's CLIPTextEncode gives it
            return h.encode_parts(Prompts::same(&words), rows, width, attended, None);
        }
        let (features, shape) = h.call(move |ltx, l| {
            let l = l.single()?;
            let tokenizer = match (&l.spiece, &l.qwen, &l.gemma) {
                (Some(t), _, _) => Tokenizer::Umt5(t),
                (None, Some(t), _) => Tokenizer::Qwen(t),
                (None, None, Some(t)) => Tokenizer::Gemma(t),
                (None, None, None) => bail!("no tokenizer"),
            };
            let made = prompt(l.target, &tokenizer, &words)?;
            let (features, width) = ltx.encode_prompt(&l.encoder, l.target, &made)?;
            let attended = made.real.saturating_sub(made.from.max(made.start)).min(made.rows);
            if let (Target::Gemma3All, Some(projection)) = (l.target, &l.projection) {
                // LTX 2.3: the feature extractor over the rows the attention mask lets through (the trailing ones), as
                // The reference pipeline's LTXAVTEModel keeps them; the padding rows are not read further
                let d = l.encoder.shape().d;
                ensure!(width % d == 0 && attended > 0, "{} values a row, {attended} rows attended", width);
                let tail = &features[(made.rows - attended) * width..];
                let out = ltx.project_ltx(projection, tail, attended, width / d, d)?;
                return Ok((out, (attended, projection.widths.0 + projection.widths.1, attended)));
            }
            Ok((features, (made.rows, width, attended)))
        })?;
        h.features = features;
        (*rows, *width, *attended) = shape;
        Ok(h.features.len() as i64)
    })
}

/// Gives a `gemma3-all` encoder LTX 2.3's two feature projections, read from `path` (the one-file checkpoint, or a text
/// encoder file that holds `text_embedding_projection.*`): ojas_text_encode then returns the attended rows only,
/// `[rows][video + audio]` (4096 + 2048 for the released model), what the reference pipeline's text encoder hands the connectors.
///
/// # Safety
/// `p` is an open handle, `path` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_set_projection(p: *mut OjasText, path: *const c_char) -> c_int {
    guard(-1, || {
        let path = text(path)?;
        handle(p)?.call(move |_, l| {
            let l = l.single()?;
            ensure!(l.target == Target::Gemma3All, "feature projections belong to the gemma3-all target, not {}", l.target.name());
            let projection = ProjectionFile::open(&path)?;
            let d = l.encoder.shape().d;
            ensure!(projection.widths.2 % d == 0, "the projections read {} values, the encoder's states are {d} wide", projection.widths.2);
            l.projection = Some(projection);
            Ok(())
        })?;
        Ok(0)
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
            let l = l.single()?;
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

/// The file `names` (or one of them) points at in `spec`: a list of directories and files separated by `:`.
fn locate(spec: &str, names: &[&str]) -> Option<String> {
    spec.split(':').filter(|e| !e.is_empty()).find_map(|entry| {
        let path = std::path::Path::new(entry);
        if path.is_file() {
            // a file under another name counts if it has the extension of the one asked for (--clip-merges may be called anything)
            let ext = std::path::Path::new(names[0]).extension();
            return (path.file_name().and_then(|n| n.to_str()).is_some_and(|n| names.contains(&n)) || path.extension() == ext).then(|| entry.to_string());
        }
        names.iter().map(|n| path.join(n)).find(|p| p.is_file()).map(|p| p.to_string_lossy().into_owned())
    })
}

/// Opens several files as one text encoder: `recipe` is "flux1" (CLIP-L and T5-XXL), "sd3" (any of CLIP-L, CLIP-bigG
/// and T5-XXL) or "sdxl" (CLIP-L and bigG); the files may come in any order. `tokenizer_dir` names, separated by ':',
/// the directories or files that hold CLIP's `merges.txt` and, for a T5 file without a SentencePiece model, `spiece.model`.
///
/// # Safety
/// `paths` holds `count` NUL-terminated strings; `tokenizer_dir` and `recipe` are NUL-terminated strings, the first
/// of them may be null.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_open_set(paths: *const *const c_char, count: usize, tokenizer_dir: *const c_char, recipe: *const c_char, device: c_int) -> *mut OjasText {
    guard(std::ptr::null_mut(), || {
        ensure!(device >= 0 && !paths.is_null() && count > 0, "a device and files");
        let name = text(recipe)?;
        let recipe = Recipe::from_name(&name).with_context(|| format!("no encoder recipe {name:?}"))?;
        let tokenizer = if tokenizer_dir.is_null() { None } else { Some(text(tokenizer_dir)?) };
        let files = (0..count).map(|i| text(*paths.add(i))).collect::<Result<Vec<_>>>()?;
        Ok(Box::into_raw(Box::new(OjasText::open_set(files, tokenizer, recipe, device as usize)?)))
    })
}

/// Encodes a prompt for each part of an encoder opened with [`ojas_text_open_set`] (a null one is the empty prompt);
/// returns the number of values, or -1. The rows are what the model's transformer reads as its text (`rows * width`
/// values, for [`ojas_text_take`]); `pooled_width` is the length of the pooled vector it takes beside them, for
/// [`ojas_text_take_pooled`].
///
/// # Safety
/// `p` is an open handle, the prompts null or NUL-terminated strings, the outputs writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_encode_set(p: *mut OjasText, clip_l: *const c_char, clip_g: *const c_char, t5xxl: *const c_char, rows: *mut usize,
                                              width: *mut usize, attended: *mut usize, pooled_width: *mut usize) -> i64 {
    guard(-1, || {
        ensure!(!rows.is_null() && !width.is_null() && !attended.is_null() && !pooled_width.is_null(), "a null output");
        let part = |s: *const c_char| if s.is_null() { Ok(String::new()) } else { text(s) };
        let (l, g, t) = (part(clip_l)?, part(clip_g)?, part(t5xxl)?);
        let h = handle(p)?;
        if !h.is_set() {
            // an encoder of one file (a lone T5 file under "flux1" or "sd3"): its prompt is the T5 one, and it has no pooled vector
            *pooled_width = 0;
            return Ok(ojas_text_encode(p, if t5xxl.is_null() { clip_l } else { t5xxl }, rows, width, attended));
        }
        h.encode_parts(Prompts { l: &l, g: &g, t5: &t }, rows, width, attended, Some(pooled_width))
    })
}

/// The pooled vector of the last prompt, `len` values (what `ojas_text_encode_set` reported); an encoder with no pooled
/// vector, a single T5 file, has none.
///
/// # Safety
/// `p` is an open handle and `out` holds `len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_text_take_pooled(p: *mut OjasText, out: *mut f32, len: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        if out.is_null() || len != h.pooled.len() {
            bail!("the pooled vector has {} values, asked for {len}", h.pooled.len());
        }
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&std::mem::take(&mut h.pooled));
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use ojas_formats::safetensors::SafeTensors;

    use super::*;

    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        ojas_diffusion::rel_l2(got, want)
    }

    /// Flux.1's, SD3's, SDXL's and the single CLIP encoders through the C interface against the reference pipeline's own encode path,
    /// on the files `scripts/textenc_set_reference.py` writes (`OJAS_TE_SET_REF`).
    #[test]
    #[ignore = "needs a CUDA device and OJAS_TE_SET_REF"]
    fn sets_through_the_c_interface_match_comfyui() {
        let dir = std::env::var("OJAS_TE_SET_REF").expect("OJAS_TE_SET_REF");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
        let golden = SafeTensors::open(&format!("{dir}/golden.safetensors")).unwrap();
        let tokenizer = CString::new(dir.clone()).unwrap();
        let mut open: std::collections::HashMap<String, *mut OjasText> = Default::default();
        let mut wrong = Vec::new();
        for case in &cases {
            let name = case["case"].as_str().unwrap();
            let recipe = case["recipe"].as_str().unwrap();
            let files: Vec<CString> = case["files"].as_array().unwrap().iter().map(|f| CString::new(format!("{dir}/{}.safetensors", f.as_str().unwrap())).unwrap()).collect();
            let key = format!("{recipe}:{}", case["files"]);
            let handle = *open.entry(key).or_insert_with(|| unsafe {
                let name = CString::new(recipe).unwrap();
                let h = if files.len() == 1 && recipe.starts_with("clip-") {
                    // a single CLIP file goes through ojas_text_open
                    ojas_text_open(files[0].as_ptr(), tokenizer.as_ptr(), name.as_ptr(), 0)
                } else {
                    let paths: Vec<*const c_char> = files.iter().rev().map(|f| f.as_ptr()).collect();
                    ojas_text_open_set(paths.as_ptr(), paths.len(), tokenizer.as_ptr(), name.as_ptr(), 0)
                };
                assert!(!h.is_null(), "opening {recipe}");
                h
            });
            let p = &case["prompts"];
            let part = |k: &str| CString::new(p[k].as_str().unwrap()).unwrap();
            let (l, g, t) = (part("l"), part("g"), part("t5"));
            let (mut rows, mut width, mut attended, mut pooled_width) = (0usize, 0usize, 0usize, 0usize);
            let n = unsafe { ojas_text_encode_set(handle, l.as_ptr(), g.as_ptr(), t.as_ptr(), &mut rows, &mut width, &mut attended, &mut pooled_width) };
            assert!(n >= 0, "{name}: encode failed");
            let mut data = vec![0f32; n as usize];
            let mut pooled = vec![0f32; pooled_width];
            unsafe {
                assert_eq!(ojas_text_take(handle, data.as_mut_ptr(), data.len()), 0);
                assert_eq!(ojas_text_take_pooled(handle, pooled.as_mut_ptr(), pooled.len()), 0);
            }
            let shape: Vec<usize> = case["rows"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            assert_eq!((rows, width, attended), (shape[0], shape[1], shape[0]), "{name}");
            assert_eq!(pooled_width, case["pooled"].as_u64().unwrap() as usize, "{name}");
            let (r, q) = (rel_l2(&data, &golden.f32(&format!("{name}.rows")).unwrap()), rel_l2(&pooled, &golden.f32(&format!("{name}.pooled")).unwrap()));
            eprintln!("{name}: rows rel-L2 {r:.2e}, pooled {q:.2e}");
            if r > 2e-2 || q > 2e-2 {
                wrong.push(format!("{name}: rows {r}, pooled {q}"));
            }
        }
        for (_, h) in open {
            unsafe { ojas_text_close(h) };
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
