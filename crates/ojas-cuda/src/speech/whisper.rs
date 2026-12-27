//! A whole Whisper model on CUDA: the log-mel frontend, the convolution stem, the encoder
//! (`CudaSpeechEncoder`'s blocks), the decoder with its caches, and the vocabulary logits.
//! The host passes in PCM and reads back the logits of each step; no model arithmetic runs
//! on it.
//!
//! A window goes through the card as one chain of launches with no host round trip:
//! samples, STFT and mel filters, normalisation, convolution 1 and 2 (as products over
//! gathered patches), positions, the encoder blocks, and the cross-attention keys and
//! values of every decoder layer (held in f16 for the whole window). A decoder step is
//! recorded once as a CUDA graph; the token, its position and the number of encoded frames
//! are read from device memory, so one graph serves every step of every window.
//!
//! `set_context_step` runs the encoder over only the frames the audio needs (rounded up to
//! whole seconds) with the positions cut to that length, instead of the 30 s the model was
//! trained on; the default is the full window.

use super::{CudaSpeechEncoder, Norm, Rows};
use crate::kernels::attn_bidir::mma_span_tiles;
use crate::qwen35::{bytes_f32, blocks, f32_bytes, read_f32_tensor, u32s_bytes, Lin, Repr};
use crate::{CuBuf, Recorded};
use anyhow::{bail, ensure, Context, Result};
use ojas_cpu::whisper_decode::{SpeechModel, WhisperMeta};
use ojas_core::KernelRuntime;
use ojas_formats::gguf::Gguf;
use std::cell::{Cell, RefCell};
use std::time::Instant;

const N_FFT: usize = 400;
const N_FREQ: usize = N_FFT / 2 + 1;
const HOP: usize = 160;
const WINDOW_FRAMES: usize = 3000;
const WINDOW_SAMPLES: usize = WINDOW_FRAMES * HOP;
/// Key chunks of 96 the cross attention is split into.
const XSPLIT: usize = 16;

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect()
}

struct DecLayer {
    attn_norm: Norm,
    qkv: Lin,
    qkv_b: CuBuf,
    out: Lin,
    out_b: CuBuf,
    x_norm: Norm,
    xq: Lin,
    xq_b: CuBuf,
    xk: Lin,
    xv: Lin,
    xv_b: CuBuf,
    xo: Lin,
    xo_b: CuBuf,
    mlp_norm: Norm,
    up: Lin,
    up_b: CuBuf,
    down: Lin,
    down_b: CuBuf,
    /// Self-attention cache, `[n_text_ctx, d]` f16.
    kc: CuBuf,
    vc: CuBuf,
    /// Cross-attention keys and values of the window, `[frames, d]` f16.
    xkc: CuBuf,
    xvc: CuBuf,
    /// the step's matrices in 8 bits a weight (rows: qkv, out, xq, xo, up, down), when used
    q8: Option<[Q8; 6]>,
    /// the cross keys and values as one 8-bit matrix, and its bias (zeros, then the values')
    xkv8: Option<(Q8, CuBuf)>,
}

/// One-token buffers of the decode step.
struct Step {
    /// token, position, encoded frames
    ctl: CuBuf,
    x: CuBuf,
    h: CuBuf,
    qkv: CuBuf,
    q: CuBuf,
    ao: CuBuf,
    tmp: CuBuf,
    ffn: CuBuf,
    logits: CuBuf,
    /// (token, log-probability) of each greedy pick, at ctl[3]
    out: CuBuf,
    /// the cross attention's chunks
    part: CuBuf,
}

/// f16 rows between the matmuls.
struct Rows16 {
    /// LayerNorm outputs, `[frames, d]`; the stem's first patches
    h: CuBuf,
    /// MLP hidden rows `[frames, ffn]`; the stem's first convolution output
    ffn: CuBuf,
}

/// A weight in 8 bits a row: `[n, k]` int8 and one f32 scale per row.
struct Q8 {
    w: CuBuf,
    s: CuBuf,
    n: usize,
    k: usize,
}

struct Q8Block {
    qkv: Q8,
    out: Q8,
    up: Q8,
    down: Q8,
}

/// Int8 rows between the matmuls, and their scales.
struct Rows8 {
    h: CuBuf,
    hs: CuBuf,
    f: CuBuf,
    fs: CuBuf,
}

/// What a window of silence leaves in the first encoder layers, so a short clip runs those
/// layers over only its own rows while the rest of the window keeps its silent keys, values
/// and residual rows; the later layers run over the whole window.
struct Pad {
    /// layers run over the clip's rows alone
    layers: usize,
    /// keys and values of those layers for the window, `[layers * 2][frames + 64][d]` f16:
    /// the working copy a clip overwrites from the top, and the silent original
    kvw: CuBuf,
    kvs: CuBuf,
    /// the residual rows and the last product at the end of those layers, for silence, `[frames, d]` f32
    sx: CuBuf,
    sh: CuBuf,
    /// attention spans and tiles of a clip's rows over every key
    tiles: CuBuf,
    span: CuBuf,
    n_tiles: Cell<usize>,
    /// the row count the spans were made for
    span_w: Cell<usize>,
    /// rows of `kvw` that no longer hold silence start below this
    kv_dirty: Cell<usize>,
    /// the clip's encoder, recorded, by rows
    graphs: RefCell<std::collections::HashMap<usize, Recorded>>,
}

/// The audio staging and mel buffers of the frontend.
struct Front {
    pcm: CuBuf,
    mel: CuBuf,
    mx: CuBuf,
}

pub struct CudaWhisper {
    enc: CudaSpeechEncoder,
    meta: WhisperMeta,
    d: usize,
    n_head: usize,
    n_mel: usize,
    ffn: usize,
    hann: CuBuf,
    cos_t: CuBuf,
    sin_t: CuBuf,
    filters: CuBuf,
    conv1: Lin,
    conv1_b: CuBuf,
    conv2: Lin,
    conv2_b: CuBuf,
    enc_pos: CuBuf,
    emb: CuBuf,
    dec_pos: CuBuf,
    layers: Vec<DecLayer>,
    dec_norm: Norm,
    front: RefCell<Front>,
    r16: Rows16,
    /// The frames the attention spans were last made for.
    span_m: Cell<usize>,
    /// The whole encoder of a full window, recorded.
    enc_graph: RefCell<Option<Recorded>>,
    zero_bias: CuBuf,
    /// The encoder's matmuls in 8 bits (the default; `OJAS_STT_F16=1` keeps f16 ones): weights, and the row buffers.
    q8: Option<(Vec<Q8Block>, Rows8)>,
    st: RefCell<Step>,
    graph: RefCell<Option<Recorded>>,
    /// Four steps, each feeding the greedy pick of the one before.
    graph4: RefCell<Option<Recorded>>,
    verify_graphs: RefCell<std::collections::HashMap<usize, Recorded>>,
    /// Encoded frames of the current window.
    frames: Cell<usize>,
    /// 0: the full window; else the encoder's context is the audio rounded up to this many seconds.
    ctx_step: Cell<usize>,
    /// Short clips encode only their own rows over the silence's keys and values.
    pad: RefCell<Option<Pad>>,
    /// the output matrix in 8 bits, with the decoder's layers
    head8: Option<Q8>,
    pad_on: bool,
    /// `OJAS_STT_PREFETCH=1`: the decode step's matmuls ask the L2 for the next matrix (no measurable gain, off by default).
    no_prefetch: bool,
    /// attention sums: "" (Q in f16, P V summed in f16 a tile at a time), "x1" (f32), "hh" (Q K^T in f16 too), "q2" (Q split in two f16 halves)
    att: String,
    /// log-mel maximum the silent window is encoded with
    pad_level: f32,
    /// encoder layers a short clip runs over its own rows only
    pad_layers: usize,
    /// the next step is a prompt token before the last: no logits are made
    skip_head: Cell<bool>,
    /// the prompt in one pass, by its length, recorded
    prefill_graphs: RefCell<std::collections::HashMap<usize, Recorded>>,
    /// Audio streamed in so far: (samples on the card, mel frames done, in use).
    stream: Cell<(usize, usize, bool)>,
}

impl CudaWhisper {
    pub fn load(ordinal: usize, g: &mut Gguf) -> Result<CudaWhisper> {
        ensure!(g.arch() == "whisper", "CudaWhisper needs arch=whisper (got {})", g.arch());
        // the file is read from front to back: let a cold disk stream while the first tensors are made
        ojas_formats::flat::read_ahead_file(std::path::Path::new(&g.path));
        // Activations rounded to f16 into the tensor cores with f32 sums, as the reference runs
        // its half-precision model; `OJAS_CUDA_GEMM=split` keeps the f32 value of each activation.
        let gemm = if std::env::var("OJAS_CUDA_GEMM").is_ok() { crate::qwen35::GemmMode::from_env() } else { crate::qwen35::GemmMode::Fast };
        // 8-bit matmuls in the encoder unless `OJAS_STT_F16` asks for f16 ones
        let int8 = !ojas_core::config::flag("OJAS_STT_F16");
        let mut enc = CudaSpeechEncoder::load_with(ordinal, g, gemm, true, !int8)?;
        enc.gpu.ensure_family("whisper").context("compiling CUDA family whisper")?;
        // a thread waiting on the card sleeps; the card does the work, the CPU has none
        if !ojas_core::config::flag("OJAS_STT_SPIN") && !enc.gpu.set_blocking_sync() {
            tracing::debug!(target: "cuda:whisper", "the driver kept spin-waiting");
        }
        let gpu = &enc.gpu;
        let mu = |g: &Gguf, k: &str| g.meta_u32(&format!("whisper.{k}")).unwrap_or(0) as usize;
        let tok = |g: &Gguf, k: &str| g.meta_u32(&format!("whisper.token.{k}")).unwrap_or(0);
        let (d, n_head, n_dec, n_mel) = (enc.d, enc.n_head, mu(g, "decoder_layers"), mu(g, "num_mel_bins"));
        let (vocab, n_text) = (mu(g, "vocab_size"), mu(g, "max_target_positions"));
        let ffn = enc.ffn;
        let hd = d / n_head;
        ensure!(n_dec > 0 && n_mel > 0 && vocab > 0 && n_text > 0, "whisper: incomplete decoder metadata");
        ensure!(hd <= 64 && hd % 8 == 0, "whisper: head width {hd} is not supported by the decoder attention kernel (at most 64)");
        ensure!(n_text <= 1536 && enc.frames <= 1536, "whisper: contexts of {n_text} tokens / {} frames exceed the attention kernel", enc.frames);
        ensure!(ffn >= 2 * d && enc.frames * ffn.max(d) >= WINDOW_FRAMES * 3 * n_mel.max(1) / 2, "whisper: encoder buffers too small for the stem");
        ensure!(3 * d <= ffn.max(d) && 6 * n_mel <= ffn.max(d), "whisper: stem patches do not fit the encoder scratch");
        let meta = WhisperMeta {
            sot: tok(g, "sot"), eot: tok(g, "eot"), lang_en: tok(g, "lang_en"), transcribe: tok(g, "transcribe"),
            no_timestamps: tok(g, "no_timestamps"), ts_begin: tok(g, "ts_begin"), vocab, n_text_ctx: n_text,
        };
        let up = |v: &[f32]| -> Result<CuBuf> { gpu.upload_bytes(&f32_bytes(v)) };
        let vf = |g: &mut Gguf, name: &str, n: usize| -> Result<Vec<f32>> {
            let v = read_f32_tensor(g, name)?;
            ensure!(v.len() == n, "{name} has {} values, expected {n}", v.len());
            Ok(v)
        };
        let lin = |g: &mut Gguf, names: &[String], k: usize| -> Result<Lin> {
            let mut w = Vec::new();
            for name in names { w.extend(read_f32_tensor(g, name)?); }
            Lin::f16(gpu, &f16_bytes(&w), w.len() / k, k)
        };
        let norm = |g: &mut Gguf, name: &str| -> Result<Norm> {
            Ok(Norm { w: up(&vf(g, &format!("{name}.weight"), d)?)?, b: up(&vf(g, &format!("{name}.bias"), d)?)? })
        };
        // frontend tables: the hann window, the DFT as [n][freq] products, the mel filters
        let hann: Vec<f32> = (0..N_FFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()) as f32).collect();
        let mut cos_t = vec![0f32; N_FFT * N_FREQ];
        let mut sin_t = vec![0f32; N_FFT * N_FREQ];
        for n in 0..N_FFT {
            for k in 0..N_FREQ {
                let a = 2.0 * std::f64::consts::PI * ((k * n) % N_FFT) as f64 / N_FFT as f64;
                cos_t[n * N_FREQ + k] = a.cos() as f32;
                sin_t[n * N_FREQ + k] = a.sin() as f32;
            }
        }
        let filters = vf(g, "mel_filters", n_mel * N_FREQ)?;
        // conv weights [oc][ic][3] regrouped to [oc][3][ic] to meet the patch layout
        let regroup = |w: &[f32], oc: usize, ic: usize| -> Vec<f32> {
            let mut o = vec![0f32; w.len()];
            for c in 0..oc { for i in 0..ic { for kk in 0..3 { o[(c * 3 + kk) * ic + i] = w[(c * ic + i) * 3 + kk]; } } }
            o
        };
        let c1 = regroup(&vf(g, "enc.conv1.weight", d * n_mel * 3)?, d, n_mel);
        let c2 = regroup(&vf(g, "enc.conv2.weight", d * d * 3)?, d, d);
        let conv1 = Lin::f16(gpu, &f16_bytes(&c1), d, 3 * n_mel)?;
        let conv2 = Lin::f16(gpu, &f16_bytes(&c2), d, 3 * d)?;
        let (conv1_b, conv2_b) = (up(&vf(g, "enc.conv1.bias", d)?)?, up(&vf(g, "enc.conv2.bias", d)?)?);
        let enc_pos = up(&vf(g, "enc.pos", enc.frames * d)?)?;
        let quant = |g: &mut Gguf, names: &[String], k: usize| -> Result<Q8> {
            let (q, sc) = crate::model_pack::q8_weights(g, names, k)?;
            let n = sc.len();
            Ok(Q8 { w: gpu.upload_bytes(&q)?, s: gpu.upload_bytes(&f32_bytes(&sc))?, n, k })
        };
        let dec8 = int8 && d <= 1280 && !ojas_core::config::flag("OJAS_STT_DEC16");
        let emb_f = vf(g, "dec.tok_embd", vocab * d)?;
        let cross8 = int8 && !ojas_core::config::flag("OJAS_STT_CROSS16");
        let head8 = if !dec8 { None } else if g.tensors.contains_key("dec.tok_embd#q8") {
            Some(quant(g, &["dec.tok_embd".to_string()], d)?)
        } else {
            let (q, sc) = crate::model_pack::q8_rows(&emb_f, d);
            Some(Q8 { w: gpu.upload_bytes(&q)?, s: gpu.upload_bytes(&f32_bytes(&sc))?, n: vocab, k: d })
        };
        let emb = gpu.upload_bytes(&f16_bytes(&emb_f))?;
        drop(emb_f);
        let dec_pos = up(&vf(g, "dec.pos", n_text * d)?)?;
        let mut layers = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            let p = |t: &str| format!("dec.{i}.{t}");
            let mut qkv_b = vf(g, &p("attn_q.bias"), d)?;
            qkv_b.resize(2 * d, 0.0);
            qkv_b.extend(vf(g, &p("attn_v.bias"), d)?);
            let cache = || gpu.alloc_bytes(n_text * d * 2);
            layers.push(DecLayer {
                attn_norm: norm(g, &p("attn_ln"))?,
                qkv: lin(g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")], d)?,
                qkv_b: up(&qkv_b)?,
                out: lin(g, &[p("attn_o.weight")], d)?,
                out_b: up(&vf(g, &p("attn_o.bias"), d)?)?,
                x_norm: norm(g, &p("xattn_ln"))?,
                xq: lin(g, &[p("xattn_q.weight")], d)?,
                xq_b: up(&vf(g, &p("xattn_q.bias"), d)?)?,
                xk: lin(g, &[p("xattn_k.weight")], d)?,
                xv: lin(g, &[p("xattn_v.weight")], d)?,
                xv_b: up(&vf(g, &p("xattn_v.bias"), d)?)?,
                xo: lin(g, &[p("xattn_o.weight")], d)?,
                xo_b: up(&vf(g, &p("xattn_o.bias"), d)?)?,
                mlp_norm: norm(g, &p("mlp_ln"))?,
                up: lin(g, &[p("fc1.weight")], d)?,
                up_b: up(&vf(g, &p("fc1.bias"), ffn)?)?,
                down: lin(g, &[p("fc2.weight")], ffn)?,
                down_b: up(&vf(g, &p("fc2.bias"), d)?)?,
                q8: if dec8 { Some([
                    quant(g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")], d)?, quant(g, &[p("attn_o.weight")], d)?,
                    quant(g, &[p("xattn_q.weight")], d)?, quant(g, &[p("xattn_o.weight")], d)?,
                    quant(g, &[p("fc1.weight")], d)?, quant(g, &[p("fc2.weight")], ffn)?]) } else { None },
                xkv8: if cross8 {
                    let mut b = vec![0f32; d];
                    b.extend(vf(g, &p("xattn_v.bias"), d)?);
                    Some((quant(g, &[p("xattn_k.weight"), p("xattn_v.weight")], d)?, up(&b)?))
                } else { None },
                kc: cache()?, vc: cache()?,
                xkc: gpu.alloc_bytes(enc.frames * d * 2)?, xvc: gpu.alloc_bytes(enc.frames * d * 2)?,
            });
        }
        let dec_norm = norm(g, "dec_ln")?;
        let f = |n: usize| gpu.alloc_bytes(n * 4);
        let st = Step {
            ctl: gpu.alloc_bytes(64)?, x: f(8 * d)?, h: f(8 * d)?, qkv: f(24 * d)?, q: f(8 * d)?, ao: f(8 * d)?,
            tmp: f(d)?, ffn: f(8 * ffn)?, logits: f(8 * vocab)?, out: f(2 * (n_text + 8))?, part: f(8 * n_head * XSPLIT * (hd + 2))?,
        };
        let zero_bias = gpu.alloc_bytes(ffn.max(d) * 4)?;
        let r16 = Rows16 { h: gpu.alloc_bytes(enc.frames * d * 2)?, ffn: gpu.alloc_bytes(enc.frames * ffn * 2)? };
        let q8 = if int8 {
            let mut bl = Vec::with_capacity(enc.layers());
            for i in 0..enc.layers() {
                let p = |t: &str| format!("enc.{i}.{t}");
                bl.push(Q8Block {
                    qkv: quant(g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")], d)?,
                    out: quant(g, &[p("attn_o.weight")], d)?,
                    up: quant(g, &[p("fc1.weight")], d)?,
                    down: quant(g, &[p("fc2.weight")], ffn)?,
                });
            }
            let rows8 = Rows8 { h: gpu.alloc_bytes(enc.frames * d)?, hs: gpu.alloc_bytes(enc.frames * 4)?,
                f: gpu.alloc_bytes(enc.frames * ffn)?, fs: gpu.alloc_bytes(enc.frames * 4)? };
            Some((bl, rows8))
        } else { None };
        let front = Front { pcm: f(WINDOW_SAMPLES)?, mel: f(WINDOW_FRAMES * n_mel)?, mx: f(4)? };
        let (hann, cos_t, sin_t, filters) = (up(&hann)?, up(&cos_t)?, up(&sin_t)?, up(&filters)?);
        gpu.sync()?;
        let step = ojas_core::config::var("OJAS_STT_CONTEXT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        Ok(CudaWhisper {
            enc, meta, d, n_head, n_mel, ffn, hann, cos_t, sin_t, filters, conv1, conv1_b, conv2, conv2_b, enc_pos,
            emb, dec_pos, layers, dec_norm, front: RefCell::new(front), r16, span_m: Cell::new(0), enc_graph: RefCell::new(None), zero_bias, q8, st: RefCell::new(st),
            graph: RefCell::new(None), graph4: RefCell::new(None), verify_graphs: RefCell::new(Default::default()), frames: Cell::new(0), pad: RefCell::new(None), head8, skip_head: Cell::new(false), prefill_graphs: RefCell::new(Default::default()),
            pad_layers: ojas_core::config::var("OJAS_STT_PADLAYERS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32),
            att: ojas_core::config::var("OJAS_STT_ATT").unwrap_or_default(),
            pad_on: int8 && ojas_core::config::flag("OJAS_STT_PAD"), no_prefetch: !ojas_core::config::flag("OJAS_STT_PREFETCH"),
            pad_level: ojas_core::config::var("OJAS_STT_PADLEVEL").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.5), ctx_step: Cell::new(step), stream: Cell::new((0, 0, false)),
        })
    }

    /// Wait for everything queued on the card.
    pub fn sync(&self) -> Result<()> { self.enc.gpu.sync() }

    /// Encode only the frames the audio needs, rounded up to `seconds` (0: the full 30 s
    /// window the model was trained on, which is the default).
    pub fn set_context_step(&self, seconds: usize) { self.ctx_step.set(seconds); }

    /// Device memory the model holds, bytes: weights, caches and workspace.
    pub fn vram_bytes(&self) -> usize {
        let (f, d, ffn, e) = (self.enc.frames, self.d, self.ffn, &self.enc);
        let (n_mel, vocab, n_text) = (self.n_mel, self.meta.vocab, self.meta.n_text_ctx);
        let wbytes = if self.q8.is_some() { 1 } else { 2 };
        let enc_w = e.layers() * (4 * d * d + 2 * d * ffn) * wbytes
            + self.q8.as_ref().map_or(0, |_| e.layers() * (3 * d + d + ffn + d) * 4);
        let dec_w = self.layers.len() * (8 * d * d + 2 * d * ffn) * 2 + vocab * d * 2;
        let stem_w = (3 * n_mel * d + 3 * d * d) * 2;
        let small = (e.layers() + self.layers.len()) * 14 * d * 4 + (f + n_text) * d * 4;
        let tables = (2 * N_FFT * N_FREQ + n_mel * N_FREQ + N_FFT) * 4;
        // residual rows, attention output, queries (f32); keys and values and the stem patches (f16)
        let rows = 3 * f * d * 4 + 2 * (f + 64) * d * 2 + f * 3 * d + e.span_bytes();
        let r16 = f * d * 2 + f * ffn * 2;
        let r8 = if self.q8.is_some() { f * d + f * ffn + 8 * f } else { 0 };
        let front = WINDOW_SAMPLES * 4 + WINDOW_FRAMES * n_mel * 4;
        let caches = self.layers.len() * (2 * n_text * d * 2 + 2 * f * d * 2);
        let step = (8 * d + ffn + vocab + 2 * n_text) * 4 + ffn.max(d) * 4;
        enc_w + dec_w + stem_w + small + tables + rows + r16 + r8 + front + caches + step
    }

    fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        self.enc.k(name, bufs, consts, grid, block)
    }

    /// The normalised log-mel of `pcm` (at most 30 s) as the card computes it, `[3000, n_mel]`
    /// frame-major: the frontend alone, for comparison with the host's.
    pub fn log_mel(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        let n_mel = self.n_mel;
        let n = pcm.len().min(WINDOW_SAMPLES);
        ensure!(n > 0, "a window needs samples");
        let have = (n + N_FFT / 2).div_ceil(HOP).min(WINDOW_FRAMES);
        let fr = &mut *self.front.borrow_mut();
        self.enc.gpu.write_bytes(&mut fr.pcm, 0, &f32_bytes(&pcm[..n]))?;
        self.k("wh_mel_frames", &[(&fr.pcm, 0), (&self.hann, 0), (&self.cos_t, 0), (&self.sin_t, 0), (&self.filters, 0), (&fr.mel, 0)],
            &[n as u32, n_mel as u32, 0, have as u32], [have as u32, 1, 1], [256, 1, 1])?;
        let mut raw = vec![0u8; have * n_mel * 4];
        self.enc.gpu.read_bytes(&fr.mel, 0, &mut raw)?;
        let mut mel = bytes_f32(&raw);
        mel.resize(WINDOW_FRAMES * n_mel, -10.0);
        let mx = mel.iter().cloned().fold(f32::MIN, f32::max);
        for v in mel.iter_mut() { *v = (v.max(mx - 8.0) + 4.0) / 4.0; }
        Ok(mel)
    }

    /// The window's mel, stem and encoder on the card, then the decoder's cross keys and values.
    fn encode_pcm(&self, pcm: &[f32]) -> Result<()> {
        let n_mel = self.n_mel;
        let n = pcm.len().min(WINDOW_SAMPLES);
        ensure!(n > 0, "a window needs samples");
        // mel frames of the encoder's input: 3000 for the full window, whole seconds otherwise
        let t = if self.ctx_step.get() > 0 { (n.div_ceil(HOP) + 1).div_ceil(100 * self.ctx_step.get()).max(1) * 100 * self.ctx_step.get() } else { WINDOW_FRAMES }.min(WINDOW_FRAMES);
        let m = t / 2;
        // frames with any signal under them; the rest are the silence value
        let have = (n + N_FFT / 2).div_ceil(HOP).min(t);
        let fr = &mut *self.front.borrow_mut();
        // what `feed` already put on the card is not sent or computed again
        let (sent, done, live) = self.stream.replace((0, 0, false));
        let (sent, done) = if live && sent <= n && done <= have { (sent, done) } else { (0, 0) };
        self.enc.gpu.write_bytes(&mut fr.pcm, sent * 4, &f32_bytes(&pcm[sent..n]))?;
        let el = |c: usize| [blocks(c, 256), 1, 1];
        if have > done {
            self.k("wh_mel_frames", &[(&fr.pcm, 0), (&self.hann, 0), (&self.cos_t, 0), (&self.sin_t, 0), (&self.filters, 0), (&fr.mel, 0)],
                &[n as u32, n_mel as u32, done as u32, (have - done) as u32], [(have - done) as u32, 1, 1], [256, 1, 1])?;
        }
        self.k("wh_mel_max", &[(&fr.mel, 0), (&fr.mx, 0)], &[(have * n_mel) as u32], [1, 1, 1], [1024, 1, 1])?;
        let trace = ojas_core::config::flag("OJAS_STT_TRACE");
        let mut t0 = Instant::now();
        let mut lap = |what: &str| {
            if trace { let _ = self.enc.gpu.sync(); eprintln!("  stt {what}: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3); t0 = Instant::now(); }
        };
        lap("mel");
        let m_full = WINDOW_FRAMES / 2;
        let pad_w = if self.pad_on && self.ctx_step.get() == 0 && !trace { Some((have.div_ceil(2) + 2).div_ceil(64) * 64).filter(|w| *w + 64 <= m_full) } else { None };
        if let Some(w) = pad_w { return self.encode_short(fr, w, have); }
        // convolution 1's input: patches of three normalised frames
        self.k("wh_mel_patch_h", &[(&fr.mel, 0), (&fr.mx, 0), (&self.r16.h, 0)], &[n_mel as u32, have as u32, t as u32], el(t * 3 * n_mel), [256, 1, 1])?;
        let r = &mut *self.enc.rows.borrow_mut();
        if self.span_m.get() != m * 4096 + m { self.set_span(r, m, m)?; self.span_m.set(m * 4096 + m); }
        let r: &Rows = r;
        // the full window is the same launches every time: recorded once, replayed
        let graphed = t == WINDOW_FRAMES && !trace && !self.enc.profile.on() && std::env::var("OJAS_CUDA_GRAPH").map_or(true, |v| v != "0");
        if graphed {
            let mut g = self.enc_graph.borrow_mut();
            if g.is_none() {
                let rec = self.enc.gpu.capture(&mut |_| self.encoder_body(r, t, m, &mut |_| {}))?;
                *g = Some(rec.context("CUDA graph capture produced no graph")?);
            }
            self.enc.gpu.replay(g.as_ref().expect("recorded"))?;
        } else {
            self.encoder_body(r, t, m, &mut lap)?;
            if trace { self.enc.profile.report(&self.enc.gpu, &format!("whisper encoder, {m} frames")); }
        }
        self.frames.set(m);
        Ok(())
    }

    /// Copy rows `lo..hi` of every slab (`slab` rows of `row` halves) of `src` into `dst`.
    fn restore(&self, dst: &CuBuf, src: &CuBuf, slabs: usize, slab: usize, row: usize, lo: usize, hi: usize) -> Result<()> {
        if hi <= lo || slabs == 0 { return Ok(()); }
        self.k("wh_restore", &[(dst, 0), (src, 0)], &[slab as u32, row as u32, lo as u32, hi as u32], [blocks((hi - lo) * row / 8, 256).min(256), slabs as u32, 1], [256, 1, 1])
    }

    /// The spans and tiles of `m` query rows over `nk` keys, into `tiles` and `span`; the tile count.
    fn make_spans(&self, tiles: &mut CuBuf, span: &mut CuBuf, m: usize, nk: usize) -> Result<usize> {
        let sp = [0u32, nk as u32].repeat(m);
        self.enc.gpu.write_bytes(span, 0, &u32s_bytes(&sp))?;
        let t = mma_span_tiles(&[m], &sp);
        self.enc.gpu.write_bytes(tiles, 0, &u32s_bytes(&t))?;
        Ok(t.len() / 4)
    }

    /// The silent window through the first `pad_layers` layers, once.
    fn build_pad(&self, fr: &mut Front, r: &mut Rows) -> Result<Pad> {
        let gpu = &self.enc.gpu;
        let (f, d, l) = (self.enc.frames, self.d, self.pad_layers.min(self.enc.layers()));
        let slab = (f + 64) * d * 2;
        let pad = Pad {
            layers: l,
            kvw: gpu.alloc_bytes((l * 2 * slab).max(16))?, kvs: gpu.alloc_bytes((l * 2 * slab).max(16))?,
            sx: gpu.alloc_bytes(f * d * 4)?, sh: gpu.alloc_bytes(f * d * 4)?,
            tiles: gpu.alloc_bytes(4 * 4 * (f / crate::kernels::attn_bidir::MMA_SPAN_BQ as usize + f))?, span: gpu.alloc_bytes(f * 8)?,
            n_tiles: Cell::new(0), span_w: Cell::new(0), kv_dirty: Cell::new(0), graphs: RefCell::new(Default::default()),
        };
        gpu.write_bytes(&mut fr.mx, 0, &self.pad_level.to_le_bytes())?;
        let (t, m) = (WINDOW_FRAMES, WINDOW_FRAMES / 2);
        self.k("wh_mel_patch_h", &[(&fr.mel, 0), (&fr.mx, 0), (&self.r16.h, 0)], &[self.n_mel as u32, 0, t as u32], [blocks(t * 3 * self.n_mel, 256), 1, 1], [256, 1, 1])?;
        if self.span_m.get() != m * 4096 + m { self.set_span(r, m, m)?; self.span_m.set(m * 4096 + m); }
        self.stem(r, t, m)?;
        self.blocks8(r, m, m, Some(&pad.kvw), 0..l, None, false)?;
        self.restore(&pad.kvs, &pad.kvw, l * 2, f + 64, d, 0, f)?;
        self.restore(&pad.sx, &r.x, 1, f, 2 * d, 0, f)?;
        self.restore(&pad.sh, &r.h, 1, f, 2 * d, 0, f)?;
        gpu.sync()?;
        Ok(pad)
    }

    /// A clip of at most `w` encoder rows (`have` mel frames): the first layers compute only those rows.
    fn encode_short(&self, fr: &mut Front, w: usize, have: usize) -> Result<()> {
        let n_mel = self.n_mel;
        let mut rb = self.enc.rows.borrow_mut();
        let mut pb = self.pad.borrow_mut();
        if pb.is_none() {
            // the silent window is encoded with the level it assumes, then this clip's own max is put back
            let p = self.build_pad(fr, &mut rb)?;
            *pb = Some(p);
            self.k("wh_mel_max", &[(&fr.mel, 0), (&fr.mx, 0)], &[(have * n_mel) as u32], [1, 1, 1], [1024, 1, 1])?;
        }
        let (f, d) = (self.enc.frames, self.d);
        let t = 2 * w + 1;
        self.k("wh_mel_patch_h", &[(&fr.mel, 0), (&fr.mx, 0), (&self.r16.h, 0)], &[n_mel as u32, have as u32, t as u32], [blocks(t * 3 * n_mel, 256), 1, 1], [256, 1, 1])?;
        if self.span_m.get() != f * 4096 + f { self.set_span(&mut rb, f, f)?; self.span_m.set(f * 4096 + f); }
        let pad = pb.as_mut().expect("built");
        // rows a clip left behind go back to silence
        self.restore(&pad.kvw, &pad.kvs, pad.layers * 2, f + 64, d, w, pad.kv_dirty.get())?;
        pad.kv_dirty.set(w);
        if pad.span_w.get() != w {
            let n = self.make_spans(&mut pad.tiles, &mut pad.span, w, f)?;
            pad.n_tiles.set(n);
            pad.span_w.set(w);
        }
        let (r, pad): (&Rows, &Pad) = (&rb, pad);
        let mut g = pad.graphs.borrow_mut();
        if !g.contains_key(&w) {
            let rec = self.enc.gpu.capture(&mut |_| {
                self.stem(r, t, w)?;
                self.blocks8(r, w, f, Some(&pad.kvw), 0..pad.layers, Some((&pad.tiles, &pad.span, pad.n_tiles.get())), false)?;
                self.restore(&r.x, &pad.sx, 1, f, 2 * d, w, f)?;
                self.restore(&r.h, &pad.sh, 1, f, 2 * d, w, f)?;
                self.blocks8(r, f, f, None, pad.layers..self.enc.layers(), None, true)?;
                self.cross_keys(f)
            })?;
            g.insert(w, rec.context("CUDA graph capture produced no graph")?);
        }
        self.enc.gpu.replay(&g[&w])?;
        self.frames.set(f);
        Ok(())
    }

    /// `outs = x · Wᵀ (+ bias)` over f16 rows, the epilogue being the entry's.
    fn gemm(&self, entry: &str, x: &CuBuf, w: &Lin, outs: [&CuBuf; 3], bias: Option<&CuBuf>, rows: usize) -> Result<()> {
        let Repr::F16(wb) = &w.w else { bail!("the weights are held in f16") };
        let b = bias.unwrap_or(outs[0]);
        self.enc.gpu.dispatch_profiled(&self.enc.profile, entry,
            &[(x, 0), (wb, 0), (outs[0], 0), (outs[1], 0), (outs[2], 0), (b, 0)],
            &[w.k as u32, w.n as u32, rows as u32, bias.is_some() as u32],
            [blocks(w.n, 128), blocks(rows, 128), 1], [256, 1, 1])
            .with_context(|| format!("launching {entry}"))
    }

    /// The encoder blocks and final LayerNorm over the `m` frames in `r.x`, on f16 rows with
    /// f32 sums; the f16 result is left in `rows16.h`.
    fn blocks16(&self, r: &Rows, m: usize) -> Result<()> {
        let e = &self.enc;
        let (d, n_head, ffn) = (e.d, e.n_head, e.ffn);
        let (hd, d32, m32) = (d / n_head, d as u32, m as u32);
        let (h16, f16b) = (&self.r16.h, &self.r16.ffn);
        let scale = 1.0 / (hd as f32).sqrt();
        let ln = |src: &CuBuf, n: &Norm| self.k("wh_ln_h", &[(src, 0), (src, 0), (&n.w, 0), (&n.b, 0), (h16, 0)], &[d32, 1e-5f32.to_bits(), 0], [m32, 1, 1], [256, 1, 1]);
        for b in &e.blocks {
            ln(&r.x, &b.attn_norm)?;
            self.gemm("wh_gemm_qkv", h16, &b.qkv, [&r.q, &r.kh, &r.vh], Some(&b.qkv_b), m)?;
            match &r.tiles {
                Some(tiles) => self.k(&format!("attention_m_mma_span_{hd}"), &[(&r.q, 0), (&r.kh, 0), (&r.vh, 0), (&r.h, 0), (tiles, 0), (&r.span, 0)],
                    &[hd as u32, d32, m32, 1, scale.to_bits(), n_head as u32, m32], [r.n_tiles as u32, n_head as u32, 1], [128, 1, 1])?,
                None => self.k("attention_m_bidir_span", &[(&r.q, 0), (&r.kh, 0), (&r.vh, 0), (&r.h, 0), (&r.span, 0)],
                    &[hd as u32, d32, m32, 1, scale.to_bits(), n_head as u32], [(m * n_head) as u32, 1, 1], [256, 1, 1])?,
            }
            let Repr::F16(ow) = &b.out.w else { bail!("the weights are held in f16") };
            self.k("gemm_mm_f16_bias", &[(&r.h, 0), (ow, 0), (&r.x, 0), (&b.out_b, 0)], &[d32, d32, 1, m32], [blocks(d, 128), blocks(m, 128), 1], [256, 1, 1])?;
            ln(&r.x, &b.mlp_norm)?;
            self.gemm("wh_gemm_gelu_h", h16, &b.up, [f16b, f16b, f16b], Some(&b.up_b), m)?;
            self.gemm("wh_gemm_resid", f16b, &b.down, [&r.x, &r.x, &r.x], Some(&b.down_b), m)?;
        }
        let _ = ffn;
        ln(&r.x, &e.post_norm)
    }

    /// Every frame attends to every frame: the spans and tiles of the attention kernel for `m` of them.
    fn set_span(&self, r: &mut Rows, m: usize, nk: usize) -> Result<()> {
        let span = [0u32, nk as u32].repeat(m);
        self.enc.gpu.write_bytes(&mut r.span, 0, &u32s_bytes(&span))?;
        if let Some(tiles) = r.tiles.as_mut() {
            let t = mma_span_tiles(&[m], &span);
            r.n_tiles = t.len() / 4;
            self.enc.gpu.write_bytes(tiles, 0, &u32s_bytes(&t))?;
        }
        Ok(())
    }

    /// `outs = x · Wᵀ + bias` over int8 rows with a scale each.
    fn gemm8(&self, entry: &str, x: &CuBuf, xs: &CuBuf, w: &Q8, outs: [(&CuBuf, u64); 3], bias: &CuBuf, rows: usize) -> Result<()> {
        // row tiles: 96 for the 1280-wide products (see the kernel), 128 for the wide ones
        let bm = if entry == "wh_gemm8_f32" || entry == "wh_gemm8_qkv" { 96 } else { 128 };
        let mi = 2;
        self.enc.gpu.dispatch_profiled(&self.enc.profile, entry,
            &[(x, 0), (&w.w, 0), (xs, 0), (&w.s, 0), outs[0], outs[1], outs[2], (bias, 0)],
            &[w.k as u32, w.n as u32, rows as u32, w.k as u32, w.k as u32],
            [blocks(w.n, 128), blocks(rows, bm), 1], [bm as u32 * 4 / mi, 1, 1])
            .with_context(|| format!("launching {entry}"))
    }

    /// [`Self::blocks16`] with the four matmuls of a block on int8 rows and weights: rows are
    /// quantised as they leave the LayerNorm and the attention (a scale a row), sums are int32.
    fn blocks8(&self, r: &Rows, m: usize, nk: usize, kv: Option<&CuBuf>, layers: std::ops::Range<usize>,
        att: Option<(&CuBuf, &CuBuf, usize)>, last: bool) -> Result<()> {
        let e = &self.enc;
        let (d, n_head, ffn) = (e.d, e.n_head, e.ffn);
        let (hd, d32, m32) = (d / n_head, d as u32, m as u32);
        let (qb, r8) = self.q8.as_ref().expect("int8 weights");
        let f16b = &self.r16.ffn;
        let scale = 1.0 / (hd as f32).sqrt();
        // x + (the last product) -> LayerNorm -> int8 rows; the first of all has nothing to add
        let warp_rows = d <= 1280 && d % 4 == 0 && ffn <= 5120 && ffn % 8 == 0;
        let ln = |n: &Norm, add: bool| if warp_rows {
            self.k("wh_ln_qw", &[(&r.x, 0), (&r.h, 0), (&n.w, 0), (&n.b, 0), (&r8.h, 0), (&r8.hs, 0)],
                &[d32, 1e-5f32.to_bits(), add as u32, m32], [blocks(m, 8), 1, 1], [256, 1, 1])
        } else {
            self.k("wh_ln_q", &[(&r.x, 0), (&r.h, 0), (&n.w, 0), (&n.b, 0), (&r8.h, 0), (&r8.hs, 0)],
                &[d32, 1e-5f32.to_bits(), add as u32], [m32, 1, 1], [256, 1, 1])
        };
        for (i, (b, q)) in e.blocks.iter().zip(qb).enumerate().skip(layers.start).take(layers.len()) {
            ln(&b.attn_norm, i > 0)?;
            // keys and values: the shared scratch, or this layer's slabs of the silence-backed buffer
            let slab = ((self.enc.frames + 64) * d * 2) as u64;
            let (kb, ko, vb, vo) = match kv { Some(b) => (b, 2 * i as u64 * slab, b, (2 * i as u64 + 1) * slab), None => (&r.kh, 0, &r.vh, 0) };
            self.gemm8("wh_gemm8_qkv", &r8.h, &r8.hs, &q.qkv, [(&r.q, 0), (kb, ko), (vb, vo)], &b.qkv_b, m)?;
            let att = att.or_else(|| r.tiles.as_ref().map(|t| (t, &r.span, r.n_tiles)));
            let aname = match (hd, self.att.as_str()) { (64, "q2") => "attention_m_mma_span_64".to_string(), (64, "x1") => "attention_m_mma_span_64_x1".to_string(),
                (64, "pv64") => "attention_m_mma_span_64_x1pv".to_string(), (64, "hh") => "attention_m_mma_span_64_x1hh".to_string(), (64, _) => "attention_m_mma_span_64_x1pv32".to_string(), _ => format!("attention_m_mma_span_{hd}") };
            match att {
                Some((tiles, span, n_tiles)) => self.k(&aname, &[(&r.q, 0), (kb, ko), (vb, vo), (&r.h, 0), (tiles, 0), (span, 0)],
                    &[hd as u32, d32, nk as u32, 1, scale.to_bits(), n_head as u32, m32], [n_tiles as u32, n_head as u32, 1], [128, 1, 1])?,
                None => self.k("attention_m_bidir_span", &[(&r.q, 0), (kb, ko), (vb, vo), (&r.h, 0), (&r.span, 0)],
                    &[hd as u32, d32, nk as u32, 1, scale.to_bits(), n_head as u32], [(m * n_head) as u32, 1, 1], [256, 1, 1])?,
            }
            if warp_rows { self.k("wh_quant_fw", &[(&r.h, 0), (&r8.h, 0), (&r8.hs, 0)], &[d32, m32], [blocks(m, 8), 1, 1], [256, 1, 1])?; }
            else { self.k("wh_quant_f", &[(&r.h, 0), (&r8.h, 0), (&r8.hs, 0)], &[d32], [m32, 1, 1], [256, 1, 1])?; }
            // the products land in r.h, which the next LayerNorm adds to x
            self.gemm8("wh_gemm8_f32", &r8.h, &r8.hs, &q.out, [(&r.h, 0); 3], &b.out_b, m)?;
            ln(&b.mlp_norm, true)?;
            self.gemm8("wh_gemm8_gelu_h", &r8.h, &r8.hs, &q.up, [(f16b, 0); 3], &b.up_b, m)?;
            if warp_rows { self.k("wh_quant_hw", &[(f16b, 0), (&r8.f, 0), (&r8.fs, 0)], &[ffn as u32, m32], [blocks(m, 8), 1, 1], [256, 1, 1])?; }
            else { self.k("wh_quant_h", &[(f16b, 0), (&r8.f, 0), (&r8.fs, 0)], &[ffn as u32], [m32, 1, 1], [256, 1, 1])?; }
            self.gemm8("wh_gemm8_f32", &r8.f, &r8.fs, &q.down, [(&r.h, 0); 3], &b.down_b, m)?;
        }
        if !last { return Ok(()); }
        self.k("wh_ln_h", &[(&r.x, 0), (&r.h, 0), (&e.post_norm.w, 0), (&e.post_norm.b, 0), (&self.r16.h, 0)], &[d32, 1e-5f32.to_bits(), 1], [m32, 1, 1], [256, 1, 1])
    }

    /// The two convolutions and the positions: `m` rows of residual in `r.x` from the first
    /// convolution's `t` input patches in `r16.h`.
    fn stem(&self, r: &Rows, t: usize, m: usize) -> Result<()> {
        let d = self.d;
        let f16b = &self.r16.ffn;
        self.gemm("wh_gemm_gelu_h", &self.r16.h, &self.conv1, [f16b, f16b, f16b], Some(&self.conv1_b), t)?;
        // convolution 2, stride 2, GELU and the positions in its epilogue
        self.k("wh_patch_s2_h", &[(f16b, 0), (&r.qkv, 0)], &[d as u32, t as u32, m as u32], [blocks(m * 3 * d, 256), 1, 1], [256, 1, 1])?;
        self.gemm("wh_gemm_pos", &r.qkv, &self.conv2, [&r.x, &self.enc_pos, &r.x], Some(&self.conv2_b), m)
    }

    /// The decoder layers' cross-attention keys and values of the `m` encoded rows in `r16.h`,
    /// straight into their f16 caches.
    fn cross_keys(&self, m: usize) -> Result<()> {
        if let (Some((_, r8)), true) = (self.q8.as_ref(), self.layers.iter().all(|l| l.xkv8.is_some())) {
            // the rows in 8 bits once, then one product a layer into both of its caches
            self.k("wh_quant_h", &[(&self.r16.h, 0), (&r8.h, 0), (&r8.hs, 0)], &[self.d as u32], [m as u32, 1, 1], [256, 1, 1])?;
            for l in &self.layers {
                let (w, b) = l.xkv8.as_ref().expect("checked");
                self.gemm8("wh_gemm8_kv", &r8.h, &r8.hs, w, [(&l.xkc, 0), (&l.xkc, 0), (&l.xvc, 0)], b, m)?;
            }
            return Ok(());
        }
        for l in &self.layers {
            self.gemm("wh_gemm_h", &self.r16.h, &l.xk, [&l.xkc, &l.xkc, &l.xkc], None, m)?;
            self.gemm("wh_gemm_h", &self.r16.h, &l.xv, [&l.xvc, &l.xvc, &l.xvc], Some(&l.xv_b), m)?;
        }
        Ok(())
    }

    /// The stem, the blocks and the decoder's cross keys and values, from the first convolution's
    /// input patches in `r16.h`.
    fn encoder_body(&self, r: &Rows, t: usize, m: usize, lap: &mut dyn FnMut(&str)) -> Result<()> {
        self.stem(r, t, m)?;
        lap("stem");
        if self.q8.is_some() { self.blocks8(r, m, m, None, 0..self.enc.layers(), None, true)?; } else { self.blocks16(r, m)?; }
        lap("blocks");
        self.cross_keys(m)?;
        lap("cross keys");
        Ok(())
    }

    /// The launches of one decoder step.
    fn step_body(&self, s: &Step) -> Result<()> {
        let (d, hd) = (self.d as u32, (self.d / self.n_head) as u32);
        let el = |c: usize| [blocks(c, 256), 1, 1];
        let scale = 1.0 / (hd as f32).sqrt();
        let gemv = |x: &CuBuf, w: &Lin, y: &CuBuf| -> Result<()> {
            let Repr::F16(wb) = &w.w else { bail!("decoder weights are held in f16") };
            self.k("gemv_m_f16", &[(x, 0), (wb, 0), (y, 0)], &[w.k as u32, w.n as u32, 1], [blocks(w.n, 8), 1, 1], [256, 1, 1])
        };
        let ln = |src: &CuBuf, n: &Norm| self.enc.layernorm(src, &s.h, n, 1);
        self.k("wh_embed", &[(&s.ctl, 0), (&self.emb, 0), (&self.dec_pos, 0), (&s.x, 0)], &[d], el(d as usize), [256, 1, 1])?;
        // 8-bit weights: a warp a row, the bias, the residual add and the GELU in the epilogue; `next` is the matrix the
        // following launch reads, which the blocks ask the L2 for while they work
        let gv8 = |entry: &str, x: &CuBuf, w: &Q8, b: &CuBuf, y: &CuBuf, ln: Option<&Norm>, next: Option<&Q8>| -> Result<()> {
            let (lw, lb) = ln.map_or((&self.zero_bias, &self.zero_bias), |n| (&n.w, &n.b));
            let (pf, pfn) = match next { Some(n) if !self.no_prefetch => (&n.w, (n.n * n.k).min(8 << 20) as u32), _ => (&self.zero_bias, 0) };
            self.k(entry, &[(x, 0), (&w.w, 0), (&w.s, 0), (b, 0), (y, 0), (&s.ctl, 0), (lw, 0), (lb, 0), (pf, 0)], &[w.k as u32, w.n as u32, pfn], [blocks(w.n, 8), 1, 1], [256, 1, 1])
        };
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(q) = &l.q8 {
                let after = self.layers.get(li + 1).and_then(|n| n.q8.as_ref()).map(|n| &n[0]).or(self.head8.as_ref());
                gv8("wh_gemv8_ln", &s.x, &q[0], &self.zero_bias, &s.qkv, Some(&l.attn_norm), Some(&q[1]))?;
                self.k("wh_attn1p", &[(&s.qkv, 0), (&l.qkv_b, 0), (&l.kc, 0), (&l.vc, 0), (&s.ao, 0), (&s.ctl, 0)], &[hd, d, scale.to_bits()], [self.n_head as u32, 1, 1], [256, 1, 1])?;
                gv8("wh_gemv8_res", &s.ao, &q[1], &l.out_b, &s.x, None, Some(&q[2]))?;
                gv8("wh_gemv8_ln_bias", &s.x, &q[2], &l.xq_b, &s.q, Some(&l.x_norm), Some(&q[3]))?;
                self.k("wh_attn_part", &[(&s.q, 0), (&l.xkc, 0), (&l.xvc, 0), (&s.part, 0), (&s.ctl, 0)], &[hd, d, 96, scale.to_bits()], [self.n_head as u32, XSPLIT as u32, 1], [128, 1, 1])?;
                self.k("wh_attn_merge", &[(&s.part, 0), (&s.ao, 0)], &[hd, XSPLIT as u32], [self.n_head as u32, 1, 1], [64, 1, 1])?;
                gv8("wh_gemv8_res", &s.ao, &q[3], &l.xo_b, &s.x, None, Some(&q[4]))?;
                gv8("wh_gemv8_ln_gelu", &s.x, &q[4], &l.up_b, &s.ffn, Some(&l.mlp_norm), Some(&q[5]))?;
                gv8("wh_gemv8_res", &s.ffn, &q[5], &l.down_b, &s.x, None, after)?;
                continue;
            }
            ln(&s.x, &l.attn_norm)?;
            gemv(&s.h, &l.qkv, &s.qkv)?;
            self.k("wh_qkv_put", &[(&s.qkv, 0), (&l.qkv_b, 0), (&s.q, 0), (&l.kc, 0), (&l.vc, 0), (&s.ctl, 0)], &[d], el(d as usize), [256, 1, 1])?;
            self.k("wh_attn1", &[(&s.q, 0), (&l.kc, 0), (&l.vc, 0), (&s.ao, 0), (&s.ctl, 0)], &[hd, d, 0, scale.to_bits()], [self.n_head as u32, 1, 1], [256, 1, 1])?;
            gemv(&s.ao, &l.out, &s.tmp)?;
            self.k("wh_resid_bias", &[(&s.x, 0), (&s.tmp, 0), (&l.out_b, 0)], &[d], el(d as usize), [256, 1, 1])?;
            ln(&s.x, &l.x_norm)?;
            gemv(&s.h, &l.xq, &s.q)?;
            self.k("add_rowbias_m", &[(&s.q, 0), (&l.xq_b, 0)], &[d, d], el(d as usize), [256, 1, 1])?;
            self.k("wh_attn_part", &[(&s.q, 0), (&l.xkc, 0), (&l.xvc, 0), (&s.part, 0), (&s.ctl, 0)], &[hd, d, 96, scale.to_bits()], [self.n_head as u32, XSPLIT as u32, 1], [128, 1, 1])?;
            self.k("wh_attn_merge", &[(&s.part, 0), (&s.ao, 0)], &[hd, XSPLIT as u32], [self.n_head as u32, 1, 1], [64, 1, 1])?;
            gemv(&s.ao, &l.xo, &s.tmp)?;
            self.k("wh_resid_bias", &[(&s.x, 0), (&s.tmp, 0), (&l.xo_b, 0)], &[d], el(d as usize), [256, 1, 1])?;
            ln(&s.x, &l.mlp_norm)?;
            gemv(&s.h, &l.up, &s.ffn)?;
            self.k("wh_bias_gelu", &[(&s.ffn, 0), (&l.up_b, 0)], &[self.ffn as u32], el(self.ffn), [256, 1, 1])?;
            gemv(&s.ffn, &l.down, &s.tmp)?;
            self.k("wh_resid_bias", &[(&s.x, 0), (&s.tmp, 0), (&l.down_b, 0)], &[d], el(d as usize), [256, 1, 1])?;
        }
        ln(&s.x, &self.dec_norm)?;
        let vocab = self.meta.vocab as u32;
        match &self.head8 {
            Some(h) => gv8("wh_gemv8_head", &s.h, h, &self.zero_bias, &s.logits, None, None)?,
            None => self.k("gemv_m_f16", &[(&s.h, 0), (&self.emb, 0), (&s.logits, 0)], &[d, vocab, 1], [blocks(vocab as usize, 8), 1, 1], [256, 1, 1])?,
        }
        // the text tokens and the end token are the ids a plain transcript may pick
        self.k("wh_pick", &[(&s.logits, 0), (&s.ctl, 0), (&s.out, 0)], &[self.meta.eot + 1, self.meta.n_text_ctx as u32 - 1], [1, 1, 1], [1024, 1, 1])
    }

    /// The launches of a prompt of `m` tokens at positions 0..m, the weights read once for all of
    /// them: the same layers as [`Self::step_body`] over `m` rows, then the last row's logits and pick.
    fn prefill_body(&self, s: &Step, m: usize) -> Result<()> {
        let (d, hd) = (self.d as u32, (self.d / self.n_head) as u32);
        let scale = 1.0 / (hd as f32).sqrt();
        let dd = (self.d * 4) as u64;
        let gv = |entry: &str, x: &CuBuf, w: &Q8, b: &CuBuf, y: &CuBuf, ln: Option<&Norm>| -> Result<()> {
            let (lw, lb) = ln.map_or((&self.zero_bias, &self.zero_bias), |n| (&n.w, &n.b));
            self.k(entry, &[(x, 0), (&w.w, 0), (&w.s, 0), (b, 0), (y, 0), (lw, 0), (lb, 0)], &[w.k as u32, w.n as u32, m as u32], [blocks(w.n, 8), 1, 1], [256, 1, 1])
        };
        self.k("wh_embed_m", &[(&s.ctl, 0), (&self.emb, 0), (&self.dec_pos, 0), (&s.x, 0)], &[d], [blocks(d as usize, 256), m as u32, 1], [256, 1, 1])?;
        for l in &self.layers {
            let q = l.q8.as_ref().context("prompt pass needs 8-bit decoder weights")?;
            gv("wh_gemv8m_ln", &s.x, &q[0], &self.zero_bias, &s.qkv, Some(&l.attn_norm))?;
            self.k("wh_qkv_put_m", &[(&s.qkv, 0), (&l.qkv_b, 0), (&s.q, 0), (&l.kc, 0), (&l.vc, 0)], &[d], [blocks(d as usize, 256), m as u32, 1], [256, 1, 1])?;
            for i in 0..m {
                // row i sees the i + 1 cached rows up to itself; row 0 sees one (ctl[1] is 0)
                let len = if i == 0 { 0 } else { i as u32 + 1 };
                self.k("wh_attn1", &[(&s.q, i as u64 * dd), (&l.kc, 0), (&l.vc, 0), (&s.ao, i as u64 * dd), (&s.ctl, 0)], &[hd, d, len, scale.to_bits()], [self.n_head as u32, 1, 1], [256, 1, 1])?;
            }
            gv("wh_gemv8m_res", &s.ao, &q[1], &l.out_b, &s.x, None)?;
            gv("wh_gemv8m_ln_bias", &s.x, &q[2], &l.xq_b, &s.q, Some(&l.x_norm))?;
            for i in 0..m {
                self.k("wh_attn_part", &[(&s.q, i as u64 * dd), (&l.xkc, 0), (&l.xvc, 0), (&s.part, 0), (&s.ctl, 0)], &[hd, d, 96, scale.to_bits()], [self.n_head as u32, XSPLIT as u32, 1], [128, 1, 1])?;
                self.k("wh_attn_merge", &[(&s.part, 0), (&s.ao, i as u64 * dd)], &[hd, XSPLIT as u32], [self.n_head as u32, 1, 1], [64, 1, 1])?;
            }
            gv("wh_gemv8m_res", &s.ao, &q[3], &l.xo_b, &s.x, None)?;
            gv("wh_gemv8m_ln_gelu", &s.x, &q[4], &l.up_b, &s.ffn, Some(&l.mlp_norm))?;
            gv("wh_gemv8m_res", &s.ffn, &q[5], &l.down_b, &s.x, None)?;
        }
        let head = self.head8.as_ref().context("prompt pass needs the 8-bit output matrix")?;
        self.k("bert_layernorm_m", &[(&s.x, (m as u64 - 1) * dd), (&self.dec_norm.w, 0), (&s.h, 0), (&self.dec_norm.b, 0)], &[d, crate::speech::EPS.to_bits(), 1], [1, 1, 1], [256, 1, 1])?;
        self.k("wh_gemv8_head", &[(&s.h, 0), (&head.w, 0), (&head.s, 0), (&self.zero_bias, 0), (&s.logits, 0), (&s.ctl, 0), (&self.zero_bias, 0), (&self.zero_bias, 0), (&self.zero_bias, 0)], &[head.k as u32, head.n as u32, 0], [blocks(head.n, 8), 1, 1], [256, 1, 1])?;
        self.k("wh_pick", &[(&s.logits, 0), (&s.ctl, 0), (&s.out, 0)], &[self.meta.eot + 1, self.meta.n_text_ctx as u32 - 1], [1, 1, 1], [1024, 1, 1])?;
        self.k("wh_setpos", &[(&s.ctl, 0)], &[m as u32], [1, 1, 1], [1, 1, 1])
    }

    /// The launches that run `m` rows (2..=8) of tokens in ctl[8..] at the positions from ctl[1] on, the weights read once
    /// for all of them: each row's attention sees the cache up to itself, and each row gets its own pick.
    fn verify_body(&self, s: &Step, m: usize) -> Result<()> {
        let (d, hd) = (self.d as u32, (self.d / self.n_head) as u32);
        let scale = 1.0 / (hd as f32).sqrt();
        let mm = if m <= 2 { 2 } else if m <= 4 { 4 } else { 8 };
        let gv = |entry: &str, x: &CuBuf, w: &Q8, b: &CuBuf, y: &CuBuf| -> Result<()> {
            self.k(&format!("{entry}_{mm}"), &[(x, 0), (&w.w, 0), (&w.s, 0), (b, 0), (y, 0)], &[w.k as u32, w.n as u32, m as u32], [blocks(w.n, 16), 1, 1], [128, 1, 1])
        };
        let ln = |n: &Norm| self.k("wh_ln_rows", &[(&s.x, 0), (&n.w, 0), (&n.b, 0), (&s.h, 0)], &[d], [m as u32, 1, 1], [256, 1, 1]);
        self.k("wh_embed_v", &[(&s.ctl, 0), (&self.emb, 0), (&self.dec_pos, 0), (&s.x, 0)], &[d], [blocks(d as usize, 256), m as u32, 1], [256, 1, 1])?;
        for l in &self.layers {
            let q = l.q8.as_ref().context("verify pass needs 8-bit decoder weights")?;
            ln(&l.attn_norm)?;
            gv("wh_gemv8v", &s.h, &q[0], &self.zero_bias, &s.qkv)?;
            self.k("wh_qkv_put_v", &[(&s.qkv, 0), (&l.qkv_b, 0), (&s.q, 0), (&l.kc, 0), (&l.vc, 0), (&s.ctl, 0)], &[d], [blocks(d as usize, 256), m as u32, 1], [256, 1, 1])?;
            self.k("wh_attn1_v", &[(&s.q, 0), (&l.kc, 0), (&l.vc, 0), (&s.ao, 0), (&s.ctl, 0)], &[hd, d, scale.to_bits()], [self.n_head as u32, m as u32, 1], [256, 1, 1])?;
            gv("wh_gemv8v_res", &s.ao, &q[1], &l.out_b, &s.x)?;
            ln(&l.x_norm)?;
            gv("wh_gemv8v_bias", &s.h, &q[2], &l.xq_b, &s.q)?;
            self.k("wh_attn_part_m", &[(&s.q, 0), (&l.xkc, 0), (&l.xvc, 0), (&s.part, 0), (&s.ctl, 0)], &[hd, d, 96, scale.to_bits(), m as u32], [self.n_head as u32, XSPLIT as u32, 1], [128, 1, 1])?;
            self.k("wh_attn_merge_v", &[(&s.part, 0), (&s.ao, 0)], &[hd, XSPLIT as u32], [self.n_head as u32, m as u32, 1], [64, 1, 1])?;
            gv("wh_gemv8v_res", &s.ao, &q[3], &l.xo_b, &s.x)?;
            ln(&l.mlp_norm)?;
            gv("wh_gemv8v_gelu", &s.h, &q[4], &l.up_b, &s.ffn)?;
            gv("wh_gemv8v_res", &s.ffn, &q[5], &l.down_b, &s.x)?;
        }
        let head = self.head8.as_ref().context("verify pass needs the 8-bit output matrix")?;
        ln(&self.dec_norm)?;
        gv("wh_gemv8v", &s.h, head, &self.zero_bias, &s.logits)?;
        self.k("wh_pick_rows", &[(&s.logits, 0), (&s.out, 0)], &[self.meta.eot + 1, self.meta.vocab as u32], [m as u32, 1, 1], [1024, 1, 1])
    }

    /// Run the tokens `toks` (2..=8: the last accepted token, then the draft) at the positions from `pos` on in one pass over
    /// the weights. Returns the model's own pick after each row; the draft token `toks[r + 1]` stands when pick `r` equals it.
    /// The cache rows past the accepted ones are stale and are written again by the next pass or step.
    pub fn verify(&self, toks: &[u32], pos: usize) -> Result<Vec<(u32, f32)>> {
        let m = toks.len();
        ensure!((2..=8).contains(&m), "a verify pass runs 2 to 8 rows, not {m}");
        ensure!(pos + m <= self.meta.n_text_ctx, "verify rows pass the {} positions of the decoder", self.meta.n_text_ctx);
        ensure!(self.frames.get() > 0 && self.head8.is_some() && self.layers.iter().all(|l| l.q8.is_some()), "verify needs an encoded window and 8-bit decoder weights");
        let st = &mut *self.st.borrow_mut();
        let mut ctl = vec![toks[0], pos as u32, self.frames.get() as u32, 0, 0, 0, 0, 0];
        ctl.extend(toks.iter().copied());
        ctl.resize(16, 0);
        self.enc.gpu.write_bytes(&mut st.ctl, 0, &ctl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let mut g = self.verify_graphs.borrow_mut();
        if !g.contains_key(&m) {
            let s: &Step = st;
            let rec = self.enc.gpu.capture(&mut |_| self.verify_body(s, m))?;
            g.insert(m, rec.context("CUDA graph capture produced no graph")?);
        }
        self.enc.gpu.replay(&g[&m])?;
        let mut b = vec![0u8; m * 8];
        self.enc.gpu.read_bytes(&st.out, 0, &mut b)?;
        Ok(b.chunks_exact(8).map(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]), f32::from_le_bytes([c[4], c[5], c[6], c[7]]))).collect())
    }

    fn step_logits(&self, tok: u32, pos: usize, read: bool) -> Result<Option<Vec<f32>>> {
        ensure!(pos < self.meta.n_text_ctx, "position {pos} is past the {} positions of the decoder", self.meta.n_text_ctx);
        ensure!(self.frames.get() > 0, "no window is encoded");
        let st = &mut *self.st.borrow_mut();
        let ctl = [tok, pos as u32, self.frames.get() as u32, 0u32, 0u32, self.skip_head.get() as u32, 0, 0]; // pick index 0: the step's own pick lands in out[0]
        self.enc.gpu.write_bytes(&mut st.ctl, 0, &ctl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let mut g = self.graph.borrow_mut();
        if g.is_none() {
            let s: &Step = st;
            let rec = self.enc.gpu.capture(&mut |_| self.step_body(s))?;
            *g = Some(rec.context("CUDA graph capture produced no graph")?);
        }
        self.enc.gpu.replay(g.as_ref().expect("recorded"))?;
        if !read { return Ok(None); }
        let mut out = vec![0u8; self.meta.vocab * 4];
        self.enc.gpu.read_bytes(&st.logits, 0, &mut out)?;
        Ok(Some(bytes_f32(&out)))
    }
}

impl SpeechModel for CudaWhisper {
    fn meta(&self) -> WhisperMeta { self.meta }

    fn encode_window(&self, pcm: &[f32], deadline: Option<Instant>) -> Result<bool> {
        if deadline.is_some_and(|d| Instant::now() >= d) { return Ok(false); }
        self.encode_pcm(pcm)?;
        Ok(true)
    }

    fn reset_decoder(&self) {}

    fn device_greedy(&self) -> bool { self.meta.eot > 0 && !ojas_core::config::flag("OJAS_STT_HOST_GREEDY") }

    fn greedy_run(&self, limit: usize, eot: u32) -> Result<Vec<(u32, f32)>> {
        let st = &*self.st.borrow();
        let read = |upto: usize| -> Result<Vec<(u32, f32)>> {
            let mut b = vec![0u8; upto * 8];
            self.enc.gpu.read_bytes(&st.out, 0, &mut b)?;
            Ok(b.chunks_exact(8).map(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]), f32::from_le_bytes([c[4], c[5], c[6], c[7]]))).collect())
        };
        let mut have = 1usize;
        loop {
            let picks = read(have)?;
            if let Some(at) = picks.iter().position(|p| p.0 == eot) { return Ok(picks[..=at].to_vec()); }
            if have >= limit { return Ok(picks[..limit.min(have)].to_vec()); }
            let mut g = self.graph4.borrow_mut();
            if g.is_none() {
                let rec = self.enc.gpu.capture(&mut |_| { for _ in 0..4 { self.step_body(st)?; } Ok(()) })?;
                *g = Some(rec.context("CUDA graph capture produced no graph")?);
            }
            self.enc.gpu.replay(g.as_ref().expect("recorded"))?;
            have += 4;
        }
    }

    /// Upload the new samples and run the mel frames that are complete.
    fn feed(&self, pcm: &[f32]) -> Result<()> {
        let n = pcm.len().min(WINDOW_SAMPLES);
        let (sent, done, live) = self.stream.get();
        let (sent, done) = if live && sent <= n { (sent, done) } else { (0, 0) };
        if n < N_FFT / 2 + 1 { return Ok(()); }
        // frame f reads samples up to f * 160 + 199; the reflection at the start reads the first 200
        let complete = ((n - N_FFT / 2) / HOP + 1).min(WINDOW_FRAMES);
        let fr = &mut *self.front.borrow_mut();
        self.enc.gpu.write_bytes(&mut fr.pcm, sent * 4, &f32_bytes(&pcm[sent..n]))?;
        if complete > done {
            self.k("wh_mel_frames", &[(&fr.pcm, 0), (&self.hann, 0), (&self.cos_t, 0), (&self.sin_t, 0), (&self.filters, 0), (&fr.mel, 0)],
                &[n as u32, self.n_mel as u32, done as u32, (complete - done) as u32], [(complete - done) as u32, 1, 1], [256, 1, 1])?;
        }
        self.stream.set((n, complete.max(done), true));
        Ok(())
    }

    fn stream_reset(&self) { self.stream.set((0, 0, false)); }

    fn step(&self, tok: u32, pos: usize, want_logits: bool) -> Result<Option<Vec<f32>>> {
        self.step_logits(tok, pos, want_logits)
    }

    fn prefill(&self, tokens: &[u32]) -> Result<bool> {
        let m = tokens.len();
        let ready = (2..=8).contains(&m) && self.head8.is_some() && self.layers.iter().all(|l| l.q8.is_some()) && self.device_greedy()
            && self.frames.get() > 0 && !ojas_core::config::flag("OJAS_STT_NO_PREFILL");
        if !ready { return Ok(false); }
        let st = &mut *self.st.borrow_mut();
        let mut ctl = vec![tokens[m - 1], 0u32, self.frames.get() as u32, 0, 0, 0, 0, 0];
        ctl.extend(tokens.iter().copied());
        ctl.resize(16, 0);
        self.enc.gpu.write_bytes(&mut st.ctl, 0, &ctl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let mut g = self.prefill_graphs.borrow_mut();
        if !g.contains_key(&m) {
            let s: &Step = st;
            let rec = self.enc.gpu.capture(&mut |_| self.prefill_body(s, m))?;
            g.insert(m, rec.context("CUDA graph capture produced no graph")?);
        }
        self.enc.gpu.replay(&g[&m])?;
        Ok(true)
    }

    fn prompt_step(&self, tok: u32, pos: usize, last: bool) -> Result<()> {
        self.skip_head.set(!last && self.device_greedy());
        let r = self.step_logits(tok, pos, false);
        self.skip_head.set(false);
        r.map(|_| ())
    }
}
