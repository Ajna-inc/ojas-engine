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
//! `set_short_context` runs the encoder over only the frames the audio needs (rounded up to
//! whole seconds) with the positions cut to that length, instead of the 30 s the model was
//! trained on; the default is the full window.

use super::{CudaSpeechEncoder, Norm, Rows};
use crate::qwen35::{bytes_f32, blocks, f32_bytes, read_f32_tensor, Lin, Repr};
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
const ACT_GELU_TANH: u32 = 1;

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
    st: RefCell<Step>,
    graph: RefCell<Option<Recorded>>,
    /// Encoded frames of the current window.
    frames: Cell<usize>,
    short: Cell<bool>,
    /// Device bytes the model holds, for budgeting.
    vram: usize,
}

impl CudaWhisper {
    pub fn load(ordinal: usize, g: &mut Gguf) -> Result<CudaWhisper> {
        ensure!(g.arch() == "whisper", "CudaWhisper needs arch=whisper (got {})", g.arch());
        let mut enc = CudaSpeechEncoder::load(ordinal, g)?;
        enc.gpu.ensure_family("whisper").context("compiling CUDA family whisper")?;
        let gpu = &enc.gpu;
        let mu = |g: &Gguf, k: &str| g.meta_u32(&format!("whisper.{k}")).unwrap_or(0) as usize;
        let tok = |g: &Gguf, k: &str| g.meta_u32(&format!("whisper.token.{k}")).unwrap_or(0);
        let (d, n_head, n_dec, n_mel) = (enc.d, enc.n_head, mu(g, "decoder_layers"), mu(g, "num_mel_bins"));
        let (vocab, n_text) = (mu(g, "vocab_size"), mu(g, "max_target_positions"));
        let ffn = enc.ffn;
        let hd = d / n_head;
        ensure!(n_dec > 0 && n_mel > 0 && vocab > 0 && n_text > 0, "whisper: incomplete decoder metadata");
        ensure!(hd <= 64 && hd % 2 == 0, "whisper: head width {hd} is not supported by the decoder attention kernel (at most 64)");
        ensure!(n_text <= 1536 && enc.frames <= 1536, "whisper: contexts of {n_text} tokens / {} frames exceed the attention kernel", enc.frames);
        ensure!(ffn >= 2 * d && enc.frames * ffn.max(d) >= WINDOW_FRAMES * 3 * n_mel.max(1) / 2, "whisper: encoder buffers too small for the stem");
        ensure!(3 * d <= ffn.max(d) && 6 * n_mel <= ffn.max(d), "whisper: stem patches do not fit the encoder scratch");
        let meta = WhisperMeta {
            sot: tok(g, "sot"), eot: tok(g, "eot"), lang_en: tok(g, "lang_en"), transcribe: tok(g, "transcribe"),
            no_timestamps: tok(g, "no_timestamps"), ts_begin: tok(g, "ts_begin"), vocab, n_text_ctx: n_text,
        };
        let mut vram = 0usize;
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
        let emb_f = vf(g, "dec.tok_embd", vocab * d)?;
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
                kc: cache()?, vc: cache()?,
                xkc: gpu.alloc_bytes(enc.frames * d * 2)?, xvc: gpu.alloc_bytes(enc.frames * d * 2)?,
            });
            vram += 2 * n_text * d * 2 + 2 * enc.frames * d * 2;
        }
        let dec_norm = norm(g, "dec_ln")?;
        let f = |n: usize| gpu.alloc_bytes(n * 4);
        let st = Step {
            ctl: gpu.alloc_bytes(16)?, x: f(d)?, h: f(d)?, qkv: f(3 * d)?, q: f(d)?, ao: f(d)?,
            tmp: f(d)?, ffn: f(ffn)?, logits: f(vocab)?,
        };
        let front = Front { pcm: f(WINDOW_SAMPLES)?, mel: f(WINDOW_FRAMES * n_mel)?, mx: f(4)? };
        let (hann, cos_t, sin_t, filters) = (up(&hann)?, up(&cos_t)?, up(&sin_t)?, up(&filters)?);
        gpu.sync()?;
        // weights: f16 encoder + decoder + embedding, plus the tables and caches counted above
        let enc_bytes = enc.layers() * (4 + 8) * d * d * 2;
        let dec_bytes = n_dec * (4 + 4 + 8) * d * d * 2;
        vram += enc_bytes + dec_bytes + vocab * d * 2 + (conv1.n * conv1.k + conv2.n * conv2.k) * 2
            + (N_FFT * N_FREQ * 2 + n_mel * N_FREQ) * 4 + (enc.frames + n_text) * d * 4 + WINDOW_SAMPLES * 4 + WINDOW_FRAMES * n_mel * 4;
        let short = ojas_core::config::var("OJAS_STT_CONTEXT").map(|v| v == "short").unwrap_or(false);
        Ok(CudaWhisper {
            enc, meta, d, n_head, n_mel, ffn, hann, cos_t, sin_t, filters, conv1, conv1_b, conv2, conv2_b, enc_pos,
            emb, dec_pos, layers, dec_norm, front: RefCell::new(front), st: RefCell::new(st),
            graph: RefCell::new(None), frames: Cell::new(0), short: Cell::new(short), vram,
        })
    }

    /// Wait for everything queued on the card.
    pub fn sync(&self) -> Result<()> { self.enc.gpu.sync() }

    /// Encode only the frames the audio needs (whole seconds) instead of the full 30 s window.
    pub fn set_short_context(&self, on: bool) { self.short.set(on); }

    /// Device memory the model holds, bytes: weights, caches and workspace, the encoder's
    /// scratch included.
    pub fn vram_bytes(&self) -> usize {
        let e = &self.enc;
        let (f, d) = (e.frames, e.d);
        self.vram + f * d * 4 * 5 + f * 3 * d * 4 + f * e.ffn * 4 + (f + 64) * d * 2 * 2 + f * d.max(e.ffn) * 4 + self.d * 4 * 12 + self.meta.vocab * 4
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
        let (d, n_mel) = (self.d, self.n_mel);
        let n = pcm.len().min(WINDOW_SAMPLES);
        ensure!(n > 0, "a window needs samples");
        // mel frames of the encoder's input: 3000 for the full window, whole seconds otherwise
        let t = if self.short.get() { (n.div_ceil(HOP) + 1).div_ceil(100).max(1) * 100 } else { WINDOW_FRAMES }.min(WINDOW_FRAMES);
        let m = t / 2;
        // frames with any signal under them; the rest are the silence value
        let have = (n + N_FFT / 2).div_ceil(HOP).min(t);
        let fr = &mut *self.front.borrow_mut();
        self.enc.gpu.write_bytes(&mut fr.pcm, 0, &f32_bytes(&pcm[..n]))?;
        let el = |c: usize| [blocks(c, 256), 1, 1];
        self.k("wh_mel_frames", &[(&fr.pcm, 0), (&self.hann, 0), (&self.cos_t, 0), (&self.sin_t, 0), (&self.filters, 0), (&fr.mel, 0)],
            &[n as u32, n_mel as u32, 0, have as u32], [have as u32, 1, 1], [256, 1, 1])?;
        self.k("wh_mel_max", &[(&fr.mel, 0), (&fr.mx, 0)], &[(have * n_mel) as u32], [1, 1, 1], [1024, 1, 1])?;
        let r = &mut *self.enc.rows.borrow_mut();
        {
            let r: &Rows = r;
            // convolution 1 over patches of three frames
            self.k("wh_mel_patch", &[(&fr.mel, 0), (&fr.mx, 0), (&r.qkv, 0)], &[n_mel as u32, have as u32, t as u32], el(t * 3 * n_mel), [256, 1, 1])?;
            self.enc.mm(r, &r.qkv, &self.conv1, &r.ffn, t, false)?;
            self.k("add_rowbias_m", &[(&r.ffn, 0), (&self.conv1_b, 0)], &[d as u32, (t * d) as u32], el(t * d), [256, 1, 1])?;
            self.k("act_m", &[(&r.ffn, 0), (&r.ffn, 0)], &[(t * d) as u32, ACT_GELU_TANH], el(t * d), [256, 1, 1])?;
            // convolution 2, stride 2
            self.k("wh_patch_s2", &[(&r.ffn, 0), (&r.qkv, 0)], &[d as u32, t as u32, m as u32], el(m * 3 * d), [256, 1, 1])?;
            self.enc.mm(r, &r.qkv, &self.conv2, &r.x, m, false)?;
            self.k("add_rowbias_m", &[(&r.x, 0), (&self.conv2_b, 0)], &[d as u32, (m * d) as u32], el(m * d), [256, 1, 1])?;
            self.k("act_m", &[(&r.x, 0), (&r.x, 0)], &[(m * d) as u32, ACT_GELU_TANH], el(m * d), [256, 1, 1])?;
            self.k("wh_add_pos", &[(&r.x, 0), (&self.enc_pos, 0)], &[(m * d) as u32], el(m * d), [256, 1, 1])?;
        }
        self.enc.run_blocks(r, m)?;
        let r: &Rows = r;
        for l in &self.layers {
            self.enc.mm(r, &r.x, &l.xk, &r.kb, m, false)?;
            self.enc.mm(r, &r.x, &l.xv, &r.vb, m, false)?;
            self.k("add_rowbias_m", &[(&r.vb, 0), (&l.xv_b, 0)], &[d as u32, (m * d) as u32], el(m * d), [256, 1, 1])?;
            self.k("copy_f32_half", &[(&r.kb, 0), (&l.xkc, 0)], &[(m * d) as u32], el(m * d), [256, 1, 1])?;
            self.k("copy_f32_half", &[(&r.vb, 0), (&l.xvc, 0)], &[(m * d) as u32], el(m * d), [256, 1, 1])?;
        }
        self.frames.set(m);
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
        for l in &self.layers {
            ln(&s.x, &l.attn_norm)?;
            gemv(&s.h, &l.qkv, &s.qkv)?;
            self.k("wh_qkv_put", &[(&s.qkv, 0), (&l.qkv_b, 0), (&s.q, 0), (&l.kc, 0), (&l.vc, 0), (&s.ctl, 0)], &[d], el(d as usize), [256, 1, 1])?;
            self.k("wh_attn1", &[(&s.q, 0), (&l.kc, 0), (&l.vc, 0), (&s.ao, 0), (&s.ctl, 0)], &[hd, d, 0, scale.to_bits()], [self.n_head as u32, 1, 1], [256, 1, 1])?;
            gemv(&s.ao, &l.out, &s.tmp)?;
            self.k("wh_resid_bias", &[(&s.x, 0), (&s.tmp, 0), (&l.out_b, 0)], &[d], el(d as usize), [256, 1, 1])?;
            ln(&s.x, &l.x_norm)?;
            gemv(&s.h, &l.xq, &s.q)?;
            self.k("add_rowbias_m", &[(&s.q, 0), (&l.xq_b, 0)], &[d, d], el(d as usize), [256, 1, 1])?;
            self.k("wh_attn1", &[(&s.q, 0), (&l.xkc, 0), (&l.xvc, 0), (&s.ao, 0), (&s.ctl, 0)], &[hd, d, 1, scale.to_bits()], [self.n_head as u32, 1, 1], [256, 1, 1])?;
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
        self.k("gemv_m_f16", &[(&s.h, 0), (&self.emb, 0), (&s.logits, 0)], &[d, vocab, 1], [blocks(vocab as usize, 8), 1, 1], [256, 1, 1])
    }

    fn step_logits(&self, tok: u32, pos: usize, read: bool) -> Result<Option<Vec<f32>>> {
        ensure!(pos < self.meta.n_text_ctx, "position {pos} is past the {} positions of the decoder", self.meta.n_text_ctx);
        ensure!(self.frames.get() > 0, "no window is encoded");
        let st = &mut *self.st.borrow_mut();
        let ctl = [tok, pos as u32, self.frames.get() as u32, 0u32];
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

    fn step(&self, tok: u32, pos: usize, want_logits: bool) -> Result<Option<Vec<f32>>> {
        self.step_logits(tok, pos, want_logits)
    }
}
