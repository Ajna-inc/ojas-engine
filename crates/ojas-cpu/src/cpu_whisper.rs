//! Pure-CPU Whisper (speech-to-text) — encoder-decoder over log-mel features
//! (voice stack). Same shape as an encoder-decoder model (bidirectional encoder + causal
//! decoder with cross-attention, cross-K/V precomputed once per utterance),
//! with whisper's specifics: LayerNorm (mean+bias, eps 1e-5) not RMSNorm,
//! biased projections (k_proj bias-less), GELU MLPs, conv stem (k=3: s=1 then
//! s=2), sinusoidal encoder positions and learned decoder positions (both
//! stored in the GGUF), forced decode prefix
//! `<|startoftranscript|><|lang|><|transcribe|><|notimestamps|>`, greedy.
//!
//! The mel frontend lives here too: 16 kHz mono → 400-pt DFT (direct, with
//! precomputed twiddles — n_fft=400 is not radix-2 and 3000 frames × O(N²) is
//! ~0.5 s, acceptable here), hann window, slaney mel filterbank read from the
//! GGUF (computed by the converter in numpy, so there is no mismatch risk),
//! whisper log10 + max-8 clamp + (x+4)/4 normalization, padded/truncated to
//! 30 s (3000 frames).

use crate::fastops::{attend_row_f16, attention_bidir, gelu_inplace, layernorm_row, layernorm_rows, push_f16};
use crate::igemm::{gemm, sgemm, Epilogue, FMat, QAct, QMat};
use anyhow::{bail, Result};
use ojas_formats::gguf::Gguf;
use std::cell::RefCell;

const N_FFT: usize = 400;
const HOP: usize = 160;
const CHUNK_FRAMES: usize = 3000; // 30 s @ 10 ms hop
/// Whisper's LayerNorm epsilon.
const WHISPER_EPS: f32 = 1e-5;

/// A weight matrix and its bias: 8-bit panels, or float rows when the exact reference is asked for
/// (`OJAS_WHISPER_F32=1`).
struct Lin {
    q: Option<QMat>,
    f: Option<FMat>,
    b: Vec<f32>,
    n: usize,
}

impl Lin {
    /// `out = x * w^T + bias` (added to `out` when `accumulate`) for `m` rows of width `k`.
    fn apply(&self, act: &mut QAct, x: &[f32], m: usize, k: usize, out: &mut [f32], accumulate: bool) {
        if let Some(q) = &self.q {
            act.quantise(x, m, k, k);
            gemm(q, act, out, self.n, Epilogue { bias: Some(&self.b), accumulate });
        } else {
            let f = self.f.as_ref().expect("float weights");
            if accumulate {
                let mut tmp = vec![0f32; m * self.n];
                sgemm(f, x, m, k, &mut tmp, self.n, Some(&self.b));
                for (o, t) in out.iter_mut().zip(&tmp) {
                    *o += t;
                }
            } else {
                sgemm(f, x, m, k, out, self.n, Some(&self.b));
            }
        }
    }
}

/// Weight rows as the file holds them: floats, or 8-bit rows with their scales (a packed file).
enum Rows {
    F(Vec<f32>),
    Q(Vec<i8>, Vec<f32>),
}

struct LayerW {
    attn_ln: (Vec<f32>, Vec<f32>),
    /// queries, keys and values as one matrix (the keys have no bias)
    qkv: Lin,
    o: Lin,
    // decoder-only cross attention
    x_ln: Option<(Vec<f32>, Vec<f32>)>,
    xq: Option<Lin>,
    xo: Option<Lin>,
    /// keys and values of the encoder frames, as one matrix
    xkv: Option<Lin>,
    mlp_ln: (Vec<f32>, Vec<f32>),
    fc1: Lin,
    fc2: Lin,
}

pub struct CpuWhisper {
    pub d: usize,
    pub n_head: usize,
    pub hd: usize,
    pub n_enc: usize,
    pub n_dec: usize,
    pub n_mel: usize,
    pub n_audio_ctx: usize,
    pub n_text_ctx: usize,
    pub vocab: usize,
    // special tokens
    pub sot: u32,
    pub eot: u32,
    pub lang_en: u32,
    pub transcribe: u32,
    pub no_timestamps: u32,
    pub ts_begin: u32,
    /// the windowed DFT as one matrix (cosines then sines) and the mel filters, for the log-mel product
    dft: FMat,
    mel: FMat,
    hann: Vec<f32>,
    conv1: (FMat, Vec<f32>),
    conv2: (FMat, Vec<f32>),
    enc_pos: Vec<f32>,
    dec_pos: Vec<f32>,
    tok_q: Option<QMat>,
    tok_f: Option<Vec<f32>>,
    enc: Vec<LayerW>,
    dec: Vec<LayerW>,
    enc_ln: (Vec<f32>, Vec<f32>),
    dec_ln: (Vec<f32>, Vec<f32>),
    // per-utterance state
    act: RefCell<QAct>,
    /// cross keys and values per decoder layer, `[frames][d]` in half precision
    xkv: RefCell<Vec<(Vec<u16>, Vec<u16>)>>,
    /// decoder self keys and values, `[position][d]` in half precision
    kv: RefCell<Vec<(Vec<u16>, Vec<u16>)>>,
    enc_frames: RefCell<usize>,
}

impl CpuWhisper {
    pub fn load(g: &mut Gguf) -> Result<CpuWhisper> {
        if g.arch() != "whisper" {
            bail!("CpuWhisper needs arch=whisper (got {})", g.arch());
        }
        let mu = |g: &Gguf, k: &str| g.meta_u32(&format!("whisper.{k}")).unwrap_or(0) as usize;
        let d = mu(g, "d_model");
        let n_enc = mu(g, "encoder_layers");
        let n_dec = mu(g, "decoder_layers");
        let n_head = mu(g, "attention.head_count");
        let n_mel = mu(g, "num_mel_bins");
        let n_audio_ctx = mu(g, "max_source_positions");
        let n_text_ctx = mu(g, "max_target_positions");
        let vocab = mu(g, "vocab_size");
        let tok = |g: &Gguf, k: &str| g.meta_u32(&format!("whisper.token.{k}")).unwrap_or(0);
        let (sot, eot) = (tok(g, "sot"), tok(g, "eot"));
        let (lang_en, transcribe) = (tok(g, "lang_en"), tok(g, "transcribe"));
        let (no_timestamps, ts_begin) = (tok(g, "no_timestamps"), tok(g, "ts_begin"));
        let exact = ojas_core::config::flag("OJAS_WHISPER_F32");
        tracing::info!(target: "cpu:whisper", "d={d} enc={n_enc} dec={n_dec} heads={n_head} mel={n_mel} vocab={vocab} | {:?}{}", crate::igemm::isa(), if exact { " | float weights" } else { "" });

        let readf = |g: &mut Gguf, n: &str| -> Result<Vec<f32>> { g.read_f32(n) };
        // a matrix as rows: the packed file's 8-bit rows when it has them, else floats
        let rows = |g: &mut Gguf, n: &str| -> Result<(Rows, usize, usize)> {
            let q8 = format!("{n}#q8");
            if !exact && g.tensors.contains_key(&q8) {
                let (dims, ty, bytes) = g.read_tensor_raw(&q8)?;
                if ty != 24 {
                    bail!("{q8}: not 8-bit rows");
                }
                let (k, nn) = (dims[0] as usize, dims[1] as usize);
                let scales = g.read_f32(&format!("{n}#q8s"))?;
                return Ok((Rows::Q(bytes.into_iter().map(|b| b as i8).collect(), scales), nn, k));
            }
            let dims = g.tensors.get(n).map(|t| t.dims.clone()).ok_or_else(|| anyhow::anyhow!("missing tensor {n}"))?;
            let k = dims.first().copied().unwrap_or(1) as usize;
            let f = g.read_f32(n)?;
            let nn = f.len() / k.max(1);
            Ok((Rows::F(f), nn, k))
        };
        // one matrix from stacked parts, with its bias
        let lin = |g: &mut Gguf, parts: &[&str], bias: &[Option<&str>]| -> Result<Lin> {
            let mut all_f: Vec<f32> = vec![];
            let (mut all_q, mut all_s): (Vec<i8>, Vec<f32>) = (vec![], vec![]);
            let mut packed = true;
            let (mut n, mut k) = (0, 0);
            let mut staged = vec![];
            let mut part_rows = vec![];
            for p in parts {
                let (r, nn, kk) = rows(g, p)?;
                if matches!(r, Rows::F(_)) {
                    packed = false;
                }
                n += nn;
                k = kk;
                part_rows.push(nn);
                staged.push((r, nn, kk));
            }
            for (r, nn, kk) in staged {
                match (r, packed) {
                    (Rows::Q(q, s), true) => {
                        all_q.extend(q);
                        all_s.extend(s);
                    }
                    (Rows::F(f), false) => all_f.extend(f),
                    (Rows::Q(q, s), false) => {
                        for r in 0..nn {
                            all_f.extend(q[r * kk..(r + 1) * kk].iter().map(|&v| f32::from(v) * s[r]));
                        }
                    }
                    (Rows::F(_), true) => unreachable!(),
                }
            }
            let mut b = vec![];
            for (i, rows_i) in part_rows.iter().enumerate() {
                match bias.get(i).copied().flatten() {
                    Some(name) => b.extend(readf(g, name)?),
                    None => b.extend(std::iter::repeat_n(0.0, *rows_i)),
                }
            }
            let (q, f) = if exact {
                (None, Some(FMat::from_rows(&all_f, n, k)))
            } else if packed {
                (Some(QMat::q8_from_rows(&all_q, &all_s, n, k)), None)
            } else {
                (Some(QMat::q8_from_f32(&all_f, n, k, 0)), None)
            };
            Ok(Lin { q, f, b, n })
        };
        let ln = |g: &mut Gguf, n: &str| -> Result<(Vec<f32>, Vec<f32>)> { Ok((readf(g, &format!("{n}.weight"))?, readf(g, &format!("{n}.bias"))?)) };

        let load_layers = |g: &mut Gguf, pre: &str, n: usize, cross: bool| -> Result<Vec<LayerW>> {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let p = |s: &str| format!("{pre}.{i}.{s}");
                let (qw, kw, vw) = (p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight"));
                let (qb, vb) = (p("attn_q.bias"), p("attn_v.bias"));
                let (xkw, xvw, xvb) = (p("xattn_k.weight"), p("xattn_v.weight"), p("xattn_v.bias"));
                let (xqw, xqb) = (p("xattn_q.weight"), p("xattn_q.bias"));
                let (xow, xob) = (p("xattn_o.weight"), p("xattn_o.bias"));
                out.push(LayerW {
                    attn_ln: ln(g, &p("attn_ln"))?,
                    qkv: lin(g, &[&qw, &kw, &vw], &[Some(&qb), None, Some(&vb)])?,
                    o: lin(g, &[&p("attn_o.weight")], &[Some(&p("attn_o.bias"))])?,
                    x_ln: if cross { Some(ln(g, &p("xattn_ln"))?) } else { None },
                    xq: if cross { Some(lin(g, &[&xqw], &[Some(&xqb)])?) } else { None },
                    xo: if cross { Some(lin(g, &[&xow], &[Some(&xob)])?) } else { None },
                    xkv: if cross { Some(lin(g, &[&xkw, &xvw], &[None, Some(&xvb)])?) } else { None },
                    mlp_ln: ln(g, &p("mlp_ln"))?,
                    fc1: lin(g, &[&p("fc1.weight")], &[Some(&p("fc1.bias"))])?,
                    fc2: lin(g, &[&p("fc2.weight")], &[Some(&p("fc2.bias"))])?,
                });
            }
            Ok(out)
        };

        // the windowed DFT as a matrix: rows 0..201 cosines, 201..402 sines
        let n_freq = N_FFT / 2 + 1;
        let hann: Vec<f32> = (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()).collect();
        let mut basis = vec![0f32; 2 * n_freq * N_FFT];
        for k in 0..n_freq {
            for n in 0..N_FFT {
                let a = 2.0 * std::f32::consts::PI * ((k * n) % N_FFT) as f32 / N_FFT as f32;
                basis[k * N_FFT + n] = a.cos();
                basis[(n_freq + k) * N_FFT + n] = a.sin();
            }
        }
        // conv weights as [out][tap][in] so a window of consecutive inputs is one run of the product
        let reorder = |w: &[f32], cout: usize, cin: usize| -> Vec<f32> {
            let mut o = vec![0f32; w.len()];
            for oc in 0..cout {
                for ic in 0..cin {
                    for kk in 0..3 {
                        o[oc * cin * 3 + kk * cin + ic] = w[oc * cin * 3 + ic * 3 + kk];
                    }
                }
            }
            o
        };
        let c1 = readf(g, "enc.conv1.weight")?;
        let c2 = readf(g, "enc.conv2.weight")?;
        let (tok_q, tok_f) = {
            let name = "dec.tok_embd";
            let (r, nn, kk) = rows(g, name)?;
            match r {
                Rows::Q(q, s) if !exact => (Some(QMat::q8_from_rows(&q, &s, nn, kk)), None),
                Rows::Q(q, s) => {
                    let mut f = Vec::with_capacity(nn * kk);
                    for r in 0..nn {
                        f.extend(q[r * kk..(r + 1) * kk].iter().map(|&v| f32::from(v) * s[r]));
                    }
                    (None, Some(f))
                }
                Rows::F(f) if exact => (None, Some(f)),
                Rows::F(f) => (Some(QMat::q8_from_f32(&f, nn, kk, 0)), None),
            }
        };
        let mel_filters = readf(g, "mel_filters")?;
        let m = CpuWhisper {
            hd: d / n_head.max(1),
            dft: FMat::from_rows(&basis, 2 * n_freq, N_FFT),
            mel: FMat::from_rows(&mel_filters, n_mel, n_freq),
            hann,
            conv1: (FMat::from_rows(&reorder(&c1, d, n_mel), d, n_mel * 3), readf(g, "enc.conv1.bias")?),
            conv2: (FMat::from_rows(&reorder(&c2, d, d), d, d * 3), readf(g, "enc.conv2.bias")?),
            enc_pos: readf(g, "enc.pos")?,
            dec_pos: readf(g, "dec.pos")?,
            tok_q,
            tok_f,
            enc: load_layers(g, "enc", n_enc, false)?,
            dec: load_layers(g, "dec", n_dec, true)?,
            enc_ln: ln(g, "enc_ln")?,
            dec_ln: ln(g, "dec_ln")?,
            d, n_head, n_enc, n_dec, n_mel, n_audio_ctx, n_text_ctx, vocab,
            sot, eot, lang_en, transcribe, no_timestamps, ts_begin,
            act: RefCell::new(QAct::new()),
            xkv: RefCell::new(Vec::new()),
            kv: RefCell::new(vec![(Vec::new(), Vec::new()); n_dec]),
            enc_frames: RefCell::new(0),
        };
        Ok(m)
    }

    /// 16 kHz mono PCM → whisper log-mel, padded/truncated to 30 s.
    /// Returns (mel [frames × n_mel] frame-major, n_frames = CHUNK_FRAMES).
    pub fn log_mel(&self, pcm: &[f32]) -> Vec<f32> {
        let n_freq = N_FFT / 2 + 1;
        let mut samples = pcm.to_vec();
        samples.resize(CHUNK_FRAMES * HOP + N_FFT, 0.0); // whisper pads to 30 s
        // the windowed frames (reflect-padded at the start like the reference framework's stft center=True)
        let mut frames = vec![0f32; CHUNK_FRAMES * N_FFT];
        let fp = frames.as_mut_ptr() as usize;
        let hann = &self.hann;
        crate::fastops::for_chunks(CHUNK_FRAMES, 64, N_FFT, &|rs| {
            for f in rs {
                // SAFETY: frames are disjoint.
                let w = unsafe { std::slice::from_raw_parts_mut((fp as *mut f32).add(f * N_FFT), N_FFT) };
                for i in 0..N_FFT {
                    let idx = f as i64 * HOP as i64 + i as i64 - (N_FFT / 2) as i64;
                    let s = if idx < 0 { samples[(-idx) as usize] } else { samples[idx as usize] };
                    w[i] = s * hann[i];
                }
            }
        });
        let mut spec = vec![0f32; CHUNK_FRAMES * 2 * n_freq];
        sgemm(&self.dft, &frames, CHUNK_FRAMES, N_FFT, &mut spec, 2 * n_freq, None);
        // power spectrum in place of the cosine half
        let mut power = vec![0f32; CHUNK_FRAMES * n_freq];
        for f in 0..CHUNK_FRAMES {
            let s = &spec[f * 2 * n_freq..(f + 1) * 2 * n_freq];
            let p = &mut power[f * n_freq..(f + 1) * n_freq];
            for k in 0..n_freq {
                p[k] = s[k] * s[k] + s[n_freq + k] * s[n_freq + k];
            }
        }
        let mut mel = vec![0f32; CHUNK_FRAMES * self.n_mel];
        sgemm(&self.mel, &power, CHUNK_FRAMES, n_freq, &mut mel, self.n_mel, None);
        for v in mel.iter_mut() {
            *v = v.max(1e-10).log10();
        }
        // whisper normalization: clamp to max-8, then (x+4)/4
        let mx = mel.iter().cloned().fold(f32::MIN, f32::max);
        for v in mel.iter_mut() {
            *v = (v.max(mx - 8.0) + 4.0) / 4.0;
        }
        mel
    }

    /// Encode 30 s of log-mel; fills the per-layer cross K/V.
    pub fn encode(&self, mel: &[f32]) {
        self.encode_by(mel, None);
    }

    /// [`Self::encode`], abandoned when `deadline` passes between two layers: a
    /// large encoder takes long enough to matter. False when it was abandoned.
    pub fn encode_by(&self, mel: &[f32], deadline: Option<std::time::Instant>) -> bool {
        let Some(x) = self.encoder_layers(mel, deadline) else { return false };
        self.attach_encoded(&x);
        true
    }

    /// Conv stem + sinusoidal positions:
    /// mel [3000 × n_mel] → [1500 × d]. Public so a GPU encoder can reuse it.
    pub fn conv_stem(&self, mel: &[f32]) -> Vec<f32> {
        let (d, n_mel) = (self.d, self.n_mel);
        let frames = CHUNK_FRAMES;
        // conv1 (taps -1, 0, 1 of the mel): windows of three consecutive frames side by side
        let mut win1 = vec![0f32; frames * 3 * n_mel];
        let w1 = win1.as_mut_ptr() as usize;
        crate::fastops::for_chunks(frames, 64, 3 * n_mel, &|rs| {
            for t in rs {
                // SAFETY: rows are disjoint.
                let row = unsafe { std::slice::from_raw_parts_mut((w1 as *mut f32).add(t * 3 * n_mel), 3 * n_mel) };
                for kk in 0..3 {
                    let src = t as i64 + kk as i64 - 1;
                    if src >= 0 && (src as usize) < frames {
                        row[kk * n_mel..(kk + 1) * n_mel].copy_from_slice(&mel[src as usize * n_mel..(src as usize + 1) * n_mel]);
                    }
                }
            }
        });
        let mut h1 = vec![0f32; frames * d];
        sgemm(&self.conv1.0, &win1, frames, 3 * n_mel, &mut h1, d, Some(&self.conv1.1));
        drop(win1);
        gelu_inplace(&mut h1);
        // conv2 (stride 2)
        let out_frames = frames / 2;
        let mut win2 = vec![0f32; out_frames * 3 * d];
        let w2 = win2.as_mut_ptr() as usize;
        crate::fastops::for_chunks(out_frames, 32, 3 * d, &|rs| {
            for t in rs {
                // SAFETY: rows are disjoint.
                let row = unsafe { std::slice::from_raw_parts_mut((w2 as *mut f32).add(t * 3 * d), 3 * d) };
                for kk in 0..3 {
                    let src = (t * 2 + kk) as i64 - 1;
                    if src >= 0 && (src as usize) < frames {
                        row[kk * d..(kk + 1) * d].copy_from_slice(&h1[src as usize * d..(src as usize + 1) * d]);
                    }
                }
            }
        });
        drop(h1);
        let mut x = vec![0f32; out_frames * d];
        sgemm(&self.conv2.0, &win2, out_frames, 3 * d, &mut x, d, Some(&self.conv2.1));
        gelu_inplace(&mut x);
        for (v, p) in x.iter_mut().zip(&self.enc_pos) {
            *v += p;
        }
        x
    }

    /// Full CPU encoder: mel → final LN'd frames [out_frames × d].
    pub fn encoder_forward(&self, mel: &[f32]) -> Vec<f32> {
        self.encoder_layers(mel, None).expect("an encoder without a deadline runs to its end")
    }

    /// The encoder, `None` when `deadline` passed before one of its layers.
    pub(crate) fn encoder_layers(&self, mel: &[f32], deadline: Option<std::time::Instant>) -> Option<Vec<f32>> {
        let (d, nh, hd) = (self.d, self.n_head, self.hd);
        let mut x = self.conv_stem(mel);
        let t = x.len() / d;
        let n_layers = ojas_core::config::var("OJAS_WHISPER_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(self.enc.len());
        let ffn = self.enc.first().map_or(0, |l| l.fc1.n);
        let mut act = self.act.borrow_mut();
        let mut h = vec![0f32; t * d];
        let mut qkv = vec![0f32; t * 3 * d];
        let mut att = vec![0f32; t * d];
        let mut mid = vec![0f32; t * ffn];
        for ly in self.enc.iter().take(n_layers) {
            if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                return None;
            }
            layernorm_rows(&x, t, d, &ly.attn_ln.0, &ly.attn_ln.1, WHISPER_EPS, &mut h);
            ly.qkv.apply(&mut act, &h, t, d, &mut qkv, false);
            attention_bidir(&qkv, t, nh, hd, &mut att);
            ly.o.apply(&mut act, &att, t, d, &mut x, true);
            layernorm_rows(&x, t, d, &ly.mlp_ln.0, &ly.mlp_ln.1, WHISPER_EPS, &mut h);
            ly.fc1.apply(&mut act, &h, t, d, &mut mid, false);
            gelu_inplace(&mut mid);
            ly.fc2.apply(&mut act, &mid, t, ffn, &mut x, true);
        }
        let mut out = vec![0f32; t * d];
        layernorm_rows(&x, t, d, &self.enc_ln.0, &self.enc_ln.1, WHISPER_EPS, &mut out);
        Some(out)
    }

    /// Precompute the decoder's cross K/V from encoder output frames
    /// [frames × d] and reset the decode state.
    pub fn attach_encoded(&self, x: &[f32]) {
        let d = self.d;
        let frames = x.len() / d;
        let mut act = self.act.borrow_mut();
        let mut xkv = self.xkv.borrow_mut();
        xkv.clear();
        let mut kv = vec![0f32; frames * 2 * d];
        for ly in &self.dec {
            ly.xkv.as_ref().expect("a decoder layer").apply(&mut act, x, frames, d, &mut kv, false);
            let (mut k, mut v) = (Vec::with_capacity(frames * d), Vec::with_capacity(frames * d));
            for r in 0..frames {
                push_f16(&mut k, &kv[r * 2 * d..r * 2 * d + d]);
                push_f16(&mut v, &kv[r * 2 * d + d..(r + 1) * 2 * d]);
            }
            xkv.push((k, v));
        }
        *self.enc_frames.borrow_mut() = frames;
        self.clear_cache();
    }

    fn clear_cache(&self) {
        for (k, v) in self.kv.borrow_mut().iter_mut() {
            k.clear();
            v.clear();
        }
    }

    /// One greedy decode step (suppresses timestamp tokens; v1 has
    /// <|notimestamps|> in the prefix anyway).
    pub fn decode_step(&self, tok: u32, pos: usize) -> u32 {
        let mut logits = self.logits(&self.step_hidden(tok, pos));
        // suppress timestamps + sot-class specials that derail greedy decode.
        // Guard: a missing whisper.token.ts_begin resolves to 0 (meta unwrap_or(0)),
        // which would mask the entire vocab → argmax collapses to token 0. Only
        // suppress a valid timestamp range.
        let ts0 = self.ts_begin as usize;
        if ts0 > 0 && ts0 < self.vocab {
            for t in ts0..self.vocab { logits[t] = f32::MIN; }
        }
        for t in [self.sot, self.lang_en, self.transcribe, self.no_timestamps] {
            logits[t as usize] = f32::MIN;
        }
        crate::cpu_math::argmax(&logits) as u32
    }

    /// Forget the decoded tokens but keep the encoded audio, so the same
    /// window can be decoded again.
    pub fn reset_decoder(&self) {
        self.clear_cache();
    }

    /// Unmasked vocabulary logits of a decoder state from `step_hidden`.
    pub fn logits(&self, h: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.vocab];
        if let Some(q) = &self.tok_q {
            let mut act = self.act.borrow_mut();
            act.quantise(h, 1, self.d, self.d);
            gemm(q, &act, &mut out, self.vocab, Epilogue::default());
        } else {
            let f = self.tok_f.as_ref().expect("token table");
            for (t, o) in out.iter_mut().enumerate() {
                *o = crate::cpu_math::dot_f32(&f[t * self.d..(t + 1) * self.d], h);
            }
        }
        out
    }

    /// Feed one token at `pos`; returns the final-LN'd decoder state [d].
    pub fn step_hidden(&self, tok: u32, pos: usize) -> Vec<f32> {
        let (d, hd, nh) = (self.d, self.hd, self.n_head);
        let frames = *self.enc_frames.borrow();
        let mut x = vec![0f32; d];
        match (&self.tok_q, &self.tok_f) {
            (Some(q), _) => q.dequant_row(tok as usize, &mut x),
            (None, Some(f)) => x.copy_from_slice(&f[tok as usize * d..(tok as usize + 1) * d]),
            _ => unreachable!("the token table is 8-bit or float"),
        }
        for i in 0..d {
            x[i] += self.dec_pos[pos * d + i];
        }
        let mut act = self.act.borrow_mut();
        let mut kv = self.kv.borrow_mut();
        let xkv = self.xkv.borrow();
        let mut h = vec![0f32; d];
        let mut qkv = vec![0f32; 3 * d];
        let mut ao = vec![0f32; d];
        for (l, ly) in self.dec.iter().enumerate() {
            // self attention (causal via cache)
            layernorm_row(&x, &ly.attn_ln.0, &ly.attn_ln.1, WHISPER_EPS, &mut h);
            ly.qkv.apply(&mut act, &h, 1, d, &mut qkv, false);
            let (kc, vc) = &mut kv[l];
            push_f16(kc, &qkv[d..2 * d]);
            push_f16(vc, &qkv[2 * d..3 * d]);
            let seq = kc.len() / d;
            attend_row_f16(&qkv[..d], kc, vc, seq, nh, hd, &mut ao);
            ly.o.apply(&mut act, &ao, 1, d, &mut x, true);
            // cross attention over encoder frames
            let (xl, xb) = ly.x_ln.as_ref().expect("a decoder layer");
            layernorm_row(&x, xl, xb, WHISPER_EPS, &mut h);
            let mut q = vec![0f32; d];
            ly.xq.as_ref().expect("a decoder layer").apply(&mut act, &h, 1, d, &mut q, false);
            let (ck, cv) = &xkv[l];
            attend_row_f16(&q, ck, cv, frames, nh, hd, &mut ao);
            ly.xo.as_ref().expect("a decoder layer").apply(&mut act, &ao, 1, d, &mut x, true);
            // MLP
            layernorm_row(&x, &ly.mlp_ln.0, &ly.mlp_ln.1, WHISPER_EPS, &mut h);
            let mut a = vec![0f32; ly.fc1.n];
            ly.fc1.apply(&mut act, &h, 1, d, &mut a, false);
            gelu_inplace(&mut a);
            ly.fc2.apply(&mut act, &a, 1, ly.fc1.n, &mut x, true);
        }
        let mut out = vec![0f32; d];
        layernorm_row(&x, &self.dec_ln.0, &self.dec_ln.1, WHISPER_EPS, &mut out);
        out
    }

    /// Full greedy transcription of 16 kHz mono PCM: standard chunked decode.
    /// Each 30 s window is encoded and decoded independently (fresh token
    /// budget per window) and the transcripts concatenate in order, so audio
    /// past the first window is not dropped.
    pub fn transcribe(&self, pcm: &[f32]) -> Vec<u32> {
        const WINDOW: usize = CHUNK_FRAMES * HOP; // 30 s of samples
        let mut out = Vec::new();
        let mut start = 0usize;
        loop {
            let end = (start + WINDOW).min(pcm.len());
            let mel = self.log_mel(&pcm[start..end]);
            self.encode(&mel);
            out.extend(self.decode_transcript());
            if end >= pcm.len() {
                break;
            }
            start = end;
        }
        out
    }

    /// Greedy decode after `encode`/`attach_encoded` (public so a GPU
    /// encoder can drive the same decoder).
    pub fn decode_transcript(&self) -> Vec<u32> {
        let prefix = [self.sot, self.lang_en, self.transcribe, self.no_timestamps];
        let mut pos = 0usize;
        let mut last = 0u32;
        for &t in &prefix {
            last = self.decode_step(t, pos);
            pos += 1;
        }
        let mut out = Vec::new();
        while pos < self.n_text_ctx && out.len() < 224 {
            if last == self.eot { break; }
            out.push(last);
            last = self.decode_step(last, pos);
            pos += 1;
        }
        out
    }
}
