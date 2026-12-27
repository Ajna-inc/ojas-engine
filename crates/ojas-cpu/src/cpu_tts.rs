//! Kokoro-82M text to speech on the host: the oracle for the CUDA runner in `ojas-cuda`.
//!
//! The network is StyleTTS2's prosody stack with an ISTFTNet vocoder:
//! * an ALBERT encoder (one layer's weights applied twelve times) over the phoneme ids;
//! * a duration encoder (three bidirectional LSTMs, each followed by a layer norm whose scale
//!   and shift come from the style vector), a bidirectional LSTM and a projection whose sigmoids
//!   sum to the length of each phoneme in frames;
//! * the frames' pitch and energy, from a shared LSTM and two stacks of style-normalised
//!   residual blocks;
//! * a text encoder (embedding, three convolutions with layer norms, a bidirectional LSTM)
//!   that is expanded to frames with the durations;
//! * the decoder: style-normalised residual blocks, then the generator, whose transposed
//!   convolutions, Snake residual blocks and noise branch end in an inverse STFT.
//!
//! Tensors are channel-major `[channel][time]`. The released file stores its convolutions
//! under weight normalisation; it is folded into plain weights on load. Batch size is one.

use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// The size of the model, from `config.json`.
#[derive(Clone, Debug)]
pub struct Config {
    pub n_token: usize,
    pub hidden: usize,
    pub style_dim: usize,
    pub n_layer: usize,
    pub text_kernel: usize,
    pub bert_hidden: usize,
    pub bert_heads: usize,
    pub bert_ffn: usize,
    pub bert_layers: usize,
    pub up_rates: Vec<usize>,
    pub up_kernels: Vec<usize>,
    pub up_channels: usize,
    pub res_kernels: Vec<usize>,
    pub res_dilations: Vec<Vec<usize>>,
    pub n_fft: usize,
    pub hop: usize,
    pub vocab: HashMap<char, usize>,
}

impl Config {
    pub fn from_json(text: &str) -> Result<Config> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let u = |x: &serde_json::Value, what: &str| -> Result<usize> {
            x.as_u64().map(|n| n as usize).ok_or_else(|| anyhow!("config: {what}"))
        };
        let list = |x: &serde_json::Value, what: &str| -> Result<Vec<usize>> {
            x.as_array().ok_or_else(|| anyhow!("config: {what}"))?.iter().map(|e| u(e, what)).collect()
        };
        let (pl, is) = (&v["plbert"], &v["istftnet"]);
        let mut vocab = HashMap::new();
        for (k, id) in v["vocab"].as_object().ok_or_else(|| anyhow!("config: vocab"))? {
            let mut cs = k.chars();
            let (Some(c), None) = (cs.next(), cs.next()) else { bail!("vocab key {k:?} is not one character") };
            vocab.insert(c, u(id, "vocab id")?);
        }
        Ok(Config {
            n_token: u(&v["n_token"], "n_token")?,
            hidden: u(&v["hidden_dim"], "hidden_dim")?,
            style_dim: u(&v["style_dim"], "style_dim")?,
            n_layer: u(&v["n_layer"], "n_layer")?,
            text_kernel: u(&v["text_encoder_kernel_size"], "text_encoder_kernel_size")?,
            bert_hidden: u(&pl["hidden_size"], "hidden_size")?,
            bert_heads: u(&pl["num_attention_heads"], "num_attention_heads")?,
            bert_ffn: u(&pl["intermediate_size"], "intermediate_size")?,
            bert_layers: u(&pl["num_hidden_layers"], "num_hidden_layers")?,
            up_rates: list(&is["upsample_rates"], "upsample_rates")?,
            up_kernels: list(&is["upsample_kernel_sizes"], "upsample_kernel_sizes")?,
            up_channels: u(&is["upsample_initial_channel"], "upsample_initial_channel")?,
            res_kernels: list(&is["resblock_kernel_sizes"], "resblock_kernel_sizes")?,
            res_dilations: is["resblock_dilation_sizes"]
                .as_array()
                .ok_or_else(|| anyhow!("config: resblock_dilation_sizes"))?
                .iter()
                .map(|d| list(d, "dilations"))
                .collect::<Result<_>>()?,
            n_fft: u(&is["gen_istft_n_fft"], "gen_istft_n_fft")?,
            hop: u(&is["gen_istft_hop_size"], "gen_istft_hop_size")?,
            vocab,
        })
    }

    /// Phoneme text to ids, with the start and end marker (id 0) the model expects. Characters
    /// outside the vocabulary are dropped, as the reference does.
    pub fn ids(&self, phonemes: &str) -> Vec<usize> {
        let mut ids = vec![0];
        ids.extend(phonemes.chars().filter_map(|c| self.vocab.get(&c).copied()));
        ids.push(0);
        ids
    }
}

/// A named tensor.
#[derive(Clone)]
pub struct T {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// The state dict with weight normalisation folded in and the wrapper prefixes removed:
/// `decoder.generator.ups.0.weight`, `predictor.lstm.weight_ih_l0`, ...
pub struct Weights {
    pub map: HashMap<String, T>,
}

impl Weights {
    pub fn load(path: &Path) -> Result<Weights> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let mut map: HashMap<String, T> = HashMap::new();
        for (name, t) in ojas_formats::pth::load(&bytes)? {
            let name = name.replace(".module.", ".");
            map.insert(name, T { shape: t.shape, data: t.data });
        }
        let gs: Vec<String> = map.keys().filter(|k| k.ends_with(".weight_g")).cloned().collect();
        for g in gs {
            let base = g.trim_end_matches("_g").to_string();
            let (Some(gt), Some(vt)) = (map.remove(&g), map.remove(&format!("{base}_v"))) else {
                bail!("{g}: weight_g without weight_v")
            };
            let o = vt.shape[0];
            let per = vt.data.len() / o;
            let mut w = vt.data;
            for (i, row) in w.chunks_mut(per).enumerate() {
                let n = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
                let s = (f64::from(gt.data[i]) / n) as f32;
                row.iter_mut().for_each(|x| *x *= s);
            }
            map.insert(base, T { shape: vt.shape, data: w });
        }
        Ok(Weights { map })
    }

    pub fn get(&self, name: &str) -> Result<&[f32]> {
        self.map.get(name).map(|t| t.data.as_slice()).ok_or_else(|| anyhow!("weight {name} missing"))
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.map.get(name).map(|t| t.shape.as_slice()).ok_or_else(|| anyhow!("weight {name} missing"))
    }
}

/// The voice file: one style row (256 numbers) per phoneme count, 1..=510.
pub struct Voice {
    pub rows: Vec<f32>,
}

impl Voice {
    pub fn load(path: &Path) -> Result<Voice> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let mut t = ojas_formats::pth::load(&bytes)?;
        ensure!(t.len() == 1, "a voice file holds one tensor, found {}", t.len());
        let t = t.remove(0).1;
        ensure!(t.data.len() % 256 == 0 && !t.data.is_empty(), "voice shape {:?}", t.shape);
        Ok(Voice { rows: t.data })
    }

    /// The 256-number style for an utterance of `phonemes` phonemes (without the markers).
    pub fn style(&self, phonemes: usize) -> &[f32] {
        let n = self.rows.len() / 256;
        let i = phonemes.saturating_sub(1).min(n - 1);
        &self.rows[i * 256..(i + 1) * 256]
    }
}

// ---------------------------------------------------------------------------------------
// numeric building blocks

fn workers() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(32)
}

/// Run `f(index, chunk)` over equal chunks of `out` on several threads.
fn par_rows(out: &mut [f32], chunk: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = out.len() / chunk.max(1);
    let w = workers().min(rows).max(1);
    if w == 1 {
        out.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
        return;
    }
    let per = rows.div_ceil(w);
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(per * chunk).enumerate() {
            let f = &f;
            s.spawn(move || part.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(k * per + i, c)));
        }
    });
}

/// `y[t][n] = x[t][:] . w[n][:] + b[n]` for `x` `[t][k]`.
pub fn linear(x: &[f32], t: usize, k: usize, w: &[f32], b: Option<&[f32]>, n: usize) -> Vec<f32> {
    let mut y = vec![0f32; t * n];
    if t >= 4 && n >= 3 {
        crate::tts_simd::linear(x, t, k, w, b, n, &mut y);
        return y;
    }
    par_rows(&mut y, n, |ti, row| {
        let xr = &x[ti * k..(ti + 1) * k];
        for (ni, o) in row.iter_mut().enumerate() {
            let wr = &w[ni * k..(ni + 1) * k];
            let mut a = [0f32; 8];
            let (xc, wc) = (xr.chunks_exact(8), wr.chunks_exact(8));
            let tail: f32 = xc.remainder().iter().zip(wc.remainder()).map(|(p, q)| p * q).sum();
            for (xs, ws) in xc.zip(wc) {
                for j in 0..8 {
                    a[j] += xs[j] * ws[j];
                }
            }
            *o = a.iter().sum::<f32>() + tail + b.map_or(0.0, |b| b[ni]);
        }
    });
    y
}

pub fn transpose(x: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for i in 0..r {
        for j in 0..c {
            y[j * r + i] = x[i * c + j];
        }
    }
    y
}

/// A convolution's shape.
#[derive(Clone, Copy)]
pub struct ConvSpec {
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
    pub groups: usize,
}

/// 1-D convolution, `x` `[cin][t]`, `w` `[cout][cin / groups][k]`; returns `[cout][tout]`.
pub fn conv1d(x: &[f32], t: usize, w: &[f32], b: Option<&[f32]>, s: ConvSpec) -> (Vec<f32>, usize) {
    let tout = (t + 2 * s.pad - s.dil * (s.k - 1) - 1) / s.stride + 1;
    let (cg, og) = (s.cin / s.groups, s.cout / s.groups);
    let mut y = vec![0f32; s.cout * tout];
    if s.groups == 1 && s.stride == 1 {
        // implicit product: the zero-padded input rows are the right operand
        let ldp = t + 2 * s.pad + 16;
        let mut xp = vec![0f32; s.cin * ldp];
        par_rows(&mut xp, ldp, |ci, row| row[s.pad..s.pad + t].copy_from_slice(&x[ci * t..(ci + 1) * t]));
        let boff: Vec<usize> = (0..s.cin).flat_map(|ci| (0..s.k).map(move |kk| ci * ldp + kk * s.dil)).collect();
        crate::tts_simd::gemm_b(w, s.cin * s.k, s.cout, s.cin * s.k, &boff, &xp, tout, &mut y, tout, b);
        return (y, tout);
    }
    par_rows(&mut y, tout, |co, row| {
        let g = co / og;
        if let Some(b) = b {
            row.fill(b[co]);
        }
        for ci in 0..cg {
            let xr = &x[(g * cg + ci) * t..(g * cg + ci + 1) * t];
            for kk in 0..s.k {
                let wv = w[(co * cg + ci) * s.k + kk];
                // output positions whose input index to * stride + kk * dil - pad is inside
                let off = kk * s.dil;
                let lo = if off >= s.pad { 0 } else { (s.pad - off).div_ceil(s.stride) };
                let hi_in = t + s.pad; // exclusive bound of to * stride + off
                if hi_in <= off {
                    continue;
                }
                let hi = ((hi_in - off - 1) / s.stride + 1).min(tout);
                for to in lo..hi {
                    row[to] += wv * xr[to * s.stride + off - s.pad];
                }
            }
        }
    });
    (y, tout)
}

/// Transposed 1-D convolution, `w` `[cin][cout / groups][k]`.
pub fn conv_transpose1d(x: &[f32], t: usize, w: &[f32], b: Option<&[f32]>, s: ConvSpec, out_pad: usize) -> (Vec<f32>, usize) {
    let tout = (t - 1) * s.stride + s.dil * (s.k - 1) + out_pad + 1 - 2 * s.pad;
    let (cg, og) = (s.cin / s.groups, s.cout / s.groups);
    let mut y = vec![0f32; s.cout * tout];
    if s.groups == 1 && s.dil == 1 {
        // one product of the repacked weights [(co, kk)][ci] with x, then the columns are added
        // into place
        let (cin, cout, kk) = (s.cin, s.cout, s.k);
        let mut a = vec![0f32; cout * kk * cin];
        par_rows(&mut a, kk * cin, |co, blk| {
            for ci in 0..cin {
                for q in 0..kk {
                    blk[q * cin + ci] = w[(ci * cout + co) * kk + q];
                }
            }
        });
        let ldb = t + 16;
        let mut xp = vec![0f32; cin * ldb];
        par_rows(&mut xp, ldb, |ci, row| row[..t].copy_from_slice(&x[ci * t..(ci + 1) * t]));
        let boff: Vec<usize> = (0..cin).map(|ci| ci * ldb).collect();
        let mut cols = vec![0f32; cout * kk * t];
        crate::tts_simd::gemm_b(&a, cin, cout * kk, cin, &boff, &xp, t, &mut cols, t, None);
        par_rows(&mut y, tout, |co, row| {
            if let Some(b) = b {
                row.fill(b[co]);
            }
            for q in 0..kk {
                let src = &cols[(co * kk + q) * t..(co * kk + q + 1) * t];
                for (ti, &v) in src.iter().enumerate() {
                    let p = ti * s.stride + q;
                    if p >= s.pad && p - s.pad < tout {
                        row[p - s.pad] += v;
                    }
                }
            }
        });
        return (y, tout);
    }
    par_rows(&mut y, tout, |co, row| {
        let g = co / og;
        let col = co % og;
        if let Some(b) = b {
            row.fill(b[co]);
        }
        for ci in 0..cg {
            let ic = g * cg + ci;
            let xr = &x[ic * t..(ic + 1) * t];
            for kk in 0..s.k {
                let wv = w[(ic * og + col) * s.k + kk];
                for (ti, &xv) in xr.iter().enumerate() {
                    let p = ti * s.stride + kk * s.dil;
                    if p >= s.pad && p - s.pad < tout {
                        row[p - s.pad] += wv * xv;
                    }
                }
            }
        }
    });
    (y, tout)
}

pub fn leaky(x: &mut [f32], slope: f32) {
    x.iter_mut().for_each(|v| {
        if *v < 0.0 {
            *v *= slope
        }
    });
}

/// Per-channel normalisation over time with learned scale and shift (`InstanceNorm1d`, affine).
fn instance_norm(x: &mut [f32], c: usize, t: usize, w: &[f32], b: &[f32]) {
    for ci in 0..c {
        let r = &mut x[ci * t..(ci + 1) * t];
        let mean = r.iter().map(|&v| f64::from(v)).sum::<f64>() / t as f64;
        let var = r.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / t as f64;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for v in r.iter_mut() {
            *v = ((f64::from(*v) - mean) * inv) as f32 * w[ci] + b[ci];
        }
    }
}

/// Layer norm over the channel axis of a `[time][channel]` array.
fn layer_norm_rows(x: &mut [f32], c: usize, w: Option<&[f32]>, b: Option<&[f32]>, eps: f64) {
    for r in x.chunks_mut(c) {
        let mean = r.iter().map(|&v| f64::from(v)).sum::<f64>() / c as f64;
        let var = r.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / c as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, v) in r.iter_mut().enumerate() {
            let mut o = ((f64::from(*v) - mean) * inv) as f32;
            if let Some(w) = w {
                o *= w[i];
            }
            if let Some(b) = b {
                o += b[i];
            }
            *v = o;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A bidirectional LSTM over `x` `[t][input]`; returns `[t][2 * hidden]`. `p` is the prefix of
/// `weight_ih_l0` and friends.
fn bilstm(w: &Weights, p: &str, x: &[f32], t: usize, input: usize, hidden: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; t * 2 * hidden];
    let dir = |suffix: &str| -> Result<Vec<f32>> {
        let wih = w.get(&format!("{p}.weight_ih_l0{suffix}"))?;
        let whh = w.get(&format!("{p}.weight_hh_l0{suffix}"))?;
        let bih = w.get(&format!("{p}.bias_ih_l0{suffix}"))?;
        let bhh = w.get(&format!("{p}.bias_hh_l0{suffix}"))?;
        let bias: Vec<f32> = bih.iter().zip(bhh).map(|(a, b)| a + b).collect();
        let gates_x = linear(x, t, input, wih, Some(&bias), 4 * hidden);
        let mut h = vec![0f32; hidden];
        let mut c = vec![0f32; hidden];
        let mut hs = vec![0f32; t * hidden];
        let mut g = vec![0f32; 4 * hidden];
        for step in 0..t {
            let ti = if suffix.is_empty() { step } else { t - 1 - step };
            g.copy_from_slice(&gates_x[ti * 4 * hidden..(ti + 1) * 4 * hidden]);
            for (gi, gv) in g.iter_mut().enumerate() {
                let row = &whh[gi * hidden..(gi + 1) * hidden];
                *gv += row.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
            }
            for j in 0..hidden {
                let (i, f, gg, o) = (sigmoid(g[j]), sigmoid(g[hidden + j]), g[2 * hidden + j].tanh(), sigmoid(g[3 * hidden + j]));
                c[j] = f * c[j] + i * gg;
                h[j] = o * c[j].tanh();
            }
            hs[ti * hidden..(ti + 1) * hidden].copy_from_slice(&h);
        }
        Ok(hs)
    };
    let (fwd, bwd) = std::thread::scope(|s| {
        let a = s.spawn(|| dir(""));
        let b = dir("_reverse");
        (a.join().expect("lstm thread"), b)
    });
    let (fwd, bwd) = (fwd?, bwd?);
    for ti in 0..t {
        out[ti * 2 * hidden..ti * 2 * hidden + hidden].copy_from_slice(&fwd[ti * hidden..(ti + 1) * hidden]);
        out[ti * 2 * hidden + hidden..(ti + 1) * 2 * hidden].copy_from_slice(&bwd[ti * hidden..(ti + 1) * hidden]);
    }
    Ok(out)
}

/// `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`
fn gelu_new(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

// ---------------------------------------------------------------------------------------
// the random sources of the vocoder

/// Where the vocoder's noise comes from: none (the golden tests), or a seeded generator.
#[derive(Clone)]
pub enum Noise {
    Off,
    Seed(u64),
    /// the initial phases of the nine harmonics, and the noise added to every sample of every
    /// harmonic, `[sample][9]`, drawn by the caller
    Given { ini: Vec<f32>, sine: Vec<f32> },
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.uniform().max(1e-7), self.uniform());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
    }
}

/// What a forward pass returns besides the audio, kept for the golden tests.
#[derive(Default)]
pub struct Stages {
    pub bert: Vec<f32>,
    pub d: Vec<f32>,
    pub duration: Vec<f32>,
    pub pred_dur: Vec<usize>,
    pub en: Vec<f32>,
    pub f0: Vec<f32>,
    pub n: Vec<f32>,
    pub t_en: Vec<f32>,
    pub asr: Vec<f32>,
    pub dec_encode: Vec<f32>,
    pub dec_decode: Vec<f32>,
    pub har_source: Vec<f32>,
    pub har: Vec<f32>,
    pub conv_post: Vec<f32>,
    /// the generator's inner tensors by name, for the golden tests
    pub taps: Vec<(String, Vec<f32>)>,
}

/// The loaded model.
pub struct Kokoro {
    pub cfg: Config,
    pub w: Weights,
}

impl Kokoro {
    pub fn load(dir: &Path) -> Result<Kokoro> {
        let cfg = Config::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        let w = Weights::load(&dir.join("kokoro-v1_0.pth"))?;
        Ok(Kokoro { cfg, w })
    }

    fn wt(&self, name: &str) -> Result<&[f32]> {
        self.w.get(name)
    }

    /// The ALBERT encoder: ids to `[t][768]`.
    pub fn bert(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let t = ids.len();
        let emb = 128;
        let (we, pe, te) = (self.wt("bert.embeddings.word_embeddings.weight")?, self.wt("bert.embeddings.position_embeddings.weight")?, self.wt("bert.embeddings.token_type_embeddings.weight")?);
        let mut x = vec![0f32; t * emb];
        for (i, &id) in ids.iter().enumerate() {
            for j in 0..emb {
                x[i * emb + j] = we[id * emb + j] + pe[i * emb + j] + te[j];
            }
        }
        layer_norm_rows(&mut x, emb, Some(self.wt("bert.embeddings.LayerNorm.weight")?), Some(self.wt("bert.embeddings.LayerNorm.bias")?), 1e-12);
        let h = c.bert_hidden;
        let mut x = linear(&x, t, emb, self.wt("bert.encoder.embedding_hidden_mapping_in.weight")?, Some(self.wt("bert.encoder.embedding_hidden_mapping_in.bias")?), h);
        let l = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let (heads, hd) = (c.bert_heads, h / c.bert_heads);
        for _ in 0..c.bert_layers {
            let q = linear(&x, t, h, self.wt(&format!("{l}.attention.query.weight"))?, Some(self.wt(&format!("{l}.attention.query.bias"))?), h);
            let k = linear(&x, t, h, self.wt(&format!("{l}.attention.key.weight"))?, Some(self.wt(&format!("{l}.attention.key.bias"))?), h);
            let v = linear(&x, t, h, self.wt(&format!("{l}.attention.value.weight"))?, Some(self.wt(&format!("{l}.attention.value.bias"))?), h);
            let mut ctx = vec![0f32; t * h];
            let scale = 1.0 / (hd as f32).sqrt();
            for hh in 0..heads {
                for i in 0..t {
                    let qi = &q[i * h + hh * hd..i * h + (hh + 1) * hd];
                    let mut sc: Vec<f32> = (0..t)
                        .map(|j| qi.iter().zip(&k[j * h + hh * hd..j * h + (hh + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() * scale)
                        .collect();
                    let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                    let mut z = 0.0;
                    sc.iter_mut().for_each(|s| {
                        *s = (*s - m).exp();
                        z += *s
                    });
                    for j in 0..t {
                        let p = sc[j] / z;
                        for d in 0..hd {
                            ctx[i * h + hh * hd + d] += p * v[j * h + hh * hd + d];
                        }
                    }
                }
            }
            let mut a = linear(&ctx, t, h, self.wt(&format!("{l}.attention.dense.weight"))?, Some(self.wt(&format!("{l}.attention.dense.bias"))?), h);
            a.iter_mut().zip(&x).for_each(|(o, r)| *o += r);
            layer_norm_rows(&mut a, h, Some(self.wt(&format!("{l}.attention.LayerNorm.weight"))?), Some(self.wt(&format!("{l}.attention.LayerNorm.bias"))?), 1e-12);
            let mut f = linear(&a, t, h, self.wt(&format!("{l}.ffn.weight"))?, Some(self.wt(&format!("{l}.ffn.bias"))?), c.bert_ffn);
            f.iter_mut().for_each(|v| *v = gelu_new(*v));
            let mut o = linear(&f, t, c.bert_ffn, self.wt(&format!("{l}.ffn_output.weight"))?, Some(self.wt(&format!("{l}.ffn_output.bias"))?), h);
            o.iter_mut().zip(&a).for_each(|(p, r)| *p += r);
            layer_norm_rows(&mut o, h, Some(self.wt(&format!("{l}.full_layer_layer_norm.weight"))?), Some(self.wt(&format!("{l}.full_layer_layer_norm.bias"))?), 1e-12);
            x = o;
        }
        Ok(x)
    }

    /// Style-driven scale and shift of an instance norm: `fc(s)` is `[gamma | beta]`.
    fn adain(&self, p: &str, x: &mut [f32], c: usize, t: usize, s: &[f32]) -> Result<()> {
        let sd = self.cfg.style_dim;
        let h = linear(s, 1, sd, self.wt(&format!("{p}.fc.weight"))?, Some(self.wt(&format!("{p}.fc.bias"))?), 2 * c);
        // the file carries no affine terms for these norms: they are the identity
        let ones = vec![1f32; c];
        let zeros = vec![0f32; c];
        let nw = self.w.map.get(&format!("{p}.norm.weight")).map_or(&ones[..], |t| &t.data);
        let nb = self.w.map.get(&format!("{p}.norm.bias")).map_or(&zeros[..], |t| &t.data);
        instance_norm(x, c, t, nw, nb);
        for ci in 0..c {
            let (g, b) = (1.0 + h[ci], h[c + ci]);
            x[ci * t..(ci + 1) * t].iter_mut().for_each(|v| *v = g * *v + b);
        }
        Ok(())
    }

    fn conv_w(&self, p: &str, s: ConvSpec, x: &[f32], t: usize) -> Result<(Vec<f32>, usize)> {
        let b = self.w.map.get(&format!("{p}.bias")).map(|t| t.data.as_slice());
        Ok(conv1d(x, t, self.wt(&format!("{p}.weight"))?, b, s))
    }

    fn c1(cin: usize, cout: usize, k: usize) -> ConvSpec {
        ConvSpec { cin, cout, k, stride: 1, pad: (k - 1) / 2, dil: 1, groups: 1 }
    }

    /// `AdainResBlk1d`: two style-normalised convolutions with a (possibly upsampling) shortcut.
    fn res_blk(&self, p: &str, x: &[f32], din: usize, dout: usize, t: usize, up: bool, s: &[f32]) -> Result<(Vec<f32>, usize)> {
        let mut r = x.to_vec();
        self.adain(&format!("{p}.norm1"), &mut r, din, t, s)?;
        leaky(&mut r, 0.2);
        let mut tt = t;
        if up {
            let spec = ConvSpec { cin: din, cout: din, k: 3, stride: 2, pad: 1, dil: 1, groups: din };
            let (y, n) = conv_transpose1d(&r, t, self.wt(&format!("{p}.pool.weight"))?, Some(self.wt(&format!("{p}.pool.bias"))?), spec, 1);
            r = y;
            tt = n;
        }
        let (mut r, _) = self.conv_w(&format!("{p}.conv1"), Self::c1(din, dout, 3), &r, tt)?;
        self.adain(&format!("{p}.norm2"), &mut r, dout, tt, s)?;
        leaky(&mut r, 0.2);
        let (mut r, _) = self.conv_w(&format!("{p}.conv2"), Self::c1(dout, dout, 3), &r, tt)?;
        // shortcut
        let mut sc = x.to_vec();
        if up {
            let mut u = vec![0f32; din * tt];
            for ci in 0..din {
                for i in 0..tt {
                    u[ci * tt + i] = sc[ci * t + i / 2];
                }
            }
            sc = u;
        }
        if din != dout {
            sc = conv1d(&sc, tt, self.wt(&format!("{p}.conv1x1.weight"))?, None, Self::c1(din, dout, 1)).0;
        }
        let k = std::f32::consts::FRAC_1_SQRT_2;
        r.iter_mut().zip(&sc).for_each(|(a, b)| *a = (*a + b) * k);
        Ok((r, tt))
    }

    /// `AdaINResBlock1`, the generator's Snake residual block.
    fn snake_blk(&self, p: &str, x: &[f32], ch: usize, t: usize, k: usize, dil: &[usize], s: &[f32]) -> Result<Vec<f32>> {
        let mut x = x.to_vec();
        for i in 0..3 {
            let mut xt = x.clone();
            for (stage, d) in [(1, dil[i]), (2, 1)] {
                let (an, cn, al) = if stage == 1 { ("adain1", "convs1", "alpha1") } else { ("adain2", "convs2", "alpha2") };
                self.adain(&format!("{p}.{an}.{i}"), &mut xt, ch, t, s)?;
                let a = self.wt(&format!("{p}.{al}.{i}"))?;
                for ci in 0..ch {
                    let al = a[ci];
                    xt[ci * t..(ci + 1) * t].iter_mut().for_each(|v| {
                        let sn = (al * *v).sin();
                        *v += sn * sn / al
                    });
                }
                let spec = ConvSpec { cin: ch, cout: ch, k, stride: 1, pad: (k * d - d) / 2, dil: d, groups: 1 };
                xt = self.conv_w(&format!("{p}.{cn}.{i}"), spec, &xt, t)?.0;
            }
            x.iter_mut().zip(&xt).for_each(|(a, b)| *a += b);
        }
        Ok(x)
    }

    /// Phoneme ids and a style row to audio at 24 kHz, with the durations (frames per id).
    pub fn forward(&self, ids: &[usize], style: &[f32], speed: f32, noise: Noise, stages: Option<&mut Stages>) -> Result<Vec<f32>> {
        let c = &self.cfg;
        ensure!(style.len() == 256 && ids.len() >= 3 && ids.len() <= 512, "ids {} style {}", ids.len(), style.len());
        let (ref_dec, s) = (&style[..128], &style[128..]);
        let t = ids.len();
        let hid = c.hidden;
        let mut st = Stages::default();

        // prosody text features
        let bert = self.bert(ids)?;
        let d_en = linear(&bert, t, c.bert_hidden, self.wt("bert_encoder.weight")?, Some(self.wt("bert_encoder.bias")?), hid);
        st.bert = bert;
        // duration encoder: [t][hid] -> [t][hid + style]
        let sd = c.style_dim;
        let mut x = d_en;
        let mut cat = vec![0f32; t * (hid + sd)];
        let fill = |x: &[f32], cat: &mut [f32]| {
            for i in 0..t {
                cat[i * (hid + sd)..i * (hid + sd) + hid].copy_from_slice(&x[i * hid..(i + 1) * hid]);
                cat[i * (hid + sd) + hid..(i + 1) * (hid + sd)].copy_from_slice(s);
            }
        };
        fill(&x, &mut cat);
        for l in 0..c.n_layer {
            x = bilstm(&self.w, &format!("predictor.text_encoder.lstms.{}", 2 * l), &cat, t, hid + sd, hid / 2)?;
            let fc = format!("predictor.text_encoder.lstms.{}.fc", 2 * l + 1);
            let h = linear(s, 1, sd, self.wt(&format!("{fc}.weight"))?, Some(self.wt(&format!("{fc}.bias"))?), 2 * hid);
            layer_norm_rows(&mut x, hid, None, None, 1e-5);
            for i in 0..t {
                for j in 0..hid {
                    x[i * hid + j] = (1.0 + h[j]) * x[i * hid + j] + h[hid + j];
                }
            }
            fill(&x, &mut cat);
        }
        let d = cat.clone(); // [t][hid + sd]
        let xl = bilstm(&self.w, "predictor.lstm", &d, t, hid + sd, hid / 2)?;
        let dp = linear(&xl, t, hid, self.wt("predictor.duration_proj.linear_layer.weight")?, Some(self.wt("predictor.duration_proj.linear_layer.bias")?), 50);
        let duration: Vec<f32> = (0..t).map(|i| dp[i * 50..(i + 1) * 50].iter().map(|&v| sigmoid(v)).sum::<f32>() / speed).collect();
        let pred_dur: Vec<usize> = duration.iter().map(|&v| (round_even(v) as i64).max(1) as usize).collect();
        let frames: usize = pred_dur.iter().sum();
        let mut token_of = Vec::with_capacity(frames);
        for (i, &n) in pred_dur.iter().enumerate() {
            token_of.extend(std::iter::repeat(i).take(n));
        }
        // en = d^T expanded: [hid + sd][frames]
        let dim = hid + sd;
        let mut en = vec![0f32; dim * frames];
        for (f, &tk) in token_of.iter().enumerate() {
            for ch in 0..dim {
                en[ch * frames + f] = d[tk * dim + ch];
            }
        }
        // pitch and energy
        let en_t = transpose(&en, dim, frames);
        let sh = bilstm(&self.w, "predictor.shared", &en_t, frames, dim, hid / 2)?;
        let sh_c = transpose(&sh, frames, hid);
        let branch = |name: &str| -> Result<Vec<f32>> {
            let (mut y, mut n) = (sh_c.clone(), frames);
            let dims = [(hid, hid, false), (hid, hid / 2, true), (hid / 2, hid / 2, false)];
            for (i, &(a, b, up)) in dims.iter().enumerate() {
                let (r, nn) = self.res_blk(&format!("predictor.{name}.{i}"), &y, a, b, n, up, s)?;
                y = r;
                n = nn;
            }
            Ok(conv1d(&y, n, self.wt(&format!("predictor.{name}_proj.weight"))?, Some(self.wt(&format!("predictor.{name}_proj.bias"))?), Self::c1(hid / 2, 1, 1)).0)
        };
        let f0 = branch("F0")?;
        let nrg = branch("N")?;
        // text features expanded to frames
        let t_en = self.text_encoder(ids)?; // [hid][t]
        let mut asr = vec![0f32; hid * frames];
        for ch in 0..hid {
            for (f, &tk) in token_of.iter().enumerate() {
                asr[ch * frames + f] = t_en[ch * t + tk];
            }
        }
        // decoder
        let dc = |name: &str| format!("decoder.{name}");
        let stride2 = |k| ConvSpec { cin: 1, cout: 1, k, stride: 2, pad: 1, dil: 1, groups: 1 };
        let f0c = self.conv_w(&dc("F0_conv"), stride2(3), &f0, 2 * frames)?.0;
        let nc = self.conv_w(&dc("N_conv"), stride2(3), &nrg, 2 * frames)?.0;
        let mut x = asr.clone();
        x.extend_from_slice(&f0c);
        x.extend_from_slice(&nc);
        let (enc, _) = self.res_blk(&dc("encode"), &x, hid + 2, 1024, frames, false, ref_dec)?;
        let asr_res = conv1d(&asr, frames, self.wt("decoder.asr_res.0.weight")?, Some(self.wt("decoder.asr_res.0.bias")?), Self::c1(hid, 64, 1)).0;
        let mut x = enc.clone();
        let mut n = frames;
        for i in 0..4 {
            let mut inp = x.clone();
            inp.extend_from_slice(&asr_res);
            inp.extend_from_slice(&f0c);
            inp.extend_from_slice(&nc);
            let (dout, up) = if i == 3 { (512, true) } else { (1024, false) };
            let (r, nn) = self.res_blk(&dc(&format!("decode.{i}")), &inp, 1024 + 2 + 64, dout, n, up, ref_dec)?;
            x = r;
            n = nn;
        }
        let har = self.source(&f0, 300, noise)?;
        let audio = self.generator(&x, n, ref_dec, har, &mut st)?;
        st.d = d;
        st.duration = duration;
        st.pred_dur = pred_dur;
        st.en = en;
        st.f0 = f0;
        st.n = nrg;
        st.t_en = t_en;
        st.asr = asr;
        st.dec_encode = enc;
        st.dec_decode = x;
        if let Some(o) = stages {
            *o = st;
        }
        Ok(audio)
    }

    /// The text encoder: ids to `[hid][t]`.
    pub fn text_encoder(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (t, hid) = (ids.len(), c.hidden);
        let emb = self.wt("text_encoder.embedding.weight")?;
        let mut x = vec![0f32; hid * t];
        for (i, &id) in ids.iter().enumerate() {
            for ch in 0..hid {
                x[ch * t + i] = emb[id * hid + ch];
            }
        }
        for l in 0..c.n_layer {
            let spec = ConvSpec { cin: hid, cout: hid, k: c.text_kernel, stride: 1, pad: (c.text_kernel - 1) / 2, dil: 1, groups: 1 };
            let (y, _) = self.conv_w(&format!("text_encoder.cnn.{l}.0"), spec, &x, t)?;
            let mut r = transpose(&y, hid, t);
            layer_norm_rows(&mut r, hid, Some(self.wt(&format!("text_encoder.cnn.{l}.1.gamma"))?), Some(self.wt(&format!("text_encoder.cnn.{l}.1.beta"))?), 1e-5);
            leaky(&mut r, 0.2);
            x = transpose(&r, t, hid);
        }
        let r = transpose(&x, hid, t);
        let o = bilstm(&self.w, "text_encoder.lstm", &r, t, hid, hid / 2)?;
        Ok(transpose(&o, t, hid))
    }

    /// The ISTFTNet generator: decoder features `[512][n]`, the style and the excitation from
    /// [`Kokoro::source`] to samples.
    pub fn generator(&self, x: &[f32], n: usize, s: &[f32], har: Vec<f32>, st: &mut Stages) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let nf = c.n_fft;
        let bins = nf / 2 + 1;
        // STFT of the source: [2 * bins][frames]
        let (har_in, frames_h) = stft(&har, nf, c.hop);
        st.har_source = har;
        st.har = har_in.clone();
        self.generator_spec(x, n, s, &har_in, frames_h, st)
    }

    /// The generator from the excitation's STFT (magnitudes, then angles; `[22][frames]`).
    pub fn generator_spec(&self, x: &[f32], n: usize, s: &[f32], har_in: &[f32], frames_h: usize, st: &mut Stages) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let nf = c.n_fft;
        let bins = nf / 2 + 1;
        let g = |name: &str| format!("decoder.generator.{name}");
        let mut x = x.to_vec();
        let (mut ch, mut t) = (c.up_channels, n);
        let nup = c.up_rates.len();
        for i in 0..nup {
            leaky(&mut x, 0.1);
            let cout = c.up_channels >> (i + 1);
            // noise branch
            let rest: usize = c.up_rates[i + 1..].iter().product();
            let (kk, stride, pad) = if i + 1 < nup { (rest * 2, rest, (rest + 1) / 2) } else { (1, 1, 0) };
            let spec = ConvSpec { cin: 2 * bins, cout, k: kk, stride, pad, dil: 1, groups: 1 };
            let (xs, tn) = self.conv_w(&g(&format!("noise_convs.{i}")), spec, har_in, frames_h)?;
            st.taps.push((format!("gen{i}_noise_convs"), xs.clone()));
            let nk = if i + 1 < nup { 7 } else { 11 };
            let xs = self.snake_blk(&g(&format!("noise_res.{i}")), &xs, cout, tn, nk, &[1, 3, 5], s)?;
            st.taps.push((format!("gen{i}_noise_res"), xs.clone()));
            // upsample
            let (k, u) = (c.up_kernels[i], c.up_rates[i]);
            let spec = ConvSpec { cin: ch, cout, k, stride: u, pad: (k - u) / 2, dil: 1, groups: 1 };
            let (mut y, mut ty) = conv_transpose1d(&x, t, self.wt(&g(&format!("ups.{i}.weight")))?, Some(self.wt(&g(&format!("ups.{i}.bias")))?), spec, 0);
            st.taps.push((format!("gen{i}_ups"), y.clone()));
            if i == nup - 1 {
                // reflection pad of one on the left
                let mut p = vec![0f32; cout * (ty + 1)];
                for r in 0..cout {
                    p[r * (ty + 1)] = y[r * ty + 1];
                    p[r * (ty + 1) + 1..(r + 1) * (ty + 1)].copy_from_slice(&y[r * ty..(r + 1) * ty]);
                }
                y = p;
                ty += 1;
            }
            ensure!(ty == tn, "noise branch {tn} against {ty}");
            y.iter_mut().zip(&xs).for_each(|(a, b)| *a += b);
            let mut acc = vec![0f32; y.len()];
            for j in 0..c.res_kernels.len() {
                let r = self.snake_blk(&g(&format!("resblocks.{}", i * c.res_kernels.len() + j)), &y, cout, ty, c.res_kernels[j], &c.res_dilations[j], s)?;
                if j == 0 {
                    st.taps.push((format!("gen{i}_res0"), r.clone()));
                }
                acc.iter_mut().zip(&r).for_each(|(a, b)| *a += b);
            }
            let inv = 1.0 / c.res_kernels.len() as f32;
            acc.iter_mut().for_each(|v| *v *= inv);
            x = acc;
            ch = cout;
            t = ty;
        }
        leaky(&mut x, 0.01);
        let (post, tp) = self.conv_w(&g("conv_post"), Self::c1(ch, nf + 2, 7), &x, t)?;
        st.conv_post = post.clone();
        let mut mag = vec![0f32; bins * tp];
        let mut ph = vec![0f32; bins * tp];
        for b in 0..bins {
            for i in 0..tp {
                mag[b * tp + i] = post[b * tp + i].exp();
                ph[b * tp + i] = post[(bins + b) * tp + i].sin();
            }
        }
        Ok(istft(&mag, &ph, tp, nf, c.hop))
    }

    /// `SourceModuleHnNSF`: the pitch curve (one value per decoder frame at twice the text frame
    /// rate) to a one-channel excitation of `len(f0) * up_total` samples.
    pub fn source(&self, f0: &[f32], up: usize, noise: Noise) -> Result<Vec<f32>> {
        let n = f0.len() * up;
        let h = 9usize;
        let mut rng = match noise {
            Noise::Seed(s) => Some(Rng(s | 1)),
            _ => None,
        };
        // the starting phase of each harmonic (none for the fundamental)
        let mut ini = [0f32; 9];
        if let Some(r) = rng.as_mut() {
            ini.iter_mut().skip(1).for_each(|v| *v = r.uniform());
        }
        if let Noise::Given { ini: g, .. } = &noise {
            ini.copy_from_slice(&g[..9]);
        }
        let m = f0.len(); // coarse points: n / up
        let mut sines = vec![0f32; h * n];
        for hi in 0..h {
            // the reference runs this chain in f32, with the running sum in double; the
            // phase is long enough that the rounding is part of the result, so it is repeated
            let radv: Vec<f32> = (0..n)
                .map(|i| {
                    let v = (f0[i / up] * (hi + 1) as f32) / 24000.0;
                    let mut r = v - (v / 1.0).floor();
                    if i == 0 {
                        r += ini[hi];
                    }
                    r
                })
                .collect();
            let lin = |src: &[f32], dst_len: usize, scale: f32| -> Vec<f32> {
                (0..dst_len)
                    .map(|d| {
                        let p = ((d as f32 + 0.5) * scale - 0.5).max(0.0);
                        let i0 = (p.floor() as usize).min(src.len() - 1);
                        let i1 = (i0 + 1).min(src.len() - 1);
                        let l = p - i0 as f32;
                        src[i0] * (1.0 - l) + src[i1] * l
                    })
                    .collect()
            };
            let coarse = lin(&radv, m, up as f32);
            // the running sum is kept in double and rounded as it is stored
            let mut cum = 0f64;
            let phase: Vec<f32> = coarse
                .iter()
                .map(|v| {
                    cum += f64::from(*v);
                    (cum as f32) * 2.0 * std::f32::consts::PI * up as f32
                })
                .collect();
            let fine = lin(&phase, n, 1.0 / up as f32);
            for (i, p) in fine.iter().enumerate() {
                sines[hi * n + i] = p.sin() * 0.1;
            }
        }
        let (lw, lb) = (self.wt("decoder.generator.m_source.l_linear.weight")?, self.wt("decoder.generator.m_source.l_linear.bias")?);
        let mut out = vec![0f32; n];
        for i in 0..n {
            let voiced = f0[i / up] > 10.0;
            let uv = if voiced { 1.0 } else { 0.0 };
            let amp = if voiced { 0.003 } else { 0.1 / 3.0 };
            let mut a = lb[0];
            for hi in 0..h {
                let nz = match &noise {
                    Noise::Given { sine, .. } => sine[i * 9 + hi],
                    _ => rng.as_mut().map_or(0.0, |r| r.normal()),
                } * amp;
                a += lw[hi] * (sines[hi * n + i] * uv + nz);
            }
            out[i] = a.tanh();
        }
        Ok(out)
    }
}

/// `torch.round`: halves go to the even neighbour.
pub fn round_even(v: f32) -> f32 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos() as f32).collect()
}

/// `torch.stft` with a centred Hann window, reflect padding: magnitudes then angles,
/// `[2 * bins][frames]`.
pub fn stft(x: &[f32], nf: usize, hop: usize) -> (Vec<f32>, usize) {
    let bins = nf / 2 + 1;
    let pad = nf / 2;
    let n = x.len();
    let mut p = Vec::with_capacity(n + 2 * pad);
    p.extend((1..=pad).rev().map(|i| x[i]));
    p.extend_from_slice(x);
    p.extend((0..pad).map(|i| x[n - 2 - i]));
    let frames = 1 + n / hop;
    let w = hann(nf);
    let mut out = vec![0f32; 2 * bins * frames];
    for f in 0..frames {
        let seg: Vec<f32> = (0..nf).map(|i| p[f * hop + i] * w[i]).collect();
        for b in 0..bins {
            let (mut re, mut im) = (0f64, 0f64);
            for (i, &v) in seg.iter().enumerate() {
                let a = 2.0 * std::f64::consts::PI * (b * i % nf) as f64 / nf as f64;
                re += f64::from(v) * a.cos();
                im -= f64::from(v) * a.sin();
            }
            out[b * frames + f] = (re * re + im * im).sqrt() as f32;
            out[(bins + b) * frames + f] = im.atan2(re) as f32;
        }
    }
    (out, frames)
}

/// `torch.istft` for a centred Hann window: magnitudes and phases `[bins][frames]` to samples.
pub fn istft(mag: &[f32], phase: &[f32], frames: usize, nf: usize, hop: usize) -> Vec<f32> {
    let bins = nf / 2 + 1;
    let w = hann(nf);
    let len = nf + hop * (frames - 1);
    let mut y = vec![0f64; len];
    let mut env = vec![0f64; len];
    for f in 0..frames {
        for i in 0..nf {
            let mut acc = 0f64;
            for b in 0..bins {
                let m = f64::from(mag[b * frames + f]);
                let ph = f64::from(phase[b * frames + f]);
                let a = 2.0 * std::f64::consts::PI * (b * i % nf) as f64 / nf as f64;
                // c2r ignores the imaginary parts of the first and last bin
                let wgt = if b == 0 || b == bins - 1 { 1.0 } else { 2.0 };
                let (re, im) = (m * ph.cos(), m * ph.sin());
                let term = if b == 0 || b == bins - 1 { re * a.cos() } else { re * a.cos() - im * a.sin() };
                acc += wgt * term;
            }
            let v = acc / nf as f64 * f64::from(w[i]);
            y[f * hop + i] += v;
            env[f * hop + i] += f64::from(w[i]) * f64::from(w[i]);
        }
    }
    let pad = nf / 2;
    (pad..len - pad).map(|i| (y[i] / env[i]) as f32).collect()
}
