//! MioCodec 25 Hz / 24 kHz decoder on the host: content codes (one per 40 ms, a finite scalar
//! quantiser of levels 8 8 8 5 5) and a 128-wide voice vector to a 24 kHz waveform, 960 samples per code.
//!
//! The network: the codes' scalar levels are projected to 768 channels; a six-layer transformer with
//! local attention (65 positions, rotary) narrows them to 512; a transposed convolution doubles the rate
//! to 50 Hz; two residual blocks of group-normalised convolutions, an eight-layer transformer whose norms
//! are modulated by the voice vector (adaptive layer norm with a gate), two more residual blocks, and a
//! linear head give a log magnitude and a phase for each of 961 bins of a 1920-point transform; an
//! inverse transform with overlap-add (hop 480) makes the samples. Everything is f32, activations
//! `[time][channel]`. Only the decoder is here: finding a voice vector from a reference recording needs the
//! WavLM encoder and lives outside the engine (see `docs/TTS_INDIC_MIO.md`).

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;
use std::collections::HashMap;
use std::path::Path;

pub const SAMPLES_PER_CODE: usize = 960;
pub const VOICE_DIM: usize = 128;
const LEVELS: [usize; 5] = [8, 8, 8, 5, 5];
const N_FFT: usize = 1920;
const HOP: usize = 480;
const BINS: usize = N_FFT / 2 + 1;

/// One transformer stack of the config.
#[derive(Clone, Debug)]
pub struct StackCfg {
    pub dim: usize,
    pub out_dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub window: usize,
    pub theta: f64,
    pub adaln: bool,
}

#[derive(Clone, Debug)]
pub struct MioConfig {
    pub prenet: StackCfg,
    pub decoder: StackCfg,
    pub groups: usize,
    pub res_blocks: usize,
    pub sample_rate: usize,
}

impl MioConfig {
    /// The values the decoder needs from the codec's `config.yaml` (a two-level scan; the file is plain YAML).
    pub fn from_yaml(text: &str) -> Result<MioConfig> {
        let mut vals: HashMap<(String, String), String> = HashMap::new();
        let mut section = String::new();
        for line in text.lines() {
            let t = line.split('#').next().unwrap_or("").trim_end();
            if t.trim().is_empty() {
                continue;
            }
            let indent = t.len() - t.trim_start().len();
            let body = t.trim();
            if let Some((k, v)) = body.split_once(':') {
                let v = v.trim();
                if v.is_empty() && indent <= 4 {
                    section = k.to_string();
                } else if indent >= 4 {
                    vals.insert((section.clone(), k.to_string()), v.to_string());
                }
            }
        }
        let get = |s: &str, k: &str| -> Result<String> { vals.get(&(s.to_string(), k.to_string())).cloned().ok_or_else(|| anyhow!("config.yaml: {s}.{k} missing")) };
        let num = |s: &str, k: &str| -> Result<usize> { get(s, k)?.parse::<usize>().with_context(|| format!("config.yaml: {s}.{k}")) };
        let stack = |s: &str, adaln: bool| -> Result<StackCfg> {
            let dim = num(s, "dim")?;
            Ok(StackCfg {
                dim,
                out_dim: get(s, "output_dim").ok().and_then(|v| v.parse().ok()).unwrap_or(dim),
                layers: num(s, "n_layers")?,
                heads: num(s, "n_heads")?,
                window: num(s, "window_size")?,
                theta: get(s, "rope_theta")?.parse::<f64>()?,
                adaln,
            })
        };
        let cfg = MioConfig {
            prenet: stack("wave_prenet", false)?,
            decoder: stack("wave_decoder", true)?,
            groups: num("model", "wave_resnet_num_groups").or_else(|_| num("config", "wave_resnet_num_groups"))?,
            res_blocks: num("config", "wave_resnet_num_blocks")?,
            sample_rate: num("config", "sample_rate")?,
        };
        ensure!(get("config", "use_wave_decoder")? == "true", "a codec without the wave decoder needs a vocoder");
        ensure!(num("config", "wave_upsample_factor")? == 2 && num("config", "n_fft")? == N_FFT && num("config", "hop_length")? == HOP, "unsupported transform sizes");
        ensure!(get("config", "istft_padding")? == "same", "only 'same' padding is supported");
        ensure!(cfg.sample_rate == 24000, "a 24 kHz codec expected");
        Ok(cfg)
    }
}

/// The decoder's tensors by their checkpoint names.
pub struct MioWeights {
    pub map: HashMap<String, Vec<f32>>,
}

impl MioWeights {
    /// Everything the decoder reads; the encoder's tensors stay on disk.
    pub fn load(dir: &Path) -> Result<MioWeights> {
        let idx = SafeIndex::open_file(dir.join("model.safetensors")).context("model.safetensors")?;
        let mut map = HashMap::new();
        let names: Vec<String> = idx.names().cloned().collect();
        for n in names {
            if n.starts_with("wave_") || n.starts_with("istft_head.") || n.starts_with("local_quantizer.proj_out.") {
                map.insert(n.clone(), idx.read_f32(&n)?);
            }
        }
        ensure!(map.contains_key("istft_head.out.weight"), "{}: not a MioCodec checkpoint with a wave decoder", dir.display());
        Ok(MioWeights { map })
    }

    pub fn get(&self, name: &str) -> Result<&[f32]> {
        self.map.get(name).map(Vec::as_slice).ok_or_else(|| anyhow!("weight {name} missing"))
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// y[m][n] = sum_k x[m][k] w[n][k] + b[n]
fn linear(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, b: Option<&[f32]>) -> Vec<f32> {
    let mut y = vec![0f32; m * n];
    let per = m.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, yc) in y.chunks_mut(per * n).enumerate() {
            s.spawn(move || {
                for r in 0..yc.len() / n {
                    let xr = &x[(ci * per + r) * k..(ci * per + r + 1) * k];
                    for (c, o) in yc[r * n..(r + 1) * n].iter_mut().enumerate() {
                        let wr = &w[c * k..(c + 1) * k];
                        let mut acc = [0f32; 8];
                        let mut i = 0;
                        while i + 8 <= k {
                            for j in 0..8 {
                                acc[j] += xr[i + j] * wr[i + j];
                            }
                            i += 8;
                        }
                        let mut t: f32 = acc.iter().sum();
                        while i < k {
                            t += xr[i] * wr[i];
                            i += 1;
                        }
                        *o = t + b.map_or(0.0, |b| b[c]);
                    }
                }
            });
        }
    });
    y
}

fn layer_norm(x: &mut [f32], rows: usize, c: usize, w: Option<&[f32]>, b: Option<&[f32]>, eps: f32) {
    for r in 0..rows {
        let v = &mut x[r * c..(r + 1) * c];
        let mean = v.iter().sum::<f32>() / c as f32;
        let var = v.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / c as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, a) in v.iter_mut().enumerate() {
            *a = (*a - mean) * inv;
            if let Some(w) = w {
                *a *= w[i];
            }
            if let Some(b) = b {
                *a += b[i];
            }
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Rotary rotation of adjacent pairs in `x` `[t][heads * hd]`.
fn rope(x: &mut [f32], t: usize, heads: usize, hd: usize, theta: f64) {
    let freqs: Vec<f32> = (0..hd / 2).map(|i| (1.0 / theta.powf(2.0 * i as f64 / hd as f64)) as f32).collect();
    for pos in 0..t {
        for h in 0..heads {
            let p = &mut x[pos * heads * hd + h * hd..pos * heads * hd + (h + 1) * hd];
            for (i, f) in freqs.iter().enumerate() {
                let (s, c) = (pos as f32 * f).sin_cos();
                let (a, b) = (p[2 * i], p[2 * i + 1]);
                p[2 * i] = a * c - b * s;
                p[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

/// Attention over positions within `window / 2` of each query.
fn local_attention(q: &[f32], k: &[f32], v: &[f32], t: usize, heads: usize, hd: usize, window: usize) -> Vec<f32> {
    let dim = heads * hd;
    let side = window / 2;
    let scale = (hd as f32).powf(-0.5);
    let mut out = vec![0f32; t * dim];
    let per = t.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, oc) in out.chunks_mut(per * dim).enumerate() {
            s.spawn(move || {
                let mut sc = vec![0f32; window];
                for r in 0..oc.len() / dim {
                    let i = ci * per + r;
                    let (lo, hi) = (i.saturating_sub(side), (i + side + 1).min(t));
                    for h in 0..heads {
                        let qh = &q[i * dim + h * hd..i * dim + (h + 1) * hd];
                        let mut mx = f32::MIN;
                        for j in lo..hi {
                            let kh = &k[j * dim + h * hd..j * dim + (h + 1) * hd];
                            let d: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                            sc[j - lo] = d;
                            mx = mx.max(d);
                        }
                        let mut sum = 0f32;
                        for e in sc[..hi - lo].iter_mut() {
                            *e = (*e - mx).exp();
                            sum += *e;
                        }
                        let o = &mut oc[r * dim + h * hd..r * dim + (h + 1) * hd];
                        for j in lo..hi {
                            let p = sc[j - lo] / sum;
                            for (a, b) in o.iter_mut().zip(&v[j * dim + h * hd..j * dim + (h + 1) * hd]) {
                                *a += p * b;
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// The six- or eight-layer transformer of the config named `p` (a weight prefix), over `t` rows of `cfg.dim`.
fn transformer(w: &MioWeights, p: &str, cfg: &StackCfg, x: &[f32], t: usize, voice: Option<&[f32]>) -> Result<Vec<f32>> {
    let d = cfg.dim;
    let hd = d / cfg.heads;
    let mut x = x.to_vec();
    // the adaptive norms' shift, scale and gate depend on the voice only
    let cond = |name: &str, n: usize| -> Result<Vec<f32>> {
        let v = voice.context("a voice vector is needed")?;
        let act: Vec<f32> = v.iter().map(|a| silu(*a)).collect();
        Ok(linear(&act, 1, VOICE_DIM, w.get(&format!("{name}.condition_proj.1.weight"))?, n, Some(w.get(&format!("{name}.condition_proj.1.bias"))?)))
    };
    for l in 0..cfg.layers {
        let lp = format!("{p}.layers.{l}");
        let mut gates = [1f32; 0].to_vec();
        let mut xn = x.clone();
        if cfg.adaln {
            let c = cond(&format!("{lp}.attention_norm"), 3 * d)?;
            layer_norm(&mut xn, t, d, None, None, 1e-5);
            for r in 0..t {
                for i in 0..d {
                    xn[r * d + i] = xn[r * d + i] * (1.0 + c[d + i]) + c[i];
                }
            }
            gates = c[2 * d..].to_vec();
        } else {
            layer_norm(&mut xn, t, d, Some(w.get(&format!("{lp}.attention_norm.weight"))?), Some(w.get(&format!("{lp}.attention_norm.bias"))?), 1e-5);
        }
        let mut q = linear(&xn, t, d, w.get(&format!("{lp}.attention.wq.weight"))?, d, None);
        let mut k = linear(&xn, t, d, w.get(&format!("{lp}.attention.wk.weight"))?, d, None);
        let v = linear(&xn, t, d, w.get(&format!("{lp}.attention.wv.weight"))?, d, None);
        rope(&mut q, t, cfg.heads, hd, cfg.theta);
        rope(&mut k, t, cfg.heads, hd, cfg.theta);
        let a = local_attention(&q, &k, &v, t, cfg.heads, hd, cfg.window);
        let o = linear(&a, t, d, w.get(&format!("{lp}.attention.wo.weight"))?, d, None);
        for r in 0..t {
            for i in 0..d {
                x[r * d + i] += if cfg.adaln { gates[i] * o[r * d + i] } else { o[r * d + i] };
            }
        }
        let mut xn = x.clone();
        if cfg.adaln {
            let c = cond(&format!("{lp}.ffn_norm"), 3 * d)?;
            layer_norm(&mut xn, t, d, None, None, 1e-5);
            for r in 0..t {
                for i in 0..d {
                    xn[r * d + i] = xn[r * d + i] * (1.0 + c[d + i]) + c[i];
                }
            }
            gates = c[2 * d..].to_vec();
        } else {
            layer_norm(&mut xn, t, d, Some(w.get(&format!("{lp}.ffn_norm.weight"))?), Some(w.get(&format!("{lp}.ffn_norm.bias"))?), 1e-5);
        }
        let w1 = w.get(&format!("{lp}.feed_forward.w1.weight"))?;
        let hid = w1.len() / d;
        let mut a = linear(&xn, t, d, w1, hid, None);
        let b = linear(&xn, t, d, w.get(&format!("{lp}.feed_forward.w3.weight"))?, hid, None);
        for (u, v) in a.iter_mut().zip(&b) {
            *u = silu(*u) * v;
        }
        let o = linear(&a, t, hid, w.get(&format!("{lp}.feed_forward.w2.weight"))?, d, None);
        for r in 0..t {
            for i in 0..d {
                x[r * d + i] += if cfg.adaln { gates[i] * o[r * d + i] } else { o[r * d + i] };
            }
        }
    }
    if cfg.adaln {
        let c = cond(&format!("{p}.norm"), 2 * d)?;
        layer_norm(&mut x, t, d, None, None, 1e-5);
        for r in 0..t {
            for i in 0..d {
                x[r * d + i] = x[r * d + i] * (1.0 + c[d + i]) + c[i];
            }
        }
    } else {
        layer_norm(&mut x, t, d, Some(w.get(&format!("{p}.norm.weight"))?), Some(w.get(&format!("{p}.norm.bias"))?), 1e-5);
    }
    if cfg.out_dim != d {
        return Ok(linear(&x, t, d, w.get(&format!("{p}.output_proj.weight"))?, cfg.out_dim, Some(w.get(&format!("{p}.output_proj.bias"))?)));
    }
    Ok(x)
}

/// Convolution of width 3 with zero padding of one: x `[t][c]`, weight `[co][ci][3]`.
fn conv3(x: &[f32], t: usize, c: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    // gather the three taps of every row, weight reordered `[co][tap][ci]`
    let mut cols = vec![0f32; t * 3 * c];
    for r in 0..t {
        for tap in 0..3 {
            let src = r as isize + tap as isize - 1;
            if src >= 0 && (src as usize) < t {
                cols[r * 3 * c + tap * c..r * 3 * c + (tap + 1) * c].copy_from_slice(&x[src as usize * c..(src as usize + 1) * c]);
            }
        }
    }
    let mut wr = vec![0f32; c * 3 * c];
    for co in 0..c {
        for ci in 0..c {
            for tap in 0..3 {
                wr[co * 3 * c + tap * c + ci] = w[(co * c + ci) * 3 + tap];
            }
        }
    }
    linear(&cols, t, 3 * c, &wr, c, Some(b))
}

/// Group norm and SiLU over `x` `[t][c]`; the group statistics are computed from the rows given, or are `fixed`
/// (`groups` means then `groups` variances).
fn group_norm_silu(x: &mut [f32], t: usize, c: usize, groups: usize, w: &[f32], b: &[f32], fixed: Option<&(Vec<f32>, Vec<f32>)>) {
    let gs = c / groups;
    for g in 0..groups {
        if let Some((mean, var)) = fixed {
            let inv = 1.0 / (var[g] + 1e-6).sqrt();
            for r in 0..t {
                for i in 0..gs {
                    let ch = g * gs + i;
                    x[r * c + ch] = silu((x[r * c + ch] - mean[g]) * inv * w[ch] + b[ch]);
                }
            }
            continue;
        }
        let n = (t * gs) as f32;
        let mut sum = 0f64;
        for r in 0..t {
            for i in 0..gs {
                sum += f64::from(x[r * c + g * gs + i]);
            }
        }
        let mean = (sum / f64::from(n)) as f32;
        let mut var = 0f64;
        for r in 0..t {
            for i in 0..gs {
                let d = x[r * c + g * gs + i] - mean;
                var += f64::from(d * d);
            }
        }
        let inv = 1.0 / ((var / f64::from(n)) as f32 + 1e-6).sqrt();
        for r in 0..t {
            for i in 0..gs {
                let ch = g * gs + i;
                let v = (x[r * c + ch] - mean) * inv * w[ch] + b[ch];
                x[r * c + ch] = silu(v);
            }
        }
    }
}

fn res_stack(w: &MioWeights, p: &str, blocks: usize, groups: usize, x: &[f32], t: usize, c: usize, fixed: Option<&[(Vec<f32>, Vec<f32>)]>) -> Result<Vec<f32>> {
    let mut x = x.to_vec();
    for i in 0..blocks {
        let bp = format!("{p}.blocks.{i}");
        let mut h = x.clone();
        group_norm_silu(&mut h, t, c, groups, w.get(&format!("{bp}.norm1.weight"))?, w.get(&format!("{bp}.norm1.bias"))?, fixed.map(|f| &f[2 * i]));
        let mut h = conv3(&h, t, c, w.get(&format!("{bp}.conv1.weight"))?, w.get(&format!("{bp}.conv1.bias"))?);
        group_norm_silu(&mut h, t, c, groups, w.get(&format!("{bp}.norm2.weight"))?, w.get(&format!("{bp}.norm2.bias"))?, fixed.map(|f| &f[2 * i + 1]));
        let h = conv3(&h, t, c, w.get(&format!("{bp}.conv2.weight"))?, w.get(&format!("{bp}.conv2.bias"))?);
        for (a, b) in x.iter_mut().zip(&h) {
            *a += b;
        }
    }
    Ok(x)
}

/// The content embedding of codes: the five scalar levels of each code, projected to 768 channels.
pub fn content_embedding(w: &MioWeights, codes: &[u32]) -> Result<Vec<f32>> {
    let mut lv = Vec::with_capacity(codes.len() * 5);
    for &c in codes {
        ensure!((c as usize) < 12800, "code {c} outside the codebook of 12800");
        let mut basis = 1usize;
        for l in LEVELS {
            let half = (l / 2) as f32;
            lv.push((((c as usize / basis) % l) as f32 - half) / half);
            basis *= l;
        }
    }
    Ok(linear(&lv, codes.len(), 5, w.get("local_quantizer.proj_out.weight")?, 768, Some(w.get("local_quantizer.proj_out.bias")?)))
}

/// Intermediate results, for the tests.
#[derive(Default)]
pub struct Stages {
    pub content: Vec<f32>,
    pub prenet: Vec<f32>,
    pub prior: Vec<f32>,
    pub decoder: Vec<f32>,
    pub post: Vec<f32>,
    pub head: Vec<f32>,
}

/// How the residual blocks' group norms get their statistics.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Norm {
    /// From the rows being decoded, as the reference does: the result depends on the whole utterance, so a piece
    /// decoded with context differs from the same samples of the whole.
    Own,
    /// The fixed statistics shipped with the engine (pooled over generated speech of several languages and
    /// voices): a piece decoded with some context is nearly the same as in the whole, so pieces join without clicks.
    Fixed,
}

/// The group-norm statistics pooled over generated speech of several languages and voices: eight layers (prior and post stacks, two blocks of two norms each), a mean and a
/// variance for each of the 32 groups.
pub fn fixed_stats() -> Vec<(Vec<f32>, Vec<f32>)> {
    let nums: Vec<Vec<f32>> = include_str!("miocodec_gn.txt").lines().map(|l| l.split_whitespace().filter_map(|v| v.parse().ok()).collect()).collect();
    nums.chunks(2).map(|p| (p[0].clone(), p[1].clone())).collect()
}

/// Codes of a few spoken sentences (several languages) that a voice is primed with: decoding them as one utterance gives
/// the group-norm statistics that voice produces, which streaming starts from.
pub fn priming_codes() -> Vec<u32> {
    include_str!("miocodec_prime.txt").split_whitespace().filter_map(|v| v.parse().ok()).collect()
}

/// The built-in voice vectors: `en_female`, `en_male`, `jp_female`, `jp_male` (the presets of the codec's reference
/// server) and `sample1` to `sample4` (made from the four sample recordings of the Indic model card).
pub fn builtin_voice(name: &str) -> Option<Vec<f32>> {
    let v: serde_json::Value = serde_json::from_str(include_str!("miocodec_voices.json")).ok()?;
    v.get(name)?.as_array()?.iter().map(|x| x.as_f64().map(|f| f as f32)).collect()
}

pub fn builtin_voice_names() -> Vec<String> {
    let v: serde_json::Value = serde_json::from_str(include_str!("miocodec_voices.json")).unwrap_or_default();
    v.as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default()
}

pub struct MioCodec {
    pub cfg: MioConfig,
    pub w: MioWeights,
    pub fixed: Vec<(Vec<f32>, Vec<f32>)>,
}

impl MioCodec {
    pub fn load(dir: &Path) -> Result<MioCodec> {
        let cfg = MioConfig::from_yaml(&std::fs::read_to_string(dir.join("config.yaml")).context("config.yaml")?)?;
        ensure!(cfg.prenet.dim == 768 && cfg.prenet.out_dim == 512 && cfg.decoder.dim == 512, "unexpected widths");
        Ok(MioCodec { cfg, w: MioWeights::load(dir)?, fixed: fixed_stats() })
    }

    /// The decoder's voice-dependent vectors: for each layer the attention norm's and the feed-forward norm's shift,
    /// scale and gate (3 x 512 numbers each), then the final norm's shift and scale (2 x 512).
    pub fn cond_vectors(&self, voice: &[f32]) -> Result<Vec<Vec<f32>>> {
        ensure!(voice.len() == VOICE_DIM, "the voice vector has {VOICE_DIM} numbers");
        let act: Vec<f32> = voice.iter().map(|a| silu(*a)).collect();
        let d = self.cfg.decoder.dim;
        let mut out = vec![];
        let one = |name: &str, n: usize| -> Result<Vec<f32>> {
            Ok(linear(&act, 1, VOICE_DIM, self.w.get(&format!("{name}.condition_proj.1.weight"))?, n, Some(self.w.get(&format!("{name}.condition_proj.1.bias"))?)))
        };
        for l in 0..self.cfg.decoder.layers {
            out.push(one(&format!("wave_decoder.layers.{l}.attention_norm"), 3 * d)?);
            out.push(one(&format!("wave_decoder.layers.{l}.ffn_norm"), 3 * d)?);
        }
        out.push(one("wave_decoder.norm", 2 * d)?);
        Ok(out)
    }

    /// Codes to samples (960 per code), with the fixed group-norm statistics.
    pub fn decode(&self, codes: &[u32], voice: &[f32]) -> Result<Vec<f32>> {
        Ok(self.decode_stages(codes, voice, Norm::Fixed)?.0)
    }

    pub fn decode_stages(&self, codes: &[u32], voice: &[f32], norm: Norm) -> Result<(Vec<f32>, Stages)> {
        ensure!(voice.len() == VOICE_DIM, "the voice vector has {VOICE_DIM} numbers");
        ensure!(!codes.is_empty(), "no codes");
        let w = &self.w;
        let t = codes.len();
        let fixed = (norm == Norm::Fixed).then_some(self.fixed.as_slice());
        ensure!(fixed.is_none_or(|f| f.len() == 2 * self.cfg.res_blocks * 2), "the fixed statistics are for two blocks of two norms in each stack");
        let mut st = Stages::default();
        st.content = content_embedding(w, codes)?;
        st.prenet = transformer(w, "wave_prenet", &self.cfg.prenet, &st.content, t, None)?;
        // transposed convolution of width and stride 2: row 2t + j gets x[t] W[:, :, j]
        let c = 512;
        let wu = w.get("wave_conv_upsample.weight")?;
        let bu = w.get("wave_conv_upsample.bias")?;
        let mut wr = vec![0f32; 2 * c * c];
        for ci in 0..c {
            for co in 0..c {
                for j in 0..2 {
                    wr[(j * c + co) * c + ci] = wu[(ci * c + co) * 2 + j];
                }
            }
        }
        let mut b2 = vec![0f32; 2 * c];
        for j in 0..2 {
            b2[j * c..(j + 1) * c].copy_from_slice(bu);
        }
        let up = linear(&st.prenet, t, c, &wr, 2 * c, Some(&b2));
        let t2 = 2 * t;
        st.prior = res_stack(w, "wave_prior_net", self.cfg.res_blocks, self.cfg.groups, &up, t2, c, fixed.map(|f| &f[..2 * self.cfg.res_blocks]))?;
        st.decoder = transformer(w, "wave_decoder", &self.cfg.decoder, &st.prior, t2, Some(voice))?;
        st.post = res_stack(w, "wave_post_net", self.cfg.res_blocks, self.cfg.groups, &st.decoder, t2, c, fixed.map(|f| &f[2 * self.cfg.res_blocks..]))?;
        st.head = linear(&st.post, t2, c, w.get("istft_head.out.weight")?, 2 * BINS, Some(w.get("istft_head.out.bias")?));
        Ok((istft(&st.head, t2), st))
    }
}

/// Inverse transform of `frames` rows of (log magnitude, phase) with overlap-add, the window envelope divided
/// out and the `(window - hop) / 2` samples at both ends dropped: `frames * 480` samples.
pub fn istft(head: &[f32], frames: usize) -> Vec<f32> {
    let pad = (N_FFT - HOP) / 2;
    let win: Vec<f32> = (0..N_FFT).map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos() as f32).collect();
    let tab: Vec<(f32, f32)> = (0..N_FFT).map(|n| ((2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos() as f32, (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).sin() as f32)).collect();
    let total = (frames - 1) * HOP + N_FFT;
    let mut y = vec![0f32; total];
    let per = frames.div_ceil(threads()).max(1);
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..frames.div_ceil(per))
            .map(|ci| {
                let (win, tab) = (&win, &tab);
                s.spawn(move || {
                    let (f0, f1) = (ci * per, ((ci + 1) * per).min(frames));
                    let mut part = vec![0f32; (f1 - f0 - 1) * HOP + N_FFT];
                    let mut re = vec![0f32; BINS];
                    let mut im = vec![0f32; BINS];
                    for f in f0..f1 {
                        let row = &head[f * 2 * BINS..(f + 1) * 2 * BINS];
                        for k in 0..BINS {
                            let mag = row[k].exp().min(1e2);
                            re[k] = mag * row[BINS + k].cos();
                            im[k] = mag * row[BINS + k].sin();
                        }
                        let o = (f - f0) * HOP;
                        for n in 0..N_FFT {
                            let mut acc = re[0] + if n % 2 == 0 { re[BINS - 1] } else { -re[BINS - 1] };
                            let mut part_sum = 0f32;
                            for k in 1..BINS - 1 {
                                let (c, s) = tab[(k * n) % N_FFT];
                                part_sum += re[k] * c - im[k] * s;
                            }
                            acc += 2.0 * part_sum;
                            part[o + n] += acc / N_FFT as f32 * win[n];
                        }
                    }
                    part
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("istft thread")).collect()
    });
    for (ci, part) in parts.iter().enumerate() {
        for (i, v) in part.iter().enumerate() {
            y[ci * per * HOP + i] += v;
        }
    }
    let mut env = vec![0f32; total];
    for f in 0..frames {
        for n in 0..N_FFT {
            env[f * HOP + n] += win[n] * win[n];
        }
    }
    y[pad..total - pad].iter().zip(&env[pad..total - pad]).map(|(a, e)| a / e).collect()
}

/// How speech is cut into pieces for the decoder: the first piece after `first` codes, later ones every `chunk`
/// codes; each decoded with up to `left` codes of context before it and `right` after it (the first piece with
/// `first_right`, so the first sound is early).
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub first: usize,
    pub chunk: usize,
    pub left: usize,
    pub right: usize,
    pub first_right: usize,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan { first: 4, chunk: 12, left: 48, right: 24, first_right: 8 }
    }
}

/// A piece to decode: codes `[a, b)` are the window, `[from, to)` of them are final.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub a: usize,
    pub b: usize,
    pub from: usize,
    pub to: usize,
}

/// Samples over which one piece fades into the next.
pub const FADE: usize = 240;

/// Cuts a growing list of codes into pieces and joins the decoded pieces: the piece before a join also decodes
/// `FADE` samples past its end, and the next piece's first `FADE` samples are mixed with them (a raised cosine),
/// so two decodings that differ a little in phase do not leave a step at the join.
#[derive(Default)]
pub struct Joiner {
    pub plan: Plan,
    done: usize,
    tail: Vec<f32>,
}

impl Joiner {
    pub fn new(plan: Plan) -> Joiner {
        Joiner { plan, done: 0, tail: vec![] }
    }

    /// Codes finished so far.
    pub fn done(&self) -> usize {
        self.done
    }

    /// The next piece when `have` codes exist (`finished`: no more will come), if one is due.
    pub fn next(&self, have: usize, finished: bool) -> Option<Piece> {
        let p = self.plan;
        let (size, right) = if self.done == 0 { (p.first, p.first_right) } else { (p.chunk, p.right) };
        let from = self.done;
        if finished {
            // at the end one piece takes all that is left
            return (have > from).then_some(Piece { a: from.saturating_sub(p.left), b: have, from, to: have });
        }
        let to = from + size;
        (have >= to + right).then_some(Piece { a: from.saturating_sub(p.left), b: to + right, from, to })
    }

    /// The final samples of `piece` from its decoded window `pcm`.
    pub fn push(&mut self, piece: Piece, pcm: &[f32]) -> Vec<f32> {
        let lo = (piece.from - piece.a) * SAMPLES_PER_CODE;
        let hi = (piece.to - piece.a) * SAMPLES_PER_CODE;
        let mut out = pcm[lo..hi].to_vec();
        if !self.tail.is_empty() {
            for (i, (o, t)) in out.iter_mut().zip(&self.tail).enumerate() {
                let w = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32 + 0.5) / FADE as f32).cos();
                *o = t * (1.0 - w) + *o * w;
            }
        }
        self.tail = pcm[hi..(hi + FADE).min(pcm.len())].to_vec();
        if self.tail.len() < FADE {
            self.tail.clear();
        }
        self.done = piece.to;
        out
    }
}

/// Decode all of `codes` piece by piece as a stream would, for tests and tools.
pub fn decode_pieces(codec: &MioCodec, codes: &[u32], voice: &[f32], plan: Plan) -> Result<Vec<f32>> {
    let mut j = Joiner::new(plan);
    let mut out = vec![];
    for have in 1..=codes.len() {
        while let Some(pc) = j.next(have, have == codes.len()) {
            let pcm = codec.decode(&codes[pc.a..pc.b], voice)?;
            out.extend(j.push(pc, &pcm));
        }
    }
    Ok(out)
}

/// A voice vector from a text file of 128 numbers, or `bail!` with what is wrong.
pub fn parse_voice(text: &str) -> Result<Vec<f32>> {
    let v: Vec<f32> = text.split(|c: char| c == ',' || c.is_whitespace() || c == '[' || c == ']').filter(|s| !s.is_empty()).map(|s| s.parse::<f32>().with_context(|| format!("voice number {s:?}"))).collect::<Result<_>>()?;
    if v.len() != VOICE_DIM {
        bail!("a voice has {VOICE_DIM} numbers, this one {}", v.len());
    }
    Ok(v)
}
