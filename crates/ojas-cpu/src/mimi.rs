//! Mimi codec decoder on the host: residual-quantiser codes at 12.5 Hz to a 24 kHz waveform,
//! read straight from the Hugging Face `MimiModel` safetensors (no conversion).
//!
//! Codes -> codebook lookup (one semantic, the rest acoustic, each group projected to the
//! model width) -> depthwise 2x upsample -> an 8-layer causal transformer with a sliding window,
//! rotary positions and layer scale -> a SEANet decoder (causal convolutions, four transposed
//! convolutions with a residual unit each). Everything is causal, so a stream is decoded
//! chunk by chunk with a [`MimiState`] (convolution histories, transposed-convolution tails and
//! the transformer's key/value rows) and the pieces join exactly as one pass over all frames
//! would. The codec is CC BY 4.0 (Kyutai); the weights are not modified.

use crate::cpu_tts::{conv1d, conv_transpose1d, ConvSpec};
use anyhow::{anyhow, ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;
use std::collections::HashMap;
use std::path::Path;

/// The decoder's shape, from the codec's `config.json`.
#[derive(Clone, Debug)]
pub struct MimiConfig {
    pub hidden: usize,
    pub codebook_dim: usize,
    pub codebook_size: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub layers: usize,
    pub rope_theta: f32,
    pub window: usize,
    pub norm_eps: f32,
    pub kernel: usize,
    pub last_kernel: usize,
    pub residual_kernel: usize,
    pub filters: usize,
    pub ratios: Vec<usize>,
    pub compress: usize,
    pub dilation_growth: usize,
    pub num_semantic: usize,
    pub sampling_rate: u32,
    pub frame_rate: f32,
    /// quantisers the decoder is fed (the stream's codebooks per frame)
    pub num_quantizers: usize,
}

impl MimiConfig {
    pub fn from_json(text: &str, num_quantizers: Option<usize>) -> Result<MimiConfig> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let u = |k: &str| -> Result<usize> { v[k].as_u64().map(|n| n as usize).ok_or_else(|| anyhow!("config.json: {k} missing")) };
        let f = |k: &str| -> Result<f32> { v[k].as_f64().map(|n| n as f32).ok_or_else(|| anyhow!("config.json: {k} missing")) };
        let ratios = v["upsampling_ratios"].as_array().ok_or_else(|| anyhow!("upsampling_ratios missing"))?.iter().filter_map(|x| x.as_u64()).map(|n| n as usize).collect::<Vec<_>>();
        ensure!(v["use_causal_conv"].as_bool().unwrap_or(true), "only the causal codec is supported");
        ensure!(v["hidden_act"].as_str().unwrap_or("gelu") == "gelu", "the decoder transformer uses an exact GELU");
        let cfg = MimiConfig {
            hidden: u("hidden_size")?,
            codebook_dim: u("codebook_dim")?,
            codebook_size: u("codebook_size")?,
            heads: u("num_attention_heads")?,
            head_dim: u("head_dim")?,
            inter: u("intermediate_size")?,
            layers: u("num_hidden_layers")?,
            rope_theta: f("rope_theta")?,
            window: u("sliding_window")?,
            norm_eps: f("norm_eps")?,
            kernel: u("kernel_size")?,
            last_kernel: u("last_kernel_size")?,
            residual_kernel: u("residual_kernel_size")?,
            filters: u("num_filters")?,
            ratios,
            compress: u("compress")?,
            dilation_growth: u("dilation_growth_rate")?,
            num_semantic: u("num_semantic_quantizers")?,
            sampling_rate: u("sampling_rate")? as u32,
            frame_rate: v["_frame_rate"].as_f64().unwrap_or(12.5) as f32,
            num_quantizers: num_quantizers.unwrap_or(u("num_quantizers")?),
        };
        ensure!(cfg.num_quantizers >= 1 && cfg.num_quantizers <= u("num_quantizers")?, "num_quantizers out of range");
        ensure!(cfg.num_semantic == 1, "one semantic quantiser expected");
        ensure!(u("num_residual_layers")? == 1, "one residual unit per stage expected");
        Ok(cfg)
    }

    /// Samples of audio per frame of codes.
    pub fn samples_per_frame(&self) -> usize {
        (self.sampling_rate as f32 / self.frame_rate).round() as usize
    }
}

/// The decoder's tensors as f32, by their names in the checkpoint (the encoder is not read).
pub struct MimiWeights {
    pub map: HashMap<String, Vec<f32>>,
}

impl MimiWeights {
    pub fn load(dir: &Path, num_quantizers: usize) -> Result<MimiWeights> {
        let si = SafeIndex::open_file(dir.join("model.safetensors")).with_context(|| format!("opening {}", dir.display()))?;
        let mut map = HashMap::new();
        for name in si.names() {
            let keep = name.starts_with("decoder.") || name.starts_with("decoder_transformer.") || name.starts_with("upsample.") || name.contains("_proj.weight");
            let codebook = name.contains(".codebook.");
            if !(keep || codebook) {
                continue;
            }
            if codebook {
                // layers.N.codebook.*: the acoustic ones are numbered after the semantic one
                let n: usize = name.split(".layers.").nth(1).and_then(|r| r.split('.').next()).and_then(|s| s.parse().ok()).unwrap_or(0);
                let acoustic = name.contains("acoustic");
                if (acoustic && n + 1 >= num_quantizers) || (!acoustic && n >= 1) || name.ends_with("initialized") {
                    continue;
                }
            }
            if name.contains("_proj.weight") && name.starts_with("encoder") {
                continue;
            }
            map.insert(name.clone(), si.read_f32(name)?);
        }
        Ok(MimiWeights { map })
    }

    pub fn get(&self, name: &str) -> Result<&[f32]> {
        self.map.get(name).map(Vec::as_slice).ok_or_else(|| anyhow!("codec tensor {name} missing"))
    }
}

/// What a stream carries from one chunk to the next.
pub struct MimiState {
    /// frames decoded so far
    pub frames: usize,
    up_prev: Vec<f32>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// absolute position of the first stored key row
    kv_base: usize,
    hist: Vec<Vec<f32>>,
    tails: Vec<Vec<f32>>,
}

pub struct Mimi {
    pub cfg: MimiConfig,
    pub w: MimiWeights,
    /// the codebooks as looked up: `[quantiser][code][dim]`
    pub books: Vec<Vec<f32>>,
}

fn elu(x: &mut [f32]) {
    for v in x {
        if *v < 0.0 {
            *v = v.exp() - 1.0;
        }
    }
}

/// `y[t][o] = sum_i x[t][i] * w[o][i]` for row-major `x` `[t][cin]`.
fn linear(x: &[f32], t: usize, w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let ld = t + 16;
    let mut xt = vec![0f32; cin * ld];
    for (ti, row) in x.chunks_exact(cin).enumerate() {
        for (i, &v) in row.iter().enumerate() {
            xt[i * ld + ti] = v;
        }
    }
    let boff: Vec<usize> = (0..cin).map(|i| i * ld).collect();
    let mut y = vec![0f32; cout * t];
    crate::tts_simd::gemm_b(w, cin, cout, cin, &boff, &xt, t, &mut y, t, None);
    let mut out = vec![0f32; t * cout];
    for o in 0..cout {
        for ti in 0..t {
            out[ti * cout + o] = y[o * t + ti];
        }
    }
    out
}

impl Mimi {
    pub fn load(dir: &Path, num_quantizers: Option<usize>) -> Result<Mimi> {
        let cfg = MimiConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?, num_quantizers)?;
        let w = MimiWeights::load(dir, cfg.num_quantizers)?;
        Mimi::from_weights(cfg, w)
    }

    pub fn from_weights(cfg: MimiConfig, w: MimiWeights) -> Result<Mimi> {
        let mut books = vec![];
        for q in 0..cfg.num_quantizers {
            let base = if q == 0 { "quantizer.semantic_residual_vector_quantizer.layers.0".to_string() } else { format!("quantizer.acoustic_residual_vector_quantizer.layers.{}", q - 1) };
            let sum = w.get(&format!("{base}.codebook.embed_sum"))?;
            let usage = w.get(&format!("{base}.codebook.cluster_usage"))?;
            let d = cfg.codebook_dim;
            let mut e = vec![0f32; sum.len()];
            for c in 0..cfg.codebook_size {
                let div = usage[c].max(1e-5);
                for j in 0..d {
                    e[c * d + j] = sum[c * d + j] / div;
                }
            }
            books.push(e);
        }
        Ok(Mimi { cfg, w, books })
    }

    pub fn new_state(&self) -> MimiState {
        let nconv = 1 + self.cfg.ratios.len() * 2 + 1;
        MimiState { frames: 0, up_prev: vec![0.0; self.cfg.hidden], keys: vec![vec![]; self.cfg.layers], values: vec![vec![]; self.cfg.layers], kv_base: 0, hist: vec![vec![]; nconv], tails: vec![vec![]; self.cfg.ratios.len() + 1] }
    }

    /// Latents `[hidden][t]` of `codes[q][t]`: the codebook entries of each group summed, then projected.
    pub fn dequantise(&self, codes: &[Vec<i32>]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        ensure!(codes.len() == c.num_quantizers, "{} code rows given, the decoder takes {}", codes.len(), c.num_quantizers);
        let t = codes[0].len();
        let d = c.codebook_dim;
        let mut out = vec![0f32; c.hidden * t];
        for (group, range) in [("semantic", 0..1usize), ("acoustic", 1..c.num_quantizers)] {
            if range.is_empty() {
                continue;
            }
            let mut sum = vec![0f32; d * t];
            for q in range {
                ensure!(codes[q].len() == t, "code rows differ in length");
                for (ti, &code) in codes[q].iter().enumerate() {
                    ensure!((0..c.codebook_size as i32).contains(&code), "code {code} out of range in row {q}");
                    let e = &self.books[q][code as usize * d..(code as usize + 1) * d];
                    for j in 0..d {
                        sum[j * t + ti] += e[j];
                    }
                }
            }
            let wp = self.w.get(&format!("quantizer.{group}_residual_vector_quantizer.output_proj.weight"))?;
            for o in 0..c.hidden {
                for j in 0..d {
                    let wv = wp[o * d + j];
                    for ti in 0..t {
                        out[o * t + ti] += wv * sum[j * t + ti];
                    }
                }
            }
        }
        Ok(out)
    }

    /// A causal convolution with history: `x` `[cin][t]`, output `[cout][t]`; `slot` names the history.
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, st: &mut MimiState, slot: usize, x: &[f32], t: usize, name: &str, cin: usize, cout: usize, k: usize, dil: usize) -> Result<Vec<f32>> {
        let h = (k - 1) * dil;
        let mut hist = std::mem::take(&mut st.hist[slot]);
        if hist.is_empty() {
            hist = vec![0f32; cin * h];
        }
        let te = h + t;
        let mut xe = vec![0f32; cin * te];
        for ci in 0..cin {
            xe[ci * te..ci * te + h].copy_from_slice(&hist[ci * h..(ci + 1) * h]);
            xe[ci * te + h..(ci + 1) * te].copy_from_slice(&x[ci * t..(ci + 1) * t]);
        }
        for ci in 0..cin {
            hist[ci * h..(ci + 1) * h].copy_from_slice(&xe[ci * te + te - h..(ci + 1) * te]);
        }
        st.hist[slot] = hist;
        let spec = ConvSpec { cin, cout, k, stride: 1, pad: 0, dil, groups: 1 };
        let (y, tout) = conv1d(&xe, te, self.w.get(&format!("{name}.weight"))?, self.w.get(&format!("{name}.bias")).ok(), spec);
        debug_assert_eq!(tout, t);
        Ok(y)
    }

    /// A causal transposed convolution (stride `s`, kernel `2s`): the last `k - s` outputs wait in `tail`.
    #[allow(clippy::too_many_arguments)]
    fn conv_t(&self, st: &mut MimiState, slot: usize, x: &[f32], t: usize, w: &[f32], bias: Option<&[f32]>, cin: usize, cout: usize, k: usize, s: usize, groups: usize) -> Vec<f32> {
        let spec = ConvSpec { cin, cout, k, stride: s, pad: 0, dil: 1, groups };
        let (mut y, tfull) = conv_transpose1d(x, t, w, None, spec, 0);
        let keep = k - s;
        let tail = std::mem::take(&mut st.tails[slot]);
        if !tail.is_empty() {
            for co in 0..cout {
                for j in 0..keep {
                    y[co * tfull + j] += tail[co * keep + j];
                }
            }
        }
        let tn = t * s;
        let mut out = vec![0f32; cout * tn];
        let mut next = vec![0f32; cout * keep];
        for co in 0..cout {
            let b = bias.map_or(0.0, |b| b[co]);
            for i in 0..tn {
                out[co * tn + i] = y[co * tfull + i] + b;
            }
            next[co * keep..(co + 1) * keep].copy_from_slice(&y[co * tfull + tn..(co + 1) * tfull]);
        }
        st.tails[slot] = next;
        out
    }

    fn upsample(&self, st: &mut MimiState, lat: &[f32], t: usize) -> Result<Vec<f32>> {
        // depthwise, kernel 4, stride 2, no bias, causal: y[2t+j] = x[t] w[j] + x[t-1] w[j+2]
        let c = self.cfg.hidden;
        let w = self.w.get("upsample.conv.weight")?;
        let mut y = vec![0f32; c * 2 * t];
        for ch in 0..c {
            let wk = &w[ch * 4..ch * 4 + 4];
            let mut prev = st.up_prev[ch];
            for ti in 0..t {
                let cur = lat[ch * t + ti];
                y[ch * 2 * t + 2 * ti] = cur * wk[0] + prev * wk[2];
                y[ch * 2 * t + 2 * ti + 1] = cur * wk[1] + prev * wk[3];
                prev = cur;
            }
            st.up_prev[ch] = prev;
        }
        Ok(y)
    }

    /// The decoder transformer over `x` `[t][hidden]` (row-major), positions continuing the stream.
    fn transformer(&self, st: &mut MimiState, x: &mut [f32], t: usize) -> Result<()> {
        let c = &self.cfg;
        let (hd, nh, hs) = (c.head_dim, c.heads, c.hidden);
        let pos0 = st.frames * 2;
        for l in 0..c.layers {
            let p = format!("decoder_transformer.layers.{l}");
            let ln = |x: &[f32], name: &str| -> Result<Vec<f32>> {
                let (w, b) = (self.w.get(&format!("{p}.{name}.weight"))?, self.w.get(&format!("{p}.{name}.bias"))?);
                Ok(x.chunks_exact(hs).flat_map(|r| crate::cpu_math::layernorm(r, w, b, c.norm_eps)).collect())
            };
            let h = ln(x, "input_layernorm")?;
            let mut q = linear(&h, t, self.w.get(&format!("{p}.self_attn.q_proj.weight"))?, hs, nh * hd);
            let mut k = linear(&h, t, self.w.get(&format!("{p}.self_attn.k_proj.weight"))?, hs, nh * hd);
            let v = linear(&h, t, self.w.get(&format!("{p}.self_attn.v_proj.weight"))?, hs, nh * hd);
            for ti in 0..t {
                for hh in 0..nh {
                    let o = ti * nh * hd + hh * hd;
                    crate::cpu_math::rope(&mut q[o..o + hd], hd, pos0 + ti, c.rope_theta);
                    crate::cpu_math::rope(&mut k[o..o + hd], hd, pos0 + ti, c.rope_theta);
                }
            }
            st.keys[l].extend_from_slice(&k);
            st.values[l].extend_from_slice(&v);
            let stored = st.keys[l].len() / (nh * hd);
            let base = st.kv_base;
            let scale = 1.0 / (hd as f32).sqrt();
            let mut att = vec![0f32; t * nh * hd];
            for ti in 0..t {
                let pos = pos0 + ti;
                let lo = (pos + 1).saturating_sub(c.window).max(base);
                for hh in 0..nh {
                    let qv = &q[ti * nh * hd + hh * hd..ti * nh * hd + (hh + 1) * hd];
                    let n = pos + 1 - lo;
                    let mut sc = vec![0f32; n];
                    for (j, s) in sc.iter_mut().enumerate() {
                        let row = lo + j - base;
                        debug_assert!(row < stored);
                        let kv = &st.keys[l][row * nh * hd + hh * hd..row * nh * hd + (hh + 1) * hd];
                        *s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                    let mut z = 0f32;
                    for s in sc.iter_mut() {
                        *s = (*s - m).exp();
                        z += *s;
                    }
                    let out = &mut att[ti * nh * hd + hh * hd..ti * nh * hd + (hh + 1) * hd];
                    for (j, s) in sc.iter().enumerate() {
                        let row = lo + j - base;
                        let vv = &st.values[l][row * nh * hd + hh * hd..row * nh * hd + (hh + 1) * hd];
                        for d in 0..hd {
                            out[d] += s / z * vv[d];
                        }
                    }
                }
            }
            let o = linear(&att, t, self.w.get(&format!("{p}.self_attn.o_proj.weight"))?, nh * hd, hs);
            let ls = self.w.get(&format!("{p}.self_attn_layer_scale.scale"))?;
            for (i, v) in o.iter().enumerate() {
                x[i] += v * ls[i % hs];
            }
            let h2 = ln(x, "post_attention_layernorm")?;
            let mut f = linear(&h2, t, self.w.get(&format!("{p}.mlp.fc1.weight"))?, hs, c.inter);
            f.iter_mut().for_each(|v| *v = crate::cpu_math::gelu_erf(*v));
            let f = linear(&f, t, self.w.get(&format!("{p}.mlp.fc2.weight"))?, c.inter, hs);
            let ls = self.w.get(&format!("{p}.mlp_layer_scale.scale"))?;
            for (i, v) in f.iter().enumerate() {
                x[i] += v * ls[i % hs];
            }
        }
        // keep only the rows a later query can still see
        let keep = c.window - 1;
        let stored = st.keys[0].len() / (nh * hd);
        if stored > keep {
            let drop = (stored - keep) * nh * hd;
            for l in 0..c.layers {
                st.keys[l].drain(..drop);
                st.values[l].drain(..drop);
            }
            st.kv_base += stored - keep;
        }
        Ok(())
    }

    /// Decode the next frames of a stream: `codes[q][t]` to `t * samples_per_frame` samples.
    pub fn decode_chunk(&self, st: &mut MimiState, codes: &[Vec<i32>]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let t = codes[0].len();
        if t == 0 {
            return Ok(vec![]);
        }
        let lat = self.dequantise(codes)?;
        let up = self.upsample(st, &lat, t)?;
        let t2 = 2 * t;
        // channel-major -> rows for the transformer
        let hs = c.hidden;
        let mut rows = vec![0f32; t2 * hs];
        for ch in 0..hs {
            for ti in 0..t2 {
                rows[ti * hs + ch] = up[ch * t2 + ti];
            }
        }
        self.transformer(st, &mut rows, t2)?;
        let mut x = vec![0f32; hs * t2];
        for ch in 0..hs {
            for ti in 0..t2 {
                x[ch * t2 + ti] = rows[ti * hs + ch];
            }
        }
        // SEANet
        let mut slot = 0;
        let mut tt = t2;
        let mut ch = c.filters * (1 << c.ratios.len());
        let mut x = self.conv(st, slot, &x, tt, "decoder.layers.0.conv", hs, ch, c.kernel, 1)?;
        slot += 1;
        let mut li = 1;
        for (i, &r) in c.ratios.iter().enumerate() {
            elu(&mut x);
            li += 1;
            let co = ch / 2;
            let name = format!("decoder.layers.{li}.conv");
            x = self.conv_t(st, i, &x, tt, self.w.get(&format!("{name}.weight"))?, self.w.get(&format!("{name}.bias")).ok(), ch, co, 2 * r, r, 1);
            tt *= r;
            ch = co;
            li += 1;
            // residual unit: ELU, conv k3, ELU, conv k1
            let rn = format!("decoder.layers.{li}.block");
            let mut h = x.clone();
            elu(&mut h);
            let h = self.conv(st, slot, &h, tt, &format!("{rn}.1.conv"), ch, ch / c.compress, c.residual_kernel, 1)?;
            slot += 1;
            let mut h = h;
            elu(&mut h);
            let h = self.conv(st, slot, &h, tt, &format!("{rn}.3.conv"), ch / c.compress, ch, 1, 1)?;
            slot += 1;
            for (a, b) in x.iter_mut().zip(&h) {
                *a += b;
            }
            li += 1;
        }
        elu(&mut x);
        let y = self.conv(st, slot, &x, tt, &format!("decoder.layers.{}.conv", li + 1), ch, 1, c.last_kernel, 1)?;
        st.frames += t;
        Ok(y)
    }

    /// All frames in one pass.
    pub fn decode(&self, codes: &[Vec<i32>]) -> Result<Vec<f32>> {
        let mut st = self.new_state();
        self.decode_chunk(&mut st, codes)
    }
}
