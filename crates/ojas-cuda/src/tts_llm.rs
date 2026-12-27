//! A Llama-architecture decoder that speaks audio tokens (the Indic text-to-speech language
//! models), on the card: weights in bfloat16 or int8, one recorded graph per generated token,
//! the choice of the token (penalty, temperature, nucleus) made on the card as well.
//!
//! Only the rows of the output head that can be audio or end tokens are kept: the model never
//! chooses a text token after the speech marker, and the head is a seventh of the bytes read
//! per token.

use crate::qwen35::{blocks, f32_bytes};
use crate::tts_llm_kernels::SRC;
use crate::tts_mio_kernels::SRC as MIO_SRC;
use crate::{CuBuf, CudaGpu, Recorded};
use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_formats::flat::{Dtype, Flat, FlatWriter};
use ojas_formats::safetensors::SafeIndex;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

type Pipe = crate::CuPipeline;

#[derive(Clone, Debug)]
pub struct LlmConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub rope_scaling: Option<(f64, f64, f64, f64)>,
    /// Set for the Cohere-style models (LayerNorm, attention and MLP side by side, some layers without rotation).
    pub rumik: Option<RumikSpec>,
    /// Qwen3-style blocks: an RMS norm of every query and key head before the rotation, and a query width
    /// (heads times head width) that may differ from the model width.
    pub qk_norm: bool,
}

/// What the Rumik-OSS-1 checkpoint (CC BY-NC 4.0, non-commercial; a research model: keep it replaceable) adds to the
/// Llama layout: one LayerNorm per block feeding attention and MLP in parallel, rotary positions on the
/// sliding-window layers only (the full-attention layers carry none), tied embeddings, and a stop predictor.
#[derive(Clone, Debug)]
pub struct RumikSpec {
    /// per layer: whether it rotates its queries and keys
    pub layer_rope: Vec<bool>,
    /// the sliding-window layers' window; the cache is not trimmed, so contexts stay within it
    pub window: usize,
    pub first_unit: usize,
    pub text_start: usize,
    pub audio_start: usize,
    pub audio_end: usize,
    /// tokens before the end token (or the stop predictor) may end the speech
    pub min_new: usize,
}

impl LlmConfig {
    pub fn from_json(text: &str) -> Result<LlmConfig> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let n = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("config: {k} missing"));
        let rs = &v["rope_scaling"];
        let rope_scaling = if rs.is_object() && rs["rope_type"].as_str() == Some("llama3") {
            let f = |k: &str| rs[k].as_f64().ok_or_else(|| anyhow!("rope_scaling.{k} missing"));
            Some((f("factor")?, f("low_freq_factor")?, f("high_freq_factor")?, f("original_max_position_embeddings")?))
        } else if rs.is_object() {
            bail!("rope scaling {} is not supported", rs["rope_type"]);
        } else {
            None
        };
        if v["model_type"].as_str() == Some("rumik_oss") {
            return Self::from_rumik(&v);
        }
        let c = LlmConfig {
            hidden: n("hidden_size")?,
            layers: n("num_hidden_layers")?,
            heads: n("num_attention_heads")?,
            kv_heads: n("num_key_value_heads")?,
            head_dim: v["head_dim"].as_u64().map_or_else(|| n("hidden_size").unwrap() / n("num_attention_heads").unwrap(), |x| x as usize),
            inter: n("intermediate_size")?,
            vocab: n("vocab_size")?,
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            rope_theta: v["rope_theta"].as_f64().unwrap_or(10000.0),
            rope_scaling,
            rumik: None,
            qk_norm: v["model_type"].as_str() == Some("qwen3"),
        };
        ensure!(c.head_dim == 128, "the attention kernel takes 128-wide heads");
        ensure!(c.hidden % 256 == 0 && c.inter % 256 == 0, "widths must be multiples of 256");
        ensure!(v["hidden_act"].as_str().unwrap_or("silu") == "silu", "only SiLU is supported");
        Ok(c)
    }

    fn from_rumik(v: &serde_json::Value) -> Result<LlmConfig> {
        let n = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("config: {k} missing"));
        ensure!(v["use_parallel_block"].as_bool() == Some(true), "only the parallel attention and MLP block is supported");
        ensure!(v["use_qk_norm"].as_bool() != Some(true), "query/key norms are not supported");
        ensure!(v["attention_bias"].as_bool() != Some(true), "attention biases are not supported");
        ensure!(v["tie_word_embeddings"].as_bool() == Some(true), "tied embeddings expected");
        ensure!(v["rope_scaling"].is_null(), "rope scaling is not supported");
        ensure!(v["logit_scale"].as_f64().unwrap_or(1.0) == 1.0, "a logit scale other than 1 is not supported");
        ensure!(v["position_embedding_type"].as_str() == Some("rope_gptj"), "interleaved rotary positions expected");
        ensure!(v["rotary_pct"].as_f64().unwrap_or(1.0) == 1.0, "rotary_pct must be 1");
        ensure!(v["hidden_act"].as_str().unwrap_or("silu") == "silu", "only SiLU is supported");
        let layers = n("num_hidden_layers")?;
        let types = v["layer_types"].as_array().ok_or_else(|| anyhow!("layer_types missing"))?;
        ensure!(types.len() == layers, "layer_types has {} entries for {layers} layers", types.len());
        let layer_rope = types
            .iter()
            .map(|t| match t.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => bail!("layer type {other:?} is not supported"),
            })
            .collect::<Result<Vec<_>>>()?;
        let c = LlmConfig {
            hidden: n("hidden_size")?,
            layers,
            heads: n("num_attention_heads")?,
            kv_heads: n("num_key_value_heads")?,
            head_dim: n("head_dim")?,
            inter: n("intermediate_size")?,
            vocab: n("vocab_size")?,
            eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            rope_theta: v["rope_theta"].as_f64().unwrap_or(10000.0),
            rope_scaling: None,
            rumik: Some(RumikSpec {
                layer_rope,
                window: n("sliding_window")?,
                first_unit: n("first_unit_id")?,
                text_start: n("text_start_token_id")?,
                audio_start: n("audio_start_token_id")?,
                audio_end: n("audio_end_token_id")?,
                min_new: 8,
            }),
            qk_norm: false,
        };
        ensure!(c.head_dim == 128, "the attention kernel takes 128-wide heads");
        ensure!(c.hidden % 256 == 0 && c.inter % 256 == 0, "widths must be multiples of 256");
        Ok(c)
    }

    /// The rotation frequencies of the half head, with the long-context rescaling applied.
    pub fn inv_freq(&self) -> Vec<f32> {
        let half = self.head_dim / 2;
        (0..half)
            .map(|i| {
                let f = 1.0 / self.rope_theta.powf(2.0 * i as f64 / self.head_dim as f64);
                match self.rope_scaling {
                    None => f as f32,
                    Some((factor, low, high, orig)) => {
                        let wl = 2.0 * std::f64::consts::PI / f;
                        let out = if wl < orig / high {
                            f
                        } else if wl > orig / low {
                            f / factor
                        } else {
                            let s = (orig / wl - low) / (high - low);
                            (1.0 - s) * f / factor + s * f
                        };
                        out as f32
                    }
                }
            })
            .collect()
    }
}

/// How the weights sit in memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Quant {
    Bf16,
    Int8,
    /// Four bits per layer weight (a bfloat16 scale per 64 inputs); the output head stays int8.
    Int4,
    /// As `Int4`, with the first two and last two layers in int8 (they carry most of the error).
    Int4Edges,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Bf,
    I8,
    Q4,
}

impl Kind {
    fn fam(self) -> &'static str {
        match self {
            Kind::Bf => "bf",
            Kind::I8 => "i8",
            Kind::Q4 => "q4",
        }
    }
}

/// What the token choice does: `temp <= 0` takes the best token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temp: f32,
    pub top_p: f32,
    pub rep: f32,
    pub seed: u32,
}

struct Wt {
    w: CuBuf,
    s: Option<CuBuf>,
    kind: Kind,
}

struct Layer {
    in_norm: CuBuf,
    post_norm: CuBuf,
    qkv: Wt,
    o: Wt,
    gate: Wt,
    up: Wt,
    down: Wt,
    /// the query and key head norms of the Qwen3-style blocks
    qkn: Option<(CuBuf, CuBuf)>,
}

const ENTRIES: [&str; 30] = [
    "llm_gemv_bf_8", "llm_gemv_bf_8r", "llm_gemv_bf_8g", "llm_gemv_i8_8", "llm_gemv_i8_8r", "llm_gemv_i8_8g", "llm_gemv_q4_8", "llm_gemv_q4_8r", "llm_gemv_q4_8g",
    "llm_gemv1_q4_0", "llm_gemv1_q4_1", "llm_gemv1_q4_2",
    "llm_gemv1_bf_0", "llm_gemv1_bf_1", "llm_gemv1_bf_2", "llm_gemv1_i8_0", "llm_gemv1_i8_1", "llm_gemv1_i8_2",
    "llm_embed", "llm_rope_kv", "llm_attn", "llm_pick1", "llm_pick2", "llm_rmsnorm", "llm_attn1",
    "llm_layernorm", "rumik_stop1", "rumik_stop2", "rumik_mask", "rumik_apply_stop",
];

/// The stop predictor: LayerNorm, a linear map to a quarter of the width, GELU, a linear map to one number.
struct StopHead {
    norm: CuBuf,
    w1: CuBuf,
    b1: CuBuf,
    w2: CuBuf,
    b2: f32,
    hid: CuBuf,
    flag: CuBuf,
    hidden: usize,
}

/// The rows of a `[heads * hd][k]` bfloat16 matrix reordered within each head: the even positions first, then the
/// odd ones. Applied to the query and key projections it turns the interleaved rotary pairs (2i, 2i + 1) into the
/// split-half pairs (i, i + hd / 2) the kernels rotate, and leaves every query-key product unchanged.
fn deinterleave_rows(raw: &[u8], heads: usize, hd: usize, k: usize) -> Vec<u8> {
    let row = k * 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for i in 0..hd / 2 {
            for (to, from) in [(i, 2 * i), (hd / 2 + i, 2 * i + 1)] {
                out[(h * hd + to) * row..(h * hd + to + 1) * row].copy_from_slice(&raw[(h * hd + from) * row..(h * hd + from + 1) * row]);
            }
        }
    }
    out
}

/// Token ids from `lo` the head can choose.
pub struct Range {
    pub lo: usize,
    pub rows: usize,
}

pub struct TtsLlm {
    gpu: CudaGpu,
    pub cfg: LlmConfig,
    pub quant: Quant,
    pub range: Range,
    pipes: HashMap<&'static str, Pipe>,
    layers: Vec<Layer>,
    embed: CuBuf,
    head: Wt,
    final_norm: CuBuf,
    inv_freq: CuBuf,
    /// the rotation frequencies of the layers that carry none (all zero), for the Cohere-style models
    no_rot: Option<CuBuf>,
    stop: Option<StopHead>,
    /// token ids `from..=to` the choice must never take (the ids between the end token and the audio units)
    mask: Option<(usize, usize)>,
    /// keep only this many best candidates when sampling (0: all)
    pub top_k: usize,
    kc: Vec<CuBuf>,
    vc: Vec<CuBuf>,
    h: CuBuf,
    qkv: CuBuf,
    att: CuBuf,
    act: CuBuf,
    xn: CuBuf,
    logits: CuBuf,
    cv: CuBuf,
    ci: CuBuf,
    state: CuBuf,
    seen: CuBuf,
    out_tokens: CuBuf,
    dummy: CuBuf,
    pub maxlen: usize,
    pub max_steps: usize,
    pub weight_bytes: usize,
    graph: RefCell<Option<(Sampling, Recorded)>>,
    /// the checkpoint, or none when the weights come from a pack
    index: Option<SafeIndex>,
    pack: Option<Flat>,
    embed_name: String,
    pub rounding: bool,
}

fn bits(v: f32) -> u32 {
    v.to_bits()
}

fn bf16_rows_to_i8(raw: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let g = k / 128;
    let mut q = vec![0u8; rows * k];
    let mut sc = vec![0f32; rows * g];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for ((qc, sc_c), raw_c) in q.chunks_mut(per * k).zip(sc.chunks_mut(per * g)).zip(raw.chunks(per * k * 2)) {
            s.spawn(move || {
                let mut buf = [0f32; 128];
                for r in 0..qc.len() / k {
                    for gi in 0..g {
                        let o = (r * k + gi * 128) * 2;
                        let mut mx = 0f32;
                        for (j, b) in buf.iter_mut().enumerate() {
                            *b = f32::from_bits(u32::from(u16::from_le_bytes([raw_c[o + 2 * j], raw_c[o + 2 * j + 1]])) << 16);
                            mx = mx.max(b.abs());
                        }
                        let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                        sc_c[r * g + gi] = scale;
                        for (j, b) in buf.iter().enumerate() {
                            qc[r * k + gi * 128 + j] = ((b / scale).round().clamp(-127.0, 127.0) as i8) as u8;
                        }
                    }
                }
            });
        }
    });
    (q, sc)
}

/// The bfloat16 scale of group `g` of a row, in the layout [step][lane / 8][word] of 16 groups.
fn put_scale(sc_row: &mut [u8], g: usize, scale_bf16: u16) {
    let (it, within) = (g / 16, g % 16);
    let (w, qd) = (within / 4, within % 4);
    let at = (it * 16 + qd * 4 + w) * 2;
    sc_row[at..at + 2].copy_from_slice(&scale_bf16.to_le_bytes());
}

/// One row of `k` nibbles (0 to 15, two's complement) in the order the kernel reads them:
/// element e of a 1024-step is word (e / 8) of the step, lane e / 8 % 32 of word e / 256.
fn pack_nibbles(nib: &[u8], rq: &mut [u8], k: usize) {
    for it in 0..k / 1024 {
        for wd in 0..4 {
            for l in 0..32 {
                let src = it * 1024 + (wd * 32 + l) * 8;
                let mut word = 0u32;
                for j in 0..8 {
                    word |= u32::from(nib[src + j]) << (4 * j);
                }
                let at = ((it * 32 + l) * 4 + wd) * 4;
                rq[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
}

/// Four-bit rows from codes already chosen offline: `codes` is `rows x k` signed values in -8..=7 (one
/// byte each), `scales` the bfloat16 scale of every 64 inputs, `rows x k / 64`.
fn codes_to_q4(codes: &[u8], scales: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let (per_row_q, per_row_s) = (k / 2, (k / 64) * 2);
    let mut q = vec![0u8; rows * per_row_q];
    let mut sc = vec![0u8; rows * per_row_s];
    let mut nib = vec![0u8; k];
    for r in 0..rows {
        for (n, c) in nib.iter_mut().zip(&codes[r * k..(r + 1) * k]) {
            *n = *c & 15;
        }
        pack_nibbles(&nib, &mut q[r * per_row_q..(r + 1) * per_row_q], k);
        for g in 0..k / 64 {
            let at = (r * (k / 64) + g) * 2;
            put_scale(&mut sc[r * per_row_s..(r + 1) * per_row_s], g, u16::from_le_bytes([scales[at], scales[at + 1]]));
        }
    }
    (q, sc)
}

/// Four-bit rows: two's-complement nibbles in the order the kernel reads them (see `W4` in the
/// kernels) and a bfloat16 scale per 64 inputs, chosen from a few clipping levels for the least
/// squared error.
fn bf16_rows_to_q4(raw: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nit = k / 64;
    let tiles = rows / 16;
    let tile_q = nit * 512;
    let tile_s = nit * 32;
    let mut q = vec![0u8; tiles * tile_q];
    let mut sc = vec![0u8; tiles * tile_s];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = tiles.div_ceil(threads);
    std::thread::scope(|s| {
        for ((qc, sc_c), raw_c) in q.chunks_mut(per * tile_q).zip(sc.chunks_mut(per * tile_s)).zip(raw.chunks(per * 16 * k * 2)) {
            s.spawn(move || {
                let mut nib = vec![0u8; 16 * k];
                let mut scales = vec![0u16; 16 * nit];
                for tl in 0..qc.len() / tile_q {
                    for r in 0..16 {
                        let row: Vec<f32> = (0..k)
                            .map(|j| {
                                let o = ((tl * 16 + r) * k + j) * 2;
                                f32::from_bits(u32::from(u16::from_le_bytes([raw_c[o], raw_c[o + 1]])) << 16)
                            })
                            .collect();
                        for g in 0..nit {
                            let blk = &row[g * 64..g * 64 + 64];
                            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                            let mut best = (f32::MAX, 1f32);
                            for clip in [1.0f32, 0.92, 0.85, 0.78, 0.7] {
                                let scale = if amax > 0.0 { f32::from_bits((amax * clip / 7.0).to_bits() & 0xffff_0000) } else { 1.0 };
                                let err: f32 = blk.iter().map(|v| (v - scale * (v / scale).round().clamp(-8.0, 7.0)).powi(2)).sum();
                                if err < best.0 {
                                    best = (err, scale);
                                }
                            }
                            scales[r * nit + g] = (best.1.to_bits() >> 16) as u16;
                            for (j, v) in blk.iter().enumerate() {
                                nib[r * k + g * 64 + j] = (((v / best.1).round().clamp(-8.0, 7.0) as i8 + 8) as u8) & 15;
                            }
                        }
                        let scale = best.1;
                        put_scale(&mut sc_c[r * per_row_s..(r + 1) * per_row_s], g, (scale.to_bits() >> 16) as u16);
                        for (j, v) in blk.iter().enumerate() {
                            nib[g * 64 + j] = ((v / scale).round().clamp(-8.0, 7.0) as i8 as u8) & 15;
                        }
                    }
                    pack_nibbles(&nib, &mut qc[r * per_row_q..(r + 1) * per_row_q], k);
                }
            });
        }
    });
    (q, sc)
}

fn kind_of(quant: Quant, head: bool) -> Kind {
    match (quant, head) {
        (Quant::Bf16, _) => Kind::Bf,
        (Quant::Int8, _) | (Quant::Int4 | Quant::Int4Edges, true) => Kind::I8,
        (Quant::Int4 | Quant::Int4Edges, false) => Kind::Q4,
    }
}

/// The bytes the card holds for `rows` x `k` bfloat16 values `raw` of this kind: the weights and their scales (float32
/// per row for int8, bfloat16 per 64 inputs for four bits; none for bfloat16).
fn quantise(kind: Kind, raw: &[u8], rows: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok(match kind {
        Kind::Bf => (raw.to_vec(), Vec::new()),
        Kind::I8 => {
            let (q, s) = bf16_rows_to_i8(raw, rows, k);
            (q, f32_bytes(&s).to_vec())
        }
        Kind::Q4 => {
            ensure!(k % 1024 == 0, "4-bit weights need inputs in multiples of 1024");
            bf16_rows_to_q4(raw, rows, k)
        }
    })
}

/// The tag a quantisation has in a pack's name; none for the one that needs no pack.
fn quant_tag(quant: Quant) -> Option<&'static str> {
    match quant {
        Quant::Bf16 => None,
        Quant::Int8 => Some("int8"),
        Quant::Int4 => Some("int4"),
        Quant::Int4Edges => Some("int4e"),
    }
}

fn index_raw_bf16(index: &SafeIndex, name: &str) -> Result<Vec<u8>> {
    match index.dtype(name)? {
        "BF16" => index.read_raw(name),
        "F32" => Ok(f32_to_bf16(&index.read_raw(name)?)),
        other => bail!("{name}: {other} weights are not supported"),
    }
}

fn index_rows_bf16(index: &SafeIndex, name: &str, lo: usize, rows: usize, d: usize) -> Result<Vec<u8>> {
    match index.dtype(name)? {
        "BF16" => index.read_slice(name, lo * d * 2, rows * d * 2),
        "F32" => Ok(f32_to_bf16(&index.read_slice(name, lo * d * 4, rows * d * 4)?)),
        other => bail!("{name}: {other} weights are not supported"),
    }
}

/// Writes the pack of the checkpoint in `dir` for `quant` and the head rows `lo .. lo + rows` to `out`: every
/// weight as the card holds it (see [`TtsLlm::new`]), the norms, and the whole token table in bfloat16 (the
/// prompt reads its rows from it). The numbers are those the load computes, so a run on the pack is the
/// same run.
pub fn pack_checkpoint(dir: &Path, quant: Quant, lo: usize, rows: usize, out: &Path) -> Result<()> {
    let tag = quant_tag(quant).context("a bfloat16 model needs no pack: the checkpoint is what the card holds")?;
    let cfg = LlmConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
    ensure!(lo + rows <= cfg.vocab, "head range outside the vocabulary");
    let index = SafeIndex::open(dir)?;
    let (d, inter) = (cfg.hidden, cfg.inter);
    let kvd = cfg.kv_heads * cfg.head_dim;
    let mut w = FlatWriter::create(out)?;
    for (k, v) in [("kind", "tts_llm".to_string()), ("quant", tag.to_string()), ("lo", lo.to_string()), ("rows", rows.to_string()),
        ("hidden", d.to_string()), ("layers", cfg.layers.to_string()), ("vocab", cfg.vocab.to_string())] {
        w.meta(k, &v);
    }
    let norm = |w: &mut FlatWriter, name: &str, to: &str| -> Result<()> {
        let v = index.read_f32(name)?;
        w.f32(to, &[v.len()], &v)
    };
    let mut put = |w: &mut FlatWriter, name: &str, kind: Kind, raw: &[u8], rows: usize, k: usize| -> Result<()> {
        let (q, s) = quantise(kind, raw, rows, k)?;
        w.tensor(&format!("{name}.w"), Dtype::U8, &[q.len()], &q)?;
        w.tensor(&format!("{name}.s"), Dtype::U8, &[s.len()], &s)
    };
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}");
        let kind = kind_of(quant, quant == Quant::Int4Edges && (l < 2 || l + 2 >= cfg.layers));
        norm(&mut w, &format!("{p}.input_layernorm.weight"), &format!("l{l}.in_norm"))?;
        norm(&mut w, &format!("{p}.post_attention_layernorm.weight"), &format!("l{l}.post_norm"))?;
        let mut qkv = index_raw_bf16(&index, &format!("{p}.self_attn.q_proj.weight"))?;
        qkv.extend(index_raw_bf16(&index, &format!("{p}.self_attn.k_proj.weight"))?);
        qkv.extend(index_raw_bf16(&index, &format!("{p}.self_attn.v_proj.weight"))?);
        put(&mut w, &format!("l{l}.qkv"), kind, &qkv, d + 2 * kvd, d)?;
        for (to, from, n, k) in [("o", "self_attn.o_proj", d, d), ("gate", "mlp.gate_proj", inter, d), ("up", "mlp.up_proj", inter, d), ("down", "mlp.down_proj", d, inter)] {
            put(&mut w, &format!("l{l}.{to}"), kind, &index_raw_bf16(&index, &format!("{p}.{from}.weight"))?, n, k)?;
        }
    }
    norm(&mut w, "model.norm.weight", "final_norm")?;
    let embed_name = "model.embed_tokens.weight";
    let head_name = if index.contains("lm_head.weight") { "lm_head.weight" } else { embed_name };
    put(&mut w, "head", Kind::I8, &index_rows_bf16(&index, head_name, lo, rows, d)?, rows, d)?;
    let table = index_rows_bf16(&index, embed_name, 0, cfg.vocab, d)?;
    w.tensor("embed", Dtype::Bf16, &[cfg.vocab, d], &table)?;
    w.finish()
}

impl TtsLlm {
    /// Load `dir` (config.json and safetensors) with the head restricted to token ids
    /// `lo .. lo + rows`. `maxlen` is the longest sequence (prompt and speech).
    pub fn new(dir: &Path, quant: Quant, lo: usize, rows: usize, maxlen: usize) -> Result<TtsLlm> {
        TtsLlm::new_with(dir, quant, lo, rows, maxlen, None)
    }

    /// As `new`, with the layer matrices taken from a calibrated four-bit file when one is given: the matrices
    /// it holds are four-bit with the codes it chose, the others int8 (the ones that did not survive four bits).
    pub fn new_with(dir: &Path, quant: Quant, lo: usize, rows: usize, maxlen: usize, calibrated: Option<&Path>) -> Result<TtsLlm> {
        let gpu = CudaGpu::new(0)?;
        let cfg = LlmConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        ensure!(lo + rows <= cfg.vocab, "head range outside the vocabulary");
        let pack = Self::find_pack(dir, quant, lo, rows, &cfg);
        let index = if pack.is_some() { None } else { Some(SafeIndex::open(dir)?) };
        let mut pipes = HashMap::new();
        let src = if cfg.rumik.is_some() { format!("#define ROPE_F32 1\n{SRC}") } else { SRC.to_string() };
        for e in ENTRIES.iter().filter(|e| !e.is_empty()) {
            pipes.insert(*e, gpu.kept_pipeline(&src, e).with_context(|| format!("compiling {e}"))?);
        }
        if cfg.qk_norm {
            pipes.insert("mio_qknorm", gpu.kept_pipeline(MIO_SRC, "mio_qknorm").context("compiling mio_qknorm")?);
        }
        let d = cfg.hidden;
        let kvd = cfg.kv_heads * cfg.head_dim;
        let qd = cfg.heads * cfg.head_dim;
        let qkv_n = qd + 2 * kvd;
        let max_steps = maxlen;
        let mut m = TtsLlm {
            dummy: gpu.alloc_bytes(64)?,
            embed: gpu.alloc_bytes(1)?,
            head: Wt { w: gpu.alloc_bytes(1)?, s: None, kind: Kind::Bf },
            final_norm: gpu.alloc_bytes(1)?,
            inv_freq: gpu.upload_bytes(f32_bytes(&cfg.inv_freq()))?,
            no_rot: if cfg.rumik.is_some() { Some(gpu.upload_bytes(f32_bytes(&vec![0f32; cfg.head_dim / 2]))?) } else { None },
            stop: None,
            mask: None,
            top_k: 0,
            kc: vec![],
            vc: vec![],
            h: gpu.alloc_uninit(8 * d)?,
            qkv: gpu.alloc_uninit(8 * qkv_n)?,
            att: gpu.alloc_uninit(8 * qd)?,
            act: gpu.alloc_uninit(8 * cfg.inter)?,
            xn: gpu.alloc_uninit(8 * d)?,
            logits: gpu.alloc_uninit(rows)?,
            cv: gpu.alloc_uninit(1024)?,
            ci: gpu.alloc_uninit(1024)?,
            state: gpu.alloc_bytes(16)?,
            seen: gpu.alloc_bytes(cfg.vocab.div_ceil(4) * 4)?,
            out_tokens: gpu.alloc_bytes(max_steps * 4)?,
            layers: vec![],
            pipes,
            gpu,
            quant,
            range: Range { lo, rows },
            maxlen,
            max_steps,
            weight_bytes: 0,
            graph: RefCell::new(None),
            embed_name: "model.embed_tokens.weight".into(),
            index,
            pack,
            cfg,
            rounding: true,
        };
        m.load()?;
        Ok(m)
    }

    pub fn gpu(&self) -> &CudaGpu {
        &self.gpu
    }

    /// A layer matrix made of the checkpoint tensors `names` (rows stacked): from the calibrated file when it holds
    /// all of them, else as `upload_w` would.
    fn upload_named(&mut self, names: &[String], raw: &[u8], rows: usize, k: usize, edge: bool) -> Result<Wt> {
        let Some(cal) = &self.calibrated else { return self.upload_w(raw, rows, k, edge) };
        if !names.iter().all(|n| cal.contains(&format!("{n}.q"))) {
            let (q, s) = bf16_rows_to_i8(raw, rows, k);
            self.weight_bytes += q.len() + s.len() * 4;
            return Ok(Wt { w: self.gpu.upload_bytes(&q)?, s: Some(self.gpu.upload_bytes(f32_bytes(&s))?), kind: Kind::I8 });
        }
        let (mut codes, mut scales) = (vec![], vec![]);
        for n in names {
            codes.extend(cal.read_raw(&format!("{n}.q"))?);
            scales.extend(cal.read_raw(&format!("{n}.s"))?);
        }
        ensure!(codes.len() == rows * k && scales.len() == rows * (k / 64) * 2, "calibrated {:?}: wrong size", names);
        let (q, s) = codes_to_q4(&codes, &scales, rows, k);
        self.weight_bytes += q.len() + s.len();
        Ok(Wt { w: self.gpu.upload_bytes(&q)?, s: Some(self.gpu.upload_bytes(&s)?), kind: Kind::Q4 })
    }

    fn upload_w(&mut self, raw: &[u8], rows: usize, k: usize, head: bool) -> Result<Wt> {
        let kind = kind_of(self.quant, head);
        let (q, s) = quantise(kind, raw, rows, k)?;
        self.weight_bytes += q.len() + s.len();
        Ok(Wt { w: self.gpu.upload_bytes(&q)?, s: if kind == Kind::Bf { None } else { Some(self.gpu.upload_bytes(&s)?) }, kind })
    }

    /// A weight of the pack: its bytes and scales as the card holds them.
    fn packed_w(&mut self, p: &Flat, name: &str, head: bool) -> Result<Wt> {
        let kind = kind_of(self.quant, head);
        let (w, s) = (p.bytes(&format!("{name}.w"))?, p.bytes(&format!("{name}.s"))?);
        self.weight_bytes += w.len() + s.len();
        Ok(Wt { w: self.gpu.upload_bytes(w)?, s: Some(self.gpu.upload_bytes(s)?), kind })
    }

    /// The pack for this model and quantisation, if there is one made for the same shapes.
    fn find_pack(dir: &Path, quant: Quant, lo: usize, rows: usize, cfg: &LlmConfig) -> Option<Flat> {
        let tag = quant_tag(quant)?;
        let stem = format!("{}.{tag}", dir.file_name()?.to_string_lossy());
        let path = ojas_formats::flat::locate(dir, &stem)?;
        let flat = Flat::open(&path).map_err(|e| tracing::warn!("{}: {e:#}", path.display())).ok()?;
        let want = [("kind", "tts_llm".to_string()), ("quant", tag.to_string()), ("lo", lo.to_string()), ("rows", rows.to_string()),
            ("hidden", cfg.hidden.to_string()), ("layers", cfg.layers.to_string()), ("vocab", cfg.vocab.to_string())];
        if let Some((k, v)) = want.iter().find(|(k, v)| flat.meta(k) != Some(v.as_str())) {
            tracing::warn!("{} was made for another model or quantisation ({k} is not {v}): reading the checkpoint", path.display());
            return None;
        }
        Some(flat)
    }

    fn norm_vec(&self, name: &str) -> Result<CuBuf> {
        let v = self.index.as_ref().context("no checkpoint")?.read_f32(name)?;
        self.gpu.upload_bytes(f32_bytes(&v))
    }

    fn load_packed(&mut self, p: &Flat) -> Result<()> {
        p.read_ahead();
        for l in 0..self.cfg.layers {
            let edge = self.quant == Quant::Int4Edges && (l < 2 || l + 2 >= self.cfg.layers);
            let layer = Layer {
                in_norm: self.gpu.upload_bytes(f32_bytes(&p.f32(&format!("l{l}.in_norm"))?))?,
                post_norm: self.gpu.upload_bytes(f32_bytes(&p.f32(&format!("l{l}.post_norm"))?))?,
                qkv: self.packed_w(p, &format!("l{l}.qkv"), edge)?,
                o: self.packed_w(p, &format!("l{l}.o"), edge)?,
                gate: self.packed_w(p, &format!("l{l}.gate"), edge)?,
                up: self.packed_w(p, &format!("l{l}.up"), edge)?,
                down: self.packed_w(p, &format!("l{l}.down"), edge)?,
                qkn: None,
            };
            self.layers.push(layer);
            let kv_bytes = self.cfg.kv_heads * self.maxlen * self.cfg.head_dim * 2;
            self.kc.push(self.gpu.alloc_bytes(kv_bytes)?);
            self.vc.push(self.gpu.alloc_bytes(kv_bytes)?);
        }
        self.final_norm = self.gpu.upload_bytes(f32_bytes(&p.f32("final_norm")?))?;
        self.head = self.packed_w(p, "head", true)?;
        let (lo, d) = (self.range.lo, self.cfg.hidden);
        let emb = p.slice("embed", lo * d * 2, self.range.rows * d * 2)?;
        self.weight_bytes += emb.len();
        let mut spare = emb.to_vec();
        spare.resize(spare.len() + d * 2, 0);
        self.embed = self.gpu.upload_bytes(&spare)?;
        Ok(())
    }

    fn load(&mut self) -> Result<()> {
        if let Some(p) = self.pack.take() {
            let loaded = self.load_packed(&p);
            self.pack = Some(p);
            return loaded;
        }
        let (d, inter) = (self.cfg.hidden, self.cfg.inter);
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        let qd = self.cfg.heads * self.cfg.head_dim;
        for l in 0..self.cfg.layers {
            let p = format!("model.layers.{l}");
            let edge = self.quant == Quant::Int4Edges && (l < 2 || l + 2 >= self.cfg.layers);
            let nm = |n: &str| format!("{p}.{n}.weight");
            let nm_n = |n: &str| format!("{p}.self_attn.{n}.weight");
            let (mut q, mut k) = (self.raw_bf16(&nm("self_attn.q_proj"))?, self.raw_bf16(&nm("self_attn.k_proj"))?);
            if self.cfg.rumik.is_some() {
                q = deinterleave_rows(&q, self.cfg.heads, self.cfg.head_dim, d);
                k = deinterleave_rows(&k, self.cfg.kv_heads, self.cfg.head_dim, d);
            }
            let mut qkv = q;
            qkv.extend(k);
            qkv.extend(self.raw_bf16(&nm("self_attn.v_proj"))?);
            let strip = |n: String| n.trim_end_matches(".weight").to_string();
            let layer = Layer {
                in_norm: self.norm_vec(&format!("{p}.input_layernorm.weight"))?,
                post_norm: if self.cfg.rumik.is_some() { self.gpu.alloc_bytes(64)? } else { self.norm_vec(&format!("{p}.post_attention_layernorm.weight"))? },
                qkv: self.upload_named(&["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"].map(|n| strip(nm(n))), &qkv, qd + 2 * kvd, d, edge)?,
                o: {
                    let r = self.raw_bf16(&nm("self_attn.o_proj"))?;
                    self.upload_named(&[strip(nm("self_attn.o_proj"))], &r, d, qd, edge)?
                },
                gate: {
                    let r = self.raw_bf16(&nm("mlp.gate_proj"))?;
                    self.upload_named(&[strip(nm("mlp.gate_proj"))], &r, inter, d, edge)?
                },
                up: {
                    let r = self.raw_bf16(&nm("mlp.up_proj"))?;
                    self.upload_named(&[strip(nm("mlp.up_proj"))], &r, inter, d, edge)?
                },
                down: {
                    let r = self.raw_bf16(&nm("mlp.down_proj"))?;
                    self.upload_named(&[strip(nm("mlp.down_proj"))], &r, d, inter, edge)?
                },
                qkn: if self.cfg.qk_norm { Some((self.norm_vec(&nm_n("q_norm"))?, self.norm_vec(&nm_n("k_norm"))?)) } else { None },
            };
            ensure!(layer.gate.kind == layer.up.kind, "layer {l}: gate and up must share a weight format");
            self.layers.push(layer);
            let kv_bytes = self.cfg.kv_heads * self.maxlen * self.cfg.head_dim * 2;
            self.kc.push(self.gpu.alloc_bytes(kv_bytes)?);
            self.vc.push(self.gpu.alloc_bytes(kv_bytes)?);
        }
        self.final_norm = self.norm_vec("model.norm.weight")?;
        if self.cfg.rumik.is_some() {
            self.stop = Some(self.load_stop()?);
        }
        let (lo, rows) = (self.range.lo, self.range.rows);
        let head_name = if self.index.as_ref().is_some_and(|i| i.contains("lm_head.weight")) { "lm_head.weight".to_string() } else { self.embed_name.clone() };
        let head = self.rows_bf16(&head_name, lo, rows, d)?;
        self.head = self.upload_w(&head, rows, d, true)?;
        let mut emb = self.rows_bf16(&self.embed_name.clone(), lo, rows, d)?;
        self.weight_bytes += emb.len();
        // one spare row after the head's range: the prompt's last token when it is outside the range
        emb.resize(emb.len() + d * 2, 0);
        self.embed = self.gpu.upload_bytes(&emb)?;
        Ok(())
    }

    fn load_stop(&mut self) -> Result<StopHead> {
        let idx = self.index.as_ref().context("no checkpoint")?;
        let d = self.cfg.hidden;
        let mut norm = idx.read_f32("stop_predictor.0.weight")?;
        norm.extend(idx.read_f32("stop_predictor.0.bias")?);
        let hidden = idx.shape("stop_predictor.1.weight")?[0];
        ensure!(norm.len() == 2 * d && idx.shape("stop_predictor.1.weight")?[1] == d, "stop predictor: unexpected shapes");
        let b2 = idx.read_f32("stop_predictor.3.bias")?[0];
        let w1 = index_raw_bf16(idx, "stop_predictor.1.weight")?;
        let (b1, w2) = (idx.read_f32("stop_predictor.1.bias")?, idx.read_f32("stop_predictor.3.weight")?);
        Ok(StopHead {
            norm: self.gpu.upload_bytes(f32_bytes(&norm))?,
            w1: self.gpu.upload_bytes(&w1)?,
            b1: self.gpu.upload_bytes(f32_bytes(&b1))?,
            w2: self.gpu.upload_bytes(f32_bytes(&w2))?,
            b2,
            hid: self.gpu.alloc_uninit(hidden)?,
            flag: self.gpu.alloc_bytes(16)?,
            hidden,
        })
    }

    /// A tensor's bytes as bfloat16: stored as such, or rounded from float32 (some checkpoints
    /// ship float32 under a bfloat16 config).
    fn raw_bf16(&self, name: &str) -> Result<Vec<u8>> { index_raw_bf16(self.index.as_ref().context("no checkpoint")?, name) }

    /// `rows` rows of width `d`, from row `lo`, as bfloat16 bytes.
    fn rows_bf16(&self, name: &str, lo: usize, rows: usize, d: usize) -> Result<Vec<u8>> {
        if let Some(p) = &self.pack {
            return Ok(p.slice("embed", lo * d * 2, rows * d * 2)?.to_vec());
        }
        index_rows_bf16(self.index.as_ref().context("no checkpoint")?, name, lo, rows, d)
    }

    /// Embedding rows of arbitrary token ids, from the checkpoint (the prompt).
    pub fn embed_rows(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let d = self.cfg.hidden;
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            ensure!(id < self.cfg.vocab, "token {id} outside the vocabulary");
            let b = self.rows_bf16(&self.embed_name, id, 1, d)?;
            out.extend(b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)));
        }
        Ok(out)
    }

    fn launch(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: u32, smem: u32) -> Result<()> {
        self.gpu.dispatch_pipeline(&self.pipes[name], bufs, consts, grid, [block, 1, 1], smem)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, nb: usize, epi: &str, w: &Wt, w2: Option<&Wt>, x: &CuBuf, nw: Option<&CuBuf>, y: &CuBuf, res: &CuBuf, k: usize, n: usize, rnd: bool) -> Result<()> {
        let fam = w.kind.fam();
        let s = w.s.as_ref().unwrap_or(&self.dummy);
        let (w2b, s2) = match w2 {
            Some(t) => (&t.w, t.s.as_ref().unwrap_or(&self.dummy)),
            None => (&self.dummy, &self.dummy),
        };
        let (name, x, norm, smem) = if nb == 1 {
            let e = match epi {
                "" => 0,
                "r" => 1,
                _ => 2,
            };
            (format!("llm_gemv1_{fam}_{e}"), x, nw.is_some(), (k * 2) as u32)
        } else if let Some(nw) = nw {
            // a prompt chunk: normalise its rows once, then read them as plain inputs
            self.launch("llm_rmsnorm", &[(x, 0), (nw, 0), (&self.xn, 0)], &[k as u32, bits(self.cfg.eps)], [nb as u32, 1, 1], 256, 0)?;
            (format!("llm_gemv_{fam}_{nb}{epi}"), &self.xn, false, 0)
        } else {
            (format!("llm_gemv_{fam}_{nb}{epi}"), x, false, 0)
        };
        self.launch(
            &name,
            &[(&w.w, 0), (s, 0), (w2b, 0), (s2, 0), (x, 0), (nw.unwrap_or(&self.dummy), 0), (y, 0), (res, 0)],
            &[k as u32, n as u32, bits(self.cfg.eps), u32::from(rnd && self.rounding), u32::from(norm)],
            [if w.kind == Kind::Q4 { (n / 16) as u32 } else { blocks(n, 8) }, 1, 1],
            256,
            smem,
        )
    }

    /// One pass of all layers over `nb` (1 or 8) tokens held in `h`, `t` of them real.
    fn layers_pass(&self, nb: usize, t: usize) -> Result<()> {
        self.layers_pass_to(nb, t, self.layers.len())
    }

    /// The first `upto` layers only.
    fn layers_pass_to(&self, nb: usize, t: usize, upto: usize) -> Result<()> {
        let (d, inter) = (self.cfg.hidden, self.cfg.inter);
        let (nh, kv, hd) = (self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim);
        let qkv_n = (nh + 2 * kv) * hd;
        let qd = nh * hd;
        for (l, ly) in self.layers.iter().enumerate().take(upto) {
            if self.cfg.rumik.is_some() {
                // one LayerNorm feeds attention and MLP; both add to the stream
                self.launch("llm_layernorm", &[(&self.h, 0), (&ly.in_norm, 0), (&self.xn, 0)], &[d as u32, bits(self.cfg.eps)], [nb as u32, 1, 1], 256, 0)?;
                self.gemv(nb, "", &ly.qkv, None, &self.xn, None, &self.qkv, &self.dummy, d, qkv_n, true)?;
                self.attention(l, nb, t)?;
                self.gemv(nb, "g", &ly.gate, Some(&ly.up), &self.xn, None, &self.act, &self.dummy, d, inter, true)?;
                self.gemv(nb, "r", &ly.o, None, &self.att, None, &self.dummy, &self.h, qd, d, true)?;
                self.gemv(nb, "r", &ly.down, None, &self.act, None, &self.dummy, &self.h, inter, d, true)?;
                continue;
            }
            self.gemv(nb, "", &ly.qkv, None, &self.h, Some(&ly.in_norm), &self.qkv, &self.dummy, d, qkv_n, true)?;
            self.attention(l, nb, t)?;
            self.gemv(nb, "r", &ly.o, None, &self.att, None, &self.dummy, &self.h, qd, d, true)?;
            self.gemv(nb, "g", &ly.gate, Some(&ly.up), &self.h, Some(&ly.post_norm), &self.act, &self.dummy, d, inter, true)?;
            self.gemv(nb, "r", &ly.down, None, &self.act, None, &self.dummy, &self.h, inter, d, true)?;
        }
        Ok(())
    }

    /// Rotation, cache write and attention of layer `l` over `qkv`, into `att`.
    fn attention(&self, l: usize, nb: usize, t: usize) -> Result<()> {
        let (nh, kv, hd) = (self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim);
        let per = (nh + 2 * kv) * hd / 2;
        if let Some((qn, kn)) = &self.layers[l].qkn {
            self.launch("mio_qknorm", &[(&self.qkv, 0), (qn, 0), (kn, 0)], &[nh as u32, kv as u32, bits(self.cfg.eps)], [(nh + kv) as u32, t as u32, 1], 128, 0)?;
        }
        let rotates = self.cfg.rumik.as_ref().is_none_or(|r| r.layer_rope[l]);
        let freq = match (&self.no_rot, rotates) {
            (Some(z), false) => z,
            _ => &self.inv_freq,
        };
        if nb == 1 {
            self.launch(
                "llm_attn1",
                &[(&self.qkv, 0), (&self.kc[l], 0), (&self.vc[l], 0), (&self.state, 0), (freq, 0), (&self.att, 0)],
                &[nh as u32, kv as u32, self.maxlen as u32, bits(1.0 / (hd as f32).sqrt())],
                [nh as u32, 1, 1],
                256,
                ((self.maxlen + 3 & !3) + 128 + 16 * 128) as u32 * 4,
            )
        } else {
            self.launch(
                "llm_rope_kv",
                &[(&self.qkv, 0), (&self.kc[l], 0), (&self.vc[l], 0), (&self.state, 0), (freq, 0)],
                &[nh as u32, kv as u32, hd as u32, self.maxlen as u32],
                [blocks(per, 256), t as u32, 1],
                256,
                0,
            )?;
            self.launch(
                "llm_attn",
                &[(&self.qkv, 0), (&self.kc[l], 0), (&self.vc[l], 0), (&self.state, 0), (&self.att, 0)],
                &[nh as u32, kv as u32, self.maxlen as u32, bits(1.0 / (hd as f32).sqrt())],
                [nh as u32, t as u32, 1],
                256,
                ((self.maxlen + 128) * 4) as u32,
            )
        }
    }

    fn set_state(&mut self, pos: i32, token: i32, step: i32, seed: i32) -> Result<()> {
        let mut b: Vec<u8> = vec![];
        for v in [pos, token, step, seed] {
            b.extend(v.to_le_bytes());
        }
        self.gpu.write_bytes(&mut self.state, 0, &b)
    }

    /// Run the prompt `ids` through the layers except its last token (the first decode step takes
    /// that one), filling the cache. Returns nothing: the first generated token comes from `step`.
    pub fn prefill(&mut self, ids: &[usize], sampling: &Sampling) -> Result<()> {
        ensure!(!ids.is_empty() && ids.len() + self.max_steps.min(64) <= self.maxlen + 64, "prompt of {} tokens", ids.len());
        let d = self.cfg.hidden;
        let emb = self.embed_rows(&ids[..ids.len() - 1])?;
        let n = ids.len() - 1;
        let mut pos = 0;
        while pos < n {
            let c = (n - pos).min(8);
            let mut chunk = emb[pos * d..(pos + c) * d].to_vec();
            chunk.resize(8 * d, 0.0);
            self.set_state(pos as i32, 0, 0, sampling.seed as i32)?;
            self.gpu.write_bytes(&mut self.h, 0, f32_bytes(&chunk))?;
            self.layers_pass(8, c)?;
            pos += c;
        }
        // the seen flags: every prompt token, then the state for the first decode step
        let mut seen = vec![0u8; self.cfg.vocab.div_ceil(4) * 4];
        for &i in ids {
            seen[i] = 1;
        }
        self.gpu.write_bytes(&mut self.seen, 0, &seen)?;
        let last = ids[n];
        let first = if (self.range.lo..self.range.lo + self.range.rows).contains(&last) {
            last
        } else {
            let row = self.embed_rows(&[last])?;
            let bytes: Vec<u8> = row.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
            self.gpu.write_bytes(&mut self.embed, self.range.rows * d * 2, &bytes)?;
            self.range.lo + self.range.rows
        };
        self.set_state(n as i32, first as i32, 0, sampling.seed as i32)?;
        Ok(())
    }

    fn decode_body(&self, sp: &Sampling) -> Result<()> {
        let d = self.cfg.hidden;
        let ids = &self.dummy;
        self.launch("llm_embed", &[(&self.embed, 0), (ids, 0), (&self.state, 0), (&self.h, 0)], &[d as u32, 1, self.range.lo as u32], [blocks(d, 256), 1, 1], 256, 0)?;
        self.layers_pass(1, 1)?;
        if let (Some(rk), Some(st)) = (&self.cfg.rumik, &self.stop) {
            self.launch("llm_layernorm", &[(&self.h, 0), (&self.final_norm, 0), (&self.xn, 0)], &[d as u32, bits(self.cfg.eps)], [1, 1, 1], 256, 0)?;
            self.launch("rumik_stop1", &[(&self.xn, 0), (&st.norm, 0), (&st.w1, 0), (&st.b1, 0), (&st.hid, 0)], &[d as u32, st.hidden as u32, bits(1e-5)], [(st.hidden / 8) as u32, 1, 1], 256, (d * 4) as u32)?;
            self.launch("rumik_stop2", &[(&st.hid, 0), (&st.w2, 0), (&st.flag, 0)], &[st.hidden as u32, bits(st.b2)], [1, 1, 1], 256, 0)?;
            self.gemv(1, "", &self.head, None, &self.xn, None, &self.logits, &self.dummy, d, self.range.rows, true)?;
            self.launch(
                "rumik_mask",
                &[(&self.logits, 0), (&self.state, 0)],
                &[self.range.lo as u32, self.range.rows as u32, rk.text_start as u32, rk.audio_start as u32, rk.audio_end as u32, rk.min_new as u32],
                [blocks(self.range.rows, 256), 1, 1],
                256,
                0,
            )?;
        } else {
            self.gemv(1, "", &self.head, None, &self.h, Some(&self.final_norm), &self.logits, &self.dummy, d, self.range.rows, true)?;
        }
        if let Some((from, to)) = self.mask {
            self.launch("rumik_mask", &[(&self.logits, 0), (&self.state, 0)], &[self.range.lo as u32, self.range.rows as u32, from as u32, to as u32, 0, 0], [blocks(self.range.rows, 256), 1, 1], 256, 0)?;
        }
        self.launch("llm_pick1", &[(&self.logits, 0), (&self.seen, 0), (&self.cv, 0), (&self.ci, 0)], &[self.range.rows as u32, self.range.lo as u32, bits(sp.rep)], [128, 1, 1], 256, 0)?;
        self.launch("llm_pick2", &[(&self.cv, 0), (&self.ci, 0), (&self.state, 0), (&self.seen, 0), (&self.out_tokens, 0)], &[bits(sp.temp), bits(sp.top_p), 1, self.top_k as u32], [1, 1, 1], 1024, 0)?;
        if let (Some(rk), Some(st)) = (&self.cfg.rumik, &self.stop) {
            self.launch("rumik_apply_stop", &[(&self.state, 0), (&self.out_tokens, 0), (&st.flag, 0)], &[rk.audio_end as u32, rk.min_new as u32], [1, 1, 1], 32, 0)?;
        }
        Ok(())
    }

    /// Ids `from..=to` can never be chosen (they lie inside the head's range but are neither audio nor the end token).
    pub fn set_mask(&mut self, from: usize, to: usize) {
        self.mask = Some((from, to));
        *self.graph.borrow_mut() = None;
    }

    /// Keep only the `k` best candidates when sampling (0: all); the recorded step is made again.
    pub fn set_top_k(&mut self, k: usize) {
        if self.top_k != k {
            self.top_k = k;
            *self.graph.borrow_mut() = None;
        }
    }

    /// The stop predictor's output (before the sigmoid) of the last step, for the models that have one.
    pub fn stop_logit(&self) -> Result<Option<f32>> {
        let Some(st) = &self.stop else { return Ok(None) };
        let mut b = [0u8; 4];
        self.gpu.read_bytes(&st.flag, 4, &mut b)?;
        Ok(Some(f32::from_le_bytes(b)))
    }

    /// One generated token (after `prefill`, or the previous call). Uses a recorded graph.
    pub fn step(&self, sp: &Sampling) -> Result<i32> {
        let mut g = self.graph.borrow_mut();
        // the seed lives in the device state, so a new seed replays the same graph
        if g.as_ref().is_none_or(|(s, _)| (s.temp, s.top_p, s.rep) != (sp.temp, sp.top_p, sp.rep)) {
            *g = None;
            // the recording does not run it: take one plain step first only when none was recorded
            let rec = self.gpu.capture(&mut |_| self.decode_body(sp))?.context("no graph recorded")?;
            *g = Some((*sp, rec));
        }
        self.gpu.replay(&g.as_ref().unwrap().1)?;
        let mut b = [0u8; 4];
        self.gpu.read_bytes(&self.state, 4, &mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    /// How often the best token after only the first `exits[i]` layers (through the final norm and
    /// the head) is the best token of the whole model, over `steps` greedy steps from the prompt
    /// `ids`: what a draft made from the model's own early layers could hope to have accepted.
    pub fn exit_agreement(&mut self, ids: &[usize], steps: usize, exits: &[usize]) -> Result<Vec<f64>> {
        let sp = Sampling { temp: 0.0, top_p: 1.0, rep: 1.0, seed: 1 };
        self.prefill(ids, &sp)?;
        let d = self.cfg.hidden;
        let mut hits = vec![0usize; exits.len()];
        let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        for _ in 0..steps {
            let mut guesses = vec![];
            for &e in exits {
                let ids = &self.dummy;
                self.launch("llm_embed", &[(&self.embed, 0), (ids, 0), (&self.state, 0), (&self.h, 0)], &[d as u32, 1, self.range.lo as u32], [blocks(d, 256), 1, 1], 256, 0)?;
                self.layers_pass_to(1, 1, e)?;
                self.gemv(1, "", &self.head, None, &self.h, Some(&self.final_norm), &self.logits, &self.dummy, d, self.range.rows, true)?;
                guesses.push(argmax(&self.logits()?));
            }
            self.decode_body(&sp)?;
            let full = argmax(&self.logits()?);
            for (h, g) in hits.iter_mut().zip(&guesses) {
                *h += usize::from(*g == full);
            }
            let mut b = [0u8; 4];
            self.gpu.read_bytes(&self.state, 4, &mut b)?;
            let tok = i32::from_le_bytes(b);
            if tok == 128258 || tok == 128262 {
                break;
            }
        }
        Ok(hits.iter().map(|&h| h as f64 / steps as f64).collect())
    }

    /// One plain step that also reports what the sampler saw: the chosen token and the `n` most likely
    /// candidates with their probabilities (softmax of the logits at `sp.temp`, no top-k cut, so they sum
    /// to the mass of the whole head), for measuring how predictable the tokens are.
    pub fn step_probe(&self, sp: &Sampling, n: usize) -> Result<(i32, f64, Vec<(i32, f32)>)> {
        let tok = self.step_plain(sp)?;
        let lg = self.logits()?;
        let t = if sp.temp > 0.0 { sp.temp as f64 } else { 1.0 };
        let mx = lg.iter().copied().fold(f32::MIN, f32::max) as f64;
        let z: f64 = lg.iter().map(|&x| ((x as f64 - mx) / t).exp()).sum();
        let mut ent = 0.0;
        for &x in &lg {
            let p = ((x as f64 - mx) / t).exp() / z;
            if p > 0.0 {
                ent -= p * p.ln();
            }
        }
        let mut idx: Vec<usize> = (0..lg.len()).collect();
        idx.select_nth_unstable_by(n.min(lg.len() - 1), |&a, &b| lg[b].total_cmp(&lg[a]));
        idx.truncate(n);
        idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]));
        let top = idx.iter().map(|&i| ((self.range.lo + i) as i32, (((lg[i] as f64 - mx) / t).exp() / z) as f32)).collect();
        Ok((tok, ent, top))
    }

    /// The chance that a token drawn from the first `exits[i]` layers' own distribution (final norm and
    /// head, the same temperature and top-k cut) is accepted by the speculative-sampling rule against the
    /// whole model: the mean over `steps` sampled steps from `ids` of the sum over tokens of min(p, q).
    pub fn exit_overlap(&mut self, ids: &[usize], steps: usize, exits: &[usize], sp: &Sampling) -> Result<Vec<f64>> {
        self.prefill(ids, sp)?;
        let d = self.cfg.hidden;
        let dist = |lg: &[f32]| -> Vec<(usize, f64)> {
            let mut idx: Vec<usize> = (0..lg.len()).collect();
            let k = if self.top_k == 0 { lg.len() } else { self.top_k.min(lg.len()) };
            idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]));
            idx.truncate(k);
            let t = if sp.temp > 0.0 { sp.temp as f64 } else { 1.0 };
            let mx = lg[idx[0]] as f64;
            let w: Vec<f64> = idx.iter().map(|&i| ((lg[i] as f64 - mx) / t).exp()).collect();
            let z: f64 = w.iter().sum();
            idx.iter().zip(&w).map(|(&i, &x)| (i, x / z)).collect()
        };
        let mut acc = vec![0.0f64; exits.len()];
        let mut n = 0usize;
        for _ in 0..steps {
            let mut qs = vec![];
            for &e in exits {
                self.launch("llm_embed", &[(&self.embed, 0), (&self.dummy, 0), (&self.state, 0), (&self.h, 0)], &[d as u32, 1, self.range.lo as u32], [blocks(d, 256), 1, 1], 256, 0)?;
                self.layers_pass_to(1, 1, e)?;
                if self.cfg.rumik.is_some() {
                    self.launch("llm_layernorm", &[(&self.h, 0), (&self.final_norm, 0), (&self.xn, 0)], &[d as u32, bits(self.cfg.eps)], [1, 1, 1], 256, 0)?;
                    self.gemv(1, "", &self.head, None, &self.xn, None, &self.logits, &self.dummy, d, self.range.rows, true)?;
                } else {
                    self.gemv(1, "", &self.head, None, &self.h, Some(&self.final_norm), &self.logits, &self.dummy, d, self.range.rows, true)?;
                }
                qs.push(dist(&self.logits()?));
            }
            self.decode_body(sp)?;
            let p = dist(&self.logits()?);
            for (a, q) in acc.iter_mut().zip(&qs) {
                let qm: std::collections::HashMap<usize, f64> = q.iter().copied().collect();
                *a += p.iter().map(|(i, pv)| pv.min(*qm.get(i).unwrap_or(&0.0))).sum::<f64>();
            }
            n += 1;
            let mut b = [0u8; 4];
            self.gpu.read_bytes(&self.state, 4, &mut b)?;
            let tok = i32::from_le_bytes(b);
            if tok == 128258 || tok == 128262 || self.cfg.rumik.as_ref().is_some_and(|r| tok as usize == r.audio_end) {
                break;
            }
        }
        Ok(acc.iter().map(|a| a / n.max(1) as f64).collect())
    }

    /// The same step without a graph (for timing the difference).
    pub fn step_plain(&self, sp: &Sampling) -> Result<i32> {
        self.decode_body(sp)?;
        let mut b = [0u8; 4];
        self.gpu.read_bytes(&self.state, 4, &mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    /// The logits of the last step, for the ids `range`.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; self.range.rows * 4];
        self.gpu.read_bytes(&self.logits, 0, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Run the whole prompt including the last token and return the logits of its position, with
    /// no choice made (for the accuracy tests): the state is left at the prompt's end.
    pub fn prompt_logits(&mut self, ids: &[usize], sp: &Sampling) -> Result<Vec<f32>> {
        self.prefill(ids, sp)?;
        self.decode_body(sp)?;
        self.logits()
    }
}

/// Round float32 values (little-endian bytes) to bfloat16, to nearest even.
fn f32_to_bf16(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() / 2);
    for c in b.chunks_exact(4) {
        let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let r = if bits & 0x7fff_ffff > 0x7f80_0000 { bits | 0x0040_0000 } else { bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) };
        out.extend_from_slice(&((r >> 16) as u16).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows made of exact four-bit values (power-of-two scales, a code of 7 in every group, so the clipping search keeps the
    /// full scale) come out of `bf16_rows_to_q4` as the file layout `codes_to_q4` makes from the codes and scales themselves.
    #[test]
    fn calibrated_codes_pack_like_rounded_weights() {
        let (rows, k) = (3usize, 2048usize);
        let mut codes = vec![0u8; rows * k];
        let mut scales = vec![0u8; rows * (k / 64) * 2];
        let mut raw = vec![0u8; rows * k * 2];
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for r in 0..rows {
            for g in 0..k / 64 {
                let scale = 2f32.powi(-(4 + (next() % 4) as i32));
                scales[(r * (k / 64) + g) * 2..][..2].copy_from_slice(&((scale.to_bits() >> 16) as u16).to_le_bytes());
                for j in 0..64 {
                    let c: i8 = if j == 0 { 7 } else { (next() % 15) as i8 - 7 };
                    codes[r * k + g * 64 + j] = c as u8;
                    let v = scale * f32::from(c);
                    raw[(r * k + g * 64 + j) * 2..][..2].copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
        }
        let (q, s) = codes_to_q4(&codes, &scales, rows, k);
        let (q2, s2) = bf16_rows_to_q4(&raw, rows, k);
        assert_eq!(q, q2);
        assert_eq!(s, s2);
    }
}
