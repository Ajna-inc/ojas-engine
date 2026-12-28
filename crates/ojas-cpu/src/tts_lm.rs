//! Audio-token language models (the Indic text-to-speech models) on the host: a Llama- or Qwen3-style decoder
//! that writes speech as codec tokens, with 4-bit or 8-bit weights read by the integer products of [`crate::igemm`],
//! a key and value cache in half precision, and the token choice (repetition penalty, temperature, top-k,
//! nucleus) made the way the card does it, so a run with the same seed and the same logits picks the same token.
//!
//! [`LlmConfig`], [`Quant`], [`Sampling`] and [`AudioLm`] are shared with the card's runner, which implements the
//! same trait; a caller that streams speech holds a `dyn AudioLm` and does not care where the matrices are.

use crate::fastops::{attend_causal_f16, for_each, push_f16, rmsnorm_row, silu_mul};
use crate::igemm::{gemm, Backing, Bytes, Epilogue, QAct, QMat};
use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_formats::flat::{Dtype, Flat, FlatWriter};
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;
use std::sync::Arc;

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


/// What the token choice does: `temp <= 0` takes the best token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temp: f32,
    pub top_p: f32,
    pub rep: f32,
    pub seed: u32,
}


/// A language model that generates audio tokens one at a time.
pub trait AudioLm {
    fn cfg(&self) -> &LlmConfig;
    /// The longest sequence (prompt and speech) the model was made for.
    fn maxlen(&self) -> usize;
    /// Run the prompt `ids` through the layers except its last token (the first `step` takes that one).
    fn prefill(&mut self, ids: &[usize], sampling: &Sampling) -> Result<()>;
    /// One generated token (after `prefill`, or the previous call).
    fn step(&mut self, sp: &Sampling) -> Result<i32>;
    /// Ids `from..=to` can never be chosen.
    fn set_mask(&mut self, from: usize, to: usize);
    /// Keep only the `k` best candidates when sampling (0: all).
    fn set_top_k(&mut self, k: usize);
    /// Choose over every id of the head instead of a per-slice shortlist, where a runner has one (the host's choice is always exact).
    fn set_exact_pick(&mut self, _on: bool) {}
    /// The stop predictor's output of the last step, for the models that have one.
    fn stop_logit(&self) -> Result<Option<f32>> {
        Ok(None)
    }
    /// One plain step that also reports the choice's entropy and its `n` best candidates, for measuring how predictable the
    /// tokens are. Not every runner has it.
    fn step_probe(&mut self, _sp: &Sampling, _n: usize) -> Result<(i32, f64, Vec<(i32, f32)>)> {
        bail!("this runner has no probe step")
    }
    /// How often a draft made from the first `exits[i]` layers agrees with the whole model over `steps` greedy steps from the
    /// prompt `ids` (a measurement for the card's speculative decoding; not every runner has it).
    fn exit_overlap(&mut self, _ids: &[usize], _steps: usize, _exits: &[usize], _sp: &Sampling) -> Result<Vec<f64>> {
        bail!("this runner has no early-exit measurement")
    }
}

/// A byte range of a mapped file.
struct MapBacking(memmap2::Mmap);

impl Backing for MapBacking {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// One tensor of a flat pack, kept alive as long as a matrix refers to it.
struct FlatTensor {
    flat: Arc<Flat>,
    name: String,
}

impl Backing for FlatTensor {
    fn bytes(&self) -> &[u8] {
        self.flat.bytes(&self.name).expect("a tensor of the pack")
    }
}

/// The token table: rows of `d` values, bfloat16 or float32, read from the mapped checkpoint or pack.
struct Embed {
    bytes: Bytes,
    f32_rows: bool,
    d: usize,
}

impl Embed {
    fn row(&self, id: usize, out: &mut [f32]) {
        let d = self.d;
        let b = self.bytes.as_slice();
        if self.f32_rows {
            for (o, c) in out.iter_mut().zip(b[id * d * 4..(id + 1) * d * 4].chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        } else {
            for (o, c) in out.iter_mut().zip(b[id * d * 2..(id + 1) * d * 2].chunks_exact(2)) {
                *o = f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
            }
        }
    }
}

struct Layer {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    qkv: QMat,
    o: QMat,
    /// the gate and up matrices as one: rows `0..inter` gate, `inter..2 * inter` up
    gate_up: QMat,
    down: QMat,
    /// the query and key head norms of the Qwen3-style blocks
    qk_norm: Option<(Vec<f32>, Vec<f32>)>,
}

const FORMAT: &str = "panel16";

/// The pack's name for a quantisation; none for the one that needs no pack.
fn quant_tag(q: Quant) -> Option<&'static str> {
    match q {
        Quant::Bf16 => None,
        Quant::Int8 => Some("int8"),
        Quant::Int4 => Some("int4"),
        Quant::Int4Edges => Some("int4e"),
    }
}

fn bf16_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect()
}

/// A checkpoint tensor as float values, whatever float type it holds.
fn tensor_f32(index: &SafeIndex, name: &str) -> Result<Vec<f32>> {
    match index.dtype(name)? {
        "BF16" => Ok(bf16_f32(&index.read_raw(name)?)),
        _ => index.read_f32(name),
    }
}

/// How a layer matrix is held: four bits (a scale per 64 inputs) or eight (a scale per 128).
fn layer_bits(quant: Quant, layer: usize, layers: usize) -> bool {
    match quant {
        Quant::Int4 => true,
        Quant::Int4Edges => !(layer < 2 || layer + 2 >= layers),
        _ => false,
    }
}

fn make_mat(w: &[f32], n: usize, k: usize, four: bool) -> QMat {
    if four {
        QMat::q4_from_f32(w, n, k)
    } else {
        QMat::q8_from_f32(w, n, k, 128)
    }
}

/// Writes the host pack of the checkpoint in `dir` for `quant` and the head rows `lo .. lo + rows` to `out`: every
/// matrix as the products read it (panels), the norms, and the whole token table, so that opening it quantises and
/// repacks nothing and the weights stay in the mapped file.
pub fn pack_checkpoint(dir: &Path, quant: Quant, lo: usize, rows: usize, out: &Path) -> Result<()> {
    let tag = quant_tag(quant).context("a bfloat16 model needs no pack: the checkpoint is what the host reads")?;
    let cfg = LlmConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
    ensure!(cfg.rumik.is_none(), "the host runner does not take this model's blocks");
    ensure!(lo + rows <= cfg.vocab, "head range outside the vocabulary");
    let index = SafeIndex::open(dir)?;
    let mut w = FlatWriter::create(out)?;
    for (k, v) in [("kind", "tts_lm_host".to_string()), ("quant", tag.to_string()), ("lo", lo.to_string()), ("rows", rows.to_string()), ("hidden", cfg.hidden.to_string()),
        ("layers", cfg.layers.to_string()), ("vocab", cfg.vocab.to_string()), ("format", FORMAT.to_string())] {
        w.meta(k, &v);
    }
    let put = |w: &mut FlatWriter, name: &str, m: &QMat| -> Result<()> {
        w.tensor(&format!("{name}.w"), Dtype::U8, &[m.data().len()], m.data())?;
        w.tensor(&format!("{name}.s"), Dtype::U8, &[m.scale_bytes().len()], m.scale_bytes())
    };
    for l in 0..cfg.layers {
        let (mats, norms) = load_layer_f32(&index, &cfg, l)?;
        w.f32(&format!("l{l}.in_norm"), &[cfg.hidden], &norms.0)?;
        w.f32(&format!("l{l}.post_norm"), &[cfg.hidden], &norms.1)?;
        if let Some((q, k)) = &norms.2 {
            w.f32(&format!("l{l}.q_norm"), &[q.len()], q)?;
            w.f32(&format!("l{l}.k_norm"), &[k.len()], k)?;
        }
        let four = layer_bits(quant, l, cfg.layers);
        for (name, (data, n, k)) in ["qkv", "o", "gate_up", "down"].iter().zip(mats) {
            put(&mut w, &format!("l{l}.{name}"), &make_mat(&data, n, k, four))?;
        }
    }
    w.f32("final_norm", &[cfg.hidden], &index.read_f32("model.norm.weight")?)?;
    let (embed_name, embed_raw) = embed_source(&index, &cfg)?;
    let head_name = if index.contains("lm_head.weight") { "lm_head.weight" } else { embed_name };
    let head = rows_f32(&index, head_name, lo, rows, cfg.hidden)?;
    put(&mut w, "head", &QMat::q8_from_f32(&head, rows, cfg.hidden, 128))?;
    let table = if embed_raw.0 { index.read_raw(embed_name)? } else { f32_to_bf16(&index.read_raw(embed_name)?) };
    w.tensor("embed", Dtype::Bf16, &[cfg.vocab, cfg.hidden], &table)?;
    w.finish()
}

fn f32_to_bf16(raw: &[u8]) -> Vec<u8> {
    raw.chunks_exact(4)
        .flat_map(|c| {
            let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            // round to nearest even
            let r = v.wrapping_add(0x7fff + ((v >> 16) & 1));
            ((r >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// The token table's tensor name and whether it holds bfloat16 (else float32).
fn embed_source<'a>(index: &SafeIndex, _cfg: &LlmConfig) -> Result<(&'a str, (bool, ()))> {
    let name = "model.embed_tokens.weight";
    match index.dtype(name)? {
        "BF16" => Ok((name, (true, ()))),
        "F32" => Ok((name, (false, ()))),
        other => bail!("{name}: {other} weights are not supported"),
    }
}

fn rows_f32(index: &SafeIndex, name: &str, lo: usize, rows: usize, d: usize) -> Result<Vec<f32>> {
    match index.dtype(name)? {
        "BF16" => Ok(bf16_f32(&index.read_slice(name, lo * d * 2, rows * d * 2)?)),
        "F32" => Ok(index.read_slice(name, lo * d * 4, rows * d * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        other => bail!("{name}: {other} weights are not supported"),
    }
}

type LayerMats = (Vec<(Vec<f32>, usize, usize)>, (Vec<f32>, Vec<f32>, Option<(Vec<f32>, Vec<f32>)>));

/// The four matrices of layer `l` as float rows (qkv, o, gate and up stacked, down) with their norms.
fn load_layer_f32(index: &SafeIndex, cfg: &LlmConfig, l: usize) -> Result<LayerMats> {
    let p = format!("model.layers.{l}");
    let (d, inter) = (cfg.hidden, cfg.inter);
    let (qd, kd) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
    let t = |n: &str| tensor_f32(index, &format!("{p}.{n}.weight"));
    let mut qkv = t("self_attn.q_proj")?;
    qkv.extend(t("self_attn.k_proj")?);
    qkv.extend(t("self_attn.v_proj")?);
    let mut gu = t("mlp.gate_proj")?;
    gu.extend(t("mlp.up_proj")?);
    let mats = vec![(qkv, qd + 2 * kd, d), (t("self_attn.o_proj")?, d, qd), (gu, 2 * inter, d), (t("mlp.down_proj")?, d, inter)];
    let qk = if cfg.qk_norm { Some((index.read_f32(&format!("{p}.self_attn.q_norm.weight"))?, index.read_f32(&format!("{p}.self_attn.k_norm.weight"))?)) } else { None };
    Ok((mats, (index.read_f32(&format!("{p}.input_layernorm.weight"))?, index.read_f32(&format!("{p}.post_attention_layernorm.weight"))?, qk)))
}

/// A mapped region of a file as a byte range.
fn map_span(path: &Path, range: std::ops::Range<usize>) -> Result<Bytes> {
    let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    // SAFETY: a read-only map of a model file; nothing is written to it while it is held.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    ensure!(range.end <= map.len(), "{}: tensor outside the file", path.display());
    Ok(Bytes::shared(Arc::new(MapBacking(map)), range.start, range.end - range.start))
}

/// The host runner.
pub struct CpuTtsLm {
    cfg: LlmConfig,
    quant: Quant,
    lo: usize,
    rows: usize,
    maxlen: usize,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    head: QMat,
    embed: Embed,
    inv_freq: Vec<f32>,
    /// per layer: keys and values, `[position][kv_heads * head_dim]` in half precision
    cache: Vec<(Vec<u16>, Vec<u16>)>,
    /// the position and id of the token the next step reads
    pos: usize,
    cur: usize,
    step_no: u32,
    seen: Vec<u8>,
    mask: Option<(usize, usize)>,
    top_k: usize,
    act: QAct,
    /// the weights' bytes (what a step streams)
    pub weight_bytes: usize,
}

impl CpuTtsLm {
    /// Load `dir` (config.json and safetensors, or a host pack beside it) with the head restricted to ids
    /// `lo .. lo + rows`. `maxlen` is the longest sequence.
    pub fn new(dir: &Path, quant: Quant, lo: usize, rows: usize, maxlen: usize) -> Result<CpuTtsLm> {
        let cfg = LlmConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        ensure!(cfg.rumik.is_none(), "the host runner does not take this model's blocks");
        ensure!(lo + rows <= cfg.vocab, "head range outside the vocabulary");
        ensure!(quant != Quant::Bf16, "the host holds 4-bit or 8-bit weights: use int4, int4e or int8");
        let d = cfg.hidden;
        let mut weight_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.layers);
        let pack = Self::find_pack(dir, quant, lo, rows, &cfg);
        let (final_norm, head, embed);
        if let Some(flat) = pack {
            let flat = Arc::new(flat);
            flat.read_ahead();
            let mat = |name: &str, n: usize, k: usize, four: bool| -> Result<QMat> {
                let (w, s) = (format!("{name}.w"), format!("{name}.s"));
                let (wb, sb) = (flat.bytes(&w)?.len(), flat.bytes(&s)?.len());
                let data = Bytes::shared(Arc::new(FlatTensor { flat: flat.clone(), name: w }), 0, wb);
                let scales = Bytes::shared(Arc::new(FlatTensor { flat: flat.clone(), name: s }), 0, sb);
                Ok(QMat::from_parts(n, k, if four { crate::igemm::Bits::B4 } else { crate::igemm::Bits::B8 }, if four { 64 } else { 128 }, data, scales))
            };
            let (qd, kd, inter) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.inter);
            for l in 0..cfg.layers {
                let four = layer_bits(quant, l, cfg.layers);
                let layer = Layer {
                    in_norm: flat.f32(&format!("l{l}.in_norm"))?,
                    post_norm: flat.f32(&format!("l{l}.post_norm"))?,
                    qkv: mat(&format!("l{l}.qkv"), qd + 2 * kd, d, four)?,
                    o: mat(&format!("l{l}.o"), d, qd, four)?,
                    gate_up: mat(&format!("l{l}.gate_up"), 2 * inter, d, four)?,
                    down: mat(&format!("l{l}.down"), d, inter, four)?,
                    qk_norm: if cfg.qk_norm { Some((flat.f32(&format!("l{l}.q_norm"))?, flat.f32(&format!("l{l}.k_norm"))?)) } else { None },
                };
                weight_bytes += layer.qkv.bytes() + layer.o.bytes() + layer.gate_up.bytes() + layer.down.bytes();
                layers.push(layer);
            }
            final_norm = flat.f32("final_norm")?;
            head = mat("head", rows, d, false)?;
            embed = Embed { bytes: Bytes::shared(Arc::new(FlatTensor { flat: flat.clone(), name: "embed".into() }), 0, flat.bytes("embed")?.len()), f32_rows: false, d };
        } else {
            let index = SafeIndex::open(dir)?;
            for l in 0..cfg.layers {
                let (mats, norms) = load_layer_f32(&index, &cfg, l)?;
                let four = layer_bits(quant, l, cfg.layers);
                let mut it = mats.into_iter().map(|(data, n, k)| make_mat(&data, n, k, four));
                let layer = Layer {
                    in_norm: norms.0,
                    post_norm: norms.1,
                    qkv: it.next().expect("qkv"),
                    o: it.next().expect("o"),
                    gate_up: it.next().expect("gate_up"),
                    down: it.next().expect("down"),
                    qk_norm: norms.2,
                };
                weight_bytes += layer.qkv.bytes() + layer.o.bytes() + layer.gate_up.bytes() + layer.down.bytes();
                layers.push(layer);
            }
            final_norm = index.read_f32("model.norm.weight")?;
            let (embed_name, (bf16, ())) = embed_source(&index, &cfg)?;
            let head_name = if index.contains("lm_head.weight") { "lm_head.weight" } else { embed_name };
            head = QMat::q8_from_f32(&rows_f32(&index, head_name, lo, rows, d)?, rows, d, 128);
            let (path, range) = index.span(embed_name)?;
            embed = Embed { bytes: map_span(&path, range)?, f32_rows: !bf16, d };
        }
        weight_bytes += head.bytes();
        Ok(CpuTtsLm {
            inv_freq: cfg.inv_freq(),
            cache: vec![(Vec::new(), Vec::new()); cfg.layers],
            seen: vec![0u8; cfg.vocab],
            cfg,
            quant,
            lo,
            rows,
            maxlen,
            layers,
            final_norm,
            head,
            embed,
            pos: 0,
            cur: 0,
            step_no: 0,
            mask: None,
            top_k: 0,
            act: QAct::new(),
            weight_bytes,
        })
    }

    fn find_pack(dir: &Path, quant: Quant, lo: usize, rows: usize, cfg: &LlmConfig) -> Option<Flat> {
        let tag = quant_tag(quant)?;
        let stem = format!("{}.{tag}.host", dir.file_name()?.to_string_lossy());
        let path = ojas_formats::flat::locate(dir, &stem)?;
        let flat = Flat::open(&path).map_err(|e| tracing::warn!("{}: {e:#}", path.display())).ok()?;
        let want = [("kind", "tts_lm_host".to_string()), ("quant", tag.to_string()), ("lo", lo.to_string()), ("rows", rows.to_string()), ("hidden", cfg.hidden.to_string()),
            ("layers", cfg.layers.to_string()), ("vocab", cfg.vocab.to_string()), ("format", FORMAT.to_string())];
        if let Some((k, v)) = want.iter().find(|(k, v)| flat.meta(k) != Some(v.as_str())) {
            tracing::warn!("{} was made for another model or quantisation ({k} is not {v}): reading the checkpoint", path.display());
            return None;
        }
        Some(flat)
    }

    pub fn quant(&self) -> Quant {
        self.quant
    }

    /// `m` rows of hidden states through every layer, the first at position `pos0`; the keys and values go to the cache.
    fn forward(&mut self, h: &mut [f32], m: usize, pos0: usize) {
        let (d, inter) = (self.cfg.hidden, self.cfg.inter);
        let (nh, kv, hd) = (self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim);
        let (qd, kd) = (nh * hd, kv * hd);
        let eps = self.cfg.eps;
        let mut xn = vec![0f32; m * d];
        let mut qkv = vec![0f32; m * (qd + 2 * kd)];
        let mut att = vec![0f32; m * qd];
        let mut gu = vec![0f32; m * 2 * inter];
        let mut act = vec![0f32; m * inter];
        let half = hd / 2;
        // rotation angles of every row
        let mut cs = vec![0f32; m * hd];
        for i in 0..m {
            for j in 0..half {
                let a = (pos0 + i) as f32 * self.inv_freq[j];
                let (s, c) = a.sin_cos();
                cs[i * hd + j] = c;
                cs[i * hd + half + j] = s;
            }
        }
        for (l, ly) in self.layers.iter().enumerate() {
            norm_rows(h, m, d, &ly.in_norm, eps, &mut xn);
            self.act.quantise(&xn, m, d, d);
            gemm(&ly.qkv, &self.act, &mut qkv, qd + 2 * kd, Epilogue::default());
            let ld = qd + 2 * kd;
            if let Some((qn, kn)) = &ly.qk_norm {
                for i in 0..m {
                    let row = &mut qkv[i * ld..(i + 1) * ld];
                    for hh in 0..nh {
                        head_norm(&mut row[hh * hd..(hh + 1) * hd], qn, eps);
                    }
                    for hh in 0..kv {
                        head_norm(&mut row[qd + hh * hd..qd + (hh + 1) * hd], kn, eps);
                    }
                }
            }
            for i in 0..m {
                let (c, s) = (&cs[i * hd..i * hd + half], &cs[i * hd + half..(i + 1) * hd]);
                let row = &mut qkv[i * ld..(i + 1) * ld];
                for hh in 0..nh + kv {
                    rotate(&mut row[hh * hd..(hh + 1) * hd], c, s);
                }
            }
            let (kc, vc) = &mut self.cache[l];
            for i in 0..m {
                push_f16(kc, &qkv[i * ld + qd..i * ld + qd + kd]);
                push_f16(vc, &qkv[i * ld + qd + kd..(i + 1) * ld]);
            }
            let mut q = vec![0f32; m * qd];
            for i in 0..m {
                q[i * qd..(i + 1) * qd].copy_from_slice(&qkv[i * ld..i * ld + qd]);
            }
            attend_causal_f16(&q, kc, vc, pos0, m, nh, kv, hd, &mut att);
            self.act.quantise(&att, m, qd, qd);
            gemm(&ly.o, &self.act, h, d, Epilogue { bias: None, accumulate: true });
            norm_rows(h, m, d, &ly.post_norm, eps, &mut xn);
            self.act.quantise(&xn, m, d, d);
            gemm(&ly.gate_up, &self.act, &mut gu, 2 * inter, Epilogue::default());
            for i in 0..m {
                act[i * inter..(i + 1) * inter].copy_from_slice(&gu[i * 2 * inter..i * 2 * inter + inter]);
                silu_mul(&mut act[i * inter..(i + 1) * inter], &gu[i * 2 * inter + inter..(i + 1) * 2 * inter]);
            }
            self.act.quantise(&act, m, inter, inter);
            gemm(&ly.down, &self.act, h, d, Epilogue { bias: None, accumulate: true });
        }
    }

    fn embed_row(&self, id: usize, out: &mut [f32]) {
        self.embed.row(id, out);
    }

    /// Logits of the head's rows for one hidden state.
    fn logits(&mut self, h: &[f32]) -> Vec<f32> {
        let d = self.cfg.hidden;
        let mut xn = vec![0f32; d];
        rmsnorm_row(h, &self.final_norm, self.cfg.eps, &mut xn);
        self.act.quantise(&xn, 1, d, d);
        let mut out = vec![0f32; self.rows];
        gemm(&self.head, &self.act, &mut out, self.rows, Epilogue::default());
        out
    }

    /// The state the next step starts from, and the logits of the token at `pos` for the model's state so far.
    fn step_logits(&mut self) -> Vec<f32> {
        let d = self.cfg.hidden;
        let mut h = vec![0f32; d];
        self.embed_row(self.cur, &mut h);
        let pos = self.pos;
        self.forward(&mut h, 1, pos);
        self.logits(&h)
    }

    /// The token chosen from `logits` (the head's rows): the penalty on tokens already seen, the best candidates, then
    /// the greedy choice or a draw from the nucleus of the temperature-scaled candidates.
    fn pick(&mut self, mut logits: Vec<f32>, sp: &Sampling) -> i32 {
        if let Some((from, to)) = self.mask {
            for id in from.max(self.lo)..=to.min(self.lo + self.rows - 1) {
                logits[id - self.lo] = -3.4e38;
            }
        }
        for (r, v) in logits.iter_mut().enumerate() {
            if self.seen[self.lo + r] != 0 {
                *v = if *v > 0.0 { *v / sp.rep } else { *v * sp.rep };
            }
        }
        let better = |a: &(f32, i32), b: &(f32, i32)| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1);
        let mut cand: Vec<(f32, i32)> = logits.iter().enumerate().map(|(r, &v)| (v, (self.lo + r) as i32)).collect();
        let keep = 1024.min(cand.len());
        if keep < cand.len() {
            cand.select_nth_unstable_by(keep - 1, |a, b| if better(a, b) { std::cmp::Ordering::Less } else if better(b, a) { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal });
            cand.truncate(keep);
        }
        cand.sort_by(|a, b| if better(a, b) { std::cmp::Ordering::Less } else if better(b, a) { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal });
        let chosen = if sp.temp > 0.0 {
            let m = cand[0].0;
            let e: Vec<f32> = cand.iter().enumerate().map(|(t, c)| if c.0 > -1e38 && (self.top_k == 0 || t < self.top_k) { ((c.0 - m) / sp.temp).exp() } else { 0.0 }).collect();
            let mut run = Vec::with_capacity(e.len());
            let mut acc = 0f32;
            for v in &e {
                acc += v;
                run.push(acc);
            }
            let tot = acc;
            // the nucleus ends before the first candidate whose preceding mass already reaches top_p
            let mut last = e.len() - 1;
            for t in 1..e.len() {
                if (run[t] - e[t]) / tot >= sp.top_p {
                    last = t - 1;
                    break;
                }
            }
            let mut z = (u64::from(sp.seed) << 32).wrapping_add(u64::from(self.step_no)).wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32 + 0.5) * (1.0 / 16_777_216.0);
            let r = u * run[last];
            (0..=last).find(|&t| run[t] >= r).map_or(cand[last].1, |t| cand[t].1)
        } else {
            cand[0].1
        };
        self.seen[chosen as usize] = 1;
        self.step_no += 1;
        self.cur = chosen as usize;
        self.pos += 1;
        chosen
    }
}

/// `y = x / rms(x) * w` for `m` rows.
fn norm_rows(x: &[f32], m: usize, d: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    let op = out.as_mut_ptr() as usize;
    for_each(m, d, &|i| {
        // SAFETY: rows are disjoint.
        let o = unsafe { std::slice::from_raw_parts_mut((op as *mut f32).add(i * d), d) };
        rmsnorm_row(&x[i * d..(i + 1) * d], w, eps, o);
    });
}

/// RMS norm of one attention head in place.
fn head_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w) {
        *v *= inv * g;
    }
}

/// Rotate a head's two halves by the angles whose cosines and sines are `c` and `s`.
fn rotate(x: &mut [f32], c: &[f32], s: &[f32]) {
    let half = x.len() / 2;
    for j in 0..half {
        let (a, b) = (x[j], x[half + j]);
        x[j] = a * c[j] - b * s[j];
        x[half + j] = b * c[j] + a * s[j];
    }
}

impl AudioLm for CpuTtsLm {
    fn cfg(&self) -> &LlmConfig {
        &self.cfg
    }

    fn maxlen(&self) -> usize {
        self.maxlen
    }

    fn prefill(&mut self, ids: &[usize], _sampling: &Sampling) -> Result<()> {
        ensure!(!ids.is_empty() && ids.len() <= self.maxlen + 64, "prompt of {} tokens", ids.len());
        for (k, v) in self.cache.iter_mut() {
            k.clear();
            v.clear();
        }
        self.seen.iter_mut().for_each(|s| *s = 0);
        let d = self.cfg.hidden;
        let n = ids.len() - 1;
        let mut pos = 0;
        while pos < n {
            let c = (n - pos).min(64);
            let mut h = vec![0f32; c * d];
            for (i, &id) in ids[pos..pos + c].iter().enumerate() {
                ensure!(id < self.cfg.vocab, "token {id} outside the vocabulary");
                self.embed_row(id, &mut h[i * d..(i + 1) * d]);
            }
            self.forward(&mut h, c, pos);
            pos += c;
        }
        for &i in ids {
            self.seen[i] = 1;
        }
        self.cur = ids[n];
        self.pos = n;
        self.step_no = 0;
        Ok(())
    }

    fn step(&mut self, sp: &Sampling) -> Result<i32> {
        let logits = self.step_logits();
        Ok(self.pick(logits, sp))
    }

    fn set_mask(&mut self, from: usize, to: usize) {
        self.mask = Some((from, to));
    }

    fn set_top_k(&mut self, k: usize) {
        self.top_k = k;
    }
}

#[allow(dead_code)]
fn unsupported(what: &str) -> anyhow::Error {
    anyhow!("{what} is not supported on the host")
}
