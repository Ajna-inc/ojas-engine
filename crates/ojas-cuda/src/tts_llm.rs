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

pub use ojas_cpu::tts_lm::{AudioLm, LlmConfig, Quant, RumikSpec, Sampling};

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

const ENTRIES: [&str; 31] = [
    "llm_gemv_bf_8", "llm_gemv_bf_8r", "llm_gemv_bf_8g", "llm_gemv_i8_8", "llm_gemv_i8_8r", "llm_gemv_i8_8g", "llm_gemv_q4_8", "llm_gemv_q4_8r", "llm_gemv_q4_8g",
    "llm_gemv1_q4_0", "llm_gemv1_q4_1", "llm_gemv1_q4_2",
    "llm_gemv1_bf_0", "llm_gemv1_bf_1", "llm_gemv1_bf_2", "llm_gemv1_i8_0", "llm_gemv1_i8_1", "llm_gemv1_i8_2",
    "llm_embed", "llm_rope_kv", "llm_attn", "llm_pick1", "llm_pick2", "llm_pick_exact", "llm_rmsnorm", "llm_attn1",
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
    exact_pick: bool,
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
    /// Four-bit codes and scales chosen offline (`<matrix>.q` signed bytes, `<matrix>.s` bfloat16 scales per 64 inputs);
    /// a matrix without them is read as int8.
    calibrated: Option<SafeIndex>,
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

/// Four-bit rows from codes already chosen offline: `codes` is `rows x k` signed values in -8..=7 (one
/// byte each), `scales` the bfloat16 scale of every 64 inputs, `rows x k / 64`; the layout is the one
/// `bf16_rows_to_q4` makes.
fn codes_to_q4(codes: &[u8], scales: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nit = k / 64;
    let (tile_q, tile_s) = (nit * 512, nit * 32);
    let mut q = vec![0u8; rows / 16 * tile_q];
    let mut sc = vec![0u8; rows / 16 * tile_s];
    let mut nib = vec![0u8; 16 * k];
    let mut sc16 = vec![0u16; 16 * nit];
    for tl in 0..rows / 16 {
        for r in 0..16 {
            let row = tl * 16 + r;
            for (n, c) in nib[r * k..(r + 1) * k].iter_mut().zip(&codes[row * k..(row + 1) * k]) {
                *n = ((*c as i8 + 8) as u8) & 15;
            }
            for g in 0..nit {
                let at = (row * nit + g) * 2;
                sc16[r * nit + g] = u16::from_le_bytes([scales[at], scales[at + 1]]);
            }
        }
        pack_tile(&nib, &sc16, k, &mut q[tl * tile_q..(tl + 1) * tile_q], &mut sc[tl * tile_s..(tl + 1) * tile_s]);
    }
    (q, sc)
}

/// One 16-row tile: `nib` holds the 16 rows' offset-binary nibbles (row-major, `k` per row) and `scales` their
/// bfloat16 scales (`k / 64` per row); `qc` and `sc_c` get the tile's weight and scale bytes.
fn pack_tile(nib: &[u8], scales: &[u16], k: usize, qc: &mut [u8], sc_c: &mut [u8]) {
    let nit = k / 64;
    for it in 0..nit {
        // scales: [group][row % 8] words, row g low half, row g + 8 high half
        for g in 0..8 {
            let word = u32::from(scales[g * nit + it]) | (u32::from(scales[(g + 8) * nit + it]) << 16);
            let at = (it * 8 + g) * 4;
            sc_c[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        // weights: [group][lane] 16 bytes, four k-steps of one word each
        for lane in 0..32 {
            let (g, tq) = (lane / 4, lane % 4);
            for st in 0..4 {
                let kk = it * 64 + st * 16;
                // register i: (row, k) of its low and high value
                let pairs = [(g, 2 * tq), (g + 8, 2 * tq), (g, 2 * tq + 8), (g + 8, 2 * tq + 8)];
                let mut word = 0u32;
                for (i, (rw, kc)) in pairs.iter().enumerate() {
                    word |= u32::from(nib[rw * k + kk + kc]) << (4 * i);
                    word |= u32::from(nib[rw * k + kk + kc + 1]) << (16 + 4 * i);
                }
                let at = (it * 32 + lane) * 16 + st * 4;
                qc[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
}

/// Four-bit rows in the order the tensor-core kernel reads them (see `gemvm_t` in the kernels): a
/// bfloat16 scale per 64 inputs, chosen from a few clipping levels for the least squared error, and
/// offset-binary nibbles (the value plus 8) packed per 16-row tile, 64-input group and lane.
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
                    }
                    pack_tile(&nib, &scales, k, &mut qc[tl * tile_q..(tl + 1) * tile_q], &mut sc_c[tl * tile_s..(tl + 1) * tile_s]);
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
            ensure!(k % 64 == 0 && rows % 16 == 0, "4-bit weights need inputs in multiples of 64 and rows in multiples of 16");
            bf16_rows_to_q4(raw, rows, k)
        }
    })
}

/// How a pack lays out 4-bit weights: nibbles offset-binary, packed per 16-row tile in the order of the
/// tensor-core fragments. A pack made in any other layout is not used.
const Q4_LAYOUT: &str = "tile16";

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
    pack_checkpoint_with(dir, quant, lo, rows, out, None)
}

/// As [`pack_checkpoint`], with the layer matrices taken from a calibrated four-bit file (see [`TtsLlm::new_with`]): the
/// matrices it holds are packed with its codes, the others as int8 (recorded per matrix as `kind:<name>`), and the pack
/// carries what the file says about how it was made (`calibration`, `method`, `group`), so a run can tell.
pub fn pack_checkpoint_with(dir: &Path, quant: Quant, lo: usize, rows: usize, out: &Path, calibrated: Option<&Path>) -> Result<()> {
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
    if tag.starts_with("int4") {
        w.meta("q4layout", Q4_LAYOUT);
    }
    let cal = match calibrated {
        Some(path) => {
            ensure!(quant == Quant::Int4, "calibrated weights are four-bit: pack them with the int4 format");
            let c = SafeIndex::open_file(path).context("calibrated weights")?;
            for k in ["calibration", "method", "group"] {
                w.meta(&format!("cal_{k}"), c.metadata().get(k).map_or("unknown", String::as_str));
            }
            w.meta("calibrated", "1");
            Some(c)
        }
        None => None,
    };
    let norm = |w: &mut FlatWriter, name: &str, to: &str| -> Result<()> {
        let v = index.read_f32(name)?;
        w.f32(to, &[v.len()], &v)
    };
    let put = |w: &mut FlatWriter, name: &str, kind: Kind, raw: &[u8], rows: usize, k: usize| -> Result<()> {
        let (q, s) = quantise(kind, raw, rows, k)?;
        w.tensor(&format!("{name}.w"), Dtype::U8, &[q.len()], &q)?;
        w.tensor(&format!("{name}.s"), Dtype::U8, &[s.len()], &s)
    };
    // a layer matrix made of the checkpoint tensors `names`: four-bit with the calibrated codes when the file holds them all
    let put_layer = |w: &mut FlatWriter, name: &str, names: &[String], kind: Kind, raw: &[u8], rows: usize, k: usize| -> Result<()> {
        let Some(c) = cal.as_ref() else { return put(w, name, kind, raw, rows, k) };
        if !names.iter().all(|n| c.contains(&format!("{n}.q"))) {
            w.meta(&format!("kind:{name}"), "i8");
            return put(w, name, Kind::I8, raw, rows, k);
        }
        let (mut codes, mut scales) = (vec![], vec![]);
        for n in names {
            codes.extend(c.read_raw(&format!("{n}.q"))?);
            scales.extend(c.read_raw(&format!("{n}.s"))?);
        }
        ensure!(codes.len() == rows * k && scales.len() == rows * (k / 64) * 2, "calibrated {names:?}: wrong size");
        let (q, s) = codes_to_q4(&codes, &scales, rows, k);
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
        let names = |parts: &[&str]| -> Vec<String> { parts.iter().map(|n| format!("{p}.{n}")).collect() };
        put_layer(&mut w, &format!("l{l}.qkv"), &names(&["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]), kind, &qkv, d + 2 * kvd, d)?;
        for (to, from, n, k) in [("o", "self_attn.o_proj", d, d), ("gate", "mlp.gate_proj", inter, d), ("up", "mlp.up_proj", inter, d), ("down", "mlp.down_proj", d, inter)] {
            put_layer(&mut w, &format!("l{l}.{to}"), &names(&[from]), kind, &index_raw_bf16(&index, &format!("{p}.{from}.weight"))?, n, k)?;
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
        // a pack holds rounded weights: calibrated ones are read from their own file
        let cal_pack = calibrated.filter(|p| p.extension().is_some_and(|e| e == "ojpk"));
        let calibrated = calibrated.filter(|p| cal_pack != Some(*p));
        if cal_pack.is_some() {
            ensure!(quant == Quant::Int4, "a calibrated pack holds four-bit weights: use the int4 format");
            ensure!(cfg.rumik.is_none() && !cfg.qk_norm, "calibrated packs are made for the Llama-layout audio-token models");
        }
        let pack = match cal_pack {
            Some(p) => Some(Self::check_pack(p, "int4", lo, rows, &cfg, true).with_context(|| format!("{} is not a calibrated pack for this model", p.display()))?),
            None if calibrated.is_some() || cfg.rumik.is_some() || cfg.qk_norm => None,
            None => Self::find_pack(dir, quant, lo, rows, &cfg),
        };
        if let Some(rk) = &cfg.rumik {
            ensure!(maxlen <= rk.window, "a context of {maxlen} tokens is past the sliding window of {}: the cache is not trimmed", rk.window);
        }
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
            exact_pick: false,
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
            calibrated: calibrated.map(SafeIndex::open_file).transpose().context("calibrated weights")?,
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
        let kind = if p.meta(&format!("kind:{name}")) == Some("i8") { Kind::I8 } else { kind_of(self.quant, head) };
        let (w, s) = (p.bytes(&format!("{name}.w"))?, p.bytes(&format!("{name}.s"))?);
        self.weight_bytes += w.len() + s.len();
        Ok(Wt { w: self.gpu.upload_bytes(w)?, s: Some(self.gpu.upload_bytes(s)?), kind })
    }

    /// The pack for this model and quantisation, if there is one made for the same shapes.
    fn find_pack(dir: &Path, quant: Quant, lo: usize, rows: usize, cfg: &LlmConfig) -> Option<Flat> {
        let tag = quant_tag(quant)?;
        let stem = format!("{}.{tag}", dir.file_name()?.to_string_lossy());
        let path = ojas_formats::flat::locate(dir, &stem)?;
        Self::check_pack(&path, tag, lo, rows, cfg, false)
    }

    /// Opens `path` as a pack made for this model, quantisation and head range; none, with a warning, when it was not.
    /// `calibrated` says whether it must hold calibrated weights (a pack named by the user) or must not (one found by name).
    fn check_pack(path: &Path, tag: &str, lo: usize, rows: usize, cfg: &LlmConfig, calibrated: bool) -> Option<Flat> {
        let flat = Flat::open(path).map_err(|e| tracing::warn!("{}: {e:#}", path.display())).ok()?;
        let want = [("kind", "tts_llm".to_string()), ("quant", tag.to_string()), ("lo", lo.to_string()), ("rows", rows.to_string()),
            ("hidden", cfg.hidden.to_string()), ("layers", cfg.layers.to_string()), ("vocab", cfg.vocab.to_string())];
        if tag.starts_with("int4") && flat.meta("q4layout") != Some(Q4_LAYOUT) {
            tracing::warn!("{} holds 4-bit weights in another layout: reading the checkpoint", path.display());
            return None;
        }
        if let Some((k, v)) = want.iter().find(|(k, v)| flat.meta(k) != Some(v.as_str())) {
            tracing::warn!("{} was made for another model or quantisation ({k} is not {v}): reading the checkpoint", path.display());
            return None;
        }
        if (flat.meta("calibrated") == Some("1")) != calibrated {
            tracing::warn!("{} {} calibrated weights: reading the checkpoint", path.display(), if calibrated { "holds no" } else { "holds" });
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
        if self.exact_pick && sp.temp > 0.0 && self.range.rows <= 16 * 1024 {
            self.launch(
                "llm_pick_exact",
                &[(&self.logits, 0), (&self.seen, 0), (&self.state, 0), (&self.out_tokens, 0)],
                &[self.range.rows as u32, self.range.lo as u32, bits(sp.rep), bits(sp.temp), bits(sp.top_p), 1, self.top_k as u32],
                [1, 1, 1],
                1024,
                0,
            )?;
        } else {
        self.launch("llm_pick1", &[(&self.logits, 0), (&self.seen, 0), (&self.cv, 0), (&self.ci, 0)], &[self.range.rows as u32, self.range.lo as u32, bits(sp.rep)], [128, 1, 1], 256, 0)?;
        self.launch("llm_pick2", &[(&self.cv, 0), (&self.ci, 0), (&self.state, 0), (&self.seen, 0), (&self.out_tokens, 0)], &[bits(sp.temp), bits(sp.top_p), 1, self.top_k as u32], [1, 1, 1], 1024, 0)?;
        }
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

    /// Choose among every row of the head, not a short candidate list (when sampling with a temperature; a top-k cut applies to the ids by value, exactly): the
    /// nucleus and the draw are then those of the model's own sampler even when the distribution is flat over thousands of ids.
    pub fn set_exact_pick(&mut self, on: bool) {
        if self.exact_pick != on {
            self.exact_pick = on;
            *self.graph.borrow_mut() = None;
        }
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
mod q4_tests {
    use super::*;
    use ojas_core::Device;

    /// The four-bit kernels against a host product: the exact dequantised values (to rounding of
    /// the sums) and the original weights (to the quantisation error), for one token and for a
    /// chunk of eight.
    #[test]
    fn q4_kernel_matches_host_products() {
        if std::env::var("OJAS_Q4_TEST").is_err() {
            return;
        }
        let gpu = CudaGpu::new(0).unwrap();
        let (rows, k) = (64usize, 3072usize);
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0 - 0.5
        };
        let wf: Vec<f32> = (0..rows * k).map(|_| rnd() * 0.2).collect();
        let raw: Vec<u8> = wf.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let wbf: Vec<f32> = raw.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect();
        let (q, s) = bf16_rows_to_q4(&raw, rows, k);
        // dequantise through the documented layout
        let nit = k / 64;
        let mut dq = vec![0f32; rows * k];
        for tl in 0..rows / 16 {
            for it in 0..nit {
                for lane in 0..32 {
                    let (g, tq) = (lane / 4, lane % 4);
                    for st in 0..4 {
                        let at = tl * nit * 512 + (it * 32 + lane) * 16 + st * 4;
                        let word = u32::from_le_bytes([q[at], q[at + 1], q[at + 2], q[at + 3]]);
                        let kk = it * 64 + st * 16;
                        let pairs = [(g, 2 * tq), (g + 8, 2 * tq), (g, 2 * tq + 8), (g + 8, 2 * tq + 8)];
                        for (i, (rw, kc)) in pairs.iter().enumerate() {
                            for (e, sh) in [(0, 4 * i), (1, 16 + 4 * i)] {
                                let sat = tl * nit * 32 + (it * 8 + (rw % 8)) * 4 + (rw / 8) * 2;
                                let sc = f32::from_bits(u32::from(u16::from_le_bytes([s[sat], s[sat + 1]])) << 16);
                                dq[(tl * 16 + rw) * k + kk + kc + e] = (((word >> sh) & 15) as f32 - 8.0) * sc;
                            }
                        }
                    }
                }
            }
        }
        let xs: Vec<f32> = (0..8 * k).map(|_| f32::from_bits(((rnd() * 4.0).to_bits()) & 0xffff_0000)).collect();
        let src = crate::tts_llm_kernels::SRC;
        let wbuf = gpu.upload_bytes(&q).unwrap();
        let sbuf = gpu.upload_bytes(&s).unwrap();
        let xbuf = gpu.upload_bytes(f32_bytes(&xs)).unwrap();
        let dummy = gpu.alloc_bytes(64).unwrap();
        for (name, nb) in [("llm_gemv1_q4_0", 1usize), ("llm_gemv_q4_8", 8)] {
            let ybuf = gpu.alloc_bytes(nb * rows * 4).unwrap();
            let pipe = gpu.pipeline(src, name).unwrap();
            gpu.dispatch_pipeline(
                &pipe,
                &[(&wbuf, 0), (&sbuf, 0), (&dummy, 0), (&dummy, 0), (&xbuf, 0), (&dummy, 0), (&ybuf, 0), (&dummy, 0)],
                &[k as u32, rows as u32, 0, 0, 0],
                [(rows / 16) as u32, 1, 1],
                [256, 1, 1],
                (k * 2) as u32,
            )
            .unwrap();
            let mut out = vec![0u8; nb * rows * 4];
            gpu.read_bytes(&ybuf, 0, &mut out).unwrap();
            let got: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let (mut e_dq, mut e_w, mut den) = (0f64, 0f64, 0f64);
            for t in 0..nb {
                for r in 0..rows {
                    let (mut a, mut b) = (0f64, 0f64);
                    for j in 0..k {
                        a += f64::from(dq[r * k + j]) * f64::from(xs[t * k + j]);
                        b += f64::from(wbf[r * k + j]) * f64::from(xs[t * k + j]);
                    }
                    let g = f64::from(got[t * rows + r]);
                    e_dq += (g - a).powi(2);
                    e_w += (g - b).powi(2);
                    den += b * b;
                }
            }
            eprintln!("{name}: relative error against the dequantised weights {:.2e}, against the original {:.2e}", (e_dq / den).sqrt(), (e_w / den).sqrt());
            assert!((e_dq / den).sqrt() < 1e-4, "{name} does not match the dequantised weights");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows made of exact four-bit values (power-of-two scales, a code of 7 in every group, so the clipping search keeps the
    /// full scale) come out of `bf16_rows_to_q4` as the file layout `codes_to_q4` makes from the codes and scales themselves.
    #[test]
    fn calibrated_codes_pack_like_rounded_weights() {
        let (rows, k) = (16usize, 2048usize);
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

impl AudioLm for TtsLlm {
    fn cfg(&self) -> &LlmConfig {
        &self.cfg
    }
    fn maxlen(&self) -> usize {
        self.maxlen
    }
    fn prefill(&mut self, ids: &[usize], sampling: &Sampling) -> Result<()> {
        TtsLlm::prefill(self, ids, sampling)
    }
    fn step(&mut self, sp: &Sampling) -> Result<i32> {
        TtsLlm::step(self, sp)
    }
    fn set_exact_pick(&mut self, on: bool) {
        TtsLlm::set_exact_pick(self, on)
    }
    fn set_mask(&mut self, from: usize, to: usize) {
        TtsLlm::set_mask(self, from, to)
    }
    fn set_top_k(&mut self, k: usize) {
        TtsLlm::set_top_k(self, k)
    }
    fn stop_logit(&self) -> Result<Option<f32>> {
        TtsLlm::stop_logit(self)
    }
    fn step_probe(&mut self, sp: &Sampling, n: usize) -> Result<(i32, f64, Vec<(i32, f32)>)> {
        TtsLlm::step_probe(self, sp, n)
    }
    fn exit_overlap(&mut self, ids: &[usize], steps: usize, exits: &[usize], sp: &Sampling) -> Result<Vec<f64>> {
        TtsLlm::exit_overlap(self, ids, steps, exits, sp)
    }
}
