//! CUDA qwen35 decoder (surya-2) with its qwen3vl vision tower: `CudaSsm` implements
//! `ojas_core::Model`, so `ojas ocr --device cuda` drives it exactly as it drives the Metal
//! `DecoderGpu` and the CPU `CpuSsm`.
//!
//! The model is the CPU oracle's (`ojas_cpu::cpu_ssm`), layer for layer:
//!
//! - SSM layers (`(l+1) % full_attention_interval != 0`): `attn_qkv` / `attn_gate` /
//!   `ssm_alpha` / `ssm_beta` projections, `ssm_ab` (gate = softplus(alpha+dt)·a, β =
//!   sigmoid), causal conv1d + SiLU with a rolling state (`conv1d_prefill`), the Gated
//!   DeltaNet recurrence with fused q/k L2 norm (`deltanet_fused`), per-head gated RMSNorm
//!   (`gated_rmsnorm`) and `ssm_out` added into the residual.
//! - Attention layers: `attn_q` → per-head `[q | gate]`, QK-RMSNorm, partial NEOX rope over
//!   `rope.dimension_count` dims, sectioned (IMROPE) when the row carries a `(t,h,w,e)`
//!   coordinate (`q35_qk_prep`); causal GQA over an f32 KV cache (`q35_attn_256`),
//!   `× sigmoid(gate)`, `attn_output` into the residual.
//! - SwiGLU FFN with `post_attention_norm` as its pre-norm; final `output_norm` + LM head.
//!
//! ## Matmul precision (`GemmMode`, `OJAS_CUDA_GEMM=fast|split|exact`)
//!
//! Unset, weights in planes (`crate::pq`, the K-quants and IQ types) run `fast` and all others
//! `split`. For planes the modes mean 8-bit activations with a scale for every 32 (`fast`) and
//! 16-bit ones (the others); up to eight rows are always 16-bit. Against `split` on 7140 rows of
//! two texts, a 27B Q4_K_M model in `fast` is as close as a reference engine on the same file: mean KL
//! 8.9e-4 and 8.6e-4 (difference 0.3e-4 +- 0.6e-4), same first choice in 7054 and 7067 rows.
//!
//! Weights are the GGUF's own f16 everywhere. One-token GEMVs (`gemv_f16`) keep activations
//! in f32 in every mode. Prefill differs:
//!
//! * `fast`  — `gemm_mm_f16` once: activations rounded to f16 on their way into the tensor
//!   core tile, as Metal and the reference's GPU path do.
//! * `split` — `gemm_mm_f16(x) + gemm_mm_f16(x - f16(x))`: two tensor-core passes
//!   carrying ~22 bits of every activation — the oracle's f32 activations to within f32
//!   rounding — at twice the (small) GEMM cost.
//! * `exact` — `gemv_m_f16` in 8-row chunks: f32 activations and f32 FMAs like the oracle,
//!   re-reading the weights once per 8 rows. The parity tests' mode.
//!
//! ## Positions
//!
//! Same contract as `Model::prefill_embeds`: `base_pos + i` is the KV cache row, `pos3` moves
//! only the rope angle. Rows without a coordinate (ids, `pos3 = None`, decode) rope from their
//! scalar position with the plain partial rope, bit-for-bit the oracle's `rope_partial`.

use crate::kernels;
use crate::{CuBuf, CudaGpu};
use anyhow::{bail, ensure, Context, Result};
use ojas_core::cancel::STREAM_CANCEL;
#[path = "qwen35_spec.rs"]
mod spec_wire;
#[path = "qwen35_slots.rs"]
mod slots;
#[path = "qwen35_pages.rs"]
mod pages;
#[path = "qwen35_kept.rs"]
mod kept;
#[path = "qwen35_parts.rs"]
mod parts;
pub use slots::{Run, MOST_SLOTS};
pub use spec_wire::{BlockDraft, MtpStats, VerifyStats};
use ojas_core::{KernelRuntime, Model};
use ojas_formats::gguf::Gguf;
use std::cell::RefCell;
use std::sync::atomic::Ordering;

/// How prefill matmuls treat f32 activations. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmMode {
    Fast,
    Split,
    Exact,
    /// Each weight's own default: `fast` for quantised weights in planes ([`crate::pq`]), whose
    /// 8-bit activations have a scale for every 32 of them, `split` for all others.
    Auto,
}

impl GemmMode {
    /// [`GemmMode::from_env`] for the decoder: unset = `Auto`.
    fn decoder_from_env() -> GemmMode {
        if std::env::var("OJAS_CUDA_GEMM").is_ok_and(|v| !v.is_empty()) { GemmMode::from_env() } else { GemmMode::Auto }
    }

    /// `OJAS_CUDA_GEMM=fast|split|exact`; unset = `split`.
    pub fn from_env() -> GemmMode {
        match std::env::var("OJAS_CUDA_GEMM").unwrap_or_default().as_str() {
            "fast" => GemmMode::Fast,
            "exact" => GemmMode::Exact,
            _ => GemmMode::Split,
        }
    }
}

/// Vision-tower attention precision (`OJAS_CUDA_VIT_ATTN=f16|x3|f32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VitAttn {
    /// `attention_m_mma_bidir_64`: Q/K/V/P rounded to f16 on the tensor cores (Metal's
    /// choice). Fastest; drifts from the f32 oracle at page scale.
    F16,
    /// `q35_vattn_x3_64`: split-f16 tensor cores (hi + lo per operand, three MMAs per product).
    /// Oracle-grade at ~2x the f16 kernel's time. The default.
    X3,
    /// `q35_attn_64`: f32 CUDA cores, no rounding at all. Slowest.
    F32,
}

impl VitAttn {
    pub fn from_env() -> VitAttn {
        match std::env::var("OJAS_CUDA_VIT_ATTN").unwrap_or_default().as_str() {
            "f16" | "fast" => VitAttn::F16,
            "f32" | "exact" => VitAttn::F32,
            _ => VitAttn::X3,
        }
    }
}

/// Load options for [`CudaSsm::load_with`].
#[derive(Clone, Copy, Debug)]
pub struct CudaSsmOpts {
    pub gemm: GemmMode,
    /// KV cache rows to allocate (the context capacity).
    pub context: usize,
    /// Rows per internal prefill chunk (scratch is sized for this); 0 = as many as suit the card
    /// ([`chunk_sizes`]).
    pub chunk: usize,
    /// Vision tower attention precision ([`VitAttn`], `OJAS_CUDA_VIT_ATTN`).
    pub vit_attn: VitAttn,
    /// Device ordinal.
    pub ordinal: usize,
    /// Independent sequence slots: each holds its own recurrent state and `context` KV rows.
    /// Generation uses slot 0; the decision readouts prefill one prompt per slot.
    pub slots: usize,
    /// Whether to load the file's own NextN draft block (`OJAS_MTP` decides further); off when a
    /// separate draft model is attached.
    pub draft_block: bool,
    /// Keys and values of the full-attention layers, and of a draft model's, in eight bits (`kernels::keys8`), about half the memory
    /// of f16, with other results. `OJAS_KV=int8`; f16 otherwise. Not with [`GemmMode::Exact`].
    pub keys8: bool,
}

impl Default for CudaSsmOpts {
    fn default() -> Self {
        CudaSsmOpts {
            gemm: GemmMode::decoder_from_env(),
            context: 8192,
            chunk: 256,
            vit_attn: VitAttn::from_env(),
            ordinal: 0,
            slots: 1,
            draft_block: true,
            keys8: std::env::var("OJAS_KV").is_ok_and(|v| v == "int8"),
        }
    }
}

/// What [`CudaSsm::trace_start`] records (the CUDA twin of `cpu_ssm::TraceCfg`).
#[derive(Clone, Debug, Default)]
pub struct TraceCfg {
    pub hidden: bool,
    pub logits: bool,
    pub rows: Option<std::ops::Range<usize>>,
}

/// One forwarded row, laid out like `cpu_ssm::TraceRow`: `hidden[0]` the input row,
/// `hidden[l+1]` the residual after layer `l`, `hidden[n_layers+1]` the post-final-norm row.
#[derive(Clone, Debug)]
pub struct TraceRow {
    pub row: usize,
    pub pos: [u32; 4],
    pub injected: bool,
    pub hidden: Vec<Vec<f32>>,
    pub logits: Option<Vec<f32>>,
}

struct Tracer {
    cfg: TraceCfg,
    rows: Vec<TraceRow>,
}

/// How a matmul weight is held on the device: the file's own blocks where a GEMM kernel reads
/// them in place (`gemm_q.rs`), else f16.
pub(crate) enum Repr {
    F16(CuBuf),
    /// Int8 rows `[n][k]` in a rotated basis, one f32 scale a row, for int8 inputs.
    S8 { w: CuBuf, scale: CuBuf },
    /// Q4_K relaid by `quant::relayout_q4k_q4l`: nibbles and per-32 f16 `qa`, `qb`.
    Q4L { w4: CuBuf, qa: CuBuf, qb: CuBuf },
    /// Q6_K super-blocks as in the file.
    Q6K(CuBuf),
    /// Q8_0 blocks as in the file.
    Q80(CuBuf),
    /// Q5_K super-blocks as in the file.
    Q5K(CuBuf),
    /// IQ4_XS super-blocks as in the file.
    Iq4Xs(CuBuf),
    /// IQ4_NL blocks as in the file.
    Iq4Nl(CuBuf),
    /// Planar quantised blocks for the integer-activation matmuls (`crate::pq`), in groups of
    /// consecutive same-format tensors.
    Pq(Vec<crate::pq::PqGroup>),
    /// NVFP4 (`crate::nv4`), on cards of compute capability 12.0.
    Nv4(crate::nv4::Nv4),
    /// A fused weight whose parts are held in different formats: each part's rows are
    /// computed on their own and scattered into the fused output's columns.
    Multi(Vec<Lin>),
}

impl Repr {
    fn f16_buf(self) -> Option<CuBuf> { match self { Repr::F16(b) => Some(b), _ => None } }
}

/// A `[n, k]` matmul weight on the device.
pub(crate) struct Lin {
    pub(crate) w: Repr,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

impl Lin {
    /// Its groups in the planar block format, which the fused producers of activations need.
    fn pq(&self) -> Result<&[crate::pq::PqGroup]> {
        match &self.w { Repr::Pq(g) => Ok(g), _ => bail!("a weight that has to be block-quantised is not") }
    }

    /// Several `[n_i, k]` GGUF tensors stacked along n into one `[sum n_i, k]` weight, held in
    /// the file's format when every part shares one the GEMMs read in place (Q4_K, Q6_K,
    /// Q8_0, with the block-aligned K they need), else dequantized to f16.
    pub(crate) fn load(gpu: &CudaGpu, g: &mut Gguf, names: &[String]) -> Result<Lin> { Self::load_as(gpu, g, names, true) }

    /// The decoder trunk's weights: planar quantised blocks (`crate::pq`) when every part is in
    /// a format they hold exactly, else as [`Lin::load`].
    fn planar(&self) -> bool { matches!(self.w, Repr::Pq(_) | Repr::Nv4(_)) }

    /// With a checkpoint of NVFP4 projections, those it has come from there.
    fn load_planar(gpu: &CudaGpu, g: &mut Gguf, names: &[String], nv4: Option<&crate::nv4::Checkpoint>) -> Result<Lin> {
        if let Some(w) = nv4.map(|c| c.load(gpu, names)).transpose()?.flatten() {
            return Ok(Lin { n: w.n, k: w.k, w: Repr::Nv4(w) });
        }
        match crate::pq::PqGroup::load(gpu, g, names)? {
            Some(p) => Ok(Lin { n: p.iter().map(|p| p.n).sum(), k: p[0].k, w: Repr::Pq(p) }),
            None => Self::load(gpu, g, names),
        }
    }

    /// [`Lin::load`] dequantized to f16 whatever the file holds.
    pub(crate) fn load_f16(gpu: &CudaGpu, g: &mut Gguf, name: &str) -> Result<Lin> { Self::load_as(gpu, g, &[name.to_string()], false) }

    fn load_as(gpu: &CudaGpu, g: &mut Gguf, names: &[String], native: bool) -> Result<Lin> {
        if native && names.len() > 1 {
            let tys: Vec<u32> = names.iter().map(|n| g.tensors.get(n).map(|i| i.ggml_type)).collect::<Option<_>>()
                .with_context(|| format!("missing tensor in {}", names.join("|")))?;
            if tys.iter().any(|t| *t != tys[0]) {
                let parts = names.iter().map(|n| Self::load_as(gpu, g, std::slice::from_ref(n), true)).collect::<Result<Vec<_>>>()?;
                ensure!(parts.iter().all(|p| p.k == parts[0].k), "{}: parts differ in K", names.join("|"));
                let (n, k) = (parts.iter().map(|p| p.n).sum(), parts[0].k);
                return Ok(Lin { w: Repr::Multi(parts), n, k });
            }
        }
        // one tensor kept as the file holds it goes from the file to the device
        if let [name] = names {
            if let Some(lin) = Self::load_stored(gpu, g, name, native)? {
                return Ok(lin);
            }
        }
        // fp8 weights (with their scales beside them) are widened to f16 as they are read
        if names.iter().all(|n| g.tensors.get(n).is_some_and(|i| i.ggml_type == ojas_formats::gguf::FP8_SCALED)) {
            let (mut f16, mut n, mut k0) = (Vec::new(), 0usize, None);
            for name in names {
                let info = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
                let k = info.dims.first().copied().unwrap_or(1) as usize;
                ensure!(k0.is_none_or(|k0| k0 == k), "{name}: K {k} differs from the fused group's");
                k0 = Some(k);
                n += info.dims.get(1).copied().unwrap_or(1) as usize;
                f16.extend(g.read_tensor(name).with_context(|| format!("reading {name}"))?.2);
            }
            let k = k0.unwrap_or(1);
            ensure!(f16.len() == n * k * 2, "{}: {} f16 bytes for [{n}, {k}]", names.join("|"), f16.len());
            return Ok(Lin { w: Repr::F16(gpu.upload_bytes(&f16)?), n, k });
        }
        let (mut raw, mut n, mut k0, mut ty0, mut mixed) = (Vec::new(), 0usize, None, None, false);
        for name in names {
            let info = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
            let k = info.dims.first().copied().unwrap_or(1) as usize;
            let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
            ensure!(k0.is_none_or(|k0| k0 == k), "{name}: K {k} differs from the fused group's");
            // parts in different formats: the group is dequantized to f16
            mixed |= ty0.is_some_and(|t| t != info.ggml_type);
            let (_, ty, b) = g.read_tensor_raw(name).with_context(|| format!("reading {name}"))?;
            raw.push(b);
            n += rows;
            k0 = Some(k);
            ty0 = Some(ty);
        }
        let k = k0.unwrap_or(1);
        if native && !mixed && ty0 == Some(24) {
            ensure!(k % 256 == 0, "{}: int8 weights {k} wide, not in runs of 256", names.join("|"));
            let mut scales = Vec::new();
            for name in names {
                let stem = name.strip_suffix(".weight").with_context(|| format!("{name}: no scale to go with it"))?;
                scales.extend(g.read_f32(&format!("{stem}.weight_scale"))?);
            }
            ensure!(scales.len() == n, "{}: {} scales for {n} rows", names.join("|"), scales.len());
            let scale = gpu.upload_bytes(&crate::qwen35::f32_bytes(&scales))?;
            return Ok(Lin { w: Repr::S8 { w: gpu.upload_bytes(&raw.concat())?, scale }, n, k });
        }
        let in_place = native && !mixed && match ty0 {
            Some(12) => k % 256 == 0,
            Some(14) | Some(13) | Some(23) => k % 256 == 0,
            Some(8) | Some(20) => k % 32 == 0,
            _ => false,
        };
        let w = if in_place {
            // one tensor is moved, not copied
            let bytes: Vec<u8> = if raw.len() == 1 { raw.swap_remove(0) } else { raw.concat() };
            match ty0 {
                Some(12) => {
                    let (nib, qa, qb) = ojas_formats::quant::relayout_q4k_q4l(&bytes, k, n);
                    Repr::Q4L { w4: gpu.upload_bytes(&nib)?, qa: gpu.upload_bytes(ojas_formats::quant::bytes_of_u16(&qa))?, qb: gpu.upload_bytes(ojas_formats::quant::bytes_of_u16(&qb))? }
                }
                Some(14) => Repr::Q6K(gpu.upload_bytes(&bytes)?),
                Some(13) => Repr::Q5K(gpu.upload_bytes(&bytes)?),
                Some(23) => Repr::Iq4Xs(gpu.upload_bytes(&bytes)?),
                Some(20) => Repr::Iq4Nl(gpu.upload_bytes(&bytes)?),
                _ => Repr::Q80(gpu.upload_bytes(&bytes)?),
            }
        } else {
            let mut f16 = Vec::new();
            for name in names {
                let (_, ty, b) = g.read_tensor(name).with_context(|| format!("reading {name}"))?;
                match ty {
                    1 => f16.extend_from_slice(&b),
                    0 => f16.extend(bytes_f32(&b).iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())),
                    t => bail!("{name}: unsupported GGUF type {t}"),
                }
            }
            ensure!(f16.len() == n * k * 2, "{}: {} f16 bytes for [{n}, {k}]", names.join("|"), f16.len());
            Repr::F16(gpu.upload_bytes(&f16)?)
        };
        Ok(Lin { w, n, k })
    }

    /// The tensor `name` read straight to the device, if what the device holds is what the
    /// file does: int8, the block formats the GEMMs read in place (Q4_K is relaid, so not
    /// that one) and f16.
    fn load_stored(gpu: &CudaGpu, g: &mut Gguf, name: &str, native: bool) -> Result<Option<Lin>> {
        let info = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        let (k, n) = (info.dims.first().copied().unwrap_or(1) as usize, info.dims.get(1).copied().unwrap_or(1) as usize);
        let Some((part, offset, len, ty)) = g.tensor_meta(name) else { return Ok(None) };
        let stored = match ty {
            24 => native,
            14 | 13 | 23 => native && k % 256 == 0,
            8 | 20 => native && k % 32 == 0,
            1 => true,
            _ => false,
        };
        if !stored {
            return Ok(None);
        }
        let scales = match ty {
            24 => {
                ensure!(k % 256 == 0, "{name}: int8 weights {k} wide, not in runs of 256");
                let stem = name.strip_suffix(".weight").with_context(|| format!("{name}: no scale to go with it"))?;
                let scales = g.read_f32(&format!("{stem}.weight_scale"))?;
                ensure!(scales.len() == n, "{name}: {} scales for {n} rows", scales.len());
                Some(gpu.upload_bytes(&f32_bytes(&scales))?)
            }
            1 => {
                ensure!(len as usize == n * k * 2, "{name}: {len} f16 bytes for [{n}, {k}]");
                None
            }
            _ => None,
        };
        let w = gpu.upload_with(len as usize, &|at, out| Ok(g.read_at(part, offset + at as u64, out)?))?;
        let w = match ty {
            24 => Repr::S8 { w, scale: scales.context("int8 rows have scales")? },
            14 => Repr::Q6K(w),
            13 => Repr::Q5K(w),
            23 => Repr::Iq4Xs(w),
            20 => Repr::Iq4Nl(w),
            8 => Repr::Q80(w),
            _ => Repr::F16(w),
        };
        Ok(Some(Lin { w, n, k }))
    }

    pub(crate) fn f16(gpu: &CudaGpu, bytes: &[u8], n: usize, k: usize) -> Result<Lin> {
        Ok(Lin { w: Repr::F16(gpu.upload_bytes(bytes)?), n, k })
    }
}

/// The token table: f16, or a Q4_K file's blocks gathered in place.
enum Embd {
    F16(CuBuf),
    Q4K(Tokens),
}

/// A Q4_K token table where the kernel reads it: in page-locked host memory, since a step takes
/// only a few KB of the hundreds of MB, or on the card where that is not to be had.
struct Tokens {
    at: u64,
    _held: TableIn,
}

#[allow(dead_code)] // held for the kernel
enum TableIn { Host(crate::PinnedBuf), Card(CuBuf) }

impl Tokens {
    fn load(gpu: &CudaGpu, blocks: &[u8]) -> Result<Tokens> {
        // Ojas's own driver has not been tried with a table in host memory
        if !CudaGpu::uses_own_driver() {
            if let Ok(mut host) = gpu.alloc_host_pinned(blocks.len()) {
                host.as_mut_slice().copy_from_slice(blocks);
                return Ok(Tokens { at: gpu.host_device_ptr(&host)?, _held: TableIn::Host(host) });
            }
        }
        let card = gpu.upload_bytes(blocks)?;
        Ok(Tokens { at: gpu.device_ptr(&card), _held: TableIn::Card(card) })
    }
}

/// Input projections are fused at load into one weight each (rows concatenated, so each output
/// is the same dot product) and one matmul fills `st.comb`: SSM
/// `[attn_qkv | attn_gate | ssm_alpha | ssm_beta]`, attention `[attn_q | attn_k | attn_v]`,
/// FFN `[ffn_gate | ffn_up]`.
enum Mixer {
    Ssm { win: Lin, dt: CuBuf, a: CuBuf, conv_w: CuBuf, norm: CuBuf, wout: Lin },
    Attn { wqkv: Lin, q_norm: CuBuf, k_norm: CuBuf, wo: Lin },
}

struct Layer {
    attn_norm: CuBuf,
    post_norm: CuBuf,
    mixer: Mixer,
    gate_up: Lin,
    down: Lin,
    /// `qwen35moe`: the routed experts (and the shared expert) in place of `gate_up` and `down`, which are stand-ins then
    moe: Option<crate::experts::ExpertLayer>,
}

/// What the expert layers of a `qwen35moe` file work in: the normalised rows, and the experts' own scratch.
struct MoeRoom {
    xn: CuBuf,
    xh: CuBuf,
    es: crate::experts::ExpertScratch,
}

impl Layer {
    /// Whether every weight of it is held in planes ([`Repr::Pq`]).
    fn planar(&self) -> bool {
        let mixer = match &self.mixer { Mixer::Ssm { win, wout, .. } => [win, wout], Mixer::Attn { wqkv, wo, .. } => [wqkv, wo] };
        mixer.into_iter().chain([&self.gate_up, &self.down]).all(Lin::planar)
    }
}

/// Recurrent state, KV cache and per-chunk scratch. The state buffers hold every slot's
/// region back to back: `conv` / `ssm` / `kc` / `vc` of slot `s` start at
/// `s * conv_bytes` / `s * ssm_bytes` / `s * kv_bytes` ([`CudaSsm::slot_bytes`]); `conv`
/// and `ssm` have one region more than there are slots, the saved state.
/// Byte offsets into [`State::comb`], each with room for a whole chunk.
struct Parts {
    // a recurrence, behind its projection
    qkv: u64, z: u64, alpha: u64, beta: u64, o: u64,
    // an attention, behind its projection
    qfull: u64, kb: u64, vb: u64, q: u64, att: u64,
    // the gated product of a feed-forward whose down projection is not planar
    g: u64,
}

impl Parts {
    /// The parts of a chunk of `c` rows and the bytes of `comb`: a layer's projection first, then
    /// what is unpacked of it. `gated`: with the room of `g`.
    fn lay(c: usize, [conv_ch, d_inner, h_v]: [usize; 3], [qdim, kvdim]: [usize; 2], ffn: usize, gated: bool) -> (Parts, usize) {
        let row = std::cell::Cell::new(0);
        let put = |n: usize| { let at = row.get(); row.set(at + n); (4 * c * at) as u64 };
        put(conv_ch + d_inner + 2 * h_v);
        let (qkv, z, alpha, beta, o) = (put(conv_ch), put(d_inner), put(h_v), put(h_v), put(d_inner));
        let ssm = row.replace(0);
        put(2 * qdim + 2 * kvdim);
        let (qfull, kb, vb, q, att) = (put(2 * qdim), put(kvdim), put(kvdim), put(qdim), put(qdim));
        let attn = row.replace(0);
        put(2 * ffn);
        let g = put(if gated { ffn } else { 0 });
        (Parts { qkv, z, alpha, beta, o, qfull, kb, vb, q, att, g }, 4 * c * ssm.max(attn).max(row.get()))
    }
}

struct State {
    /// Fused-projection output rows (see [`Mixer`]), and behind them what is made of them within
    /// a layer: the parts of a recurrence and those of an attention share the room (`at`).
    comb: CuBuf,
    at: Parts,
    /// one part's output of a mixed-format fused weight, before it is scattered into place
    mix: CuBuf,
    conv: Vec<Option<CuBuf>>,
    ssm: Vec<Option<CuBuf>>,
    /// The saved state (`save_state`), a layer's taps and state; empty until one is saved.
    saved: Vec<Option<(CuBuf, CuBuf)>>,
    kc: Vec<Option<CuBuf>>,
    vc: Vec<Option<CuBuf>>,
    x: CuBuf,
    h: CuBuf,
    tmp: CuBuf,
    lo: CuBuf,
    po: CuBuf,
    pml: CuBuf,
    logits: CuBuf,
    amax: CuBuf,
    ids: CuBuf,
    mpos: CuBuf,
    /// `[base, total]` of the current chunk, read by `q35_qk_prep` / `q35_attn_256`.
    ctl: CuBuf,
    /// One `[base, total, slot, first row]` per segment of a multi-sequence chunk (`slots` entries).
    ctls: CuBuf,
    /// `[dst, src, words]` per region of a state copy (`copy_regions`): two per layer.
    copytab: CuBuf,
    /// The chunk's activations as f16 for the quantized split-K GEMMs, `chunk * widest K`.
    xh: CuBuf,
    /// The chunk's activations as integers for the planar weights.
    act: crate::pq::PqAct,
    /// The feed-forward's, written while `act` is read (`crate::pq::matmul_glu`).
    act_ffn: crate::pq::PqAct,
    /// Per head and sixteen rows, what `gdn_prep` leaves for `gdn_run`.
    coef: CuBuf,
    /// Counts the blocks of a `step` kernel that are done; zero between launches.
    cnt: CuBuf,
    /// what `gdn_step_keep` keeps of the last rows, a layer (`Kept`)
    kept: Vec<Option<CuBuf>>,
    /// Rope angles of a step's rows (`rope_rows`).
    rot: CuBuf,
}

/// Rows from which the SSM mixer runs sixteen tokens at a time (`kernels::gdn`).
const GDN_ROWS: usize = 16;

/// Bytes of a cache row of `kvdim` keys.
fn key_row(o: &CudaSsmOpts, kvdim: usize) -> usize {
    if o.keys8 { kernels::keys8::row_bytes(kvdim) } else { kvdim * if o.gemm == GemmMode::Exact { 4 } else { 2 } }
}

/// Rows from which attention runs on the tensor cores (`q35_attn_pack_256`).
const ATTN_MMA_ROWS: usize = 32;

/// The most split-K partitions.
const SPLITK_MAX: usize = 8;

/// Split-K partitions for a chunk on the 64x128 tile: enough to put about
/// [`SPLITK_BLOCKS`] blocks in flight (eight per SM on a 28-SM card, the fastest count on a
/// 4B model's prefill), at most [`SPLITK_MAX`], each at least one 32-block; 1 when the
/// tiles alone fill the card.
const SPLITK_BLOCKS: usize = 224;

fn nsplit_for(m: usize, k: usize, n: usize) -> usize {
    let tiles = m.div_ceil(64) * n.div_ceil(128);
    let mut ns = SPLITK_BLOCKS.div_ceil(tiles.max(1)).clamp(1, SPLITK_MAX);
    while ns > 1 && k / ns < 32 { ns -= 1; }
    ns
}

/// One sequence's run of consecutive rows in a chunk: the rows continue `slot` at cache
/// rows `base..`, and `ctl` holds their `[base, base + rows]` on the device.
struct Seg<'a> {
    rows: std::ops::Range<usize>,
    slot: usize,
    base: usize,
    /// Its `[base, base + rows, slot, rows.start]` u32 words on the device; the segments
    /// of a chunk are consecutive, so the first one's is the table of them all.
    ctl: (&'a CuBuf, u64),
}

/// What a forward leaves behind for its last row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Want {
    /// Nothing (prefill).
    Nothing,
    /// Logits on the device (`st.logits`), not read back — `forward_id` argmaxes them there.
    Head,
    /// Logits read back to the host.
    Logits,
}

/// Keys per flash-decoding split of the f16 models, and the query count up to which splitting is used.
const KSPLIT: usize = 256;
const SPLIT_MAX_M: usize = 16;
/// Rows that a step of several sequences may have, for which it has room.
const STEP_ROWS: usize = crate::nv4::MOST_ROWS;

pub struct CudaSsm {
    gpu: CudaGpu,
    opts: CudaSsmOpts,
    d: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_rot: usize,
    s_st: usize,
    h_k: usize,
    h_v: usize,
    d_inner: usize,
    head_v: usize,
    conv_ch: usize,
    conv_k: usize,
    ffn: usize,
    vocab: usize,
    rope_base: f32,
    eps: f32,
    mrope_sections: [u32; 4],
    mrope_mode: u32,
    layers: Vec<Layer>,
    output_norm: CuBuf,
    embd: Embd,
    head: Option<Lin>,
    max_split: usize,
    /// Keys per attention split.
    ksplit: Option<usize>,
    vit: Option<CudaVit>,
    st: RefCell<State>,
    tracer: RefCell<Option<Tracer>>,
    /// The one-token decode step recorded as a CUDA graph (captured on first use).
    graph: RefCell<Option<crate::Recorded>>,
    /// The other steps that are recorded, where the device gains from it.
    steps: Option<spec_wire::Steps>,
    /// Accumulated wall time spent in decoder forwards / vision encodes (seconds).
    pub timing: RefCell<Timing>,
    profile: crate::KernelProfile,
    /// Per-row recurrent-state snapshots of a verify step, allocated on first use.
    snap: RefCell<Option<spec_wire::SnapBufs>>,
    snap_on: std::cell::Cell<bool>,
    /// Verify and draft rows read the weights once in every mode, like the one-row step.
    one_pass: std::cell::Cell<bool>,
    /// Whether the layers' weights are NVFP4.
    four_bit: bool,
    /// Weights in planes take 8-bit activations in a prefill.
    fast: bool,
    /// `(base, rows)` of a verify whose accepted prefix the next call settles.
    pending: std::cell::Cell<Option<(usize, usize)>>,
    /// The rows kept beside slot 0's recurrent state, which is that many rows behind.
    kept: std::cell::Cell<Option<Kept>>,
    /// The launches being issued keep their rows (`gdn_step_keep`).
    keep_on: std::cell::Cell<bool>,
    vstats: RefCell<VerifyStats>,
    /// The NextN draft block, when the file carries one and it is wanted (`load_mtp`).
    mtp: Option<spec_wire::Mtp>,
    /// A separate draft model (`attach_dflash`), used in place of the block.
    dflash: Option<spec_wire::Dflash>,
    /// Verifies may have up to `pq::WIDE_ROWS` rows (`allow_wide_rows`).
    wide: std::cell::Cell<bool>,
    /// Steps of several sequences together (`load_with` with more than one slot).
    multi: Option<slots::Multi>,
    /// The slot that prompts go to (`Model::with_slot`).
    cur_slot: std::cell::Cell<usize>,
    /// The layers the next `run_layers` goes through, if not all.
    span: std::cell::Cell<Option<(usize, usize)>>,
    /// Prompt chunks may stop between two layers (`Model::pause_prefill`), and the one that has.
    pause: std::cell::Cell<bool>,
    paused: RefCell<Option<slots::Paused>>,
    /// The pages of each slot's keys, where they come as they are needed.
    keys: Option<RefCell<pages::KeyPages>>,
    /// Rows of the longest prompt in a pass of several: each keeps the products it has alone.
    longest: std::cell::Cell<Option<usize>>,
    /// `qwen35moe`: what the expert layers work in
    moe_room: Option<MoeRoom>,
}

/// Coarse timing counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub prefill_s: f64,
    pub prefill_rows: usize,
    pub decode_s: f64,
    pub decode_tokens: usize,
    pub vit_s: f64,
}

/// The values' own memory as bytes (every target here is little-endian). Building a copy
/// byte by byte cost more than the transfer it fed: 0.3 s for 230 MB.
pub(crate) fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: any f32 is four initialised bytes, and u8 has no alignment to keep
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

pub(crate) fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

pub(crate) fn read_f32_tensor(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    let (_d, ty, b) = g.read_tensor(name).with_context(|| format!("reading {name}"))?;
    match ty {
        0 => Ok(bytes_f32(&b)),
        1 => Ok(b.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()),
        t => bail!("{name}: unsupported GGUF type {t}"),
    }
}

pub(crate) fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `b` moved `r0` rows of `stride` f32 down: a segment's view of a `[M, stride]` buffer.
fn at_rows(b: (&CuBuf, u64), r0: u64, stride: usize) -> (&CuBuf, u64) { (b.0, b.1 + r0 * stride as u64 * 4) }

/// A launcher: `(entry, buffers with byte offsets, constants, grid, block)`.
pub(crate) type Launch<'a> = dyn Fn(&str, &[(&CuBuf, u64)], &[u32], [u32; 3], [u32; 3]) -> Result<()> + 'a;

/// `y[m, n] (+)= x[m, :] · W[n, :]` with the tensor-core GEMM that reads `w`'s format.
/// `h` is `"_h"` for the f16-partial-sum entries, else empty.
pub(crate) fn gemm_rows(w: &Lin, x: (&CuBuf, u64), y: &CuBuf, m: usize, accum: u32, h: &str, launch: &Launch) -> Result<()> {
    let (k, n, mu) = (w.k as u32, w.n as u32, m as u32);
    match &w.w {
        Repr::F16(wb) => launch("gemm_mm_f16", &[x, (wb, 0), (y, 0)], &[k, n, accum, mu], [blocks(w.n, 128), blocks(m, 128), 1], [256, 1, 1]),
        Repr::Q4L { w4, qa, qb } => launch(&format!("gemm_mm_q4l{h}"), &[x, (w4, 0), (y, 0), (qa, 0), (qb, 0)], &[k, n, accum, mu], [blocks(w.n, 128), blocks(m, 64), 1], [256, 1, 1]),
        Repr::Q6K(wb) => launch("gemm_mm_q6k", &[x, (wb, 0), (y, 0)], &[k, n, accum, mu], [blocks(w.n, 128), blocks(m, 64), 1], [256, 1, 1]),
        Repr::Q80(wb) => launch(&format!("gemm_mm_q8_0{h}"), &[x, (wb, 0), (y, 0)], &[k, n, accum, mu], [blocks(w.n, 128), blocks(m, 64), 1], [256, 1, 1]),
        Repr::Q5K(wb) => launch("gemm_mm_q5k", &[x, (wb, 0), (y, 0)], &[k, n, accum, mu], [blocks(w.n, 128), blocks(m, 64), 1], [256, 1, 1]),
        Repr::Iq4Xs(wb) => launch("gemm_mm_iq4xs", &[x, (wb, 0), (y, 0)], &[k, n, accum, mu], [blocks(w.n, 128), blocks(m, 64), 1], [256, 1, 1]),
        Repr::Iq4Nl(wb) => launch("gemm_mm_iq4nl", &[x, (wb, 0), (y, 0)], &[k, n, accum, mu], [blocks(w.n, 128), blocks(m, 64), 1], [256, 1, 1]),
        Repr::Multi(_) | Repr::Pq(_) | Repr::Nv4(_) => unreachable!("handled above"),
        // its rows have to be rotated and quantised first; only the video transformer does
        Repr::S8 { .. } => bail!("int8 by int8 weights have no kernel on this path"),
    }
}

/// Slot 0's recurrent state is that before position `base`, `rows` further rows are kept beside it;
/// `open`: they are a verify's, and the next position fed tells how many of them count.
#[derive(Clone, Copy)]
struct Kept { base: usize, rows: usize, open: bool }

/// The byte offset of the part of a kept verify that starts `floats` into each of its `m` rows,
/// parts lying one after the other.
fn sn_at(m: usize, floats: usize) -> u64 { 4 * (m * floats) as u64 }

/// 32-blocks a block and threads a block of the producers that quantise `m` rows: a few rows are
/// spread over more, smaller blocks.
fn producer_blocks(m: usize) -> (usize, u32) { if m > kernels::step::KEPT_ROWS { (256, 256) } else { (32, 128) } }

pub(crate) fn blocks(n: usize, b: usize) -> u32 {
    n.div_ceil(b).max(1) as u32
}

/// The largest prefill chunk taken wherever its buffers fit at all; a larger one also has to leave
/// a drafter its room.
const CHUNK_PLAIN: usize = 512;

/// Prefill chunks to try, best first: the one asked for, or for 0 what is fastest on the card
/// (2048 rows on Blackwell, whose many units a chunk of 512 leaves short of work, 1024 elsewhere)
/// and smaller ones for a card that has no room for it.
fn chunk_sizes(asked: usize, (major, _): (u32, u32)) -> Vec<usize> {
    if asked > 0 { return vec![asked.clamp(16, 4096)]; }
    let best = if major >= 12 { 2048 } else { 1024 };
    std::iter::successors(Some(best), |c| (*c > 128).then_some(c / 2)).collect()
}

/// Most splits of a short launch's keys in a model with planar weights.
const SPLITS: usize = 64;

/// Splits a cache of `context` rows needs at most, and the keys of each; `None` lets the keys per
/// split follow the keys in use ([`keys_per_split`]). Planar models are decoded fast enough for
/// the longest range, which a split walks in order, to matter.
fn split_plan(planar: bool, context: usize) -> (usize, Option<usize>) {
    if planar { (context.div_ceil(32).clamp(1, SPLITS), None) } else { (context.div_ceil(KSPLIT).max(1), Some(KSPLIT)) }
}

/// Keys per split for a row that sees `total` keys: the smallest doubling of 32 with which
/// `max_split` of them hold all. The kernels' `q35_keys_per_split` is the same rule.
pub(crate) fn keys_per_split(total: usize, max_split: usize) -> usize {
    let mut c = 32;
    while c * max_split < total { c *= 2; }
    c
}

/// Rows from `at` on, of `m` at cache row `base`, whose keys are split alike. How a row's keys are
/// split shows in its last bits, so it has to depend on that row alone, not on its company.
fn alike(base: usize, at: usize, m: usize, max_split: usize) -> usize {
    let c = keys_per_split(base + at + 1, max_split);
    (m - at).min((c * max_split).saturating_sub(base + at)).max(1)
}

/// The part of each `(first row, rows)` run of `d`-wide rows that lies in `chunk`, at
/// its row within the chunk.
fn given_inside<'a>(given: &[(usize, &'a [f32])], d: usize, chunk: std::ops::Range<usize>) -> Vec<(usize, &'a [f32])> {
    given.iter().filter_map(|&(at, x)| {
        let (lo, hi) = (at.max(chunk.start), (at + x.len() / d).min(chunk.end));
        (lo < hi).then(|| (lo - chunk.start, &x[(lo - at) * d..(hi - at) * d]))
    }).collect()
}

impl CudaSsm {
    /// Load with default options and the given context.
    pub fn load(g: &mut Gguf, context: usize) -> Result<CudaSsm> {
        Self::load_with(g, CudaSsmOpts { context, ..CudaSsmOpts::default() })
    }

    pub fn load_with(g: &mut Gguf, opts: CudaSsmOpts) -> Result<CudaSsm> {
        let arch = g.arch();
        ensure!(arch == "qwen35" || arch == "qwen35moe", "CudaSsm runs qwen35 (surya-2) and qwen35moe; got {arch}");
        let moe_spec = ojas_arch::MoeSpec::from_gguf(g, &arch, 0);
        ensure!(moe_spec.is_some() == (arch == "qwen35moe"), "{arch}: expert metadata {} the architecture", if moe_spec.is_some() { "does not fit" } else { "is missing for" });
        let mut gpu = CudaGpu::new(opts.ordinal)?;
        for fam in ["ops", "ssm", "gdn", "gemm_f16", "gemm_q", "pq", "pq_few", "step", "qwen35", "vision", "attn_bidir", "bert", "spec"].into_iter()
            .chain(if moe_spec.is_some() { vec!["dense", "pq_wide", "experts", "experts_prompt"] } else { vec![] }) {
            gpu.ensure_family(fam).with_context(|| format!("compiling CUDA family {fam}"))?;
        }
        let mu = |g: &Gguf, k: &str| g.meta_u32(&format!("{arch}.{k}")).unwrap_or(0) as usize;
        let d = mu(g, "embedding_length");
        // the multi-token-prediction head ships as the file's last block(s): not a layer of the trunk
        let n_layers = mu(g, "block_count") - g.meta_u32(&format!("{arch}.nextn_predict_layers")).unwrap_or(0) as usize;
        let n_head = mu(g, "attention.head_count");
        let n_kv = mu(g, "attention.head_count_kv");
        let hd = g.meta_u32(&format!("{arch}.attention.key_length")).unwrap_or(256) as usize;
        let ffn = mu(g, "feed_forward_length");
        let s_st = g.meta_u32(&format!("{arch}.ssm.state_size")).unwrap_or(128) as usize;
        let h_k = g.meta_u32(&format!("{arch}.ssm.group_count")).unwrap_or(16) as usize;
        let h_v = g.meta_u32(&format!("{arch}.ssm.time_step_rank")).unwrap_or(32) as usize;
        let d_inner = g.meta_u32(&format!("{arch}.ssm.inner_size")).unwrap_or(4096) as usize;
        let conv_k = g.meta_u32(&format!("{arch}.ssm.conv_kernel")).unwrap_or(4) as usize;
        let interval = g.meta_u32(&format!("{arch}.full_attention_interval")).unwrap_or(4) as usize;
        let n_rot = g.meta_u32(&format!("{arch}.rope.dimension_count")).unwrap_or(64) as usize;
        let rope_base = g.meta_f32(&format!("{arch}.rope.freq_base")).unwrap_or(1e6);
        let eps = g.meta_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let vocab = g.str_arr("tokenizer.ggml.tokens").map(|t| t.len()).unwrap_or(1).max(1);
        let head_v = d_inner / h_v.max(1);
        let conv_ch = 2 * h_k * s_st + d_inner;
        let mut mrope_sections = [0u32; 4];
        if let Some(a) = g.int_arr("qwen35.rope.dimension_sections") {
            for (i, v) in a.iter().take(4).enumerate() {
                mrope_sections[i] = (*v).max(0) as u32;
            }
        }
        // The kernels' fixed shapes.
        ensure!(hd == 256, "q35_attn is compiled for head_dim 256 (got {hd})");
        ensure!(s_st == 128, "deltanet_fused holds a 128-wide state column in registers (got {s_st})");
        ensure!(head_v % 32 == 0 && hd <= 512 && n_rot <= hd && n_rot % 2 == 0, "unsupported head geometry");
        ensure!(n_kv > 0 && n_head % n_kv == 0 && n_head / n_kv <= 32, "GQA group {}/{} must be at most 32", n_head, n_kv);
        ensure!(conv_k >= 2 && conv_k <= 9, "conv1d_prefill keeps <= 8 taps of state (K = {conv_k})");
        ensure!(d % 4 == 0 && (n_kv * hd) % 4 == 0, "f32x4 loads need 4-aligned rows");

        let nv4 = match std::env::var("OJAS_NVFP4") {
            Ok(dir) => {
                ensure!(gpu.properties()?.compute_capability == (12, 0), "NVFP4 weights need a card of compute capability 12.0");
                for f in ["nv4", "nv4_step"] { gpu.ensure_family(f).with_context(|| format!("compiling CUDA family {f}"))?; }
                Some(crate::nv4::Checkpoint::open(&dir, h_k, h_v, head_v)?)
            }
            Err(_) => None,
        };
        let t0 = std::time::Instant::now();
        let up_lin = |gpu: &CudaGpu, g: &mut Gguf, name: &str| -> Result<Lin> { Lin::load_planar(gpu, g, &[name.to_string()], nv4.as_ref()) };
        let up_f32 = |gpu: &CudaGpu, g: &mut Gguf, name: &str| -> Result<CuBuf> {
            gpu.upload_bytes(&f32_bytes(&read_f32_tensor(g, name)?))
        };
        let up_fused = |gpu: &CudaGpu, g: &mut Gguf, names: &[String]| -> Result<Lin> { Lin::load_planar(gpu, g, names, nv4.as_ref()) };
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let mixer = if (i + 1) % interval == 0 {
                Mixer::Attn {
                    wqkv: up_fused(&gpu, g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")])?,
                    q_norm: up_f32(&gpu, g, &p("attn_q_norm.weight"))?,
                    k_norm: up_f32(&gpu, g, &p("attn_k_norm.weight"))?,
                    wo: up_lin(&gpu, g, &p("attn_output.weight"))?,
                }
            } else {
                Mixer::Ssm {
                    win: up_fused(&gpu, g, &[p("attn_qkv.weight"), p("attn_gate.weight"), p("ssm_alpha.weight"), p("ssm_beta.weight")])?,
                    dt: up_f32(&gpu, g, &p("ssm_dt.bias"))?,
                    a: up_f32(&gpu, g, &p("ssm_a"))?,
                    conv_w: up_f32(&gpu, g, &p("ssm_conv1d.weight"))?,
                    norm: up_f32(&gpu, g, &p("ssm_norm.weight"))?,
                    wout: up_lin(&gpu, g, &p("ssm_out.weight"))?,
                }
            };
            let routed = moe_spec.as_ref().filter(|_| g.tensors.contains_key(&p("ffn_gate_exps.weight")));
            let (gate_up, down, moe) = match routed {
                Some(m) => {
                    let cfg = crate::experts::ExpertCfg { d, experts: m.experts, used: m.used, ffn: m.ffn, ffn_shared: m.ffn_shared,
                        router: if m.sigmoid { crate::experts::Router::Sigmoid } else { crate::experts::Router::Softmax }, norm: m.norm, scale: m.scale };
                    let e = crate::experts::ExpertLayer::load(&gpu, g, &format!("blk.{i}."), cfg).with_context(|| format!("blk.{i} experts: needs memory?"))?;
                    // nothing reads these where a layer has experts
                    let stand_in = |n: usize, k: usize| -> Result<Lin> { Ok(Lin { w: Repr::F16(gpu.alloc_bytes(16)?), n, k }) };
                    (stand_in(1, d)?, stand_in(d, 1)?, Some(e))
                }
                None => (up_fused(&gpu, g, &[p("ffn_gate.weight"), p("ffn_up.weight")])?, up_lin(&gpu, g, &p("ffn_down.weight"))?, None),
            };
            layers.push(Layer {
                attn_norm: up_f32(&gpu, g, &p("attn_norm.weight"))?,
                post_norm: up_f32(&gpu, g, &p("post_attention_norm.weight"))?,
                mixer,
                gate_up, down, moe,
            });
        }
        let output_norm = up_f32(&gpu, g, "output_norm.weight")?;
        // the checkpoint's own embedding and head instead of the GGUF's, to see what those change
        let own_ends = nv4.as_ref().filter(|_| std::env::var("OJAS_NVFP4_ENDS").is_ok_and(|v| v == "1"));
        let embd = {
            let info = g.tensors.get("token_embd.weight").context("missing token_embd.weight")?;
            ensure!(info.dims.first().copied() == Some(d as u64) && info.dims.get(1).copied() == Some(vocab as u64),
                "token_embd is {:?}, expected [{d}, {vocab}]", info.dims);
            if let Some(c) = own_ends {
                Embd::F16(c.half_rows(&gpu, "model.language_model.embed_tokens.weight", vocab, d)?)
            } else if info.ggml_type == 12 && d % 256 == 0 {
                Embd::Q4K(Tokens::load(&gpu, &g.read_tensor_raw("token_embd.weight")?.2)?)
            } else {
                Embd::F16(Lin::load_f16(&gpu, g, "token_embd.weight")?.w.f16_buf().expect("load_f16 holds f16"))
            }
        };
        let head = if let Some(c) = own_ends {
            Some(Lin { w: Repr::F16(c.half_rows(&gpu, "lm_head.weight", vocab, d)?), n: vocab, k: d })
        } else if g.tensors.contains_key("output.weight") { Some(up_lin(&gpu, g, "output.weight")?) } else { None };

        let fast = Self::fast(opts.gemm);
        let gemm = if opts.gemm == GemmMode::Auto { GemmMode::Split } else { opts.gemm };
        let mut opts = CudaSsmOpts { gemm, context: opts.context.max(16), slots: opts.slots.max(1), ..opts };
        let planar = layers.iter().any(|l| matches!(&l.mixer, Mixer::Ssm { wout: w, .. } | Mixer::Attn { wo: w, .. } if matches!(w.w, Repr::Pq(_) | Repr::Nv4(_))));
        let (max_split, ksplit) = split_plan(planar, opts.context);
        if opts.keys8 {
            ensure!(!layers.iter().any(|l| matches!(&l.mixer, Mixer::Ssm { wout: w, .. } | Mixer::Attn { wo: w, .. } if matches!(w.w, Repr::Nv4(_)))),
                "eight-bit keys are not ported to the NVFP4 attention step yet (use the default f16 keys with 4-bit weights)");
            ensure!(opts.gemm != GemmMode::Exact, "eight-bit keys and exact arithmetic exclude each other");
            gpu.ensure_family("keys8")?;
        }
        let key_row = key_row(&opts, n_kv * hd);
        // what a drafter, loaded next, takes and has to leave free
        let after = spec_wire::MTP_LEAVE_FREE + (1 << 30) + opts.context * (d + n_kv * hd) * 4;
        let mut sizes = chunk_sizes(opts.chunk, gpu.properties()?.compute_capability).into_iter().peekable();
        let st = loop {
            opts.chunk = sizes.next().expect("at least one chunk size");
            let st = Self::alloc_state(&gpu, &layers, &opts, d, n_head, n_kv, hd, conv_ch, conv_k, h_v, s_st, h_k, d_inner, ffn, vocab, max_split, key_row, head.as_ref())
                .and_then(|st| { gpu.sync()?; Ok(st) });
            if sizes.peek().is_none() { break st?; }
            match st {
                Ok(st) if opts.chunk <= CHUNK_PLAIN || gpu.mem_info()?.0 >= after => break st,
                // freed before the next size is tried
                other => { drop(other); gpu.sync()?; }
            }
        };
        let moe_room = match &moe_spec {
            Some(m) => {
                let rows = opts.chunk;
                let cfg = crate::experts::ExpertCfg { d, experts: m.experts, used: m.used, ffn: m.ffn, ffn_shared: m.ffn_shared,
                    router: if m.sigmoid { crate::experts::Router::Sigmoid } else { crate::experts::Router::Softmax }, norm: m.norm, scale: m.scale };
                Some(MoeRoom { xn: gpu.alloc_bytes(4 * rows * d)?, xh: gpu.alloc_bytes(2 * rows * d)?, es: crate::experts::ExpertScratch::alloc(&gpu, &cfg, rows)? })
            }
            None => None,
        };
        let steps = if gpu.records_steps() { Some(spec_wire::Steps::new(&mut gpu)?) } else { None };
        gpu.sync()?;
        tracing::info!(target: "cuda:qwen35",
            "loaded {n_layers} layers in {:.1}s | d={d} attn {n_head}/{n_kv} hd={hd} rot={n_rot} sections={mrope_sections:?} \
             | GDN S={s_st} Hk={h_k} Hv={h_v} d_inner={d_inner} | ctx={} chunk={} gemm={gemm:?}, planes {}",
            t0.elapsed().as_secs_f64(), opts.context, opts.chunk, if fast { "8-bit" } else { "16-bit" });
        let mut m = CudaSsm {
            gpu, opts, d, n_head, n_kv, hd, n_rot, s_st, h_k, h_v, d_inner, head_v, conv_ch, conv_k, ffn, vocab,
            rope_base, eps, mrope_sections, mrope_mode: 2, layers, output_norm, embd, head, max_split, ksplit, vit: None,
            st: RefCell::new(st),
            tracer: RefCell::new(None),
            graph: RefCell::new(None),
            steps,
            timing: RefCell::new(Timing::default()),
            profile: crate::KernelProfile::from_env(),
            snap: RefCell::new(None),
            snap_on: std::cell::Cell::new(false),
            one_pass: std::cell::Cell::new(false),
            four_bit: nv4.is_some(),
            fast,
            pending: std::cell::Cell::new(None),
            kept: std::cell::Cell::new(None),
            keep_on: std::cell::Cell::new(false),
            vstats: RefCell::new(VerifyStats::default()),
            mtp: None,
            dflash: None,
            wide: Default::default(),
            multi: None,
            cur_slot: Default::default(),
            span: Default::default(),
            pause: Default::default(),
            paused: Default::default(),
            keys: None,
            longest: Default::default(),
            moe_room,
        };
        m.mtp = if m.moe_room.is_some() { None } else { m.load_mtp(g, n_layers)? };
        if let Some(b) = m.mtp.take() {
            m.make_room_for(&b.weights())?;
            m.mtp = Some(b);
        }
        if m.st.get_mut().kc.iter().flatten().any(|b| b.reserve_of().is_some()) { m.keys = Some(RefCell::new(pages::KeyPages::new(m.opts.slots))); }
        m.multi = if m.moe_room.is_some() { None } else { m.load_multi()? };
        Ok(m)
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_state(gpu: &CudaGpu, layers: &[Layer], o: &CudaSsmOpts, d: usize, n_head: usize, n_kv: usize, hd: usize,
                   conv_ch: usize, conv_k: usize, h_v: usize, s_st: usize, h_k: usize, d_inner: usize, ffn: usize, vocab: usize,
                   max_split: usize, key_row: usize, head: Option<&Lin>) -> Result<State> {
        let f = |n: usize| gpu.alloc_bytes(n * 4);
        let c = o.chunk;
        let (qdim, kvdim) = (n_head * hd, n_kv * hd);
        let mut conv = Vec::new();
        let mut ssm = Vec::new();
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        for l in layers {
            match l.mixer {
                Mixer::Ssm { .. } => {
                    conv.push(Some(f(o.slots * (conv_k - 1) * conv_ch)?));
                    ssm.push(Some(pages::key_buffer(gpu, 4 * o.slots * h_v * s_st * s_st, o.slots)?));
                    kc.push(None);
                    vc.push(None);
                }
                Mixer::Attn { .. } => {
                    conv.push(None);
                    ssm.push(None);
                    kc.push(Some(pages::key_buffer(gpu, o.slots * o.context * key_row, o.slots)?));
                    vc.push(Some(pages::key_buffer(gpu, o.slots * o.context * key_row, o.slots)?));
                }
            }
        }
        let maxk = d.max(d_inner).max(qdim).max(ffn);
        let planar = layers.iter().all(Layer::planar) && head.is_none_or(Lin::planar);
        let (at, comb) = Parts::lay(c, [conv_ch, d_inner, h_v], [qdim, kvdim], ffn, !planar);
        let (mix, lo, xh, tmp) = Self::alloc_side(gpu, c, d, maxk, comb / (4 * c), planar)?;
        // planar products of a feed-forward go through `act_ffn`; `act` takes the others' chunks
        // and any product of up to 256 rows
        let narrow = c * d.max(d_inner).max(qdim);
        Ok(State {
            comb: gpu.alloc_bytes(comb)?,
            at, mix, lo, xh, tmp,
            conv, ssm, kc, vc,
            saved: Vec::new(),
            x: f(c * d)?,
            h: f(c * d)?,
            po: f(max_split * if o.slots > 1 { STEP_ROWS } else { SPLIT_MAX_M } * qdim)?,
            pml: f(max_split * if o.slots > 1 { STEP_ROWS } else { SPLIT_MAX_M } * n_head * 2)?,
            logits: f(vocab)?,
            amax: f(4)?,
            ids: f(c)?,
            mpos: f(c * 4)?,
            ctl: f(8)?,
            ctls: f(4 * o.slots)?,
            copytab: gpu.alloc_bytes(layers.len() * 2 * 24)?,
            act: crate::pq::PqAct::alloc_parts(gpu, narrow.max(c.min(256) * maxk), c * maxk)?,
            act_ffn: crate::pq::PqAct::alloc_parts(gpu, c * ffn.max(2 * d), c * maxk)?,
            cnt: gpu.upload_bytes(&vec![0u8; 4 * (kernels::step::KEPT_ROWS * n_kv).max(h_k).max(n_head)])?,
            rot: f(STEP_ROWS * 64)?,
            // with slots they come with the first rows, `CudaSsm::lone_rows`
            kept: if o.slots > 1 { Vec::new() } else { kept::lone(gpu, layers, h_v)? },
            coef: f((c / 16 + o.slots + 1) * h_v * kernels::gdn::COEF)?,
        })
    }

    /// The buffers only weights that are not planar go through: `mix`, `lo`, `xh`, and `tmp`, of
    /// which a draft model's context takes a few rows.
    fn alloc_side(gpu: &CudaGpu, c: usize, d: usize, maxk: usize, comb_w: usize, planar: bool) -> Result<(CuBuf, CuBuf, CuBuf, CuBuf)> {
        let n = |full: usize| if planar { 1 } else { full };
        Ok((gpu.alloc_bytes(n(4 * c * comb_w))?, gpu.alloc_bytes(n(4 * c * maxk))?, gpu.alloc_bytes(n(2 * c * maxk))?,
            gpu.alloc_bytes(4 * d * if planar { c.min(128) } else { c })?))
    }

    /// Room for a drafter's weights that are not planar, where the decoder's own all are.
    fn make_room_for(&mut self, w: &[&Lin]) -> Result<()> {
        let st = self.st.get_mut();
        if w.iter().all(|w| w.planar()) || st.xh.len() > 1 { return Ok(()); }
        let (c, d) = (self.opts.chunk, self.d);
        let (qdim, kvdim) = (self.n_head * self.hd, self.n_kv * self.hd);
        let maxk = (2 * d).max(self.d_inner).max(qdim).max(self.ffn);
        let (at, comb) = Parts::lay(c, [self.conv_ch, self.d_inner, self.h_v], [qdim, kvdim], self.ffn, true);
        let (mix, lo, xh, tmp) = Self::alloc_side(&self.gpu, c, d, maxk, comb / (4 * c), false)?;
        (st.mix, st.lo, st.xh, st.tmp, st.at, st.comb) = (mix, lo, xh, tmp, at, self.gpu.alloc_bytes(comb)?);
        self.forget_steps(); // recorded with the old buffers
        Ok(())
    }

    /// Record every step anew: what the recordings bind, or which launches they hold, has changed.
    pub(crate) fn forget_steps(&self) {
        *self.graph.borrow_mut() = None;
        if let Some(s) = &self.steps { s.forget(); }
        if let Some(mu) = &self.multi { mu.graphs.borrow_mut().clear(); }
    }

    /// Attach the vision tower from an mmproj GGUF (`general.architecture = clip`).
    pub fn attach_vit_gguf(&mut self, mm: &mut Gguf) -> Result<()> {
        let v = CudaVit::load(&self.gpu, mm)?;
        ensure!(v.proj_dim == self.d, "the mmproj projects to {} but the decoder is {}-wide", v.proj_dim, self.d);
        self.vit = Some(v);
        Ok(())
    }

    pub fn gpu(&self) -> &CudaGpu { &self.gpu }
    /// The per-kernel timer of this model's launches (off unless `OJAS_CUDA_PROFILE` is set).
    pub fn profile(&self) -> &crate::KernelProfile { &self.profile }
    /// Sequence slots this runner holds state for.
    pub fn slots(&self) -> usize { self.opts.slots }
    pub fn opts(&self) -> CudaSsmOpts { self.opts }
    pub fn vocab(&self) -> usize { self.vocab }
    pub fn mrope(&self) -> ([u32; 4], u32) { (self.mrope_sections, self.mrope_mode) }
    pub fn has_vit(&self) -> bool { self.vit.is_some() }
    /// Change the prefill matmul mode after load (the parity tests flip it).
    pub fn set_gemm(&mut self, m: GemmMode) {
        self.fast = Self::fast(m);
        self.opts.gemm = if m == GemmMode::Auto { GemmMode::Split } else { m };
    }

    fn fast(m: GemmMode) -> bool { matches!(m, GemmMode::Fast | GemmMode::Auto) }
    /// Which planar matmuls keep sixteen-bit activations in `GemmMode::Fast`, by layer and role
    /// (`win`, `wout`, `wqkv`, `wo`, `gate_up`, `down`).
    pub fn set_wide(&mut self, wide: &dyn Fn(usize, &str) -> bool) {
        for (i, ly) in self.layers.iter_mut().enumerate() {
            let set = |w: &mut Lin, role: &str| match &mut w.w {
                Repr::Pq(g) => for g in g { g.wide = wide(i, role); },
                _ => {}
            };
            match &mut ly.mixer {
                Mixer::Ssm { win, wout, .. } => { set(win, "win"); set(wout, "wout"); }
                Mixer::Attn { wqkv, wo, .. } => { set(wqkv, "wqkv"); set(wo, "wo"); }
            }
            set(&mut ly.gate_up, "gate_up");
            set(&mut ly.down, "down");
        }
    }
    pub fn set_vit_attn(&mut self, a: VitAttn) { self.opts.vit_attn = a; }

    // -------------------------------------------------------------- tracing

    pub fn trace_start(&self, cfg: TraceCfg) {
        *self.tracer.borrow_mut() = Some(Tracer { cfg, rows: Vec::new() });
    }

    pub fn trace_take(&self) -> Vec<TraceRow> {
        self.tracer.borrow_mut().take().map(|t| t.rows).unwrap_or_default()
    }

    // ------------------------------------------------------------ dispatch

    fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        if self.four_bit && kernels::overlapping() && kernels::nv4::waits(name) { self.gpu.overlap_next()?; }
        self.gpu.dispatch_profiled(&self.profile, name, bufs, consts, grid, block).with_context(|| format!("launching {name}"))
    }

    /// `x[m] = token_embd[ids[m]]` for `m` rows.
    fn embed(&self, st: &State, m: usize) -> Result<()> { self.embed_ids(st, (&st.ids, 0), m) }

    /// [`embed`](Self::embed) of ids held elsewhere on the device.
    fn embed_ids(&self, st: &State, ids: (&CuBuf, u64), m: usize) -> Result<()> {
        let d = self.d;
        let grid = [blocks(m * d, 256), 1, 1];
        match &self.embd {
            Embd::F16(t) => self.k("q35_embed_f16", &[(t, 0), ids, (&st.x, 0)], &[d as u32, m as u32], grid, [256, 1, 1]),
            Embd::Q4K(t) => self.k("q35_embed_q4k", &[ids, (&st.x, 0)], &[t.at as u32, (t.at >> 32) as u32, d as u32, m as u32], grid, [256, 1, 1]),
        }
    }

    /// `st.logits = head · st.h[0]`: the LM head (or the tied embedding) over one row.
    fn head_logits(&self, st: &State) -> Result<()> {
        let (d, vocab) = (self.d as u32, self.vocab as u32);
        match (&self.head, &self.embd) {
            (Some(h), _) => match &h.w {
                Repr::F16(w) => self.k("gemv_f16", &[(&st.h, 0), (w, 0), (&st.logits, 0)], &[d, vocab], [blocks(self.vocab, 8), 1, 1], [256, 1, 1]),
                _ => self.mm(st, (&st.h, 0), h, &st.logits, 1, false),
            },
            (None, Embd::F16(w)) => self.k("gemv_f16", &[(&st.h, 0), (w, 0), (&st.logits, 0)], &[d, vocab], [blocks(self.vocab, 8), 1, 1], [256, 1, 1]),
            (None, Embd::Q4K(_)) => bail!("a tied LM head over a Q4_K token table is not implemented"),
        }
    }

    /// `y[m, n] (+)= x[m, :] · W[n, :]` for `m` rows. `accum` adds into `y` (which must then be
    /// the `d`-wide residual; `tmp` stages the GEMV forms). An f16 weight takes the GEMV
    /// forms for a few rows and `GemmMode::Exact`; a quantized one always goes through its
    /// tensor-core GEMM, which rounds the activations to f16 (`Exact` has no quantized form).
    fn mm(&self, st: &State, x: (&CuBuf, u64), w: &Lin, y: &CuBuf, m: usize, accum: bool) -> Result<()> {
        if let Repr::Pq(groups) = &w.w {
            return crate::pq::matmul(groups, x, &st.act, (y, 0), m, w.n, accum, self.prec(groups, m),
                &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block));
        }
        if let Repr::Nv4(w4) = &w.w {
            return self.mm_nv4(st, w4, crate::nv4::Before::Plain(x), y, m, accum);
        }
        if let Repr::Multi(parts) = &w.w {
            ensure!(!accum, "a fused weight of mixed formats cannot accumulate");
            let mut off = 0u32;
            for part in parts {
                self.mm(st, x, part, &st.mix, m, false)?;
                let tot = (m * part.n) as u32;
                self.k("q35_scatter_cols", &[(&st.mix, 0), (y, 0)], &[tot, part.n as u32, w.n as u32, off], [blocks(m * part.n, 256), 1, 1], [256, 1, 1])?;
                off += part.n as u32;
            }
            return Ok(());
        }
        ensure!(m * w.k * 2 <= st.xh.len(), "{m} rows of {} activations, and no room for a weight that is not planar", w.k);
        let (k, n) = (w.k as u32, w.n as u32);
        let gemv_grid = [blocks(w.n, 8), 1, 1];
        let f16 = match &w.w { Repr::F16(b) => Some(b), _ => None };
        if let Some(wb) = f16.filter(|_| m <= 8 || self.opts.gemm == GemmMode::Exact) {
            let dst = if accum { &st.tmp } else { y };
            if accum {
                ensure!(m * w.n <= self.opts.chunk * self.d, "accumulating GEMV wider than the residual");
            }
            if m == 1 {
                self.k("gemv_f16", &[x, (wb, 0), (dst, 0)], &[k, n], gemv_grid, [256, 1, 1])?;
            } else {
                self.k("gemv_m_f16", &[x, (wb, 0), (dst, 0)], &[k, n, m as u32], gemv_grid, [256, 1, 1])?;
            }
            if accum {
                let t = (m * w.n) as u32;
                self.k("add_inplace", &[(y, 0), (&st.tmp, 0)], &[t], [blocks(m * w.n, 256), 1, 1], [256, 1, 1])?;
            }
            return Ok(());
        }
        // A short chunk, or a narrow N, is a few rows of N/128 blocks: split K across the
        // idle SMs instead, each slice adding into y.
        let nsplit = nsplit_for(m, w.k, w.n);
        // the one-pass mode takes the `_h` entries (f16 partial sums), the others every
        // product in f32
        let h = if self.opts.gemm == GemmMode::Fast { "_h" } else { "" };
        let gemm = |x: (&CuBuf, u64), accum: u32| -> Result<()> {
            let mu = m as u32;
            // one row (decode): a warp a row of W instead of a 64-row tensor-core tile
            if m == 1 && w.k % 32 == 0 && !matches!(w.w, Repr::F16(_) | Repr::Multi(_)) && std::env::var("OJAS_GEMV").map_or(true, |v| v != "0") {
                self.k("copy_f32_half", &[x, (&st.xh, 0)], &[k], [blocks(w.k, 256), 1, 1], [256, 1, 1])?;
                let xh = &st.xh;
                let grid = [blocks(w.n, 8), 1, 1];
                let consts = [k, n, accum];
                return match &w.w {
                    Repr::Q4L { w4, qa, qb } => self.k("gemv_q4l", &[(xh, 0), (w4, 0), (y, 0), (qa, 0), (qb, 0)], &consts, grid, [256, 1, 1]),
                    Repr::Q6K(wb) => self.k("gemv_q6k", &[(xh, 0), (wb, 0), (y, 0)], &consts, grid, [256, 1, 1]),
                    Repr::Q80(wb) => self.k("gemv_q8_0", &[(xh, 0), (wb, 0), (y, 0)], &consts, grid, [256, 1, 1]),
                    Repr::Q5K(wb) => self.k("gemv_q5k", &[(xh, 0), (wb, 0), (y, 0)], &consts, grid, [256, 1, 1]),
                    Repr::Iq4Xs(wb) => self.k("gemv_iq4xs", &[(xh, 0), (wb, 0), (y, 0)], &consts, grid, [256, 1, 1]),
                    Repr::Iq4Nl(wb) => self.k("gemv_iq4nl", &[(xh, 0), (wb, 0), (y, 0)], &consts, grid, [256, 1, 1]),
                    _ => unreachable!(),
                };
            }
            if nsplit > 1 {
                let grid = [blocks(w.n, 128), blocks(m, 64), nsplit as u32];
                let ns = nsplit as u32;
                if accum == 0 { self.gpu.zero_bytes(y, 0, m * w.n * 4)?; }
                if !matches!(w.w, Repr::F16(_)) {
                    let t = m * w.k;
                    self.k("copy_f32_half", &[x, (&st.xh, 0)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
                }
                let xh = &st.xh;
                return match &w.w {
                    Repr::F16(wb) => self.k("gemm_mm_f16_sk", &[x, (wb, 0), (y, 0)], &[k, n, mu, ns], grid, [256, 1, 1]),
                    Repr::Q4L { w4, qa, qb } => self.k(&format!("gemm_mm_q4l_sk{h}"), &[(xh, 0), (w4, 0), (y, 0), (qa, 0), (qb, 0)], &[k, n, mu, ns], grid, [256, 1, 1]),
                    Repr::Q6K(wb) => self.k("gemm_mm_q6k_sk", &[(xh, 0), (wb, 0), (y, 0)], &[k, n, mu, ns], grid, [256, 1, 1]),
                    Repr::Q80(wb) => self.k(&format!("gemm_mm_q8_0_sk{h}"), &[(xh, 0), (wb, 0), (y, 0)], &[k, n, mu, ns], grid, [256, 1, 1]),
                    Repr::Q5K(wb) => self.k("gemm_mm_q5k_sk", &[(xh, 0), (wb, 0), (y, 0)], &[k, n, mu, ns], grid, [256, 1, 1]),
                    Repr::Iq4Xs(wb) => self.k("gemm_mm_iq4xs_sk", &[(xh, 0), (wb, 0), (y, 0)], &[k, n, mu, ns], grid, [256, 1, 1]),
                    Repr::Iq4Nl(wb) => self.k("gemm_mm_iq4nl_sk", &[(xh, 0), (wb, 0), (y, 0)], &[k, n, mu, ns], grid, [256, 1, 1]),
                    Repr::Multi(_) | Repr::Pq(_) | Repr::Nv4(_) => unreachable!("handled above"),
                    Repr::S8 { .. } => bail!("int8 by int8 weights have no kernel on this path"),
                };
            }
            gemm_rows(w, x, y, m, accum, h, &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block))
        };
        gemm(x, accum as u32)?;
        // One row (decode) takes the GEMV with f16 activations in every mode: a second
        // pass over the weights for the low half of the activations would read them twice.
        if self.opts.gemm == GemmMode::Split && m > 1 && !self.one_pass.get() {
            let tot = m * w.k;
            self.k("q35_split_lo", &[x, (&st.lo, 0)], &[tot as u32], [blocks(tot, 256), 1, 1], [256, 1, 1])?;
            gemm((&st.lo, 0), 1)?;
        }
        Ok(())
    }

    /// Rows up to which a planar matmul is the form whose bits do not depend on their number.
    fn few_rows(&self) -> usize { if self.stepping_slots() { self.plain_rows() } else if self.wide.get() { crate::pq::WIDE_ROWS } else { crate::pq::GEMV_ROWS } }

    /// How `m` rows of activations are held for a planar weight.
    fn prec(&self, g: &[crate::pq::PqGroup], m: usize) -> crate::pq::PqPrec {
        if m > self.few_rows() && self.fast && !g[0].wide { crate::pq::PqPrec::Int8 } else { crate::pq::PqPrec::Int16 }
    }

    /// The planar groups of `w`, whose activations the kernel before the matmul can quantise
    /// itself, with that kernel's name for `m` rows.
    fn fused<'a>(&self, w: &'a Lin, m: usize, producer: &str) -> Option<(&'a [crate::pq::PqGroup], String)> {
        let Repr::Pq(g) = &w.w else { return None };
        let planes = if self.prec(g, m) == crate::pq::PqPrec::Int8 { 1 } else { 2 };
        Some((g, format!("pq_{producer}_quant{planes}")))
    }

    /// `y (+)= act . w`, of activations a fused producer has quantised.
    fn mm_act(&self, st: &State, g: &[crate::pq::PqGroup], w: &Lin, y: &CuBuf, m: usize, accum: bool) -> Result<()> {
        crate::pq::matmul_act(g, &st.act, (y, 0), m, w.n, accum, self.prec(g, m),
            &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block))
    }

    /// `y (+)= before . w` with an NVFP4 weight, the step before it done on the way.
    fn mm_nv4(&self, st: &State, w: &crate::nv4::Nv4, before: crate::nv4::Before, y: &CuBuf, m: usize, accum: bool) -> Result<()> { self.mm_nv4_to(st, w, before, y, m, accum, false) }

    /// [`mm_nv4`](Self::mm_nv4), the rows in f16 if `half`.
    #[allow(clippy::too_many_arguments)]
    fn mm_nv4_to(&self, st: &State, w: &crate::nv4::Nv4, before: crate::nv4::Before, y: &CuBuf, m: usize, accum: bool, half: bool) -> Result<()> {
        // the wide rows of a feed-forward have a buffer of their own; `act` is for the others
        let act = if matches!(before, crate::nv4::Before::Swiglu { .. }) { &st.act_ffn } else { &st.act };
        let room = crate::nv4::Room { codes: &act.hi, scales: &act.meta };
        crate::nv4::matmul_few(w, before, &room, ((y, 0), w.n), m, accum, half, self.few_rows().max(crate::nv4::FEW_ROWS), crate::nv4::long(self.longest.get().unwrap_or(m)), &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block))
    }

    /// `y = rmsnorm(st.x) . w`.
    fn norm_mm(&self, st: &State, norm: &CuBuf, w: &Lin, y: &CuBuf, m: usize) -> Result<()> {
        self.read_ahead(w, spec_wire::Gap::One, m)?;
        if let Some((g, name)) = self.fused(w, m, "rmsnorm") {
            // the row's threads are whole warps, with every thread's values within the row
            let few = m <= self.few_rows() && self.d % 256 == 0 && self.d <= 8192;
            let (name, threads) = if few { ("step_norm_quant", self.d as u32 / 8) } else { (&name[..], 256) };
            self.k(name, &[(&st.x, 0), (norm, 0), (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)],
                   &[self.d as u32, self.eps.to_bits()], [m as u32, 1, 1], [threads, 1, 1])?;
            return self.mm_act(st, g, w, y, m, false);
        }
        if let Repr::Nv4(w4) = &w.w {
            return self.mm_nv4(st, w4, crate::nv4::Before::Norm { x: &st.x, w: norm, eps: self.eps }, y, m, false);
        }
        self.rmsnorm(&st.x, 0, norm, &st.h, 0, m)?;
        self.mm(st, (&st.h, 0), w, y, m, false)
    }

    /// `st.x += (answers * sigmoid(gate)) . wo`, the gates being half of the `qf` rows.
    fn gate_mm(&self, st: &State, qf: (&CuBuf, u64), wo: &Lin, m: usize) -> Result<()> {
        let (qdim, mu) = (self.n_head * self.hd, m as u32);
        if let Some((g, name)) = self.fused(wo, m, "gate") {
            let (per, threads) = producer_blocks(m);
            self.k(&name, &[(&st.comb, st.at.att), qf, (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)],
                   &[self.hd as u32, qdim as u32, mu], [blocks(m * qdim / 32, per), 1, 1], [threads, 1, 1])?;
            return self.mm_act(st, g, wo, &st.x, m, true);
        }
        if let Repr::Nv4(w4) = &wo.w {
            return self.mm_nv4(st, w4, crate::nv4::Before::Gate { x: (&st.comb, st.at.att), qf, stride: 2 * qdim, head: self.hd }, &st.x, m, true);
        }
        self.k("gate_mul_sigmoid", &[(&st.comb, st.at.att), qf], &[self.hd as u32, qdim as u32, mu], [blocks(m * qdim, 256), 1, 1], [256, 1, 1])?;
        self.mm(st, (&st.comb, st.at.att), wo, &st.x, m, true)
    }

    /// `st.x += swiglu(st.comb) . down`, through `act_ffn`, which alone is as wide as a chunk's gated rows.
    fn swiglu_mm(&self, st: &State, down: &Lin, m: usize) -> Result<()> {
        let (t, mu) = (m * self.ffn, m as u32);
        self.read_ahead(down, spec_wire::Gap::One, m)?;
        if let Some((g, name)) = self.fused(down, m, "swiglu") {
            let (per, threads) = producer_blocks(m);
            let act = &st.act_ffn;
            self.k(&name, &[(&st.comb, 0), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[self.ffn as u32, mu], [blocks(t / 32, per), 1, 1], [threads, 1, 1])?;
            return crate::pq::matmul_act(g, act, (&st.x, 0), m, down.n, true, self.prec(g, m), &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block));
        }
        if let Repr::Nv4(w4) = &down.w {
            return self.mm_nv4(st, w4, crate::nv4::Before::Swiglu { x: &st.comb, half: false }, &st.x, m, true);
        }
        self.k("q35_swiglu_rows", &[(&st.comb, 0), (&st.comb, st.at.g)], &[self.ffn as u32, mu], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        self.mm(st, (&st.comb, st.at.g), down, &st.x, m, true)
    }

    fn rmsnorm(&self, x: &CuBuf, xoff: u64, w: &CuBuf, out: &CuBuf, ooff: u64, m: usize) -> Result<()> {
        self.k("rmsnorm_m", &[(x, xoff), (w, 0), (out, ooff)], &[self.d as u32, self.eps.to_bits()], [m as u32, 1, 1], [256, 1, 1])
    }

    // --------------------------------------------------------------- state

    /// Bytes of one slot's region of a layer's conv state, SSM state and KV cache.
    fn slot_bytes(&self) -> (usize, usize, usize) {
        ((self.conv_k - 1) * self.conv_ch * 4, self.h_v * self.s_st * self.s_st * 4, self.opts.context * self.key_row())
    }

    /// Bytes per K/V cache element: f16, or f32 in the exact mode (no rounding anywhere).
    fn kv_elem(&self) -> usize { if self.opts.gemm == GemmMode::Exact { 4 } else { 2 } }

    /// Bytes of a cache row of a draft model with `kvdim` keys a row.
    fn draft_row(&self, kvdim: usize) -> usize { key_row(&self.opts, kvdim) }

    /// Bytes of a layer's keys, or values, of one cache row.
    fn key_row(&self) -> usize { key_row(&self.opts, self.n_kv * self.hd) }

    /// The kernel that puts a chunk's keys and values into the cache.
    fn prep_kernel(&self) -> &'static str { if self.opts.keys8 { "q35_qk_prep_k8" } else if self.kv_elem() == 2 { "q35_qk_prep_h" } else { "q35_qk_prep" } }

    /// Zero every slot's recurrent state (fresh sequences). KV rows need no clearing:
    /// attention only ever reads rows it has written in this sequence.
    pub fn reset(&self) {
        self.forget_paused();
        self.forget_kept(None);
        self.pending.set(None);
        self.kept.set(None);
        let st = &mut *self.st.borrow_mut();
        let saved = st.saved.iter_mut().flatten().flat_map(|(c, s)| [c, s]);
        for b in st.conv.iter_mut().flatten().chain(saved) {
            let len = b.len();
            self.gpu.clear(b, 0..len).expect("cuda memset");
        }
        for slot in 0..self.opts.slots { self.clear_state(st, slot).expect("cuda memset"); }
    }

    /// Zero one slot's recurrent state.
    pub fn reset_slot(&self, slot: usize) {
        assert!(slot < self.opts.slots, "slot {slot} of {}", self.opts.slots);
        if slot == 0 { self.pending.set(None); self.kept.set(None); }
        self.forget_kept(Some(slot));
        self.drop_paused(slot);
        let cb = self.slot_bytes().0;
        let st = &mut *self.st.borrow_mut();
        for b in st.conv.iter_mut().flatten() { self.gpu.clear(b, slot * cb..(slot + 1) * cb).expect("cuda memset"); }
        self.clear_state(st, slot).expect("cuda memset");
    }

    /// Keep slot 0's recurrent state as the saved state: a device-side copy, into buffers made
    /// for the first one, so the state (50 MB for a 4B model) never crosses to
    /// the host. An error while a verify is unsettled: which of its rows count is not known here.
    pub fn save_state(&self) -> Result<()> {
        self.finish_paused()?;
        ensure!(self.settled(), "save_state: the last verify's accepted rows are not settled yet");
        self.grow(0, 1)?;
        let st = &mut *self.st.borrow_mut();
        self.settle_all(st)?;
        if st.saved.is_empty() {
            let (cb, sb, _) = self.slot_bytes();
            st.saved = st.ssm.iter().map(|s| Ok(match s {
                Some(_) => Some((self.gpu.alloc_bytes(cb)?, self.gpu.alloc_bytes(sb)?)),
                None => None,
            })).collect::<Result<_>>()?;
        }
        self.copy_slots(st, 0, self.opts.slots, 0)
    }

    /// Restore slot 0's recurrent state from the saved one: that of a fresh sequence if none was.
    pub fn restore_state(&self) -> Result<()> {
        self.kept.set(None);
        self.forget_kept(Some(0));
        self.pending.set(None); // the rows of an unsettled verify are gone with the state
        if self.st.borrow().saved.is_empty() {
            self.reset_slot(0);
            return Ok(());
        }
        self.grow(0, 1)?;
        let st = &mut *self.st.borrow_mut();
        self.copy_slots(st, self.opts.slots, 0, 0)
    }

    /// Copy slot `from`'s recurrent state and its first `rows` cache rows into slot `to`.
    pub fn copy_slot_prefix(&self, from: usize, to: usize, rows: usize) -> Result<()> {
        ensure!(from < self.opts.slots && to < self.opts.slots && rows <= self.opts.context, "copy_slot_prefix: slot or rows out of range");
        if from == to { return Ok(()); }
        self.finish_paused()?;
        ensure!(!self.slot_open(from) && (from != 0 || self.settled()), "copy_slot_prefix: the last verify's accepted rows are not settled yet");
        if to == 0 { self.pending.set(None); self.kept.set(None); }
        self.forget_kept(Some(to));
        self.grow(from, rows)?;
        self.grow(to, rows)?;
        let st = &mut *self.st.borrow_mut();
        if from == 0 { self.settle_all(st)?; } else { self.settle_slot(st, from, usize::MAX)?; }
        let kv_rows = rows * self.key_row();
        self.copy_slots(st, from, to, kv_rows)
    }

    /// Every SSM layer's conv and SSM state, slot `from` to slot `to` (slot `slots` is the
    /// saved state), and `kv_bytes` of each attention layer's K and V rows. One launch
    /// over a table of regions (a 4B model has 64), stream-ordered like the kernels that
    /// read the state.
    fn copy_slots(&self, st: &mut State, from: usize, to: usize, kv_bytes: usize) -> Result<()> {
        let (cb, sb, kb) = self.slot_bytes();
        let mut tab: Vec<u64> = Vec::with_capacity(self.layers.len() * 6);
        let mut longest = 0;
        let mut add = |b: &CuBuf, saved: Option<&CuBuf>, region: usize, bytes: usize| {
            if bytes == 0 { return; }
            let at = |slot: usize| match saved.filter(|_| slot == self.opts.slots) {
                Some(s) => self.gpu.device_ptr(s),
                None => self.gpu.device_ptr(b) + (slot * region) as u64,
            };
            tab.extend([at(to), at(from), (bytes / 4) as u64]);
            longest = longest.max(bytes / 4);
        };
        for l in 0..self.layers.len() {
            match (&st.conv[l], &st.ssm[l], &st.kc[l], &st.vc[l]) {
                (Some(c), Some(s), _, _) => {
                    let saved = st.saved.get(l).and_then(Option::as_ref);
                    add(c, saved.map(|v| &v.0), cb, cb);
                    add(s, saved.map(|v| &v.1), sb, sb);
                }
                (_, _, Some(kc), Some(vc)) => { add(kc, None, kb, kv_bytes); add(vc, None, kb, kv_bytes); }
                _ => unreachable!("a layer has either a recurrent state or a KV cache"),
            }
        }
        if tab.is_empty() { return Ok(()); }
        let bytes: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.gpu.write_bytes(&mut st.copytab, 0, &bytes)?;
        let grid_x = blocks(longest, 256).min(256);
        self.k("copy_regions", &[(&st.copytab, 0)], &[], [grid_x, (tab.len() / 3) as u32, 1], [256, 1, 1])
    }

    /// The merged token grid `(columns, rows)` an image of this size encodes to.
    pub fn vision_grid(&self, width: usize, height: usize) -> Option<(usize, usize)> {
        let v = self.vit.as_ref()?;
        Some((width / v.patch / v.merge, height / v.patch / v.merge))
    }

    /// The vision tower's patch side and spatial merge.
    pub fn vision_patch_merge(&self) -> Option<(usize, usize)> { self.vit.as_ref().map(|v| (v.patch, v.merge)) }

    /// Wall time spent in decoder forwards and vision encodes so far, seconds.
    pub fn gpu_seconds(&self) -> f64 {
        let t = self.timing.borrow();
        t.prefill_s + t.decode_s + t.vit_s
    }

    /// Prefill several prompts at once, each in its own slot, and return the final hidden
    /// state (after `output_norm`) of each prompt's `read` rows (ascending prompt indices
    /// inside its span). Every pass holds rows of as many prompts as fit in a chunk, one
    /// segment each ([`CudaSsm::forward_segments`]), so the weights are read once for all
    /// of them. Rows a prompt gives as embeddings enter the residual stream directly; rows
    /// with explicit rotary coordinates are roped at those rather than at their cache row.
    pub fn prefill_hidden_slots(&self, jobs: &[ojas_decision::SlotPrefill]) -> Result<Vec<Vec<Vec<f32>>>> {
        ensure!(jobs.len() <= self.opts.slots && jobs.iter().enumerate().all(|(i, j)| jobs[..i].iter().all(|k| k.slot != j.slot)),
            "prefill_hidden_slots: one slot per prompt, at most {} slots", self.opts.slots);
        for j in jobs {
            ensure!(j.slot < self.opts.slots && j.span.end <= j.prompt.ids.len() && j.span.end <= self.opts.context
                && j.prompt.positions.is_none_or(|p| p.len() == j.prompt.ids.len()),
                "prefill_hidden_slots: the span or the positions do not fit the prompt or the context");
            ensure!(j.read.windows(2).all(|w| w[0] < w[1]) && j.read.iter().all(|r| j.span.contains(r)),
                "prefill_hidden_slots: rows to read must be ascending and inside the span");
        }
        let d = self.d;
        let chunk = self.opts.chunk;
        let positioned = jobs.iter().any(|j| j.prompt.positions.is_some());
        let t0 = std::time::Instant::now();
        let mut next: Vec<usize> = jobs.iter().map(|j| j.span.start).collect();
        let mut out: Vec<Vec<Vec<f32>>> = jobs.iter().map(|j| Vec::with_capacity(j.read.len())).collect();
        let mut total_rows = 0;
        loop {
            let (mut tokens, mut segments, mut given, mut positions) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sizes: Vec<usize> = Vec::new();
            for (i, j) in jobs.iter().enumerate() {
                let room = chunk - tokens.len();
                if next[i] == j.span.end || room == 0 { continue; }
                let mut take = (j.span.end - next[i]).min(room);
                if self.four_bit && self.multi.is_some() {
                    // the chunk it has alone, beside those that leave it its bits
                    take = (j.span.end - next[i]).min(chunk);
                    sizes.push(take);
                    if sizes.len() > 1 && !self.joins_steps(&sizes) && !self.shares_pass(&sizes) { sizes.pop(); continue; }
                }
                let (from, r0) = (next[i], tokens.len());
                tokens.extend_from_slice(&j.prompt.ids[from..from + take]);
                for p in from..from + take {
                    positions.push(j.prompt.positions.map_or([p as u32, p as u32, p as u32, 0], |pos| pos[p]));
                }
                for &(first, rows) in j.prompt.embedded {
                    let (lo, hi) = (first.max(from), (first + rows.len() / d).min(from + take));
                    if lo < hi { given.push((r0 + lo - from, &rows[(lo - first) * d..(hi - first) * d])); }
                }
                segments.push((i, r0..r0 + take, j.slot, from));
                next[i] += take;
            }
            if tokens.is_empty() { break; }
            total_rows += tokens.len();
            let reads: Vec<usize> = segments.iter().flat_map(|(i, rows, _, base)| {
                jobs[*i].read.iter().filter(move |&&r| (*base..*base + rows.len()).contains(&r)).map(move |&r| rows.start + r - base)
            }).collect();
            let segs: Vec<(std::ops::Range<usize>, usize, usize)> = segments.iter().map(|(_, rows, slot, base)| (rows.clone(), *slot, *base)).collect();
            let hidden = self.forward_segments(&tokens, &given, positioned.then_some(positions.as_slice()), &segs, &reads)?;
            let mut h = hidden.into_iter();
            for (i, rows, _, base) in &segments {
                for _ in jobs[*i].read.iter().filter(|&&r| (*base..*base + rows.len()).contains(&r)) {
                    out[*i].push(h.next().expect("one hidden row per read"));
                }
            }
        }
        let mut tm = self.timing.borrow_mut();
        tm.prefill_s += t0.elapsed().as_secs_f64();
        tm.prefill_rows += total_rows;
        drop(tm);
        self.profile.report(&self.gpu, &format!("prefill_hidden_slots, {total_rows} rows in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3));
        Ok(out)
    }

    /// The post-`output_norm` hidden state of the last of `ids`, prefilled as a fresh
    /// sequence in slot 0: what a decoder trained as an embedder pools. No logits are made.
    pub fn last_hidden(&self, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "last_hidden: empty token sequence");
        self.reset_slot(0);
        let prompt = ojas_decision::PromptRows { ids, embedded: &[], positions: None };
        let read = [ids.len() - 1];
        let job = ojas_decision::SlotPrefill { prompt: &prompt, span: 0..ids.len(), slot: 0, read: &read };
        let mut rows = self.prefill_hidden_slots(&[job])?;
        rows.pop().and_then(|mut r| r.pop()).context("the prefill returned no hidden row")
    }

    /// One chunk of several sequences: `tokens` tile the chunk's rows, `segs` are
    /// `(rows, slot, base)` runs of one sequence each, `given` are rows written as
    /// embeddings instead of gathered, `pos3` the rotary coordinate of every row. Returns
    /// the post-`output_norm` hidden state of the chunk rows `reads` names.
    fn forward_segments(&self, tokens: &[u32], given: &[(usize, &[f32])], pos3: Option<&[[u32; 4]]>,
                        segs: &[(std::ops::Range<usize>, usize, usize)], reads: &[usize]) -> Result<Vec<Vec<f32>>> {
        let (d, m) = (self.d, tokens.len());
        ensure!(m > 0 && m <= self.opts.chunk && segs.len() <= self.opts.slots, "forward_segments: chunk of {m} rows, {} segments", segs.len());
        ensure!(tokens.iter().all(|&t| (t as usize) < self.vocab), "forward_segments: a token id is outside the {}-token vocabulary", self.vocab);
        self.finish_paused()?;
        if let Some((_, _, base)) = segs.iter().find(|s| s.1 == 0) { self.settle(*base)?; }
        for (rows, slot, base) in segs {
            self.settle_slot(&mut self.st.borrow_mut(), *slot, *base)?;
            self.grow(*slot, base + rows.len())?;
        }
        let st = &mut *self.st.borrow_mut();
        let (p4, mode): (Vec<u32>, u32) = match pos3 {
            Some(p) => (p.iter().flat_map(|v| v.iter().copied()).collect(), self.mrope_mode),
            None => (segs.iter().flat_map(|(rows, _, base)| (0..rows.len()).flat_map(move |i| { let p = (base + i) as u32; [p, p, p, 0] })).collect(), 0),
        };
        self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&p4))?;
        let ctls: Vec<u32> = segs.iter().flat_map(|(rows, slot, base)| [*base as u32, (base + rows.len()) as u32, *slot as u32, rows.start as u32]).collect();
        self.gpu.write_bytes(&mut st.ctls, 0, &u32s_bytes(&ctls))?;
        self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(tokens))?;
        self.embed(st, m)?;
        for &(row, rows) in given {
            self.gpu.write_bytes(&mut st.x, row * d * 4, &f32_bytes(rows))?;
        }
        let st: &State = st;
        let seg_list: Vec<Seg> = segs.iter().enumerate()
            .map(|(i, (rows, slot, base))| Seg { rows: rows.clone(), slot: *slot, base: *base, ctl: (&st.ctls, 16 * i as u64) }).collect();
        if segs.len() > 1 && self.joins_steps(&segs.iter().map(|s| s.0.len()).collect::<Vec<_>>()) {
            self.run_joined(st, m, mode, segs)?;
        } else {
            self.run_layers(st, m, mode, false, &seg_list, &mut |_| Ok(()))?;
        }
        let mut out = Vec::with_capacity(reads.len());
        if let (Some(&lo), Some(&hi)) = (reads.iter().min(), reads.iter().max()) {
            // the rows between the first and the last read come along, in one copy
            self.rmsnorm(&st.x, 0, &self.output_norm, &st.h, 0, m)?;
            let mut b = vec![0u8; (hi + 1 - lo) * d * 4];
            self.gpu.read_bytes(&st.h, lo * d * 4, &mut b)?;
            for &r in reads { out.push(bytes_f32(&b[(r - lo) * d * 4..(r + 1 - lo) * d * 4])); }
        }
        self.gpu.sync()?;
        Ok(out)
    }

    // ------------------------------------------------------------- forward

    /// Forward `n` rows (ids or injected residual rows) at cache rows `base..base+n`, in
    /// internal chunks. `given` are `(first row, rows)` runs that replace the gathered
    /// embedding of id rows. `pos3 = None` ropes from the scalar cache row. Returns the last
    /// row's logits when asked.
    #[allow(clippy::too_many_arguments)]
    fn forward(&self, ids: Option<&[u32]>, rows: Option<&[f32]>, given: &[(usize, &[f32])], n: usize,
               pos3: Option<&[[u32; 4]]>, base: usize, want: Want) -> Result<Option<Vec<f32>>> {
        ensure!(base + n <= self.opts.context,
            "rows {base}..{} exceed the CUDA context of {} (raise -c)", base + n, self.opts.context);
        self.finish_paused()?;
        match self.cur_slot.get() {
            0 => {
                self.settle(base)?;
                self.follow_alone(base)?;
            }
            slot => {
                self.settle_slot(&mut self.st.borrow_mut(), slot, base)?;
                self.follow_release()?;
            }
        }
        let t0 = std::time::Instant::now();
        let mut out = None;
        let c = self.opts.chunk;
        let mut c0 = 0;
        while c0 < n {
            if n > 1 && STREAM_CANCEL.load(Ordering::Relaxed) {
                return Ok(None);
            }
            self.finish_paused()?;
            let c1 = (c0 + c).min(n);
            let inside = given_inside(given, self.d, c0..c1);
            let r = self.forward_chunk(
                ids.map(|v| &v[c0..c1]),
                rows.map(|v| &v[c0 * self.d..c1 * self.d]),
                &inside,
                c1 - c0,
                pos3.map(|p| &p[c0..c1]),
                base + c0,
                if c1 == n { want } else { Want::Nothing },
            )?;
            if c1 == n {
                out = r;
            }
            c0 = c1;
        }
        let dt = t0.elapsed().as_secs_f64();
        let mut tm = self.timing.borrow_mut();
        if n == 1 && ids.is_some() {
            tm.decode_s += dt;
            tm.decode_tokens += 1;
        } else {
            tm.prefill_s += dt;
            tm.prefill_rows += n;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(&self, ids: Option<&[u32]>, rows: Option<&[f32]>, given: &[(usize, &[f32])], m: usize,
                     pos3: Option<&[[u32; 4]]>, base: usize, want: Want) -> Result<Option<Vec<f32>>> {
        let (d, slot) = (self.d, self.cur_slot.get());
        self.grow(slot, base + m)?;
        let st = &mut *self.st.borrow_mut();
        // positions: (t,h,w,e) per row; mode 0 (plain partial rope from t) without coordinates
        let (p4, mode): (Vec<u32>, u32) = match pos3 {
            Some(p) => (p.iter().flat_map(|v| v.iter().copied()).collect(), self.mrope_mode),
            None => ((0..m).flat_map(|i| { let p = (base + i) as u32; [p, p, p, 0] }).collect(), 0),
        };
        self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&p4))?;
        self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&[base as u32, (base + m) as u32, slot as u32, 0]))?;
        match (ids, rows) {
            (Some(ids), _) => {
                self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(ids))?;
                self.embed(st, m)?;
                for &(row, x) in given {
                    self.gpu.write_bytes(&mut st.x, row * d * 4, &f32_bytes(x))?;
                }
            }
            (None, Some(x)) => self.gpu.write_bytes(&mut st.x, 0, &f32_bytes(x))?,
            _ => bail!("forward_chunk needs ids or rows"),
        }
        // which rows the tracer wants
        let (traced, t_hidden, t_logits): (Vec<usize>, bool, bool) = match &*self.tracer.borrow() {
            Some(t) => (
                (0..m).filter(|&i| t.cfg.rows.as_ref().is_none_or(|r| r.contains(&(base + i)))).collect(),
                t.cfg.hidden,
                t.cfg.logits,
            ),
            None => (Vec::new(), false, false),
        };
        let mut hid: Vec<Vec<Vec<f32>>> = vec![Vec::new(); traced.len()];
        let read_rows = |buf: &CuBuf, hid: &mut Vec<Vec<Vec<f32>>>| -> Result<()> {
            for (j, &r) in traced.iter().enumerate() {
                let mut b = vec![0u8; d * 4];
                self.gpu.read_bytes(buf, r * d * 4, &mut b)?;
                hid[j].push(bytes_f32(&b));
            }
            Ok(())
        };
        if t_hidden {
            read_rows(&st.x, &mut hid)?;
        }

        let st: &State = st;
        if self.pause.get() && want == Want::Nothing && traced.is_empty() && m > self.few_rows() {
            return self.run_paused(st, slots::Paused { parts: vec![slots::Part { rows: 0..m, slot, base }], m, mode, next: 0, ids: ids.map(<[u32]>::to_vec) }).map(|_| None);
        }
        let one = [Seg { rows: 0..m, slot, base, ctl: (&st.ctl, 0) }];
        self.run_layers(st, m, mode, false, &one, &mut |_l| if t_hidden { read_rows(&st.x, &mut hid) } else { Ok(()) })?;
        if slot == 0 { self.mtp_capture(st, base, m, ids)?; } else {
            if let Some(ids) = ids { self.note_text(slot, base, ids); }
            self.follow_chunk(st, slot, base, m)?;
        }

        // final norm + head for the rows that need it (the last row, and traced rows)
        let head_row = |r: usize| -> Result<()> {
            self.rmsnorm(&st.x, (r * d * 4) as u64, &self.output_norm, &st.h, 0, 1)?;
            self.head_logits(st)
        };
        let read_logits = || -> Result<Vec<f32>> {
            let mut b = vec![0u8; self.vocab * 4];
            self.gpu.read_bytes(&st.logits, 0, &mut b)?;
            Ok(bytes_f32(&b))
        };
        if !traced.is_empty() {
            let mut lg = Vec::with_capacity(traced.len());
            for (j, &r) in traced.iter().enumerate() {
                if t_hidden || t_logits {
                    head_row(r)?;
                }
                if t_hidden {
                    let mut b = vec![0u8; d * 4];
                    self.gpu.read_bytes(&st.h, 0, &mut b)?;
                    hid[j].push(bytes_f32(&b));
                }
                lg.push(if t_logits { Some(read_logits()?) } else { None });
            }
            if let Some(t) = self.tracer.borrow_mut().as_mut() {
                for ((j, &r), l) in traced.iter().enumerate().zip(lg) {
                    t.rows.push(TraceRow {
                        row: base + r,
                        pos: [p4[4 * r], p4[4 * r + 1], p4[4 * r + 2], p4[4 * r + 3]],
                        injected: ids.is_none(),
                        hidden: std::mem::take(&mut hid[j]),
                        logits: l,
                    });
                }
            }
        }
        match want {
            Want::Nothing => {
                self.gpu.sync()?;
                Ok(None)
            }
            Want::Head => {
                head_row(m - 1)?;
                Ok(None)
            }
            Want::Logits => {
                head_row(m - 1)?;
                Ok(Some(read_logits()?))
            }
        }
    }

    /// Every decoder layer over the `m` rows in `st.x` (positions in `st.mpos`), the rows
    /// tiled by `segs`: the projections and every row-wise kernel run once over all rows, and
    /// the work that carries a sequence's state (convolution, recurrence, rope and KV store,
    /// attention) runs per segment at its rows and its slot's state. `fixed_split` sizes
    /// decode attention for the whole context (the CUDA-graph form).
    fn run_layers(&self, st: &State, m: usize, mode: u32, fixed_split: bool, segs: &[Seg],
                  after_layer: &mut dyn FnMut(usize) -> Result<()>) -> Result<()> {
        let qdim = self.n_head * self.hd;
        let mu = m as u32;
        let (conv_bytes, ssm_bytes, kv_bytes) = self.slot_bytes();
        debug_assert!(segs.iter().map(|g| g.rows.len()).sum::<usize>() == m);
        let snap_ref = self.snap.borrow();
        let snaps = if self.snap_on.get() && m > 1 { snap_ref.as_ref() } else { None };
        if self.attn_steps(m, segs) { self.rope_rows(st, (&st.mpos, 0), mode, m)?; }
        // every way through a layer ends here: the draft model reads some layers' outputs
        let after_layer = &mut |l: usize| -> Result<()> {
            if self.stepping_slots() { self.tap_slots(st, l, m, segs[0].ctl)?; } else if segs.len() == 1 { self.dflash_tap(st, l, m, segs[0].ctl)?; } else { self.tap_parts(st, l, m)?; }
            after_layer(l)
        };
        self.longest.set(if segs.len() > 1 && !self.stepping_slots() { segs.iter().map(|g| g.rows.len()).max() } else { None });
        let (from, to) = self.span.take().unwrap_or((0, self.layers.len()));
        for (l, ly) in self.layers.iter().enumerate().take(to).skip(from) {
            'mixer: {
            match &ly.mixer {
                Mixer::Ssm { win, dt, a, conv_w, norm, wout } => {
                    self.norm_mm(st, &ly.attn_norm, win, &st.comb, m)?;
                    self.read_ahead_out(ly, wout, spec_wire::Gap::Recurrence, m)?;
                    if self.gdn_step(st, l, ly, m, segs)? { break 'mixer; }
                    let (nq, nz, hv) = (self.conv_ch, self.d_inner, self.h_v);
                    let out = self.fused(wout, m, "gated_rmsnorm");
                    let out4 = match &wout.w { Repr::Nv4(w) if self.head_v == 128 => Some(w), _ => None };
                    let cs = st.conv[l].as_ref().unwrap();
                    let ss = st.ssm[l].as_ref().unwrap();
                    // every segment in one launch each, from the table of segments
                    let (tab, nseg) = (segs[0].ctl, segs.len() as u32);
                    let nab = m * hv;
                    // a chunk: sixteen tokens at a time, from the fused rows; its gate is copied
                    // out only for a consumer that cannot stride over them
                    let sixteens = snaps.is_none() && m >= GDN_ROWS && self.s_st == 128 && nq % 4 == 0;
                    // a verify's recurrence inputs stay with the layer until it is settled
                    let kept = snaps.and_then(|sn| sn.rows[l].as_ref());
                    let (qkv_to, al_to, be_to) = match kept {
                        Some(b) => ((b, 0), (b, sn_at(m, nq)), (b, sn_at(m, nq + hv))),
                        None => ((&st.comb, st.at.qkv), (&st.comb, st.at.alpha), (&st.comb, st.at.beta)),
                    };
                    // one row: the parts in place; a few: unpacked to contiguous rows
                    let (qkv, z, zs, al, be) = if let Some(sn) = snaps {
                        self.k("ssm_rows_prep", &[(&st.comb, 0), qkv_to, (&st.comb, st.at.z), al_to, be_to, (cs, 0), (conv_w, 0), (dt, 0), (a, 0), segs[0].ctl, (sn.conv[l].as_ref().unwrap(), 0)],
                               &[nq as u32, nz as u32, hv as u32, self.conv_k as u32], [blocks(win.n, 256), 1, 1], [256, 1, 1])?;
                        (qkv_to, (&st.comb, st.at.z), nz, al_to, be_to)
                    } else if m == 1 {
                        ((&st.comb, 0u64), (&st.comb, 4 * nq as u64), nz, (&st.comb, 4 * (nq + nz) as u64), (&st.comb, 4 * (nq + nz + hv) as u64))
                    } else {
                        let strided = sixteens && (out.is_some() || out4.is_some());
                        if !strided {
                            self.k("q35_unpack4", &[(&st.comb, 0), (&st.comb, st.at.qkv), (&st.comb, st.at.z), (&st.comb, st.at.alpha), (&st.comb, st.at.beta)],
                                   &[nq as u32, nz as u32, hv as u32, hv as u32, mu], [blocks(m * win.n, 256), 1, 1], [256, 1, 1])?;
                        }
                        let (z, zs) = if strided { ((&st.comb, 4 * nq as u64), win.n) } else { ((&st.comb, st.at.z), nz) };
                        ((&st.comb, st.at.qkv), z, zs, (&st.comb, st.at.alpha), (&st.comb, st.at.beta))
                    };
                    if sixteens {
                        let long = segs.iter().map(|g| g.rows.len()).max().unwrap();
                        let [s, hk, hvu, ch, sf] = [self.s_st, self.h_k, hv, nq, ssm_bytes / 4].map(|v| v as u32);
                        let conv = [ch, self.conv_k as u32, (conv_bytes / 4) as u32, win.n as u32];
                        self.k("gdn_ab", &[(&st.comb, 4 * (nq + nz) as u64), al, be, (dt, 0), (a, 0)], &[hvu, mu, win.n as u32], [blocks(nab, 256), 1, 1], [256, 1, 1])?;
                        self.k("gdn_conv", &[(&st.comb, 0), qkv, (cs, 0), (conv_w, 0), tab], &conv, [blocks(nq, 512), blocks(long, 32), nseg], [128, 1, 1])?;
                        self.k("gdn_conv_keep", &[(&st.comb, 0), (cs, 0), tab], &conv, [blocks(nq, 128), nseg, 1], [128, 1, 1])?;
                        let (prep, run, heads) = if self.fast && matches!(win.w, Repr::Pq(_) | Repr::Nv4(_)) { ("gdn_prep_h", "gdn_run_h", self.h_k) } else { ("gdn_prep", "gdn_run", hv) };
                        self.k(prep, &[qkv, al, be, (&st.coef, 0), tab], &[s, hk, hvu, ch, self.eps.to_bits()],
                               [blocks(long.div_ceil(16) * heads, 4), 1, nseg], [128, 1, 1])?;
                        self.k(run, &[(ss, 0), qkv, (&st.coef, 0), (&st.comb, st.at.o), tab], &[s, hk, hvu, ch, sf], [s / 32, hvu, nseg], [64, 1, 1])?;
                    } else if let Some(sn) = snaps {
                        let sh = sn.ssm[l].as_ref().unwrap();
                        self.k("deltanet_fused_keep", &[(ss, 0), qkv, al, be, (&st.comb, st.at.o), tab, (sh, 0)],
                               &[self.s_st as u32, self.h_k as u32, self.h_v as u32, self.conv_ch as u32, self.eps.to_bits()],
                               [(self.s_st / 16) as u32, self.h_v as u32, 1], [128, 1, 1])?;
                    } else {
                        self.k("ssm_ab", &[al, be, (dt, 0), (a, 0)], &[nab as u32, hv as u32], [blocks(nab, 256), 1, 1], [256, 1, 1])?;
                        self.k("conv1d_prefill", &[qkv, (cs, 0), (conv_w, 0), tab],
                               &[self.conv_ch as u32, self.conv_k as u32, (conv_bytes / 4) as u32], [blocks(self.conv_ch, 128), nseg, 1], [128, 1, 1])?;
                        self.k("deltanet_fused", &[(ss, 0), qkv, al, be, (&st.comb, st.at.o), tab],
                               &[self.s_st as u32, self.h_k as u32, self.h_v as u32, self.conv_ch as u32, (ssm_bytes / 4) as u32, self.eps.to_bits()],
                               [(self.s_st / 16) as u32, self.h_v as u32, nseg], [128, 1, 1])?;
                    }
                    if let Some((g, name)) = out {
                        self.k(&name, &[(&st.comb, st.at.o), (norm, 0), z, (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)],
                               &[self.head_v as u32, self.eps.to_bits(), self.d_inner as u32, zs as u32, mu], [blocks(m * self.h_v, 8), 1, 1], [256, 1, 1])?;
                        self.mm_act(st, g, wout, &st.x, m, true)?;
                    } else if let Some(w) = out4 {
                        self.mm_nv4(st, w, crate::nv4::Before::GatedNorm { x: (&st.comb, st.at.o), w: norm, z, stride: zs, eps: self.eps }, &st.x, m, true)?;
                    } else {
                    self.k("gated_rmsnorm", &[(&st.comb, st.at.o), (norm, 0), z],
                           &[self.head_v as u32, self.eps.to_bits(), self.d_inner as u32], [self.h_v as u32, mu, 1], [32, 1, 1])?;
                    self.mm(st, (&st.comb, st.at.o), wout, &st.x, m, true)?;
                    }
                }
                Mixer::Attn { wqkv, q_norm, k_norm, wo } => {
                    let kvdim = self.n_kv * self.hd;
                    let parts = [(&st.comb, st.at.qfull), (&st.comb, st.at.kb), (&st.comb, st.at.vb)];
                    let cut = match &wqkv.w {
                        Repr::Nv4(w) if crate::nv4::long(self.longest.get().unwrap_or(m)) => {
                            let room = crate::nv4::Room { codes: &st.act.hi, scales: &st.act.meta };
                            crate::nv4::matmul_cut(w, (&st.x, &ly.attn_norm, self.eps), &room, parts, [2 * qdim, kvdim, kvdim], m,
                                &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block))?;
                            true
                        }
                        _ => { self.norm_mm(st, &ly.attn_norm, wqkv, &st.comb, m)?; false }
                    };
                    self.read_ahead_out(ly, wo, spec_wire::Gap::Attention, m)?;
                    if self.attn_step(st, (q_norm, k_norm, wo), (st.kc[l].as_ref().unwrap(), st.vc[l].as_ref().unwrap()), fixed_split, m, segs)? { break 'mixer; }
                    let (qf, kin, vin) = if cut {
                        (parts[0], parts[1], parts[2])
                    } else if m == 1 {
                        ((&st.comb, 0u64), (&st.comb, 4 * (2 * qdim) as u64), (&st.comb, 4 * (2 * qdim + kvdim) as u64))
                    } else {
                        let tot = m * wqkv.n;
                        self.k("q35_unpack4", &[(&st.comb, 0), (&st.comb, st.at.qfull), (&st.comb, st.at.kb), (&st.comb, st.at.vb), (&st.comb, st.at.vb)],
                               &[(2 * qdim) as u32, kvdim as u32, kvdim as u32, 0, mu], [blocks(tot, 256), 1, 1], [256, 1, 1])?;
                        ((&st.comb, st.at.qfull), (&st.comb, st.at.kb), (&st.comb, st.at.vb))
                    };
                    let kc = st.kc[l].as_ref().unwrap();
                    let vc = st.vc[l].as_ref().unwrap();
                    let [s0, s1, s2, s3] = self.mrope_sections;
                    for g in segs {
                        let (r0, n) = (g.rows.start as u64, g.rows.len());
                        let warps = n * (self.n_head + 2 * self.n_kv);
                        let kv_at = (g.slot * kv_bytes) as u64;
                        self.k(self.prep_kernel(),
                               &[at_rows(qf, r0, 2 * qdim), at_rows(kin, r0, kvdim), at_rows(vin, r0, kvdim), (q_norm, 0), (k_norm, 0), (&st.mpos, r0 * 16),
                                 (&st.comb, st.at.q + r0 * qdim as u64 * 4), (kc, kv_at), (vc, kv_at), g.ctl],
                               &[self.hd as u32, self.n_head as u32, self.n_kv as u32, self.n_rot as u32, n as u32,
                                 s0, s1, s2, s3, mode, self.rope_base.to_bits(), self.eps.to_bits()],
                               [blocks(warps, 4), 1, 1], [128, 1, 1])?;
                        self.attention(st, kc, vc, g, fixed_split && segs.len() == 1)?;
                    }
                    self.gate_mm(st, qf, wo, m)?;
                }
            }
            }
            self.ffn(st, ly, m)?;
            after_layer(l)?;
        }

        Ok(())
    }

    /// Whether `m` rows of NVFP4 weights take the product that ends in the gated rows: a few, or a chunk. A step of
    /// many sequences keeps the products of a few rows, whose bits do not depend on their number.
    fn gated(&self, ly: &Layer, m: usize) -> bool {
        (m <= crate::nv4::FEW_ROWS || m > self.few_rows()) && matches!((&ly.gate_up.w, &ly.down.w), (Repr::Nv4(gu), Repr::Nv4(down)) if crate::nv4::gated(gu, down, m))
    }

    /// The feed-forward half of a layer.
    fn ffn(&self, st: &State, ly: &Layer, m: usize) -> Result<()> {
        if let (Some(e), Some(room)) = (&ly.moe, &self.moe_room) {
            self.k("dk_rmsnorm", &[(&st.x, 0), (&ly.post_norm, 0), (&room.xn, 0), (&room.xh, 0)], &[self.d as u32, self.eps.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
            let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
            return if m >= crate::experts::PROMPT_ROWS {
                e.forward_prompt(&room.es, (&room.xn, 0), (&st.x, 0), m, true, crate::experts::PromptActs::from_env(m), &launch)
            } else {
                e.run(&self.gpu, &room.es, (&room.xn, 0), (&st.x, 0), m, true, &launch)
            };
        }
        // a chunk: the gated product quantised where it is computed, if gate and up share a format
        if let (Repr::Pq(gu), Repr::Pq(down)) = (&ly.gate_up.w, &ly.down.w) {
            let prec = self.prec(gu, m);
            if prec == self.prec(down, m) && crate::pq::glu_applies(gu, m, prec) {
                let (_, name) = self.fused(&ly.gate_up, m, "rmsnorm").unwrap();
                self.k(&name, &[(&st.x, 0), (&ly.post_norm, 0), (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)],
                       &[self.d as u32, self.eps.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
                let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
                crate::pq::matmul_glu(gu, &st.act, &st.act_ffn, m, prec, &launch)?;
                crate::pq::matmul_act(down, &st.act_ffn, (&st.x, 0), m, ly.down.n, true, prec, &launch)?;
                return Ok(());
            }
        }
        // a step of many sequences keeps the products of a few rows, whose bits do not depend on their number
        let many = m > self.few_rows().max(crate::nv4::FEW_ROWS);
        if let (Repr::Nv4(gu), Repr::Nv4(down), true) = (&ly.gate_up.w, &ly.down.w, many && crate::nv4::half_out(m)) {
            // the gated rows are only read to be rounded to 4 bits
            self.mm_nv4_to(st, gu, crate::nv4::Before::Norm { x: &st.x, w: &ly.post_norm, eps: self.eps }, &st.comb, m, false, true)?;
            return self.mm_nv4(st, down, crate::nv4::Before::Swiglu { x: &st.comb, half: true }, &st.x, m, true);
        }
        if let (Repr::Nv4(gu), Repr::Nv4(down), true) = (&ly.gate_up.w, &ly.down.w, self.gated(ly, m)) {
            // the gated rows are never written: the product leaves the activations of the next
            let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
            let [room, wide] = [&st.act, &st.act_ffn].map(|a| crate::nv4::Room { codes: &a.hi, scales: &a.meta });
            let few = m <= crate::nv4::FEW_ROWS;
            if few { self.read_ahead_as(&ly.gate_up, spec_wire::Gap::One, m, true)?; }
            crate::nv4::round_norm(gu, (&st.x, &ly.post_norm, self.eps), &room, m, &launch)?;
            crate::nv4::matmul_glu(gu, down, &room, &wide, m, &launch)?;
            return crate::nv4::matmul_few(down, crate::nv4::Before::Done, &wide, ((&st.x, 0), down.n), m, true, false, crate::nv4::FEW_ROWS,
                crate::nv4::long(self.longest.get().unwrap_or(m)), &launch);
        }
        self.norm_mm(st, &ly.post_norm, &ly.gate_up, &st.comb, m)?;
        self.swiglu_mm(st, &ly.down, m)
    }

    /// Whether `m` rows of `segs` take the kernels of `kernels::step`: one sequence's few rows.
    fn steps(&self, m: usize, segs: &[Seg]) -> bool { m <= self.few_rows() && (segs.len() == 1 || self.stepping_slots()) }

    /// Whether `gdn_step` takes `m` rows of a sequence through this layer.
    fn gdn_steps(&self, ly: &Layer, m: usize) -> bool {
        matches!(&ly.mixer, Mixer::Ssm { wout, .. } if matches!(wout.w, Repr::Pq(_) | Repr::Nv4(_)))
            && m <= self.few_rows() && self.s_st == 128 && self.head_v == 128 && self.conv_k == 4
    }

    /// Whether plain steps and verifies of `m` rows keep them beside the recurrent state.
    fn keeps(&self, m: usize) -> bool {
        self.layers.iter().all(|ly| matches!(ly.mixer, Mixer::Attn { .. }) || self.gdn_steps(ly, m))
    }

    /// The recurrence of layer `l` over the projected rows in `st.comb`, and its output projection
    /// into `st.x`, if a `step` kernel covers it.
    fn gdn_step(&self, st: &State, l: usize, ly: &Layer, m: usize, segs: &[Seg]) -> Result<bool> {
        let Mixer::Ssm { dt, a, conv_w, norm, wout, .. } = &ly.mixer else { return Ok(false) };
        if !self.steps(m, segs) || !self.gdn_steps(ly, m) { return Ok(false); }
        let (conv_bytes, ssm_bytes, _) = self.slot_bytes();
        if self.stepping_slots() {
            self.gdn_slots(st, l, (dt, a, conv_w, norm), matches!(wout.w, Repr::Nv4(_)), m)?;
            self.mm_few_act(st, wout, m)?;
            return Ok(true);
        }
        let mut bufs = vec![(&st.comb, 0u64), (st.ssm[l].as_ref().unwrap(), 0), (st.conv[l].as_ref().unwrap(), 0), (conv_w, 0), (dt, 0), (a, 0), (norm, 0),
                            (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0), segs[0].ctl, (&st.cnt, 0)];
        let keep = self.keep_on.get();
        if keep { *bufs.last_mut().unwrap() = (st.kept[l].as_ref().unwrap(), 0); }
        let name = match (&wout.w, keep) {
            (Repr::Nv4(_), true) => "nv4_gdn_step_keep",
            (Repr::Nv4(_), false) => "nv4_gdn_step",
            (_, true) => "gdn_step_keep",
            (_, false) => "gdn_step",
        };
        self.k(name, &bufs,
               &[self.h_k as u32, self.h_v as u32, (conv_bytes / 4) as u32, (ssm_bytes / 4) as u32, self.eps.to_bits()],
               [self.h_v as u32, 1, 1], [1024, 1, 1])?;
        self.mm_few_act(st, wout, m)?;
        Ok(true)
    }

    /// `st.x += act . w` of the few rows a `step` kernel has left.
    fn mm_few_act(&self, st: &State, w: &Lin, m: usize) -> Result<()> {
        match &w.w {
            Repr::Pq(g) => self.mm_act(st, g, w, &st.x, m, true),
            Repr::Nv4(w) => self.mm_nv4(st, w, crate::nv4::Before::Done, &st.x, m, true),
            _ => bail!("a step kernel before a weight that is not quantised"),
        }
    }

    /// The launches that attention over `m` rows at cache row `base` takes: their rows, the splits of
    /// their keys and the keys of a split. A recorded launch is replayed at every position, so nothing
    /// in it comes from `base`: 0 keys leave the split to the card.
    fn split_runs(&self, base: usize, m: usize, recorded: bool) -> Vec<(std::ops::Range<usize>, usize, usize)> {
        if recorded { return vec![(0..m, self.max_split, self.ksplit.unwrap_or(0))]; }
        let (mut runs, mut at) = (Vec::with_capacity(2), 0);
        while at < m {
            let (n, keys) = match self.ksplit {
                Some(k) => (m, k),
                None => (alike(base, at, m, self.max_split), keys_per_split(base + at + 1, self.max_split)),
            };
            runs.push((at..at + n, (base + at + n).div_ceil(keys), keys));
            at += n;
        }
        runs
    }

    /// Whether `attn_step` takes `m` rows of `segs`.
    fn attn_steps(&self, m: usize, segs: &[Seg]) -> bool {
        self.steps(m, segs) && self.hd == 256 && self.kv_elem() == 2 && self.n_rot == 64 && self.n_head / self.n_kv <= 6
    }

    /// The rope angles `attn_step` takes, of `m` rows at `mpos`.
    fn rope_rows(&self, st: &State, mpos: (&CuBuf, u64), mode: u32, m: usize) -> Result<()> {
        let [s0, s1, s2, s3] = self.mrope_sections;
        self.k("q35_rope_rows", &[mpos, (&st.rot, 0)], &[m as u32, s0, s1, s2, s3, mode, self.rope_base.to_bits()], [blocks(32 * m, 256), 1, 1], [256, 1, 1])
    }

    /// Keys a split of the NVFP4 attention step, and the splits of the cache: by the context alone, so a
    /// row's bits depend on neither its position nor its company.
    fn nv4_splits(&self) -> (u32, u32) {
        let mut keys = kernels::nv4::ATTN_KEYS;
        while keys * kernels::nv4::ATTN_SPLITS < self.opts.context { keys *= 2; }
        (keys as u32, blocks(self.opts.context, keys))
    }

    /// The attention over the projected rows in `st.comb`, and its output projection into `st.x`,
    /// if a `step` kernel covers it.
    #[allow(clippy::too_many_arguments)]
    fn attn_step(&self, st: &State, (q_norm, k_norm, wo): (&CuBuf, &CuBuf, &Lin), (kc, vc): (&CuBuf, &CuBuf),
                 fixed_split: bool, m: usize, segs: &[Seg]) -> Result<bool> {
        if !self.attn_steps(m, segs) || !matches!(wo.w, Repr::Pq(_) | Repr::Nv4(_)) { return Ok(false); }
        if self.stepping_slots() {
            self.attn_slots(st, (q_norm, k_norm), (kc, vc), matches!(wo.w, Repr::Nv4(_)), m)?;
            self.mm_few_act(st, wo, m)?;
            return Ok(true);
        }
        if matches!(wo.w, Repr::Nv4(_)) {
            let (keys, splits) = self.nv4_splits();
            let kv_at = (segs[0].slot * self.slot_bytes().2) as u64;
            self.k("nv4_attn_step", &[(&st.comb, 0), (q_norm, 0), (k_norm, 0), (&st.rot, 0), (kc, kv_at), (vc, kv_at), (&st.po, 0), (&st.pml, 0), segs[0].ctl, (&st.cnt, 0), (&st.act.hi, 0)],
                   &[self.n_head as u32, self.n_kv as u32, m as u32, keys, self.eps.to_bits(), (1.0f32 / (self.hd as f32).sqrt()).to_bits()],
                   [self.n_head as u32, splits, 1], [256, 1, 1])?;
            self.mm_few_act(st, wo, m)?;
            return Ok(true);
        }
        let sg = &segs[0];
        // the splits are those of `attention`: a row's bits depend on where they are cut
        let group = self.n_head / self.n_kv;
        let kv_at = (sg.slot * self.slot_bytes().2) as u64;
        for (rows, nsplit, chunk) in self.split_runs(sg.base, m, fixed_split) {
            let (at, m) = (rows.start as u64, rows.len());
            let blocks_at = at * (self.n_head * self.hd / 32) as u64;
            let name = if self.opts.keys8 { "q35_attn_step_k8" } else { "q35_attn_step_h" };
            self.k(name, &[at_rows((&st.comb, 0), at, 2 * (self.n_head + self.n_kv) * self.hd), (q_norm, 0), (k_norm, 0), (&st.rot, at * 32 * 8), (kc, kv_at), (vc, kv_at), (&st.po, 0), (&st.pml, 0), sg.ctl, (&st.cnt, 0),
                                        (&st.act.hi, blocks_at * 32), (&st.act.lo, blocks_at * 32), (&st.act.meta, blocks_at * 8)],
                   &[self.n_head as u32, self.n_kv as u32, m as u32, chunk as u32, at as u32,
                     self.eps.to_bits(), (1.0f32 / (self.hd as f32).sqrt()).to_bits()],
                   [blocks(m, 4), self.n_kv as u32, nsplit as u32], [(32 * group * m.min(4)) as u32, 1, 1])?;
        }
        self.mm_few_act(st, wo, m)?;
        Ok(true)
    }

    /// Causal GQA attention of one segment's query rows at its slot's cache rows into
    /// `st.att`. The key range is split (flash-decoding) only for a lone short segment: the
    /// partial buffers are sized for one.
    fn attention(&self, st: &State, kc: &CuBuf, vc: &CuBuf, g: &Seg, fixed_split: bool) -> Result<()> {
        let group = (self.n_head / self.n_kv) as u32;
        let kvdim = (self.n_kv * self.hd) as u32;
        let qdim = self.n_head * self.hd;
        let scale = 1.0f32 / (self.hd as f32).sqrt();
        let m = g.rows.len();
        let total = g.base + m;
        let lone = g.rows.start == 0 && g.slot == self.cur_slot.get();
        let (r0, kv_at) = (g.rows.start, (g.slot * self.slot_bytes().2) as u64);
        // rows `at..at + n` of the segment, their keys in `nsplit` runs of `keys` (0: the card works it out)
        let launch = |at: usize, n: usize, nsplit: usize, keys: usize| -> Result<()> {
            let few = if self.kv_elem() == 2 && n <= SPLIT_MAX_M { kernels::qwen35::few_rows_launch(self.hd, group, n, self.n_kv as u32, nsplit as u32) } else { None };
            let (name, grid, block) = few.unwrap_or_else(|| {
                let per = kernels::qwen35::attn_rows_per_block(group) as usize;
                (if self.kv_elem() == 2 { "q35_attn_256_h" } else { "q35_attn_256" }, [blocks(n, per), self.n_kv as u32, nsplit as u32], [128, 1, 1])
            });
            let row = ((r0 + at) * qdim) as u64 * 4;
            self.k(name, &[(&st.comb, st.at.q + row), (kc, kv_at), (vc, kv_at), (&st.comb, st.at.att + row), (&st.po, 0), (&st.pml, 0), g.ctl],
                   &[kvdim, n as u32, group, self.n_head as u32, keys as u32, 1 + at as u32, scale.to_bits()],
                   grid, block)?;
            if nsplit > 1 {
                self.k("q35_attn_merge", &[(&st.po, 0), (&st.pml, 0), (&st.comb, st.at.att + row)],
                       &[self.hd as u32, self.n_head as u32, n as u32, nsplit as u32], [(n * self.n_head) as u32, 1, 1], [128, 1, 1])?;
            }
            Ok(())
        };
        if !self.opts.keys8 && (fixed_split || (lone && m <= SPLIT_MAX_M)) {
            for (rows, nsplit, keys) in self.split_runs(g.base, m, fixed_split) { launch(rows.start, rows.len(), nsplit, keys)?; }
            return Ok(());
        }
        if self.opts.keys8 || (m >= ATTN_MMA_ROWS && self.kv_elem() == 2 && self.hd == 256) {
            let row = (r0 * qdim) as u64 * 4;
            return self.k(if self.opts.keys8 { "q35_attn_pack_k8" } else { "q35_attn_pack_256" }, &[(&st.comb, st.at.q + row), (kc, kv_at), (vc, kv_at), (&st.comb, st.at.att + row), g.ctl],
                          &[kvdim, m as u32, group, self.n_head as u32, scale.to_bits()], [blocks(m * group as usize, 64) * self.n_kv as u32, 1, 1], [128, 1, 1]);
        }
        launch(0, m, 1, total)
    }

    /// Greedy id of the last forward's logits (on device).
    fn argmax_last(&self) -> Result<u32> {
        let st = self.st.borrow();
        self.k("argmax", &[(&st.logits, 0), (&st.amax, 0)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
        let mut b = [0u8; 4];
        self.gpu.read_bytes(&st.amax, 0, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// One greedy decode step. Replays the recorded decode graph (every launch of the step,
    /// with positions read from device memory) unless a trace is running or `OJAS_CUDA_GRAPH=0`.
    pub fn decode_id(&self, token: u32, pos: usize) -> Result<u32> {
        let graphs = std::env::var("OJAS_CUDA_GRAPH").map_or(true, |v| v != "0");
        if !graphs || self.tracer.borrow().is_some() {
            self.forward(Some(&[token]), None, &[], 1, None, pos, Want::Head)?;
            return self.argmax_last();
        }
        ensure!(pos < self.opts.context, "position {pos} is past the CUDA context of {}", self.opts.context);
        self.finish_paused()?;
        self.follow_alone(pos)?;
        self.follow_tip(pos + 1);
        self.dflash_catch_up(&self.st.borrow(), pos, 128)?;
        let t0 = std::time::Instant::now();
        {
            let st = &mut *self.st.borrow_mut();
            let p = pos as u32;
            self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(&[token]))?;
            self.mtp_note_token(pos, token);
            self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&[p, p, p, 0]))?;
            let ctl = self.feed(st, pos, 1, false)?;
            self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&ctl))?;
        }
        let mut g = self.graph.borrow_mut();
        if g.is_none() {
            let st = self.st.borrow();
            let rec = self.gpu.capture(&mut |_s| self.decode_body(&st))?;
            *g = Some(rec.context("CUDA graph capture produced no graph")?);
        }
        // the read behind it waits for it
        self.gpu.replay_nowait(g.as_ref().unwrap())?;
        let st = self.st.borrow();
        let mut b = [0u8; 4];
        self.gpu.read_bytes(&st.amax, 0, &mut b)?;
        let mut tm = self.timing.borrow_mut();
        tm.decode_s += t0.elapsed().as_secs_f64();
        tm.decode_tokens += 1;
        Ok(u32::from_le_bytes(b))
    }

    /// The launches of one decode step, for graph capture: embed, every layer (attention split
    /// over the whole context), final norm, LM head, on-device argmax.
    fn decode_body(&self, st: &State) -> Result<()> {
        self.embed(st, 1)?;
        let one = [Seg { rows: 0..1, slot: 0, base: 0, ctl: (&st.ctl, 0) }];
        self.keep_on.set(self.keeps(1));
        let r = self.run_layers(st, 1, 0, true, &one, &mut |_| Ok(()));
        self.keep_on.set(false);
        r?;
        if let Some(h) = &self.head { self.read_ahead(h, spec_wire::Gap::Head, 1)?; }
        self.rmsnorm(&st.x, 0, &self.output_norm, &st.h, 0, 1)?;
        if let Some(mt) = &self.mtp {
            self.k("spec_store_row", &[(&st.h, 0), (&mt.hist, 0), (&st.mpos, 0)], &[self.d as u32], [blocks(self.d, 256), 1, 1], [256, 1, 1])?;
        }
        self.head_logits(st)?;
        self.k("argmax", &[(&st.logits, 0), (&st.amax, 0)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])
    }

    /// The logits of the last forward that computed them (a decode step always does).
    pub fn last_logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; self.vocab * 4];
        self.gpu.read_bytes(&self.st.borrow().logits, 0, &mut b)?;
        Ok(bytes_f32(&b))
    }

    /// Read `tokens` at `base..`, at most a chunk of them, as a prompt is read, and give the logits after
    /// every one that `want` asks for (its number in `tokens`). Position 0 starts a sequence.
    pub fn prompt_logits(&self, tokens: &[u32], base: usize, want: &dyn Fn(usize) -> bool, each: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
        ensure!(!tokens.is_empty() && tokens.len() <= self.opts.chunk, "prompt_logits: {} tokens, a chunk is {}", tokens.len(), self.opts.chunk);
        if base == 0 { self.reset(); }
        self.forward(Some(tokens), None, &[], tokens.len(), None, base, Want::Nothing)?;
        for r in (0..tokens.len()).filter(|&r| want(r)) {
            {
                let st = self.st.borrow();
                self.rmsnorm(&st.x, (r * self.d * 4) as u64, &self.output_norm, &st.h, 0, 1)?;
                self.head_logits(&st)?;
            }
            each(r, &self.last_logits()?)?;
        }
        Ok(())
    }

    /// Forward one token at cache row / scalar position `pos` and return its logits.
    pub fn step_logits(&self, token: u32, pos: usize) -> Result<Vec<f32>> {
        Ok(self.forward(Some(&[token]), None, &[], 1, None, pos, Want::Logits)?.expect("last logits"))
    }

    /// Forward injected rows at explicit coordinates into cache rows `base..`; returns the
    /// last row's logits (the CUDA twin of `CpuSsm::forward_embeds_logits`).
    pub fn forward_embeds_logits(&self, x: &[f32], pos3: Option<&[[u32; 4]]>, base: usize) -> Result<Vec<f32>> {
        let n = x.len() / self.d;
        Ok(self.forward(None, Some(x), &[], n, pos3, base, Want::Logits)?.expect("last logits"))
    }

    /// Encode an image and also return the per-block residual (`layer_out[l]` = `[n_pos, d_v]`
    /// in permuted token order) and the `v.post_ln` output — for parity against `CpuVit`.
    pub fn encode_image_trace(&self, img: &[f32], w: usize, h: usize, want_layers: bool) -> Result<VitOut> {
        let v = self.vit.as_ref().context("no vision tower attached (attach_vit_gguf)")?;
        let t0 = std::time::Instant::now();
        let r = v.encode(self, img, w, h, want_layers);
        self.timing.borrow_mut().vit_s += t0.elapsed().as_secs_f64();
        r
    }
}

impl Model for CudaSsm {
    fn context_capacity(&self) -> usize { self.opts.context }
    fn n_layers(&self) -> usize { self.layers.len() }
    fn hidden_dim(&self) -> usize { self.d }

    fn prefill_step(&self) -> usize { self.opts.chunk }
    fn prefill(&self, tokens: &[u32], base_pos: usize) {
        // an empty prefill at 0 starts a one-token prompt: it too must drop the last sequence's state
        if base_pos == 0 { self.begin_sequence(); }
        if tokens.is_empty() { return; }
        self.forward(Some(tokens), None, &[], tokens.len(), None, base_pos, Want::Nothing).expect("CUDA qwen35 prefill");
    }

    fn prefill_embeds(&self, tokens: &[u32], x: &[f32], base_pos: usize, pos3: Option<&[[u32; 4]]>) -> bool {
        if let Some(p3) = pos3 {
            assert_eq!(p3.len(), tokens.len(), "pos3 must carry one (t,h,w,e) per row");
            if self.mrope_sections.iter().all(|&s| s == 0) { return false; }
        }
        if tokens.is_empty() { return true; }
        assert_eq!(x.len(), tokens.len() * self.d, "prefill_embeds: x must be tokens.len() * hidden_dim");
        if base_pos == 0 { self.begin_sequence(); }
        self.forward(None, Some(x), &[], tokens.len(), pos3, base_pos, Want::Nothing).expect("CUDA qwen35 prefill_embeds");
        true
    }

    /// Rows gathered from their ids with the `given` runs written over them, in the chunks
    /// a prompt of text takes. This decoder keeps no prefix cache, so `keys` name nothing
    /// here and `set_prefix_keys` stays unanswered: a prompt with images starts at row 0.
    fn prefill_rows(&self, tokens: &[u32], keys: &[u32], base_pos: usize, given: &[(usize, &[f32])],
                    pos3: Option<&[[u32; 4]]>) -> bool {
        let d = self.d;
        assert!(keys.len() == tokens.len() && pos3.is_none_or(|p| p.len() == tokens.len()),
            "prefill_rows: one key and one (t,h,w,e) per row");
        assert!(given.iter().all(|&(at, x)| x.len().is_multiple_of(d) && at + x.len() / d <= tokens.len()),
            "prefill_rows: given rows must be whole and inside the span");
        assert!(tokens.iter().all(|&t| (t as usize) < self.vocab), "prefill_rows: a token id is outside the vocabulary");
        if pos3.is_some() && self.mrope_sections.iter().all(|&s| s == 0) { return false; }
        if tokens.is_empty() { return true; }
        if base_pos == 0 { self.begin_sequence(); }
        self.forward(Some(tokens), None, given, tokens.len(), pos3, base_pos, Want::Nothing).expect("CUDA qwen35 prefill_rows");
        true
    }

    fn vision_width(&self) -> Option<usize> { self.vit.as_ref().map(|v| v.proj_dim) }

    fn vision_tokens(&self, w: usize, h: usize) -> Option<usize> {
        let v = self.vit.as_ref()?;
        let unit = v.patch * v.merge;
        if w == 0 || h == 0 || w % unit != 0 || h % unit != 0 { return None; }
        Some((w / v.patch) * (h / v.patch) / (v.merge * v.merge))
    }

    fn encode_image(&self, img: &[f32], w: usize, h: usize) -> Option<Result<Vec<f32>>> {
        self.vit.as_ref()?;
        Some(self.encode_image_trace(img, w, h, false).map(|o| o.out))
    }

    fn reset_session(&self) { self.begin_sequence(); }

    fn max_slots(&self) -> usize { if self.multi.is_some() { self.opts.slots } else { 1 } }
    fn decode_slots(&self, steps: &[(usize, u32, usize)]) -> Option<Vec<u32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) || self.multi.is_none() { return None; }
        Some(self.step_slots(steps).expect("CUDA qwen35 decode of several sequences"))
    }
    fn slot_logits(&self, i: usize) -> Option<Vec<f32>> { self.row_logits(i, 0).expect("CUDA qwen35 logits") }
    fn run_logits(&self, i: usize, j: usize) -> Option<Vec<f32>> { self.row_logits(i, j).expect("CUDA qwen35 logits") }
    fn run_top(&self, i: usize, j: usize) -> Option<Vec<(u32, f32)>> { self.row_top(i, j).expect("CUDA qwen35 logits") }
    fn runs_have_logits(&self) -> bool { self.multi.is_some() }
    fn decode_slots_most(&self) -> usize { if self.multi.is_some() { self.plain_rows() } else { usize::MAX } }
    fn verify_slots_rows(&self) -> usize { self.verify_rows_for(1) }
    fn verify_rows_for(&self, users: usize) -> usize { if self.has_dflash() { self.run_rows_for(users) } else { 0 } }
    fn verify_slots(&self, runs: &[(usize, &[u32], usize)]) -> Option<Vec<Vec<u32>>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) || self.multi.is_none() { return None; }
        let runs: Vec<Run> = runs.iter().map(|r| Run { slot: r.0, pos: r.2, tokens: r.1 }).collect();
        Some(self.step_runs(&runs).expect("CUDA qwen35 verify of several sequences"))
    }
    fn draft_slots(&self, seqs: &[(usize, u32, usize)], most: usize) -> Option<Vec<Vec<(u32, f32)>>> {
        if !self.drafts_beside_slots() { return None; }
        Some(self.draft_together(seqs, most).expect("CUDA qwen35 drafts of several sequences"))
    }
    fn drafts_beside_slots(&self) -> bool { self.multi.is_some() && self.has_dflash() }
    fn prefill_between(&self) -> usize { if self.multi.is_some() { self.opts.chunk } else { self.opts.chunk.min(256) } }
    fn prefill_shares(&self, chunks: &[usize]) -> bool { self.shares_pass(chunks) }
    fn prefill_slots(&self, jobs: &[(usize, &[u32], usize)]) -> bool {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return false; }
        self.read_together(jobs).expect("CUDA qwen35 prefill of several prompts");
        true
    }
    fn pause_prefill(&self, on: bool) { self.pause.set(on && self.multi.is_some()); }
    fn prefill_paused(&self) -> bool { self.paused.borrow().is_some() }
    fn prefill_within(&self, time: std::time::Duration, some: bool) -> bool { self.parts_within(time, some) }
    fn prefill_aside_rows(&self) -> usize { self.aside_rows() }
    fn prefill_aside(&self, on: bool) -> bool { self.set_aside(on).expect("CUDA qwen35 prefill beside another") }
    fn resume_prefill(&self) { self.resume_paused().expect("CUDA qwen35 prefill") }
    fn reset_slot(&self, s: usize) { CudaSsm::reset_slot(self, s) }
    fn hold_slot(&self, s: usize, rows: usize) -> bool { self.hold(s, rows).expect("CUDA qwen35 memory") }
    fn grow_slot(&self, s: usize, rows: usize) -> bool { self.grow(s, rows).inspect_err(|e| eprintln!("  a sequence ends here: {e}")).is_ok() }
    fn release_slot(&self, s: usize) { self.let_go(s) }
    fn with_slot(&self, s: usize, f: &mut dyn FnMut()) -> bool {
        if s >= self.max_slots() { return false; }
        let before = self.cur_slot.replace(s);
        f();
        self.cur_slot.set(before);
        true
    }
    fn prefill_slot(&self, s: usize, tokens: &[u32], base_pos: usize) -> bool {
        self.with_slot(s, &mut || self.prefill(tokens, base_pos))
    }
    fn prefill_embeds_slot(&self, s: usize, tokens: &[u32], x: &[f32], base_pos: usize, pos3: Option<&[[u32; 4]]>) -> bool {
        let mut taken = false;
        self.with_slot(s, &mut || taken = self.prefill_embeds(tokens, x, base_pos, pos3)) && taken
    }

    fn forward_id(&self, token: u32, pos: usize) -> u32 {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return u32::MAX; }
        self.decode_id(token, pos).expect("CUDA qwen35 decode")
    }

    fn has_mtp(&self) -> bool { self.has_mtp_block() }
    fn mtp_catch_up(&self, pos: usize) -> usize { self.mtp.as_ref().map_or(0, |m| pos.saturating_sub(m.synced.get())) }

    fn mtp_step_cost(&self) -> Option<f64> { self.dflash_step_cost() }

    fn mtp_step_committed(&self, cur: u32, pos: usize) -> Option<Vec<u32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return None; }
        Some(self.mtp_step(cur, pos).expect("CUDA qwen35 MTP step"))
    }

    fn forward_batch_ids(&self, tokens: &[u32], base_pos: usize) -> Option<Vec<u32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) || !spec_wire::lookup_wanted() || tokens.len() > spec_wire::max_rows() { return None; }
        Some(self.verify_ids(tokens, base_pos).expect("CUDA qwen35 verify"))
    }

    fn forward_logits(&self, token: u32, pos: usize) -> Option<Vec<f32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return None; }
        Some(self.step_logits(token, pos).expect("CUDA qwen35 decode"))
    }
}

// =============================== vision tower ===============================

/// What [`CudaSsm::encode_image_trace`] returns.
pub struct VitOut {
    pub grid: (usize, usize),
    /// `[n_pos, d_v]` after `v.post_ln`, permuted token order.
    pub post_ln: Vec<f32>,
    /// Residual after each block (`want_layers`), `[n_pos, d_v]` each.
    pub layer_out: Vec<Vec<f32>>,
    /// Projector output, `[n_merged, proj_dim]` — what the decoder consumes.
    pub out: Vec<f32>,
}

struct VBlock {
    ln1: (CuBuf, CuBuf),
    ln2: (CuBuf, CuBuf),
    qkv: Lin,
    qkv_b: CuBuf,
    o: Lin,
    o_b: CuBuf,
    up: Lin,
    up_b: CuBuf,
    down: Lin,
    down_b: CuBuf,
}

/// The qwen3vl ViT + merger on CUDA, transcribed from `ojas_cpu::cpu_vit::CpuVit::forward`
/// (and dispatched like Metal's `encode_vit`).
pub struct CudaVit {
    pub n_embd: usize,
    pub n_layers: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub patch: usize,
    pub channels: usize,
    pub pos_side: usize,
    pub merge: usize,
    pub proj_dim: usize,
    pub eps: f32,
    patch_w: Lin,
    patch_b: CuBuf,
    pos_embd: Vec<f32>,
    blocks: Vec<VBlock>,
    post_ln: (CuBuf, CuBuf),
    mm0: (Lin, CuBuf),
    mm2: (Lin, CuBuf),
}

const VIT_ROPE_BASE: f32 = 10000.0;

impl CudaVit {
    pub fn load(gpu: &CudaGpu, g: &mut Gguf) -> Result<CudaVit> {
        ensure!(g.arch() == "clip", "vision tower needs general.architecture=clip (got {})", g.arch());
        let mu = |g: &Gguf, k: &str| g.meta_u32(&format!("clip.vision.{k}")).unwrap_or(0) as usize;
        let n_embd = mu(g, "embedding_length");
        let n_layers = mu(g, "block_count");
        let n_head = mu(g, "attention.head_count");
        let ffn = mu(g, "feed_forward_length");
        let patch = mu(g, "patch_size");
        let image_size = mu(g, "image_size");
        let proj_dim = mu(g, "projection_dim");
        let merge = mu(g, "spatial_merge_size").max(1);
        let eps = g.meta_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        ensure!(n_embd > 0 && n_layers > 0 && n_head > 0 && patch > 0 && image_size > 0, "mmproj is missing clip.vision.* metadata");
        let head_dim = n_embd / n_head;
        ensure!(head_dim % 8 == 0 && head_dim <= 512, "the CUDA tower's attention takes a head_dim that is a multiple of 8 up to 512 (got {head_dim})");
        ensure!(merge == 2, "only spatial_merge_size=2 is implemented (got {merge})");
        ensure!(!g.int_arr("clip.vision.is_deepstack_layers").is_some_and(|v| v.iter().any(|&b| b != 0)),
            "this mmproj declares deepstack layers; the CUDA tower does not implement deepstack");
        let pos_side = image_size / patch;

        let lin = |g: &mut Gguf, name: &str| -> Result<Lin> {
            let (dims, ty, bytes) = g.read_tensor(name).with_context(|| format!("reading {name}"))?;
            let k = dims.first().copied().unwrap_or(1) as usize;
            let b = match ty {
                1 => bytes,
                0 => bytes_f32(&bytes).iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect(),
                t => bail!("{name}: unsupported GGUF type {t}"),
            };
            let n = b.len() / 2 / k.max(1);
            Lin::f16(gpu, &b, n, k)
        };
        let vf = |g: &mut Gguf, name: &str| -> Result<CuBuf> { gpu.upload_bytes(&f32_bytes(&read_f32_tensor(g, name)?)) };
        let ln = |g: &mut Gguf, n: &str| -> Result<(CuBuf, CuBuf)> { Ok((vf(g, &format!("{n}.weight"))?, vf(g, &format!("{n}.bias"))?)) };

        // patch embed: fold the two temporal convs in f32, store f16 (the oracle's tier)
        let (pdims, _, _) = g.read_tensor("v.patch_embd.weight").context("reading v.patch_embd.weight")?;
        ensure!(pdims.len() == 4, "v.patch_embd.weight: expected 4-D, got {pdims:?}");
        let channels = pdims[2] as usize;
        let w0 = read_f32_tensor(g, "v.patch_embd.weight")?;
        let w1 = read_f32_tensor(g, "v.patch_embd.weight.1")?;
        let folded = ojas_cpu::cpu_vit::fold_patch_weights(&w0, &w1)?;
        let fb: Vec<u8> = folded.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
        let kpatch = channels * patch * patch;
        let patch_w = Lin::f16(gpu, &fb, n_embd, kpatch)?;

        let mut blocks_v = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            blocks_v.push(VBlock {
                ln1: ln(g, &p("ln1"))?,
                ln2: ln(g, &p("ln2"))?,
                qkv: lin(g, &p("attn_qkv.weight"))?,
                qkv_b: vf(g, &p("attn_qkv.bias"))?,
                o: lin(g, &p("attn_out.weight"))?,
                o_b: vf(g, &p("attn_out.bias"))?,
                up: lin(g, &p("ffn_up.weight"))?,
                up_b: vf(g, &p("ffn_up.bias"))?,
                down: lin(g, &p("ffn_down.weight"))?,
                down_b: vf(g, &p("ffn_down.bias"))?,
            });
        }
        let pos_embd = read_f32_tensor(g, "v.position_embd.weight")?;
        ensure!(pos_embd.len() == pos_side * pos_side * n_embd, "v.position_embd.weight size mismatch");
        let v = CudaVit {
            n_embd, n_layers, n_head, head_dim, ffn, patch, channels, pos_side, merge, proj_dim, eps,
            patch_w,
            patch_b: vf(g, "v.patch_embd.bias")?,
            pos_embd,
            blocks: blocks_v,
            post_ln: ln(g, "v.post_ln")?,
            mm0: (lin(g, "mm.0.weight")?, vf(g, "mm.0.bias")?),
            mm2: (lin(g, "mm.2.weight")?, vf(g, "mm.2.bias")?),
        };
        ensure!(v.mm0.0.k == n_embd * merge * merge, "mm.0 takes {} but the 2x2 merge gives {}", v.mm0.0.k, n_embd * merge * merge);
        ensure!(v.mm2.0.n == proj_dim, "mm.2 outputs {} but projection_dim is {proj_dim}", v.mm2.0.n);
        Ok(v)
    }

    fn encode(&self, m: &CudaSsm, img: &[f32], width: usize, height: usize, want_layers: bool) -> Result<VitOut> {
        use ojas_cpu::cpu_vit::{merge_permutation, mrope_positions, resize_position_embeddings};
        let gpu = &m.gpu;
        let (p, dv, hd, nh) = (self.patch, self.n_embd, self.head_dim, self.n_head);
        let step = p * self.merge;
        ensure!(width > 0 && height > 0 && width % step == 0 && height % step == 0,
            "image {width}x{height} must be a non-zero multiple of patch_size*merge = {step}");
        ensure!(img.len() == self.channels * width * height, "image buffer has {} values, expected {}x{height}x{width}", img.len(), self.channels);
        let (pw, ph) = (width / p, height / p);
        let n_pos = pw * ph;
        let n_mm = n_pos / (self.merge * self.merge);
        let kpatch = self.channels * p * p;
        let kmm = dv * self.merge * self.merge;
        let mmh = self.mm0.0.n;
        let pd = self.proj_dim;

        let f = |n: usize| gpu.alloc_bytes(n * 4);
        let imgb = gpu.upload_bytes(&f32_bytes(img))?;
        let rowsb = f((n_pos * kpatch).max(n_mm * mmh))?;
        let x = f(n_pos * dv)?;
        let hb = f(n_pos * dv)?;
        let qkv = f(n_pos * 3 * dv)?;
        let q = f(n_pos * dv)?;
        let kb = f(n_pos * dv)?;
        let vb = f(n_pos * dv)?;
        // The tensor-core kernels are compiled for head_dim 64; any other width streams
        // every key through `attention_m_bidir_span` over one whole-sequence span.
        let attn_mode = if hd == 64 { m.opts.vit_attn } else { VitAttn::F16 };
        let span = if hd == 64 { None } else { Some(gpu.upload_bytes(&u32s_bytes(&vec![0u32, n_pos as u32].repeat(n_pos)))?) };
        let halves = |on: bool| -> Result<Option<CuBuf>> { if on { Ok(Some(gpu.alloc_bytes((n_pos + 64) * dv * 2)?)) } else { Ok(None) } };
        let khb = halves(attn_mode != VitAttn::F32)?;
        let vhb = halves(attn_mode != VitAttn::F32)?;
        let klb = halves(attn_mode == VitAttn::X3)?;
        let vlb = halves(attn_mode == VitAttn::X3)?;
        let ffnb = f((n_pos * self.ffn).max(n_mm * mmh))?;
        let outb = f(n_mm * pd)?;
        let lo_need = n_pos * self.ffn.max(3 * dv).max(kpatch);

        // position embedding, resized and permuted on the host (as Metal)
        let perm = merge_permutation(pw, ph);
        let pe = resize_position_embeddings(&self.pos_embd, dv, self.pos_side, pw, ph);
        let mut pe_perm = vec![0f32; n_pos * dv];
        for (dst, &src) in perm.iter().enumerate() {
            pe_perm[dst * dv..(dst + 1) * dv].copy_from_slice(&pe[src * dv..(src + 1) * dv]);
        }
        let peb = gpu.upload_bytes(&f32_bytes(&pe_perm))?;
        let mut desc: Vec<u32> = vec![(hd / 4) as u32; 4];
        for pp in mrope_positions(pw, ph) {
            desc.extend(pp.iter().map(|&v| v as u32));
        }
        let mposb = gpu.upload_bytes(&u32s_bytes(&desc))?;
        let vctl = gpu.upload_bytes(&u32s_bytes(&[0, n_pos as u32]))?;

        // the matmul helper needs a split-lo buffer as large as the widest [n_pos, k] input
        let lo = if m.opts.gemm == GemmMode::Split { Some(f(lo_need)?) } else { None };
        let mmv = |xb: &CuBuf, w: &Lin, yb: &CuBuf, rows: usize, accum: bool| -> Result<()> {
            let (k, n) = (w.k as u32, w.n as u32);
            let Repr::F16(wb) = &w.w else { bail!("the vision tower's weights are held in f16") };
            if m.opts.gemm == GemmMode::Exact {
                ensure!(!accum, "exact ViT matmuls do not accumulate");
                return m.k("gemv_m_f16", &[(xb, 0), (wb, 0), (yb, 0)], &[k, n, rows as u32], [blocks(w.n, 8), 1, 1], [256, 1, 1]);
            }
            let grid = [blocks(w.n, 128), blocks(rows, 128), 1];
            m.k("gemm_mm_f16", &[(xb, 0), (wb, 0), (yb, 0)], &[k, n, accum as u32, rows as u32], grid, [256, 1, 1])?;
            if let Some(lo) = &lo {
                let tot = rows * w.k;
                m.k("q35_split_lo", &[(xb, 0), (lo, 0)], &[tot as u32], [blocks(tot, 256), 1, 1], [256, 1, 1])?;
                m.k("gemm_mm_f16", &[(lo, 0), (wb, 0), (yb, 0)], &[k, n, 1, rows as u32], grid, [256, 1, 1])?;
            }
            Ok(())
        };
        let el = |n: usize| [blocks(n, 256), 1, 1];
        let bias = |buf: &CuBuf, b: &CuBuf, nn: usize, tot: usize| -> Result<()> {
            m.k("add_rowbias_m", &[(buf, 0), (b, 0)], &[nn as u32, tot as u32], el(tot), [256, 1, 1])
        };
        let (d32, np) = (dv as u32, n_pos as u32);
        let tot = n_pos * dv;

        // 1. patch embed
        m.k("vit_patchify", &[(&imgb, 0), (&rowsb, 0)],
            &[width as u32, height as u32, self.channels as u32, p as u32, (n_pos * kpatch) as u32], el(n_pos * kpatch), [256, 1, 1])?;
        mmv(&rowsb, &self.patch_w, &hb, n_pos, false)?;
        // 2. 2x2 permute before block 0
        m.k("vit_merge_permute", &[(&hb, 0), (&x, 0)], &[d32, pw as u32, tot as u32], el(tot), [256, 1, 1])?;
        // 3. + patch bias, + position embedding
        bias(&x, &self.patch_b, dv, tot)?;
        bias(&x, &peb, tot, tot)?;

        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut layer_out = Vec::new();
        let tmp = if m.opts.gemm == GemmMode::Exact { Some(f(n_pos * dv.max(self.ffn))?) } else { None };
        // x += W·a (+ bias): accumulate on the GEMM, or via a temp in exact mode
        let proj_acc = |a: &CuBuf, w: &Lin, b: &CuBuf| -> Result<()> {
            match &tmp {
                Some(t) => {
                    mmv(a, w, t, n_pos, false)?;
                    bias(t, b, dv, tot)?;
                    m.k("add_inplace", &[(&x, 0), (t, 0)], &[tot as u32], el(tot), [256, 1, 1])
                }
                None => {
                    mmv(a, w, &x, n_pos, true)?;
                    bias(&x, b, dv, tot)
                }
            }
        };
        for blk in &self.blocks {
            m.k("vit_layernorm_m", &[(&x, 0), (&blk.ln1.0, 0), (&hb, 0), (&blk.ln1.1, 0)], &[d32, self.eps.to_bits()], [np, 1, 1], [256, 1, 1])?;
            mmv(&hb, &blk.qkv, &qkv, n_pos, false)?;
            bias(&qkv, &blk.qkv_b, 3 * dv, 3 * tot)?;
            m.k("vit_qkv_split", &[(&qkv, 0), (&q, 0), (&kb, 0), (&vb, 0)], &[d32, tot as u32], el(tot), [256, 1, 1])?;
            let pairs = n_pos * nh * (hd / 2);
            for tgt in [&q, &kb] {
                m.k("vit_rope", &[(tgt, 0), (&mposb, 0)], &[hd as u32, VIT_ROPE_BASE.to_bits(), d32, np], el(pairs), [256, 1, 1])?;
            }
            let (grid, block) = kernels::attn_bidir::mma_bidir_launch(nh as u32, np);
            match (attn_mode, &khb, &vhb, &klb, &vlb) {
                (VitAttn::F32, ..) => {
                    // f32 Q/K/V, bidirectional: q35_attn_64 with causal = 0, group 1
                    let rpt = kernels::qwen35::attn_rows_per_block(1) as usize;
                    m.k("q35_attn_64", &[(&q, 0), (&kb, 0), (&vb, 0), (&hb, 0), (&q, 0), (&q, 0), (&vctl, 0)],
                        &[d32, np, 1, nh as u32, np, 0, scale.to_bits()], [blocks(n_pos, rpt), nh as u32, 1], [128, 1, 1])?;
                }
                (VitAttn::F16, Some(kh), Some(vh), _, _) => {
                    m.k("copy_f32_half", &[(&kb, 0), (kh, 0)], &[tot as u32], el(tot), [256, 1, 1])?;
                    m.k("copy_f32_half", &[(&vb, 0), (vh, 0)], &[tot as u32], el(tot), [256, 1, 1])?;
                    match &span {
                        None => m.k("attention_m_mma_bidir_64", &[(&q, 0), (kh, 0), (vh, 0), (&hb, 0)],
                            &[hd as u32, d32, np, 1, scale.to_bits(), nh as u32, np], grid, block)?,
                        Some(sp) => m.k("attention_m_bidir_span", &[(&q, 0), (kh, 0), (vh, 0), (&hb, 0), (sp, 0)],
                            &[hd as u32, d32, np, 1, scale.to_bits(), nh as u32], [(n_pos * nh) as u32, 1, 1], [256, 1, 1])?,
                    }
                }
                (VitAttn::X3, Some(kh), Some(vh), Some(kl), Some(vl)) => {
                    m.k("q35_split_half", &[(&kb, 0), (kh, 0), (kl, 0)], &[tot as u32], el(tot), [256, 1, 1])?;
                    m.k("q35_split_half", &[(&vb, 0), (vh, 0), (vl, 0)], &[tot as u32], el(tot), [256, 1, 1])?;
                    m.k("q35_vattn_x3_64", &[(&q, 0), (kh, 0), (kl, 0), (vh, 0), (vl, 0), (&hb, 0)],
                        &[d32, np, 1, scale.to_bits(), nh as u32, np], grid, block)?;
                }
                _ => unreachable!("attention buffers are allocated for the mode"),
            }
            proj_acc(&hb, &blk.o, &blk.o_b)?;
            m.k("vit_layernorm_m", &[(&x, 0), (&blk.ln2.0, 0), (&hb, 0), (&blk.ln2.1, 0)], &[d32, self.eps.to_bits()], [np, 1, 1], [256, 1, 1])?;
            mmv(&hb, &blk.up, &ffnb, n_pos, false)?;
            bias(&ffnb, &blk.up_b, self.ffn, n_pos * self.ffn)?;
            m.k("vit_gelu", &[(&ffnb, 0), (&ffnb, 0)], &[(n_pos * self.ffn) as u32], el(n_pos * self.ffn), [256, 1, 1])?;
            proj_acc(&ffnb, &blk.down, &blk.down_b)?;
            if want_layers {
                let mut b = vec![0u8; tot * 4];
                gpu.read_bytes(&x, 0, &mut b)?;
                layer_out.push(bytes_f32(&b));
            }
        }
        // 5. post-LN in place, projector over the 2x2-merged rows (a reshape of x)
        m.k("vit_layernorm_m", &[(&x, 0), (&self.post_ln.0, 0), (&x, 0), (&self.post_ln.1, 0)], &[d32, self.eps.to_bits()], [np, 1, 1], [256, 1, 1])?;
        debug_assert_eq!(self.mm0.0.k, kmm);
        mmv(&x, &self.mm0.0, &ffnb, n_mm, false)?;
        bias(&ffnb, &self.mm0.1, mmh, n_mm * mmh)?;
        m.k("vit_gelu", &[(&ffnb, 0), (&rowsb, 0)], &[(n_mm * mmh) as u32], el(n_mm * mmh), [256, 1, 1])?;
        mmv(&rowsb, &self.mm2.0, &outb, n_mm, false)?;
        bias(&outb, &self.mm2.1, pd, n_mm * pd)?;

        let mut b = vec![0u8; tot * 4];
        gpu.read_bytes(&x, 0, &mut b)?;
        let post_ln = bytes_f32(&b);
        let mut b = vec![0u8; n_mm * pd * 4];
        gpu.read_bytes(&outb, 0, &mut b)?;
        Ok(VitOut { grid: (pw, ph), post_ln, layer_out, out: bytes_f32(&b) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunk_asked_for_is_the_only_one_tried() {
        assert_eq!(chunk_sizes(512, (12, 0)), [512]);
        assert_eq!(chunk_sizes(9000, (8, 6)), [4096]);
        assert_eq!(chunk_sizes(0, (8, 6)), [1024, 512, 256, 128]);
        assert_eq!(chunk_sizes(0, (12, 0)), [2048, 1024, 512, 256, 128]);
    }

    /// Every key of every context size is in a split, for a recorded step (sizes from the cache
    /// alone, or from the card's own rule) and for rows verified together, whose keys are split as
    /// they are for each row alone.
    #[test]
    fn splits_reach_every_key_and_a_row_is_split_alike_in_any_company() {
        for context in (16usize..=1100).chain([4096, 8192, 33000]) {
            let (n, k) = split_plan(false, context);
            assert!(n * k.unwrap() >= context);
            let (n, k) = split_plan(true, context);
            assert!(k.is_none() && n <= SPLITS);
            for total in (1..=context.min(300)).chain([context / 2 + 1, context]) {
                let c = keys_per_split(total, n);
                assert!(n * c >= total && total.div_ceil(c) <= n && (c == 32 || n * c / 2 < total), "{context}: {total} keys in {n} x {c}");
            }
        }
        let n = SPLITS;
        for base in [0, 2030, 2047, 2048, 4090, 4095, 8180, 16383] {
            for m in 1..=16 {
                let (mut at, mut runs) = (0, 0);
                while at < m {
                    let k = alike(base, at, m, n);
                    for r in at..at + k { assert_eq!(keys_per_split(base + r + 1, n), keys_per_split(base + at + 1, n), "base {base}, row {r} of {m}"); }
                    at += k;
                    runs += 1;
                }
                assert!(at == m && runs <= 2);
            }
        }
    }

    #[test]
    fn a_given_run_is_cut_at_chunk_boundaries() {
        // Rows 3..7 of width 2: row r holds [r, -r].
        let x: Vec<f32> = (3..7).flat_map(|r| [r as f32, -(r as f32)]).collect();
        let given = [(3usize, x.as_slice())];
        assert_eq!(given_inside(&given, 2, 0..4), vec![(3, &[3.0, -3.0][..])]);
        assert_eq!(given_inside(&given, 2, 4..8), vec![(0, &[4.0, -4.0, 5.0, -5.0, 6.0, -6.0][..])]);
        assert_eq!(given_inside(&given, 2, 2..12), vec![(1, x.as_slice())]);
        assert!(given_inside(&given, 2, 7..9).is_empty() && given_inside(&given, 2, 0..3).is_empty());
    }
}
