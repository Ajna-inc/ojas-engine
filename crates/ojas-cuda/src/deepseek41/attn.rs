//! One `deepseek41` attention layer on the device, run in chunks of tokens over persistent
//! state. The CPU oracle is `ojas_cpu::cpu_ds41_attn`; the weights are the oracle's host
//! structures (f32), uploaded once.
//!
//! State per layer: an f16 ring of the last `window + max_chunk` key rows (row `pos % cap`), for
//! the layers that write compressed rows an f16 store of those rows, a separate contiguous f16
//! store of the index keys, and the compressor carry (the last incomplete group's projected rows).
//! Visibility is derived from positions inside the kernels, per call: no mask is ever cached, so
//! a short last chunk cannot see stale rows.
//!
//! Head width 512 (the real model) runs the tensor-core attention (`ds41_attn_tc` + merge) for
//! decode and prefill alike; other widths use the scalar kernel. The key/value rows are f16, or
//! int8 with a scale per 64 values (`Ds41Opts::kv_q8`, 528 bytes a row instead of 1024). The
//! projections are f32 (the oracle's weights) or f16 (`Ds41Opts::f16_weights`, tensor-core GEMM
//! for prefill and a row-sharing GEMV for decode). The indexer scores a tile of queries against all
//! visible rows at once and keeps the scratch under [`SCORE_BUDGET`] bytes by splitting the
//! chunk's queries, so no `[T, n_rows]` buffer exists.

use anyhow::{bail, ensure, Result};
use std::cell::RefCell;
use std::time::Instant;
use ojas_core::{Device, KernelRuntime};
use ojas_cpu::cpu_ds41_attn::{Dims, LayerMode, LayerSpec, LayerWeights, RopeParams};

use crate::{CuBuf, CudaGpu};

/// The kernel family every function here needs.
pub const FAMILY: &str = "deepseek41_attn";
/// Families a layer with `f16_weights` also needs.
pub const FAMILY_GEMM: &str = "gemm_f16";

/// Scratch the indexer may use for scores of a tile of queries.
pub const SCORE_BUDGET: usize = 192 << 20;

/// The public name of a layer runner (the contract the layer runner builds on).
pub type Ds41Attn = Ds41AttnLayer;

#[derive(Clone, Copy, Debug, Default)]
pub struct Ds41Opts {
    /// Keep the projection matrices as f16 (the oracle's f32 otherwise).
    pub f16_weights: bool,
    /// Store key/value rows as int8 with a per-64 scale (head width 512 only).
    pub kv_q8: bool,
}

enum Wt {
    F32(CuBuf),
    F16(CuBuf),
    /// A block-quantised matrix in its file layout (`ty` 8 = Q8_0, 13 = Q5_K, 14 = Q6_K), row-major
    /// `[n][k]`, read in place by the quantised GEMV / GEMM kernels.
    Q { buf: CuBuf, ty: u32, k: usize, n: usize },
}

/// A matrix as the file stores it: raw bytes of a tensor type (8, 13, 14 or BF16 = 30).
pub struct RawMat {
    pub ty: u32,
    /// Row length (the input width) and row count.
    pub k: usize,
    pub n: usize,
    pub bytes: Vec<u8>,
}

/// Compressor weights in file format (`wgate` only at ratio > 1).
pub struct FileComp {
    pub wkv: RawMat,
    pub wgate: Option<RawMat>,
    pub norm: Vec<f32>,
    pub ik_w: Vec<f32>,
    pub ik_norm: Vec<f32>,
}

pub struct FileIndex {
    pub wq_b: RawMat,
    pub proj: RawMat,
}

/// One layer's attention tensors as stored in the model file: the projections keep their file
/// bytes on the card (Q8_0 / Q5_K / Q6_K read in place, BF16 held as f16), the norms are f32.
pub struct FileWeights {
    pub wq_a: RawMat,
    pub q_norm: Vec<f32>,
    pub wq_b: RawMat,
    pub wkv: RawMat,
    pub kv_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub wo_a: RawMat,
    pub wo_b: RawMat,
    pub comp: Option<FileComp>,
    pub index: Option<FileIndex>,
}

impl Wt {
    fn from_raw(g: &CudaGpu, m: &RawMat) -> Result<Self> {
        match m.ty {
            8 | 13 | 14 => {
                ensure!(m.k % 32 == 0, "quantised matrix width {} must be a multiple of 32", m.k);
                Ok(Wt::Q { buf: g.upload_bytes(&m.bytes)?, ty: m.ty, k: m.k, n: m.n })
            }
            30 => {
                ensure!(m.bytes.len() == m.k * m.n * 2, "BF16 matrix has {} bytes, expected {}", m.bytes.len(), m.k * m.n * 2);
                let mut h = Vec::with_capacity(m.k * m.n);
                for b in m.bytes.chunks_exact(2) {
                    let v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                    ensure!(v.is_finite() && v.abs() <= 65504.0, "BF16 weight {v} does not fit f16");
                    h.push(half::f16::from_f32(v).to_bits());
                }
                Ok(Wt::F16(g.upload_bytes(bytes_of(&h))?))
            }
            0 => {
                let v: Vec<f32> = m.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                Wt::new(g, &v, true)
            }
            1 => {
                ensure!(m.bytes.len() == m.k * m.n * 2, "F16 matrix size mismatch");
                Ok(Wt::F16(g.upload_bytes(&m.bytes)?))
            }
            t => bail!("attention weight type {t} has no kernel (supported: F32, F16, BF16, Q8_0, Q5_K, Q6_K)"),
        }
    }

    /// Bytes of one row.
    fn q_row_bytes(ty: u32, k: usize) -> usize {
        match ty {
            8 => k / 32 * 34,
            13 => k / 256 * 176,
            _ => k / 256 * 210,
        }
    }
}

impl Wt {
    fn new(g: &CudaGpu, v: &[f32], f16: bool) -> Result<Self> {
        if f16 {
            let h: Vec<u16> = v.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect();
            Ok(Wt::F16(g.upload_bytes(bytes_of(&h))?))
        } else {
            Ok(Wt::F32(g.upload(v)))
        }
    }
}

fn rope_words(p: &RopeParams) -> [u32; 7] {
    [p.base.to_bits(), p.freq_scale.to_bits(), p.ext_factor.to_bits(), p.n_ctx_orig, p.beta_fast.to_bits(), p.beta_slow.to_bits(), p.attn_factor.to_bits()]
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub fn upload_u32(g: &CudaGpu, v: &[u32]) -> Result<CuBuf> {
    g.upload_bytes(bytes_of(v))
}

/// Rotate the last `rope_dim` entries of `n_items` vectors of `hd` in place; item `i` is at
/// position `pos[i / per_pos]`.
#[allow(clippy::too_many_arguments)]
pub fn rope_tail(g: &CudaGpu, enc: &<CudaGpu as Device>::Enc, x: (&CuBuf, u64), pos: &CuBuf, hd: usize, rope_dim: usize,
                 per_pos: usize, n_items: usize, inverse: bool, p: &RopeParams) -> Result<()> {
    let w = rope_words(p);
    let total = (n_items * rope_dim / 2) as u32;
    g.dispatch(enc, "ds41_rope_tail", &[(x.0, x.1), (pos, 0)],
        &[hd as u32, rope_dim as u32, per_pos as u32, n_items as u32, inverse as u32, w[0], w[1], w[2], w[3], w[4], w[5], w[6]],
        [total.div_ceil(256), 1, 1], [256, 1, 1])
}

/// Everything a layer that does not own compressed rows reads from the layer that does.
pub struct Source<'a> {
    pub comp: &'a CuBuf,
    pub ik: &'a CuBuf,
    /// The source layer's per-token selection of this chunk, `[n][top_k]` i32.
    pub topk: Option<&'a CuBuf>,
    /// Candidate blocks of this chunk, `[n][top_blocks]` i32, with the block size.
    pub cand: Option<(&'a CuBuf, usize)>,
}

pub struct ChunkOut {
    /// `[n][d]`
    pub y: CuBuf,
    /// Attention output before the output projection, `[n][n_head * hd]`.
    pub attn: CuBuf,
    /// Full and Reindex layers: `[n][top_k]` i32 ascending, -1 padded.
    pub topk: Option<CuBuf>,
    /// Full layers that make candidates: `[n][top_blocks]` i32.
    pub cand: Option<CuBuf>,
}

struct CParts {
    wkv: Wt,
    wgate: Option<Wt>,
    norm: CuBuf,
    ikw: CuBuf,
    iknorm: CuBuf,
}

struct Parts {
    wq_a: Wt, q_norm: CuBuf, wq_b: Wt, wkv: Wt, kv_norm: CuBuf, sinks: CuBuf, wo_a: Wt, wo_b: Wt,
    comp: Option<CParts>,
    index: Option<(Wt, Wt)>,
}

pub struct Ds41AttnLayer {
    dims: Dims,
    spec: LayerSpec,
    opts: Ds41Opts,
    max_chunk: usize,
    max_rows: usize,
    cap: usize,
    /// Bytes of one key/value row in the ring and the compressed store.
    row_bytes: usize,
    // weights
    wq_a: Wt, q_norm: CuBuf, wq_b: Wt, wkv: Wt, kv_norm: CuBuf, sinks: CuBuf, wo_a: Wt, wo_b: Wt,
    c_wkv: Option<Wt>, c_wgate: Option<Wt>, c_norm: Option<CuBuf>, c_ikw: Option<CuBuf>, c_iknorm: Option<CuBuf>,
    i_wq_b: Option<Wt>, i_proj: Option<Wt>,
    // state
    ring: CuBuf,
    comp: Option<CuBuf>,
    ik: Option<CuBuf>,
    rows: usize,
    carry: usize,
    skv: Option<CuBuf>,
    sgate: Option<CuBuf>,
    // scratch reused between chunks, by slot
    scratch: Vec<Option<CuBuf>>,
    prof: Option<RefCell<Profile>>,
}

struct Profile {
    last: Instant,
    stages: Vec<(&'static str, f64)>,
}

// scratch slots
const S_QR: usize = 0;
const S_Q: usize = 1;
const S_KV: usize = 2;
const S_IQ: usize = 3;
const S_WH: usize = 4;
const S_SCORES: usize = 5;
const S_BMAX: usize = 6;
const S_OP: usize = 7;
const S_MP: usize = 8;
const S_LP: usize = 9;
const S_MID: usize = 10;
const S_XG: usize = 11;
const S_MIDG: usize = 12;
const S_IQA: usize = 13;
const N_SLOTS: usize = 14;

impl Ds41AttnLayer {
    pub fn new(g: &CudaGpu, dims: &Dims, spec: &LayerSpec, w: &LayerWeights, max_chunk: usize, max_rows: usize) -> Result<Self> {
        Self::with_opts(g, dims, spec, w, max_chunk, max_rows, Ds41Opts::default())
    }

    pub fn with_opts(g: &CudaGpu, dims: &Dims, spec: &LayerSpec, w: &LayerWeights, max_chunk: usize, max_rows: usize, opts: Ds41Opts) -> Result<Self> {
        let f16 = opts.f16_weights;
        let up = |v: &[f32]| g.upload(v);
        let wt = |v: &[f32]| Wt::new(g, v, f16);
        let parts = Parts {
            wq_a: wt(&w.wq_a)?, q_norm: up(&w.q_norm), wq_b: wt(&w.wq_b)?, wkv: wt(&w.wkv)?, kv_norm: up(&w.kv_norm),
            sinks: up(&w.sinks), wo_a: wt(&w.wo_a)?, wo_b: wt(&w.wo_b)?,
            comp: match &w.comp {
                Some(c) => Some(CParts {
                    wkv: wt(&c.wkv)?,
                    wgate: c.wgate.as_ref().map(|v| wt(v)).transpose()?,
                    norm: up(&c.norm), ikw: up(&c.ik_w), iknorm: up(&c.ik_norm),
                }),
                None => None,
            },
            index: match &w.index { Some(i) => Some((wt(&i.wq_b)?, wt(&i.proj)?)), None => None },
        };
        Self::assemble(g, dims, spec, parts, max_chunk, max_rows, opts)
    }

    /// A layer whose projections stay in the model file's own formats on the card (Q8_0 / Q5_K /
    /// Q6_K read in place; BF16 held as f16). `opts.f16_weights` is ignored.
    pub fn from_file(g: &CudaGpu, dims: &Dims, spec: &LayerSpec, w: &FileWeights, max_chunk: usize, max_rows: usize, opts: Ds41Opts) -> Result<Self> {
        let up = |v: &[f32]| g.upload(v);
        let parts = Parts {
            wq_a: Wt::from_raw(g, &w.wq_a)?, q_norm: up(&w.q_norm), wq_b: Wt::from_raw(g, &w.wq_b)?, wkv: Wt::from_raw(g, &w.wkv)?,
            kv_norm: up(&w.kv_norm), sinks: up(&w.sinks), wo_a: Wt::from_raw(g, &w.wo_a)?, wo_b: Wt::from_raw(g, &w.wo_b)?,
            comp: match &w.comp {
                Some(c) => Some(CParts {
                    wkv: Wt::from_raw(g, &c.wkv)?,
                    wgate: c.wgate.as_ref().map(|m| Wt::from_raw(g, m)).transpose()?,
                    norm: up(&c.norm), ikw: up(&c.ik_w), iknorm: up(&c.ik_norm),
                }),
                None => None,
            },
            index: match &w.index { Some(i) => Some((Wt::from_raw(g, &i.wq_b)?, Wt::from_raw(g, &i.proj)?)), None => None },
        };
        Self::assemble(g, dims, spec, parts, max_chunk, max_rows, opts)
    }

    fn assemble(g: &CudaGpu, dims: &Dims, spec: &LayerSpec, w: Parts, max_chunk: usize, max_rows: usize, opts: Ds41Opts) -> Result<Self> {
        ensure!(matches!(spec.ratio, 0 | 1 | 2), "compression ratio {} is not supported (0, 1 or 2)", spec.ratio);
        ensure!(dims.hd % 32 == 0 && dims.hd <= 512, "head dim {} must be a multiple of 32 and at most 512", dims.hd);
        ensure!(dims.rope_dim % 2 == 0 && dims.rope_dim <= dims.hd, "bad rope dim");
        ensure!(dims.hd == 512 || dims.window + dims.top_k <= 640, "window + top_k must be at most 640 below head width 512");
        ensure!(!opts.kv_q8 || dims.hd == 512, "int8 key/value rows need head width 512");
        ensure!(dims.idx_heads * dims.idx_dim <= 4096 && dims.idx_heads <= 64 && dims.idx_dim <= 128 && dims.idx_dim % 8 == 0, "indexer shape not supported");
        ensure!(dims.n_head % dims.o_groups == 0, "heads must divide into output groups");
        if spec.mode != LayerMode::Window {
            ensure!(spec.ratio != 0, "a layer with compressed rows needs ratio 1 or 2");
        }
        if spec.mode == LayerMode::Full {
            ensure!(w.comp.is_some(), "a Full layer needs compressor weights");
        }
        if matches!(spec.mode, LayerMode::Full | LayerMode::Reindex) {
            ensure!(w.index.is_some(), "an indexing layer needs indexer weights");
        }
        let cap = dims.window + max_chunk;
        let full = spec.mode == LayerMode::Full;
        let r = spec.ratio as usize;
        let row_bytes = if opts.kv_q8 { 528 } else { dims.hd * 2 };
        let has_gate = w.comp.as_ref().is_some_and(|c| c.wgate.is_some());
        let (c_wkv, c_wgate, c_norm, c_ikw, c_iknorm) = match w.comp {
            Some(c) => (Some(c.wkv), c.wgate, Some(c.norm), Some(c.ikw), Some(c.iknorm)),
            None => (None, None, None, None, None),
        };
        let (i_wq_b, i_proj) = match w.index { Some((a, b)) => (Some(a), Some(b)), None => (None, None) };
        Ok(Self {
            dims: dims.clone(),
            spec: spec.clone(),
            opts,
            max_chunk,
            max_rows,
            cap,
            row_bytes,
            wq_a: w.wq_a, q_norm: w.q_norm, wq_b: w.wq_b, wkv: w.wkv, kv_norm: w.kv_norm,
            sinks: w.sinks, wo_a: w.wo_a, wo_b: w.wo_b,
            c_wkv, c_wgate, c_norm, c_ikw, c_iknorm, i_wq_b, i_proj,
            ring: g.alloc_bytes(cap * row_bytes)?,
            comp: if full { Some(g.alloc_bytes(max_rows * row_bytes)?) } else { None },
            ik: if full { Some(g.alloc_bytes(max_rows * dims.idx_dim * 2)?) } else { None },
            rows: 0,
            carry: 0,
            skv: if full { Some(g.alloc_bytes((r + max_chunk) * dims.hd * 4)?) } else { None },
            sgate: if full && has_gate { Some(g.alloc_bytes((r + max_chunk) * dims.hd * 4)?) } else { None },
            scratch: (0..N_SLOTS).map(|_| None).collect(),
            prof: None,
        })
    }

    /// Forget the sequence: the next chunk starts at position 0 (the ring and the stores are
    /// rewritten as it goes; visibility comes from positions, so nothing needs clearing).
    pub fn reset_state(&mut self) {
        self.rows = 0;
        self.carry = 0;
    }

    /// Bytes of the weights on the card.
    pub fn weight_bytes(&self) -> usize {
        let wb = |w: &Wt| match w {
            Wt::F32(b) | Wt::F16(b) => b.len(),
            Wt::Q { buf, .. } => buf.len(),
        };
        let o = |w: &Option<Wt>| w.as_ref().map_or(0, wb);
        wb(&self.wq_a) + wb(&self.wq_b) + wb(&self.wkv) + wb(&self.wo_a) + wb(&self.wo_b)
            + o(&self.c_wkv) + o(&self.c_wgate) + o(&self.i_wq_b) + o(&self.i_proj)
    }

    /// Time the stages of every following `run_chunk` (a device sync between stages).
    pub fn set_profile(&mut self, on: bool) {
        self.prof = on.then(|| RefCell::new(Profile { last: Instant::now(), stages: vec![] }));
    }

    /// Milliseconds per stage since the last call (stage order of first appearance).
    pub fn take_stage_ms(&mut self) -> Vec<(&'static str, f64)> {
        match &self.prof {
            Some(p) => std::mem::take(&mut p.borrow_mut().stages),
            None => vec![],
        }
    }

    fn stage(&self, g: &CudaGpu, name: &'static str) {
        if let Some(p) = &self.prof {
            let _ = g.sync();
            let mut p = p.borrow_mut();
            let ms = p.last.elapsed().as_secs_f64() * 1e3;
            match p.stages.iter_mut().find(|s| s.0 == name) {
                Some(s) => s.1 += ms,
                None => p.stages.push((name, ms)),
            }
            p.last = Instant::now();
        }
    }

    /// Compressed rows written so far (Full layers).
    pub fn rows_written(&self) -> usize {
        self.rows
    }

    /// The compressed row store and the index key store (Full layers).
    pub fn stores(&self) -> Option<(&CuBuf, &CuBuf)> {
        Some((self.comp.as_ref()?, self.ik.as_ref()?))
    }

    /// Bytes of one key/value row as stored (1024 for f16, 528 for int8 at head width 512).
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Device bytes held by this layer's caches and carry (not the weights, not the scratch).
    pub fn state_bytes(&self) -> usize {
        let hd = self.dims.hd;
        self.cap * self.row_bytes
            + self.comp.as_ref().map_or(0, |_| self.max_rows * (self.row_bytes + self.dims.idx_dim * 2))
            + self.skv.as_ref().map_or(0, |_| (self.spec.ratio as usize + self.max_chunk) * hd * 4)
    }

    /// Benchmark setup: pretend `rows` compressed rows exist (Full layers) and fill the ring and the
    /// stores with random but finite data. Positions after this must start at `rows * ratio`.
    pub fn bench_fill(&mut self, g: &CudaGpu, rows: usize, seed: u64) -> Result<()> {
        ensure!(rows <= self.max_rows, "rows exceed the allocated store");
        let mut s = seed | 1;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let fill_rows = |n: usize, q8: bool, dim: usize, rnd: &mut dyn FnMut() -> f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * if q8 { 528 } else { dim * 2 });
            for _ in 0..n {
                if q8 {
                    for _ in 0..512 { out.push((rnd() * 100.0) as i8 as u8); }
                    for _ in 0..8 { out.extend_from_slice(&half::f16::from_f32(0.01 * (1.0 + rnd().abs())).to_bits().to_le_bytes()); }
                } else {
                    for _ in 0..dim { out.extend_from_slice(&half::f16::from_f32(rnd()).to_bits().to_le_bytes()); }
                }
            }
            out
        };
        let q8 = self.opts.kv_q8;
        let hd = self.dims.hd;
        let ring = fill_rows(self.cap, q8, hd, &mut rnd);
        g.write_bytes(&mut self.ring, 0, &ring)?;
        if let (Some(c), Some(k)) = (self.comp.as_mut(), self.ik.as_mut()) {
            // fill in slices so the host copy stays small
            let step = 8192;
            let mut at = 0;
            while at < rows {
                let n = step.min(rows - at);
                g.write_bytes(c, at * self.row_bytes, &fill_rows(n, q8, hd, &mut rnd))?;
                g.write_bytes(k, at * self.dims.idx_dim * 2, &fill_rows(n, false, self.dims.idx_dim, &mut rnd))?;
                at += n;
            }
            self.rows = rows;
            self.carry = 0;
        }
        Ok(())
    }

    fn slot(&mut self, g: &CudaGpu, i: usize, bytes: usize) -> Result<()> {
        let bytes = bytes.max(16);
        if self.scratch[i].as_ref().is_none_or(|b| b.len() < bytes) {
            self.scratch[i] = None;
            self.scratch[i] = Some(g.alloc_bytes(bytes)?);
        }
        Ok(())
    }

    /// `y[t][r] = w[r] . x[t]` for contiguous rows: x `[nt][cols]`, y `[nt][rows]`, weights at
    /// byte offset `woff`.
    #[allow(clippy::too_many_arguments)]
    fn proj(&self, g: &CudaGpu, enc: &<CudaGpu as Device>::Enc, w: &Wt, woff: u64, x: (&CuBuf, u64), y: (&CuBuf, u64),
            rows: usize, cols: usize, nt: usize) -> Result<()> {
        match w {
            Wt::Q { buf, ty, k, n: _ } => {
                ensure!(*k == cols, "quantised matrix width {k} does not match the input width {cols}");
                if nt == 1 {
                    let xh = g.alloc_bytes(cols * 2)?;
                    g.dispatch(enc, "copy_f32_half", &[(x.0, x.1), (&xh, 0)], &[cols as u32], [(cols as u32).div_ceil(256), 1, 1], [256, 1, 1])?;
                    let name = match ty { 8 => "gemv_q8_0", 13 => "gemv_q5k", _ => "gemv_q6k" };
                    g.dispatch(enc, name, &[(&xh, 0), (buf, woff), (y.0, y.1)], &[cols as u32, rows as u32, 0], [(rows as u32).div_ceil(8), 1, 1], [256, 1, 1])
                } else {
                    let name = match ty { 8 => "gemm_mm_q8_0", 13 => "gemm_mm_q5k", _ => "gemm_mm_q6k" };
                    g.dispatch(enc, name, &[(x.0, x.1), (buf, woff), (y.0, y.1)], &[cols as u32, rows as u32, 0, nt as u32],
                        [(rows as u32).div_ceil(128), (nt as u32).div_ceil(64), 1], [256, 1, 1])
                }
            }
            Wt::F32(wb) => {
                let total = (nt * rows) as u32;
                g.dispatch(enc, "ds41_matvec", &[(wb, woff), (x.0, x.1), (y.0, y.1)],
                    &[rows as u32, cols as u32, nt as u32, cols as u32, rows as u32], [total.div_ceil(8), 1, 1], [256, 1, 1])
            }
            Wt::F16(wb) => {
                if nt <= 16 {
                    for m0 in (0..nt).step_by(8) {
                        let m = (nt - m0).min(8);
                        g.dispatch(enc, "gemv_m_f16", &[(x.0, x.1 + (m0 * cols * 4) as u64), (wb, woff), (y.0, y.1 + (m0 * rows * 4) as u64)],
                            &[cols as u32, rows as u32, m as u32], [(rows as u32).div_ceil(8), 1, 1], [256, 1, 1])?;
                    }
                    Ok(())
                } else {
                    g.dispatch(enc, "gemm_mm_f16", &[(x.0, x.1), (wb, woff), (y.0, y.1)],
                        &[cols as u32, rows as u32, 0, nt as u32], [(rows as u32).div_ceil(128), (nt as u32).div_ceil(128), 1], [256, 1, 1])
                }
            }
        }
    }

    fn weight_bytes_per_elem(&self) -> u64 {
        if matches!(self.wo_a, Wt::F16(_)) { 2 } else { 4 }
    }

    /// Run `n` tokens at positions `p0 .. p0 + n` (normed layer input `a`, `[n][d]` f32). Chunks
    /// must arrive in order and without gaps.
    pub fn run_chunk(&mut self, g: &CudaGpu, a: &CuBuf, p0: usize, n: usize, src: Option<&Source>) -> Result<ChunkOut> {
        let d = self.dims.clone();
        let (hd, rd, hn) = (d.hd, d.rope_dim, d.n_head);
        ensure!(n >= 1 && n <= self.max_chunk, "chunk of {n} tokens exceeds the allocated {}", self.max_chunk);
        let mode = self.spec.mode;
        let ratio = self.spec.ratio as usize;
        let eps = d.rms_eps.to_bits();
        let rp = self.spec.rope.clone();
        let rw = rope_words(&rp);
        match mode {
            LayerMode::Window => {}
            LayerMode::Full => {}
            LayerMode::Reindex => ensure!(src.is_some(), "a Reindex layer needs its source layer's rows"),
            LayerMode::Reuse => ensure!(src.is_some_and(|s| s.topk.is_some()), "a Reuse layer needs its source layer's selection"),
        }
        let tc = hd == 512;
        let nsplit = if tc { (168usize.div_ceil(hn.div_ceil(16) * n)).clamp(1, 10) } else { 1 };
        let rmax = if ratio > 0 { (p0 + n) / ratio } else { 0 };
        let per = hn * hd / d.o_groups;
        // scratch
        self.slot(g, S_QR, n * d.q_rank * 4)?;
        self.slot(g, S_Q, n * hn * hd * 4)?;
        self.slot(g, S_KV, n * hd * 4)?;
        if matches!(mode, LayerMode::Full | LayerMode::Reindex) {
            self.slot(g, S_IQ, n * d.idx_heads * d.idx_dim * 4)?;
            self.slot(g, S_WH, n * d.idx_heads * 4)?;
            self.slot(g, S_IQA, n.div_ceil(16) * d.idx_heads * d.idx_dim * 32)?;
            let r_est = rmax.max(1) + 2;
            let tq = query_tile(SCORE_BUDGET / (r_est * 4), n);
            self.slot(g, S_SCORES, tq * r_est * 4)?;
            if mode == LayerMode::Full {
                if let Some((bs, _)) = self.spec.make_candidates {
                    self.slot(g, S_BMAX, tq * (r_est.div_ceil(bs) + 2) * 4)?;
                }
            }
        }
        if tc {
            self.slot(g, S_OP, n * nsplit * hn * 512 * 4)?;
            self.slot(g, S_MP, n * nsplit * hn * 4)?;
            self.slot(g, S_LP, n * nsplit * hn * 4)?;
        }
        self.slot(g, S_MID, n * d.o_groups * d.o_rank * 4)?;
        if self.opts.f16_weights || matches!(self.wo_a, Wt::Q { .. }) {
            self.slot(g, S_XG, n * hn * hd * 4)?;
            self.slot(g, S_MIDG, n * d.o_groups * d.o_rank * 4)?;
        }

        let pos_h: Vec<u32> = (p0..p0 + n).map(|p| p as u32).collect();
        let pos = upload_u32(g, &pos_h)?;
        let sc = |i: usize| self.scratch[i].as_ref().unwrap();
        let enc = g.begin();
        let norm = |x: &CuBuf, w: &CuBuf, rows: usize, len: usize| -> Result<()> {
            g.dispatch(&enc, "ds41_rmsnorm_rows", &[(x, 0), (w, 0), (x, 0)], &[len as u32, eps], [rows as u32, 1, 1], [256, 1, 1])
        };
        self.stage(g, "setup");

        // q path
        let qr = sc(S_QR);
        self.proj(g, &enc, &self.wq_a, 0, (a, 0), (qr, 0), d.q_rank, d.d, n)?;
        norm(qr, &self.q_norm, n, d.q_rank)?;
        let q = sc(S_Q);
        self.proj(g, &enc, &self.wq_b, 0, (qr, 0), (q, 0), hn * hd, d.q_rank, n)?;
        rope_tail(g, &enc, (q, 0), &pos, hd, rd, hn, n * hn, false, &rp)?;
        // key/value row
        let kv = sc(S_KV);
        self.proj(g, &enc, &self.wkv, 0, (a, 0), (kv, 0), hd, d.d, n)?;
        norm(kv, &self.kv_norm, n, hd)?;
        rope_tail(g, &enc, (kv, 0), &pos, hd, rd, 1, n, false, &rp)?;
        if self.opts.kv_q8 {
            g.dispatch(&enc, "ds41_ring_store_q8", &[(kv, 0), (&pos, 0), (&self.ring, 0)], &[self.cap as u32, n as u32], [n as u32, 1, 1], [256, 1, 1])?;
        } else {
            let total = (n * hd) as u32;
            g.dispatch(&enc, "ds41_ring_store", &[(kv, 0), (&pos, 0), (&self.ring, 0)],
                &[hd as u32, self.cap as u32, n as u32], [total.div_ceil(256), 1, 1], [256, 1, 1])?;
        }
        self.stage(g, "q_kv_proj_rope");

        // compressor (Full)
        let (mut new_rows, mut new_carry) = (self.rows, self.carry);
        if mode == LayerMode::Full {
            let (skv, comp, ik) = (self.skv.as_ref().unwrap(), self.comp.as_ref().unwrap(), self.ik.as_ref().unwrap());
            let off = (self.carry * hd * 4) as u64;
            self.proj(g, &enc, self.c_wkv.as_ref().unwrap(), 0, (a, 0), (skv, off), hd, d.d, n)?;
            if let Some(wg) = &self.c_wgate {
                self.proj(g, &enc, wg, 0, (a, 0), (self.sgate.as_ref().unwrap(), off), hd, d.d, n)?;
            }
            let have = self.carry + n;
            let groups = have / ratio;
            ensure!(self.rows + groups <= self.max_rows, "context exceeds the allocated {} compressed rows", self.max_rows);
            ensure!((p0 - self.carry) % ratio == 0 && (p0 - self.carry) / ratio == self.rows, "chunks must be contiguous");
            if groups > 0 {
                let gate = self.sgate.as_ref().unwrap_or(skv);
                g.dispatch(&enc, "ds41_compress",
                    &[(skv, 0), (gate, 0), (self.c_norm.as_ref().unwrap(), 0), (self.c_ikw.as_ref().unwrap(), 0), (self.c_iknorm.as_ref().unwrap(), 0), (comp, 0), (ik, 0)],
                    &[hd as u32, d.idx_dim as u32, ratio as u32, self.sgate.is_some() as u32, self.rows as u32, rd as u32, eps, rw[0], rw[1], rw[2], rw[3], rw[4], rw[5], rw[6], self.opts.kv_q8 as u32],
                    [groups as u32, 1, 1], [256, 1, 1])?;
            }
            let rem = have - groups * ratio;
            if rem > 0 && groups > 0 {
                let from = (groups * ratio * hd * 4) as u64;
                let cnt = (rem * hd) as u32;
                g.dispatch(&enc, "ds41_copy_f32", &[(skv, from), (skv, 0)], &[cnt], [cnt.div_ceil(256), 1, 1], [256, 1, 1])?;
                if let Some(sg) = &self.sgate {
                    g.dispatch(&enc, "ds41_copy_f32", &[(sg, from), (sg, 0)], &[cnt], [cnt.div_ceil(256), 1, 1], [256, 1, 1])?;
                }
            }
            new_rows = self.rows + groups;
            new_carry = rem;
        }
        self.stage(g, "compress");

        // indexer (Full, Reindex)
        let mut topk_out: Option<CuBuf> = None;
        let mut cand_out: Option<CuBuf> = None;
        if matches!(mode, LayerMode::Full | LayerMode::Reindex) {
            let (comp_ik, rows_avail) = match (mode, src) {
                (LayerMode::Full, _) => (self.ik.as_ref().unwrap(), new_rows),
                (_, Some(s)) => (s.ik, usize::MAX),
                _ => unreachable!(),
            };
            let (ih, id) = (d.idx_heads, d.idx_dim);
            let iq = sc(S_IQ);
            self.proj(g, &enc, self.i_wq_b.as_ref().unwrap(), 0, (sc(S_QR), 0), (iq, 0), ih * id, d.q_rank, n)?;
            rope_tail(g, &enc, (iq, 0), &pos, id, rd, ih, n * ih, false, &rp)?;
            let wh = sc(S_WH);
            self.proj(g, &enc, self.i_proj.as_ref().unwrap(), 0, (a, 0), (wh, 0), ih, d.d, n)?;
            let scale = (1.0 / ((id * ih) as f32).sqrt()).to_bits();
            let mut tk = g.alloc_bytes(n * d.top_k * 4)?;
            let make = if mode == LayerMode::Full { self.spec.make_candidates } else { None };
            let mut cand_buf = match make { Some((_, tb)) => Some(g.alloc_bytes(n * tb * 4)?), None => None };
            let r_max = ((p0 + n) / ratio).min(rows_avail);
            let ra = rows_avail.min(u32::MAX as usize) as u32;
            if r_max > 0 {
                let scores = sc(S_SCORES);
                let stride = (r_max + 1) & !1;
                let tq = query_tile(SCORE_BUDGET / ((rmax + 2) * 4), n);
                let (cand_ptr, n_cand, cblock): (Option<&CuBuf>, usize, usize) = match src {
                    Some(Source { cand: Some((cb, bs)), .. }) if mode == LayerMode::Reindex => (Some(*cb), cand_stride(cb, n)?, *bs),
                    _ => (None, 0, 1),
                };
                let nul = g.alloc_bytes(16)?;
                let tc_ix = id % 16 == 0 && id <= 128;
                if tc_ix {
                    g.dispatch(&enc, "ds41_iq_frag", &[(iq, 0), (sc(S_IQA), 0)], &[n as u32, ih as u32, id as u32],
                        [n.div_ceil(16) as u32, ih as u32, 1], [256, 1, 1])?;
                }
                for t0 in (0..n).step_by(tq) {
                    let cur = tq.min(n - t0);
                    if tc_ix {
                        g.dispatch(&enc, "ds41_index_scores_tc", &[(sc(S_IQA), 0), (wh, 0), (comp_ik, 0), (cand_ptr.unwrap_or(&nul), 0), (scores, 0)],
                            &[ih as u32, id as u32, scale, stride as u32, r_max as u32, n as u32, t0 as u32, n_cand as u32, cblock as u32,
                              cand_ptr.is_some() as u32, cur as u32],
                            [(r_max as u32).div_ceil(128), (cur as u32).div_ceil(16), 1], [128, 1, 1])?;
                    } else {
                        g.dispatch(&enc, "ds41_index_scores_b", &[(iq, 0), (wh, 0), (comp_ik, 0), (cand_ptr.unwrap_or(&nul), 0), (scores, 0)],
                            &[ih as u32, id as u32, scale, stride as u32, p0 as u32, ratio as u32, ra, t0 as u32, n_cand as u32, cblock as u32,
                              cand_ptr.is_some() as u32],
                            [(r_max as u32).div_ceil(128), cur as u32, 1], [128, 1, 1])?;
                    }
                    self.stage(g, "ix_score");
                    if let (Some((bs, tb)), Some(cb)) = (make, &cand_buf) {
                        let nbmax = r_max.div_ceil(bs);
                        let bstride = nbmax + 2;
                        let bmax = sc(S_BMAX);
                        g.dispatch(&enc, "ds41_pool_blocks_b", &[(scores, 0), (bmax, 0)],
                            &[stride as u32, bstride as u32, bs as u32, p0 as u32, ratio as u32, ra, t0 as u32],
                            [(nbmax as u32).div_ceil(128), cur as u32, 1], [128, 1, 1])?;
                        g.dispatch(&enc, "ds41_topk_rows", &[(bmax, 0), (cb, 0)],
                            &[bstride as u32, p0 as u32, ratio as u32, ra, bs as u32, tb as u32, t0 as u32], [cur as u32, 1, 1], [1024, 1, 1])?;
                    }
                    self.stage(g, "ix_pool_cand");
                    g.dispatch(&enc, "ds41_topk_rows", &[(scores, 0), (&tk, 0)],
                        &[stride as u32, p0 as u32, ratio as u32, ra, 1, d.top_k as u32, t0 as u32], [cur as u32, 1, 1], [1024, 1, 1])?;
                    self.stage(g, "ix_topk");
                }
            } else {
                // nothing visible yet: the selection is empty
                let neg: Vec<i32> = vec![-1; n * d.top_k];
                g.write_bytes(&mut tk, 0, bytes_of(&neg))?;
                if let (Some((_, tb)), Some(cb)) = (make, cand_buf.as_mut()) {
                    let neg: Vec<i32> = vec![-1; n * tb];
                    g.write_bytes(cb, 0, bytes_of(&neg))?;
                }
            }
            topk_out = Some(tk);
            cand_out = cand_buf;
        }
        self.stage(g, "indexer");

        // attention
        let (comp_buf, sel_buf, topk_n): (&CuBuf, &CuBuf, usize) = match mode {
            LayerMode::Window => (&self.ring, &pos, 0),
            LayerMode::Full => (self.comp.as_ref().unwrap(), topk_out.as_ref().unwrap(), d.top_k),
            LayerMode::Reindex => (src.unwrap().comp, topk_out.as_ref().unwrap(), d.top_k),
            LayerMode::Reuse => (src.unwrap().comp, src.unwrap().topk.unwrap(), d.top_k),
        };
        let attn = g.alloc_bytes(n * hn * hd * 4)?;
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        if tc {
            let (op, mp, lp) = (sc(S_OP), sc(S_MP), sc(S_LP));
            g.dispatch(&enc, "ds41_attn_tc", &[(q, 0), (&pos, 0), (&self.ring, 0), (comp_buf, 0), (sel_buf, 0), (op, 0), (mp, 0), (lp, 0)],
                &[hn as u32, d.window as u32, self.cap as u32, ratio as u32, topk_n as u32, scale, nsplit as u32, self.opts.kv_q8 as u32],
                [hn.div_ceil(16) as u32, n as u32, nsplit as u32], [256, 1, 1])?;
            g.dispatch(&enc, "ds41_attn_merge", &[(op, 0), (mp, 0), (lp, 0), (&pos, 0), (&self.sinks, 0), (&attn, 0)],
                &[hn as u32, nsplit as u32, rd as u32, rw[0], rw[1], rw[2], rw[3], rw[4], rw[5], rw[6]], [n as u32, hn as u32, 1], [256, 1, 1])?;
        } else {
            g.dispatch(&enc, "ds41_attn", &[(q, 0), (&pos, 0), (&self.ring, 0), (comp_buf, 0), (sel_buf, 0), (&self.sinks, 0), (&attn, 0)],
                &[hd as u32, hn as u32, d.window as u32, self.cap as u32, ratio as u32, topk_n as u32, rd as u32, scale,
                  rw[0], rw[1], rw[2], rw[3], rw[4], rw[5], rw[6]],
                [n as u32, hn as u32, 1], [128, 1, 1])?;
        }
        self.stage(g, "attention");

        // grouped output projection
        let mid = sc(S_MID);
        if matches!(self.wo_a, Wt::F16(_) | Wt::Q { .. }) {
            let (xg, midg) = (sc(S_XG), sc(S_MIDG));
            let rg = |s: &CuBuf, dd: &CuBuf, per_: usize, to: bool| -> Result<()> {
                let tot = (n * d.o_groups * per_) as u32;
                g.dispatch(&enc, "ds41_regroup", &[(s, 0), (dd, 0)], &[n as u32, d.o_groups as u32, per_ as u32, to as u32], [tot.div_ceil(256), 1, 1], [256, 1, 1])
            };
            rg(&attn, xg, per, true)?;
            for gi in 0..d.o_groups {
                let goff = match &self.wo_a {
                    Wt::Q { ty, .. } => (gi * d.o_rank * Wt::q_row_bytes(*ty, per)) as u64,
                    _ => (gi * d.o_rank * per) as u64 * self.weight_bytes_per_elem(),
                };
                self.proj(g, &enc, &self.wo_a, goff,
                    (xg, (gi * n * per * 4) as u64), (midg, (gi * n * d.o_rank * 4) as u64), d.o_rank, per, n)?;
            }
            rg(midg, mid, d.o_rank, false)?;
        } else {
            for gi in 0..d.o_groups {
                let total = (n * d.o_rank) as u32;
                let Wt::F32(wb) = &self.wo_a else { unreachable!() };
                g.dispatch(&enc, "ds41_matvec", &[(wb, (gi * d.o_rank * per * 4) as u64), (&attn, (gi * per * 4) as u64), (mid, (gi * d.o_rank * 4) as u64)],
                    &[d.o_rank as u32, per as u32, n as u32, (hn * hd) as u32, (d.o_groups * d.o_rank) as u32], [total.div_ceil(8), 1, 1], [256, 1, 1])?;
            }
        }
        let y = g.alloc_bytes(n * d.d * 4)?;
        self.proj(g, &enc, &self.wo_b, 0, (mid, 0), (&y, 0), d.d, d.o_groups * d.o_rank, n)?;
        g.submit(enc)?;
        self.stage(g, "out_proj");
        self.rows = new_rows;
        self.carry = new_carry;
        Ok(ChunkOut { y, attn, topk: topk_out, cand: cand_out })
    }
}

/// Queries per scoring tile: as many as `max_q` allows, a multiple of 16 unless the whole chunk fits.
fn query_tile(max_q: usize, n: usize) -> usize {
    if max_q >= n { n } else { (max_q / 16 * 16).max(16).min(n) }
}

fn cand_stride(cb: &CuBuf, n: usize) -> Result<usize> {
    let len = cb.len();
    if len % (4 * n) != 0 {
        bail!("candidate buffer of {len} bytes does not hold {n} tokens");
    }
    Ok(len / (4 * n))
}

/// Read an i32 buffer back.
pub fn read_i32(g: &CudaGpu, b: &CuBuf, n: usize) -> Result<Vec<i32>> {
    let mut raw = vec![0u8; n * 4];
    g.read_bytes(b, 0, &mut raw)?;
    Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Read an f32 buffer back.
pub fn read_f32(g: &CudaGpu, b: &CuBuf, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    g.read_bytes(b, 0, &mut raw)?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Read an f16 buffer back as f32.
pub fn read_f16(g: &CudaGpu, b: &CuBuf, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 2];
    g.read_bytes(b, 0, &mut raw)?;
    Ok(raw.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect())
}

impl Ds41AttnLayer {
    /// Benchmark setup: forget the compressed rows past `rows` (Full layers) without touching the data.
    pub fn bench_reset(&mut self, rows: usize) {
        self.rows = rows;
        self.carry = 0;
    }
}
