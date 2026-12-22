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
//! Not here: quantised weights (all matrices are f32), the tensor-core prefill kernel, and the
//! tiled multi-query scoring (the indexer scores one query at a time into a scratch of one row
//! per visible compressed row, never a `[T, n_rows]` buffer).

use anyhow::{bail, ensure, Result};
use ojas_core::{Device, KernelRuntime};
use ojas_cpu::cpu_ds41_attn::{Dims, LayerMode, LayerSpec, LayerWeights, RopeParams};

use crate::{CuBuf, CudaGpu};

/// The kernel family every function here needs.
pub const FAMILY: &str = "deepseek41_attn";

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

pub struct Ds41AttnLayer {
    dims: Dims,
    spec: LayerSpec,
    max_chunk: usize,
    max_rows: usize,
    cap: usize,
    // weights
    wq_a: CuBuf, q_norm: CuBuf, wq_b: CuBuf, wkv: CuBuf, kv_norm: CuBuf, sinks: CuBuf, wo_a: CuBuf, wo_b: CuBuf,
    c_wkv: Option<CuBuf>, c_wgate: Option<CuBuf>, c_norm: Option<CuBuf>, c_ikw: Option<CuBuf>, c_iknorm: Option<CuBuf>,
    i_wq_b: Option<CuBuf>, i_proj: Option<CuBuf>,
    // state
    ring: CuBuf,
    comp: Option<CuBuf>,
    ik: Option<CuBuf>,
    rows: usize,
    carry: usize,
    skv: Option<CuBuf>,
    sgate: Option<CuBuf>,
    scores: Option<CuBuf>,
    bmax: Option<CuBuf>,
}

impl Ds41AttnLayer {
    pub fn new(g: &CudaGpu, dims: &Dims, spec: &LayerSpec, w: &LayerWeights, max_chunk: usize, max_rows: usize) -> Result<Self> {
        ensure!(matches!(spec.ratio, 0 | 1 | 2), "compression ratio {} is not supported (0, 1 or 2)", spec.ratio);
        ensure!(dims.hd % 32 == 0 && dims.hd <= 512, "head dim {} must be a multiple of 32 and at most 512", dims.hd);
        ensure!(dims.rope_dim % 2 == 0 && dims.rope_dim <= dims.hd, "bad rope dim");
        ensure!(dims.window + dims.top_k <= 640, "window + top_k must be at most 640");
        ensure!(dims.idx_heads * dims.idx_dim <= 4096 && dims.idx_heads <= 64 && dims.idx_dim <= 128, "indexer shape too large");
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
        let up = |v: &[f32]| g.upload(v);
        let c = w.comp.as_ref();
        let ix = w.index.as_ref();
        Ok(Self {
            dims: dims.clone(),
            spec: spec.clone(),
            max_chunk,
            max_rows,
            cap,
            wq_a: up(&w.wq_a), q_norm: up(&w.q_norm), wq_b: up(&w.wq_b), wkv: up(&w.wkv), kv_norm: up(&w.kv_norm),
            sinks: up(&w.sinks), wo_a: up(&w.wo_a), wo_b: up(&w.wo_b),
            c_wkv: c.map(|c| up(&c.wkv)),
            c_wgate: c.and_then(|c| c.wgate.as_ref()).map(|v| up(v)),
            c_norm: c.map(|c| up(&c.norm)),
            c_ikw: c.map(|c| up(&c.ik_w)),
            c_iknorm: c.map(|c| up(&c.ik_norm)),
            i_wq_b: ix.map(|i| up(&i.wq_b)),
            i_proj: ix.map(|i| up(&i.proj)),
            ring: g.alloc_bytes(cap * dims.hd * 2)?,
            comp: if full { Some(g.alloc_bytes(max_rows * dims.hd * 2)?) } else { None },
            ik: if full { Some(g.alloc_bytes(max_rows * dims.idx_dim * 2)?) } else { None },
            rows: 0,
            carry: 0,
            skv: if full { Some(g.alloc_bytes((r + max_chunk) * dims.hd * 4)?) } else { None },
            sgate: if full && w.comp.as_ref().is_some_and(|c| c.wgate.is_some()) { Some(g.alloc_bytes((r + max_chunk) * dims.hd * 4)?) } else { None },
            scores: if spec.mode != LayerMode::Window && spec.mode != LayerMode::Reuse { Some(g.alloc_bytes(max_rows.max(1) * 4)?) } else { None },
            bmax: if full && spec.make_candidates.is_some() { Some(g.alloc_bytes(max_rows.max(1) * 4)?) } else { None },
        })
    }

    /// Compressed rows written so far (Full layers).
    pub fn rows_written(&self) -> usize {
        self.rows
    }

    /// The compressed row store and the index key store (Full layers).
    pub fn stores(&self) -> Option<(&CuBuf, &CuBuf)> {
        Some((self.comp.as_ref()?, self.ik.as_ref()?))
    }

    /// Device bytes held by this layer's caches and carry (not the weights).
    pub fn state_bytes(&self) -> usize {
        let hd = self.dims.hd;
        self.cap * hd * 2
            + self.comp.as_ref().map_or(0, |_| self.max_rows * (hd + self.dims.idx_dim) * 2)
            + self.skv.as_ref().map_or(0, |_| (self.spec.ratio as usize + self.max_chunk) * hd * 4)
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
        let pos_h: Vec<u32> = (p0..p0 + n).map(|p| p as u32).collect();
        let pos = upload_u32(g, &pos_h)?;
        let f4 = |k: usize| g.alloc_bytes(k * 4);
        let enc = g.begin();
        let mv = |w: (&CuBuf, u64), x: (&CuBuf, u64), y: (&CuBuf, u64), rows: usize, cols: usize, nt: usize, xs: usize, ys: usize| -> Result<()> {
            let total = (nt * rows) as u32;
            g.dispatch(&enc, "ds41_matvec", &[(w.0, w.1), (x.0, x.1), (y.0, y.1)],
                &[rows as u32, cols as u32, nt as u32, xs as u32, ys as u32], [total.div_ceil(8), 1, 1], [256, 1, 1])
        };
        let norm = |x: &CuBuf, w: &CuBuf, rows: usize, len: usize| -> Result<()> {
            g.dispatch(&enc, "ds41_rmsnorm_rows", &[(x, 0), (w, 0), (x, 0)], &[len as u32, eps], [rows as u32, 1, 1], [256, 1, 1])
        };

        // q path
        let qr = f4(n * d.q_rank)?;
        mv((&self.wq_a, 0), (a, 0), (&qr, 0), d.q_rank, d.d, n, d.d, d.q_rank)?;
        norm(&qr, &self.q_norm, n, d.q_rank)?;
        let q = f4(n * hn * hd)?;
        mv((&self.wq_b, 0), (&qr, 0), (&q, 0), hn * hd, d.q_rank, n, d.q_rank, hn * hd)?;
        rope_tail(g, &enc, (&q, 0), &pos, hd, rd, hn, n * hn, false, &rp)?;
        // key/value row
        let kv = f4(n * hd)?;
        mv((&self.wkv, 0), (a, 0), (&kv, 0), hd, d.d, n, d.d, hd)?;
        norm(&kv, &self.kv_norm, n, hd)?;
        rope_tail(g, &enc, (&kv, 0), &pos, hd, rd, 1, n, false, &rp)?;
        let total = (n * hd) as u32;
        g.dispatch(&enc, "ds41_ring_store", &[(&kv, 0), (&pos, 0), (&self.ring, 0)],
            &[hd as u32, self.cap as u32, n as u32], [total.div_ceil(256), 1, 1], [256, 1, 1])?;

        // compressor (Full)
        if mode == LayerMode::Full {
            let (skv, comp, ik) = (self.skv.as_ref().unwrap(), self.comp.as_ref().unwrap(), self.ik.as_ref().unwrap());
            let off = (self.carry * hd * 4) as u64;
            mv((self.c_wkv.as_ref().unwrap(), 0), (a, 0), (skv, off), hd, d.d, n, d.d, hd)?;
            if let Some(wg) = &self.c_wgate {
                mv((wg, 0), (a, 0), (self.sgate.as_ref().unwrap(), off), hd, d.d, n, d.d, hd)?;
            }
            let have = self.carry + n;
            let groups = have / ratio;
            ensure!(self.rows + groups <= self.max_rows, "context exceeds the allocated {} compressed rows", self.max_rows);
            ensure!((p0 - self.carry) % ratio == 0 && (p0 - self.carry) / ratio == self.rows, "chunks must be contiguous");
            if groups > 0 {
                let gate = self.sgate.as_ref().unwrap_or(skv);
                g.dispatch(&enc, "ds41_compress",
                    &[(skv, 0), (gate, 0), (self.c_norm.as_ref().unwrap(), 0), (self.c_ikw.as_ref().unwrap(), 0), (self.c_iknorm.as_ref().unwrap(), 0), (comp, 0), (ik, 0)],
                    &[hd as u32, d.idx_dim as u32, ratio as u32, self.sgate.is_some() as u32, self.rows as u32, rd as u32, eps, rw[0], rw[1], rw[2], rw[3], rw[4], rw[5], rw[6]],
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
            self.rows += groups;
            self.carry = rem;
        }

        // indexer (Full, Reindex)
        let mut topk_out: Option<CuBuf> = None;
        let mut cand_out: Option<CuBuf> = None;
        if matches!(mode, LayerMode::Full | LayerMode::Reindex) {
            let (comp_ik, rows_avail) = match (mode, src) {
                (LayerMode::Full, _) => (self.ik.as_ref().unwrap(), self.rows),
                (_, Some(s)) => (s.ik, usize::MAX),
                _ => unreachable!(),
            };
            let (ih, id) = (d.idx_heads, d.idx_dim);
            let iq = f4(n * ih * id)?;
            mv((self.i_wq_b.as_ref().unwrap(), 0), (&qr, 0), (&iq, 0), ih * id, d.q_rank, n, d.q_rank, ih * id)?;
            rope_tail(g, &enc, (&iq, 0), &pos, id, rd, ih, n * ih, false, &rp)?;
            let wh = f4(n * ih)?;
            mv((self.i_proj.as_ref().unwrap(), 0), (a, 0), (&wh, 0), ih, d.d, n, d.d, ih)?;
            let scale = (1.0 / ((id * ih) as f32).sqrt()).to_bits();
            let tk = g.alloc_bytes(n * d.top_k * 4)?;
            let scores = self.scores.as_ref().unwrap();
            let make = if mode == LayerMode::Full { self.spec.make_candidates } else { None };
            let cand_buf = match make { Some((_, tb)) => Some(g.alloc_bytes(n * tb * 4)?), None => None };
            for t in 0..n {
                let nvis = ((p0 + t + 1) / ratio).min(rows_avail);
                if nvis > 0 {
                    g.dispatch(&enc, "ds41_index_scores",
                        &[(&iq, (t * ih * id * 4) as u64), (&wh, (t * ih * 4) as u64), (comp_ik, 0), (scores, 0)],
                        &[nvis as u32, ih as u32, id as u32, scale], [(nvis as u32).div_ceil(128), 1, 1], [128, 1, 1])?;
                }
                if let (Some((bs, tb)), Some(cb)) = (make, &cand_buf) {
                    let nb = nvis.div_ceil(bs);
                    let bmax = self.bmax.as_ref().unwrap();
                    if nb > 0 {
                        g.dispatch(&enc, "ds41_pool_blocks", &[(scores, 0), (bmax, 0)], &[nvis as u32, bs as u32, nb as u32],
                            [(nb as u32).div_ceil(128), 1, 1], [128, 1, 1])?;
                    }
                    g.dispatch(&enc, "ds41_topk", &[(bmax, 0), (cb, (t * tb * 4) as u64)], &[nb as u32, tb as u32], [1, 1, 1], [1024, 1, 1])?;
                }
                if mode == LayerMode::Reindex {
                    if let Some(Source { cand: Some((cb, bs)), .. }) = src {
                        if nvis > 0 {
                            // the source's candidate rows per token have the same stride as its top_blocks
                            let tb = cand_stride(cb, n)?;
                            g.dispatch(&enc, "ds41_mask_blocks", &[(scores, 0), (cb, (t * tb * 4) as u64)],
                                &[nvis as u32, *bs as u32, tb as u32], [(nvis as u32).div_ceil(128), 1, 1], [128, 1, 1])?;
                        }
                    }
                }
                g.dispatch(&enc, "ds41_topk", &[(scores, 0), (&tk, (t * d.top_k * 4) as u64)], &[nvis as u32, d.top_k as u32], [1, 1, 1], [1024, 1, 1])?;
            }
            topk_out = Some(tk);
            cand_out = cand_buf;
        }

        // attention
        let (comp_buf, sel_buf, topk_n): (&CuBuf, &CuBuf, usize) = match mode {
            LayerMode::Window => (&self.ring, &pos, 0),
            LayerMode::Full => (self.comp.as_ref().unwrap(), topk_out.as_ref().unwrap(), d.top_k),
            LayerMode::Reindex => (src.unwrap().comp, topk_out.as_ref().unwrap(), d.top_k),
            LayerMode::Reuse => (src.unwrap().comp, src.unwrap().topk.unwrap(), d.top_k),
        };
        let attn = f4(n * hn * hd)?;
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        g.dispatch(&enc, "ds41_attn", &[(&q, 0), (&pos, 0), (&self.ring, 0), (comp_buf, 0), (sel_buf, 0), (&self.sinks, 0), (&attn, 0)],
            &[hd as u32, hn as u32, d.window as u32, self.cap as u32, ratio as u32, topk_n as u32, rd as u32, scale,
              rw[0], rw[1], rw[2], rw[3], rw[4], rw[5], rw[6]],
            [n as u32, hn as u32, 1], [128, 1, 1])?;

        // grouped output projection
        let per = hn * hd / d.o_groups;
        let mid = f4(n * d.o_groups * d.o_rank)?;
        for gi in 0..d.o_groups {
            mv((&self.wo_a, (gi * d.o_rank * per * 4) as u64), (&attn, (gi * per * 4) as u64), (&mid, (gi * d.o_rank * 4) as u64),
               d.o_rank, per, n, hn * hd, d.o_groups * d.o_rank)?;
        }
        let y = f4(n * d.d)?;
        mv((&self.wo_b, 0), (&mid, 0), (&y, 0), d.d, d.o_groups * d.o_rank, n, d.o_groups * d.o_rank, d.d)?;
        g.submit(enc)?;
        Ok(ChunkOut { y, attn, topk: topk_out, cand: cand_out })
    }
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
