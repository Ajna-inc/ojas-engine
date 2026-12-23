//! Planar block-quantised weights: a GGUF tensor's own quantised values with their bytes
//! regrouped, for the integer matmuls of `kernels::pq`.
//!
//! A `[n, k]` weight (`k % 256 == 0`) is stored as up to four planes, each a plain array over
//! all blocks in row order, so every load is aligned and a warp's loads are contiguous:
//!
//! | format  | nib (per 32)     | ext (per 32)        | hdr                              | dd (per 256) | bytes / 256 |
//! |---------|------------------|---------------------|----------------------------------|--------------|-------------|
//! | Q4_K    | 16 B             |                     | 16 B per 256: d, dmin, scales    |              | 144 |
//! | Q5_K    | 16 B             | 4 B: fifth bits     | as Q4_K                          |              | 176 |
//! | Q6_K    | 16 B             | 8 B: top two bits   | 2 B per 32: two int8 scales      | 2 B: d       | 210 |
//! | IQ4_XS  | 16 B             |                     | 8 B per 256: d, scales           |              | 136 |
//! | IQ4_NL  | 16 B             |                     | 2 B per 32: d                    |              | 144 |
//! | Q8_0    | 32 B (int8)      |                     | 2 B per 32: d                    |              | 272 |
//!
//! `nib` byte `4i + b` of a 32-block holds element `4i + b` low and element `16 + 4i + b` high.
//! Bit `8b + g` of a Q5_K `ext` word is the fifth bit of element `4g + b`; bits `8b + 2g ..` of
//! word `h` of a Q6_K pair are the top two bits of element `16h + 4g + b`.
//!
//! Nothing is requantised. IQ3_S and Q3_K have no planes of their own: their values are exact
//! in the Q5_K form (`d (2s+1) (q - 16)`) and the Q6_K form (`d (s - 32) (q - 32)`), at 176 and
//! 210 bytes for the file's 110.
use crate::qwen35::blocks;
use crate::{CuBuf, CudaGpu};
use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;

/// The planar formats, in the order of the kernels' `PQ_*` constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PqFmt { Q4K, Q5K, Q6K, Iq4Xs, Iq4Nl, Q80 }

impl PqFmt {
    /// The planar format that holds a GGUF type's values exactly.
    pub fn of(ggml_type: u32) -> Option<PqFmt> {
        Some(match ggml_type {
            12 => PqFmt::Q4K,
            13 | 21 => PqFmt::Q5K,
            14 | 11 => PqFmt::Q6K,
            23 => PqFmt::Iq4Xs,
            20 => PqFmt::Iq4Nl,
            8 => PqFmt::Q80,
            _ => return None,
        })
    }
    pub fn tag(self) -> &'static str {
        match self { PqFmt::Q4K => "q4k", PqFmt::Q5K => "q5k", PqFmt::Q6K => "q6k", PqFmt::Iq4Xs => "iq4xs", PqFmt::Iq4Nl => "iq4nl", PqFmt::Q80 => "q80" }
    }
    /// The kernels' `PQ_*` number.
    fn id(self) -> u32 { self as u32 }
    /// Chains a row's block sums are added in by the `pq_few` kernels.
    fn chains(self) -> usize { match self { PqFmt::Q4K | PqFmt::Iq4Xs | PqFmt::Iq4Nl => 8, _ => 16 } }
    /// Bytes per 256 weights in the planes `[nib, ext, hdr, dd]`.
    fn planes(self) -> [usize; 4] {
        match self {
            PqFmt::Q4K => [128, 0, 16, 0],
            PqFmt::Q5K => [128, 32, 16, 0],
            PqFmt::Q6K => [128, 64, 16, 2],
            PqFmt::Iq4Xs => [128, 0, 8, 0],
            PqFmt::Iq4Nl => [128, 0, 16, 0],
            PqFmt::Q80 => [256, 0, 16, 0],
        }
    }
}

/// Byte offsets of the planes of `supers` 256-blocks, and the total length.
fn offsets(fmt: PqFmt, supers: usize) -> ([usize; 4], usize) {
    let (mut at, mut off) = (0usize, [0usize; 4]);
    for (o, p) in off.iter_mut().zip(fmt.planes()) {
        *o = at;
        at = (at + p * supers).next_multiple_of(256);
    }
    (off, at)
}

/// Bytes of a GGUF type's 256 weights.
fn file_bytes(ty: u32) -> Option<usize> {
    let (bytes, elems) = ojas_formats::synth::block_shape(ty)?;
    Some(bytes * 256 / elems)
}

/// Pack 32 values below 2^bits (4, 5 or 6) into a nibble block and its extension words.
fn pack32(q: &[u8; 32], nib: &mut [u8], ext: &mut [u8], bits: u32) {
    for i in 0..16 { nib[i] = (q[i] & 15) | (q[16 + i] << 4); }
    match bits {
        5 => {
            let mut w = 0u32;
            for (i, v) in q.iter().enumerate() { w |= ((*v >> 4) as u32 & 1) << (8 * (i % 4) + i / 4); }
            ext.copy_from_slice(&w.to_le_bytes());
        }
        6 => for h in 0..2 {
            let mut w = 0u32;
            for i in 0..16 { w |= ((q[16 * h + i] >> 4) as u32 & 3) << (8 * (i % 4) + 2 * (i / 4)); }
            ext[4 * h..4 * h + 4].copy_from_slice(&w.to_le_bytes());
        },
        _ => {}
    }
}

/// One 256-block of the file's type `ty` into its place in the four planes.
fn repack256(ty: u32, src: &[u8], nib: &mut [u8], ext: &mut [u8], hdr: &mut [u8], dd: &mut [u8]) {
    let mut q = [0u8; 32];
    match ty {
        12 => {
            hdr.copy_from_slice(&src[..16]);
            for b in 0..8 {
                let s = &src[16 + 32 * (b / 2)..][..32];
                for i in 0..32 { q[i] = (s[i] >> (4 * (b % 2))) & 15; }
                pack32(&q, &mut nib[16 * b..16 * b + 16], &mut [], 4);
            }
        }
        13 => {
            hdr.copy_from_slice(&src[..16]);
            for b in 0..8 {
                let s = &src[48 + 32 * (b / 2)..][..32];
                for i in 0..32 { q[i] = ((s[i] >> (4 * (b % 2))) & 15) | (((src[16 + i] >> b) & 1) << 4); }
                pack32(&q, &mut nib[16 * b..16 * b + 16], &mut ext[4 * b..4 * b + 4], 5);
            }
        }
        14 => {
            hdr.copy_from_slice(&src[192..208]);
            dd.copy_from_slice(&src[208..210]);
            for b in 0..8 {
                let (h, r) = (b / 4, b % 4);
                let lo = &src[64 * h + 32 * (r % 2)..][..32];
                let hi = &src[128 + 32 * h..][..32];
                for i in 0..32 { q[i] = ((lo[i] >> (4 * (r / 2))) & 15) | (((hi[i] >> (2 * r)) & 3) << 4); }
                pack32(&q, &mut nib[16 * b..16 * b + 16], &mut ext[8 * b..8 * b + 8], 6);
            }
        }
        23 => {
            hdr.copy_from_slice(&src[..8]);
            nib.copy_from_slice(&src[8..136]);
        }
        20 => for b in 0..8 {
            hdr[2 * b..2 * b + 2].copy_from_slice(&src[18 * b..18 * b + 2]);
            nib[16 * b..16 * b + 16].copy_from_slice(&src[18 * b + 2..18 * b + 18]);
        },
        8 => for b in 0..8 {
            hdr[2 * b..2 * b + 2].copy_from_slice(&src[34 * b..34 * b + 2]);
            nib[32 * b..32 * b + 32].copy_from_slice(&src[34 * b + 2..34 * b + 34]);
        },
        // d (s - 32) (q - 4), q of three bits, 16 weights a scale: as Q6_K values q - 4 + 32
        11 => {
            dd.copy_from_slice(&src[108..110]);
            let raw = &src[96..108];
            for (j, h) in hdr.iter_mut().enumerate() {
                let lo = if j < 8 { raw[j] & 15 } else { raw[j - 8] >> 4 };
                let hi = (raw[8 + j % 4] >> (2 * (j / 4))) & 3;
                *h = ((lo | (hi << 4)) as i8 - 32) as u8;
            }
            for b in 0..8 {
                let s = &src[32 + 32 * (b / 4)..][..32];
                for i in 0..32 {
                    let v = ((s[i] >> (2 * (b % 4))) & 3) as i32 - if (src[i] >> b) & 1 != 0 { 0 } else { 4 };
                    q[i] = (v + 32) as u8;
                }
                pack32(&q, &mut nib[16 * b..16 * b + 16], &mut ext[8 * b..8 * b + 8], 6);
            }
        }
        // d (2s + 1) times a signed odd level up to 15: as Q5_K with scale = min = 2s + 1 and
        // dmin = 16 d
        21 => {
            let d = half::f16::from_bits(u16::from_le_bytes([src[0], src[1]]));
            hdr.fill(0);
            hdr[..2].copy_from_slice(&src[..2]);
            hdr[2..4].copy_from_slice(&half::f16::from_f32(16.0 * d.to_f32()).to_bits().to_le_bytes());
            for b in 0..8 {
                let sc = 2 * ((src[106 + b / 2] >> (4 * (b % 2))) & 15) + 1;
                let s = &mut hdr[4..16];
                if b < 4 {
                    s[b] |= sc;
                    s[b + 4] |= sc;
                } else {
                    s[b + 4] |= (sc & 15) | (sc << 4);
                    s[b - 4] |= (sc >> 4) << 6;
                    s[b] |= (sc >> 4) << 6;
                }
                let h = src[66 + b] as usize;
                for l in 0..4 {
                    let g1 = ojas_formats::iq_tables::IQ3S_GRID[src[2 + 8 * b + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)].to_le_bytes();
                    let g2 = ojas_formats::iq_tables::IQ3S_GRID[src[2 + 8 * b + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)].to_le_bytes();
                    let sg = src[74 + 4 * b + l];
                    for j in 0..8 {
                        let g = if j < 4 { g1[j] } else { g2[j - 4] };
                        q[8 * l + j] = if (sg >> j) & 1 != 0 { 16 - g } else { 16 + g };
                    }
                }
                pack32(&q, &mut nib[16 * b..16 * b + 16], &mut ext[4 * b..4 * b + 4], 5);
            }
        }
        t => unreachable!("no planar form for GGUF type {t}"),
    }
}

/// `src` (blocks of GGUF type `ty`, whole 256-runs) appended to the planes of `out` from
/// 256-block `at` on, over all cores.
fn repack_into(ty: u32, fmt: PqFmt, src: &[u8], out: &mut [u8], off: [usize; 4], at: usize) {
    let (sb, p) = (file_bytes(ty).expect("a planar source type"), fmt.planes());
    let supers = src.len() / sb;
    let (nib, rest) = out[off[0]..].split_at_mut(off[1] - off[0]);
    let (ext, rest) = rest.split_at_mut(off[2] - off[1]);
    let (hdr, dd) = rest.split_at_mut(off[3] - off[2]);
    let cut = |b: &mut [u8], w: usize| -> *mut u8 { b[at * w..(at + supers) * w].as_mut_ptr() };
    let ptrs = [cut(nib, p[0]), cut(ext, p[1]), cut(hdr, p[2]), cut(dd, p[3])].map(|q| q as usize);
    let th = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let per = supers.div_ceil(th).max(1);
    std::thread::scope(|s| {
        for (t, part) in src.chunks(per * sb).enumerate() {
            s.spawn(move || {
                for (i, blk) in part.chunks_exact(sb).enumerate() {
                    let j = t * per + i;
                    // SAFETY: 256-block j's slice of each plane, inside the ranges cut above and
                    // written by this thread only.
                    let [a, b, c, d] = std::array::from_fn(|k| unsafe { std::slice::from_raw_parts_mut((ptrs[k] as *mut u8).add(j * p[k]), p[k]) });
                    repack256(ty, blk, a, b, c, d);
                }
            });
        }
    });
}

/// Rows of consecutive tensors that share a planar format, in one allocation.
pub struct PqGroup {
    pub fmt: PqFmt,
    pub buf: CuBuf,
    off: [usize; 4],
    pub n: usize,
    pub k: usize,
    /// First output column of the group in the fused weight.
    pub col: usize,
}

/// The integer activations of one matmul input (see `kernels::pq`): two planes and the block
/// factors. `meta` is a second set of factors, for the two-pass GEMM.
///
/// `as_batched`: one row gives the bits it has among up to [`GEMV_ROWS`] rows (`pq_few`). Off, a
/// lone row takes `pq_gemv1`, up to a tenth faster, which adds in another order.
pub struct PqAct { pub hi: CuBuf, pub lo: CuBuf, pub meta: CuBuf, meta_lo: CuBuf, pub as_batched: std::cell::Cell<bool> }

impl PqAct {
    /// Room for `values` activations.
    pub fn alloc(gpu: &CudaGpu, values: usize) -> Result<PqAct> {
        let v = values.next_multiple_of(256);
        Ok(PqAct { hi: gpu.alloc_bytes(v)?, lo: gpu.alloc_bytes(v)?, meta: gpu.alloc_bytes(v / 4)?, meta_lo: gpu.alloc_bytes(v / 4)?, as_batched: Default::default() })
    }
}

/// How the activations of a prefill GEMM are held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PqPrec {
    /// 8 bits, one pass.
    Int8,
    /// 16 bits, a pass per byte.
    Int16,
}

/// Rows up to which a matmul takes the GEMV form (16-bit activations, one pass over the
/// weights for all rows together), whose bits do not depend on the row count (`pq_few`).
pub const GEMV_ROWS: usize = 8;

impl PqGroup {
    /// Blocks of GGUF types `parts = [(type, bytes)]`, all of planar format `fmt`, `k` wide.
    pub fn from_blocks(gpu: &CudaGpu, fmt: PqFmt, parts: &[(u32, Vec<u8>)], k: usize, col: usize) -> Result<PqGroup> {
        ensure!(k % 256 == 0, "planar weights are in runs of 256, K = {k}");
        let mut supers = 0;
        for (ty, b) in parts {
            let sb = file_bytes(*ty).context("a planar source type")?;
            ensure!(PqFmt::of(*ty) == Some(fmt) && b.len() % (sb * (k / 256)) == 0, "{} bytes of type {ty} are not rows of {k}", b.len());
            supers += b.len() / sb;
        }
        let (off, len) = offsets(fmt, supers);
        let mut out = vec![0u8; len];
        let mut at = 0;
        for (ty, b) in parts {
            repack_into(*ty, fmt, b, &mut out, off, at);
            at += b.len() / file_bytes(*ty).unwrap();
        }
        Ok(PqGroup { fmt, buf: gpu.upload_bytes(&out)?, off, n: supers / (k / 256), k, col })
    }

    /// The tensors `names`, stacked along n, as groups of consecutive same-format tensors;
    /// `None` when one of them has no planar form.
    pub fn load(gpu: &CudaGpu, g: &mut Gguf, names: &[String]) -> Result<Option<Vec<PqGroup>>> {
        let mut fmts = Vec::new();
        for n in names {
            let i = g.tensors.get(n).with_context(|| format!("missing tensor {n}"))?;
            match PqFmt::of(i.ggml_type) {
                Some(f) if i.dims.first().is_some_and(|k| k % 256 == 0) => fmts.push(f),
                _ => return Ok(None),
            }
        }
        let (mut out, mut i, mut col): (Vec<PqGroup>, usize, usize) = (Vec::new(), 0, 0);
        while i < names.len() {
            let mut parts = Vec::new();
            let (f, mut k) = (fmts[i], 0);
            while i < names.len() && fmts[i] == f {
                let (dims, ty, b) = g.read_tensor_raw(&names[i]).with_context(|| format!("reading {}", names[i]))?;
                k = dims[0] as usize;
                parts.push((ty, b));
                i += 1;
            }
            let grp = Self::from_blocks(gpu, f, &parts, k, col)?;
            col += grp.n;
            out.push(grp);
        }
        ensure!(out.iter().all(|p| p.k == out[0].k), "{}: parts differ in K", names.join("|"));
        Ok(Some(out))
    }
}

/// The split-K partitions of a 64-token tile launch: enough blocks for about three per SM.
fn splits(m: usize, n: usize, k: usize) -> usize {
    (252 / (m.div_ceil(64) * n.div_ceil(128)).max(1)).clamp(1, 8).min(k / 512).max(1)
}

/// [`matmul_act`] after quantising `x` into `act`.
#[allow(clippy::too_many_arguments)]
pub fn matmul(groups: &[PqGroup], x: (&CuBuf, u64), act: &PqAct, y: (&CuBuf, u64), m: usize, ldy: usize, accum: bool,
              prec: PqPrec, launch: &crate::qwen35::Launch) -> Result<()> {
    let vals = m * groups[0].k;
    ensure!(vals <= act.hi.len(), "{m} rows of {} activations in room for {}", groups[0].k, act.hi.len());
    let grid = [blocks(vals / 32, 256), 1, 1];
    if m <= GEMV_ROWS {
        launch("pq_quant2", &[x, (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[vals as u32], grid, [256, 1, 1])?;
    } else if prec == PqPrec::Int8 {
        launch("pq_quant1", &[x, (&act.hi, 0), (&act.meta, 0)], &[vals as u32], grid, [256, 1, 1])?;
    } else {
        launch("pq_quant2m", &[x, (&act.hi, 0), (&act.lo, 0), (&act.meta, 0), (&act.meta_lo, 0)], &[vals as u32], grid, [256, 1, 1])?;
    }
    matmul_act(groups, act, y, m, ldy, accum, prec, launch)
}

/// `y[..rows] = act . w[..rows, :]`: one row of activations by the first rows of a weight.
pub fn matmul_first_rows(g: &PqGroup, act: &PqAct, y: (&CuBuf, u64), rows: usize, launch: &crate::qwen35::Launch) -> Result<()> {
    let (rows, w) = (rows.min(g.n), g.off.map(|o| (&g.buf, o as u64)));
    launch(&format!("pq_gemv1_{}", g.fmt.tag()), &[(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[1], w[2], w[3], y],
           &[g.k as u32, rows as u32, 1, g.n as u32, 0], [blocks(rows, 8), 1, 1], [256, 1, 1])
}

/// The groups of a fused weight by a few rows, three groups to a launch: the narrow ones first,
/// so they run beside the widest and do not each leave the card idle around them.
fn few_groups(groups: &[PqGroup], act: &PqAct, y: (&CuBuf, u64), m: usize, ldy: usize, accum: bool, launch: &crate::qwen35::Launch) -> Result<()> {
    let mut by: Vec<&PqGroup> = groups.iter().collect();
    by.sort_by_key(|g| g.n);
    for part in by.chunks(3) {
        let mut bufs = vec![(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), y];
        let mut c = vec![part[0].k as u32, m as u32, ldy as u32, accum as u32];
        for i in 0..3 {
            let (g, n) = part.get(i).map_or((part[0], 0), |g| (*g, g.n));
            bufs.extend(g.off.map(|o| (&g.buf, o as u64)));
            c.extend([g.fmt.id(), g.col as u32, n as u32]);
        }
        let grid = part.iter().map(|g| blocks(g.n, 256 / g.fmt.chains())).sum();
        launch("pq_few_groups", &bufs, &c, [grid, 1, 1], [256, 1, 1])?;
    }
    Ok(())
}

/// `y[m, col..] (+)= x[m, :] . W` for every group of a fused weight, rows of `y` being `ldy`
/// apart, of the activations already in `act`. Up to [`GEMV_ROWS`] rows take one pass of
/// 16-bit activations (a row's result does not depend on how many run together, one included
/// with [`PqAct::as_batched`]); more take the GEMM at `prec`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_act(groups: &[PqGroup], act: &PqAct, y: (&CuBuf, u64), m: usize, ldy: usize, accum: bool,
                  prec: PqPrec, launch: &crate::qwen35::Launch) -> Result<()> {
    let k = groups[0].k;
    let gemv = m <= GEMV_ROWS;
    if gemv && groups.len() > 1 && (m > 1 || act.as_batched.get()) {
        return few_groups(groups, act, y, m, ldy, accum, launch);
    }
    for g in groups {
        let (t, w) = (g.fmt.tag(), g.off.map(|o| (&g.buf, o as u64)));
        let out = (y.0, y.1 + 4 * g.col as u64);
        let c = |acc: bool| [k as u32, g.n as u32, m as u32, ldy as u32, acc as u32];
        if gemv {
            let bufs = [(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[1], w[2], w[3], out];
            if m == 1 && !act.as_batched.get() {
                launch(&format!("pq_gemv1_{t}"), &bufs, &c(accum), [blocks(g.n, 8), 1, 1], [256, 1, 1])?;
            } else {
                // one row of Q4_K is as fast on the tensor cores
                let form = if m == 1 && g.fmt != PqFmt::Q4K { "line" } else { "few" };
                launch(&format!("pq_{form}_{t}"), &bufs, &c(accum), [blocks(g.n, 256 / g.fmt.chains()), 1, 1], [256, 1, 1])?;
            }
            continue;
        }
        let passes: &[(&CuBuf, &CuBuf)] = if prec == PqPrec::Int8 { &[(&act.hi, &act.meta)] } else { &[(&act.hi, &act.meta), (&act.lo, &act.meta_lo)] };
        let ns = splits(m, g.n, k);
        let small = m <= 64;
        for (i, (q, meta)) in passes.iter().enumerate() {
            let bufs = [(*q, 0), (*meta, 0), w[0], w[1], w[2], w[3], out];
            let acc = accum || i > 0;
            if small && ns > 1 {
                if !acc {
                    launch("pq_zero_cols", &[out], &[m as u32, g.n as u32, ldy as u32], [blocks(m * g.n, 256), 1, 1], [256, 1, 1])?;
                }
                launch(&format!("pq_gemm64sk_{t}"), &bufs, &c(true), [blocks(g.n, 128), 1, ns as u32], [128, 1, 1])?;
            } else {
                let bm = if small { 64 } else { 128 };
                launch(&format!("pq_gemm{bm}_{t}"), &bufs, &c(acc), [blocks(g.n, 128), blocks(m, bm), 1], [2 * bm as u32, 1, 1])?;
            }
        }
    }
    Ok(())
}
