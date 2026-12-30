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
    /// Bytes of the planes of 256 weights together.
    pub fn plane_sum(self) -> usize { self.planes().iter().sum() }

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

/// Bytes of a row of `k` weights of GGUF type `ty`.
pub(crate) fn file_row_bytes(ty: u32, k: usize) -> Option<usize> { file_bytes(ty).map(|b| b * k / 256) }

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
    repack_into_with(ty, fmt, src, out, off, at, std::thread::available_parallelism().map_or(1, |n| n.get()).min(16));
}

/// [`repack_into`] on `th` threads (1: on the caller's own, for rows that are many small jobs of their own).
fn repack_into_with(ty: u32, fmt: PqFmt, src: &[u8], out: &mut [u8], off: [usize; 4], at: usize, th: usize) {
    let (sb, p) = (file_bytes(ty).expect("a planar source type"), fmt.planes());
    let supers = src.len() / sb;
    let (nib, rest) = out[off[0]..].split_at_mut(off[1] - off[0]);
    let (ext, rest) = rest.split_at_mut(off[2] - off[1]);
    let (hdr, dd) = rest.split_at_mut(off[3] - off[2]);
    let cut = |b: &mut [u8], w: usize| -> *mut u8 { b[at * w..(at + supers) * w].as_mut_ptr() };
    let ptrs = [cut(nib, p[0]), cut(ext, p[1]), cut(hdr, p[2]), cut(dd, p[3])].map(|q| q as usize);
    let per = supers.div_ceil(th.max(1)).max(1);
    let work = move |t: usize, part: &[u8]| {
        for (i, blk) in part.chunks_exact(sb).enumerate() {
            let j = t * per + i;
            // SAFETY: 256-block j's slice of each plane, inside the ranges cut above and
            // written by one thread only.
            let [a, b, c, d] = std::array::from_fn(|k| unsafe { std::slice::from_raw_parts_mut((ptrs[k] as *mut u8).add(j * p[k]), p[k]) });
            repack256(ty, blk, a, b, c, d);
        }
    };
    if th <= 1 { return work(0, src); }
    std::thread::scope(|s| {
        for (t, part) in src.chunks(per * sb).enumerate() {
            s.spawn(move || work(t, part));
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
    /// Its matmuls take activations of sixteen bits where the model's mode would take eight.
    pub wide: bool,
}

/// Whole rows of weights in planar form, from [`PqGroup::stage`].
pub struct Staged { bytes: Vec<u8>, off: [usize; 4], supers: usize, fmt: PqFmt }

impl Staged {
    /// Host bytes held.
    pub fn len(&self) -> usize { self.bytes.len() }
}

/// Some rows of a [`PqGroup`].
struct Rows<'a> { fmt: PqFmt, buf: &'a CuBuf, off: [usize; 4], n: usize, col: usize }

/// The integer activations of one matmul input (see `kernels::pq`): two planes and the block
/// factors. `part`: the sums over parts of K of a narrow weight.
pub struct PqAct {
    pub hi: CuBuf,
    pub lo: CuBuf,
    pub meta: CuBuf,
    /// the sums of a product's parts of K
    part: CuBuf,
    /// Up to [`WIDE_ROWS`] rows are one pass whose bits do not depend on their number (past
    /// [`GEMV_ROWS`] with the `pq_wide` kernels, which have to be loaded).
    pub wide: std::cell::Cell<bool>,
    blackwell: bool,
    /// A form to take instead of the chosen one, for tests.
    #[doc(hidden)]
    pub force: std::cell::Cell<Option<Form>>,
}

/// A form of the matmul of two rows or more: the kernel's name for one format and for several, a
/// block's threads, and its rows of weights times their chains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Form { name: &'static str, groups: &'static str, threads: usize, per: usize, tall: bool }
pub const FEW: Form = Form { name: "pq_few", groups: "pq_few_groups", threads: 256, per: 256, tall: false };
/// Weights in sixteen chains only, or in groups.
pub const FEW_WIDE: Form = Form { name: "pq_few_wide", groups: "pq_few_groups_wide", threads: 512, per: 512, tall: false };
/// [`FEW`] that asks the L2 for its weights early; weights in eight chains only.
pub const FEW_AHEAD: Form = Form { name: "pq_few_ahead", groups: "pq_few_groups", threads: 256, per: 256, tall: false };
/// Up to [`WIDE_ROWS`] rows, the others up to [`GEMV_ROWS`].
pub const WIDE16: Form = Form { name: "pq_wide16", groups: "pq_wide16_groups", threads: 512, per: 256, tall: false };
/// The same in blocks of twice the rows of weights, which read the activations half as often.
pub const WIDE16L: Form = Form { name: "pq_wide16l", groups: "pq_wide16l_groups", threads: 1024, per: 512, tall: false };

/// [`WIDE16L`] with twice the rows of weights in eight chains.
pub const TALL16: Form = Form { name: "pq_tall16", groups: "pq_tall16_groups", threads: 1024, per: 512, tall: true };

impl Form {
    /// Rows of weights in format `f` a block takes.
    fn rows(&self, f: PqFmt) -> usize { self.per / f.chains() * if self.tall && f.chains() == 8 { 2 } else { 1 } }

    /// The form for `m` rows of activations by these weights, together in one launch: the one place
    /// to tune for a card. The wide tile, measured: ahead for few outputs, and from five rows for
    /// many; behind between, where its large blocks do not divide evenly over the card.
    /// `blackwell`: measured on a card of 170 SMs with 512 bits of GDDR7.
    fn of(m: usize, k: usize, parts: &[(PqFmt, usize)], blackwell: bool) -> Form {
        if blackwell {
            if m > GEMV_ROWS {
                if parts.iter().filter(|p| p.0.chains() == 8).map(|p| p.1).sum::<usize>() >= 16384 { return TALL16; }
                // fewer reads of the activations, unless so few blocks that SMs stand idle
                let gains = |&(f, n): &(PqFmt, usize)| f.chains() == 16 || n > 5120;
                return if parts.iter().any(gains) { WIDE16L } else { WIDE16 };
            }
            if let [(f, n)] = parts { if f.chains() == 8 && k > 8192 && *n <= 8192 { return FEW_AHEAD; } }
        }
        if m > GEMV_ROWS {
            // sixteen chains leave a block few rows of weights to share its activations between
            let gains = |&(f, n): &(PqFmt, usize)| f.chains() == 16 && (n > 8192 || parts.len() == 1 && n <= 5120);
            return if m > 12 && parts.iter().any(gains) { WIDE16L } else { WIDE16 };
        }
        let large = |&(f, n): &(PqFmt, usize)| f.chains() == 16 && m > 4 && n > 8192;
        let wide = match parts { [(f, n)] => (f.chains() == 16 && *n <= 5120) || large(&(*f, *n)), _ => parts.iter().any(large) };
        if wide { FEW_WIDE } else { FEW }
    }
}

impl PqAct {
    /// Room for `values` activations.
    pub fn alloc(gpu: &CudaGpu, values: usize) -> Result<PqAct> {
        Self::alloc_parts(gpu, values, values)
    }

    /// The same, with the room for partial sums that goes with `sums` activations: how a product is
    /// cut, and so its bits, follows from that room.
    pub fn alloc_parts(gpu: &CudaGpu, values: usize, sums: usize) -> Result<PqAct> {
        let v = values.next_multiple_of(256);
        Ok(PqAct { hi: gpu.alloc_bytes(v)?, lo: gpu.alloc_bytes(v)?, meta: gpu.alloc_bytes(v / 4)?, part: gpu.alloc_bytes((sums.next_multiple_of(256) / 4).max(PARTS))?, blackwell: gpu.is_blackwell(), wide: Default::default(), force: Default::default() })
    }

    fn form(&self, m: usize, k: usize, parts: &[(PqFmt, usize)]) -> Form { self.force.get().unwrap_or_else(|| Form::of(m, k, parts, self.blackwell)) }

    /// Rows up to which a matmul of these activations is one pass whose bits do not depend on the row count.
    pub fn few_rows(&self) -> usize { if self.wide.get() { WIDE_ROWS } else { GEMV_ROWS } }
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

/// The kernel that each run of a weight's rows takes in a GEMM of `m` rows of 8-bit activations, as
/// `(end, order)`: products whose answers are the same here add their parts in the same order, so
/// a row of them has the same bits. Tiles of 64 and of 128 tokens add alike; two blocks an SM, the
/// gated form's too, add in an order of their own.
pub(crate) fn orders(groups: &[PqGroup], m: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for g in groups.iter().flat_map(|g| g.rounds(m)) {
        let ns = parts_of_k(m, g.n, groups[0].k);
        let kind = if ns > 1 { ns } else if !narrow_tiles(g.n, m) && two_up(&g, m, false) { TWO_UP } else { 1 };
        match out.last_mut() { Some(l) if l.1 == kind => l.0 += g.n, l => { let from = l.map_or(0, |l| l.0); out.push((from + g.n, kind)) } }
    }
    out
}

const TWO_UP: usize = 1000;

/// The parts of K that a GEMM of `m` rows runs side by side.
fn parts_of_k(m: usize, n: usize, k: usize) -> usize { if m <= 64 { splits(m, n, k) } else if n <= 128 { (k / 512).clamp(1, 8) } else { 1 } }

/// Whether it goes in tiles of 64 tokens, which go round where those of 128 leave SMs idle.
fn narrow_tiles(n: usize, m: usize) -> bool { m <= 64 || blocks(n, 128) * blocks(m, 128) <= SMS }

/// The same with [`PqAct::wide`]: `pq_wide` takes the rows past [`GEMV_ROWS`].
pub const WIDE_ROWS: usize = 16;

impl PqGroup {
    fn rows(&self, from: usize, n: usize) -> Rows<'_> {
        let (p, at) = (self.fmt.planes(), from * self.k / 256);
        Rows { fmt: self.fmt, buf: &self.buf, off: std::array::from_fn(|i| self.off[i] + at * p[i]), n, col: self.col + from }
    }

    /// The weight as the launches of an `m`-row GEMM take it. Blocks of 128 rows go round the card
    /// two an SM; a last round of a few of them would run as long as a full one, so those rows are
    /// a launch of their own, in the smaller tiles that few rows get.
    fn rounds(&self, m: usize) -> Vec<Rows<'_>> {
        let across = m.div_ceil(128);
        let round = 2 * SMS as usize / across * 128;                       // rows of W
        let rest = self.n % round;
        if m <= 64 || self.n < round || rest == 0 || rest * across > 40 * 128 { return vec![self.rows(0, self.n)]; }
        vec![self.rows(0, self.n - rest), self.rows(self.n - rest, rest)]
    }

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
        Ok(PqGroup { fmt, buf: gpu.upload_bytes(&out)?, off, n: supers / (k / 256), k, col, wide: false })
    }

    /// A group of `n` rows of `k` weights of format `fmt` that holds nothing yet (zeros): its rows are filled one range at a
    /// time by [`write_rows`](Self::write_rows). The planes lie as in a group made from `n` rows of blocks.
    pub fn empty(gpu: &CudaGpu, fmt: PqFmt, n: usize, k: usize) -> Result<PqGroup> {
        ensure!(k % 256 == 0, "planar weights are in runs of 256, K = {k}");
        let (off, len) = offsets(fmt, n * k / 256);
        let buf = gpu.alloc_bytes(len)?;
        gpu.zero_bytes(&buf, 0, len)?;
        Ok(PqGroup { fmt, buf, off, n, k, col: 0, wide: false })
    }

    /// The planar form of whole rows of blocks `raw` (GGUF type `ty`, rows of `k`), ready for [`write_rows`](Self::write_rows).
    pub fn stage(fmt: PqFmt, ty: u32, raw: &[u8], k: usize) -> Result<Staged> {
        let sb = file_bytes(ty).context("a planar source type")?;
        ensure!(PqFmt::of(ty) == Some(fmt) && k % 256 == 0 && raw.len() % (sb * (k / 256)) == 0, "{} bytes of type {ty} are not rows of {k}", raw.len());
        let supers = raw.len() / sb;
        let (off, len) = offsets(fmt, supers);
        let mut bytes = vec![0u8; len];
        repack_into_with(ty, fmt, raw, &mut bytes, off, 0, 1);
        Ok(Staged { bytes, off, supers, fmt })
    }

    /// Put staged rows at rows `row0..` of the group.
    pub fn write_rows(&mut self, gpu: &CudaGpu, row0: usize, s: &Staged) -> Result<()> {
        ensure!(s.fmt == self.fmt && row0 * self.k % 256 == 0 && row0 * self.k / 256 + s.supers <= self.n * self.k / 256, "staged rows do not fit");
        let (p, at) = (self.fmt.planes(), row0 * self.k / 256);
        for i in 0..4 {
            if p[i] == 0 { continue; }
            gpu.write_bytes(&mut self.buf, self.off[i] + at * p[i], &s.bytes[s.off[i]..s.off[i] + s.supers * p[i]])?;
        }
        Ok(())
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

/// Room for the parts of any product of up to 64 rows: [`splits`] makes no more than 252 tiles.
const PARTS: usize = 252 * 128 * 64 * 4;

/// The split-K partitions of a 64-token tile launch: enough blocks for about three per SM.
fn splits(m: usize, n: usize, k: usize) -> usize {
    (252 / (m.div_ceil(64) * n.div_ceil(128)).max(1)).clamp(1, 8).min(k / 512).max(1)
}

/// SMs of the card the block counts are tuned for.
const SMS: u32 = 84;

/// `out = quantised swiglu(act . gate, act . up)` for a fused gate and up projection of one format,
/// without its product in memory: what [`matmul_act`] and `pq_swiglu_quant` make, bit for bit.
/// Where [`glu_applies`].
pub fn matmul_glu(groups: &[PqGroup], act: &PqAct, out: &PqAct, m: usize, prec: PqPrec, launch: &crate::qwen35::Launch) -> Result<()> {
    ensure!(glu_applies(groups, m, prec), "no gated form of this product");
    let (g, two) = (&groups[0], prec == PqPrec::Int16);
    let w = g.off.map(|o| (&g.buf, o as u64));
    launch(&format!("pq_gemm_glu{}_{}", if two { 2 } else { 1 }, g.fmt.tag()),
           &[(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[1], w[2], w[3], (&out.hi, 0), (&out.lo, 0), (&out.meta, 0)],
           &[g.k as u32, g.n as u32, m as u32], [blocks(m, 128), blocks(g.n, 128), 1], [128, 1, 1])
}

/// Whether [`matmul_glu`] has a form for `m` rows of this weight.
pub fn glu_applies(groups: &[PqGroup], m: usize, prec: PqPrec) -> bool {
    let [g] = groups else { return false };
    m > 64 && g.n.is_multiple_of(512) && two_up(&g.rows(0, g.n), m, prec == PqPrec::Int16)
}

/// Two blocks of 128 tokens an SM pay once nearly every SM has them.
fn two_up(g: &Rows, m: usize, two: bool) -> bool {
    blocks(g.n, 128) * blocks(m, 128) >= 2 * SMS - 16 && !(two && g.fmt == PqFmt::Q6K)
}

/// [`matmul_act`] after quantising `x` into `act`.
#[allow(clippy::too_many_arguments)]
pub fn matmul(groups: &[PqGroup], x: (&CuBuf, u64), act: &PqAct, y: (&CuBuf, u64), m: usize, ldy: usize, accum: bool,
              prec: PqPrec, launch: &crate::qwen35::Launch) -> Result<()> {
    let vals = m * groups[0].k;
    ensure!(vals <= act.hi.len(), "{m} rows of {} activations in room for {}", groups[0].k, act.hi.len());
    let grid = [blocks(vals / 32, 256), 1, 1];
    if m <= act.few_rows() || prec == PqPrec::Int16 {
        launch("pq_quant2", &[x, (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[vals as u32], grid, [256, 1, 1])?;
    } else {
        launch("pq_quant1", &[x, (&act.hi, 0), (&act.meta, 0)], &[vals as u32], grid, [256, 1, 1])?;
    }
    matmul_act(groups, act, y, m, ldy, accum, prec, launch)
}

/// `y[..rows] = act . w[..rows, :]`: one row of activations by the first rows of a weight.
pub fn matmul_first_rows(g: &PqGroup, act: &PqAct, y: (&CuBuf, u64), rows: usize, launch: &crate::qwen35::Launch) -> Result<()> {
    let (rows, w) = (rows.min(g.n), g.off.map(|o| (&g.buf, o as u64)));
    let grid = line_grid(rows, g.k);
    launch(&format!("pq_line_{}", g.fmt.tag()), &[(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[1], w[2], w[3], y],
           &[g.k as u32, rows as u32, 1, g.n as u32, 0], grid.0, grid.1)
}

/// `y[m, ..of.len()] = act[m] . w[of, :]` for up to [`PqAct::few_rows`] rows of activations, `y`'s
/// rows being `ldy` apart.
pub fn matmul_few_some_rows(g: &PqGroup, act: &PqAct, y: (&CuBuf, u64), m: usize, of: std::ops::Range<usize>, ldy: usize, launch: &crate::qwen35::Launch) -> Result<()> {
    ensure!((1..=act.few_rows()).contains(&m), "{m} rows of activations, at most {}", act.few_rows());
    ensure!(of.end <= g.n && of.len() <= ldy, "rows {of:?} of a weight of {}, {ldy} apart", g.n);
    let r = g.rows(of.start, of.len());
    let (w, form) = (r.off.map(|o| (r.buf, o as u64)), act.form(m, g.k, &[(g.fmt, r.n)]));
    launch(&format!("{}_{}", form.name, g.fmt.tag()), &[(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[1], w[2], w[3], y],
           &[g.k as u32, r.n as u32, m as u32, ldy as u32, 0], [blocks(r.n, form.rows(g.fmt)), 1, 1], [form.threads as u32, 1, 1])
}

pub const MOST_PARTS: usize = 4;

/// The parts of K with which a short product has about two blocks an SM.
pub fn parts_for(g: &PqGroup, act: &PqAct) -> usize {
    let most = if act.blackwell { 340 } else { 2 * SMS as usize };
    [MOST_PARTS, 2].into_iter().find(|p| g.k.is_multiple_of(256 * p) && p * blocks(g.n, WIDE16.rows(g.fmt)) as usize <= most).unwrap_or(1)
}

/// The product of a few rows with one weight as `parts` sums over the columns of `y`, each
/// `[m][n]`, one behind the other, for a reader that adds them: more blocks than [`matmul_act`]
/// has for a short `n`. Other low bits than its, so only for what nothing is compared with.
pub fn matmul_parts(g: &PqGroup, act: &PqAct, y: (&CuBuf, u64), m: usize, parts: usize, launch: &crate::qwen35::Launch) -> Result<()> {
    ensure!(m <= WIDE_ROWS && (g.k / parts).is_multiple_of(256) && g.k.is_multiple_of(parts), "{m} rows of {} in {parts} parts", g.k);
    let w = g.off.map(|o| (&g.buf, o as u64));
    launch(&format!("pq_wide16_parts_{}", g.fmt.tag()), &[(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[1], w[2], w[3], y],
           &[g.k as u32, g.n as u32, m as u32, g.n as u32, 0], [blocks(g.n, WIDE16.rows(g.fmt)), parts as u32, 1], [512, 1, 1])
}

/// The launch of `pq_line` over `n` rows of `k` weights: `(grid, block)`. A block is one warp, a
/// row, where rows are short; two for long ones, which one warp a block could not keep fed.
fn line_grid(n: usize, k: usize) -> ([u32; 3], [u32; 3]) {
    let warps = line_warps(k);
    ([blocks(n, warps), 1, 1], [32 * warps as u32, 1, 1])
}

/// Rows up to which the weights are read in the structure of one row (`pq_line2_`; at three and four rows the tensor-core form was faster): the
/// bits of every row are those of the other forms. `OJAS_PQ_LINE_FEW=0` takes the tensor-core form for them.
pub const LINE_FEW_MAX: usize = 2;

pub(crate) fn line_few(m: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !(2..=LINE_FEW_MAX).contains(&m) { return false; }
    match LINE_FEW.load(Relaxed) {
        0 => false,
        1 => true,
        _ => { static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ENV.get_or_init(|| std::env::var("OJAS_PQ_LINE_FEW").map_or(true, |v| v != "0")) }
    }
}

/// Takes the choice of `line_few` from the caller (`Some`) or the environment (`None`); for tests and timings.
pub fn set_line_few(on: Option<bool>) {
    LINE_FEW.store(match on { Some(false) => 0, Some(true) => 1, None => 2 }, std::sync::atomic::Ordering::Relaxed);
}
static LINE_FEW: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn line_groups_name(_m: usize) -> &'static str { "pq_line2_groups" }

fn line_warps(k: usize) -> usize { if k > 8192 { 2 } else { 1 } }

/// The groups of a fused weight by one row or a few, three groups to a launch: the narrow ones first,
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
        let warps = line_warps(part[0].k);
        let fmts: Vec<_> = part.iter().map(|g| (g.fmt, g.n)).collect();
        let form = act.form(m, part[0].k, &fmts);
        let line = m == 1 || (line_few(m) && act.force.get().is_none());
        let (name, threads) = if m == 1 { ("pq_line_groups", 32 * warps) } else if line { (line_groups_name(m), 32 * warps) } else { (form.groups, form.threads) };
        let grid = part.iter().map(|g| blocks(g.n, if line { warps } else { form.rows(g.fmt) })).sum();
        launch(name, &bufs, &c, [grid, 1, 1], [threads as u32, 1, 1])?;
    }
    Ok(())
}

/// Launch reads of the first `bytes` of a fused weight, in the order the matmul of up to
/// [`GEMV_ROWS`] rows reads it, into the L2 (`replay_fetch`), in 85 blocks: the best of 21 to 170 beside the small kernels of a step.
pub fn fetch(groups: &[PqGroup], bytes: usize, sink: &CuBuf, launch: &crate::qwen35::Launch) -> Result<()> {
    let mut by: Vec<&PqGroup> = groups.iter().collect();
    by.sort_by_key(|g| g.n);
    let (mut bufs, mut kb, mut left) = (Vec::new(), Vec::new(), bytes);
    for i in 0..3 {
        let g = by.get(i).copied().unwrap_or(by[0]);
        let row = g.fmt.planes().map(|p| p * (g.k / 256));
        let rows = if i < by.len() { (left / row.iter().sum::<usize>()).min(g.n) } else { 0 };
        left -= rows * row.iter().sum::<usize>();
        for (o, r) in g.off.into_iter().zip(row) {
            bufs.push((&g.buf, o as u64));
            kb.push((rows * r).div_ceil(1024).min((g.buf.len() - o) / 1024) as u32);
        }
    }
    bufs.push((sink, 0));
    launch("replay_fetch", &bufs, &kb, [85, 1, 1], [256, 1, 1])
}

/// [`matmul_act`] of one group for up to [`WIDE_ROWS`] rows whose 16-bit activations (`hi`, `lo`, factors) are at the given places, in the
/// form a step takes: the bits of a row are those of any step's. For the many-row paths that keep their rows' bits equal to a step's.
pub fn matmul_rows_at(g: &PqGroup, act: [(&CuBuf, u64); 3], y: (&CuBuf, u64), m: usize, ldy: usize, blackwell: bool, launch: &crate::qwen35::Launch) -> Result<()> {
    ensure!((1..=WIDE_ROWS).contains(&m), "{m} rows");
    let k = g.k;
    for r in g.rounds(m) {
        let (t, w) = (r.fmt.tag(), r.off.map(|o| (r.buf, o as u64)));
        let out = (y.0, y.1 + 4 * r.col as u64);
        let bufs = [act[0], act[1], act[2], w[0], w[1], w[2], w[3], out];
        let c = [k as u32, r.n as u32, m as u32, ldy as u32, 0];
        if m == 1 {
            let (grid, block) = line_grid(r.n, k);
            launch(&format!("pq_line_{t}"), &bufs, &c, grid, block)?;
        } else {
            let form = Form::of(m, k, &[(r.fmt, r.n)], blackwell);
            launch(&format!("{}_{t}", form.name), &bufs, &c, [blocks(r.n, form.rows(r.fmt)), 1, 1], [form.threads as u32, 1, 1])?;
        }
    }
    Ok(())
}

/// [`matmul_rows_at`] for any number of rows: sixteen-row groups side by side in one launch per round of the weight (`pq_widey2_*`), each row
/// with the bits of a step's. The many-row paths that keep their rows' bits equal to a step's.
pub fn matmul_rows_many(g: &PqGroup, act: [(&CuBuf, u64); 3], y: (&CuBuf, u64), m: usize, ldy: usize, launch: &crate::qwen35::Launch) -> Result<()> {
    ensure!(m >= 1 && g.k % 256 == 0, "{m} rows");
    let k = g.k;
    // the rows of W a block takes (`PqWideMem::NR` for 1,024 threads)
    let nr = |f: PqFmt| 1024 / (2 * f.chains());
    // rows of X to a block: 16 or 32 (`OJAS_Q4_Y_ROWS`)
    let mx = std::env::var("OJAS_Q4_Y_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| [16, 32].contains(v)).unwrap_or(16);
    let groups = m.div_ceil(mx);
    let kern = if mx == 16 { "pq_widey2" } else { "pq_widey4" };
    for r in g.rounds(1) {
        let (t, w) = (r.fmt.tag(), r.off.map(|o| (r.buf, o as u64)));
        let out = (y.0, y.1 + 4 * r.col as u64);
        let bufs = [act[0], act[1], act[2], w[0], w[1], w[2], w[3], out];
        let c = [k as u32, r.n as u32, m as u32, ldy as u32, 0];
        launch(&format!("{kern}_{t}"), &bufs, &c, [(r.n.div_ceil(nr(r.fmt)) * groups) as u32, 1, 1], [1024, 1, 1])?;
    }
    Ok(())
}

/// `y[m, col..] (+)= x[m, :] . W` for every group of a fused weight, rows of `y` being `ldy`
/// apart, of the activations already in `act`. Up to [`GEMV_ROWS`] rows take one pass of
/// 16-bit activations (a row's result has the same bits however many run together); more take the GEMM at `prec`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_act(groups: &[PqGroup], act: &PqAct, y: (&CuBuf, u64), m: usize, ldy: usize, accum: bool,
                  prec: PqPrec, launch: &crate::qwen35::Launch) -> Result<()> {
    let k = groups[0].k;
    let gemv = m <= act.few_rows();
    if gemv && groups.len() > 1 {
        return few_groups(groups, act, y, m, ldy, accum, launch);
    }
    for g in groups.iter().flat_map(|g| g.rounds(m)) {
        let (t, w) = (g.fmt.tag(), g.off.map(|o| (g.buf, o as u64)));
        let out = (y.0, y.1 + 4 * g.col as u64);
        let c = |acc: bool| [k as u32, g.n as u32, m as u32, ldy as u32, acc as u32];
        if gemv {
            let bufs = [(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[1], w[2], w[3], out];
            if m == 1 {
                let (grid, block) = line_grid(g.n, k);
                launch(&format!("pq_line_{t}"), &bufs, &c(accum), grid, block)?;
            } else if line_few(m) && act.force.get().is_none() {
                let (grid, block) = line_grid(g.n, k);
                launch(&format!("pq_line{m}_{t}"), &bufs, &c(accum), grid, block)?;
            } else {
                let form = act.form(m, k, &[(g.fmt, g.n)]);
                launch(&format!("{}_{t}", form.name), &bufs, &c(accum), [blocks(g.n, form.rows(g.fmt)), 1, 1], [form.threads as u32, 1, 1])?;
            }
            continue;
        }
        // two planes: one pass over the weights multiplies both
        let two = prec == PqPrec::Int16;
        let mut bufs = vec![(&act.hi, 0)];
        if two { bufs.push((&act.lo, 0)); }
        bufs.extend([(&act.meta, 0), w[0], w[1], w[2], w[3], out]);
        let p = if two { "w" } else { "" };
        // K in parts that run side by side, where one part a tile leaves SMs idle: each writes its
        // own sums, which are added after, in their order, so a product is the same every time
        let ns = parts_of_k(m, g.n, k);
        if ns > 1 && ns * m * g.n * 4 <= act.part.len() {
            *bufs.last_mut().unwrap() = (&act.part, 0);
            launch(&format!("pq_gemm64p{p}_{t}"), &bufs, &c(false), [blocks(m, 64), blocks(g.n, 128), ns as u32], [256, 1, 1])?;
            launch("pq_sum_parts", &[(&act.part, 0), out], &[g.n as u32, m as u32, ldy as u32, accum as u32, ns as u32], [blocks(m * g.n, 256), 1, 1], [256, 1, 1])?;
        } else {
            let bm = if narrow_tiles(g.n, m) { 64 } else { 128 };
            let (name, threads) = if bm == 128 && two_up(&g, m, two) { (format!("pq_gemm128t{p}_{t}"), 128) } else { (format!("pq_gemm{bm}{p}_{t}"), 256) };
            launch(&name, &bufs, &c(accum), [blocks(m, bm), blocks(g.n, 128), 1], [threads, 1, 1])?;
        }
    }
    Ok(())
}
