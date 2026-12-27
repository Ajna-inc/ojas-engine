//! Integer matrix products for the host: 8-bit and 4-bit weights against 8-bit activations.
//!
//! A weight matrix is stored in panels of 16 output rows. Inside a panel the inputs run in steps of four: one
//! step is 16 rows times 4 inputs, 64 bytes, which one AVX-512 `vpdpbusd` multiplies against the same four
//! activations broadcast to every lane. The weights are unsigned (the signed value plus 128 for 8 bits, plus 8
//! for 4 bits), the activations signed, so no operand has to be flipped; the offset is removed from the sum
//! with the activations' group sums. Scales are applied per group of inputs (4 bits: 64 inputs; 8 bits: the
//! whole row, or `gk` inputs) in `f32`.
//!
//! * [`QMat`]: packed weights and their scales (`n` rows by `k` inputs; `k` is padded to a multiple of 64).
//! * [`QAct`]: `m` activation rows quantised per row, with the sums of every 64 inputs.
//! * [`gemm`]: `out[m][n] = act * weights^T (+ bias)`, over the shared thread pool. One row (`m == 1`) takes
//!   the streaming path that is bound by memory bandwidth; many rows take register tiles of up to 8 rows by
//!   32 outputs.
//!
//! Without AVX-512 VNNI an AVX2 kernel or, failing that, portable code does the same arithmetic. The three give
//! equal integer sums; `OJAS_CPU_ISA=scalar|avx2|avx512` picks one for a test.

use crate::cpu_math::parallel;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Outputs per panel.
pub const NR: usize = 16;
/// Inputs per quantisation group of 4-bit weights, and the granularity of the activation sums.
pub const G64: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    Scalar,
    Avx2,
    Avx512,
}

/// The instruction set the kernels use: the best the machine has, unless `OJAS_CPU_ISA` names a lower one.
pub fn isa() -> Isa {
    use std::sync::OnceLock;
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let best = detect();
        match std::env::var("OJAS_CPU_ISA").ok().as_deref() {
            Some("scalar") => Isa::Scalar,
            Some("avx2") if best != Isa::Scalar => Isa::Avx2,
            _ => best,
        }
    })
}

fn detect() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            return Isa::Avx512;
        }
        if std::is_x86_feature_detected!("avx2") {
            return Isa::Avx2;
        }
    }
    Isa::Scalar
}

/// Memory a matrix can borrow from: an owned buffer or a mapped file.
pub trait Backing: Send + Sync {
    fn bytes(&self) -> &[u8];
}

impl Backing for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
}

/// A byte range of a shared backing, so packed weights can stay in the mapped file they came from.
#[derive(Clone)]
pub struct Bytes {
    owner: Arc<dyn Backing>,
    from: usize,
    len: usize,
}

impl Bytes {
    pub fn owned(v: Vec<u8>) -> Bytes {
        let len = v.len();
        Bytes { owner: Arc::new(v), from: 0, len }
    }
    pub fn shared(owner: Arc<dyn Backing>, from: usize, len: usize) -> Bytes {
        assert!(from + len <= owner.bytes().len());
        Bytes { owner, from, len }
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.owner.bytes()[self.from..self.from + self.len]
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bits {
    B8,
    B4,
}

/// Packed weights: `n` outputs by `k` inputs, scales per group of `gk` inputs.
#[derive(Clone)]
pub struct QMat {
    pub n: usize,
    /// Inputs, a multiple of 64 (the caller's activations are zero past its own `k`).
    pub kp: usize,
    pub bits: Bits,
    /// Inputs per scale group (a multiple of 64 dividing `kp`).
    pub gk: usize,
    /// Panels of 16 outputs.
    pub panels: usize,
    data: Bytes,
    /// `[panel][group][16]` scales: `f32` bits for 8-bit weights, `bf16` bits (in the low half) for 4-bit.
    scales: Bytes,
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn round_up(v: usize, m: usize) -> usize {
    v.div_ceil(m) * m
}

impl QMat {
    pub fn groups(&self) -> usize {
        self.kp / self.gk
    }

    fn panel_bytes(bits: Bits, kp: usize) -> usize {
        match bits {
            Bits::B8 => kp * NR,
            Bits::B4 => kp * NR / 2,
        }
    }

    /// Bytes of weights and scales held (what a run streams per product).
    pub fn bytes(&self) -> usize {
        self.data.len() + self.scales.len()
    }

    /// 8-bit weights from float rows (`n` rows of `k`), one scale per row (`gk == 0`) or per `gk` inputs.
    pub fn q8_from_f32(w: &[f32], n: usize, k: usize, gk: usize) -> QMat {
        let kp = round_up(k, G64);
        let gk = if gk == 0 { kp } else { gk };
        assert!(gk % G64 == 0 && kp % gk == 0, "group of {gk} inputs does not divide {kp}");
        let g = kp / gk;
        let panels = n.div_ceil(NR);
        let pb = Self::panel_bytes(Bits::B8, kp);
        let mut data = vec![0x80u8; panels * pb];
        let mut sc = vec![1f32; panels * g * NR];
        let (dp, sp) = (data.as_mut_ptr() as usize, sc.as_mut_ptr() as usize);
        crate::fastops::for_each(panels, NR * kp, &|p| {
            // SAFETY: a panel owns its data bytes and its scale entries.
            let panel = unsafe { std::slice::from_raw_parts_mut((dp as *mut u8).add(p * pb), pb) };
            let scales = unsafe { std::slice::from_raw_parts_mut((sp as *mut f32).add(p * g * NR), g * NR) };
            for c in 0..NR {
                let r = p * NR + c;
                if r >= n {
                    break;
                }
                let row = &w[r * k..(r + 1) * k];
                for gi in 0..g {
                    let (a, b) = (gi * gk, ((gi + 1) * gk).min(k));
                    let blk = if a < k { &row[a..b] } else { &row[0..0] };
                    let m = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let s = if m > 0.0 { m / 127.0 } else { 1.0 };
                    scales[gi * NR + c] = s;
                    let inv = 1.0 / s;
                    for (j, v) in blk.iter().enumerate() {
                        let q = (v * inv).round().clamp(-127.0, 127.0) as i32 + 128;
                        set_q8(panel, c, a + j, q as u8);
                    }
                }
            }
        });
        QMat { n, kp, bits: Bits::B8, gk, panels, data: Bytes::owned(data), scales: Bytes::owned(f32_bytes(&sc)) }
    }

    /// 8-bit weights from rows already quantised (`q`: `n` rows of `k` signed values, `scale`: one per row).
    pub fn q8_from_rows(q: &[i8], scale: &[f32], n: usize, k: usize) -> QMat {
        let kp = round_up(k, G64);
        let panels = n.div_ceil(NR);
        let pb = Self::panel_bytes(Bits::B8, kp);
        let mut data = vec![0x80u8; panels * pb];
        let mut sc = vec![1f32; panels * NR];
        for r in 0..n {
            let (p, c) = (r / NR, r % NR);
            sc[p * NR + c] = scale[r];
            for j in 0..k {
                set_q8(&mut data[p * pb..(p + 1) * pb], c, j, (i32::from(q[r * k + j]) + 128) as u8);
            }
        }
        QMat { n, kp, bits: Bits::B8, gk: kp, panels, data: Bytes::owned(data), scales: Bytes::owned(f32_bytes(&sc)) }
    }

    /// 4-bit weights from float rows: a `bf16` scale per 64 inputs chosen from a few clipping levels for the least
    /// squared error, codes in -8..=7.
    pub fn q4_from_f32(w: &[f32], n: usize, k: usize) -> QMat {
        let kp = round_up(k, G64);
        let g = kp / G64;
        let panels = n.div_ceil(NR);
        let pb = Self::panel_bytes(Bits::B4, kp);
        let mut data = vec![0x88u8; panels * pb];
        let mut sc = vec![0u16; panels * g * NR];
        let one = (1.0f32.to_bits() >> 16) as u16;
        sc.iter_mut().for_each(|s| *s = one);
        let (dp, sp) = (data.as_mut_ptr() as usize, sc.as_mut_ptr() as usize);
        crate::fastops::for_each(panels, NR * kp * 4, &|p| {
            // SAFETY: a panel owns its data bytes and its scale entries.
            let panel = unsafe { std::slice::from_raw_parts_mut((dp as *mut u8).add(p * pb), pb) };
            let scales = unsafe { std::slice::from_raw_parts_mut((sp as *mut u16).add(p * g * NR), g * NR) };
            for c in 0..NR {
                let r = p * NR + c;
                if r >= n {
                    break;
                }
                for gi in 0..g {
                    let (a, b) = (gi * G64, ((gi + 1) * G64).min(k));
                    if a >= k {
                        continue;
                    }
                    let blk = &w[r * k + a..r * k + b];
                    let (scale, codes) = q4_block(blk);
                    scales[gi * NR + c] = (scale.to_bits() >> 16) as u16;
                    for (j, q) in codes.iter().enumerate() {
                        set_q4(panel, c, a + j, *q);
                    }
                }
            }
        });
        QMat { n, kp, bits: Bits::B4, gk: G64, panels, data: Bytes::owned(data), scales: Bytes::owned(u16_bytes(&sc)) }
    }

    /// Wrap bytes already in the panel layout (a model file): `data` and `scales` as `bytes()` of another matrix.
    pub fn from_parts(n: usize, k: usize, bits: Bits, gk: usize, data: Bytes, scales: Bytes) -> QMat {
        let kp = round_up(k, G64);
        let gk = if gk == 0 { kp } else { gk };
        let panels = n.div_ceil(NR);
        assert_eq!(data.len(), panels * Self::panel_bytes(bits, kp), "packed weights have the wrong size");
        let sb = if bits == Bits::B8 { 4 } else { 2 };
        assert_eq!(scales.len(), panels * (kp / gk) * NR * sb, "packed scales have the wrong size");
        QMat { n, kp, bits, gk, panels, data, scales }
    }

    pub fn data(&self) -> &[u8] {
        self.data.as_slice()
    }

    pub fn scale_bytes(&self) -> &[u8] {
        self.scales.as_slice()
    }

    /// The matrix as float rows (for tests and for rows read one at a time).
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let (p, c) = (r / NR, r % NR);
        let g = self.groups();
        let pb = Self::panel_bytes(self.bits, self.kp);
        let panel = &self.data.as_slice()[p * pb..(p + 1) * pb];
        for (j, o) in out.iter_mut().enumerate().take(self.kp) {
            let gi = j / self.gk;
            let at = (p * g + gi) * NR + c;
            *o = match self.bits {
                Bits::B8 => {
                    let s = f32::from_le_bytes(self.scales.as_slice()[at * 4..at * 4 + 4].try_into().unwrap());
                    (i32::from(get_q8(panel, c, j)) - 128) as f32 * s
                }
                Bits::B4 => {
                    let s = bf16_to_f32(u16::from_le_bytes([self.scales.as_slice()[at * 2], self.scales.as_slice()[at * 2 + 1]]));
                    (i32::from(get_q4(panel, c, j)) - 8) as f32 * s
                }
            };
        }
    }
}

/// Int8 offset code of input `j` of output `c` inside one panel.
fn set_q8(panel: &mut [u8], c: usize, j: usize, v: u8) {
    panel[(j / 4) * 64 + c * 4 + j % 4] = v;
}

fn get_q8(panel: &[u8], c: usize, j: usize) -> u8 {
    panel[(j / 4) * 64 + c * 4 + j % 4]
}

/// 4-bit codes: 64 bytes per 8 inputs; byte `c * 4 + (j % 4)` holds input `8b + j % 4` in its low nibble and input
/// `8b + 4 + j % 4` in its high one.
fn set_q4(panel: &mut [u8], c: usize, j: usize, v: u8) {
    let (b, r) = (j / 8, j % 8);
    let at = b * 64 + c * 4 + r % 4;
    if r < 4 {
        panel[at] = (panel[at] & 0xF0) | (v & 15);
    } else {
        panel[at] = (panel[at] & 0x0F) | ((v & 15) << 4);
    }
}

fn get_q4(panel: &[u8], c: usize, j: usize) -> u8 {
    let (b, r) = (j / 8, j % 8);
    let v = panel[b * 64 + c * 4 + r % 4];
    if r < 4 {
        v & 15
    } else {
        v >> 4
    }
}

/// One block of 64 inputs as 4-bit codes (value plus 8) with a bfloat16 scale.
fn q4_block(blk: &[f32]) -> (f32, Vec<u8>) {
    let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut best = (f32::MAX, 1f32);
    for clip in [1.0f32, 0.92, 0.85, 0.78, 0.7] {
        let scale = if amax > 0.0 { f32::from_bits((amax * clip / 7.0).to_bits() & 0xffff_0000) } else { 1.0 };
        let err: f32 = blk.iter().map(|v| (v - scale * (v / scale).round().clamp(-8.0, 7.0)).powi(2)).sum();
        if err < best.0 {
            best = (err, scale);
        }
    }
    let codes = blk.iter().map(|v| ((v / best.1).round().clamp(-8.0, 7.0) as i8 + 8) as u8 & 15).collect();
    (best.1, codes)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Activation rows as signed bytes with a scale per row and the sum of every 64 inputs.
pub struct QAct {
    pub m: usize,
    pub kp: usize,
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    /// `[m][kp / 64]`
    pub gsum: Vec<i32>,
}

impl QAct {
    pub fn new() -> QAct {
        QAct { m: 0, kp: 0, q: vec![], scale: vec![], gsum: vec![] }
    }

    /// Quantise `m` rows of `k` floats (stride `ldx`), padding each row to a multiple of 64 with zeros.
    pub fn quantise(&mut self, x: &[f32], m: usize, k: usize, ldx: usize) {
        let kp = round_up(k, G64);
        self.m = m;
        self.kp = kp;
        self.q.clear();
        self.q.resize(m * kp, 0);
        self.scale.clear();
        self.scale.resize(m, 0.0);
        self.gsum.clear();
        self.gsum.resize(m * (kp / G64), 0);
        let (qp, sp, gp) = (self.q.as_mut_ptr() as usize, self.scale.as_mut_ptr() as usize, self.gsum.as_mut_ptr() as usize);
        let work = |r: usize| {
            // SAFETY: each row writes its own slices.
            let q = unsafe { std::slice::from_raw_parts_mut((qp as *mut i8).add(r * kp), kp) };
            let gs = unsafe { std::slice::from_raw_parts_mut((gp as *mut i32).add(r * (kp / G64)), kp / G64) };
            let s = quantise_row(&x[r * ldx..r * ldx + k], q, gs);
            unsafe { *(sp as *mut f32).add(r) = s };
        };
        if m * k < 1 << 15 {
            (0..m).for_each(work);
        } else {
            let next = AtomicUsize::new(0);
            parallel(threads(), &|_, _| loop {
                let r = next.fetch_add(1, Ordering::Relaxed);
                if r >= m {
                    break;
                }
                work(r);
            });
        }
    }
}

impl Default for QAct {
    fn default() -> Self {
        Self::new()
    }
}

/// One row to bytes in -127..=127; returns the scale (the row's largest magnitude over 127) and fills the group sums.
fn quantise_row(x: &[f32], q: &mut [i8], gs: &mut [i32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 {
        // SAFETY: the instruction set was detected.
        return unsafe { quantise_row_avx512(x, q, gs) };
    }
    let m = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let s = if m > 0.0 { m / 127.0 } else { 1.0 };
    let inv = 1.0 / s;
    for (d, v) in q.iter_mut().zip(x) {
        *d = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    for (g, c) in gs.iter_mut().zip(q.chunks(G64)) {
        *g = c.iter().map(|&v| i32::from(v)).sum();
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantise_row_avx512(x: &[f32], q: &mut [i8], gs: &mut [i32]) -> f32 {
    use std::arch::x86_64::*;
    let k = x.len();
    let mut mx = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= k {
        mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_loadu_ps(x.as_ptr().add(i))));
        i += 16;
    }
    let mut m = _mm512_reduce_max_ps(mx);
    while i < k {
        m = m.max(x[i].abs());
        i += 1;
    }
    let s = if m > 0.0 { m / 127.0 } else { 1.0 };
    let inv = _mm512_set1_ps(1.0 / s);
    let (lo, hi) = (_mm512_set1_epi32(-127), _mm512_set1_epi32(127));
    let mut i = 0;
    while i + 16 <= k {
        let v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), inv));
        let v = _mm512_min_epi32(_mm512_max_epi32(v, lo), hi);
        _mm_storeu_si128(q.as_mut_ptr().add(i) as *mut __m128i, _mm512_cvtepi32_epi8(v));
        i += 16;
    }
    while i < k {
        q[i] = (x[i] / s).round_ties_even().clamp(-127.0, 127.0) as i8;
        i += 1;
    }
    for v in q[k..].iter_mut() {
        *v = 0;
    }
    for (g, c) in gs.iter_mut().zip(q.chunks(G64)) {
        let mut acc = _mm512_setzero_si512();
        let ones = _mm512_set1_epi16(1);
        for j in 0..c.len() / 32 {
            let v = _mm512_cvtepi8_epi16(_mm256_loadu_si256(c.as_ptr().add(j * 32) as *const __m256i));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(v, ones));
        }
        *g = _mm512_reduce_add_epi32(acc);
    }
    s
}

/// Worker count for the products: the physical cores unless `OJAS_CPU_THREADS` says otherwise.
pub fn threads() -> usize {
    use std::sync::OnceLock;
    static T: OnceLock<usize> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("OJAS_CPU_THREADS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or_else(physical_cores)
    })
}

/// Cores without their hyper-threads (every core counted once).
pub fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut seen = std::collections::HashSet::new();
    for i in 0..logical.max(256) {
        let p = format!("/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list");
        match std::fs::read_to_string(&p) {
            Ok(s) => {
                seen.insert(s.trim().to_string());
            }
            Err(_) if i >= logical => break,
            Err(_) => {}
        }
    }
    if seen.is_empty() {
        logical
    } else {
        seen.len().min(logical)
    }
}

/// What to do with the products besides scaling them.
#[derive(Clone, Copy, Default)]
pub struct Epilogue<'a> {
    pub bias: Option<&'a [f32]>,
    /// Add to the output instead of overwriting it.
    pub accumulate: bool,
}

/// `out[r * ldo + c]` for `r < act.m` and `c < w.n`.
pub fn gemm(w: &QMat, act: &QAct, out: &mut [f32], ldo: usize, epi: Epilogue) {
    assert_eq!(act.kp, w.kp, "activation width {} against weights of {}", act.kp, w.kp);
    assert!(out.len() >= (act.m.saturating_sub(1)) * ldo + w.n);
    if act.m == 0 {
        return;
    }
    let outp = out.as_mut_ptr() as usize;
    let nt = threads();
    if act.m == 1 || act.m < 4 {
        // streaming: groups of four panels, handed out dynamically
        let group = 4usize;
        let tasks = w.panels.div_ceil(group);
        let next = AtomicUsize::new(0);
        let body = |_: usize, _: usize| loop {
            let t = next.fetch_add(1, Ordering::Relaxed);
            if t >= tasks {
                break;
            }
            let p0 = t * group;
            let np = group.min(w.panels - p0);
            for r0 in 0..act.m {
                // SAFETY: tasks write disjoint column ranges.
                unsafe { tile(w, act, outp as *mut f32, ldo, epi, p0, np, r0, 1) };
            }
        };
        if tasks * w.kp * 16 < 1 << 18 {
            body(0, 1)
        } else {
            parallel(nt.min(tasks), &body);
        }
        return;
    }
    // register tiles of 8 rows by 2 panels; a task is a pair of panels and a block of rows
    let mblock = 64usize;
    let (pairs, mblocks) = (w.panels.div_ceil(2), act.m.div_ceil(mblock));
    let tasks = pairs * mblocks;
    let next = AtomicUsize::new(0);
    let body = |_: usize, _: usize| loop {
        let t = next.fetch_add(1, Ordering::Relaxed);
        if t >= tasks {
            break;
        }
        let (pi, mb) = (t / mblocks, t % mblocks);
        let p0 = pi * 2;
        let np = 2.min(w.panels - p0);
        let (r0, r1) = (mb * mblock, ((mb + 1) * mblock).min(act.m));
        let mut r = r0;
        while r < r1 {
            let mr = (r1 - r).min(8);
            // SAFETY: tasks write disjoint blocks of the output.
            unsafe { tile(w, act, outp as *mut f32, ldo, epi, p0, np, r, mr) };
            r += mr;
        }
    };
    if act.m * w.n * w.kp < 1 << 20 {
        body(0, 1)
    } else {
        parallel(nt, &body);
    }
}

/// `mr` rows from `r0` by `np` panels from `p0`.
#[allow(clippy::too_many_arguments)]
unsafe fn tile(w: &QMat, act: &QAct, out: *mut f32, ldo: usize, epi: Epilogue, p0: usize, np: usize, r0: usize, mr: usize) {
    #[cfg(target_arch = "x86_64")]
    match isa() {
        Isa::Avx512 => return tile_avx512(w, act, out, ldo, epi, p0, np, r0, mr),
        Isa::Scalar | Isa::Avx2 => {}
    }
    tile_scalar(w, act, out, ldo, epi, p0, np, r0, mr)
}

/// Portable form of the tile: the same sums, one output at a time.
#[allow(clippy::too_many_arguments)]
unsafe fn tile_scalar(w: &QMat, act: &QAct, out: *mut f32, ldo: usize, epi: Epilogue, p0: usize, np: usize, r0: usize, mr: usize) {
    let g = w.groups();
    let pb = QMat::panel_bytes(w.bits, w.kp);
    let (data, sc) = (w.data.as_slice(), w.scales.as_slice());
    let per = w.gk / G64;
    for p in p0..p0 + np {
        let panel = &data[p * pb..(p + 1) * pb];
        for c in 0..NR {
            let col = p * NR + c;
            if col >= w.n {
                break;
            }
            for r in r0..r0 + mr {
                let x = &act.q[r * act.kp..(r + 1) * act.kp];
                let mut total = 0f32;
                for gi in 0..g {
                    let mut s: i32 = 0;
                    for j in gi * w.gk..(gi + 1) * w.gk {
                        let wv = match w.bits {
                            Bits::B8 => i32::from(get_q8(panel, c, j)),
                            Bits::B4 => i32::from(get_q4(panel, c, j)),
                        };
                        s += wv * i32::from(x[j]);
                    }
                    let zp = if w.bits == Bits::B8 { 128 } else { 8 };
                    let xs: i32 = act.gsum[r * (act.kp / G64) + gi * per..r * (act.kp / G64) + (gi + 1) * per].iter().sum();
                    let at = (p * g + gi) * NR + c;
                    let scale = match w.bits {
                        Bits::B8 => f32::from_le_bytes(sc[at * 4..at * 4 + 4].try_into().unwrap()),
                        Bits::B4 => bf16_to_f32(u16::from_le_bytes([sc[at * 2], sc[at * 2 + 1]])),
                    };
                    total += (s - zp * xs) as f32 * scale;
                }
                let v = total * act.scale[r] + epi.bias.map_or(0.0, |b| b[col]);
                let o = out.add(r * ldo + col);
                *o = if epi.accumulate { *o + v } else { v };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn tile_avx512(w: &QMat, act: &QAct, out: *mut f32, ldo: usize, epi: Epilogue, p0: usize, np: usize, r0: usize, mr: usize) {
    macro_rules! go {
        ($mr:literal, $np:literal) => {
            match w.bits {
                Bits::B8 => kern::<$mr, $np, false>(w, act, out, ldo, epi, p0, r0),
                Bits::B4 => kern::<$mr, $np, true>(w, act, out, ldo, epi, p0, r0),
            }
        };
    }
    macro_rules! by_np {
        ($mr:literal) => {
            match np {
                1 => go!($mr, 1),
                2 => go!($mr, 2),
                3 => go!($mr, 3),
                _ => go!($mr, 4),
            }
        };
    }
    match mr {
        1 => by_np!(1),
        2 => by_np!(2),
        3 => by_np!(3),
        4 => by_np!(4),
        5 => by_np!(5),
        6 => by_np!(6),
        7 => by_np!(7),
        _ => by_np!(8),
    }
}

/// The register tile: `MR` rows by `NP` panels (16 outputs each) over every group of inputs.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kern<const MR: usize, const NP: usize, const Q4: bool>(w: &QMat, act: &QAct, out: *mut f32, ldo: usize, epi: Epilogue, p0: usize, r0: usize) {
    use std::arch::x86_64::*;
    let g = w.groups();
    let pb = QMat::panel_bytes(w.bits, w.kp);
    let gcols = act.kp / G64;
    let per = w.gk / G64;
    let zp = if Q4 { 8 } else { 128 };
    let (data, sc) = (w.data.as_slice().as_ptr(), w.scales.as_slice().as_ptr());
    let xrow = |r: usize| act.q.as_ptr().add((r0 + r) * act.kp);
    let mut facc = [[_mm512_setzero_ps(); NP]; MR];
    let low = _mm512_set1_epi8(0x0F);
    for gi in 0..g {
        let mut iacc = [[_mm512_setzero_si512(); NP]; MR];
        let k0 = gi * w.gk;
        if Q4 {
            for kb in k0 / 8..(k0 + w.gk) / 8 {
                let mut lo = [_mm512_setzero_si512(); NP];
                let mut hi = [_mm512_setzero_si512(); NP];
                for p in 0..NP {
                    let v = _mm512_loadu_si512(data.add((p0 + p) * pb + kb * 64) as *const _);
                    lo[p] = _mm512_and_si512(v, low);
                    hi[p] = _mm512_and_si512(_mm512_srli_epi16(v, 4), low);
                }
                for r in 0..MR {
                    let x = xrow(r).add(kb * 8);
                    let (x0, x1) = (_mm512_set1_epi32(std::ptr::read_unaligned(x as *const i32)), _mm512_set1_epi32(std::ptr::read_unaligned(x.add(4) as *const i32)));
                    for p in 0..NP {
                        iacc[r][p] = _mm512_dpbusd_epi32(iacc[r][p], lo[p], x0);
                        iacc[r][p] = _mm512_dpbusd_epi32(iacc[r][p], hi[p], x1);
                    }
                }
            }
        } else {
            for ks in k0 / 4..(k0 + w.gk) / 4 {
                let mut wv = [_mm512_setzero_si512(); NP];
                for p in 0..NP {
                    wv[p] = _mm512_loadu_si512(data.add((p0 + p) * pb + ks * 64) as *const _);
                }
                for r in 0..MR {
                    let xb = _mm512_set1_epi32(std::ptr::read_unaligned(xrow(r).add(ks * 4) as *const i32));
                    for p in 0..NP {
                        iacc[r][p] = _mm512_dpbusd_epi32(iacc[r][p], wv[p], xb);
                    }
                }
            }
        }
        // remove the offset, scale this group and add it to the row's float sum
        let mut sv = [_mm512_setzero_ps(); NP];
        for p in 0..NP {
            let at = ((p0 + p) * g + gi) * NR;
            sv[p] = if Q4 {
                _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(sc.add(at * 2) as *const __m256i)), 16))
            } else {
                _mm512_loadu_ps(sc.add(at * 4) as *const f32)
            };
        }
        for r in 0..MR {
            let gs = act.gsum.as_ptr().add((r0 + r) * gcols + gi * per);
            let mut s = 0i32;
            for j in 0..per {
                s += *gs.add(j);
            }
            let corr = _mm512_set1_epi32(zp * s);
            for p in 0..NP {
                let f = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[r][p], corr));
                facc[r][p] = _mm512_fmadd_ps(f, sv[p], facc[r][p]);
            }
        }
    }
    for r in 0..MR {
        let sx = _mm512_set1_ps(act.scale[r0 + r]);
        for p in 0..NP {
            let col = (p0 + p) * NR;
            let mut v = _mm512_mul_ps(facc[r][p], sx);
            let valid = w.n.saturating_sub(col).min(NR);
            let m: __mmask16 = if valid >= 16 { 0xFFFF } else { (1u16 << valid) - 1 };
            if let Some(b) = epi.bias {
                v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(m, b.as_ptr().add(col)));
            }
            let o = out.add((r0 + r) * ldo + col);
            if epi.accumulate {
                v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(m, o));
            }
            _mm512_mask_storeu_ps(o, m, v);
        }
    }
}

/// Float weights for the products the 8-bit path is too coarse for (the convolutions of a speech encoder's
/// stem): `n` outputs by `k` inputs in panels of 32 outputs, input-major inside a panel.
pub struct FMat {
    pub n: usize,
    pub k: usize,
    panels: usize,
    data: Vec<f32>,
}

const FN: usize = 32;

impl FMat {
    /// From `n` rows of `k` floats.
    pub fn from_rows(w: &[f32], n: usize, k: usize) -> FMat {
        let panels = n.div_ceil(FN);
        let mut data = vec![0f32; panels * k * FN];
        for r in 0..n {
            let (p, c) = (r / FN, r % FN);
            for j in 0..k {
                data[(p * k + j) * FN + c] = w[r * k + j];
            }
        }
        FMat { n, k, panels, data }
    }
}

/// `out[r * ldo + c] = sum_j x[r * ldx + j] * w[c][j] + bias[c]` for `r < m`.
pub fn sgemm(w: &FMat, x: &[f32], m: usize, ldx: usize, out: &mut [f32], ldo: usize, bias: Option<&[f32]>) {
    if m == 0 {
        return;
    }
    let outp = out.as_mut_ptr() as usize;
    let mblock = 24usize;
    let mblocks = m.div_ceil(mblock);
    let tasks = w.panels * mblocks;
    let next = AtomicUsize::new(0);
    let body = |_: usize, _: usize| loop {
        let t = next.fetch_add(1, Ordering::Relaxed);
        if t >= tasks {
            break;
        }
        let (p, mb) = (t / mblocks, t % mblocks);
        let (r0, r1) = (mb * mblock, ((mb + 1) * mblock).min(m));
        let mut r = r0;
        while r < r1 {
            let mr = (r1 - r).min(6);
            // SAFETY: tasks write disjoint blocks.
            unsafe { ftile(w, x, ldx, outp as *mut f32, ldo, bias, p, r, mr) };
            r += mr;
        }
    };
    if m * w.n * w.k < 1 << 20 {
        body(0, 1)
    } else {
        parallel(threads(), &body);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn ftile(w: &FMat, x: &[f32], ldx: usize, out: *mut f32, ldo: usize, bias: Option<&[f32]>, p: usize, r0: usize, mr: usize) {
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 {
        return ftile_avx512(w, x, ldx, out, ldo, bias, p, r0, mr);
    }
    let cols = (w.n - p * FN).min(FN);
    for r in r0..r0 + mr {
        for c in 0..cols {
            let mut a = bias.map_or(0.0, |b| b[p * FN + c]);
            for j in 0..w.k {
                a += x[r * ldx + j] * w.data[(p * w.k + j) * FN + c];
            }
            *out.add(r * ldo + p * FN + c) = a;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
unsafe fn ftile_avx512(w: &FMat, x: &[f32], ldx: usize, out: *mut f32, ldo: usize, bias: Option<&[f32]>, p: usize, r0: usize, mr: usize) {
    use std::arch::x86_64::*;
    let mut rows = [x.as_ptr(); 6];
    for (i, r) in rows.iter_mut().enumerate() {
        *r = x.as_ptr().add((r0 + i.min(mr - 1)) * ldx);
    }
    let mut acc = [[_mm512_setzero_ps(); 2]; 6];
    let b = w.data.as_ptr().add(p * w.k * FN);
    for j in 0..w.k {
        let (b0, b1) = (_mm512_loadu_ps(b.add(j * FN)), _mm512_loadu_ps(b.add(j * FN + 16)));
        for r in 0..6 {
            let a = _mm512_set1_ps(*rows[r].add(j));
            acc[r][0] = _mm512_fmadd_ps(a, b0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(a, b1, acc[r][1]);
        }
    }
    for r in 0..mr {
        for h in 0..2 {
            let col = p * FN + h * 16;
            let valid = w.n.saturating_sub(col).min(16);
            if valid == 0 {
                continue;
            }
            let m: __mmask16 = if valid >= 16 { 0xFFFF } else { (1u16 << valid) - 1 };
            let mut v = acc[r][h];
            if let Some(bs) = bias {
                v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(m, bs.as_ptr().add(col)));
            }
            _mm512_mask_storeu_ps(out.add((r0 + r) * ldo + col), m, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn reference(w: &QMat, x: &[f32], m: usize, k: usize) -> Vec<f32> {
        // the product of the dequantised weights with the dequantised, quantised activations
        let mut act = QAct::new();
        act.quantise(x, m, k, k);
        let mut out = vec![0f32; m * w.n];
        let mut row = vec![0f32; w.kp];
        for c in 0..w.n {
            w.dequant_row(c, &mut row);
            for r in 0..m {
                let s: f32 = (0..w.kp).map(|j| row[j] * f32::from(act.q[r * w.kp + j]) * act.scale[r]).sum();
                out[r * w.n + c] = s;
            }
        }
        out
    }

    fn check(bits: Bits, n: usize, k: usize, m: usize, gk: usize) {
        let mut seed = 7u64 + (n * 31 + k * 17 + m) as u64;
        let w: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 3.0).collect();
        let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
        let qm = match bits {
            Bits::B8 => QMat::q8_from_f32(&w, n, k, gk),
            Bits::B4 => QMat::q4_from_f32(&w, n, k),
        };
        let mut act = QAct::new();
        act.quantise(&x, m, k, k);
        let mut out = vec![0f32; m * n];
        gemm(&qm, &act, &mut out, n, Epilogue { bias: Some(&bias), accumulate: false });
        let want = reference(&qm, &x, m, k);
        for i in 0..m * n {
            let e = want[i] + bias[i % n];
            assert!((out[i] - e).abs() <= 1e-3 * e.abs().max(1.0) + 1e-3, "{bits:?} n{n} k{k} m{m}: {} against {e} at {i}", out[i]);
        }
    }

    #[test]
    fn products_match_the_dequantised_reference() {
        for (n, k, m) in [(16, 64, 1), (37, 192, 1), (100, 256, 3), (64, 128, 8), (70, 320, 13), (33, 64, 100), (160, 640, 9)] {
            check(Bits::B8, n, k, m, 0);
            check(Bits::B8, n, k, m, 64);
            check(Bits::B4, n, k, m, 0);
        }
    }

    #[test]
    fn the_float_product_matches() {
        let (n, k, m) = (70usize, 50usize, 13usize);
        let mut seed = 9u64;
        let w: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
        let f = FMat::from_rows(&w, n, k);
        let mut out = vec![0f32; m * n];
        sgemm(&f, &x, m, k, &mut out, n, Some(&bias));
        for r in 0..m {
            for c in 0..n {
                let want: f32 = (0..k).map(|j| x[r * k + j] * w[c * k + j]).sum::<f32>() + bias[c];
                assert!((out[r * n + c] - want).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn the_accumulating_epilogue_adds() {
        let (n, k, m) = (48, 128, 5);
        let mut seed = 3u64;
        let w: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let qm = QMat::q8_from_f32(&w, n, k, 0);
        let mut act = QAct::new();
        act.quantise(&x, m, k, k);
        let mut a = vec![0f32; m * n];
        gemm(&qm, &act, &mut a, n, Epilogue::default());
        let mut b = a.clone();
        gemm(&qm, &act, &mut b, n, Epilogue { bias: None, accumulate: true });
        for i in 0..m * n {
            assert!((b[i] - 2.0 * a[i]).abs() < 1e-4);
        }
    }
}
