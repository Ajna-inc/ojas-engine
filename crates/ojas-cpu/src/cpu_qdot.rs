//! Dot products of quantized weight rows (Q4_K, Q6_K, Q5_0, Q8_0, in their file layout) against
//! activations quantized to 8 bits, for up to four activations per pass over a row.
//!
//! The K formats take an activation with one scale per 256 values and, per 32 of them, a small
//! integer step `r` (1..=16) relative to it: value = scale * r * q. The weights' own small integer
//! scales times `r` are applied in the integer multiply-add, so a 256-value block needs one
//! conversion to float per activation while every 32 keeps a scale close to its own range. The
//! 32-value formats take an activation with one scale per 32. Every format reads its row
//! directly: there is no unpacked copy of the weights.

use half::f16;

/// An activation for the K formats: 8-bit values `q`, one scale `d` per 256, the step `r` of each
/// 32, and the sums of `r * q` per 16 (`rs16`).
pub(crate) struct ActK {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub r: Vec<i16>,
    pub rs16: Vec<i16>,
}

/// An activation for the 32-value formats: 8-bit values, one scale and one sum per 32.
pub(crate) struct Act32 {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub s: Vec<i32>,
}

/// An activation in the forms its matrices need.
#[derive(Default)]
pub(crate) struct QAct {
    pub k: Option<ActK>,
    pub b32: Option<Act32>,
}

fn quant_blocks(x: &[f32], n: usize, q: &mut [i8]) -> Vec<f32> {
    x.chunks_exact(n).zip(q.chunks_exact_mut(n)).map(|(xb, qb)| {
        let m = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
        if m == 0.0 {
            qb.fill(0);
            return 0.0;
        }
        let is = 127.0 / m;
        for (o, v) in qb.iter_mut().zip(xb) {
            let y = v * is;
            *o = (y + 0.5f32.copysign(y)) as i32 as i8;
        }
        m / 127.0
    }).collect()
}

pub(crate) fn quant_k(x: &[f32]) -> ActK {
    const STEPS: f32 = 16.0;
    let nb = x.len() / 256;
    let mut q = vec![0i8; x.len()];
    let (mut d, mut r) = (vec![0f32; nb], vec![0i16; nb * 8]);
    for b in 0..nb {
        let xb = &x[b * 256..b * 256 + 256];
        let m = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
        if m == 0.0 {
            r[b * 8..b * 8 + 8].fill(1);
            continue;
        }
        // the 256-value scale is a sixteenth of the largest 32's
        let unit = m / (127.0 * STEPS);
        d[b] = unit;
        for j in 0..8 {
            let xs = &xb[j * 32..j * 32 + 32];
            let mj = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
            let rj = (mj / (127.0 * unit)).ceil().clamp(1.0, STEPS);
            r[b * 8 + j] = rj as i16;
            let is = 1.0 / (unit * rj);
            for (o, v) in q[b * 256 + j * 32..b * 256 + j * 32 + 32].iter_mut().zip(xs) {
                let y = v * is;
                *o = (y + 0.5f32.copysign(y)).clamp(-127.0, 127.0) as i32 as i8;
            }
        }
    }
    let rs16: Vec<i16> = q.chunks_exact(16).enumerate()
        .map(|(g, c)| (c.iter().map(|&v| v as i32).sum::<i32>() * r[g / 2] as i32) as i16).collect();
    ActK { q, d, r, rs16 }
}

pub(crate) fn quant_32(x: &[f32]) -> Act32 {
    let mut q = vec![0i8; x.len()];
    let d = quant_blocks(x, 32, &mut q);
    let s = q.chunks_exact(32).map(|c| c.iter().map(|&v| v as i32).sum()).collect();
    Act32 { q, d, s }
}

/// Whether a type is read against [`ActK`] (otherwise [`Act32`]).
pub(crate) fn wants_k(ty: u32) -> bool { matches!(ty, 12 | 14) }

/// Whether the quantized kernels serve this type.
pub(crate) fn quantized(ty: u32) -> bool { matches!(ty, 6 | 8 | 12 | 14) }

pub(crate) fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    { std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// Activations per pass over a row.
pub(crate) const TOKENS: usize = 6;

/// `out[i] = row . a[i]` for a row of type `ty`, `a.len() == out.len()`.
pub(crate) fn dots(ty: u32, row: &[u8], a: &[&QAct], out: &mut [f32], avx2: bool) {
    for (ac, oc) in a.chunks(TOKENS).zip(out.chunks_mut(TOKENS)) {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            fn arr<'a, const N: usize>(ac: &[&'a QAct]) -> [&'a QAct; N] { std::array::from_fn(|i| ac[i]) }
            // SAFETY: the caller detected AVX2 and FMA at run time.
            unsafe {
                match ac.len() {
                    6 => oc.copy_from_slice(&dots_avx2::<6>(ty, row, arr(ac))),
                    5 => oc.copy_from_slice(&dots_avx2::<5>(ty, row, arr(ac))),
                    4 => oc.copy_from_slice(&dots_avx2::<4>(ty, row, arr(ac))),
                    3 => oc.copy_from_slice(&dots_avx2::<3>(ty, row, arr(ac))),
                    2 => oc.copy_from_slice(&dots_avx2::<2>(ty, row, arr(ac))),
                    _ => oc.copy_from_slice(&dots_avx2::<1>(ty, row, arr(ac))),
                }
            }
            continue;
        }
        for (o, at) in oc.iter_mut().zip(ac) { *o = dot_scalar(ty, row, at); }
    }
}

fn q4k_scales(sc: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut s, mut m) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        if j < 4 {
            s[j] = sc[j] & 63;
            m[j] = sc[j + 4] & 63;
        } else {
            s[j] = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            m[j] = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
    }
    (s, m)
}

fn f16at(b: &[u8], i: usize) -> f32 { f16::from_le_bytes([b[i], b[i + 1]]).to_f32() }

/// The same quantity as the vector kernels, one weight at a time.
pub(crate) fn dot_scalar(ty: u32, row: &[u8], a: &QAct) -> f32 {
    match ty {
        12 => {
            let a = a.k.as_ref().expect("K activation");
            let mut total = 0f32;
            for (sb, blk) in row.chunks_exact(144).enumerate() {
                let (d, dmin) = (f16at(blk, 0), f16at(blk, 2));
                let (s, m) = q4k_scales(&blk[4..16]);
                let (mut isum, mut msum) = (0i32, 0i32);
                for j in 0..8 {
                    let q = &blk[16 + (j / 2) * 32..][..32];
                    let mut p = 0i32;
                    for l in 0..32 {
                        let w = if j % 2 == 0 { q[l] & 0xF } else { q[l] >> 4 };
                        p += w as i32 * a.q[sb * 256 + j * 32 + l] as i32;
                    }
                    isum += p * s[j] as i32 * a.r[sb * 8 + j] as i32;
                    msum += m[j] as i32 * (a.rs16[sb * 16 + 2 * j] as i32 + a.rs16[sb * 16 + 2 * j + 1] as i32);
                }
                total += a.d[sb] * (d * isum as f32 - dmin * msum as f32);
            }
            total
        }
        14 => {
            let a = a.k.as_ref().expect("K activation");
            let mut total = 0f32;
            for (sb, blk) in row.chunks_exact(210).enumerate() {
                let d = f16at(blk, 208);
                let mut isum = 0i32;
                for n in 0..2 {
                    let (ql, qh, sc) = (&blk[n * 64..], &blk[128 + n * 32..], &blk[192 + n * 8..]);
                    for l in 0..32 {
                        let w = [
                            (ql[l] & 0xF) | ((qh[l] & 3) << 4),
                            (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4),
                            (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4),
                            (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4),
                        ];
                        for (i, wv) in w.iter().enumerate() {
                            let e = n * 128 + i * 32 + l;
                            isum += (*wv as i32 - 32) * a.q[sb * 256 + e] as i32 * (sc[e % 128 / 16] as i8) as i32
                                * a.r[sb * 8 + e / 32] as i32;
                        }
                    }
                }
                total += a.d[sb] * d * isum as f32;
            }
            total
        }
        8 => {
            let a = a.b32.as_ref().expect("32 activation");
            row.chunks_exact(34).enumerate().map(|(b, blk)| {
                let p: i32 = (0..32).map(|l| blk[2 + l] as i8 as i32 * a.q[b * 32 + l] as i32).sum();
                f16at(blk, 0) * a.d[b] * p as f32
            }).sum()
        }
        6 => {
            let a = a.b32.as_ref().expect("32 activation");
            row.chunks_exact(22).enumerate().map(|(b, blk)| {
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let mut p = 0i32;
                for j in 0..16 {
                    let lo = ((blk[6 + j] & 0xF) as u32 | ((qh >> j) & 1) << 4) as i32 - 16;
                    let hi = ((blk[6 + j] >> 4) as u32 | ((qh >> (j + 16)) & 1) << 4) as i32 - 16;
                    p += lo * a.q[b * 32 + j] as i32 + hi * a.q[b * 32 + j + 16] as i32;
                }
                f16at(blk, 0) * a.d[b] * p as f32
            }).sum()
        }
        t => unreachable!("no quantized dot for type {t}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    _mm_cvtss_f32(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dots_avx2<const N: usize>(ty: u32, row: &[u8], a: [&QAct; N]) -> [f32; N] {
    use std::arch::x86_64::*;
    let mut facc = [_mm256_setzero_ps(); N];
    let mut fsub = [0f32; N];
    let lo4 = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let rp = row.as_ptr();
    match ty {
        12 => {
            let ak: [&ActK; N] = std::array::from_fn(|t| a[t].k.as_ref().expect("K activation"));
            let mut fmin = [_mm256_setzero_ps(); N];
            for sb in 0..row.len() / 144 {
                let bp = rp.add(sb * 144);
                let blk = std::slice::from_raw_parts(bp, 144);
                let (d, dmin) = (f16at(blk, 0), f16at(blk, 2));
                let (s, m) = q4k_scales(&blk[4..16]);
                let sv = _mm_cvtepu8_epi16(_mm_loadl_epi64(s.as_ptr() as *const __m128i));
                let mv = _mm_cvtepu8_epi16(_mm_loadl_epi64(m.as_ptr() as *const __m128i));
                let mv16 = _mm256_set_m128i(_mm_unpackhi_epi16(mv, mv), _mm_unpacklo_epi16(mv, mv));
                // per token: the weight scale times the activation step of each 32
                let mut srv = [[0i16; 8]; N];
                for t in 0..N {
                    let rv = _mm_loadu_si128(ak[t].r.as_ptr().add(sb * 8) as *const __m128i);
                    _mm_storeu_si128(srv[t].as_mut_ptr() as *mut __m128i, _mm_mullo_epi16(sv, rv));
                }
                let mut iacc = [_mm256_setzero_si256(); N];
                for c in 0..4 {
                    let q = _mm256_loadu_si256(bp.add(16 + c * 32) as *const __m256i);
                    let lo = _mm256_and_si256(q, lo4);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), lo4);
                    for t in 0..N {
                        let qp = ak[t].q.as_ptr().add(sb * 256 + c * 64);
                        let qa = _mm256_loadu_si256(qp as *const __m256i);
                        let qb = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                        let pa = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, qa), _mm256_set1_epi16(srv[t][2 * c]));
                        let pb = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, qb), _mm256_set1_epi16(srv[t][2 * c + 1]));
                        iacc[t] = _mm256_add_epi32(iacc[t], _mm256_add_epi32(pa, pb));
                    }
                }
                for t in 0..N {
                    let da = *ak[t].d.get_unchecked(sb);
                    facc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(d * da), facc[t]);
                    let rs = _mm256_loadu_si256(ak[t].rs16.as_ptr().add(sb * 16) as *const __m256i);
                    fmin[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(mv16, rs)), _mm256_set1_ps(dmin * da), fmin[t]);
                }
            }
            for t in 0..N { fsub[t] = hsum(fmin[t]); }
        }
        14 => {
            let ak: [&ActK; N] = std::array::from_fn(|t| a[t].k.as_ref().expect("K activation"));
            let m2 = _mm256_set1_epi8(0x30);
            let mut fofs = [_mm256_setzero_ps(); N];
            for sb in 0..row.len() / 210 {
                let bp = rp.add(sb * 210);
                let blk = std::slice::from_raw_parts(bp, 210);
                let d = f16at(blk, 208);
                let scs = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(192) as *const __m128i));
                // per token: each 16's scale times its 32's activation step (two 16s share a step)
                let mut srv = [[0i16; 16]; N];
                for t in 0..N {
                    let rv = _mm_loadu_si128(ak[t].r.as_ptr().add(sb * 8) as *const __m128i);
                    let r2 = _mm256_set_m128i(_mm_unpackhi_epi16(rv, rv), _mm_unpacklo_epi16(rv, rv));
                    _mm256_storeu_si256(srv[t].as_mut_ptr() as *mut __m256i, _mm256_mullo_epi16(scs, r2));
                }
                let mut iacc = [_mm256_setzero_si256(); N];
                for n in 0..2 {
                    let ql0 = _mm256_loadu_si256(bp.add(n * 64) as *const __m256i);
                    let ql1 = _mm256_loadu_si256(bp.add(n * 64 + 32) as *const __m256i);
                    let qh = _mm256_loadu_si256(bp.add(128 + n * 32) as *const __m256i);
                    let v = [
                        _mm256_or_si256(_mm256_and_si256(ql0, lo4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m2)),
                        _mm256_or_si256(_mm256_and_si256(ql1, lo4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m2)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), lo4), _mm256_and_si256(qh, m2)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), lo4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m2)),
                    ];
                    for i in 0..4 {
                        let g = n * 8 + 2 * i;
                        for t in 0..N {
                            let scv = _mm256_set_m128i(_mm_set1_epi16(srv[t][g + 1]), _mm_set1_epi16(srv[t][g]));
                            let qa = _mm256_loadu_si256(ak[t].q.as_ptr().add(sb * 256 + n * 128 + i * 32) as *const __m256i);
                            iacc[t] = _mm256_add_epi32(iacc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(v[i], qa), scv));
                        }
                    }
                }
                for t in 0..N {
                    let f = d * *ak[t].d.get_unchecked(sb);
                    facc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[t]), _mm256_set1_ps(f), facc[t]);
                    let rs = _mm256_loadu_si256(ak[t].rs16.as_ptr().add(sb * 16) as *const __m256i);
                    fofs[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(scs, rs)), _mm256_set1_ps(32.0 * f), fofs[t]);
                }
            }
            for t in 0..N { fsub[t] = hsum(fofs[t]); }
        }
        8 => {
            let a3: [&Act32; N] = std::array::from_fn(|t| a[t].b32.as_ref().expect("32 activation"));
            for b in 0..row.len() / 34 {
                let bp = rp.add(b * 34);
                let dw = f16::from_bits(u16::from_le_bytes([*bp, *bp.add(1)])).to_f32();
                let w = _mm256_loadu_si256(bp.add(2) as *const __m256i);
                let aw = _mm256_sign_epi8(w, w);
                for t in 0..N {
                    let qa = _mm256_loadu_si256(a3[t].q.as_ptr().add(b * 32) as *const __m256i);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qa, w)), ones);
                    facc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(dw * *a3[t].d.get_unchecked(b)), facc[t]);
                }
            }
        }
        6 => {
            let a3: [&Act32; N] = std::array::from_fn(|t| a[t].b32.as_ref().expect("32 activation"));
            // bit j of qh -> byte j all ones (the bits spread over the bytes, then compared)
            let spread = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
            let pick = _mm256_set1_epi64x(0x7fbf_dfef_f7fb_fdfe);
            let all = _mm256_set1_epi64x(-1);
            let b4 = _mm256_set1_epi8(0x10);
            let lo4x = _mm_set1_epi8(0x0F);
            for b in 0..row.len() / 22 {
                let bp = rp.add(b * 22);
                let dw = f16::from_bits(u16::from_le_bytes([*bp, *bp.add(1)])).to_f32();
                let qh = u32::from_le_bytes([*bp.add(2), *bp.add(3), *bp.add(4), *bp.add(5)]);
                let qs = _mm_loadu_si128(bp.add(6) as *const __m128i);
                let nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(qs, 4), lo4x), _mm_and_si128(qs, lo4x));
                let bits = _mm256_cmpeq_epi8(_mm256_or_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), spread), pick), all);
                let w = _mm256_or_si256(nib, _mm256_and_si256(bits, b4));
                for t in 0..N {
                    let qa = _mm256_loadu_si256(a3[t].q.as_ptr().add(b * 32) as *const __m256i);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, qa), ones);
                    let f = dw * *a3[t].d.get_unchecked(b);
                    facc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(f), facc[t]);
                    fsub[t] += 16.0 * f * *a3[t].s.get_unchecked(b) as f32;
                }
            }
        }
        t => unreachable!("no quantized dot for type {t}"),
    }
    std::array::from_fn(|t| hsum(facc[t]) - fsub[t])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed >> 8
    }

    /// The vector kernels agree with the scalar ones for every type and token count.
    #[test]
    fn vector_matches_scalar() {
        if !has_avx2() { return; }
        let k = 2304;
        let mut seed = 11u32;
        let acts: Vec<QAct> = (0..7).map(|_| {
            let x: Vec<f32> = (0..k).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            QAct { k: Some(quant_k(&x)), b32: Some(quant_32(&x)) }
        }).collect();
        for (ty, bpb, per) in [(12u32, 144usize, 256usize), (14, 210, 256), (8, 34, 32), (6, 22, 32)] {
            let mut row = vec![0u8; k / per * bpb];
            for b in row.iter_mut() { *b = lcg(&mut seed) as u8; }
            let d = f16::from_f32(0.01).to_le_bytes();
            for blk in row.chunks_exact_mut(bpb) {
                match ty {
                    12 => { blk[0..2].copy_from_slice(&d); blk[2..4].copy_from_slice(&d); }
                    14 => blk[208..210].copy_from_slice(&d),
                    _ => blk[0..2].copy_from_slice(&d),
                }
            }
            let refs: Vec<&QAct> = acts.iter().collect();
            let mut out = vec![0f32; refs.len()];
            dots(ty, &row, &refs, &mut out, true);
            for (t, a) in acts.iter().enumerate() {
                let want = dot_scalar(ty, &row, a);
                assert!((out[t] - want).abs() <= 1e-4 * want.abs().max(1.0), "type {ty} token {t}: {} vs {want}", out[t]);
            }
        }
    }

    /// Single-thread throughput of the vector kernels (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn throughput() {
        if !has_avx2() { return; }
        let k = 2304;
        let mut seed = 3u32;
        let acts: Vec<QAct> = (0..TOKENS).map(|_| {
            let x: Vec<f32> = (0..k).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            QAct { k: Some(quant_k(&x)), b32: Some(quant_32(&x)) }
        }).collect();
        let refs: Vec<&QAct> = acts.iter().collect();
        for (ty, bpb, per) in [(12u32, 144usize, 256usize), (14, 210, 256), (8, 34, 32), (6, 22, 32)] {
            let rows = 256;
            let mut w = vec![0u8; rows * k / per * bpb];
            for b in w.iter_mut() { *b = lcg(&mut seed) as u8; }
            let rb = k / per * bpb;
            let mut out = vec![0f32; TOKENS];
            for nt in [1, TOKENS] {
                let t = std::time::Instant::now();
                let reps = 200;
                for _ in 0..reps {
                    for r in 0..rows { dots(ty, &w[r * rb..(r + 1) * rb], &refs[..nt], &mut out[..nt], true); }
                }
                let macs = (reps * rows * k * nt) as f64;
                println!("type {ty:2} tokens {nt}: {:.1} G multiply-adds/s", macs / t.elapsed().as_secs_f64() * 1e-9);
            }
        }
    }

    /// The cost of one run of the shared pool with no work (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn pool_wake() {
        for threads in [12, 24] {
            crate::cpu_math::parallel(threads, &|_, _| {});
            let t = std::time::Instant::now();
            let n = 2000;
            for _ in 0..n { crate::cpu_math::parallel(threads, &|_, _| {}); }
            println!("threads {threads}: {:.1} us per run", t.elapsed().as_secs_f64() * 1e6 / n as f64);
        }
    }

    /// Read bandwidth of the machine with all workers (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn bandwidth() {
        let n = 1usize << 31;
        let buf: Vec<u8> = (0..n).map(|i| i as u8).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        for threads in [8, 12, 24] {
            for _ in 0..2 {
                next.store(0, std::sync::atomic::Ordering::Relaxed);
                let t = std::time::Instant::now();
                let total = std::sync::atomic::AtomicU64::new(0);
                crate::cpu_math::parallel(threads, &|_, _| {
                    let mut acc = 0u64;
                    loop {
                        let c = next.fetch_add(1 << 20, std::sync::atomic::Ordering::Relaxed);
                        if c >= n { break; }
                        for w in buf[c..c + (1 << 20)].chunks_exact(8) { acc = acc.wrapping_add(u64::from_le_bytes(w.try_into().unwrap())); }
                    }
                    total.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                });
                println!("threads {threads}: {:.1} GB/s", n as f64 / t.elapsed().as_secs_f64() * 1e-9);
            }
        }
    }
}
