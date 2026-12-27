//! Blocked f32 products for the Kokoro host runner (`cpu_tts`): a register-tiled matrix product
//! whose right operand is addressed through a per-row offset table (so one kernel serves the
//! convolutions and the transposed convolutions), and a dot-form product for fully connected
//! layers. AVX2 + FMA when the machine has them, plain loops otherwise.

use crate::cpu_math::parallel;
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn have_avx() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(32)
}

const NR: usize = 16;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// `out[r][j0..j0+ncols] = bias[r] + sum_k a[r][k] * b[boff[k] + j0 ..]` for `MR` rows.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tile<const MR: usize>(a: *const f32, lda: usize, kdim: usize, boff: &[usize], b: *const f32, j0: usize, out: *mut f32, ldc: usize, bias: *const f32, ncols: usize) {
        let mut acc = [[_mm256_setzero_ps(); 2]; MR];
        for k in 0..kdim {
            let bp = b.add(boff[k] + j0);
            let b0 = _mm256_loadu_ps(bp);
            let b1 = _mm256_loadu_ps(bp.add(8));
            for r in 0..MR {
                let av = _mm256_broadcast_ss(&*a.add(r * lda + k));
                acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
            }
        }
        for r in 0..MR {
            let bv = if bias.is_null() { _mm256_setzero_ps() } else { _mm256_set1_ps(*bias.add(r)) };
            let (v0, v1) = (_mm256_add_ps(acc[r][0], bv), _mm256_add_ps(acc[r][1], bv));
            let o = out.add(r * ldc + j0);
            if ncols >= 16 {
                _mm256_storeu_ps(o, v0);
                _mm256_storeu_ps(o.add(8), v1);
            } else {
                let mut tmp = [0f32; 16];
                _mm256_storeu_ps(tmp.as_mut_ptr(), v0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), v1);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), o, ncols);
            }
        }
    }

    /// Snake over the whole eight-lane prefix of `row`; returns how many elements were done.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn snake(row: &mut [f32], a: f32) -> usize {
        let n8 = row.len() & !7;
        let (av, inv) = (_mm256_set1_ps(a), _mm256_set1_ps(1.0 / a));
        let mut i = 0;
        while i < n8 {
            let v = _mm256_loadu_ps(row.as_ptr().add(i));
            let s = super::x86_sin::sin8(_mm256_mul_ps(av, v));
            _mm256_storeu_ps(row.as_mut_ptr().add(i), _mm256_fmadd_ps(_mm256_mul_ps(s, s), inv, v));
            i += 8;
        }
        n8
    }

    /// Dot products of `MT` rows of x with `MN` rows of w over `k` elements.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dots<const MT: usize, const MN: usize>(x: *const f32, w: *const f32, k: usize, out: &mut [[f32; MN]; MT]) {
        let mut acc = [[_mm256_setzero_ps(); MN]; MT];
        let k8 = k & !7;
        let mut i = 0;
        while i < k8 {
            let mut wv = [_mm256_setzero_ps(); MN];
            for n in 0..MN {
                wv[n] = _mm256_loadu_ps(w.add(n * k + i));
            }
            for t in 0..MT {
                let xv = _mm256_loadu_ps(x.add(t * k + i));
                for n in 0..MN {
                    acc[t][n] = _mm256_fmadd_ps(xv, wv[n], acc[t][n]);
                }
            }
            i += 8;
        }
        for t in 0..MT {
            for n in 0..MN {
                let v = acc[t][n];
                let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                let mut r = _mm_cvtss_f32(s);
                for j in k8..k {
                    r += *x.add(t * k + j) * *w.add(n * k + j);
                }
                out[t][n] = r;
            }
        }
    }
}

/// `out[r][j] = bias[r] + sum_k a[r*lda + k] * b[boff[k] + j]` for `r < m`, `j < n`; `b` must be
/// readable up to `NR` elements past the last column of every row it is asked for.
#[allow(clippy::too_many_arguments)]
pub fn gemm_b(a: &[f32], lda: usize, m: usize, kdim: usize, boff: &[usize], b: &[f32], n: usize, out: &mut [f32], ldc: usize, bias: Option<&[f32]>) {
    assert!(a.len() >= (m - 1) * lda + kdim && boff.len() >= kdim && out.len() >= (m - 1) * ldc + n);
    assert!(boff[..kdim].iter().all(|&o| o + n.div_ceil(NR) * NR <= b.len()));
    let avx = have_avx();
    const MB: usize = 6;
    let nrb = m.div_ceil(MB);
    let ncb = n.div_ceil(NR);
    let jobs = nrb * ncb;
    let next = AtomicUsize::new(0);
    let ob = out.as_mut_ptr() as usize;
    let body = |_id: usize, _nt: usize| loop {
        let job = next.fetch_add(1, Ordering::Relaxed);
        if job >= jobs {
            break;
        }
        let (jb, ib) = (job / nrb, job % nrb);
        let (r0, j0) = (ib * MB, jb * NR);
        let mr = MB.min(m - r0);
        let ncols = NR.min(n - j0);
        let bp = bias.map_or(std::ptr::null(), |v| v[r0..].as_ptr());
        let o = (ob as *mut f32).wrapping_add(r0 * ldc);
        if avx {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: bounds asserted above; every job writes its own rows and columns.
            unsafe {
                let ap = a[r0 * lda..].as_ptr();
                match mr {
                    6 => x86::tile::<6>(ap, lda, kdim, boff, b.as_ptr(), j0, o, ldc, bp, ncols),
                    5 => x86::tile::<5>(ap, lda, kdim, boff, b.as_ptr(), j0, o, ldc, bp, ncols),
                    4 => x86::tile::<4>(ap, lda, kdim, boff, b.as_ptr(), j0, o, ldc, bp, ncols),
                    3 => x86::tile::<3>(ap, lda, kdim, boff, b.as_ptr(), j0, o, ldc, bp, ncols),
                    2 => x86::tile::<2>(ap, lda, kdim, boff, b.as_ptr(), j0, o, ldc, bp, ncols),
                    _ => x86::tile::<1>(ap, lda, kdim, boff, b.as_ptr(), j0, o, ldc, bp, ncols),
                }
            }
        } else {
            for r in 0..mr {
                for j in j0..j0 + ncols {
                    let mut s = bias.map_or(0.0, |v| v[r0 + r]);
                    for k in 0..kdim {
                        s += a[(r0 + r) * lda + k] * b[boff[k] + j];
                    }
                    // SAFETY: as above.
                    unsafe { *o.add(r * ldc + j) = s };
                }
            }
        }
    };
    parallel(threads().min(jobs).max(1), &body);
}

/// `y[t][n] = x[t][:] . w[n][:] + b[n]`.
pub fn linear(x: &[f32], t: usize, k: usize, w: &[f32], bias: Option<&[f32]>, n: usize, y: &mut [f32]) {
    assert!(x.len() >= t * k && w.len() >= n * k && y.len() >= t * n);
    let avx = have_avx();
    const MT: usize = 4;
    const MN: usize = 3;
    let (tb, nb) = (t.div_ceil(MT), n.div_ceil(MN));
    let jobs = tb * nb;
    let next = AtomicUsize::new(0);
    let yb = y.as_mut_ptr() as usize;
    let body = |_id: usize, _nt: usize| loop {
        let job = next.fetch_add(1, Ordering::Relaxed);
        if job >= jobs {
            break;
        }
        let (ni, ti) = (job / tb, job % tb);
        let (t0, n0) = (ti * MT, ni * MN);
        let (mt, mn) = (MT.min(t - t0), MN.min(n - n0));
        let yp = yb as *mut f32;
        if avx && mt == MT && mn == MN {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: bounds asserted above; disjoint output tiles.
            unsafe {
                let mut o = [[0f32; MN]; MT];
                x86::dots::<MT, MN>(x[t0 * k..].as_ptr(), w[n0 * k..].as_ptr(), k, &mut o);
                for (a, row) in o.iter().enumerate() {
                    for (c, v) in row.iter().enumerate() {
                        *yp.add((t0 + a) * n + n0 + c) = v + bias.map_or(0.0, |b| b[n0 + c]);
                    }
                }
            }
        } else {
            for a in 0..mt {
                for c in 0..mn {
                    let (xr, wr) = (&x[(t0 + a) * k..(t0 + a + 1) * k], &w[(n0 + c) * k..(n0 + c + 1) * k]);
                    let s: f32 = xr.iter().zip(wr).map(|(p, q)| p * q).sum();
                    // SAFETY: as above.
                    unsafe { *yp.add((t0 + a) * n + n0 + c) = s + bias.map_or(0.0, |b| b[n0 + c]) };
                }
            }
        }
    };
    parallel(threads().min(jobs).max(1), &body);
}

/// `v += sin(a v)^2 / a` over a row (the Snake activation).
pub fn snake_row(row: &mut [f32], a: f32) {
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if have_avx() {
        // SAFETY: feature detected above; the function reads and writes within `row`.
        done = unsafe { x86::snake(row, a) };
    }
    for v in &mut row[done..] {
        let s = (a * *v).sin();
        *v += s * s / a;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_sin {
    use std::arch::x86_64::*;

    /// sin of eight lanes: reduction by multiples of pi/2 in three parts, then the sine and cosine
    /// polynomials of the reduced argument (relative error about 1e-7 for |x| below a few hundred).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sin8(x: __m256) -> __m256 {
        let k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.636_619_77)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let mut r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.570_312_5), x);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(4.837_512_97e-4), r);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(7.549_789_95e-8), r);
        let r2 = _mm256_mul_ps(r, r);
        let mut sp = _mm256_set1_ps(-1.951_529_589_1e-4);
        sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.332_160_873_6e-3));
        sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.666_665_461_1e-1));
        sp = _mm256_fmadd_ps(_mm256_mul_ps(sp, r2), r, r);
        let mut cp = _mm256_set1_ps(2.443_315_711_809_948e-5);
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.388_731_625_493_765e-3));
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.166_664_568_298_827e-2));
        cp = _mm256_mul_ps(_mm256_mul_ps(cp, r2), r2);
        cp = _mm256_fnmadd_ps(r2, _mm256_set1_ps(0.5), cp);
        cp = _mm256_add_ps(cp, _mm256_set1_ps(1.0));
        let ki = _mm256_cvtps_epi32(k);
        let odd = _mm256_cmpeq_epi32(_mm256_and_si256(ki, _mm256_set1_epi32(1)), _mm256_set1_epi32(1));
        let v = _mm256_blendv_ps(sp, cp, _mm256_castsi256_ps(odd));
        let neg = _mm256_slli_epi32(_mm256_and_si256(ki, _mm256_set1_epi32(2)), 30);
        _mm256_xor_ps(v, _mm256_castsi256_ps(neg))
    }
}


/// `g[r] += w[r][:] . h` for the `g.len()` rows of `w` (`k` columns each), on the calling thread.
pub fn matvec_add(w: &[f32], k: usize, h: &[f32], g: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if have_avx() {
        let n = g.len();
        let mut r = 0;
        // SAFETY: feature detected; every access stays inside `w`, `h` and `g`.
        unsafe {
            while r + 4 <= n {
                let mut o = [[0f32; 4]; 1];
                x86::dots::<1, 4>(h.as_ptr(), w[r * k..].as_ptr(), k, &mut o);
                for c in 0..4 {
                    g[r + c] += o[0][c];
                }
                r += 4;
            }
        }
        for r in r..n {
            g[r] += w[r * k..(r + 1) * k].iter().zip(h).map(|(a, b)| a * b).sum::<f32>();
        }
        return;
    }
    for (r, gv) in g.iter_mut().enumerate() {
        *gv += w[r * k..(r + 1) * k].iter().zip(h).map(|(a, b)| a * b).sum::<f32>();
    }
}

