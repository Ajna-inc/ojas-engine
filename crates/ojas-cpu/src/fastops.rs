//! Row-wise operations for the host models that sit between the integer products: layer norm, GELU, SiLU, a
//! float exponential, and bidirectional attention over a few thousand keys. AVX-512 where the machine has it
//! and portable loops otherwise; every row is handled by one worker, so results do not depend on the thread count.

use crate::cpu_math::parallel;
use crate::igemm::{isa, threads, Isa};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Run `f(i)` for `i < n` over the shared workers (inline when the work is small).
pub fn for_each(n: usize, work_per_item: usize, f: &(dyn Fn(usize) + Sync)) {
    if n * work_per_item < 1 << 15 || n < 2 {
        (0..n).for_each(f);
        return;
    }
    let next = AtomicUsize::new(0);
    parallel(threads().min(n), &|_, _| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    });
}

/// Like [`for_each`] but hands out `chunk` consecutive indices at a time as a range.
pub fn for_chunks(n: usize, chunk: usize, work_per_item: usize, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
    let chunks = n.div_ceil(chunk);
    for_each(chunks, work_per_item * chunk, &|c| f(c * chunk..((c + 1) * chunk).min(n)));
}

/// `y = (x - mean) / sqrt(var + eps) * w + b` for each of `t` rows of width `d` (`out` may not alias `x`).
pub fn layernorm_rows(x: &[f32], t: usize, d: usize, w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let op = out.as_mut_ptr() as usize;
    for_chunks(t, 16, d, &|rows| {
        for r in rows {
            // SAFETY: rows are disjoint.
            let o = unsafe { std::slice::from_raw_parts_mut((op as *mut f32).add(r * d), d) };
            layernorm_row(&x[r * d..(r + 1) * d], w, b, eps, o);
        }
    });
}

pub fn layernorm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 {
        // SAFETY: detected.
        unsafe { layernorm_row_avx512(x, w, b, eps, out) };
        return;
    }
    let d = x.len() as f32;
    let mean = x.iter().sum::<f32>() / d;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn layernorm_row_avx512(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut s = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        s = _mm512_add_ps(s, _mm512_loadu_ps(x.as_ptr().add(i)));
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(s);
    while i < n {
        sum += x[i];
        i += 1;
    }
    let mean = sum / n as f32;
    let mv = _mm512_set1_ps(mean);
    let mut v = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let c = _mm512_sub_ps(_mm512_loadu_ps(x.as_ptr().add(i)), mv);
        v = _mm512_fmadd_ps(c, c, v);
        i += 16;
    }
    let mut var = _mm512_reduce_add_ps(v);
    while i < n {
        var += (x[i] - mean) * (x[i] - mean);
        i += 1;
    }
    let inv = 1.0 / (var / n as f32 + eps).sqrt();
    let iv = _mm512_set1_ps(inv);
    let mut i = 0;
    while i + 16 <= n {
        let c = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x.as_ptr().add(i)), mv), iv);
        _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_fmadd_ps(c, _mm512_loadu_ps(w.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i))));
        i += 16;
    }
    while i < n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
        i += 1;
    }
}

/// `x / sqrt(mean(x^2) + eps) * w` for one row.
pub fn rmsnorm_row(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 {
        // SAFETY: detected.
        unsafe {
            use std::arch::x86_64::*;
            #[target_feature(enable = "avx512f")]
            unsafe fn go(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
                let n = x.len();
                let mut s = _mm512_setzero_ps();
                let mut i = 0;
                while i + 16 <= n {
                    let v = _mm512_loadu_ps(x.as_ptr().add(i));
                    s = _mm512_fmadd_ps(v, v, s);
                    i += 16;
                }
                let mut ss = _mm512_reduce_add_ps(s);
                while i < n {
                    ss += x[i] * x[i];
                    i += 1;
                }
                let inv = _mm512_set1_ps(1.0 / (ss / n as f32 + eps).sqrt());
                let mut i = 0;
                while i + 16 <= n {
                    _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), inv), _mm512_loadu_ps(w.as_ptr().add(i))));
                    i += 16;
                }
                let inv = 1.0 / (ss / n as f32 + eps).sqrt();
                while i < n {
                    out[i] = x[i] * inv * w[i];
                    i += 1;
                }
            }
            go(x, w, eps, out);
        }
        return;
    }
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

/// GELU with the error function, in place.
pub fn gelu_inplace(x: &mut [f32]) {
    let p = x.as_mut_ptr() as usize;
    let n = x.len();
    for_chunks(n, 4096, 1, &|r| {
        // SAFETY: chunks are disjoint.
        let s = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r.start), r.len()) };
        #[cfg(target_arch = "x86_64")]
        if isa() == Isa::Avx512 {
            unsafe { gelu_avx512(s) };
            return;
        }
        for v in s.iter_mut() {
            *v = crate::cpu_cnn::gelu_erf(*v);
        }
    });
}

/// SiLU of `a` times `b`, into `a` (the gated MLP).
pub fn silu_mul(a: &mut [f32], b: &[f32]) {
    let p = a.as_mut_ptr() as usize;
    for_chunks(a.len(), 4096, 1, &|r| {
        let s = unsafe { std::slice::from_raw_parts_mut((p as *mut f32).add(r.start), r.len()) };
        let bb = &b[r.start..r.end];
        #[cfg(target_arch = "x86_64")]
        if isa() == Isa::Avx512 {
            unsafe { silu_mul_avx512(s, bb) };
            return;
        }
        for (v, g) in s.iter_mut().zip(bb) {
            *v = *v / (1.0 + (-*v).exp()) * g;
        }
    });
}

/// `exp` of 16 floats: reduction to `[-ln2/2, ln2/2]`, a degree-6 polynomial, and a scale by a power of two.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn exp16(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0)), _mm512_set1_ps(-87.0));
    let n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_145_75), x);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428_606_8e-6), r);
    let mut p = _mm512_set1_ps(1.0 / 720.0);
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    }
    _mm512_scalef_ps(p, n)
}

/// `erf` of 16 floats (Abramowitz and Stegun 7.1.26, absolute error below 2e-7).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn erf16(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let a = _mm512_abs_ps(x);
    let t = _mm512_div_ps(_mm512_set1_ps(1.0), _mm512_fmadd_ps(_mm512_set1_ps(0.327_591_1), a, _mm512_set1_ps(1.0)));
    let mut p = _mm512_set1_ps(1.061_405_4);
    for c in [-1.453_152_1, 1.421_413_7, -0.284_496_72, 0.254_829_6] {
        p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(c));
    }
    p = _mm512_mul_ps(p, t);
    let e = exp16(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_mul_ps(a, a)));
    let y = _mm512_fnmadd_ps(p, e, _mm512_set1_ps(1.0));
    // the sign of x
    let sign = _mm512_and_ps(x, _mm512_castsi512_ps(_mm512_set1_epi32(i32::MIN)));
    _mm512_or_ps(y, sign)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gelu_avx512(s: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = s.len();
    let mut i = 0;
    let (half, one, rs) = (_mm512_set1_ps(0.5), _mm512_set1_ps(1.0), _mm512_set1_ps(std::f32::consts::FRAC_1_SQRT_2));
    while i + 16 <= n {
        let x = _mm512_loadu_ps(s.as_ptr().add(i));
        let e = erf16(_mm512_mul_ps(x, rs));
        _mm512_storeu_ps(s.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(one, e)));
        i += 16;
    }
    while i < n {
        s[i] = crate::cpu_cnn::gelu_erf(s[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn silu_mul_avx512(s: &mut [f32], b: &[f32]) {
    use std::arch::x86_64::*;
    let n = s.len();
    let mut i = 0;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(s.as_ptr().add(i));
        let e = exp16(_mm512_sub_ps(_mm512_setzero_ps(), x));
        let sig = _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0), e));
        _mm512_storeu_ps(s.as_mut_ptr().add(i), _mm512_mul_ps(sig, _mm512_loadu_ps(b.as_ptr().add(i))));
        i += 16;
    }
    while i < n {
        s[i] = s[i] / (1.0 + (-s[i]).exp()) * b[i];
        i += 1;
    }
}

/// Keys of one head transposed for the score product: `[hd][tp]` with `tp` the key count rounded up to 32.
pub struct HeadKeys {
    pub hd: usize,
    pub tp: usize,
    pub t: usize,
    data: Vec<f32>,
}

impl HeadKeys {
    pub fn at(&self, d: usize) -> &[f32] {
        &self.data[d * self.tp..(d + 1) * self.tp]
    }
}

/// Bidirectional attention for `t` rows (every row sees all `t` keys). `qkv` holds rows of `3 * d` values
/// (queries, keys, values, heads side by side, `hd` wide); the result goes to `out` as rows of `d`.
pub fn attention_bidir(qkv: &[f32], t: usize, heads: usize, hd: usize, out: &mut [f32]) {
    let d = heads * hd;
    let ld = 3 * d;
    let tp = t.div_ceil(32) * 32;
    let scale = 1.0 / (hd as f32).sqrt();
    // transposed keys of every head, built in parallel
    let mut kt = vec![0f32; heads * hd * tp];
    let ktp = kt.as_mut_ptr() as usize;
    for_each(heads, t * hd, &|h| {
        // SAFETY: each head fills its own block.
        let dst = unsafe { std::slice::from_raw_parts_mut((ktp as *mut f32).add(h * hd * tp), hd * tp) };
        for u in 0..t {
            let row = &qkv[u * ld + d + h * hd..u * ld + d + (h + 1) * hd];
            for (i, v) in row.iter().enumerate() {
                dst[i * tp + u] = *v;
            }
        }
    });
    const QB: usize = 6;
    let qblocks = t.div_ceil(QB);
    let op = out.as_mut_ptr() as usize;
    let tasks_per_head = qblocks.div_ceil(16);
    for_each(heads * tasks_per_head, t * 16 * QB * hd, &|task| {
        let (h, c) = (task / tasks_per_head, task % tasks_per_head);
        let keys = &kt[h * hd * tp..(h + 1) * hd * tp];
        let mut s = vec![0f32; QB * tp];
        for qb in c * 16..((c + 1) * 16).min(qblocks) {
            let q0 = qb * QB;
            let nq = QB.min(t - q0);
            // SAFETY: each task writes the rows of its own query blocks and head columns.
            unsafe { attn_block(qkv, ld, d, h, hd, t, tp, q0, nq, keys, scale, &mut s, op as *mut f32) };
        }
    });
}

#[allow(clippy::too_many_arguments)]
unsafe fn attn_block(qkv: &[f32], ld: usize, d: usize, h: usize, hd: usize, t: usize, tp: usize, q0: usize, nq: usize, keys: &[f32], scale: f32, s: &mut [f32], out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 && hd == 64 {
        return attn_block_avx512(qkv, ld, d, h, t, tp, q0, nq, keys, scale, s, out);
    }
    for qi in 0..nq {
        let q = &qkv[(q0 + qi) * ld + h * hd..(q0 + qi) * ld + (h + 1) * hd];
        let row = &mut s[qi * tp..qi * tp + t];
        let mut mx = f32::MIN;
        for (u, r) in row.iter_mut().enumerate() {
            let mut a = 0f32;
            for i in 0..hd {
                a += q[i] * keys[i * tp + u];
            }
            *r = a * scale;
            mx = mx.max(*r);
        }
        let mut den = 0f32;
        for r in row.iter_mut() {
            *r = (*r - mx).exp();
            den += *r;
        }
        for i in 0..hd {
            let mut a = 0f32;
            for (u, p) in row.iter().enumerate() {
                a += p * qkv[u * ld + 2 * d + h * hd + i];
            }
            *out.add((q0 + qi) * d + h * hd + i) = a / den;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
unsafe fn attn_block_avx512(qkv: &[f32], ld: usize, d: usize, h: usize, t: usize, tp: usize, q0: usize, nq: usize, keys: &[f32], scale: f32, s: &mut [f32], out: *mut f32) {
    use std::arch::x86_64::*;
    const QB: usize = 6;
    const HD: usize = 64;
    // the query rows, padded to QB by repeating the last one
    let mut qrows = [std::ptr::null::<f32>(); QB];
    for (i, r) in qrows.iter_mut().enumerate() {
        *r = qkv.as_ptr().add((q0 + i.min(nq - 1)) * ld + h * HD);
    }
    let sc = _mm512_set1_ps(scale);
    let sp = s.as_mut_ptr();
    // scores: 6 queries by 32 keys at a time
    let mut u = 0;
    while u < tp {
        let mut acc = [[_mm512_setzero_ps(); 2]; QB];
        for i in 0..HD {
            let k0 = _mm512_loadu_ps(keys.as_ptr().add(i * tp + u));
            let k1 = _mm512_loadu_ps(keys.as_ptr().add(i * tp + u + 16));
            for q in 0..QB {
                let qv = _mm512_set1_ps(*qrows[q].add(i));
                acc[q][0] = _mm512_fmadd_ps(qv, k0, acc[q][0]);
                acc[q][1] = _mm512_fmadd_ps(qv, k1, acc[q][1]);
            }
        }
        for q in 0..QB {
            _mm512_storeu_ps(sp.add(q * tp + u), _mm512_mul_ps(acc[q][0], sc));
            _mm512_storeu_ps(sp.add(q * tp + u + 16), _mm512_mul_ps(acc[q][1], sc));
        }
        u += 32;
    }
    // softmax numerators and sums (keys past `t` get nothing)
    let mut den = [0f32; QB];
    for q in 0..QB {
        let row = sp.add(q * tp);
        let mut mx = _mm512_set1_ps(f32::MIN);
        let mut i = 0;
        while i + 16 <= t {
            mx = _mm512_max_ps(mx, _mm512_loadu_ps(row.add(i)));
            i += 16;
        }
        let mut m = _mm512_reduce_max_ps(mx);
        for j in i..t {
            m = m.max(*row.add(j));
        }
        let mv = _mm512_set1_ps(m);
        let mut sum = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= t {
            let e = exp16(_mm512_sub_ps(_mm512_loadu_ps(row.add(i)), mv));
            _mm512_storeu_ps(row.add(i), e);
            sum = _mm512_add_ps(sum, e);
            i += 16;
        }
        let mut dsum = _mm512_reduce_add_ps(sum);
        for j in i..t {
            let e = (*row.add(j) - m).exp();
            *row.add(j) = e;
            dsum += e;
        }
        for j in t..tp {
            *row.add(j) = 0.0;
        }
        den[q] = dsum;
    }
    // weighted values: 6 queries by the 64 channels
    let mut acc = [[_mm512_setzero_ps(); 4]; QB];
    let vbase = qkv.as_ptr().add(2 * d + h * HD);
    for u in 0..t {
        let vr = vbase.add(u * ld);
        let v = [_mm512_loadu_ps(vr), _mm512_loadu_ps(vr.add(16)), _mm512_loadu_ps(vr.add(32)), _mm512_loadu_ps(vr.add(48))];
        for q in 0..QB {
            let p = _mm512_set1_ps(*sp.add(q * tp + u));
            for j in 0..4 {
                acc[q][j] = _mm512_fmadd_ps(p, v[j], acc[q][j]);
            }
        }
    }
    for q in 0..nq {
        let inv = _mm512_set1_ps(1.0 / den[q]);
        let o = out.add((q0 + q) * d + h * HD);
        for j in 0..4 {
            _mm512_storeu_ps(o.add(j * 16), _mm512_mul_ps(acc[q][j], inv));
        }
    }
}

/// Round `src` to half precision, appending to `dst`.
pub fn push_f16(dst: &mut Vec<u16>, src: &[f32]) {
    let at = dst.len();
    dst.resize(at + src.len(), 0);
    f16_from_f32(&mut dst[at..], src);
}

/// Half-precision bit patterns of `src`.
pub fn f16_from_f32(dst: &mut [u16], src: &[f32]) {
    let n = src.len();
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 {
        #[target_feature(enable = "avx512f")]
        unsafe fn go(dst: &mut [u16], src: &[f32]) -> usize {
            use std::arch::x86_64::*;
            let mut i = 0;
            while i + 16 <= src.len() {
                let h = _mm512_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_loadu_ps(src.as_ptr().add(i)));
                _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, h);
                i += 16;
            }
            i
        }
        i = unsafe { go(dst, src) };
    }
    while i < n {
        dst[i] = half::f16::from_f32(src[i]).to_bits();
        i += 1;
    }
}

/// One query row against `keys` and `values` rows (`d` wide, half precision, `heads` heads of `hd`): the attended
/// vector into `out`. Heads run in parallel when there is enough work.
pub fn attend_row_f16(q: &[f32], keys: &[u16], values: &[u16], seq: usize, heads: usize, hd: usize, out: &mut [f32]) {
    let d = heads * hd;
    let op = out.as_mut_ptr() as usize;
    for_each(heads, seq * hd * 4, &|h| {
        // SAFETY: each head writes its own slice.
        let o = unsafe { std::slice::from_raw_parts_mut((op as *mut f32).add(h * hd), hd) };
        let mut scores = vec![0f32; seq];
        attend_head(&q[h * hd..(h + 1) * hd], &keys[h * hd..], &values[h * hd..], d, seq, &mut scores, o);
    });
}

/// Queries `nq` rows (`heads` heads of `hd`) at positions `pos0..pos0 + nq` against a cache of `kv_heads` heads
/// (rows of `kv_heads * hd` half-precision values); a query sees the keys up to and including its own position.
#[allow(clippy::too_many_arguments)]
pub fn attend_causal_f16(q: &[f32], keys: &[u16], values: &[u16], pos0: usize, nq: usize, heads: usize, kv_heads: usize, hd: usize, out: &mut [f32]) {
    let (qd, kd) = (heads * hd, kv_heads * hd);
    let group = heads / kv_heads;
    let op = out.as_mut_ptr() as usize;
    let longest = pos0 + nq;
    for_each(nq * heads, longest * hd * 2, &|t| {
        let (i, h) = (t / heads, t % heads);
        let kvh = h / group;
        let len = pos0 + i + 1;
        // SAFETY: each (query, head) writes its own slice.
        let o = unsafe { std::slice::from_raw_parts_mut((op as *mut f32).add(i * qd + h * hd), hd) };
        let mut scores = vec![0f32; len];
        attend_head(&q[i * qd + h * hd..i * qd + (h + 1) * hd], &keys[kvh * hd..], &values[kvh * hd..], kd, len, &mut scores, o);
    });
}

/// One head: `q` (`hd` floats) against `len` rows of half-precision keys and values `stride` apart (the slices
/// start at the head's columns of row 0).
fn attend_head(q: &[f32], keys: &[u16], values: &[u16], stride: usize, len: usize, scores: &mut [f32], out: &mut [f32]) {
    let hd = q.len();
    let scale = 1.0 / (hd as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    if isa() == Isa::Avx512 {
        match hd {
            64 => return unsafe { attend_head_avx512::<4>(q, keys, values, stride, len, scale, scores, out) },
            128 => return unsafe { attend_head_avx512::<8>(q, keys, values, stride, len, scale, scores, out) },
            _ => {}
        }
    }
    let mut mx = f32::MIN;
    for u in 0..len {
        let k = &keys[u * stride..u * stride + hd];
        let s: f32 = (0..hd).map(|i| q[i] * half::f16::from_bits(k[i]).to_f32()).sum::<f32>() * scale;
        scores[u] = s;
        mx = mx.max(s);
    }
    let mut den = 0f32;
    for s in scores[..len].iter_mut() {
        *s = (*s - mx).exp();
        den += *s;
    }
    for i in 0..hd {
        let a: f32 = (0..len).map(|u| scores[u] * half::f16::from_bits(values[u * stride + i]).to_f32()).sum();
        out[i] = a / den;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
unsafe fn attend_head_avx512<const V: usize>(q: &[f32], keys: &[u16], values: &[u16], stride: usize, len: usize, scale: f32, scores: &mut [f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut qv = [_mm512_setzero_ps(); V];
    for j in 0..V {
        qv[j] = _mm512_loadu_ps(q.as_ptr().add(j * 16));
    }
    let load = |p: *const u16| _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i));
    let mut mx = f32::MIN;
    for u in 0..len {
        let k = keys.as_ptr().add(u * stride);
        let mut a = _mm512_mul_ps(qv[0], load(k));
        for j in 1..V {
            a = _mm512_fmadd_ps(qv[j], load(k.add(j * 16)), a);
        }
        let s = _mm512_reduce_add_ps(a) * scale;
        scores[u] = s;
        mx = mx.max(s);
    }
    let mv = _mm512_set1_ps(mx);
    let mut sum = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= len {
        let e = exp16(_mm512_sub_ps(_mm512_loadu_ps(scores.as_ptr().add(i)), mv));
        _mm512_storeu_ps(scores.as_mut_ptr().add(i), e);
        sum = _mm512_add_ps(sum, e);
        i += 16;
    }
    let mut den = _mm512_reduce_add_ps(sum);
    for j in i..len {
        scores[j] = (scores[j] - mx).exp();
        den += scores[j];
    }
    let mut acc = [_mm512_setzero_ps(); V];
    for u in 0..len {
        let p = _mm512_set1_ps(scores[u]);
        let v = values.as_ptr().add(u * stride);
        for j in 0..V {
            acc[j] = _mm512_fmadd_ps(p, load(v.add(j * 16)), acc[j]);
        }
    }
    let inv = _mm512_set1_ps(1.0 / den);
    for j in 0..V {
        _mm512_storeu_ps(out.as_mut_ptr().add(j * 16), _mm512_mul_ps(acc[j], inv));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    #[test]
    fn gelu_matches_the_scalar_function() {
        let mut s = 5u64;
        let mut x: Vec<f32> = (0..1000).map(|_| lcg(&mut s) * 6.0).collect();
        let want: Vec<f32> = x.iter().map(|v| crate::cpu_cnn::gelu_erf(*v)).collect();
        gelu_inplace(&mut x);
        for (a, b) in x.iter().zip(&want) {
            assert!((a - b).abs() < 2e-6 * b.abs().max(1.0), "{a} against {b}");
        }
    }

    #[test]
    fn attention_matches_the_plain_loops() {
        let (t, heads, hd) = (50usize, 3usize, 64usize);
        let d = heads * hd;
        let mut s = 11u64;
        let qkv: Vec<f32> = (0..t * 3 * d).map(|_| lcg(&mut s)).collect();
        let mut out = vec![0f32; t * d];
        attention_bidir(&qkv, t, heads, hd, &mut out);
        for h in 0..heads {
            for q in 0..t {
                let sc: Vec<f32> = (0..t).map(|u| (0..hd).map(|i| qkv[q * 3 * d + h * hd + i] * qkv[u * 3 * d + d + h * hd + i]).sum::<f32>() / (hd as f32).sqrt()).collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = sc.iter().map(|v| (v - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for i in 0..hd {
                    let want: f32 = (0..t).map(|u| e[u] * qkv[u * 3 * d + 2 * d + h * hd + i]).sum::<f32>() / z;
                    assert!((out[q * d + h * hd + i] - want).abs() < 1e-4, "{} against {want}", out[q * d + h * hd + i]);
                }
            }
        }
    }

    #[test]
    fn layernorm_matches() {
        let mut s = 2u64;
        let x: Vec<f32> = (0..1280).map(|_| lcg(&mut s)).collect();
        let (w, b): (Vec<f32>, Vec<f32>) = (x.iter().map(|v| v + 1.0).collect(), x.iter().map(|v| v * 0.1).collect());
        let mut o = vec![0f32; 1280];
        layernorm_row(&x, &w, &b, 1e-5, &mut o);
        let mean = x.iter().sum::<f32>() / 1280.0;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 1280.0;
        for i in 0..1280 {
            let want = (x[i] - mean) / (var + 1e-5).sqrt() * w[i] + b[i];
            assert!((o[i] - want).abs() < 1e-4);
        }
    }
}
