//! f32 GEMM on the CPU: register-blocked micro-kernels shared by the CPU backend's
//! `gemm` (packed panels, rows split across threads) and the frozen policy's
//! `x · Wᵀ + b` (unpacked, one thread per caller).
//!
//! The micro-kernel keeps R rows × V four-wide vectors of accumulators in registers for
//! the whole k loop (4×4 vectors = 4 rows × 16 columns for blocks of rows; 1×16 = 1 row
//! × 64 columns for a single row, so 16 independent FMA chains either way). On aarch64
//! it is NEON FMA; elsewhere a portable version of the same loop that the compiler
//! vectorises.
//!
//! Every output element is one k-ordered sum computed by one thread, so results do not
//! depend on the thread count: the same inputs give the same bits on every run.

use std::cell::RefCell;

/// Rows of a packed A panel.
pub const MR: usize = 4;
/// Columns of a packed B panel.
pub const NR: usize = 16;

/// The operand layout of one micro-kernel call: R rows × 4V columns of
/// C(i, j) = init(i, j) + Σ_kk A(i, kk) · B(kk, j), with
/// A(i, kk) = `a[i·rsa + kk·csa]`, B(kk, j) = `b[kk·ldb + j]` (columns contiguous),
/// init(i, j) = `init[i·init_rs + j]` (`init_rs` 0 broadcasts a bias row; a null
/// `init` starts from zero), C(i, j) written to `c[i·ldc + j]`. `init` may equal `c`.
#[derive(Clone, Copy)]
pub struct Tile {
    pub k: usize,
    pub a: *const f32,
    pub rsa: usize,
    pub csa: usize,
    pub b: *const f32,
    pub ldb: usize,
    pub init: *const f32,
    pub init_rs: usize,
    pub c: *mut f32,
    pub ldc: usize,
}

/// One micro-kernel call.
///
/// # Safety
/// Every element the [`Tile`] addresses for R rows, 4V columns and `k` steps must be in
/// bounds of a live allocation, and `c` must not overlap `a` or `b`.
#[inline(always)]
pub unsafe fn tile<const R: usize, const V: usize>(t: Tile) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::tile::<R, V>(t);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        portable::tile::<R, V>(t);
    }
}

/// The same tile with a scalar loop, for column tails narrower than 4V.
///
/// # Safety
/// As [`tile`], for `rows` rows and `cols` columns.
#[inline(always)]
pub unsafe fn tile_scalar(t: Tile, rows: usize, cols: usize) {
    for i in 0..rows {
        for j in 0..cols {
            let mut acc = if t.init.is_null() { 0.0 } else { *t.init.add(i * t.init_rs + j) };
            for kk in 0..t.k {
                acc += *t.a.add(i * t.rsa + kk * t.csa) * *t.b.add(kk * t.ldb + j);
            }
            *t.c.add(i * t.ldc + j) = acc;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Tile;
    use std::arch::aarch64::*;

    #[inline(always)]
    pub unsafe fn tile<const R: usize, const V: usize>(t: Tile) {
        let mut acc = [[vdupq_n_f32(0.0); V]; R];
        if !t.init.is_null() {
            for (i, row) in acc.iter_mut().enumerate() {
                for (v, a) in row.iter_mut().enumerate() {
                    *a = vld1q_f32(t.init.add(i * t.init_rs + 4 * v));
                }
            }
        }
        for kk in 0..t.k {
            let wp = t.b.add(kk * t.ldb);
            let w: [float32x4_t; V] = std::array::from_fn(|v| vld1q_f32(wp.add(4 * v)));
            for (i, row) in acc.iter_mut().enumerate() {
                let xv = vdupq_n_f32(*t.a.add(i * t.rsa + kk * t.csa));
                for v in 0..V {
                    row[v] = vfmaq_f32(row[v], xv, w[v]);
                }
            }
        }
        for (i, row) in acc.iter().enumerate() {
            for (v, a) in row.iter().enumerate() {
                vst1q_f32(t.c.add(i * t.ldc + 4 * v), *a);
            }
        }
    }
}

/// Compiled everywhere (it is the kernel off aarch64, and the tests check it against
/// NEON on aarch64).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
mod portable {
    use super::Tile;

    #[inline(always)]
    pub unsafe fn tile<const R: usize, const V: usize>(t: Tile) {
        let mut acc = [[[0f32; 4]; V]; R];
        if !t.init.is_null() {
            for (i, row) in acc.iter_mut().enumerate() {
                for (v, a) in row.iter_mut().enumerate() {
                    for (l, x) in a.iter_mut().enumerate() {
                        *x = *t.init.add(i * t.init_rs + 4 * v + l);
                    }
                }
            }
        }
        for kk in 0..t.k {
            let wp = t.b.add(kk * t.ldb);
            let w: [[f32; 4]; V] = std::array::from_fn(|v| std::array::from_fn(|l| *wp.add(4 * v + l)));
            for (i, row) in acc.iter_mut().enumerate() {
                let xv = *t.a.add(i * t.rsa + kk * t.csa);
                for v in 0..V {
                    for l in 0..4 {
                        row[v][l] = xv.mul_add(w[v][l], row[v][l]);
                    }
                }
            }
        }
        for (i, row) in acc.iter().enumerate() {
            for (v, a) in row.iter().enumerate() {
                for (l, x) in a.iter().enumerate() {
                    *t.c.add(i * t.ldc + 4 * v + l) = *x;
                }
            }
        }
    }
}

/// y [m, n] = x [m, k] · wt [k, n] + b [n], all row-major, unpacked (the frozen
/// policy's layer: `wt` is Wᵀ, laid out once at freeze time).
pub fn gemm_bias(x: &[f32], m: usize, k: usize, wt: &[f32], n: usize, b: &[f32], y: &mut [f32]) {
    assert!(x.len() >= m * k && wt.len() >= k * n && b.len() >= n && y.len() >= m * n, "gemm_bias sizes");
    let (x, wt, b, y) = (x.as_ptr(), wt.as_ptr(), b.as_ptr(), y.as_mut_ptr());
    let at = |r: usize, j: usize| Tile { k, a: x.wrapping_add(r * k), rsa: k, csa: 1, b: wt.wrapping_add(j), ldb: n, init: b.wrapping_add(j), init_rs: 0, c: y.wrapping_add(r * n + j), ldc: n };
    // SAFETY: the sizes are checked above; every tile stays inside rows r..r+R and
    // columns j..j+4V of those extents.
    unsafe {
        let mut r = 0;
        while r + 4 <= m {
            let mut j = 0;
            while j + 16 <= n {
                tile::<4, 4>(at(r, j));
                j += 16;
            }
            tile_scalar(at(r, j), 4, n - j);
            r += 4;
        }
        while r < m {
            let mut j = 0;
            while j + 64 <= n {
                tile::<1, 16>(at(r, j));
                j += 64;
            }
            while j + 16 <= n {
                tile::<1, 4>(at(r, j));
                j += 16;
            }
            tile_scalar(at(r, j), 1, n - j);
            r += 1;
        }
    }
}

/// One strided matrix operand: element (r, c) of op(X) at `off + r·rs + c·cs`.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: &'a [f32],
    pub off: usize,
    pub rs: usize,
    pub cs: usize,
}

impl Mat<'_> {
    #[inline(always)]
    fn at(&self, r: usize, c: usize) -> f32 {
        self.data[self.off + r * self.rs + c * self.cs]
    }
}

/// Multiply-adds below which one thread does the whole product (spawning costs more).
const PAR_MACS: usize = 1 << 21;
/// Minimum multiply-adds per extra thread.
const MACS_PER_THREAD: usize = 1 << 20;

thread_local! {
    static PACK_B: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OJAS_GEMM_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
            .max(1)
    })
}

/// c [m, n] (row-major, contiguous) = alpha · A [m, k] · B [k, n] + beta · c, where A and
/// B are any strided views (transposes are just swapped strides). B is packed once into
/// k × 16 column panels and each thread packs its own 4 × k row panels, so the inner
/// loop only ever reads contiguous memory. `beta == 0` overwrites `c` without reading
/// it (a NaN already there does not leak through).
pub fn gemm(m: usize, n: usize, k: usize, a: Mat, b: Mat, alpha: f32, beta: f32, c: &mut [f32]) {
    assert!(c.len() >= m * n, "gemm: C holds {} < {m}×{n}", c.len());
    if m == 0 || n == 0 {
        return;
    }
    let np = n.div_ceil(NR);
    PACK_B.with(|pb| {
        let mut pb = pb.borrow_mut();
        pb.clear();
        pb.resize(np * k * NR, 0.0);
        for p in 0..np {
            let (j0, w) = (p * NR, NR.min(n - p * NR));
            let panel = &mut pb[p * k * NR..(p + 1) * k * NR];
            if b.cs == 1 {
                for kk in 0..k {
                    let s = b.off + kk * b.rs + j0;
                    panel[kk * NR..kk * NR + w].copy_from_slice(&b.data[s..s + w]);
                }
            } else {
                for jj in 0..w {
                    for kk in 0..k {
                        panel[kk * NR + jj] = b.at(kk, j0 + jj);
                    }
                }
            }
        }
        let pb: &[f32] = &pb;
        let macs = m * n * k;
        let row_panels = m.div_ceil(MR);
        let nt = if macs < PAR_MACS { 1 } else { threads().min(macs / MACS_PER_THREAD).min(row_panels).max(1) };
        if nt == 1 {
            rows_block(0, m, n, k, a, pb, alpha, beta, &mut c[..m * n]);
            return;
        }
        let per = row_panels.div_ceil(nt) * MR;
        std::thread::scope(|s| {
            for (t, chunk) in c[..m * n].chunks_mut(per * n).enumerate() {
                let r0 = t * per;
                let rows = chunk.len() / n;
                s.spawn(move || rows_block(r0, rows, n, k, a, pb, alpha, beta, chunk));
            }
        });
    });
}

/// Rows r0..r0+rows of C (`c` starts at row r0).
#[allow(clippy::too_many_arguments)]
fn rows_block(r0: usize, rows: usize, n: usize, k: usize, a: Mat, pb: &[f32], alpha: f32, beta: f32, c: &mut [f32]) {
    let mut pa = vec![0f32; k * MR];
    let mut acc = [0f32; MR * NR];
    let np = n.div_ceil(NR);
    let mut i0 = 0;
    while i0 < rows {
        let h = MR.min(rows - i0);
        // pack rows i0..i0+h of op(A) as [k][MR], zero rows past the end
        if h < MR {
            pa.iter_mut().for_each(|v| *v = 0.0);
        }
        if a.cs == 1 {
            for ii in 0..h {
                let s = a.off + (r0 + i0 + ii) * a.rs;
                for (kk, &v) in a.data[s..s + k].iter().enumerate() {
                    pa[kk * MR + ii] = v;
                }
            }
        } else {
            for kk in 0..k {
                for ii in 0..h {
                    pa[kk * MR + ii] = a.at(r0 + i0 + ii, kk);
                }
            }
        }
        for p in 0..np {
            let (j0, w) = (p * NR, NR.min(n - p * NR));
            // SAFETY: pa holds k·MR, the panel k·NR, acc MR·NR; strides as packed.
            unsafe {
                tile::<MR, { NR / 4 }>(Tile {
                    k,
                    a: pa.as_ptr(),
                    rsa: 1,
                    csa: MR,
                    b: pb.as_ptr().add(p * k * NR),
                    ldb: NR,
                    init: std::ptr::null(),
                    init_rs: 0,
                    c: acc.as_mut_ptr(),
                    ldc: NR,
                });
            }
            for ii in 0..h {
                let out = &mut c[(i0 + ii) * n + j0..(i0 + ii) * n + j0 + w];
                let src = &acc[ii * NR..ii * NR + w];
                if beta == 0.0 {
                    for (o, &s) in out.iter_mut().zip(src) {
                        *o = alpha * s;
                    }
                } else {
                    for (o, &s) in out.iter_mut().zip(src) {
                        *o = alpha * s + beta * *o;
                    }
                }
            }
        }
        i0 += MR;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// Odd sizes (tails in both directions), both transposes, alpha / beta, the
    /// threaded path, against a plain f64 triple loop.
    #[test]
    fn packed_gemm_matches_the_triple_loop() {
        let mut seed = 1;
        for &(m, n, k) in &[(1, 1, 1), (3, 5, 7), (4, 16, 9), (17, 33, 65), (5, 70, 0), (130, 150, 140), (300, 257, 64)] {
            for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
                for (alpha, beta) in [(1.0f32, 0.0f32), (0.5, 1.0), (-2.0, 0.25)] {
                    let (a, b) = (rand(m * k + 3, &mut seed), rand(k * n + 2, &mut seed));
                    let c0 = rand(m * n, &mut seed);
                    let (ao, bo) = (3, 2);
                    let am = if ta { Mat { data: &a, off: ao, rs: 1, cs: m } } else { Mat { data: &a, off: ao, rs: k, cs: 1 } };
                    let bm = if tb { Mat { data: &b, off: bo, rs: 1, cs: k } } else { Mat { data: &b, off: bo, rs: n, cs: 1 } };
                    let mut c = c0.clone();
                    gemm(m, n, k, am, bm, alpha, beta, &mut c);
                    for i in 0..m {
                        for j in 0..n {
                            let s: f64 = (0..k).map(|kk| am.at(i, kk) as f64 * bm.at(kk, j) as f64).sum();
                            let want = alpha as f64 * s + if beta == 0.0 { 0.0 } else { beta as f64 * c0[i * n + j] as f64 };
                            let got = c[i * n + j] as f64;
                            assert!((got - want).abs() <= 1e-4 * (1.0 + want.abs()), "{m}x{n}x{k} ta {ta} tb {tb}: [{i},{j}] {got} vs {want}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn beta_zero_ignores_nan_in_c() {
        let (a, b) = (vec![1.0f32; 6], vec![2.0f32; 6]);
        let mut c = vec![f32::NAN; 4];
        gemm(2, 2, 3, Mat { data: &a, off: 0, rs: 3, cs: 1 }, Mat { data: &b, off: 0, rs: 2, cs: 1 }, 1.0, 0.0, &mut c);
        assert_eq!(c, vec![6.0; 4]);
    }

    #[test]
    fn same_bits_for_any_thread_split() {
        let mut seed = 9;
        let (m, n, k) = (256, 200, 256);
        let (a, b) = (rand(m * k, &mut seed), rand(k * n, &mut seed));
        let am = Mat { data: &a, off: 0, rs: k, cs: 1 };
        let bm = Mat { data: &b, off: 0, rs: n, cs: 1 };
        let mut c1 = vec![0.0; m * n];
        gemm(m, n, k, am, bm, 1.0, 0.0, &mut c1);
        // the single-threaded path, by hand
        let mut pb = vec![0f32; n.div_ceil(NR) * k * NR];
        for p in 0..n.div_ceil(NR) {
            for kk in 0..k {
                for jj in 0..NR.min(n - p * NR) {
                    pb[p * k * NR + kk * NR + jj] = bm.at(kk, p * NR + jj);
                }
            }
        }
        let mut c2 = vec![0.0; m * n];
        rows_block(0, m, n, k, am, &pb, 1.0, 0.0, &mut c2);
        assert_eq!(c1, c2);
    }

    #[test]
    fn gemm_bias_and_portable_kernel_match() {
        let mut seed = 5;
        for &(m, k, n) in &[(1, 200, 256), (1, 7, 70), (5, 13, 33), (64, 200, 256)] {
            let (x, wt, b) = (rand(m * k, &mut seed), rand(k * n, &mut seed), rand(n, &mut seed));
            let mut y = vec![0.0; m * n];
            gemm_bias(&x, m, k, &wt, n, &b, &mut y);
            for i in 0..m {
                for j in 0..n {
                    let want: f32 = b[j] + (0..k).map(|kk| x[i * k + kk] * wt[kk * n + j]).sum::<f32>();
                    assert!((y[i * n + j] - want).abs() < 1e-4, "gemm_bias {m}x{k}x{n} [{i},{j}]");
                }
            }
        }
        // the portable kernel against the selected one on a packed 4×16 tile
        let k = 37;
        let (a, bb, init) = (rand(k * MR, &mut seed), rand(k * NR, &mut seed), rand(MR * NR, &mut seed));
        let (mut c1, mut c2) = (vec![0.0; MR * NR], vec![0.0; MR * NR]);
        let t = |c: *mut f32| Tile { k, a: a.as_ptr(), rsa: 1, csa: MR, b: bb.as_ptr(), ldb: NR, init: init.as_ptr(), init_rs: NR, c, ldc: NR };
        unsafe {
            tile::<MR, { NR / 4 }>(t(c1.as_mut_ptr()));
            portable::tile::<MR, { NR / 4 }>(t(c2.as_mut_ptr()));
        }
        for (p, q) in c1.iter().zip(&c2) {
            assert!((p - q).abs() < 1e-5);
        }
    }
}
