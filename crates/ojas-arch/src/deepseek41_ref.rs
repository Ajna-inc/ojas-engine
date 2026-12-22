//! f64 CPU reference for the `deepseek41` pieces that sit outside attention: the
//! hyper-connection mix (with its Sinkhorn normalisation), collapse and post-mix, the
//! sqrt-softplus router and the clamped SwiGLU expert FFN.
//!
//! This is an oracle for the device kernels, not a fast path: it accumulates in f64 and
//! favours reading like the definition. Layouts follow the file: the residual is `hc` streams
//! of `n_embd` values, stream-major (`x[h * n_embd + i]`); a weight matrix is `[rows][cols]`
//! row-major with one contiguous input vector per output row; the 4x4 `comb` matrix has element
//! `(dst, src)` at `dst + 4 * src`.

/// Hyper-connection mixing weights of one sublayer.
#[derive(Clone, Debug, PartialEq)]
pub struct HcMix {
    /// Collapse weights, `sigmoid(..) + eps`, one per stream.
    pub pre: Vec<f64>,
    /// Per-stream weight of the sublayer output, `2 * sigmoid(..)`.
    pub post: Vec<f64>,
    /// Stream-to-stream mix after Sinkhorn, `hc * hc` entries, `(dst, src)` at `dst + hc * src`.
    pub comb: Vec<f64>,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Sinkhorn normalisation of the `hc x hc` matrix, as the reference graph builds it:
/// softmax over `dst` for each `src`, `+eps`, one pass dividing by the sum over `src` (per
/// `dst`) plus `eps`, then `iters - 1` pairs of (divide by the sum over `dst` per `src` plus
/// `eps`, divide by the sum over `src` per `dst` plus `eps`).
pub fn sinkhorn(comb: &mut [f64], hc: usize, eps: f64, iters: u32) {
    assert_eq!(comb.len(), hc * hc);
    for src in 0..hc {
        let col = &mut comb[src * hc..(src + 1) * hc];
        let mx = col.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = col.iter().map(|v| (v - mx).exp()).sum();
        for v in col.iter_mut() {
            *v = (*v - mx).exp() / s + eps;
        }
    }
    let norm_over_src = |c: &mut [f64]| {
        for dst in 0..hc {
            let s: f64 = (0..hc).map(|src| c[dst + hc * src]).sum::<f64>() + eps;
            for src in 0..hc {
                c[dst + hc * src] /= s;
            }
        }
    };
    let norm_over_dst = |c: &mut [f64]| {
        for src in 0..hc {
            let s: f64 = (0..hc).map(|dst| c[dst + hc * src]).sum::<f64>() + eps;
            for dst in 0..hc {
                c[dst + hc * src] /= s;
            }
        }
    };
    norm_over_src(comb);
    for _ in 1..iters {
        norm_over_dst(comb);
        norm_over_src(comb);
    }
}

/// Mixing weights for one token. `x` is the `hc * n_embd` residual, `fn_w` the `[(2 + hc) * hc]
/// [hc * n_embd]` projection, `scale` the three scalars (pre, post, comb), `base` the
/// `(2 + hc) * hc` offsets. The input is rms-normalised without a weight, with `rms_eps`.
pub fn hc_mixes(
    x: &[f32],
    fn_w: &[f32],
    scale: &[f32],
    base: &[f32],
    hc: usize,
    rms_eps: f64,
    hc_eps: f64,
    iters: u32,
) -> HcMix {
    let dim = x.len();
    let mix = (2 + hc) * hc;
    assert_eq!(fn_w.len(), mix * dim);
    assert_eq!(scale.len(), 3);
    assert_eq!(base.len(), mix);
    let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / dim as f64;
    let inv = 1.0 / (ms + rms_eps).sqrt();
    let m: Vec<f64> = (0..mix)
        .map(|r| (0..dim).map(|i| fn_w[r * dim + i] as f64 * (x[i] as f64 * inv)).sum())
        .collect();
    let pre = (0..hc).map(|h| sigmoid(m[h] * scale[0] as f64 + base[h] as f64) + hc_eps).collect();
    let post = (0..hc).map(|h| 2.0 * sigmoid(m[hc + h] * scale[1] as f64 + base[hc + h] as f64)).collect();
    let mut comb: Vec<f64> =
        (0..hc * hc).map(|j| m[2 * hc + j] * scale[2] as f64 + base[2 * hc + j] as f64).collect();
    sinkhorn(&mut comb, hc, hc_eps, iters);
    HcMix { pre, post, comb }
}

/// `out[i] = sum_h pre[h] * x[h * n_embd + i]`: collapse the streams to one vector.
pub fn hc_collapse(x: &[f32], pre: &[f64], n_embd: usize) -> Vec<f64> {
    let hc = pre.len();
    assert_eq!(x.len(), hc * n_embd);
    (0..n_embd).map(|i| (0..hc).map(|h| pre[h] * x[h * n_embd + i] as f64).sum()).collect()
}

/// `out[dst] = post[dst] * y + sum_src comb[dst, src] * x[src]`, stream-major like the input.
pub fn hc_post(y: &[f32], x: &[f32], post: &[f64], comb: &[f64], n_embd: usize) -> Vec<f64> {
    let hc = post.len();
    assert_eq!(x.len(), hc * n_embd);
    assert_eq!(y.len(), n_embd);
    assert_eq!(comb.len(), hc * hc);
    let mut out = vec![0.0; hc * n_embd];
    for dst in 0..hc {
        for i in 0..n_embd {
            let mut a = post[dst] * y[i] as f64;
            for src in 0..hc {
                a += comb[dst + hc * src] * x[src * n_embd + i] as f64;
            }
            out[dst * n_embd + i] = a;
        }
    }
    out
}

/// Router: `p = sqrt(softplus(logit))`, selection on `p + bias` (top `k`, ties to the lower
/// index), weights are the unbiased `p` of the selected experts, divided by `max(sum, 2^-14)`
/// when `norm` and `k > 1`, then multiplied by `scale`. Returns `(expert, weight)` in
/// selection order (highest biased score first).
pub fn route(logits: &[f32], bias: &[f32], k: usize, norm: bool, scale: f64) -> Vec<(usize, f64)> {
    assert_eq!(logits.len(), bias.len());
    assert!(k >= 1 && k <= logits.len());
    let p: Vec<f64> = logits
        .iter()
        .map(|&l| {
            let l = l as f64;
            // softplus, stable for large |l|
            let sp = if l > 20.0 { l } else { l.exp().ln_1p() };
            sp.sqrt()
        })
        .collect();
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| {
        let (sa, sb) = (p[a] + bias[a] as f64, p[b] + bias[b] as f64);
        sb.partial_cmp(&sa).unwrap().then(a.cmp(&b))
    });
    idx.truncate(k);
    let mut w: Vec<f64> = idx.iter().map(|&e| p[e]).collect();
    if norm && k > 1 {
        let s = w.iter().sum::<f64>().max(6.103515625e-5);
        for v in &mut w {
            *v /= s;
        }
    }
    idx.into_iter().zip(w).map(|(e, w)| (e, w * scale)).collect()
}

/// The two clamped-SwiGLU formulations found in the reference graph. They differ only where the
/// gate exceeds the limit or is far negative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwigluClamp {
    /// `min(g, c) * sigmoid(min(g, c)) * clamp(u, -c, c)`: the gate is clamped before the
    /// activation (the fused `swiglu_clamp` op).
    GateFirst,
    /// `min(silu(g), c) * clamp(u, -c, c)`: the activation is clamped after.
    ActFirst,
}

/// One gated activation value. A limit `<= 1e-6` means no clamp (plain SwiGLU).
pub fn swiglu(g: f64, u: f64, limit: f64, variant: SwigluClamp) -> f64 {
    if limit <= 1e-6 {
        return g * sigmoid(g) * u;
    }
    match variant {
        SwigluClamp::GateFirst => {
            let gc = g.min(limit);
            gc * sigmoid(gc) * u.clamp(-limit, limit)
        }
        SwigluClamp::ActFirst => (g * sigmoid(g)).min(limit) * u.clamp(-limit, limit),
    }
}

/// `y = W x` for a `[rows][cols]` row-major matrix.
pub fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c] as f64).sum()).collect()
}

/// One FFN expert (also the shared expert): `down( swiglu(gate f, up f) )`. `gate` and `up` are
/// `[ff][d]`, `down` is `[d][ff]`.
pub fn expert_ffn(
    f: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    ff: usize,
    limit: f64,
    variant: SwigluClamp,
) -> Vec<f64> {
    let d = f.len();
    let g = matvec(gate, f, ff, d);
    let u = matvec(up, f, ff, d);
    let h: Vec<f32> = (0..ff).map(|i| swiglu(g[i], u[i], limit, variant) as f32).collect();
    matvec(down, &h, d, ff)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic generator, so the tests need no extra dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * s).collect()
        }
    }

    #[test]
    fn sinkhorn_rows_and_columns_sum_to_one() {
        let mut r = Rng(7);
        let mut c: Vec<f64> = r.vec(16, 3.0).into_iter().map(|v| v as f64).collect();
        sinkhorn(&mut c, 4, 1e-6, 20);
        for dst in 0..4 {
            let s: f64 = (0..4).map(|src| c[dst + 4 * src]).sum();
            assert!((s - 1.0).abs() < 1e-5, "sum over src for dst {dst} = {s}");
        }
        for src in 0..4 {
            let s: f64 = (0..4).map(|dst| c[dst + 4 * src]).sum();
            assert!((s - 1.0).abs() < 1e-5, "sum over dst for src {src} = {s}");
        }
        assert!(c.iter().all(|&v| v > 0.0));
    }

    #[test]
    fn sinkhorn_of_a_large_diagonal_is_close_to_identity() {
        let mut c = vec![0.0f64; 16];
        for i in 0..4 {
            c[i + 4 * i] = 40.0;
        }
        sinkhorn(&mut c, 4, 1e-6, 20);
        for dst in 0..4 {
            for src in 0..4 {
                let want = if dst == src { 1.0 } else { 0.0 };
                assert!((c[dst + 4 * src] - want).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn sinkhorn_of_equal_inputs_is_uniform() {
        let mut c = vec![0.3f64; 16];
        sinkhorn(&mut c, 4, 1e-6, 20);
        for v in c {
            assert!((v - 0.25).abs() < 1e-5);
        }
    }

    #[test]
    fn mix_ranges_and_zero_weights() {
        // fn = 0: pre = sigmoid(base) + eps, post = 2 sigmoid(base), comb from base alone.
        let (hc, n) = (4, 8);
        let x: Vec<f32> = (0..hc * n).map(|i| (i as f32 * 0.37).sin()).collect();
        let fnw = vec![0.0f32; 24 * hc * n];
        let base: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let m = hc_mixes(&x, &fnw, &[1.0, 1.0, 1.0], &base, hc, 1e-20, 1e-6, 20);
        for h in 0..hc {
            assert!((m.pre[h] - (sigmoid(base[h] as f64) + 1e-6)).abs() < 1e-12);
            assert!((m.post[h] - 2.0 * sigmoid(base[hc + h] as f64)).abs() < 1e-12);
            assert!(m.post[h] > 0.0 && m.post[h] < 2.0);
        }
        let s: f64 = (0..4).map(|s| m.comb[4 * s]).sum();
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn collapse_and_post_known_values() {
        let n = 3;
        let x: Vec<f32> = vec![1., 2., 3., 10., 20., 30., 100., 200., 300., -1., -2., -3.];
        let pre = [1.0, 0.5, 0.0, 2.0];
        let c = hc_collapse(&x, &pre, n);
        assert_eq!(c, vec![1. + 5. - 2., 2. + 10. - 4., 3. + 15. - 6.]);
        // identity comb: out[dst] = post[dst] * y + x[dst]
        let mut comb = vec![0.0; 16];
        for i in 0..4 {
            comb[i + 4 * i] = 1.0;
        }
        let y = [1.0f32, 1.0, 1.0];
        let o = hc_post(&y, &x, &[1.0, 2.0, 3.0, 4.0], &comb, n);
        for dst in 0..4 {
            for i in 0..n {
                assert_eq!(o[dst * n + i], (dst as f64 + 1.0) + x[dst * n + i] as f64);
            }
        }
        // comb only moves stream 1 into stream 0: element (dst 0, src 1) at 0 + 4 * 1
        let mut comb = vec![0.0; 16];
        comb[4] = 1.0;
        let o = hc_post(&y, &x, &[0.0; 4], &comb, n);
        assert_eq!(&o[0..3], &[10., 20., 30.]);
        assert!(o[3..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn router_selects_on_biased_scores_but_weights_unbiased() {
        let logits = [0.0f32, 1.0, -1.0, 2.0, 0.5];
        // a large bias lifts expert 2 into the selection although its own score is lowest
        let bias = [0.0f32, 0.0, 5.0, 0.0, 0.0];
        let r = route(&logits, &bias, 2, true, 1.5);
        assert_eq!(r[0].0, 2);
        assert_eq!(r[1].0, 3);
        let p = |l: f64| l.exp().ln_1p().sqrt();
        let (p2, p3) = (p(-1.0), p(2.0));
        assert!((r[0].1 - 1.5 * p2 / (p2 + p3)).abs() < 1e-12);
        assert!((r[1].1 - 1.5 * p3 / (p2 + p3)).abs() < 1e-12);
        let total: f64 = r.iter().map(|x| x.1).sum();
        assert!((total - 1.5).abs() < 1e-12);
    }

    #[test]
    fn router_ties_take_the_lower_index_and_no_norm_keeps_raw_weights() {
        let logits = [1.0f32; 6];
        let bias = [0.0f32; 6];
        let r = route(&logits, &bias, 3, false, 2.0);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1, 2]);
        let p = 1.0f64.exp().ln_1p().sqrt();
        assert!((r[0].1 - 2.0 * p).abs() < 1e-12);
    }

    #[test]
    fn router_sum_floor() {
        // all weights tiny: the sum floor 2^-14 keeps them from being blown up to sum 1
        let logits = [-40.0f32; 4];
        let r = route(&logits, &[0.0; 4], 2, true, 1.0);
        let total: f64 = r.iter().map(|x| x.1).sum();
        assert!(total < 1e-3, "total {total}");
    }

    #[test]
    fn swiglu_variants_agree_below_the_limit_and_differ_above() {
        for (g, u) in [(0.5, 1.0), (-3.0, 2.0), (4.0, -9.0)] {
            let a = swiglu(g, u, 10.0, SwigluClamp::GateFirst);
            let b = swiglu(g, u, 10.0, SwigluClamp::ActFirst);
            let plain = g * sigmoid(g) * u;
            assert!((a - plain).abs() < 1e-12 && (b - plain).abs() < 1e-12);
        }
        // gate above the limit: GateFirst uses silu(10), ActFirst caps silu(25) at 10
        let a = swiglu(25.0, 1.0, 10.0, SwigluClamp::GateFirst);
        let b = swiglu(25.0, 1.0, 10.0, SwigluClamp::ActFirst);
        assert!((a - 10.0 * sigmoid(10.0)).abs() < 1e-12);
        assert!((b - 10.0).abs() < 1e-9);
        assert!((a - b).abs() > 1e-5);
        // up is clamped on both sides
        assert!((swiglu(1.0, 50.0, 10.0, SwigluClamp::GateFirst) - sigmoid(1.0) * 10.0).abs() < 1e-12);
        assert!((swiglu(1.0, -50.0, 10.0, SwigluClamp::GateFirst) + sigmoid(1.0) * 10.0).abs() < 1e-12);
        // no limit: plain
        assert!((swiglu(25.0, 3.0, 0.0, SwigluClamp::GateFirst) - 25.0 * sigmoid(25.0) * 3.0).abs() < 1e-9);
    }

    #[test]
    fn expert_ffn_hand_computed() {
        // d = 2, ff = 2: gate = I, up = 2 I, down = [[1, 1], [0, 1]]
        let f = [1.0f32, -2.0];
        let gate = [1.0f32, 0.0, 0.0, 1.0];
        let up = [2.0f32, 0.0, 0.0, 2.0];
        let down = [1.0f32, 1.0, 0.0, 1.0];
        let y = expert_ffn(&f, &gate, &up, &down, 2, 10.0, SwigluClamp::GateFirst);
        let h0 = swiglu(1.0, 2.0, 10.0, SwigluClamp::GateFirst);
        let h1 = swiglu(-2.0, -4.0, 10.0, SwigluClamp::GateFirst);
        assert!((y[0] - (h0 + h1)).abs() < 1e-6);
        assert!((y[1] - h1).abs() < 1e-6);
    }
}
