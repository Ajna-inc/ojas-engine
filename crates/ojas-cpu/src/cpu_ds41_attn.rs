//! f32 CPU oracle for the attention of `deepseek41`, written from the model's dataflow and
//! independent of any device code: shared-KV multi-query attention with a sliding window,
//! optional compressed rows (ratio 2 or 1) chosen per query by an indexer, per-head sink
//! logits, and the grouped output projection.
//!
//! The oracle is stateless: it takes every token's normed input of one layer at once and
//! returns every token's output, so chunking is not modelled (that is the runner's job and its
//! tests compare against this). Matrices are `[rows][cols]` row-major, one contiguous input
//! vector per output row. Layer modes come from [`ojas_arch::deepseek41::LayerMode`].
//!
//! Per layer, for a token at position `p` with normed input `a`:
//! - `qr = rmsnorm(Wq_a a) * q_a_norm`, `q = Wq_b qr` as `n_head` heads of `hd`; the key/value
//!   vector is `kv = rmsnorm(Wkv a) * kv_norm`, one head, and keys and values are the same
//!   vector. RoPE (adjacent pairs) rotates only the last `rope_dim` entries.
//! - Window keys are positions `p - window + 1 ..= p`.
//! - Full layers also build compressed rows: a group of `ratio` consecutive tokens gives one row,
//!   the per-channel softmax over the group's gate scores (zero scores when the layer has no
//!   gate, as at ratio 1) weighting the group's `Wcomp_kv a`, then `rmsnorm * norm`; the index
//!   key is `rmsnorm(Wik comp) * ik_norm` from the unrotated row. Both are rotated at the
//!   position of the group's first token. A query sees rows `g < (p + 1) / ratio`.
//! - The indexer scores a visible row `j` as `sum_h relu(iq_h . ik_j) * w_h` with `w = Wproj a
//!   / sqrt(idx_dim * idx_heads)` and keeps the best `top_k` (ties to the lower row). A layer
//!   that makes candidates also pools the scores into blocks and keeps the best blocks, always
//!   including the one holding the newest visible row; layers that consume candidates may only
//!   pick rows from those blocks.
//! - Attention runs over `[window rows | selected compressed rows]` with a per-head sink logit
//!   added to the softmax denominator only; the output is rotated back by the query position
//!   (the values carried the keys' rotation) and projected through the grouped low-rank output.

pub use ojas_arch::deepseek41::LayerMode;

#[derive(Clone, Debug)]
pub struct Dims {
    pub d: usize,
    pub n_head: usize,
    pub hd: usize,
    pub rope_dim: usize,
    pub q_rank: usize,
    pub o_groups: usize,
    pub o_rank: usize,
    pub window: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    pub rms_eps: f32,
}

/// Rotary parameters of one layer (the layers with and without compression differ).
#[derive(Clone, Debug)]
pub struct RopeParams {
    pub base: f32,
    pub freq_scale: f32,
    /// 0 disables YaRN.
    pub ext_factor: f32,
    pub n_ctx_orig: u32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// Initial magnitude scale; YaRN multiplies in `1 + 0.1 ln(1 / freq_scale)`.
    pub attn_factor: f32,
}

impl RopeParams {
    /// Plain RoPE (the layers without compression).
    pub fn plain(base: f32) -> Self {
        Self { base, freq_scale: 1.0, ext_factor: 0.0, n_ctx_orig: 0, beta_fast: 32.0, beta_slow: 1.0, attn_factor: 1.0 }
    }

    /// YaRN as the compressed layers use it: `freq_scale = 1 / factor`, and an attention factor
    /// that cancels YaRN's own magnitude scale so the net scale is 1.
    pub fn yarn(base: f32, factor: f32, n_ctx_orig: u32, beta_fast: f32, beta_slow: f32) -> Self {
        Self {
            base,
            freq_scale: 1.0 / factor,
            ext_factor: 1.0,
            n_ctx_orig,
            beta_fast,
            beta_slow,
            attn_factor: 1.0 / (1.0 + 0.1 * factor.ln()),
        }
    }

    fn corr_dim(&self, n_dims: usize, n_rot: f32) -> f32 {
        n_dims as f32 * (self.n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * self.base.ln())
    }

    /// `(cos, sin)` of rotary pair `i` (of `n_dims / 2`) at `pos`, with the magnitude scale in.
    fn cos_sin(&self, n_dims: usize, pos: usize, i: usize) -> (f32, f32) {
        let theta_extrap = pos as f32 * self.base.powf(-2.0 * i as f32 / n_dims as f32);
        let theta_interp = self.freq_scale * theta_extrap;
        let mut theta = theta_interp;
        let mut mscale = self.attn_factor;
        if self.ext_factor != 0.0 {
            let low = self.corr_dim(n_dims, self.beta_fast).floor().max(0.0);
            let high = self.corr_dim(n_dims, self.beta_slow).ceil().min(n_dims as f32 - 1.0);
            let y = (i as f32 - low) / (high - low).max(0.001);
            let ramp = (1.0 - y.clamp(0.0, 1.0)) * self.ext_factor;
            theta = theta_interp * (1.0 - ramp) + theta_extrap * ramp;
            mscale *= 1.0 + 0.1 * (1.0 / self.freq_scale).ln();
        }
        (theta.cos() * mscale, theta.sin() * mscale)
    }
}

/// Rotate the last `rope_dim` entries of `x` (adjacent pairs) for position `pos`; `inverse`
/// rotates back.
pub fn rope_tail(x: &mut [f32], rope_dim: usize, pos: usize, p: &RopeParams, inverse: bool) {
    let start = x.len() - rope_dim;
    for i in 0..rope_dim / 2 {
        let (c, s) = p.cos_sin(rope_dim, pos, i);
        let s = if inverse { -s } else { s };
        let (x0, x1) = (x[start + 2 * i], x[start + 2 * i + 1]);
        x[start + 2 * i] = x0 * c - x1 * s;
        x[start + 2 * i + 1] = x0 * s + x1 * c;
    }
}

fn matvec(w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    assert_eq!(w.len(), rows * cols);
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct CompWeights {
    /// `[hd][d]`
    pub wkv: Vec<f32>,
    /// `[hd][d]`; `None` at ratio 1 (the gate score is then 0).
    pub wgate: Option<Vec<f32>>,
    pub norm: Vec<f32>,
    /// `[idx_dim][hd]`
    pub ik_w: Vec<f32>,
    pub ik_norm: Vec<f32>,
}

pub struct IndexWeights {
    /// `[idx_heads * idx_dim][q_rank]`
    pub wq_b: Vec<f32>,
    /// `[idx_heads][d]`
    pub proj: Vec<f32>,
}

pub struct LayerWeights {
    /// `[q_rank][d]`
    pub wq_a: Vec<f32>,
    pub q_norm: Vec<f32>,
    /// `[n_head * hd][q_rank]`
    pub wq_b: Vec<f32>,
    /// `[hd][d]`
    pub wkv: Vec<f32>,
    pub kv_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    /// `[o_groups * o_rank][n_head * hd / o_groups]`; group `g` owns rows `g * o_rank ..`.
    pub wo_a: Vec<f32>,
    /// `[d][o_groups * o_rank]`
    pub wo_b: Vec<f32>,
    pub comp: Option<CompWeights>,
    pub index: Option<IndexWeights>,
}

#[derive(Clone, Debug)]
pub struct LayerSpec {
    pub mode: LayerMode,
    pub ratio: u32,
    pub rope: RopeParams,
    /// Full layers that make candidate blocks: `(block_size, top_blocks)`.
    pub make_candidates: Option<(usize, usize)>,
}

/// Compressed rows and index keys of a layer that writes them.
#[derive(Clone, Debug, Default)]
pub struct KvRows {
    /// Rotated compressed rows, `hd` each.
    pub comp: Vec<Vec<f32>>,
    /// Rotated index keys, `idx_dim` each.
    pub ik: Vec<Vec<f32>>,
}

/// What a layer reads from earlier layers. `kv` is needed by every mode but `Window`; `topk`
/// by `Reuse`; `cand` by a `Reindex` layer that restricts to candidate blocks.
#[derive(Default, Clone, Copy)]
pub struct Inputs<'a> {
    pub kv: Option<&'a KvRows>,
    pub topk: Option<&'a [Vec<usize>]>,
    /// Block size and, per token, the selected blocks.
    pub cand: Option<(usize, &'a [Vec<usize>])>,
}

#[derive(Debug, Default)]
pub struct Output {
    /// `[T][d]`
    pub y: Vec<Vec<f32>>,
    /// Attention output before the output projection, `[T][n_head * hd]`, already rotated back.
    pub attn: Vec<Vec<f32>>,
    /// `Full`: the rows this layer wrote.
    pub rows: Option<KvRows>,
    /// `Full` and `Reindex`: per token the selected rows, ascending.
    pub topk: Option<Vec<Vec<usize>>>,
    /// `Full` with candidates: per token the selected blocks, ascending.
    pub cand: Option<Vec<Vec<usize>>>,
}

/// The `k` highest scores as ascending indices; ties go to the lower index. `-inf` entries are
/// never selected.
pub fn top_k_rows(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).filter(|&i| scores[i] > f32::NEG_INFINITY).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

/// Pool row scores into blocks of `block` rows (max per block), pin the block holding the newest
/// row, and keep the best `top_blocks` blocks, ascending.
pub fn pool_blocks(scores: &[f32], block: usize, top_blocks: usize) -> Vec<usize> {
    if scores.is_empty() {
        return vec![];
    }
    let n_blocks = scores.len().div_ceil(block);
    let mut bmax: Vec<f32> = (0..n_blocks)
        .map(|b| scores[b * block..((b + 1) * block).min(scores.len())].iter().cloned().fold(f32::NEG_INFINITY, f32::max))
        .collect();
    bmax[(scores.len() - 1) / block] += 1e30;
    top_k_rows(&bmax, top_blocks)
}

/// Run one layer's attention over all `a.len()` tokens (positions `0..T`).
pub fn forward(dims: &Dims, spec: &LayerSpec, w: &LayerWeights, a: &[Vec<f32>], inp: Inputs) -> Output {
    let t_n = a.len();
    let (hd, rd) = (dims.hd, dims.rope_dim);
    let kv_of = |t: usize| -> Vec<f32> {
        let mut kv = rmsnorm(&matvec(&w.wkv, &a[t], hd), &w.kv_norm, dims.rms_eps);
        rope_tail(&mut kv, rd, t, &spec.rope, false);
        kv
    };
    let kvs: Vec<Vec<f32>> = (0..t_n).map(kv_of).collect();
    let qrs: Vec<Vec<f32>> = (0..t_n)
        .map(|t| rmsnorm(&matvec(&w.wq_a, &a[t], dims.q_rank), &w.q_norm, dims.rms_eps))
        .collect();

    let mut out = Output::default();

    // Compressed rows written by this layer (Full only).
    let own_rows: Option<KvRows> = if spec.mode == LayerMode::Full {
        let c = w.comp.as_ref().expect("a Full layer needs compressor weights");
        let r = spec.ratio as usize;
        let mut rows = KvRows::default();
        for g in 0..t_n / r {
            let toks = g * r..g * r + r;
            let kvs_c: Vec<Vec<f32>> = toks.clone().map(|t| matvec(&c.wkv, &a[t], hd)).collect();
            let sc: Vec<Vec<f32>> = toks
                .map(|t| match &c.wgate {
                    Some(wg) => matvec(wg, &a[t], hd),
                    None => vec![0.0; hd],
                })
                .collect();
            let mut comp = vec![0.0f32; hd];
            for ch in 0..hd {
                let m = sc.iter().map(|s| s[ch]).fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|s| (s[ch] - m).exp()).collect();
                let z: f32 = e.iter().sum();
                comp[ch] = e.iter().zip(&kvs_c).map(|(e, k)| e / z * k[ch]).sum();
            }
            let comp = rmsnorm(&comp, &c.norm, dims.rms_eps);
            let mut ik = rmsnorm(&matvec(&c.ik_w, &comp, dims.idx_dim), &c.ik_norm, dims.rms_eps);
            let mut comp_r = comp;
            rope_tail(&mut comp_r, rd, g * r, &spec.rope, false);
            rope_tail(&mut ik, rd, g * r, &spec.rope, false);
            rows.comp.push(comp_r);
            rows.ik.push(ik);
        }
        Some(rows)
    } else {
        None
    };
    let rows: Option<&KvRows> = own_rows.as_ref().or(inp.kv);
    if spec.mode != LayerMode::Window {
        assert!(rows.is_some(), "{:?} layer needs compressed rows", spec.mode);
    }

    let mut topk_all: Vec<Vec<usize>> = vec![];
    let mut cand_all: Vec<Vec<usize>> = vec![];
    for p in 0..t_n {
        let nvis = ojas_arch::deepseek41::Ds41Config::visible_rows(p, spec.ratio);
        // selection of compressed rows for this token
        let selected: Vec<usize> = match spec.mode {
            LayerMode::Window => vec![],
            LayerMode::Reuse => {
                let tk = inp.topk.expect("a Reuse layer needs the source top-k");
                let s = &tk[p];
                assert!(s.iter().all(|&j| j < nvis), "source selection names rows not visible here");
                s.clone()
            }
            LayerMode::Full | LayerMode::Reindex => {
                let ix = w.index.as_ref().expect("an indexing layer needs indexer weights");
                let rws = rows.unwrap();
                let mut iq = matvec(&ix.wq_b, &qrs[p], dims.idx_heads * dims.idx_dim);
                for h in 0..dims.idx_heads {
                    rope_tail(&mut iq[h * dims.idx_dim..(h + 1) * dims.idx_dim], rd, p, &spec.rope, false);
                }
                let scale = 1.0 / ((dims.idx_dim * dims.idx_heads) as f32).sqrt();
                let wh: Vec<f32> = matvec(&ix.proj, &a[p], dims.idx_heads).iter().map(|v| v * scale).collect();
                let mut scores: Vec<f32> = (0..nvis)
                    .map(|j| {
                        (0..dims.idx_heads)
                            .map(|h| dot(&iq[h * dims.idx_dim..(h + 1) * dims.idx_dim], &rws.ik[j]).max(0.0) * wh[h])
                            .sum()
                    })
                    .collect();
                if spec.mode == LayerMode::Full {
                    if let Some((bs, tb)) = spec.make_candidates {
                        cand_all.push(pool_blocks(&scores, bs, tb));
                    }
                } else if let Some((block, cd)) = inp.cand {
                    for (j, s) in scores.iter_mut().enumerate() {
                        if !cd[p].contains(&(j / block)) {
                            *s = f32::NEG_INFINITY;
                        }
                    }
                }
                let sel = top_k_rows(&scores, dims.top_k);
                topk_all.push(sel.clone());
                sel
            }
        };

        // keys: window rows then selected compressed rows
        let ws = (p + 1).saturating_sub(dims.window);
        let mut keys: Vec<&[f32]> = (ws..=p).map(|t| kvs[t].as_slice()).collect();
        if let Some(r) = rows {
            keys.extend(selected.iter().map(|&j| r.comp[j].as_slice()));
        }
        let inv = 1.0 / (hd as f32).sqrt();
        let q_all = matvec(&w.wq_b, &qrs[p], dims.n_head * hd);
        let mut o = vec![0.0f32; dims.n_head * hd];
        for h in 0..dims.n_head {
            let mut q = q_all[h * hd..(h + 1) * hd].to_vec();
            rope_tail(&mut q, rd, p, &spec.rope, false);
            let logits: Vec<f32> = keys.iter().map(|k| dot(&q, k) * inv).collect();
            let m = logits.iter().cloned().fold(w.sinks[h], f32::max);
            let e: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let z: f32 = e.iter().sum::<f32>() + (w.sinks[h] - m).exp();
            let oh = &mut o[h * hd..(h + 1) * hd];
            for (ej, k) in e.iter().zip(&keys) {
                for c in 0..hd {
                    oh[c] += ej / z * k[c];
                }
            }
            rope_tail(oh, rd, p, &spec.rope, true);
        }
        // grouped output projection
        let per = dims.n_head * hd / dims.o_groups;
        let mut mid = Vec::with_capacity(dims.o_groups * dims.o_rank);
        for g in 0..dims.o_groups {
            let wg = &w.wo_a[g * dims.o_rank * per..(g + 1) * dims.o_rank * per];
            mid.extend(matvec(wg, &o[g * per..(g + 1) * per], dims.o_rank));
        }
        out.y.push(matvec(&w.wo_b, &mid, dims.d));
        out.attn.push(o);
    }
    out.rows = own_rows;
    if !topk_all.is_empty() {
        out.topk = Some(topk_all);
    }
    if !cand_all.is_empty() {
        out.cand = Some(cand_all);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn v(&mut self, n: usize, s: f32) -> Vec<f32> {
            (0..n).map(|_| self.f() * s).collect()
        }
        fn norm(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| 1.0 + 0.2 * self.f()).collect()
        }
    }

    fn dims() -> Dims {
        Dims {
            d: 16,
            n_head: 4,
            hd: 16,
            rope_dim: 8,
            q_rank: 8,
            o_groups: 2,
            o_rank: 4,
            window: 4,
            idx_heads: 2,
            idx_dim: 8,
            top_k: 3,
            rms_eps: 1e-20,
        }
    }

    fn weights(r: &mut Rng, d: &Dims, comp: bool, gate: bool, index: bool) -> LayerWeights {
        let per = d.n_head * d.hd / d.o_groups;
        LayerWeights {
            wq_a: r.v(d.q_rank * d.d, 0.4),
            q_norm: r.norm(d.q_rank),
            wq_b: r.v(d.n_head * d.hd * d.q_rank, 0.5),
            wkv: r.v(d.hd * d.d, 0.4),
            kv_norm: r.norm(d.hd),
            sinks: r.v(d.n_head, 1.0),
            wo_a: r.v(d.o_groups * d.o_rank * per, 0.2),
            wo_b: r.v(d.d * d.o_groups * d.o_rank, 0.3),
            comp: comp.then(|| CompWeights {
                wkv: r.v(d.hd * d.d, 0.4),
                wgate: gate.then(|| r.v(d.hd * d.d, 0.6)),
                norm: r.norm(d.hd),
                ik_w: r.v(d.idx_dim * d.hd, 0.4),
                ik_norm: r.norm(d.idx_dim),
            }),
            index: index.then(|| IndexWeights { wq_b: r.v(d.idx_heads * d.idx_dim * d.q_rank, 0.6), proj: r.v(d.idx_heads * d.d, 0.6) }),
        }
    }

    fn tokens(r: &mut Rng, n: usize, d: usize) -> Vec<Vec<f32>> {
        (0..n).map(|_| r.v(d, 1.0)).collect()
    }

    fn spec(mode: LayerMode, ratio: u32) -> LayerSpec {
        LayerSpec { mode, ratio, rope: RopeParams::plain(10000.0), make_candidates: None }
    }

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
    }

    #[test]
    fn rope_rotate_then_inverse_is_identity_and_pos0_is_identity() {
        let mut r = Rng(1);
        for p in [RopeParams::plain(10000.0), RopeParams::yarn(160000.0, 16.0, 65536, 32.0, 1.0)] {
            let x = r.v(32, 1.0);
            for pos in [0usize, 1, 7, 1000, 69999] {
                let mut y = x.clone();
                rope_tail(&mut y, 16, pos, &p, false);
                if pos == 0 {
                    assert!(close(&y, &x, 1e-6));
                }
                // only the tail rotates
                assert_eq!(&y[..16], &x[..16]);
                rope_tail(&mut y, 16, pos, &p, true);
                assert!(close(&y, &x, 2e-5), "pos {pos}");
            }
        }
    }

    #[test]
    fn yarn_net_magnitude_is_one_and_plain_rope_keeps_norm() {
        let p = RopeParams::yarn(160000.0, 16.0, 65536, 32.0, 1.0);
        for pos in [0usize, 5, 4096, 65535, 70000] {
            for i in 0..32 {
                let (c, s) = p.cos_sin(64, pos, i);
                assert!((c * c + s * s - 1.0).abs() < 1e-5, "pos {pos} pair {i}");
            }
        }
        // the attention factor really cancels YaRN's own scale (without it the net is 1.1^2 > 1)
        let mut q = p.clone();
        q.attn_factor = 1.0;
        let (c, s) = q.cos_sin(64, 100, 3);
        assert!(c * c + s * s > 1.1);
    }

    #[test]
    fn yarn_interpolates_low_frequencies_and_keeps_high_ones() {
        // pair 0 rotates fastest (extrapolated, ramp 1 -> theta unchanged); the last pair is
        // interpolated by 1/16
        let p = RopeParams::yarn(160000.0, 16.0, 65536, 32.0, 1.0);
        let pos = 10;
        let (c0, s0) = p.cos_sin(64, pos, 0);
        assert!((c0 - (pos as f32).cos()).abs() < 1e-5 && (s0 - (pos as f32).sin()).abs() < 1e-5);
        let theta_last = pos as f32 * 160000f32.powf(-62.0 / 64.0);
        let (c, s) = p.cos_sin(64, pos, 31);
        assert!((s.atan2(c) - theta_last / 16.0).abs() < 1e-6);
    }

    #[test]
    fn one_token_window_is_the_sink_formula() {
        let mut r = Rng(5);
        let d = dims();
        let w = weights(&mut r, &d, false, false, false);
        let a = tokens(&mut r, 1, d.d);
        let o = forward(&d, &spec(LayerMode::Window, 0), &w, &a, Inputs::default());
        let qr = rmsnorm(&matvec(&w.wq_a, &a[0], d.q_rank), &w.q_norm, d.rms_eps);
        let q_all = matvec(&w.wq_b, &qr, d.n_head * d.hd);
        let k = rmsnorm(&matvec(&w.wkv, &a[0], d.hd), &w.kv_norm, d.rms_eps);
        for h in 0..d.n_head {
            let l = dot(&q_all[h * d.hd..(h + 1) * d.hd], &k) / (d.hd as f32).sqrt();
            let pw = l.exp() / (l.exp() + w.sinks[h].exp());
            let want: Vec<f32> = k.iter().map(|v| v * pw).collect();
            assert!(close(&o.attn[0][h * d.hd..(h + 1) * d.hd], &want, 1e-5), "head {h}");
        }
    }

    #[test]
    fn window_edge() {
        let mut r = Rng(6);
        let d = dims(); // window 4
        let w = weights(&mut r, &d, false, false, false);
        let a = tokens(&mut r, 6, d.d);
        let base = forward(&d, &spec(LayerMode::Window, 0), &w, &a, Inputs::default());
        let mut a2 = a.clone();
        a2[0] = r.v(d.d, 1.0);
        let moved = forward(&d, &spec(LayerMode::Window, 0), &w, &a2, Inputs::default());
        // token 3 is the last that sees position 0 (window covers 0..=3); token 4 does not
        assert!(!close(&base.y[3], &moved.y[3], 1e-7));
        assert!(close(&base.y[4], &moved.y[4], 1e-7));
        assert!(close(&base.y[5], &moved.y[5], 1e-7));
    }

    #[test]
    fn ratio_two_first_row_appears_at_the_second_token() {
        let mut r = Rng(7);
        let d = dims();
        let w = weights(&mut r, &d, true, true, true);
        let a = tokens(&mut r, 4, d.d);
        let mut sp = spec(LayerMode::Full, 2);
        sp.rope = RopeParams::yarn(160000.0, 16.0, 65536, 32.0, 1.0);
        let full = forward(&d, &sp, &w, &a, Inputs::default());
        let mut wsp = sp.clone();
        wsp.mode = LayerMode::Window;
        let win = forward(&d, &wsp, &w, &a, Inputs::default());
        assert_eq!(full.rows.as_ref().unwrap().comp.len(), 2);
        // token 0 sees no row: identical to window-only; token 1 sees row 0
        assert!(close(&full.y[0], &win.y[0], 1e-7));
        assert!(!close(&full.y[1], &win.y[1], 1e-5));
        let tk = full.topk.as_ref().unwrap();
        assert_eq!(tk[0], Vec::<usize>::new());
        assert_eq!(tk[1], vec![0]);
        assert_eq!(tk[2], vec![0]);
        assert_eq!(tk[3], vec![0, 1]);
    }

    #[test]
    fn ratio_one_row_is_the_normed_projection_at_its_own_position() {
        let mut r = Rng(8);
        let d = dims();
        let w = weights(&mut r, &d, true, false, true);
        let a = tokens(&mut r, 3, d.d);
        let sp = spec(LayerMode::Full, 1);
        let o = forward(&d, &sp, &w, &a, Inputs::default());
        let c = w.comp.as_ref().unwrap();
        for g in 0..3 {
            let mut want = rmsnorm(&matvec(&c.wkv, &a[g], d.hd), &c.norm, d.rms_eps);
            rope_tail(&mut want, d.rope_dim, g, &sp.rope, false);
            assert!(close(&o.rows.as_ref().unwrap().comp[g], &want, 1e-6), "row {g}");
        }
        // a query sees its own row
        assert_eq!(o.topk.as_ref().unwrap()[0], vec![0]);
    }

    #[test]
    fn group_softmax_weights_the_two_tokens() {
        let mut r = Rng(9);
        let d = dims();
        let w = weights(&mut r, &d, true, true, true);
        let a = tokens(&mut r, 2, d.d);
        let o = forward(&d, &spec(LayerMode::Full, 2), &w, &a, Inputs::default());
        let c = w.comp.as_ref().unwrap();
        let (k0, k1) = (matvec(&c.wkv, &a[0], d.hd), matvec(&c.wkv, &a[1], d.hd));
        let (g0, g1) = (matvec(c.wgate.as_ref().unwrap(), &a[0], d.hd), matvec(c.wgate.as_ref().unwrap(), &a[1], d.hd));
        let mix: Vec<f32> = (0..d.hd)
            .map(|i| {
                let (e0, e1) = (g0[i].exp(), g1[i].exp());
                (e0 * k0[i] + e1 * k1[i]) / (e0 + e1)
            })
            .collect();
        let want = rmsnorm(&mix, &c.norm, d.rms_eps);
        // position 0: no rotation
        assert!(close(&o.rows.unwrap().comp[0], &want, 1e-5));
    }

    #[test]
    fn top_k_ties_go_to_the_lower_row_and_neg_inf_is_never_chosen() {
        assert_eq!(top_k_rows(&[1.0, 5.0, 5.0, 5.0, 0.0], 2), vec![1, 2]);
        assert_eq!(top_k_rows(&[1.0, 2.0], 5), vec![0, 1]);
        assert_eq!(top_k_rows(&[f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY], 3), vec![1]);
    }

    #[test]
    fn pool_blocks_pins_the_newest_block() {
        // blocks of 2: [9,1] [8,2] [0,0] [0,1(newest)] ; one block allowed -> the newest only
        let s = [9.0, 1.0, 8.0, 2.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(pool_blocks(&s, 2, 1), vec![3]);
        assert_eq!(pool_blocks(&s, 2, 2), vec![0, 3]);
        // all blocks when they fit
        assert_eq!(pool_blocks(&s, 2, 8), vec![0, 1, 2, 3]);
        // a ragged last block is the newest
        assert_eq!(pool_blocks(&[5.0, 4.0, 3.0], 2, 1), vec![1]);
    }

    /// With every block selected the restriction is a no-op: a Reindex layer sharing its
    /// weights with a Full layer picks exactly the Full layer's rows.
    #[test]
    fn reindex_with_all_blocks_equals_unrestricted() {
        let mut r = Rng(10);
        let mut d = dims();
        d.top_k = 4;
        let w = weights(&mut r, &d, true, false, true);
        let a = tokens(&mut r, 12, d.d);
        let mut full_sp = spec(LayerMode::Full, 1);
        full_sp.make_candidates = Some((2, 100));
        let full = forward(&d, &full_sp, &w, &a, Inputs::default());
        assert_eq!(full.cand.as_ref().unwrap()[11], vec![0, 1, 2, 3, 4, 5]);
        let rows = full.rows.as_ref().unwrap();
        let re_w = LayerWeights { comp: None, ..weights_clone_index(&w) };
        let re = forward(
            &d,
            &spec(LayerMode::Reindex, 1),
            &re_w,
            &a,
            Inputs { kv: Some(rows), topk: None, cand: Some((2, full.cand.as_ref().unwrap())) },
        );
        assert_eq!(re.topk, full.topk);
        assert!(close(&re.y[11], &full.y[11], 1e-6));
    }

    fn weights_clone_index(w: &LayerWeights) -> LayerWeights {
        let ix = w.index.as_ref().unwrap();
        LayerWeights {
            wq_a: w.wq_a.clone(),
            q_norm: w.q_norm.clone(),
            wq_b: w.wq_b.clone(),
            wkv: w.wkv.clone(),
            kv_norm: w.kv_norm.clone(),
            sinks: w.sinks.clone(),
            wo_a: w.wo_a.clone(),
            wo_b: w.wo_b.clone(),
            comp: None,
            index: Some(IndexWeights { wq_b: ix.wq_b.clone(), proj: ix.proj.clone() }),
        }
    }

    #[test]
    fn reindex_restricts_to_candidate_blocks() {
        let mut r = Rng(11);
        let mut d = dims();
        d.top_k = 6;
        let w = weights(&mut r, &d, true, false, true);
        let a = tokens(&mut r, 20, d.d);
        let mut sp = spec(LayerMode::Full, 1);
        sp.make_candidates = Some((2, 2)); // 2 blocks of 2 rows -> at most 4 rows
        let full = forward(&d, &sp, &w, &a, Inputs::default());
        let cand = full.cand.as_ref().unwrap();
        assert!(cand.iter().all(|c| c.len() <= 2));
        // the newest block is always among the candidates
        assert!(cand[19].contains(&((20 - 1) / 2)));
        let re = forward(
            &d,
            &spec(LayerMode::Reindex, 1),
            &weights_clone_index(&w),
            &a,
            Inputs { kv: full.rows.as_ref(), topk: None, cand: Some((2, cand)) },
        );
        for p in 0..20 {
            for &j in &re.topk.as_ref().unwrap()[p] {
                assert!(cand[p].contains(&(j / 2)), "token {p} row {j}");
            }
            assert!(re.topk.as_ref().unwrap()[p].len() <= 4);
        }
    }

    #[test]
    fn reuse_reads_only_the_selected_rows() {
        let mut r = Rng(12);
        let mut d = dims();
        d.top_k = 2;
        let w = weights(&mut r, &d, true, false, true);
        let a = tokens(&mut r, 10, d.d);
        let sp = spec(LayerMode::Full, 1);
        let full = forward(&d, &sp, &w, &a, Inputs::default());
        let rows = full.rows.clone().unwrap();
        let tk = full.topk.clone().unwrap();
        // a Reuse layer with its own projections but no compressor / indexer
        let ru_w = LayerWeights { comp: None, index: None, ..weights_clone_index(&weights(&mut Rng(13), &d, false, false, true)) };
        let run = |rows: &KvRows| {
            forward(&d, &spec(LayerMode::Reuse, 1), &ru_w, &a, Inputs { kv: Some(rows), topk: Some(&tk), cand: None })
        };
        let base = run(&rows);
        // change a row that no token selected: nothing moves; change a selected one: something does
        let used: std::collections::BTreeSet<usize> = tk.iter().flatten().cloned().collect();
        let unused = (0..10).find(|j| !used.contains(j));
        if let Some(j) = unused {
            let mut rows2 = rows.clone();
            rows2.comp[j] = vec![3.0; d.hd];
            assert_eq!(run(&rows2).y, base.y);
        }
        let mut rows3 = rows.clone();
        let j = *used.iter().next().unwrap();
        rows3.comp[j] = vec![3.0; d.hd];
        assert_ne!(run(&rows3).y, base.y);
    }

    #[test]
    fn output_projection_groups_are_independent_blocks() {
        // zero Wo_a group 1: only group 0's heads reach the output
        let mut r = Rng(14);
        let d = dims();
        let mut w = weights(&mut r, &d, false, false, false);
        let per = d.n_head * d.hd / d.o_groups;
        let a = tokens(&mut r, 3, d.d);
        let full = forward(&d, &spec(LayerMode::Window, 0), &w, &a, Inputs::default());
        for v in &mut w.wo_a[d.o_rank * per..] {
            *v = 0.0;
        }
        let g0 = forward(&d, &spec(LayerMode::Window, 0), &w, &a, Inputs::default());
        // reference: Wo_b only sees the first group's mid vector
        let mid0 = matvec(&w.wo_a[..d.o_rank * per], &full.attn[2][..per], d.o_rank);
        let mut mid = mid0.clone();
        mid.extend(vec![0.0; d.o_rank]);
        assert!(close(&g0.y[2], &matvec(&w.wo_b, &mid, d.d), 1e-6));
    }
}
