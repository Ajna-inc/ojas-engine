//! `deepseek41` attention kernels (kernels/deepseek41_attn.rs) and the layer driver
//! (deepseek41/attn.rs) against the f32 CPU oracle `ojas_cpu::cpu_ds41_attn`, on random small
//! weights. Needs a CUDA device:
//!
//! ```text
//! CUDA_PATH=/usr/local/cuda-12.8 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   flock /tmp/ojas-gpu.lock cargo test -p ojas-cuda --test ds41_attn -- --ignored --nocapture
//! ```
use ojas_core::{Device, KernelRuntime};
use ojas_cpu::cpu_ds41_attn as o;
use ojas_cpu::cpu_ds41_attn::{CompWeights, Dims, IndexWeights, Inputs, LayerMode, LayerSpec, LayerWeights, RopeParams};
use ojas_cuda::deepseek41::attn::{self as a, Ds41AttnLayer, Ds41Opts, Source};
use ojas_cuda::CudaGpu;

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

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("requires a CUDA box: cargo test -- --ignored");
    g.ensure_family(a::FAMILY).expect("deepseek41_attn family compiles");
    g.ensure_family(a::FAMILY_GEMM).expect("gemm_f16 family compiles");
    g
}

/// Cosine similarity and the largest |x - y| relative to the rms of y.
fn cos_maxrel(x: &[f32], y: &[f32]) -> (f64, f64) {
    let (mut dot, mut nx, mut ny, mut mx) = (0f64, 0f64, 0f64, 0f64);
    for (a, b) in x.iter().zip(y) {
        dot += *a as f64 * *b as f64;
        nx += (*a as f64).powi(2);
        ny += (*b as f64).powi(2);
        mx = mx.max((*a as f64 - *b as f64).abs());
    }
    (dot / (nx.sqrt() * ny.sqrt()).max(1e-30), mx / (ny / y.len() as f64).sqrt().max(1e-30))
}

fn rel_l2(x: &[f32], y: &[f32]) -> f64 {
    assert_eq!(x.len(), y.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (a, b) in x.iter().zip(y) {
        n += ((*a - *b) as f64).powi(2);
        d += (*b as f64).powi(2);
    }
    (n / d.max(1e-30)).sqrt()
}

fn dims(hd: usize, rope_dim: usize) -> Dims {
    Dims { d: 32, n_head: 4, hd, rope_dim, q_rank: 16, o_groups: 2, o_rank: 8, window: 16, idx_heads: 4, idx_dim: 32, top_k: 8, rms_eps: 1e-20 }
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

fn clone_idx(w: &LayerWeights) -> LayerWeights {
    LayerWeights {
        wq_a: w.wq_a.clone(), q_norm: w.q_norm.clone(), wq_b: w.wq_b.clone(), wkv: w.wkv.clone(), kv_norm: w.kv_norm.clone(),
        sinks: w.sinks.clone(), wo_a: w.wo_a.clone(), wo_b: w.wo_b.clone(), comp: None,
        index: w.index.as_ref().map(|i| IndexWeights { wq_b: i.wq_b.clone(), proj: i.proj.clone() }),
    }
}

fn spec(mode: LayerMode, ratio: u32, rope: RopeParams) -> LayerSpec {
    LayerSpec { mode, ratio, rope, make_candidates: None }
}

fn yarn() -> RopeParams {
    RopeParams::yarn(160000.0, 16.0, 65536, 32.0, 1.0)
}

fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

fn chunks_of(n: usize, sizes: &[usize]) -> Vec<(usize, usize)> {
    let (mut p, mut out) = (0, vec![]);
    for &s in sizes {
        out.push((p, s));
        p += s;
    }
    assert_eq!(p, n);
    out
}

fn wrap_idx(v: Vec<i32>, n: usize, k: usize) -> Vec<Vec<usize>> {
    (0..n).map(|t| v[t * k..(t + 1) * k].iter().filter(|&&x| x >= 0).map(|&x| x as usize).collect()).collect()
}

/// f64 truth of one rotary pair, for the error budget of the f32 implementations.
fn rope_truth(p: &RopeParams, n_dims: usize, pos: usize, i: usize) -> (f64, f64) {
    let base = p.base as f64;
    let ext = pos as f64 * base.powf(-2.0 * i as f64 / n_dims as f64);
    let interp = p.freq_scale as f64 * ext;
    let mut theta = interp;
    let mut ms = p.attn_factor as f64;
    if p.ext_factor != 0.0 {
        let cd = |nr: f64| n_dims as f64 * (p.n_ctx_orig as f64 / (nr * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let lo = cd(p.beta_fast as f64).floor().max(0.0);
        let hi = cd(p.beta_slow as f64).ceil().min(n_dims as f64 - 1.0);
        let y = (i as f64 - lo) / (hi - lo).max(0.001);
        let ramp = (1.0 - y.clamp(0.0, 1.0)) * p.ext_factor as f64;
        theta = interp * (1.0 - ramp) + ext * ramp;
        ms *= 1.0 + 0.1 * (1.0 / p.freq_scale as f64).ln();
    }
    (theta.cos() * ms, theta.sin() * ms)
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn rope_matches_oracle_and_f64_truth_and_inverts() {
    let g = gpu();
    let (hd, rd) = (512usize, 64usize);
    let mut r = Rng(5);
    for (name, p) in [("plain", RopeParams::plain(10000.0)), ("yarn", yarn())] {
        let positions: Vec<u32> = (0..64u32).map(|i| i * 1100 + (i % 7)).chain([0, 1, 65535, 65536, 70000]).collect();
        let n = positions.len();
        let x = r.v(n * hd, 1.0);
        let pos = a::upload_u32(&g, &positions).unwrap();
        let xb = g.upload(&x);
        let enc = g.begin();
        a::rope_tail(&g, &enc, (&xb, 0), &pos, hd, rd, 1, n, false, &p).unwrap();
        g.submit(enc).unwrap();
        let got = a::read_f32(&g, &xb, n * hd).unwrap();
        let (mut e_or, mut e_truth, mut e_or_truth) = (0f32, 0f64, 0f64);
        for t in 0..n {
            let mut want = x[t * hd..(t + 1) * hd].to_vec();
            o::rope_tail(&mut want, rd, positions[t] as usize, &p, false);
            let mut truth = x[t * hd..(t + 1) * hd].to_vec();
            for i in 0..rd / 2 {
                let (c, s) = rope_truth(&p, rd, positions[t] as usize, i);
                let (x0, x1) = (truth[hd - rd + 2 * i] as f64, truth[hd - rd + 2 * i + 1] as f64);
                truth[hd - rd + 2 * i] = (x0 * c - x1 * s) as f32;
                truth[hd - rd + 2 * i + 1] = (x0 * s + x1 * c) as f32;
            }
            for c in 0..hd {
                let gv = got[t * hd + c];
                e_or = e_or.max((gv - want[c]).abs());
                e_truth = e_truth.max((gv - truth[c]).abs() as f64);
                e_or_truth = e_or_truth.max((want[c] - truth[c]).abs() as f64);
            }
            // the untouched head dims must be bit-identical
            assert_eq!(&got[t * hd..t * hd + hd - rd], &x[t * hd..t * hd + hd - rd]);
        }
        eprintln!("rope {name}: max|gpu-oracle| {e_or:e}, max|gpu-f64| {e_truth:e}, max|oracle-f64| {e_or_truth:e}");
        // f32 angle error grows with pos * freq; the GPU must be no worse than twice the oracle's
        assert!(e_truth <= 2.0 * e_or_truth + 1e-5, "{name}: gpu error {e_truth} vs oracle error {e_or_truth}");
        // inverse restores the input
        let enc = g.begin();
        a::rope_tail(&g, &enc, (&xb, 0), &pos, hd, rd, 1, n, true, &p).unwrap();
        g.submit(enc).unwrap();
        let back = a::read_f32(&g, &xb, n * hd).unwrap();
        let e = x.iter().zip(&back).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        eprintln!("rope {name}: rotate then inverse max err {e:e}");
        assert!(e < 1e-4, "{name}: {e}");
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn rmsnorm_rows_match_oracle_formula() {
    let g = gpu();
    let mut r = Rng(9);
    let (rows, len) = (5usize, 512usize);
    let x = r.v(rows * len, 3.0);
    let w = r.norm(len);
    let xb = g.upload(&x);
    let wb = g.upload(&w);
    let enc = g.begin();
    g.dispatch(&enc, "ds41_rmsnorm_rows", &[(&xb, 0), (&wb, 0), (&xb, 0)], &[len as u32, 1e-20f32.to_bits()], [rows as u32, 1, 1], [256, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let got = a::read_f32(&g, &xb, rows * len).unwrap();
    let mut want = vec![];
    for t in 0..rows {
        let row = &x[t * len..(t + 1) * len];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / len as f32 + 1e-20).sqrt();
        want.extend(row.iter().zip(&w).map(|(v, g)| v * inv * g));
    }
    let e = rel_l2(&got, &want);
    eprintln!("rmsnorm rel-L2 {e:e}");
    assert!(e < 1e-6);
}

fn run_topk(g: &CudaGpu, scores: &[f32], k: usize) -> Vec<usize> {
    let sb = g.upload(scores);
    let ob = g.alloc_bytes(k * 4).unwrap();
    let enc = g.begin();
    g.dispatch(&enc, "ds41_topk", &[(&sb, 0), (&ob, 0)], &[scores.len() as u32, k as u32], [1, 1, 1], [1024, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let v = a::read_i32(g, &ob, k).unwrap();
    // pads only at the end, indices ascending
    let n_sel = v.iter().take_while(|&&x| x >= 0).count();
    assert!(v[n_sel..].iter().all(|&x| x == -1));
    assert!(v[..n_sel].windows(2).all(|w| w[0] < w[1]));
    v[..n_sel].iter().map(|&x| x as usize).collect()
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn topk_is_exact_with_ties_and_neg_inf() {
    let g = gpu();
    let mut r = Rng(21);
    for &n in &[0usize, 1, 10, 511, 512, 513, 1025, 5000, 50000] {
        // coarse values force many ties; some -inf; some negatives
        let mut s: Vec<f32> = (0..n).map(|_| ((r.f() * 8.0).round()) / 4.0).collect();
        for i in (0..n).step_by(7) {
            s[i] = f32::NEG_INFINITY;
        }
        for k in [3usize, 512] {
            let want = o::top_k_rows(&s, k);
            let got = run_topk(&g, &s, k);
            assert_eq!(got, want, "n={n} k={k} (ties)");
        }
        // distinct values
        let s2: Vec<f32> = (0..n).map(|_| r.f() * 100.0).collect();
        let want = o::top_k_rows(&s2, 512);
        assert_eq!(run_topk(&g, &s2, 512), want, "n={n} (distinct)");
    }
    // all -inf: nothing selected
    assert!(run_topk(&g, &vec![f32::NEG_INFINITY; 100], 8).is_empty());
    eprintln!("topk exact for n in 0..50000, k in {{3, 512}}");
}

/// Run a layer over chunks and return (y, attn, selections of this layer) for all tokens.
struct Run {
    y: Vec<f32>,
    attn: Vec<f32>,
    topk: Vec<i32>,
    cand: Vec<i32>,
}

fn run_full(g: &CudaGpu, d: &Dims, sp: &LayerSpec, w: &LayerWeights, a_host: &[Vec<f32>], sizes: &[usize]) -> (Run, Ds41AttnLayer) {
    let n = a_host.len();
    let mut layer = Ds41AttnLayer::new(g, d, sp, w, *sizes.iter().max().unwrap(), n + 4).unwrap();
    let mut run = Run { y: vec![], attn: vec![], topk: vec![], cand: vec![] };
    for (p0, s) in chunks_of(n, sizes) {
        let buf = g.upload(&flat(&a_host[p0..p0 + s]));
        let out = layer.run_chunk(g, &buf, p0, s, None).unwrap();
        run.y.extend(a::read_f32(g, &out.y, s * d.d).unwrap());
        run.attn.extend(a::read_f32(g, &out.attn, s * d.n_head * d.hd).unwrap());
        if let Some(t) = &out.topk {
            run.topk.extend(a::read_i32(g, t, s * d.top_k).unwrap());
        }
        if let Some(c) = &out.cand {
            let tb = sp.make_candidates.unwrap().1;
            run.cand.extend(a::read_i32(g, c, s * tb).unwrap());
        }
    }
    (run, layer)
}

fn overlap(got: &[Vec<usize>], want: &[Vec<usize>]) -> (usize, usize, usize) {
    let (mut common, mut total, mut exact) = (0, 0, 0);
    for (g, w) in got.iter().zip(want) {
        common += g.iter().filter(|x| w.contains(x)).count();
        total += w.len();
        exact += (g == w) as usize;
    }
    (common, total, exact)
}

fn check_layer(tag: &str, d: &Dims, sp: &LayerSpec, w: &LayerWeights, n: usize, sizes: &[usize], seed: u64) {
    let g = gpu();
    let mut r = Rng(seed);
    let a_host: Vec<Vec<f32>> = (0..n).map(|_| r.v(d.d, 1.0)).collect();
    let want = o::forward(d, sp, w, &a_host, Inputs::default());
    let (run, _l) = run_full(&g, d, sp, w, &a_host, sizes);
    let e_attn = rel_l2(&run.attn, &flat(&want.attn));
    let e_y = rel_l2(&run.y, &flat(&want.y));
    let mut line = format!("{tag}: n={n} chunks={sizes:?} attn rel-L2 {e_attn:.2e}, y rel-L2 {e_y:.2e}");
    if let Some(wt) = &want.topk {
        let (c, t, ex) = overlap(&wrap_idx(run.topk.clone(), n, d.top_k), wt);
        line += &format!(", top-k overlap {c}/{t}, identical rows {ex}/{n}");
        assert!(c as f64 >= 0.97 * t as f64, "{tag}: top-k overlap {c}/{t}");
    }
    eprintln!("{line}");
    // f16 KV and f32 sums: the plan's budget is 1e-3 at the end of the layer
    assert!(e_attn < 2e-3 && e_y < 2e-3, "{tag}: {line}");
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn window_layer_matches_oracle_across_the_window_edge_and_ring_wrap() {
    let d = dims(64, 16);
    let mut r = Rng(1);
    let w = weights(&mut r, &d, false, false, false);
    let sp = spec(LayerMode::Window, 0, RopeParams::plain(10000.0));
    for n in [1usize, 7, 16, 17, 40] {
        check_layer("window", &d, &sp, &w, n, &[n], 100 + n as u64);
    }
    // one token at a time (decode) and ragged chunks across the ring wrap (cap = 16 + 8)
    check_layer("window", &d, &sp, &w, 40, &vec![1; 40], 7);
    check_layer("window", &d, &sp, &w, 40, &[5, 8, 3, 8, 8, 8], 8);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn window_layer_at_the_real_head_width() {
    let mut d = dims(512, 64);
    d.window = 128;
    let mut r = Rng(2);
    let w = weights(&mut r, &d, false, false, false);
    let sp = spec(LayerMode::Window, 0, RopeParams::plain(10000.0));
    for n in [1usize, 129, 130] {
        check_layer("window hd512", &d, &sp, &w, n, &[n], 200 + n as u64);
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn full_layers_ratio_two_and_one_match_oracle() {
    let d = dims(64, 16);
    let mut r = Rng(3);
    let w2 = weights(&mut r, &d, true, true, true);
    let w1 = weights(&mut r, &d, true, false, true);
    for (tag, ratio, w) in [("full r2", 2u32, &w2), ("full r1", 1, &w1)] {
        let sp = spec(LayerMode::Full, ratio, yarn());
        for n in [1usize, 2, 3, 31, 70] {
            check_layer(tag, &d, &sp, w, n, &[n], 300 + n as u64);
        }
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn compressor_rows_are_identical_for_every_chunking() {
    let d = dims(64, 16);
    let mut r = Rng(4);
    let w = weights(&mut r, &d, true, true, true);
    let n = 41;
    let a_host: Vec<Vec<f32>> = (0..n).map(|_| r.v(d.d, 1.0)).collect();
    let g = gpu();
    let sp = spec(LayerMode::Full, 2, yarn());
    let rows_of = |sizes: &[usize]| {
        let (_run, layer) = run_full(&g, &d, &sp, &w, &a_host, sizes);
        let (c, i) = layer.stores().unwrap();
        let rows = layer.rows_written();
        assert_eq!(rows, n / 2);
        (a::read_f16(&g, c, rows * d.hd).unwrap(), a::read_f16(&g, i, rows * d.idx_dim).unwrap())
    };
    let base = rows_of(&[41]);
    for sizes in [vec![1; 41], vec![3, 5, 1, 2, 30], vec![20, 21], vec![2; 20].into_iter().chain([1]).collect()] {
        let got = rows_of(&sizes);
        assert!(got.0 == base.0 && got.1 == base.1, "rows differ for chunks {sizes:?}");
    }
    // and they equal the oracle's within f16 rounding
    let want = o::forward(&d, &sp, &w, &a_host, Inputs::default());
    let rows = want.rows.unwrap();
    let e_c = rel_l2(&base.0, &flat(&rows.comp));
    let e_i = rel_l2(&base.1, &flat(&rows.ik));
    eprintln!("compressor rows vs oracle: comp rel-L2 {e_c:.2e}, ik rel-L2 {e_i:.2e}; chunkings [41], [1;41], ragged, [20,21], [2;20]+[1] bit-identical");
    assert!(e_c < 1e-3 && e_i < 1e-3);
}

fn modes_pipeline(ratio: u32, n: usize, cand: Option<(usize, usize)>) {
    modes_pipeline_v(ratio, n, cand, 64, Ds41Opts::default(), 5e-3);
}

fn modes_pipeline_v(ratio: u32, n: usize, cand: Option<(usize, usize)>, hd: usize, opts: Ds41Opts, tol: f64) {
    // a Full layer feeding a Reindex (if candidates) and a Reuse layer, as in the model
    let mut d = dims(hd, if hd == 512 { 64 } else { 16 });
    d.top_k = 6;
    if hd == 512 {
        d.idx_dim = 128;
    }
    let g = gpu();
    let mut r = Rng(40 + ratio as u64);
    let wf = weights(&mut r, &d, true, ratio == 2, true);
    let wr = weights(&mut r, &d, false, false, true);
    let wu = weights(&mut r, &d, false, false, false);
    let a_host: Vec<Vec<f32>> = (0..n).map(|_| r.v(d.d, 1.0)).collect();
    let mut sf = spec(LayerMode::Full, ratio, yarn());
    sf.make_candidates = cand;
    let full = o::forward(&d, &sf, &wf, &a_host, Inputs::default());
    let cand_o = full.cand.clone();
    let reindex = cand.map(|(bs, _)| {
        o::forward(&d, &spec(LayerMode::Reindex, ratio, yarn()), &clone_idx(&wr), &a_host,
            Inputs { kv: full.rows.as_ref(), topk: None, cand: Some((bs, cand_o.as_ref().unwrap())) })
    });
    let reuse = o::forward(&d, &spec(LayerMode::Reuse, ratio, yarn()), &wu, &a_host,
        Inputs { kv: full.rows.as_ref(), topk: full.topk.as_deref(), cand: None });

    for sizes in [vec![n], vec![n - 5, 5], vec![n / 2, n / 4, n - n / 2 - n / 4]] {
        let mut lf = Ds41AttnLayer::with_opts(&g, &d, &sf, &wf, *sizes.iter().max().unwrap(), n + 4, opts).unwrap();
        let mut lr = Ds41AttnLayer::with_opts(&g, &d, &spec(LayerMode::Reindex, ratio, yarn()), &wr, *sizes.iter().max().unwrap(), n + 4, opts).unwrap();
        let mut lu = Ds41AttnLayer::with_opts(&g, &d, &spec(LayerMode::Reuse, ratio, yarn()), &wu, *sizes.iter().max().unwrap(), n + 4, opts).unwrap();
        let (mut y_re, mut y_ru, mut sel_re, mut sel_f) = (vec![], vec![], vec![], vec![]);
        for (p0, s) in chunks_of(n, &sizes) {
            let buf = g.upload(&flat(&a_host[p0..p0 + s]));
            let of = lf.run_chunk(&g, &buf, p0, s, None).unwrap();
            sel_f.extend(a::read_i32(&g, of.topk.as_ref().unwrap(), s * d.top_k).unwrap());
            let (c, i) = lf.stores().unwrap();
            let src = Source { comp: c, ik: i, topk: of.topk.as_ref(), cand: of.cand.as_ref().map(|b| (b, cand.unwrap().0)) };
            if cand.is_some() {
                let or = lr.run_chunk(&g, &buf, p0, s, Some(&src)).unwrap();
                y_re.extend(a::read_f32(&g, &or.attn, s * d.n_head * d.hd).unwrap());
                sel_re.extend(a::read_i32(&g, or.topk.as_ref().unwrap(), s * d.top_k).unwrap());
            }
            let ou = lu.run_chunk(&g, &buf, p0, s, Some(&src)).unwrap();
            y_ru.extend(a::read_f32(&g, &ou.attn, s * d.n_head * d.hd).unwrap());
        }
        let (c, t, ex) = overlap(&wrap_idx(sel_f, n, d.top_k), full.topk.as_ref().unwrap());
        eprintln!("ratio {ratio} cand {cand:?} chunks {sizes:?}: Full top-k overlap {c}/{t} identical {ex}/{n}");
        assert!(c as f64 >= 0.97 * t as f64);
        if let Some(re) = &reindex {
            let (c, t, _) = overlap(&wrap_idx(sel_re, n, d.top_k), re.topk.as_ref().unwrap());
            let e = rel_l2(&y_re, &flat(&re.attn));
            let (cs, mr) = cos_maxrel(&y_re, &flat(&re.attn));
            eprintln!("  Reindex: top-k overlap {c}/{t}, attn rel-L2 {e:.2e}, cosine {cs:.6}, max err/rms {mr:.2e}");
            assert!(c as f64 >= 0.97 * t as f64 && e < tol);
        }
        let e = rel_l2(&y_ru, &flat(&reuse.attn));
        let (cs, mr) = cos_maxrel(&y_ru, &flat(&reuse.attn));
        eprintln!("  Reuse: attn rel-L2 {e:.2e}, cosine {cs:.6}, max err/rms {mr:.2e}");
        assert!(e < tol);
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn reuse_and_reindex_layers_match_oracle() {
    modes_pipeline(2, 60, None);
    modes_pipeline(1, 60, None);
    // 2-row blocks, 3 kept: the restriction is active (up to 30 rows, 6 allowed)
    modes_pipeline(1, 60, Some((2, 3)));
    modes_pipeline(2, 60, Some((2, 3)));
}

/// Head width 512 (the tensor-core kernel) with compressed rows: f32 weights and f16 KV, f16
/// weights, and f16 weights with int8 KV rows. The oracle is f32 in every case.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn hd512_modes_and_variants_match_oracle() {
    eprintln!("-- f32 weights, f16 KV");
    modes_pipeline_v(2, 70, None, 512, Ds41Opts::default(), 2e-3);
    modes_pipeline_v(1, 70, Some((2, 3)), 512, Ds41Opts::default(), 2e-3);
    eprintln!("-- f16 weights, f16 KV");
    let o = Ds41Opts { f16_weights: true, kv_q8: false };
    modes_pipeline_v(2, 70, None, 512, o, 3e-3);
    modes_pipeline_v(1, 70, Some((2, 3)), 512, o, 3e-3);
    eprintln!("-- f16 weights, int8 KV");
    let o = Ds41Opts { f16_weights: true, kv_q8: true };
    modes_pipeline_v(2, 70, None, 512, o, 2e-2);
    modes_pipeline_v(1, 70, Some((2, 3)), 512, o, 2e-2);
}

/// The short-last-chunk class of stale-mask bug: after another request has used the same
/// buffers, a prompt split into chunks with a short last one must give the logits of the
/// one-shot run, bit for bit.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn short_last_chunk_after_another_request_is_bit_identical() {
    let d = dims(64, 16);
    let mut r = Rng(77);
    let w = weights(&mut r, &d, true, true, true);
    let sp = spec(LayerMode::Full, 2, yarn());
    let n = 75;
    let g = gpu();
    let other: Vec<Vec<f32>> = (0..60).map(|_| r.v(d.d, 1.0)).collect();
    let a_host: Vec<Vec<f32>> = (0..n).map(|_| r.v(d.d, 1.0)).collect();
    let (base, _) = run_full(&g, &d, &sp, &w, &a_host, &[n]);
    for sizes in [vec![59, 16], vec![65, 10], vec![71, 4], vec![32, 32, 11], vec![74, 1]] {
        // a fresh layer that first serves another request, then the prompt on the same state
        // after a reset of the positions is impossible by design (state is per sequence), so the
        // second request gets a layer whose buffers were just freed and reused by the pool.
        let (_o, l) = run_full(&g, &d, &sp, &w, &other, &[17, 17, 17, 9]);
        drop(l);
        let (got, _) = run_full(&g, &d, &sp, &w, &a_host, &sizes);
        assert!(got.y == base.y && got.attn == base.attn && got.topk == base.topk, "chunks {sizes:?} differ from one-shot");
        eprintln!("chunks {sizes:?}: y, attn and top-k bit-identical to one-shot");
    }
}
