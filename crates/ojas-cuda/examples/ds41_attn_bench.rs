//! Speed of one `deepseek41` attention layer at the real dimensions (64 heads of 512, window 128,
//! top-512 selection, indexer 32 x 128, grouped output projection 8 x 1024), with random f16
//! weights and a synthetic compressed store, per layer kind, context length and chunk rows.
//!
//! ```text
//! cargo run --release -p ojas-cuda --example ds41_attn_bench -- [--kv f16|q8] [--ctx 4096,32768,131072] [--rows 1,16,4096] [--kinds window,full2,full1c,reuse,reindex]
//! ```
//! Prefill rows run as chunks of 512. Times are wall clock around device-synchronised stages (so
//! launch gaps are included), median of 3 after one warm-up. Needs an idle card for honest numbers.
use ojas_cpu::cpu_ds41_attn::{CompWeights, Dims, IndexWeights, LayerMode, LayerSpec, LayerWeights, RopeParams};
use ojas_cuda::deepseek41::attn::{self as a, Ds41AttnLayer, Ds41Opts, Source};
use ojas_core::{Device, KernelRuntime};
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
}

fn dims() -> Dims {
    Dims { d: 5120, n_head: 64, hd: 512, rope_dim: 64, q_rank: 1280, o_groups: 8, o_rank: 1024, window: 128, idx_heads: 32, idx_dim: 128, top_k: 512, rms_eps: 1e-6 }
}

fn weights(r: &mut Rng, d: &Dims, comp: bool, gate: bool, index: bool) -> LayerWeights {
    let per = d.n_head * d.hd / d.o_groups;
    let s = |fan: usize| 1.0 / (fan as f32).sqrt();
    LayerWeights {
        wq_a: r.v(d.q_rank * d.d, s(d.d)),
        q_norm: vec![1.0; d.q_rank],
        wq_b: r.v(d.n_head * d.hd * d.q_rank, s(d.q_rank)),
        wkv: r.v(d.hd * d.d, s(d.d)),
        kv_norm: vec![1.0; d.hd],
        sinks: r.v(d.n_head, 1.0),
        wo_a: r.v(d.o_groups * d.o_rank * per, s(per)),
        wo_b: r.v(d.d * d.o_groups * d.o_rank, s(d.o_groups * d.o_rank)),
        comp: comp.then(|| CompWeights {
            wkv: r.v(d.hd * d.d, s(d.d)),
            wgate: gate.then(|| r.v(d.hd * d.d, s(d.d))),
            norm: vec![1.0; d.hd],
            ik_w: r.v(d.idx_dim * d.hd, s(d.hd)),
            ik_norm: vec![1.0; d.idx_dim],
        }),
        index: index.then(|| IndexWeights { wq_b: r.v(d.idx_heads * d.idx_dim * d.q_rank, s(d.q_rank)), proj: r.v(d.idx_heads * d.d, s(d.d)) }),
    }
}

fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or(default.to_string())
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let mut g = CudaGpu::new(0)?;
    g.ensure_family(a::FAMILY)?;
    g.ensure_family(a::FAMILY_GEMM)?;
    let d = dims();
    let q8 = arg("--kv", "f16") == "q8";
    let ctxs = list(&arg("--ctx", "4096,32768,131072"));
    let rows_list = list(&arg("--rows", "1,16,4096"));
    let kinds = arg("--kinds", "window,full2,full1c,reuse,reindex");
    let opts = Ds41Opts { f16_weights: true, kv_q8: q8 };
    let max_ctx = *ctxs.iter().max().unwrap() + 4096;
    let yarn = RopeParams::yarn(160000.0, 16.0, 65536, 32.0, 1.0);
    let mut r = Rng(7);
    let mk = |g: &CudaGpu, mode, ratio, rope: RopeParams, cand, w: &LayerWeights, rows: usize| {
        Ds41AttnLayer::with_opts(g, &d, &LayerSpec { mode, ratio, rope, make_candidates: cand }, w, 512, rows, opts)
    };
    // layers: window (ratio 0), full2 (ratio 2 compressor+indexer), full1c (ratio 1, candidates),
    // reuse (reads full2), reindex (reads full1c)
    let want = |k: &str| kinds.split(',').any(|x| x == k);
    let mut window = if want("window") { Some(mk(&g, LayerMode::Window, 0, RopeParams::plain(10000.0), None, &weights(&mut r, &d, false, false, false), 0)?) } else { None };
    let mut full2 = if want("full2") || want("reuse") { Some(mk(&g, LayerMode::Full, 2, yarn.clone(), None, &weights(&mut r, &d, true, true, true), max_ctx / 2 + 8)?) } else { None };
    let mut full1 = if want("full1c") || want("reindex") { Some(mk(&g, LayerMode::Full, 1, yarn.clone(), Some((8, 2048)), &weights(&mut r, &d, true, false, true), max_ctx + 8)?) } else { None };
    let mut reuse = if want("reuse") { Some(mk(&g, LayerMode::Reuse, 2, yarn.clone(), None, &weights(&mut r, &d, false, false, false), 0)?) } else { None };
    let mut reindex = if want("reindex") { Some(mk(&g, LayerMode::Reindex, 1, yarn.clone(), None, &weights(&mut r, &d, false, false, true), 0)?) } else { None };
    println!("kv rows {} bytes; weights f16; chunk 512; ms are per layer for the whole `rows` column", window.as_ref().or(full2.as_ref()).unwrap().row_bytes());
    let x_host = r.v(512 * d.d, 1.0);
    let x = g.upload_bytes(unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, x_host.len() * 4) })?;
    for &ctx in &ctxs {
        if let Some(l) = full2.as_mut() { l.bench_fill(&g, ctx / 2, 1)?; }
        if let Some(l) = full1.as_mut() { l.bench_fill(&g, ctx, 2)?; }
        for l in [window.as_mut(), reuse.as_mut(), reindex.as_mut()].into_iter().flatten() { l.bench_fill(&g, 0, 3)?; }
        for &rows in &rows_list {
            let chunks: Vec<usize> = if rows <= 512 { vec![rows] } else { vec![512; rows / 512] };
            for kind in kinds.split(',') {
                let mut times = vec![];
                let mut stages_acc: Vec<(&'static str, f64)> = vec![];
                for rep in 0..4 {
                    let mut tot = 0.0;
                    let mut stg: Vec<(&'static str, f64)> = vec![];
                    // reset the compressed row counts of the writers
                    if let Some(l) = full2.as_mut() { l.bench_reset(ctx / 2); }
                    if let Some(l) = full1.as_mut() { l.bench_reset(ctx); }
                    let mut p0 = ctx;
                    for &n in &chunks {
                        match kind {
                            "window" => {
                                let l = window.as_mut().unwrap();
                                l.set_profile(true);
                                l.run_chunk(&g, &x, p0, n, None)?;
                                stg.extend(l.take_stage_ms());
                            }
                            "full2" => {
                                let l = full2.as_mut().unwrap();
                                l.set_profile(true);
                                l.run_chunk(&g, &x, p0, n, None)?;
                                stg.extend(l.take_stage_ms());
                            }
                            "full1c" => {
                                let l = full1.as_mut().unwrap();
                                l.set_profile(true);
                                l.run_chunk(&g, &x, p0, n, None)?;
                                stg.extend(l.take_stage_ms());
                            }
                            "reuse" => {
                                let f = full2.as_mut().unwrap();
                                let o = f.run_chunk(&g, &x, p0, n, None)?;
                                let (comp, ik) = f.stores().unwrap();
                                let l = reuse.as_mut().unwrap();
                                l.set_profile(true);
                                l.run_chunk(&g, &x, p0, n, Some(&Source { comp, ik, topk: o.topk.as_ref(), cand: None }))?;
                                stg.extend(l.take_stage_ms());
                            }
                            "reindex" => {
                                let f = full1.as_mut().unwrap();
                                let o = f.run_chunk(&g, &x, p0, n, None)?;
                                let (comp, ik) = f.stores().unwrap();
                                let l = reindex.as_mut().unwrap();
                                l.set_profile(true);
                                l.run_chunk(&g, &x, p0, n, Some(&Source { comp, ik, topk: None, cand: o.cand.as_ref().map(|c| (c, 8)) }))?;
                                stg.extend(l.take_stage_ms());
                            }
                            k => anyhow::bail!("unknown kind {k}"),
                        }
                        p0 += n;
                    }
                    for (_, ms) in &stg { tot += ms; }
                    if rep > 0 {
                        times.push(tot);
                        if stages_acc.is_empty() { stages_acc = stg.clone(); }
                        // merge stage sums of this rep (same names accumulate)
                        let mut sum: Vec<(&'static str, f64)> = vec![];
                        for (n, ms) in stg { match sum.iter_mut().find(|s| s.0 == n) { Some(s) => s.1 += ms, None => sum.push((n, ms)) } }
                        stages_acc = sum;
                    }
                }
                let ms = median(&mut times);
                let det: Vec<String> = stages_acc.iter().filter(|s| s.1 > 0.0).map(|(n, m)| format!("{n} {m:.2}")).collect();
                println!("{kind:<8} ctx {ctx:>6} rows {rows:>5}: {ms:>8.2} ms/layer   [{}]", det.join(", "));
            }
        }
    }
    Ok(())
}
