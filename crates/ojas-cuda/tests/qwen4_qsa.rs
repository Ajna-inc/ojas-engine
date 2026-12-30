//! The sparse attention mixer of the Qwen4 family (`ojas_cuda::qwen4::QsaLayer`, indexer and top-k included) on real
//! tensors of a file against the plain arithmetic in f64 on the CPU, at contexts of 3,000 and 9,000 cells whose
//! keys and values come from the layer's own projections of random hidden rows; the same bits for a row alone and
//! among others; its speed against its byte limit.
//! GPU-only, `OJAS_Q4_GGUF` the file's first part, `OJAS_Q4_LAYERS` ("3,7") the attention layers:
//! `cargo test --release -p ojas-cuda --test qwen4_qsa -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::PqAct;
use ojas_cuda::qwen4::{eager, QsaLayer, QsaScratch, QsaState, HC_D, QSA_BLOCKS, QSA_D, QSA_HKV, QSA_HQ, QSA_ID, QSA_IH, QSA_POOL};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::gguf::Gguf;

const EPS: f64 = 9.999999974752427e-07f32 as f64;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["qwen4", "pq", "pq_few", "pq_wide", "step"] { g.ensure_family(f).unwrap(); }
    g
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }
}

fn q80(g: &mut Gguf, name: &str) -> Vec<f32> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 8, "{name}");
    let mut v = Vec::with_capacity(b.len() / 34 * 32);
    for blk in b.chunks_exact(34) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        v.extend(blk[2..].iter().map(|q| d * (*q as i8) as f32));
    }
    v
}

fn bf16(g: &mut Gguf, name: &str) -> Vec<f32> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 30, "{name}");
    b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
}

fn f32s(g: &mut Gguf, name: &str) -> Vec<f64> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 0, "{name}");
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
}

fn mv(w: &[f32], x: &[f32], rows: usize) -> Vec<f64> {
    (0..rows).map(|r| w[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(w, x)| *w as f64 * *x as f64).sum()).collect()
}

fn rms(v: &mut [f64], gain: &[f64]) {
    let inv = 1. / (v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64 + EPS).sqrt();
    for (a, g) in v.iter_mut().zip(gain) { *a *= inv * g; }
}

fn rope(v: &mut [f64], pos: usize) {
    for i in 0..32 {
        let th = pos as f64 * 1e7f64.powf(-(i as f64) / 32.);
        let (s, c) = th.sin_cos();
        let (x0, x1) = (v[i], v[i + 32]);
        v[i] = x0 * c - x1 * s;
        v[i + 32] = x0 * s + x1 * c;
    }
}

struct Cpu { q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, o: Vec<f32>, iq: Vec<f32>, ik: Vec<f32>, qn: Vec<f64>, kn: Vec<f64>, iqn: Vec<f64>, ikn: Vec<f64> }

/// What a cell holds: its keys and values of the two heads, the indexer's raw key.
struct Cell { k: Vec<f64>, v: Vec<f64>, raw: Vec<f64> }

impl Cpu {
    fn load(g: &mut Gguf, l: usize) -> Cpu {
        let p = |s: &str| format!("blk.{l}.{s}");
        Cpu { q: q80(g, &p("attn_q.weight")), k: q80(g, &p("attn_k.weight")), v: q80(g, &p("attn_v.weight")), o: q80(g, &p("attn_output.weight")),
              iq: bf16(g, &p("indexer.q_proj.weight")), ik: bf16(g, &p("indexer.k_proj.weight")),
              qn: f32s(g, &p("attn_q_norm.weight")), kn: f32s(g, &p("attn_k_norm.weight")), iqn: f32s(g, &p("indexer.q_norm.weight")), ikn: f32s(g, &p("indexer.k_norm.weight")) }
    }

    fn cell(&self, x: &[f32], pos: usize) -> Cell {
        let (k, v) = (mv(&self.k, x, QSA_HKV * QSA_D), mv(&self.v, x, QSA_HKV * QSA_D));
        let mut kk = Vec::new();
        for h in 0..QSA_HKV {
            let mut t = k[h * QSA_D..(h + 1) * QSA_D].to_vec();
            rms(&mut t, &self.kn);
            rope(&mut t, pos);
            kk.extend(t);
        }
        Cell { k: kk, v, raw: mv(&self.ik, x, QSA_ID) }
    }

    fn cells(&self, xs: &[f32], n: usize) -> Vec<Cell> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(12);
        let mut out: Vec<Option<Cell>> = (0..n).map(|_| None).collect();
        std::thread::scope(|s| {
            for (t, part) in out.chunks_mut(n.div_ceil(threads)).enumerate() {
                let (per, me) = (n.div_ceil(threads), self);
                s.spawn(move || for (i, c) in part.iter_mut().enumerate() { let p = t * per + i; *c = Some(me.cell(&xs[p * HC_D..(p + 1) * HC_D], p)); });
            }
        });
        out.into_iter().map(|c| c.unwrap()).collect()
    }

    fn pooled(&self, cells: &[Cell], b: usize) -> Vec<f64> {
        let mut m: Vec<f64> = (0..QSA_ID).map(|i| (0..4).map(|c| cells[4 * b + c].raw[i]).sum::<f64>() / 4.).collect();
        rms(&mut m, &self.ikn);
        rope(&mut m, 4 * b);
        m
    }

    /// One row at `pos` (the cells up to it in `cells`): its block output, the blocks it takes and its scores.
    fn step(&self, x: &[f32], pos: usize, cells: &[Cell], pooled: &mut Vec<Option<Vec<f64>>>) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
        let sig = |v: f64| 1. / (1. + (-v).exp());
        let y = mv(&self.q, x, QSA_HQ * 2 * QSA_D);
        let nv = (pos + 1) / 4;
        // the indexer
        let iy = mv(&self.iq, x, QSA_IH * QSA_ID);
        let mut score = vec![0f64; nv];
        for h in 0..QSA_IH {
            let mut q = iy[h * QSA_ID..(h + 1) * QSA_ID].to_vec();
            rms(&mut q, &self.iqn);
            rope(&mut q, pos);
            for b in 0..nv {
                if pooled[b].is_none() { pooled[b] = Some(self.pooled(cells, b)); }
                let d: f64 = q.iter().zip(pooled[b].as_ref().unwrap()).map(|(a, b)| a * b).sum();
                score[b] += d.max(0.) / (QSA_ID as f64).sqrt();
            }
        }
        let mut order: Vec<usize> = (0..nv).collect();
        order.sort_by(|a, b| score[*b].total_cmp(&score[*a]).then(a.cmp(b)));
        let mut blocks: Vec<usize> = order[..nv.min(QSA_BLOCKS)].to_vec();
        blocks.sort();
        let mut sel: Vec<usize> = blocks.iter().flat_map(|b| (0..4).map(move |c| 4 * b + c)).collect();
        sel.extend(4 * nv..=pos);
        // the attention
        let mut att = vec![0f64; QSA_HQ * QSA_D];
        for h in 0..QSA_HQ {
            let g = h / (QSA_HQ / QSA_HKV);
            let mut q = y[h * 2 * QSA_D..h * 2 * QSA_D + QSA_D].to_vec();
            rms(&mut q, &self.qn);
            rope(&mut q, pos);
            let s: Vec<f64> = sel.iter().map(|c| q.iter().zip(&cells[*c].k[g * QSA_D..(g + 1) * QSA_D]).map(|(a, b)| a * b).sum::<f64>() / 16.).collect();
            let mx = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
            let l: f64 = e.iter().sum();
            for d in 0..QSA_D {
                let a: f64 = sel.iter().zip(&e).map(|(c, e)| e * cells[*c].v[g * QSA_D + d]).sum::<f64>() / l;
                att[h * QSA_D + d] = a * sig(y[h * 2 * QSA_D + QSA_D + d]);
            }
        }
        let out = (0..HC_D).map(|r| self.o[r * att.len()..(r + 1) * att.len()].iter().zip(&att).map(|(w, x)| *w as f64 * x).sum()).collect();
        (out, blocks, score)
    }
}

fn bytes(g: &CudaGpu, b: &CuBuf, off: usize, n: usize) -> Vec<u8> { let mut v = vec![0u8; n]; g.read_bytes(b, off, &mut v).unwrap(); v }
fn f32_of(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
fn u32_of(b: &[u8]) -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

fn rel(a: &[f32], b: &[f64]) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) { e += (*x as f64 - y).powi(2); n += y * y; }
    (e / n).sqrt()
}

fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }
fn layers() -> Vec<usize> { std::env::var("OJAS_Q4_LAYERS").unwrap_or("3,7".into()).split(',').map(|v| v.parse().unwrap()).collect() }

fn rows(n: usize, seed: u64) -> Vec<f32> { let mut r = rng(seed); (0..n * HC_D).map(|_| 0.8 * r()).collect() }

struct Rig { g: CudaGpu, act: PqAct, x: CuBuf, out: CuBuf }

impl Rig {
    fn new() -> Rig {
        let g = gpu();
        let act = PqAct::alloc(&g, 16 * HC_D).unwrap();
        let (x, out) = (g.alloc_bytes(4 * 16 * HC_D).unwrap(), g.alloc_bytes(4 * 16 * HC_D).unwrap());
        Rig { g, act, x, out }
    }

    /// `m` rows `xs` at `pos0` through the layer, as one launch each, their outputs in `self.out`.
    fn step(&mut self, l: &QsaLayer, st: &mut QsaState, sc: &QsaScratch, xs: &[f32], pos0: usize) {
        let m = xs.len() / HC_D;
        let g = &self.g;
        g.write_bytes(&mut self.x, 0, &xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let enc = g.begin();
        g.dispatch(&enc, "pq_quant2", &[(&self.x, 0), (&self.act.hi, 0), (&self.act.lo, 0), (&self.act.meta, 0)], &[xs.len() as u32], [(xs.len() / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1]).unwrap();
        g.submit(enc).unwrap();
        st.feed(g, pos0, m).unwrap();
        l.forward(sc, st, &self.act, (&self.x, 0), (&self.out, 0), m, &eager(g)).unwrap();
        g.sync().unwrap();
    }

    /// The cells `0 .. n` from the rows `xs`, in steps of sixteen.
    fn fill(&mut self, l: &QsaLayer, st: &mut QsaState, sc: &QsaScratch, xs: &[f32], n: usize) {
        let mut p = 0;
        while p < n {
            let m = (n - p).min(16);
            self.step(l, st, sc, &xs[p * HC_D..(p + m) * HC_D], p);
            p += m;
        }
    }
}

#[test]
#[ignore]
fn matches_the_cpu() {
    let mut rig = Rig::new();
    let mut f = open();
    for l in layers() {
        let cpu = Cpu::load(&mut f, l);
        let layer = QsaLayer::load(&rig.g, &mut f, l).unwrap();
        // 1,500: nothing to choose; 3,000 and 9,000: the indexer's top 512 of 750 and 2,250 blocks; odd starts for the tails
        for (ctx, m) in [(1500usize, 3usize), (3000, 1), (3003, 5), (9000, 1), (9001, 16)] {
            let cap = (ctx + 16).next_multiple_of(64);
            let xs = rows(ctx + m, 100 + l as u64);
            let t = std::time::Instant::now();
            let cells = cpu.cells(&xs, ctx + m);
            let cpu_s = t.elapsed().as_secs_f64();
            let mut st = QsaState::alloc(&rig.g, cap).unwrap();
            let sc = QsaScratch::alloc(&rig.g, 16, cap).unwrap();
            rig.fill(&layer, &mut st, &sc, &xs, ctx);
            rig.step(&layer, &mut st, &sc, &xs[ctx * HC_D..], ctx);
            let got = f32_of(&bytes(&rig.g, &rig.out, 0, 4 * m * HC_D));
            let (cnt, sel) = (u32_of(&bytes(&rig.g, &sc.cnt, 0, 4 * m)), u32_of(&bytes(&rig.g, &sc.sel, 0, 4 * m * QSA_BLOCKS)));
            let mut pooled: Vec<Option<Vec<f64>>> = vec![None; (ctx + m) / 4];
            for t in 0..m {
                let pos = ctx + t;
                let (want, blocks, score) = cpu.step(&xs[pos * HC_D..(pos + 1) * HC_D], pos, &cells, &mut pooled);
                let e = rel(&got[t * HC_D..(t + 1) * HC_D], &want);
                let mine: Vec<usize> = sel[t * QSA_BLOCKS..t * QSA_BLOCKS + cnt[t] as usize].iter().map(|v| *v as usize).collect();
                let diff: Vec<usize> = mine.iter().filter(|b| !blocks.contains(b)).cloned().collect();
                // a block taken by one and not the other must sit at the 512th place's score
                let edge = if blocks.len() == QSA_BLOCKS { let mut s: Vec<f64> = score.clone(); s.sort_by(|a, b| b.total_cmp(a)); s[QSA_BLOCKS - 1] } else { 0. };
                let worst = diff.iter().map(|b| (score[*b] - edge).abs() / edge.max(1e-30)).fold(0., f64::max);
                println!("layer {l} ctx {ctx} row {t}: error of the output {e:.1e}; blocks {} of {} chosen, {} different (worst {worst:.1e} off the edge) (cpu cells {cpu_s:.1}s)", mine.len(), score.len(), diff.len());
                assert!(mine.windows(2).all(|w| w[0] < w[1]), "ascending");
                assert!(mine.len() == blocks.len() && worst < 1e-4, "layer {l} ctx {ctx} row {t}: blocks");
                assert!(e < 5e-3, "layer {l} ctx {ctx} row {t}: output");
            }
        }
    }
}

/// The select alone, on scores with many equal ones: the 512 highest, ties to the lowest index, ascending.
#[test]
#[ignore]
fn select_takes_the_lowest_of_equal_scores() {
    let g = gpu();
    let cap = 16384usize;
    let stride = cap / QSA_POOL;
    let mut st = QsaState::alloc(&g, cap).unwrap();
    let sc = QsaScratch::alloc(&g, 16, cap).unwrap();
    let mut r = rng(5);
    // (a pattern of scores, the position of the first row)
    let patterns: [(&str, Box<dyn Fn(usize, &mut dyn FnMut() -> f32) -> f32>); 5] = [
        ("eight levels", Box::new(|_, r| ((r() * 4. + 4.) as u32) as f32 * 0.25)),
        ("all equal", Box::new(|_, _| 1.5)),
        ("mostly zero", Box::new(|_, r| { let v = r(); if v < 0.7 { 0. } else { v } })),
        ("distinct", Box::new(|_, r| (r() + 1.) * 3.0)),
        ("ramps", Box::new(|i, _| (i % 700) as f32 * 0.01)),
    ];
    for (name, f) in patterns.iter() {
        for pos0 in [2200usize, 3003, 9000, 16000] {
            let m = 3;
            let mut host = vec![0f32; m * stride];
            for row in 0..m { for b in 0..(pos0 + row + 1) / 4 { host[row * stride + b] = f(b, &mut r); } }
            let mut buf = g.alloc_bytes(4 * m * stride).unwrap();
            g.write_bytes(&mut buf, 0, &host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            st.feed(&g, pos0, m).unwrap();
            let enc = g.begin();
            g.dispatch(&enc, "q4a_select", &[(&buf, 0), (&sc.sel, 0), (&sc.cnt, 0), (st.ctl(), 0)], &[stride as u32], [m as u32, 1, 1], [1024, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            g.sync().unwrap();
            let (cnt, sel) = (u32_of(&bytes(&g, &sc.cnt, 0, 4 * m)), u32_of(&bytes(&g, &sc.sel, 0, 4 * m * QSA_BLOCKS)));
            for row in 0..m {
                let nv = (pos0 + row + 1) / 4;
                let mut order: Vec<usize> = (0..nv).collect();
                order.sort_by(|a, b| host[row * stride + *b].total_cmp(&host[row * stride + *a]).then(a.cmp(b)));
                let mut want: Vec<u32> = order[..nv.min(QSA_BLOCKS)].iter().map(|v| *v as u32).collect();
                want.sort();
                assert_eq!(cnt[row] as usize, want.len(), "{name} at {pos0}, row {row}: count");
                assert_eq!(&sel[row * QSA_BLOCKS..row * QSA_BLOCKS + want.len()], &want[..], "{name} at {pos0}, row {row}");
            }
            println!("{name:12} at {pos0:5}: {m} rows, the lowest blocks of equal scores, ascending");
        }
    }
}

/// What a step leaves in the caches at the cells `from .. to` (and the pooled keys that end there).
fn held(g: &CudaGpu, st: &QsaState, from: usize, to: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for h in 0..QSA_HKV {
        v.extend(bytes(g, &st.kc, 2 * (h * st.cap + from) * QSA_D, 2 * (to - from) * QSA_D));
        v.extend(bytes(g, &st.vc, 2 * (h * st.cap + from) * QSA_D, 2 * (to - from) * QSA_D));
    }
    v.extend(bytes(g, &st.rawk, 4 * from * QSA_ID, 4 * (to - from) * QSA_ID));
    v.extend(bytes(g, &st.pool, 4 * (from / 4) * QSA_ID, 4 * (to / 4 - from / 4) * QSA_ID));
    v
}

#[test]
#[ignore]
fn rows_together_keep_their_bits() {
    let mut rig = Rig::new();
    let mut f = open();
    for l in layers() {
        let layer = QsaLayer::load(&rig.g, &mut f, l).unwrap();
        for ctx in [1000usize, 3000, 3003, 9002] {
            let cap = (ctx + 32).next_multiple_of(64);
            let xs = rows(ctx + 16, 300 + l as u64);
            let sc = QsaScratch::alloc(&rig.g, 16, cap).unwrap();
            // one row at a time
            let mut st = QsaState::alloc(&rig.g, cap).unwrap();
            rig.fill(&layer, &mut st, &sc, &xs, ctx);
            let mut seq = Vec::new();
            for t in 0..16 {
                rig.step(&layer, &mut st, &sc, &xs[(ctx + t) * HC_D..(ctx + t + 1) * HC_D], ctx + t);
                seq.extend(bytes(&rig.g, &rig.out, 0, 4 * HC_D));
            }
            for m in [1usize, 2, 8, 16] {
                let mut st2 = QsaState::alloc(&rig.g, cap).unwrap();
                rig.fill(&layer, &mut st2, &sc, &xs, ctx);
                rig.step(&layer, &mut st2, &sc, &xs[ctx * HC_D..(ctx + m) * HC_D], ctx);
                assert_eq!(bytes(&rig.g, &rig.out, 0, 4 * m * HC_D), seq[..4 * m * HC_D], "layer {l} ctx {ctx}: outputs of {m} rows");
                // what the rows left in the caches is what the single rows left
                assert!(held(&rig.g, &st2, ctx, ctx + m) == held(&rig.g, &st, ctx, ctx + m), "layer {l} ctx {ctx}: caches after {m} rows");
            }
            println!("layer {l} ctx {ctx}: bits equal at 1, 2, 8 and 16 rows");
        }
    }
}

/// Ten layers (the layers given over their own states), a step of `m` rows at the context's end, recorded.
#[test]
#[ignore]
fn speed() {
    let mut rig = Rig::new();
    let mut f = open();
    let ls = layers();
    let layers: Vec<QsaLayer> = ls.iter().map(|l| QsaLayer::load(&rig.g, &mut f, *l).unwrap()).collect();
    let mb: f64 = layers.iter().map(|l| l.bytes() as f64).sum::<f64>() / layers.len() as f64;
    let ctxs: Vec<usize> = std::env::var("OJAS_Q4_CTX").unwrap_or("1024,8192,32768".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let ms: Vec<usize> = std::env::var("OJAS_Q4_ROWS").unwrap_or("1".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let gbs: f64 = std::env::var("OJAS_Q4_GBS").unwrap_or("1008".into()).parse().unwrap();
    for ctx in ctxs {
        let cap = (ctx + 16).next_multiple_of(64);
        let sc = QsaScratch::alloc(&rig.g, 16, cap).unwrap();
        let xs = rows(ctx + 16, 77);
        // one state is made, the others are copies, so each layer's keys and values are its own bytes
        let mut first = QsaState::alloc(&rig.g, cap).unwrap();
        rig.fill(&layers[0], &mut first, &sc, &xs, ctx);
        let (kc, vc, rk, pl) = (bytes(&rig.g, &first.kc, 0, first.kc.len()), bytes(&rig.g, &first.vc, 0, first.vc.len()), bytes(&rig.g, &first.rawk, 0, first.rawk.len()), bytes(&rig.g, &first.pool, 0, first.pool.len()));
        let mut states: Vec<QsaState> = Vec::new();
        for _ in 0..10 {
            let mut s = QsaState::alloc(&rig.g, cap).unwrap();
            let (mut a, mut b, mut c, mut d) = (rig.g.alloc_bytes(1).unwrap(), rig.g.alloc_bytes(1).unwrap(), rig.g.alloc_bytes(1).unwrap(), rig.g.alloc_bytes(1).unwrap());
            std::mem::swap(&mut a, &mut s.kc); std::mem::swap(&mut b, &mut s.vc); std::mem::swap(&mut c, &mut s.rawk); std::mem::swap(&mut d, &mut s.pool);
            rig.g.write_bytes(&mut a, 0, &kc).unwrap(); rig.g.write_bytes(&mut b, 0, &vc).unwrap(); rig.g.write_bytes(&mut c, 0, &rk).unwrap(); rig.g.write_bytes(&mut d, 0, &pl).unwrap();
            s.kc = a; s.vc = b; s.rawk = c; s.pool = d;
            states.push(s);
        }
        for &m in &ms {
            for s in states.iter_mut() { s.feed(&rig.g, ctx, m).unwrap(); }
            let xm = &xs[ctx * HC_D..(ctx + m) * HC_D];
            rig.g.write_bytes(&mut rig.x, 0, &xm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let enc = rig.g.begin();
            rig.g.dispatch(&enc, "pq_quant2", &[(&rig.x, 0), (&rig.act.hi, 0), (&rig.act.lo, 0), (&rig.act.meta, 0)], &[xm.len() as u32], [(xm.len() / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1]).unwrap();
            rig.g.submit(enc).unwrap();
            let g = &rig.g;
            let rec = g.capture(&mut |enc| {
                let launch = |n: &str, b: &[(&CuBuf, u64)], v: &[u32], gr: [u32; 3], bl: [u32; 3]| g.dispatch(enc, n, b, v, gr, bl);
                for i in 0..10 { layers[i % layers.len()].forward(&sc, &states[i], &rig.act, (&rig.x, 0), (&rig.out, 0), m, &launch)?; }
                Ok(())
            }).unwrap().expect("a recording");
            let mut t: Vec<f64> = (0..100).map(|_| { let t = std::time::Instant::now(); g.replay(&rec).unwrap(); g.sync().unwrap(); t.elapsed().as_secs_f64() * 1e6 / 10. }).collect();
            t.sort_by(f64::total_cmp);
            // bytes of a layer: its weights, the selected cells' keys and values, the pooled keys that are scanned
            let cells = (4 * (((ctx + 1) / 4).min(QSA_BLOCKS)) + (ctx + 1) % 4) as f64;
            let kv = cells * (2 * QSA_HKV * QSA_D * 2) as f64 * m.min(1) as f64;
            let pool = ((ctx + 1) / QSA_POOL) as f64 * (QSA_ID * 4) as f64 * if (ctx + 1) / 4 > QSA_BLOCKS { 1. } else { 0. };
            let limit = (mb + kv + pool) / (gbs * 1e3);
            println!("ctx {ctx:6} {m:2} rows: {:.1} us a layer (best {:.1}); bytes {:.1} MB ({:.1} weights, {:.1} kv, {:.1} pooled keys) = {:.1} us at {gbs} GB/s", t[t.len() / 2], t[0], (mb + kv + pool) / 1e6, mb / 1e6, kv / 1e6, pool / 1e6, limit);
            // each kernel alone, over the data the whole layer left (OJAS_Q4_PARTS=1): what it adds to a layer
            if std::env::var("OJAS_Q4_PARTS").is_ok() {
                let names = ["pq_line_q80", "pq_few_q80", "pq_wide16_q80", "q4a_idx", "q4a_prep", "q4a_score", "q4a_select", "q4a_attn", "q4a_merge"];
                for name in names {
                    let rec = g.capture(&mut |enc| {
                        let launch = |n: &str, b: &[(&CuBuf, u64)], v: &[u32], gr: [u32; 3], bl: [u32; 3]| if n == name { g.dispatch(enc, n, b, v, gr, bl) } else { Ok(()) };
                        for i in 0..10 { layers[i % layers.len()].forward(&sc, &states[i], &rig.act, (&rig.x, 0), (&rig.out, 0), m, &launch)?; }
                        Ok(())
                    }).unwrap();
                    let Some(rec) = rec else { continue };
                    let mut t: Vec<f64> = (0..50).map(|_| { let t = std::time::Instant::now(); g.replay(&rec).unwrap(); g.sync().unwrap(); t.elapsed().as_secs_f64() * 1e6 / 10. }).collect();
                    t.sort_by(f64::total_cmp);
                    println!("    {name:14} {:.1} us a layer (both products when it is a product)", t[t.len() / 2]);
                }
            }
        }
    }
}
