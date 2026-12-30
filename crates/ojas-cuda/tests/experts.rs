//! The routed-expert layer (`ojas_cuda::experts`) against the same arithmetic in f64 on the CPU, for
//! every weight format and row count; the same bits for a row alone and among others; its speed.
//! GPU-only: `cargo test --release -p ojas-cuda --test experts -- --ignored --nocapture --test-threads=1`
//! `real_layers` needs `OJAS_EXPERTS_GGUF` (a file with such layers), and takes `OJAS_EXPERTS_LAYERS` ("0,20").
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::experts::{ExpertCfg, ExpertLayer, ExpertScratch, Glu, PromptActs, Router, PROMPT_ROWS};
use ojas_cuda::pq::{PqFmt, PqGroup};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::{gguf::Gguf, synth};

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("experts").unwrap();
    g.ensure_family("experts_prompt").unwrap();
    g
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }
}

/// Rows whose 32-blocks differ in size, small enough for the synthetic weights' large values.
fn acts(n: usize, seed: u64, size: f32) -> Vec<f32> {
    let mut r = rng(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n { let g = size * 10f32.powf(r()); for _ in 0..32 { out.push(g * r()); } }
    out
}

fn hf(b: &[u8]) -> f64 { half::f16::from_le_bytes([b[0], b[1]]).to_f64() }

/// One block of a format as plain values, straight from the layout of the file.
fn block_values(ty: u32, b: &[u8]) -> Vec<f64> {
    const KV: [f64; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
    let six = |j: usize| -> (f64, f64) {
        let s = &b[4..16];
        if j < 4 { ((s[j] & 63) as f64, (s[4 + j] & 63) as f64) }
        else { (((s[4 + j] & 15) | (s[j - 4] >> 6) << 4) as f64, ((s[4 + j] >> 4) | (s[j] >> 6) << 4) as f64) }
    };
    match ty {
        8 => (0..32).map(|i| hf(b) * (b[2 + i] as i8) as f64).collect(),
        20 => (0..32).map(|i| hf(b) * KV[((b[2 + i % 16] >> (4 * (i / 16))) & 15) as usize]).collect(),
        12 | 13 => (0..256).map(|e| {
            let (s, m) = six(e / 32);
            let qs = if ty == 12 { &b[16..] } else { &b[48..] };
            let mut q = (qs[32 * (e / 64) + e % 32] >> (4 * (e % 64 / 32))) & 15;
            if ty == 13 { q |= ((b[16 + e % 32] >> (2 * (e / 64) + e % 64 / 32)) & 1) << 4; }
            hf(b) * s * q as f64 - hf(&b[2..]) * m
        }).collect(),
        14 => (0..256).map(|e| {
            let (h, r) = (e / 128, e % 128);
            let q = ((b[64 * h + r % 64] >> (4 * (r / 64))) & 15) | ((b[128 + 32 * h + r % 32] >> (2 * (r / 32))) & 3) << 4;
            hf(&b[208..]) * (b[192 + e / 16] as i8) as f64 * (q as f64 - 32.)
        }).collect(),
        23 => (0..256).map(|e| {
            let (ib, j, sh) = (e / 32, e % 32, u16::from_le_bytes([b[2], b[3]]));
            let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) as i32 | (((sh >> (2 * ib)) & 3) as i32) << 4;
            hf(b) * (ls - 32) as f64 * KV[((b[8 + 16 * ib + j % 16] >> (4 * (j / 16))) & 15) as usize]
        }).collect(),
        _ => panic!("type {ty}"),
    }
}

/// The nearest of `grid` (ascending), ties to the even place in it: what rounding a float's code does.
fn nearest(grid: &[f64], v: f64) -> f64 {
    let i = grid.partition_point(|g| *g < v).min(grid.len() - 1);
    if i == 0 { return grid[0]; }
    let (lo, hi) = (v - grid[i - 1], grid[i] - v);
    if lo < hi || (lo == hi && (i - 1) % 2 == 0) { grid[i - 1] } else { grid[i] }
}

/// A row as 4-bit floats: codes E2M1, a scale UE4M3 for sixteen values, a factor that takes the
/// row's largest value to 6 * 448. From the definitions of the formats, not from the kernel.
fn round4(row: &[f64]) -> Vec<f64> {
    let codes = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let scales: Vec<f64> = (0..127).map(|c| { let (e, m) = (c >> 3, (c & 7) as f64); if e == 0 { m / 512. } else { (1. + m / 8.) * 2f64.powi(e - 7) } }).collect();
    let gs = row.iter().fold(0f64, |a, v| a.max(v.abs())) / (6. * 448.);
    row.chunks(16).flat_map(|b| {
        let s = nearest(&scales, b.iter().fold(0f64, |a, v| a.max(v.abs())) / gs / 6.);
        b.iter().map(move |v| if s > 0. { nearest(&codes, v.abs() / gs / s) * v.signum() * s * gs } else { 0. }).collect::<Vec<_>>()
    }).collect()
}

/// A tensor as the file holds it.
struct Raw { ty: u32, k: usize, b: Vec<u8> }
impl Raw {
    fn synth(ty: u32, k: usize, rows: usize, skip: usize) -> Raw {
        let (bb, be) = synth::block_shape(ty).unwrap();
        Raw { ty, k, b: synth::blocks(ty, rows * k / be + skip).split_off(skip * bb) }
    }
    /// rows[from..from + n] . x
    fn mul(&self, from: usize, n: usize, x: &[f64]) -> Vec<f64> {
        let (bb, be) = synth::block_shape(self.ty).unwrap();
        let rb = self.k / be * bb;
        (from..from + n).map(|r| {
            self.b[r * rb..(r + 1) * rb].chunks_exact(bb).zip(x.chunks_exact(be))
                .map(|(b, x)| block_values(self.ty, b).iter().zip(x).map(|(w, x)| w * x).sum::<f64>()).sum()
        }).collect()
    }
    fn group(&self, g: &CudaGpu) -> PqGroup { PqGroup::from_blocks(g, PqFmt::of(self.ty).unwrap(), &[(self.ty, self.b.clone())], self.k, 0).unwrap() }
}

struct Model { cfg: ExpertCfg, router: Vec<f32>, bias: Option<Vec<f32>>, routed: [Raw; 3], shared: Option<[Raw; 3]>, gate: Option<Vec<f32>> }

impl Model {
    fn synth(cfg: ExpertCfg, types: (u32, u32, u32), bias: bool, gate: bool) -> Model {
        let mut r = rng(77);
        let (d, e) = (cfg.d, cfg.experts);
        let glu = |gu, dn, ffn: usize, n: usize| [Raw::synth(gu, d, ffn * n, 0), Raw::synth(gu, d, ffn * n, 5), Raw::synth(dn, ffn, d * n, 3)];
        Model {
            router: (0..d * e).map(|_| 300. * r()).collect(),
            bias: bias.then(|| (0..e).map(|_| 0.3 * r()).collect()),
            routed: glu(types.0, types.1, cfg.ffn, e),
            shared: (cfg.ffn_shared > 0).then(|| glu(types.2, types.2, cfg.ffn_shared, 1)),
            gate: gate.then(|| (0..d).map(|_| 300. * r()).collect()),
            cfg,
        }
    }
    fn layer(&self, g: &CudaGpu) -> ExpertLayer {
        let glu = |r: &[Raw; 3]| Glu { gate: r[0].group(g), up: r[1].group(g), down: r[2].group(g) };
        ExpertLayer::new(g, self.cfg.clone(), &self.router, self.bias.as_deref(), glu(&self.routed), self.shared.as_ref().map(glu), self.gate.as_deref()).unwrap()
    }
    /// The plain arithmetic: chosen experts, their weights (the shared one's last), the result.
    fn cpu(&self, x: &[f32]) -> (Vec<usize>, Vec<f64>, Vec<f64>) { self.cpu_with(x, false) }
    /// `four`: with the inputs of the products rounded to 4-bit floats ([`round4`]).
    fn cpu_with(&self, x: &[f32], four: bool) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
        let c = &self.cfg;
        let x: Vec<f64> = x.iter().map(|v| *v as f64).collect();
        let dot = |w: &[f32]| w.iter().zip(&x).map(|(a, b)| *a as f64 * b).sum::<f64>();
        let l: Vec<f64> = self.router.chunks_exact(c.d).map(dot).collect();
        let p: Vec<f64> = match c.router {
            Router::Sigmoid => l.iter().map(|v| 1. / (1. + (-v).exp())).collect(),
            Router::Softmax => { let s: f64 = l.iter().map(|v| v.exp()).sum(); l.iter().map(|v| v.exp() / s).collect() }
        };
        let key = |e: usize| (if c.router == Router::Sigmoid { p[e] } else { l[e] }) + self.bias.as_ref().map_or(0., |b| b[e] as f64);
        let mut ids: Vec<usize> = (0..c.experts).collect();
        ids.sort_by(|a, b| key(*b).total_cmp(&key(*a)).then(a.cmp(b)));
        ids.truncate(c.used);
        let sum: f64 = if c.norm { ids.iter().map(|e| p[*e]).sum() } else { 1. };
        let mut w: Vec<f64> = ids.iter().map(|e| p[*e] / sum * c.scale as f64).collect();
        w.push(self.gate.as_ref().map_or(1., |g| 1. / (1. + (-dot(g)).exp())));
        let mut y = vec![0f64; c.d];
        let x = if four { round4(&x) } else { x };
        let mut add = |r: &[Raw; 3], ffn: usize, e: usize, f: f64| {
            let a: Vec<f64> = r[0].mul(e * ffn, ffn, &x).iter().zip(r[1].mul(e * ffn, ffn, &x)).map(|(g, u)| g / (1. + (-g).exp()) * u).collect();
            let a = if four { round4(&a) } else { a };
            for (o, v) in y.iter_mut().zip(r[2].mul(e * c.d, c.d, &a)) { *o += f * v; }
        };
        for (e, f) in ids.iter().zip(&w) { add(&self.routed, c.ffn, *e, *f); }
        if let Some(s) = &self.shared { add(s, c.ffn_shared, 0, w[c.used]); }
        (ids, w, y)
    }
}

fn run(g: &CudaGpu, l: &ExpertLayer, s: &ExpertScratch, x: &CuBuf, y: &CuBuf, m: usize, accum: bool) {
    l.forward(s, (x, 0), (y, 0), m, accum, &|name, b, v, gr, bl| {
        let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc) }).unwrap();
}

/// The rows of `x` in launches of `m`: results, chosen experts, weights.
fn by(g: &CudaGpu, l: &ExpertLayer, s: &ExpertScratch, x: &[f32], m: usize, accum: bool) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let (d, k) = (l.cfg.d, l.cfg.used);
    let (mut out, mut ids, mut wgt) = (Vec::new(), Vec::new(), Vec::new());
    for part in x.chunks(m * d) {
        let n = part.len() / d;
        let (xd, yd) = (g.upload(part), g.upload(&vec![0.25f32; (n + 1) * d]));
        run(g, l, s, &xd, &yd, n, accum);
        let (mut y, mut i, mut w) = (vec![0f32; (n + 1) * d], vec![0u8; 4 * n * k], vec![0f32; n * (k + 1)]);
        g.read(&yd, &mut y);
        assert!(y[n * d..].iter().all(|v| *v == 0.25), "wrote past its rows");
        g.read_bytes(&s.ids, 0, &mut i).unwrap();
        g.read(&s.weights, &mut w);
        out.extend_from_slice(&y[..n * d]);
        ids.extend(i.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
        wgt.extend(w);
    }
    (out, ids, wgt)
}

/// Worst relative error of the rows checked, over |y| of the row.
fn check(md: &Model, x: &[f32], got: &(Vec<f32>, Vec<u32>, Vec<f32>), rows: &[usize], what: &str) -> f64 {
    let (d, k) = (md.cfg.d, md.cfg.used);
    let errs: Vec<f64> = std::thread::scope(|s| {
        let hs: Vec<_> = rows.iter().map(|&r| s.spawn(move || {
            let (ids, w, y) = md.cpu(&x[r * d..(r + 1) * d]);
            assert_eq!(got.1[r * k..(r + 1) * k].iter().map(|v| *v as usize).collect::<Vec<_>>(), ids, "{what}: experts of row {r}");
            for (a, b) in got.2[r * (k + 1)..].iter().zip(&w) { assert!((*a as f64 - b).abs() <= 1e-5 * b.abs().max(1e-3), "{what}: weight {a} not {b}"); }
            let (mut e2, mut n2) = (0f64, 0f64);
            for (a, b) in got.0[r * d..].iter().zip(&y) { e2 += (*a as f64 - b).powi(2); n2 += b * b; }
            assert!(n2 > 0.);
            (e2 / n2).sqrt()
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    errs.into_iter().fold(0., f64::max)
}

fn same(a: &[f32], b: &[f32]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) }

fn cfg(d: usize, experts: usize, used: usize, ffn: usize, ffn_shared: usize) -> ExpertCfg {
    ExpertCfg { d, experts, used, ffn, ffn_shared, router: Router::Softmax, norm: true, scale: 1.0 }
}

#[test]
#[ignore]
fn matches_the_cpu_and_keeps_its_bits() {
    let g = gpu();
    let sig = |c: ExpertCfg, norm, scale| ExpertCfg { router: Router::Sigmoid, norm, scale, ..c };
    let cases: Vec<(ExpertCfg, (u32, u32, u32), bool, bool)> = vec![
        // (gate and up, down, shared), router bias, gate of the shared expert
        (cfg(512, 128, 8, 512, 512), (12, 13, 8), false, true),
        (cfg(512, 256, 8, 512, 512), (13, 14, 13), false, true),
        (cfg(512, 256, 8, 512, 512), (23, 13, 8), false, true),
        (cfg(768, 128, 10, 256, 0), (12, 14, 8), false, false),
        (sig(cfg(512, 512, 16, 256, 512), true, 2.5), (14, 23, 12), true, false),
        (sig(cfg(256, 200, 8, 768, 256), false, 1.0), (20, 8, 20), true, true),
        (ExpertCfg { norm: false, ..cfg(512, 130, 10, 1024, 1536) }, (8, 12, 23), false, true),
        (cfg(512, 8, 8, 512, 0), (13, 20, 8), false, false),
        (cfg(2048, 129, 8, 512, 512), (12, 13, 8), false, true),
    ];
    for (c, types, bias, gate) in cases {
        let what = format!("{c:?} {types:?}");
        let md = Model::synth(c.clone(), types, bias, gate);
        let l = md.layer(&g);
        let rows = 1100;
        let s = ExpertScratch::alloc(&g, &c, rows).unwrap();
        let x = acts(rows * c.d, 5, 1e-4);
        for accum in [false, true] {
            let one = by(&g, &l, &s, &x, 1, accum);
            if !accum { let e = check(&md, &x, &one, &[0, 1, 77, 149, 1099], &what); println!("{types:?}: error {e:.1e}"); assert!(e < 1e-4, "{what}: {e}"); }
            for m in [2, 5, 8, 16, 33, 64, 150, 1024, 1100] {
                let many = by(&g, &l, &s, &x, m, accum);
                assert_eq!(many.1, one.1, "{what}: experts at {m} rows");
                assert!(same(&many.2, &one.2), "{what}: weights at {m} rows");
                assert!(same(&many.0, &one.0), "{what}: bits at {m} rows, accum {accum}");
            }
        }
    }
}

#[test]
#[ignore]
fn all_rows_on_the_same_experts() {
    let g = gpu();
    let c = cfg(512, 256, 8, 512, 512);
    let md = Model::synth(c.clone(), (12, 13, 8), false, true);
    let l = md.layer(&g);
    let s = ExpertScratch::alloc(&g, &c, 1100).unwrap();
    let row = acts(c.d, 9, 1e-4);
    let x: Vec<f32> = (0..1100).flat_map(|_| row.clone()).collect();
    let one = by(&g, &l, &s, &row, 1, false);
    for m in [3, 16, 512, 1100] {
        let many = by(&g, &l, &s, &x, m, false);
        for r in many.0.chunks(c.d) { assert!(same(r, &one.0), "{m} rows"); }
    }
}

/// Bytes of weights that one row reads: the router, its experts, the shared one.
fn row_bytes(c: &ExpertCfg, t: (u32, u32, u32)) -> f64 {
    let w = |ty, n: usize| { let (b, e) = synth::block_shape(ty).unwrap(); (n * b / e) as f64 };
    let (d, f, s) = (c.d, c.ffn * c.used, c.ffn_shared);
    4. * (d * (c.experts + 1)) as f64 + w(t.0, 2 * d * f) + w(t.1, d * f) + if s > 0 { w(t.2, 3 * d * s) } else { 0. }
}

fn go(l: &ExpertLayer, fast: bool, s: &ExpertScratch, x: (&CuBuf, u64), y: &CuBuf, m: usize, launch: &ojas_cuda::experts::Launch) -> anyhow::Result<()> {
    if fast { l.forward_prompt(s, x, (y, 0), m, false, PromptActs::from_env(m), launch) } else { l.forward(s, x, (y, 0), m, false, launch) }
}

/// The time of each launch of a layer on its own, the least of twenty.
fn alone(g: &CudaGpu, l: &ExpertLayer, fast: bool, s: &ExpertScratch, m: usize, x: &CuBuf, y: &CuBuf) -> String {
    let parts = std::cell::RefCell::new(Vec::<(String, f64)>::new());
    for _ in 0..20 {
        go(l, fast, s, (x, 0), y, m, &|name, b, v, gr, bl| {
            let a = g.record_event()?;
            let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc)?;
            let e = g.record_event()?;
            g.sync()?;
            let ms = g.elapsed_ms(&a, &e)? * 1e3;
            let mut p = parts.borrow_mut();
            match p.iter_mut().find(|q| q.0 == name) { Some(q) => q.1 = q.1.min(ms), None => p.push((name.to_string(), ms)) }
            Ok(())
        }).unwrap();
    }
    let p = parts.borrow();
    p.iter().map(|(n, t)| format!("{n} {t:.1}")).collect::<Vec<_>>().join(", ")
}

/// Forty layers' worth of launches, queued without waiting between them and as one recorded step.
fn time(g: &CudaGpu, l: &ExpertLayer, s: &ExpertScratch, m: usize, x: &CuBuf, y: &CuBuf, types: (u32, u32, u32)) {
    const LAYERS: usize = 40;
    let queue = |enc: &<CudaGpu as Device>::Enc| -> anyhow::Result<()> {
        for _ in 0..LAYERS { l.forward(s, (x, 0), (y, 0), m, false, &|name, b, v, gr, bl| g.dispatch(enc, name, b, v, gr, bl))?; }
        Ok(())
    };
    let best = |f: &mut dyn FnMut()| {
        f();
        (0..if m > 64 { 4 } else { 40 }).map(|_| { let t = std::time::Instant::now(); f(); t.elapsed().as_secs_f64() * 1e6 / LAYERS as f64 }).fold(f64::MAX, f64::min)
    };
    let queued = best(&mut || { let enc = g.begin(); queue(&enc).unwrap(); g.submit(enc).unwrap(); g.sync().unwrap(); });
    let rec = g.capture(&mut |enc| queue(enc)).unwrap().expect("a recording");
    let recorded = best(&mut || { g.replay(&rec).unwrap(); g.sync().unwrap(); });
    let parts = alone(g, l, false, s, m, x, y);
    // the card's memory rate in GB/s, for the share of it that one row reaches
    let limit = std::env::var("OJAS_EXPERTS_GBS").ok().filter(|_| m == 1).map(|v| row_bytes(&l.cfg, types) / 1e3 / v.parse::<f64>().unwrap());
    let share = limit.map_or(String::new(), |t| format!(", {:.0}% of the memory's {t:.1} us", 100. * t / recorded));
    println!("{m:5} rows: {queued:7.1} us a layer queued, {recorded:7.1} recorded{share}  (alone: {parts})");
}

#[test]
#[ignore]
fn speed() {
    let g = gpu();
    let c = cfg(2048, 256, 8, 512, 512);
    let rows = 2048;
    let s = ExpertScratch::alloc(&g, &c, rows).unwrap();
    let x = g.upload(&acts(rows * c.d, 5, 1e-4));
    let y = g.upload(&vec![0f32; rows * c.d]);
    // `OJAS_EXPERTS_ROWS` ("1,16") for some row counts only, `OJAS_EXPERTS_TYPE` for one mix of formats
    let env = |n: &str, all: &str| -> Vec<usize> { std::env::var(n).unwrap_or(all.into()).split(',').map(|v| v.parse().unwrap()).collect() };
    let mixes = [(12, 13, 8), (13, 14, 8), (23, 13, 8)];
    for types in env("OJAS_EXPERTS_TYPE", "0,1,2").into_iter().map(|i| mixes[i]) {
        let l = Model::synth(c.clone(), types, false, true).layer(&g);
        println!("types {types:?}, {:.0} MB", l.bytes() as f64 / 1e6);
        for m in env("OJAS_EXPERTS_ROWS", "1,2,4,8,16,32,512,2048") { time(&g, &l, &s, m, &x, &y, types); }
    }
}

#[test]
#[ignore]
fn real_layers() {
    let g = gpu();
    let mut f = Gguf::open(&std::env::var("OJAS_EXPERTS_GGUF").expect("OJAS_EXPERTS_GGUF")).unwrap();
    for i in std::env::var("OJAS_EXPERTS_LAYERS").unwrap_or("0".into()).split(',') {
        let p = format!("blk.{i}.");
        let c = cfg(2048, 256, 8, 512, 512);
        let l = ExpertLayer::load(&g, &mut f, &p, c.clone()).unwrap();
        let mut raw = |n: &str| { let (d, ty, b) = f.read_tensor_raw(&format!("{p}{n}.weight")).unwrap(); Raw { ty, k: d[0] as usize, b } };
        let fl = |r: Raw| r.b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let md = Model {
            cfg: c.clone(), bias: None,
            router: fl(raw("ffn_gate_inp")), gate: Some(fl(raw("ffn_gate_inp_shexp"))),
            routed: [raw("ffn_gate_exps"), raw("ffn_up_exps"), raw("ffn_down_exps")],
            shared: Some([raw("ffn_gate_shexp"), raw("ffn_up_shexp"), raw("ffn_down_shexp")]),
        };
        let s = ExpertScratch::alloc(&g, &c, 512).unwrap();
        let x = acts(512 * c.d, 3, 0.3);
        let one = by(&g, &l, &s, &x[..64 * c.d], 1, false);
        let e = check(&md, &x, &one, &[0, 1, 2, 63], &p);
        println!("layer {i}, types {} {} {}: error {e:.1e}", md.routed[0].ty, md.routed[2].ty, md.shared.as_ref().unwrap()[0].ty);
        assert!(e < 1e-4);
        for m in [5, 16, 64] { assert!(same(&by(&g, &l, &s, &x[..64 * c.d], m, false).0, &one.0), "layer {i}: bits at {m} rows"); }
        // two to four rows in the structure of one row against the tile forms and the rows alone, over many inputs
        {
            use ojas_cuda::experts::set_few_rows_in_line;
            for seed in 1..=20u64 {
                let xs = acts(64 * c.d, 100 + seed, if seed % 2 == 0 { 0.3 } else { 3.0 });
                for accum in [false, true] {
                    set_few_rows_in_line(Some(false));
                    let one = by(&g, &l, &s, &xs, 1, accum);
                    for m in [2usize, 3, 4] {
                        set_few_rows_in_line(Some(false));
                        let tiles = by(&g, &l, &s, &xs, m, accum);
                        set_few_rows_in_line(Some(true));
                        let line = by(&g, &l, &s, &xs, m, accum);
                        assert!(same(&tiles.0, &one.0) && same(&line.0, &one.0), "layer {i}: bits at {m} rows, seed {seed}, accum {accum}");
                        assert_eq!(line.1, one.1);
                    }
                }
            }
            set_few_rows_in_line(None);
            println!("layer {i}: two to four rows, 20 inputs: the same bits in the one-row, tile and in-line forms");
        }
        let all = by(&g, &l, &s, &x, 512, false);
        assert!(same(&all.0[..64 * c.d], &one.0), "layer {i}: bits at 512 rows");
        let (xd, yd) = (g.upload(&x), g.upload(&x));
        for m in [1, 2, 3, 4, 8, 16, 512] { time(&g, &l, &s, m, &xd, &yd, (md.routed[0].ty, md.routed[2].ty, md.shared.as_ref().unwrap()[0].ty)); }
    }
}

/// The cost of a launch that does nothing, in a stream of them: what a layer's three or four cannot go below.
#[test]
#[ignore]
fn empty_launch() {
    let g = gpu();
    let b = g.upload(&[0f32; 64]);
    for grid in [1u32, 256] {
        let enc = g.begin();
        let go = |n: usize| for _ in 0..n {
            g.dispatch(&enc, "exp_combine", &[(&b, 0), (&b, 0), (&b, 0)], &[256, 1, 0, 0, 0], [grid, 1, 1], [256, 1, 1]).unwrap();
        };
        go(100); g.sync().unwrap();
        let t = std::time::Instant::now();
        go(1000);
        let host = t.elapsed(); g.sync().unwrap();
        println!("{grid} blocks: host {:.1} us, card {:.1} us a launch", host.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3);
    }
}

/// Rows of activations at most (a multiple of the row counts timed).
const OWN: usize = 40960;

/// Forty layers as a model runs them: ten different layers in the mix of formats of a real file, four
/// times over with other rows each time, so that no weight is still in the L2 from its last use (a
/// single layer repeated is, on a card with a large one). Ten layers of `OJAS_EXPERTS_GGUF` where that is set.
#[test]
#[ignore]
fn forty_layers() {
    let g = gpu();
    let c = cfg(2048, 256, 8, 512, 512);
    let real = std::env::var("OJAS_EXPERTS_GGUF").ok();
    let mut file = real.map(|p| Gguf::open(&p).unwrap());
    let layers: Vec<(ExpertLayer, (u32, u32, u32))> = match &mut file {
        Some(f) => [0, 6, 10, 14, 18, 22, 26, 30, 34, 38].iter().map(|i| {
            let ty = |n: &str| f.tensors[&format!("blk.{i}.ffn_{n}.weight")].ggml_type;
            let t = (ty("gate_exps"), ty("down_exps"), ty("gate_shexp"));
            (ExpertLayer::load(&g, f, &format!("blk.{i}."), c.clone()).unwrap(), t)
        }).collect(),
        None => (0..10).map(|i| {
            let t = match i { 0 | 1 => (23, 13, 8), 8 | 9 => (13, 14, 8), _ => (12, 13, 8) };
            (Model::synth(c.clone(), t, false, true).layer(&g), t)
        }).collect(),
    };
    let gbs: f64 = std::env::var("OJAS_EXPERTS_GBS").ok().map_or(936., |v| v.parse().unwrap());
    let profile = std::env::var("OJAS_EXPERTS_PARTS").is_ok();
    let limit = layers.iter().map(|(_, t)| row_bytes(&c, *t) / 1e3 / gbs).sum::<f64>() / layers.len() as f64;
    let rows = std::env::var("OJAS_EXPERTS_ROWS").unwrap_or("1,2,8,16,512,1024,4096".into());
    for m in rows.split(',').map(|v| v.parse::<usize>().unwrap()) {
        // many rows by the prompt path, unless the exact one is asked for
        let fast = m >= PROMPT_ROWS && std::env::var("OJAS_EXPERTS_EXACT").is_err();
        let s = if fast { ExpertScratch::alloc_prompt(&g, &c, m) } else { ExpertScratch::alloc(&g, &c, m) }.unwrap();
        let x = g.upload(&acts((40 * m).min(OWN.max(m)) * c.d, 11, if file.is_some() { 0.3 } else { 1e-4 }));
        let y = g.upload(&vec![0f32; m * c.d]);
        let rec = g.capture(&mut |enc| {
            for i in 0..40 {
                let at = (4 * (i * m % OWN.max(m)) * c.d) as u64;       // rows of its own for each layer, as far as they go
                go(&layers[i % 10].0, fast, &s, (&x, at), &y, m, &|name, b, v, gr, bl| g.dispatch(enc, name, b, v, gr, bl))?;
            }
            Ok(())
        }).unwrap().expect("a recording");
        let mut t: Vec<f64> = (0..if m > 64 { 10 } else { 200 }).map(|_| {
            let t = std::time::Instant::now();
            g.replay(&rec).unwrap(); g.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e6 / 40.
        }).collect();
        t.sort_by(f64::total_cmp);
        let mid = t[t.len() / 2];
        let share = if m == 1 { format!(", {:.0}% of the memory's limit of {limit:.1} us at {gbs} GB/s", 100. * limit / mid) } else { String::new() };
        if profile { println!("      alone: {}", alone(&g, &layers[5].0, fast, &s, m, &x, &y)); }
        println!("{m:5} rows: {mid:7.1} us a layer (best {:.1}), {:.2} ms for forty{share}", t[0], mid * 40. / 1e3);
    }
}

fn prompt(g: &CudaGpu, l: &ExpertLayer, s: &ExpertScratch, x: &[f32], m: usize, accum: bool, acts: PromptActs) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let (d, k) = (l.cfg.d, l.cfg.used);
    let (mut out, mut ids, mut wgt) = (Vec::new(), Vec::new(), Vec::new());
    for part in x.chunks(m * d) {
        let n = part.len() / d;
        let (xd, yd) = (g.upload(part), g.upload(&vec![0.25f32; (n + 1) * d]));
        let enc = g.begin();
        l.forward_prompt(s, (&xd, 0), (&yd, 0), n, accum, acts, &|name, b, v, gr, bl| g.dispatch(&enc, name, b, v, gr, bl)).unwrap();
        g.submit(enc).unwrap();
        let (mut y, mut i, mut w) = (vec![0f32; (n + 1) * d], vec![0u8; 4 * n * k], vec![0f32; n * (k + 1)]);
        g.read(&yd, &mut y);
        assert!(y[n * d..].iter().all(|v| *v == 0.25), "wrote past its rows");
        g.read_bytes(&s.ids, 0, &mut i).unwrap();
        g.read(&s.weights, &mut w);
        out.extend_from_slice(&y[..n * d]);
        ids.extend(i.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
        wgt.extend(w);
    }
    (out, ids, wgt)
}

/// Relative error of the rows of `a` against `b`: over all, and the worst row's.
fn off(a: &[f32], b: &[f32], d: usize) -> (f64, f64) {
    let rows: Vec<(f64, f64)> = a.chunks(d).zip(b.chunks(d)).map(|(a, b)| a.iter().zip(b).fold((0., 0.), |s, (x, y)| {
        (s.0 + (*x as f64 - *y as f64).powi(2), s.1 + (*y as f64).powi(2)) })).collect();
    let all = rows.iter().fold((0., 0.), |s, r| (s.0 + r.0, s.1 + r.1));
    ((all.0 / all.1).sqrt(), rows.iter().map(|r| (r.0 / r.1).sqrt()).fold(0., f64::max))
}

/// The made-up weights leave some rows with a result far smaller than its terms, which no arithmetic in
/// f16 gets right to a fixed share of it. So the rows with the largest errors, and some with a middling one, are held against the plain
/// arithmetic of the CPU with nothing but its input rounded to f16; the weights, the sums of a step and the
/// rows between the products are rounded as well, which
/// adds up to 2e-3 (with the sums in f32, a third less on the mix of formats where it is most).
fn rounding_explains(md: &Model, x: &[f32], got: &[f32], exact: &[f32]) {
    let d = md.cfg.d;
    let row = |v: &[f32], r: usize| v[r * d..(r + 1) * d].to_vec();
    let mut rows: Vec<(f64, usize)> = (0..got.len() / d).map(|r| (off(&row(got, r), &row(exact, r), d).0, r)).collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (e, r) in rows[..3].iter().chain(&rows[rows.len() / 2..][..3]) {
        let xr = row(x, *r);
        let k = 2f32.powi(-6 - xr.iter().fold(0f32, |a, v| a.max(v.abs())).log2().floor() as i32);
        let half: Vec<f32> = xr.iter().map(|v| half::f16::from_f32(v * k).to_f32() / k).collect();
        let f = |v: Vec<f64>| v.iter().map(|v| *v as f32).collect::<Vec<_>>();
        let alone = off(&f(md.cpu(&half).2), &f(md.cpu(&xr).2), d).0;
        println!("  row {r}: {e:.1e}, by the rounding of x alone {alone:.1e}");
        assert!(*e < 4. * alone + 2e-3, "row {r}: {e} against {alone}");
    }
}

/// The prompt path: the exact path's experts and weights, its results within the rounding to f16, the
/// same bits at every row count.
#[test]
#[ignore]
fn the_prompt_path_is_close_to_the_exact_one() {
    let g = gpu();
    let sig = |c: ExpertCfg| ExpertCfg { router: Router::Sigmoid, scale: 2.5, ..c };
    for (c, types, bias, gate) in [
        (cfg(512, 128, 8, 512, 512), (12, 13, 8), false, true),
        (cfg(512, 256, 8, 512, 512), (13, 14, 13), false, true),
        (cfg(768, 200, 10, 256, 0), (23, 12, 8), false, false),
        (sig(cfg(512, 512, 16, 256, 512)), (13, 23, 12), true, false),
        (cfg(512, 8, 8, 768, 256), (20, 8, 20), false, true),
        (cfg(2048, 64, 8, 512, 512), (12, 13, 8), false, true),
    ] {
        let md = Model::synth(c.clone(), types, bias, gate);
        let l = md.layer(&g);
        let rows = 700;
        let (s, sp) = (ExpertScratch::alloc(&g, &c, rows).unwrap(), ExpertScratch::alloc_prompt(&g, &c, rows).unwrap());
        let x = acts(rows * c.d, 5, 1e-4);
        for accum in [false, true] {
            let exact = by(&g, &l, &s, &x, rows, accum);
            let all = prompt(&g, &l, &sp, &x, rows, accum, PromptActs::F16);
            assert_eq!(all.1, exact.1);
            assert!(same(&all.2, &exact.2));
            let (mean, worst) = off(&all.0, &exact.0, c.d);
            println!("{types:?} accum {accum}: {mean:.1e}, worst row {worst:.1e}");
            if !accum { rounding_explains(&md, &x, &all.0, &exact.0); }
            for m in [128, 300] { assert!(same(&prompt(&g, &l, &sp, &x, m, accum, PromptActs::F16).0, &all.0), "{c:?}: bits at {m} rows"); }
        }
    }
}

/// `expp_round4` against the formats' definitions, on rows as the router leaves them and on rows with an
/// exponent for every 64 values.
#[test]
#[ignore]
fn four_bit_activations_round_as_defined() {
    let g = gpu();
    let (d, m) = (512, 64);
    let halves = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect() };
    let x: Vec<f32> = acts(d * m, 5, 1e-3).iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
    for exps in [false, true] {
        let ex: Vec<u8> = (0..m * d / 64).map(|i| if exps { (i * 7 % 5) as u8 } else { 0 }).collect();
        let (xd, ed) = (g.upload_bytes(&halves(&x)).unwrap(), g.upload_bytes(&ex).unwrap());
        let enc = g.begin();
        g.dispatch(&enc, "expp_round4", &[(&xd, 0), (&ed, 0)], &[d as u32, m as u32, exps as u32], [m as u32, 1, 1], [256, 1, 1]).unwrap();
        g.submit(enc).unwrap();
        let mut got = vec![0u8; 2 * d * m];
        g.read_bytes(&xd, 0, &mut got).unwrap();
        let mut wrong = 0;
        for r in 0..m {
            let unit = |i: usize| 2f64.powi(ex[(r * d + i) / 64] as i32);
            let row: Vec<f64> = (0..d).map(|i| x[r * d + i] as f64 * unit(i)).collect();
            for (i, w) in round4(&row).iter().enumerate() {
                let v = hf(&got[2 * (r * d + i)..]) * unit(i);
                // f16 holds the rounded value to 2^-11 of it, or to 2^-24
                if (v - w).abs() > w.abs() * 1.1 / 2048. + unit(i) * 6e-8 { wrong += 1; }
            }
        }
        println!("exponents {exps}: {wrong} of {} differ", d * m);
        // a value half way between two codes may go either way, in f32 against f64
        assert!(wrong <= d * m / 10000);
    }
}

/// The two roundings at work in the layer: near the CPU's with the same, further from the exact path.
#[test]
#[ignore]
fn four_bit_activations_in_the_layer() {
    let g = gpu();
    let c = cfg(512, 128, 8, 512, 512);
    let md = Model::synth(c.clone(), (12, 13, 8), false, true);
    let l = md.layer(&g);
    let s = ExpertScratch::alloc(&g, &c, 256).unwrap();
    let x = acts(256 * c.d, 5, 1e-4);
    let exact = by(&g, &l, &s, &x, 256, false);
    let four = prompt(&g, &l, &s, &x, 256, false, PromptActs::Fp4);
    let cpu: Vec<f32> = x.chunks(c.d).flat_map(|r| md.cpu_with(r, true).2).map(|v| v as f32).collect();
    let (near, far) = (off(&four.0, &cpu, c.d).0, off(&four.0, &exact.0, c.d).0);
    println!("{near:.1e} from the CPU's 4-bit rounding, {far:.1e} from the exact path");
    assert!(near < far / 5.);
}

/// On layers of a real file, against the exact path: the prompt path in f16 and with 4-bit activations.
/// `OJAS_EXPERTS_X`: f32 rows of the model's own activations before its experts, if there are any at hand;
/// made-up ones say little of what the rounding does to the model's answers.
#[test]
#[ignore]
fn prompt_errors_on_real_layers() {
    let g = gpu();
    let mut f = Gguf::open(&std::env::var("OJAS_EXPERTS_GGUF").expect("OJAS_EXPERTS_GGUF")).unwrap();
    let c = cfg(2048, 256, 8, 512, 512);
    let x = match std::env::var("OJAS_EXPERTS_X") {
        Ok(p) => std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).take(1024 * c.d).collect(),
        Err(_) => acts(1024 * c.d, 3, 0.3),
    };
    let rows = x.len() / c.d;
    let s = ExpertScratch::alloc(&g, &c, rows).unwrap();
    for i in std::env::var("OJAS_EXPERTS_LAYERS").unwrap_or("0".into()).split(',') {
        let l = ExpertLayer::load(&g, &mut f, &format!("blk.{i}."), c.clone()).unwrap();
        let exact = by(&g, &l, &s, &x, rows, false);
        for acts in [PromptActs::F16, PromptActs::Fp4] {
            let y = prompt(&g, &l, &s, &x, rows, false, acts);
            assert_eq!(y.1, exact.1);
            let (mean, worst) = off(&y.0, &exact.0, c.d);
            println!("layer {i}, {acts:?}: {mean:.1e}, worst row {worst:.1e}");
            assert!(acts == PromptActs::Fp4 || worst < 2e-3);
        }
    }
}


/// Two to four rows in the structure of one row (`exp_gu_f<R>`, `exp_down_f<R>`) against the tile forms and against the rows alone:
/// the same bits for every row, whichever experts they share, for many inputs and every weight format.
#[test]
#[ignore]
fn few_rows_in_line_keep_the_bits() {
    use ojas_cuda::experts::set_few_rows_in_line;
    let g = gpu();
    let sig = |c: ExpertCfg, norm, scale| ExpertCfg { router: Router::Sigmoid, norm, scale, ..c };
    let cases: Vec<(ExpertCfg, (u32, u32, u32), bool, bool)> = vec![
        (cfg(512, 128, 8, 512, 512), (12, 13, 8), false, true),
        (cfg(512, 256, 8, 512, 512), (13, 14, 13), false, true),
        (cfg(512, 256, 8, 512, 512), (23, 13, 8), false, true),
        (cfg(768, 128, 10, 256, 0), (12, 14, 8), false, false),
        (sig(cfg(512, 512, 16, 256, 512), true, 2.5), (14, 23, 12), true, false),
        (sig(cfg(256, 200, 8, 768, 256), false, 1.0), (20, 8, 20), true, true),
        (ExpertCfg { norm: false, ..cfg(512, 130, 10, 1024, 1536) }, (8, 12, 23), false, true),
        (cfg(512, 8, 8, 512, 0), (13, 20, 8), false, false),
        (cfg(2048, 129, 8, 512, 512), (12, 13, 8), false, true),
        (cfg(2048, 16, 8, 512, 1024), (12, 13, 8), false, true),
    ];
    for (c, types, bias, gate) in cases {
        let what = format!("{c:?} {types:?}");
        let md = Model::synth(c.clone(), types, bias, gate);
        let l = md.layer(&g);
        let rows = 64;
        let s = ExpertScratch::alloc(&g, &c, rows).unwrap();
        for seed in 1..=6u64 {
            // some seeds: every row the same, so every expert is shared by all rows
            let mut x = acts(rows * c.d, seed, if seed % 2 == 0 { 1e-4 } else { 0.3 });
            if seed == 3 { let r0 = x[..c.d].to_vec(); for r in x.chunks_mut(c.d) { r.copy_from_slice(&r0); } }
            if seed == 4 { let r0 = x[..c.d].to_vec(); for (i, r) in x.chunks_mut(c.d).enumerate() { if i % 2 == 0 { r.copy_from_slice(&r0); } } }
            for accum in [false, true] {
                set_few_rows_in_line(Some(false));
                let one = by(&g, &l, &s, &x, 1, accum);
                for m in [2usize, 3, 4] {
                    set_few_rows_in_line(Some(false));
                    let tiles = by(&g, &l, &s, &x, m, accum);
                    set_few_rows_in_line(Some(true));
                    let line = by(&g, &l, &s, &x, m, accum);
                    assert_eq!(line.1, one.1, "{what}: experts at {m} rows");
                    assert!(same(&line.2, &one.2), "{what}: weights at {m} rows");
                    assert!(same(&tiles.0, &one.0), "{what}: tiles differ from one row at {m} rows, seed {seed}");
                    assert!(same(&line.0, &one.0), "{what}: in-line forms differ from one row at {m} rows, seed {seed}, accum {accum}");
                    assert!(same(&line.0, &tiles.0), "{what}: in-line forms differ from the tiles at {m} rows");
                }
            }
        }
        println!("{types:?}: same bits");
    }
    set_few_rows_in_line(None);
}
