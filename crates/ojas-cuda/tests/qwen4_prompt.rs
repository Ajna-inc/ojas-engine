//! The mixers of the Qwen4 family for the many rows of a prompt (`ojas_cuda::qwen4::prompt`) on real tensors of
//! a file: against the plain arithmetic in f64 on the CPU, the same bits for a row in chunks of any size, and
//! their speed beside what the card's memory and tensor cores allow.
//! GPU-only, `OJAS_Q4_GGUF` the file's first part, `OJAS_Q4_LAYERS` ("0,1") the layers:
//! `cargo test --release -p ojas-cuda --test qwen4_prompt -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::PqAct;
use ojas_cuda::qwen4::prompt::{hc_init_many, GdnRoom, HcRoom, LastRoom, QsaRoom, ACT16, F32, FAMILIES, HC_ROW};
use ojas_cuda::qwen4::{eager, QsaLayer, QsaScratch, QsaState, GdnLayer, GdnState, HcMix, GDN_CH, GDN_HK, GDN_HV, GDN_S, GDN_Z, HC_D, HC_RANK, HC_STREAMS};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::gguf::Gguf;

const EPS: f64 = 9.999999974752427e-07f32 as f64;
const K: usize = HC_STREAMS * HC_D;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in FAMILIES { g.ensure_family(f).unwrap(); }
    g
}
fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }
}
fn q80(g: &mut Gguf, name: &str) -> Vec<f64> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 8, "{name}");
    b.chunks_exact(34).flat_map(|c| { let d = half::f16::from_le_bytes([c[0], c[1]]).to_f64(); c[2..].iter().map(move |q| d * (*q as i8) as f64).collect::<Vec<_>>() }).collect()
}
fn f32s(g: &mut Gguf, name: &str) -> Vec<f64> { f32_of(&g.read_tensor_raw(name).unwrap().2).iter().map(|v| *v as f64).collect() }
fn f32_of(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
fn half_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect() }
fn bytes(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<u8> { let mut v = vec![0u8; n]; g.read_bytes(b, 0, &mut v).unwrap(); v }
fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }
fn layers() -> Vec<usize> { std::env::var("OJAS_Q4_LAYERS").unwrap_or("0,1".into()).split(',').map(|v| v.parse().unwrap()).collect() }
fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() }
fn sig(v: f64) -> f64 { 1. / (1. + (-v).exp()) }
fn rel(a: &[f32], b: &[f64]) -> f64 {
    let (e, n) = a.iter().zip(b).fold((0f64, 0f64), |(e, n), (x, y)| (e + (*x as f64 - y).powi(2), n + y * y));
    (e / n).sqrt()
}

// ---- hyper-connection reads

struct CpuHc { down: Vec<f64>, up: Vec<f64>, gamma: Vec<f64> }

impl CpuHc {
    fn load(g: &mut Gguf, down: &str, up: &str, norm: &str) -> CpuHc { CpuHc { down: q80(g, down), up: q80(g, up), gamma: f32s(g, norm) } }
    /// (streams, mixed, injection) of one row. `rounded`: with the products'
    /// inputs rounded to 16 bits where the kernels do so, all else exact.
    fn read(&self, res: &[f32], prev: Option<(&[f32], &[f32])>, rounded: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let int16 = |v: &[f64]| -> Vec<f64> {
            if !rounded { return v.to_vec(); }
            v.chunks(32).flat_map(|b| { let s = b.iter().fold(0f64, |m, x| m.max(x.abs())) / 32512.; b.iter().map(move |x| (x / s).round_ties_even() * s).collect::<Vec<_>>() }).collect()
        };
        let mut r: Vec<f64> = res.iter().map(|v| *v as f64).collect();
        if let Some((b, j)) = prev { for (i, r) in r.iter_mut().enumerate() { *r += b[i % HC_D] as f64 * 2. * sig(j[i / HC_D] as f64 / 4.); } }
        let inv: Vec<f64> = r.chunks(HC_D).map(|s| 1. / (dot(s, s) / HC_D as f64 + EPS).sqrt()).collect();
        let xn: Vec<f64> = (0..K).map(|i| r[i] * inv[i / HC_D] * self.gamma[i]).collect();
        let (xq, inject) = (int16(&xn), self.down[HC_RANK * K..].chunks(K).map(|w| dot(w, &xn)).collect());
        let lo: Vec<f64> = int16(&self.down[..HC_RANK * K].chunks(K).map(|w| dot(w, &xq) / 4.).map(|v| v * sig(v)).collect::<Vec<_>>());
        let mixed = (0..HC_D).map(|i| (0..HC_STREAMS).map(|c| { let u = c * HC_D + i; xn[u] * sig(dot(&self.up[u * HC_RANK..(u + 1) * HC_RANK], &lo)) }).sum::<f64>() / 4.).collect();
        (r, mixed, inject)
    }
}

/// Rows of streams of different sizes, block outputs and injections.
fn hc_rows(m: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut a, mut b, mut c) = (rng(3), rng(4), rng(8));
    ((0..m * K).map(|i| (1. + (i / HC_D % HC_STREAMS) as f32 * 0.7) * a()).collect(),
     (0..m * HC_D).map(|_| 0.3 * b()).collect(), (0..m * HC_STREAMS).map(|_| 3. * c()).collect())
}

struct Read { res: Vec<u8>, mixed: Vec<u8>, inj: Vec<u8>, hi: Vec<u8>, lo: Vec<u8>, meta: Vec<u8> }

/// Rows `at` of the text, in one chunk.
fn hc_run(g: &CudaGpu, mx: &HcMix, (res, blk, jp): &(Vec<f32>, Vec<f32>, Vec<f32>), prev: bool, at: std::ops::Range<usize>) -> Read {
    let m = at.len();
    let (s, act) = (HcRoom::alloc(g, m).unwrap(), PqAct::alloc(g, m * HC_D).unwrap());
    let r = g.upload(&res[at.start * K..at.end * K]);
    let (b, j) = (g.upload(&blk[at.start * HC_D..at.end * HC_D]), g.upload(&jp[at.start * HC_STREAMS..at.end * HC_STREAMS]));
    let (mixed, inj) = (g.alloc_bytes(4 * m * HC_D).unwrap(), g.upload(&vec![0f32; m * HC_STREAMS]));
    mx.read_many(&s, (&r, 0), prev.then_some(((&b, 0), (&j, 0))), (&inj, 0), &act, Some((&mixed, 0)), ACT16 | F32, m, &eager(g)).unwrap();
    g.sync().unwrap();
    Read { res: bytes(g, &r, m * HC_ROW), mixed: bytes(g, &mixed, 4 * m * HC_D), inj: bytes(g, &inj, 4 * m * HC_STREAMS),
           hi: bytes(g, &act.hi, m * HC_D), lo: bytes(g, &act.lo, m * HC_D), meta: bytes(g, &act.meta, m * HC_D / 4) }
}

#[test]
#[ignore]
fn reads_match_the_cpu_and_keep_their_bits() {
    let (g, mut f, rows) = (gpu(), open(), 1040usize);
    let mut which: Vec<(String, HcMix, CpuHc)> = Vec::new();
    for l in layers() {
        for ffn in [false, true] {
            let s = format!("blk.{l}.hc_{}", if ffn { "ffn" } else { "attn" });
            let cpu = CpuHc::load(&mut f, &format!("{s}_down_inject.weight"), &format!("{s}_up.weight"), &format!("{s}_norm.weight"));
            which.push((s, HcMix::load_layer(&g, &mut f, l, ffn).unwrap(), cpu));
        }
    }
    let (text, mut far) = (hc_rows(rows), Vec::new());
    for (name, mx, cpu) in &which {
        for prev in [true, false] {
            let all = hc_run(&g, mx, &text, prev, 0..rows);
            let (r, x, j) = (f32_of(&all.res), f32_of(&all.mixed), f32_of(&all.inj));
            for t in [0usize, 63, 517, rows - 1] {
                let p = prev.then(|| (&text.1[t * HC_D..][..HC_D], &text.2[t * HC_STREAMS..][..HC_STREAMS]));
                let err = |rounded: bool| {
                    let (cr, cm, ci) = cpu.read(&text.0[t * K..][..K], p, rounded);
                    [rel(&r[t * K..][..K], &cr), rel(&x[t * HC_D..][..HC_D], &cm), if mx.injects() { rel(&j[t * HC_STREAMS..][..HC_STREAMS], &ci) } else { 0. }]
                };
                // beside the same roundings the arithmetic is f32's; the rest of the error is the roundings'
                let (e, exact) = (err(true), err(false));
                println!("{name} prev {prev} row {t}: errors of the streams {:.1e}, mixed {:.1e}, injection {:.1e}; beside exact ones {:.1e}, {:.1e}, {:.1e}", e[0], e[1], e[2], exact[0], exact[1], exact[2]);
                assert!(e[0] < 1e-5 && e[1] < 2e-4 && e[2] < 1e-5, "{name}: {e:?}, {exact:?}");
                // said at the end, so that the bits below are looked at too
                if exact[1] >= 1e-4 { far.push(format!("{name} row {t}: {:.1e}", exact[1])); }
            }
            // the integer form is what the quantiser makes of the same rows
            let (xd, act) = (g.upload(&x), PqAct::alloc(&g, rows * HC_D).unwrap());
            let (enc, n) = (g.begin(), rows * HC_D);
            g.dispatch(&enc, "pq_quant2", &[(&xd, 0), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[n as u32], [(n / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            g.sync().unwrap();
            assert!(bytes(&g, &act.hi, n) == all.hi && bytes(&g, &act.meta, n / 4) == all.meta && bytes(&g, &act.lo, n) == all.lo, "{name}: not the quantiser's planes");
            for at in [0..1, 5..22, 0..512, 512..1040, 100..164] {
                let few = hc_run(&g, mx, &text, prev, at.clone());
                let same = |a: &[u8], b: &[u8]| { let w = b.len() / rows; a == &b[at.start * w..at.end * w] };
                assert!(same(&few.res, &all.res) && same(&few.mixed, &all.mixed) && same(&few.inj, &all.inj) && same(&few.hi, &all.hi) && same(&few.lo, &all.lo) && same(&few.meta, &all.meta), "{name}: bits of rows {at:?}");
            }
        }
    }
    // the output's mixer takes a prompt's last row alone, wherever in its chunk that is
    let (mx, cpu) = (HcMix::load_output(&g, &mut f).unwrap(), CpuHc::load(&mut f, "output_hc_down.weight", "output_hc_up.weight", "output_hc_norm.weight"));
    let (s, act) = (LastRoom::alloc(&g).unwrap(), PqAct::alloc(&g, HC_D).unwrap());
    let last = |res: &CuBuf, blk: &CuBuf, jp: &CuBuf, at: usize| {
        let mixed = g.alloc_bytes(4 * HC_D).unwrap();
        mx.read_last(&s, (res, (at * HC_ROW) as u64), Some(((blk, (4 * at * HC_D) as u64), (jp, (4 * at * HC_STREAMS) as u64))), (&mixed, 0), Some(&act), &eager(&g)).unwrap();
        g.sync().unwrap();
        (bytes(&g, &mixed, 4 * HC_D), bytes(&g, &act.hi, HC_D), bytes(&g, &act.lo, HC_D), bytes(&g, &act.meta, HC_D / 4))
    };
    let (r, b, j) = (g.upload(&text.0), g.upload(&text.1), g.upload(&text.2));
    for t in [0usize, 63, 517, rows - 1] {
        let (x, p) = (last(&r, &b, &j, t), (&text.1[t * HC_D..][..HC_D], &text.2[t * HC_STREAMS..][..HC_STREAMS]));
        let e = rel(&f32_of(&x.0), &cpu.read(&text.0[t * K..][..K], Some(p), false).1);
        println!("output_hc row {t}: error of mixed beside exact arithmetic {e:.1e}");
        if e >= 1e-4 { far.push(format!("output_hc row {t}: {e:.1e}")); }
        let alone = last(&g.upload(&text.0[t * K..][..K]), &g.upload(p.0), &g.upload(p.1), 0);
        assert!(x == alone, "output_hc: bits of row {t}");
    }
    println!("bits equal in chunks of 1, 17, 64, 512, 528 and 1040 rows");
    assert!(far.is_empty(), "mixed more than 1e-4 from exact arithmetic: {far:?}");
}

#[test]
#[ignore]
fn init_makes_four_copies() {
    let g = gpu();
    let emb: Vec<f32> = hc_rows(3).0[..3 * HC_D].to_vec();
    let (e, r) = (g.upload(&emb), g.alloc_bytes(3 * HC_ROW).unwrap());
    hc_init_many((&e, 0), (&r, 0), 3, &eager(&g)).unwrap();
    g.sync().unwrap();
    let out = f32_of(&bytes(&g, &r, 3 * HC_ROW));
    for (i, v) in out.iter().enumerate() { assert_eq!(*v, emb[i / K * HC_D + i % HC_D]); }
}

// ---- the delta net

struct CpuGdn { win: Vec<f64>, wout: Vec<f64>, conv: Vec<f64>, dt: Vec<f64>, a: Vec<f64>, norm: Vec<f64> }

impl CpuGdn {
    fn load(g: &mut Gguf, l: usize) -> CpuGdn {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mut win = q80(g, &p("attn_qkv_gate.weight"));
        win.extend(q80(g, &p("ssm_beta_alpha.weight")));
        CpuGdn { win, wout: q80(g, &p("ssm_out.weight")), conv: f32s(g, &p("ssm_conv1d.weight")), dt: f32s(g, &p("ssm_dt.bias")), a: f32s(g, &p("ssm_a")), norm: f32s(g, &p("ssm_norm.weight")) }
    }
    /// One row through the layer; `taps`: the last three inputs of the convolution, the latest last.
    fn step(&self, x: &[f32], ssm: &mut [f64], taps: &mut Vec<Vec<f64>>) -> Vec<f64> {
        let x: Vec<f64> = x.iter().map(|v| *v as f64).collect();
        let y: Vec<f64> = self.win.chunks(HC_D).map(|w| dot(w, &x)).collect();
        taps.push(y[..GDN_CH].to_vec());
        let cv: Vec<f64> = (0..GDN_CH).map(|c| { let a: f64 = (0..4).map(|j| self.conv[4 * c + j] * taps[j][c]).sum(); a * sig(a) }).collect();
        taps.remove(0);
        let unit = |at: usize, by: f64| -> Vec<f64> { let v = &cv[at..at + GDN_S]; let n = by / (dot(v, v) + EPS).sqrt(); v.iter().map(|a| a * n).collect() };
        let gates = &y[GDN_CH + GDN_Z..];
        let mut o = vec![0f64; GDN_Z];
        for h in 0..GDN_HV {
            let (q, k) = (unit(h % GDN_HK * GDN_S, 1. / (GDN_S as f64).sqrt()), unit((GDN_HK + h % GDN_HK) * GDN_S, 1.));
            let (beta, decay) = (sig(gates[h]), ((1. + (gates[GDN_HV + h] + self.dt[h]).exp()).ln() * self.a[h]).exp());
            let hd = &mut o[h * GDN_S..(h + 1) * GDN_S];
            for (c, s) in ssm[h * GDN_S * GDN_S..(h + 1) * GDN_S * GDN_S].chunks_mut(GDN_S).enumerate() {
                for e in s.iter_mut() { *e *= decay; }
                let d = (cv[(2 * GDN_HK + h) * GDN_S + c] - dot(s, &k)) * beta;
                for (e, k) in s.iter_mut().zip(&k) { *e += k * d; }
                hd[c] = dot(s, &q);
            }
            let inv = 1. / (dot(hd, hd) / GDN_S as f64 + EPS).sqrt();
            for (i, e) in hd.iter_mut().enumerate() { *e *= inv * self.norm[i] * sig(y[GDN_CH + h * GDN_S + i]); }
        }
        self.wout.chunks(GDN_Z).map(|w| dot(w, &o)).collect()
    }
}

fn words(g: &CudaGpu, v: &[u32]) -> CuBuf { g.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap() }
fn quant(g: &CudaGpu, x: &[f32]) -> PqAct {
    let (xd, act, enc) = (g.upload(x), PqAct::alloc(g, x.len()).unwrap(), g.begin());
    g.dispatch(&enc, "pq_quant2", &[(&xd, 0), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[x.len() as u32], [(x.len() / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    g.sync().unwrap();
    act
}
const SSM: usize = GDN_HV * GDN_S * GDN_S;

/// A layer's state as a sequence's after some tokens.
fn start(g: &CudaGpu) -> (GdnState, Vec<f32>, Vec<f32>) {
    let (mut r, mut st) = (rng(21), GdnState::alloc(g, 1).unwrap());
    let (ssm, taps): (Vec<f32>, Vec<f32>) = ((0..SSM).map(|_| 0.02 * r()).collect(), (0..3 * GDN_CH).map(|_| 0.6 * r()).collect());
    g.write_bytes(&mut st.ssm, 0, &ssm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    g.write_bytes(&mut st.conv, 0, &taps.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    (st, ssm, taps)
}

/// The rows of `x` in chunks of `sizes`: their outputs, the state and the taps after them.
fn gdn_run(g: &CudaGpu, layer: &GdnLayer, x: &[f32], sizes: &[usize]) -> [Vec<u8>; 3] {
    let (st, ..) = start(g);
    let (mut at, mut out) = (0, Vec::new());
    for &m in sizes {
        let (room, act) = (GdnRoom::alloc(g, m).unwrap(), quant(g, &x[at * HC_D..(at + m) * HC_D]));
        let o = g.alloc_bytes(4 * m * HC_D).unwrap();
        layer.forward_many(&room, &st, &act, (&words(g, &[0, m as u32, 0, 0]), 0), (&o, 0), m, &eager(g)).unwrap();
        g.sync().unwrap();
        out.extend(bytes(g, &o, 4 * m * HC_D));
        at += m;
    }
    assert_eq!(at * HC_D, x.len());
    [out, bytes(g, &st.ssm, 4 * SSM), bytes(g, &st.conv, 12 * GDN_CH)]
}

/// Rows of `n` as `[n / 128][row][n % 128]`, zeros where the last group has no columns.
fn grouped(v: &[f32], n: usize) -> Vec<f32> {
    let (m, mut o) = (v.len() / n, vec![0f32; v.len() / n * n.next_multiple_of(128)]);
    for (i, x) in v.iter().enumerate() { let (t, c) = (i / n, i % n); o[(c / 128 * m + t) * 128 + c % 128] = *x; }
    o
}

/// The kernels that take larger tiles, or rows in groups, give what the others give, to the bit.
#[test]
#[ignore]
fn grouped_kernels_keep_the_bits() {
    let (g, mut r) = (gpu(), rng(61));
    let floats = |r: &mut dyn FnMut() -> f32, n: usize, by: f32| -> Vec<f32> { (0..n).map(|_| by * r()).collect() };
    let run = |name: &str, b: &[(&CuBuf, u64)], c: &[u32], gr: [u32; 3], bl: [u32; 3]| eager(&g)(name, b, c, gr, bl).unwrap();
    let up = |n: usize, by: u32| n.div_ceil(by as usize) as u32;
    for (k, n, m) in [(2048usize, 300usize, 401usize), (4096, 2048, 192), (2048, 12352, 1043)] {
        let x = quant(&g, &floats(&mut r, m * k, 1.));
        let w = g.upload_bytes(&(0..n * k).map(|_| (127. * r()) as i8 as u8).collect::<Vec<u8>>()).unwrap();
        let hdr = g.upload_bytes(&half_bytes(&(0..n * k / 32).map(|_| 0.01 + 0.005 * r()).collect::<Vec<f32>>())).unwrap();
        let (a, b) = (g.alloc_bytes(4 * m * n).unwrap(), g.alloc_bytes(4 * m * n.next_multiple_of(128)).unwrap());
        let c = [k as u32, n as u32, m as u32, n as u32, 0];
        run("pq_gemm128tw_q80", &[(&x.hi, 0), (&x.lo, 0), (&x.meta, 0), (&w, 0), (&w, 0), (&hdr, 0), (&hdr, 0), (&a, 0)], &c, [up(m, 128), up(n, 128), 1], [128, 1, 1]);
        run("q4p_gemm", &[(&x.hi, 0), (&x.lo, 0), (&x.meta, 0), (&w, 0), (&hdr, 0), (&b, 0)], &c[..3], [up(m, 128), up(n, 256), 1], [256, 1, 1]);
        g.sync().unwrap();
        let (a, b) = (grouped(&f32_of(&bytes(&g, &a, 4 * m * n)), n), f32_of(&bytes(&g, &b, 4 * m * n.next_multiple_of(128))));
        assert!(a.iter().any(|v| *v != 0.) && a == b, "a product of {k} x {n} x {m}");
    }
}

// ---- speed

/// A launch's name and the card's best time for it alone, in microseconds.
type Parts = std::cell::RefCell<Vec<(String, f64)>>;

fn timed<'a>(g: &'a CudaGpu, parts: &'a Parts, calls: &'a std::cell::Cell<usize>) -> impl Fn(&str, &[(&CuBuf, u64)], &[u32], [u32; 3], [u32; 3]) -> anyhow::Result<()> + 'a {
    move |name, b, v, gr, bl| {
        let from = g.record_event()?;
        let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc)?;
        let to = g.record_event()?;
        g.sync()?;
        let (us, i) = (g.elapsed_ms(&from, &to)? * 1e3, calls.get());
        calls.set(i + 1);
        let mut p = parts.borrow_mut();
        if i < p.len() { p[i].1 = p[i].1.min(us); } else { p.push((name.to_string(), us)); }
        Ok(())
    }
}

/// Milliseconds of `go`, the median of twenty in a row, and its launches alone.
fn time(g: &CudaGpu, go: &dyn Fn(&ojas_cuda::qwen4::Launch)) -> (f64, String) {
    let mut t: Vec<f64> = (0..20).map(|_| { g.sync().unwrap(); let t = std::time::Instant::now(); for _ in 0..5 { go(&eager(g)); } g.sync().unwrap(); t.elapsed().as_secs_f64() * 200. }).collect();
    t.sort_by(f64::total_cmp);
    let (parts, calls) = (Parts::default(), std::cell::Cell::new(0));
    for _ in 0..8 { calls.set(0); go(&timed(g, &parts, &calls)); }
    let s = parts.borrow().iter().map(|(n, t)| format!("{n} {t:.0}")).collect::<Vec<_>>().join(", ");
    (t[10], s)
}

#[test]
#[ignore]
fn speed() {
    let (g, mut f, l) = (gpu(), open(), layers()[0]);
    let (mix, gdn) = (HcMix::load_layer(&g, &mut f, l, false).unwrap(), GdnLayer::load(&g, &mut f, l).unwrap());
    // measured here: bytes a second of a copy, read and write counted
    let (a, b) = (g.alloc_bytes(1 << 28).unwrap(), g.alloc_bytes(1 << 28).unwrap());
    let copy = time(&g, &|k| k("pq_quant2", &[(&a, 0), (&b, 0), (&b, 1 << 26), (&b, 1 << 27)], &[1 << 26], [1 << 13, 1, 1], [256, 1, 1]).unwrap()).0;
    println!("memory: {:.0} GB/s in a quantiser's pass", ((1u64 << 28) + (1 << 27) + (1 << 24)) as f64 / copy / 1e6);
    drop((a, b));
    for m in std::env::var("OJAS_Q4_ROWS").unwrap_or("512,1024,4096".into()).split(',').map(|v| v.parse::<usize>().unwrap()) {
        let (s, act) = (HcRoom::alloc(&g, m).unwrap(), PqAct::alloc(&g, m * HC_D).unwrap());
        let one = hc_rows(16);
        let res = g.upload(&one.0.repeat(m / 16));
        let (blk, jp) = (g.upload(&vec![0f32; m * HC_D]), g.upload(&vec![0f32; m * HC_STREAMS]));
        let inj = g.alloc_bytes(4 * m * HC_STREAMS).unwrap();
        let (t, p) = time(&g, &|k| mix.read_many(&s, (&res, 0), Some(((&blk, 0), (&jp, 0))), (&inj, 0), &act, None, ACT16, m, k).unwrap());
        println!("{m:5} rows, a hyper-connection read: {t:.3} ms ({} MB of room)\n      alone, us: {p}", s.bytes() >> 20);
        let (room, segs, (st, ..)) = (GdnRoom::alloc(&g, m).unwrap(), words(&g, &[0, m as u32, 0, 0]), start(&g));
        let (t, p) = time(&g, &|k| gdn.forward_many(&room, &st, &act, (&segs, 0), (&blk, 0), m, k).unwrap());
        println!("{m:5} rows, a delta-net layer: {t:.3} ms ({} MB of room)\n      alone, us: {p}", room.bytes() >> 20);
        g.sync().unwrap();
    }
}

// ---- attention rows in groups

/// An attention layer's rows read in groups of 16, 100 and 128 give the same bits, a context past 2,048 cells (where blocks are chosen) among them.
#[test]
#[ignore]
fn attention_groups_keep_the_bits() {
    let (g, mut f) = (gpu(), open());
    let layer_ids: Vec<usize> = std::env::var("OJAS_Q4_ATT").unwrap_or("3".into()).split(',').map(|v| v.parse().unwrap()).collect();
    for l in layer_ids {
        let layer = QsaLayer::load(&g, &mut f, l).unwrap();
        let (n, cap) = (2600usize, 2688usize);
        let mut r = rng(7 + l as u64);
        let x: Vec<f32> = (0..n * HC_D).map(|_| 0.8 * r()).collect();
        let (act, xd) = (quant(&g, &x), g.upload(&x));
        let mut got: Vec<(usize, Vec<u8>)> = Vec::new();
        for group in [16usize, 100, 128] {
            let (mut st, sc, room) = (QsaState::alloc(&g, cap).unwrap(), QsaScratch::alloc_many(&g, group, cap).unwrap(), QsaRoom::alloc(&g, n).unwrap());
            let out = g.alloc_bytes(4 * n * HC_D).unwrap();
            layer.forward_many(&g, &room, &sc, &mut st, &act, &xd, &out, 0, n, &eager(&g)).unwrap();
            g.sync().unwrap();
            let t = std::time::Instant::now();
            let (mut st2, out2) = (QsaState::alloc(&g, cap).unwrap(), g.alloc_bytes(4 * n * HC_D).unwrap());
            layer.forward_many(&g, &room, &sc, &mut st2, &act, &xd, &out2, 0, n, &eager(&g)).unwrap();
            g.sync().unwrap();
            println!("layer {l}: {n} rows in groups of {group}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            got.push((group, bytes(&g, &out, 4 * n * HC_D)));
        }
        for w in got.windows(2) { assert!(w[0].1 == w[1].1, "layer {l}: groups of {} and {} differ", w[0].0, w[1].0); }
        assert!(got[0].1.iter().any(|b| *b != 0));
    }
}

// ---- the same bits as before a change

fn fnv(b: &[u8]) -> u64 { b.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ *v as u64).wrapping_mul(0x100000001b3)) }

/// Prints a hash of everything the mixers give for 4,096 random rows: a build of the kernels before a change and one after must print the same.
#[test]
#[ignore]
fn ab_hashes() {
    let (g, mut f) = (gpu(), open());
    let m = 4096usize;
    for l in layers() {
        for ffn in [false, true] {
            let mx = HcMix::load_layer(&g, &mut f, l, ffn).unwrap();
            let rows = hc_rows(m);
            for prev in [false, true] {
                let r = hc_run(&g, &mx, &rows, prev, 0..m);
                println!("AB hc layer {l} ffn {ffn} prev {prev}: res {:016x} mixed {:016x} inj {:016x} hi {:016x} lo {:016x} meta {:016x}", fnv(&r.res), fnv(&r.mixed), fnv(&r.inj), fnv(&r.hi), fnv(&r.lo), fnv(&r.meta));
            }
        }
        if let Ok(layer) = GdnLayer::load(&g, &mut f, l) {
            let mut r = rng(11);
            let x: Vec<f32> = (0..m * HC_D).map(|_| 0.8 * r()).collect();
            for sizes in [vec![m], vec![1024; 4], vec![48; 1].into_iter().chain(vec![m - 48]).collect::<Vec<_>>()] {
                let [o, s, c] = gdn_run(&g, &layer, &x, &sizes);
                println!("AB gdn layer {l} chunks {}: out {:016x} ssm {:016x} taps {:016x}", sizes.len(), fnv(&o), fnv(&s), fnv(&c));
            }
        }
    }
    for l in std::env::var("OJAS_Q4_ATT").unwrap_or("3".into()).split(',').map(|v| v.parse::<usize>().unwrap()) {
        let layer = QsaLayer::load(&g, &mut f, l).unwrap();
        let (n, cap) = (2600usize, 2688usize);
        let mut r = rng(7 + l as u64);
        let x: Vec<f32> = (0..n * HC_D).map(|_| 0.8 * r()).collect();
        let (act, xd) = (quant(&g, &x), g.upload(&x));
        let (mut st, sc, room) = (QsaState::alloc(&g, cap).unwrap(), QsaScratch::alloc(&g, 16, cap).unwrap(), QsaRoom::alloc(&g, n).unwrap());
        let out = g.alloc_bytes(4 * n * HC_D).unwrap();
        layer.forward_many(&g, &room, &sc, &mut st, &act, &xd, &out, 0, n, &eager(&g)).unwrap();
        g.sync().unwrap();
        println!("AB attention layer {l}: out {:016x}", fnv(&bytes(&g, &out, 4 * n * HC_D)));
    }
}
