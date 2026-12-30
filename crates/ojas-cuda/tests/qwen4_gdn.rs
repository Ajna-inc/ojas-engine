//! The gated delta-net mixer of the Qwen4 family (`ojas_cuda::qwen4::GdnLayer`) on real tensors of a file against
//! the plain arithmetic in f64 on the CPU; the same bits for a row alone and among others, and for the state
//! after any prefix of them; its speed.
//! GPU-only, `OJAS_Q4_GGUF` the file's first part, `OJAS_Q4_LAYERS` ("0,1") the recurrent layers:
//! `cargo test --release -p ojas-cuda --test qwen4_gdn -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::PqAct;
use ojas_cuda::qwen4::{eager, GdnLayer, GdnScratch, GdnState, Keep, GDN_CH, GDN_HK, GDN_HV, GDN_S, GDN_Z, HC_D};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::gguf::Gguf;

const PROJ: usize = GDN_CH + GDN_Z + 2 * GDN_HV;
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

fn q80(g: &mut Gguf, name: &str) -> Vec<f64> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 8, "{name}");
    let mut v = Vec::with_capacity(b.len() / 34 * 32);
    for blk in b.chunks_exact(34) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f64();
        v.extend(blk[2..].iter().map(|q| d * (*q as i8) as f64));
    }
    v
}

fn f32s(g: &mut Gguf, name: &str) -> Vec<f64> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 0, "{name}");
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
}

struct Cpu { win: Vec<f64>, wout: Vec<f64>, conv: Vec<f64>, dt: Vec<f64>, a: Vec<f64>, norm: Vec<f64> }

struct CpuState { ssm: Vec<f64>, taps: Vec<f64> }

impl Cpu {
    fn load(g: &mut Gguf, l: usize) -> Cpu {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mut win = q80(g, &p("attn_qkv_gate.weight"));
        win.extend(q80(g, &p("ssm_beta_alpha.weight")));
        Cpu { win, wout: q80(g, &p("ssm_out.weight")), conv: f32s(g, &p("ssm_conv1d.weight")), dt: f32s(g, &p("ssm_dt.bias")), a: f32s(g, &p("ssm_a")), norm: f32s(g, &p("ssm_norm.weight")) }
    }

    /// One row through the layer: its block output.
    fn step(&self, x: &[f32], st: &mut CpuState) -> Vec<f64> {
        let y: Vec<f64> = (0..PROJ).map(|r| self.win[r * HC_D..(r + 1) * HC_D].iter().zip(x).map(|(w, x)| w * *x as f64).sum()).collect();
        let sig = |v: f64| 1. / (1. + (-v).exp());
        // the convolution of the taps and this row, and silu
        let mut cv = vec![0f64; GDN_CH];
        for c in 0..GDN_CH {
            let w = &self.conv[c * 4..c * 4 + 4];
            let acc = w[0] * st.taps[c] + w[1] * st.taps[GDN_CH + c] + w[2] * st.taps[2 * GDN_CH + c] + w[3] * y[c];
            cv[c] = acc / (1. + (-acc).exp());
            st.taps[c] = st.taps[GDN_CH + c];
            st.taps[GDN_CH + c] = st.taps[2 * GDN_CH + c];
            st.taps[2 * GDN_CH + c] = y[c];
        }
        let norm1 = |v: &[f64], eps_in: f64| { let s: f64 = v.iter().map(|a| a * a).sum::<f64>(); 1. / (s + eps_in).sqrt() };
        let mut o = vec![0f64; GDN_Z];
        for h in 0..GDN_HV {
            let hk = h % GDN_HK;
            let q = &cv[hk * GDN_S..(hk + 1) * GDN_S];
            let k = &cv[(GDN_HK + hk) * GDN_S..(GDN_HK + hk + 1) * GDN_S];
            let v = &cv[(2 * GDN_HK + h) * GDN_S..(2 * GDN_HK + h + 1) * GDN_S];
            let (qn, kn) = (norm1(q, EPS) / (GDN_S as f64).sqrt(), norm1(k, EPS));
            let q: Vec<f64> = q.iter().map(|a| a * qn).collect();
            let k: Vec<f64> = k.iter().map(|a| a * kn).collect();
            let beta = sig(y[GDN_CH + GDN_Z + h]);
            let al = y[GDN_CH + GDN_Z + GDN_HV + h] + self.dt[h];
            let decay = (if al > 20. { al } else { (1. + al.exp()).ln() } * self.a[h]).exp();
            let s = &mut st.ssm[h * GDN_S * GDN_S..(h + 1) * GDN_S * GDN_S];
            for c in 0..GDN_S {
                let row = &mut s[c * GDN_S..(c + 1) * GDN_S];
                for e in row.iter_mut() { *e *= decay; }
                let sk: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                let d = (v[c] - sk) * beta;
                for (e, kk) in row.iter_mut().zip(&k) { *e += kk * d; }
                o[h * GDN_S + c] = row.iter().zip(&q).map(|(a, b)| a * b).sum();
            }
            // the gated norm
            let hd = &mut o[h * GDN_S..(h + 1) * GDN_S];
            let inv = 1. / (hd.iter().map(|a| a * a).sum::<f64>() / GDN_S as f64 + EPS).sqrt();
            for (i, e) in hd.iter_mut().enumerate() { *e = *e * inv * self.norm[i] * sig(y[GDN_CH + h * GDN_S + i]); }
        }
        (0..HC_D).map(|r| self.wout[r * GDN_Z..(r + 1) * GDN_Z].iter().zip(&o).map(|(w, x)| w * x).sum()).collect()
    }
}

fn bytes(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<u8> { let mut v = vec![0u8; n]; g.read_bytes(b, 0, &mut v).unwrap(); v }
fn f32_of(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }

fn rel(a: &[f32], b: &[f64]) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) { e += (*x as f64 - y).powi(2); n += y * y; }
    (e / n).sqrt()
}

fn quant(g: &CudaGpu, x: &[f32], act: &PqAct) {
    let xd = g.upload(x);
    let enc = g.begin();
    g.dispatch(&enc, "pq_quant2", &[(&xd, 0), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[x.len() as u32], [(x.len() / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    g.sync().unwrap();
}

fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }
fn layers() -> Vec<usize> { std::env::var("OJAS_Q4_LAYERS").unwrap_or("0,1".into()).split(',').map(|v| v.parse().unwrap()).collect() }

/// A layer's state to start from: small values, as a sequence's after some tokens.
fn start(g: &CudaGpu) -> (GdnState, CpuState) {
    let mut r = rng(21);
    let mut st = GdnState::alloc(g, 1).unwrap();
    let ssm: Vec<f32> = (0..GDN_HV * GDN_S * GDN_S).map(|_| 0.02 * r()).collect();
    let taps: Vec<f32> = (0..3 * GDN_CH).map(|_| 0.6 * r()).collect();
    g.write_bytes(&mut st.ssm, 0, &ssm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    g.write_bytes(&mut st.conv, 0, &taps.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    (st, CpuState { ssm: ssm.iter().map(|v| *v as f64).collect(), taps: taps.iter().map(|v| *v as f64).collect() })
}

/// What the layer holds: state, then taps.
fn held(g: &CudaGpu, st: &GdnState) -> Vec<u8> {
    let mut v = bytes(g, &st.ssm, 4 * GDN_HV * GDN_S * GDN_S);
    v.extend(bytes(g, &st.conv, 4 * 3 * GDN_CH));
    v
}

fn rows(n: usize, seed: u64) -> Vec<f32> { let mut r = rng(seed); (0..n * HC_D).map(|_| 0.8 * r()).collect() }

#[test]
#[ignore]
fn matches_the_cpu() {
    let g = gpu();
    let mut f = open();
    for l in layers() {
        let (cpu, layer) = (Cpu::load(&mut f, l), GdnLayer::load(&g, &mut f, l).unwrap());
        let (mut st, mut cs) = start(&g);
        let sc = GdnScratch::alloc(&g, 16).unwrap();
        let act = PqAct::alloc(&g, 16 * HC_D).unwrap();
        let out = g.alloc_bytes(4 * 16 * HC_D).unwrap();
        let x = rows(4, 5 + l as u64);
        for t in 0..4 {
            quant(&g, &x[t * HC_D..(t + 1) * HC_D], &act);
            st.feed(&g, 1, None).unwrap();
            layer.forward(&sc, &st, &act, (&out, 0), 1, None, &eager(&g)).unwrap();
            g.sync().unwrap();
            let want = cpu.step(&x[t * HC_D..(t + 1) * HC_D], &mut cs);
            let e = rel(&f32_of(&bytes(&g, &out, 4 * HC_D)), &want);
            let es = rel(&f32_of(&bytes(&g, &st.ssm, 4 * GDN_HV * GDN_S * GDN_S)), &cs.ssm);
            let ec = rel(&f32_of(&bytes(&g, &st.conv, 4 * 3 * GDN_CH)), &cs.taps);
            println!("layer {l} row {t}: error of the output {e:.1e}, of the state {es:.1e}, of the taps {ec:.1e}");
            assert!(e < 2e-3 && es < 2e-3 && ec < 1e-4, "layer {l} row {t}");
        }
    }
}

#[test]
#[ignore]
fn rows_together_keep_their_bits() {
    let g = gpu();
    let mut f = open();
    for l in layers() {
        let layer = GdnLayer::load(&g, &mut f, l).unwrap();
        let sc = GdnScratch::alloc(&g, 16).unwrap();
        let act = PqAct::alloc(&g, 16 * HC_D).unwrap();
        let x = rows(16, 40 + l as u64);
        // one row at a time: the outputs, and the state after each
        let (mut st, _) = start(&g);
        let out = g.alloc_bytes(4 * 16 * HC_D).unwrap();
        let mut seq = Vec::new();
        let mut held_after = vec![held(&g, &st)];
        for t in 0..16 {
            quant(&g, &x[t * HC_D..(t + 1) * HC_D], &act);
            st.feed(&g, 1, None).unwrap();
            layer.forward(&sc, &st, &act, (&out, (4 * t * HC_D) as u64), 1, None, &eager(&g)).unwrap();
            g.sync().unwrap();
            held_after.push(held(&g, &st));
        }
        seq.extend(bytes(&g, &out, 4 * 16 * HC_D));
        for m in [1usize, 2, 8, 16] {
            // m rows in one step that keeps them; the others not touching the state until settled
            let (mut st2, _) = start(&g);
            quant(&g, &x[..m * HC_D], &act);
            let out2 = g.alloc_bytes(4 * 16 * HC_D).unwrap();
            st2.feed(&g, m, Some(Keep { count: 0, write: false, fresh: true })).unwrap();
            layer.forward(&sc, &st2, &act, (&out2, 0), m, Some(Keep { count: 0, write: false, fresh: true }), &eager(&g)).unwrap();
            g.sync().unwrap();
            assert_eq!(bytes(&g, &out2, 4 * m * HC_D), seq[..4 * m * HC_D], "layer {l}: outputs of {m} rows kept");
            assert_eq!(held(&g, &st2), held_after[0], "layer {l}: a step that keeps its rows left the state alone");
            for take in [m, m / 2, 0] {
                let (mut st3, _) = start(&g);
                st3.feed(&g, m, Some(Keep { count: 0, write: false, fresh: true })).unwrap();
                layer.forward(&sc, &st3, &act, (&out2, 0), m, Some(Keep { count: 0, write: false, fresh: true }), &eager(&g)).unwrap();
                GdnLayer::settle(&g, &mut st3, take as u32, &eager(&g)).unwrap();
                g.sync().unwrap();
                assert!(held(&g, &st3) == held_after[take], "layer {l}: the state after {take} of {m} rows kept");
            }
            // the same without keeping them
            let (mut st4, _) = start(&g);
            st4.feed(&g, m, None).unwrap();
            layer.forward(&sc, &st4, &act, (&out2, 0), m, None, &eager(&g)).unwrap();
            g.sync().unwrap();
            assert_eq!(bytes(&g, &out2, 4 * m * HC_D), seq[..4 * m * HC_D], "layer {l}: outputs of {m} rows");
            assert!(held(&g, &st4) == held_after[m], "layer {l}: the state after {m} rows");
        }
        // two steps that keep, the second on top of the first
        let (mut st5, _) = start(&g);
        quant(&g, &x[..5 * HC_D], &act);
        st5.feed(&g, 5, Some(Keep { count: 0, write: false, fresh: true })).unwrap();
        layer.forward(&sc, &st5, &act, (&out, 0), 5, Some(Keep { count: 0, write: false, fresh: true }), &eager(&g)).unwrap();
        quant(&g, &x[5 * HC_D..10 * HC_D], &act);
        let out5 = g.alloc_bytes(4 * 16 * HC_D).unwrap();
        st5.feed(&g, 5, Some(Keep { count: 5, write: false, fresh: false })).unwrap();
        layer.forward(&sc, &st5, &act, (&out5, 0), 5, Some(Keep { count: 5, write: false, fresh: false }), &eager(&g)).unwrap();
        g.sync().unwrap();
        assert_eq!(bytes(&g, &out5, 4 * 5 * HC_D), seq[4 * 5 * HC_D..4 * 10 * HC_D], "layer {l}: five rows on five kept");
        GdnLayer::settle(&g, &mut st5, 10, &eager(&g)).unwrap();
        g.sync().unwrap();
        assert!(held(&g, &st5) == held_after[10], "layer {l}: the state after ten rows in two steps");
        println!("layer {l}: bits equal at 1, 2, 8 and 16 rows, and the states after any prefix");
    }
}

/// Thirty layers (the mix of the layers given, over their own states), a step of `m` rows, recorded.
#[test]
#[ignore]
fn speed() {
    let g = gpu();
    let mut f = open();
    let ls = layers();
    let layers: Vec<GdnLayer> = ls.iter().map(|l| GdnLayer::load(&g, &mut f, *l).unwrap()).collect();
    let mut states: Vec<GdnState> = (0..layers.len()).map(|_| GdnState::alloc(&g, 1).unwrap()).collect();
    let mb: f64 = layers.iter().map(|l| l.bytes() as f64).sum::<f64>() / layers.len() as f64;
    let ms: Vec<usize> = std::env::var("OJAS_Q4_ROWS").unwrap_or("1,2,4,8,16".into()).split(',').map(|v| v.parse().unwrap()).collect();
    for m in ms {
        let sc = GdnScratch::alloc(&g, 16).unwrap();
        let act = PqAct::alloc(&g, 16 * HC_D).unwrap();
        quant(&g, &rows(m, 9), &act);
        let out = g.alloc_bytes(4 * 16 * HC_D).unwrap();
        for keep in [None, Some(Keep { count: 0, write: false, fresh: true })] {
            for st in states.iter_mut() { st.feed(&g, m, keep).unwrap(); }
            let rec = g.capture(&mut |enc| {
                let launch = |n: &str, b: &[(&CuBuf, u64)], v: &[u32], gr: [u32; 3], bl: [u32; 3]| g.dispatch(enc, n, b, v, gr, bl);
                for i in 0..30 {
                    let j = i % layers.len();
                    layers[j].forward(&sc, &states[j], &act, (&out, 0), m, keep, &launch)?;
                }
                Ok(())
            }).unwrap().expect("a recording");
            let mut t: Vec<f64> = (0..100).map(|_| { let t = std::time::Instant::now(); g.replay(&rec).unwrap(); g.sync().unwrap(); t.elapsed().as_secs_f64() * 1e6 / 30. }).collect();
            t.sort_by(f64::total_cmp);
            println!("{m:3} rows{}: {:.1} us a layer (best {:.1}), {:.2} ms for thirty; weights {:.1} MB a layer", if keep.is_some() { ", kept" } else { "" }, t[t.len() / 2], t[0], t[t.len() / 2] * 30. / 1e3, mb / 1e6);
        }
    }
}
