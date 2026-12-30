//! Attention over eight-bit keys and values against an f64 reference that quantises them itself.
//! GPU-only: `cargo test --release -p ojas-cuda --test keys8 -- --ignored --nocapture`
use half::f16;
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::{kernels::keys8::row_bytes, CuBuf, CudaGpu};

const HD: usize = 256;
const EPS: f32 = 1e-6;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("keys8").unwrap();
    g
}

struct Random(u32);
impl Random {
    fn next(&mut self) -> f32 { self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223); ((self.0 >> 9) as f32 / (1 << 22) as f32) - 1.0 }
    /// Values whose size differs from one 64 of them to the next, some of them all zero.
    fn row(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n / 64).flat_map(|b| { let a = if b % 7 == 3 { 0.0 } else { size * (0.1 + self.next().abs()) }; (0..64).map(|_| a * self.next()).collect::<Vec<_>>() }).collect()
    }
}

/// A cache row of these values, and what it says they are.
fn quantise(x: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let (mut codes, mut scales, mut back) = (Vec::new(), Vec::new(), Vec::new());
    for b in x.chunks(64) {
        let s = f16::from_f32(b.iter().fold(0f32, |m, v| m.max(v.abs())) * (1.0 / 127.0));
        for v in b {
            let c = if s.to_f32() > 0.0 { (v / s.to_f32()).round_ties_even().clamp(-127.0, 127.0) as i8 } else { 0 };
            codes.push(c as u8);
            back.push(c as f64 * s.to_f64());
        }
        scales.extend(s.to_bits().to_le_bytes());
    }
    codes.extend(scales);
    codes.resize(row_bytes(x.len()), 0);
    (codes, back)
}

fn read_bytes(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<u8> { let mut o = vec![0u8; n]; g.read_bytes(b, 0, &mut o).unwrap(); o }

/// The values of a cache row and the scale of each.
fn values(row: &[u8], kvd: usize) -> Vec<(f64, f64)> {
    (0..kvd).map(|i| { let at = kvd + i / 64 * 2; let s = f16::from_bits(u16::from_le_bytes([row[at], row[at + 1]])).to_f64(); (row[i] as i8 as f64 * s, s) }).collect()
}

fn attend(q: &[f64], k: &[Vec<f64>], v: &[Vec<f64>], at: usize) -> Vec<f64> {
    let sc: Vec<f64> = k.iter().map(|k| k[at..at + q.len()].iter().zip(q).map(|(k, q)| k * q).sum::<f64>() / (q.len() as f64).sqrt()).collect();
    let mx = sc.iter().fold(f64::MIN, |a, b| a.max(*b));
    let z: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
    (0..q.len()).map(|c| sc.iter().zip(v).map(|(x, v)| (x - mx).exp() * v[at + c]).sum::<f64>() / z).collect()
}

/// RMSNorm with weights.
fn normed(x: &[f32], w: &[f32]) -> Vec<f64> {
    let r = (x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64 + EPS as f64).sqrt();
    x.iter().zip(w).map(|(v, w)| *v as f64 / r * *w as f64).collect()
}

/// A stored row is the wanted one but for half a step of its scale. What is wanted may be rounded to f16, as
/// the scale is: 2^-11 of the largest value each, or 0.06 steps.
fn stored(got: &[u8], want: &[f64], what: &str) {
    let kvd = want.len();
    for (b, (g, w)) in values(got, kvd).chunks(64).zip(want.chunks(64)).enumerate() {
        let mx = w.iter().fold(0f64, |m, v| m.max(v.abs()));
        assert!((g[0].1 - mx / 127.0).abs() <= mx / 127.0 / 1024.0 + 6e-8, "{what}, block {b}: scale {} for {mx}", g[0].1);
        for (i, ((x, s), w)) in g.iter().zip(w).enumerate() { assert!((x - w).abs() <= s * 0.63 + 1e-6, "{what}, block {b}, value {i}: {x} for {w}, scale {s}"); }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn chunk_attention_matches_f64() {
    let g = gpu();
    let mut r = Random(12345);
    for (m, base, nh, nkv) in [(1usize, 0usize, 24usize, 4usize), (5, 40, 24, 4), (40, 0, 2, 2), (77, 53, 6, 2), (33, 300, 3, 1), (130, 200, 24, 4)] {
        let (total, kvd, qd) = (base + m, nkv * HD, nh * HD);
        let q: Vec<f32> = (0..m * qd).map(|_| 6.0 * r.next()).collect();
        let mut cache = |a: f32| -> (Vec<u8>, Vec<Vec<f64>>) { let (b, v): (Vec<_>, Vec<_>) = (0..total + 3).map(|_| quantise(&r.row(kvd, a))).unzip(); (b.concat(), v) };
        let ((kb, k), (vb, v)) = (cache(3.0), cache(2.0));
        // the products take what a code stands for in f16, as they do the queries
        let half = |x: &[Vec<f64>]| -> Vec<Vec<f64>> { x.iter().map(|r| r.iter().map(|v| f16::from_f32(*v as f32).to_f64()).collect()).collect() };
        let (kh, vh) = (half(&k), half(&v));
        let (dq, dk, dv) = (g.upload(&q), g.upload_bytes(&kb).unwrap(), g.upload_bytes(&vb).unwrap());
        let ctl = g.upload(&[base as u32, total as u32, 0, 0].map(f32::from_bits));
        let out = g.upload(&vec![0f32; m * qd]);
        let enc = g.begin();
        g.dispatch(&enc, "q35_attn_pack_k8", &[(&dq, 0), (&dk, 0), (&dv, 0), (&out, 0), (&ctl, 0)], &[kvd as u32, m as u32, (nh / nkv) as u32, nh as u32, (1.0 / (HD as f32).sqrt()).to_bits()],
            [((m * nh / nkv).div_ceil(64) * nkv) as u32, 1, 1], [128, 1, 1]).unwrap();
        g.submit(enc).unwrap();
        let mut o = vec![0f32; m * qd];
        g.read(&out, &mut o);
        let (mut worst, mut exact) = (0f64, 0f64);
        for i in 0..m {
            for h in 0..nh {
                let at = i * qd + h * HD;
                let qh: Vec<f64> = q[at..at + HD].iter().map(|x| f16::from_f32(*x).to_f64()).collect();
                let q: Vec<f64> = q[at..at + HD].iter().map(|x| *x as f64).collect();
                let kv = h / (nh / nkv) * HD;
                let (want, plain) = (attend(&qh, &kh[..base + i + 1], &vh, kv), attend(&q, &k[..base + i + 1], &v, kv));
                for ((o, w), p) in o[at..at + HD].iter().zip(&want).zip(&plain) { worst = worst.max((*o as f64 - w).abs()); exact = exact.max((*o as f64 - p).abs()); }
            }
        }
        println!("{m} rows after {base}, {nh}/{nkv} heads: largest error {worst:.1e}, {exact:.1e} without the rounding to f16");
        assert!(worst < 1e-3, "error {worst}");
    }
}

/// The rows a step stores are the quantised ones, and what it answers is the attention over them.
#[test]
#[ignore = "needs a CUDA device"]
fn step_attention_matches_f64() {
    let g = gpu();
    let mut r = Random(99);
    for (m, base, nh, nkv) in [(1usize, 0usize, 24usize, 4usize), (1, 700, 24, 4), (4, 95, 24, 4), (3, 31, 6, 2)] {
        let (total, kvd, qd) = (base + m, nkv * HD, nh * HD);
        let (bk, bv): (Vec<_>, Vec<_>) = (0..total).map(|_| (quantise(&r.row(kvd, 3.0)), quantise(&r.row(kvd, 2.0)))).unzip();
        let (kb, mut k): (Vec<_>, Vec<_>) = bk.into_iter().unzip();
        let (vb, mut v): (Vec<_>, Vec<_>) = bv.into_iter().unzip();
        let (qw, kw): (Vec<f32>, Vec<f32>) = (0..HD).map(|_| (2.0 + r.next(), 1.5 + r.next())).unzip();
        let src: Vec<f32> = (0..m).flat_map(|_| { let mut s = r.row(2 * qd, 1.0); s.extend(r.row(kvd, 1.0)); s.extend(r.row(kvd, 2.0)); s }).collect();
        let rs = 2 * (qd + kvd);
        for i in 0..m {
            let row = &src[i * rs..][..rs];
            k[base + i] = (0..nkv).flat_map(|h| normed(&row[2 * qd + h * HD..][..HD], &kw)).collect();
            v[base + i] = row[2 * qd + kvd..].iter().map(|x| *x as f64).collect();
        }
        for name in ["q35_attn_step_k8"] {
            let (dk, dv) = (g.upload_bytes(&kb.concat()).unwrap(), g.upload_bytes(&vb.concat()).unwrap());
            let turn: Vec<f32> = (0..m * 32).flat_map(|_| [1.0, 0.0]).collect();
            let f = |n: usize| g.upload(&vec![0f32; n]);
            let (ds, dqw, dkw, rot, po, pml, cnt, act) = (g.upload(&src), g.upload(&qw), g.upload(&kw), g.upload(&turn), f(m * qd), f(2 * m * nh), f(16 * nkv), f(3 * m * qd));
            let ctl = g.upload(&[base as u32, total as u32, 0, 0].map(f32::from_bits));
            let enc = g.begin();
            g.dispatch(&enc, name, &[(&ds, 0), (&dqw, 0), (&dkw, 0), (&rot, 0), (&dk, 0), (&dv, 0), (&po, 0), (&pml, 0), (&ctl, 0), (&cnt, 0), (&act, 0), (&act, (4 * m * qd) as u64), (&act, (8 * m * qd) as u64)],
                &[nh as u32, nkv as u32, m as u32, total.next_multiple_of(32) as u32, 0, EPS.to_bits(), (1.0 / (HD as f32).sqrt()).to_bits()],
                [m.div_ceil(4) as u32, nkv as u32, 1], [(32 * nh / nkv * m) as u32, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            let n = row_bytes(kvd);
            let (gk, gv) = (read_bytes(&g, &dk, total * n), read_bytes(&g, &dv, total * n));
            assert!(gk[..base * n] == kb.concat()[..base * n] && gv[..base * n] == vb.concat()[..base * n], "earlier rows changed");
            let (mut sk, mut sv) = (k.clone(), v.clone());
            for t in base..total {
                stored(&gk[t * n..][..n], &k[t], "keys");
                stored(&gv[t * n..][..n], &v[t], "values");
                sk[t] = values(&gk[t * n..][..n], kvd).iter().map(|x| x.0).collect();
                sv[t] = values(&gv[t * n..][..n], kvd).iter().map(|x| x.0).collect();
            }
            // one split: its sums over its weights are the answer
            let (mut sums, mut weights) = (vec![0f32; m * qd], vec![0f32; 2 * m * nh]);
            g.read(&po, &mut sums); g.read(&pml, &mut weights);
            let mut worst = 0f64;
            for i in 0..m {
                for h in 0..nh {
                    let q = normed(&src[i * rs + 2 * h * HD..][..HD], &qw);
                    let want = attend(&q, &sk[..base + i + 1], &sv, h / (nh / nkv) * HD);
                    let l = weights[2 * (i * nh + h) + 1] as f64;
                    for (o, w) in sums[(i * nh + h) * HD..][..HD].iter().zip(&want) { worst = worst.max((*o as f64 / l - w).abs()); }
                }
            }
            println!("{name}: {m} rows after {base}, {nh}/{nkv} heads: largest error {worst:.1e}");
            assert!(worst < 2e-5, "error {worst}");
        }
    }
}

/// What a prompt's prologue stores: the rows the f16 one stores, quantised.
#[test]
#[ignore = "needs a CUDA device"]
fn a_prompt_stores_what_it_stores_in_f16() {
    let mut g = gpu();
    g.ensure_family("qwen35").unwrap();
    let mut r = Random(5);
    let (m, base, nh, nkv) = (37usize, 11usize, 24usize, 4usize);
    let (kvd, qd) = (nkv * HD, nh * HD);
    let (qf, kin, vin) = (g.upload(&r.row(m * 2 * qd, 1.0)), g.upload(&r.row(m * kvd, 1.0)), g.upload(&r.row(m * kvd, 2.0)));
    let w = g.upload(&(0..HD).map(|_| 1.5 + r.next()).collect::<Vec<_>>());
    let mpos = g.upload(&(0..m).flat_map(|i| [(base + i) as u32, (base + i) as u32, (base + i) as u32, 0].map(f32::from_bits)).collect::<Vec<_>>());
    let ctl = g.upload(&[base as u32, (base + m) as u32, 0, 0].map(f32::from_bits));
    let mut run = |name: &str, row: usize| {
        let c = |n: usize| g.upload_bytes(&vec![0u8; n]).unwrap();
        let (q, k, v) = (c(4 * m * qd), c((base + m) * row), c((base + m) * row));
        let enc = g.begin();
        g.dispatch(&enc, name, &[(&qf, 0), (&kin, 0), (&vin, 0), (&w, 0), (&w, 0), (&mpos, 0), (&q, 0), (&k, 0), (&v, 0), (&ctl, 0)],
            &[HD as u32, nh as u32, nkv as u32, 64, m as u32, 11, 11, 10, 0, 2, 1e7f32.to_bits(), EPS.to_bits()], [(m * (nh + 2 * nkv)).div_ceil(4) as u32, 1, 1], [128, 1, 1]).unwrap();
        g.submit(enc).unwrap();
        [read_bytes(&g, &q, 4 * m * qd), read_bytes(&g, &k, (base + m) * row), read_bytes(&g, &v, (base + m) * row)]
    };
    let (h, c) = (run("q35_qk_prep_h", 2 * kvd), run("q35_qk_prep_k8", row_bytes(kvd)));
    assert!(h[0] == c[0] && h[0].iter().any(|&b| b != 0), "queries");
    for (what, h, c) in [("keys", &h[1], &c[1]), ("values", &h[2], &c[2])] {
        for t in base..base + m {
            let want: Vec<f64> = h[t * 2 * kvd..][..2 * kvd].chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f64()).collect();
            stored(&c[t * row_bytes(kvd)..][..row_bytes(kvd)], &want, what);
        }
    }
}

/// The draft model's kernels: what they store is what they store in f16, quantised, the joined ones and those of
/// several slots alike, and what they answer is the attention over a window of it.
#[test]
#[ignore = "needs a CUDA device"]
fn draft_kernels_match_f64() {
    const HD: usize = 128;
    let mut g = gpu();
    for f in ["dflash", "qwen35"] { g.ensure_family(f).unwrap(); }
    let mut r = Random(31);
    let (nh, nkv, theta) = (32usize, 8usize, 1e7f32.to_bits());
    let (kvd, qd, rows) = (nkv * HD, nh * HD, 9usize);
    let (n, wide) = (row_bytes(kvd), qd + 2 * kvd);
    let words = |v: &[u32]| g.upload(&v.iter().map(|x| f32::from_bits(*x)).collect::<Vec<_>>());
    let c = |n: usize| g.upload_bytes(&vec![0u8; n]).unwrap();
    let run = |name: &str, b: &[(&CuBuf, u64)], k: &[u32], grid: [u32; 3], block: u32| { let e = g.begin(); g.dispatch(&e, name, b, k, grid, [block, 1, 1]).unwrap(); g.submit(e).unwrap(); };
    let (src, qw, kw) = (g.upload(&r.row(rows * wide, 2.0)), g.upload(&(0..HD).map(|_| 1.5 + r.next()).collect::<Vec<_>>()), g.upload(&(0..HD).map(|_| 1.5 + r.next()).collect::<Vec<_>>()));
    // rows 5.. of slot 1 of 40 rows each: to the kernels of one sequence, cache row 45
    let (slot_rows, base, pos) = (40usize, 5usize, 1000u32);
    let ctl = words(&[pos, (slot_rows + base) as u32]);
    let tab = words(&(0..rows).flat_map(|i| [pos + i as u32, (base + i) as u32, 1, 0, 0, 0, 0, 0]).collect::<Vec<_>>());
    let all = |row: usize| (c(4 * rows * qd), c(2 * slot_rows * row), c(2 * slot_rows * row));
    let k = [rows as u32, wide as u32, nh as u32, nkv as u32, HD as u32, theta, EPS.to_bits()];
    let joined = |name: &str, from: &CuBuf, row: usize, slots: bool| {
        let (q, kc, vc) = all(row);
        let mut k = k.to_vec();
        if slots { k.push(slot_rows as u32); }
        run(name, &[(&src, 0), (&qw, 0), (&kw, 0), (from, 0), (&q, 0), (&kc, 0), (&vc, 0)], &k, [(rows * (nh + 2 * nkv)).div_ceil(4) as u32, 1, 1], 128);
        [read_bytes(&g, &q, 4 * rows * qd), read_bytes(&g, &kc, 2 * slot_rows * row), read_bytes(&g, &vc, 2 * slot_rows * row)]
    };
    let single = |name: &str, from: &CuBuf, slots: bool| {
        let (q, kc, vc) = all(n);
        for (to, col, flags) in [(&kc, qd, 3u32), (&vc, qd + kvd, 2)] {
            let mut k = vec![rows as u32, wide as u32, col as u32, nkv as u32, HD as u32, theta, EPS.to_bits(), flags];
            if slots { k.push(slot_rows as u32); }
            run(name, &[(&src, 0), (&kw, 0), (from, 0), (&q, 0), (to, 0)], &k, [(rows * nkv).div_ceil(4) as u32, 1, 1], 128);
        }
        [read_bytes(&g, &kc, 2 * slot_rows * n), read_bytes(&g, &vc, 2 * slot_rows * n)]
    };
    let (h, b) = (joined("dflash_qkv", &ctl, 2 * kvd, false), joined("dflash_qkv_k8", &ctl, n, false));
    assert!(h[0] == b[0] && h[0].iter().any(|&x| x != 0), "queries");
    for (what, h, b) in [("keys", &h[1], &b[1]), ("values", &h[2], &b[2])] {
        for t in 0..2 * slot_rows {
            if !(slot_rows + base..slot_rows + base + rows).contains(&t) { assert!(b[t * n..][..n].iter().all(|&x| x == 0), "{what}: row {t} written"); continue; }
            let want: Vec<f64> = h[t * 2 * kvd..][..2 * kvd].chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f64()).collect();
            stored(&b[t * n..][..n], &want, what);
        }
    }
    assert!(joined("dflash_qkv_slots_k8", &tab, n, true) == b, "several slots");
    assert!(single("dflash_heads_k8", &ctl, false)[..] == b[1..] && single("dflash_heads_slots_k8", &tab, true)[..] == b[1..], "a projection at a time");

    // a block of m rows, all of which see the rows from `low` on, in splits
    for (m, low, total, split) in [(1usize, 0usize, 1usize, 32usize), (3, 7, 90, 32), (8, 40, 300, 64), (11, 0, 257, 288)] {
        let q: Vec<f32> = (0..m * qd).map(|_| 3.0 * r.next()).collect();
        let mut cache = |a: f32| -> (Vec<u8>, Vec<Vec<f64>>) { let (b, v): (Vec<_>, Vec<_>) = (0..low + total).map(|_| quantise(&r.row(kvd, a))).unzip(); (b.concat(), v) };
        let ((kb, kv), (vb, vv)) = (cache(3.0), cache(2.0));
        let (dq, dk, dv) = (g.upload(&q), g.upload_bytes(&kb).unwrap(), g.upload_bytes(&vb).unwrap());
        let scale = (1.0 / (HD as f32).sqrt()).to_bits();
        for name in ["q35_attn_128_w8_k8", "dflash_attn_slots_k8"] {
            let lone = name.starts_with("q35");
            let splits = if lone { total.div_ceil(split) } else { total.div_ceil(split).max(2) };
            let (out, po, pml) = (c(4 * m * qd), c(4 * splits * m * qd), c(8 * splits * m * nh));
            if lone {
                let (_, grid, block) = ojas_cuda::kernels::qwen35::few_rows_launch(HD, 4, m, nkv as u32, splits as u32).unwrap();
                let at = (low * n) as u64;
                run(name, &[(&dq, 0), (&dk, at), (&dv, at), (&out, 0), (&po, 0), (&pml, 0), (&words(&[0, total as u32]), 0)], &[kvd as u32, m as u32, 4, nh as u32, split as u32, 0, scale], grid, block[0]);
            } else {
                let tab = words(&(0..m).flat_map(|_| [0, 0, 0, low as u32, (low + total) as u32, 0, 0, 0]).collect::<Vec<_>>());
                run(name, &[(&dq, 0), (&dk, 0), (&dv, 0), (&po, 0), (&pml, 0), (&tab, 0)], &[nh as u32, 4, kvd as u32, (low + total) as u32, split as u32, scale], [m as u32, nh as u32, splits as u32], 256);
            }
            let mut o = vec![0f32; m * qd];
            if lone && splits == 1 { g.read(&out, &mut o); } else {
                let (mut sums, mut weights) = (vec![0f32; splits * m * qd], vec![0f32; 2 * splits * m * nh]);
                g.read(&po, &mut sums); g.read(&pml, &mut weights);
                for p in 0..m * nh {
                    let w = |z: usize| (weights[2 * (z * m * nh + p)] as f64, weights[2 * (z * m * nh + p) + 1] as f64);
                    let mx = (0..splits).map(|z| w(z).0).fold(f64::MIN, f64::max);
                    let den: f64 = (0..splits).map(|z| w(z).1 * (w(z).0 - mx).exp()).sum();
                    for i in 0..HD { o[p * HD + i] = ((0..splits).map(|z| sums[(z * m * nh + p) * HD + i] as f64 * (w(z).0 - mx).exp()).sum::<f64>() / den) as f32; }
                }
            }
            let mut worst = 0f64;
            for i in 0..m {
                for h in 0..nh {
                    let at = i * qd + h * HD;
                    let q: Vec<f64> = q[at..at + HD].iter().map(|x| *x as f64).collect();
                    for (o, w) in o[at..at + HD].iter().zip(attend(&q, &kv[low..], &vv[low..], h / 4 * HD)) { worst = worst.max((*o as f64 - w).abs()); }
                }
            }
            println!("{name}: {m} rows, {total} keys from {low}, {splits} splits: largest error {worst:.1e}");
            assert!(worst < 2e-5, "error {worst}");
        }
    }
}

/// A layer's attention in f16 and in eight bits: a chunk's and a step's.
#[test]
#[ignore = "a timing"]
fn attention_times() {
    let mut g = gpu();
    for f in ["qwen35", "step"] { g.ensure_family(f).unwrap(); }
    let (nh, nkv) = (24usize, 4usize);
    let (kvd, qd, scale) = (nkv * HD, nh * HD, (1.0 / (HD as f32).sqrt()).to_bits());
    let us = |f: &dyn Fn()| { f(); let mut v: Vec<f64> = (0..7).map(|_| { let t = std::time::Instant::now(); for _ in 0..20 { f(); } g.sync().unwrap(); t.elapsed().as_secs_f64() * 5e4 }).collect(); v.sort_by(f64::total_cmp); v[3] };
    let f = |n: usize| g.upload(&vec![0.01f32; n]);
    for (m, base) in [(1024usize, 0usize), (1024, 3072), (1024, 15360), (1, 1000), (1, 4000), (1, 16000), (4, 4000)] {
        let total = base + m;
        let (k, v) = (f(total * kvd / 2), f(total * kvd / 2));
        let ctl = g.upload(&[base as u32, total as u32, 0, 0].map(f32::from_bits));
        let mut line = format!("{m} rows after {base}:");
        if m > 16 {
            let (q, out) = (f(m * qd), f(m * qd));
            for name in ["q35_attn_pack_256", "q35_attn_pack_k8"] {
                line += &format!(" {name} {:.0} us", us(&|| { let e = g.begin(); g.dispatch(&e, name, &[(&q, 0), (&k, 0), (&v, 0), (&out, 0), (&ctl, 0)], &[kvd as u32, m as u32, 6, nh as u32, scale], [(m * 6).div_ceil(64) as u32 * 4, 1, 1], [128, 1, 1]).unwrap(); g.submit(e).unwrap(); }));
            }
        } else {
            let zero = |n: usize| g.upload(&vec![0f32; n]);
            let (src, w, rot, po, pml, cnt, act) = (f(m * 2 * (qd + kvd)), f(HD), f(m * 64), f(64 * m * qd), f(128 * m * nh), zero(64), f(3 * m * qd));
            for name in ["q35_attn_step_h", "q35_attn_step_k8"] {
                line += &format!(" {name} {:.1} us", us(&|| { let e = g.begin(); g.dispatch(&e, name, &[(&src, 0), (&w, 0), (&w, 0), (&rot, 0), (&k, 0), (&v, 0), (&po, 0), (&pml, 0), (&ctl, 0), (&cnt, 0), (&act, 0), (&act, (4 * m * qd) as u64), (&act, (8 * m * qd) as u64)],
                    &[nh as u32, nkv as u32, m as u32, 0, 0, EPS.to_bits(), scale], [1, 4, 64], [(192 * m) as u32, 1, 1]).unwrap(); g.submit(e).unwrap(); }));
            }
        }
        println!("{line}");
    }
}
