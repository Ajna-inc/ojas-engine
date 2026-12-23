//! `q35_attn_mma_256`, a chunk's attention on the tensor cores, against an f64 reference and
//! beside the f32 kernel it replaces for long chunks.
//! GPU-only: `cargo test --release -p ojas-cuda --test qwen35_attn -- --ignored --nocapture`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::{CuBuf, CudaGpu};

const HD: usize = 256;

#[test]
#[ignore = "needs a CUDA device"]
fn chunk_attention_matches_f64() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("qwen35").unwrap();
    let mut s = 12345u32;
    let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 22) as f32) - 1.0 };
    for (m, base, nh, nkv) in [(32usize, 0usize, 6usize, 2usize), (40, 0, 2, 2), (77, 53, 6, 2), (33, 300, 3, 1)] {
        let (total, kvd, qd, scale) = (base + m, nkv * HD, nh * HD, 1.0 / (HD as f32).sqrt());
        let q: Vec<f32> = (0..m * qd).map(|_| 6.0 * r()).collect();
        let mut half = |n: usize, a: f32| -> Vec<half::f16> { (0..n).map(|_| half::f16::from_f32(a * r())).collect() };
        let (k, v) = (half((total + 3) * kvd, 3.0), half((total + 3) * kvd, 2.0));
        let bytes = |x: &[half::f16]| x.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect::<Vec<u8>>();
        let (dq, dk, dv) = (g.upload(&q), g.upload_bytes(&bytes(&k)).unwrap(), g.upload_bytes(&bytes(&v)).unwrap());
        let ctl = g.upload(&[base as u32, total as u32, 0, 0].map(f32::from_bits));
        let (a, b, none) = (g.upload(&vec![0f32; m * qd]), g.upload(&vec![0f32; m * qd]), g.upload(&[0f32; 4]));
        let run = |n: &str, bufs: &[(&CuBuf, u64)], c: &[u32], gr: [u32; 3], bl: u32| {
            let enc = g.begin(); g.dispatch(&enc, n, bufs, c, gr, [bl, 1, 1]).unwrap(); g.submit(enc).unwrap();
        };
        let (mu, grp) = (m as u32, (nh / nkv) as u32);
        run("q35_attn_mma_256", &[(&dq, 0), (&dk, 0), (&dv, 0), (&a, 0), (&ctl, 0)], &[kvd as u32, mu, grp, nh as u32, scale.to_bits()],
            [mu.div_ceil(32), nh as u32, 1], 64);
        run("q35_attn_256_h", &[(&dq, 0), (&dk, 0), (&dv, 0), (&b, 0), (&none, 0), (&none, 0), (&ctl, 0)],
            &[kvd as u32, mu, grp, nh as u32, total as u32, 1, scale.to_bits()], [mu.div_ceil(32 / grp), nkv as u32, 1], 128);
        let (mut oa, mut ob) = (vec![0f32; m * qd], vec![0f32; m * qd]);
        g.read(&a, &mut oa); g.read(&b, &mut ob);
        let (mut ea, mut ef, mut eb) = (0f64, 0f64, 0f64);
        for i in 0..m {
            for h in 0..nh {
                let kv = h / (nh / nkv) * HD;
                let qr: Vec<f64> = q[i * qd + h * HD..][..HD].iter().map(|x| *x as f64).collect();
                let qh: Vec<f64> = q[i * qd + h * HD..][..HD].iter().map(|x| half::f16::from_f32(*x).to_f64()).collect();
                let attend = |q: &[f64]| -> Vec<f64> {
                    let sc: Vec<f64> = (0..base + i + 1).map(|t| k[t * kvd + kv..][..HD].iter().zip(q).map(|(k, q)| k.to_f64() * q).sum::<f64>() * scale as f64).collect();
                    let mx = sc.iter().fold(f64::MIN, |a, b| a.max(*b));
                    let z: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
                    (0..HD).map(|c| sc.iter().enumerate().map(|(t, x)| (x - mx).exp() * v[t * kvd + kv + c].to_f64()).sum::<f64>() / z).collect()
                };
                let (exact, rounded) = (attend(&qr), attend(&qh));
                for c in 0..HD {
                    let (o, p) = (oa[i * qd + h * HD + c] as f64, ob[i * qd + h * HD + c] as f64);
                    ea = ea.max((o - rounded[c]).abs());
                    ef = ef.max((o - exact[c]).abs());
                    eb = eb.max((p - exact[c]).abs());
                }
            }
        }
        println!("{m} rows after {base}, {nh}/{nkv} heads, values up to 2: largest error {ea:.1e} on the tensor cores against queries rounded to f16, {ef:.1e} against exact ones; {eb:.1e} in f32");
        // what is left once the queries are rounded: half a unit of f16, 2^-11, in probabilities
        // that sum to one, times values up to 2
        assert!(ea < 1e-3, "error {ea}");
    }
}

struct Heads { g: CudaGpu, nh: usize, nkv: usize, q: CuBuf, k: CuBuf, v: CuBuf, out: CuBuf, po: CuBuf, pml: CuBuf }

const SPLITS: usize = 64;

impl Heads {
    fn new(nh: usize, nkv: usize, keys: usize) -> Heads {
        let mut g = CudaGpu::new(0).expect("a CUDA box");
        g.ensure_family("qwen35").unwrap();
        let mut s = 777u32;
        let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 22) as f32) - 1.0 };
        let q: Vec<f32> = (0..16 * nh * HD).map(|_| 6.0 * r()).collect();
        let mut half = |a: f32| -> Vec<u8> { (0..keys * nkv * HD).flat_map(|_| half::f16::from_f32(a * r()).to_bits().to_le_bytes()).collect() };
        let (k, v) = (half(3.0), half(2.0));
        let (q, k, v) = (g.upload(&q), g.upload_bytes(&k).unwrap(), g.upload_bytes(&v).unwrap());
        let f = |n: usize| g.alloc_bytes(4 * n).unwrap();
        let (out, po, pml) = (f(16 * nh * HD), f(SPLITS * 16 * nh * HD), f(SPLITS * 16 * nh * 2));
        Heads { g, nh, nkv, q, k, v, out, po, pml }
    }

    /// Launch `times` times: `n` rows from query `at` on, at cache rows `base + at..`, each split `keys` long (0: the card's own choice).
    fn run(&self, full: bool, (at, n): (usize, usize), base: usize, (splits, keys): (usize, usize), times: usize) {
        let (nh, qd) = (self.nh as u32, (self.nh * HD * 4) as u64);
        let ctl = self.g.upload(&[base as u32, (base + at + n) as u32, 0, 0].map(f32::from_bits));
        let row = at as u64 * qd;
        let group = (self.nh / self.nkv) as u32;
        let (name, grid, block) = if full { ("q35_attn_256_h", [n.div_ceil(32 / group as usize) as u32, self.nkv as u32, splits as u32], [128, 1, 1]) }
            else { ojas_cuda::kernels::qwen35::few_rows_launch(HD, group, n, self.nkv as u32, splits as u32).unwrap() };
        let enc = self.g.begin();
        for _ in 0..times {
            self.g.dispatch(&enc, name, &[(&self.q, row), (&self.k, 0), (&self.v, 0), (&self.out, row), (&self.po, 0), (&self.pml, 0), (&ctl, 0)],
                &[(self.nkv * HD) as u32, n as u32, group, nh, keys as u32, 1 + at as u32, (1.0 / (HD as f32).sqrt()).to_bits()],
                grid, block).unwrap();
            if splits > 1 {
                self.g.dispatch(&enc, "q35_attn_merge", &[(&self.po, 0), (&self.pml, 0), (&self.out, row)],
                    &[HD as u32, nh, n as u32, splits as u32], [n as u32 * nh, 1, 1], [128, 1, 1]).unwrap();
            }
        }
        self.g.submit(enc).unwrap();
        self.g.sync().unwrap();
    }

    fn bits(&self, rows: usize) -> Vec<u32> {
        let mut o = vec![0f32; rows * self.nh * HD];
        self.g.read(&self.out, &mut o);
        o.iter().map(|x| x.to_bits()).collect()
    }
}

/// A row's bits are the same alone, with the splits the card works out from the key count (as a
/// recorded step launches it), and beside others. The values are those of the block of 128.
#[test]
#[ignore = "needs a CUDA device"]
fn a_row_keeps_its_bits_beside_others() {
    for (nh, nkv) in [(24usize, 4usize), (16, 4), (6, 2), (3, 1), (2, 2)] {
        let h = Heads::new(nh, nkv, 5200);
        for (base, keys) in [(0usize, 32usize), (17, 32), (1000, 32), (2100, 64), (4100, 128), (5150, 128)] {
            for at in 0..16 { h.run(false, (at, 1), base, (SPLITS, 0), 1); }
            let alone = h.bits(16);
            h.run(true, (0, 16), base, (1, base + 16), 1);
            let worst = h.bits(16).iter().zip(&alone).map(|(a, b)| (f32::from_bits(*a) - f32::from_bits(*b)).abs()).fold(0f32, f32::max);
            assert!(alone.iter().any(|&b| b != 0) && worst < 1e-5, "{nh}/{nkv} heads after {base}: {worst} from the block of 128");
            for m in [1usize, 2, 3, 4, 5, 8, 9, 11, 16] {
                let splits = ((base + m).div_ceil(keys), keys);
                h.run(false, (0, m), base, splits, 1);
                assert!(h.bits(m)[..] == alone[..m * nh * HD], "{m} rows after {base}, {nh}/{nkv} heads");
                // the last rows as a launch of their own
                if m > 2 {
                    h.run(false, (m - 2, 2), base, splits, 1);
                    assert!(h.bits(m)[..] == alone[..m * nh * HD], "the last 2 of {m} rows after {base}, {nh}/{nkv} heads");
                }
            }
        }
    }
}

/// Times of one layer's attention and merge: `OJAS_ATTN_HEADS=24,4` for the head counts.
#[test]
#[ignore = "a timing"]
fn few_row_attention_times() {
    let hs: Vec<usize> = std::env::var("OJAS_ATTN_HEADS").unwrap_or("24,4".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let h = Heads::new(hs[0], hs[1], 32800);
    let us = |f: &dyn Fn(usize)| { f(20); let mut v: Vec<f64> = (0..5).map(|_| { let t = std::time::Instant::now(); f(100); t.elapsed().as_secs_f64() * 1e4 }).collect(); v.sort_by(f64::total_cmp); v[2] };
    for keys in [500usize, 2000, 4000, 8000, 16000, 32000] {
        let mut line = format!("{keys:6} keys:");
        for cap in [4096usize, 16384, 32768] {
            if cap < keys { continue; }
            line += &format!(" | full block, splits for {cap}: {:.1} us", us(&|n| h.run(true, (0, 1), keys - 1, (64, cap / 64), n)));
        }
        for m in [1usize, 2, 4, 8, 16] {
            line += &format!(" | {m} rows {:.1}", us(&|n| h.run(false, (0, m), keys - m, (64, 0), n)));
        }
        println!("{line}");
    }
}

/// Heads packed by key head give the bits of one head a block. Times with `OJAS_ATTN_TIMES=1`.
#[test]
#[ignore = "needs a CUDA device"]
fn packed_heads_keep_the_bits() {
    let times = std::env::var("OJAS_ATTN_TIMES").is_ok();
    let shapes: &[(usize, usize, usize, usize)] = if times {
        &[(1024, 0, 24, 4), (1024, 3072, 24, 4), (1024, 15360, 24, 4), (1024, 31744, 24, 4), (2048, 14336, 24, 4), (2048, 30720, 24, 4)]
    } else {
        &[(32, 0, 6, 2), (40, 0, 2, 2), (77, 53, 6, 2), (33, 300, 3, 1), (1024, 1000, 24, 4), (1000, 2048, 16, 4), (512, 7, 8, 1)]
    };
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("qwen35").unwrap();
    for &(m, base, nh, nkv) in shapes {
        let (kvd, qd, group) = (nkv * HD, nh * HD, nh / nkv);
        let mut s = 4242u32;
        let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 22) as f32) - 1.0 };
        let q: Vec<f32> = (0..m * qd).map(|_| 6.0 * r()).collect();
        let mut half = |a: f32| -> Vec<u8> { (0..(base + m) * kvd).flat_map(|_| half::f16::from_f32(a * r()).to_bits().to_le_bytes()).collect() };
        let (k, v) = (half(3.0), half(2.0));
        let (q, k, v) = (g.upload(&q), g.upload_bytes(&k).unwrap(), g.upload_bytes(&v).unwrap());
        let ctl = g.upload(&[base as u32, (base + m) as u32, 0, 0].map(f32::from_bits));
        let c = [kvd as u32, m as u32, group as u32, nh as u32, (1.0 / (HD as f32).sqrt()).to_bits()];
        let mut line = format!("{m} rows after {base}, {nh}/{nkv} heads:");
        let mut run = |name: &str, grid: [u32; 3], block: u32| -> Vec<u32> {
            let out = g.alloc_bytes(4 * m * qd).unwrap();
            let go = |n: usize| {
                let t = std::time::Instant::now();
                let enc = g.begin();
                for _ in 0..n { g.dispatch(&enc, name, &[(&q, 0), (&k, 0), (&v, 0), (&out, 0), (&ctl, 0)], &c, grid, [block, 1, 1]).unwrap(); }
                g.submit(enc).unwrap();
                g.sync().unwrap();
                t.elapsed().as_secs_f64() * 1e6 / n as f64
            };
            go(1);
            if times {
                let mut t: Vec<f64> = (0..5).map(|_| go(10)).collect();
                t.sort_by(f64::total_cmp);
                line += &format!(" {name} {:.0} us", t[2]);
            }
            let mut o = vec![0f32; m * qd];
            g.read(&out, &mut o);
            o.iter().map(|x| x.to_bits()).collect()
        };
        let one = run("q35_attn_mma_256", [m.div_ceil(32) as u32, nh as u32, 1], 64);
        let all = run("q35_attn_pack_256", [((m * group).div_ceil(64) * nkv) as u32, 1, 1], 128);
        println!("{line}");
        assert!(one.iter().any(|&b| b != 0) && one == all, "{m} rows after {base}, {nh}/{nkv} heads");
    }
}
