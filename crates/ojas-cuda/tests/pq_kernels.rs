//! The planar quantised matmuls (`pq_*`, `ojas_cuda::pq`) against f64 products of the exact
//! quantised values, for every format, row count and launch form.
//! GPU-only: `cargo test --release -p ojas-cuda --test pq_kernels -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::{matmul, PqAct, PqFmt, PqGroup, PqPrec};
use ojas_cuda::CudaGpu;
use ojas_formats::{gguf, synth};

/// (GGUF type, elements a block); Q3_K and IQ3_S are held in the Q6_K and Q5_K planes.
const TYPES: [(u32, usize); 8] = [(12, 256), (13, 256), (14, 256), (23, 256), (20, 32), (8, 32), (11, 256), (21, 256)];

/// Activations whose blocks differ in size by up to 1e3, as hidden states' do.
fn acts(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 };
    let mut out = Vec::with_capacity(n);
    while out.len() < n { let g = 10f32.powf(1.5 * r()); for _ in 0..32 { out.push(g * r()); } }
    out.truncate(n);
    out
}

/// The file's values. The f16 dequantiser rounds each once, so a scale that keeps every product
/// exact in f16 is written into the synthetic blocks first.
fn weights(ty: u32, be: usize, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut raw = synth::blocks(ty, n * k / be);
    let bb = synth::block_shape(ty).unwrap().0;
    let p2 = |e: i32| half::f16::from_f32(2f32.powi(e)).to_bits().to_le_bytes();
    for (i, b) in raw.chunks_exact_mut(bb).enumerate() {
        let d = p2(-6 + (i % 3) as i32);
        match ty {
            11 => b[108..110].copy_from_slice(&d),
            14 => b[208..210].copy_from_slice(&d),
            // d q s - dmin m with dmin = d: at most 31 * 63 + 63 steps of d, exact in f16
            12 | 13 => { b[0..2].copy_from_slice(&d); b[2..4].copy_from_slice(&d); }
            _ => b[0..2].copy_from_slice(&d),
        }
    }
    // IQ4_XS and Q6_K products can need more than 11 bits: those come from the reader below
    let w = match ty {
        14 => raw.chunks_exact(bb).flat_map(|b| {
            let d = half::f16::from_bits(u16::from_le_bytes([b[208], b[209]])).to_f32();
            (0..256usize).map(|e| {
                let (h, r) = (e / 128, e % 128);
                let lo = (b[64 * h + r % 64] >> (4 * (r / 64))) & 15;
                let hi = (b[128 + 32 * h + r % 32] >> (2 * (r / 32))) & 3;
                d * (b[192 + e / 16] as i8) as f32 * ((lo | (hi << 4)) as i32 - 32) as f32
            }).collect::<Vec<_>>()
        }).collect(),
        23 => {
            const KV: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
            raw.chunks_exact(bb).flat_map(|b| {
                let d = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                let sh = u16::from_le_bytes([b[2], b[3]]);
                (0..256usize).map(|e| {
                    let (ib, j) = (e / 32, e % 32);
                    let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) as i32 | (((sh >> (2 * ib)) & 3) as i32) << 4;
                    d * (ls - 32) as f32 * KV[((b[8 + 16 * ib + j % 16] >> (4 * (j / 16))) & 15) as usize]
                }).collect::<Vec<_>>()
            }).collect()
        }
        _ => gguf::dequant_to_f16(&raw, ty, n * k).chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
    };
    (raw, w)
}

struct Case<'a> { g: &'a CudaGpu, grp: Vec<PqGroup>, w: Vec<f32>, n: usize, k: usize }

/// Runs `m` rows; returns the output, the reference and `sum |x|_block_max |w|` per output, the
/// quantity activation rounding scales with.
fn run(c: &Case, m: usize, prec: PqPrec, accum: bool) -> (Vec<f32>, Vec<f64>, Vec<f64>) {
    let (n, k) = (c.n, c.k);
    let (col, ldy) = (c.grp[0].col, c.grp[0].col + n + 3);
    let x = acts(m * k, (m * 31 + k) as u32);
    let act = PqAct::alloc(c.g, m * k).unwrap();
    let y0 = vec![if accum { 0.5f32 } else { 7.0 }; m * ldy];
    let (xd, yd) = (c.g.upload(&x), c.g.upload(&y0));
    matmul(&c.grp, (&xd, 0), &act, (&yd, 0), m, ldy, accum, prec, &|name, b, v, gr, bl| {
        let enc = c.g.begin();
        c.g.dispatch(&enc, name, b, v, gr, bl)?;
        c.g.submit(enc)
    }).unwrap();
    let mut got = vec![0f32; m * ldy];
    c.g.read(&yd, &mut got);
    let (mut out, mut want, mut size) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for i in 0..ldy {
            if i < col || i >= col + n { assert_eq!(got[r * ldy + i], y0[r * ldy + i], "wrote outside its columns"); continue; }
            let wr = &c.w[(i - col) * k..(i - col + 1) * k];
            let (mut s, mut z) = (if accum { 0.5 } else { 0.0f64 }, 0.0f64);
            for (xb, wb) in xr.chunks(32).zip(wr.chunks(32)) {
                let mx = xb.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
                for (a, b) in xb.iter().zip(wb) { s += *a as f64 * *b as f64; z += mx * b.abs() as f64; }
            }
            out.push(got[r * ldy + i]); want.push(s); size.push(z);
        }
    }
    (out, want, size)
}

fn gpu() -> CudaGpu { let mut g = CudaGpu::new(0).expect("a CUDA box"); for f in ["pq", "pq_few"] { g.ensure_family(f).unwrap(); } g }

#[test]
#[ignore]
fn every_format_and_form() {
    let g = gpu();
    for (ty, be) in TYPES {
        let fmt = PqFmt::of(ty).unwrap();
        let mut worst = [0f64; 3];
        for (n, k) in [(48usize, 512usize), (200, 1280), (131, 768)] {
            let (raw, w) = weights(ty, be, n, k);
            let c = Case { g: &g, grp: vec![PqGroup::from_blocks(&g, fmt, &[(ty, raw)], k, 5).unwrap()], w, n, k };
            for m in [1usize, 2, 3, 4, 7, 8, 9, 33, 64, 65, 128, 200] {
                for prec in [PqPrec::Int8, PqPrec::Int16] {
                    for accum in [false, true] {
                        let (got, want, size) = run(&c, m, prec, accum);
                        // the worst rounding of every activation at once, plus f32 sums
                        let sixteen = m <= 8 || prec == PqPrec::Int16;
                        let bound = if sixteen { 1.0 / 65024.0 + 2e-6 } else { 1.0 / 254.0 + 2e-6 };
                        let e = got.iter().zip(&want).zip(&size).map(|((a, b), z)| (*a as f64 - b).abs() / z.max(1e-9)).fold(0f64, f64::max);
                        let slot = if m <= 8 { 0 } else if sixteen { 1 } else { 2 };
                        worst[slot] = worst[slot].max(e);
                        assert!(e <= bound, "type {ty} N={n} K={k} M={m} {prec:?} accum={accum}: error {e:.2e} of sum |x|max |w|, bound {bound:.2e}");
                    }
                }
            }
        }
        println!("type {ty:>2} ({}): worst error / sum |x|max|w|: gemv {:.1e}, gemm 16-bit {:.1e}, gemm 8-bit {:.1e}", fmt.tag(), worst[0], worst[1], worst[2]);
    }
}

/// A row's GEMV result does not depend on how many rows share the weight pass.
#[test]
#[ignore]
fn gemv_rows_are_independent() {
    let g = gpu();
    let (n, k) = (200, 1280);
    for (ty, be) in TYPES {
        let (raw, w) = weights(ty, be, n, k);
        let c = Case { g: &g, grp: vec![PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, raw)], k, 0).unwrap()], w, n, k };
        let x = acts(8 * k, 9);
        let go = |rows: std::ops::Range<usize>| {
            let m = rows.len();
            let (xd, yd, act) = (g.upload(&x[rows.start * k..rows.end * k]), g.upload(&vec![0f32; m * n]), PqAct::alloc(&g, m * k).unwrap());
            act.as_batched.set(true);
            matmul(&c.grp, (&xd, 0), &act, (&yd, 0), m, n, false, PqPrec::Int8, &|name, b, v, gr, bl| {
                let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc) }).unwrap();
            let mut o = vec![0f32; m * n];
            g.read(&yd, &mut o);
            o.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let all = go(0..8);
        for m in [1, 2, 3, 5] { assert_eq!(go(0..m)[..], all[..m * n], "type {ty}, {m} rows"); }
        assert_eq!(go(7..8)[..], all[7 * n..]);
    }
}

/// Speed on the shapes of a 5120-wide model: GB/s of weights for one row, T(ops)/s for 512.
#[test]
#[ignore]
fn speed() {
    let g = gpu();
    for (ty, be) in TYPES {
        for (n, k) in [(17408usize, 5120usize), (5120, 17408)] {
            let raw = synth::blocks(ty, n * k / be);
            let bytes = raw.len() as f64;
            let grp = vec![PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, raw)], k, 0).unwrap()];
            let m = 512;
            let (xd, yd, act) = (g.upload(&acts(m * k, 3)), g.upload(&vec![0f32; m * n]), PqAct::alloc(&g, m * k).unwrap());
            let time = |m: usize, prec: PqPrec, reps: usize| {
                let go = || matmul(&grp, (&xd, 0), &act, (&yd, 0), m, n, false, prec, &|name, b, v, gr, bl| {
                    let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc) }).unwrap();
                go(); g.sync().unwrap();
                // the fastest of the runs, each timed on its own: on a shared card the others
                // contain another process's time slices
                let ev: Vec<_> = (0..reps).map(|_| { let a = g.record_event().unwrap(); go(); (a, g.record_event().unwrap()) }).collect();
                g.sync().unwrap();
                ev.iter().map(|(a, b)| g.elapsed_ms(a, b).unwrap()).fold(f64::MAX, f64::min)
            };
            let (t1, t4, t8) = (time(1, PqPrec::Int8, 200), time(4, PqPrec::Int8, 100), time(8, PqPrec::Int8, 100));
            let (p8, p16, s16) = (time(m, PqPrec::Int8, 20), time(m, PqPrec::Int16, 10), time(16, PqPrec::Int8, 50));
            let ops = 2.0 * (n * k) as f64;
            println!("type {ty:>2} [{n}x{k}]: 1 row {t1:.3} ms = {:.0} GB/s | 4 rows {t4:.3} ms, 8 rows {t8:.3} ms, 16 rows {s16:.3} ms | 512 rows 8-bit {p8:.2} ms = {:.0} Tops/s, 16-bit {p16:.2} ms = {:.0}",
                bytes / t1 / 1e6, ops * m as f64 / p8 / 1e9, ops * m as f64 / p16 / 1e9);
        }
    }
}

/// The producers that quantise their own output give the bytes of the two launches they replace.
#[test]
#[ignore]
fn fused_producers_equal_the_pair() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["pq", "pq_few", "ops", "qwen35"] { g.ensure_family(f).unwrap(); }
    let run = |name: &str, b: &[(&ojas_cuda::CuBuf, u64)], v: &[u32], gr: [u32; 3], bl: u32| {
        let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, [bl, 1, 1]).unwrap(); g.submit(enc).unwrap();
    };
    let read = |b: &ojas_cuda::CuBuf| { let mut o = vec![0u8; b.len()]; g.read_bytes(b, 0, &mut o).unwrap(); o };
    let empty = |n: usize| { let a = PqAct::alloc(&g, n).unwrap(); for b in [&a.hi, &a.lo, &a.meta] { g.zero_bytes(b, 0, b.len()).unwrap(); } a };
    let quant = |x: &ojas_cuda::CuBuf, n: usize| {
        let a = empty(n);
        run("pq_quant2", &[(x, 0), (&a.hi, 0), (&a.lo, 0), (&a.meta, 0)], &[n as u32], [n.div_ceil(8192) as u32, 1, 1], 256);
        a
    };
    let same = |what: &str, a: &PqAct, b: &PqAct| {
        assert!(read(&a.hi).iter().any(|v| *v != 0), "{what}: all zero");
        for (p, q, n) in [(&a.hi, &b.hi, "hi"), (&a.lo, &b.lo, "lo"), (&a.meta, &b.meta, "meta")] { assert!(read(p) == read(q), "{what}: {n} differs"); }
    };
    let eps = 1e-6f32.to_bits();
    for m in [1usize, 3] {
        let mu = m as u32;
        let (d, x, w, h) = (5120usize, g.upload(&acts(m * 5120, 1)), g.upload(&acts(5120, 2)), g.upload(&vec![0f32; m * 5120]));
        run("rmsnorm_m", &[(&x, 0), (&w, 0), (&h, 0)], &[d as u32, eps], [mu, 1, 1], 256);
        let b = empty(m * d);
        run("pq_rmsnorm_quant2", &[(&x, 0), (&w, 0), (&b.hi, 0), (&b.lo, 0), (&b.meta, 0)], &[d as u32, eps], [mu, 1, 1], 256);
        same("rmsnorm", &quant(&h, m * d), &b);

        let ffn = 17408usize;
        let (gu, o) = (g.upload(&acts(m * 2 * ffn, 3)), g.upload(&vec![0f32; m * ffn]));
        run("q35_swiglu_rows", &[(&gu, 0), (&o, 0)], &[ffn as u32, mu], [(m * ffn).div_ceil(256) as u32, 1, 1], 256);
        let b = empty(m * ffn);
        run("pq_swiglu_quant2", &[(&gu, 0), (&b.hi, 0), (&b.lo, 0), (&b.meta, 0)], &[ffn as u32, mu], [(m * ffn).div_ceil(8192) as u32, 1, 1], 256);
        same("swiglu", &quant(&o, m * ffn), &b);

        let (hd, q) = (256usize, 6144usize);
        let (at, qf) = (g.upload(&acts(m * q, 4)), g.upload(&acts(m * 2 * q, 5)));
        let b = empty(m * q);
        run("pq_gate_quant2", &[(&at, 0), (&qf, 0), (&b.hi, 0), (&b.lo, 0), (&b.meta, 0)], &[hd as u32, q as u32, mu], [(m * q).div_ceil(8192) as u32, 1, 1], 256);
        run("gate_mul_sigmoid", &[(&at, 0), (&qf, 0)], &[hd as u32, q as u32, mu], [(m * q).div_ceil(256) as u32, 1, 1], 256);
        same("gate", &quant(&at, m * q), &b);

        let (x, w, z) = (g.upload(&acts(m * q, 6)), g.upload(&acts(128, 7)), g.upload(&acts(m * q, 8)));
        let b = empty(m * q);
        run("pq_gated_rmsnorm_quant2", &[(&x, 0), (&w, 0), (&z, 0), (&b.hi, 0), (&b.lo, 0), (&b.meta, 0)], &[128, eps, q as u32], [48, mu, 1], 32);
        run("gated_rmsnorm", &[(&x, 0), (&w, 0), (&z, 0)], &[128, eps, q as u32], [48, mu, 1], 32);
        same("gated rmsnorm", &quant(&x, m * q), &b);
    }
}
