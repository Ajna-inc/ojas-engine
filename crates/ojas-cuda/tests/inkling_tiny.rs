//! Inkling's norm and depth mix, the 256-thread forms and the wide-load ones, against a CPU
//! reference, and their time per launch.
//!
//! GPU-only: `cargo test --release -p ojas-cuda --test inkling_tiny -- --ignored --nocapture`

use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;

fn random(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 }).collect()
}

fn rms(x: &[f32], eps: f64) -> f64 { 1.0 / (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64 + eps).sqrt() }

fn worst(got: &[f32], want: &[f64]) -> f64 {
    let scale = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
    got.iter().zip(want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max) / scale
}

#[test]
#[ignore]
fn norm_and_mix() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("inkling2").expect("family compiles");
    // 2304 is Inkling's width; the others leave a partial warp, or more than one round
    for (n, timed) in [(128usize, false), (484, false), (8192, false), (2304, true)] {
        let narrow = 256u32;
        let wide = (n / 4).next_multiple_of(32).clamp(32, 1024) as u32;
        for rows in [1usize, 3] {
            let (x, w) = (random(rows * n, 3), random(n, 5));
            let (xb, wb, y) = (g.upload(&x), g.upload(&w), g.alloc(rows * n));
            let want: Vec<f64> = x.chunks(n).flat_map(|r| { let s = rms(r, 1e-6); r.iter().zip(&w).map(move |(&v, &gm)| v as f64 * s * gm as f64) }).collect();
            for (name, block) in [("ink_rmsnorm", narrow), ("ink_rmsnorm4", wide)] {
                let enc = g.begin();
                let go = || g.dispatch(&enc, name, &[(&xb, 0), (&wb, 0), (&y, 0)], &[n as u32, 1e-6f32.to_bits(), 1], [rows as u32, 1, 1], [block, 1, 1]).unwrap();
                go();
                let mut got = vec![0f32; rows * n];
                g.read(&y, &mut got);
                let e = worst(&got, &want);
                assert!(e < 1e-5, "{name} n {n} rows {rows}: {e:.2e}");
                if timed {
                    println!("{name:13} n {n} rows {rows}: error {e:.1e}, {:.2} us per launch", time(&g, &enc, go));
                }
            }
        }
        for (q, nrows) in [(1usize, 1usize), (1, 2), (1, 4), (4, 3)] {
            let (stack, cur, query) = (random(16 * n, 11), random(n, 13), random(q * n, 17));
            let picks = [5usize, 0, 9, 2];
            let packed = (0..nrows).fold(0u32, |p, i| p | (picks[i] as u32) << (4 * i));
            let scale = 1.0f32 / (n as f32).sqrt();
            let (sb, cb, qb, out) = (g.upload(&stack), g.upload(&cur), g.upload(&query), g.alloc(q * n));
            let sc = rms(&cur, 1e-6);
            let mut want = Vec::new();
            for qv in query.chunks(n) {
                let dot = |a: &[f32]| a.iter().zip(qv).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
                let mut logits: Vec<f64> = (0..nrows).map(|r| dot(&stack[picks[r] * n..][..n]) * scale as f64).collect();
                logits.push(dot(&cur) * sc * scale as f64);
                let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
                let total: f64 = ex.iter().sum();
                want.extend((0..n).map(|i| (0..nrows).map(|r| ex[r] / total * stack[picks[r] * n + i] as f64).sum::<f64>() + ex[nrows] / total * sc * cur[i] as f64));
            }
            for (name, block) in [("ink_mix", narrow), ("ink_mix4", wide)] {
                let enc = g.begin();
                let go = || g.dispatch(&enc, name, &[(&sb, 0), (&cb, 0), (&qb, 0), (&out, 0)], &[n as u32, packed, nrows as u32, scale.to_bits(), 1], [q as u32, 1, 1], [block, 1, 1]).unwrap();
                go();
                let mut got = vec![0f32; q * n];
                g.read(&out, &mut got);
                let e = worst(&got, &want);
                assert!(e < 1e-4, "{name} n {n} q {q} rows {nrows}: {e:.2e}");
                if timed {
                    println!("{name:13} n {n} q {q} rows {nrows}: error {e:.1e}, {:.2} us per launch", time(&g, &enc, go));
                }
            }
        }
    }
}

/// The prompt's shapes: several tokens per launch with `mstride` rows to a block row, and the
/// controller's norm, which writes its own input. The two forms are compared with each other.
#[test]
#[ignore]
fn many_tokens_and_in_place() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("inkling2").expect("family compiles");
    let (n, tokens, mstride, q, nrows) = (2304usize, 7usize, 9usize, 4usize, 3usize);
    let (stack, cur, query) = (random(16 * mstride * n, 21), random(tokens * n, 23), random(q * n, 29));
    let packed = 5u32 | 0 << 4 | 9 << 8;
    let scale = 1.0f32 / (n as f32).sqrt();
    let (sb, cb, qb) = (g.upload(&stack), g.upload(&cur), g.upload(&query));
    let mut results = Vec::new();
    for (name, block) in [("ink_mix", 256u32), ("ink_mix4", 576)] {
        let out = g.upload(&vec![0f32; q * mstride * n]);
        let enc = g.begin();
        g.dispatch(&enc, name, &[(&sb, 0), (&cb, 0), (&qb, 0), (&out, 0)], &[n as u32, packed, nrows as u32, scale.to_bits(), mstride as u32], [q as u32, tokens as u32, 1], [block, 1, 1]).unwrap();
        let mut got = vec![0f32; q * mstride * n];
        g.read(&out, &mut got);
        results.push(got);
    }
    let want: Vec<f64> = results[0].iter().map(|&v| v as f64).collect();
    let e = worst(&results[1], &want);
    println!("mix, {tokens} tokens, stride {mstride}: wide against narrow {e:.2e}");
    assert!(e < 1e-5);
    let (x, w) = (random(3 * n, 31), random(n, 37));
    let wb = g.upload(&w);
    let mut results = Vec::new();
    for (name, block) in [("ink_rmsnorm", 256u32), ("ink_rmsnorm4", 576)] {
        for use_w in [1u32, 0] {
            let xb = g.upload(&x);
            let enc = g.begin();
            g.dispatch(&enc, name, &[(&xb, 0), (&wb, 0), (&xb, 0)], &[n as u32, 1e-6f32.to_bits(), use_w], [3, 1, 1], [block, 1, 1]).unwrap();
            let mut got = vec![0f32; 3 * n];
            g.read(&xb, &mut got);
            results.push(got);
        }
    }
    for k in 0..2 {
        let want: Vec<f64> = results[k].iter().map(|&v| v as f64).collect();
        let e = worst(&results[2 + k], &want);
        println!("norm in place, {}: wide against narrow {e:.2e}", if k == 0 { "weighted" } else { "plain" });
        assert!(e < 1e-5);
    }
}

/// Microseconds per launch, the median of five runs of 2000.
fn time(g: &CudaGpu, enc: &<CudaGpu as Device>::Enc, go: impl Fn()) -> f64 {
    let mut times = Vec::new();
    for _ in 0..5 {
        let t = std::time::Instant::now();
        (0..2000).for_each(|_| go());
        g.submit(enc.clone()).unwrap();
        times.push(t.elapsed().as_secs_f64() / 2000.0 * 1e6);
    }
    times.sort_by(f64::total_cmp);
    times[2]
}
