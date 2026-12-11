//! The Q4_K matvecs Inkling's decode runs (`ink_moe_q4k`, `ink_gemv_q4k`) against a CPU
//! reference decoded from the block format independently of the kernels, and their rates.
//!
//! GPU-only: `cargo test --release -p ojas-cuda --test inkling_q4k -- --ignored --nocapture`

use half::f16;
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;
use ojas_formats::synth;

fn random(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 }).collect()
}

/// `{ half d; half dmin; u8 scales[12]; u8 qs[128] }`, 256 weights in eight groups of 32; group
/// j is the low (j even) or high nibbles of qs[32 (j / 2) ..], with a 6-bit scale and minimum:
/// value d * scale * nibble - dmin * minimum.
fn weight(block: &[u8], w: usize) -> f64 {
    let half = |at: usize| f16::from_bits(u16::from_le_bytes([block[at], block[at + 1]])).to_f32() as f64;
    let (j, l, sc) = (w / 32, w % 32, &block[4..16]);
    let (s, m) = if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        ((sc[j + 4] & 15) | (sc[j - 4] >> 6) << 4, (sc[j + 4] >> 4) | (sc[j] >> 6) << 4)
    };
    let byte = block[16 + (j / 2) * 32 + l];
    let nibble = if j % 2 == 1 { byte >> 4 } else { byte & 15 };
    half(0) * s as f64 * nibble as f64 - half(2) * m as f64
}

/// `experts` matrices of `n` x `k`, `used` of them per launch; `experts == 0` is a plain matvec.
#[derive(Clone, Copy)]
struct Case { k: usize, n: usize, experts: usize, used: usize }

fn run(g: &CudaGpu, c: Case, timed: usize) {
    let moe = c.experts > 0;
    let (matrices, used) = if moe { (c.experts, c.used) } else { (1, 1) };
    let nb = c.k / 256;
    let ebytes = c.n * nb * 144;
    let w = synth::blocks(12, matrices * c.n * nb);
    let xs = random(used * c.k, 7);
    let (wbuf, xbuf) = (g.upload_bytes(&w).unwrap(), g.upload(&xs));
    let y = g.alloc(used * c.n);
    let ids = |r: usize| -> Vec<u32> { (0..used).map(|e| ((r * 13 + e * 17 + 3) % matrices) as u32).collect() };
    let id_bufs: Vec<_> = (0..16).map(|r| g.upload_bytes(&ids(r).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap()).collect();
    let enc = g.begin();
    let go = |r: usize| {
        if moe {
            g.dispatch(&enc, "ink_moe_q4k", &[(&xbuf, 0), (&wbuf, 0), (&y, 0), (&id_bufs[r % 16], 0)],
                       &[c.k as u32, c.n as u32, ebytes as u32, 0], [c.n.div_ceil(8) as u32, used as u32, 1], [128, 1, 1]).unwrap();
        } else {
            g.dispatch(&enc, "ink_gemv_q4k", &[(&xbuf, 0), (&wbuf, 0), (&y, 0)], &[c.k as u32, c.n as u32],
                       [c.n.div_ceil(8) as u32, 1, 1], [128, 1, 1]).unwrap();
        }
    };

    go(1);
    let mut got = vec![0f32; used * c.n];
    g.read(&y, &mut got);
    let mut want = vec![0f64; used * c.n];
    let chosen = ids(1);
    for slot in 0..used {
        let e = if moe { chosen[slot] as usize } else { 0 };
        // the expert kernel is run with a stride of 0, as the gate/up projection is
        let x = &xs[..c.k];
        for row in 0..c.n {
            let blocks = &w[e * ebytes + row * nb * 144..][..nb * 144];
            want[slot * c.n + row] = (0..c.k).map(|i| weight(&blocks[i / 256 * 144..][..144], i % 256) * x[i] as f64).sum();
        }
    }
    let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
    let worst = got.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max) / rms;
    assert!(worst.is_finite() && worst < 1e-4, "wrong values: {worst:.2e} of rms");
    let what = if moe { "experts" } else { "matvec " };
    print!("{what} K {:5} N {:5}: worst error {worst:.1e}", c.k, c.n);
    if timed > 0 {
        let mut times = Vec::new();
        for _ in 0..5 {
            let t = std::time::Instant::now();
            (0..timed).for_each(go);
            g.submit(enc.clone()).unwrap();
            times.push(t.elapsed().as_secs_f64() / timed as f64);
        }
        times.sort_by(f64::total_cmp);
        print!("; {:6.1} us per launch, {:4.0} GB/s of weights", times[2] * 1e6, (used * ebytes) as f64 / times[2] / 1e9);
    }
    println!();
}

#[test]
#[ignore]
fn q4k_matvecs() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("inkling2").expect("family compiles");
    for c in [Case { k: 256, n: 3, experts: 4, used: 2 }, Case { k: 768, n: 100, experts: 5, used: 3 },
              Case { k: 1280, n: 17, experts: 0, used: 1 }] {
        run(&g, c, 0);
    }
    // Inkling's width is 2304 (9 super-blocks); 2048 and 3072 are multiples of four super-blocks
    for k in [2048, 2304, 3072] {
        run(&g, Case { k, n: 2304, experts: 128, used: 8 }, 200);
    }
    for (k, n) in [(2048, 6552), (2304, 6552), (3072, 2304), (2304, 1024)] {
        run(&g, Case { k, n, experts: 0, used: 1 }, 300);
    }
}
