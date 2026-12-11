//! The Q5_0 expert matvec (`ink_moe_q50`) against a CPU reference decoded from the block format
//! independently of the kernel, at Inkling's down-projection shape and at awkward small ones,
//! and its rate at the former.
//!
//! GPU-only: `cargo test --release -p ojas-cuda --test inkling_moe_q50 -- --ignored --nocapture`

use half::f16;
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;
use ojas_formats::synth;

fn random(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 }).collect()
}

/// `{ half d; u8 qh[4]; u8 qs[16] }`: weight j < 16 is the low nibble of qs[j], weight 16 + j
/// the high one; bit w of qh is the fifth bit of weight w; value d * (q - 16).
fn weight(block: &[u8], w: usize) -> f64 {
    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32() as f64;
    let nibble = if w < 16 { block[6 + w] & 15 } else { block[6 + w - 16] >> 4 };
    let high = u32::from_le_bytes([block[2], block[3], block[4], block[5]]) >> w & 1;
    d * ((nibble as u32 | high << 4) as f64 - 16.0)
}

struct Case { k: usize, n: usize, experts: usize, used: usize, shared_x: bool }

fn ids(c: &Case, round: usize) -> Vec<u8> {
    (0..c.used).flat_map(|e| (((round * 13 + e * 17 + 3) % c.experts) as u32).to_le_bytes()).collect()
}

fn run(g: &CudaGpu, c: &Case, timed: usize) {
    let nb = c.k / 32;
    let ebytes = c.n * nb * 22;
    let w = synth::blocks(6, c.experts * c.n * nb);
    let xs = random(c.used * c.k, 7);
    let stride = if c.shared_x { 0 } else { c.k };
    let (wbuf, xbuf) = (g.upload_bytes(&w).unwrap(), g.upload(&xs));
    let y = g.alloc(c.used * c.n);
    let id_bufs: Vec<_> = (0..16).map(|r| g.upload_bytes(&ids(c, r)).unwrap()).collect();
    let grid = [c.n.div_ceil(8) as u32, c.used as u32, 1];
    let consts = [c.k as u32, c.n as u32, ebytes as u32, stride as u32];
    let enc = g.begin();
    let go = |r: usize| g.dispatch(&enc, "ink_moe_q50", &[(&xbuf, 0), (&wbuf, 0), (&y, 0), (&id_bufs[r % 16], 0)], &consts, grid, [128, 1, 1]).unwrap();

    go(1);
    let mut got = vec![0f32; c.used * c.n];
    g.read(&y, &mut got);
    let chosen: Vec<usize> = ids(c, 1).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).collect();
    let mut want = vec![0f64; c.used * c.n];
    for (slot, &e) in chosen.iter().enumerate() {
        let x = &xs[slot * stride..][..c.k];
        for row in 0..c.n {
            let blocks = &w[e * ebytes + row * nb * 22..][..nb * 22];
            want[slot * c.n + row] = (0..c.k).map(|i| weight(&blocks[i / 32 * 22..][..22], i % 32) * x[i] as f64).sum();
        }
    }
    let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
    let worst = got.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max) / rms;
    println!("K {:5} N {:5} x{}: worst error {:.2e} of rms", c.k, c.n, c.used, worst);
    assert!(worst.is_finite() && worst < 1e-5, "wrong values");

    if timed > 0 {
        let mut rates = Vec::new();
        for _ in 0..5 {
            let t = std::time::Instant::now();
            (0..timed).for_each(go);
            g.submit(enc.clone()).unwrap();
            rates.push(t.elapsed().as_secs_f64() / timed as f64);
        }
        rates.sort_by(f64::total_cmp);
        let s = rates[2];
        println!("  {:.1} us per launch, {:.0} GB/s of weights (median of 5 x {timed})", s * 1e6, (c.used * ebytes) as f64 / s / 1e9);
    }
}

#[test]
#[ignore]
fn q50_expert_matvec() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("inkling2").expect("family compiles");
    for c in [Case { k: 32, n: 3, experts: 4, used: 2, shared_x: false },
              Case { k: 96, n: 100, experts: 5, used: 3, shared_x: false },
              Case { k: 160, n: 17, experts: 3, used: 8, shared_x: true }] {
        run(&g, &c, 0);
    }
    run(&g, &Case { k: 1152, n: 2304, experts: 128, used: 8, shared_x: false }, 200);
}
