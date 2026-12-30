//! Router, Engram gate and clamped SwiGLU kernels of the `deepseek41` runner against f64 CPU
//! definitions (`ojas_arch::deepseek41_ref` for the router).
//!
//! ```text
//! CUDA_PATH=/usr/local/cuda-12.8 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   flock /tmp/ojas-gpu.lock cargo test -p ojas-cuda --test ds41_run_kernels -- --ignored --nocapture
//! ```
use ojas_arch::deepseek41_ref as r;
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;

fn tvec(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 9) as f32 / (1 << 23) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("requires a CUDA box: cargo test -- --ignored");
    g.ensure_family("deepseek41").unwrap();
    g
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn router_matches_the_definition() {
    let g = gpu();
    let (d, e, k, n) = (1024usize, 192usize, 6usize, 7usize);
    let f = tvec(n * d, 1, 1.0);
    let wr = tvec(e * d, 2, 0.08);
    let bias = tvec(e, 3, 0.3);
    let (fb, wb, bb) = (g.upload(&f), g.upload(&wr), g.upload(&bias));
    let ids = g.alloc_bytes(n * k * 4).unwrap();
    let wgt = g.alloc_bytes(n * k * 4).unwrap();
    let enc = g.begin();
    g.dispatch(&enc, "ds41_router", &[(&fb, 0), (&wb, 0), (&bb, 0), (&ids, 0), (&wgt, 0)], &[d as u32, e as u32, k as u32, 1.5f32.to_bits(), 1], [n as u32, 1, 1], [256, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let mut raw = vec![0u8; n * k * 4];
    g.read_bytes(&ids, 0, &mut raw).unwrap();
    let got_ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut got_w = vec![0f32; n * k];
    g.read(&wgt, &mut got_w);
    for t in 0..n {
        let logits: Vec<f32> = (0..e).map(|j| (0..d).map(|i| wr[j * d + i] as f64 * f[t * d + i] as f64).sum::<f64>() as f32).collect();
        let want = r::route(&logits, &bias, k, true, 1.5);
        for (j, (we, ww)) in want.iter().enumerate() {
            assert_eq!(got_ids[t * k + j] as usize, *we, "token {t} rank {j}");
            assert!((got_w[t * k + j] as f64 - ww).abs() <= 1e-5 * ww.abs().max(1e-3), "token {t} rank {j}: {} vs {ww}", got_w[t * k + j]);
        }
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn engram_gate_matches_the_definition() {
    let g = gpu();
    let (d, n) = (640usize, 3usize);
    let x0 = tvec(n * 4 * d, 4, 2.0);
    let kv = tvec(n * 5 * d, 5, 1.5);
    let gw = tvec(4 * d, 6, 1.0);
    let xb = g.upload(&x0);
    let (kb, gb) = (g.upload(&kv), g.upload(&gw));
    let enc = g.begin();
    g.dispatch(&enc, "ds41_engram_gate", &[(&xb, 0), (&kb, 0), (&gb, 0)], &[d as u32, 1e-20f32.to_bits()], [n as u32, 1, 1], [256, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let mut got = vec![0f32; n * 4 * d];
    g.read(&xb, &mut got);
    let mut worst = 0f64;
    for t in 0..n {
        for s in 0..4 {
            let xs = &x0[(t * 4 + s) * d..(t * 4 + s + 1) * d];
            let ks = &kv[t * 5 * d + s * d..t * 5 * d + (s + 1) * d];
            let rx = (xs.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / d as f64 + 1e-20).sqrt();
            let rk = (ks.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / d as f64 + 1e-20).sqrt();
            let dot: f64 = (0..d).map(|i| xs[i] as f64 / rx * ks[i] as f64 / rk * gw[s * d + i] as f64).sum::<f64>() / (d as f64).sqrt();
            let gate = 1.0 / (1.0 + (-(dot.abs().max(1e-6).sqrt().copysign(dot))).exp());
            for i in 0..d {
                let want = xs[i] as f64 + kv[t * 5 * d + 4 * d + i] as f64 * gate;
                worst = worst.max((got[(t * 4 + s) * d + i] as f64 - want).abs() / want.abs().max(1.0));
            }
        }
    }
    eprintln!("engram gate worst rel err {worst:.2e}");
    assert!(worst < 1e-5);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn swiglu_clamp_and_spread() {
    let g = gpu();
    let n = 1000usize;
    let a = tvec(n, 7, 30.0);
    let b = tvec(n, 8, 30.0);
    let (ab, bb) = (g.upload(&a), g.upload(&b));
    let out = g.alloc_bytes(n * 4).unwrap();
    for lim in [0.0f32, 10.0] {
        let enc = g.begin();
        g.dispatch(&enc, "ds41_swiglu", &[(&ab, 0), (&bb, 0), (&out, 0)], &[n as u32, lim.to_bits()], [(n as u32).div_ceil(256), 1, 1], [256, 1, 1]).unwrap();
        g.submit(enc).unwrap();
        let mut got = vec![0f32; n];
        g.read(&out, &mut got);
        for i in 0..n {
            let want = r::swiglu(a[i] as f64, b[i] as f64, lim as f64, r::SwigluClamp::GateFirst);
            assert!((got[i] as f64 - want).abs() <= 1e-5 * want.abs().max(1.0), "lim {lim} i {i}: {} vs {want}", got[i]);
        }
    }
    let (d, nt) = (50usize, 3usize);
    let e = tvec(nt * d, 9, 1.0);
    let (eb, xb) = (g.upload(&e), g.alloc_bytes(nt * 4 * d * 4).unwrap());
    let enc = g.begin();
    g.dispatch(&enc, "ds41_spread", &[(&eb, 0), (&xb, 0)], &[d as u32, nt as u32], [((nt * d) as u32).div_ceil(256), 1, 1], [256, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let mut got = vec![0f32; nt * 4 * d];
    g.read(&xb, &mut got);
    for t in 0..nt {
        for s in 0..4 {
            assert_eq!(&got[(t * 4 + s) * d..(t * 4 + s + 1) * d], &e[t * d..(t + 1) * d]);
        }
    }
}
