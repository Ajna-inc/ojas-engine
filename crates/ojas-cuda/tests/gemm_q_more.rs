//! Q5_K, IQ4_XS and IQ4_NL prefill GEMMs (`gemm_mm_{q5k,iq4xs,iq4nl}{,_sk}`) against the CPU
//! dequantiser's f16 weights. GPU-only: `cargo test --release -p ojas-cuda --test gemm_q_more -- --ignored --nocapture`
use half::f16;
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;
use ojas_formats::{gguf, synth};

fn tvec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 }).collect()
}

fn check(name: &str, ty: u32, belems: usize) {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("gemm_q").unwrap();
    for (m, k, n) in [(1usize, 512usize, 70usize), (17, 1024, 200), (130, 768, 129)] {
        let raw = synth::blocks(ty, n * k / belems);
        let w: Vec<f32> = gguf::dequant_to_f16(&raw, ty, n * k).chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect();
        let x = tvec(m * k, (m * 31 + k) as u32);
        let x16: Vec<f32> = x.iter().map(|&a| f16::from_f32(a).to_f32()).collect();
        let want: Vec<f32> = (0..m * n).map(|i| { let (r, c) = (i / n, i % n);
            (0..k).map(|j| x16[r * k + j] as f64 * w[c * k + j] as f64).sum::<f64>() as f32 }).collect();
        let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let wd = g.upload_bytes(&raw).unwrap();
        for sk in [false, true] {
            let yd = g.upload(&vec![0f32; m * n]);
            let enc = g.begin();
            let grid = [n.div_ceil(128) as u32, m.div_ceil(64) as u32, 1];
            if sk {
                let xd = g.upload_f16(&x);
                let ns = 3u32;
                g.dispatch(&enc, &format!("gemm_mm_{name}_sk"), &[(&xd, 0), (&wd, 0), (&yd, 0)], &[k as u32, n as u32, m as u32, ns], [grid[0], grid[1], ns], [256, 1, 1]).unwrap();
            } else {
                let xd = g.upload(&x);
                g.dispatch(&enc, &format!("gemm_mm_{name}"), &[(&xd, 0), (&wd, 0), (&yd, 0)], &[k as u32, n as u32, 0, m as u32], grid, [256, 1, 1]).unwrap();
            }
            g.submit(enc).unwrap();
            let mut got = vec![0f32; m * n];
            g.read(&yd, &mut got);
            let mx = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64 / rms;
            println!("{name}{} M={m} K={k} N={n}: max err / rms = {mx:.2e}", if sk { "_sk" } else { "" });
            assert!(mx < 5e-3, "{name} M={m} K={k} N={n} sk={sk}: {mx}");
        }
    }
}

#[test] #[ignore] fn gemm_mm_q5k() { check("q5k", 13, 256) }
#[test] #[ignore] fn gemm_mm_iq4xs() { check("iq4xs", 23, 256) }
#[test] #[ignore] fn gemm_mm_iq4nl() { check("iq4nl", 20, 32) }
