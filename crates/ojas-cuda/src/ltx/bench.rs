//! Matrix-multiply rates at the transformer's shapes, with no model to load:
//! `cargo test --release -p ojas-cuda --lib -- --ignored gemm_rates --nocapture`

use super::{blocks, GpuLin, LtxGpu};
use crate::qwen35::{Lin, Repr};
use crate::CudaGpu;

/// `(tokens, inputs, outputs)`: stage-2 attention and feed-forward, stage-1 attention.
const SHAPES: [(usize, usize, usize); 5] = [(14080, 4096, 4096), (14080, 4096, 16384), (14080, 16384, 4096), (3520, 4096, 4096), (1024, 4096, 4096)];

#[test]
#[ignore]
fn gemm_rates() {
    let mut gpu = CudaGpu::new(0).unwrap();
    let ltx = LtxGpu::new(&mut gpu).unwrap();
    for (m, k, n) in SHAPES {
        // any bytes make a valid matrix: Q5_K is 176 bytes, Q4_K 144, for 256 weights
        let bytes = |per_256: usize| -> Vec<u8> { (0..n * k / 256 * per_256).map(|i| (i * 7 + i / per_256) as u8 & 0x3f).collect() };
        let x = ltx.f32(&(0..m * k).map(|i| ((i * 2654435761) % 1999) as f32 / 1000.0 - 1.0).collect::<Vec<_>>()).unwrap();
        let y = ltx.alloc(m * n).unwrap();
        let w5 = ltx.gpu.upload_bytes(&bytes(176)).unwrap();
        let w4 = ltx.gpu.upload_bytes(&bytes(144)).unwrap();
        let f16 = ltx.gpu.upload_bytes(&vec![0x2cu8; n * k * 2]).unwrap();
        let consts = [k as u32, n as u32, 0, m as u32];
        let run = |what: &str, entry: &str, w: &crate::CuBuf, rows: usize| {
            let launch = || ltx.k(entry, &[(&x, 0), (w, 0), (&y, 0)], &consts, [blocks(n, 128), blocks(m, rows), 1], [256, 1, 1]).unwrap();
            launch();
            ltx.sync().unwrap();
            let clock = std::time::Instant::now();
            (0..10).for_each(|_| launch());
            ltx.sync().unwrap();
            let s = clock.elapsed().as_secs_f64() / 10.0;
            eprintln!("M={m} N={n}  {what:28} {:6.1} TFLOP/s  {:6.2} ms", 2.0 * (m * n * k) as f64 / s / 1e12, s * 1e3);
        };
        let lin = GpuLin { w: Lin { w: Repr::Q5K(ltx.gpu.upload_bytes(&bytes(176)).unwrap()), n, k }, bias: None };
        let clock_it = |what: &str, lin: &GpuLin| {
            ltx.mm(&x, lin, &y, m).unwrap();
            ltx.sync().unwrap();
            let clock = std::time::Instant::now();
            (0..10).for_each(|_| ltx.mm(&x, lin, &y, m).unwrap());
            ltx.sync().unwrap();
            let s = clock.elapsed().as_secs_f64() / 10.0;
            // nothing unless OJAS_CUDA_PROFILE is set
            ltx.profile.report(ltx.gpu, what);
            eprintln!("M={m} N={n}  {what:28} {:6.1} TFLOP/s  {:6.2} ms", 2.0 * (m * n * k) as f64 / s / 1e12, s * 1e3);
        };
        clock_it("Q5_K through half", &lin);
        // int8 rows rotated at load time, as the file holds them; any bytes are a matrix
        let int8 = Repr::S8 { w: ltx.gpu.upload_bytes(&(0..n * k).map(|i| (i.wrapping_mul(2654435761) % 255) as u8).collect::<Vec<_>>()).unwrap(), scale: ltx.f32(&vec![0.01; n]).unwrap() };
        clock_it("int8 x int8", &GpuLin { w: Lin { w: int8, n, k }, bias: None });
        let biased = GpuLin { w: Lin { w: Repr::Q5K(ltx.gpu.upload_bytes(&bytes(176)).unwrap()), n, k }, bias: Some(ltx.f32(&vec![0.5; n]).unwrap()) };
        clock_it("Q5_K through half, biased", &biased);
        let through_half = ltx.download(&y, m * n).unwrap();
        ltx.k("gemm_mm_q5k", &[(&x, 0), (&w5, 0), (&y, 0)], &consts, [blocks(n, 128), blocks(m, 64), 1], [256, 1, 1]).unwrap();
        let exact = ltx.download(&y, m * n).unwrap();
        let (e, t) = through_half.iter().zip(&exact).fold((0.0f64, 0.0f64), |(e, t), (a, b)| (e + f64::from(a - b).powi(2), t + f64::from(*b).powi(2)));
        eprintln!("M={m} N={n}  through half against f32 sums: rel-L2 {:.5}", (e / t).sqrt());
        run("Q5_K, block-quantised kernel", "gemm_mm_q5k_wide", &w5, 128);
        run("Q5_K, 64-row tile", "gemm_mm_q5k", &w5, 64);
        run("Q4_K, 64-row tile", "gemm_mm_q4k", &w4, 64);
        run("Q4_K, 64-row, f16 sums", "gemm_mm_q4k_h", &w4, 64);
        run("f16, 64-row tile", "gemm_mm_f16w", &f16, 64);
        run("f16, 128-row (gemm_mm_f16)", "gemm_mm_f16", &f16, 128);
    }
}

/// The int8 multiply against the same thing worked out on the host.
#[test]
#[ignore = "needs a card"]
fn int8_matmul_is_the_host_product() {
    let mut gpu = CudaGpu::new(0).unwrap();
    let ltx = LtxGpu::new(&mut gpu).unwrap();
    let mut seed = 1u64;
    let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0 };
    for (m, n, k) in [(1usize, 2048usize, 2048usize), (7, 128, 256), (1030, 512, 768), (3520, 4096, 4096)] {
        let x: Vec<f32> = (0..m * k).map(|_| next() * 3.0).collect();
        let w: Vec<i8> = (0..n * k).map(|_| (next() * 127.0) as i8).collect();
        let ws: Vec<f32> = (0..n).map(|_| 0.001 + next().abs() * 0.01).collect();
        let bias: Vec<f32> = (0..n).map(|_| next()).collect();
        let bytes: Vec<u8> = w.iter().map(|v| *v as u8).collect();
        let lin = GpuLin { w: Lin { w: Repr::S8 { w: ltx.gpu.upload_bytes(&bytes).unwrap(), scale: ltx.f32(&ws).unwrap() }, n, k }, bias: Some(ltx.f32(&bias).unwrap()) };
        let (xb, y) = (ltx.f32(&x).unwrap(), ltx.alloc(m * n).unwrap());
        ltx.mm(&xb, &lin, &y, m).unwrap();
        let got = ltx.download(&y, m * n).unwrap();
        // a few rows are enough, the first and the last among them
        let (mut worst, mut most) = (0.0f32, 0.0f32);
        for r in [0, m / 3, m / 2, m - 1] {
            let mut row = x[r * k..(r + 1) * k].to_vec();
            for run in row.chunks_mut(256) {
                for stride in [1usize, 4, 16, 64] {
                    for first in (0..256).step_by(4 * stride).flat_map(|g| g..g + stride) {
                        let v = [0, 1, 2, 3].map(|p| run[first + p * stride]);
                        let half = 0.5 * v.iter().sum::<f32>();
                        for p in 0..4 { run[first + p * stride] = half - v[3 - p]; }
                    }
                }
            }
            let top = row.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let q: Vec<i32> = row.iter().map(|v| (v * (127.0 / top)).round_ties_even() as i32).collect();
            for c in (0..n).step_by(1 + n / 97).chain([n - 1]) {
                let dot: i32 = q.iter().zip(&w[c * k..(c + 1) * k]).map(|(a, b)| a * *b as i32).sum();
                let want = dot as f32 * ws[c] * (top / 127.0) + bias[c];
                worst = worst.max((got[r * n + c] - want).abs());
                most = most.max(want.abs());
            }
        }
        println!("{m}x{k}x{n}: worst {worst:.5} of {most:.3}");
        assert!(most > 0.0 && most.is_finite() && worst <= most * 2e-3, "{m}x{k}x{n}");
    }
}
