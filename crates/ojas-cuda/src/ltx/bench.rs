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
