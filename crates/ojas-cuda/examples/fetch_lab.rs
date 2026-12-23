//! What fetching a kernel's code costs: the same multiply-adds as a loop over 64 of them and
//! written out one after another, between launches of another large kernel, as in a decode step
//! where no kernel follows itself. `fetch_lab`
use ojas_core::Device;
use ojas_cuda::CudaGpu;

fn main() -> anyhow::Result<()> {
    let g = CudaGpu::new(0)?;
    let src = |rounds: usize, unroll: usize, salt: f32| format!(r#"
extern "C" __global__ void work(float* y, float a, float b) {{
    float x[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) x[i] = y[i] + threadIdx.x + {salt:?}f;
    #pragma unroll {unroll}
    for (int r = 0; r < {rounds}; r++) {{
        #pragma unroll
        for (int i = 0; i < 64; i++) x[i & 7] = fmaf(x[i & 7], a, b);
    }}
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) s += x[i];
    if (s == 12345.f) y[threadIdx.x & 7] = s;
}}"#);
    let y = g.upload(&[0f32; 8]);
    let c = [0.5f32.to_bits(), 0.25f32.to_bits()];
    let other = g.pipeline(&src(128, 128, 7.0), "work")?;
    // us a pair of launches in a recording of 100 of them
    let time = |k: Option<&_>, blocks: u32| -> anyhow::Result<f64> {
        let rec = g.capture(&mut |_| {
            for _ in 0..100 {
                g.dispatch_pipeline(&other, &[(&y, 0)], &c, [blocks, 1, 1], [128, 1, 1], 0)?;
                if let Some(k) = k { g.dispatch_pipeline(k, &[(&y, 0)], &c, [blocks, 1, 1], [128, 1, 1], 0)?; }
            }
            Ok(())
        })?.expect("a recording");
        let mut best = 1e9f64;
        for _ in 0..60 { let t = std::time::Instant::now(); g.replay(&rec)?; best = best.min(t.elapsed().as_secs_f64() * 1e4); }
        Ok(best)
    };
    for blocks in [1u32, 84] {
        let alone = time(None, blocks)?;
        for rounds in [4usize, 16, 64] {
            let looped = g.pipeline(&src(rounds, 1, 0.0), "work")?;
            let flat = g.pipeline(&src(rounds, rounds, 0.0), "work")?;
            println!("{blocks:>2} blocks, {:>4} multiply-adds a thread: loop {:.2} us, written out ({} KB) {:.2} us", rounds * 64,
                time(Some(&looped), blocks)? - alone, rounds, time(Some(&flat), blocks)? - alone);
        }
    }
    Ok(())
}
