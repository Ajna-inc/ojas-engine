use ojas_core::Device;
use ojas_cuda::CudaGpu;
fn main() {
    let gpu = CudaGpu::new(0).unwrap();
    for acc32 in [true, false] {
        let src = if acc32 { r#"
extern "C" __global__ void peak(float* out, int iters) {
    float a[16][4]; unsigned x0 = threadIdx.x, x1 = x0 * 3, x2 = x0 + 7, x3 = x0 ^ 5;
    for (int i = 0; i < 16; i++) for (int j = 0; j < 4; j++) a[i][j] = 0.f;
    for (int it = 0; it < iters; it++) {
        #pragma unroll
        for (int i = 0; i < 16; i++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(a[i][0]), "+f"(a[i][1]), "+f"(a[i][2]), "+f"(a[i][3]) : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(x0), "r"(x1));
    }
    float s = 0.f; for (int i = 0; i < 16; i++) for (int j = 0; j < 4; j++) s += a[i][j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}"# } else { r#"
extern "C" __global__ void peak(float* out, int iters) {
    unsigned a[16][2]; unsigned x0 = threadIdx.x, x1 = x0 * 3, x2 = x0 + 7, x3 = x0 ^ 5;
    for (int i = 0; i < 16; i++) for (int j = 0; j < 2; j++) a[i][j] = 0u;
    for (int it = 0; it < iters; it++) {
        #pragma unroll
        for (int i = 0; i < 16; i++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                : "+r"(a[i][0]), "+r"(a[i][1]) : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(x0), "r"(x1));
    }
    float s = 0.f; for (int i = 0; i < 16; i++) for (int j = 0; j < 2; j++) s += (float)a[i][j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}"# };
        let p = gpu.pipeline(src, "peak").unwrap();
        let out = gpu.alloc_bytes(84 * 8 * 256 * 4).unwrap();
        for (warps, blocks) in [(8usize, 84usize), (8, 168), (16, 84)] {
            let iters = 4000u32;
            let mut best = f64::MAX;
            for _ in 0..8 {
                gpu.sync().unwrap();
                let t0 = std::time::Instant::now();
                gpu.dispatch_pipeline(&p, &[(&out, 0)], &[iters], [blocks as u32, 1, 1], [(warps * 32) as u32, 1, 1], 0).unwrap();
                gpu.sync().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let flops = 2.0 * 16.0 * 8.0 * 16.0 * 16.0 * iters as f64 * (warps * blocks) as f64;
            println!("acc32={acc32} warps/block {warps} blocks {blocks}: {:.1} TFLOPS", flops / best / 1e12);
        }
    }
}
