//! Raw fp16 `mma` throughput ceiling: every lane loads its registers once and
//! then runs `reps` m16n8k16 instructions (or int8 m16n8k32 ones). Reports multiplies per second
//! (64 per lane instruction, 128 for int8) for several block sizes and grid shapes.

use std::time::Instant;

use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;

const SRC: &str = r#"
#include <cuda_fp16.h>
extern "C" __global__ void rate(const float* in, float* out, int reps, int mode) {
    int tid = threadIdx.x, lane = tid & 31;
    __shared__ __half sA[16 * 32];
    __shared__ __half sB[16 * 8];
    for (int idx = tid; idx < 16 * 32; idx += 32) sA[idx] = __float2half(in[idx % 64]);
    for (int idx = tid; idx < 16 * 8; idx += 32) sB[idx] = __float2half(in[idx % 64]);
    __syncthreads();
    unsigned a0, a1, a2, a3, b0, b1;
    const __half* aptr = &sA[(lane % 16) * 32 + (lane / 16) * 8];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "l"(aptr));
    const __half* bptr = &sB[(lane % 16) * 8];
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.b16 {%0,%1}, [%2];"
        : "=r"(b0), "=r"(b1) : "l"(bptr));
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (mode < 4) for (int r = 0; r < reps; r++) {
        if (mode >= 1) asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.b16 {%0,%1}, [%2];"
            : "=r"(b0), "=r"(b1) : "l"(bptr));
        if (mode >= 2) asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "l"(aptr));
        if (mode < 3) asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    // int8: twice the multiplies an instruction; two sums, so none waits for the one before
    int d[2][4] = {};
    if (mode == 4) for (int r = 0; r < reps; r++) {
        int (&e)[4] = d[r & 1];
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(e[0]), "+r"(e[1]), "+r"(e[2]), "+r"(e[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    float h[4][4] = {};
    if (mode == 5) for (int r = 0; r < reps; r += 4) {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(h[i][0]), "+f"(h[i][1]), "+f"(h[i][2]), "+f"(h[i][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (lane == 0) out[blockIdx.x] = c0 + c1 + c2 + c3 + (float)(d[0][0] + d[1][1]) + h[0][0] + h[1][1] + h[2][2] + h[3][3];
}
"#;

fn main() -> anyhow::Result<()> {
    let g = CudaGpu::new(0)?;
    let f = g.pipeline(SRC, "rate")?;
    let input: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.1).collect();
    let ind = g.upload(&input);
    for (mode, name) in [(0u32, "mma only"), (1, "B load + mma"), (2, "A+B load + mma"), (3, "B+A loads only"), (4, "int8 mma, 2 sums"), (5, "mma, 4 sums")] {
    for (block, blocks, reps) in [(256u32, 128u32, 256u32), (256, 1024, 64), (256, 1344, 4096)] {
        let od = g.upload(&vec![0.0; blocks as usize]);
        let go = || {
            g.dispatch_pipeline(&f, &[(&ind, 0), (&od, 0)], &[reps, mode], [blocks, 1, 1], [block, 1, 1], 0).unwrap();
            g.submit(g.begin()).unwrap();
        };
        go();
        let t = Instant::now();
        for _ in 0..5 { go(); }
        let dt = t.elapsed().as_secs_f64() / 5.0;
        let mults = blocks as f64 * block as f64 * reps as f64 * if mode == 4 { 128.0 } else { 64.0 };
        println!("{name:<16} block {block:>3} x {blocks:>5} blocks, {reps:>4} reps: {:>8.3} ms  -> {:>6.2} T mults/s-equiv", dt * 1e3, mults / dt / 1e12);
    }
    }
    Ok(())
}
