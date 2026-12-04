//! Launches the `fill` kernel from its embedded cubin on a compute channel this crate set up
//! itself, and checks every value and the launch dimensions the kernel saw.
//!
//! With `rounds`, also times that many launch-and-wait round trips, to compare against
//! `tools/cuda_latency.c` on the same cubin.
//!
//! usage: ojas-gpu-fill <threads per block> <blocks> [rounds]

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::compute::{Arg, ComputeChannel};
use ojas_gpu_rm::{cubin::Cubin, mem::Gpu};

const FILL: [&[u8]; 2] = [include_bytes!("../../kernels/fill_sm86.cubin"), include_bytes!("../../kernels/fill_sm120.cubin")];

fn main() -> Result<()> {
    let arg = |i: usize| -> Result<u32> { std::env::args().nth(i).and_then(|s| s.parse().ok()).context("usage: ojas-gpu-fill <threads per block> <blocks>") };
    let (block, grid) = (arg(1)?, arg(2)?);
    ensure!((1..=1024).contains(&block) && (1..=4096).contains(&grid), "block 1..=1024, blocks 1..=4096");
    let n = (block * grid) as usize;
    let base = 1000u32;

    let gpu = Gpu::open(0)?;
    let before = gpu.memory_info()?.1;
    {
        let mut out = gpu.alloc_host(n * 4)?;
        let mut dims = gpu.alloc_host(24)?;
        out.as_mut_slice().fill(0xff);
        dims.as_mut_slice().fill(0xff);
        let mut compute = ComputeChannel::new(&gpu, 0)?;
        println!("compute channel up");
        let module = compute.load(&gpu, Cubin::parse(gpu.classes().generation.pick(FILL))?)?;
        let args = [Arg::Ptr(out.gpu_address()), Arg::Ptr(dims.gpu_address()), Arg::U32(base)];
        let t = std::time::Instant::now();
        // SAFETY: `out` holds `n` words, `dims` six, both alive past the call.
        unsafe { compute.launch(&module, "fill", [grid, 1, 1], [block, 1, 1], &args)? };
        println!("launch of {grid} x {block} finished in {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
        let word = |b: &[u8], i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
        let seen: Vec<u32> = (0..6).map(|i| word(dims.as_mut_slice(), i)).collect();
        println!("the kernel saw block {:?}, grid {:?}", &seen[..3], &seen[3..]);
        ensure!(seen == [block, 1, 1, grid, 1, 1], "wrong launch dimensions");
        let values = out.as_mut_slice();
        if let Some(i) = (0..n).find(|&i| word(values, i) != base + i as u32) {
            anyhow::bail!("value {i}: {:#x}, expected {:#x}", word(values, i), base + i as u32);
        }
        println!("all {n} values are right");
        let rounds: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(0).min(1_000_000);
        if rounds > 0 {
            let mut times = Vec::with_capacity(rounds);
            for r in 0..rounds {
                // A different value every round: a launch that ran from a stale record shows.
                let base = 7919u32.wrapping_mul(r as u32 + 1);
                let args = [Arg::Ptr(out.gpu_address()), Arg::Ptr(dims.gpu_address()), Arg::U32(base)];
                let t = std::time::Instant::now();
                // SAFETY: as above.
                unsafe { compute.launch(&module, "fill", [grid, 1, 1], [block, 1, 1], &args)? };
                times.push(t.elapsed().as_secs_f64() * 1e6);
                let values = out.as_mut_slice();
                for i in [0, n / 2, n - 1] {
                    ensure!(word(values, i) == base.wrapping_add(i as u32), "round {r}, value {i}: {:#x}, expected {:#x}", word(values, i), base.wrapping_add(i as u32));
                }
            }
            times.sort_by(f64::total_cmp);
            println!("{rounds} round trips, each checked: median {:.2} us, 99th percentile {:.2} us", times[rounds / 2], times[rounds * 99 / 100]);
        }
        if let Some(e) = compute.error() {
            anyhow::bail!("the channel reported: {e}");
        }
    }
    println!("video memory freed: {:+} KiB against the start", (gpu.memory_info()?.1 as i64 - before as i64) / 1024);
    Ok(())
}
