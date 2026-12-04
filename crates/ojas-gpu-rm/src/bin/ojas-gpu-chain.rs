//! A chain of dependent launches, `inc` back and forth between two buffers in video memory,
//! prepared once and replayed: checks that every launch saw its predecessor's writes, and times
//! a replay. `tools/cuda_chain.c` does the same work through CUDA.
//!
//! usage: ojas-gpu-chain <threads per block> <blocks> <launches, even> <replays>

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::compute::{Arg, ComputeChannel, Launch, Order};
use ojas_gpu_rm::{cubin::Cubin, mem::Gpu};

const INC: [&[u8]; 2] = [include_bytes!("../../kernels/inc_sm86.cubin"), include_bytes!("../../kernels/inc_sm120.cubin")];

fn main() -> Result<()> {
    let arg = |i: usize| -> Result<u32> {
        std::env::args().nth(i).and_then(|s| s.parse().ok()).context("usage: ojas-gpu-chain <block> <blocks> <launches> <replays>")
    };
    let (block, grid, links, replays) = (arg(1)?, arg(2)?, arg(3)? as usize, arg(4)?);
    ensure!((1..=1024).contains(&block) && (1..=1024).contains(&grid), "block and blocks 1..=1024");
    ensure!(links % 2 == 0 && (2..=4096).contains(&links), "an even number of launches, 2..=4096");
    ensure!((1..=10_000).contains(&replays), "replays 1..=10000");
    let n = (block * grid) as usize;

    let gpu = Gpu::open(0)?;
    let mut a = gpu.alloc_vram(n * 4)?;
    let mut b = gpu.alloc_vram(n * 4)?;
    let mut compute = ComputeChannel::new(&gpu, 0)?;
    let module = compute.load(&gpu, Cubin::parse(gpu.classes().generation.pick(INC))?)?;
    let forth = [Arg::Ptr(a.gpu_address()), Arg::Ptr(b.gpu_address())];
    let back = [Arg::Ptr(b.gpu_address()), Arg::Ptr(a.gpu_address())];
    let launches: Vec<Launch> = (0..links)
        .map(|i| Launch { name: "inc", grid: [grid, 1, 1], block: [block, 1, 1], args: if i % 2 == 0 { &forth } else { &back }, dynamic_shared: 0 })
        .collect();

    for order in [Order::WaitIdle, Order::Dependent] {
        {
            let mut view = a.cpu_map()?;
            (0..n).for_each(|i| view.write(i, i as u32));
            let mut view = b.cpu_map()?;
            (0..n).for_each(|i| view.write(i, 0));
        }
        let chain = compute.chain(&gpu, &module, &launches, order)?;
        let mut times = Vec::with_capacity(replays as usize);
        for _ in 0..replays {
            let t = std::time::Instant::now();
            // SAFETY: both buffers hold `n` words and outlive the call; only the chain touches
            // them while it runs.
            unsafe { compute.run(&chain)? };
            times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let want = |i: usize| (i as u32).wrapping_add(replays.wrapping_mul(links as u32));
        let view = a.cpu_map()?;
        let wrong = (0..n).filter(|&i| view.read(i) != want(i)).count();
        ensure!(wrong == 0, "{order:?}: {wrong} of {n} values are wrong (first reads {}, expected {})", view.read(0), want(0));
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        println!("ours {order:?}: all values right after {replays} x {links} launches; replay median {median:.1} us, {:.3} us per launch", median / links as f64);
        if let Some(e) = compute.error() {
            anyhow::bail!("the channel reported: {e}");
        }
    }
    Ok(())
}
