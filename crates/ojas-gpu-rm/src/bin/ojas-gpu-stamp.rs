//! Where a chain of dependent launches spends its time: each launch stamps the GPU's global
//! timer on entry and exit. `tools/cuda_stamp.c` does the same through a CUDA graph.
//!
//! usage: ojas-gpu-stamp <threads per block> <blocks>

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::compute::{Arg, ComputeChannel, Launch, Order};
use ojas_gpu_rm::{cubin::Cubin, mem::Gpu};

const STAMP: [&[u8]; 2] = [include_bytes!("../../kernels/stamp_sm86.cubin"), include_bytes!("../../kernels/stamp_sm120.cubin")];
const LINKS: usize = 1000;

fn main() -> Result<()> {
    let arg = |i: usize| -> Result<u32> { std::env::args().nth(i).and_then(|s| s.parse().ok()).context("usage: ojas-gpu-stamp <block> <blocks>") };
    let (block, grid) = (arg(1)?, arg(2)?);
    ensure!((1..=1024).contains(&block) && (1..=1024).contains(&grid), "block and blocks 1..=1024");
    let n = (block * grid) as usize;
    let gpu = Gpu::open(0)?;
    let a = gpu.alloc_vram(n * 4)?;
    let b = gpu.alloc_vram(n * 4)?;
    let mut log = gpu.alloc_vram(LINKS * 16)?;
    let mut compute = ComputeChannel::new(&gpu, 0)?;
    let module = compute.load(&gpu, Cubin::parse(gpu.classes().generation.pick(STAMP))?)?;
    let args: Vec<[Arg; 3]> = (0..LINKS)
        .map(|i| {
            let (from, to) = if i % 2 == 0 { (&a, &b) } else { (&b, &a) };
            [Arg::Ptr(from.gpu_address()), Arg::Ptr(to.gpu_address()), Arg::Ptr(log.gpu_address() + 16 * i as u64)]
        })
        .collect();
    let launches: Vec<Launch> = args.iter().map(|args| Launch { name: "stamp", grid: [grid, 1, 1], block: [block, 1, 1], args, dynamic_shared: 0 }).collect();
    let chain = compute.chain(&gpu, &module, &launches, Order::Dependent)?;
    let (mut period, mut inside) = (Vec::new(), Vec::new());
    for _ in 0..200 {
        // SAFETY: the buffers hold what each launch touches and outlive the call.
        unsafe { compute.run(&chain)? };
        let view = log.cpu_map()?;
        let time = |w: usize| view.read(w) as u64 | (view.read(w + 1) as u64) << 32;
        period.push((time(4 * (LINKS - 1)) - time(0)) as f64 / (LINKS - 1) as f64);
        inside.push((0..LINKS).map(|i| time(4 * i + 2) - time(4 * i)).sum::<u64>() as f64 / LINKS as f64);
    }
    let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (p, k) = (median(&mut period), median(&mut inside));
    println!("ours Dependent: start to start {p:.0} ns; inside the first thread {k:.0} ns; the rest {:.0} ns", p - k);
    Ok(())
}
