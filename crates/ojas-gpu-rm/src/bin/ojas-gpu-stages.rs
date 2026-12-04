//! Stages of independent launches, each stage depending on all of the one before: launch `w` of a
//! stage reads what launch `w + 1` of the previous stage wrote and adds one, so any launch that
//! starts before the previous stage has finished shows up as a wrong final value. Times the same
//! work run one launch at a time and with each stage's launches started together.
//! `tools/cuda_stages.c` does it through CUDA.
//!
//! usage: ojas-gpu-stages <threads per block> <blocks> <launches per stage> <stages, even> <replays>

use anyhow::{bail, ensure, Context, Result};
use ojas_gpu_rm::compute::{Arg, ComputeChannel, Launch, Order};
use ojas_gpu_rm::{cubin::Cubin, mem::Gpu};

const INC: [&[u8]; 2] = [include_bytes!("../../kernels/inc_sm86.cubin"), include_bytes!("../../kernels/inc_sm120.cubin")];

fn main() -> Result<()> {
    let arg = |i: usize| -> Result<u32> {
        std::env::args().nth(i).and_then(|s| s.parse().ok()).context("usage: ojas-gpu-stages <block> <blocks> <width> <stages> <replays>")
    };
    let (block, grid, width, stages, replays) = (arg(1)?, arg(2)?, arg(3)? as usize, arg(4)? as usize, arg(5)?);
    ensure!((1..=1024).contains(&block) && (1..=1024).contains(&grid), "block and blocks 1..=1024");
    ensure!((1..=16).contains(&width) && stages % 2 == 0 && stages >= 2 && width * stages <= 4096, "width 1..=16, an even number of stages, at most 4096 launches");
    ensure!((1..=10_000).contains(&replays), "replays 1..=10000");
    let n = (block * grid) as usize;

    let gpu = Gpu::open(0)?;
    let mut buffers = [Vec::new(), Vec::new()];
    for side in &mut buffers {
        for _ in 0..width {
            side.push(gpu.alloc_vram(n * 4)?);
        }
    }
    let mut compute = ComputeChannel::new(&gpu, 0)?;
    let module = compute.load(&gpu, Cubin::parse(gpu.classes().generation.pick(INC))?)?;
    let args: Vec<[Arg; 2]> = (0..stages * width)
        .map(|i| {
            let (s, w) = (i / width, i % width);
            [Arg::Ptr(buffers[s % 2][(w + 1) % width].gpu_address()), Arg::Ptr(buffers[(s + 1) % 2][w].gpu_address())]
        })
        .collect();
    let launches: Vec<Launch> = args.iter().map(|a| Launch { name: "inc", grid: [grid, 1, 1], block: [block, 1, 1], args: a, dynamic_shared: 0 }).collect();
    let start = |w: usize, i: usize| (w as u32 * 10_000_000).wrapping_add(i as u32);

    for (label, order) in [("one at a time", Order::Dependent), ("stages together", Order::Stages(width))] {
        for (p, side) in buffers.iter_mut().enumerate() {
            for (w, b) in side.iter_mut().enumerate() {
                let mut view = b.cpu_map()?;
                (0..n).for_each(|i| view.write(i, if p == 0 { start(w, i) } else { 0 }));
            }
        }
        let chain = compute.chain(&gpu, &module, &launches, order)?;
        let mut times = Vec::with_capacity(replays as usize);
        for _ in 0..replays {
            let t = std::time::Instant::now();
            // SAFETY: every buffer holds `n` words and outlives the call; only the chain touches
            // them while it runs, and no two launches of a stage write the same one.
            unsafe { compute.run(&chain)? };
            times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let total = replays as usize * stages;
        for w in 0..width {
            let view = buffers[0][w].cpu_map()?;
            let want = |i: usize| start((w + total) % width, i).wrapping_add(total as u32);
            let wrong = (0..n).filter(|&i| view.read(i) != want(i)).count();
            ensure!(wrong == 0, "{label}: lane {w}: {wrong} of {n} values are wrong (first reads {}, expected {})", view.read(0), want(0));
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        println!("ours {label:15}: all values right after {replays} x {stages} stages of {width}; replay median {median:.1} us, {:.3} us per stage", median / stages as f64);
        if let Some(e) = compute.error() {
            bail!("the channel reported: {e}");
        }
    }
    Ok(())
}
