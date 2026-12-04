//! The smallest graph the GPU's scheduler has to gather: A and B are started together and C
//! waits for both. C adds one to what A wrote, and again to what B wrote through a second node D
//! that also waits for both, so a start that does not wait shows as a wrong value.
//!
//! With `one` there is no D: a single record waits, and each root uses one action only.
//!
//! usage: ojas-gpu-join <threads per block> <blocks> <runs> <once|reload> <one|two>

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::compute::{Arg, ComputeChannel, Launch, Node};
use ojas_gpu_rm::{cubin::Cubin, mem::Gpu};

const INC: &[u8] = include_bytes!("../../kernels/inc_sm86.cubin");

fn main() -> Result<()> {
    let arg = |i: usize| -> Result<String> { std::env::args().nth(i).context("usage: ojas-gpu-join <block> <blocks> <runs> <once|reload> <one|two>") };
    let (block, grid, runs): (u32, u32, u32) = (arg(1)?.parse()?, arg(2)?.parse()?, arg(3)?.parse()?);
    let reload = match arg(4)?.as_str() {
        "once" => false,
        "reload" => true,
        other => anyhow::bail!("once or reload, not {other}"),
    };
    let waiters: usize = match arg(5)?.as_str() {
        "one" => 1,
        "two" => 2,
        other => anyhow::bail!("one or two, not {other}"),
    };
    ensure!((1..=1024).contains(&block) && (1..=1024).contains(&grid) && (1..=100_000).contains(&runs), "sizes out of range");
    ensure!(reload || runs == 1, "without reload the graph runs once");
    let n = (block * grid) as usize;
    let gpu = Gpu::open(0)?;
    // inputs of A and B, their outputs, and the outputs of C and D
    let mut buffers = Vec::new();
    for _ in 0..6 {
        buffers.push(gpu.alloc_vram(n * 4)?);
    }
    let mut compute = ComputeChannel::new(&gpu, 0)?;
    let module = compute.load(&gpu, Cubin::parse(INC)?)?;
    let at: Vec<Arg> = buffers.iter().map(|b| Arg::Ptr(b.gpu_address())).collect();
    let args = [[at[0], at[2]], [at[1], at[3]], [at[2], at[4]], [at[3], at[5]]];
    let nodes: Vec<Node> = args.iter().map(|a| Node::Kernel(Launch { name: "inc", grid: [grid, 1, 1], block: [block, 1, 1], args: a, dynamic_shared: 0 })).collect();
    let mut nodes = nodes;
    nodes.truncate(2 + waiters);
    let mut waits = vec![vec![], vec![], vec![0, 1], vec![0, 1]];
    waits.truncate(2 + waiters);
    let chain = compute.graph(&gpu, &module, &nodes, &waits, reload)?;
    for run in 0..runs {
        for (k, b) in buffers.iter_mut().enumerate() {
            let mut view = b.cpu_map()?;
            (0..n).for_each(|i| view.write(i, if k < 2 { run.wrapping_mul(7919).wrapping_add((k * 1_000_000 + i) as u32) } else { 0 }));
        }
        // SAFETY: every buffer holds `n` words and outlives the call; only the graph touches them
        // while it runs.
        unsafe { compute.run(&chain)? };
        for k in 0..waiters {
            let view = buffers[4 + k].cpu_map()?;
            let want = |i: usize| run.wrapping_mul(7919).wrapping_add((k * 1_000_000 + i) as u32 + 2);
            let wrong = (0..n).filter(|&i| view.read(i) != want(i)).count();
            ensure!(wrong == 0, "run {run}, output {k}: {wrong} of {n} values wrong (first reads {}, expected {})", view.read(0), want(0));
        }
        if let Some(e) = compute.error() {
            anyhow::bail!("the channel reported: {e}");
        }
    }
    println!("join: {runs} runs of {grid} x {block}, {}: all values right", if reload { "reloaded" } else { "run once" });
    Ok(())
}
