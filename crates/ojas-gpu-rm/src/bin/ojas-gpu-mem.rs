//! Allocates video and pinned host memory through the Resource Manager, maps both into the GPU's
//! address space, checks video memory by writing and reading it from the CPU, and frees it all.
//! Nothing runs on the GPU.
//!
//! usage: ojas-gpu-mem [MiB of the large buffer, default 1]

use anyhow::{ensure, Result};
use ojas_gpu_rm::mem::Gpu;
use std::time::Instant;

fn pattern(i: usize) -> u32 {
    (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_5a5a
}

/// Write the pattern over every `step`th word, drop the mapping, map again and read it back.
fn check(gpu: &Gpu, len: usize, step: usize) -> Result<()> {
    let t = Instant::now();
    let mut buf = gpu.alloc_vram(len)?;
    let (_, during) = gpu.memory_info()?;
    println!("  {} KiB of video memory at GPU address {:#x}; {} MiB free", buf.len() / 1024, buf.gpu_address(), during >> 20);
    {
        let mut view = buf.cpu_map()?;
        for i in (0..view.words()).step_by(step) {
            view.write(i, pattern(i));
        }
    }
    let view = buf.cpu_map()?;
    let mut checked = 0usize;
    for i in (0..view.words()).step_by(step) {
        ensure!(view.read(i) == pattern(i), "word {i}: read {:#x}, wrote {:#x}", view.read(i), pattern(i));
        checked += 1;
    }
    println!("  {checked} words read back through a second mapping, all equal ({:.2}s)", t.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    let mib: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    ensure!((1..=1024).contains(&mib), "1 to 1024 MiB");
    let gpu = Gpu::open(0)?;
    let (total, before) = gpu.memory_info()?;
    println!("{} MiB of video memory, {} MiB free", total >> 20, before >> 20);

    println!("small buffer, every word:");
    check(&gpu, 1 << 20, 1)?;
    if mib > 1 {
        println!("{mib} MiB buffer, one word in 257:");
        check(&gpu, mib << 20, 257)?;
    }

    println!("pinned host memory:");
    {
        let mut host = gpu.alloc_host(1 << 20)?;
        host.as_mut_slice().fill(0xa5);
        ensure!(host.as_mut_slice().iter().all(|&b| b == 0xa5), "host pages lost their contents");
        println!("  1 MiB pinned at GPU address {:#x}", host.gpu_address());
    }

    let (_, after) = gpu.memory_info()?;
    println!("after freeing: {} MiB free ({:+} KiB against the start)", after >> 20, (after as i64 - before as i64) / 1024);
    Ok(())
}
