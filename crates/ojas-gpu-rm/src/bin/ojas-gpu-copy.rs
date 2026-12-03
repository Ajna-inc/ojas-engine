//! Moves a buffer host -> video memory -> video memory -> host with the copy engine, over a
//! channel this crate set up itself, and compares the bytes. No shader code runs.
//!
//! usage: ojas-gpu-copy <KiB>

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::{channel::CopyChannel, mem::Gpu};
use std::time::Instant;

fn main() -> Result<()> {
    let kib: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).context("usage: ojas-gpu-copy <KiB>")?;
    ensure!((4..=256 << 10).contains(&kib), "4 KiB to 256 MiB");
    let len = kib << 10;
    let gpu = Gpu::open(0)?;
    let before = gpu.memory_info()?.1;
    {
        let mut src = gpu.alloc_host(len)?;
        let mut dst = gpu.alloc_host(len)?;
        let a = gpu.alloc_vram(len)?;
        let b = gpu.alloc_vram(len)?;
        for (i, chunk) in src.as_mut_slice().chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&((i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_5a5a).to_le_bytes());
        }
        dst.as_mut_slice().fill(0);
        let mut channel = CopyChannel::new(&gpu)?;
        println!("channel up");
        let mut step = |name: &str, d: u64, s: u64| -> Result<()> {
            let t = Instant::now();
            // SAFETY: `d` and `s` are the buffers above, `len` bytes each, alive until the end
            // of this block, and nothing else touches them meanwhile.
            unsafe { channel.copy(d, s, len) }.with_context(|| name.to_string())?;
            println!("  {name:<14} {:8.2} GB/s ({:.3} ms)", len as f64 / t.elapsed().as_secs_f64() / 1e9, t.elapsed().as_secs_f64() * 1e3);
            Ok(())
        };
        // The first rounds also let the clocks ramp up; read rates from the last.
        for round in 1..=4 {
            println!("round {round}, {kib} KiB:");
            step("host to VRAM", a.gpu_address(), src.gpu_address())?;
            step("VRAM to VRAM", b.gpu_address(), a.gpu_address())?;
            step("VRAM to host", dst.gpu_address(), b.gpu_address())?;
        }
        let want = src.as_mut_slice().to_vec();
        let got = dst.as_mut_slice();
        if let Some(i) = (0..len).find(|&i| got[i] != want[i]) {
            anyhow::bail!("byte {i}: got {:#04x}, sent {:#04x}", got[i], want[i]);
        }
        println!("all {len} bytes came back equal");
        if let Some(e) = channel.error() {
            anyhow::bail!("the channel reported: {e}");
        }
    }
    println!("video memory freed: {:+} KiB against the start", (gpu.memory_info()?.1 as i64 - before as i64) / 1024);
    Ok(())
}
