//! Runs Inkling's wide RMS norm, `ink_rmsnorm4`, a kernel that keeps its block sums in shared
//! memory, and compares the result with one computed on the CPU.
//!
//! usage: ojas-gpu-norm <inkling2.cubin> <width> <rows> <rounds>

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::compute::{Arg, ComputeChannel};
use ojas_gpu_rm::{cubin::Cubin, mem::Gpu};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: ojas-gpu-norm <inkling2.cubin> <width> <rows> <rounds>";
    ensure!(args.len() == 4, usage);
    let number = |i: usize| -> Result<usize> { args[i].parse().context(usage) };
    let (n, rows, rounds) = (number(1)?, number(2)?, number(3)?);
    ensure!(n % 4 == 0 && (4..=8192).contains(&n) && (1..=64).contains(&rows) && (1..=100_000).contains(&rounds), "width a multiple of 4 up to 8192, rows up to 64");
    let block = (n / 4).next_multiple_of(32).clamp(32, 1024) as u32;
    let cubin = Cubin::parse(&std::fs::read(&args[0])?)?;
    let k = cubin.kernels.get("ink_rmsnorm4").context("no ink_rmsnorm4")?;
    println!("ink_rmsnorm4: {} registers, {} bytes of stack, {} of shared memory", k.registers, k.stack, k.shared);

    let mut s = 1u32;
    let mut random = |len: usize| -> Vec<f32> { (0..len).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 9) as f32 / (1 << 23) as f32 - 1.0 }).collect() };
    let (x, w) = (random(rows * n), random(n));
    let eps = 1e-6f32;
    let want: Vec<f64> = x.chunks(n).flat_map(|r| { let s = 1.0 / (r.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / n as f64 + eps as f64).sqrt(); r.iter().zip(&w).map(move |(&v, &g)| v as f64 * s * g as f64) }).collect();
    let scale = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();

    let gpu = Gpu::open(0)?;
    let mut input = gpu.alloc_host(rows * n * 4)?;
    let mut weight = gpu.alloc_host(n * 4)?;
    // a guard row behind the output, which the kernel must leave alone
    let mut out = gpu.alloc_host((rows + 1) * n * 4)?;
    let fill = |buffer: &mut [u8], values: &[f32]| buffer.chunks_exact_mut(4).zip(values).for_each(|(b, v)| b.copy_from_slice(&v.to_le_bytes()));
    fill(input.as_mut_slice(), &x);
    fill(weight.as_mut_slice(), &w);
    let mut compute = ComputeChannel::new(&gpu, k.stack)?;
    let module = compute.load(&gpu, cubin)?;
    let launch = [Arg::Ptr(input.gpu_address()), Arg::Ptr(weight.gpu_address()), Arg::Ptr(out.gpu_address()), Arg::U32(n as u32), Arg::U32(eps.to_bits()), Arg::U32(1)];
    let mut times = Vec::with_capacity(rounds);
    let mut worst = 0f64;
    for round in 0..rounds {
        out.as_mut_slice().fill(0xa5);
        let t = std::time::Instant::now();
        // SAFETY: `input` holds `rows * n` floats, `weight` n, `out` more than `rows * n`, all
        // alive past the call.
        unsafe { compute.launch(&module, "ink_rmsnorm4", [rows as u32, 1, 1], [block, 1, 1], &launch)? };
        times.push(t.elapsed().as_secs_f64() * 1e6);
        let bytes = out.as_mut_slice();
        ensure!(bytes[rows * n * 4..].iter().all(|&b| b == 0xa5), "round {round}: written past the output");
        for (i, (b, &v)) in bytes[..rows * n * 4].chunks_exact(4).zip(&want).enumerate() {
            let got = f32::from_le_bytes(b.try_into()?) as f64;
            let error = (got - v).abs() / scale;
            ensure!(error < 1e-5, "round {round}, value {i}: {got} against {v}");
            worst = worst.max(error);
        }
    }
    if let Some(e) = compute.error() {
        anyhow::bail!("the channel reported: {e}");
    }
    times.sort_by(f64::total_cmp);
    println!("{rounds} rounds of {rows} x {n} on {block} threads: worst error {worst:.1e}, median {:.2} us a launch", times[rounds / 2]);
    Ok(())
}
