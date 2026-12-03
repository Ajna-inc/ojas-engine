//! Inkling 2 on CUDA: the prompt and decode rates with the cache already filled to a depth.
//!
//! For each depth D the cache is filled with D pseudo-random tokens, then a 512-token prompt
//! chunk at D and 32 decode steps after it are timed.
//!
//! usage: inkling_depth <gguf> [depths,comma,separated] [context, 0 = fit]

use anyhow::{ensure, Result};
use ojas_core::Model;

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: inkling_depth <gguf> [depths] [context]");
    let depths: Vec<usize> = std::env::args().nth(2)
        .map(|s| s.split(',').map(|t| t.trim().parse().expect("depth")).collect())
        .unwrap_or_else(|| vec![0, 16384, 65536, 131072]);
    let context: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (pp, tg) = (512usize, 32usize);

    let mut g = ojas_formats::gguf::Gguf::open(&path)?;
    let m = ojas_cuda::CudaInkling::load(&mut g, context)?;
    let ctx = m.context_capacity();
    let longest = depths.iter().copied().max().unwrap_or(0) + pp + tg;
    ensure!(longest <= ctx, "depth {} needs {longest} positions; the context holds {ctx}", longest - pp - tg);
    let mut seed = 0x2545_f491u32;
    let ids: Vec<u32> = (0..longest).map(|_| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        1000 + (seed >> 8) % 150_000
    }).collect();
    println!("context {ctx}");

    for &d in &depths {
        m.reset();
        if d > 0 { m.prefill_chunks(&ids[..d], 0)?; }
        let chunk = &ids[d..d + pp];
        m.prefill_chunks(chunk, d)?; // warm-up
        let t = std::time::Instant::now();
        let runs = 3;
        for _ in 0..runs { m.prefill_chunks(chunk, d)?; }
        let pp_s = t.elapsed().as_secs_f64() / runs as f64;
        let mut tok = m.forward_id(ids[d + pp], d + pp);
        // OJAS_CUDA_PROFILE=1: the kernels of the prompt chunks, then of the decode steps
        m.profile_report(&format!("depth {d}: fill and prompt chunks"));
        let t = std::time::Instant::now();
        for i in 1..tg { tok = m.forward_id(tok, d + pp + i); }
        let tg_s = t.elapsed().as_secs_f64();
        m.profile_report(&format!("depth {d}: {} decode steps", tg - 1));
        println!("depth {d:>7}: pp{pp} {:8.1} tok/s   tg{tg} {:6.2} tok/s", pp as f64 / pp_s, (tg - 1) as f64 / tg_s);
    }
    Ok(())
}
