//! Inkling 2 on CUDA across one long fill: the cache is filled once, segment by segment, up to
//! each checkpoint; at every checkpoint the segment's prompt rate and the decode rate there are
//! printed. The decoded positions are overwritten by the next segment.
//!
//! usage: inkling_reach <gguf> <context> [checkpoints,comma,separated] [n_gen]

use anyhow::{ensure, Result};
use ojas_core::Model;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: inkling_reach <gguf> <context> [checkpoints] [n_gen]");
    let context: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1 << 20);
    let marks: Vec<usize> = args.get(3)
        .map(|s| s.split(',').map(|t| t.trim().parse().expect("checkpoint")).collect())
        .unwrap_or_else(|| vec![65536, 131072, 262144, 524288, 786432, 1_040_000]);
    let n_gen: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);

    let mut g = ojas_formats::gguf::Gguf::open(path)?;
    let t = std::time::Instant::now();
    let m = ojas_cuda::CudaInkling::load(&mut g, context)?;
    println!("loaded in {:.1}s; {}", t.elapsed().as_secs_f64(), m.kv_report());
    let ctx = m.context_capacity();
    let longest = marks.iter().copied().max().unwrap_or(0) + n_gen + 1;
    ensure!(longest <= ctx, "checkpoint {} needs {longest} positions; the context holds {ctx}", longest - n_gen - 1);

    let mut seed = 0x2545_f491u32;
    let ids: Vec<u32> = (0..longest).map(|_| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        1000 + (seed >> 8) % 150_000
    }).collect();

    m.reset();
    let (mut at, start) = (0usize, std::time::Instant::now());
    for &mark in &marks {
        let t = std::time::Instant::now();
        m.prefill_chunks(&ids[at..mark], at)?;
        let pp = (mark - at) as f64 / t.elapsed().as_secs_f64();
        at = mark;
        let mut tok = m.forward_id(ids[at], at);
        let t = std::time::Instant::now();
        for i in 1..=n_gen { tok = m.forward_id(tok, at + i); }
        let tg = n_gen as f64 / t.elapsed().as_secs_f64();
        println!("depth {mark:>8}: prompt {pp:7.0} tok/s over the last segment, decode {tg:6.2} tok/s; {:.0}s so far",
                 start.elapsed().as_secs_f64());
    }
    Ok(())
}
