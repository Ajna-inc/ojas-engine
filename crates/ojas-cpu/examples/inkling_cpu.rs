//! Inkling 2 on the CPU (`CpuInkling`): the prompt the CUDA example `inkling_kv` uses (a fixed
//! pseudo-random sequence of ids, or `OJAS_PROMPT_IDS=<file>`), through chunks of `chunk`
//! tokens, then the next-token logits and `n_gen` greedy tokens. Appends every logits vector
//! (f32, little-endian) to `out` when given, in the order `inkling_kv` writes them, so the two
//! backends can be compared.
//!
//! usage: inkling_cpu <gguf> <context> [lengths,comma,separated] [chunk] [n_gen] [out] [threads]

use anyhow::Result;
use std::io::Write;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: inkling_cpu <gguf> <context> [lengths] [chunk] [n_gen] [out] [threads]");
    let context: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let lengths: Vec<usize> = args.get(3)
        .map(|s| s.split(',').map(|t| t.trim().parse().expect("length")).collect())
        .unwrap_or_else(|| vec![700]);
    let chunk: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(512);
    let n_gen: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut out = match args.get(6).filter(|s| !s.is_empty() && s.as_str() != "-") {
        Some(p) => Some(std::fs::File::create(p)?),
        None => None,
    };
    let threads: usize = args.get(7).and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8));
    let longest = lengths.iter().copied().max().unwrap_or(1);

    let prompt: Vec<u32> = match std::env::var("OJAS_PROMPT_IDS") {
        Ok(f) => {
            let text = std::fs::read_to_string(&f)?;
            let ids: Vec<u32> = text.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty())
                .map(|s| s.parse().expect("token id")).collect();
            anyhow::ensure!(ids.len() >= longest, "{f} holds {} ids; {longest} are needed", ids.len());
            ids
        }
        Err(_) => {
            let mut seed = 0x2545_f491u32;
            (0..longest).map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                1000 + (seed >> 8) % 150_000
            }).collect()
        }
    };

    let t = std::time::Instant::now();
    let mut m = ojas_cpu::CpuInkling::load(path, context, chunk, threads)?;
    println!("loaded in {:.1}s; chunk {chunk}, {threads} threads", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let bytes = m.touch();
    // a short warm-up, so the timings below are of a warm process
    m.forward(&prompt[..16.min(longest)], 0, true)?;
    m.take_times();
    m.take_gemm();
    println!("weights resident ({:.1} GB) and warm-up in {:.1}s", bytes as f64 * 1e-9, t.elapsed().as_secs_f64());
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    for &n in &lengths {
        m.reset();
        let t = std::time::Instant::now();
        m.forward(&prompt[..n - 1], 0, false)?;
        let pp = t.elapsed().as_secs_f64();
        report(&mut m, "prompt");
        let l = m.forward(&prompt[n - 1..n], n - 1, true)?.unwrap();
        if let Some(f) = out.as_mut() {
            f.write_all(&l.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let mut tok = argmax(&l);
        let mut gen = vec![tok];
        let t = std::time::Instant::now();
        for i in 0..n_gen {
            tok = argmax(&m.forward(&[tok], n + i, true)?.unwrap());
            gen.push(tok);
        }
        let tg = t.elapsed().as_secs_f64();
        if n_gen > 0 { report(&mut m, "decode"); }
        println!("n {n:6}: argmax {} greedy {:?}; prompt {:.1} tok/s, decode {:.2} tok/s",
                 gen[0], &gen[1..], (n - 1) as f64 / pp, n_gen as f64 / tg.max(1e-9));
    }
    Ok(())
}

/// Where the time went since the last report.
fn report(m: &mut ojas_cpu::CpuInkling, what: &str) {
    let times = m.take_times();
    let (gs, gm, ga) = m.take_gemm();
    let total: f64 = times.iter().sum();
    println!("  {what}: layer visits {total:.2}s, products {gs:.2}s ({ga:.2}s with their preparation, {:.1} G multiply-adds/s); {}",
             gm as f64 / gs.max(1e-9) * 1e-9,
             ojas_cpu::cpu_inkling::PHASES.iter().zip(times)
                 .map(|(n, t)| format!("{n} {:.0}%", 100.0 * t / total.max(1e-9))).collect::<Vec<_>>().join(", "));
}
