//! Inkling 2 on CUDA: the chunked prompt path against one decode step per prompt token, and the
//! prompt rate.
//!
//! For each prompt length the next-token logits after both paths are compared (largest
//! difference, the argmax and the overlap of the top 5). The prompt is a fixed pseudo-random
//! sequence of ids. Then a prompt of `rate_len` tokens is timed through the chunked path.
//!
//! usage: inkling_prefill <gguf> [lengths,comma,separated] [rate_len] [context]

use anyhow::Result;

fn top(l: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
    idx.truncate(k);
    idx
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: inkling_prefill <gguf> [lengths] [rate_len]");
    let lengths: Vec<usize> = std::env::args().nth(2)
        .map(|s| s.split(',').map(|t| t.trim().parse().expect("length")).collect())
        .unwrap_or_else(|| vec![5, 40, 700, 1300]);
    let rate_len: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(512);
    let context: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let longest = lengths.iter().copied().max().unwrap_or(0).max(rate_len);

    let mut seed = 0x2545_f491u32;
    let prompt: Vec<u32> = (0..longest).map(|_| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        1000 + (seed >> 8) % 150_000
    }).collect();

    let mut g = ojas_formats::gguf::Gguf::open(&path)?;
    let m = ojas_cuda::CudaInkling::load(&mut g, context)?;

    let mut ok = true;
    for &n in &lengths {
        let (head, last) = (&prompt[..n - 1], prompt[n - 1]);
        m.reset();
        m.prefill_sequential(head, 0)?;
        let a = m.step_logits(last, n - 1)?;
        m.reset();
        m.prefill_chunks(head, 0)?;
        let b = m.step_logits(last, n - 1)?;
        let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let (ta, tb) = (top(&a, 5), top(&b, 5));
        let overlap = ta.iter().filter(|i| tb.contains(i)).count();
        let same = ta[0] == tb[0];
        ok &= same;
        println!("n {n:5}: max |dlogit| {diff:.4}, argmax {} ({} vs {}), top-5 overlap {overlap}/5",
                 if same { "same" } else { "DIFFERENT" }, ta[0], tb[0]);
    }

    m.reset();
    m.prefill_chunks(&prompt[..rate_len], 0)?;
    let runs = 5;
    let t = std::time::Instant::now();
    for _ in 0..runs {
        m.reset();
        m.prefill_chunks(&prompt[..rate_len], 0)?;
    }
    let s = t.elapsed().as_secs_f64() / runs as f64;
    println!("prompt of {rate_len} tokens: {:.1} ms, {:.1} tok/s", s * 1e3, rate_len as f64 / s);
    // OJAS_CUDA_PROFILE=1: the per-kernel time of one more prompt
    m.profile_report("parity and timing runs (discarded)");
    m.reset();
    m.prefill_chunks(&prompt[..rate_len], 0)?;
    m.profile_report(&format!("prompt of {rate_len} tokens"));
    if !ok { std::process::exit(1); }
    Ok(())
}
