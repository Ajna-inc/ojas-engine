//! Inkling 2 on CUDA under the KV cache options (`OJAS_KV_TYPE_K`, `OJAS_KV_TYPE_V`,
//! `OJAS_KV_SPILL`, `OJAS_KV_SPILL_DIR`, `OJAS_KV_DEVICE_TOKENS`).
//!
//! For each prompt length: the prompt through the chunked path, the next-token logits, then
//! `n_gen` greedy tokens; the same prompt again one decode step per token. Prints the cache
//! layout, the argmax, the greedy tokens and the rates, and appends every logits vector (f32,
//! little-endian) to `out` when given, so runs under different options can be compared.
//!
//! The prompt is a fixed pseudo-random sequence of ids, or with `OJAS_PROMPT_IDS=<file>` the
//! token ids of that file (decimal, separated by anything else).
//!
//! usage: inkling_kv <gguf> <context> [lengths,comma,separated] [n_gen] [out] [sequential 0|1]

use anyhow::Result;
use std::io::Write;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: inkling_kv <gguf> <context> [lengths] [n_gen] [out] [sequential]");
    let context: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16384);
    let lengths: Vec<usize> = args.get(3)
        .map(|s| s.split(',').map(|t| t.trim().parse().expect("length")).collect())
        .unwrap_or_else(|| vec![700, 6000]);
    let n_gen: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut out = match args.get(5).filter(|s| !s.is_empty() && s.as_str() != "-") {
        Some(p) => Some(std::fs::File::create(p)?),
        None => None,
    };
    let sequential = args.get(6).map(|s| s == "1").unwrap_or(false);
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

    let mut g = ojas_formats::gguf::Gguf::open(path)?;
    let m = ojas_cuda::CudaInkling::load(&mut g, context)?;
    println!("{}", m.kv_report());

    let mut emit = |l: &[f32]| -> Result<()> {
        if let Some(f) = out.as_mut() {
            f.write_all(&l.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        Ok(())
    };
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();

    for &n in &lengths {
        let (head, last) = (&prompt[..n - 1], prompt[n - 1]);
        m.reset();
        let t = std::time::Instant::now();
        m.prefill_chunks(head, 0)?;
        let pp = t.elapsed().as_secs_f64();
        let l = m.step_logits(last, n - 1)?;
        emit(&l)?;
        let mut tok = argmax(&l);
        let mut gen = vec![tok];
        let t = std::time::Instant::now();
        for i in 0..n_gen {
            tok = m.decode_id(tok, n + i)?;
            gen.push(tok);
        }
        let tg = t.elapsed().as_secs_f64();
        println!("n {n:6}: chunked argmax {} greedy {:?}; prompt {:.0} tok/s, decode {:.1} tok/s",
                 gen[0], &gen[1..], (n - 1) as f64 / pp, n_gen as f64 / tg.max(1e-9));
        if sequential {
            m.reset();
            m.prefill_sequential(head, 0)?;
            let l = m.step_logits(last, n - 1)?;
            emit(&l)?;
            println!("n {n:6}: sequential argmax {}", argmax(&l));
        }
    }
    Ok(())
}
