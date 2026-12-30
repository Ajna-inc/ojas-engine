//! A sentence encoder on CUDA against the float32 CPU reference and, when given, a
//! reference file: a post-norm encoder (BERT, bge, e5, nomic-bert; reference
//! `ojas_cpu::cpu_encoder`) or a last-token-pooled qwen3 decoder (reference `CpuQwen`,
//! run it with `OJAS_CPU_PREC=f32`).
//!
//! ```text
//! cargo run --release -p ojas-cuda --example embed_cmp -- <model.gguf> <texts.txt> [reference.jsonl] [bench]
//! ```
//!
//! `texts.txt` holds one text per line. `reference.jsonl` holds one
//! `{"embedding": [...]}` per line, in the same order, from another implementation.
//! Prints the lowest cosine of the CUDA vectors against each, whether one packed pass
//! equals one text per pass, and with `bench` the texts per second at batch 1 and 64.

use anyhow::{ensure, Context, Result};
use ojas_cpu::cpu_encoder::CpuEncoder;
use ojas_cuda::CudaBert;
use ojas_formats::gguf::Gguf;
use ojas_tokenize::{Bpe, WordPiece};

fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
    v.iter().map(|x| (*x as f64 / n) as f32).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (a, b) = (unit(a), unit(b));
    a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

/// Texts to ids, the reference's vectors for them, and the CUDA vectors for a batch.
struct Kind {
    ids: Box<dyn Fn(&str) -> Vec<u32>>,
    cpu: Box<dyn Fn(&[u32]) -> Result<Vec<f32>>>,
    cuda: Box<dyn Fn(&[Vec<u32>]) -> Result<Vec<Vec<f32>>>>,
}

fn kind(path: &str) -> Result<Kind> {
    let mut g = Gguf::open(path)?;
    if let Some(wp) = WordPiece::from_gguf(&g) {
        let cpu = CpuEncoder::load(&mut g)?;
        let enc = CudaBert::load(0, &mut Gguf::open(path)?)?;
        return Ok(Kind { ids: Box::new(move |t| wp.encode_framed(t)), cpu: Box::new(move |s| cpu.embed(s)), cuda: Box::new(move |b| enc.embed_text(b)) });
    }
    let bpe = Bpe::from_gguf(&g);
    let eos = if g.meta_bool("tokenizer.ggml.add_eos_token") == Some(true) { g.meta_u32("tokenizer.ggml.eos_token_id") } else { None };
    let ids = Box::new(move |t: &str| { let mut v: Vec<u32> = bpe.encode(t).into_iter().map(|x| x as u32).collect(); v.extend(eos); v });
    let cpu = ojas_cpu::cpu_qwen::CpuQwen::load(&mut g)?;
    let dense = ojas_cuda::CudaDecEmbed::load(0, &mut Gguf::open(path)?, 2048)?;
    Ok(Kind { ids, cpu: Box::new(move |s| cpu.last_hidden(s)), cuda: Box::new(move |b| dense.last_hidden(b)) })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "usage: embed_cmp <model.gguf> <texts.txt> [reference.jsonl] [bench]");
    let texts: Vec<String> = std::fs::read_to_string(&args[1])?.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
    let reference: Option<Vec<Vec<f32>>> = match args.get(2).filter(|a| a.as_str() != "bench") {
        Some(f) => Some(std::fs::read_to_string(f)?.lines().filter(|l| !l.trim().is_empty()).map(|l| {
            let j: serde_json::Value = serde_json::from_str(l)?;
            Ok(j["embedding"].as_array().context("no embedding")?.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
        }).collect::<Result<_>>()?),
        None => None,
    };
    let bench = args.iter().any(|a| a == "bench");
    let k = kind(&args[0])?;
    // EMBED_PREFIX is put before every text, as a model's task prefix is
    let prefix = std::env::var("EMBED_PREFIX").unwrap_or_default();
    let seqs: Vec<Vec<u32>> = texts.iter().map(|t| (k.ids)(&format!("{prefix}{t}"))).collect();

    let t = std::time::Instant::now();
    let cpu_v: Vec<Vec<f32>> = seqs.iter().map(|s| (k.cpu)(s)).collect::<Result<_>>()?;
    println!("cpu f32 reference: {} texts in {:.1}s", texts.len(), t.elapsed().as_secs_f64());

    let packed = (k.cuda)(&seqs)?;
    let single: Vec<Vec<f32>> = seqs.iter().map(|s| Ok((k.cuda)(std::slice::from_ref(s))?.remove(0))).collect::<Result<_>>()?;
    let min = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).map(|(x, y)| cosine(x, y)).fold(1.0f64, f64::min);
    println!("cuda vs cpu f32      : min cosine {:.6}", min(&packed, &cpu_v));
    println!("packed vs one-by-one : min cosine {:.6}", min(&packed, &single));
    if let Some(r) = &reference {
        ensure!(r.len() == packed.len(), "{} reference vectors for {} texts", r.len(), packed.len());
        println!("cuda vs reference    : min cosine {:.6}", min(&packed, r));
        println!("cpu  vs reference    : min cosine {:.6}", min(&cpu_v, r));
    }
    if bench {
        let tokens: usize = seqs.iter().map(Vec::len).sum();
        println!("bench corpus: {} texts, {:.1} tokens each", seqs.len(), tokens as f64 / seqs.len() as f64);
        for batch in [1usize, 64] {
            let work: Vec<Vec<u32>> = (0..batch.max(64) * 4).map(|i| seqs[i % seqs.len()].clone()).collect();
            let run = |work: &[Vec<u32>]| -> Result<()> { for c in work.chunks(batch) { (k.cuda)(c)?; } Ok(()) };
            run(&work[..batch.min(8) * 2])?;
            let t = std::time::Instant::now();
            let mut n = 0usize;
            while t.elapsed().as_secs_f64() < 3.0 { run(&work)?; n += work.len(); }
            println!("batch {batch:>3}: {:.0} texts/s", n as f64 / t.elapsed().as_secs_f64());
        }
    }
    Ok(())
}
