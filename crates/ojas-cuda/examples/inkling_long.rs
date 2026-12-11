//! Inkling 2 on CUDA over a long prompt: the cache the device holds, the prompt rate as the
//! prompt grows, and greedy decoding at the end of it.
//!
//! The prompt is a file of token ids (decimal, separated by anything else). With context 0 the
//! cache takes all the device memory the weights leave. The prompt is fed in steps of `step`
//! tokens, each reported with its rate, so the cost of attention over a deeper cache shows.
//!
//! The cache formats and spill store follow the `OJAS_KV_*` variables (`ojas_cuda::kv_store`).
//!
//! With `OJAS_INKLING_STATE=<file>` the state after the prompt is saved there, and a later run
//! whose prompt starts with the saved tokens restores it and computes only the rest.
//!
//! usage: inkling_long <gguf> <ids file> [context, 0 = fit] [n_gen] [step]

use anyhow::{ensure, Context, Result};
use ojas_core::Model;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() >= 3, "usage: inkling_long <gguf> <ids file> [context] [n_gen] [step]");
    let context: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let n_gen: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);
    let step: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16384);
    let text = std::fs::read_to_string(&args[2]).with_context(|| format!("reading {}", args[2]))?;
    let ids: Vec<u32> = text.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty())
        .map(|s| s.parse().expect("token id")).collect();
    ensure!(ids.len() >= 2, "{} holds no prompt", args[2]);

    let t0 = std::time::Instant::now();
    let mut g = ojas_formats::gguf::Gguf::open(&args[1])?;
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let m = ojas_cuda::CudaInkling::load(&mut g, context)?;
    let ctx = m.context_capacity();
    println!("loaded in {:.1}s; {}", t0.elapsed().as_secs_f64(), m.kv_report());
    ensure!(ids.len() + n_gen <= ctx, "prompt of {} tokens and {n_gen} more do not fit the context of {ctx}", ids.len());

    let (head, last) = (&ids[..ids.len() - 1], ids[ids.len() - 1]);
    m.reset();
    let state = std::env::var_os("OJAS_INKLING_STATE").map(std::path::PathBuf::from);
    let mut done = 0;
    if let Some(path) = state.as_ref().filter(|p| p.exists()) {
        let t = std::time::Instant::now();
        let saved = m.load_state(path)?;
        if head.starts_with(&saved) {
            done = saved.len();
            println!("restored {done} tokens from {} in {:.2}s", path.display(), t.elapsed().as_secs_f64());
        } else {
            m.reset();
            println!("{} holds another prompt; computing from the start", path.display());
        }
    }
    let t1 = std::time::Instant::now();
    let restored = done;
    while done < head.len() {
        let n = step.min(head.len() - done);
        let t = std::time::Instant::now();
        m.prefill_chunks(&head[done..done + n], done)?;
        let s = t.elapsed().as_secs_f64();
        done += n;
        println!("prompt {:>8} .. {:>8}: {:7.1} tok/s", done - n, done, n as f64 / s);
    }
    let prefill_s = t1.elapsed().as_secs_f64();
    println!("prompt of {} tokens ({} computed) in {:.1}s", ids.len(), head.len() - restored + 1, prefill_s);
    if let Some(path) = state.as_ref().filter(|_| restored < head.len()) {
        let t = std::time::Instant::now();
        m.save_state(path, head)?;
        println!("saved the state after {} tokens to {} in {:.2}s ({:.2} GiB)", head.len(), path.display(),
                 t.elapsed().as_secs_f64(), std::fs::metadata(path)?.len() as f64 / (1u64 << 30) as f64);
    }

    let mut tok = m.forward_id(last, ids.len() - 1);
    let mut out = vec![tok];
    let t2 = std::time::Instant::now();
    for i in 0..n_gen.saturating_sub(1) {
        tok = m.forward_id(tok, ids.len() + i);
        out.push(tok);
    }
    let gen_s = t2.elapsed().as_secs_f64();
    let text: String = out.iter().map(|&t| bpe.decode(t as usize)).collect();
    println!("continuation: {text:?}");
    println!("decode {} tokens at depth {} at {:.2} tok/s", n_gen.saturating_sub(1), ids.len(),
             n_gen.saturating_sub(1) as f64 / gen_s);
    Ok(())
}
