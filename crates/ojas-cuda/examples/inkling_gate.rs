//! Inkling 2 on CUDA: greedy text after a fixed prompt, and the decode rate.
//!
//! The prompt is given as token ids so the gate does not depend on the tokenizer's encoder.
//! The default is "The capital of France is".
//!
//! usage: inkling_gate <gguf> [n_tokens] [ids,comma,separated]

use anyhow::Result;
use ojas_core::Model;

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: inkling_gate <gguf> [n] [ids]");
    let n: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let prompt: Vec<u32> = std::env::args().nth(3)
        .map(|s| s.split(',').map(|t| t.trim().parse().expect("token id")).collect())
        .unwrap_or_else(|| vec![371, 151451, 149879, 151194, 149884]);

    let t0 = std::time::Instant::now();
    let mut g = ojas_formats::gguf::Gguf::open(&path)?;
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let m = ojas_cuda::CudaInkling::load(&mut g, 4096)?;
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let t1 = std::time::Instant::now();
    m.prefill(&prompt[..prompt.len() - 1], 0);
    let mut tok = m.forward_id(*prompt.last().unwrap(), prompt.len() - 1);
    let prefill_s = t1.elapsed().as_secs_f64();

    let mut out = vec![tok];
    // OJAS_INKLING_MARGINS=1: report every step whose two best logits are close, where a
    // different but equally valid arithmetic can pick the other token
    let margins = std::env::var("OJAS_INKLING_MARGINS").is_ok();
    let t2 = std::time::Instant::now();
    for i in 0..n - 1 {
        if margins {
            let l = m.forward_logits(tok, prompt.len() + i).expect("logits");
            let mut idx: Vec<usize> = (0..l.len()).collect();
            idx.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
            let gap = l[idx[0]] - l[idx[1]];
            if gap < 0.25 {
                eprintln!("step {:3}: {:?} {:.3} vs {:?} {:.3} (gap {gap:.3})", i + 1,
                          bpe.decode(idx[0]), l[idx[0]], bpe.decode(idx[1]), l[idx[1]]);
            }
            tok = idx[0] as u32;
        } else {
            tok = m.forward_id(tok, prompt.len() + i);
        }
        out.push(tok);
    }
    let decode_s = t2.elapsed().as_secs_f64();

    let text: String = prompt.iter().chain(&out).map(|&t| bpe.decode(t as usize)).collect();
    println!("ids: {out:?}");
    println!("text: {text}");
    eprintln!("prompt {} tokens in {:.1} ms; decode {} tokens at {:.2} tok/s",
              prompt.len(), prefill_s * 1e3, n - 1, (n - 1) as f64 / decode_s);
    Ok(())
}
