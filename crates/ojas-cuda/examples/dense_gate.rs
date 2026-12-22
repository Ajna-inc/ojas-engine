//! Teacher-forced agreement of `CudaDense` with a reference continuation.
//!
//! The reference text is what another engine generated greedily from the same GGUF and prompt
//! (pass it as the third argument). Each reference token is fed in turn; at every step the
//! argmax of our logits is compared with the reference token and, where they differ, the logit
//! gap between the two is printed, which separates "near tie" from "wrong kernel".
//!
//! `cargo run --release -p ojas-cuda --example dense_gate -- model.gguf "prompt" " reference text"`
use anyhow::{anyhow, Result};
use ojas_core::Model;
use ojas_cuda::CudaDense;
use ojas_formats::gguf::Gguf;
use ojas_tokenize::tokenizer::Bpe;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (path, prompt, reference) = (
        a.get(1).ok_or_else(|| anyhow!("usage: dense_gate model.gguf prompt reference"))?,
        a.get(2).ok_or_else(|| anyhow!("missing prompt"))?,
        a.get(3).ok_or_else(|| anyhow!("missing reference"))?,
    );
    let mut g = Gguf::open(path)?;
    let bpe = Bpe::from_gguf(&g);
    let p: Vec<u32> = bpe.encode(prompt).into_iter().map(|t| t as u32).collect();
    let r: Vec<u32> = bpe.encode(reference).into_iter().map(|t| t as u32).collect();
    let m = CudaDense::load(&mut g, 1024)?;
    m.prefill(&p[..p.len() - 1], 0);
    let mut cur = *p.last().unwrap();
    let mut pos = p.len() - 1;
    let (mut agree, mut first_bad) = (0usize, None);
    for (i, &want) in r.iter().enumerate() {
        let lg = m.forward_logits(cur, pos).unwrap();
        let (got, gv) = lg.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b });
        if got as u32 == want { agree += 1 } else {
            first_bad.get_or_insert(i);
            println!("step {i}: ours {got} ({:?}) logit {gv:.4}; reference {want} ({:?}) logit {:.4}; gap {:.4}",
                     bpe.decode(got), bpe.decode(want as usize), lg[want as usize], gv - lg[want as usize]);
        }
        cur = want;
        pos += 1;
    }
    println!("{agree}/{} reference tokens are our argmax; first mismatch {first_bad:?}", r.len());
    Ok(())
}
