//! Agreement gate for `CudaDense` against a reference continuation from another engine.
//!
//! `cargo run --release -p ojas-cuda --example dense_gate -- model.gguf reference.txt [min_agree]`
//!
//! `reference.txt` holds token ids, not text (re-tokenising text can differ from what the other
//! engine generated). Two lines: `prompt: <ids>` and `reference: <ids>`. Produce it from a reference engine
//! on the SAME gguf with `scripts/dense_reference.py` (see the header there: a `llama-server`
//! run greedy, `temperature 0`, `top_k 1`, `return_tokens`).
//!
//! Two measurements:
//! * teacher-forced: each reference token is fed in turn and our argmax is compared with the next
//!   reference token; at a miss the logit gap between ours and the reference's token is printed,
//!   which separates a near tie from a wrong kernel;
//! * free-running: our own greedy ids from the same prompt, with the index of the first split.
//!
//! Exit status is 1 when teacher-forced top-1 agreement is below `min_agree` (default 0.95), or
//! on any CUDA error.
use anyhow::{anyhow, bail, Context, Result};
use ojas_cuda::CudaDense;
use ojas_formats::gguf::Gguf;

fn ids(line: &str, key: &str) -> Result<Vec<u32>> {
    let rest = line.strip_prefix(key).ok_or_else(|| anyhow!("expected a line starting '{key}'"))?;
    rest.split_whitespace().map(|t| t.parse::<u32>().map_err(|e| anyhow!("bad id '{t}': {e}"))).collect()
}

fn run() -> Result<bool> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 { bail!("usage: dense_gate model.gguf reference.txt [min_agree]"); }
    let min_agree: f64 = a.get(3).map(|s| s.parse()).transpose().context("min_agree")?.unwrap_or(0.95);
    let text = std::fs::read_to_string(&a[2]).with_context(|| a[2].clone())?;
    let mut lines = text.lines();
    let p = ids(lines.next().unwrap_or(""), "prompt:")?;
    let r = ids(lines.next().unwrap_or(""), "reference:")?;
    if p.is_empty() || r.is_empty() { bail!("empty prompt or reference"); }
    let mut g = Gguf::open(&a[1])?;
    let m = CudaDense::load(&mut g, p.len() + r.len() + 8)?;

    // Teacher-forced.
    m.try_prefill(&p[..p.len() - 1], 0)?;
    let (mut cur, mut pos) = (*p.last().unwrap(), p.len() - 1);
    let (mut agree, mut first_bad) = (0usize, None);
    for (i, &want) in r.iter().enumerate() {
        let lg = m.try_forward_logits(cur, pos)?;
        let (got, gv) = lg.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b });
        if got as u32 == want { agree += 1 } else {
            first_bad.get_or_insert(i);
            println!("step {i}: ours {got} logit {gv:.4}; reference {want} logit {:.4}; gap {:.4}",
                     lg[want as usize], gv - lg[want as usize]);
        }
        cur = want;
        pos += 1;
    }
    let frac = agree as f64 / r.len() as f64;
    println!("teacher-forced: {agree}/{} top-1 agreement ({:.1}%), first mismatch {first_bad:?}", r.len(), frac * 100.0);

    // Free-running greedy from the same prompt.
    m.try_prefill(&p[..p.len() - 1], 0)?;
    let (mut cur, mut pos, mut split) = (*p.last().unwrap(), p.len() - 1, None);
    let mut ours = Vec::new();
    for (i, &want) in r.iter().enumerate() {
        let t = m.try_forward_id(cur, pos)?;
        ours.push(t);
        if t != want && split.is_none() { split = Some(i); }
        cur = t;
        pos += 1;
    }
    println!("free-running: first split {split:?} of {}", r.len());
    if let Some(i) = split { println!("  ours      {:?}\n  reference {:?}", &ours[i..(i + 6).min(r.len())], &r[i..(i + 6).min(r.len())]); }
    println!("gate (min {min_agree}): {}", if frac >= min_agree { "PASS" } else { "FAIL" });
    Ok(frac >= min_agree)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => { eprintln!("dense_gate: {e:#}"); std::process::exit(2); }
    }
}
