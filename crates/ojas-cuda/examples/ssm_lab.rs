//! Measurements of a qwen35 GGUF on the CUDA backend, any number of them on one model load:
//!
//! ```text
//! ssm_lab MODEL.gguf STEP...
//!   mode=default|fast|split     prefill matmul mode of the steps after it
//!   pp=N,R                      R timed prefills of N tokens (after one warm-up)
//!   tg=N,R                      R timed greedy decodes of N tokens after a 1-token prompt
//!   profile=N                   time per kernel of an N-token prefill and of 8 decode steps
//!   gen=REF.json,N              greedy tokens after each prompt of REF against its recorded ones
//!   kl=TOKENS.json,OUT          log-probabilities of every row of the token chunks, to OUT, or
//!                               compared with OUT when it exists
//!   klbase=FILE                 the `llama-perplexity --save-all-logits` file against the last kl= rows
//! ```
//! REF.json: `[{"prompt": [ids], "tokens": [ids], "top": [[[id, logprob], ..], ..]}]`.
use anyhow::{bail, ensure, Context, Result};
use ojas_core::Model;
use ojas_cuda::qwen35::{CudaSsm, CudaSsmOpts, GemmMode, TraceCfg};
use ojas_formats::gguf::Gguf;
use std::time::Instant;

fn stats(name: &str, mut v: Vec<f64>) {
    v.sort_by(f64::total_cmp);
    println!("{name}: median {:.2} t/s, range {:.2}-{:.2} (n={})", v[v.len() / 2], v[0], v[v.len() - 1], v.len());
}

fn log_softmax(v: &[f32]) -> Vec<f32> {
    let mx = v.iter().copied().fold(f32::MIN, f32::max) as f64;
    let z = v.iter().map(|x| (*x as f64 - mx).exp()).sum::<f64>().ln() + mx;
    v.iter().map(|x| (*x as f64 - z) as f32).collect()
}

fn argmax(v: &[f32]) -> usize { (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) }

/// Mean KL(p || q), its 99th percentile, top-1 agreement and both perplexities over rows of
/// log-probabilities; `next[i]` is the token that follows row `i`.
fn compare(what: &str, p: &[Vec<f32>], q: &[Vec<f32>], next: &[u32]) {
    let mut kl: Vec<f64> = p.iter().zip(q).map(|(a, b)| a.iter().zip(b).map(|(x, y)| (*x as f64).exp() * (*x as f64 - *y as f64)).sum::<f64>()).collect();
    let same = p.iter().zip(q).filter(|(a, b)| argmax(a) == argmax(b)).count();
    let ppl = |r: &[Vec<f32>]| (-r.iter().zip(next).map(|(a, t)| a[*t as usize] as f64).sum::<f64>() / next.len() as f64).exp();
    let mean = kl.iter().sum::<f64>() / kl.len() as f64;
    kl.sort_by(f64::total_cmp);
    println!("{what}: {} rows, KL mean {mean:.3e} p50 {:.3e} p99 {:.3e} max {:.3e}, same top-1 {:.2}%, perplexity {:.4} against {:.4}",
        p.len(), kl[kl.len() / 2], kl[kl.len() * 99 / 100], kl[kl.len() - 1], 100.0 * same as f64 / p.len() as f64, ppl(q), ppl(p));
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() > 2, "ssm_lab MODEL.gguf STEP...");
    let t0 = Instant::now();
    let mut g = Gguf::open(&args[1])?;
    let mut m = CudaSsm::load_with(&mut g, CudaSsmOpts { context: 4096, chunk: 512, ..Default::default() })?;
    println!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let default = m.opts().gemm;
    let toks = |n: usize| (0..n).map(|i| (1000 + (i * 7919) % 90000) as u32).collect::<Vec<u32>>();
    let mut last: (Vec<Vec<f32>>, Vec<Vec<u32>>) = Default::default();
    for step in &args[2..] {
        let (op, arg) = step.split_once('=').unwrap_or((step, ""));
        let f: Vec<&str> = arg.split(',').collect();
        let num = |i: usize| -> Result<usize> { f.get(i).with_context(|| format!("{step}: argument {i}"))?.parse().with_context(|| step.clone()) };
        match op {
            "mode" => {
                m.set_gemm(match arg { "fast" => GemmMode::Fast, "split" => GemmMode::Split, "default" => default, _ => bail!("{step}") });
                println!("-- {step}");
            }
            "pp" => {
                let (n, r) = (num(0)?, num(1)?);
                let ids = toks(n);
                let mut v = Vec::new();
                for i in 0..=r {
                    m.reset();
                    m.gpu().sync()?;
                    let t = Instant::now();
                    m.prefill(&ids, 0);
                    m.gpu().sync()?;
                    if i > 0 { v.push(n as f64 / t.elapsed().as_secs_f64()); }
                }
                stats(&format!("pp{n}"), v);
            }
            "tg" => {
                let (n, r) = (num(0)?, num(1)?);
                let mut v = Vec::new();
                for i in 0..=r {
                    m.reset();
                    let mut t = m.forward_id(1000, 0);
                    let t0 = Instant::now();
                    for p in 0..n { t = m.forward_id(t, p + 1); }
                    if i > 0 { v.push(n as f64 / t0.elapsed().as_secs_f64()); }
                }
                stats(&format!("tg{n}"), v);
            }
            "profile" => {
                let n = num(0)?;
                m.reset();
                m.profile().enable(true);
                m.prefill(&toks(n), 0);
                m.profile().report(m.gpu(), &format!("prefill of {n}"));
                std::env::set_var("OJAS_CUDA_GRAPH", "0");
                for i in 0..8 { m.forward_id(1000 + i as u32, n + i); }
                std::env::remove_var("OJAS_CUDA_GRAPH");
                m.profile().report(m.gpu(), "8 decode steps");
                m.profile().enable(false);
            }
            "gen" => {
                let refs: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f[0])?)?;
                let n = num(1)?;
                let (mut same, mut total) = (0, 0);
                for (pi, r) in refs.as_array().context("REF.json is a list")?.iter().enumerate() {
                    let ids = |k: &str| r[k].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap() as u32).collect::<Vec<_>>()).unwrap_or_default();
                    let (prompt, want) = (ids("prompt"), ids("tokens"));
                    m.reset();
                    if prompt.len() > 1 { m.prefill(&prompt[..prompt.len() - 1], 0); }
                    let mut t = *prompt.last().context("an empty prompt")?;
                    // the reference's tokens are fed, so rows past a difference still compare
                    let (mut pos, mut diffs, mut ok) = (prompt.len() - 1, Vec::new(), 0);
                    for (i, w) in want.iter().take(n).enumerate() {
                        let id = m.forward_id(t, pos);
                        if id == *w { ok += 1 } else {
                            let lp = log_softmax(&m.last_logits()?);
                            let top = r["top"][i].as_array().cloned().unwrap_or_default();
                            let theirs = |t: u32| top.iter().find(|e| e[0].as_u64() == Some(t as u64)).and_then(|e| e[1].as_f64());
                            let gap = match (theirs(*w), theirs(id)) { (Some(a), Some(b)) => format!("{:.4}", a - b), _ => "outside its top list".into() };
                            diffs.push(format!("token {i}: ours {id} over {w} by {:.4}; reference prefers its own by {gap}", lp[id as usize] - lp[*w as usize]));
                        }
                        t = *w;
                        pos += 1;
                    }
                    let k = want.len().min(n);
                    println!("prompt {pi} ({} tokens): {ok}/{k} equal{}", prompt.len(), diffs.iter().map(|d| format!("\n    {d}")).collect::<String>());
                    same += ok; total += k;
                }
                println!("gen: {same}/{total} greedy tokens equal");
            }
            "kl" => {
                let chunks: Vec<Vec<u32>> = serde_json::from_str(&std::fs::read_to_string(f[0])?)?;
                let mut rows = Vec::new();
                for c in &chunks {
                    m.reset();
                    m.trace_start(TraceCfg { hidden: false, logits: true, rows: Some(c.len() / 2..c.len() - 1) });
                    m.prefill(c, 0);
                    rows.extend(m.trace_take().into_iter().map(|r| log_softmax(&r.logits.unwrap())));
                }
                let next: Vec<u32> = chunks.iter().flat_map(|c| c[c.len() / 2 + 1..].iter().copied()).collect();
                if std::path::Path::new(f[1]).exists() {
                    let b = std::fs::read(f[1])?;
                    let all: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let base: Vec<Vec<f32>> = all.chunks_exact(m.vocab()).map(|r| r.to_vec()).collect();
                    ensure!(base.len() == rows.len(), "{} holds {} rows, not {}", f[1], base.len(), rows.len());
                    compare(&format!("KL({} || this mode)", f[1]), &base, &rows, &next);
                    last = (base, chunks);
                } else {
                    let b: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(f[1], b)?;
                    println!("wrote {} rows to {}", rows.len(), f[1]);
                    last = (rows, chunks);
                }
            }
            "klbase" => {
                let b = std::fs::read(f[0])?;
                let u = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
                ensure!(&b[..8] == b"_logits_", "{}: not a saved-logits file", f[0]);
                let (ctx, vocab, nch) = (u(8), u(12), u(16));
                ensure!(vocab == m.vocab() && last.1.len() <= nch && last.1.iter().all(|c| c.len() == ctx), "ctx {ctx}, vocab {vocab}, {nch} chunks");
                let nv = 2 * vocab.div_ceil(2) + 4;
                let per = ctx - 1 - ctx / 2;
                let mut at = 20 + 4 * ctx * nch;
                let mut rows = Vec::new();
                for (ci, c) in last.1.iter().enumerate() {
                    let same = (1..ctx).all(|i| u(20 + 4 * (ci * ctx + i)) == c[i] as usize);
                    ensure!(same, "chunk {ci}: the token ids differ");
                    for _ in 0..per {
                        let h = |i: usize| f32::from_le_bytes(b[at + 4 * i..at + 4 * i + 4].try_into().unwrap());
                        let (scale, min) = (h(0), h(1));
                        rows.push((0..vocab).map(|i| scale * u16::from_le_bytes([b[at + 8 + 2 * i], b[at + 9 + 2 * i]]) as f32 + min).collect::<Vec<f32>>());
                        at += 2 * nv;
                    }
                }
                let next: Vec<u32> = last.1.iter().flat_map(|c| c[c.len() / 2 + 1..].iter().copied()).collect();
                compare("KL(last rows || that file)", &last.0, &rows, &next);
            }
            _ => bail!("unknown step {step}"),
        }
    }
    Ok(())
}
