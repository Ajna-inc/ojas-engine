//! Gate and bench for `CudaDenseK` against the CPU decoder of this engine, in two phases so
//! that the card is held only for its own part:
//!
//! * `OJAS_CPU_PREC=f32 dense_k_gate cpu model.gguf ref.bin [new_tokens]` runs the CPU decoder (exact
//!   f32 tier) on three prompts and writes their ids, its greedy tokens and the logits that chose them;
//! * `dense_k_gate gpu model.gguf ref.bin [bench]` runs the CUDA runner against that file.
//!
//! The CUDA runner generates its own greedy tokens (they must equal the CPU's), then is fed the
//! CPU's tokens one by one to compare logits: KL(cpu || cuda) at every step must stay at or below
//! 1e-3. With `bench`: milliseconds for a 512-token prompt and tokens per second of plain decode,
//! with the fraction of the card's 1008 GB/s that the weight bytes of a token make.
//! Exit status 1 when a gate fails, 2 on error.
use std::time::Instant;

use anyhow::{bail, Context, Result};
use ojas_core::Model;
use ojas_cuda::CudaDenseK;
use ojas_formats::gguf::Gguf;

const PROMPTS: [&str; 3] = [
    "The three most important things to know about the history of the printing press are",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Question: What is the capital of Australia, and why was it chosen over Sydney and Melbourne?\nAnswer:",
];

fn softmax_ln(x: &[f32]) -> Vec<f64> {
    let mx = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z: f64 = x.iter().map(|v| ((*v as f64) - mx).exp()).sum();
    x.iter().map(|v| (*v as f64) - mx - z.ln()).collect()
}

fn kl(cpu: &[f32], gpu: &[f32]) -> f64 {
    let (p, q) = (softmax_ln(cpu), softmax_ln(gpu));
    p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32
}

fn encode(g: &Gguf, text: &str) -> Vec<u32> {
    let bpe = ojas_tokenize::Bpe::from_gguf(g);
    let bos = g.meta_u32("tokenizer.ggml.bos_token_id").filter(|_| g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(true));
    bos.into_iter().chain(bpe.encode(text).into_iter().map(|i| i as u32)).collect()
}

/// One prompt of the reference file.
struct Case { ids: Vec<u32>, tokens: Vec<u32>, logits: Vec<Vec<f32>> }

fn write_ref(path: &str, cases: &[Case]) -> Result<()> {
    let mut b: Vec<u8> = Vec::new();
    let w = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    w(&mut b, cases.len() as u32);
    for c in cases {
        w(&mut b, c.ids.len() as u32);
        w(&mut b, c.tokens.len() as u32);
        w(&mut b, c.logits[0].len() as u32);
        c.ids.iter().chain(&c.tokens).for_each(|&v| w(&mut b, v));
        c.logits.iter().flatten().for_each(|&v| w(&mut b, v.to_bits()));
    }
    std::fs::write(path, b).with_context(|| path.to_string())
}

fn read_ref(path: &str) -> Result<Vec<Case>> {
    let b = std::fs::read(path).with_context(|| path.to_string())?;
    let mut at = 0usize;
    let mut r = || { let v = u32::from_le_bytes(b[at..at + 4].try_into().unwrap()); at += 4; v };
    let n = r() as usize;
    let mut out = Vec::new();
    for _ in 0..n {
        let (ni, nt, nv) = (r() as usize, r() as usize, r() as usize);
        let ids = (0..ni).map(|_| r()).collect();
        let tokens = (0..nt).map(|_| r()).collect();
        let logits = (0..nt).map(|_| (0..nv).map(|_| f32::from_bits(r())).collect()).collect();
        out.push(Case { ids, tokens, logits });
    }
    Ok(out)
}

fn cpu_phase(a: &[String]) -> Result<bool> {
    if a.len() < 4 { bail!("usage: dense_k_gate cpu model.gguf ref.bin [new_tokens]"); }
    let n_new: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);
    let g = Gguf::open(&a[2])?;
    let mut gc = Gguf::open(&a[2])?;
    let t0 = Instant::now();
    let cpu = ojas_cpu::CpuQwen::load(&mut gc).context("loading the CPU decoder")?;
    println!("CPU decoder loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let mut cases = Vec::new();
    for text in PROMPTS {
        let ids = encode(&g, text);
        cpu.reset_session();
        cpu.prefill(&ids[..ids.len() - 1], 0);
        let (mut cur, mut pos) = (*ids.last().unwrap(), ids.len() - 1);
        let (mut tokens, mut logits) = (Vec::new(), Vec::new());
        let mut ties = Vec::new();
        ojas_cpu::cpu_moe::take_min_margin();
        for i in 0..n_new {
            let lg = cpu.forward_logits(cur, pos).context("CPU logits")?;
            // an expert model: a step whose choice of experts hangs by a hair on the last one taken
            let margin = ojas_cpu::cpu_moe::take_min_margin();
            if margin < 1e-2 { ties.push((i, margin)); }
            cur = argmax(&lg);
            tokens.push(cur);
            logits.push(lg);
            pos += 1;
        }
        if !ties.is_empty() { println!("  near-tie routing (step, margin): {ties:?}"); }
        println!("prompt of {} ids -> {:?}", ids.len(), &tokens[..tokens.len().min(8)]);
        cases.push(Case { ids, tokens, logits });
    }
    write_ref(&a[3], &cases)?;
    Ok(true)
}

/// The reference file from this runner itself (`OJAS_DENSE_OPT=0` for the plain kernels): for models too large for the
/// CPU decoder to be run here; later runs then show how far a change moves the answers, not how far this runner is from the CPU's.
fn gpuref_phase(a: &[String]) -> Result<bool> {
    if a.len() < 4 { bail!("usage: dense_k_gate gpuref model.gguf ref.bin [new_tokens]"); }
    let n_new: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);
    let mut g = Gguf::open(&a[2])?;
    let ids_g = Gguf::open(&a[2])?;
    let cuda = CudaDenseK::load_with(&mut g, 2048, 3).context("loading the CUDA runner")?;
    let mut cases = Vec::new();
    for text in PROMPTS {
        let ids = encode(&ids_g, text);
        cuda.try_prefill(&ids[..ids.len() - 1], 0)?;
        let (mut cur, mut pos) = (*ids.last().unwrap(), ids.len() - 1);
        let (mut tokens, mut logits) = (Vec::new(), Vec::new());
        for _ in 0..n_new {
            let lg = cuda.try_forward_logits(cur, pos)?;
            cur = argmax(&lg);
            tokens.push(cur);
            logits.push(lg);
            pos += 1;
        }
        println!("prompt of {} ids -> {:?}", ids.len(), &tokens[..tokens.len().min(8)]);
        cases.push(Case { ids, tokens, logits });
    }
    write_ref(&a[3], &cases)?;
    Ok(true)
}

fn ensure_slot(cuda: &CudaDenseK, s: usize, ids: &[u32]) -> Result<()> {
    cuda.try_prefill_slot(s, &ids[..ids.len() - 1], 0)
}

fn gpu_phase(a: &[String]) -> Result<bool> {
    if a.len() < 4 { bail!("usage: dense_k_gate gpu model.gguf ref.bin [bench]"); }
    let speed_only = a.iter().any(|s| s == "speed");
    let bench = a.iter().any(|s| s == "bench") || speed_only;
    let cases = read_ref(&a[3])?;
    let mut g = Gguf::open(&a[2])?;
    let cuda = CudaDenseK::load_with(&mut g, 2048, 3).context("loading the CUDA runner")?;
    println!("arch {}", cuda.arch());
    let mut ok = true;
    // OJAS_GATE_DUMP=file keeps the logits of the KL loops; OJAS_GATE_CMP=file reads such a file and reports KL(old || this run)
    let dump_path = std::env::var("OJAS_GATE_DUMP").ok();
    let old_logits: Option<Vec<u8>> = std::env::var("OJAS_GATE_CMP").ok().map(|p| std::fs::read(p)).transpose()?;
    let mut dump: Vec<u8> = Vec::new();
    let mut old_at = 0usize;
    let mut kl_old_worst = 0f64;
    for (pi, c) in cases.iter().enumerate().filter(|_| !speed_only) {
        let n_new = c.tokens.len();
        let ids = &c.ids;
        cuda.try_prefill(&ids[..ids.len() - 1], 0)?;
        let (mut cur, mut pos) = (*ids.last().unwrap(), ids.len() - 1);
        let mut gpu_tok = Vec::new();
        for _ in 0..n_new {
            cur = cuda.try_forward_id(cur, pos)?;
            gpu_tok.push(cur);
            pos += 1;
        }
        let split = c.tokens.iter().zip(&gpu_tok).position(|(a, b)| a != b);
        cuda.try_prefill(&ids[..ids.len() - 1], 0)?;
        let (mut cur, mut pos) = (*ids.last().unwrap(), ids.len() - 1);
        let (mut worst, mut sum) = (0f64, 0f64);
        let mut hash = 0xcbf29ce484222325u64;
        for (i, lg) in c.logits.iter().enumerate() {
            let gl = cuda.try_forward_logits(cur, pos)?;
            for v in &gl { hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3); }
            if dump_path.is_some() { gl.iter().for_each(|v| dump.extend_from_slice(&v.to_le_bytes())); }
            if let Some(old) = &old_logits {
                let n = gl.len();
                let ol: Vec<f32> = old[old_at..old_at + 4 * n].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                old_at += 4 * n;
                kl_old_worst = kl_old_worst.max(kl(&ol, &gl));
            }
            let k = kl(lg, &gl);
            if k > 1e-3 { println!("  step {i}: KL {k:.2e}"); }
            worst = worst.max(k);
            sum += k;
            cur = c.tokens[i];
            pos += 1;
        }
        let pass = split.is_none() && worst <= 1e-3;
        ok &= pass;
        println!("prompt {pi}: logit hash {hash:016x}; {} prompt tokens; tokens {}/{} equal (first split {:?}); KL mean {:.2e} max {:.2e}  {}",
                 ids.len(), c.tokens.iter().zip(&gpu_tok).filter(|(a, b)| a == b).count(), n_new, split,
                 sum / n_new as f64, worst, if pass { "PASS" } else { "FAIL" });
        if let Some(s) = split {
            println!("  cpu {:?}\n  gpu {:?}", &c.tokens[s.saturating_sub(2)..(s + 4).min(n_new)], &gpu_tok[s.saturating_sub(2)..(s + 4).min(n_new)]);
            let lg = &c.logits[s];
            println!("  at the split the cpu's logit for its token {} is {:.4}, for the cuda token {} {:.4}: a gap of {:.4}",
                     c.tokens[s], lg[c.tokens[s] as usize], gpu_tok[s], lg[gpu_tok[s] as usize], lg[c.tokens[s] as usize] - lg[gpu_tok[s] as usize]);
        }
    }

    if let Some(p) = &dump_path { std::fs::write(p, &dump)?; }
    if old_logits.is_some() { println!("KL(old run || this run): max {kl_old_worst:.2e} over all steps and prompts"); }
    // a verify of drafted rows: the batch [last prompt token, cpu tokens...] must answer with the cpu tokens
    for (pi, c) in cases.iter().enumerate().filter(|_| !speed_only) {
        cuda.try_prefill(&c.ids[..c.ids.len() - 1], 0)?;
        let mut batch = vec![*c.ids.last().unwrap()];
        batch.extend(&c.tokens[..7]);
        let got = cuda.try_batch_ids(&batch, c.ids.len() - 1)?;
        let same = got.iter().zip(&c.tokens).filter(|(a, b)| a == b).count();
        let pass = same == 8;
        ok &= pass;
        println!("prompt {pi}: verify of 8 rows: {same}/8 equal  {}", if pass { "PASS" } else { "FAIL" });
    }
    // three sequences in three slots, decoded in lockstep: each must give the cpu tokens
    if !speed_only {
        let n_new = cases.iter().map(|c| c.tokens.len()).min().unwrap();
        let mut cur: Vec<u32> = Vec::new();
        let mut pos: Vec<usize> = Vec::new();
        for (s, c) in cases.iter().enumerate() {
            ensure_slot(&cuda, s, &c.ids)?;
            cur.push(*c.ids.last().unwrap());
            pos.push(c.ids.len() - 1);
        }
        let mut got: Vec<Vec<u32>> = vec![Vec::new(); cases.len()];
        for _ in 0..n_new {
            let steps: Vec<(usize, u32, usize)> = (0..cases.len()).map(|s| (s, cur[s], pos[s])).collect();
            let out = cuda.try_decode_slots(&steps)?;
            for s in 0..cases.len() { cur[s] = out[s]; pos[s] += 1; got[s].push(out[s]); }
        }
        for (s, c) in cases.iter().enumerate() {
            let same = got[s].iter().zip(&c.tokens).filter(|(a, b)| a == b).count();
            let pass = same == n_new;
            ok &= pass;
            println!("slot {s}: {same}/{n_new} tokens equal to the cpu's  {}", if pass { "PASS" } else { "FAIL" });
        }
    }

    if bench {
        let base = &cases[0].ids;
        let mut p: Vec<u32> = Vec::new();
        while p.len() < 512 { p.extend(base.iter().skip(1).copied()); }
        p.truncate(512);
        // a long prompt through the chunked prefill, then eight greedy steps: the logits of each, for hashing and comparing
        {
            cuda.try_prefill(&p[..p.len() - 1], 0)?;
            let (mut cur, mut pos) = (p[p.len() - 1], p.len() - 1);
            let (mut hash, mut dumped, mut worst) = (0xcbf29ce484222325u64, Vec::<u8>::new(), 0f64);
            let old = std::env::var("OJAS_GATE_CMP").ok().and_then(|f| std::fs::read(format!("{f}.long")).ok());
            let mut at = 0usize;
            for _ in 0..8 {
                let lg = cuda.try_forward_logits(cur, pos)?;
                for v in &lg { hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3); }
                if dump_path.is_some() { lg.iter().for_each(|v| dumped.extend_from_slice(&v.to_le_bytes())); }
                if let Some(o) = &old {
                    let ol: Vec<f32> = o[at..at + 4 * lg.len()].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    at += 4 * lg.len();
                    worst = worst.max(kl(&ol, &lg));
                }
                cur = argmax(&lg);
                pos += 1;
            }
            if let Some(f) = &dump_path { std::fs::write(format!("{f}.long"), &dumped)?; }
            println!("long prompt of 512: logit hash {hash:016x}{}", if old.is_some() { format!("; KL(old run || this run) max {worst:.2e}") } else { String::new() });
        }
        cuda.try_prefill(&p[..16], 0)?; // warm the kernels
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            cuda.try_prefill(&p, 0)?;
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        println!("prompt 512 tokens: {best:.1} ms ({:.0} tok/s)", 512.0 / best * 1e3);
        if std::env::var("OJAS_DENSE_PROFILE").is_ok() { cuda.profile_prefill(&p)?; }
        let (mut cur, mut pos) = (p[0], 512usize);
        cuda.try_forward_id(cur, pos)?;
        let n = 128;
        let t = Instant::now();
        for _ in 0..n {
            pos += 1;
            cur = cuda.try_forward_id(cur, pos)?;
        }
        let secs = t.elapsed().as_secs_f64() / n as f64;
        if std::env::var("OJAS_DENSE_PROFILE").is_ok() { cuda.profile_decode(cur, pos + 1, 8)?; }
        // bytes read per token: every block weight (the chosen experts only) and the head (the embedding row is a few KB)
        let mut bytes = 0u64;
        let gg = Gguf::open(&a[2])?;
        for name in gg.tensors.keys() {
            if name.starts_with("blk.") && name.ends_with(".weight") && !name.contains("norm") || name == "output.weight" {
                let mut b = gg.tensor_bytes(name).unwrap_or(0);
                // a token reads `used` of the stacked experts, not all of them
                if let (true, Some(m)) = (name.contains("_exps."), ojas_arch::MoeSpec::from_gguf(&gg, &gg.arch(), gg.meta_u32(&format!("{}.feed_forward_length", gg.arch())).unwrap_or(0) as usize)) {
                    b = b / m.experts as u64 * m.used as u64;
                }
                bytes += b;
            }
        }
        if !gg.tensors.contains_key("output.weight") {
            bytes += gg.tensor_bytes("token_embd.weight").unwrap_or(0);
        }
        let gbs = bytes as f64 / secs / 1e9;
        println!("decode: {:.1} tok/s ({:.2} ms/token); {:.2} GB of weights a token -> {:.0} GB/s = {:.1}% of 1008 GB/s",
                 1.0 / secs, secs * 1e3, bytes as f64 / 1e9, gbs, gbs / 1008.0 * 100.0);
    }
    Ok(ok)
}

/// `dense_k_gate text cpu|gpu model.gguf "prompt" [new_tokens]`: the greedy continuation as text, to read.
fn text_phase(a: &[String]) -> Result<bool> {
    if a.len() < 5 { bail!("usage: dense_k_gate text cpu|gpu model.gguf \"prompt\" [new_tokens]"); }
    let n_new: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(48);
    let g = Gguf::open(&a[3])?;
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let ids = encode(&g, &a[4].replace("\\n", "\n"));
    let mut out: Vec<u32> = Vec::new();
    let mut gm = Gguf::open(&a[3])?;
    if a[2] == "cpu" {
        let cpu = ojas_cpu::CpuQwen::load(&mut gm)?;
        cpu.prefill(&ids[..ids.len() - 1], 0);
        let (mut cur, mut pos) = (*ids.last().unwrap(), ids.len() - 1);
        for _ in 0..n_new { cur = argmax(&cpu.forward_logits(cur, pos).context("logits")?); out.push(cur); pos += 1; }
    } else {
        let cuda = CudaDenseK::load_with(&mut gm, 2048, 1)?;
        cuda.try_prefill(&ids[..ids.len() - 1], 0)?;
        let (mut cur, mut pos) = (*ids.last().unwrap(), ids.len() - 1);
        for _ in 0..n_new { cur = cuda.try_forward_id(cur, pos)?; out.push(cur); pos += 1; }
    }
    println!("{} ids in; out ids {:?}", ids.len(), &out[..out.len().min(12)]);
    println!("{}{}", a[4], out.iter().map(|&t| bpe.decode(t as usize)).collect::<String>());
    Ok(true)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match a.get(1).map(String::as_str) {
        Some("cpu") => cpu_phase(&a),
        Some("gpu") => gpu_phase(&a),
        Some("gpuref") => gpuref_phase(&a),
        Some("text") => text_phase(&a),
        _ => Err(anyhow::anyhow!("usage: dense_k_gate cpu|gpu model.gguf ref.bin ...")),
    };
    match r {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => { eprintln!("error: {e:#}"); std::process::exit(2); }
    }
}
