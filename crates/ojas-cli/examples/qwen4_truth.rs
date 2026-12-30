//! Error of the Qwen4 prompt paths against a sequential reference, on the same texts.
//!
//! ```text
//! qwen4_truth MODEL.gguf [-c 4096] [--n 32] [--fast] [--out RESULTS.jsonl] TEXT.txt...
//! ```
//! The reference ("truth") reads each text one token at a time through the step kernels (exact experts, the sequential delta rule, f32
//! stream) and then writes `--n` tokens greedily. The paths under test read the same text by 16-row groups (`OJAS_QWEN4_PROMPT=0`), by
//! the many-row kernels with exact experts (`1`) and with the f16 expert tile (`OJAS_Q4_PROMPT_EXPERTS=f16`), and are then fed the reference's own tokens.
//! After the text and after each of the tokens, `KL(truth || path)` in nats and whether the path's top token is the reference's are written,
//! one JSON line per text and path. `--fast`: the 16-row reading stands for the reference (it has equalled it bit for bit on every text so far), which saves the slow token-by-token reading. Files named `chat_*` go through the chat template. Run under the GPU lock.
use ojas_core::Model;
use ojas_formats::gguf::Gguf;
use ojas_tokenize::Bpe;
use std::io::Write;
use std::time::Instant;

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// KL(p || q) in nats.
fn kl(p: &[f64], q: &[f64]) -> f64 { p.iter().zip(q).map(|(x, y)| if *x > 1e-12 { x * (x / y.max(1e-300)).ln() } else { 0.0 }).sum() }

fn top(l: &[f32]) -> usize { (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) }

/// The text read by the path `env` (name, value pairs), then the tokens `forced` after it; the logits after the text and after each token but the last.
fn run(m: &ojas_cuda::CudaQwen4, ids: &[u32], forced: &[u32], env: &[(&str, &str)]) -> (Vec<Vec<f32>>, f64) {
    for (k, v) in env { std::env::set_var(k, v); }
    let t = Instant::now();
    m.prefill(&ids[..ids.len() - 1], 0);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let mut out = vec![m.forward_logits(ids[ids.len() - 1], ids.len() - 1).expect("logits")];
    for (i, &t) in forced.iter().enumerate().take(forced.len() - 1) { out.push(m.forward_logits(t, ids.len() + i).expect("logits")); }
    for (k, _) in env { std::env::remove_var(k); }
    (out, ms)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.first().expect("model path").clone();
    let (mut context, mut n, mut out_path, mut files, mut fast) = (4096usize, 32usize, None, Vec::new(), false);
    // `--way NAME:KEY=VALUE;KEY=VALUE` (repeatable): many-row readings with these environment settings, instead of the three default ways
    let mut custom: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-c" => context = it.next().unwrap().parse()?,
            "--n" => n = it.next().unwrap().parse()?,
            "--fast" => fast = true,
            "--out" => out_path = it.next().cloned(),
            "--way" => {
                let w = it.next().unwrap();
                let (name, kv) = w.split_once(':').unwrap_or((w.as_str(), ""));
                let mut env = vec![("OJAS_QWEN4_PROMPT".to_string(), "1".to_string())];
                env.extend(kv.split(';').filter(|x| !x.is_empty()).map(|x| { let (k, v) = x.split_once('=').unwrap(); (k.to_string(), v.to_string()) }));
                custom.push((name.to_string(), env));
            }
            p => files.push(p.to_string()),
        }
    }
    let g = Gguf::open(&model)?;
    let (arch, bpe) = (g.arch(), Bpe::from_gguf(&g));
    let m = ojas_cuda::CudaQwen4::load(&model, context)?;
    m.set_drafts(Some(0));
    let mut out = out_path.map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p)).transpose()?;
    for f in &files {
        let name = std::path::Path::new(f).file_name().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(f)?;
        let text = if name.starts_with("chat_") { ojas_tokenize::chat_template(&arch, &text) } else { text };
        let ids: Vec<u32> = bpe.encode(&text).into_iter().map(|v| v as u32).collect();
        if ids.len() + n > m.context_capacity() { println!("{name}: {} tokens do not fit", ids.len()); continue; }
        // truth: one token at a time (or, with `--fast`, by 16-row groups, with the tokens it chooses)
        let t = Instant::now();
        let (mut tl, mut gen): (Vec<Vec<f32>>, Vec<u32>) = (Vec::new(), Vec::new());
        if fast {
            std::env::set_var("OJAS_QWEN4_PROMPT", "0");
            m.prefill(&ids[..ids.len() - 1], 0);
            tl.push(m.forward_logits(ids[ids.len() - 1], ids.len() - 1).expect("logits"));
        } else {
            m.reset_session();
            for (p, &tok) in ids[..ids.len() - 1].iter().enumerate() { m.forward_id(tok, p); }
            tl.push(m.forward_logits(ids[ids.len() - 1], ids.len() - 1).expect("logits"));
        }
        gen.push(top(&tl[0]) as u32);
        while gen.len() < n { let l = m.forward_logits(*gen.last().unwrap(), ids.len() + gen.len() - 1).expect("logits"); gen.push(top(&l) as u32); tl.push(l); }
        println!("{name}: {} tokens, truth in {:.1} s, first tokens {:?}", ids.len(), t.elapsed().as_secs_f64(), &gen[..gen.len().min(6)]);
        let tp: Vec<Vec<f64>> = tl.iter().map(|l| softmax(l)).collect();
        let gap: Vec<f32> = tl.iter().map(|l| { let b = top(l); let s = l.iter().enumerate().filter(|(i, _)| *i != b).map(|(_, v)| *v).fold(f32::MIN, f32::max); l[b] - s }).collect();
        let mut firsts: Vec<(&str, Vec<Vec<f32>>)> = Vec::new();
        let ways: Vec<(String, Vec<(String, String)>)> = if custom.is_empty() {
            [("rows16", vec![("OJAS_QWEN4_PROMPT", "0")]), ("many_exact", vec![("OJAS_QWEN4_PROMPT", "1")]), ("many_f16", vec![("OJAS_QWEN4_PROMPT", "1"), ("OJAS_Q4_PROMPT_EXPERTS", "f16")])]
                .into_iter().map(|(a, e)| (a.to_string(), e.into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect())).collect()
        } else { custom.clone() };
        for (way, env) in &ways {
            let way = way.as_str();
            let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            let (l, ms) = run(&m, &ids, &gen, &env);
            let k: Vec<f64> = l.iter().zip(&tp).map(|(a, p)| kl(p, &softmax(a))).collect();
            let same: Vec<bool> = l.iter().zip(&tl).map(|(a, b)| top(a) == top(b)).collect();
            println!("  {way}: read {ms:.0} ms, KL row0 {:.2e} mean {:.2e}, same top {} of {}", k[0], k.iter().sum::<f64>() / k.len() as f64, same.iter().filter(|s| **s).count(), same.len());
            if let Some(o) = out.as_mut() {
                writeln!(o, "{{\"text\":\"{name}\",\"tokens\":{},\"way\":\"{way}\",\"fast\":{fast},\"read_ms\":{ms:.1},\"kl\":{k:?},\"same\":{:?},\"gap\":{gap:?}}}", ids.len(), same.iter().map(|s| *s as u8).collect::<Vec<_>>())?;
            }
            firsts.push((way, l));
        }
        // the two paths against each other, as the earlier gate did
        if firsts.len() >= 2 {
            let kk: Vec<f64> = firsts[0].1.iter().zip(&firsts[1].1).map(|(a, b)| kl(&softmax(a), &softmax(b))).collect();
            if let Some(o) = out.as_mut() { writeln!(o, "{{\"text\":\"{name}\",\"tokens\":{},\"way\":\"rows16_vs_many_exact\",\"kl\":{kk:?}}}", ids.len())?; }
        }
    }
    Ok(())
}
