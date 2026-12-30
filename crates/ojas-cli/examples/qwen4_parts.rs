//! Which many-row kernels part from the sixteen-row bits: the streams after every layer of a prompt read by the sixteen-row path and by the
//! many-row path under several environment settings, in one process.
//!
//! ```text
//! qwen4_parts MODEL.gguf [--max TOKENS] [--cfg NAME:KEY=VALUE;KEY=VALUE]... TEXT.txt
//! ```
//! Per setting: the first layer whose streams are not bit-equal to the sixteen-row reading's, the distance after layers 0, 3, 10, 20 and the last,
//! the number of rows equal in every layer, and the KL of the last row's logits. Run under the GPU lock.
use ojas_cuda::qwen4_run::{prompt::PromptOpts, Qwen4Opts, Qwen4Run, Residency};
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;
use ojas_tokenize::Bpe;

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let sm = |l: &[f32]| { let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64; let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect(); let s: f64 = e.iter().sum(); e.into_iter().map(|v| v / s).collect::<Vec<_>>() };
    sm(p).iter().zip(sm(q)).map(|(x, y)| if *x > 1e-12 { x * (x / y.max(1e-300)).ln() } else { 0.0 }).sum()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args[0].clone();
    let (mut max, mut cfgs, mut files) = (16usize, Vec::<(String, Vec<(String, String)>)>::new(), Vec::new());
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--max" => max = it.next().unwrap().parse()?,
            "--cfg" => {
                let w = it.next().unwrap();
                let (name, kv) = w.split_once(':').unwrap_or((w.as_str(), ""));
                cfgs.push((name.to_string(), kv.split(';').filter(|x| !x.is_empty()).map(|x| { let (k, v) = x.split_once('=').unwrap(); (k.to_string(), v.to_string()) }).collect()));
            }
            f => files.push(f.to_string()),
        }
    }
    let g = Gguf::open(&model)?;
    let bpe = Bpe::from_gguf(&g);
    let mut run = Qwen4Run::load(CudaGpu::new(0)?, g, Qwen4Opts { residency: Residency::Resident, context: (max + 64).next_multiple_of(64), headroom: (13 << 30) / 10, ..Default::default() })?;
    for f in &files {
        let ids: Vec<u32> = bpe.encode(&std::fs::read_to_string(f)?).into_iter().map(|v| v as u32).take(max).collect();
        let n = ids.len();
        run.reset()?;
        run.tap = Some(Vec::new());
        run.probe = Some(Vec::new());
        let t = std::time::Instant::now();
        run.forward(&ids)?;
        println!("== {f}: {n} tokens; sixteen-row reading {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        let (base_logits, base, base_probe) = (run.last_logits()?, run.tap.take().unwrap(), run.probe.take().unwrap());
        let w = 4 * 2048;
        for (name, env) in &cfgs {
            for (k, v) in env { std::env::set_var(k, v); }
            run.reset()?;
            run.tap = Some(Vec::new());
            run.probe = Some(Vec::new());
            let t = std::time::Instant::now();
            run.forward_prompt(&ids, PromptOpts::default())?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            run.prof.report(&run.gpu, name);
            let (lg, tap, probe) = (run.last_logits()?, run.tap.take().unwrap(), run.probe.take().unwrap());
            // where each layer's parts first differ: block output, experts' input, experts' output
            let mut shown = 0;
            for (l, (a, b)) in base_probe.iter().zip(&probe).enumerate() {
                let mut line = String::new();
                for (k, what) in ["blk", "mixed", "ffn"].iter().enumerate() {
                    let rows: Vec<usize> = (0..n).filter(|r| a[k][r * 2048..(r + 1) * 2048].iter().zip(&b[k][r * 2048..(r + 1) * 2048]).any(|(u, v)| u.to_bits() != v.to_bits())).collect();
                    let (mut en, mut ed) = (0f64, 0f64);
                    for (u, v) in a[k].iter().zip(&b[k]) { en += (*u as f64).powi(2); ed += ((*u - *v) as f64).powi(2); }
                    if !rows.is_empty() { line += &format!(" {what}: {} rows differ (first {}), rel {:.1e};", rows.len(), rows[0], (ed / en.max(1e-30)).sqrt()); }
                }
                if !line.is_empty() && shown < 6 { println!("    layer {l}:{line}"); shown += 1; }
            }
            for (k, _) in env { std::env::remove_var(k); }
            let mut first = None;
            let mut dist = Vec::new();
            let mut row_ok = vec![true; n];
            for (l, (a, b)) in base.iter().zip(&tap).enumerate() {
                let (mut tn, mut td) = (0f64, 0f64);
                for (r, (x, y)) in a.chunks(w).zip(b.chunks(w)).enumerate() {
                    if x.iter().zip(y).any(|(u, v)| u.to_bits() != v.to_bits()) { row_ok[r] = false; if first.is_none() { first = Some((l, r)); } }
                    for (u, v) in x.iter().zip(y) { tn += (*u as f64).powi(2); td += ((*u - *v) as f64).powi(2); }
                }
                dist.push((td / tn.max(1e-30)).sqrt());
            }
            let pick = |l: usize| format!("{:.1e}", dist[l.min(dist.len() - 1)]);
            println!("  {name}: {ms:.0} ms; first unequal (layer, row) {first:?}; dist L0 {} L1 {} L2 {} L3 {} L10 {} L20 {} last {}; rows equal everywhere {} of {n}; last-row KL {:.2e}",
                pick(0), pick(1), pick(2), pick(3), pick(10), pick(20), pick(usize::MAX), row_ok.iter().filter(|v| **v).count(), kl(&base_logits, &lg));
        }
    }
    Ok(())
}
