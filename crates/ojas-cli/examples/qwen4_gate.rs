//! Speed and exactness of the Qwen4 decoder on CUDA as the server drives it: `EngineCore` over `CudaQwen4`, one model load.
//!
//! ```text
//! qwen4_gate MODEL.gguf [--ways plain,mtp,mtp4] [--many] [--warm] [-n 128] [-c 8192] [-r 2] [--long TOKENS] [--kl] [--save OUT.txt | --same OUT.txt] [--raw] PROMPT.txt...
//! ```
//! For every prompt: the time to read it, tokens a second after the first one, and the engine's text, `-r` times (the first
//! run finds the n-gram rows on the disk, the later ones in memory: the best is reported). `--long` adds a prompt of so many tokens, the
//! prompts' texts one after the other. `--save` keeps the token ids, `--same` compares with ids kept before.
//! `--kl`: each text, without a template and but for its last 32 tokens, read by the many-row kernels (`OJAS_QWEN4_PROMPT=1`) and by the
//! sixteen-row ones (`0`): KL in nats of the logits after it, and after each of the 32 tokens, which go in one by one.
//! `--ids` prints the texts' token ids and does nothing else.
//! `--ways`: no drafts, as many as the text allows (`mtp:0.8:0.5` with these limits of its `Sure`), or so many a round. `--many`: prompts by the many-row kernels. `--warm`: the file's last
//! part, which holds the n-gram table, is read once before the timing. Run under the GPU lock.
use ojas_core::Model;
use ojas_formats::gguf::Gguf;
use ojas_infer::EngineCore;
use ojas_tokenize::Bpe;
use std::time::Instant;

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// KL(p || q) in nats.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    softmax(p).iter().zip(softmax(q)).map(|(x, y)| if *x > 1e-12 { x * (x / y.max(1e-300)).ln() } else { 0.0 }).sum()
}

/// Rows of the text after the prompt that `--kl` compares as well.
const MORE: usize = 32;

fn top(l: &[f32]) -> usize { (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) }

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.first().expect("model path").clone();
    let (mut n, mut context, mut reps, mut long) = (128usize, 8192usize, 2usize, 0usize);
    let (mut do_kl, mut raw, mut save, mut same, mut files) = (false, false, None, None, Vec::new());
    let mut ids_only = false;
    let (mut warm, mut many, mut ways) = (false, false, vec!["mtp".to_string()]);
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let mut next = || it.next().expect("a value").clone();
        match a.as_str() {
            "-n" => n = next().parse()?,
            "-c" => context = next().parse()?,
            "-r" => reps = next().parse()?,
            "--long" => long = next().parse()?,
            "--kl" => do_kl = true,
            "--warm" => warm = true,
            "--many" => many = true,
            "--ids" => ids_only = true,
            "--ways" => ways = next().split(',').map(String::from).collect(),
            "--raw" => raw = true,
            "--save" => save = Some(next()),
            "--same" => same = Some(next()),
            p => files.push(p.to_string()),
        }
    }
    let g = Gguf::open(&model)?;
    let (arch, bpe) = (g.arch(), Bpe::from_gguf(&g));
    let encode = |t: &str| -> Vec<u32> { bpe.encode(t).into_iter().map(|v| v as u32).collect() };
    let mut prompts: Vec<(String, Vec<u32>)> = Vec::new();
    let mut all = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f)?;
        all.extend(encode(&text));
        let name = std::path::Path::new(f).file_name().unwrap().to_string_lossy().into_owned();
        prompts.push((name, encode(&if raw { text } else { ojas_tokenize::chat_template(&arch, &text) })));
    }
    if long > 0 { prompts.push((format!("long-{long}"), all.iter().cycle().take(long).cloned().collect())); }

    if ids_only {
        for f in &files { println!("{:?}", encode(&std::fs::read_to_string(f)?)); }
        return Ok(());
    }
    let t0 = Instant::now();
    let m = ojas_cuda::CudaQwen4::load(&model, context)?;
    println!("loaded in {:.0} s, {} cells of context, drafts: {}", t0.elapsed().as_secs_f64(), m.context_capacity(), m.has_mtp());
    if warm {
        let t = Instant::now();
        std::io::copy(&mut std::fs::File::open(g.shard_paths().last().unwrap())?, &mut std::io::sink())?;
        println!("the last part read in {:.0} s", t.elapsed().as_secs_f64());
    }
    if do_kl {
        // the texts as they are: after a chat template the first token is a mark the model is sure of, which says nothing
        for f in &files {
            let ids = encode(&std::fs::read_to_string(f)?);
            let ids = &ids[..ids.len().min(m.context_capacity())];
            if ids.len() < MORE + 65 { println!("KL {f}: {} tokens, too short", ids.len()); continue; }
            let len = ids.len() - MORE;
            let mut l: Vec<Vec<Vec<f32>>> = Vec::new();
            let mut ms = Vec::new();
            for way in ["0", "1"] {
                std::env::set_var("OJAS_QWEN4_PROMPT", way);
                let t = Instant::now();
                m.prefill(&ids[..len - 1], 0);
                ms.push(t.elapsed().as_secs_f64() * 1e3);
                m.profile_report(&format!("{f}, OJAS_QWEN4_PROMPT={way}"));
                l.push((len - 1..ids.len()).map(|p| m.forward_logits(ids[p], p).expect("logits")).collect());
            }
            let k: Vec<f64> = l[0].iter().zip(&l[1]).map(|(a, b)| kl(a, b)).collect();
            let same = l[0].iter().zip(&l[1]).filter(|(a, b)| top(a) == top(b)).count();
            println!("KL {}: {len} tokens read, last row {:.2e}; the text's next {MORE} rows too: mean {:.2e}, largest {:.2e}, same top token {same} of {}; read in {:.0} and {:.0} ms",
                std::path::Path::new(f).file_name().unwrap().to_string_lossy(), k[0], k.iter().sum::<f64>() / k.len() as f64, k.iter().cloned().fold(0.0, f64::max), k.len(), ms[0], ms[1]);
        }
    }
    std::env::set_var("OJAS_QWEN4_PROMPT", if many { "1" } else { "0" });
    prompts.retain(|(name, ids)| { let fits = ids.len() + n <= m.context_capacity(); if !fits { println!("{name}: {} tokens do not fit", ids.len()); } fits });
    let kept: Vec<String> = same.map(std::fs::read_to_string).transpose()?.map_or(Vec::new(), |t| t.lines().map(String::from).collect());
    let mut core = EngineCore::new(&m);
    core.eos = if let [one] = bpe.encode(ojas_tokenize::chat_eos(&arch)).as_slice() { Some(*one as u32) } else { None };
    let (mut lines, mut differ) = (Vec::new(), 0);
    // the first way's text of each prompt: every later way has to make the same
    let mut first_way: std::collections::HashMap<String, Vec<u32>> = std::collections::HashMap::new();
    for way in &ways {
        let mut rates = Vec::new();
        m.set_drafts(match way.as_str() { "plain" => Some(0), w => w.trim_start_matches("mtp").parse().ok() });
        // `mtp:0.4:0.2`: when a round stops drafting, see `Sure`
        if let [_, a, b] = way.split(':').collect::<Vec<_>>()[..] { m.set_sure(ojas_cuda::qwen4_run::mtp::Sure { go_on: a.parse()?, keep: b.parse()?, pace: false, ..Default::default() }); } else { m.set_sure(ojas_cuda::qwen4_run::mtp::Sure { pace: way == "pace", ..Default::default() }); }
        println!("-- {way}, drafts {}", m.has_mtp());
        for (name, ids) in &prompts {
            let (mut read, mut rate, mut out) = (f64::MAX, 0f64, Vec::new());
            for rep in 0..reps {
                let t0 = Instant::now();
                let (mut first, mut k) = (None, 0usize);
                let got = core.generate_with(ids, n, None, &mut |_, _| {}, &mut |_| { first.get_or_insert_with(Instant::now); k += 1; true });
                let first = first.unwrap_or_else(Instant::now);
                read = read.min((first - t0).as_secs_f64() * 1e3);
                if k > 1 { rate = rate.max((got.len() - 1) as f64 / first.elapsed().as_secs_f64()); }
                if rep > 0 && got != out { println!("  {name}: run {rep} differs from the one before"); differ += 1; }
                out = got;
            }
            m.profile_report(&format!("{name} {way}, {reps} runs"));
            let st = m.draft_stats();
            if st.drafted > 0 { println!("  {} rounds, {:.2} drafts and {:.2} right a round; {:.2} ms drafting, {:.2} the window, {:.2} n-gram rows", st.rounds, st.drafted as f64 / st.rounds as f64, st.accepted as f64 / st.rounds as f64, st.draft_s * 1e3 / st.rounds as f64, st.verify_s * 1e3 / st.rounds as f64, st.gather_s * 1e3 / st.rounds as f64); }
            println!("{name}: {} tokens, first token after {read:.1} ms; {} tokens at {rate:.1} tok/s", ids.len(), out.len());
            if !name.starts_with("long") { rates.push(rate); }
            match first_way.get(name) {
                Some(f) if *f != out => { differ += 1; println!("  DIFFERENT from the first way at token {}", f.iter().zip(&out).take_while(|(a, b)| a == b).count()); }
                Some(_) => println!("  the same tokens as the first way"),
                None => { first_way.insert(name.clone(), out.clone()); }
            }
            let line = format!("{name} {out:?}");
            if !kept.is_empty() {
                let old = kept.iter().find(|l| l.starts_with(&format!("{name} "))).cloned().unwrap_or_default();
                let list = |l: &str| l.split_once('[').map_or(Vec::new(), |(_, v)| v.trim_end_matches(']').split(", ").map(String::from).collect::<Vec<_>>());
                let (a, b) = (list(&old), list(&line));
                let at = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
                if a == b { println!("  the same tokens"); } else { differ += 1; println!("  DIFFERENT from token {at} of {} and {}", a.len(), b.len()); }
            }
            lines.push(line);
        }
        println!("{way}: average {:.1} tok/s over {} prompts", rates.iter().sum::<f64>() / rates.len().max(1) as f64, rates.len());
    }
    if let Some(p) = save { std::fs::write(p, lines.join("\n"))?; }
    std::process::exit((differ > 0) as i32)
}
