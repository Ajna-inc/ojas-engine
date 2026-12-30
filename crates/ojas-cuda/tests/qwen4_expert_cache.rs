//! The Qwen4 runner with its routed experts in pools on the card, read from the file as the router asks (`Residency::Streamed` with
//! an expert cache): the tokens against those of the runner that reads whole layers for every step, and the hit rate and
//! tokens per second at a card budget.
//!
//! GPU and the real file needed, so `#[ignore]`. `OJAS_Q4_GGUF` is the file's first part; `OJAS_Q4_PROMPT` a text (default: a short question);
//! `OJAS_Q4_GEN` the tokens to make (48); `OJAS_Q4_NL` the first layers only (all; a smaller model, for quick checks); `OJAS_Q4_EXPERT_GB` / `OJAS_Q4_HOST_GB` / `OJAS_Q4_DIRECT` / `OJAS_Q4_CACHE_POLICY` as `ExpertCacheOpts::from_env`;
//! `OJAS_Q4_REF=1` runs the plain streamed runner instead (every layer read for every step: slow, for the tokens to compare);
//! `OJAS_Q4_AHEAD` layers ahead to guess and read (0: off), `OJAS_Q4_HOST_FILL=1` fills the host tier in the background, `OJAS_Q4_FREQ_LOAD` counts for a warm start; `OJAS_Q4_FREQ_SAVE` a path to write the experts' use counts to at the end. Run as its own unit under the GPU lock.
use ojas_cuda::qwen4_run::{ExpertCacheOpts, Qwen4Opts, Qwen4Run, Residency};
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;
use std::time::Instant;

#[test]
#[ignore]
fn pooled_experts_decode() {
    let path = std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF");
    let g = Gguf::open(&path).unwrap();
    let arch = g.arch();
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let text = std::env::var("OJAS_Q4_PROMPT").unwrap_or("Name three rivers in Europe and one fact about each.".into());
    let ids: Vec<u32> = bpe.encode(&ojas_tokenize::chat_template(&arch, &text)).into_iter().map(|v| v as u32).collect();
    let n: usize = std::env::var("OJAS_Q4_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let reference = std::env::var("OJAS_Q4_REF").is_ok_and(|v| v == "1");
    let cache = if reference { None } else { ExpertCacheOpts::from_env() };
    assert!(reference || cache.is_some(), "set OJAS_Q4_EXPERT_GB (or OJAS_Q4_REF=1)");
    let t0 = Instant::now();
    let mut r = Qwen4Run::load(CudaGpu::new(0).unwrap(), g, Qwen4Opts { residency: Residency::Streamed, expert_cache: cache.clone(), context: 1024, layers: std::env::var("OJAS_Q4_NL").ok().map(|v| (0..v.parse().unwrap()).collect()), ..Default::default() }).unwrap();
    println!("loaded in {:.1} s; {} prompt tokens; cache {:?}", t0.elapsed().as_secs_f64(), ids.len(), cache);
    let (free, total) = r.gpu_mem().unwrap();
    println!("card: {} MiB free of {}", free >> 20, total >> 20);
    let t1 = Instant::now();
    r.reset().unwrap();
    let mut next = r.forward(&ids).unwrap();
    let prompt_s = t1.elapsed().as_secs_f64();
    let s0 = r.expert_stats();
    let t2 = Instant::now();
    let mut out = vec![next];
    for _ in 1..n {
        next = r.forward(&[next]).unwrap();
        out.push(next);
    }
    let dec_s = t2.elapsed().as_secs_f64();
    println!("prompt {:.2} s ({:.1} tok/s)", prompt_s, ids.len() as f64 / prompt_s);
    println!("decode {} tokens in {:.2} s = {:.2} tok/s", n - 1, dec_s, (n - 1) as f64 / dec_s);
    if let (Some(a), Some(b)) = (s0, r.expert_stats()) {
        let (h, m) = (b.hits - a.hits, b.misses - a.misses);
        println!("decode lookups: {h} hits, {m} misses, hit rate {:.1}% | host tier hits {} | evictions {}", 100.0 * h as f64 / (h + m).max(1) as f64, b.host_hits - a.host_hits, b.evictions - a.evictions);
        println!("whole run: hit rate {:.1}% | file {:.1} MiB read in {:.0} ms | card {:.1} MiB up in {:.0} ms | route wait {:.0} ms of {:.0} ms in the pools",
                 100.0 * b.hit_rate(), b.file_bytes as f64 / 1048576.0, b.read_ms, b.up_bytes as f64 / 1048576.0, b.up_ms, b.route_ms, b.total_ms);
        println!("ahead: {} asked, {} used by misses, rows waited {:.0} ms for reads in flight | {} misses read by the row itself", b.ahead_issued, b.ahead_used, b.ahead_wait_ms, b.demand_reads);
        for (i, g) in b.guess.iter().enumerate().filter(|(_, g)| g[4] > 0) {
            println!("guess {} layer(s) ahead: router {}/{} right ({:.0}% of the chosen), last row's {}/{} right ({:.0}% of the chosen)", i + 1, g[1], g[0], 100.0 * g[1] as f64 / g[4] as f64, g[3], g[2], 100.0 * g[3] as f64 / g[4] as f64);
        }
        println!("host tier holds {:.1} MiB", r.expert_host_bytes() as f64 / 1048576.0);
    }
    println!("TOKENS {out:?}");
    println!("TEXT {}", out.iter().map(|&v| bpe.decode(v as usize)).collect::<String>());
    if let Ok(p) = std::env::var("OJAS_Q4_FREQ_SAVE") { r.save_expert_uses(&p).unwrap(); }
}
