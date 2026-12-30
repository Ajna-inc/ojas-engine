//! `deepseek41` on CUDA: greedy run, and a check of the first layers against an f64/f32 CPU
//! reference built from the oracles (`ojas_arch::deepseek41_ref`, `ojas_cpu::cpu_ds41_attn`).
//!
//! ```text
//! OJAS_DS41_GGUF=<shard 1> OJAS_DS41_LAYERS=4 IDS=1,2,3 \
//!   cargo run --release -p ojas-cuda --example ds41_run -- verify
//! OJAS_DS41_GGUF=<shard 1> IDS=... N=16 cargo run ... -- run
//! ```
use anyhow::Result;
use ojas_arch::deepseek41_ref as r;
use ojas_cpu::cpu_ds41_attn as o;
use ojas_cuda::deepseek41::runner::{argmax, CudaDs41, Ds41Opts};
use ojas_cuda::deepseek41::{engram::EngramHost, Ds41Layout};
use ojas_formats::gguf::dequant_to_f16;

fn f16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

fn rms_w(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(v, g)| (*v as f64 * inv * *g as f64) as f32).collect()
}

fn ids_from_env() -> Vec<u32> {
    std::env::var("IDS").unwrap_or_else(|_| "100,2056,317,12,4021,77,903,15".into()).split(',').map(|s| s.trim().parse().unwrap()).collect()
}

fn dequant_matrix(l: &mut Ds41Layout, name: &str) -> Result<Vec<f32>> {
    l.gguf_mut().read_f32(name)
}

/// CPU reference of the first `nl` layers; returns the residual `[tokens][4 d]` after each layer.
fn cpu_reference(path: &str, toks: &[u32], nl: usize) -> Result<Vec<Vec<Vec<f32>>>> {
    let mut l = Ds41Layout::open(path)?;
    let cfg = l.cfg.clone();
    let d = cfg.n_embd;
    let n = toks.len();
    let rows = l.gguf_mut().read_rows("token_embd.weight", &toks.iter().map(|t| *t as usize).collect::<Vec<_>>())?;
    let mut x: Vec<Vec<f32>> = rows.iter().map(|e| (0..4).flat_map(|_| e.iter().copied()).collect()).collect();
    let eh = if cfg.engram.is_some() { Some(EngramHost::open(&l, 64 << 20)?) } else { None };
    let dims = CudaDs41::dims(&cfg);
    let mut pre_prev: Option<Vec<Vec<f64>>> = None;
    let mut attn_out: Vec<Option<o::Output>> = (0..nl).map(|_| None).collect();
    let mut per_layer = Vec::new();
    let mut expert_cache: std::collections::HashMap<(usize, usize), [Vec<f32>; 3]> = Default::default();
    for il in 0..nl {
        let nme = |s: &str| format!("blk.{il}.{s}");
        let mut vf = |l: &mut Ds41Layout, s: &str| dequant_matrix(l, &nme(s));
        if let (Some(eh), Some(ei)) = (&eh, cfg.engram.as_ref().and_then(|e| e.index_of(il))) {
            let kvw = vf(&mut l, "engram_kv.weight")?; // [25600][6144]
            let gw = vf(&mut l, "engram_gate.weight")?;
            let vecs = eh.vectors(ei, toks, 0, n)?;
            let cols = vecs.len() / n;
            for t in 0..n {
                let kv = r::matvec(&kvw, &vecs[t * cols..(t + 1) * cols], 5 * d, cols);
                let mut gates = [0f64; 4];
                for s in 0..4 {
                    let xs = &x[t][s * d..(s + 1) * d];
                    let ks = &kv[s * d..(s + 1) * d];
                    let rx = (xs.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / d as f64 + 1e-20).sqrt();
                    let rk = (ks.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-20).sqrt();
                    let dot: f64 = (0..d).map(|i| xs[i] as f64 / rx * ks[i] / rk * gw[s * d + i] as f64).sum::<f64>() / (d as f64).sqrt();
                    gates[s] = 1.0 / (1.0 + (-(dot.abs().max(1e-6).sqrt().copysign(dot))).exp());
                }
                for s in 0..4 {
                    for i in 0..d {
                        x[t][s * d + i] += (kv[4 * d + i] * gates[s]) as f32;
                    }
                }
            }
        }
        let hcw = |l: &mut Ds41Layout, w: &str| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            Ok((dequant_matrix(l, &nme(&format!("hc_{w}_fn.weight")))?, dequant_matrix(l, &nme(&format!("hc_{w}_scale.weight")))?, dequant_matrix(l, &nme(&format!("hc_{w}_base.weight")))?))
        };
        let (fa, sa, ba) = hcw(&mut l, "attn")?;
        let (ff_, sf, bf) = hcw(&mut l, "ffn")?;
        let mix = |x: &[f32], f: &[f32], s: &[f32], b: &[f32]| r::hc_mixes(x, f, s, b, 4, cfg.rms_eps as f64, cfg.hc_eps as f64, cfg.hc_sinkhorn_iters);
        let attn_norm = vf(&mut l, "attn_norm.weight")?;
        let ffn_norm = vf(&mut l, "ffn_norm.weight")?;
        let am: Vec<r::HcMix> = (0..n).map(|t| mix(&x[t], &fa, &sa, &ba)).collect();
        let a: Vec<Vec<f32>> = (0..n)
            .map(|t| {
                let col: Vec<f64> = match &pre_prev {
                    Some(p) => r::hc_collapse(&x[t], &p[t], d),
                    None => x[t][..d].iter().map(|v| *v as f64).collect(),
                };
                rms_w(&col.iter().map(|v| *v as f32).collect::<Vec<_>>(), &attn_norm, cfg.rms_eps)
            })
            .collect();
        let spec = CudaDs41::layer_spec(&cfg, il);
        let aw = CudaDs41::attn_weights(&mut l, il)?;
        let mode = cfg.mode(il);
        let kvs = cfg.kv_src[il];
        let tks = cfg.topk_src[il];
        let inp = if matches!(mode, o::LayerMode::Window | o::LayerMode::Full) {
            o::Inputs::default()
        } else {
            o::Inputs {
                kv: attn_out[kvs as usize].as_ref().and_then(|x| x.rows.as_ref()),
                topk: if tks >= 0 { attn_out[tks as usize].as_ref().and_then(|x| x.topk.as_deref()) } else { None },
                cand: cfg.candidate.as_ref().filter(|_| cfg.uses_candidates(il)).and_then(|c| attn_out[c.source_layer].as_ref().and_then(|x| x.cand.as_deref()).map(|v| (c.block_size as usize, v))),
            }
        };
        let out = o::forward(&dims, &spec, &aw, &a, inp);
        for t in 0..n {
            x[t] = r::hc_post(&out.y[t], &x[t], &am[t].post, &am[t].comb, d).into_iter().map(|v| v as f32).collect();
        }
        attn_out[il] = Some(out);
        // feed-forward
        let fm: Vec<r::HcMix> = (0..n).map(|t| mix(&x[t], &ff_, &sf, &bf)).collect();
        let router = vf(&mut l, "ffn_gate_inp.weight")?;
        let bias = vf(&mut l, "exp_probs_b.bias")?;
        let (sg, su, sd) = (vf(&mut l, "ffn_gate_shexp.weight")?, vf(&mut l, "ffn_up_shexp.weight")?, vf(&mut l, "ffn_down_shexp.weight")?);
        let mut ymoe: Vec<Vec<f32>> = Vec::new();
        for t in 0..n {
            let col = r::hc_collapse(&x[t], &am[t].pre, d);
            let f = rms_w(&col.iter().map(|v| *v as f32).collect::<Vec<_>>(), &ffn_norm, cfg.rms_eps);
            let logits: Vec<f32> = r::matvec(&router, &f, cfg.n_expert, d).into_iter().map(|v| v as f32).collect();
            let sel = r::route(&logits, &bias, cfg.n_expert_used, cfg.expert_weights_norm, cfg.expert_weights_scale as f64);
            let lim = cfg.swiglu_clamp_exp[il] as f64;
            let mut acc = r::expert_ffn(&f, &sg, &su, &sd, cfg.n_ff_exp * cfg.n_expert_shared, cfg.swiglu_clamp_shexp[il] as f64, r::SwigluClamp::GateFirst);
            for (e, w) in sel {
                let ws = expert_cache.entry((il, e)).or_insert_with(|| {
                    let mut out: [Vec<f32>; 3] = Default::default();
                    for p in 0..3 {
                        let et = &l.experts[il][p];
                        let per = et.expert_bytes() as usize;
                        let mut buf = vec![0u8; per];
                        l.read_expert_at(&l.experts[il][p].clone(), e, 0, &mut buf).unwrap();
                        out[p] = f16s(&dequant_to_f16(&buf, et.loc.ggml_type, per_elems(et.loc.dims.as_slice())));
                    }
                    out
                });
                let y = r::expert_ffn(&f, &ws[0], &ws[1], &ws[2], cfg.n_ff_exp, lim, r::SwigluClamp::GateFirst);
                for i in 0..d {
                    acc[i] += w * y[i];
                }
            }
            ymoe.push(acc.into_iter().map(|v| v as f32).collect());
        }
        for t in 0..n {
            x[t] = r::hc_post(&ymoe[t], &x[t], &fm[t].post, &fm[t].comb, d).into_iter().map(|v| v as f32).collect();
        }
        pre_prev = Some(fm.iter().map(|m| m.pre.clone()).collect());
        per_layer.push(x.clone());
        eprintln!("cpu ref: layer {il} done");
    }
    Ok(per_layer)
}

/// elements of one expert slice of a stacked `[a, b, E]` tensor
fn per_elems(dims: &[u64]) -> usize {
    (dims[0] * dims[1]) as usize
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut dn) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += (*x as f64 - *y as f64).powi(2);
        dn += (*y as f64).powi(2);
    }
    (n / dn.max(1e-30)).sqrt()
}

fn main() -> Result<()> {
    let path = std::env::var("OJAS_DS41_GGUF")?;
    let mode = std::env::args().nth(1).unwrap_or_else(|| "run".into());
    let toks = ids_from_env();
    match mode.as_str() {
        "text" => {
            // PROMPT text -> ids with the file's own vocabulary (prints the pre-tokenizer name, BOS and ids)
            let mut l = Ds41Layout::open(&path)?;
            let g = l.gguf_mut();
            let bos = g.meta_u32("tokenizer.ggml.bos_token_id");
            let pre = match g.meta.get("tokenizer.ggml.pre") { Some(ojas_formats::gguf::Meta::Str(s)) => s.clone(), _ => String::new() };
            let tk = ojas_tokenize::tokenizer::Bpe::from_gguf(g);
            let text = std::env::var("PROMPT").unwrap_or_else(|_| "The capital of France is".into());
            let ids = tk.encode(&text);
            println!("pre {pre:?} bos {bos:?} vocab {} ids {ids:?}", tk.len());
            for i in &ids { println!("{i} {:?}", tk.decode(*i)); }
        }
        "cover" => {
            // How much of a text's Engram traffic a warm start from other texts would serve.
            // COVER_TRAIN = comma list of files, COVER_TEST = one file; reads no table rows.
            use std::collections::{HashMap, HashSet};
            let mut l = Ds41Layout::open(&path)?;
            let cfg = l.cfg.engram.clone().ok_or_else(|| anyhow::anyhow!("no engram"))?;
            let tmap = l.token_map().ok_or_else(|| anyhow::anyhow!("no token map"))?;
            let tk = ojas_tokenize::tokenizer::Bpe::from_gguf(l.gguf_mut());
            eprintln!("engram layers {:?}, heads per layer {}", cfg.layers, cfg.n_heads());
            for ei in 0..cfg.layers.len() {
                let h = cfg.n_heads();
                let lo = cfg.head_offsets[ei * h..(ei + 1) * h].iter().min().unwrap();
                let hi = (0..h).map(|c| cfg.head_offsets[ei * h + c] + cfg.head_vocab_sizes[ei * h + c]).max().unwrap();
                eprintln!("engram layer {ei}: rows {lo}..{hi} = {:.1} GB", (hi - lo) as f64 * 144.0 / 1e9);
            }
            let rows_of = |file: &str| -> Result<Vec<u64>> {
                let text = String::from_utf8_lossy(&std::fs::read(file)?).to_string();
                let ids: Vec<u32> = tk.encode(&text).into_iter().map(|i| i as u32).collect();
                let mut v = Vec::new();
                for pos in 0..ids.len() { for ei in 0..cfg.layers.len() { v.extend(ojas_arch::deepseek41::engram_rows(&cfg, ei, &tmap, &ids, pos)); } }
                eprintln!("{file}: {} tokens, {} lookups", ids.len(), v.len());
                Ok(v)
            };
            let mut freq: HashMap<u64, u32> = HashMap::new();
            for f in std::env::var("COVER_TRAIN")?.split(',') { for r in rows_of(f)? { *freq.entry(r).or_default() += 1; } }
            let test = rows_of(&std::env::var("COVER_TEST")?)?;
            let mut order: Vec<(u64, u32)> = freq.into_iter().collect();
            order.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            println!("distinct rows in training texts: {}", order.len());
            for k in [0usize, 100_000, 300_000, 1_000_000, 3_000_000, 8_000_000] {
                let warm: HashSet<u64> = order.iter().take(k).map(|x| x.0).collect();
                let mut seen: HashSet<u64> = HashSet::new();
                let mut cold = 0usize;
                for &r in &test { if !warm.contains(&r) && seen.insert(r) { cold += 1; } }
                println!("warm top {k:>8} rows ({:.0} MB): cold misses {:.1}% of {} lookups", k as f64 * 144.0 / 1e6, 100.0 * cold as f64 / test.len() as f64, test.len());
            }
        }
        "types" => {
            // header-only: type and bytes of every non-expert tensor of the layers in LAYERS (default 0,2,24)
            let l = Ds41Layout::open(&path)?;
            if std::env::var("OTHERS").is_ok() {
                let mut v: Vec<_> = l.tensors.values().filter(|t| !t.name.starts_with("blk.") || t.name.split('.').nth(1).and_then(|n| n.parse::<usize>().ok()).is_some_and(|n| n >= l.cfg.n_layer)).collect();
                v.sort_by(|a, b| a.name.cmp(&b.name));
                for t in v { println!("{} type {} dims {:?} bytes {}", t.name, t.ggml_type, t.dims, t.bytes); }
                println!("n_layer {}", l.cfg.n_layer);
                return Ok(());
            }
            let want: Vec<String> = std::env::var("LAYERS").unwrap_or_else(|_| "0,2,24".into()).split(',').map(|s| format!("blk.{}.", s.trim())).collect();
            let mut v: Vec<_> = l.tensors.values().filter(|t| want.iter().any(|w| t.name.starts_with(w)) && !t.name.contains("_exps")).collect();
            v.sort_by(|a, b| a.name.cmp(&b.name));
            for t in v {
                println!("{} type {} dims {:?} bytes {}", t.name, t.ggml_type, t.dims, t.bytes);
            }
        }
        "budget" => {
            // header-only: sizes by class from the tensor table, then the (card, RAM) table
            let l = Ds41Layout::open(&path)?;
            let nl = l.cfg.n_layer;
            let experts: u64 = l.experts.iter().map(|t| t.iter().map(|x| x.loc.bytes).sum::<u64>()).sum();
            let engram = l.engram_table.as_ref().map_or(0, |t| t.bytes);
            let tok_embd = l.loc("token_embd.weight")?.bytes;
            let total: u64 = l.tensors.values().map(|t| t.bytes).sum();
            let dense_card = total - experts - tok_embd;
            let g = 1e9f64;
            println!("tensors: experts {:.2} GB, engram table {:.2} GB, token_embd {:.2} GB, dense on card {:.2} GB, sum {:.2} GB", experts as f64 / g, engram as f64 / g, tok_embd as f64 / g, dense_card as f64 / g, (total + engram) as f64 / g);
            let per_tok_exp = experts as f64 / nl as f64 / l.cfg.n_expert as f64 * (nl * l.cfg.n_expert_used) as f64;
            println!("routed experts read per token if nothing is cached: {:.2} GB; dense read per token: {:.2} GB", per_tok_exp / g, dense_card as f64 / g);
            let reserve = 2.5 * g;
            let pairs = [("RTX 3090 Ti 24 GB", 24.0 * 1.0737e9, 1008e9, 26e9, "30 GB", 30.0 * 1.0737e9), ("RTX 5090 32 GB", 32.0 * 1.0737e9, 1792e9, 50e9, "126 GB", 126.0 * 1.0737e9)];
            for (name, vram, bw, pcie, rname, ram) in pairs {
                let arena = (vram - dense_card as f64 - reserve).max(0.0);
                let room = ram - 6.0 * 1.0737e9 - 2.0 * 1.0737e9 - 1.0737e9 - tok_embd as f64;
                let tier = room.min(experts as f64).max(0.0);
                let big = room >= experts as f64 + dense_card as f64;
                let cover = if big { experts as f64 } else { (arena + tier).min(experts as f64) };
                let in_arena = arena.min(experts as f64) / experts as f64;
                let cold = 1.0 - cover / experts as f64;
                let host_only = (cover - arena.min(cover)) / experts as f64;
                let t_compute = (dense_card as f64 + per_tok_exp) / (0.7 * bw);
                let t_pcie = per_tok_exp * host_only / pcie;
                let hdd = 46e6;
                let nvme = 3.4e9;
                println!("{name} + {rname}: arena {:.1} GB ({:.0}% of experts), host tier {:.1} GB, engram page cache {:.1} GB ({:.0}% of the table), experts on disk only {:.0}% | uniform-routing bound: compute {:.1} ms (70% of {:.0} GB/s), pcie {:.1} ms, disk {:.0} ms on HDD / {:.1} ms on NVMe -> {:.2} tok/s (HDD), {:.1} tok/s (NVMe)",
                    arena / g, 100.0 * in_arena, tier / g, (room - tier - if big { dense_card as f64 } else { 0.0 }).max(0.0) / g, 100.0 * ((room - tier - if big { dense_card as f64 } else { 0.0 }).max(0.0) / engram as f64).min(1.0), 100.0 * cold,
                    t_compute * 1e3, bw / g, t_pcie * 1e3, per_tok_exp * cold / hdd * 1e3, per_tok_exp * cold / nvme * 1e3,
                    1.0 / (t_compute + t_pcie + per_tok_exp * cold / hdd), 1.0 / (t_compute + t_pcie + per_tok_exp * cold / nvme));
            }
        }
        "cpuref" => {
            let nl: usize = std::env::var("OJAS_DS41_LAYERS")?.parse()?;
            let t1 = std::time::Instant::now();
            let cpu = cpu_reference(&path, &toks, nl)?;
            eprintln!("cpu reference {:.1}s", t1.elapsed().as_secs_f64());
            let bytes: Vec<u8> = cpu.iter().flatten().flatten().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(std::env::var("CPUREF").unwrap_or_else(|_| "/tmp/wp61/cpuref.bin".into()), bytes)?;
        }
        "verify" => {
            let nl: usize = std::env::var("OJAS_DS41_LAYERS")?.parse()?;
            let raw = std::fs::read(std::env::var("CPUREF").unwrap_or_else(|_| "/tmp/wp61/cpuref.bin".into()))?;
            let cpu: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut m = CudaDs41::load(&path, Ds41Opts { with_head: false, ..Default::default() })?;
            m.keep_hidden = true;
            let t0 = std::time::Instant::now();
            m.forward_hidden(&toks)?;
            eprintln!("gpu: {} tokens, {nl} layers in {:.1}s; {}", toks.len(), t0.elapsed().as_secs_f64(), m.pool_stats().report());
            eprintln!("{}", m.engram_report());
            let d4 = 4 * m.cfg.n_embd;
            let n = toks.len();
            assert_eq!(cpu.len(), nl * n * d4, "reference file does not match");
            let mut worst = 0f64;
            for il in 0..nl {
                let mut line = format!("layer {il}: rel-L2 per token");
                for t in 0..n {
                    let at = (il * n + t) * d4;
                    let e = rel_l2(&m.hidden[il][t * d4..(t + 1) * d4], &cpu[at..at + d4]);
                    worst = worst.max(e);
                    line += &format!(" {e:.1e}");
                }
                eprintln!("{line}");
            }
            eprintln!("VERIFY worst rel-L2 {worst:.3e}");
            anyhow::ensure!(worst <= 1e-3, "residual differs from the CPU reference by {worst:.3e} (limit 1e-3)");
        }
        _ => {
            let text_mode = std::env::var("PROMPT").ok();
            let toks = if let Some(text) = &text_mode {
                let mut l = Ds41Layout::open(&path)?;
                let g = l.gguf_mut();
                let bos = g.meta_u32("tokenizer.ggml.bos_token_id");
                let tk = ojas_tokenize::tokenizer::Bpe::from_gguf(g);
                let mut v: Vec<u32> = bos.into_iter().collect();
                v.extend(tk.encode(text).into_iter().map(|i| i as u32));
                eprintln!("prompt ids {v:?}");
                v
            } else { toks };
            let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
            let mut m = CudaDs41::load(&path, Ds41Opts::default())?;
            let t0 = std::time::Instant::now();
            let lg = m.forward(&toks, false)?.pop().unwrap();
            let t_prefill = t0.elapsed().as_secs_f64();
            let mut next = argmax(&lg);
            eprintln!("prefill done {t_prefill:.1}s first token {next}");
            let mut out = vec![next];
            let t1 = std::time::Instant::now();
            for _ in 1..n {
                let ts = std::time::Instant::now();
                next = argmax(&m.forward(&[next], false)?.pop().unwrap());
                out.push(next);
                eprintln!("decode token {} = {next} in {:.2}s | {}", out.len(), ts.elapsed().as_secs_f64(), m.pool_stats().report());
            }
            let t_dec = t1.elapsed().as_secs_f64();
            println!("TOKENS {out:?}");
            if text_mode.is_some() {
                let mut l = Ds41Layout::open(&path)?;
                let tk = ojas_tokenize::tokenizer::Bpe::from_gguf(l.gguf_mut());
                let bytes: Vec<u8> = out.iter().flat_map(|i| tk.decode_bytes(*i as usize)).collect();
                println!("TEXT {:?}", String::from_utf8_lossy(&bytes));
            }
            eprintln!("prefill {} tokens {t_prefill:.2}s; decode {} tokens {t_dec:.2}s ({:.3} tok/s)", toks.len(), n - 1, (n - 1) as f64 / t_dec.max(1e-9));
            eprintln!("{}", m.pool_stats().report());
            eprintln!("{}", m.engram_report());
            eprintln!("time split: {:?}", m.t);
        }
    }
    Ok(())
}
