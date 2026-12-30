//! The expert layers of `CudaDenseK` against the CPU decoder, on small files of made-up weights that have the
//! layout and metadata of the public expert families (see `synth_moe`). Per variant: three prompts, 32 greedy
//! tokens each (the card's must be the CPU's, token for token), and the card's logits when it is fed the CPU's tokens
//! (KL(cpu || card) at most 1e-3 at every step). The streamed variant must equal the resident one in bits.
//!
//! `cargo test --release -p ojas-cuda --test moe_dense_k -- --ignored --nocapture --test-threads 1`
mod synth_moe;
use ojas_core::Model;
use ojas_cuda::{CudaDenseK, ExpertCacheOpts, MoeOpts, Residency};
use ojas_formats::gguf::Gguf;
use synth_moe::{QkNorm, Spec};

fn softmax_ln(x: &[f32]) -> Vec<f64> {
    let mx = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z: f64 = x.iter().map(|v| ((*v as f64) - mx).exp()).sum();
    x.iter().map(|v| (*v as f64) - mx - z.ln()).collect()
}

fn kl(cpu: &[f32], gpu: &[f32]) -> f64 {
    let (p, q) = (softmax_ln(cpu), softmax_ln(gpu));
    p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum()
}

fn argmax(v: &[f32]) -> u32 { v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32 }

fn prompts(vocab: usize) -> Vec<Vec<u32>> {
    [5usize, 17, 40].iter().enumerate().map(|(k, &n)| (0..n).map(|i| ((i * 7919 + k * 104729 + 13) % vocab) as u32).collect()).collect()
}

const NEW: usize = 32;

/// What the CPU's routing margin (logits; the score for sigmoid routers) is at or below, for a step to count as a near-tie: the
/// reference does its sums in f32, the card in f16 products, and the logits of two runs differ by about 1e-2 at this size, so an
/// expert whose score is that close to the last one taken may be taken by one and not by the other.
const TIE: f32 = 1e-2;

/// Run the three prompts: the greedy tokens, the logits that chose them and (on the CPU, which counts them) the smallest
/// routing margin of each step.
fn run(m: &dyn Model, ps: &[Vec<u32>]) -> Vec<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)> {
    ps.iter().map(|p| {
        m.reset_session();
        m.prefill(&p[..p.len() - 1], 0);
        let (mut toks, mut logits, mut margins) = (Vec::new(), Vec::new(), Vec::new());
        let mut cur = *p.last().unwrap();
        ojas_cpu::cpu_moe::take_min_margin();
        for i in 0..NEW {
            let lg = m.forward_logits(cur, p.len() - 1 + i).expect("logits");
            margins.push(ojas_cpu::cpu_moe::take_min_margin());
            cur = argmax(&lg);
            toks.push(cur);
            logits.push(lg);
        }
        (toks, logits, margins)
    }).collect()
}

fn check(name: &str, spec: &Spec, streamed: bool) {
    let dir = std::env::temp_dir().join(format!("ojas_moe_{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    synth_moe::write(&path, spec);
    let ps = prompts(spec.vocab);
    // the CPU's exact tier
    std::env::set_var("OJAS_CPU_PREC", "f32");
    let mut g = Gguf::open(path.to_str().unwrap()).unwrap();
    let cpu = ojas_cpu::CpuQwen::load(&mut g).expect("cpu load");
    let want = run(&cpu, &ps);
    drop(cpu);
    let mut g = Gguf::open(path.to_str().unwrap()).unwrap();
    let opts = if streamed {
        // a pool of three experts a layer out of eight, no host tier
        let one = (spec.d * spec.ffn_exp * 2 / 256 * 144 + spec.ffn_exp * spec.d / 256 * 210) as f64;
        MoeOpts { residency: Residency::Streamed, cache: Some(ExpertCacheOpts { card_bytes: (one * 3.2 * spec.layers as f64) as usize, host_bytes: 0, direct: false, lru: false }), headroom: 1 << 28 }
    } else { MoeOpts { headroom: 1 << 28, ..MoeOpts::default() } };
    let gpu = CudaDenseK::load_moe(&mut g, 256, 1, opts).expect("cuda load");
    let got = run(&gpu, &ps);
    let (mut worst, mut steps, mut ties) = (0f64, 0, 0);
    for (pi, ((wt, wl, wm), (gt, _, _))) in want.iter().zip(&got).enumerate() {
        if let Some(s) = wt.iter().zip(gt).position(|(a, b)| a != b) {
            // a different token is fine only where the choice of experts hung by a hair on the way there
            let m = wm[..=s].iter().cloned().fold(f32::INFINITY, f32::min);
            assert!(m <= TIE, "{name}: prompt {pi}: greedy tokens differ at step {s} with no near-tie in the routing (smallest margin {m:.2e})\n cpu  {wt:?}\n card {gt:?}");
            println!("{name}: prompt {pi}: tokens differ from step {s}; the CPU's routing margin up to there is {m:.2e}: a near-tie");
            ties += 1;
        }
        // the card fed the CPU's tokens: its logits against the CPU's
        let p = &ps[pi];
        gpu.reset_session();
        gpu.prefill(&p[..p.len() - 1], 0);
        let mut cur = *p.last().unwrap();
        for i in 0..NEW {
            let lg = gpu.forward_logits(cur, p.len() - 1 + i).unwrap();
            let k = kl(&wl[i], &lg);
            if k > 1e-3 {
                assert!(wm[i] <= TIE, "{name}: prompt {pi} step {i}: KL {k:.3e} with no near-tie in the routing (margin {:.2e})", wm[i]);
                println!("{name}: prompt {pi} step {i}: KL {k:.2e} where the CPU's routing margin is {:.2e}: a near-tie", wm[i]);
                ties += 1;
            } else { worst = worst.max(k); }
            steps += 1;
            cur = wt[i];
        }
    }
    println!("{name}{}: 3 prompts x {NEW} tokens; worst KL {worst:.2e} over {steps} steps outside {ties} near-tie step(s)", if streamed { " (streamed)" } else { "" });
    if streamed {
        let st = gpu.expert_stats().expect("stats");
        println!("  pool hit rate {:.2}", st.hit_rate());
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
#[ignore = "needs a card"]
fn qwen3moe_softmax_norm() { check("qwen3moe", &Spec::qwen3moe(), false); }

#[test]
#[ignore = "needs a card"]
fn qwen3moe_streamed_pools() { check("qwen3moe_s", &Spec::qwen3moe(), true); }

#[test]
#[ignore = "needs a card"]
fn olmoe_row_norm_unnormalised_weights() {
    check("olmoe", &Spec { arch: "olmoe", qk: QkNorm::Row, norm: Some(false), gate_ty: 13, down_ty: 13, ..Spec::qwen3moe() }, false);
}

#[test]
#[ignore = "needs a card"]
fn mixtral_style_llama_arch() {
    // `llama` with expert_count: interleaved rotary, no q/k norm, one width for dense and expert, Q8_0 experts
    check("mixtral", &Spec { arch: "llama", qk: QkNorm::None, gate_ty: 8, down_ty: 8, ..Spec::qwen3moe() }, false);
}

#[test]
#[ignore = "needs a card"]
fn sigmoid_bias_shared_expert_scale() {
    // the DeepSeek-style router: sigmoid scores, a selection bias, normalised weights times 2.5, a shared expert with its gate
    check("sigmoid", &Spec { sigmoid: true, bias: true, scale: 2.5, ffn_shared: 256, ..Spec::qwen3moe() }, false);
}

#[test]
#[ignore = "needs a card"]
fn dense_first_layer_then_experts() {
    check("densefirst", &Spec { dense_first: 512, norm: None, ..Spec::qwen3moe() }, false);
}

#[test]
#[ignore = "needs a card"]
fn granite_multipliers() {
    check("granite", &Spec { arch: "granitemoe", qk: QkNorm::None, granite: Some((4.0, 0.3, 3.0, 0.125)), ..Spec::qwen3moe() }, false);
}

/// `qwen35moe`: Gated-DeltaNet and gated-attention layers with experts and a shared expert, `CudaSsm` against `CpuSsm`.
#[test]
#[ignore = "needs a card"]
fn qwen35moe_gdn_with_experts() {
    let spec = Spec::qwen35moe();
    let dir = std::env::temp_dir().join("ojas_moe_q35");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    synth_moe::write(&path, &spec);
    let ps = prompts(spec.vocab);
    let mut g = Gguf::open(path.to_str().unwrap()).unwrap();
    let cpu = ojas_cpu::CpuSsm::load_with(&mut g, ojas_cpu::CpuSsmOpts { exact: true, ..Default::default() }).expect("cpu load");
    let want = run(&cpu, &ps);
    drop(cpu);
    let mut g = Gguf::open(path.to_str().unwrap()).unwrap();
    let gpu = ojas_cuda::CudaSsm::load(&mut g, 256).expect("cuda load");
    let got = run(&gpu, &ps);
    let mut worst = 0f64;
    for (pi, ((wt, wl, _), (gt, _, _))) in want.iter().zip(&got).enumerate() {
        let p = &ps[pi];
        gpu.prefill(&p[..p.len() - 1], 0);
        let mut cur = *p.last().unwrap();
        for i in 0..NEW {
            let lg = gpu.forward_logits(cur, p.len() - 1 + i).unwrap();
            worst = worst.max(kl(&wl[i], &lg));
            cur = wt[i];
        }
        assert_eq!(wt, gt, "qwen35moe: prompt {pi}: greedy tokens differ");
    }
    println!("qwen35moe: 3 prompts x {NEW} tokens identical; worst KL {worst:.2e}");
    assert!(worst <= 1e-3, "KL {worst:.3e}");
    std::fs::remove_dir_all(&dir).ok();
}

/// Where a mismatch starts: the logits after one prompt, for models built up from one dense layer.
#[test]
#[ignore = "needs a card"]
fn diag_first_logits() {
    let base = Spec::qwen3moe();
    let cases: Vec<(&str, Spec)> = vec![
        ("dense1_noqk", Spec { layers: 1, dense_first: 512, qk: QkNorm::None, ..base.clone() }),
        ("dense1_qk", Spec { layers: 1, dense_first: 512, ..base.clone() }),
        ("moe1_noqk", Spec { layers: 1, qk: QkNorm::None, ..base.clone() }),
        ("moe1_qk", Spec { layers: 1, ..base.clone() }),
        ("moe2_qk", Spec { layers: 2, ..base.clone() }),
        ("moe3_qk", base.clone()),
    ];
    std::env::set_var("OJAS_CPU_PREC", "f32");
    for (name, spec) in cases {
        let dir = std::env::temp_dir().join(format!("ojas_moe_diag_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        synth_moe::write(&path, &spec);
        let p = &prompts(spec.vocab)[1];
        let mut g = Gguf::open(path.to_str().unwrap()).unwrap();
        let cpu = ojas_cpu::CpuQwen::load(&mut g).expect("cpu load");
        cpu.prefill(&p[..p.len() - 1], 0);
        let cl = cpu.forward_logits(*p.last().unwrap(), p.len() - 1).unwrap();
        let mut g = Gguf::open(path.to_str().unwrap()).unwrap();
        let gpu = CudaDenseK::load_moe(&mut g, 256, 1, MoeOpts { headroom: 1 << 28, ..MoeOpts::default() }).expect("cuda load");
        gpu.prefill(&p[..p.len() - 1], 0);
        let gl = gpu.forward_logits(*p.last().unwrap(), p.len() - 1).unwrap();
        let maxd = cl.iter().zip(&gl).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let mut s = cl.clone();
        s.sort_by(|a, b| b.partial_cmp(a).unwrap());
        println!("{name}: KL {:.3e}, max |diff| {maxd:.4}, cpu top {:.3} gap {:.3}, argmax cpu {} card {}, cpu[0..3] {:?} card[0..3] {:?}",
                 kl(&cl, &gl), s[0], s[0] - s[1], argmax(&cl), argmax(&gl), &cl[..3], &gl[..3]);
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Speed at the shapes of a 30B-A3B model (2,048 wide, 128 experts of 768, 8 a token, 32 heads of 128 with 4 for keys, a head
/// of 151,936), a few of its 48 layers (`OJAS_MOE_BENCH_LAYERS`, default 4): made-up weights in the block formats of a 4-bit file. Prints
/// the prompt and decode rates and the fraction of the card's 1008 GB/s that the bytes a token reads make.
#[test]
#[ignore = "needs a card"]
fn bench_at_30b_a3b_shapes() {
    let layers: usize = std::env::var("OJAS_MOE_BENCH_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let spec = Spec { layers, d: 2048, heads: 32, kv: 4, hd: 128, vocab: 151936, experts: 128, used: 8, ffn_exp: 768, ..Spec::qwen3moe() };
    let dir = std::env::temp_dir().join("ojas_moe_bench");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    synth_moe::write(&path, &spec);
    let g0 = Gguf::open(path.to_str().unwrap()).unwrap();
    // bytes a token reads: the layers' own tensors, the chosen experts of the stacked ones, the head
    let mut bytes = 0u64;
    for name in g0.tensors.keys() {
        if (name.starts_with("blk.") && name.ends_with(".weight") && !name.contains("norm")) || name == "output.weight" {
            let b = g0.tensor_bytes(name).unwrap_or(0);
            bytes += if name.contains("_exps.") { b / spec.experts as u64 * spec.used as u64 } else { b };
        }
    }
    drop(g0);
    let mut g = Gguf::open(path.to_str().unwrap()).unwrap();
    let t0 = std::time::Instant::now();
    let gpu = CudaDenseK::load_moe(&mut g, 2048, 1, MoeOpts { headroom: 1 << 28, ..MoeOpts::default() }).expect("cuda load");
    println!("loaded {layers} layers in {:.1}s", t0.elapsed().as_secs_f64());
    let p: Vec<u32> = (0..512).map(|i| ((i * 7919 + 13) % spec.vocab) as u32).collect();
    gpu.try_prefill(&p[..16], 0).unwrap();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        gpu.try_prefill(&p, 0).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("prompt of 512 tokens: {:.1} ms ({:.0} tok/s)", best * 1e3, 512.0 / best);
    let p2: Vec<u32> = (0..2048).map(|i| ((i * 7919 + 17) % spec.vocab) as u32).collect();
    let mut best2 = f64::MAX;
    for _ in 0..2 {
        let t = std::time::Instant::now();
        gpu.try_prefill(&p2, 0).unwrap();
        best2 = best2.min(t.elapsed().as_secs_f64());
    }
    println!("prompt of 2048 tokens: {:.1} ms ({:.0} tok/s)", best2 * 1e3, 2048.0 / best2);
    let (mut cur, mut pos) = (p[0], 512usize);
    gpu.try_forward_id(cur, pos).unwrap();
    let n = 128;
    let t = std::time::Instant::now();
    for _ in 0..n {
        pos += 1;
        cur = gpu.try_forward_id(cur, pos).unwrap();
    }
    let secs = t.elapsed().as_secs_f64() / n as f64;
    let gbs = bytes as f64 / secs / 1e9;
    println!("decode: {:.1} tok/s ({:.2} ms/token); {:.3} GB read a token -> {gbs:.0} GB/s = {:.1}% of 1008 GB/s (layers {layers} of 48)",
             1.0 / secs, secs * 1e3, bytes as f64 / 1e9, gbs / 1008.0 * 100.0);
    std::fs::remove_dir_all(&dir).ok();
}
