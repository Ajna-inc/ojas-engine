//! The Qwen4 runner (`ojas_cuda::qwen4_run`) on the real file: the n-gram layer against the plain arithmetic in f64 (and its
//! hash against a plain port of the reference's), a few layers with the same bits resident and streamed, as a prompt and
//! token by token, then the whole model streamed from the file against a reference's next token.
//! GPU-only and `--ignored`; `OJAS_Q4_GGUF` is the file's first part. Each test that loads 8 GB or more runs as its own unit, see
//! `docs/plans/WP38-qwen4-runner.md`.
//!   `OJAS_Q4_LAYERS` ("0,1,2,3") the layers of `layers_agree`; `OJAS_Q4_NRES` (layers) of `first_layers_speed`;
//!   `OJAS_Q4_PROMPT` ("1,2,3") the prompt of `whole_model_streamed`, `OJAS_Q4_EXPECT` the reference's next token(s), `OJAS_Q4_GEN` how many to make.
use ojas_cuda::qwen4_run::{iq4_nl, PleCfg, Qwen4Cfg, Qwen4Opts, Qwen4Run, Residency, PLE_TABLE};
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;

const D: usize = 2048;
const S: usize = 4;
const EPS: f64 = 9.999999974752427e-07f32 as f64;

fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }
fn gpu() -> CudaGpu { CudaGpu::new(0).expect("a CUDA box") }
fn ids(var: &str, default: &str) -> Vec<usize> { std::env::var(var).unwrap_or(default.into()).split(',').map(|v| v.trim().parse().unwrap()).collect() }

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }
}

fn f32s(g: &mut Gguf, name: &str) -> Vec<f64> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 0, "{name}");
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
}

fn bf16s(g: &mut Gguf, name: &str) -> Vec<f64> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 30, "{name}");
    b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16) as f64).collect()
}

/// The reference's way to the table rows, ported plainly (one function, every step of the arithmetic where it is read).
fn rows_plain(c: &PleCfg, seq: &[u32], i: usize) -> Vec<u32> {
    let eos = c.eos as i64;
    let mut ctx = vec![0i64; c.ngram];
    ctx[0] = seq[i] as i64;
    let mut cut = false;
    for s in 1..c.ngram {
        let t: i64 = if cut || i < s { -1 } else { seq[i - s] as i64 };
        cut = cut || t < 0 || t == eos;
        ctx[s] = if cut { eos } else { t };
    }
    let mut idx = vec![0u32; c.heads()];
    for n in 2..=c.ngram {
        let mut mixed = (ctx[0] as u64).wrapping_mul(c.mult[0]);
        for j in 1..n { mixed ^= (ctx[j] as u64).wrapping_mul(c.mult[j]); }
        for gi in 0..c.per_gram {
            let h = (n - 2) * c.per_gram + gi;
            idx[h] = (mixed % c.sizes[h] + c.offsets[h]) as u32;
        }
    }
    idx
}

#[test]
#[ignore]
fn the_hash_is_the_references() {
    let g = open();
    let cfg = Qwen4Cfg::from_gguf(&g).unwrap();
    let c = cfg.ple.expect("a model with an n-gram layer");
    let mut r = rng(7);
    // streams of ids with end-of-sequence tokens in them, and short ones
    for trial in 0..200 {
        let n = 1 + (trial % 9);
        let seq: Vec<u32> = (0..n).map(|_| if r() > 0.6 { c.eos } else { ((r() * 0.5 + 0.5) * 248000.0) as u32 }).collect();
        for i in 0..n {
            assert_eq!(c.rows(seq[i], i, &seq[..i]), rows_plain(&c, &seq, i), "{seq:?} at {i}");
        }
    }
    println!("heads {} offsets {:?}", c.heads(), &c.offsets[..3]);
}

/// The n-gram layer in f64 over `res` (`[row][4 * 2048]`), the rows `emb` (`[row][2048]`), from an empty history.
fn ple_cpu(g: &mut Gguf, l: usize, emb: &[f32], res: &[f32], rows: usize) -> Vec<f64> {
    let p = |s: &str| format!("blk.{l}.{s}");
    let (wk, wv) = (bf16s(g, &p("ple_key.weight")), bf16s(g, &p("ple_value.weight")));
    let (nk, nq, nc) = (f32s(g, &p("ple_norm_key.weight")), f32s(g, &p("ple_norm_query.weight")), f32s(g, &p("ple_norm_conv.weight")));
    let (_, ty, cw) = g.read_tensor_raw(&p("ple_conv1d.weight")).unwrap();
    assert_eq!(ty, 1);
    let cw: Vec<f64> = cw.chunks_exact(2).map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f64()).collect();
    let w = S * D;
    let mv = |m: &[f64], x: &[f32], n: usize| -> Vec<f64> { (0..n).map(|j| m[j * D..(j + 1) * D].iter().zip(x).map(|(a, b)| a * *b as f64).sum()).collect() };
    let norm = |x: &[f64], gain: &[f64]| -> Vec<f64> {
        let mut o = vec![0f64; w];
        for c in 0..S {
            let ss = x[c * D..(c + 1) * D].iter().map(|v| v * v).sum::<f64>() / D as f64;
            let inv = 1.0 / (ss + EPS).sqrt();
            for i in 0..D { o[c * D + i] = x[c * D + i] * inv * gain[c * D + i]; }
        }
        o
    };
    let mut gated = vec![vec![0f64; w]; rows];
    let mut normed = vec![vec![0f64; w]; rows];
    for t in 0..rows {
        let key = mv(&wk, &emb[t * D..(t + 1) * D], w);
        let value = mv(&wv, &emb[t * D..(t + 1) * D], D);
        let q: Vec<f64> = res[t * w..(t + 1) * w].iter().map(|v| *v as f64).collect();
        let (kn, qn) = (norm(&key, &nk), norm(&q, &nq));
        for c in 0..S {
            let s = (0..D).map(|i| kn[c * D + i] * qn[c * D + i]).sum::<f64>() / (D as f64).sqrt();
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let gate = 1.0 / (1.0 + (-(sgn * s.abs().max(1e-6).sqrt())).exp());
            for i in 0..D { gated[t][c * D + i] = value[i] * gate; }
        }
        normed[t] = norm(&gated[t], &nc);
    }
    let mut out = Vec::with_capacity(rows * w);
    for t in 0..rows {
        for c in 0..w {
            let mut acc = 0f64;
            for k in 0..4 {
                let back = (3 - k) * 3;
                if t >= back { acc += cw[c * 4 + k] * normed[t - back][c]; }
            }
            out.push(res[t * w + c] as f64 + gated[t][c] + acc / (1.0 + (-acc).exp()));
        }
    }
    out
}

#[test]
#[ignore]
fn ple_matches_the_cpu() {
    let mut g = open();
    let cfg = Qwen4Cfg::from_gguf(&g).unwrap();
    let pc = cfg.ple.clone().unwrap();
    let l = pc.layer;
    let mut r = rng(11);
    // 13 rows in two steps (5, then 8): the second takes the first's last rows from the kept history
    let tokens: Vec<u32> = (0..13).map(|i| if i == 6 { pc.eos } else { 1000 + (r().abs() * 200000.0) as u32 }).collect();
    let res: Vec<f32> = (0..13 * S * D).map(|i| (1.0 + (i / D % S) as f32) * r()).collect();
    // the table's values, read here with the plain hash
    let (part, off, _, ty) = g.tensor_meta(PLE_TABLE).unwrap();
    assert_eq!(ty, 20);
    let mut emb = Vec::new();
    for i in 0..tokens.len() {
        for row in rows_plain(&pc, &tokens, i) {
            let mut b = vec![0u8; pc.head_dim / 32 * 18];
            g.read_at(part, off + row as u64 * b.len() as u64, &mut b).unwrap();
            emb.extend(iq4_nl(&b));
        }
    }
    let want = ple_cpu(&mut g, l, &emb, &res, 13);
    let run_g = open();
    let mut run = Qwen4Run::load(gpu(), run_g, Qwen4Opts { residency: Residency::Streamed, layers: Some(vec![l]), context: 256, ..Default::default() }).unwrap();
    let (a, ea) = run.test_ple(&tokens[..5], &res[..5 * S * D]).unwrap();
    let (b, eb) = run.test_ple(&tokens[5..], &res[5 * S * D..]).unwrap();
    let got: Vec<f32> = a.into_iter().chain(b).collect();
    let gemb: Vec<f32> = ea.into_iter().chain(eb).collect();
    assert_eq!(gemb, emb, "the rows the runner reads");
    let (mut e, mut n) = (0f64, 0f64);
    for (x, y) in got.iter().zip(&want) { e += (*x as f64 - y).powi(2); n += y * y; }
    let rel = (e / n).sqrt();
    println!("n-gram layer, 13 rows in two steps: relative error {rel:.2e}");
    assert!(rel < 2e-4, "{rel}");
    // a row far from the start of the sequence took the history: with none it would differ
    let late: f64 = (12 * S * D..13 * S * D).map(|i| (got[i] as f64 - want[i]).abs()).fold(0.0, f64::max);
    println!("last row, largest difference {late:.2e}");
}

fn prompt_ids(n: usize, seed: u64) -> Vec<u32> { let mut r = rng(seed); (0..n).map(|_| 100 + (r().abs() * 100000.0) as u32).collect() }

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

#[test]
#[ignore]
fn layers_agree() {
    let layers = ids("OJAS_Q4_LAYERS", "0,1,2,3");
    let prompt = prompt_ids(21, 5);
    let run = |res: Residency, whole: bool| -> (u32, Vec<f32>, usize) {
        let mut m = Qwen4Run::load(gpu(), open(), Qwen4Opts { residency: res, layers: Some(layers.clone()), context: 256, ..Default::default() }).unwrap();
        let t = if whole { m.forward(&prompt).unwrap() } else { let mut t = 0; for p in &prompt { t = m.forward(&[*p]).unwrap(); } t };
        (t, m.last_logits().unwrap(), m.last_loaded)
    };
    let a = run(Residency::Resident, true);
    assert!(a.1.iter().all(|v| v.is_finite()), "logits");
    let spread = a.1.iter().cloned().fold(f32::MIN, f32::max) - a.1.iter().cloned().fold(f32::MAX, f32::min);
    println!("layers {layers:?}: next token {} logits spread {spread:.2}", a.0);
    let b = run(Residency::Streamed, true);
    println!("streamed read {} MB onto the card", b.2 >> 20);
    assert_eq!(a.0, b.0);
    assert_eq!(bits(&a.1), bits(&b.1), "streamed and resident: the same bits");
    let c = run(Residency::Resident, false);
    assert_eq!(a.0, c.0);
    assert_eq!(bits(&a.1), bits(&c.1), "21 rows together (two chunks) and one by one: the same bits");
}

#[test]
#[ignore]
fn first_layers_speed() {
    let n: usize = std::env::var("OJAS_Q4_NRES").unwrap_or("20".into()).parse().unwrap();
    // `OJAS_Q4_NO_PLE=1`: without the second layer (the n-gram rows come from the disk here: a random read each)
    let skip = std::env::var("OJAS_Q4_NO_PLE").is_ok();
    let layers: Vec<usize> = (0..n + skip as usize).filter(|l| !(skip && *l == 1)).collect();
    let mut m = Qwen4Run::load(gpu(), open(), Qwen4Opts { layers: Some(layers), context: 1024, ..Default::default() }).unwrap();
    println!("{n} layers resident: {:.2} GiB of weights on the card", m.resident_bytes() as f64 / (1u64 << 30) as f64);
    let prompt = prompt_ids(16, 3);
    let t0 = std::time::Instant::now();
    let mut t = m.forward(&prompt).unwrap();
    println!("prompt of 16: {:.1} ms, next {t}", t0.elapsed().as_secs_f64() * 1e3);
    assert!(m.last_logits().unwrap().iter().all(|v| v.is_finite()));
    let steps = 20;
    let (t0, mut gather, mut total) = (std::time::Instant::now(), 0.0, 0.0);
    for _ in 0..steps { t = m.forward(&[t]).unwrap(); gather += m.last_gather_ms; total += m.last_gather_total_ms; }
    println!("n-gram rows, read ahead by a thread from the start of the step: the reads took {:.2} ms a step, the step waited {:.2} ms for them", total / steps as f64, gather / steps as f64);
    let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
    println!("{n} layers, one token: {ms:.2} ms a step, of which {:.2} ms reading the embedding and n-gram rows from the file ({:.1} ms for 40 layers by scaling the rest)", gather / steps as f64, (ms - gather / steps as f64) * 40.0 / n as f64);
}

#[test]
#[ignore]
fn whole_model_streamed() {
    let prompt: Vec<u32> = std::env::var("OJAS_Q4_PROMPT").expect("OJAS_Q4_PROMPT").split(',').map(|v| v.trim().parse().unwrap()).collect();
    let n: usize = std::env::var("OJAS_Q4_GEN").unwrap_or("1".into()).parse().unwrap();
    let mut m = Qwen4Run::load(gpu(), open(), Qwen4Opts { residency: Residency::Streamed, context: 512, ..Default::default() }).unwrap();
    let t0 = std::time::Instant::now();
    let mut next = m.forward(&prompt).unwrap();
    println!("prompt of {} read through 40 layers in {:.1} s ({} MB of weights onto the card)", prompt.len(), t0.elapsed().as_secs_f64(), m.last_loaded >> 20);
    let lg = m.last_logits().unwrap();
    let mut top: Vec<(usize, f32)> = lg.iter().cloned().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("top of the first logits: {:?}", &top[..8]);
    let mut out = vec![next];
    for _ in 1..n { next = m.forward(&[next]).unwrap(); out.push(next); }
    println!("TOKENS {out:?}");
    if let Ok(e) = std::env::var("OJAS_Q4_EXPECT") {
        let want: Vec<u32> = e.split(',').map(|v| v.trim().parse().unwrap()).collect();
        assert_eq!(&out[..want.len().min(out.len())], &want[..want.len().min(out.len())], "the reference's tokens");
    }
}

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// KL(p || q) in nats, and whether the top token is the same.
fn kl(p: &[f32], q: &[f32]) -> (f64, bool) {
    let (a, b) = (softmax(p), softmax(q));
    let k = a.iter().zip(&b).map(|(x, y)| if *x > 1e-12 { x * (x / y.max(1e-300)).ln() } else { 0.0 }).sum();
    let top = |v: &[f32]| v.iter().cloned().enumerate().fold((0, f32::MIN), |m, (i, x)| if x > m.1 { (i, x) } else { m }).0;
    (k, top(p) == top(q))
}

use ojas_cuda::qwen4_run::prompt::PromptOpts;

/// The many-row prompt path on a few layers against the sixteen-row path: the same model, rounded differently.
#[test]
#[ignore]
fn prompt_path_wiring() {
    let layers = ids("OJAS_Q4_LAYERS", "0,1,2,3");
    let n: usize = std::env::var("OJAS_Q4_PROMPT_LEN").unwrap_or("70".into()).parse().unwrap();
    let prompt: Vec<u32> = match std::env::var("OJAS_Q4_PROMPT") { Ok(v) => v.split(',').map(|t| t.trim().parse().unwrap()).collect(), Err(_) => prompt_ids(n, 9) };
    let n = prompt.len();
    let mk = || Qwen4Run::load(gpu(), open(), Qwen4Opts { residency: Residency::Streamed, layers: Some(layers.clone()), context: 2048, ..Default::default() }).unwrap();
    let mut a = mk();
    let ta = a.forward(&prompt).unwrap();
    let la = a.last_logits().unwrap();
    let mut b = mk();
    let tb = b.forward_prompt(&prompt, PromptOpts::default()).unwrap();
    let lb = b.last_logits().unwrap();
    let (k, same) = kl(&la, &lb);
    println!("layers {layers:?}, {n} rows: 16-row path token {ta}, prompt path token {tb}; KL {k:.2e}, same top token {same}");
    // the states after the prompt serve decoding: a token on from each
    let na = a.forward(&[ta]).unwrap();
    let la2 = a.last_logits().unwrap();
    let nb = b.forward(&[ta]).unwrap();
    let lb2 = b.last_logits().unwrap();
    let (k2, same2) = kl(&la2, &lb2);
    println!("one token on: {na} and {nb}; KL {k2:.2e}, same top token {same2}");
    assert!(k < 5e-2 && k2 < 5e-2, "the prompt path is far from the exact one");
}

/// A long prompt (`OJAS_Q4_LONG`: a file of token ids, comma separated) over the whole model: the experts' prompt path against the exact
/// experts in the same many-row kernels, and both against the sixteen-row path.
#[test]
#[ignore]
fn prompt_quality() {
    let ids: Vec<u32> = std::fs::read_to_string(std::env::var("OJAS_Q4_LONG").expect("OJAS_Q4_LONG")).unwrap()
        .trim().trim_matches(|c| c == '[' || c == ']').split(',').map(|v| v.trim().parse().unwrap()).collect();
    let n: usize = std::env::var("OJAS_Q4_LONG_LEN").map(|v| v.parse().unwrap()).unwrap_or(ids.len());
    let prompt = &ids[..n.min(ids.len())];
    assert!(prompt.len() >= 1024, "{} tokens: the expert prompt path starts at 1,024 rows", prompt.len());
    let mut m = Qwen4Run::load(gpu(), open(), Qwen4Opts { residency: Residency::Streamed, context: prompt.len().next_multiple_of(64) + 64, ..Default::default() }).unwrap();
    let t0 = std::time::Instant::now();
    // the sixteen-row path as a third reading, when asked for (it is the slowest)
    let (tc, lc) = if std::env::var("OJAS_Q4_LONG_BASE").is_ok_and(|v| v == "1") {
        m.reset().unwrap();
        let tc = m.forward(prompt).unwrap();
        println!("{} tokens, sixteen rows at a time: next {tc}, {:.0} s", prompt.len(), t0.elapsed().as_secs_f64());
        (Some(tc), Some(m.last_logits().unwrap()))
    } else { (None, None) };
    let mut out = vec![];
    for (name, exact) in [("exact experts in the many-row kernels", true), ("expert prompt path", false)] {
        m.reset().unwrap();
        let t0 = std::time::Instant::now();
        let t = m.forward_prompt(prompt, PromptOpts { exact_experts: exact }).unwrap();
        let l = m.last_logits().unwrap();
        println!("{name}: next {t}, {:.0} s", t0.elapsed().as_secs_f64());
        if let Some(lc) = &lc {
            let (k, same) = kl(lc, &l);
            println!("   against the sixteen-row path (next {}): same top token {same}, KL {k:.3e}", tc.unwrap());
        }
        out.push(l);
    }
    let (k, same) = kl(&out[0], &out[1]);
    println!("expert prompt path against exact experts, both in the many-row kernels: KL {k:.3e}, same top token {same}");
}

/// Where the many-row reading of a prompt (`OJAS_Q4_LONG`, its first `OJAS_Q4_LONG_LEN` tokens) parts from the sixteen-row one: after every
/// layer the rows' streams, how far they are apart relative to their size: the middle row, the farthest, and how many are over 1e-3.
/// `OJAS_Q4_NL`: how many layers (40).
#[test]
#[ignore]
fn readings_by_layer() {
    let ids: Vec<u32> = std::fs::read_to_string(std::env::var("OJAS_Q4_LONG").expect("OJAS_Q4_LONG")).unwrap()
        .trim().trim_matches(|c| c == '[' || c == ']').split(',').map(|v| v.trim().parse().unwrap()).collect();
    let n: usize = std::env::var("OJAS_Q4_LONG_LEN").map_or(ids.len(), |v| v.parse().unwrap());
    let nl: usize = std::env::var("OJAS_Q4_NL").map_or(40, |v| v.parse().unwrap());
    let prompt = &ids[..n.min(ids.len())];
    let mut m = Qwen4Run::load(gpu(), open(), Qwen4Opts { layers: Some((0..nl).collect()), context: 2048, headroom: 1 << 30, ..Default::default() }).unwrap();
    let mut taps = Vec::new();
    let mut logits = Vec::new();
    for many in [false, true] {
        m.reset().unwrap();
        m.tap = Some(Vec::new());
        if many { m.forward_prompt(prompt, PromptOpts::default()).unwrap(); } else { m.forward(prompt).unwrap(); }
        taps.push(m.tap.take().unwrap());
        logits.push(m.last_logits().unwrap());
    }
    let mut over = vec![false; prompt.len()];
    for l in 0..nl {
        let mut d: Vec<(f64, usize)> = (0..prompt.len()).map(|r| {
            let (a, b) = (&taps[0][l][r * S * D..(r + 1) * S * D], &taps[1][l][r * S * D..(r + 1) * S * D]);
            let (e, n) = a.iter().zip(b).fold((0f64, 0f64), |(e, n), (x, y)| (e + (*x as f64 - *y as f64).powi(2), n + (*x as f64).powi(2)));
            ((e / n).sqrt(), r)
        }).collect();
        let new: Vec<String> = d.iter().filter(|(e, r)| *e > 1e-3 && !over[*r]).take(8).map(|(e, r)| format!("{r}:{e:.1e}")).collect();
        for (e, r) in &d { if *e > 1e-3 { over[*r] = true; } }
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        let last = d.iter().find(|x| x.1 == prompt.len() - 1).unwrap().0;
        println!("layer {l:2} {}: middle {:.2e}, nine tenths {:.2e}, farthest {:.2e} (row {}), last row {last:.2e}; over 1e-3: {}; new {}",
            if m.cfg.recurrent[l] { "delta" } else { "attn " }, d[d.len() / 2].0, d[d.len() * 9 / 10].0, d[d.len() - 1].0, d[d.len() - 1].1, d.iter().filter(|x| x.0 > 1e-3).count(), new.join(" "));
    }
    println!("KL {:?}", kl(&logits[0], &logits[1]));
}
