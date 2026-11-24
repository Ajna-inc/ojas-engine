//! Text embeddings on CUDA against values no GPU produced, pass or fail.
//!
//! ```text
//! cargo run --release -p ojas-cuda --example embed_gate -- <model.gguf> [reference.jsonl] [min cosine]
//! ```
//!
//! A bidirectional encoder (`CudaBert::embed_text`) is compared with the reference
//! model's sentence embeddings: `scripts/embedding_reference.py` writes the file, one
//! `{"prompt_name", "ids", "embedding"}` per line, computed on the CPU in float32. Each
//! prompt's texts go through in packed passes, as the server sends them, and again one
//! text per pass, which must give the same vectors.
//!
//! A causal decoder read at its last token (`CudaSsm::last_hidden`) is compared with
//! the CPU oracle's post-norm hidden state of the same row (`CpuSsm`, exact F16
//! weights and f32 activations). It needs no reference file: without one the ids are
//! generated, the longest past one prefill chunk. With one, its ids are used and its
//! embeddings are reported beside the oracle's. Each input is embedded twice with
//! others in between, which must not change it.
//!
//! The floor is cosine 0.999 unless given, the one `ojas-models/tests/embedding_parity.rs`
//! holds Metal to. The measured cosines and the largest element difference between
//! unit vectors are printed either way.

use anyhow::{ensure, Context, Result};
use ojas_core::Model;
use ojas_cpu::cpu_ssm::{CpuSsm, CpuSsmOpts, TraceCfg};
use ojas_cuda::{CudaBert, CudaSsm};
use ojas_formats::gguf::Gguf;

/// Tokens a packed pass holds, as `ojas serve` packs them.
const PASS_TOKENS: usize = 8192;

/// Inputs the CPU oracle is run on, and the longest of them in tokens: it takes
/// seconds per row.
const ORACLE_CASES: usize = 6;
const ORACLE_TOKENS: usize = 512;

struct Case {
    group: String,
    ids: Vec<u32>,
    embedding: Vec<f32>,
}

fn cases(file: &str) -> Result<Vec<Case>> {
    let text = std::fs::read_to_string(file).with_context(|| format!("reading {file}"))?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let j: serde_json::Value = serde_json::from_str(l).context("a reference line is not JSON")?;
        let nums = |k: &str| -> Result<Vec<f64>> {
            j[k].as_array().with_context(|| format!("a reference line has no {k}"))?
                .iter().map(|v| v.as_f64().context("not a number")).collect()
        };
        Ok(Case {
            group: j["prompt_name"].as_str().unwrap_or("").to_string(),
            ids: nums("ids")?.into_iter().map(|v| v as u32).collect(),
            embedding: nums("embedding")?.into_iter().map(|v| v as f32).collect(),
        })
    }).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt()).max(1e-30)
}

/// The largest element difference between `a` and `b`, each scaled to unit length.
fn unit_diff(a: &[f32], b: &[f32]) -> f64 {
    let norm = |x: &[f32]| x.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt().max(1e-30);
    let (na, nb) = (norm(a), norm(b));
    a.iter().zip(b).map(|(&p, &q)| (p as f64 / na - q as f64 / nb).abs()).fold(0.0, f64::max)
}

/// The lowest cosine and the largest unit-vector difference over pairs of vectors.
fn worst<'a>(pairs: impl Iterator<Item = (&'a [f32], &'a [f32])>) -> (f64, f64) {
    pairs.fold((f64::MAX, 0.0), |(c, d), (a, b)| (c.min(cosine(a, b)), d.max(unit_diff(a, b))))
}

fn encoder(path: &str, cases: &[Case], floor: f64) -> Result<bool> {
    ensure!(!cases.is_empty(), "a bidirectional encoder has no CPU oracle here: pass the reference file scripts/embedding_reference.py writes");
    let mut g = Gguf::open(path)?;
    let enc = CudaBert::load(0, &mut g)?;
    println!("bidirectional encoder: width {} -> {}, {:?} pooling, {} positions", enc.width(), enc.embedding_width(), enc.pooling(), enc.max_positions());
    let mut names: Vec<&str> = cases.iter().map(|c| c.group.as_str()).collect();
    names.dedup();
    let mut ok = true;
    for name in names {
        let group: Vec<&Case> = cases.iter().filter(|c| c.group == name && c.ids.len() <= enc.max_positions()).collect();
        let seqs: Vec<Vec<u32>> = group.iter().map(|c| c.ids.clone()).collect();
        ensure!(group.iter().all(|c| c.embedding.len() == enc.embedding_width()),
            "the reference vectors are not {} wide: the file is for another model", enc.embedding_width());
        let mut packed = Vec::with_capacity(seqs.len());
        let mut from = 0usize;
        while from < seqs.len() {
            let (mut to, mut used) = (from + 1, seqs[from].len());
            while to < seqs.len() && used + seqs[to].len() <= PASS_TOKENS {
                used += seqs[to].len();
                to += 1;
            }
            packed.extend(enc.embed_text(&seqs[from..to])?);
            from = to;
        }
        let (cos, diff) = worst(packed.iter().zip(&group).map(|(v, c)| (v.as_slice(), c.embedding.as_slice())));
        let mut alone = Vec::with_capacity(seqs.len());
        for s in &seqs { alone.extend(enc.embed_text(std::slice::from_ref(s))?); }
        let (same, same_diff) = worst(packed.iter().zip(&alone).map(|(a, b)| (a.as_slice(), b.as_slice())));
        let longest = seqs.iter().map(Vec::len).max().unwrap_or(0);
        println!("{name:?}: {} texts, longest {longest} tokens | against the reference: cosine min {cos:.7}, unit difference max {diff:.2e} \
                  | packed against alone: cosine min {same:.7}, unit difference max {same_diff:.2e}", seqs.len());
        ok &= cos >= floor && same >= 0.99999;
    }
    Ok(ok)
}

/// `n` ids below `vocab`, the same every run.
fn generated(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..n).map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) % vocab as u64) as u32
    }).collect()
}

fn decoder(path: &str, cases: &[Case], floor: f64) -> Result<bool> {
    let mut g = Gguf::open(path)?;
    let cpu = CpuSsm::load_with(&mut g, CpuSsmOpts { exact: true, layers: None })?;
    let picked: Vec<&Case> = cases.iter().filter(|c| c.ids.len() <= ORACLE_TOKENS).take(ORACLE_CASES).collect();
    let seqs: Vec<Vec<u32>> = if picked.is_empty() {
        [(6usize, 1u64), (48, 2), (300, 3)].into_iter().map(|(n, seed)| generated(n, cpu.vocab(), seed)).collect()
    } else {
        picked.iter().map(|c| c.ids.clone()).collect()
    };
    let mut want = Vec::with_capacity(seqs.len());
    for s in &seqs {
        cpu.trace_start(TraceCfg { hidden: true, logits: false, rows: Some(s.len() - 1..s.len()) });
        cpu.prefill(s, 0);
        let row = cpu.trace_take().pop().context("the oracle traced no row")?;
        ensure!(row.hidden.len() == cpu.n_layers() + 2, "the oracle's trace has no post-norm row");
        want.push(row.hidden.into_iter().next_back().expect("checked above"));
    }
    drop(cpu);

    let mut g = Gguf::open(path)?;
    let context = seqs.iter().map(Vec::len).max().unwrap_or(1);
    let cuda = CudaSsm::load(&mut g, context)?;
    println!("causal decoder read at its last token: width {}, gemm {:?}", cuda.hidden_dim(), cuda.opts().gemm);
    let first: Vec<Vec<f32>> = seqs.iter().map(|s| cuda.last_hidden(s)).collect::<Result<_>>()?;
    let again: Vec<Vec<f32>> = seqs.iter().map(|s| cuda.last_hidden(s)).collect::<Result<_>>()?;
    let mut ok = true;
    for (i, s) in seqs.iter().enumerate() {
        let (cos, diff) = (cosine(&first[i], &want[i]), unit_diff(&first[i], &want[i]));
        let reference = picked.get(i).filter(|c| c.embedding.len() == first[i].len())
            .map_or(String::new(), |c| format!(" | against the reference file: cosine {:.7}", cosine(&first[i], &c.embedding)));
        println!("{} tokens | against the CPU oracle: cosine {cos:.7}, unit difference max {diff:.2e}{reference}", s.len());
        ok &= cos >= floor;
    }
    let (same, same_diff) = worst(first.iter().zip(&again).map(|(a, b)| (a.as_slice(), b.as_slice())));
    println!("each input embedded twice: cosine min {same:.7}, unit difference max {same_diff:.2e}");
    Ok(ok && same >= 0.99999)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 2, "usage: embed_gate <model.gguf> [reference.jsonl] [min cosine]");
    let cases = match a.get(2) {
        Some(file) => cases(file)?,
        None => Vec::new(),
    };
    let floor: f64 = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0.999);
    let ok = if ojas_cuda::bert::is_text_encoder(&Gguf::open(&a[1])?) { encoder(&a[1], &cases, floor)? } else { decoder(&a[1], &cases, floor)? };
    println!("{} (cosine floor {floor})", if ok { "PASS" } else { "FAIL" });
    if !ok { std::process::exit(1); }
    Ok(())
}
