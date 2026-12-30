//! Where the many-row reading of a prompt and the sixteen-row reading part in their choice of experts.
//!
//! ```text
//! qwen4_route MODEL.gguf [--max TOKENS] [--exact] TEXT.txt...
//! ```
//! Each text (cut to `--max` tokens, default 4,000, without a template) is read by the sixteen-row path and by the many-row path with the
//! routing of every layer logged; prints per layer the rows whose chosen set differs, and how close the 8th and 9th scores were
//! in the rows that differ (relative to the largest score), and the KL of the last row's logits. `--exact`: the many-row path's experts
//! take the exact path. Run under the GPU lock.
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
    let (mut max, mut exact, mut drift, mut files) = (4000usize, false, false, Vec::new());
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match a.as_str() { "--max" => max = it.next().unwrap().parse()?, "--exact" => exact = true, "--drift" => drift = true, f => files.push(f.to_string()) }
    }
    let g = Gguf::open(&model)?;
    let bpe = Bpe::from_gguf(&g);
    let mut run = Qwen4Run::load(CudaGpu::new(0)?, g, Qwen4Opts { residency: Residency::Resident, context: (max + 64).next_multiple_of(64), headroom: (13 << 30) / 10, ..Default::default() })?;
    const K: usize = 8;
    for (fi, f) in files.iter().enumerate() {
        let drift = drift && fi == 0;
        let ids: Vec<u32> = bpe.encode(&std::fs::read_to_string(f)?).into_iter().map(|v| v as u32).take(max).collect();
        let mut got = Vec::new();
        let mut logits = Vec::new();
        let mut taps = Vec::new();
        // the sixteen-row reading, then the many-row one as it is, with f32 sums in the experts, and with the exact experts
        let variants: &[(&str, bool, bool)] = if exact { &[("16 rows", false, false), ("many", true, false)] } else { &[("16 rows", false, false), ("many", true, false), ("many acc32", true, false), ("many exact experts", true, true)] };
        for (vi, (name, many, ex)) in variants.iter().enumerate() {
            run.reset()?;
            run.route = Some(Vec::new());
            if drift && vi < 2 { run.tap = Some(Vec::new()); }
            std::env::set_var("OJAS_Q4_EXPERT_ACC32", if *name == "many acc32" { "1" } else { "0" });
            let t = std::time::Instant::now();
            if *many { run.forward_prompt(&ids, PromptOpts { exact_experts: *ex || exact })?; } else { run.forward(&ids)?; }
            println!("  {name}: {:.0} ms (with the routing logged)", t.elapsed().as_secs_f64() * 1e3);
            logits.push(run.last_logits()?);
            if drift && vi < 2 { taps.push(run.tap.take().unwrap()); }
            got.push(run.route.take().unwrap());
        }
        let n = ids.len();
        let e = got[0][0].1.len() / n;
        if drift {
            // relative distance of the streams after each layer: all rows, and the worst row
            let w = 4 * 2048;
            for (l, (a, b)) in taps[0].iter().zip(&taps[1]).enumerate() {
                let (mut tn, mut td, mut worst, mut wr) = (0f64, 0f64, 0f64, 0usize);
                let mut rels = Vec::new();
                for (r, (x, y)) in a.chunks(w).zip(b.chunks(w)).enumerate() {
                    let (mut rn, mut rd) = (0f64, 0f64);
                    for (u, v) in x.iter().zip(y) { rn += (*u as f64).powi(2); rd += ((*u - *v) as f64).powi(2); }
                    tn += rn; td += rd;
                    let rel = (rd / rn.max(1e-30)).sqrt();
                    rels.push(rel);
                    if rel > worst { worst = rel; wr = r; }
                }
                rels.sort_by(|x, y| x.partial_cmp(y).unwrap());
                println!("  drift layer {l:2}: all rows {:.2e}, row median {:.1e} 90% {:.1e} 99% {:.1e}, worst row {worst:.2e} (row {wr})", (td / tn).sqrt(), rels[rels.len() / 2], rels[rels.len() * 9 / 10], rels[rels.len() * 99 / 100]);
            }
        }
        for i in 1..variants.len() { for j in 1..variants.len() { if i != j { print!("  KL {} || {}: {:.2e}", variants[i].0, variants[j].0, kl(&logits[i], &logits[j])); } } }
        println!();
        println!("== {f}: {n} tokens; last-row KL against the sixteen-row reading: {}", variants.iter().enumerate().skip(1).map(|(i, v)| format!("{} {:.2e}", v.0, kl(&logits[0], &logits[i]))).collect::<Vec<_>>().join(", "));
        for vi in 1..variants.len() {
        println!("  -- {}", variants[vi].0);
        let (mut tot_rows, mut tot_set, mut tot_ord) = (0usize, 0usize, 0usize);
        let mut gaps: Vec<f64> = Vec::new();
        let mut first_layer = usize::MAX;
        for (l, (a, b)) in got[0].iter().zip(&got[vi]).enumerate() {
            let (mut set, mut ord, mut lay_gaps) = (0usize, 0usize, Vec::new());
            for r in 0..n {
                let (ia, ib) = (&a.0[r * K..(r + 1) * K], &b.0[r * K..(r + 1) * K]);
                let (mut sa, mut sb) = (ia.to_vec(), ib.to_vec());
                sa.sort(); sb.sort();
                if sa != sb {
                    set += 1;
                    // how near the border the scores were: gap between the 8th and 9th best in each path, over the largest score
                    let gap = |keys: &[f32]| { let mut v = keys.to_vec(); v.sort_by(|x, y| y.partial_cmp(x).unwrap()); ((v[K - 1] - v[K]).abs() / v[0].abs().max(1e-9)) as f64 };
                    lay_gaps.push(gap(&a.1[r * e..(r + 1) * e]).min(gap(&b.1[r * e..(r + 1) * e])));
                } else if ia != ib { ord += 1; }
            }
            if set > 0 && first_layer == usize::MAX { first_layer = l; }
            tot_rows += n; tot_set += set; tot_ord += ord; gaps.extend(&lay_gaps);
            if set > 0 || ord > 0 { println!("  layer {l:2}: {set} rows with another set, {ord} with the same set in another order; smallest gap of the set rows {:.1e}", lay_gaps.iter().cloned().fold(f64::MAX, f64::min)); }
        }
        gaps.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let q = |p: f64| gaps.get(((gaps.len() as f64 * p) as usize).min(gaps.len().saturating_sub(1))).copied().unwrap_or(0.0);
        println!("  total {tot_set} of {tot_rows} (row, layer) choices differ in set ({:.2e}), {tot_ord} in order only; first layer {first_layer}; gap quantiles of the differing: min {:.1e} median {:.1e} 90% {:.1e} max {:.1e}",
            tot_set as f64 / tot_rows as f64, q(0.0), q(0.5), q(0.9), q(1.0));
            }
    }
    Ok(())
}
