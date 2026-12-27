//! The Qwen3 audio-token language model on the card against the transformers model (tools/indic_mio/lm_golden.py):
//! teacher-forced logits of the head rows (end token, then the audio units) at every position of a greedy run
//! (relative L2, top-1 agreement) and the greedy continuation. Needs a GPU, `OJAS_MIO_DIR` (the model folder) and
//! `OJAS_MIO_GOLDEN` (one or more golden files, separated by `:`); `OJAS_MIO_QUANT` is bf16 (default), int8, int4
//! or int4e.

use ojas_cuda::tts_llm::{Quant, Sampling, TtsLlm};
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

const LO: usize = 151_645;
const AUDIO: usize = 151_669;
const ROWS: usize = 12_824;

#[test]
fn indic_mio_on_the_card_matches_the_reference() {
    let (Ok(dir), Ok(golds)) = (std::env::var("OJAS_MIO_DIR"), std::env::var("OJAS_MIO_GOLDEN")) else { return };
    let quant_name = std::env::var("OJAS_MIO_QUANT").unwrap_or_else(|_| "bf16".into());
    let quant = match quant_name.as_str() {
        "bf16" => Quant::Bf16,
        "int8" => Quant::Int8,
        "int4" => Quant::Int4,
        "int4e" => Quant::Int4Edges,
        q => panic!("OJAS_MIO_QUANT {q}"),
    };
    let sp = Sampling { temp: 0.0, top_p: 1.0, rep: 1.0, seed: 1 };
    let t0 = std::time::Instant::now();
    let mut llm = TtsLlm::new(Path::new(&dir), quant, LO, ROWS, 256).unwrap();
    llm.set_mask(LO + 1, AUDIO - 1);
    eprintln!("indic-mio {quant_name}: loaded in {:.1} s, {:.2} GB of weights on the card", t0.elapsed().as_secs_f64(), llm.weight_bytes as f64 / 1e9);
    let a0 = AUDIO - LO;
    let mut ties: Vec<(f32, f32)> = vec![];
    let (mut worst, mut mean_all, mut n_all, mut same_all, mut greedy_ok, mut greedy_n) = (0f64, 0f64, 0usize, 0usize, 0usize, 0usize);
    for gold in golds.split(':') {
        let si = SafeIndex::open_file(gold).unwrap();
        let ints = |n: &str| -> Vec<usize> { si.read_raw(n).unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as usize).collect() };
        let (ids, tokens) = (ints("ids"), ints("tokens"));
        let logits = si.read_f32("logits").unwrap();
        let positions = logits.len() / ROWS;
        for j in 0..positions {
            let mut seq = ids.clone();
            seq.extend(&tokens[..j]);
            let got = llm.prompt_logits(&seq, &sp).unwrap();
            let want = &logits[j * ROWS..(j + 1) * ROWS];
            let (mut num, mut den) = (0f64, 0f64);
            for (a, b) in got[a0..].iter().zip(&want[a0..]) {
                num += f64::from(a - b).powi(2);
                den += f64::from(*b).powi(2);
            }
            let rel = (num / den).sqrt();
            worst = worst.max(rel);
            mean_all += rel;
            n_all += 1;
            let top = |v: &[f32]| v[a0..].iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            same_all += usize::from(top(&got) == top(want));
            if top(&got) != top(want) {
                // how far apart the reference's own best two are, and what the reference gives the card's choice
                let mut sorted: Vec<f32> = want[a0..].to_vec();
                sorted.sort_by(|x, y| y.total_cmp(x));
                ties.push((sorted[0] - sorted[1], want[a0 + top(want)] - want[a0 + top(&got)]));
            }
            if j < 3 {
                eprintln!("  position {j}: relative L2 {rel:.3e}, top-1 {} vs {}", top(&got) + AUDIO, top(want) + AUDIO);
            }
        }
        llm.prefill(&ids, &sp).unwrap();
        let mut agree = 0;
        for (i, &want) in tokens.iter().enumerate() {
            let tok = llm.step(&sp).unwrap() as usize;
            if tok != want {
                eprintln!("  greedy diverges at token {i}: {tok} vs {want}");
                break;
            }
            agree += 1;
        }
        greedy_ok += agree;
        greedy_n += tokens.len();
        eprintln!("  {gold}: {positions} positions, greedy tokens equal for the first {agree} of {}", tokens.len());
    }
    let mean = mean_all / n_all as f64;
    if !ties.is_empty() {
        let small = ties.iter().filter(|t| t.1 < 0.5).count();
        eprintln!("indic-mio {quant_name}: {} top-1 differences; the reference gives the card's choice within 0.5 logits of its best in {small}; largest gap {:.2}", ties.len(), ties.iter().map(|t| t.1).fold(0f32, f32::max));
    }
    eprintln!("indic-mio {quant_name}: logits relative L2 mean {mean:.3e} worst {worst:.3e}; top-1 equal at {same_all}/{n_all}; greedy tokens {greedy_ok}/{greedy_n}");
    let limit = match quant {
        Quant::Bf16 => 0.05,
        Quant::Int8 => 0.12,
        _ => 0.5,
    };
    assert!(mean < limit, "mean relative L2 {mean}");
}
