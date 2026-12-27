//! The Rumik language model on the card against the transformers model (tools/mimi/rumik_golden.py):
//! teacher-forced logits of the audio-unit rows at every position (relative L2, top-1 agreement), the stop
//! predictor, and the greedy continuation. Needs a GPU, `OJAS_RUMIK_DIR` and `OJAS_RUMIK_GOLDEN`;
//! `OJAS_RUMIK_QUANT` is bf16 (default), int8, int4 or int4e.

use ojas_cuda::tts_llm::{Quant, Sampling, TtsLlm};
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

#[test]
fn rumik_on_the_card_matches_the_reference() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_RUMIK_DIR"), std::env::var("OJAS_RUMIK_GOLDEN")) else { return };
    let quant_name = std::env::var("OJAS_RUMIK_QUANT").unwrap_or_else(|_| "bf16".into());
    let quant = match quant_name.as_str() {
        "bf16" => Quant::Bf16,
        "int8" => Quant::Int8,
        "int4" => Quant::Int4,
        "int4e" => Quant::Int4Edges,
        q => panic!("OJAS_RUMIK_QUANT {q}"),
    };
    let si = SafeIndex::open_file(&gold).unwrap();
    let ints = |n: &str| -> Vec<usize> { si.read_raw(n).unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as usize).collect() };
    let (ids, tokens) = (ints("ids"), ints("tokens"));
    let logits = si.read_f32("logits").unwrap();
    let stop = si.read_f32("stop").unwrap();
    let (lo, rows) = (261_008usize, 277_394 - 261_008 + 1);
    let positions = logits.len() / rows;
    let sp = Sampling { temp: 0.0, top_p: 1.0, rep: 1.0, seed: 1 };
    let t0 = std::time::Instant::now();
    let mut llm = TtsLlm::new(Path::new(&dir), quant, lo, rows, 160).unwrap();
    eprintln!("rumik {quant_name}: loaded in {:.1} s, {:.2} GB of weights on the card", t0.elapsed().as_secs_f64(), llm.weight_bytes as f64 / 1e9);
    let units = 16384;
    let (mut worst, mut mean, mut same, mut stop_same) = (0f64, 0f64, 0usize, 0usize);
    for j in 0..positions {
        let mut seq = ids.clone();
        seq.extend(&tokens[..j.min(tokens.len())]);
        let got = llm.prompt_logits(&seq, &sp).unwrap();
        let want = &logits[j * rows..(j + 1) * rows];
        let (mut num, mut den) = (0f64, 0f64);
        for (a, b) in got[..units].iter().zip(&want[..units]) {
            num += f64::from(a - b).powi(2);
            den += f64::from(*b).powi(2);
        }
        let rel = (num / den).sqrt();
        worst = worst.max(rel);
        mean += rel / positions as f64;
        let top = |v: &[f32]| v[..units].iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        same += usize::from(top(&got) == top(want));
        let g = llm.stop_logit().unwrap().expect("a stop predictor");
        stop_same += usize::from((g > 0.0) == (stop[j] > 0.5));
        if j < 3 || j + 1 == positions {
            eprintln!("  position {j}: relative L2 {rel:.3e}, top-1 {} vs {}, stop {:.3} vs {:.3}", top(&got), top(want), 1.0 / (1.0 + (-g).exp()), stop[j]);
        }
    }
    eprintln!("rumik {quant_name}: logits relative L2 mean {mean:.3e} worst {worst:.3e}; top-1 equal at {same}/{positions}; stop decision equal at {stop_same}/{positions}");
    // greedy continuation
    llm.prefill(&ids, &sp).unwrap();
    let mut agree = 0;
    let t1 = std::time::Instant::now();
    for (i, &want) in tokens.iter().enumerate() {
        let tok = llm.step(&sp).unwrap() as usize;
        if tok != want {
            eprintln!("  greedy diverges at token {i}: {tok} vs {want}");
            break;
        }
        agree += 1;
    }
    eprintln!("rumik {quant_name}: greedy tokens equal for the first {agree} of {} ({:.1} ms/token incl. first graph)", tokens.len(), t1.elapsed().as_secs_f64() * 1e3 / agree.max(1) as f64);
    let limit = match quant {
        Quant::Bf16 => 0.05,
        Quant::Int8 => 0.12,
        _ => 0.5,
    };
    assert!(mean < limit, "mean relative L2 {mean}");
}
