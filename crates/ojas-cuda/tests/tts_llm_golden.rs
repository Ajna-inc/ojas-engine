//! The audio-token language model on the card against the reference's logits and greedy tokens.
//! Needs a GPU and `OJAS_LLM_DIR` (checkpoint), `OJAS_LLM_PROMPT` (json `{"ids": [...]}`),
//! `OJAS_LLM_LOGITS` (raw f32 logits of the last prompt position over the whole vocabulary) and,
//! optionally, `OJAS_LLM_TOKENS` (json `{"gen": [...]}`, the reference's greedy tokens);
//! `OJAS_LLM_QUANT=int8` or `int4` runs the quantised weights. Otherwise the test returns.

use ojas_cuda::tts_llm::{Quant, Sampling, TtsLlm};
use std::path::Path;

#[test]
fn llm_matches_the_reference() {
    let (Ok(dir), Ok(prompt), Ok(logits)) = (std::env::var("OJAS_LLM_DIR"), std::env::var("OJAS_LLM_PROMPT"), std::env::var("OJAS_LLM_LOGITS")) else { return };
    let ids: Vec<usize> = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(prompt).unwrap()).unwrap()["ids"]
        .as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let want: Vec<f32> = std::fs::read(logits).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let quant = match std::env::var("OJAS_LLM_QUANT").as_deref() {
        Ok("int8") => Quant::Int8,
        Ok("int4") => Quant::Int4,
        _ => Quant::Bf16,
    };
    let (lo, rows) = (128257usize, 156938usize - 128257);
    let mut m = TtsLlm::new(Path::new(&dir), quant, lo, rows, 1024).unwrap();
    let sp = Sampling { temp: 0.0, top_p: 1.0, rep: 1.0, seed: 1 };
    let got = m.prompt_logits(&ids, &sp).unwrap();
    if let Ok(path) = std::env::var("OJAS_LLM_DUMP") {
        std::fs::write(path, got.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    let w = &want[lo..lo + rows];
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f32);
    for (a, b) in got.iter().zip(w) {
        num += f64::from(a - b).powi(2);
        den += f64::from(*b).powi(2);
        mx = mx.max((a - b).abs());
    }
    let arg = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    eprintln!("logits: relative L2 {:.3e}, max abs {mx:.3}, argmax {} vs reference {}", (num / den).sqrt(), arg(&got) + lo, arg(w) + lo);
    if let Ok(tok) = std::env::var("OJAS_LLM_TOKENS") {
        let gen: Vec<i64> = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(tok).unwrap()).unwrap()["gen"]
            .as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        m.prefill(&ids, &sp).unwrap();
        let mut first_bad = None;
        let mut out = vec![];
        for i in 0..gen.len() {
            let t = m.step(&sp).unwrap();
            out.push(t as i64);
            if first_bad.is_none() && i64::from(t) != gen[i] {
                first_bad = Some(i);
            }
            if t == 128258 || t == 128262 {
                break;
            }
        }
        if let Ok(path) = std::env::var("OJAS_LLM_DUMP") {
            std::fs::write(path + ".tok", out.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
        }
        eprintln!("greedy: {} of {} tokens generated, first divergence {:?}", out.len(), gen.len(), first_bad);
        if let Some(i) = first_bad {
            eprintln!("  at {i}: got {} want {}", out[i], gen[i]);
        }
    }
}
