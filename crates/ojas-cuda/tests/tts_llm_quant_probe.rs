//! Diagnostic: the logits of a quantised model against the same model in bfloat16, at several
//! points of a generated sequence. Needs a GPU and `OJAS_LLM_DIR`, `OJAS_LLM_PROMPT` (json
//! `{"ids": [...]}`); `OJAS_LLM_QUANT` is int8 or int4. Otherwise returns.

use ojas_cuda::tts_llm::{Quant, Sampling, TtsLlm};
use std::path::Path;

#[test]
fn quantised_logits_against_bfloat16() {
    let (Ok(dir), Ok(prompt)) = (std::env::var("OJAS_LLM_DIR"), std::env::var("OJAS_LLM_PROMPT")) else { return };
    let ids: Vec<usize> = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(prompt).unwrap()).unwrap()["ids"]
        .as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let quant = match std::env::var("OJAS_LLM_QUANT").as_deref() {
        Ok("int8") => Quant::Int8,
        _ => Quant::Int4,
    };
    let (lo, rows) = (128257usize, 156938usize - 128257);
    let sp = Sampling { temp: 0.0, top_p: 1.0, rep: 1.0, seed: 1 };
    let mut base = TtsLlm::new(Path::new(&dir), Quant::Bf16, lo, rows, 1024).unwrap();
    base.prefill(&ids, &sp).unwrap();
    let mut seq = ids.clone();
    for _ in 0..120 {
        seq.push(base.step(&sp).unwrap() as usize);
    }
    let points = [0usize, 20, 40, 60, 80, 100];
    let mut want = vec![];
    for &p in &points {
        want.push(base.prompt_logits(&seq[..ids.len() + p], &sp).unwrap());
    }
    drop(base);
    let mut q = TtsLlm::new(Path::new(&dir), quant, lo, rows, 1024).unwrap();
    let arg = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let (mut agree, mut l2) = (0, 0.0);
    for (&p, w) in points.iter().zip(&want) {
        let got = q.prompt_logits(&seq[..ids.len() + p], &sp).unwrap();
        let (mut num, mut den) = (0f64, 0f64);
        for (a, b) in got.iter().zip(w) {
            num += f64::from(a - b).powi(2);
            den += f64::from(*b).powi(2);
        }
        agree += usize::from(arg(&got) == arg(w));
        l2 += (num / den).sqrt();
    }
    eprintln!("mean relative L2 {:.3e}, best token agrees at {agree} of {} points", l2 / points.len() as f64, points.len());
}
