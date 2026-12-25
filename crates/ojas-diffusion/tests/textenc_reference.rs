//! The host side of the text encoders against the reference implementation's, on the files
//! `scripts/textenc_reference.py` writes: token ids, then what each model is given.
//!
//! `OJAS_TE_REF` is that script's output directory and `OJAS_TE_TOKENIZER` the reference implementation's
//! `qwen25_tokenizer` directory. The forward passes are slow: build with `--release`.

use ojas_diffusion::textenc::weights::Weights;
use ojas_diffusion::textenc::{prompt, reference, QwenTokenizer, Target, Tokenizer};
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (n, d) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(n, d), (&a, &b)| (n + f64::from(a - b).powi(2), d + f64::from(b).powi(2)));
    (n / d.max(1e-30)).sqrt()
}

#[test]
#[ignore = "needs OJAS_TE_REF and OJAS_TE_TOKENIZER"]
fn matches_reference() {
    let (Ok(dir), Ok(tokenizer)) = (std::env::var("OJAS_TE_REF"), std::env::var("OJAS_TE_TOKENIZER")) else { return };
    let qwen = QwenTokenizer::open(&tokenizer).unwrap();
    let only = std::env::var("OJAS_TE_ONLY").ok();
    let mut wrong = Vec::new();
    // T5-XXL is checked twice: with E4M3 matrices (`flux1`) and in f16
    let files = Target::ALL.map(|t| (t, t.name())).into_iter().chain([(Target::Flux1, "flux1-f16")]);
    for (target, name) in files {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let weights = Weights::open(&format!("{dir}/{name}.safetensors")).unwrap();
        // a T5-XXL file has no SentencePiece model: the script wrote one beside it
        let spiece = weights.umt5.then(|| if weights.has_spiece() { weights.spiece().unwrap() } else { Weights::spiece_file(&format!("{dir}/t5.spiece.model")).unwrap() });
        let tokenizer = spiece.as_ref().map_or(Tokenizer::Qwen(&qwen), Tokenizer::Umt5);
        let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap()).unwrap();
        let outputs = SafeTensors::open(&format!("{dir}/{name}.out.safetensors")).unwrap();
        for (i, case) in cases.as_array().unwrap().iter().enumerate() {
            let text = case["prompt"].as_str().unwrap();
            let p = prompt(target, &tokenizer, text).unwrap();
            let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            // The reference implementation's UMT5 list carries the padding
            let ids_match = if weights.umt5 {
                want.len() == p.rows && want[..p.real] == p.ids[..] && want[p.real..].iter().all(|&i| i == 0)
            } else {
                want == p.ids
            };
            if !ids_match {
                wrong.push(format!("{name} prompt {i} {text:?}: ids {:?}, the reference implementation {:?}", &p.ids[..p.ids.len().min(60)], &want[..want.len().min(60)]));
                continue;
            }
            if weights.umt5 {
                for (row, w) in case["weights"].as_array().unwrap().iter().enumerate() {
                    let got = p.weights.as_ref().map_or(1.0, |ws| ws[row]);
                    assert!((got - w.as_f64().unwrap() as f32).abs() < 1e-6, "{name} prompt {i}: weight {row}");
                }
            }
            let Ok(want) = outputs.f32(&format!("out{i}")) else { continue };
            let got = reference::encode(&weights, target, &p).unwrap();
            if got.len() != want.len() {
                wrong.push(format!("{name} prompt {i}: {} values, the reference implementation {}", got.len(), want.len()));
                continue;
            }
            let e = rel_l2(&got, &want);
            eprintln!("{name} prompt {i}: {} tokens, {} rows, rel-L2 {e:.2e}", p.ids.len(), p.rows);
            if e > 1e-4 {
                wrong.push(format!("{name} prompt {i}: rel-L2 {e}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
