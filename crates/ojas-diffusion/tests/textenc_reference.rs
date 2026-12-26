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
    // the Qwen3.5 and Qwen2.5-VL targets have a test of their own
        let files = Target::ALL.map(|t| (t, t.name())).into_iter().filter(|(t, _)| !matches!(t, Target::Moss | Target::QwenImage | Target::QwenImageEdit)).chain([(Target::Flux1, "flux1-f16")]);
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

/// Qwen3.5 (MOSS-Image) and Qwen2.5-VL (Qwen-Image, Qwen-Image-Edit, text only) against the reference implementation's classes, on the
/// files `scripts/textenc_reference_qwen.py` writes (`OJAS_TE_REF_QWEN`); `OJAS_TE_REFERENCE_ENCODERS` is the reference implementation's
/// `text_encoders` directory, which holds the two vocabularies.
#[test]
#[ignore = "needs OJAS_TE_REF_QWEN and OJAS_TE_REFERENCE_ENCODERS"]
fn qwen_family_matches_reference() {
    let (Ok(dir), Ok(encoders)) = (std::env::var("OJAS_TE_REF_QWEN"), std::env::var("OJAS_TE_REFERENCE_ENCODERS")) else { return };
    let mut wrong = Vec::new();
    for (target, file, vocabulary) in [(Target::Moss, "moss-image", "qwen35_tokenizer"), (Target::QwenImage, "qwen-image", "qwen25_tokenizer"), (Target::QwenImageEdit, "qwen-image", "qwen25_tokenizer")] {
        let name = target.name();
        let tokenizer = QwenTokenizer::open(&format!("{encoders}/{vocabulary}")).unwrap();
        let weights = Weights::open(&format!("{dir}/{file}.safetensors")).unwrap();
        assert_eq!(weights.shape.hybrid.is_some(), target == Target::Moss, "{name}: {:?}", weights.shape);
        let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap()).unwrap();
        let outputs = SafeTensors::open(&format!("{dir}/{name}.out.safetensors")).unwrap();
        for (i, case) in cases.as_array().unwrap().iter().enumerate() {
            let text = case["prompt"].as_str().unwrap();
            let p = prompt(target, &Tokenizer::Qwen(&tokenizer), text).unwrap();
            let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            if want != p.ids {
                wrong.push(format!("{name} prompt {i} {text:?}: ids {:?}, the reference implementation {:?}", &p.ids[..p.ids.len().min(60)], &want[..want.len().min(60)]));
                continue;
            }
            let want = outputs.f32(&format!("out{i}")).unwrap();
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

/// Qwen-Image-Edit's pictures: the Qwen2.5-VL vision tower against the reference implementation's, then the encoder with the pictures spliced
/// into its prompt, in both layouts (`scripts/textenc_reference_qwen.py`: `qwen-image-vl.*`).
#[test]
#[ignore = "needs OJAS_TE_REF_QWEN and OJAS_TE_REFERENCE_ENCODERS"]
fn qwen_pictures_match_reference() {
    use ojas_diffusion::textenc::{prompt_with_pictures, vision25, Picture};
    let (Ok(dir), Ok(encoders)) = (std::env::var("OJAS_TE_REF_QWEN"), std::env::var("OJAS_TE_REFERENCE_ENCODERS")) else { return };
    let tokenizer = QwenTokenizer::open(&format!("{encoders}/qwen25_tokenizer")).unwrap();
    let weights = Weights::open(&format!("{dir}/qwen-image-vl.safetensors")).unwrap();
    let io = SafeTensors::open(&format!("{dir}/qwen-image-vl.out.safetensors")).unwrap();
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/qwen-image-vl.json")).unwrap()).unwrap();
    let mut towers = Vec::new();
    for i in 0..2 {
        let grid: Vec<usize> = io.f32(&format!("vision{i}.grid")).unwrap().iter().map(|&v| v as usize).collect();
        let grid = [grid[0], grid[1], grid[2]];
        let patches = io.f32(&format!("vision{i}.patches")).unwrap();
        let want = io.f32(&format!("vision{i}.rows")).unwrap();
        let rows = vision25::forward(&weights, &patches, grid).unwrap();
        assert_eq!(rows.len(), want.len());
        let e = rel_l2(&rows, &want);
        eprintln!("vision tower {i}: grid {grid:?}, {} rows, rel-L2 {e:.2e}", want.len() / weights.shape.d);
        assert!(e < 1e-4, "tower {i}: {e}");
        towers.push((rows, grid));
    }
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let which: Vec<usize> = case["pictures"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let target = if case["plus"].as_bool().unwrap() { Target::QwenImageEdit } else { Target::QwenImage };
        let d = weights.shape.d;
        let sizes: Vec<usize> = which.iter().map(|&j| towers[j].0.len() / d).collect();
        let (p, places) = prompt_with_pictures(target, &tokenizer, case["text"].as_str().unwrap(), &sizes).unwrap();
        // the ids around the pictures are the reference implementation's
        let want: Vec<i64> = case["ids"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let mut got = Vec::new();
        let mut at = 0;
        let mut placed = places.iter().zip(&sizes).peekable();
        while at < p.ids.len() {
            match placed.peek() {
                Some((&start, &size)) if start == at => {
                    got.push(-1);
                    at += size;
                    placed.next();
                }
                _ => {
                    got.push(i64::from(p.ids[at]));
                    at += 1;
                }
            }
        }
        assert_eq!(got, want, "{name}: ids");
        let pictures: Vec<Picture> = which.iter().zip(&places).map(|(&j, &index)| Picture { index, rows: towers[j].0.clone(), grid: towers[j].1, deepstack: Vec::new() }).collect();
        let out = reference::encode_with_pictures(&weights, target, &p, &pictures).unwrap();
        let want = io.f32(&format!("{name}.out")).unwrap();
        assert_eq!(out.len(), want.len(), "{name}: rows");
        let e = rel_l2(&out, &want);
        eprintln!("{name}: {} rows, rel-L2 {e:.2e}", p.rows);
        assert!(e < 1e-4, "{name}: {e}");
    }
}
