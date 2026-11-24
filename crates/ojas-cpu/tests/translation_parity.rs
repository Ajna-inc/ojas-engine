//! The CPU translation model and its text pipeline against the original model.
//!
//! `scripts/translation_reference.py` writes the reference file: for each sentence the
//! text after preprocessing, the encoder ids, the beam search output, the logits of
//! every decoder position when that output is fed back, the decoded text and the
//! finished translation, all from the original model on the CPU in float32.
//!
//! ```text
//! OJAS_TRANSLATION_REFERENCE=en-indic.reference.jsonl,indic-en.reference.jsonl \
//!     cargo test --release -p ojas-cpu --test translation_parity -- --ignored --nocapture
//! ```
//!
//! Every stage must agree: the same prepared text, the same ids, logits within 2e-3,
//! the same beam tokens and the same final sentence. With `OJAS_TRANSLATION_Q8=1` the
//! weights load as int8 rows; logits are then reported, and only the text is required
//! to agree.
//!
//! The reference numbers the placeholders of one kind (two dates, say) in an order
//! that changes from run to run. A sentence where its order differs from the one here
//! is checked up to that numbering: the same prepared text once renumbered, and the
//! model stages on the reference's ids.

use ojas_cpu::seq2seq_beam::BeamOpts;
use ojas_cpu::CpuSeq2Seq;
use ojas_formats::gguf::Gguf;
use ojas_tokenize::TranslationText;
use serde_json::Value;

fn ids(v: &Value) -> Vec<u32> { v.as_array().expect("an array").iter().map(|x| x.as_u64().expect("an id") as u32).collect() }

/// `text` with its placeholders renumbered in order of appearance.
fn renumbered(text: &str) -> String {
    let mut seen: Vec<&str> = Vec::new();
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("ID") {
        let width = rest[at + 2..].bytes().take_while(u8::is_ascii_digit).count();
        let number = &rest[at + 2..at + 2 + width];
        let order = seen.iter().position(|n| *n == number).unwrap_or_else(|| {
            seen.push(number);
            seen.len() - 1
        });
        out.push_str(&rest[..at + 2]);
        if width > 0 { out.push_str(&(order + 1).to_string()); }
        rest = &rest[at + 2 + width..];
    }
    out + rest
}

#[test]
#[ignore = "needs OJAS_TRANSLATION_REFERENCE"]
fn translations_match_the_reference() {
    let files = std::env::var("OJAS_TRANSLATION_REFERENCE").expect("set OJAS_TRANSLATION_REFERENCE");
    let exact = std::env::var_os("OJAS_TRANSLATION_Q8").is_none();
    let mut loaded: Option<(String, CpuSeq2Seq, TranslationText)> = None;
    let (mut cases, mut worst, mut texts_off, mut reordered) = (0, 0f32, 0, 0);
    for file in files.split(',').filter(|f| !f.is_empty()) {
        for line in std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}")).lines() {
            let case: Value = serde_json::from_str(line).expect("a JSON line");
            let field = |k: &str| case[k].as_str().unwrap_or_else(|| panic!("a reference line without {k}"));
            let (gguf, source, target, text) = (field("gguf"), field("source"), field("target"), field("text"));
            if loaded.as_ref().is_none_or(|(path, _, _)| path != gguf) {
                let mut g = Gguf::open(gguf).unwrap_or_else(|e| panic!("{gguf}: {e}"));
                let words = TranslationText::from_gguf(&g).expect("the text tables");
                loaded = Some((gguf.to_string(), CpuSeq2Seq::load(&mut g, exact).expect("the model"), words));
            }
            let (_, model, words) = loaded.as_ref().expect("loaded above");
            let label = format!("{source} -> {target}: {text:?}");

            let (prepared, _) = words.preprocess(text, source);
            let prepared = format!("{source} {target} {prepared}");
            let mut ready = words.prepare(text, source, target).unwrap_or_else(|e| panic!("{label}: {e}"));
            let same_order = prepared == field("prepared");
            if same_order {
                assert_eq!(ready.ids, ids(&case["ids"]), "encoder ids of {label}");
            } else {
                assert_eq!(renumbered(&prepared), renumbered(field("prepared")), "prepared text of {label}");
                ready.ids = ids(&case["ids"]);
                reordered += 1;
            }

            let beam = ids(&case["beam"]);
            if let Some(rows) = case["logits"].as_array() {
                // Feed the reference's own output back, so one early difference cannot hide later ones.
                let memory = model.encode(&ready.ids).expect("encodes");
                let mut decoding = model.decoding(&memory);
                let fed: Vec<u32> = std::iter::once(model.start).chain(beam.iter().copied()).collect();
                for (token, want) in fed.iter().zip(rows) {
                    let got = decoding.step(&[0], &[*token]).remove(0);
                    for (g, w) in got.iter().zip(want.as_array().expect("a logit row")) {
                        worst = worst.max((g - w.as_f64().expect("a logit") as f32).abs());
                    }
                }
                assert!(!exact || worst < 2e-3, "logits of {label} are off by {worst}");
            }

            let out = model.translate(&ready.ids, &BeamOpts { beams: 5, max_new: 255, length_penalty: 1.0 }).expect("translates");
            let sentence = words.finish(&out.tokens, target, &ready);
            if exact {
                assert_eq!(out.tokens, beam, "beam tokens of {label}");
                assert_eq!(words.decode(&out.tokens), field("decoded"), "decoded text of {label}");
                if same_order { assert_eq!(sentence, field("final"), "translation of {label}"); }
            } else if same_order && sentence != field("final") {
                texts_off += 1;
                println!("differs: {label}\n  int8      {sentence}\n  reference {}", field("final"));
            }
            cases += 1;
        }
    }
    println!("{cases} sentences ({reordered} with placeholders numbered in another order); largest logit difference {worst:.2e}; \
              {} weights; {texts_off} translations differ", if exact { "f32" } else { "int8" });
    assert!(cases > 0, "the reference files hold no sentences");
}
