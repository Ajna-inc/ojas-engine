//! The host phonemiser against the reference's output on a small corpus
//! (`scripts/tts/texts/corpus.txt`, reference run by `scripts/tts/ref_g2p.py`).
//! `OJAS_TTS_DIR` holds `lexicon.tsv`; `OJAS_TTS_G2P_REF` the reference's JSON.

use ojas_cpu::tts_g2p::{cardinal, G2p};
use std::path::Path;

fn lev(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        prev = cur;
    }
    prev[b.len()]
}

#[test]
fn number_words() {
    assert_eq!(cardinal(2019).join(" "), "two thousand nineteen");
    assert_eq!(cardinal(100).join(" "), "one hundred");
    assert_eq!(cardinal(1_000_021).join(" "), "one million twenty one");
}

#[test]
fn phonemes_follow_the_reference() {
    let (Ok(dir), Ok(rf)) = (std::env::var("OJAS_TTS_DIR"), std::env::var("OJAS_TTS_G2P_REF")) else { return };
    let g = G2p::load(&Path::new(&dir).join("lexicon.tsv")).unwrap();
    let refs: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(rf).unwrap()).unwrap();
    let (mut dist, mut total, mut exact_words, mut words) = (0, 0, 0, 0);
    for r in refs.as_array().unwrap() {
        let (text, want) = (r["text"].as_str().unwrap(), r["ps"].as_str().unwrap());
        let got = g.phonemes(text);
        let (a, b): (Vec<char>, Vec<char>) = (got.chars().collect(), want.chars().collect());
        let d = lev(&a, &b);
        println!("{text}\n  ours {got}\n  ref  {want}\n  edit distance {d}");
        dist += d;
        total += b.len();
        for (x, y) in got.split(' ').zip(want.split(' ')) {
            words += 1;
            exact_words += usize::from(x == y);
        }
    }
    println!("phoneme error rate {:.3}, words identical {exact_words}/{words}", dist as f64 / total as f64);
    assert!((dist as f64 / total as f64) < 0.15);
}
