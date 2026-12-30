//! The float32 CPU reference encoder over a text file, compared per text with a
//! reference file: `cpu_embed <model.gguf> <texts.txt> <reference.jsonl>`. `EMBED_PREFIX`
//! is put before every text. Prints each text's token ids and cosine.
use anyhow::{Context, Result};
use ojas_cpu::cpu_encoder::CpuEncoder;
use ojas_formats::gguf::Gguf;
use ojas_tokenize::WordPiece;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut g = Gguf::open(&a[0])?;
    let wp = WordPiece::from_gguf(&g).context("WordPiece files only")?;
    let enc = CpuEncoder::load(&mut g)?;
    let prefix = std::env::var("EMBED_PREFIX").unwrap_or_default();
    let reference: Vec<Vec<f64>> = std::fs::read_to_string(&a[2])?.lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let j: serde_json::Value = serde_json::from_str(l).unwrap();
        j["embedding"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    }).collect();
    for (i, t) in std::fs::read_to_string(&a[1])?.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let ids = wp.encode_framed(&format!("{prefix}{t}"));
        let v = enc.embed(&ids)?;
        let n = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let r = &reference[i];
        let rn = r.iter().map(|x| x * x).sum::<f64>().sqrt();
        let cos = v.iter().zip(r).map(|(x, y)| *x as f64 * y).sum::<f64>() / (n * rn);
        println!("{i:>2} cos {cos:.6} tokens {}  {:?}", ids.len(), &ids[..ids.len().min(12)]);
    }
    Ok(())
}
