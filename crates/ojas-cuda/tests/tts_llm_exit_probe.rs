//! Diagnostic: how well the first layers of the audio-token model predict its own greedy token.
//! Needs a GPU, `OJAS_LLM_DIR` and `OJAS_LLM_PROMPT` (json `{"ids": [...]}`); otherwise returns.

use ojas_cuda::tts_llm::{Quant, TtsLlm};
use std::path::Path;

#[test]
fn early_layers_agree_with_the_whole_model() {
    let (Ok(dir), Ok(prompt)) = (std::env::var("OJAS_LLM_DIR"), std::env::var("OJAS_LLM_PROMPT")) else { return };
    let ids: Vec<usize> = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(prompt).unwrap()).unwrap()["ids"]
        .as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let mut m = TtsLlm::new(Path::new(&dir), Quant::Bf16, 128257, 156938 - 128257, 1024).unwrap();
    let exits = [4usize, 8, 12, 16, 20, 24];
    let a = m.exit_agreement(&ids, 150, &exits).unwrap();
    for (e, v) in exits.iter().zip(&a) {
        eprintln!("first {e} of {} layers: {:.1}% of the greedy tokens agree", m.cfg.layers, v * 100.0);
    }
}
