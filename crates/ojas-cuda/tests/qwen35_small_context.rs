//! Decoding in a small context: the recorded decode step (a CUDA graph replayed at every
//! position) gives the tokens of the same step launched kernel by kernel, in contexts on both
//! sides of 256 rows, where attention goes from one key split to several.
//!
//! GPU and model needed, so `#[ignore]`:
//!
//! ```text
//! OJAS_TEST_QWEN35=/path/Qwen3.8-27B-UD-Q4_K_M.gguf \
//! CUDA_PATH=/usr/local/cuda-12.8 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   flock /tmp/ojas-gpu.lock cargo test --release -p ojas-cuda --test qwen35_small_context -- --ignored --nocapture
//! ```
use ojas_core::Model;
use ojas_cuda::CudaSsm;
use ojas_formats::gguf::Gguf;

/// `n` greedy tokens after the prompt, one decode step each.
fn greedy(m: &CudaSsm, ids: &[u32], n: usize) -> Vec<u32> {
    let last = ids.len() - 1;
    m.prefill(&ids[..last], 0);
    let mut cur = ids[last];
    (last..last + n).map(|pos| { cur = m.forward_id(cur, pos); cur }).collect()
}

#[test]
#[ignore = "needs a GPU and OJAS_TEST_QWEN35"]
fn a_recorded_step_equals_a_launched_one_in_a_small_context() {
    let Ok(path) = std::env::var("OJAS_TEST_QWEN35") else { eprintln!("OJAS_TEST_QWEN35 not set: skipped"); return };
    let mut bad = Vec::new();
    for context in [128usize, 256, 257] {
        let mut g = Gguf::open(&path).expect("open model");
        let bpe = ojas_tokenize::Bpe::from_gguf(&g);
        let text = ojas_tokenize::chat_template(&g.arch(), "Name three rivers in Europe and one fact about each.");
        let ids: Vec<u32> = bpe.encode(&text).into_iter().map(|v| v as u32).collect();
        let m = CudaSsm::load(&mut g, context).expect("load");
        let n = 48.min(context + 1 - ids.len());
        std::env::remove_var("OJAS_CUDA_GRAPH");
        let recorded = greedy(&m, &ids, n);
        std::env::set_var("OJAS_CUDA_GRAPH", "0");
        let launched = greedy(&m, &ids, n);
        std::env::remove_var("OJAS_CUDA_GRAPH");
        let at = recorded.iter().zip(&launched).position(|(a, b)| a != b);
        eprintln!("context {context}: {n} tokens, first difference {at:?}");
        if at.is_some() { bad.push(context); }
    }
    assert!(bad.is_empty(), "recorded and launched decoding differ in contexts {bad:?}");
}

/// A one-token prompt starts from an empty state, whatever ran before it.
#[test]
#[ignore = "needs a GPU and OJAS_TEST_QWEN35"]
fn a_one_token_prompt_does_not_continue_the_last_sequence() {
    let Ok(path) = std::env::var("OJAS_TEST_QWEN35") else { eprintln!("OJAS_TEST_QWEN35 not set: skipped"); return };
    let mut g = Gguf::open(&path).expect("open model");
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let ids: Vec<u32> = bpe.encode("The capital of France is Paris, and the river is the").into_iter().map(|v| v as u32).collect();
    let m = CudaSsm::load(&mut g, 300).expect("load");
    let one = &ids[..1];
    let fresh = greedy(&m, one, 1);
    let logits = m.last_logits().expect("logits");
    greedy(&m, &ids, 8);
    let again = greedy(&m, one, 1);
    let off = logits.iter().zip(m.last_logits().expect("logits")).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("fresh {fresh:?}, after another prompt {again:?}, largest logit difference {off}");
    assert!(logits.iter().any(|v| *v != 0.0) && off < 0.05, "the state of the last sequence leaked: {off}");
}
