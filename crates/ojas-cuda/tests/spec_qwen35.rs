//! Speculative decoding on a real qwen35 model: the batched verify equals sequential decoding,
//! the recurrent state comes back right after every possible accepted prefix, and (when the
//! file carries the NextN block) a forced draft-and-verify chain emits
//! exactly what plain greedy decoding emits.
//!
//! GPU and model needed, so `#[ignore]`:
//!
//! ```text
//! OJAS_TEST_QWEN35=/path/Qwen3.8-27B-UD-Q4_K_M.gguf \
//! CUDA_PATH=/usr/local/cuda-12.8 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   flock /tmp/ojas-gpu.lock cargo test --release -p ojas-cuda --test spec_qwen35 -- --ignored --nocapture
//! ```
use ojas_core::Model;
use ojas_cuda::CudaSsm;
use ojas_formats::gguf::Gguf;

fn load() -> Option<(CudaSsm, Vec<u32>)> {
    let path = std::env::var("OJAS_TEST_QWEN35").ok()?;
    let mut g = Gguf::open(&path).expect("open model");
    let bpe = ojas_tokenize::Bpe::from_gguf(&g);
    let text = ojas_tokenize::chat_template(&g.arch(), "Name three rivers in Europe and one fact about each.");
    let ids: Vec<u32> = bpe.encode(&text).into_iter().map(|v| v as u32).collect();
    let m = CudaSsm::load(&mut g, 1024).expect("load");
    Some((m, ids))
}

/// `n` greedy tokens after the prompt, one decode step each.
fn plain(m: &CudaSsm, ids: &[u32], n: usize) -> Vec<u32> {
    m.prefill(&ids[..ids.len() - 1], 0);
    let (mut cur, mut pos, mut out) = (*ids.last().unwrap(), ids.len() - 1, Vec::new());
    for _ in 0..n {
        cur = m.forward_id(cur, pos);
        pos += 1;
        out.push(cur);
    }
    out
}

/// The batched verify equals sequential decoding, and the state resumes exactly after every
/// accepted prefix.
fn verify_rows_equal_sequential_decode_and_every_accepted_prefix_resumes_exactly(m: &CudaSsm, ids: &[u32]) {
    let (m, ids) = (m, ids);
    let g = plain(m, ids, 10);
    let base = ids.len() - 1;
    for accepted in 0..=3usize {
        m.prefill(&ids[..ids.len() - 1], 0);
        // rows [cur, g0, g1, g2]: row i's argmax is g[i]
        let rows = [*ids.last().unwrap(), g[0], g[1], g[2]];
        let v = m.verify_ids(&rows, base).unwrap();
        assert_eq!(v, g[..4], "verify answers differ from sequential decoding");
        // commit `accepted` drafts and the verify's own token after them, then carry on one at a time
        let mut cur = v[accepted];
        let mut pos = base + accepted + 1;
        let mut out: Vec<u32> = g[..=accepted].to_vec();
        while out.len() < g.len() {
            cur = m.forward_id(cur, pos);
            pos += 1;
            out.push(cur);
        }
        assert_eq!(out, g, "continuation after accepting {accepted} drafts differs");
    }
    assert!(m.verify_stats().restores >= 3, "rollbacks were not exercised");
}

/// Keys and values past the accepted rows are overwritten by the next step, never read.
fn kv_rows_past_the_accepted_ones_are_overwritten_by_the_next_verify(m: &CudaSsm, ids: &[u32]) {
    let g = plain(m, ids, 12);
    let base = ids.len() - 1;
    m.prefill(&ids[..ids.len() - 1], 0);
    // a verify whose drafts are all wrong (stale rows after row 0), then the real continuation
    let junk = [*ids.last().unwrap(), 11, 22, 33];
    let v = m.verify_ids(&junk, base).unwrap();
    assert_eq!(v[0], g[0]);
    // commit only v[0]; next verify starts at base + 1 and must not see the junk keys
    let rows = [g[0], g[1], g[2], g[3]];
    let v2 = m.verify_ids(&rows, base + 1).unwrap();
    assert_eq!(v2, g[1..5]);
}

/// A draft-and-verify chain at every position emits what plain decoding emits.
fn forced_draft_and_verify_chain_emits_what_plain_decoding_emits(m: &CudaSsm, ids: &[u32]) {
    if !m.has_mtp_block() { eprintln!("no NextN block loaded: skipped"); return; }
    let want = plain(m, ids, 40);
    for depth in [1usize, 3, 7] {
        m.set_mtp_depth(depth);
        let before = m.mtp_stats();
        m.prefill(&ids[..ids.len() - 1], 0);
        let (mut cur, mut pos, mut out) = (*ids.last().unwrap(), ids.len() - 1, Vec::new());
        while out.len() < want.len() {
            // a plain step now and then: the draft block has to catch up over it
            let got = if out.len() % 11 == 10 { vec![m.forward_id(cur, pos)] } else { m.mtp_step(cur, pos).unwrap() };
            for t in got {
                pos += 1;
                out.push(t);
                cur = t;
            }
        }
        out.truncate(want.len());
        assert_eq!(out, want, "chain of {depth} drafts");
        let s = m.mtp_stats();
        let (steps, accepted) = (s.steps - before.steps, s.accepted - before.accepted);
        eprintln!("depth {depth}: steps {steps} accepted {accepted}");
        assert!(accepted > 0, "no draft was ever accepted at depth {depth}");
    }
}

#[test]
#[ignore = "needs a GPU and OJAS_TEST_QWEN35"]
fn speculative_decoding_on_a_real_model() {
    let Some((m, ids)) = load() else { eprintln!("OJAS_TEST_QWEN35 not set: skipped"); return };
    verify_rows_equal_sequential_decode_and_every_accepted_prefix_resumes_exactly(&m, &ids);
    kv_rows_past_the_accepted_ones_are_overwritten_by_the_next_verify(&m, &ids);
    forced_draft_and_verify_chain_emits_what_plain_decoding_emits(&m, &ids);
}
