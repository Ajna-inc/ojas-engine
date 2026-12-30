//! A whole model with NVFP4 weights gives the same logits every time. A fault that spoils one product in a hundred
//! passes a comparison of texts and not this. Needs a card of compute capability 12.0 and the model's files:
//! `OJAS_TEST_GGUF=... OJAS_NVFP4=... cargo test --release -p ojas-cuda --test nv4_model -- --ignored --nocapture --test-threads 1`
use ojas_cuda::{CudaSsm, CudaSsmOpts};
use std::hash::{Hash, Hasher};

fn hash(b: &[u8]) -> u64 { let mut h = std::collections::hash_map::DefaultHasher::new(); b.hash(&mut h); h.finish() }
fn bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() }
fn token(i: usize) -> u32 { (i as u32).wrapping_mul(2654435761) >> 8 & 0xffff }

#[test]
#[ignore = "needs a card of compute capability 12.0 and a model's files"]
fn steps_and_prompts_repeat_to_the_bit() {
    const N: usize = 1000;
    let (Ok(path), Ok(_)) = (std::env::var("OJAS_TEST_GGUF"), std::env::var("OJAS_NVFP4")) else {
        println!("skipped: OJAS_TEST_GGUF or OJAS_NVFP4 not set");
        return;
    };
    if let Ok(gpu) = ojas_cuda::CudaGpu::new(0) {
        let cc = gpu.properties().unwrap().compute_capability;
        if cc < (12, 0) { println!("skipped: compute capability {}.{} lacks the FP4 and FP8 conversion instructions (needs 12.0)", cc.0, cc.1); return; }
    }
    let mut g = ojas_formats::gguf::Gguf::open(&path).unwrap();
    let mut m = CudaSsm::load_with(&mut g, CudaSsmOpts { context: 8192, chunk: 4096, ..Default::default() }).unwrap();
    m.allow_wide_rows().unwrap();
    let ids: Vec<u32> = (0..4095).map(token).collect();
    let prompt = |n: usize| {
        let mut last = Vec::new();
        m.prompt_logits(&ids[..n], 0, &|r| r + 1 == n, &mut |_, l| { last = bytes(l); Ok(()) }).unwrap();
        hash(&last)
    };
    prompt(N);
    m.save_state().unwrap();
    let mut bad: Vec<String> = Vec::new();
    let check = |bad: &mut Vec<String>, what: String, rounds: usize, run: &dyn Fn() -> u64| {
        let first = run();
        let wrong = (1..rounds).filter(|_| run() != first).count();
        // the hash is for a comparison of runs with other settings, such as `OJAS_CUDA_OVERLAP`
        println!("{what}: {wrong} of {} differ, hash {first:016x}", rounds - 1);
        if wrong > 0 { bad.push(what); }
    };
    for rows in [16usize, 12, 8, 5, 2] {
        check(&mut bad, format!("{rows} rows"), if rows == 16 { 301 } else { 101 }, &|| {
            m.restore_state().unwrap();
            m.verify_ids(&ids[N..N + rows], N).unwrap();
            hash(&m.verify_logits(rows).unwrap())
        });
    }
    // a row's logits do not depend on how many run with it
    let row = |rows: usize| { m.restore_state().unwrap(); m.verify_ids(&ids[N..N + rows], N).unwrap(); m.verify_logits(1).unwrap() };
    let alone = { m.restore_state().unwrap(); bytes(&m.step_logits(ids[N], N).unwrap()) };
    for rows in [2usize, 5, 8, 9, 16] { println!("the first of {rows} rows as alone: {}", row(rows)[..alone.len()] == alone[..]); }
    // every row of verifies in a row, some of them taken back, against steps of one token
    m.restore_state().unwrap();
    let alone: Vec<Vec<u8>> = (N..N + 96).map(|i| bytes(&m.step_logits(ids[i], i).unwrap())).collect();
    m.restore_state().unwrap();
    let (mut at, mut wrong) = (N, 0);
    for (rows, taken) in [(16usize, 16usize), (16, 7), (8, 8), (12, 1), (5, 3), (16, 16), (2, 1), (9, 9), (16, 2), (7, 7), (1, 1), (16, 9)] {
        let logits = if rows == 1 { bytes(&m.step_logits(ids[at], at).unwrap()) } else { m.verify_ids(&ids[at..at + rows], at).unwrap(); m.verify_logits(rows).unwrap() };
        let each = logits.len() / rows;
        let off: Vec<usize> = (0..rows).filter(|r| logits[r * each..(r + 1) * each] != alone[at - N + r][..]).collect();
        if !off.is_empty() { wrong += 1; println!("{rows} rows at {at}: rows {off:?} are not those of single steps"); }
        at += taken;
    }
    println!("verifies unlike single steps: {wrong} of 12");
    if wrong > 0 { bad.push("rows against single steps".into()); }
    for (n, rounds) in [(4095usize, 41), (1024, 101), (300, 101), (100, 101)] { check(&mut bad, format!("a prompt of {n}"), rounds, &|| prompt(n)); }
    assert!(bad.is_empty(), "{bad:?}");
}
