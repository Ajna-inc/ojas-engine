//! Decode steps of the qwen35 decoder on made-up weights at a 27B file's shapes: one row at a time,
//! several rows in a verify, and verifies of which only some rows are kept, all to the same bits.
//! `cargo test --release -p ojas-cuda --test decode_steps -- --ignored --nocapture --test-threads=1`
mod synth_qwen35;
use ojas_core::Model;
use ojas_cuda::qwen35::{CudaSsm, CudaSsmOpts};

const VOCAB: u32 = 4096;

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

/// FNV of the bits, to compare builds.
fn hash(v: &[Vec<f32>]) -> u64 { v.iter().flatten().fold(0xcbf29ce484222325, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)) }

fn model() -> CudaSsm { model_of(1024) }

fn model_of(context: usize) -> CudaSsm {
    std::env::set_var("OJAS_SPEC_CUDA", "1");       // one-row steps then use the batch's matmuls
    let path = std::env::temp_dir().join(format!("decode_steps_{}_{:?}.gguf", std::process::id(), std::thread::current().id()));
    synth_qwen35::write(&path, 8);
    let mut g = ojas_formats::gguf::Gguf::open(path.to_str().unwrap()).unwrap();
    let m = CudaSsm::load_with(&mut g, CudaSsmOpts { context, ..Default::default() });
    std::fs::remove_file(&path).unwrap();
    m.unwrap()
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn steps_and_verifies_give_the_same_bits() {
    let m = model();
    let ids: Vec<u32> = (0..900).map(|i| (i * 1103 + 7) % VOCAB).collect();
    // prompts that end inside a split, close to its edge, with a handful of rows, with a last
    // chunk of 9 to 64; the empty one
    for start in [0usize, 5, 9, 33, 60, 64, 90, 333, 640] {
        const N: usize = 40;
        m.prefill(&ids[..start], 0);
        let (mut plain, mut next) = (Vec::new(), Vec::new());
        for i in start..start + N {
            next.push(m.decode_id(ids[i], i).unwrap());
            plain.push(m.last_logits().unwrap());
        }
        assert!(plain.iter().flatten().all(|v| v.is_finite()) && plain[0] != plain[1], "start {start}: logits that say nothing");
        println!("start {start}: hash {:016x}", hash(&plain));
        // verifies of 2..8 rows, `keep` of them accepted, each followed by a plain step
        for keep_all in [true, false] {
            m.prefill(&ids[..start], 0);
            let (mut at, mut rows) = (start, 2);
            while at + rows < start + N {
                let mut fed = ids[at..at + rows].to_vec();
                let keep = if keep_all { rows } else { 1 + (at * 5 + rows) % rows };
                for t in &mut fed[keep..] { *t = (*t + 1) % VOCAB; }        // rejected rows held other tokens
                let got = m.verify_ids(&fed, at).unwrap();
                assert_eq!(got[..keep], next[at - start..at - start + keep], "start {start}: {rows} rows at {at}");
                at += keep;
                m.decode_id(ids[at], at).unwrap();
                assert!(bits(&m.last_logits().unwrap()) == bits(&plain[at - start]), "start {start}: the step at {at} after {keep} of {rows} rows");
                at += 1;
                rows = 2 + (rows - 1) % 7;
            }
        }
    }
}

/// Plain steps, verifies of any width with any number of rows accepted, chunks fed in the middle of
/// a text and a restored state, in a mixed order: every answer is the one plain steps give.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn any_order_of_steps_gives_the_same_bits() { any_order(&model(), 8) }

/// The same with verifies of up to sixteen rows, as a draft model's blocks are checked.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn wide_verifies_give_the_same_bits() {
    let mut m = model();
    // a verify before that: nothing recorded for it may serve the ones after
    m.prefill(&[1, 2, 3], 0);
    m.verify_ids(&[4, 5, 6, 7], 3).unwrap();
    m.allow_wide_rows().unwrap();
    any_order(&m, 16)
}

fn any_order(m: &CudaSsm, most: usize) {
    const N: usize = 400;
    let ids: Vec<u32> = (0..N as u32 + 8).map(|i| (i * 1103 + 7) % VOCAB).collect();
    let mut seed = 5u32;
    let mut pick = |n: usize| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 12) as usize % n };
    for start in [0usize, 3, 70] {
        m.reset();
        if start > 0 { m.prefill(&ids[..start], 0); }
        let mut plain = Vec::new();
        let mut next = Vec::new();
        for i in start..N { next.push(m.decode_id(ids[i], i).unwrap()); plain.push(bits(&m.last_logits().unwrap())); }
        m.reset();
        if start > 0 { m.prefill(&ids[..start], 0); }
        let (mut at, mut saved, mut seen) = (start, None, [0usize; 4]);
        let step = |at: &mut usize, what: &str| {
            assert_eq!(m.decode_id(ids[*at], *at).unwrap(), next[*at - start], "start {start}: a step at {at} after {what}");
            assert!(bits(&m.last_logits().unwrap()) == plain[*at - start], "start {start}: a step at {at} after {what}");
            *at += 1;
        };
        while at + 20 < N {
            match pick(8) {
                0..=3 => {
                    let rows = 2 + pick(most - 1);
                    let keep = 1 + pick(rows);
                    let mut fed = ids[at..at + rows].to_vec();
                    for t in &mut fed[keep..] { *t = (*t + 1) % VOCAB; }
                    assert_eq!(m.verify_ids(&fed, at).unwrap()[..keep], next[at - start..at - start + keep], "start {start}: {rows} rows at {at}");
                    at += keep;
                    seen[0] += 1;
                }
                4..=5 => for _ in 0..1 + pick(10) { if at + 1 < N { step(&mut at, "steps"); } seen[1] += 1; },
                6 => {
                    // the state is saved where all rows fed count, and taken back after more of them
                    step(&mut at, "a verify");
                    m.save_state().unwrap();
                    saved = Some(at);
                    seen[2] += 1;
                }
                _ => if let Some(back) = saved.take() {
                    m.restore_state().unwrap();
                    at = back;
                    step(&mut at, "a restore");
                    seen[3] += 1;
                },
            }
        }
        assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
        println!("start {start}: {seen:?} verifies, steps, saves, restores");
    }
    // a chunk in the middle of a text starts from the state the steps left, kept rows included
    let run = |by_verify: bool| {
        m.reset();
        for i in 0..11 { m.decode_id(ids[i], i).unwrap(); }
        if by_verify {
            let mut fed = ids[11..19].to_vec();
            for t in &mut fed[5..] { *t = (*t + 1) % VOCAB; }
            m.verify_ids(&fed, 11).unwrap();
        } else {
            for i in 11..16 { m.decode_id(ids[i], i).unwrap(); }
        }
        m.prefill(&ids[16..56], 16);
        m.decode_id(ids[56], 56).unwrap();
        bits(&m.last_logits().unwrap())
    };
    assert!(run(false) == run(true), "a chunk after a verify");
}

/// Attention splits a row's keys by how many there are, and the split shows in the last bits. Around
/// the place where the splits double (2,048 keys) verifies still give the bits of single steps, and
/// neither depends on the context reserved.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn a_split_boundary_and_the_reserved_context_leave_the_bits() {
    let ids: Vec<u32> = (0..2080).map(|i| (i * 1103 + 7) % VOCAB).collect();
    let mut seen: Vec<Vec<Vec<u32>>> = Vec::new();
    for context in [2100usize, 4096, 16384] {
        let mut m = model_of(context);
        m.allow_wide_rows().unwrap();
        let start = 2030;
        m.prefill(&ids[..start], 0);
        let (mut next, mut plain) = (Vec::new(), Vec::new());
        for i in start..start + 40 { next.push(m.decode_id(ids[i], i).unwrap()); plain.push(bits(&m.last_logits().unwrap())); }
        for rows in 2..=16 {
            m.prefill(&ids[..start], 0);
            let mut at = start;
            while at + rows < start + 40 {
                assert_eq!(m.verify_ids(&ids[at..at + rows], at).unwrap(), next[at - start..at - start + rows], "context {context}: {rows} rows at {at}");
                at += rows;
                m.decode_id(ids[at], at).unwrap();
                assert!(bits(&m.last_logits().unwrap()) == plain[at - start], "context {context}: the step at {at} after {rows} rows");
                at += 1;
            }
        }
        seen.push(plain);
    }
    assert!(seen[0] == seen[1] && seen[1] == seen[2], "the reserved context changes the logits");
}
