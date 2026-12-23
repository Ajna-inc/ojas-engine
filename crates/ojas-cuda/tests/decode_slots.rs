//! Steps of several sequences at once on made-up weights at a 27B file's shapes: each sequence gets
//! the logits it gets alone, to the bit, whoever steps beside it.
//! `cargo test --release -p ojas-cuda --test decode_slots -- --ignored --nocapture --test-threads=1`
#[allow(dead_code)]
mod synth_qwen35;
use ojas_core::Model;
use ojas_cuda::qwen35::{CudaSsm, CudaSsmOpts, Run};

const VOCAB: u32 = 4096;
const SLOTS: usize = 8;

fn hash(v: &[f32]) -> u64 { v.iter().fold(0xcbf29ce484222325, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)) }

fn model(context: usize, slots: usize, layers: usize) -> CudaSsm {
    let path = std::env::temp_dir().join(format!("decode_slots_{}_{:?}.gguf", std::process::id(), std::thread::current().id()));
    synth_qwen35::write(&path, layers);
    let mut g = ojas_formats::gguf::Gguf::open(path.to_str().unwrap()).unwrap();
    let m = CudaSsm::load_with(&mut g, CudaSsmOpts { context, slots, ..Default::default() });
    std::fs::remove_file(&path).unwrap();
    m.unwrap()
}

fn with_draft(mut m: CudaSsm) -> CudaSsm {
    let path = std::env::temp_dir().join(format!("decode_slots_draft_{}_{:?}.gguf", std::process::id(), std::thread::current().id()));
    synth_qwen35::write_draft(&path, &[2, 4, 7]);
    let r = m.attach_dflash(&mut ojas_formats::gguf::Gguf::open(path.to_str().unwrap()).unwrap());
    std::fs::remove_file(&path).unwrap();
    r.unwrap();
    m
}

/// Sequence `s`'s token at `i`.
fn tok(s: usize, i: usize) -> u32 { ((i * 1103 + s * 577 + 7) % VOCAB as usize) as u32 }

/// What sequence `s` with a prompt of `start` tokens answers alone, in slot 0 through the
/// one-sequence step: `(argmax, hash of the logits)` for `n` steps.
fn alone(m: &CudaSsm, s: usize, start: usize, n: usize) -> Vec<(u32, u64)> {
    m.prefill(&(0..start).map(|i| tok(s, i)).collect::<Vec<_>>(), 0);
    (start..start + n).map(|i| {
        let t = m.decode_id(tok(s, i), i).unwrap();
        let l = m.last_logits().unwrap();
        assert!(l.iter().all(|v| v.is_finite()) && l.iter().any(|v| *v != l[0]), "logits that say nothing");
        (t, hash(&l))
    }).collect()
}

struct Pick(u32);
impl Pick { fn of(&mut self, n: usize) -> usize { self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223); (self.0 >> 12) as usize % n } }

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn a_sequence_gets_the_same_bits_in_any_company() {
    const CONTEXT: usize = 700;
    const N: usize = 60;
    let one = model(CONTEXT, 1, 8);
    assert_eq!(one.max_slots(), 1);
    // short, empty and long prompts, last chunks of a few rows, and one that ends where the cache does
    let starts = [0usize, 1, 5, 13, 40, 63, 300, 512, 530, CONTEXT - N];
    let want: Vec<Vec<(u32, u64)>> = starts.iter().enumerate().map(|(s, &p)| alone(&one, s, p, N)).collect();
    drop(one);
    let m = model(CONTEXT, SLOTS, 8);
    assert_eq!(m.max_slots(), SLOTS);
    // the model with slots gives its slot 0 the same through the one-sequence step
    assert!(alone(&m, 6, starts[6], N) == want[6], "slot 0 alone");

    // sequences come to a free slot at any time, sit idle for some steps, and leave early or at
    // the end; the slot then takes another, shorter or longer than the last
    let mut pick = Pick(5);
    let mut held: Vec<Option<(usize, usize)>> = vec![None; SLOTS];      // (sequence, steps done)
    let (mut widths, mut done, mut full) = ([0usize; SLOTS + 1], 0, 0);
    for round in 0..900 {
        let room = if round / 90 % 2 == 0 { SLOTS } else { 1 + round / 90 % SLOTS };
        if let Some(slot) = (0..SLOTS).find(|&s| held[s].is_none()) {
            if pick.of(3) == 0 && held.iter().flatten().count() < room {
                let s = pick.of(starts.len());
                assert!(m.prefill_slot(slot, &(0..starts[s]).map(|i| tok(s, i)).collect::<Vec<_>>(), 0));
                held[slot] = Some((s, 0));
            }
        }
        let mut steps: Vec<(usize, u32, usize)> = (0..SLOTS).filter_map(|slot| held[slot].map(|(s, n)| (slot, tok(s, starts[s] + n), starts[s] + n))).collect();
        steps.retain(|_| pick.of(10) > 0);
        if pick.of(2) == 0 { steps.reverse(); }
        if steps.is_empty() { continue; }
        widths[steps.len()] += 1;
        let got = m.decode_slots(&steps).unwrap();
        for (i, &(slot, _, pos)) in steps.iter().enumerate() {
            let (s, n) = held[slot].unwrap();
            let logits = m.slot_logits(i).unwrap();
            assert!((got[i], hash(&logits)) == want[s][n], "round {round}: sequence {s} at {pos} in slot {slot}, one of {}", steps.len());
            full += (pos + 1 == CONTEXT) as usize;
            held[slot] = if n + 1 == N || pick.of(80) == 0 { done += 1; None } else { Some((s, n + 1)) };
        }
    }
    println!("steps by rows {widths:?}, {done} sequences, {full} to the last cache row");
    assert!(widths[1..].iter().all(|&n| n > 0) && done > 30 && full > 0);
    assert!(m.decode_slots(&[(0, 1, 5)]).is_some() && !m.prefill_slot(SLOTS, &[1], 0));
}

/// Slot 0 changes between verifies, one-sequence steps and steps beside others.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn drafted_steps_and_shared_steps_take_turns() {
    const N: usize = 300;
    for wide in [false, true] {
        // a prompt of nine rows is itself a step of a few rows where those go up to sixteen
        let mut one = model(1024, 1, 8);
        if wide { one.allow_wide_rows().unwrap(); }
        let want: Vec<Vec<(u32, u64)>> = [70, 9].iter().enumerate().map(|(s, &p)| alone(&one, s, p, N)).collect();
        drop(one);
        let mut m = model(1024, 3, 8);
        if wide { m.allow_wide_rows().unwrap(); }
        m.prefill_slot(2, &(0..9).map(|i| tok(1, i)).collect::<Vec<_>>(), 0);
        m.prefill(&(0..70).map(|i| tok(0, i)).collect::<Vec<_>>(), 0);
        let (mut a, mut b, mut pick, mut seen) = (0usize, 0usize, Pick(9), [0; 4]);
        while a + 20 < N && b < N {
            let kind = pick.of(4);
            seen[kind] += 1;
            match kind {
                0 => {
                    let rows = 2 + pick.of(if wide { 15 } else { 7 });
                    let keep = 1 + pick.of(rows);
                    let fed: Vec<u32> = (0..rows).map(|j| (tok(0, 70 + a + j) + (j >= keep) as u32) % VOCAB).collect();
                    let got = m.verify_ids(&fed, 70 + a).unwrap();
                    for j in 0..keep { assert_eq!(got[j], want[0][a + j].0, "row {j} of a verify at {a}"); }
                    a += keep;
                }
                1 => {
                    let t = m.decode_id(tok(0, 70 + a), 70 + a).unwrap();
                    assert!((t, hash(&m.last_logits().unwrap())) == want[0][a], "a step at {a}");
                    a += 1;
                }
                2 => {
                    let got = m.decode_slots(&[(2, tok(1, 9 + b), 9 + b), (0, tok(0, 70 + a), 70 + a)]).unwrap();
                    assert!((got[0], hash(&m.slot_logits(0).unwrap())) == want[1][b] && (got[1], hash(&m.slot_logits(1).unwrap())) == want[0][a], "a shared step at {a}, {b}");
                    a += 1;
                    b += 1;
                }
                _ => {
                    let got = m.decode_slots(&[(2, tok(1, 9 + b), 9 + b)]).unwrap();
                    assert!((got[0], hash(&m.slot_logits(0).unwrap())) == want[1][b], "a step without slot 0 at {b}");
                    b += 1;
                }
            }
        }
        println!("wide {wide}: {seen:?} verifies, steps, shared steps, steps without slot 0");
        assert!(seen.iter().all(|&n| n > 5));
    }
}

/// Each sequence verifies a run of its own tokens, of which some may be wrong: the rows up to the
/// first wrong one, and all that follows, are what the sequence gets alone.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn a_run_of_rows_gets_the_same_bits_in_any_company() {
    const CONTEXT: usize = 2200;
    const N: usize = 160;
    // the second and third cross a doubling of the keys per split
    let starts = [0usize, 1980, 960, 77, 9, 300];
    for wide in [true, false] {
        let mut one = model(CONTEXT, 1, 8);
        if wide { one.allow_wide_rows().unwrap(); }
        let want: Vec<Vec<(u32, u64)>> = starts.iter().enumerate().map(|(s, &p)| alone(&one, s, p, N)).collect();
        drop(one);
        let mut m = model(CONTEXT, 5, 8);
        if wide { m.allow_wide_rows().unwrap(); }
        let most = m.run_rows();
        assert_eq!(most, if wide { 16 } else { 8 });
        let mut pick = Pick(3);
        let mut held: [Option<(usize, usize)>; 5] = [None; 5];
        let (mut rows_seen, mut wrong, mut done, mut singles, mut longest) = ([0usize; 17], 0, 0, 0, 0);
        for round in 0..700 {
            if let Some(slot) = (0..5).find(|&s| held[s].is_none()) {
                if pick.of(3) == 0 {
                    let s = pick.of(starts.len());
                    assert!(m.prefill_slot(slot, &(0..starts[s]).map(|i| tok(s, i)).collect::<Vec<_>>(), 0));
                    held[slot] = Some((s, 0));
                }
            }
            // slot 0 also goes on alone, by a step or a verify of its own
            if let (Some((s, n)), 0) = (held[0], pick.of(5)) {
                let at = starts[s] + n;
                if pick.of(2) == 0 {
                    assert!((m.decode_id(tok(s, at), at).unwrap(), hash(&m.last_logits().unwrap())) == want[s][n], "round {round}: a step of {s} at {at}");
                } else {
                    assert_eq!(m.verify_ids(&[tok(s, at), tok(s, at + 1) ^ 1], at).unwrap()[0], want[s][n].0, "round {round}: a verify of {s} at {at}");
                }
                singles += 1;
                held[0] = if n + 1 == N { None } else { Some((s, n + 1)) };
            }
            let (mut left, mut fed) = (most, Vec::new());
            for slot in 0..5 {
                let Some((s, n)) = held[slot] else { continue };
                if left == 0 || pick.of(8) == 0 { continue; }
                let rows = if pick.of(3) == 0 { 1 } else { 1 + pick.of(left) }.min(N - n);
                let keep = 1 + pick.of(rows);
                left -= rows;
                fed.push((slot, s, n, keep, (0..rows).map(|j| tok(s, starts[s] + n + j) ^ (j >= keep) as u32).collect::<Vec<u32>>()));
            }
            if fed.is_empty() { continue; }
            if pick.of(2) == 0 { fed.reverse(); }
            rows_seen[most - left] += 1;
            let runs: Vec<Run> = fed.iter().map(|(slot, s, n, _, t)| Run { slot: *slot, pos: starts[*s] + n, tokens: t }).collect();
            let got = m.step_runs(&runs).unwrap();
            for (i, (slot, s, n, keep, t)) in fed.iter().enumerate() {
                assert_eq!(got[i].len(), t.len());
                assert!(hash(&m.slot_logits(i).unwrap()) == want[*s][*n].1, "round {round}: sequence {s} at {} in slot {slot}, {} rows, {} runs", starts[*s] + n, t.len(), fed.len());
                for j in 0..*keep { assert_eq!(got[i][j], want[*s][n + j].0, "round {round}: row {j} of {} of sequence {s}", t.len()); }
                wrong += (*keep < t.len()) as usize;
                longest = longest.max(t.len());
                held[*slot] = if n + keep == N || pick.of(60) == 0 { done += 1; None } else { Some((*s, n + keep)) };
            }
        }
        println!("wide {wide}: steps by rows {rows_seen:?}, {wrong} runs with wrong rows, {done} sequences, {singles} one-sequence steps, longest run {longest}");
        assert!(rows_seen[1..=most].iter().all(|&n| n > 0) && wrong > 100 && done > 20 && singles > 50);
    }
}

/// Several sequences' drafts from one pass of the draft model are those it makes for each alone,
/// whichever way their rows came: prompts, waiting ones, steps, and runs with wrong rows. The
/// attention sums in another order there, so confidences are near and not equal.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn drafts_together_are_those_made_alone() {
    const N: usize = 90;
    const B: usize = 4;
    // the second goes past the draft model's window, the first begins without a prompt
    let starts = [1usize, 1000, 300, 40, 77];
    let one = with_draft(model(1400, 1, 8));
    let want: Vec<Vec<(Vec<u32>, Vec<f32>)>> = starts.iter().enumerate().map(|(s, &p)| {
        one.prefill(&(0..p).map(|i| tok(s, i)).collect::<Vec<_>>(), 0);
        (p..p + N).map(|i| {
            let d = one.dflash_draft(tok(s, i), i, B).unwrap().0;
            one.decode_id(tok(s, i), i).unwrap();
            (d.tokens, d.prob)
        }).collect()
    }).collect();
    drop(one);
    assert!(want[0].windows(2).filter(|w| w[0].0 != w[1].0).count() > N / 2, "drafts that do not follow the text");
    let m = with_draft(model(1400, 5, 8));
    assert_eq!(m.verify_slots_rows(), 16);
    let mut pick = Pick(11);
    let (mut same, mut all, mut off, mut lone) = (0, 0, 0f32, 0);
    for turn in 0..5 {
        let mut at = [None::<usize>; 5];
        let mut order: Vec<usize> = (0..5).collect();
        order.rotate_left(turn);
        let slot = |s: usize| (s + 2 * turn) % 5;
        for round in 0..400 {
            if let Some(&s) = order.first() {
                if round % 6 == 0 {
                    m.pause_prefill(round > 0);
                    m.prefill_slot(slot(s), &(0..starts[s]).map(|i| tok(s, i)).collect::<Vec<_>>(), 0);
                    m.pause_prefill(false);
                    order.remove(0);
                    // a prompt read in parts while the others go on
                    while m.prefill_paused() { m.pause_prefill(true); m.resume_prefill(); m.pause_prefill(false); draft_round(&m, &want, &starts, &mut at, &slot, &mut pick, &mut same, &mut all, &mut off, &mut lone, false); }
                    at[s] = Some(0);
                }
            }
            draft_round(&m, &want, &starts, &mut at, &slot, &mut pick, &mut same, &mut all, &mut off, &mut lone, true);
            if order.is_empty() && at.iter().all(|a| a.is_some_and(|n| n + B > N)) { break; }
        }
    }
    println!("{same} of {all} drafts the same, their confidences within {off}; {lone} one-sequence steps of slot 0");
    assert!(all > 1000 && same * 100 >= all * 98 && off < 0.05 && lone > 10);

    #[allow(clippy::too_many_arguments)]
    fn draft_round(m: &CudaSsm, want: &[Vec<(Vec<u32>, Vec<f32>)>], starts: &[usize], at: &mut [Option<usize>; 5], slot: &dyn Fn(usize) -> usize, pick: &mut Pick,
                   same: &mut usize, all: &mut usize, off: &mut f32, lone: &mut usize, alone: bool) {
        let live: Vec<(usize, usize)> = (0..5).filter_map(|s| at[s].map(|n| (s, n))).filter(|&(_, n)| n + B <= N).filter(|_| pick.of(6) > 0).collect();
        if live.is_empty() { return; }
        if pick.of(4) > 0 {
            let got = m.draft_together(&live.iter().map(|&(s, n)| (slot(s), tok(s, starts[s] + n), starts[s] + n)).collect::<Vec<_>>(), B - 1).unwrap();
            for (d, &(s, n)) in got.iter().zip(&live) {
                let (ids, prob) = &want[s][n];
                assert_eq!(d.len(), B - 1);
                for (j, &(t, p)) in d.iter().enumerate() {
                    *all += 1;
                    // past a draft that differs the two follow different paths
                    if t != ids[j] { break; }
                    *same += 1;
                    *off = off.max((p - prob[j]).abs());
                }
            }
        }
        for part in live.chunks(4) {
            let fed: Vec<(usize, usize, Vec<u32>)> = part.iter().map(|&(s, n)| {
                let rows = 1 + pick.of(B);
                let keep = 1 + pick.of(rows);
                (s, keep, (0..rows).map(|j| tok(s, starts[s] + n + j) ^ (j >= keep) as u32).collect())
            }).collect();
            m.step_runs(&fed.iter().map(|(s, _, t)| Run { slot: slot(*s), pos: starts[*s] + at[*s].unwrap(), tokens: t }).collect::<Vec<_>>()).unwrap();
            for (s, keep, _) in &fed { *at[*s].as_mut().unwrap() += keep; }
        }
        if let (true, Some(s)) = (alone && !m.prefill_paused() && pick.of(3) == 0, (0..5).find(|&s| slot(s) == 0)) {
            if let Some(n) = at[s].filter(|n| n + B <= N) {
                m.decode_id(tok(s, starts[s] + n), starts[s] + n).unwrap();
                at[s] = Some(n + 1);
                *lone += 1;
            }
        }
    }
}

/// A prompt that is read a few layers at a time, with steps of the others in between, leaves what
/// it leaves when read at once, and does not disturb them.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn a_prompt_that_waits_between_layers_changes_nothing() {
    const N: usize = 40;
    let starts = [20usize, 250, 700, 33];
    let one = model(1024, 1, 8);
    let want: Vec<Vec<(u32, u64)>> = starts.iter().enumerate().map(|(s, &p)| alone(&one, s, p, N)).collect();
    drop(one);
    let m = model(1024, 4, 8);
    // slot of a sequence, so that the waiting prompt is slot 0's too
    for turn in 0..4 {
        let slot = |s: usize| (s + turn) % 4;
        let ids = |s: usize| (0..starts[s]).map(|i| tok(s, i)).collect::<Vec<_>>();
        let mut at = [None, None, None, None];
        m.prefill_slot(slot(0), &ids(0), 0);
        at[0] = Some(0);
        let mut waits = 0;
        let step = |at: &mut [Option<usize>; 4]| {
            let live: Vec<usize> = (0..4).filter(|&s| at[s].is_some_and(|n| n < N)).collect();
            let steps: Vec<_> = live.iter().map(|&s| (slot(s), tok(s, starts[s] + at[s].unwrap()), starts[s] + at[s].unwrap())).collect();
            if steps.is_empty() { return; }
            let got = m.decode_slots(&steps).unwrap();
            for (i, &s) in live.iter().enumerate() {
                assert!((got[i], hash(&m.slot_logits(i).unwrap())) == want[s][at[s].unwrap()], "turn {turn}: sequence {s}, step {}", at[s].unwrap());
                *at[s].as_mut().unwrap() += 1;
            }
        };
        step(&mut at);
        for s in 1..4 {
            for (c, chunk) in ids(s).chunks(m.prefill_between()).enumerate() {
                m.pause_prefill(true);
                m.prefill_slot(slot(s), chunk, c * m.prefill_between());
                while m.prefill_paused() { waits += 1; step(&mut at); m.resume_prefill(); }
                m.pause_prefill(false);
            }
            at[s] = Some(0);
        }
        for _ in 0..N { step(&mut at); }
        // a prompt given up half way leaves nothing to the next in its slot
        m.pause_prefill(true);
        m.prefill_slot(slot(2), &ids(1), 0);
        assert!(m.prefill_paused());
        m.pause_prefill(false);
        m.prefill_slot(slot(2), &ids(3), 0);
        assert!(!m.prefill_paused());
        at = [None, None, None, None];
        let got = m.decode_slots(&[(slot(2), tok(3, starts[3]), starts[3])]).unwrap();
        assert_eq!(got[0], want[3][0].0, "after a prompt given up");
        println!("turn {turn}: {waits} waits");
        assert!(waits > 6 && at[0].is_none());
    }
}

/// Milliseconds a step by rows, beside those of a verify; no assertion on them. With
/// `OJAS_CUDA_PROFILE=1 OJAS_CUDA_GRAPH=0` the time of each kernel too.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn step_times() {
    let layers = 16;
    let m = model(4096, SLOTS, layers);
    for s in 0..SLOTS { m.prefill_slot(s, &(0..200).map(|i| tok(s, i)).collect::<Vec<_>>(), 0); }
    let time = |what: &str, f: &mut dyn FnMut(usize)| {
        for i in 0..5 { f(i); }
        m.profile_report("");
        let t = std::time::Instant::now();
        for i in 5..105 { f(i); }
        println!("{what}: {:.3} ms for {layers} layers", t.elapsed().as_secs_f64() * 10.0);
        m.profile_report(&format!("100 x {what}"));
    };
    time("one-sequence step", &mut |i| { m.decode_id(tok(0, 200 + i), 200 + i).unwrap(); });
    for rows in 1..=SLOTS {
        time(&format!("{rows} sequences"), &mut |i| { m.decode_slots(&(0..rows).map(|s| (s, tok(s, 200 + i), 200 + i)).collect::<Vec<_>>()).unwrap(); });
    }
    for (runs, rows) in [(4, 1), (2, 2), (4, 2), (2, 4), (8, 1)] {
        let mut at = 330 - 200;
        time(&format!("{runs} runs of {rows}, all right"), &mut |_| {
            at += rows;
            let t: Vec<Vec<u32>> = (0..runs).map(|s| (0..rows).map(|j| tok(s, 200 + at + j)).collect()).collect();
            m.step_runs(&(0..runs).map(|s| Run { slot: s, pos: 200 + at, tokens: &t[s] }).collect::<Vec<_>>()).unwrap();
        });
    }
    for rows in [4, 8] {
        time(&format!("verify of {rows}"), &mut |i| { m.verify_ids(&(0..rows).map(|j| tok(0, 300 + i * rows + j)).collect::<Vec<_>>(), 300 + i * rows).unwrap(); });
    }
}

/// Milliseconds of a draft pass by the sequences drafted for.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn draft_times() {
    let m = with_draft(model(4096, SLOTS, 8));
    for s in 0..SLOTS { m.prefill_slot(s, &(0..200).map(|i| tok(s, i)).collect::<Vec<_>>(), 0); }
    for users in [1, 2, 4, 8] {
        let seqs: Vec<_> = (0..users).map(|s| (s, tok(s, 200), 200)).collect();
        for _ in 0..5 { m.draft_together(&seqs, 3).unwrap(); }
        let t = std::time::Instant::now();
        for _ in 0..50 { m.draft_together(&seqs, 3).unwrap(); }
        println!("3 drafts for each of {users}: {:.3} ms for a draft model of two layers", t.elapsed().as_secs_f64() * 20.0);
    }
}
