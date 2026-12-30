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

fn model(context: usize, slots: usize, layers: usize) -> CudaSsm { model_with(CudaSsmOpts { context, slots, ..Default::default() }, layers) }

fn model_with(opts: CudaSsmOpts, layers: usize) -> CudaSsm {
    let path = std::env::temp_dir().join(format!("decode_slots_{}_{:?}.gguf", std::process::id(), std::thread::current().id()));
    synth_qwen35::write(&path, layers);
    let mut g = ojas_formats::gguf::Gguf::open(path.to_str().unwrap()).unwrap();
    let m = CudaSsm::load_with(&mut g, opts);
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
        let mut pools: Vec<usize> = Vec::new();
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
            if pools.last().is_none_or(|&p| p != m.kept_memory()) { pools.push(m.kept_memory()); }
        }
        println!("wide {wide}: steps by rows {rows_seen:?}, {wrong} runs with wrong rows, {done} sequences, {singles} one-sequence steps, longest run {longest}, bytes of kept rows {pools:?}");
        assert!(!wide || pools.iter().filter(|&&p| p > 0).count() > 1, "the pool of kept rows never grew");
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
            // to the bit what each gets in a pass of its own
            if pick.of(3) == 0 {
                for (d, &(s, n)) in got.iter().zip(&live) {
                    let own = m.draft_together(&[(slot(s), tok(s, starts[s] + n), starts[s] + n)], B - 1).unwrap();
                    let bits = |d: &[(u32, f32)]| d.iter().map(|t| (t.0, t.1.to_bits())).collect::<Vec<_>>();
                    assert_eq!(bits(&own[0]), bits(d), "sequence {s} at {n}, drafted for beside {}", live.len() - 1);
                }
            }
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
/// it leaves when read at once, and does not disturb them. Where it stops is set here for half of the
/// rounds, whose stops can so be counted, and left to the measured times for the others.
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
    for (turn, layers) in (0..4).flat_map(|t| [(t, Some(1 + t % 2)), (t, None)]) {
        m.stop_after(layers);
        let slot = |s: usize| (s + turn) % 4;
        let ids = |s: usize| (0..starts[s]).map(|i| tok(s, i)).collect::<Vec<_>>();
        let mut at = [None, None, None, None];
        m.prefill_slot(slot(0), &ids(0), 0);
        at[0] = Some(0);
        let (mut waits, mut stops) = (0, 0);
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
                stops += 8usize.div_ceil(layers.unwrap_or(8)) - 1;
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
        println!("turn {turn}, {layers:?} layers at a time: {waits} waits");
        assert!(at[0].is_none());
        if layers.is_some() { assert!(waits > 6 && waits == stops, "{waits} waits, {stops} stops"); }
    }
}

/// Parts of a prompt that keep to a time, and a short prompt read in the second pass while the chunk of another
/// waits, leave what the prompts leave when read at once; so do the drafts made from them.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn timed_parts_and_a_prompt_beside_a_waiting_one_change_nothing() {
    use std::time::Duration;
    const N: usize = 24;
    let starts = [20usize, 700, 650, 33, 9, 500];
    let one = with_draft(model(1024, 1, 8));
    let want: Vec<Vec<(u32, u64)>> = starts.iter().enumerate().map(|(s, &p)| alone(&one, s, p, N)).collect();
    drop(one);
    let m = with_draft(model(1024, 4, 8));
    let ids = |s: usize| (0..starts[s]).map(|i| tok(s, i)).collect::<Vec<_>>();
    assert!(m.prefill_aside_rows() > 0);
    let drafts = |slot: usize, s: usize| m.draft_slots(&[(slot, tok(s, starts[s]), starts[s])], 7).unwrap()[0].iter().map(|d| d.0).collect::<Vec<_>>();
    let mut made = Vec::new();
    for s in 0..6 {
        assert!(m.prefill_slot(1, &ids(s), 0));
        made.push(drafts(1, s));
    }
    let mut besides = 0;
    // the long prompt, the short one beside it and one that decodes, in all slots in turn
    for round in 0..24 {
        let (long, short) = (1 + round % 2, [3, 4, 5][round % 3]);
        let slot = |k: usize| (k + round) % 4;
        for s in 0..4 { m.reset_slot(s); }
        assert!(m.prefill_slot(slot(0), &ids(0), 0));
        let mut n = 0;
        let mut step = |n: &mut usize| {
            let got = m.decode_slots(&[(slot(0), tok(0, starts[0] + *n), starts[0] + *n)]).unwrap();
            assert!((got[0], hash(&m.slot_logits(0).unwrap())) == want[0][*n], "round {round}: the one that decodes, step {n}");
            *n = (*n + 1).min(N - 1);
        };
        let time = Duration::from_micros([1, 400, 1500][round / 3 % 3]);
        let mut read = false;
        for (c, chunk) in ids(long).chunks(m.prefill_between()).enumerate() {
            // a chunk may be begun with no layer done, but every turn after that brings it on
            assert!(m.prefill_within(time, round % 2 == 0));
            m.pause_prefill(true);
            assert!(m.prefill_slot(slot(1), chunk, c * m.prefill_between()));
            let mut parts = 0;
            m.prefill_within(time, true);
            while m.prefill_paused() {
                if n + 1 < N { step(&mut n); }
                parts += 1;
                if !read && parts > round % 5 {
                    // the short one comes, and is done before the long one goes on
                    read = true;
                    besides += 1;
                    assert!(m.prefill_aside(true) && !m.prefill_paused());
                    assert!(m.prefill_slot(slot(2), &ids(short), 0));
                    while m.prefill_paused() {
                        m.prefill_aside(false);
                        assert!(m.prefill_paused(), "the long one waits still");
                        if n + 1 < N { step(&mut n); }
                        m.prefill_aside(true);
                        m.resume_prefill();
                    }
                    m.prefill_aside(false);
                    if round % 4 == 1 {
                        let got = m.decode_slots(&[(slot(2), tok(short, starts[short]), starts[short])]).unwrap();
                        assert!((got[0], hash(&m.slot_logits(0).unwrap())) == want[short][0], "round {round}: the short one before the long one is done");
                    }
                }
                m.resume_prefill();
            }
            m.pause_prefill(false);
        }
        m.prefill_within(Duration::ZERO, true);
        assert!(read, "round {round}: the long one never waited");
        let from = usize::from(round % 4 == 1);
        if from == 0 { assert_eq!(drafts(slot(2), short), made[short], "round {round}: drafts of the short one"); }
        assert_eq!(drafts(slot(1), long), made[long], "round {round}: drafts of the long one");
        for i in 0..8 {
            let mut steps = vec![(slot(1), tok(long, starts[long] + i), starts[long] + i)];
            if i >= from { steps.push((slot(2), tok(short, starts[short] + i), starts[short] + i)); }
            let got = m.decode_slots(&steps).unwrap();
            assert!((got[0], hash(&m.slot_logits(0).unwrap())) == want[long][i], "round {round}: the long one, step {i}");
            if i >= from { assert!((got[1], hash(&m.slot_logits(1).unwrap())) == want[short][i], "round {round}: the short one, step {i}"); }
        }
    }
    println!("{besides} prompts beside a waiting one");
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

/// Prompts read in one pass, whole or a few layers at a time, leave what each leaves alone: the
/// same logits to the bit, and the same drafts.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn prompts_read_together_leave_what_they_leave_alone() {
    const N: usize = 6;
    let starts = [21usize, 17, 26, 30, 65, 19, 34, 64];
    let ids = |s: usize| (0..starts[s]).map(|i| tok(s, i)).collect::<Vec<u32>>();
    let model = |slots| with_draft(model_with(CudaSsmOpts { context: 1100, slots, chunk: 2048, ..Default::default() }, 8));
    let one = model(1);
    let want: Vec<(Vec<(u32, u64)>, Vec<u32>)> = (0..8).map(|s| {
        let bits = alone(&one, s, starts[s], N);
        one.prefill(&ids(s), 0);
        (bits, one.dflash_draft(tok(s, starts[s]), starts[s], 4).unwrap().0.tokens)
    }).collect();
    drop(one);
    let m = model(8);
    assert!(m.prefill_shares(&[17, 47]) && !m.prefill_shares(&[16, 20]) && !m.prefill_shares(&[17, 48]) && !m.prefill_shares(&[600, 65]) && !m.prefill_shares(&[1100, 1000]));
    let mut waits = 0;
    for (turn, together) in [&[0, 1, 2][..], &[3, 5], &[5, 6], &[4], &[1, 0], &[7], &[6, 3]].iter().enumerate() {
        for pause in [false, true] {
            let slot = |s: usize| (s + 3 * turn) % 8;
            // another sequence goes on between the parts
            let other = (0..8).find(|s| !together.contains(s) && starts[*s] < 100).unwrap();
            m.prefill_slot(slot(other), &ids(other), 0);
            for &s in *together { m.reset_slot(slot(s)); }
            let texts: Vec<Vec<u32>> = together.iter().map(|&s| ids(s)).collect();
            m.pause_prefill(pause);
            assert!(m.prefill_slots(&together.iter().zip(&texts).map(|(&s, t)| (slot(s), &t[..], 0)).collect::<Vec<_>>()));
            let step = |n: usize| {
                let got = m.decode_slots(&[(slot(other), tok(other, starts[other] + n), starts[other] + n)]).unwrap();
                assert!((got[0], hash(&m.slot_logits(0).unwrap())) == want[other].0[n], "step {n} beside {together:?}, pause {pause}");
            };
            let mut n = 0;
            while m.prefill_paused() {
                if n < N { step(n); }
                n += 1;
                m.resume_prefill();
            }
            m.pause_prefill(false);
            assert!(pause || n == 0);
            waits += n;
            // how often a pass waits is a matter of time, and one that is quick does not: the other goes on either way
            for i in n..N { step(i); }
            let seqs: Vec<_> = together.iter().map(|&s| (slot(s), tok(s, starts[s]), starts[s])).collect();
            let drafts = m.draft_slots(&seqs, 3).unwrap();
            for (d, &s) in drafts.iter().zip(*together) { assert_eq!(d.iter().map(|t| t.0).collect::<Vec<_>>(), want[s].1, "drafts after prompt {s} of {together:?}"); }
            for i in 0..N {
                let got = m.decode_slots(&together.iter().map(|&s| (slot(s), tok(s, starts[s] + i), starts[s] + i)).collect::<Vec<_>>()).unwrap();
                for (k, &s) in together.iter().enumerate() { assert!((got[k], hash(&m.slot_logits(k).unwrap())) == want[s].0[i], "step {i} after prompt {s} of {together:?}, pause {pause}"); }
            }
        }
    }
    // the first pass that may wait does, for nothing has been timed yet
    println!("{waits} waits");
    assert!(waits > 0);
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

/// The rows `tails` of several prompts read in one pass, after their other rows were read alone: the hidden
/// states of all of them, and of what each sequence reads next, are those it gets alone.
fn tails_together(m: &CudaSsm, tails: &[std::ops::Range<usize>]) {
    let none: [usize; 0] = [];
    let texts: Vec<Vec<u32>> = tails.iter().enumerate().map(|(s, t)| (0..t.end + 1).map(|i| tok(s, i)).collect()).collect();
    let prompts: Vec<_> = texts.iter().map(|ids| ojas_decision::PromptRows { ids, embedded: &[], positions: None }).collect();
    let reads: Vec<Vec<usize>> = tails.iter().map(|t| t.clone().collect()).collect();
    let ends: Vec<Vec<usize>> = tails.iter().map(|t| vec![t.end]).collect();
    let run = |which: &[usize]| {
        let job = |s: usize, span: std::ops::Range<usize>, read| ojas_decision::SlotPrefill { prompt: &prompts[s], span, slot: s, read };
        for &s in which {
            m.reset_slot(s);
            if tails[s].start > 0 { m.prefill_hidden_slots(&[job(s, 0..tails[s].start, &none)]).unwrap(); }
        }
        let mut out = m.prefill_hidden_slots(&which.iter().map(|&s| job(s, tails[s].clone(), &reads[s])).collect::<Vec<_>>()).unwrap();
        // the state they leave
        for (i, &s) in which.iter().enumerate() {
            let end = tails[s].end;
            out[i].extend(m.prefill_hidden_slots(&[job(s, end..end + 1, &ends[s])]).unwrap().remove(0));
        }
        out
    };
    let all: Vec<usize> = (0..tails.len()).collect();
    let both = run(&all);
    for &s in &all {
        let alone = run(&[s]).remove(0);
        assert!(alone.iter().flatten().any(|v| *v != 0.0) && alone.iter().flatten().all(|v| v.is_finite()));
        let differ = both[s].iter().flatten().zip(alone.iter().flatten()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("tails {tails:?}: {differ} values of sequence {s} unlike those it gets alone");
        assert!(differ == 0 && both[s].len() == alone.len());
    }
}

/// A few rows of several prompts in one pass, as many as a step takes.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn short_chunks_together_get_the_same_bits() {
    let m = model(700, SLOTS, 8);
    for tails in [vec![300..303, 520..525], vec![0..1, 40..47], vec![5..7, 64..65, 0..2, 511..514]] { tails_together(&m, &tails); }
}

/// The same on 4-bit weights, with more rows than a step has and long chunks among them.
#[test]
#[ignore = "requires a card of compute capability 12.0 and a model's files"]
fn four_bit_short_chunks_together_get_the_same_bits() {
    if !takes_four_bits() { return; }
    let Ok(path) = std::env::var("OJAS_TEST_GGUF") else { panic!("OJAS_TEST_GGUF names no model") };
    let mut m = CudaSsm::load_with(&mut ojas_formats::gguf::Gguf::open(&path).unwrap(), CudaSsmOpts { context: 1300, slots: 8, chunk: 1024, ..Default::default() }).unwrap();
    m.allow_wide_rows().unwrap();
    for tails in [vec![300..307, 520..525], vec![0..16, 40..56, 700..712], vec![10..15, 64..400, 0..2, 511..541], vec![0..900, 3..303]] { tails_together(&m, &tails); }
}

/// Whether the card has the instructions 4-bit weights need; says so if not.
fn takes_four_bits() -> bool {
    let cc = ojas_cuda::CudaGpu::new(0).expect("a CUDA box").properties().unwrap().compute_capability;
    if cc < (12, 0) { println!("skipped: compute capability {}.{} lacks the FP4 and FP8 conversion instructions (needs 12.0)", cc.0, cc.1); }
    cc >= (12, 0)
}

/// On 4-bit weights, which only the newest cards take, so with a real model's: `OJAS_TEST_GGUF`, with
/// the weights in `OJAS_NVFP4`. Runs of rows in steps of every width, and prompts read in one pass,
/// give each sequence what it gets alone, to the bit.
#[test]
#[ignore = "requires a card of compute capability 12.0 and a model's files"]
fn four_bit_sequences_get_the_same_bits_in_any_company() {
    if !takes_four_bits() { return; }
    let Ok(path) = std::env::var("OJAS_TEST_GGUF") else { panic!("OJAS_TEST_GGUF names no model") };
    const N: usize = 90;
    let starts = [21usize, 1100, 40, 300, 9, 0, 18, 64];
    let ids = |s: usize| (0..starts[s]).map(|i| tok(s, i)).collect::<Vec<u32>>();
    let m = CudaSsm::load_with(&mut ojas_formats::gguf::Gguf::open(&path).unwrap(), CudaSsmOpts { context: 1300, slots: 8, chunk: 1024, ..Default::default() }).unwrap();
    let want: Vec<Vec<(u32, u64)>> = (0..8).map(|s| alone(&m, s, starts[s], N)).collect();
    let most = m.decode_slots_most();
    assert!(most >= 16);
    let (mut pick, mut rows_seen, mut wrong) = (Pick(11), vec![0usize; most + 1], 0);
    for round in 0..4 {
        for s in 0..8 { m.reset_slot(s); }
        let slot = |s: usize| (s + 3 * round) % 8;
        let texts: Vec<Vec<u32>> = (0..8).map(ids).collect();
        // long and short prompts have products of their own, and so passes of their own
        let shared = [0usize, 2, 6, 7];
        assert!(!m.prefill_shares(&[starts[2], starts[3]]) && m.prefill_shares(&[starts[3], starts[3]]) && m.prefill_shares(&shared.map(|s| starts[s])));
        assert!(m.prefill_slots(&shared.map(|s| (slot(s), &texts[s][..], 0))));
        for s in [1, 3, 4] { assert!(m.prefill_slot(slot(s), &texts[s], 0)); }
        let mut at = [0usize; 8];
        while at.iter().any(|&n| n < N) {
            let (mut left, mut fed) = (1 + pick.of(most), Vec::new());
            for k in 0..8 {
                let s = (k + pick.of(8)) % 8;
                if left == 0 || at[s] == N || fed.iter().any(|f: &(usize, usize, Vec<u32>)| f.0 == s) { continue; }
                let rows = (1 + pick.of(left.min(8))).min(N - at[s]);
                let keep = 1 + pick.of(rows);
                left -= rows;
                fed.push((s, keep, (0..rows).map(|j| tok(s, starts[s] + at[s] + j) ^ (j >= keep) as u32).collect()));
            }
            if fed.is_empty() { continue; }
            rows_seen[fed.iter().map(|f| f.2.len()).sum::<usize>()] += 1;
            let runs: Vec<Run> = fed.iter().map(|(s, _, t)| Run { slot: slot(*s), pos: starts[*s] + at[*s], tokens: t }).collect();
            let got = m.step_runs(&runs).unwrap();
            for (i, (s, keep, t)) in fed.iter().enumerate() {
                assert!(hash(&m.slot_logits(i).unwrap()) == want[*s][at[*s]].1, "round {round}: sequence {s} at {}, {} rows of {runs}", starts[*s] + at[*s], t.len(), runs = fed.iter().map(|f| f.2.len()).sum::<usize>());
                for j in 0..*keep { assert_eq!(got[i][j], want[*s][at[*s] + j].0, "round {round}: row {j} of {} of sequence {s}", t.len()); }
                wrong += (*keep < t.len()) as usize;
                at[*s] += keep;
            }
        }
    }
    println!("4-bit: steps by rows {rows_seen:?}, {wrong} runs with wrong rows");
    let mut line = Vec::new();
    for rows in [1usize, 8, 9, 12, 16, 17, 20, 24, 25, 28, 32].into_iter().filter(|&r| r <= most) {
        // one row a sequence and the rest shared out
        let users = rows.min(8);
        let texts: Vec<Vec<u32>> = (0..users).map(|s| (0..rows / users + (s < rows % users) as usize).map(|j| tok(s, starts[s] + j)).collect()).collect();
        let mut took: Vec<f64> = (0..24).map(|_| {
            let t = std::time::Instant::now();
            m.step_runs(&texts.iter().enumerate().map(|(s, t)| Run { slot: s, pos: 1200, tokens: t }).collect::<Vec<_>>()).unwrap();
            t.elapsed().as_secs_f64() * 1e3
        }).skip(4).collect();
        took.sort_by(f64::total_cmp);
        line.push(format!("{rows}: {:.2}", took[10]));
    }
    println!("ms a step at 1,200 tokens, by rows: {}", line.join(", "));
    assert!(wrong > 50 && rows_seen[1..].iter().filter(|&&n| n > 0).count() >= most - 4);
}

/// Up to `most` of a model's many slots step at once, some of them with drafts, and each sequence
/// gets what it gets alone.
fn many(m: &CudaSsm, slots: usize, most: usize) {
    const N: usize = 40;
    let starts = [21usize, 40, 9, 0, 18, 64, 130];
    assert_eq!((m.max_slots(), m.decode_slots_most()), (slots, most));
    let want: Vec<Vec<(u32, u64)>> = starts.iter().enumerate().map(|(s, &p)| alone(m, s, p, N)).collect();
    let (mut pick, mut widths, mut tops) = (Pick(23), vec![0usize; most + 1], 0);
    for round in 0..2 {
        let of = |slot: usize| (slot * 3 + round) % starts.len();
        for slot in 0..slots {
            m.reset_slot(slot);
            if starts[of(slot)] > 0 { assert!(m.prefill_slot(slot, &(0..starts[of(slot)]).map(|i| tok(of(slot), i)).collect::<Vec<_>>(), 0)); }
        }
        let mut at = vec![0usize; slots];
        while at.iter().filter(|&&n| n < N).count() > slots / 2 {
            let all = pick.of(2) == 0;
            let mut live: Vec<usize> = (0..slots).filter(|&s| at[s] < N && (all || pick.of(12) > 0)).collect();
            let by = pick.of(live.len().max(1));
            live.rotate_left(by);
            live.truncate(if pick.of(3) == 0 { 1 + pick.of(most) } else { most });
            if live.is_empty() { continue; }
            widths[live.len()] += 1;
            // the first has a second row, a wrong one, where a step with drafts has room for it
            let tokens: Vec<Vec<u32>> = live.iter().enumerate().map(|(i, &s)| {
                let t = |j| tok(of(s), starts[of(s)] + at[s] + j);
                if i == 0 && live.len() < m.run_rows() { vec![t(0), t(1) ^ 1] } else { vec![t(0)] }
            }).collect();
            let runs: Vec<Run> = live.iter().zip(&tokens).map(|(&s, t)| Run { slot: s, pos: starts[of(s)] + at[s], tokens: t }).collect();
            let got = m.step_runs(&runs).unwrap();
            for (i, &s) in live.iter().enumerate() {
                let logits = m.slot_logits(i).unwrap();
                assert!((got[i][0], hash(&logits)) == want[of(s)][at[s]], "sequence {} at {} in slot {s}, one of {}", of(s), at[s], live.len());
                if let Some(top) = m.run_top(i, 0) {
                    let least = top.iter().map(|t| t.1).fold(f32::INFINITY, f32::min);
                    let all: Vec<(u32, f32)> = logits.iter().enumerate().filter(|v| *v.1 >= least).map(|(i, v)| (i as u32, *v)).collect();
                    assert!(top == all, "the largest logits of sequence {}: {} of {}", of(s), top.len(), all.len());
                    tops += 1;
                }
                at[s] += 1;
            }
        }
    }
    println!("{slots} slots: steps by sequences {widths:?}, {tops} rows of largest logits");
    assert!(tops > 100);
    assert!(widths[most] > 20);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn many_slots_get_the_same_bits() {
    for wide in [true, false] {
        let mut m = model(300, 20, 8);
        if wide { m.allow_wide_rows().unwrap(); }
        many(&m, 20, if wide { 16 } else { 8 });
    }
}

#[test]
#[ignore = "requires a card of compute capability 12.0 and a model's files"]
fn four_bit_steps_of_many_sequences_give_the_same_bits() {
    if !takes_four_bits() { return; }
    let Ok(path) = std::env::var("OJAS_TEST_GGUF") else { panic!("OJAS_TEST_GGUF names no model") };
    let m = CudaSsm::load_with(&mut ojas_formats::gguf::Gguf::open(&path).unwrap(), CudaSsmOpts { context: 256, slots: 32, ..Default::default() }).unwrap();
    many(&m, 32, 32);
}

/// The same prompts, read alone and together again and again, leave the same bits every time.
#[test]
#[ignore = "requires a card of compute capability 12.0 and a model's files"]
fn four_bit_prompts_repeat_to_the_bit() {
    if !takes_four_bits() { return; }
    let Ok(path) = std::env::var("OJAS_TEST_GGUF") else { panic!("OJAS_TEST_GGUF names no model") };
    let m = CudaSsm::load_with(&mut ojas_formats::gguf::Gguf::open(&path).unwrap(), CudaSsmOpts { context: 1300, slots: 8, chunk: 1024, ..Default::default() }).unwrap();
    let starts = [21usize, 520, 25, 30, 27, 40, 129, 300];
    let texts: Vec<Vec<u32>> = (0..8).map(|s| (0..starts[s]).map(|i| tok(s, i)).collect()).collect();
    let first = |slots: &[usize]| {
        let got = m.decode_slots(&slots.iter().map(|&s| (s, tok(s, starts[s]), starts[s])).collect::<Vec<_>>()).unwrap();
        (0..slots.len()).map(|i| (got[i], hash(&m.slot_logits(i).unwrap()))).collect::<Vec<_>>()
    };
    // the short ones are more than 256 rows together, and none of them alone
    let together = |s: &[usize]| assert!(m.prefill_slots(&s.iter().map(|&s| (s, &texts[s][..], 0)).collect::<Vec<_>>()));
    let all: Vec<usize> = (0..8).collect();
    let want: Vec<(u32, u64)> = all.iter().map(|&s| { m.reset_slot(s); assert!(m.prefill_slot(s, &texts[s], 0)); first(&[s])[0] }).collect();
    let (mut off, mut kinds) = (Vec::new(), [0usize; 4]);
    let t0 = std::time::Instant::now();
    for round in 0.. {
        if t0.elapsed().as_secs() > 60 { break; }
        let kind = round % 4;
        kinds[kind] += 1;
        for s in 0..8 { m.reset_slot(s); }
        let got = match kind {
            0 => { for s in 0..8 { assert!(m.prefill_slot(s, &texts[s], 0)); } first(&all) }
            1 => { together(&[1, 7]); together(&[0, 2, 3, 4, 5, 6]); first(&all) }
            2 => { together(&[1, 7]); together(&[0, 2, 3, 4, 5, 6]); all.iter().map(|&s| first(&[s])[0]).collect() }
            _ => {
                // the others' rows wait between layers while the first decodes
                assert!(m.prefill_slot(0, &texts[0], 0));
                m.pause_prefill(true);
                together(&[1, 7]);
                let mut head = None;
                let mut n = 0;
                while m.prefill_paused() {
                    if head.is_none() { head = Some(first(&[0])[0]); } else { m.decode_slots(&[(0, tok(0, starts[0] + n), starts[0] + n)]).unwrap(); }
                    n += 1;
                    m.resume_prefill();
                }
                m.pause_prefill(false);
                let mut got = vec![head.unwrap()];
                together(&[2, 3, 4, 5, 6]);
                got.extend(first(&(1..8).collect::<Vec<_>>()));
                got
            }
        };
        for s in 0..8 { if got[s] != want[s] { off.push((round, kind, s)); } }
    }
    println!("{kinds:?} rounds; (round, kind, sequence) that differ: {off:?}");
    assert!(off.is_empty());
}

/// Keys that come by pages: sequences grow over the ends of pages, end, and leave their pages to
/// others, on a card that has no room for all. Each gets the bits it gets alone in caches that are whole.
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn keys_that_come_by_pages_give_the_same_bits() {
    const N: usize = 90;
    for context in [2560usize, 3072] {
        let starts = [0usize, 5, 700, 870, 950, 1000, 1023, 1980, 2040, context - N];
        let one = model(context, 1, 8);
        assert_eq!(one.key_memory().0, one.key_memory().1, "one slot has its cache whole");
        let want: Vec<Vec<(u32, u64)>> = starts.iter().enumerate().map(|(s, &p)| alone(&one, s, p, N)).collect();
        drop(one);
        let m = with_draft(model(context, 6, 8));
        let (none, all) = m.key_memory();
        assert_eq!(none, 0, "pages before any sequence");
        assert!(alone(&m, 5, starts[5], N) == want[5], "slot 0 alone");
        m.release_slot(0);
        let limit = all * 2 / 5;
        m.limit_key_memory(limit);
        let mut pick = Pick(77);
        let mut held: Vec<Option<(usize, usize)>> = vec![None; 6];      // (sequence, steps done)
        let (mut refused, mut ended, mut drafted, mut most) = (0, 0, 0, 0);
        for round in 0..2200 {
            // smaller rows, larger pages for their number: fewer sequences at once, which take more rounds
            if round >= 1100 && ended > 40 && refused > 20 && drafted > 300 { break; }
            if let Some(slot) = (0..6).find(|&s| held[s].is_none()) {
                let s = pick.of(starts.len());
                if m.hold_slot(slot, starts[s] + N) {
                    assert!(m.prefill_slot(slot, &(0..starts[s]).map(|i| tok(s, i)).collect::<Vec<_>>(), 0));
                    held[slot] = Some((s, 0));
                } else {
                    refused += 1;
                    assert!(held.iter().any(Option::is_some), "a sequence that fits alone was refused");
                }
            }
            let live: Vec<usize> = (0..6).filter(|&s| held[s].is_some()).collect();
            if live.is_empty() { continue; }
            if round % 3 == 0 {
                let seqs: Vec<(usize, u32, usize)> = live.iter().map(|&s| { let (q, n) = held[s].unwrap(); (s, tok(q, starts[q] + n), starts[q] + n) }).filter(|s| s.2 + 8 <= context).collect();
                if !seqs.is_empty() { assert_eq!(m.draft_slots(&seqs, 7).unwrap().len(), seqs.len()); drafted += seqs.len(); }
            }
            let steps: Vec<(usize, u32, usize)> = live.iter().map(|&s| { let (q, n) = held[s].unwrap(); (s, tok(q, starts[q] + n), starts[q] + n) }).collect();
            let got = m.decode_slots(&steps).unwrap();
            for (i, &s) in live.iter().enumerate() {
                let (q, n) = held[s].unwrap();
                assert!((got[i], hash(&m.slot_logits(i).unwrap())) == want[q][n], "context {context}, round {round}: sequence {q} at {} in slot {s}", starts[q] + n);
                held[s] = Some((q, n + 1));
                if n + 1 == N || pick.of(120) == 0 { m.release_slot(s); held[s] = None; ended += 1; }
            }
            most = most.max(m.key_memory().0);
            assert!(m.key_memory().0 <= limit.max(none), "{} bytes of keys, {limit} allowed", m.key_memory().0);
        }
        println!("context {context}: {ended} sequences ended, {refused} times one had to wait, {drafted} drafts, at most {} of {} MB", most >> 20, all >> 20);
        assert!(ended > 40 && refused > 20 && drafted > 300);
    }
}
