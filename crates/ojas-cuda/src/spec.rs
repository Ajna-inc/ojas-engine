//! Drafted-and-verified decoding, the parts that do not depend on a particular model.
//!
//! A step feeds the target `[cur, d_0, .., d_{k-1}]` (M = k + 1 rows) in one pass. Row `i`'s
//! argmax is the token the target would emit after input row `i`, so draft `d_j` is right when
//! it equals row `j`'s argmax, and the longest run of right drafts plus the argmax after it are
//! all emitted: the output is exactly what plain greedy decoding gives, only found in fewer
//! passes. What this module holds:
//!
//! * [`Drafter`], and [`PromptLookup`] (an n-gram copy from the text so far, no model);
//! * [`accept_chain`], the greedy acceptance rule;
//! * [`SpecStats`], acceptance counted per draft position, conditioned on the earlier ones;
//! * [`SnapRing`], per-row snapshots of a recurrent state on the device and the restore of the
//!   one a rejection needs (the kernels that fill it are `deltanet_fused_snap` and
//!   `conv1d_prefill_snap`); attention keys and values are addressed by position, so a rejected
//!   row needs no copy back, only the position counter ([`CommitPlan`]);
//! * [`argmax_rows`], every verify row's argmax on the device;
//! * [`ExpertUnion`], which experts the rows of a verify step touch, in a routed layer.
use crate::device::CudaGpu;
use anyhow::{ensure, Result};
use ojas_core::{Device, KernelRuntime};
use std::collections::BTreeSet;

type Buf = <CudaGpu as Device>::Buf;
type Enc = <CudaGpu as Device>::Enc;

/// A source of draft tokens for a greedy verify step.
pub trait Drafter {
    /// Up to `max` tokens expected to follow `history` (prompt plus everything emitted so far).
    /// An empty answer means "no draft this step": the caller then does a plain step.
    fn draft(&mut self, history: &[u32], max: usize) -> Vec<u32>;
    /// Tell the drafter what a verify step decided, for drafters that learn (default: nothing).
    fn feedback(&mut self, _proposed: usize, _accepted: usize) {}
}

/// Copy the continuation of the most recent earlier occurrence of the last `n` tokens, trying
/// the longest `n` first. Needs at least `min_ngram` matching tokens: a shorter match on novel
/// text predicts a different continuation, so the verify pass would be wasted.
#[derive(Clone, Debug)]
pub struct PromptLookup {
    pub min_ngram: usize,
    pub max_ngram: usize,
}

impl Default for PromptLookup {
    fn default() -> Self {
        PromptLookup { min_ngram: 3, max_ngram: 4 }
    }
}

impl Drafter for PromptLookup {
    fn draft(&mut self, history: &[u32], max: usize) -> Vec<u32> {
        let (lo, hi_n) = (self.min_ngram.max(1), self.max_ngram.max(self.min_ngram.max(1)));
        for n in (lo..=hi_n).rev() {
            if history.len() < n + 1 {
                continue;
            }
            let suf = &history[history.len() - n..];
            for start in (0..history.len() - n).rev() {
                if &history[start..start + n] == suf {
                    let from = start + n;
                    let end = (from + max).min(history.len());
                    if end > from {
                        return history[from..end].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

/// What a verify step decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted {
    /// How many drafts matched.
    pub accepted: usize,
    /// Tokens to emit: the matched drafts and the target's own token after them (so 1..=k+1).
    pub emitted: Vec<u32>,
}

/// Greedy acceptance. `verify[i]` is the argmax after input row `i`; `verify.len()` must be
/// `drafts.len() + 1`.
pub fn accept_chain(drafts: &[u32], verify: &[u32]) -> Result<Accepted> {
    ensure!(verify.len() == drafts.len() + 1, "{} verify rows for {} drafts", verify.len(), drafts.len());
    let accepted = drafts.iter().zip(verify).take_while(|(d, v)| d == v).count();
    Ok(Accepted { accepted, emitted: verify[..=accepted].to_vec() })
}

/// Cut `emitted` after the first stop token (kept, as plain decoding emits it). Tokens past it
/// were computed from a state the stop already ended, so they must not be committed.
pub fn truncate_at_stop(emitted: &mut Vec<u32>, is_stop: impl Fn(u32) -> bool) -> bool {
    match emitted.iter().position(|&t| is_stop(t)) {
        Some(i) => {
            emitted.truncate(i + 1);
            true
        }
        None => false,
    }
}

/// Where each piece of state stands after a verify step of `rows` rows from position `base`
/// that emitted `emitted` tokens (`emitted = accepted + 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitPlan {
    /// The next token's position. Keys and values written at or past it are stale and are
    /// overwritten by the next step, never read (attention is bounded by the position).
    pub next_pos: usize,
    /// The recurrent state to resume from is the one after input row `state_row`: the
    /// snapshot of that row, or the live state when it is the last row (`None`).
    pub restore_row: Option<usize>,
}

impl CommitPlan {
    pub fn new(base: usize, rows: usize, emitted: usize) -> Result<CommitPlan> {
        ensure!(rows >= 1 && (1..=rows).contains(&emitted), "{emitted} tokens emitted by a {rows}-row step");
        let a = emitted - 1;
        Ok(CommitPlan { next_pos: base + emitted, restore_row: if a + 1 == rows { None } else { Some(a) } })
    }
}

/// Counters for a speculative run. Acceptance is per draft position and conditional: position
/// `j` counts only the steps where drafts `0..j` were all right, so the rates are not blended.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecStats {
    /// steps that carried at least one draft
    pub steps: u64,
    /// plain steps (no draft proposed)
    pub plain_steps: u64,
    /// `reached[j]`: steps in which draft `j` was judged (drafts `0..j` were right)
    pub reached: Vec<u64>,
    /// `hit[j]`: of those, how many had draft `j` right
    pub hit: Vec<u64>,
    pub proposed: u64,
    pub accepted: u64,
    pub emitted: u64,
    /// steps that needed a state restore
    pub rollbacks: u64,
    /// bytes copied by those restores
    pub restore_bytes: u64,
}

impl SpecStats {
    pub fn record_plain(&mut self) {
        self.plain_steps += 1;
        self.emitted += 1;
    }

    pub fn record(&mut self, proposed: usize, a: &Accepted) {
        if proposed == 0 {
            return self.record_plain();
        }
        self.steps += 1;
        self.proposed += proposed as u64;
        self.accepted += a.accepted as u64;
        self.emitted += a.emitted.len() as u64;
        if self.reached.len() < proposed {
            self.reached.resize(proposed, 0);
            self.hit.resize(proposed, 0);
        }
        // draft j is judged iff drafts 0..j were right; the first wrong one is judged too
        for j in 0..=a.accepted.min(proposed - 1) {
            self.reached[j] += 1;
            if j < a.accepted {
                self.hit[j] += 1;
            }
        }
        if a.accepted < proposed {
            self.rollbacks += 1;
        }
    }

    /// Acceptance of draft `j` given the earlier ones were right (`None` when never judged).
    pub fn conditional_rate(&self, j: usize) -> Option<f64> {
        match self.reached.get(j) {
            Some(&r) if r > 0 => Some(self.hit[j] as f64 / r as f64),
            _ => None,
        }
    }

    /// Tokens emitted per pass over the model, plain and speculative steps together.
    pub fn tokens_per_pass(&self) -> f64 {
        let passes = self.steps + self.plain_steps;
        if passes == 0 { 0.0 } else { self.emitted as f64 / passes as f64 }
    }
}

/// Per-row snapshots of a recurrent state on the device: row `t` holds the state after input row
/// `t` of the verify step, for `t` in `0..rows - 1` (the last row's state is the live one).
pub struct SnapRing {
    buf: Buf,
    /// floats per snapshot row
    pub stride: usize,
    pub kept: usize,
}

impl SnapRing {
    pub fn prepare(gpu: &mut CudaGpu) -> Result<()> {
        gpu.ensure_family("spec")
    }

    /// Room for the snapshots of a step of up to `max_rows` rows, each `stride` floats.
    pub fn new(gpu: &CudaGpu, max_rows: usize, stride: usize) -> Result<SnapRing> {
        ensure!(max_rows >= 2 && stride > 0, "a snapshot ring needs 2+ rows");
        Ok(SnapRing { buf: gpu.alloc((max_rows - 1) * stride), stride, kept: max_rows - 1 })
    }

    pub fn buffer(&self) -> &Buf {
        &self.buf
    }

    /// Copy snapshot `row` over the live state at `live_off` bytes into `live`. Returns the
    /// bytes copied.
    pub fn restore(&self, gpu: &CudaGpu, enc: &Enc, live: &Buf, live_off: u64, row: usize) -> Result<u64> {
        ensure!(row < self.kept, "snapshot row {row} of {}", self.kept);
        let n = self.stride;
        gpu.dispatch(enc, "spec_copy_f32", &[(live, live_off), (&self.buf, (row * self.stride * 4) as u64)], &[n as u32],
                     [n.div_ceil(256).min(4096) as u32, 1, 1], [256, 1, 1])?;
        Ok(n as u64 * 4)
    }
}

/// `out[r]` = argmax (lowest index among equals) of `logits[r * ld .. r * ld + n)`, for `rows` rows.
pub fn argmax_rows(gpu: &CudaGpu, enc: &Enc, logits: &Buf, out: &Buf, rows: usize, n: usize, ld: usize) -> Result<()> {
    ensure!(rows > 0 && n > 0 && ld >= n, "argmax_rows: {rows} rows of {n} (stride {ld})");
    gpu.dispatch(enc, "spec_argmax_rows", &[(logits, 0), (out, 0)], &[n as u32, ld as u32], [rows as u32, 1, 1], [1024, 1, 1])
}

/// Which experts the rows of one verify step route to in one layer. Reading the union once is
/// what a batched step pays for the routed weights; the sum over rows is what separate steps
/// would pay, so `union_size / sum_sizes` is the share of expert reads speculation saves.
#[derive(Clone, Debug, Default)]
pub struct ExpertUnion {
    rows: Vec<BTreeSet<u32>>,
}

impl ExpertUnion {
    pub fn add_row(&mut self, experts: &[u32]) {
        self.rows.push(experts.iter().copied().collect());
    }

    pub fn union_size(&self) -> usize {
        self.rows.iter().flatten().collect::<BTreeSet<_>>().len()
    }

    pub fn sum_sizes(&self) -> usize {
        self.rows.iter().map(|r| r.len()).sum()
    }

    /// Experts shared by row `i` and row `i + 1`, summed over adjacent pairs.
    pub fn adjacent_reuse(&self) -> usize {
        self.rows.windows(2).map(|w| w[0].intersection(&w[1]).count()).sum()
    }

    /// Distinct experts expected from `m` rows of top-`k` out of `e` if routing were
    /// independent and uniform: `e * (1 - (1 - k/e)^m)`. The real union is smaller when
    /// routing is correlated; the gap is what the counters above measure.
    pub fn independent_expectation(e: usize, k: usize, m: usize) -> f64 {
        let e = e as f64;
        e * (1.0 - (1.0 - k as f64 / e).powi(m as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_matches_engine_rule() {
        let mut d = PromptLookup::default();
        let h = [1, 2, 3, 4, 5, 9, 9, 1, 2, 3, 4];
        assert_eq!(d.draft(&h, 3), vec![5, 9, 9]);
        assert_eq!(d.draft(&h, 10), vec![5, 9, 9, 1, 2, 3, 4]);
        assert!(d.draft(&[1, 2, 3, 4, 5, 6], 3).is_empty(), "novel text drafts nothing");
        assert!(d.draft(&[1, 2, 9, 1, 2], 3).is_empty(), "a two-token match is too short");
        assert!(d.draft(&[], 3).is_empty());
        // most recent occurrence wins
        assert_eq!(d.draft(&[7, 8, 9, 1, 7, 8, 9, 2, 7, 8, 9], 1), vec![2]);
    }

    #[test]
    fn acceptance_is_the_longest_matching_prefix() {
        assert_eq!(accept_chain(&[5, 6, 7], &[5, 6, 7, 8]).unwrap(), Accepted { accepted: 3, emitted: vec![5, 6, 7, 8] });
        assert_eq!(accept_chain(&[5, 6, 7], &[5, 9, 7, 8]).unwrap(), Accepted { accepted: 1, emitted: vec![5, 9] });
        assert_eq!(accept_chain(&[5, 6], &[4, 6, 1]).unwrap(), Accepted { accepted: 0, emitted: vec![4] });
        assert_eq!(accept_chain(&[], &[3]).unwrap(), Accepted { accepted: 0, emitted: vec![3] });
        assert!(accept_chain(&[1], &[1]).is_err());
    }

    #[test]
    fn stop_token_cuts_the_commit() {
        let mut e = vec![5, 2, 7, 8];
        assert!(truncate_at_stop(&mut e, |t| t == 2));
        assert_eq!(e, vec![5, 2]);
        let mut e = vec![5, 6];
        assert!(!truncate_at_stop(&mut e, |t| t == 2));
        assert_eq!(e, vec![5, 6]);
    }

    #[test]
    fn commit_plan_positions_and_restore_row() {
        // 4 rows from position 10
        assert_eq!(CommitPlan::new(10, 4, 1).unwrap(), CommitPlan { next_pos: 11, restore_row: Some(0) });
        assert_eq!(CommitPlan::new(10, 4, 3).unwrap(), CommitPlan { next_pos: 13, restore_row: Some(2) });
        assert_eq!(CommitPlan::new(10, 4, 4).unwrap(), CommitPlan { next_pos: 14, restore_row: None });
        assert!(CommitPlan::new(10, 4, 5).is_err());
        assert!(CommitPlan::new(10, 4, 0).is_err());
        assert_eq!(CommitPlan::new(0, 1, 1).unwrap().restore_row, None);
    }

    #[test]
    fn stats_are_conditional_per_position() {
        let mut s = SpecStats::default();
        // 3 drafts: all right
        s.record(3, &accept_chain(&[1, 2, 3], &[1, 2, 3, 4]).unwrap());
        // draft 1 wrong: draft 2 is never judged
        s.record(3, &accept_chain(&[1, 2, 3], &[1, 9, 0, 0]).unwrap());
        // draft 0 wrong
        s.record(3, &accept_chain(&[1, 2, 3], &[8, 0, 0, 0]).unwrap());
        s.record(0, &Accepted { accepted: 0, emitted: vec![1] });
        assert_eq!((s.steps, s.plain_steps, s.proposed, s.accepted, s.emitted, s.rollbacks), (3, 1, 9, 4, 4 + 2 + 1 + 1, 2));
        assert_eq!(s.reached, vec![3, 2, 1]);
        assert_eq!(s.hit, vec![2, 1, 1]);
        assert_eq!(s.conditional_rate(0), Some(2.0 / 3.0));
        assert_eq!(s.conditional_rate(1), Some(0.5));
        assert_eq!(s.conditional_rate(2), Some(1.0));
        assert_eq!(s.conditional_rate(3), None);
        assert_eq!(s.tokens_per_pass(), 8.0 / 4.0);
    }

    #[test]
    fn expert_union_counts() {
        let mut u = ExpertUnion::default();
        u.add_row(&[1, 2, 3]);
        u.add_row(&[3, 4, 5]);
        u.add_row(&[3, 4, 9]);
        assert_eq!(u.union_size(), 6);
        assert_eq!(u.sum_sizes(), 9);
        assert_eq!(u.adjacent_reuse(), 1 + 2);
        // independent routing: one row reads exactly k, and it saturates at e
        assert!((ExpertUnion::independent_expectation(192, 6, 1) - 6.0).abs() < 1e-9);
        let m4 = ExpertUnion::independent_expectation(192, 6, 4);
        assert!((m4 - 22.898).abs() < 0.01, "{m4}");
    }
}
