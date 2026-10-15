//! A masked categorical policy.
//!
//! On the tape (the learner): [`Categorical::new`] turns logits [B, A] and a validity
//! mask into log-probabilities; `log_prob` and `entropy` are differentiable.
//!
//! On the host (acting): [`sample`] and [`argmax`] work on plain logits, as the frozen
//! policy returns them.
//!
//! Invalid actions get [`MASKED`] added to their logit before the log-softmax, a large
//! finite number rather than −∞, so exp() is exactly 0 and nothing becomes NaN.

use anyhow::Result;

use super::rng::Rng;
use crate::backend::Backend;
use crate::tape::{Tape, Var};

pub const MASKED: f32 = -1.0e9;

pub struct Categorical {
    /// log π(a | s) for every action, [B, A]
    pub logp: Var,
    pub batch: usize,
    pub n: usize,
}

impl Categorical {
    /// `mask`: 1 valid, 0 invalid, [B, A] (None: all valid).
    pub fn new<B: Backend>(t: &mut Tape<B>, logits: Var, mask: Option<&[f32]>) -> Result<Self> {
        let s = t.shape(logits).to_vec();
        let (batch, n) = (s[0], s[1]);
        let z = match mask {
            Some(m) => {
                anyhow::ensure!(m.len() == batch * n, "mask {} for logits {s:?}", m.len());
                let bias: Vec<f32> = m.iter().map(|&v| if v > 0.5 { 0.0 } else { MASKED }).collect();
                let b = t.input(&bias, &[batch, n]);
                t.add(logits, b)?
            }
            None => logits,
        };
        Ok(Categorical { logp: t.log_softmax(z), batch, n })
    }

    /// log π(a_b | s_b), [B]
    pub fn log_prob<B: Backend>(&self, t: &mut Tape<B>, actions: &[usize]) -> Result<Var> {
        let g = t.gather_last(self.logp, actions, 1)?;
        t.reshape(g, &[self.batch])
    }

    /// −Σ_a π log π, [B]
    pub fn entropy<B: Backend>(&self, t: &mut Tape<B>) -> Result<Var> {
        let p = t.exp(self.logp);
        let pl = t.mul(p, self.logp)?;
        let s = t.sum_axis(pl, 1)?;
        Ok(t.neg(s))
    }
}

/// Mask logits on the host (invalid → [`MASKED`]).
pub fn masked(logits: &[f32], mask: Option<&[f32]>) -> Vec<f32> {
    match mask {
        Some(m) => logits.iter().zip(m).map(|(&l, &v)| if v > 0.5 { l } else { l + MASKED }).collect(),
        None => logits.to_vec(),
    }
}

/// Sample one action per row of `logits` [rows, n]; returns (actions, log π(action)).
pub fn sample(logits: &[f32], n: usize, mask: Option<&[f32]>, rng: &mut Rng) -> (Vec<usize>, Vec<f32>) {
    let z = masked(logits, mask);
    let mut acts = Vec::with_capacity(z.len() / n);
    let mut lps = Vec::with_capacity(z.len() / n);
    for row in z.chunks(n) {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let s: f32 = row.iter().map(|v| (v - m).exp()).sum();
        let lse = m + s.ln();
        let mut u = rng.uniform() * s;
        let mut a = n - 1;
        for (i, v) in row.iter().enumerate() {
            u -= (v - m).exp();
            if u <= 0.0 {
                a = i;
                break;
            }
        }
        // never land on a masked action through rounding at the tail
        if row[a] <= MASKED / 2.0 {
            a = argmax_row(row);
        }
        acts.push(a);
        lps.push(row[a] - lse);
    }
    (acts, lps)
}

/// The most likely valid action per row; returns (actions, log π(action)).
pub fn argmax(logits: &[f32], n: usize, mask: Option<&[f32]>) -> (Vec<usize>, Vec<f32>) {
    let z = masked(logits, mask);
    z.chunks(n)
        .map(|row| {
            let a = argmax_row(row);
            let m = row[a];
            let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
            (a, row[a] - lse)
        })
        .unzip()
}

fn argmax_row(row: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    best
}
