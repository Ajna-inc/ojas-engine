//! The rollout buffer: transitions grouped into segments, with GAE.
//!
//! A segment is a run of consecutive steps of one environment. It ends either at a
//! terminal state (bootstrap 0) or where the rollout was cut — a time limit or the end
//! of the collection window — in which case the bootstrap is the critic's value of the
//! state after the last step. Each worker thread fills its own `Rollout`; the learner
//! [`Rollout::append`]s them, so collection never has to be step-synchronous.

use anyhow::{ensure, Result};

#[derive(Clone, Debug, Default)]
pub struct Rollout {
    pub obs_dim: usize,
    pub n_actions: usize,
    /// [len, obs_dim]
    pub obs: Vec<f32>,
    pub actions: Vec<usize>,
    /// log π_old(a | s) at collection time
    pub logp: Vec<f32>,
    /// V_old(s) at collection time
    pub values: Vec<f32>,
    pub rewards: Vec<f32>,
    /// [len, n_actions], 1 valid / 0 invalid (all ones when no mask was given)
    pub masks: Vec<f32>,
    /// any step had a mask
    pub has_mask: bool,
    /// closed segments: (start, end, bootstrap value)
    segments: Vec<(usize, usize, f32)>,
    open: usize,
    /// filled by [`Rollout::compute_gae`]
    pub adv: Vec<f32>,
    pub ret: Vec<f32>,
}

impl Rollout {
    pub fn new(obs_dim: usize, n_actions: usize) -> Self {
        Rollout { obs_dim, n_actions, ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.actions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    /// Steps not yet closed by [`Rollout::end_segment`].
    pub fn open_steps(&self) -> usize {
        self.len() - self.open
    }

    pub fn clear(&mut self) {
        let (o, a) = (self.obs_dim, self.n_actions);
        *self = Rollout::new(o, a);
    }

    /// One step: the observation acted on, the action, its log-probability and the
    /// value estimate at collection time, the reward received, and the action mask used.
    pub fn push(&mut self, obs: &[f32], action: usize, logp: f32, value: f32, reward: f32, mask: Option<&[f32]>) {
        assert_eq!(obs.len(), self.obs_dim, "obs length");
        assert!(action < self.n_actions, "action {action} of {}", self.n_actions);
        self.obs.extend_from_slice(obs);
        self.actions.push(action);
        self.logp.push(logp);
        self.values.push(value);
        self.rewards.push(reward);
        match mask {
            Some(m) => {
                assert_eq!(m.len(), self.n_actions, "mask length");
                self.masks.extend_from_slice(m);
                self.has_mask = true;
            }
            None => self.masks.extend(std::iter::repeat_n(1.0, self.n_actions)),
        }
    }

    /// Close the open segment. `bootstrap`: 0 after a terminal state, else V(s_next)
    /// (time limit, or the collection window ended mid-episode).
    pub fn end_segment(&mut self, bootstrap: f32) {
        if self.len() > self.open {
            self.segments.push((self.open, self.len(), bootstrap));
            self.open = self.len();
        }
    }

    /// Move every step of `other` (all its segments closed) to the end of this buffer.
    pub fn append(&mut self, mut other: Rollout) -> Result<()> {
        ensure!(other.obs_dim == self.obs_dim && other.n_actions == self.n_actions, "rollout shapes differ");
        ensure!(other.open_steps() == 0, "append: the other rollout has {} unclosed steps", other.open_steps());
        ensure!(self.open_steps() == 0, "append: this rollout has {} unclosed steps", self.open_steps());
        let off = self.len();
        self.obs.append(&mut other.obs);
        self.actions.append(&mut other.actions);
        self.logp.append(&mut other.logp);
        self.values.append(&mut other.values);
        self.rewards.append(&mut other.rewards);
        self.masks.append(&mut other.masks);
        self.has_mask |= other.has_mask;
        self.segments.extend(other.segments.iter().map(|&(s, e, b)| (s + off, e + off, b)));
        self.open = self.len();
        self.adv.clear();
        self.ret.clear();
        Ok(())
    }

    /// Generalised advantage estimation (Schulman et al. 2016) over every closed
    /// segment: adv_t = Σ (γλ)^l δ_{t+l}, δ_t = r_t + γ V(s_{t+1}) − V(s_t);
    /// returns ret_t = adv_t + V(s_t) are the value targets.
    pub fn compute_gae(&mut self, gamma: f32, lambda: f32) -> Result<()> {
        ensure!(self.open_steps() == 0, "compute_gae: {} steps not closed by end_segment", self.open_steps());
        let n = self.len();
        self.adv = vec![0.0; n];
        self.ret = vec![0.0; n];
        for &(s, e, boot) in &self.segments {
            let (mut next_v, mut last) = (boot, 0.0f32);
            for t in (s..e).rev() {
                let delta = self.rewards[t] + gamma * next_v - self.values[t];
                last = delta + gamma * lambda * last;
                self.adv[t] = last;
                self.ret[t] = last + self.values[t];
                next_v = self.values[t];
            }
        }
        Ok(())
    }

    pub fn segments(&self) -> usize {
        self.segments.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gae_matches_hand_computation_and_respects_segments() {
        let mut r = Rollout::new(1, 2);
        // segment 1: terminal after two steps; segment 2: cut, bootstrap 0.5
        for (v, rew) in [(0.1, 1.0), (0.2, 0.0)] {
            r.push(&[0.0], 0, 0.0, v, rew, None);
        }
        r.end_segment(0.0);
        r.push(&[0.0], 1, 0.0, 0.3, 2.0, None);
        r.end_segment(0.5);
        let (g, l) = (0.9f32, 0.8f32);
        r.compute_gae(g, l).unwrap();
        let d1 = 0.0 + g * 0.0 - 0.2; // last step of segment 1: no bootstrap
        let d0 = 1.0 + g * 0.2 - 0.1;
        let a0 = d0 + g * l * d1;
        let d2 = 2.0 + g * 0.5 - 0.3;
        for (got, want) in r.adv.iter().zip([a0, d1, d2]) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
        assert!((r.ret[2] - (d2 + 0.3)).abs() < 1e-6);
    }

    #[test]
    fn append_shifts_segments() {
        let mut a = Rollout::new(1, 2);
        a.push(&[1.0], 0, 0.0, 0.0, 1.0, None);
        a.end_segment(0.0);
        let mut b = Rollout::new(1, 2);
        b.push(&[2.0], 1, 0.0, 0.0, 1.0, Some(&[0.0, 1.0]));
        b.push(&[3.0], 1, 0.0, 0.0, 1.0, None);
        b.end_segment(0.0);
        a.append(b).unwrap();
        assert_eq!(a.len(), 3);
        assert!(a.has_mask);
        a.compute_gae(1.0, 1.0).unwrap();
        assert_eq!(a.adv, vec![1.0, 2.0, 1.0]);
    }
}
