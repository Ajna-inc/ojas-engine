//! Proximal policy optimisation (Schulman et al. 2017), clipped-surrogate variant, with
//! the usual implementation details (Huang et al., "The 37 implementation details of
//! PPO"): GAE, per-minibatch advantage normalisation, optional value clipping, an
//! entropy bonus, several epochs of shuffled minibatches, global-norm gradient
//! clipping and AdamW, all on the tape so it runs on any backend.

use anyhow::{ensure, Result};

use super::buffer::Rollout;
use super::dist::Categorical;
use super::nn::ActorCritic;
use super::rng::Rng;
use crate::backend::{Backend, Binary};
use crate::tape::{AdamW, Param, Tape, Var};

#[derive(Clone, Debug)]
pub struct PpoCfg {
    pub lr: f32,
    pub gamma: f32,
    /// GAE λ
    pub lambda: f32,
    /// ratio clip ε
    pub clip: f32,
    /// clip the value update to ±clip around the old value (None: plain MSE)
    pub vclip: Option<f32>,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub epochs: usize,
    /// steps per minibatch
    pub minibatch: usize,
    /// global gradient-norm clip (0: off)
    pub max_grad_norm: f32,
    pub norm_adv: bool,
    pub weight_decay: f32,
    /// stop the epochs early once the approximate KL of a minibatch exceeds this
    pub target_kl: Option<f32>,
    pub adam_eps: f32,
}

impl Default for PpoCfg {
    /// CleanRL's `ppo.py` defaults (lr 2.5e-4, 4 epochs, ε 0.2, c1 0.5, c2 0.01, clip 0.5),
    /// with the Adam ε of 1e-5 they use and no weight decay.
    fn default() -> Self {
        PpoCfg {
            lr: 2.5e-4,
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            vclip: None,
            vf_coef: 0.5,
            ent_coef: 0.01,
            epochs: 4,
            minibatch: 256,
            max_grad_norm: 0.5,
            norm_adv: true,
            weight_decay: 0.0,
            target_kl: None,
            adam_eps: 1e-5,
        }
    }
}

/// Means over the minibatches of one update.
#[derive(Clone, Debug, Default)]
pub struct PpoStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    /// E[(r − 1) − log r], the low-variance KL estimator
    pub approx_kl: f32,
    /// fraction of samples whose ratio was clipped
    pub clip_frac: f32,
    /// gradient norm before clipping
    pub grad_norm: f32,
    /// 1 − Var(ret − V) / Var(ret) over the buffer, at collection time
    pub explained_var: f32,
    pub minibatches: usize,
    pub stopped_early: bool,
}

/// The learner: the config, the optimiser state (step count; the moments live in the
/// [`Param`]s) and the minibatch shuffler.
pub struct Ppo {
    pub cfg: PpoCfg,
    pub opt: AdamW,
    rng: Rng,
}

impl Ppo {
    pub fn new(cfg: PpoCfg, seed: u64) -> Self {
        let opt = AdamW { lr: cfg.lr, b1: 0.9, b2: 0.999, eps: cfg.adam_eps, wd: cfg.weight_decay, step: 0 };
        Ppo { cfg, opt, rng: Rng::new(seed ^ 0x5050_4f00) }
    }

    /// Set the learning rate (for annealing between updates).
    pub fn set_lr(&mut self, lr: f32) {
        self.cfg.lr = lr;
        self.opt.lr = lr;
    }

    /// GAE on `ro` (every segment must be closed), then `epochs` passes of shuffled
    /// minibatches, one optimiser step each, for an MLP actor-critic whose observations
    /// are the rollout's `obs` rows.
    pub fn update<B: Backend>(&mut self, be: &B, ac: &ActorCritic<B>, ro: &mut Rollout) -> Result<PpoStats> {
        ensure!(ro.obs_dim == ac.actor.inp() && ro.n_actions == ac.actor.out(), "rollout {}→{} vs actor {}→{}", ro.obs_dim, ro.n_actions, ac.actor.inp(), ac.actor.out());
        let params = ac.params();
        let (od, na) = (ro.obs_dim, ro.n_actions);
        ro.compute_gae(self.cfg.gamma, self.cfg.lambda)?;
        let ro: &Rollout = ro;
        let (obs_all, masks_all, has_mask) = (&ro.obs, &ro.masks, ro.has_mask);
        self.run(be, &params, ro, |t, ids| {
            let b = ids.len();
            let mut obs = Vec::with_capacity(b * od);
            let mut mask = Vec::with_capacity(b * na);
            for &i in ids {
                obs.extend_from_slice(&obs_all[i * od..(i + 1) * od]);
                mask.extend_from_slice(&masks_all[i * na..(i + 1) * na]);
            }
            let x = t.input(&obs, &[b, od]);
            let logits = ac.actor.forward(t, x)?;
            let v = ac.critic.forward(t, x)?;
            let values = t.reshape(v, &[b])?;
            Ok(PolicyOut { logits, values, mask: has_mask.then_some(mask) })
        })
    }

    /// PPO for any model. `forward(tape, step indices)` builds the minibatch's logits
    /// [b, A] (A may differ between minibatches, e.g. padded graph nodes; the rollout's
    /// actions index the last axis), values [b] and an optional validity mask [b, A].
    /// The rollout supplies actions, old log-probabilities, old values and rewards;
    /// its `obs` and `masks` are not read here (the closure owns the observations).
    pub fn update_with<B: Backend>(
        &mut self,
        be: &B,
        params: &[&Param<B>],
        ro: &mut Rollout,
        forward: impl FnMut(&mut Tape<B>, &[usize]) -> Result<PolicyOut>,
    ) -> Result<PpoStats> {
        ro.compute_gae(self.cfg.gamma, self.cfg.lambda)?;
        self.run(be, params, ro, forward)
    }

    fn run<B: Backend>(
        &mut self,
        be: &B,
        params: &[&Param<B>],
        ro: &Rollout,
        mut forward: impl FnMut(&mut Tape<B>, &[usize]) -> Result<PolicyOut>,
    ) -> Result<PpoStats> {
        ensure!(!ro.is_empty(), "PPO update on an empty rollout");
        let n = ro.len();
        let mb = self.cfg.minibatch.clamp(1, n);
        let mut st = PpoStats { explained_var: explained_variance(&ro.values, &ro.ret), ..Default::default() };
        let mut idx: Vec<usize> = (0..n).collect();
        'epochs: for _ in 0..self.cfg.epochs {
            self.rng.shuffle(&mut idx);
            for chunk in idx.chunks(mb) {
                // a short tail would get a noisy, over-weighted step; drop it (the order is
                // reshuffled every epoch, so no step is always left out)
                if chunk.len() < mb && n >= mb {
                    continue;
                }
                let (pl, vl, ent, kl, cf, gn) = self.step(be, params, ro, chunk, &mut forward)?;
                st.policy_loss += pl;
                st.value_loss += vl;
                st.entropy += ent;
                st.approx_kl += kl;
                st.clip_frac += cf;
                st.grad_norm += gn;
                st.minibatches += 1;
                if let Some(t) = self.cfg.target_kl {
                    if kl > t {
                        st.stopped_early = true;
                        break 'epochs;
                    }
                }
            }
        }
        let k = st.minibatches.max(1) as f32;
        for v in [&mut st.policy_loss, &mut st.value_loss, &mut st.entropy, &mut st.approx_kl, &mut st.clip_frac, &mut st.grad_norm] {
            *v /= k;
        }
        Ok(st)
    }

    /// One minibatch: loss, backward, clip, AdamW. Returns
    /// (policy loss, value loss, entropy, approx KL, clip fraction, grad norm).
    #[allow(clippy::type_complexity)]
    fn step<B: Backend>(
        &mut self,
        be: &B,
        params: &[&Param<B>],
        ro: &Rollout,
        ids: &[usize],
        forward: &mut impl FnMut(&mut Tape<B>, &[usize]) -> Result<PolicyOut>,
    ) -> Result<(f32, f32, f32, f32, f32, f32)> {
        let b = ids.len();
        let (mut acts, mut old_lp, mut old_v, mut ret, mut adv) = (vec![], vec![], vec![], vec![], vec![]);
        for &i in ids {
            acts.push(ro.actions[i]);
            old_lp.push(ro.logp[i]);
            old_v.push(ro.values[i]);
            ret.push(ro.ret[i]);
            adv.push(ro.adv[i]);
        }
        if self.cfg.norm_adv && b > 1 {
            let m = adv.iter().sum::<f32>() / b as f32;
            let sd = (adv.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / (b - 1) as f32).sqrt();
            adv.iter_mut().for_each(|a| *a = (*a - m) / (sd + 1e-8));
        }
        let mut t = Tape::new(be);
        let out = forward(&mut t, ids)?;
        let c = &self.cfg;
        let ls = t.shape(out.logits).to_vec();
        ensure!(ls.len() == 2 && ls[0] == b && t.shape(out.values) == [b], "policy output: logits {ls:?}, values {:?}, for {b} steps", t.shape(out.values));
        ensure!(acts.iter().all(|&a| a < ls[1]), "an action is outside the logits' {} columns", ls[1]);
        let dist = Categorical::new(&mut t, out.logits, out.mask.as_deref())?;
        let lp = dist.log_prob(&mut t, &acts)?;
        let olp = t.input(&old_lp, &[b]);
        let d = t.sub(lp, olp)?;
        let ratio = t.exp(d);
        let av = t.input(&adv, &[b]);
        let s1 = t.mul(ratio, av)?;
        let rc = t.clamp(ratio, 1.0 - c.clip, 1.0 + c.clip)?;
        let s2 = t.mul(rc, av)?;
        let surr = t.binary(Binary::Min, s1, s2)?;
        let pm = t.mean(surr);
        let pg = t.scale(pm, -1.0)?;

        let v = out.values;
        let rt = t.input(&ret, &[b]);
        let e = t.sub(v, rt)?;
        let se = t.mul(e, e)?;
        let se = match c.vclip {
            Some(vc) => {
                // max((v − R)², (v_old + clip(v − v_old, ±vc) − R)²)
                let ov = t.input(&old_v, &[b]);
                let dv = t.sub(v, ov)?;
                let dv = t.clamp(dv, -vc, vc)?;
                let vcl = t.add(ov, dv)?;
                let e2 = t.sub(vcl, rt)?;
                let se2 = t.mul(e2, e2)?;
                t.binary(Binary::Max, se, se2)?
            }
            None => se,
        };
        let vm = t.mean(se);
        let vl = t.scale(vm, 0.5)?;

        let ent = dist.entropy(&mut t)?;
        let ent = t.mean(ent);

        let a = t.scale(vl, c.vf_coef)?;
        let l1 = t.add(pg, a)?;
        let en = t.scale(ent, -c.ent_coef)?;
        let loss = t.add(l1, en)?;

        // statistics before the backward frees the intermediates
        let rv = t.value(ratio);
        let (mut kl, mut cf) = (0.0f32, 0.0f32);
        for &r in &rv {
            kl += (r - 1.0) - r.max(1e-30).ln();
            if (r - 1.0).abs() > c.clip {
                cf += 1.0;
            }
        }
        let (plv, vlv, entv) = (t.value(pg)[0], t.value(vl)[0], t.value(ent)[0]);

        t.backward(loss)?;
        let gn = clip_and_step(be, &mut self.opt, &t, params, c.max_grad_norm, c.weight_decay);
        Ok((plv, vlv, entv, kl / b as f32, cf / b as f32, gn))
    }
}

/// What a model's forward returns to [`Ppo::update_with`].
pub struct PolicyOut {
    /// [b, A]
    pub logits: Var,
    /// [b]
    pub values: Var,
    /// [b, A], 1 valid / 0 invalid
    pub mask: Option<Vec<f32>>,
}

/// Global-norm clip of every parameter gradient on the tape, then one AdamW step.
/// Returns the norm before clipping.
pub fn clip_and_step<B: Backend>(be: &B, opt: &mut AdamW, t: &Tape<B>, params: &[&Param<B>], max_norm: f32, wd: f32) -> f32 {
    let grads: Vec<(&Param<B>, &B::Buf)> = params.iter().filter_map(|p| t.param_var(p).and_then(|v| t.grad(v)).map(|g| (*p, g))).collect();
    let acc = be.alloc(1);
    for (_, g) in &grads {
        be.sumsq(g, &acc, true);
    }
    let norm = be.download(&acc)[0].sqrt();
    if max_norm > 0.0 && norm > max_norm {
        let s = max_norm / (norm + 1e-6);
        for (_, g) in &grads {
            be.scale(g, s);
        }
    }
    opt.begin();
    for (p, g) in &grads {
        opt.update(be, p, g, wd);
    }
    be.flush();
    norm
}

/// 1 − Var(y − ŷ) / Var(y) (1: perfect, 0: no better than the mean, < 0: worse).
pub fn explained_variance(pred: &[f32], y: &[f32]) -> f32 {
    let n = y.len() as f32;
    let var = |v: &mut dyn Iterator<Item = f32>| {
        let xs: Vec<f32> = v.collect();
        let m = xs.iter().sum::<f32>() / n;
        xs.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n
    };
    let vy = var(&mut y.iter().copied());
    if vy <= 1e-12 {
        return f32::NAN;
    }
    1.0 - var(&mut y.iter().zip(pred).map(|(a, b)| a - b)) / vy
}
