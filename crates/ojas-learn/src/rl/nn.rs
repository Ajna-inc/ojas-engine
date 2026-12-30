//! Layers for policies: [`Linear`] and [`Mlp`] over tape [`Param`]s, orthogonal init
//! (the PPO standard: gain √2 on hidden layers, 0.01 on the policy head, 1 on the
//! value head), and named safetensors save / load that is not tied to any model.

use std::path::Path;

use anyhow::{ensure, Context, Result};

use super::rng::Rng;
use crate::backend::Backend;
use crate::tape::{Param, Tape, Var};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Relu,
    Tanh,
}

/// The reference framework `nn.Linear`: weight [out, in], bias [out].
pub struct Linear<B: Backend> {
    pub w: Param<B>,
    pub b: Param<B>,
    pub inp: usize,
    pub out: usize,
}

/// `gain`-scaled orthogonal [out, in] (the rows, or the columns when out > in, are
/// orthonormal): Gram–Schmidt on Gaussian vectors, re-orthogonalised once for stability.
pub fn orthogonal(out: usize, inp: usize, gain: f32, rng: &mut Rng) -> Vec<f32> {
    let (k, d) = if out <= inp { (out, inp) } else { (inp, out) }; // k orthonormal vectors of length d
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut v: Vec<f64> = (0..d).map(|_| rng.normal() as f64).collect();
        for _ in 0..2 {
            for u in &q {
                let p: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(u).for_each(|(a, b)| *a -= p * b);
            }
        }
        let n = v.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12);
        v.iter_mut().for_each(|a| *a /= n);
        q.push(v);
    }
    let mut w = vec![0f32; out * inp];
    for o in 0..out {
        for i in 0..inp {
            let v = if out <= inp { q[o][i] } else { q[i][o] };
            w[o * inp + i] = gain * v as f32;
        }
    }
    w
}

impl<B: Backend> Linear<B> {
    pub fn new(be: &B, name: &str, inp: usize, out: usize, gain: f32, rng: &mut Rng) -> Self {
        Linear {
            w: Param::new(be, format!("{name}.weight"), &[out, inp], &orthogonal(out, inp, gain, rng)),
            b: Param::new(be, format!("{name}.bias"), &[out], &vec![0.0; out]),
            inp,
            out,
        }
    }

    pub fn forward(&self, t: &mut Tape<B>, x: Var) -> Result<Var> {
        let (w, b) = (t.param(&self.w), t.param(&self.b));
        t.linear(x, w, Some(b))
    }
}

/// Linear layers with an activation between them (none after the last).
pub struct Mlp<B: Backend> {
    pub layers: Vec<Linear<B>>,
    pub act: Act,
}

impl<B: Backend> Mlp<B> {
    /// `sizes` = [in, hidden.., out]. Hidden layers get gain √2, the last `out_gain`.
    pub fn new(be: &B, name: &str, sizes: &[usize], act: Act, out_gain: f32, rng: &mut Rng) -> Self {
        assert!(sizes.len() >= 2, "an Mlp needs at least [in, out]");
        let last = sizes.len() - 2;
        let layers = (0..=last)
            .map(|i| {
                let gain = if i == last { out_gain } else { std::f32::consts::SQRT_2 };
                Linear::new(be, &format!("{name}.{i}"), sizes[i], sizes[i + 1], gain, rng)
            })
            .collect();
        Mlp { layers, act }
    }

    pub fn inp(&self) -> usize {
        self.layers[0].inp
    }

    pub fn out(&self) -> usize {
        self.layers.last().unwrap().out
    }

    pub fn forward(&self, t: &mut Tape<B>, x: Var) -> Result<Var> {
        let mut h = x;
        for (i, l) in self.layers.iter().enumerate() {
            h = l.forward(t, h)?;
            if i + 1 < self.layers.len() {
                h = match self.act {
                    Act::Relu => t.relu(h),
                    Act::Tanh => t.tanh(h),
                };
            }
        }
        Ok(h)
    }

    pub fn params(&self) -> Vec<&Param<B>> {
        self.layers.iter().flat_map(|l| [&l.w, &l.b]).collect()
    }
}

/// Separate actor (logits over the actions) and critic (one value) networks: the usual
/// choice for small PPO problems, where sharing a trunk couples the two losses' scales.
pub struct ActorCritic<B: Backend> {
    pub actor: Mlp<B>,
    pub critic: Mlp<B>,
}

impl<B: Backend> ActorCritic<B> {
    /// obs → hidden.. → n_actions (gain 0.01), obs → hidden.. → 1 (gain 1).
    pub fn new(be: &B, obs: usize, hidden: &[usize], n_actions: usize, act: Act, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut a = vec![obs];
        a.extend_from_slice(hidden);
        let mut c = a.clone();
        a.push(n_actions);
        c.push(1);
        ActorCritic { actor: Mlp::new(be, "actor", &a, act, 0.01, &mut rng), critic: Mlp::new(be, "critic", &c, act, 1.0, &mut rng) }
    }

    pub fn params(&self) -> Vec<&Param<B>> {
        let mut p = self.actor.params();
        p.extend(self.critic.params());
        p
    }

    pub fn save(&self, be: &B, path: &Path) -> Result<()> {
        save_params(be, &self.params(), path)
    }

    pub fn load(&self, be: &B, path: &Path) -> Result<()> {
        load_params(be, &self.params(), path)
    }
}

/// Every parameter under its own name (weights only; optimizer moments are not saved).
pub fn save_params<B: Backend>(be: &B, params: &[&Param<B>], path: &Path) -> Result<()> {
    let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = params.iter().map(|p| (p.name.clone(), p.shape.clone(), be.download(&p.val))).collect();
    ojas_formats::safetensors::write_f32(path, &tensors)
}

/// Overwrite each parameter in place from the file (names and shapes must match).
pub fn load_params<B: Backend>(be: &B, params: &[&Param<B>], path: &Path) -> Result<()> {
    let st = ojas_formats::safetensors::SafeTensors::open(path.to_str().context("non-UTF-8 path")?)?;
    for p in params {
        let shape = st.shape(&p.name)?;
        ensure!(shape == p.shape.as_slice(), "{}: file shape {shape:?}, model {:?}", p.name, p.shape);
        let v = st.f32(&p.name)?;
        let t = be.upload(&v);
        be.fill(&p.val, 0.0);
        be.axpby(&t, &p.val, 1.0, 1.0);
    }
    Ok(())
}
