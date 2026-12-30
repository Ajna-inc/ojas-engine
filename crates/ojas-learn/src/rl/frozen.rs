//! A frozen copy of a policy for acting: no tape, no device, no allocation per call.
//!
//! The tape is `!Send` (it holds `Rc`s) and its CPU GEMM is the plain reference loop,
//! while a simulator wants thousands of forward passes a second from many threads.
//! [`FrozenMlp`] holds its weights in an `Arc<[f32]>` (cloning it is a refcount bump),
//! is `Send + Sync`, and runs the register-blocked GEMM of [`crate::sgemm`] (NEON FMA
//! micro-kernels on aarch64, 4 rows × 16 columns of accumulators; a portable version
//! elsewhere) straight on its pre-transposed weights. Each thread brings its own
//! [`Scratch`] (or uses the thread-local one behind the `*_tls` calls).
//!
//! Refresh after each PPO update with [`FrozenPolicy::from_actor_critic`].

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};

use super::dist;
use super::nn::{Act, ActorCritic, Mlp};
use super::rng::Rng;
use crate::backend::Backend;
use crate::sgemm::gemm_bias;

/// Per-thread activation buffers (they grow to the largest batch seen, then stay).
#[derive(Default, Debug)]
pub struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    logits: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
struct Layer {
    /// offset of Wᵀ [inp, out] in `data`, then the bias [out]
    w: usize,
    b: usize,
    inp: usize,
    out: usize,
}

#[derive(Clone, Debug)]
pub struct FrozenMlp {
    data: Arc<[f32]>,
    layers: Arc<[Layer]>,
    act: Act,
    widest: usize,
}

impl FrozenMlp {
    /// From the reference framework-layout layers: (weight [out, in] row-major, bias [out]).
    pub fn from_layers(layers: &[(Vec<f32>, Vec<f32>)], act: Act) -> Result<Self> {
        ensure!(!layers.is_empty(), "an MLP needs a layer");
        let mut data = Vec::new();
        let mut ls = Vec::new();
        let mut prev: Option<usize> = None;
        for (i, (w, b)) in layers.iter().enumerate() {
            let out = b.len();
            ensure!(out > 0 && w.len() % out == 0, "layer {i}: weight {} for bias {out}", w.len());
            let inp = w.len() / out;
            if let Some(p) = prev {
                ensure!(p == inp, "layer {i}: input {inp} after an output of {p}");
            }
            prev = Some(out);
            let wo = data.len();
            data.resize(wo + inp * out, 0.0);
            for o in 0..out {
                for k in 0..inp {
                    data[wo + k * out + o] = w[o * inp + k];
                }
            }
            let bo = data.len();
            data.extend_from_slice(b);
            ls.push(Layer { w: wo, b: bo, inp, out });
        }
        let widest = ls.iter().map(|l| l.out).max().unwrap();
        Ok(FrozenMlp { data: data.into(), layers: ls.into(), act, widest })
    }

    /// Copy an [`Mlp`]'s current weights off its backend.
    pub fn from_mlp<B: Backend>(be: &B, m: &Mlp<B>) -> Self {
        let ls: Vec<_> = m.layers.iter().map(|l| (be.download(&l.w.val), be.download(&l.b.val))).collect();
        Self::from_layers(&ls, m.act).expect("an Mlp is well formed")
    }

    pub fn inp(&self) -> usize {
        self.layers[0].inp
    }

    pub fn out(&self) -> usize {
        self.layers.last().unwrap().out
    }

    /// y [batch, out] = mlp(x [batch, inp]).
    pub fn forward(&self, x: &[f32], batch: usize, y: &mut [f32], s: &mut Scratch) {
        assert_eq!(x.len(), batch * self.inp(), "frozen forward: input length");
        assert_eq!(y.len(), batch * self.out(), "frozen forward: output length");
        let need = batch * self.widest;
        if s.a.len() < need {
            s.a.resize(need, 0.0);
            s.b.resize(need, 0.0);
        }
        let last = self.layers.len() - 1;
        let mut src_is_x = true;
        for (i, l) in self.layers.iter().enumerate() {
            let w = &self.data[l.w..l.w + l.inp * l.out];
            let b = &self.data[l.b..l.b + l.out];
            let (a_buf, b_buf) = (&mut s.a, &mut s.b);
            let src: &[f32] = if src_is_x { x } else { &a_buf[..batch * l.inp] };
            if i == last {
                gemm_bias(src, batch, l.inp, w, l.out, b, y);
            } else {
                let dst = &mut b_buf[..batch * l.out];
                gemm_bias(src, batch, l.inp, w, l.out, b, dst);
                match self.act {
                    Act::Relu => dst.iter_mut().for_each(|v| *v = v.max(0.0)),
                    Act::Tanh => dst.iter_mut().for_each(|v| *v = v.tanh()),
                }
                std::mem::swap(&mut s.a, &mut s.b);
                src_is_x = false;
            }
        }
    }
}

/// The frozen actor-critic: logits and values for a batch of observations.
#[derive(Clone, Debug)]
pub struct FrozenPolicy {
    pub actor: FrozenMlp,
    pub critic: FrozenMlp,
}

thread_local! {
    static TLS: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// What [`FrozenPolicy::act`] returns per observation.
#[derive(Clone, Debug, Default)]
pub struct Acted {
    pub actions: Vec<usize>,
    pub logp: Vec<f32>,
    pub values: Vec<f32>,
}

impl FrozenPolicy {
    pub fn from_actor_critic<B: Backend>(be: &B, ac: &ActorCritic<B>) -> Self {
        FrozenPolicy { actor: FrozenMlp::from_mlp(be, &ac.actor), critic: FrozenMlp::from_mlp(be, &ac.critic) }
    }

    pub fn obs_dim(&self) -> usize {
        self.actor.inp()
    }

    pub fn n_actions(&self) -> usize {
        self.actor.out()
    }

    /// logits [batch, n_actions] and values [batch].
    pub fn forward(&self, obs: &[f32], batch: usize, logits: &mut [f32], values: &mut [f32], s: &mut Scratch) {
        self.actor.forward(obs, batch, logits, s);
        self.critic.forward(obs, batch, values, s);
    }

    /// [`FrozenPolicy::forward`] with this thread's scratch.
    pub fn forward_tls(&self, obs: &[f32], batch: usize, logits: &mut [f32], values: &mut [f32]) {
        TLS.with(|s| self.forward(obs, batch, logits, values, &mut s.borrow_mut()));
    }

    /// Actions for a batch: sampled (`rng` given) or greedy (None), masked, with their
    /// log-probabilities and the critic's values — what [`super::Rollout::push`] wants.
    pub fn act(&self, obs: &[f32], batch: usize, mask: Option<&[f32]>, rng: Option<&mut Rng>, s: &mut Scratch) -> Acted {
        let na = self.n_actions();
        let mut lg = std::mem::take(&mut s.logits);
        let mut vs = std::mem::take(&mut s.values);
        lg.resize(batch * na, 0.0);
        vs.resize(batch, 0.0);
        self.forward(obs, batch, &mut lg, &mut vs, s);
        let (actions, logp) = match rng {
            Some(r) => dist::sample(&lg, na, mask, r),
            None => dist::argmax(&lg, na, mask),
        };
        let out = Acted { actions, logp, values: vs.clone() };
        s.logits = lg;
        s.values = vs;
        out
    }

    /// [`FrozenPolicy::act`] with this thread's scratch.
    pub fn act_tls(&self, obs: &[f32], batch: usize, mask: Option<&[f32]>, rng: Option<&mut Rng>) -> Acted {
        TLS.with(|s| self.act(obs, batch, mask, rng, &mut s.borrow_mut()))
    }

    /// Read a file written by [`ActorCritic::save`] (`actor.{i}.weight` / `.bias`,
    /// `critic.{i}.…`) straight into a frozen policy, with no backend.
    pub fn load(path: &Path, act: Act) -> Result<Self> {
        let st = ojas_formats::safetensors::SafeTensors::open(path.to_str().context("non-UTF-8 path")?)?;
        let read = |net: &str| -> Result<FrozenMlp> {
            let mut ls = Vec::new();
            for i in 0.. {
                let wn = format!("{net}.{i}.weight");
                if st.shape(&wn).is_err() {
                    break;
                }
                ls.push((st.f32(&wn)?, st.f32(&format!("{net}.{i}.bias"))?));
            }
            if ls.is_empty() {
                bail!("{}: no {net}.0.weight", path.display());
            }
            FrozenMlp::from_layers(&ls, act)
        };
        let p = FrozenPolicy { actor: read("actor")?, critic: read("critic")? };
        ensure!(p.critic.out() == 1 && p.critic.inp() == p.actor.inp(), "{}: critic {}→{} for actor input {}", path.display(), p.critic.inp(), p.critic.out(), p.actor.inp());
        Ok(p)
    }
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<FrozenMlp>();
    send_sync::<FrozenPolicy>();
};
