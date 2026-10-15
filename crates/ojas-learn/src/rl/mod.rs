//! Reinforcement learning on the tape: actor-critic MLPs ([`nn`]), a masked
//! categorical policy ([`dist`]), PPO with GAE ([`buffer`], [`ppo`]), and a frozen
//! `Send + Sync` copy of the policy for fast batched inference from many simulator
//! threads at once ([`frozen`]); graph policies (message passing, node-level actions,
//! graph-level values) in [`gnn`].
//!
//! The split mirrors how an RL run spends its time: thousands of environment steps
//! per update read the policy (the frozen copy, no tape, no allocation per call), and
//! one learner updates it on the tape, then refreshes the frozen copy.
//!
//! Everything is seeded: the same seed gives the same weights, samples and updates.

pub mod buffer;
pub mod dist;
pub mod frozen;
pub mod gnn;
pub mod nn;
pub mod ppo;
pub mod rng;

pub use buffer::Rollout;
pub use dist::Categorical;
pub use gnn::{Aggr, FrozenGnn, GnnActorCritic, GnnCfg, GnnEncoder, GnnEval, GnnLayer, GnnOut, Graph};
pub use frozen::{Acted, FrozenMlp, FrozenPolicy, Scratch};
pub use nn::{Act, ActorCritic, Linear, Mlp};
pub use ppo::{PolicyOut, Ppo, PpoCfg, PpoStats};
pub use rng::Rng;
