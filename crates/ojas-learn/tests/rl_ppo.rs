//! PPO learns a small deterministic environment to optimality, seeded, on the CPU
//! reference and (with `--features metal`) on Metal.
//!
//! The environment: a corridor of 7 cells. Each episode starts on a random inner cell
//! with the goal at a random end; the observation is the position and the goal side,
//! one-hot. Actions: left, right, stay, and a fourth that is always masked off.
//! Reaching the goal pays +1 and ends the episode; every other step costs 0.05; 20
//! steps is a time limit. The optimal policy walks straight to the goal.

use ojas_learn::backend::Backend;
use ojas_learn::cpu::Cpu;
use ojas_learn::rl::{Act, ActorCritic, FrozenPolicy, Ppo, PpoCfg, Rng, Rollout, Scratch};

const L: usize = 7;
const OBS: usize = L + 2;
const NA: usize = 4;
const MASK: [f32; NA] = [1.0, 1.0, 1.0, 0.0];
const LIMIT: usize = 20;

#[derive(Clone)]
struct Corridor {
    pos: usize,
    goal_right: bool,
    t: usize,
}

impl Corridor {
    fn reset(rng: &mut Rng) -> Self {
        Corridor { pos: 1 + rng.below(L - 2), goal_right: rng.below(2) == 1, t: 0 }
    }

    fn obs(&self) -> [f32; OBS] {
        let mut o = [0.0; OBS];
        o[self.pos] = 1.0;
        o[L + self.goal_right as usize] = 1.0;
        o
    }

    /// (reward, terminal, truncated)
    fn step(&mut self, a: usize) -> (f32, bool, bool) {
        assert!(a < 3, "masked action {a} taken");
        match a {
            0 => self.pos = self.pos.saturating_sub(1),
            1 => self.pos = (self.pos + 1).min(L - 1),
            _ => {}
        }
        self.t += 1;
        let goal = if self.goal_right { L - 1 } else { 0 };
        if self.pos == goal {
            (1.0, true, false)
        } else if self.pos == L - 1 - goal {
            (-1.0, true, false) // the wrong end
        } else {
            (-0.05, false, self.t >= LIMIT)
        }
    }

    fn optimal_steps(&self) -> usize {
        if self.goal_right {
            L - 1 - self.pos
        } else {
            self.pos
        }
    }
}

/// Collect `steps` per env with the frozen policy, then one PPO update; repeat.
fn train<B: Backend>(be: &B, seed: u64, updates: usize) -> (ActorCritic<B>, f32) {
    let ac = ActorCritic::new(be, OBS, &[32, 32], NA, Act::Tanh, seed);
    let cfg = PpoCfg { lr: 3e-3, gamma: 0.95, minibatch: 128, epochs: 4, ent_coef: 0.01, ..Default::default() };
    let mut ppo = Ppo::new(cfg, seed);
    let mut rng = Rng::new(seed ^ 0xE57);
    let (n_envs, steps) = (8, 64);
    let mut envs: Vec<Corridor> = (0..n_envs).map(|_| Corridor::reset(&mut rng)).collect();
    let mut scratch = Scratch::default();
    let mut last_ev = 0.0;
    for u in 0..updates {
        ppo.set_lr(3e-3 * (1.0 - u as f32 / updates as f32));
        let fp = FrozenPolicy::from_actor_critic(be, &ac);
        let mut ro = Rollout::new(OBS, NA);
        // one segment per env per window: steps env-major (each env's run is contiguous)
        for env in envs.iter_mut() {
            for _ in 0..steps {
                let o = env.obs();
                let a = fp.act(&o, 1, Some(&MASK), Some(&mut rng), &mut scratch);
                let (r, term, trunc) = env.step(a.actions[0]);
                ro.push(&o, a.actions[0], a.logp[0], a.values[0], r, Some(&MASK));
                if term || trunc {
                    let boot = if term {
                        0.0
                    } else {
                        let mut v = [0.0];
                        fp.forward(&env.obs(), 1, &mut [0.0; NA], &mut v, &mut scratch);
                        v[0]
                    };
                    ro.end_segment(boot);
                    *env = Corridor::reset(&mut rng);
                }
            }
            // the window ends mid-episode: bootstrap from the critic
            let mut v = [0.0];
            fp.forward(&env.obs(), 1, &mut [0.0; NA], &mut v, &mut scratch);
            ro.end_segment(v[0]);
        }
        let st = ppo.update(be, &ac, &mut ro).unwrap();
        assert!(st.policy_loss.is_finite() && st.value_loss.is_finite(), "update {u}: {st:?}");
        last_ev = st.explained_var;
    }
    (ac, last_ev)
}

/// Greedy evaluation over every start × goal: (episodes solved optimally, total).
fn evaluate<B: Backend>(be: &B, ac: &ActorCritic<B>) -> (usize, usize) {
    let fp = FrozenPolicy::from_actor_critic(be, ac);
    let mut s = Scratch::default();
    let (mut ok, mut n) = (0, 0);
    for pos in 1..L - 1 {
        for goal_right in [false, true] {
            let mut env = Corridor { pos, goal_right, t: 0 };
            let opt = env.optimal_steps();
            let mut steps = 0;
            let solved = loop {
                let a = fp.act(&env.obs(), 1, Some(&MASK), None, &mut s);
                let (r, term, trunc) = env.step(a.actions[0]);
                steps += 1;
                if term {
                    break r > 0.0 && steps == opt;
                }
                if trunc {
                    break false;
                }
            };
            ok += solved as usize;
            n += 1;
        }
    }
    (ok, n)
}

#[test]
#[cfg_attr(debug_assertions, ignore = "trains a policy: run with --release")]
fn ppo_solves_the_corridor_on_cpu() {
    let (ac, ev) = train(&Cpu, 1, 40);
    let (ok, n) = evaluate(&Cpu, &ac);
    eprintln!("cpu: {ok}/{n} optimal, explained variance {ev:.2}");
    assert_eq!(ok, n, "PPO did not learn the optimal policy");
}

#[test]
fn ppo_is_deterministic_for_a_seed() {
    let (a, _) = train(&Cpu, 5, 3);
    let (b, _) = train(&Cpu, 5, 3);
    for (p, q) in a.params().iter().zip(b.params()) {
        assert_eq!(Cpu.download(&p.val), Cpu.download(&q.val), "{}", p.name);
    }
}

#[cfg(feature = "metal")]
#[test]
#[cfg_attr(debug_assertions, ignore = "trains a policy: run with --release")]
fn ppo_solves_the_corridor_on_metal() {
    let gpu = match ojas_learn::metal::Metal::new() {
        Ok(m) => m,
        Err(e) if format!("{e:#}").contains("no Metal device") => return,
        Err(e) => panic!("{e:#}"),
    };
    let (ac, ev) = train(&gpu, 1, 40);
    let (ok, n) = evaluate(&gpu, &ac);
    eprintln!("metal: {ok}/{n} optimal, explained variance {ev:.2}");
    assert_eq!(ok, n, "PPO did not learn the optimal policy on Metal");
}
