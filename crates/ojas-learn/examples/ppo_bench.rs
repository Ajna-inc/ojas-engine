//! Learner speed: what one PPO update costs on each backend.
//!
//! * one PPO update of the 200-256-256-64 actor-critic (2,048 steps, minibatch 256,
//!   4 epochs = 32 optimiser steps);
//! * one PPO update of a 2-layer GNN actor-critic on batches of graphs (512 one-step
//!   episodes on 20-node graphs, minibatch 128, 4 epochs = 16 steps);
//! * the tape's forward, and forward + backward, of the actor-critic at batch 64/256/1024.
//!
//! Every figure is the best of `reps` runs (the machine is shared; the best run is the
//! one least disturbed by other load), in milliseconds.
//!
//!     cargo run -p ojas-learn --release --example ppo_bench -- [cpu|metal|all] [reps]
//!     cargo run -p ojas-learn --release --features metal --example ppo_bench -- all 3

use std::time::Instant;

use anyhow::Result;
use ojas_learn::backend::Backend;
use ojas_learn::cpu::Cpu;
use ojas_learn::rl::{Act, ActorCritic, FrozenGnn, FrozenPolicy, GnnActorCritic, GnnCfg, Graph, Ppo, PpoCfg, Rng, Rollout, Scratch};
use ojas_learn::Tape;

const OBS: usize = 200;
const NA: usize = 64;

fn best<F: FnMut() -> Result<()>>(reps: usize, mut f: F) -> Result<f64> {
    f()?; // warm-up (pipelines, allocator, page faults)
    let mut b = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        f()?;
        b = b.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(b)
}

/// 2,048 steps from the frozen policy on random observations, episodes of 128 steps.
fn mlp_rollout(fp: &FrozenPolicy, rng: &mut Rng) -> Rollout {
    let n = 2048;
    let obs: Vec<f32> = (0..n * OBS).map(|_| rng.normal()).collect();
    let a = fp.act(&obs, n, None, Some(rng), &mut Scratch::default());
    let mut ro = Rollout::new(OBS, NA);
    for i in 0..n {
        let r = (a.actions[i] % 7) as f32 * 0.1 - 0.3;
        ro.push(&obs[i * OBS..(i + 1) * OBS], a.actions[i], a.logp[i], a.values[i], r, None);
        if (i + 1) % 128 == 0 {
            ro.end_segment(0.0);
        }
    }
    ro
}

fn graph(rng: &mut Rng, cfg: &GnnCfg) -> Graph {
    let n = 20;
    let x: Vec<f32> = (0..n * cfg.node_in).map(|_| rng.normal()).collect();
    let (mut src, mut dst) = (vec![], vec![]);
    for a in 0..n {
        for _ in 0..3 {
            let b = rng.below(n);
            if b != a {
                src.extend([a, b]);
                dst.extend([b, a]);
            }
        }
    }
    let ea: Vec<f32> = (0..src.len() * cfg.edge_in).map(|_| rng.normal()).collect();
    Graph::new(x, cfg.node_in, src, dst, Some((ea, cfg.edge_in))).unwrap()
}

fn bench<B: Backend>(be: &B, name: &str, reps: usize) -> Result<()> {
    println!("== {name} ==");
    // --- PPO update, MLP actor-critic
    let ac = ActorCritic::new(be, OBS, &[256, 256], NA, Act::Tanh, 1);
    let mut rng = Rng::new(7);
    let ro0 = mlp_rollout(&FrozenPolicy::from_actor_critic(be, &ac), &mut rng);
    let mut ppo = Ppo::new(PpoCfg { minibatch: 256, epochs: 4, ..Default::default() }, 1);
    let ms = best(reps, || {
        let mut ro = ro0.clone();
        let st = ppo.update(be, &ac, &mut ro)?;
        assert_eq!(st.minibatches, 32);
        Ok(())
    })?;
    println!("{:<44} {:>10.1} ms  ({:.2} ms / minibatch)", "PPO update 200-256-256-64, 2048 st, mb 256 x4", ms, ms / 32.0);

    // --- PPO update, 2-layer GNN
    let mut cfg = GnnCfg::new(8, 4, 64, 2);
    cfg.head_hidden = 64;
    let gm = GnnActorCritic::new(be, cfg.clone(), 2);
    let f = FrozenGnn::from_gnn(be, &gm);
    let mut ro0 = Rollout::new(0, 20);
    let mut obs = Vec::new();
    let mut s = Scratch::default();
    for _ in 0..512 {
        let g = graph(&mut rng, &cfg);
        let a = f.act(&g, None, Some(&mut rng), &mut s)?;
        ro0.push(&[], a.actions[0], a.logp[0], a.values[0], (a.actions[0] % 3) as f32 * 0.5, None);
        ro0.end_segment(0.0);
        obs.push(g);
    }
    let params = gm.params();
    let mut ppo = Ppo::new(PpoCfg { minibatch: 128, epochs: 4, ..Default::default() }, 2);
    let ms = best(reps, || {
        let mut ro = ro0.clone();
        let st = ppo.update_with(be, &params, &mut ro, |t, ids| {
            let gs: Vec<Graph> = ids.iter().map(|&i| obs[i].clone()).collect();
            gm.policy_out(t, &Graph::batch(&gs)?, None)
        })?;
        assert_eq!(st.minibatches, 16);
        Ok(())
    })?;
    println!("{:<44} {:>10.1} ms  ({:.2} ms / minibatch)", "PPO update GNN 2x64, 512 graphs, mb 128 x4", ms, ms / 16.0);

    // --- tape forward / forward + backward
    for batch in [64usize, 256, 1024] {
        let x: Vec<f32> = (0..batch * OBS).map(|_| rng.normal()).collect();
        let fwd = |back: bool| -> Result<()> {
            let mut t = Tape::new(be);
            let xv = t.input(&x, &[batch, OBS]);
            let l = ac.actor.forward(&mut t, xv)?;
            let v = ac.critic.forward(&mut t, xv)?;
            let (lm, vm) = (t.mean(l), t.mean(v));
            let loss = t.add(lm, vm)?;
            if back {
                t.backward(loss)?;
                // a gradient on the host, so a device backend has finished the pass
                let p = &ac.actor.layers[0].w;
                let g = t.param_var(p).and_then(|v| t.grad(v)).expect("grad");
                std::hint::black_box(be.download(g));
            } else {
                std::hint::black_box(t.value(loss));
            }
            Ok(())
        };
        let f = best(reps.max(3), || fwd(false))?;
        let fb = best(reps.max(3), || fwd(true))?;
        println!("{:<44} {:>10.2} ms fwd {:>9.2} ms fwd+bwd", format!("tape actor-critic, batch {batch}"), f, fb);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which = args.first().map(String::as_str).unwrap_or("all");
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
    let load = std::process::Command::new("sysctl").args(["-n", "vm.loadavg"]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    println!("best of {reps}; load average {}", load.unwrap_or_default());
    if which == "cpu" || which == "all" {
        bench(&Cpu, "cpu", reps)?;
    }
    #[cfg(feature = "metal")]
    if which == "metal" || which == "all" {
        // OJAS_METAL_PROFILE=1: one command buffer per launch, GPU time per kernel (slow)
        let profile = std::env::var("OJAS_METAL_PROFILE").is_ok_and(|v| v == "1");
        let gpu = if profile { ojas_learn::metal::Metal::profiled()? } else { ojas_learn::metal::Metal::new()? };
        bench(&gpu, "metal", reps)?;
        for (k, ms, n) in gpu.take_profile() {
            println!("{k:<28} {n:>8} launches {ms:>10.1} ms");
        }
    }
    #[cfg(not(feature = "metal"))]
    if which == "metal" {
        anyhow::bail!("built without --features metal");
    }
    Ok(())
}
