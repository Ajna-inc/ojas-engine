//! Frozen actor-critic forward: 200 inputs → 256 → 256 → 64 actions (+ the critic),
//! batches of 1, 64 and 1024, one thread and all threads; the tape's CPU forward for
//! reference.
//!
//!     cargo run -p ojas-learn --release --example frozen_bench

use std::time::Instant;

use ojas_learn::cpu::Cpu;
use ojas_learn::rl::{Act, ActorCritic, FrozenPolicy, Rng, Scratch};
use ojas_learn::Tape;

const OBS: usize = 200;
const NA: usize = 64;

fn main() {
    let ac = ActorCritic::new(&Cpu, OBS, &[256, 256], NA, Act::Tanh, 1);
    let fp = FrozenPolicy::from_actor_critic(&Cpu, &ac);
    // multiply-adds per observation: actor + critic
    let macs = (OBS * 256 + 256 * 256 + 256 * NA) + (OBS * 256 + 256 * 256 + 256);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("actor-critic {OBS}-256-256-{NA} (+critic), {:.2} MFLOP per observation, {threads} threads", 2.0 * macs as f64 / 1e6);
    println!("{:>6} {:>12} {:>14} {:>9} {:>16}", "batch", "µs / call", "obs / s (1 t)", "GFLOP/s", "obs / s (all t)");
    let mut rng = Rng::new(3);
    for batch in [1usize, 64, 1024] {
        let x: Vec<f32> = (0..batch * OBS).map(|_| rng.normal()).collect();
        let (mut l, mut v) = (vec![0.0; batch * NA], vec![0.0; batch]);
        let mut s = Scratch::default();
        let iters = (200_000 / batch).max(20);
        for _ in 0..iters / 10 {
            fp.forward(&x, batch, &mut l, &mut v, &mut s);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            fp.forward(&x, batch, &mut l, &mut v, &mut s);
        }
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let ops = (batch as f64) / dt;
        // every thread its own scratch, one shared policy
        let t0 = Instant::now();
        std::thread::scope(|sc| {
            for _ in 0..threads {
                let (fp, x) = (&fp, &x);
                sc.spawn(move || {
                    let (mut l, mut v) = (vec![0.0; batch * NA], vec![0.0; batch]);
                    let mut s = Scratch::default();
                    for _ in 0..iters {
                        fp.forward(x, batch, &mut l, &mut v, &mut s);
                    }
                });
            }
        });
        let all = (threads * iters * batch) as f64 / t0.elapsed().as_secs_f64();
        println!("{batch:>6} {:>12.2} {:>14.0} {:>9.1} {:>16.0}", dt * 1e6, ops, ops * 2.0 * macs as f64 / 1e9, all);
    }
    // the tape's reference forward, for scale
    let batch = 64;
    let x: Vec<f32> = (0..batch * OBS).map(|_| rng.normal()).collect();
    let iters = 50;
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut t = Tape::new(&Cpu);
        let xv = t.input(&x, &[batch, OBS]);
        let a = ac.actor.forward(&mut t, xv).unwrap();
        let c = ac.critic.forward(&mut t, xv).unwrap();
        std::hint::black_box((t.value(a), t.value(c)));
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    println!("tape (CPU reference) batch {batch}: {:.0} µs / call, {:.0} obs / s", dt * 1e6, batch as f64 / dt);
}
