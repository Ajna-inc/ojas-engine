//! The frozen policy against the tape: same numbers, safe from many threads at once,
//! and a save / load round trip through safetensors.

use ojas_learn::cpu::Cpu;
use ojas_learn::rl::{Act, ActorCritic, FrozenPolicy, Rng, Scratch};
use ojas_learn::Tape;

fn obs(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.normal()).collect()
}

/// logits and values from the tape (the learner's view).
fn tape_forward(ac: &ActorCritic<Cpu>, x: &[f32], batch: usize) -> (Vec<f32>, Vec<f32>) {
    let mut t = Tape::new(&Cpu);
    let xv = t.input(x, &[batch, ac.actor.inp()]);
    let l = ac.actor.forward(&mut t, xv).unwrap();
    let v = ac.critic.forward(&mut t, xv).unwrap();
    (t.value(l), t.value(v))
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs() / x.abs().max(1.0)).fold(0.0, f32::max)
}

#[test]
fn frozen_equals_tape() {
    // widths off the 16-column tile and batches off the 4-row block
    for (obs_dim, hidden, na, act) in [(37, vec![64, 64], 11, Act::Tanh), (200, vec![256, 256], 64, Act::Relu), (5, vec![19], 3, Act::Relu)] {
        let ac = ActorCritic::new(&Cpu, obs_dim, &hidden, na, act, 7);
        // the policy head's gain of 0.01 gives tiny logits; scale it to a trained
        // policy's range so the comparison is not trivially small
        let head = ac.actor.layers.last().unwrap();
        Cpu.scale(&head.w.val, 100.0);
        let fp = FrozenPolicy::from_actor_critic(&Cpu, &ac);
        let mut s = Scratch::default();
        for batch in [1, 3, 4, 9, 64] {
            let x = obs(batch * obs_dim, batch as u64);
            let (tl, tv) = tape_forward(&ac, &x, batch);
            let (mut fl, mut fv) = (vec![0.0; batch * na], vec![0.0; batch]);
            fp.forward(&x, batch, &mut fl, &mut fv, &mut s);
            let (el, ev) = (worst(&tl, &fl), worst(&tv, &fv));
            assert!(el <= 1e-5 && ev <= 1e-5, "{obs_dim}-{hidden:?}-{na} batch {batch}: logits {el:.2e} values {ev:.2e}");
        }
    }
}

use ojas_learn::backend::Backend;

#[test]
fn frozen_is_shared_across_threads() {
    let ac = ActorCritic::new(&Cpu, 48, &[128, 128], 16, Act::Tanh, 3);
    let fp = FrozenPolicy::from_actor_critic(&Cpu, &ac);
    let batch = 8;
    let inputs: Vec<Vec<f32>> = (0..16).map(|i| obs(batch * 48, 100 + i)).collect();
    // single-threaded reference
    let want: Vec<(Vec<f32>, Vec<f32>)> = inputs
        .iter()
        .map(|x| {
            let (mut l, mut v) = (vec![0.0; batch * 16], vec![0.0; batch]);
            fp.forward(x, batch, &mut l, &mut v, &mut Scratch::default());
            (l, v)
        })
        .collect();
    // 16 threads × 200 calls on one shared policy (a clone is a refcount bump)
    std::thread::scope(|sc| {
        for (i, x) in inputs.iter().enumerate() {
            let (fp, want) = (fp.clone(), &want[i]);
            sc.spawn(move || {
                for k in 0..200 {
                    let (mut l, mut v) = (vec![0.0; batch * 16], vec![0.0; batch]);
                    fp.forward_tls(x, batch, &mut l, &mut v);
                    assert_eq!((&l, &v), (&want.0, &want.1), "thread {i} call {k}");
                    let mut rng = Rng::new(k);
                    let a = fp.act_tls(x, batch, None, Some(&mut rng));
                    assert_eq!(a.values, want.1);
                }
            });
        }
    });
}

#[test]
fn act_respects_masks_and_is_seeded() {
    let ac = ActorCritic::new(&Cpu, 6, &[32], 5, Act::Tanh, 11);
    let fp = FrozenPolicy::from_actor_critic(&Cpu, &ac);
    let batch = 400;
    let x = obs(batch * 6, 5);
    let mask: Vec<f32> = (0..batch * 5).map(|i| if i % 5 == 2 || i % 5 == 4 { 0.0 } else { 1.0 }).collect();
    let mut s = Scratch::default();
    let a = fp.act(&x, batch, Some(&mask), Some(&mut Rng::new(1)), &mut s);
    let b = fp.act(&x, batch, Some(&mask), Some(&mut Rng::new(1)), &mut s);
    assert_eq!(a.actions, b.actions);
    assert!(a.actions.iter().all(|&k| k != 2 && k != 4));
    // near-uniform policy (head gain 0.01): every valid action shows up
    for k in [0, 1, 3] {
        assert!(a.actions.iter().filter(|&&v| v == k).count() > 80, "action {k}");
    }
    assert!(a.logp.iter().all(|&l| (l - (1.0f32 / 3.0).ln()).abs() < 0.05));
    let g = fp.act(&x, batch, Some(&mask), None, &mut s);
    assert!(g.actions.iter().all(|&k| k != 2 && k != 4));
}

#[test]
fn save_load_round_trip() {
    let dir = std::env::temp_dir().join(format!("ojas_rl_frozen_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ac.safetensors");
    let ac = ActorCritic::new(&Cpu, 20, &[64, 32], 9, Act::Relu, 21);
    ac.save(&Cpu, &path).unwrap();

    // into a differently seeded model: identical afterwards
    let other = ActorCritic::new(&Cpu, 20, &[64, 32], 9, Act::Relu, 22);
    other.load(&Cpu, &path).unwrap();
    for (p, q) in ac.params().iter().zip(other.params()) {
        assert_eq!(p.name, q.name);
        assert_eq!(Cpu.download(&p.val), Cpu.download(&q.val), "{}", p.name);
    }
    // straight into a frozen policy, no backend
    let fp = FrozenPolicy::load(&path, Act::Relu).unwrap();
    let want = FrozenPolicy::from_actor_critic(&Cpu, &ac);
    let x = obs(5 * 20, 9);
    let mut s = Scratch::default();
    let (mut l1, mut v1, mut l2, mut v2) = (vec![0.0; 45], vec![0.0; 5], vec![0.0; 45], vec![0.0; 5]);
    fp.forward(&x, 5, &mut l1, &mut v1, &mut s);
    want.forward(&x, 5, &mut l2, &mut v2, &mut s);
    assert_eq!((l1, v1), (l2, v2));

    // a shape mismatch is an error, not a silent partial load
    let wrong = ActorCritic::new(&Cpu, 20, &[64, 16], 9, Act::Relu, 1);
    assert!(wrong.load(&Cpu, &path).is_err());
    std::fs::remove_dir_all(&dir).ok();
}
