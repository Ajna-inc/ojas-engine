//! Graph policies: the frozen copy against the tape, save / load, sharing across
//! threads, and learning a task a per-node MLP cannot — supervised and with PPO.
//!
//! The task: random graphs of 6–10 nodes with one scalar feature each; the answer is
//! the node whose neighbours' features sum highest. A node's own feature says nothing
//! about it, so the same network with zero message-passing layers (an MLP on node
//! features alone) stays near chance while two layers solve it.

use ojas_learn::backend::Backend;
use ojas_learn::cpu::Cpu;
use ojas_learn::rl::ppo::clip_and_step;
use ojas_learn::rl::{Act, Aggr, Categorical, FrozenGnn, GnnActorCritic, GnnCfg, Graph, Ppo, PpoCfg, Rng, Rollout, Scratch};
use ojas_learn::{AdamW, Tape};

/// A random undirected graph and its answer (with a margin of at least 0.1 over the
/// runner-up, so the label is not decided by rounding).
fn task(rng: &mut Rng) -> (Graph, usize) {
    loop {
        let n = 6 + rng.below(5);
        let x: Vec<f32> = (0..n).map(|_| rng.uniform()).collect();
        let (mut src, mut dst) = (vec![], vec![]);
        for a in 0..n {
            for b in a + 1..n {
                if rng.uniform() < 0.3 {
                    src.extend([a, b]);
                    dst.extend([b, a]);
                }
            }
        }
        let mut score = vec![0.0f32; n];
        for (&s, &d) in src.iter().zip(&dst) {
            score[d] += x[s];
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
        if score[order[0]] - score[order[1]] >= 0.1 {
            return (Graph::new(x, 1, src, dst, None).unwrap(), order[0]);
        }
    }
}

fn cfg(layers: usize) -> GnnCfg {
    let mut c = GnnCfg::new(1, 0, 32, layers);
    c.aggr = Aggr::Sum;
    c
}

/// Greedy accuracy of the frozen copy on `n` fresh graphs.
fn accuracy(f: &FrozenGnn, seed: u64, n: usize) -> f32 {
    let mut rng = Rng::new(seed);
    let mut s = Scratch::default();
    let hits = (0..n)
        .filter(|_| {
            let (g, y) = task(&mut rng);
            f.act(&g, None, None, &mut s).unwrap().actions[0] == y
        })
        .count();
    hits as f32 / n as f32
}

/// Cross-entropy over each graph's nodes, AdamW, `steps` batches of 32 graphs.
fn supervised<B: Backend>(be: &B, layers: usize, steps: usize) -> GnnActorCritic<B> {
    let m = GnnActorCritic::new(be, cfg(layers), 1);
    let mut opt = AdamW { lr: 3e-3, wd: 0.0, ..Default::default() };
    let mut rng = Rng::new(2);
    let params = m.params();
    for _ in 0..steps {
        let (gs, ys): (Vec<Graph>, Vec<usize>) = (0..32).map(|_| task(&mut rng)).unzip();
        let g = Graph::batch(&gs).unwrap();
        let mut t = Tape::new(be);
        let o = m.forward(&mut t, &g).unwrap();
        let d = Categorical::new(&mut t, o.logits, Some(&o.slot_mask)).unwrap();
        let lp = d.log_prob(&mut t, &ys).unwrap();
        let l = t.mean(lp);
        let loss = t.scale(l, -1.0).unwrap();
        t.backward(loss).unwrap();
        clip_and_step(be, &mut opt, &t, &params, 1.0, 0.0);
    }
    m
}

#[test]
#[cfg_attr(debug_assertions, ignore = "trains a policy: run with --release")]
fn gnn_learns_what_a_node_mlp_cannot() {
    let gnn = supervised(&Cpu, 2, 400);
    let mlp = supervised(&Cpu, 0, 400);
    let (a_gnn, a_mlp) = (accuracy(&FrozenGnn::from_gnn(&Cpu, &gnn), 77, 500), accuracy(&FrozenGnn::from_gnn(&Cpu, &mlp), 77, 500));
    eprintln!("held-out accuracy: gnn {a_gnn:.3}, node-only mlp {a_mlp:.3}");
    assert!(a_gnn >= 0.9, "gnn accuracy {a_gnn}");
    assert!(a_mlp <= 0.4, "node-only accuracy {a_mlp}");
}

/// PPO on one-step episodes (see a graph, pick a node, reward 1 for the answer):
/// greedy accuracy before and after.
fn ppo_gnn<B: Backend>(be: &B) -> (f32, f32) {
    let m = GnnActorCritic::new(be, cfg(2), 3);
    let pcfg = PpoCfg { lr: 2e-3, minibatch: 64, epochs: 4, ent_coef: 0.003, ..Default::default() };
    let mut ppo = Ppo::new(pcfg, 3);
    let mut rng = Rng::new(4);
    let mut s = Scratch::default();
    let params = m.params();
    let before = accuracy(&FrozenGnn::from_gnn(be, &m), 99, 300);
    for _ in 0..30 {
        let f = FrozenGnn::from_gnn(be, &m);
        let mut ro = Rollout::new(0, 16);
        let mut obs = Vec::new();
        for _ in 0..256 {
            let (g, y) = task(&mut rng);
            let a = f.act(&g, None, Some(&mut rng), &mut s).unwrap();
            ro.push(&[], a.actions[0], a.logp[0], a.values[0], (a.actions[0] == y) as u8 as f32, None);
            ro.end_segment(0.0);
            obs.push(g);
        }
        ppo.update_with(be, &params, &mut ro, |t, ids| {
            let gs: Vec<Graph> = ids.iter().map(|&i| obs[i].clone()).collect();
            m.policy_out(t, &Graph::batch(&gs)?, None)
        })
        .unwrap();
    }
    let after = accuracy(&FrozenGnn::from_gnn(be, &m), 99, 300);
    (before, after)
}

#[test]
#[cfg_attr(debug_assertions, ignore = "trains a policy: run with --release")]
fn ppo_trains_a_gnn_policy() {
    let (before, after) = ppo_gnn(&Cpu);
    eprintln!("ppo gnn greedy accuracy: {before:.3} → {after:.3}");
    assert!(after >= 0.8, "PPO-trained GNN accuracy {after}");
}

#[cfg(feature = "metal")]
#[test]
#[cfg_attr(debug_assertions, ignore = "trains a policy: run with --release")]
fn ppo_trains_a_gnn_policy_on_metal() {
    let gpu = match ojas_learn::metal::Metal::new() {
        Ok(m) => m,
        Err(e) if format!("{e:#}").contains("no Metal device") => return,
        Err(e) => panic!("{e:#}"),
    };
    let (before, after) = ppo_gnn(&gpu);
    eprintln!("metal ppo gnn greedy accuracy: {before:.3} → {after:.3}");
    assert!(after >= 0.8, "PPO-trained GNN accuracy on Metal {after}");
}

#[test]
fn frozen_gnn_equals_tape_and_round_trips() {
    for (aggr, edge_in, act) in [(Aggr::Sum, 0, Act::Relu), (Aggr::Mean, 3, Act::Tanh)] {
        let mut c = GnnCfg::new(5, edge_in, 24, 3);
        c.aggr = aggr;
        c.act = act;
        c.head_hidden = 17;
        let m = GnnActorCritic::new(&Cpu, c.clone(), 8);
        for p in [&m.pi, &m.v] {
            for q in p.params() {
                Cpu.scale(&q.val, 20.0); // past the 0.01 head gain, so logits are not ~0
            }
        }
        let mut rng = Rng::new(9);
        let gs: Vec<Graph> = (0..4)
            .map(|k| {
                let n = 3 + k * 2;
                let e = if k == 1 { 0 } else { n * 2 }; // one graph without edges
                let x: Vec<f32> = (0..n * 5).map(|_| rng.normal()).collect();
                let src: Vec<usize> = (0..e).map(|_| rng.below(n)).collect();
                let dst: Vec<usize> = (0..e).map(|_| rng.below(n)).collect();
                let ea = (edge_in > 0).then(|| ((0..e * edge_in).map(|_| rng.normal()).collect(), edge_in));
                Graph::new(x, 5, src, dst, ea).unwrap()
            })
            .collect();
        let g = Graph::batch(&gs).unwrap();
        let mut t = Tape::new(&Cpu);
        let o = m.forward(&mut t, &g).unwrap();
        let (tl, tv) = (t.value(o.node_logits), t.value(o.values));
        let f = FrozenGnn::from_gnn(&Cpu, &m);
        let ev = f.forward(&g, &mut Scratch::default()).unwrap();
        let worst = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs() / x.abs().max(1.0)).fold(0.0f32, f32::max);
        let (el, evv) = (worst(&tl, &ev.node_logits), worst(&tv, &ev.values));
        assert!(el <= 1e-5 && evv <= 1e-5, "{aggr:?}: logits {el:.2e} values {evv:.2e}");

        // save → load (tape model and frozen) → identical numbers
        let dir = std::env::temp_dir().join(format!("ojas_rl_gnn_{}_{edge_in}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gnn.safetensors");
        m.save(&Cpu, &path).unwrap();
        let other = GnnActorCritic::new(&Cpu, c.clone(), 1234);
        other.load(&Cpu, &path).unwrap();
        for (p, q) in m.params().iter().zip(other.params()) {
            assert_eq!(Cpu.download(&p.val), Cpu.download(&q.val), "{}", p.name);
        }
        let fl = FrozenGnn::load(&path, &c).unwrap();
        let ev2 = fl.forward(&g, &mut Scratch::default()).unwrap();
        assert_eq!((&ev.node_logits, &ev.values), (&ev2.node_logits, &ev2.values));
        let mut wrong = c.clone();
        wrong.layers = 2;
        assert!(FrozenGnn::load(&path, &wrong).is_err());
        std::fs::remove_dir_all(&dir).ok();

        // shared across threads
        let want = ev.node_logits.clone();
        std::thread::scope(|sc| {
            for _ in 0..8 {
                let (f, g, want) = (&f, &g, &want);
                sc.spawn(move || {
                    let mut s = Scratch::default();
                    for _ in 0..50 {
                        assert_eq!(&f.forward(g, &mut s).unwrap().node_logits, want);
                    }
                });
            }
        });
        // actions stay inside each graph and respect a node mask
        let mask: Vec<f32> = (0..g.n_nodes).map(|i| (i % 2) as f32).collect();
        let a = f.act(&g, Some(&mask), Some(&mut Rng::new(1)), &mut Scratch::default()).unwrap();
        for (k, &act) in a.actions.iter().enumerate() {
            let node = g.node_start[k] + act;
            assert!(node < g.node_start[k + 1] && mask[node] == 1.0, "graph {k}: action {act}");
        }
    }
}
