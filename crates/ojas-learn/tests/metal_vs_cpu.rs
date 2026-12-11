//! The Metal backend against the CPU reference: the same tape program on both, forward values and
//! every gradient compared. Mirrors `cuda_vs_cpu.rs` -- same cases, same tolerances, same `TapeOps`
//! shim -- swapped onto `metal::Metal`.
#![cfg(feature = "metal")]

use ojas_learn::backend::Backend;
use ojas_learn::cpu::Cpu;
use ojas_learn::metal::Metal;
use ojas_learn::{AdamW, BnRunning, Binary, Param, Tape, Unary, Var};

fn vals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn metal() -> Option<Metal> {
    match Metal::new() {
        Ok(m) => Some(m),
        Err(e) if format!("{e:#}").contains("no Metal device") => {
            eprintln!("skipped: no Metal device ({e:#})");
            None
        }
        Err(e) => panic!("Metal backend failed to start: {e:#}"),
    }
}

/// Run `f` on both backends with the same inputs (all differentiable); return
/// (cpu, metal) x (loss, grads).
/// A loss and the gradient of every input, from one backend.
type LossGrads = (f32, Vec<Vec<f32>>);

fn both<F>(inputs: &[(Vec<f32>, Vec<usize>)], f: F) -> Option<(LossGrads, LossGrads)>
where
    F: Fn(&mut dyn TapeOps, &[Var]) -> Var,
{
    let gpu = metal()?;
    fn run<B: Backend>(be: &B, inputs: &[(Vec<f32>, Vec<usize>)], f: &dyn Fn(&mut dyn TapeOps, &[Var]) -> Var) -> (f32, Vec<Vec<f32>>)
    where
        for<'a> Tape<'a, B>: TapeOps,
    {
        let mut t = Tape::new(be);
        let vs: Vec<Var> = inputs.iter().map(|(d, s)| t.var(d, s)).collect();
        let l = f(&mut t, &vs);
        t.backward(l).unwrap();
        (t.value(l)[0], vs.iter().map(|&v| t.grad_vec(v).unwrap()).collect())
    }
    Some((run(&Cpu, inputs, &f), run(&gpu, inputs, &f)))
}

/// Object-safe view of the tape ops the tests use, so one closure drives both backends.
trait TapeOps {
    fn unary(&mut self, op: Unary, x: Var) -> Var;
    fn binary(&mut self, op: Binary, a: Var, b: Var) -> Var;
    fn matmul_opts(&mut self, a: Var, b: Var, tb: bool) -> Var;
    fn linear(&mut self, x: Var, w: Var, b: Option<Var>) -> Var;
    fn softmax(&mut self, x: Var) -> Var;
    fn layer_norm(&mut self, x: Var, g: Var, b: Var) -> Var;
    fn permute(&mut self, x: Var, p: &[usize]) -> Var;
    fn slice(&mut self, x: Var, axis: usize, s: usize, e: usize) -> Var;
    fn concat(&mut self, xs: &[Var], axis: usize) -> Var;
    fn weighted_sum(&mut self, y: Var) -> Var;
}

impl<B: Backend> TapeOps for Tape<'_, B> {
    fn unary(&mut self, op: Unary, x: Var) -> Var {
        Tape::unary(self, op, x)
    }
    fn binary(&mut self, op: Binary, a: Var, b: Var) -> Var {
        Tape::binary(self, op, a, b).unwrap()
    }
    fn matmul_opts(&mut self, a: Var, b: Var, tb: bool) -> Var {
        Tape::matmul_opts(self, a, b, tb).unwrap()
    }
    fn linear(&mut self, x: Var, w: Var, b: Option<Var>) -> Var {
        Tape::linear(self, x, w, b).unwrap()
    }
    fn softmax(&mut self, x: Var) -> Var {
        Tape::softmax(self, x)
    }
    fn layer_norm(&mut self, x: Var, g: Var, b: Var) -> Var {
        Tape::layer_norm(self, x, g, b, 1e-5)
    }
    fn permute(&mut self, x: Var, p: &[usize]) -> Var {
        Tape::permute(self, x, p).unwrap()
    }
    fn slice(&mut self, x: Var, axis: usize, s: usize, e: usize) -> Var {
        Tape::slice(self, x, axis, s, e).unwrap()
    }
    fn concat(&mut self, xs: &[Var], axis: usize) -> Var {
        Tape::concat(self, xs, axis).unwrap()
    }
    fn weighted_sum(&mut self, y: Var) -> Var {
        let n: usize = self.shape(y).iter().product();
        let w: Vec<f32> = (0..n).map(|i| 0.3 + (i % 7) as f32 * 0.17).collect();
        let s = self.shape(y).to_vec();
        let wv = self.input(&w, &s);
        let p = Tape::mul(self, y, wv).unwrap();
        self.sum(p)
    }
}

fn close(name: &str, cpu: &(f32, Vec<Vec<f32>>), gpu: &(f32, Vec<Vec<f32>>), tol: f32) {
    let rel = |a: f32, b: f32| (a - b).abs() / a.abs().max(1.0);
    assert!(rel(cpu.0, gpu.0) < tol.max(1e-4), "{name}: loss cpu {} metal {}", cpu.0, gpu.0);
    let mut worst = 0.0f32;
    for (k, (a, b)) in cpu.1.iter().zip(&gpu.1).enumerate() {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let e = rel(*x, *y);
            assert!(e < tol, "{name}: grad {k}[{i}] cpu {x} metal {y}");
            worst = worst.max(e);
        }
    }
    eprintln!("{name}: loss {} vs {}, worst grad err {worst:.2e}", cpu.0, gpu.0);
}

#[test]
fn elementwise_and_broadcast() {
    for op in [Unary::Relu, Unary::Sigmoid, Unary::Silu, Unary::Tanh, Unary::Gelu, Unary::Exp, Unary::Neg] {
        let Some((c, g)) = both(&[(vals(3000, 1), vec![3, 1000])], |t, v| {
            let y = t.unary(op, v[0]);
            t.weighted_sum(y)
        }) else { return };
        close(&format!("{op:?}"), &c, &g, 1e-4);
    }
    for op in [Binary::Add, Binary::Sub, Binary::Mul, Binary::Max, Binary::Min] {
        let Some((c, g)) = both(&[(vals(2 * 70 * 33, 2), vec![2, 70, 33]), (vals(33, 3), vec![33])], |t, v| {
            let y = t.binary(op, v[0], v[1]);
            t.weighted_sum(y)
        }) else { return };
        close(&format!("{op:?}"), &c, &g, 1e-4);
    }
    // gradients that reduce a long middle axis, a long leading axis, and everything
    // (the threadgroup-per-output reduce_to path), next to a short one
    for (sa, sb) in [(vec![5, 300, 4], vec![5, 1, 4]), (vec![2000, 3], vec![1, 3]), (vec![40, 50], vec![1]), (vec![6, 7, 8], vec![6, 1, 1])] {
        let (na, nb) = (sa.iter().product(), sb.iter().product());
        let Some((c, g)) = both(&[(vals(na, 4), sa.clone()), (vals(nb, 5), sb.clone())], |t, v| {
            let y = t.binary(Binary::Mul, v[0], v[1]);
            t.weighted_sum(y)
        }) else { return };
        close(&format!("reduce {sa:?} to {sb:?}"), &c, &g, 1e-3);
    }
}

#[test]
fn gemm_every_layout() {
    // batched, shared, trans_b, linear -- M, N, K all off the 64 tile edge
    let Some((c, g)) = both(&[(vals(3 * 130 * 70, 4), vec![3, 130, 70]), (vals(3 * 70 * 90, 5), vec![3, 70, 90])], |t, v| {
        let y = t.matmul_opts(v[0], v[1], false);
        t.weighted_sum(y)
    }) else { return };
    close("matmul batched", &c, &g, 1e-3);
    let Some((c, g)) = both(&[(vals(3 * 130 * 70, 6), vec![3, 130, 70]), (vals(90 * 70, 7), vec![90, 70]), (vals(90, 8), vec![90])], |t, v| {
        let y = t.linear(v[0], v[1], Some(v[2]));
        t.weighted_sum(y)
    }) else { return };
    close("linear", &c, &g, 1e-3);
    let Some((c, g)) = both(&[(vals(2 * 77 * 40, 9), vec![2, 77, 40]), (vals(2 * 65 * 40, 10), vec![2, 65, 40])], |t, v| {
        let y = t.matmul_opts(v[0], v[1], true);
        t.weighted_sum(y)
    }) else { return };
    close("matmul trans_b", &c, &g, 1e-3);
}

#[test]
fn gemm_primitive_every_variant() {
    // The `gemm` primitive itself over what the tape never asks for (ta with tb, alpha and
    // beta, element offsets) and the shapes that pick the device's other paths: rows that
    // are 16-byte aligned or not, and few output tiles over a long K (split K).
    use ojas_learn::backend::Gemm;
    fn on<B: Backend>(be: &B, a: &[f32], b: &[f32], c: &[f32], g: &Gemm) -> Vec<f32> {
        let (a, b, c) = (be.upload(a), be.upload(b), be.upload(c));
        be.gemm(&a, &b, &c, g);
        be.download(&c)
    }
    let Some(gpu) = metal() else { return };
    let shapes = [(44, 96, 1024, 1), (13, 70, 300, 1), (64, 64, 64, 1), (130, 90, 70, 3), (8, 12, 2000, 2)];
    for (m, n, k, batch) in shapes {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            for (alpha, beta, off) in [(1.0, 0.0, 0), (0.5, 1.0, 0), (2.0, -0.5, 3)] {
                let g = Gemm { batch, sa: m * k, sb: k * n, sc: m * n, alpha, beta, oa: off, ob: 2 * off, oc: off, ..Gemm::plain(m, n, k, ta, tb) };
                let (a, b, c) = (vals(off + batch * m * k, 30), vals(2 * off + batch * k * n, 31), vals(off + batch * m * n, 32));
                let (want, got) = (on(&Cpu, &a, &b, &c, &g), on(&gpu, &a, &b, &c, &g));
                let worst = want.iter().zip(&got).map(|(x, y)| (x - y).abs() / x.abs().max(1.0)).fold(0.0f32, f32::max);
                assert!(worst < 1e-4, "gemm {m}x{n}x{k} b{batch} ta {ta} tb {tb} alpha {alpha} beta {beta} off {off}: worst rel {worst:.2e}");
            }
        }
    }
}

#[test]
fn softmax_layernorm_wide_rows() {
    let Some((c, g)) = both(&[(vals(5 * 700, 11), vec![5, 700])], |t, v| {
        let y = t.softmax(v[0]);
        t.weighted_sum(y)
    }) else { return };
    close("softmax", &c, &g, 1e-4);
    let Some((c, g)) = both(&[(vals(300 * 520, 12), vec![300, 520]), (vals(520, 13), vec![520]), (vals(520, 14), vec![520])], |t, v| {
        let y = t.layer_norm(v[0], v[1], v[2]);
        t.weighted_sum(y)
    }) else { return };
    close("layer_norm", &c, &g, 1e-3);
}

#[test]
fn data_movement() {
    let Some((c, g)) = both(&[(vals(2 * 3 * 40 * 50, 15), vec![2, 3, 40, 50]), (vals(2 * 5 * 40 * 50, 16), vec![2, 5, 40, 50])], |t, v| {
        let a = t.permute(v[0], &[0, 2, 3, 1]);
        let b = t.slice(v[1], 1, 1, 4);
        let b = t.permute(b, &[0, 2, 3, 1]);
        let y = t.concat(&[a, b], 3);
        t.weighted_sum(y)
    }) else { return };
    close("permute/slice/concat", &c, &g, 1e-5);
    // attention's head split: the innermost axis stays contiguous, so whole float4 runs move
    let Some((c, g)) = both(&[(vals(6 * 4 * 24, 17), vec![6, 4, 24])], |t, v| {
        let h = t.slice(v[0], 1, 1, 3);
        let y = t.permute(h, &[1, 0, 2]);
        t.weighted_sum(y)
    }) else { return };
    close("head split", &c, &g, 1e-5);
}

fn weighted_sum<B: Backend>(t: &mut Tape<'_, B>, y: Var) -> Var {
    let n: usize = t.shape(y).iter().product();
    let w: Vec<f32> = (0..n).map(|i| 0.3 + (i % 7) as f32 * 0.17).collect();
    let s = t.shape(y).to_vec();
    let wv = t.input(&w, &s);
    let p = Tape::mul(t, y, wv).unwrap();
    t.sum(p)
}

/// One tape program run to (loss, every input's gradient) on a given backend. Each vision-op test
/// below builds a generic function rather than a closure, since a closure cannot implement both
/// `Fn(&mut Tape<Cpu>,..)` and `Fn(&mut Tape<Metal>,..)`, and calls it once per backend.
fn run<B: Backend>(be: &B, inputs: &[(Vec<f32>, Vec<usize>)], f: impl Fn(&mut Tape<'_, B>, &[Var]) -> Var) -> (f32, Vec<Vec<f32>>) {
    let mut t = Tape::new(be);
    let vs: Vec<Var> = inputs.iter().map(|(d, s)| t.var(d, s)).collect();
    let l = f(&mut t, &vs);
    t.backward(l).unwrap();
    (t.value(l)[0], vs.iter().map(|&v| t.grad_vec(v).unwrap()).collect())
}

#[test]
fn conv_pool_gridsample() {
    let Some(gpu) = metal() else { return };

    // NCHW 2x3x17x19, a 4x3x3x3 kernel: shapes off every tile/window edge.
    fn conv<B: Backend>(be: &B) -> (f32, Vec<Vec<f32>>) {
        run(be, &[(vals(2 * 3 * 17 * 19, 30), vec![2, 3, 17, 19]), (vals(4 * 3 * 3 * 3, 31), vec![4, 3, 3, 3]), (vals(4, 32), vec![4])], |t, v| {
            let y = t.conv2d(v[0], v[1], Some(v[2]), [2, 2], [1, 1, 1, 1], 1).unwrap();
            weighted_sum(t, y)
        })
    }
    close("conv2d", &conv(&Cpu), &conv(&gpu), 1e-3);

    fn maxp<B: Backend>(be: &B) -> (f32, Vec<Vec<f32>>) {
        run(be, &[(vals(2 * 3 * 17 * 19, 33), vec![2, 3, 17, 19])], |t, v| {
            let y = t.max_pool2d(v[0], [3, 3], [2, 2], [1, 1, 1, 1], false).unwrap();
            weighted_sum(t, y)
        })
    }
    close("max_pool2d", &maxp(&Cpu), &maxp(&gpu), 1e-4);

    fn avgp<B: Backend>(be: &B) -> (f32, Vec<Vec<f32>>) {
        run(be, &[(vals(2 * 3 * 17 * 19, 34), vec![2, 3, 17, 19])], |t, v| {
            let y = t.avg_pool2d(v[0], [3, 3], [2, 2], [1, 1, 1, 1], false, false).unwrap();
            weighted_sum(t, y)
        })
    }
    close("avg_pool2d", &avgp(&Cpu), &avgp(&gpu), 1e-4);

    // BatchNorm2d, train mode (bn_stats + bn_apply + bn_bwd + bn_wgrad): the
    // sequential double-reduce shape.
    fn bn<B: Backend>(be: &B) -> (f32, Vec<Vec<f32>>) {
        run(be, &[(vals(2 * 5 * 17 * 19, 35), vec![2, 5, 17, 19]), (vals(5, 36), vec![5]), (vals(5, 37), vec![5])], |t, v| {
            let bnr = BnRunning::new(t.be, 5);
            let y = t.batch_norm2d(v[0], v[1], v[2], &bnr, true).unwrap();
            weighted_sum(t, y)
        })
    }
    close("batch_norm2d", &bn(&Cpu), &bn(&gpu), 1e-3);

    // grid values near [-1, 1]: half in-bounds, half sampling past the edge, so
    // GridSample's zero-padding branch runs on both backends.
    fn gs<B: Backend>(be: &B) -> (f32, Vec<Vec<f32>>) {
        let grid: Vec<f32> = vals(2 * 5 * 6 * 2, 38).iter().map(|v| v * 1.3).collect();
        run(be, &[(vals(2 * 3 * 17 * 19, 39), vec![2, 3, 17, 19]), (grid, vec![2, 5, 6, 2])], |t, v| {
            let y = t.grid_sample(v[0], v[1]).unwrap();
            weighted_sum(t, y)
        })
    }
    close("grid_sample", &gs(&Cpu), &gs(&gpu), 1e-3);
}

#[test]
fn gather_rows_matches() {
    let Some(gpu) = metal() else { return };
    fn gr<B: Backend>(be: &B) -> (f32, Vec<Vec<f32>>) {
        run(be, &[(vals(2 * 9 * 4, 40), vec![2, 9, 4])], |t, v| {
            let idx = [0usize, 3, 5, 8, 1, 2, 0, 4, 7, 6];
            let y = t.gather_rows(v[0], &idx, 5).unwrap();
            weighted_sum(t, y)
        })
    }
    close("gather_rows", &gr(&Cpu), &gr(&gpu), 1e-5);
}

#[test]
fn adamw_steps_match() {
    let Some(gpu) = metal() else { return };
    fn steps<B: Backend>(be: &B) -> Vec<f32> {
        let p = Param::new(be, "w", &[64, 32], &vals(64 * 32, 20));
        let x = vals(16 * 32, 21);
        let mut opt = AdamW { lr: 1e-2, wd: 0.05, ..Default::default() };
        for _ in 0..5 {
            let mut t = Tape::new(be);
            let xv = t.input(&x, &[16, 32]);
            let w = t.param(&p);
            let y = t.linear(xv, w, None).unwrap();
            let y = t.unary(Unary::Tanh, y);
            let l = t.mean(y);
            t.backward(l).unwrap();
            opt.begin();
            opt.update(be, &p, t.grad(w).unwrap(), opt.wd);
        }
        be.download(&p.val)
    }
    let (c, g) = (steps(&Cpu), steps(&gpu));
    let worst = c.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-5, "AdamW after 5 steps: worst |delta| {worst}");
    eprintln!("adamw 5 steps: worst |delta| {worst:.2e}");
}

// ------------------------------------------------------------------ RL ops ---

#[test]
fn log_softmax_narrow_wide_and_masked() {
    let Some(gpu) = metal() else { return };
    // 7 columns (one partial pass of the threadgroup), 1000 (several passes), and
    // logits with the policy mask's −1e9 added
    fn ls<B: Backend>(be: &B, rows: usize, cols: usize, masked: bool) -> (f32, Vec<Vec<f32>>) {
        run(be, &[(vals(rows * cols, 70 + cols as u64), vec![rows, cols])], |t, v| {
            let x = if masked {
                let bias: Vec<f32> = (0..rows * cols).map(|i| if i % 3 == 1 { -1.0e9 } else { 0.0 }).collect();
                let b = t.input(&bias, &[rows, cols]);
                t.add(v[0], b).unwrap()
            } else {
                v[0]
            };
            let y = t.log_softmax(x);
            // the masked entries are ≈ −1e9: weight only the valid ones
            let w: Vec<f32> = (0..rows * cols).map(|i| if masked && i % 3 == 1 { 0.0 } else { 0.3 + (i % 7) as f32 * 0.17 }).collect();
            let wv = t.input(&w, &[rows, cols]);
            let p = t.mul(y, wv).unwrap();
            t.sum(p)
        })
    }
    close("log_softmax 5x7", &ls(&Cpu, 5, 7, false), &ls(&gpu, 5, 7, false), 1e-4);
    close("log_softmax 3x1000", &ls(&Cpu, 3, 1000, false), &ls(&gpu, 3, 1000, false), 1e-4);
    close("log_softmax masked 6x9", &ls(&Cpu, 6, 9, true), &ls(&gpu, 6, 9, true), 1e-4);
}

#[test]
fn max_mean_axis_match() {
    let Some(gpu) = metal() else { return };
    for axis in 0..3 {
        fn mx_on<B: Backend>(be: &B, axis: usize) -> (f32, Vec<Vec<f32>>) {
            run(be, &[(vals(3 * 5 * 70, 80), vec![3, 5, 70])], |t, v| {
                let a = t.max_axis(v[0], axis).unwrap();
                let b = t.mean_axis(v[0], axis).unwrap();
                let c = t.add(a, b).unwrap();
                weighted_sum(t, c)
            })
        }
        close(&format!("max_axis+mean_axis {axis}"), &mx_on(&Cpu, axis), &mx_on(&gpu, axis), 1e-5);
    }
}

#[test]
fn argmax_last_matches() {
    let Some(gpu) = metal() else { return };
    let (rows, cols) = (300, 37);
    let x = vals(rows * cols, 81);
    let want = {
        let o = Cpu.alloc(rows);
        Cpu.argmax_last(&Cpu.upload(&x), &o, rows, cols);
        Cpu.download(&o)
    };
    let o = gpu.alloc(rows);
    gpu.argmax_last(&gpu.upload(&x), &o, rows, cols);
    assert_eq!(gpu.download(&o), want);
}

#[test]
fn scatter_add_and_segment_mean_match() {
    let Some(gpu) = metal() else { return };
    // 500 edges into 64 nodes (many collisions on the atomic adds), 24 features
    fn sc<B: Backend>(be: &B) -> (f32, Vec<Vec<f32>>) {
        let idx: Vec<usize> = (0..500).map(|e| (e * 37 + e / 7) % 61).collect();
        run(be, &[(vals(500 * 24, 82), vec![500, 24])], |t, v| {
            let a = t.scatter_add_rows(v[0], &idx, 64).unwrap();
            let b = t.segment_mean(v[0], &idx, 64).unwrap();
            let c = t.add(a, b).unwrap();
            weighted_sum(t, c)
        })
    }
    close("scatter_add_rows+segment_mean", &sc(&Cpu), &sc(&gpu), 1e-4);
}

#[test]
fn gnn_forward_backward_matches() {
    use ojas_learn::rl::{Aggr, GnnActorCritic, GnnCfg, Graph};
    let Some(gpu) = metal() else { return };
    // three graphs of 9, 4 and 13 nodes with edge features, batched as one union
    fn graphs() -> Graph {
        let gs: Vec<Graph> = [(9usize, 20usize), (4, 5), (13, 40)]
            .iter()
            .enumerate()
            .map(|(k, &(n, e))| {
                let src: Vec<usize> = (0..e).map(|i| (i * 5 + k) % n).collect();
                let dst: Vec<usize> = (0..e).map(|i| (i * 3 + 1 + i / n) % n).collect();
                Graph::new(vals(n * 6, 90 + k as u64), 6, src, dst, Some((vals(e * 3, 95 + k as u64), 3))).unwrap()
            })
            .collect();
        Graph::batch(&gs).unwrap()
    }
    fn go<B: Backend>(be: &B, aggr: Aggr) -> (f32, Vec<Vec<f32>>) {
        let g = graphs();
        let mut cfg = GnnCfg::new(6, 3, 32, 2);
        cfg.aggr = aggr;
        let m = GnnActorCritic::new(be, cfg, 4);
        let mut t = Tape::new(be);
        let x = t.var(&g.x, &[g.n_nodes, 6]);
        let e = t.input(&g.edge_attr, &[g.n_edges(), 3]);
        let h = m.enc.forward(&mut t, x, Some(e), &g).unwrap();
        let o = m.heads(&mut t, h, &g).unwrap();
        let a = weighted_sum(&mut t, o.logits);
        let b = weighted_sum(&mut t, o.values);
        let l = Tape::add(&mut t, a, b).unwrap();
        t.backward(l).unwrap();
        let mut grads = vec![t.grad_vec(x).unwrap()];
        grads.extend(m.params().iter().map(|p| t.grad_vec(t.param_var(p).unwrap()).unwrap()));
        (t.value(l)[0], grads)
    }
    for aggr in [Aggr::Sum, Aggr::Mean] {
        close(&format!("gnn {aggr:?}"), &go(&Cpu, aggr), &go(&gpu, aggr), 1e-3);
    }
}

/// Launches are batched into one command buffer: a chain of dependent launches longer
/// than `MAX_QUEUED` (so it crosses an automatic submit), with inputs dropped while
/// still queued, must read back exactly as if each had run alone.
#[test]
fn batched_launches_keep_order_and_buffers() {
    let Some(gpu) = metal() else { return };
    let n = 1000;
    let y = gpu.alloc(n);
    let steps = 2 * ojas_learn::metal::MAX_QUEUED + 7;
    for s in 0..steps {
        // a fresh input each step, dropped right after its launch is encoded
        let x = gpu.upload(&vec![1.0 + (s % 3) as f32; n]);
        gpu.axpby(&x, &y, 1.0, 0.5); // y = 0.5·y + x: order-dependent
    }
    let mut want = 0.0f32;
    for s in 0..steps {
        want = 0.5 * want + 1.0 + (s % 3) as f32;
    }
    let got = gpu.download(&y);
    assert!(got.iter().all(|&v| v == want), "{} vs {want}", got[0]);
    gpu.flush(); // nothing queued: a no-op
}
