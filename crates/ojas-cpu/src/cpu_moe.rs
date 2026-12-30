//! The routed-expert feed-forward on the CPU, the reference of the CUDA expert layers: a router
//! scores the experts of a row, the best few are taken, their SwiGLU products are summed by weight and
//! a shared expert, where the file has one, is added. Expert weights stay in their stored block format and
//! an expert is dequantised only when a row of the batch has chosen it; the arithmetic is f32.
use crate::cpu_math::silu;
use anyhow::{bail, ensure, Context, Result};
use ojas_arch::MoeSpec;
use ojas_formats::gguf::{self, Gguf};
use std::collections::BTreeMap;

use std::sync::atomic::{AtomicU32, Ordering};

/// The smallest gap, since the last [`take_min_margin`], between the score of the last expert a row took and the first
/// it left (in logits for a softmax router): a row whose choice hangs on a gap that small can take the other expert on
/// another device, whose sums round differently, and then differs by far more than rounding.
static MIN_MARGIN: AtomicU32 = AtomicU32::new(0x7f80_0000);

/// The smallest routing margin seen since the last call (infinity when no row was routed), and a reset.
pub fn take_min_margin() -> f32 { f32::from_bits(MIN_MARGIN.swap(0x7f80_0000, Ordering::Relaxed)) }

/// A stack of `n` same-shaped matrices in a stored format: `rows` rows of `k` values each.
struct Stack {
    ty: u32,
    raw: Vec<u8>,
    n: usize,
    rows: usize,
    k: usize,
}

impl Stack {
    fn load(g: &mut Gguf, name: &str, n: usize, rows: usize, k: usize) -> Result<Stack> {
        let (dims, ty, raw) = g.read_tensor_raw(name).with_context(|| format!("reading {name}"))?;
        let elems = dims.iter().product::<u64>() as usize;
        ensure!(elems == n * rows * k, "{name}: {dims:?} is not {n} matrices of {rows} rows of {k}");
        Ok(Stack { ty, raw, n, rows, k })
    }

    /// Matrix `i` as f32, `rows * k` values.
    fn matrix(&self, i: usize) -> Vec<f32> {
        debug_assert!(i < self.n);
        let elems = self.rows * self.k;
        let bytes = self.raw.len() / self.n;
        let part = &self.raw[i * bytes..(i + 1) * bytes];
        if self.ty == 0 { return part.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(); }
        gguf::dequant_to_f16(part, self.ty, elems).chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
    }
}

fn matvec(w: &[f32], rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
    (0..rows).map(|r| w[r * k..(r + 1) * k].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

struct Shared {
    gate: Stack,
    up: Stack,
    down: Stack,
    /// `d` values: the product with a row, through a sigmoid, scales the shared expert
    scale: Option<Vec<f32>>,
}

/// One layer's experts.
pub struct MoeLayer {
    router: Vec<f32>,
    bias: Option<Vec<f32>>,
    gate: Stack,
    up: Stack,
    down: Stack,
    shared: Option<Shared>,
}

pub struct CpuMoe {
    pub spec: MoeSpec,
    d: usize,
}

fn floats(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    let s = Stack::load(g, name, 1, 1, g.tensors.get(name).map(|t| t.dims.iter().product::<u64>() as usize).unwrap_or(0))?;
    Ok(s.matrix(0))
}

impl CpuMoe {
    pub fn new(spec: MoeSpec, d: usize) -> CpuMoe { CpuMoe { spec, d } }

    /// Layer `l`'s experts, or `None` for a dense layer of the file.
    pub fn load_layer(&self, g: &mut Gguf, l: usize) -> Result<Option<MoeLayer>> {
        let p = |s: &str| format!("blk.{l}.{s}");
        if !g.tensors.contains_key(&p("ffn_gate_exps.weight")) { return Ok(None); }
        let (s, d) = (&self.spec, self.d);
        let router = floats(g, &p("ffn_gate_inp.weight"))?;
        ensure!(router.len() == s.experts * d, "blk.{l}: a router of {} values", router.len());
        let bias = if g.tensors.contains_key(&p("exp_probs_b.bias")) { Some(floats(g, &p("exp_probs_b.bias"))?) } else { None };
        let shared = if s.ffn_shared > 0 {
            let scale = if g.tensors.contains_key(&p("ffn_gate_inp_shexp.weight")) { Some(floats(g, &p("ffn_gate_inp_shexp.weight"))?) } else { None };
            Some(Shared {
                gate: Stack::load(g, &p("ffn_gate_shexp.weight"), 1, s.ffn_shared, d)?,
                up: Stack::load(g, &p("ffn_up_shexp.weight"), 1, s.ffn_shared, d)?,
                down: Stack::load(g, &p("ffn_down_shexp.weight"), 1, d, s.ffn_shared)?,
                scale,
            })
        } else { None };
        Ok(Some(MoeLayer {
            router, bias, shared,
            gate: Stack::load(g, &p("ffn_gate_exps.weight"), s.experts, s.ffn, d)?,
            up: Stack::load(g, &p("ffn_up_exps.weight"), s.experts, s.ffn, d)?,
            down: Stack::load(g, &p("ffn_down_exps.weight"), s.experts, d, s.ffn)?,
        }))
    }

    /// The chosen experts of a row with their weights, best first: `(expert, weight)`.
    pub fn route(&self, lay: &MoeLayer, h: &[f32]) -> Vec<(usize, f32)> {
        let s = &self.spec;
        let logit = matvec(&lay.router, s.experts, self.d, h);
        // the score each expert's weight comes from
        let score: Vec<f32> = if s.sigmoid {
            logit.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect()
        } else {
            let mx = logit.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = logit.iter().map(|l| (l - mx).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.iter().map(|v| v / sum).collect()
        };
        // the choice looks at the score plus the bias; the weight does not
        let key = |i: usize| score[i] + lay.bias.as_ref().map_or(0.0, |b| b[i]);
        let mut order: Vec<usize> = (0..s.experts).collect();
        order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
        if s.used < s.experts {
            let (a, b) = (order[s.used - 1], order[s.used]);
            let gap = if s.sigmoid { (key(a) - key(b)).abs() } else { (logit[a] - logit[b]).abs() };
            MIN_MARGIN.fetch_min(gap.to_bits(), Ordering::Relaxed);
        }
        let chosen = &order[..s.used];
        let sum: f32 = chosen.iter().map(|&i| score[i]).sum();
        chosen.iter().map(|&i| (i, s.scale * score[i] / if s.norm { sum } else { 1.0 })).collect()
    }

    /// `out[t] = layer(h[t])` for the rows of a batch.
    pub fn forward(&self, lay: &MoeLayer, hs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let (s, d) = (&self.spec, self.d);
        let mut outs = vec![vec![0f32; d]; hs.len()];
        // rows by expert, so an expert is dequantised once for the batch
        let mut by: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for (t, h) in hs.iter().enumerate() {
            for (e, w) in self.route(lay, h) { by.entry(e).or_default().push((t, w)); }
        }
        let run = |g: &[f32], u: &[f32], dn: &[f32], ffn: usize, h: &[f32]| -> Vec<f32> {
            let (gv, uv) = (matvec(g, ffn, d, h), matvec(u, ffn, d, h));
            let act: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
            matvec(dn, d, ffn, &act)
        };
        for (e, rows) in by {
            let (g, u, dn) = (lay.gate.matrix(e), lay.up.matrix(e), lay.down.matrix(e));
            for (t, w) in rows {
                let y = run(&g, &u, &dn, s.ffn, &hs[t]);
                for i in 0..d { outs[t][i] += w * y[i]; }
            }
        }
        if let Some(sh) = &lay.shared {
            let (g, u, dn) = (sh.gate.matrix(0), sh.up.matrix(0), sh.down.matrix(0));
            for (t, h) in hs.iter().enumerate() {
                let f = match &sh.scale { Some(w) => 1.0 / (1.0 + (-w.iter().zip(h).map(|(a, b)| a * b).sum::<f32>()).exp()), None => 1.0 };
                let y = run(&g, &u, &dn, s.ffn_shared, h);
                for i in 0..d { outs[t][i] += f * y[i]; }
            }
        }
        if hs.is_empty() { bail!("no rows"); }
        Ok(outs)
    }
}
