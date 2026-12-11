//! Finds attention written out as plain steps, as ONNX exports of vision models have it:
//!
//! ```text
//! Q = s·cut[0,2,1,3](q)      q [B, M, H, d]
//! Kᵀ = t·cut[0,2,3,1](k)     k [B, N, H, d]
//! V = cut[0,2,1,3](v)        v [B, N, H, d]
//! o = cut[0,2,1,3](softmax(Q·Kᵀ)·V)          o [B, M, H, d]
//! ```
//!
//! and with the rows ahead of the heads, as DETR-style exports have it:
//!
//! ```text
//! Q = s·cut[1,0,2](q)             q [M, N, d]      N: batch times heads
//! Kᵀ = t·cut[1,2,0](k)            k [S, N, d]
//! V = cut[1,0,2](v)               v [S, N, d]
//! o = cut[1,0,2](softmax(Q·Kᵀ)·V)             o [M, N, d]
//! ```
//!
//! and gives what one kernel needs instead: q, k, v and o in their own row layout, and the
//! nodes it replaces. Only a chain whose every inner value has that one reader is taken.

use crate::ir::{Graph, Node, Op, TensorId};

/// The kernel's entries, by head dimension.
pub(super) const KERNELS: [(usize, &str); 2] = [(64, "attention_m_mma_batch_64"), (32, "attention_m_mma_batch_32")];

pub(super) struct Attention {
    pub q: TensorId,
    pub k: TensorId,
    pub v: TensorId,
    pub out: TensorId,
    pub scale: f32,
    pub batch: usize,
    /// query rows and key rows of one item
    pub rows: usize,
    pub seq: usize,
    pub heads: usize,
    pub kernel: &'static str,
    /// the node that runs the kernel (the last cut)
    pub at: usize,
    /// the other nodes it stands for
    pub covers: Vec<usize>,
}

pub(super) struct Reads<'a> {
    pub(super) g: &'a Graph,
    pub(super) by: Vec<Vec<usize>>,
    pub(super) made: Vec<Option<usize>>,
}

impl<'a> Reads<'a> {
    pub(super) fn new(g: &'a Graph) -> Self {
        let mut by = vec![Vec::new(); g.tensors.len()];
        let mut made = vec![None; g.tensors.len()];
        for (i, n) in g.nodes.iter().enumerate() {
            n.inputs.iter().for_each(|&t| by[t].push(i));
            n.outputs.iter().for_each(|&t| made[t] = Some(i));
        }
        Reads { g, by, made }
    }

    /// The one node reading `t`, if `t` is inner.
    pub(super) fn only_reader(&self, t: TensorId) -> Option<(usize, &'a Node)> {
        (!self.g.outputs.contains(&t) && self.by[t].len() == 1).then(|| (self.by[t][0], &self.g.nodes[self.by[t][0]]))
    }

    /// `t` as scale·cut[perm](source): (source, scale, nodes walked).
    fn behind(&self, mut t: TensorId, perm: &[usize]) -> Option<(TensorId, f32, Vec<usize>)> {
        let (mut scale, mut walked) = (1.0f32, Vec::new());
        loop {
            self.only_reader(t)?;
            let i = self.made[t]?;
            match &self.g.nodes[i].op {
                Op::ScaleShift { scale: s, shift } if *shift == 0.0 => {
                    scale *= s;
                    walked.push(i);
                    t = self.g.nodes[i].inputs[0];
                }
                Op::Transpose { perm: p } if p[..] == *perm => {
                    walked.push(i);
                    return Some((self.g.nodes[i].inputs[0], scale, walked));
                }
                _ => return None,
            }
        }
    }
}

/// How one export writes its attention: the softmax's axis, the cuts that make Q, Kᵀ and V
/// out of rows, and the cut back.
struct Written {
    axis: usize,
    q: &'static [usize],
    k: &'static [usize],
    v: &'static [usize],
    out: &'static [usize],
}

const WRITTEN: [Written; 2] = [
    Written { axis: 3, q: &[0, 2, 1, 3], k: &[0, 2, 3, 1], v: &[0, 2, 1, 3], out: &[0, 2, 1, 3] },
    Written { axis: 2, q: &[1, 0, 2], k: &[1, 2, 0], v: &[1, 0, 2], out: &[1, 0, 2] },
];

/// Items, query rows, key rows, heads and head dimension, from the shapes of q, k, v and o
/// in their row layout.
fn extents(q: &[usize], k: &[usize], v: &[usize], o: &[usize]) -> Option<[usize; 5]> {
    if k != v || o != q || q.len() != k.len() {
        return None;
    }
    match (q, k) {
        (&[b, m, h, d], &[kb, s, kh, kd]) if (kb, kh, kd) == (b, h, d) => Some([b, m, s, h, d]),
        // rows first: one item, whose heads are every batch's heads
        (&[m, h, d], &[s, kh, kd]) if (kh, kd) == (h, d) => Some([1, m, s, h, d]),
        _ => None,
    }
}

pub(super) fn find(g: &Graph) -> Vec<Attention> {
    let reads = Reads::new(g);
    let one = |first: usize, n: &Node| -> Option<Attention> {
        if !matches!(n.op, Op::MatMul) {
            return None;
        }
        let (soft, s) = reads.only_reader(n.outputs[0])?;
        let Op::Softmax { axis } = s.op else { return None };
        let w = WRITTEN.iter().find(|w| w.axis == axis)?;
        let (second, m) = reads.only_reader(s.outputs[0])?;
        if !matches!(m.op, Op::MatMul) || m.inputs[0] != s.outputs[0] {
            return None;
        }
        let (at, cut) = reads.only_reader(m.outputs[0])?;
        if !matches!(&cut.op, Op::Transpose { perm } if perm[..] == *w.out) {
            return None;
        }
        let (q, sq, a) = reads.behind(n.inputs[0], w.q)?;
        let (k, sk, b) = reads.behind(n.inputs[1], w.k)?;
        let (v, sv, c) = reads.behind(m.inputs[1], w.v)?;
        let out = cut.outputs[0];
        let [batch, rows, seq, heads, d] = extents(g.shape(q), g.shape(k), g.shape(v), g.shape(out))?;
        let kernel = KERNELS.iter().find(|e| e.0 == d)?.1;
        if sv != 1.0 {
            return None;
        }
        let mut covers = vec![first, soft, second];
        covers.extend(a.into_iter().chain(b).chain(c));
        Some(Attention { q, k, v, out, scale: sq * sk, batch, rows, seq, heads, kernel, at, covers })
    };
    g.nodes.iter().enumerate().filter_map(|(i, n)| one(i, n)).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn nothing_in_an_empty_graph() {
        assert!(super::find(&crate::ir::Graph::default()).is_empty());
    }

    #[test]
    fn extents_of_both_row_layouts() {
        let (q, k) = ([2, 100, 8, 64], [2, 300, 8, 64]);
        assert_eq!(super::extents(&q, &k, &k, &q), Some([2, 100, 300, 8, 64]));
        let (q, k) = ([300, 64, 32], [400, 64, 32]);
        assert_eq!(super::extents(&q, &k, &k, &q), Some([1, 300, 400, 64, 32]));
        // keys of other heads than the queries' are not this attention
        assert_eq!(super::extents(&q, &[400, 32, 32], &[400, 32, 32], &q), None);
        assert_eq!(super::extents(&q, &k, &[400, 64, 64], &q), None);
    }
}

#[cfg(test)]
mod count {
    /// `OJAS_ATTN_MODEL=<file.onnx> cargo test ... attention::count -- --nocapture`
    #[test]
    fn attentions_in_a_model() {
        let Ok(path) = std::env::var("OJAS_ATTN_MODEL") else { return };
        let m = ojas_formats::onnx::load(&path).unwrap();
        let binds = std::collections::HashMap::from([("batch".to_string(), 4usize)]);
        let mut g = crate::import(&m, &binds).unwrap();
        crate::passes::optimize(&mut g);
        crate::passes::lower_for_gpu(&mut g);
        for a in super::find(&g) {
            println!("attention: batch {} rows {} keys {} heads {} scale {} covering {} steps", a.batch, a.rows, a.seq, a.heads, a.scale, a.covers.len() + 1);
        }
    }
}
