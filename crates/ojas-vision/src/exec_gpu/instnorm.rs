//! Finds instance normalisation as the importer writes it out (per image and channel, over a
//! 4-D map):
//!
//! ```text
//! m = mean[2,3](x)   d = x − m   v = mean[2,3](d·d)   o = d / √(v + eps) · scale + bias
//! ```
//!
//! so that it runs where the map lies, in three launches. Only a chain whose inner values have no
//! other readers is taken.

use crate::ir::{BinaryOp, Graph, Node, Op, TensorId, UnaryOp};

pub(super) struct InstanceNorm {
    pub x: TensorId,
    pub scale: TensorId,
    pub bias: TensorId,
    pub out: TensorId,
    pub eps: f32,
    /// the node that runs the kernel (the last add)
    pub at: usize,
    /// the other nodes it stands for
    pub covers: Vec<usize>,
}

pub(super) fn find(g: &Graph) -> Vec<InstanceNorm> {
    let mut by = vec![Vec::new(); g.tensors.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        n.inputs.iter().for_each(|&t| by[t].push(i));
    }
    let only = |t: TensorId| -> Option<(usize, &Node)> {
        let mut r = by[t].clone();
        r.dedup();
        (!g.outputs.contains(&t) && r.len() == 1).then(|| (r[0], &g.nodes[r[0]]))
    };
    let spatial_mean = |n: &Node| matches!(&n.op, Op::ReduceMean { axes, keepdims: true } if axes[..] == [2, 3]);
    let one = |first: usize, n: &Node| -> Option<InstanceNorm> {
        if !spatial_mean(n) || g.shape(n.inputs[0]).len() != 4 {
            return None;
        }
        let (x, m) = (n.inputs[0], n.outputs[0]);
        let (sub, s) = only(m)?;
        if !matches!(s.op, Op::Binary(BinaryOp::Sub)) || s.inputs[..] != [x, m] {
            return None;
        }
        let d = s.outputs[0];
        if g.outputs.contains(&d) {
            return None;
        }
        let mut readers = by[d].clone();
        readers.dedup();
        let sq = *readers.iter().find(|&&i| matches!(g.nodes[i].op, Op::Binary(BinaryOp::Mul)) && g.nodes[i].inputs[..] == [d, d])?;
        let div = *readers.iter().find(|&&i| matches!(g.nodes[i].op, Op::Binary(BinaryOp::Div)) && g.nodes[i].inputs[0] == d)?;
        if readers.len() != 2 {
            return None;
        }
        let (var, v) = only(g.nodes[sq].outputs[0])?;
        if !spatial_mean(v) {
            return None;
        }
        let (shift, a) = only(v.outputs[0])?;
        let eps = match &a.op {
            Op::ScaleShift { scale, shift } if *scale == 1.0 => *shift,
            Op::Binary(BinaryOp::Add) => g.weight(a.inputs[1]).filter(|w| w.len() == 1)?[0],
            _ => return None,
        };
        let (root, r) = only(a.outputs[0])?;
        if !matches!(r.op, Op::Unary(UnaryOp::Sqrt)) || g.nodes[div].inputs[1] != r.outputs[0] || only(r.outputs[0])?.0 != div {
            return None;
        }
        let c = g.shape(x)[1];
        let per_channel = |t: TensorId| g.is_weight(t) && g.shape(t) == [1, c, 1, 1];
        let (mul, p) = only(g.nodes[div].outputs[0])?;
        if !matches!(p.op, Op::Binary(BinaryOp::Mul)) || !per_channel(p.inputs[1]) {
            return None;
        }
        let (at, q) = only(p.outputs[0])?;
        if !matches!(q.op, Op::Binary(BinaryOp::Add)) || !per_channel(q.inputs[1]) {
            return None;
        }
        Some(InstanceNorm { x, scale: p.inputs[1], bias: q.inputs[1], out: q.outputs[0], eps, at, covers: vec![first, sub, sq, var, shift, root, div, mul] })
    };
    g.nodes.iter().enumerate().filter_map(|(i, n)| one(i, n)).collect()
}

#[cfg(test)]
mod count {
    /// `OJAS_ATTN_MODEL=<file.onnx> cargo test ... instnorm::count -- --nocapture`
    #[test]
    fn norms_in_a_model() {
        let Ok(path) = std::env::var("OJAS_ATTN_MODEL") else { return };
        let m = ojas_formats::onnx::load(&path).unwrap();
        let binds = std::collections::HashMap::from([("batch".to_string(), 4usize)]);
        let mut g = crate::import(&m, &binds).unwrap();
        crate::passes::optimize(&mut g);
        crate::passes::lower_for_gpu(&mut g);
        for a in super::find(&g) {
            println!("instance norm: {:?} eps {} covering {} steps", g.shape(a.x), a.eps, a.covers.len() + 1);
        }
    }
}
