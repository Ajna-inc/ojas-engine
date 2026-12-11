//! Finds multi-scale deformable attention written out as plain steps, as DETR-style exports
//! have it:
//!
//! ```text
//! x [B, S, H·d]   value, the tokens of every level one after the other
//! v = cut[0,2,3,1](x as [B, S, H, d])                    [B, H, d, S]
//! level l: img_l = v[.., off_l .. off_l + h_l·w_l] as [B·H, d, h_l, w_l]
//! G [B·H, Q, P, 2] cut along P into parts P_l: grid_l   (sampling points, [-1, 1])
//! s_l = gridsample(img_l, grid_l)                        [B·H, d, Q, P_l]
//! o = sum over P of concat(s_l) · w                      w [B·H, 1, Q, P]
//! out = cut[0,2,1](o as [B, H·d, Q])                     [B, Q, H·d]
//! ```
//!
//! and gives what one kernel needs instead: x, G, w and out in their own layouts, and the
//! nodes it replaces. The kernel samples straight from x, so the cut of x and its slices,
//! which every layer of a decoder reads, are left out once no other step reads them.

use super::attention::Reads;
use crate::ir::{BinaryOp, Graph, Node, Op, ReduceOp, TensorId};

pub(super) const KERNEL: &str = "cnn_deform_attn_f16";
/// Most levels (feature maps) the kernel takes.
pub(super) const MAX_LEVELS: usize = 4;

pub(super) struct Deform {
    pub value: TensorId,
    pub grid: TensorId,
    pub weights: TensorId,
    pub out: TensorId,
    pub batch: usize,
    pub heads: usize,
    pub dim: usize,
    pub queries: usize,
    pub tokens: usize,
    /// per level: height, width, points
    pub levels: Vec<[usize; 3]>,
    /// the node that runs the kernel (the last cut)
    pub at: usize,
    /// the other nodes it stands for
    pub covers: Vec<usize>,
}

fn one(g: &Graph, reads: &Reads, red: usize, n: &Node) -> Option<Deform> {
    let Op::Reduce { kind: ReduceOp::Sum, axes, keepdims: false } = &n.op else { return None };
    if axes[..] != [3] {
        return None;
    }
    // the sum of cat · w
    let mul_at = reads.made[n.inputs[0]]?;
    let mul = &g.nodes[mul_at];
    if !matches!(mul.op, Op::Binary(BinaryOp::Mul)) || reads.only_reader(n.inputs[0])?.0 != red {
        return None;
    }
    let is_cat = |t: TensorId| reads.made[t].is_some_and(|i| matches!(g.nodes[i].op, Op::Concat { axis: 3 }));
    let (cat, weights) = if is_cat(mul.inputs[0]) { (mul.inputs[0], mul.inputs[1]) } else { (mul.inputs[1], mul.inputs[0]) };
    if !is_cat(cat) || reads.only_reader(cat)?.0 != mul_at {
        return None;
    }
    let cat_at = reads.made[cat]?;
    let inputs = &g.nodes[cat_at].inputs;
    if inputs.len() > MAX_LEVELS {
        return None;
    }
    let mut covers = vec![red, mul_at, cat_at];
    let (mut levels, mut offset, mut split_at) = (Vec::new(), 0usize, None);
    let (mut value, mut grid) = (None, None);
    let &[bh, d, q, _] = g.shape(cat) else { return None };
    for (l, &t) in inputs.iter().enumerate() {
        let gs_at = reads.made[t]?;
        let gs = &g.nodes[gs_at];
        if !matches!(gs.op, Op::GridSample) || reads.only_reader(t)?.0 != cat_at {
            return None;
        }
        covers.push(gs_at);
        // the image: a view of a slice of the cut value
        let (img, grid_l) = (gs.inputs[0], gs.inputs[1]);
        // shared by every layer: left to the sweep below, once all of them are covered
        let view_at = reads.made[img]?;
        if !matches!(g.nodes[view_at].op, Op::View) {
            return None;
        }
        let sl = g.nodes[view_at].inputs[0];
        let slice = &g.nodes[reads.made[sl]?];
        let Op::Slice { starts, ends, steps } = &slice.op else { return None };
        let (hh, ww) = (g.shape(img)[2], g.shape(img)[3]);
        if steps.iter().any(|&s| s != 1) || starts.len() != 4 || starts[3] != offset || ends[3] - starts[3] != hh * ww {
            return None;
        }
        offset += hh * ww;
        let v4 = slice.inputs[0];
        match value {
            None => value = Some(v4),
            Some(v) if v == v4 => {}
            _ => return None,
        }
        // the points: the l-th cut of one split
        let sp_at = reads.made[grid_l]?;
        let sp = &g.nodes[sp_at];
        let Op::Split { axis: 2, parts } = &sp.op else { return None };
        if *split_at.get_or_insert(sp_at) != sp_at || sp.outputs.get(l) != Some(&grid_l) || parts.len() != inputs.len() {
            return None;
        }
        if reads.only_reader(grid_l)?.0 != gs_at {
            return None;
        }
        grid = Some(sp.inputs[0]);
        levels.push([hh, ww, parts[l]]);
    }
    covers.push(split_at?);
    let (v4, grid) = (value?, grid?);
    // x cut to [B, H, d, S]
    let tr = &g.nodes[reads.made[v4]?];
    if !matches!(&tr.op, Op::Transpose { perm } if perm[..] == [0, 2, 3, 1]) {
        return None;
    }
    let vw = &g.nodes[reads.made[tr.inputs[0]]?];
    if !matches!(vw.op, Op::View) {
        return None;
    }
    let x = vw.inputs[0];
    let [b, heads_d] = match g.shape(x) {
        &[b, _, c] => [b, c],
        _ => return None,
    };
    let (xs, v4s) = (g.shape(x), g.shape(v4));
    let heads = v4s[1];
    let tokens = xs[1];
    if v4s != [b, heads, d, tokens] || heads_d != heads * d || b * heads != bh || offset != tokens {
        return None;
    }
    let points: usize = levels.iter().map(|l| l[2]).sum();
    if g.shape(grid) != [bh, q, points, 2] || g.shape(weights) != [bh, 1, q, points] {
        return None;
    }
    // [B·H, d, Q] to [B, Q, H·d]
    let (view_at, view) = reads.only_reader(n.outputs[0])?;
    let (at, cut) = reads.only_reader(view.outputs[0])?;
    if !matches!(view.op, Op::View) || !matches!(&cut.op, Op::Transpose { perm } if perm[..] == [0, 2, 1]) || g.shape(view.outputs[0]) != [b, heads * d, q] {
        return None;
    }
    covers.push(view_at);
    Some(Deform { value: x, grid, weights, out: cut.outputs[0], batch: b, heads, dim: d, queries: q, tokens, levels, at, covers })
}

pub(super) fn find(g: &Graph) -> Vec<Deform> {
    let reads = Reads::new(g);
    let mut found: Vec<Deform> = g.nodes.iter().enumerate().filter_map(|(i, n)| one(g, &reads, i, n)).collect();
    // what only they read goes too: the cut of the value and its slices, once every layer
    // that read them is covered
    let mut gone: Vec<bool> = vec![false; g.nodes.len()];
    found.iter().for_each(|d| d.covers.iter().chain([&d.at]).for_each(|&i| gone[i] = true));
    let mut extra = Vec::new();
    // what the kernels read stays, whatever made it
    let wanted: Vec<TensorId> = found.iter().flat_map(|d| [d.value, d.grid, d.weights]).collect();
    loop {
        let before = extra.len();
        for i in (0..g.nodes.len()).rev() {
            let n = &g.nodes[i];
            if gone[i] || !matches!(n.op, Op::Slice { .. } | Op::Transpose { .. } | Op::View) {
                continue;
            }
            let dead = n.outputs.iter().all(|&t| !wanted.contains(&t) && !g.outputs.contains(&t) && !reads.by[t].is_empty() && reads.by[t].iter().all(|&r| gone[r]));
            if dead {
                gone[i] = true;
                extra.push(i);
            }
        }
        if extra.len() == before {
            break;
        }
    }
    if let Some(last) = found.last_mut() {
        last.covers.extend(extra);
    }
    found
}

#[cfg(test)]
mod tests {
    #[test]
    fn nothing_in_an_empty_graph() {
        assert!(super::find(&crate::ir::Graph::default()).is_empty());
    }

    /// `OJAS_ATTN_MODEL=<file.onnx> cargo test -p ojas-vision --features cuda deform -- --nocapture`
    #[test]
    fn deformable_attentions_in_a_model() {
        let Ok(path) = std::env::var("OJAS_ATTN_MODEL") else { return };
        let m = ojas_formats::onnx::load(&path).unwrap();
        let binds = std::collections::HashMap::from([("batch".to_string(), 4usize)]);
        let mut g = crate::import(&m, &binds).unwrap();
        crate::passes::optimize(&mut g);
        crate::passes::lower_for_gpu(&mut g);
        for d in super::find(&g) {
            println!(
                "deform: batch {} heads {} dim {} queries {} tokens {} levels {:?} covering {} steps",
                d.batch, d.heads, d.dim, d.queries, d.tokens, d.levels, d.covers.len() + 1
            );
        }
    }
}
