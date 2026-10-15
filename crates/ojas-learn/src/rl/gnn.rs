//! Graph networks for policies: message passing on the tape, a node-level policy head
//! ("pick a target node") and a graph-level value head, plus a frozen `Send + Sync`
//! copy for acting.
//!
//! One layer (Battaglia et al. 2018's edge → node update, with a residual):
//!
//! ```text
//! m_e  = MLP_msg([h_src(e), h_dst(e), e_attr])           (gather_rows)
//! a_n  = Σ_{e: dst(e)=n} m_e   or the mean over them     (scatter_add_rows / segment_mean)
//! h'_n = LayerNorm(h_n + MLP_upd([h_n, a_n]))
//! ```
//!
//! Graphs are define-by-run: every call may bring a different size. A batch of graphs
//! is their disjoint union ([`Graph::batch`]): node indices are offset, `graph_of` says
//! which graph each node belongs to, and the value head mean-pools per graph. The node
//! logits are laid out [graphs, max nodes] (shorter graphs padded and masked), so the
//! masked categorical of [`super::dist`] and [`super::Ppo::update_with`] apply as is;
//! an action is a node's index within its own graph.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

use super::dist;
use super::frozen::{Acted, FrozenMlp, Scratch};
use super::nn::{load_params, save_params, Act, Linear, Mlp};
use super::ppo::PolicyOut;
use super::rng::Rng;
use crate::backend::Backend;
use crate::tape::{Param, Tape, Var};

// ------------------------------------------------------------------ graphs ---

/// A graph, or a batch of graphs as one disjoint union.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub n_nodes: usize,
    pub node_dim: usize,
    /// [n_nodes, node_dim]
    pub x: Vec<f32>,
    /// message direction src → dst (add both directions for an undirected edge)
    pub src: Vec<usize>,
    pub dst: Vec<usize>,
    pub edge_dim: usize,
    /// [n_edges, edge_dim] (empty when edge_dim is 0)
    pub edge_attr: Vec<f32>,
    /// [n_nodes]: the graph each node belongs to
    pub graph_of: Vec<usize>,
    /// graph g owns nodes node_start[g]..node_start[g + 1]
    pub node_start: Vec<usize>,
}

impl Graph {
    /// One graph. `edge_attr`: ([n_edges, edge_dim], edge_dim).
    pub fn new(x: Vec<f32>, node_dim: usize, src: Vec<usize>, dst: Vec<usize>, edge_attr: Option<(Vec<f32>, usize)>) -> Result<Self> {
        ensure!(node_dim > 0 && x.len().is_multiple_of(node_dim), "node features {} for node_dim {node_dim}", x.len());
        let n = x.len() / node_dim;
        ensure!(n > 0, "a graph needs a node");
        ensure!(src.len() == dst.len(), "{} sources for {} destinations", src.len(), dst.len());
        ensure!(src.iter().chain(&dst).all(|&i| i < n), "edge endpoint out of range ({n} nodes)");
        let (edge_attr, edge_dim) = edge_attr.unwrap_or_default();
        ensure!(edge_attr.len() == src.len() * edge_dim, "edge features {} for {} edges × {edge_dim}", edge_attr.len(), src.len());
        Ok(Graph { n_nodes: n, node_dim, x, src, dst, edge_dim, edge_attr, graph_of: vec![0; n], node_start: vec![0, n] })
    }

    /// The disjoint union of `gs` (same feature widths), in order.
    pub fn batch(gs: &[Graph]) -> Result<Graph> {
        ensure!(!gs.is_empty(), "an empty batch of graphs");
        let (nd, ed) = (gs[0].node_dim, gs[0].edge_dim);
        let mut b = Graph { node_dim: nd, edge_dim: ed, node_start: vec![0], ..Default::default() };
        for g in gs {
            ensure!(g.node_dim == nd && g.edge_dim == ed, "graph widths differ ({}/{} vs {nd}/{ed})", g.node_dim, g.edge_dim);
            let (off, base) = (b.n_nodes, b.n_graphs());
            b.x.extend_from_slice(&g.x);
            b.src.extend(g.src.iter().map(|&i| i + off));
            b.dst.extend(g.dst.iter().map(|&i| i + off));
            b.edge_attr.extend_from_slice(&g.edge_attr);
            b.graph_of.extend(g.graph_of.iter().map(|&k| k + base));
            b.node_start.extend(g.node_start[1..].iter().map(|&s| s + off));
            b.n_nodes += g.n_nodes;
        }
        Ok(b)
    }

    pub fn n_graphs(&self) -> usize {
        self.node_start.len().saturating_sub(1)
    }

    pub fn n_edges(&self) -> usize {
        self.src.len()
    }

    pub fn max_nodes(&self) -> usize {
        self.node_start.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0)
    }

    /// For the padded [graphs, max_nodes] layout: the node behind every slot (padding
    /// repeats the graph's first node) and whether the slot is a real node.
    pub fn slots(&self) -> (Vec<usize>, Vec<f32>) {
        let m = self.max_nodes();
        let mut idx = Vec::with_capacity(self.n_graphs() * m);
        let mut valid = Vec::with_capacity(self.n_graphs() * m);
        for w in self.node_start.windows(2) {
            for j in 0..m {
                let real = w[0] + j < w[1];
                idx.push(if real { w[0] + j } else { w[0] });
                valid.push(real as u8 as f32);
            }
        }
        (idx, valid)
    }

    /// A per-node mask [n_nodes] (None: all valid) in the padded layout, padding invalid.
    pub fn pad_node_mask(&self, node_mask: Option<&[f32]>) -> Vec<f32> {
        let (idx, mut valid) = self.slots();
        if let Some(m) = node_mask {
            assert_eq!(m.len(), self.n_nodes, "node mask length");
            for (v, &i) in valid.iter_mut().zip(&idx) {
                *v *= m[i];
            }
        }
        valid
    }
}

// ------------------------------------------------------------------ layers ---

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aggr {
    Sum,
    /// divided by the in-degree (nodes without incoming edges get 0)
    Mean,
}

#[derive(Clone, Debug)]
pub struct GnnCfg {
    pub node_in: usize,
    /// 0: no edge features
    pub edge_in: usize,
    /// node state width
    pub hidden: usize,
    /// width inside the message and update MLPs
    pub mlp_hidden: usize,
    pub layers: usize,
    pub aggr: Aggr,
    pub act: Act,
    /// width inside the policy and value heads
    pub head_hidden: usize,
}

impl GnnCfg {
    pub fn new(node_in: usize, edge_in: usize, hidden: usize, layers: usize) -> Self {
        GnnCfg { node_in, edge_in, hidden, mlp_hidden: hidden, layers, aggr: Aggr::Sum, act: Act::Relu, head_hidden: hidden }
    }
}

const LN_EPS: f32 = 1e-5;

/// One message-passing layer.
pub struct GnnLayer<B: Backend> {
    pub msg: Mlp<B>,
    pub upd: Mlp<B>,
    pub ln_g: Param<B>,
    pub ln_b: Param<B>,
    pub aggr: Aggr,
}

impl<B: Backend> GnnLayer<B> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(be: &B, name: &str, hidden: usize, edge_in: usize, mlp_hidden: usize, aggr: Aggr, act: Act, rng: &mut Rng) -> Self {
        let g = std::f32::consts::SQRT_2;
        GnnLayer {
            msg: Mlp::new(be, &format!("{name}.msg"), &[2 * hidden + edge_in, mlp_hidden, hidden], act, g, rng),
            upd: Mlp::new(be, &format!("{name}.upd"), &[2 * hidden, mlp_hidden, hidden], act, g, rng),
            ln_g: Param::new(be, format!("{name}.ln.weight"), &[hidden], &vec![1.0; hidden]),
            ln_b: Param::new(be, format!("{name}.ln.bias"), &[hidden], &vec![0.0; hidden]),
            aggr,
        }
    }

    /// h [N, F] → [N, F]; `e`: edge features [E, Fe] when the layer was built with them.
    pub fn forward(&self, t: &mut Tape<B>, h: Var, e: Option<Var>, g: &Graph) -> Result<Var> {
        let (n, f) = (g.n_nodes, *t.shape(h).last().unwrap());
        ensure!(t.shape(h) == [n, f], "node states {:?} for {n} nodes", t.shape(h));
        let ne = g.n_edges();
        let agg = if ne == 0 {
            t.input(&vec![0.0; n * f], &[n, f])
        } else {
            let h3 = t.reshape(h, &[1, n, f])?;
            let hs = t.gather_rows(h3, &g.src, ne)?;
            let hs = t.reshape(hs, &[ne, f])?;
            let hd = t.gather_rows(h3, &g.dst, ne)?;
            let hd = t.reshape(hd, &[ne, f])?;
            let mut parts = vec![hs, hd];
            parts.extend(e);
            let cat = t.concat(&parts, 1)?;
            let m = self.msg.forward(t, cat)?;
            match self.aggr {
                Aggr::Sum => t.scatter_add_rows(m, &g.dst, n)?,
                Aggr::Mean => t.segment_mean(m, &g.dst, n)?,
            }
        };
        let cat = t.concat(&[h, agg], 1)?;
        let u = self.upd.forward(t, cat)?;
        let r = t.add(h, u)?;
        let (lg, lb) = (t.param(&self.ln_g), t.param(&self.ln_b));
        Ok(t.layer_norm(r, lg, lb, LN_EPS))
    }

    pub fn params(&self) -> Vec<&Param<B>> {
        let mut p = self.msg.params();
        p.extend(self.upd.params());
        p.push(&self.ln_g);
        p.push(&self.ln_b);
        p
    }
}

/// An input projection (node_in → hidden, then the activation) and K layers.
pub struct GnnEncoder<B: Backend> {
    pub inp: Linear<B>,
    pub layers: Vec<GnnLayer<B>>,
    pub act: Act,
    pub edge_in: usize,
}

impl<B: Backend> GnnEncoder<B> {
    pub fn new(be: &B, name: &str, cfg: &GnnCfg, rng: &mut Rng) -> Self {
        GnnEncoder {
            inp: Linear::new(be, &format!("{name}.inp"), cfg.node_in, cfg.hidden, std::f32::consts::SQRT_2, rng),
            layers: (0..cfg.layers).map(|k| GnnLayer::new(be, &format!("{name}.{k}"), cfg.hidden, cfg.edge_in, cfg.mlp_hidden, cfg.aggr, cfg.act, rng)).collect(),
            act: cfg.act,
            edge_in: cfg.edge_in,
        }
    }

    /// Node states [N, hidden] from the graph's own features.
    pub fn forward_graph(&self, t: &mut Tape<B>, g: &Graph) -> Result<Var> {
        let x = t.input(&g.x, &[g.n_nodes, g.node_dim]);
        let e = (g.edge_dim > 0 && g.n_edges() > 0).then(|| t.input(&g.edge_attr, &[g.n_edges(), g.edge_dim]));
        self.forward(t, x, e, g)
    }

    /// Node states from features already on the tape (x [N, node_in], e [E, edge_in]).
    pub fn forward(&self, t: &mut Tape<B>, x: Var, e: Option<Var>, g: &Graph) -> Result<Var> {
        ensure!(g.edge_dim == self.edge_in, "graph edge features {} for an encoder built for {}", g.edge_dim, self.edge_in);
        let h = self.inp.forward(t, x)?;
        let mut h = act(t, self.act, h);
        for l in &self.layers {
            h = l.forward(t, h, e, g)?;
        }
        Ok(h)
    }

    pub fn params(&self) -> Vec<&Param<B>> {
        let mut p = vec![&self.inp.w, &self.inp.b];
        for l in &self.layers {
            p.extend(l.params());
        }
        p
    }
}

fn act<B: Backend>(t: &mut Tape<B>, a: Act, x: Var) -> Var {
    match a {
        Act::Relu => t.relu(x),
        Act::Tanh => t.tanh(x),
    }
}

/// What [`GnnActorCritic::forward`] returns.
pub struct GnnOut {
    /// [N]: one logit per node of the union
    pub node_logits: Var,
    /// [graphs, max_nodes]: the same logits, padded per graph
    pub logits: Var,
    /// [graphs]
    pub values: Var,
    /// [graphs, max_nodes]: 1 for real nodes, 0 for padding
    pub slot_mask: Vec<f32>,
}

/// A shared encoder, a node policy head (hidden → head_hidden → 1 logit per node, gain
/// 0.01) and a graph value head (mean-pool → head_hidden → 1, gain 1).
pub struct GnnActorCritic<B: Backend> {
    pub cfg: GnnCfg,
    pub enc: GnnEncoder<B>,
    pub pi: Mlp<B>,
    pub v: Mlp<B>,
}

impl<B: Backend> GnnActorCritic<B> {
    pub fn new(be: &B, cfg: GnnCfg, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let enc = GnnEncoder::new(be, "gnn", &cfg, &mut rng);
        let pi = Mlp::new(be, "pi", &[cfg.hidden, cfg.head_hidden, 1], cfg.act, 0.01, &mut rng);
        let v = Mlp::new(be, "v", &[cfg.hidden, cfg.head_hidden, 1], cfg.act, 1.0, &mut rng);
        GnnActorCritic { cfg, enc, pi, v }
    }

    pub fn forward(&self, t: &mut Tape<B>, g: &Graph) -> Result<GnnOut> {
        let h = self.enc.forward_graph(t, g)?;
        self.heads(t, h, g)
    }

    /// The heads over node states from [`GnnEncoder::forward`].
    pub fn heads(&self, t: &mut Tape<B>, h: Var, g: &Graph) -> Result<GnnOut> {
        let n = g.n_nodes;
        let nl = self.pi.forward(t, h)?;
        let node_logits = t.reshape(nl, &[n])?;
        let (idx, slot_mask) = g.slots();
        let (b, m) = (g.n_graphs(), g.max_nodes());
        let nl3 = t.reshape(nl, &[1, n, 1])?;
        let p = t.gather_rows(nl3, &idx, b * m)?;
        let logits = t.reshape(p, &[b, m])?;
        let pooled = t.segment_mean(h, &g.graph_of, b)?;
        let v = self.v.forward(t, pooled)?;
        let values = t.reshape(v, &[b])?;
        Ok(GnnOut { node_logits, logits, values, slot_mask })
    }

    /// The forward [`super::Ppo::update_with`] wants for a batch of graphs (one graph
    /// per step), with an optional per-node mask over the union.
    pub fn policy_out(&self, t: &mut Tape<B>, g: &Graph, node_mask: Option<&[f32]>) -> Result<PolicyOut> {
        let o = self.forward(t, g)?;
        Ok(PolicyOut { logits: o.logits, values: o.values, mask: Some(g.pad_node_mask(node_mask)) })
    }

    pub fn params(&self) -> Vec<&Param<B>> {
        let mut p = self.enc.params();
        p.extend(self.pi.params());
        p.extend(self.v.params());
        p
    }

    pub fn save(&self, be: &B, path: &Path) -> Result<()> {
        save_params(be, &self.params(), path)
    }

    pub fn load(&self, be: &B, path: &Path) -> Result<()> {
        load_params(be, &self.params(), path)
    }
}

// ------------------------------------------------------------------ frozen ---

struct FrozenLayer {
    msg: FrozenMlp,
    upd: FrozenMlp,
    ln_g: Vec<f32>,
    ln_b: Vec<f32>,
    aggr: Aggr,
}

/// A frozen [`GnnActorCritic`]: plain host vectors (`Send + Sync`), no tape. Clone it
/// into an `Arc` to share between threads. Buffers are allocated per call (graph sizes
/// vary call to call).
pub struct FrozenGnn {
    inp: FrozenMlp,
    layers: Vec<FrozenLayer>,
    pi: FrozenMlp,
    v: FrozenMlp,
    act: Act,
    hidden: usize,
    node_in: usize,
    edge_in: usize,
}

/// Node logits [N] and graph values [graphs].
pub struct GnnEval {
    pub node_logits: Vec<f32>,
    pub values: Vec<f32>,
}

impl FrozenGnn {
    pub fn from_gnn<B: Backend>(be: &B, m: &GnnActorCritic<B>) -> Self {
        let dl = |p: &Param<B>| be.download(&p.val);
        let inp = FrozenMlp::from_layers(&[(dl(&m.enc.inp.w), dl(&m.enc.inp.b))], m.cfg.act).expect("well formed");
        let layers = m
            .enc
            .layers
            .iter()
            .map(|l| FrozenLayer { msg: FrozenMlp::from_mlp(be, &l.msg), upd: FrozenMlp::from_mlp(be, &l.upd), ln_g: dl(&l.ln_g), ln_b: dl(&l.ln_b), aggr: l.aggr })
            .collect();
        FrozenGnn {
            inp,
            layers,
            pi: FrozenMlp::from_mlp(be, &m.pi),
            v: FrozenMlp::from_mlp(be, &m.v),
            act: m.cfg.act,
            hidden: m.cfg.hidden,
            node_in: m.cfg.node_in,
            edge_in: m.cfg.edge_in,
        }
    }

    /// Read a file written by [`GnnActorCritic::save`] for the architecture `cfg`.
    pub fn load(path: &Path, cfg: &GnnCfg) -> Result<Self> {
        let st = ojas_formats::safetensors::SafeTensors::open(path.to_str().context("non-UTF-8 path")?)?;
        let get = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let s = st.shape(name).with_context(|| format!("{}: {name}", path.display()))?;
            ensure!(s == shape, "{name}: file shape {s:?}, expected {shape:?}");
            st.f32(name)
        };
        let mlp = |name: &str, sizes: &[usize]| -> Result<FrozenMlp> {
            let ls = (0..sizes.len() - 1)
                .map(|i| Ok((get(&format!("{name}.{i}.weight"), &[sizes[i + 1], sizes[i]])?, get(&format!("{name}.{i}.bias"), &[sizes[i + 1]])?)))
                .collect::<Result<Vec<_>>>()?;
            FrozenMlp::from_layers(&ls, cfg.act)
        };
        let (h, mh) = (cfg.hidden, cfg.mlp_hidden);
        let inp = FrozenMlp::from_layers(&[(get("gnn.inp.weight", &[h, cfg.node_in])?, get("gnn.inp.bias", &[h])?)], cfg.act)?;
        let layers = (0..cfg.layers)
            .map(|k| {
                Ok(FrozenLayer {
                    msg: mlp(&format!("gnn.{k}.msg"), &[2 * h + cfg.edge_in, mh, h])?,
                    upd: mlp(&format!("gnn.{k}.upd"), &[2 * h, mh, h])?,
                    ln_g: get(&format!("gnn.{k}.ln.weight"), &[h])?,
                    ln_b: get(&format!("gnn.{k}.ln.bias"), &[h])?,
                    aggr: cfg.aggr,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if st.shape(&format!("gnn.{}.ln.weight", cfg.layers)).is_ok() {
            bail!("{}: has more than {} layers", path.display(), cfg.layers);
        }
        Ok(FrozenGnn {
            inp,
            layers,
            pi: mlp("pi", &[h, cfg.head_hidden, 1])?,
            v: mlp("v", &[h, cfg.head_hidden, 1])?,
            act: cfg.act,
            hidden: h,
            node_in: cfg.node_in,
            edge_in: cfg.edge_in,
        })
    }

    pub fn forward(&self, g: &Graph, s: &mut Scratch) -> Result<GnnEval> {
        ensure!(g.node_dim == self.node_in && g.edge_dim == self.edge_in, "graph widths {}/{} for a model of {}/{}", g.node_dim, g.edge_dim, self.node_in, self.edge_in);
        let (n, f, ne) = (g.n_nodes, self.hidden, g.n_edges());
        let mut h = vec![0.0; n * f];
        self.inp.forward(&g.x, n, &mut h, s);
        apply_act(self.act, &mut h);
        let fe = g.edge_dim;
        let mut cat = Vec::new();
        let mut m = vec![0.0; ne * f];
        let mut agg = vec![0.0; n * f];
        let mut u = vec![0.0; n * f];
        let mut deg = vec![0u32; n];
        for &d in &g.dst {
            deg[d] += 1;
        }
        for l in &self.layers {
            agg.iter_mut().for_each(|v| *v = 0.0);
            if ne > 0 {
                let w = 2 * f + fe;
                cat.clear();
                cat.reserve(ne * w);
                for e in 0..ne {
                    cat.extend_from_slice(&h[g.src[e] * f..(g.src[e] + 1) * f]);
                    cat.extend_from_slice(&h[g.dst[e] * f..(g.dst[e] + 1) * f]);
                    cat.extend_from_slice(&g.edge_attr[e * fe..(e + 1) * fe]);
                }
                l.msg.forward(&cat, ne, &mut m, s);
                for e in 0..ne {
                    let d = g.dst[e];
                    for (a, &v) in agg[d * f..(d + 1) * f].iter_mut().zip(&m[e * f..(e + 1) * f]) {
                        *a += v;
                    }
                }
                if l.aggr == Aggr::Mean {
                    for (k, &dg) in deg.iter().enumerate() {
                        if dg > 0 {
                            let inv = 1.0 / dg as f32;
                            agg[k * f..(k + 1) * f].iter_mut().for_each(|v| *v *= inv);
                        }
                    }
                }
            }
            cat.clear();
            for k in 0..n {
                cat.extend_from_slice(&h[k * f..(k + 1) * f]);
                cat.extend_from_slice(&agg[k * f..(k + 1) * f]);
            }
            l.upd.forward(&cat, n, &mut u, s);
            for k in 0..n {
                let r = &mut h[k * f..(k + 1) * f];
                for (a, &b) in r.iter_mut().zip(&u[k * f..(k + 1) * f]) {
                    *a += b;
                }
                let mu = r.iter().sum::<f32>() / f as f32;
                let var = r.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / f as f32;
                let rs = 1.0 / (var + LN_EPS).sqrt();
                for (c, v) in r.iter_mut().enumerate() {
                    *v = (*v - mu) * rs * l.ln_g[c] + l.ln_b[c];
                }
            }
        }
        let mut node_logits = vec![0.0; n];
        self.pi.forward(&h, n, &mut node_logits, s);
        let b = g.n_graphs();
        let mut pooled = vec![0.0; b * f];
        let mut cnt = vec![0u32; b];
        for k in 0..n {
            let gi = g.graph_of[k];
            cnt[gi] += 1;
            for (a, &v) in pooled[gi * f..(gi + 1) * f].iter_mut().zip(&h[k * f..(k + 1) * f]) {
                *a += v;
            }
        }
        for (gi, &c) in cnt.iter().enumerate() {
            if c > 0 {
                pooled[gi * f..(gi + 1) * f].iter_mut().for_each(|v| *v /= c as f32);
            }
        }
        let mut values = vec![0.0; b];
        self.v.forward(&pooled, b, &mut values, s);
        Ok(GnnEval { node_logits, values })
    }

    /// One node per graph: sampled (`rng`) or greedy (None), masked by `node_mask`
    /// [n_nodes]; actions are node indices within each graph.
    pub fn act(&self, g: &Graph, node_mask: Option<&[f32]>, rng: Option<&mut Rng>, s: &mut Scratch) -> Result<Acted> {
        let ev = self.forward(g, s)?;
        let (idx, _) = g.slots();
        let mask = g.pad_node_mask(node_mask);
        let m = g.max_nodes();
        let padded: Vec<f32> = idx.iter().map(|&i| ev.node_logits[i]).collect();
        let (actions, logp) = match rng {
            Some(r) => dist::sample(&padded, m, Some(&mask), r),
            None => dist::argmax(&padded, m, Some(&mask)),
        };
        Ok(Acted { actions, logp, values: ev.values })
    }
}

fn apply_act(a: Act, v: &mut [f32]) {
    match a {
        Act::Relu => v.iter_mut().for_each(|x| *x = x.max(0.0)),
        Act::Tanh => v.iter_mut().for_each(|x| *x = x.tanh()),
    }
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<FrozenGnn>();
};
