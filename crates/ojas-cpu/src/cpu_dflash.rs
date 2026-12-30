//! The DFlash 2 draft model in plain f32: the reference the CUDA drafter is checked against.
//! `docs/plans/WP24-dflash2-drafter.md` has the algorithm; this follows it step by step.
//!
//! The drafter has no token table and no LM head of its own: the caller embeds the block with the
//! target's table and gives the target's head as a function.
use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeIndex;

#[derive(Clone, Debug, PartialEq)]
pub struct DflashCfg {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub block: usize,
    pub group: usize,
    pub rank: usize,
    pub top_k: usize,
    pub window: usize,
    pub mask: u32,
    pub theta: f32,
    pub eps: f32,
    /// Target layers whose output is read, counted from 0.
    pub taps: Vec<usize>,
}

impl DflashCfg {
    pub fn from_gguf(g: &Gguf) -> Result<DflashCfg> {
        ensure!(g.arch() == "dflash", "not a DFlash draft model: {}", g.arch());
        let u = |k: &str| g.meta_u32(&format!("dflash.{k}")).map(|v| v as usize).with_context(|| format!("the draft model has no dflash.{k}"));
        ensure!(u("conv_kernel_size")? == 2, "convolutions of {} taps", u("conv_kernel_size")?);
        ensure!(g.meta_bool("dflash.attention.causal") != Some(true), "a causal draft block");
        let taps = g.int_arr("dflash.target_layers").context("the draft model has no dflash.target_layers")?;
        ensure!(!taps.is_empty() && taps.iter().all(|&l| l > 0), "target layers {taps:?}");
        Ok(DflashCfg {
            d: u("embedding_length")?, layers: u("block_count")?, heads: u("attention.head_count")?, kv_heads: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?, ffn: u("feed_forward_length")?, block: u("block_size")?, group: u("conv_group_size")?,
            rank: u("selector_rank")?, top_k: u("selector_top_k")?, window: u("attention.sliding_window").unwrap_or(usize::MAX),
            mask: g.meta_u32("tokenizer.ggml.mask_token_id").context("the draft model names no mask token")?,
            theta: g.meta_f32("dflash.rope.freq_base").unwrap_or(1e6), eps: g.meta_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            // the file counts a layer's input
            taps: taps.iter().map(|&l| l as usize - 1).collect(),
        })
    }

    /// From the released `config.json`.
    pub fn from_json(c: &serde_json::Value) -> Result<DflashCfg> {
        let f = &c["dflash_config"];
        let u = |v: &serde_json::Value, k: &str| v[k].as_u64().map(|v| v as usize).with_context(|| format!("config.json has no {k}"));
        ensure!(u(f, "conv_kernel_size")? == 2, "convolutions of {} taps", u(f, "conv_kernel_size")?);
        Ok(DflashCfg {
            d: u(c, "hidden_size")?, layers: u(c, "num_hidden_layers")?, heads: u(c, "num_attention_heads")?, kv_heads: u(c, "num_key_value_heads")?,
            head_dim: u(c, "head_dim")?, ffn: u(c, "intermediate_size")?, block: u(f, "block_size")?, group: u(f, "conv_group_size")?,
            rank: u(f, "selector_rank")?, top_k: u(f, "selector_top_k")?, window: u(c, "sliding_window")?, mask: u(f, "mask_token_id")? as u32,
            theta: c["rope_parameters"]["rope_theta"].as_f64().context("no rope_theta")? as f32, eps: c["rms_norm_eps"].as_f64().context("no rms_norm_eps")? as f32,
            taps: f["target_layer_ids"].as_array().context("no target_layer_ids")?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect(),
        })
    }
}

/// A weight as the file has it, widened a row at a time: the released model is 7.7 GB in f32.
pub enum W { F32(Vec<f32>), F16(Vec<half::f16>), Bf16(Vec<half::bf16>) }

impl W {
    fn len(&self) -> usize { match self { W::F32(v) => v.len(), W::F16(v) => v.len(), W::Bf16(v) => v.len() } }
    fn row<'a>(&'a self, r: usize, k: usize, room: &'a mut Vec<f32>) -> &'a [f32] {
        room.clear();
        match self {
            W::F32(v) => return &v[r * k..][..k],
            W::F16(v) => room.extend(v[r * k..][..k].iter().map(|v| v.to_f32())),
            W::Bf16(v) => room.extend(v[r * k..][..k].iter().map(|v| v.to_f32())),
        }
        room
    }
    fn f32s(self) -> Vec<f32> { let (n, mut b) = (self.len(), Vec::new()); self.row(0, n, &mut b).to_vec() }
}

struct Layer {
    attn_norm: Vec<f32>, ffn_norm: Vec<f32>, q_norm: Vec<f32>, k_norm: Vec<f32>,
    q: W, k: W, v: W, o: W,
    gate: W, up: W, down: W,
    attn_conv: Conv, ffn_conv: Conv,
}

/// `base`: `[side][tap][d]`; `proj`: `[2 * 2 * groups, d]`, its output `[side][tap][group]`.
struct Conv { base: Vec<f32>, proj: W }

pub struct CpuDflash {
    pub cfg: DflashCfg,
    fc: W, hidden_norm: Vec<f32>, out_norm: Vec<f32>,
    layers: Vec<Layer>,
    sel_hidden: W, sel_prev: W, sel_next: W,
    /// Per layer the context rows' keys (normed and roped) and values, `[position][kv_heads * head_dim]`.
    kc: Vec<Vec<f32>>, vc: Vec<Vec<f32>>,
}

/// One position's choice.
#[derive(Clone, Debug)]
pub struct Pick { pub token: u32, pub cands: Vec<u32>, pub scores: Vec<f32> }

/// `x[m, k] . w[n, k]` as `[m, n]`.
fn mm(x: &[f32], w: &W, k: usize) -> Vec<f32> {
    let (m, n) = (x.len() / k, w.len() / k);
    let mut t = vec![0f32; n * m];
    let threads = if n * k * m < 1 << 16 { 1 } else { std::thread::available_parallelism().map_or(4, |v| v.get().min(12)) };
    let rows = n.div_ceil(threads).max(1);
    std::thread::scope(|s| for (c, out) in t.chunks_mut(rows * m).enumerate() {
        s.spawn(move || { let mut room = Vec::new(); for (i, o) in out.chunks_mut(m).enumerate() { let b = w.row(c * rows + i, k, &mut room); for (j, o) in o.iter_mut().enumerate() {
            let a = &x[j * k..][..k];
            let mut acc = [0f32; 16];
            let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
            let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
            for (p, q) in ca.zip(cb) { for l in 0..16 { acc[l] += p[l] * q[l]; } }
            *o = acc.iter().sum::<f32>() + tail;
        } } });
    });
    (0..m * n).map(|i| t[(i % n) * m + i / n]).collect()
}

fn norm_rows(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    for r in y.chunks_mut(w.len()) {
        let s = 1.0 / (r.iter().map(|v| v * v).sum::<f32>() / w.len() as f32 + eps).sqrt();
        for (v, w) in r.iter_mut().zip(w) { *v *= s * w; }
    }
    y
}

impl CpuDflash {
    /// `get` gives a tensor by its GGUF name, rows first.
    pub fn load(cfg: DflashCfg, get: &mut dyn FnMut(&str) -> Result<W>) -> Result<CpuDflash> {
        ensure!(cfg.d % cfg.group == 0 && cfg.heads % cfg.kv_heads == 0 && cfg.head_dim % 2 == 0, "unsupported shape {cfg:?}");
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let mut t = |s: &str| get(&format!("blk.{l}.{s}"));
            layers.push(Layer {
                attn_norm: t("attn_norm.weight")?.f32s(), ffn_norm: t("ffn_norm.weight")?.f32s(), q_norm: t("attn_q_norm.weight")?.f32s(), k_norm: t("attn_k_norm.weight")?.f32s(),
                q: t("attn_q.weight")?, k: t("attn_k.weight")?, v: t("attn_v.weight")?, o: t("attn_output.weight")?,
                gate: t("ffn_gate.weight")?, up: t("ffn_up.weight")?, down: t("ffn_down.weight")?,
                attn_conv: Conv { base: t("attn_conv_base")?.f32s(), proj: t("attn_conv_proj.weight")? },
                ffn_conv: Conv { base: t("ffn_conv_base")?.f32s(), proj: t("ffn_conv_proj.weight")? },
            });
        }
        let m = CpuDflash {
            fc: get("fc.weight")?, hidden_norm: get("enc.output_norm.weight")?.f32s(), out_norm: get("output_norm.weight")?.f32s(),
            sel_hidden: get("selector_hidden.weight")?, sel_prev: get("selector_predecessor.weight")?, sel_next: get("selector_successor.weight")?,
            kc: vec![Vec::new(); cfg.layers], vc: vec![Vec::new(); cfg.layers], layers, cfg,
        };
        let c = &m.cfg;
        ensure!(m.fc.len() == c.d * c.d * c.taps.len() && m.sel_hidden.len() == c.rank * c.d && m.sel_prev.len() == m.sel_next.len(), "tensor sizes do not fit {c:?}");
        Ok(m)
    }

    pub fn from_gguf(g: &mut Gguf) -> Result<CpuDflash> {
        Self::load(DflashCfg::from_gguf(g)?, &mut |n| {
            let (_, ty, b) = g.read_tensor(n).with_context(|| format!("reading {n}"))?;
            Ok(match ty {
                0 => W::F32(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
                1 => W::F16(b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]])).collect()),
                t => anyhow::bail!("{n}: GGUF type {t}"),
            })
        })
    }

    /// A release directory: `config.json` and `model.safetensors`.
    pub fn from_dir(dir: &std::path::Path) -> Result<CpuDflash> {
        let cfg = DflashCfg::from_json(&serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?)?;
        let s = SafeIndex::open(dir)?;
        Self::load(cfg, &mut |n| {
            let n = released_name(n);
            Ok(if s.dtype(&n)? == "BF16" { W::Bf16(s.read_raw(&n)?.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]])).collect()) } else { W::F32(s.read_f32(&n)?) })
        })
    }

    pub fn reset(&mut self) { for b in self.kc.iter_mut().chain(&mut self.vc) { b.clear(); } }

    /// Take the committed rows from `pos` on: `taps[row][tap][d]`. Rows held at or past `pos` go.
    pub fn add_context(&mut self, taps: &[f32], pos: usize) {
        let c = &self.cfg;
        let g = norm_rows(&mm(taps, &self.fc, c.d * c.taps.len()), &self.hidden_norm, c.eps);
        let w = c.kv_heads * c.head_dim;
        for (l, ly) in self.layers.iter().enumerate() {
            let (k, v) = (self.keys(ly, &g, pos), mm(&g, &ly.v, c.d));
            for (b, new) in [(&mut self.kc[l], k), (&mut self.vc[l], v)] {
                assert!(b.len() >= pos * w, "context rows before {pos} are missing");
                b.truncate(pos * w);
                b.extend(new);
            }
        }
    }

    fn rope(&self, x: &mut [f32], pos: usize) {
        let h = x.len() / 2;
        for j in 0..h {
            let (s, c) = (pos as f32 * self.cfg.theta.powf(-2.0 * j as f32 / x.len() as f32)).sin_cos();
            (x[j], x[j + h]) = (x[j] * c - x[j + h] * s, x[j] * s + x[j + h] * c);
        }
    }

    fn heads(&self, x: Vec<f32>, norm: &[f32], heads: usize, pos: usize) -> Vec<f32> {
        let mut x = norm_rows(&x, norm, self.cfg.eps);
        for (i, h) in x.chunks_mut(self.cfg.head_dim).enumerate() { self.rope(h, pos + i / heads); }
        x
    }

    fn keys(&self, ly: &Layer, x: &[f32], pos: usize) -> Vec<f32> { self.heads(mm(x, &ly.k, self.cfg.d), &ly.k_norm, self.cfg.kv_heads, pos) }

    fn conv(&self, x: &[f32], e: &[f32], base: &[f32], side: usize) -> Vec<f32> {
        let (d, groups) = (self.cfg.d, self.cfg.d / self.cfg.group);
        (0..x.len()).map(|i| {
            let (t, c) = (i / d, i % d);
            (0..2.min(t + 1)).map(|o| (base[(2 * side + o) * d + c] + e[(4 * t + 2 * side + o) * groups + c / self.cfg.group]) * x[(t - o) * d + c]).sum()
        }).collect()
    }

    fn attention(&self, l: usize, x: &[f32], pos: usize) -> Vec<f32> {
        let (c, ly) = (&self.cfg, &self.layers[l]);
        let (hd, w, rows) = (c.head_dim, c.kv_heads * c.head_dim, x.len() / c.d);
        let q = self.heads(mm(x, &ly.q, c.d), &ly.q_norm, c.heads, pos);
        let (kb, vb) = (self.keys(ly, x, pos), mm(x, &ly.v, c.d));
        let mut out = vec![0f32; rows * c.heads * hd];
        for (i, o) in out.chunks_mut(hd).enumerate() {
            let (t, h) = (i / c.heads, i % c.heads);
            let at = h / (c.heads / c.kv_heads) * hd;
            // context rows below the block, then the block itself
            let get = |p: usize, ctx: usize| -> &[f32] {
                let (old, new) = if ctx == 0 { (&self.kc[l], &kb) } else { (&self.vc[l], &vb) };
                if p < pos { &old[p * w + at..][..hd] } else { &new[(p - pos) * w + at..][..hd] }
            };
            // the window cuts on both sides
            let first = (pos + t + 1).saturating_sub(c.window);
            let last = (pos + rows).min((pos + t).saturating_add(c.window));
            let s: Vec<f32> = (first..last).map(|p| get(p, 0).iter().zip(&q[i * hd..]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
            let top = s.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = s.iter().map(|v| (v - top).exp()).sum();
            for (j, v) in s.iter().enumerate() {
                let p = (v - top).exp() / z;
                for (o, v) in o.iter_mut().zip(get(first + j, 1)) { *o += p * v; }
            }
        }
        mm(&out, &ly.o, c.heads * hd)
    }

    /// The block's rows (embeddings `[rows][d]`, the first the current token's, the others the
    /// mask's) at positions `pos..`, after every layer and the output norm.
    pub fn hidden(&self, embeds: &[f32], pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let mut x = embeds.to_vec();
        for (l, ly) in self.layers.iter().enumerate() {
            let h = norm_rows(&x, &ly.attn_norm, c.eps);
            let e = mm(&h, &ly.attn_conv.proj, c.d);
            let a = self.attention(l, &self.conv(&h, &e, &ly.attn_conv.base, 0), pos);
            for (x, v) in x.iter_mut().zip(self.conv(&a, &e, &ly.attn_conv.base, 1)) { *x += v; }
            let h = norm_rows(&x, &ly.ffn_norm, c.eps);
            let e = mm(&h, &ly.ffn_conv.proj, c.d);
            let h = self.conv(&h, &e, &ly.ffn_conv.base, 0);
            let g: Vec<f32> = mm(&h, &ly.gate, c.d).iter().zip(mm(&h, &ly.up, c.d)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            for (x, v) in x.iter_mut().zip(self.conv(&mm(&g, &ly.down, c.ffn), &e, &ly.ffn_conv.base, 1)) { *x += v; }
        }
        norm_rows(&x, &self.out_norm, c.eps)
    }

    /// The path through the candidates of every row of [`hidden`](Self::hidden) but the first;
    /// `head` gives one row's logits.
    pub fn select(&self, hidden: &[f32], cur: u32, head: &mut dyn FnMut(&[f32]) -> Vec<f32>) -> Vec<Pick> {
        let c = &self.cfg;
        let mut prev = cur as usize;
        hidden.chunks(c.d).skip(1).map(|y| {
            let logits = head(y);
            let z = mm(y, &self.sel_hidden, c.d);
            let mut by: Vec<u32> = (0..logits.len() as u32).collect();
            by.select_nth_unstable_by(c.top_k - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
            by.truncate(c.top_k);
            by.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let p = self.sel_prev.row(prev, c.rank, &mut a);
            let scores: Vec<f32> = by.iter().map(|&t| logits[t as usize]
                + self.sel_next.row(t as usize, c.rank, &mut b).iter().zip(p).zip(&z).map(|((n, p), z)| p * z * n).sum::<f32>()).collect();
            let best = (0..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
            prev = by[best] as usize;
            Pick { token: by[best], cands: by, scores }
        }).collect()
    }
}

/// The released checkpoint's name of a GGUF tensor.
fn released_name(n: &str) -> String {
    match n {
        "fc.weight" => return n.into(),
        "enc.output_norm.weight" => return "hidden_norm.weight".into(),
        "output_norm.weight" => return "norm.weight".into(),
        "selector_hidden.weight" => return "candidate_selector.hidden_projection.weight".into(),
        "selector_predecessor.weight" => return "candidate_selector.predecessor_codebook".into(),
        "selector_successor.weight" => return "candidate_selector.successor_codebook".into(),
        _ => {}
    }
    let mut n = n.replacen("blk.", "layers.", 1);
    for (a, b) in [("attn_norm.", "input_layernorm."), ("ffn_norm.", "post_attention_layernorm."), ("attn_q_norm.", "self_attn.q_norm."), ("attn_k_norm.", "self_attn.k_norm."),
                   ("attn_q.", "self_attn.q_proj."), ("attn_k.", "self_attn.k_proj."), ("attn_v.", "self_attn.v_proj."), ("attn_output.", "self_attn.o_proj."),
                   ("ffn_gate.", "mlp.gate_proj."), ("ffn_up.", "mlp.up_proj."), ("ffn_down.", "mlp.down_proj."),
                   ("attn_conv_base", "attention_conv.base_kernel"), ("attn_conv_proj.", "attention_conv.kernel_projection."),
                   ("ffn_conv_base", "mlp_conv.base_kernel"), ("ffn_conv_proj.", "mlp_conv.kernel_projection.")] {
        if n.contains(a) { n = n.replacen(a, b, 1); break; }
    }
    n
}
