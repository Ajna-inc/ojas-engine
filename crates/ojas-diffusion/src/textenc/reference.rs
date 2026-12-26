//! The encoders' forward passes on the CPU, in f32, operation for operation what the
//! device runs. Slow: it is the reference, and for tiny models.

use anyhow::{ensure, Context, Result};

use super::weights::Weights;
use super::{arrange, empty_ids, relative_bias, rotary, weigh_for, Prompt, Target, EPS};
pub use super::{mrope_positions, token_tags, Picture, MROPE_SECTIONS};

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let d = w.len();
    x.chunks_exact(d)
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + EPS).sqrt();
            row.iter().zip(w).map(move |(v, w)| v * inv * w)
        })
        .collect()
}

/// `x[m][k] * w[n][k]^T`
fn mm(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    x.chunks_exact(k).flat_map(|row| w.chunks_exact(k).map(move |col| row.iter().zip(col).map(|(a, b)| a * b).sum::<f32>())).collect()
}

/// `x[m][n] += bias[n]`
fn add_bias(x: &mut [f32], bias: &[f32]) {
    for row in x.chunks_exact_mut(bias.len()) {
        row.iter_mut().zip(bias).for_each(|(a, b)| *a += b);
    }
}

fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32], heads: usize, hd: usize) {
    let half = hd / 2;
    for (row, values) in x.chunks_exact_mut(heads * hd).enumerate() {
        for head in values.chunks_exact_mut(hd) {
            let (a, b) = head.split_at_mut(half);
            for i in 0..half {
                let (c, s) = (cos[row * half + i], sin[row * half + i]);
                (a[i], b[i]) = (c * a[i] - s * b[i], s * a[i] + c * b[i]);
            }
        }
    }
}

/// Attention of `n` rows. Row `i` reads keys below `keys` (and, when `causal`, up to `i`);
/// `bias` is `[heads][2n - 1]` by offset.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention(q: &[f32], k: &[f32], v: &[f32], bias: Option<&[f32]>, n: usize, heads: usize, kv_heads: usize, hd: usize, keys: usize, causal: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; n * heads * hd];
    for row in 0..n {
        let count = if causal { keys.min(row + 1) } else { keys };
        for head in 0..heads {
            let kv = head / (heads / kv_heads);
            let at = |i: usize| (i * kv_heads + kv) * hd;
            let query = &q[(row * heads + head) * hd..][..hd];
            let mut score: Vec<f32> = (0..count)
                .map(|j| {
                    let dot: f32 = query.iter().zip(&k[at(j)..at(j) + hd]).map(|(a, b)| a * b).sum();
                    dot + bias.map_or(0.0, |b| b[head * (2 * n - 1) + j + n - 1 - row])
                })
                .collect();
            let max = score.iter().copied().fold(f32::MIN, f32::max);
            score.iter_mut().for_each(|s| *s = (*s - max).exp());
            let sum: f32 = score.iter().sum();
            let to = &mut out[(row * heads + head) * hd..][..hd];
            for (j, p) in score.iter().enumerate() {
                for (o, v) in to.iter_mut().zip(&v[at(j)..at(j) + hd]) {
                    *o += p / sum * v;
                }
            }
        }
    }
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// The tapped states of a Qwen stack over `p`, `[tokens][d]` each.
pub fn qwen(w: &Weights, target: Target, p: &Prompt) -> Result<Vec<Vec<f32>>> {
    if w.shape.hybrid.is_some() {
        return qwen35(w, target, &p.ids, p.real);
    }
    qwen_with(w, target, &p.ids, p.real, &[])
}

/// [`qwen`] over `ids` with pictures in their places: the rows of each replace the embeddings of its
/// span, the positions are the three-axis ones ([`mrope_positions`]) and its DeepStack rows are added
/// to the first layers' outputs.
pub fn qwen_with(w: &Weights, target: Target, ids: &[u32], real: usize, pictures: &[Picture]) -> Result<Vec<Vec<f32>>> {
    let s = w.shape;
    let taps = target.taps(s.layers)?;
    let n = ids.len();
    let (cos, sin) = if pictures.is_empty() { rotary(n, s.hd, target.rope_theta()) } else { target.picture_rotary(pictures, n, s.hd) };
    let mut x = w.embed(ids)?;
    for pic in pictures {
        ensure!(pic.index + pic.size() <= n && pic.rows.len() == pic.size() * s.d, "a picture of {} rows at {} in {n} tokens", pic.size(), pic.index);
        x[pic.index * s.d..(pic.index + pic.size()) * s.d].copy_from_slice(&pic.rows);
    }
    let mut states = Vec::new();
    for i in 0..s.layers {
        if taps.contains(&i) {
            states.push(x.clone());
        }
        let linear = |which: &str| w.matrix(&w.linear(i, which));
        let [before_attention, before_ff] = w.norms(i);
        let norm = |which: &str| w.floats(&format!("{}layers.{i}.self_attn.{which}_norm.weight", w.prefix));
        let projected = |h: &[f32], which: &str| -> Result<Vec<f32>> {
            let mut y = mm(h, &linear(which)?, s.d);
            if s.qkv_bias {
                add_bias(&mut y, &w.floats(&format!("{}.bias", w.linear(i, which)))?);
            }
            Ok(y)
        };
        let h = rms(&x, &w.floats(&before_attention)?);
        let (mut q, mut k, v) = (projected(&h, "q")?, projected(&h, "k")?, projected(&h, "v")?);
        // Qwen3 norms each head; Qwen2 does not
        if !s.qkv_bias {
            q = rms(&q, &norm("q")?);
            k = rms(&k, &norm("k")?);
        }
        rotate(&mut q, &cos, &sin, s.heads, s.hd);
        rotate(&mut k, &cos, &sin, s.kv_heads, s.hd);
        let scale = 1.0 / (s.hd as f32).sqrt();
        q.iter_mut().for_each(|v| *v *= scale);
        let a = attention(&q, &k, &v, None, n, s.heads, s.kv_heads, s.hd, real, true);
        add(&mut x, &mm(&a, &linear("o")?, s.heads * s.hd));
        let h = rms(&x, &w.floats(&before_ff)?);
        let gate = mm(&h, &linear("gate")?, s.d);
        let up = mm(&h, &linear("up")?, s.d);
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        add(&mut x, &mm(&hidden, &linear("down")?, s.ffn));
        // DeepStack: the tower's features join the stream at the pictures' rows
        for pic in pictures {
            if let Some(f) = pic.deepstack.get(i) {
                add(&mut x[pic.index * s.d..(pic.index + pic.size()) * s.d], f);
            }
        }
    }
    if taps.contains(&s.layers) {
        states.push(if target.final_norm() { rms(&x, &w.floats(&format!("{}norm.weight", w.prefix))?) } else { x });
    }
    Ok(states)
}

/// A zero-centred norm weight, as Qwen3.5 stores it: the scale is `1 + w`.
fn plus_one(w: &Weights, name: &str) -> Result<Vec<f32>> {
    Ok(w.floats(name)?.into_iter().map(|v| v + 1.0).collect())
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// The gated delta rule over `n` rows of one layer, as the recurrence: every value head keeps a
/// `[key_dim][value_dim]` state that decays by `exp(g)`, is corrected towards the new value by `beta`,
/// and is read by the query. `q` and `k` are `[n][key_heads][key_dim]`, `v` `[n][value_heads][value_dim]`,
/// `g` and `beta` `[n][value_heads]`; value head `h` reads key head `h / (value_heads / key_heads)`.
pub fn delta_rule(h: &super::weights::Hybrid, n: usize, q: &[f32], k: &[f32], v: &[f32], g: &[f32], beta: &[f32]) -> Vec<f32> {
    let (hk, hv, dk, dv) = (h.key_heads, h.value_heads, h.key_dim, h.value_dim);
    let rep = hv / hk;
    let unit = |x: &[f32]| -> Vec<f32> {
        let norm = x.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
        x.iter().map(|a| a / norm).collect()
    };
    let mut out = vec![0.0f32; n * hv * dv];
    for head in 0..hv {
        let kh = head / rep;
        let mut state = vec![0.0f32; dk * dv];
        for t in 0..n {
            let at = |x: &[f32], heads: usize, hh: usize, d: usize| x[(t * heads + hh) * d..][..d].to_vec();
            let qt: Vec<f32> = unit(&at(q, hk, kh, dk)).into_iter().map(|a| a / (dk as f32).sqrt()).collect();
            let kt = unit(&at(k, hk, kh, dk));
            let vt = at(v, hv, head, dv);
            let decay = g[t * hv + head].exp();
            let b = beta[t * hv + head];
            state.iter_mut().for_each(|a| *a *= decay);
            // what the state already predicts for this key
            let mut memory = vec![0.0f32; dv];
            for (i, row) in state.chunks_exact(dv).enumerate() {
                for (m, s) in memory.iter_mut().zip(row) {
                    *m += s * kt[i];
                }
            }
            let delta: Vec<f32> = vt.iter().zip(&memory).map(|(v, m)| (v - m) * b).collect();
            for (i, row) in state.chunks_exact_mut(dv).enumerate() {
                for (s, d) in row.iter_mut().zip(&delta) {
                    *s += kt[i] * d;
                }
            }
            let to = &mut out[(t * hv + head) * dv..][..dv];
            for (i, row) in state.chunks_exact(dv).enumerate() {
                for (o, s) in to.iter_mut().zip(row) {
                    *o += s * qt[i];
                }
            }
        }
    }
    out
}

/// The tapped states of a Qwen3.5 stack over `ids` (only the last layer's output is tapped, after the
/// final norm): gated delta-rule layers, with a gated full-attention layer after every
/// `interval - 1` of them. Text only, so every position axis runs alike.
pub fn qwen35(w: &Weights, target: Target, ids: &[u32], real: usize) -> Result<Vec<Vec<f32>>> {
    let s = w.shape;
    let h = s.hybrid.context("this is not a Qwen3.5 stack")?;
    let taps = target.taps(s.layers)?;
    let n = ids.len();
    let rot = s.hd / 4;
    let (cos, sin) = rotary(n, rot, target.rope_theta());
    let mut x = w.embed(ids)?;
    let mut states = Vec::new();
    let (hk, hv, dk, dv) = (h.key_heads, h.value_heads, h.key_dim, h.value_dim);
    let (kd, vd) = (hk * dk, hv * dv);
    let channels = h.conv_channels();
    for i in 0..s.layers {
        if taps.contains(&i) {
            states.push(x.clone());
        }
        let p = format!("{}layers.{i}.", w.prefix);
        let normed = rms(&x, &plus_one(w, &format!("{p}input_layernorm.weight"))?);
        let mixed = if s.is_linear(i) {
            let lin = |name: &str| w.matrix(&format!("{p}linear_attn.{name}"));
            let proj = mm(&normed, &lin("in_proj_qkv")?, s.d);
            let z = mm(&normed, &lin("in_proj_z")?, s.d);
            let b = mm(&normed, &lin("in_proj_b")?, s.d);
            let a = mm(&normed, &lin("in_proj_a")?, s.d);
            // a causal depthwise convolution over the rows, then SiLU
            let taps_w = w.floats(&format!("{p}linear_attn.conv1d.weight"))?;
            let mut conv = vec![0.0f32; n * channels];
            for t in 0..n {
                for c in 0..channels {
                    let mut acc = 0.0f32;
                    for j in 0..h.conv_kernel {
                        // tap j meets the row `conv_kernel - 1 - j` before this one
                        if let Some(r) = (t + j + 1).checked_sub(h.conv_kernel) {
                            acc += taps_w[c * h.conv_kernel + j] * proj[r * channels + c];
                        }
                    }
                    conv[t * channels + c] = silu(acc);
                }
            }
            let column = |lo: usize, width: usize| -> Vec<f32> { (0..n).flat_map(|t| conv[t * channels + lo..t * channels + lo + width].to_vec()).collect() };
            let (q, k, v) = (column(0, kd), column(kd, kd), column(2 * kd, vd));
            let a_log = w.floats(&format!("{p}linear_attn.A_log"))?;
            let dt_bias = w.floats(&format!("{p}linear_attn.dt_bias"))?;
            let softplus = |v: f32| if v > 20.0 { v } else { v.exp().ln_1p() };
            let g: Vec<f32> = (0..n * hv).map(|r| -a_log[r % hv].exp() * softplus(a[r] + dt_bias[r % hv])).collect();
            let beta: Vec<f32> = b.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            let core = delta_rule(&h, n, &q, &k, &v, &g, &beta);
            // a norm of each head's row, gated by SiLU of z
            let norm_w = w.floats(&format!("{p}linear_attn.norm.weight"))?;
            let mut gated = rms(&core, &norm_w);
            gated.iter_mut().zip(&z).for_each(|(o, z)| *o *= silu(*z));
            mm(&gated, &lin("out_proj")?, vd)
        } else {
            let at = |name: &str| w.matrix(&format!("{p}self_attn.{name}"));
            let qg = mm(&normed, &at("q_proj")?, s.d);
            let mut k = mm(&normed, &at("k_proj")?, s.d);
            let v = mm(&normed, &at("v_proj")?, s.d);
            // every head's query is followed by its gate
            let mut q = Vec::with_capacity(n * s.heads * s.hd);
            let mut gate = Vec::with_capacity(n * s.heads * s.hd);
            for head in qg.chunks_exact(2 * s.hd) {
                q.extend_from_slice(&head[..s.hd]);
                gate.extend_from_slice(&head[s.hd..]);
            }
            q = rms(&q, &plus_one(w, &format!("{p}self_attn.q_norm.weight"))?);
            k = rms(&k, &plus_one(w, &format!("{p}self_attn.k_norm.weight"))?);
            // rotary on the first quarter of each head
            for (buf, heads) in [(&mut q, s.heads), (&mut k, s.kv_heads)] {
                for (row, values) in buf.chunks_exact_mut(heads * s.hd).enumerate() {
                    for head in values.chunks_exact_mut(s.hd) {
                        let (a, b) = head[..rot].split_at_mut(rot / 2);
                        for j in 0..rot / 2 {
                            let (c, sn) = (cos[row * rot / 2 + j], sin[row * rot / 2 + j]);
                            (a[j], b[j]) = (c * a[j] - sn * b[j], sn * a[j] + c * b[j]);
                        }
                    }
                }
            }
            let scale = 1.0 / (s.hd as f32).sqrt();
            q.iter_mut().for_each(|v| *v *= scale);
            let mut a = attention(&q, &k, &v, None, n, s.heads, s.kv_heads, s.hd, real, true);
            a.iter_mut().zip(&gate).for_each(|(o, g)| *o *= 1.0 / (1.0 + (-g).exp()));
            mm(&a, &at("o_proj")?, s.heads * s.hd)
        };
        add(&mut x, &mixed);
        let h2 = rms(&x, &plus_one(w, &format!("{p}post_attention_layernorm.weight"))?);
        let mlp = |name: &str| w.matrix(&format!("{p}mlp.{name}"));
        let gate = mm(&h2, &mlp("gate_proj")?, s.d);
        let up = mm(&h2, &mlp("up_proj")?, s.d);
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        add(&mut x, &mm(&hidden, &mlp("down_proj")?, s.ffn));
    }
    if taps.contains(&s.layers) {
        states.push(rms(&x, &plus_one(w, &format!("{}norm.weight", w.prefix))?));
    }
    Ok(states)
}

/// The tapped states of a Gemma stack over `p`, `[tokens][d]` each. `window` and `pattern` are
/// the local layers' window and the period of the global ones of a Gemma 3 stack.
pub fn gemma(w: &Weights, target: Target, ids: &[u32], start: usize, real: usize, window: usize, pattern: usize) -> Result<Vec<Vec<f32>>> {
    use super::gemma::{layer_plan, rotary as gemma_rotary};
    let s = w.shape;
    let three = w.gemma == Some(super::weights::Gemma::Three);
    ensure!(w.gemma.is_some(), "this file is not a Gemma stack");
    let taps = target.taps(s.layers)?;
    let n = ids.len();
    let mut x = w.embed_scaled(ids)?;
    let mut states = Vec::new();
    let scale = 1.0 / (s.hd as f32).sqrt();
    for i in 0..s.layers {
        if taps.contains(&i) {
            states.push(x.clone());
        }
        let plan = layer_plan(three, i, window, pattern);
        let (cos, sin) = gemma_rotary(n, s.hd, plan.theta, plan.scale);
        let linear = |which: &str| w.matrix(&w.linear(i, which));
        let [n_in, n_post_attn, n_pre_ff, n_post_ff] = w.gemma_norms(i);
        let h = rms(&x, &w.plus_one(&n_in)?);
        let mut q = mm(&h, &linear("q")?, s.d);
        let mut k = mm(&h, &linear("k")?, s.d);
        let v = mm(&h, &linear("v")?, s.d);
        if three {
            let head = |which: &str| w.plus_one(&format!("{}layers.{i}.self_attn.{which}_norm.weight", w.prefix));
            q = rms(&q, &head("q")?);
            k = rms(&k, &head("k")?);
        }
        rotate(&mut q, &cos, &sin, s.heads, s.hd);
        rotate(&mut k, &cos, &sin, s.kv_heads, s.hd);
        // keys of query `row`: `lo..hi`
        let mut a = vec![0.0f32; n * s.heads * s.hd];
        for row in 0..n {
            let hi = real.min(row + 1);
            let lo = if row < start { 0 } else { start.max(if plan.window > 0 { (row + 1).saturating_sub(plan.window) } else { 0 }) };
            if lo >= hi {
                continue;
            }
            for head in 0..s.heads {
                let kv = head / (s.heads / s.kv_heads);
                let at = |j: usize| (j * s.kv_heads + kv) * s.hd;
                let query = &q[(row * s.heads + head) * s.hd..][..s.hd];
                let mut score: Vec<f32> = (lo..hi).map(|j| query.iter().zip(&k[at(j)..at(j) + s.hd]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let max = score.iter().copied().fold(f32::MIN, f32::max);
                score.iter_mut().for_each(|p| *p = (*p - max).exp());
                let sum: f32 = score.iter().sum();
                let to = &mut a[(row * s.heads + head) * s.hd..][..s.hd];
                for (j, p) in (lo..hi).zip(&score) {
                    for (o, v) in to.iter_mut().zip(&v[at(j)..at(j) + s.hd]) {
                        *o += p / sum * v;
                    }
                }
            }
        }
        let o = rms(&mm(&a, &linear("o")?, s.heads * s.hd), &w.plus_one(&n_post_attn)?);
        add(&mut x, &o);
        let h = rms(&x, &w.plus_one(&n_pre_ff)?);
        let gate = mm(&h, &linear("gate")?, s.d);
        let up = mm(&h, &linear("up")?, s.d);
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(&g, u)| 0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044715 * g * g * g)).tanh()) * u).collect();
        let y = rms(&mm(&hidden, &linear("down")?, s.ffn), &w.plus_one(&n_post_ff)?);
        add(&mut x, &y);
    }
    if taps.contains(&s.layers) {
        // the state `layers` of an all-layer read is the normalized output
        states.push(rms(&x, &w.plus_one(&format!("{}norm.weight", w.prefix))?));
    }
    Ok(states)
}

/// UMT5's output over `ids`, `[tokens][d]`.
pub fn umt5(w: &Weights, ids: &[u32]) -> Result<Vec<f32>> {
    let s = w.shape;
    let n = ids.len();
    let mut x = w.embed(ids)?;
    for i in 0..s.layers {
        let linear = |which: &str| w.matrix(&w.linear(i, which));
        let [before_attention, before_ff] = w.norms(i);
        let h = rms(&x, &w.floats(&before_attention)?);
        let (q, k, v) = (mm(&h, &linear("q")?, s.d), mm(&h, &linear("k")?, s.d), mm(&h, &linear("v")?, s.d));
        let bias = relative_bias(&w.floats(&w.relative_bias(i))?, s.heads, n);
        let a = attention(&q, &k, &v, Some(&bias), n, s.heads, s.kv_heads, s.hd, n, false);
        add(&mut x, &mm(&a, &linear("o")?, s.heads * s.hd));
        let h = rms(&x, &w.floats(&before_ff)?);
        let gate = mm(&h, &linear("gate")?, s.d);
        let up = mm(&h, &linear("up")?, s.d);
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(&g, u)| 0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044715 * g * g * g)).tanh()) * u).collect();
        add(&mut x, &mm(&hidden, &linear("down")?, s.ffn));
    }
    Ok(rms(&x, &w.floats("encoder.final_layer_norm.weight")?))
}

/// [`encode`] for a Qwen target with pictures spliced into its prompt.
pub fn encode_with_pictures(w: &Weights, target: Target, p: &Prompt, pictures: &[Picture]) -> Result<Vec<f32>> {
    let states = qwen_with(w, target, &p.ids, p.real, pictures)?;
    Ok(arrange(p, &states, w.shape.d))
}

/// What the target's model is given for `p`: `[p.rows][width]`.
pub fn encode(w: &Weights, target: Target, p: &Prompt) -> Result<Vec<f32>> {
    let d = w.shape.d;
    use super::gemma::{PATTERN, WINDOW};
    let states = if w.umt5 {
        vec![umt5(w, &p.ids)?]
    } else if target.is_gemma() {
        gemma(w, target, &p.ids, p.start, p.real, WINDOW, PATTERN)?
    } else {
        qwen(w, target, p)?
    };
    let mut out = arrange(p, &states, d);
    if let Some(weights) = &p.weights {
        let (ids, real) = empty_ids(target, p);
        let empty = if target.is_gemma() { gemma(w, target, &ids, 0, real, WINDOW, PATTERN)?.swap_remove(0) } else { umt5(w, &ids)? };
        weigh_for(target, &mut out, weights, &empty, d);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rel_l2;
    use ojas_formats::safetensors::SafeIndex;

    /// The tokens and pictures of a case of `tools/minimax/vision_reference.py`: ids with the placeholders
    /// of every picture's rows, and the pictures made from what the tower gave in the dump.
    pub(crate) fn case(io: &SafeIndex, cases: &serde_json::Value, name: &str, d: usize) -> (Vec<u32>, Vec<Picture>) {
        let c = &cases[name];
        let mut ids = Vec::new();
        let mut pictures = Vec::new();
        for id in c["ids"].as_array().unwrap() {
            let id = id.as_i64().unwrap();
            if id >= 0 {
                ids.push(id as u32);
                continue;
            }
            let i = pictures.len();
            let g: Vec<usize> = c["pictures"][i]["grid"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let key = |s: &str| format!("{name}.pic{i}.{s}");
            let rows = io.read_f32(&key("merged")).unwrap();
            let deepstack = (0..3).map(|j| io.read_f32(&key(&format!("deepstack{j}"))).unwrap()).collect();
            let size = rows.len() / d;
            pictures.push(Picture { index: ids.len(), rows, grid: [g[0], g[1], g[2]], deepstack });
            ids.extend(std::iter::repeat(crate::textenc::PAD).take(size));
        }
        (ids, pictures)
    }

    #[test]
    fn pictures_in_a_prompt_match_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_VISION_REF") else { return };
        let w = Weights::open(&format!("{dir}/weights.safetensors")).unwrap();
        let io = SafeIndex::open_file(format!("{dir}/io.safetensors")).unwrap();
        let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
        for name in ["fl2va", "ref2va"] {
            let (ids, pictures) = case(&io, &cases, name, w.shape.d);
            let states = qwen_with(&w, Target::MiniMaxH3, &ids, ids.len(), &pictures).unwrap();
            let want = io.read_f32(&format!("{name}.out")).unwrap();
            let e = rel_l2(&states[0], &want);
            println!("MiniMax encoder with pictures, {name} ({} tokens): rel-L2 {e:.2e}", ids.len());
            assert!(e < 1e-4, "{e}");
            let tags: Vec<f32> = token_tags(ids.len(), &pictures).iter().map(|&t| f32::from(t)).collect();
            assert_eq!(tags, io.read_f32(&format!("{name}.tags")).unwrap(), "{name}: tags");
            // pictures change what the text after them says: the same ids without the pictures differ
            let plain = qwen_with(&w, Target::MiniMaxH3, &ids, ids.len(), &[]).unwrap();
            assert!(rel_l2(&plain[0], &want) > 1e-2);
        }
    }
}
