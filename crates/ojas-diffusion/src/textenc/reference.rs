//! The encoders' forward passes on the CPU, in f32, operation for operation what the
//! device runs. Slow: it is the reference, and for tiny models.

use anyhow::Result;

use super::weights::Weights;
use super::{arrange, empty_ids, relative_bias, rotary, weigh_for, Prompt, Target, EPS};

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
    let s = w.shape;
    let taps = target.taps(s.layers)?;
    let n = p.ids.len();
    let (cos, sin) = rotary(n, s.hd, target.rope_theta());
    let mut x = w.embed(&p.ids)?;
    let mut states = Vec::new();
    for i in 0..s.layers {
        if taps.contains(&i) {
            states.push(x.clone());
        }
        let linear = |which: &str| w.matrix(&w.linear(i, which));
        let [before_attention, before_ff] = w.norms(i);
        let norm = |which: &str| w.floats(&format!("{}layers.{i}.self_attn.{which}_norm.weight", w.prefix));
        let h = rms(&x, &w.floats(&before_attention)?);
        let mut q = rms(&mm(&h, &linear("q")?, s.d), &norm("q")?);
        let mut k = rms(&mm(&h, &linear("k")?, s.d), &norm("k")?);
        let v = mm(&h, &linear("v")?, s.d);
        rotate(&mut q, &cos, &sin, s.heads, s.hd);
        rotate(&mut k, &cos, &sin, s.kv_heads, s.hd);
        let scale = 1.0 / (s.hd as f32).sqrt();
        q.iter_mut().for_each(|v| *v *= scale);
        let a = attention(&q, &k, &v, None, n, s.heads, s.kv_heads, s.hd, p.real, true);
        add(&mut x, &mm(&a, &linear("o")?, s.heads * s.hd));
        let h = rms(&x, &w.floats(&before_ff)?);
        let gate = mm(&h, &linear("gate")?, s.d);
        let up = mm(&h, &linear("up")?, s.d);
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        add(&mut x, &mm(&hidden, &linear("down")?, s.ffn));
    }
    if taps.contains(&s.layers) {
        states.push(x);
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

/// What the target's model is given for `p`: `[p.rows][width]`.
pub fn encode(w: &Weights, target: Target, p: &Prompt) -> Result<Vec<f32>> {
    let d = w.shape.d;
    let states = if w.umt5 { vec![umt5(w, &p.ids)?] } else { qwen(w, target, p)? };
    let mut out = arrange(p, &states, d);
    if let Some(weights) = &p.weights {
        let empty = umt5(w, &empty_ids(target, p).0)?;
        weigh_for(target, &mut out, weights, &empty, d);
    }
    Ok(out)
}
