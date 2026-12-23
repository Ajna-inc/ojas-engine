//! What the FLUX.2 and Krea-2 transformers' CPU references share: a linear layer that holds
//! its weights as the file does (float or rotated int8), RMS and layer norms, rotary tables
//! over several position axes and attention with fewer key heads than query heads. Plain
//! f32, row-major `[rows, width]`; the device kernels are checked against these.

use anyhow::{ensure, Context, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};
use ojas_formats::gguf::Gguf;

/// GGUF's type number for int8.
const I8: u32 = 24;
/// Int8 weights are quantised after a Hadamard rotation of every run of this many values.
pub const ROTATION: usize = 256;

pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// `[n][k]` weights.
pub enum Weights {
    Float(Vec<f32>),
    /// Int8 rows in the rotated basis and one scale a row, for int8 inputs.
    Int8 { q: Vec<i8>, scale: Vec<f32> },
}

/// `y = x · wᵀ (+ bias)`.
pub struct Lin {
    pub w: Weights,
    pub bias: Option<Vec<f32>>,
    pub k: usize,
    pub n: usize,
}

/// `(k, n)` of the matrix `{prefix}.weight`.
pub fn shape_of(g: &Gguf, prefix: &str) -> Result<(usize, usize)> {
    let name = format!("{prefix}.weight");
    let dims = &g.tensors.get(&name).with_context(|| format!("no tensor {name}"))?.dims;
    ensure!(dims.len() == 2, "{name} is {dims:?}");
    Ok((dims[0] as usize, dims[1] as usize))
}

impl Lin {
    pub fn load(g: &mut Gguf, prefix: &str) -> Result<Self> {
        let (k, n) = shape_of(g, prefix)?;
        let name = format!("{prefix}.weight");
        let w = if g.tensors[&name].ggml_type == I8 {
            ensure!(k % ROTATION == 0, "{name}: int8 weights {k} wide, not in runs of {ROTATION}");
            let q = g.read_tensor_raw(&name)?.2.into_iter().map(|b| b as i8).collect();
            let scale = g.read_f32(&format!("{prefix}.weight_scale"))?;
            ensure!(scale.len() == n, "{name}: {} scales for {n} rows", scale.len());
            Weights::Int8 { q, scale }
        } else {
            Weights::Float(g.read_f32(&name)?)
        };
        let bname = format!("{prefix}.bias");
        let bias = if g.tensors.contains_key(&bname) { Some(g.read_f32(&bname)?) } else { None };
        Ok(Lin { w, bias, k, n })
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let (m, k, n) = (x.len() / self.k, self.k, self.n);
        let mut out = vec![0.0; m * n];
        match &self.w {
            Weights::Float(w) => gemm_nt(x, w, self.bias.as_deref(), m, k, n, Act::None, threads(), &mut out),
            Weights::Int8 { q, scale } => {
                let per = m.div_ceil(threads()).max(1);
                std::thread::scope(|s| {
                    for (chunk, rows) in out.chunks_mut(per * n).zip(x.chunks(per * k)) {
                        s.spawn(move || {
                            for (y, x) in chunk.chunks_exact_mut(n).zip(rows.chunks_exact(k)) {
                                let (xq, xs) = quantise_row(x);
                                for (j, y) in y.iter_mut().enumerate() {
                                    let dot: i32 = xq.iter().zip(&q[j * k..(j + 1) * k]).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
                                    *y = dot as f32 * (xs * scale[j]) + self.bias.as_ref().map_or(0.0, |b| b[j]);
                                }
                            }
                        });
                    }
                });
            }
        }
        out
    }
}

/// The normalised regular Hadamard rotation of size 256 (four 4x4 levels), in place. It is
/// symmetric and its own inverse.
pub fn rotate(v: &mut [f32]) {
    debug_assert_eq!(v.len(), ROTATION);
    let mut stride = 1;
    while stride < ROTATION {
        for g in (0..ROTATION).step_by(4 * stride) {
            for f in g..g + stride {
                let (a, b, c, d) = (v[f], v[f + stride], v[f + 2 * stride], v[f + 3 * stride]);
                let h = 0.5 * (a + b + c + d);
                (v[f], v[f + stride], v[f + 2 * stride], v[f + 3 * stride]) = (h - d, h - c, h - b, h - a);
            }
        }
        stride *= 4;
    }
}

/// One row of an int8 product's input: rotated, then scaled so that its largest value is 127.
fn quantise_row(x: &[f32]) -> (Vec<i8>, f32) {
    let mut v = x.to_vec();
    v.chunks_exact_mut(ROTATION).for_each(rotate);
    let most = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let to = if most > 0.0 { 127.0 / most } else { 0.0 };
    (v.iter().map(|x| (x * to).round_ties_even().clamp(-127.0, 127.0) as i8).collect(), most / 127.0)
}

/// `x * rsqrt(mean(x^2) + eps) * w`, row by row of `w`'s width.
pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(w.len()) {
        let r = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32 + eps).sqrt();
        for (v, w) in row.iter_mut().zip(w) {
            *v *= r * w;
        }
    }
}

/// `layernorm(x) * (1 + scale) + shift`, no weights, the same scale and shift for every row.
pub fn layer_norm_mod(x: &[f32], scale: &[f32], shift: &[f32], eps: f32) -> Vec<f32> {
    let d = scale.len();
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let r = 1.0 / (row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32 + eps).sqrt();
        out.extend(row.iter().enumerate().map(|(i, v)| (v - mean) * r * (1.0 + scale[i]) + shift[i]));
    }
    out
}

/// `x += y * gate`, the same gate for every row.
pub fn add_gated(x: &mut [f32], y: &[f32], gate: &[f32]) {
    for (i, (x, y)) in x.iter_mut().zip(y).enumerate() {
        *x += y * gate[i % gate.len()];
    }
}

pub fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

/// Per-token `(cos, sin)`, each `[tokens][head / 2]`: the axes take consecutive runs of a
/// head's adjacent pairs, `axes[a]` values for axis `a`.
pub fn rope<const A: usize>(positions: &[[u32; A]], axes: &[usize; A], theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = axes.iter().sum::<usize>() / 2;
    let (mut cos, mut sin) = (Vec::with_capacity(positions.len() * half), Vec::with_capacity(positions.len() * half));
    let omega: Vec<(usize, f64)> = axes.iter().enumerate().flat_map(|(a, &dim)| (0..dim / 2).map(move |i| (a, theta.powf(-((2 * i) as f64) / dim as f64)))).collect();
    for position in positions {
        for &(a, omega) in &omega {
            let angle = f64::from(position[a]) * omega;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

/// A clean picture given beside the one being made: its latent `[channels][height][width]`,
/// and where the first of its tokens sits (picture index, row, column).
#[derive(Clone, Copy, Debug)]
pub struct Reference<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    pub at: [u32; 3],
}

/// The positions of a grid of `height * width` tokens whose first is `at`, row by row.
pub fn grid_positions(height: usize, width: usize, at: [u32; 3]) -> impl Iterator<Item = [u32; 3]> {
    (0..height * width).map(move |i| [at[0], at[1] + (i / width) as u32, at[2] + (i % width) as u32])
}

/// Turn each head's adjacent pairs, in place; `x` is `[rows][heads * head]`.
pub fn apply_rope(x: &mut [f32], (cos, sin): &(Vec<f32>, Vec<f32>), heads: usize, head: usize) {
    let half = head / 2;
    for (t, row) in x.chunks_exact_mut(heads * head).enumerate() {
        for pairs in row.chunks_exact_mut(head) {
            for (i, p) in pairs.chunks_exact_mut(2).enumerate() {
                let (c, s) = (cos[t * half + i], sin[t * half + i]);
                (p[0], p[1]) = (c * p[0] - s * p[1], s * p[0] + c * p[1]);
            }
        }
    }
}

/// Attention of `q` `[tq][heads * head]` over `k` and `v` `[tk][kv_heads * head]`, query head
/// `h` reading key head `h / (heads / kv_heads)`. `group` rows attend among themselves only;
/// 0 is one group of everything.
pub fn attention(q: &[f32], k: &[f32], v: &[f32], heads: usize, kv_heads: usize, head: usize, group: usize) -> Vec<f32> {
    let (width, kv) = (heads * head, kv_heads * head);
    let (tq, tk) = (q.len() / width, k.len() / kv);
    let scale = 1.0 / (head as f32).sqrt();
    let mut out = vec![0.0f32; q.len()];
    let per = tq.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * width).enumerate() {
            s.spawn(move || {
                let mut score = vec![0.0f32; tk];
                for (r, row) in chunk.chunks_exact_mut(width).enumerate() {
                    let t = ci * per + r;
                    let (lo, hi) = match group {
                        0 => (0, tk),
                        g => (t / g * g, t / g * g + g),
                    };
                    for h in 0..heads {
                        let kh = h / (heads / kv_heads);
                        let qh = &q[t * width + h * head..][..head];
                        for j in lo..hi {
                            score[j] = qh.iter().zip(&k[j * kv + kh * head..][..head]).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                        let max = score[lo..hi].iter().fold(f32::MIN, |m, &s| m.max(s));
                        let mut sum = 0.0;
                        for s in &mut score[lo..hi] {
                            *s = (*s - max).exp();
                            sum += *s;
                        }
                        let o = &mut row[h * head..(h + 1) * head];
                        for j in lo..hi {
                            let p = score[j] / sum;
                            for (o, v) in o.iter_mut().zip(&v[j * kv + kh * head..][..head]) {
                                *o += p * v;
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rotation_undoes_itself() {
        let x: Vec<f32> = (0..ROTATION).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = x.clone();
        rotate(&mut y);
        assert!(y != x);
        rotate(&mut y);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn groups_attend_only_among_themselves() {
        // one head of two values; with groups of one row every row returns its own value
        let (q, v) = (vec![1.0, 0.0, 0.0, 1.0], vec![2.0, 3.0, 5.0, 7.0]);
        assert_eq!(attention(&q, &q, &v, 1, 1, 2, 1), v);
    }
}
