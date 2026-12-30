//! Weight matrices of the image and video transformers as their safetensors files hold them,
//! and the CPU reference of a product with the int8 "convrot" ones.
//!
//! Such a weight is int8 `[n][k]` with one scale per row, quantised after every run of 256
//! columns was turned by a normalised Hadamard matrix. The input takes the same turn and is
//! then quantised row by row, so the product is between int8 numbers.

use anyhow::{ensure, Context, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};
use ojas_formats::gguf::Gguf;

const INT8: u32 = 24;
/// The width the Hadamard rotation turns at a time.
pub const RUN: usize = 256;

pub enum Weights {
    /// Codes (as stored bytes) and one scale per row.
    Int8 { codes: Vec<u8>, scale: Vec<f32> },
    Float(Vec<f32>),
}

/// `[n][k]`, with its bias if the file has one.
pub struct Matrix {
    pub weights: Weights,
    pub bias: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
}

/// `(k, n)` of the matrix `{prefix}.weight`.
pub fn shape(g: &Gguf, prefix: &str) -> Result<(usize, usize)> {
    let name = format!("{prefix}.weight");
    let dims = &g.tensors.get(&name).with_context(|| format!("no tensor {name}"))?.dims;
    ensure!(dims.len() == 2, "{name} is {dims:?}");
    Ok((dims[0] as usize, dims[1] as usize))
}

impl Matrix {
    pub fn load(g: &mut Gguf, prefix: &str) -> Result<Matrix> {
        let (_, n) = shape(g, prefix)?;
        Self::load_rows(g, prefix, 0..n)
    }

    /// Rows `rows` of the matrix: one half of a fused `[gate; up]` or one of `q, k, v`.
    pub fn load_rows(g: &mut Gguf, prefix: &str, rows: std::ops::Range<usize>) -> Result<Matrix> {
        let (k, all) = shape(g, prefix)?;
        ensure!(rows.start < rows.end && rows.end <= all, "{prefix}: rows {rows:?} of {all}");
        let name = format!("{prefix}.weight");
        let n = rows.len();
        let weights = if g.tensors[&name].ggml_type == INT8 {
            ensure!(k % RUN == 0, "{name}: int8 weights {k} wide, not in runs of {RUN}");
            let mut codes = g.read_tensor_raw(&name)?.2;
            codes.truncate(rows.end * k);
            codes.drain(..rows.start * k);
            let scale = g.read_f32(&format!("{prefix}.weight_scale"))?;
            ensure!(scale.len() == all, "{name}: {} scales for {all} rows", scale.len());
            Weights::Int8 { codes, scale: scale[rows.clone()].to_vec() }
        } else {
            let mut w = g.read_f32(&name)?;
            w.truncate(rows.end * k);
            w.drain(..rows.start * k);
            Weights::Float(w)
        };
        let bias_name = format!("{prefix}.bias");
        let bias = if g.tensors.contains_key(&bias_name) { Some(g.read_f32(&bias_name)?[rows].to_vec()) } else { None };
        Ok(Matrix { weights, bias, n, k })
    }

    /// `x · Wᵀ + bias` for rows of `k` values.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let (n, k) = (self.n, self.k);
        let m = x.len() / k;
        let mut out = vec![0.0; m * n];
        match &self.weights {
            Weights::Float(w) => gemm_nt(x, w, self.bias.as_deref(), m, k, n, Act::None, threads(), &mut out),
            Weights::Int8 { codes, scale } => {
                let per = m.div_ceil(threads()).max(1);
                std::thread::scope(|s| {
                    for (xs, ys) in x.chunks(per * k).zip(out.chunks_mut(per * n)) {
                        s.spawn(move || {
                            for (row, y) in xs.chunks_exact(k).zip(ys.chunks_exact_mut(n)) {
                                let (q, sx) = quantise(row);
                                for (j, v) in y.iter_mut().enumerate() {
                                    let w = &codes[j * k..(j + 1) * k];
                                    let dot: i32 = q.iter().zip(w).map(|(&a, &b)| a * i32::from(b as i8)).sum();
                                    *v = dot as f32 * sx * scale[j] + self.bias.as_ref().map_or(0.0, |b| b[j]);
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

impl Matrix {
    /// The weight as float32, turned back if it is int8.
    pub fn dense(self) -> Vec<f32> {
        match self.weights {
            Weights::Float(w) => w,
            Weights::Int8 { codes, scale } => {
                let mut w: Vec<f32> = codes.chunks_exact(self.k).zip(scale).flat_map(|(row, s)| row.iter().map(move |&c| f32::from(c as i8) * s)).collect();
                // the turn is its own inverse
                w.chunks_exact_mut(RUN).for_each(turn);
                w
            }
        }
    }

    /// Add `strength * delta` (`[n][k]`, in the weight's own layout) into the weight. An int8
    /// weight takes the same turn as its rows, is dequantised, summed and quantised again with
    /// a new scale per row, so the base weight's own rounding is paid a second time and an
    /// update smaller than a step of `scale / 127` is mostly lost: this is the lossy merge that
    /// the run-time side path avoids.
    pub fn merge_delta(&mut self, delta: &[f32], strength: f32) -> Result<()> {
        let (n, k) = (self.n, self.k);
        ensure!(delta.len() == n * k, "delta has {} values for a {n}x{k} weight", delta.len());
        match &mut self.weights {
            Weights::Float(w) => w.iter_mut().zip(delta).for_each(|(w, d)| *w += strength * d),
            Weights::Int8 { codes, scale } => {
                for j in 0..n {
                    let mut d = delta[j * k..(j + 1) * k].to_vec();
                    d.chunks_exact_mut(RUN).for_each(turn);
                    let mut row: Vec<f32> =
                        codes[j * k..(j + 1) * k].iter().zip(&d).map(|(&c, d)| f32::from(c as i8) * scale[j] + strength * d).collect();
                    let most = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    let to = if most > 0.0 { 127.0 / most } else { 0.0 };
                    for (c, v) in codes[j * k..(j + 1) * k].iter_mut().zip(row.iter_mut()) {
                        *c = (*v * to).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
                    }
                    scale[j] = most / 127.0;
                }
            }
        }
        Ok(())
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// The normalised regular Hadamard turn of one run of 256, as four levels of 4x4.
fn turn(v: &mut [f32]) {
    for stride in [1, 4, 16, 64] {
        for group in (0..RUN).step_by(4 * stride) {
            for f in group..group + stride {
                let [a, b, c, d] = [v[f], v[f + stride], v[f + 2 * stride], v[f + 3 * stride]];
                let h = 0.5 * (a + b + c + d);
                (v[f], v[f + stride], v[f + 2 * stride], v[f + 3 * stride]) = (h - d, h - c, h - b, h - a);
            }
        }
    }
}

/// A float matrix `[n][k]` (`k` a multiple of 256) as the int8 files hold one: every row turned
/// in runs of 256, one scale per row. Rows are done on all cores. Returns the codes as stored bytes.
pub fn quantise_matrix(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(k % RUN == 0 && w.len() == n * k);
    let (mut codes, mut scale) = (vec![0u8; n * k], vec![0f32; n]);
    let per = n.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for ((rows, c), sc) in w.chunks(per * k).zip(codes.chunks_mut(per * k)).zip(scale.chunks_mut(per)) {
            s.spawn(move || {
                for ((row, c), sc) in rows.chunks_exact(k).zip(c.chunks_exact_mut(k)).zip(sc.iter_mut()) {
                    let (q, s) = quantise(row);
                    c.iter_mut().zip(&q).for_each(|(c, &q)| *c = q as i8 as u8);
                    *sc = s;
                }
            });
        }
    });
    (codes, scale)
}

/// A row turned and quantised: its codes and their scale.
fn quantise(row: &[f32]) -> (Vec<i32>, f32) {
    let mut v = row.to_vec();
    v.chunks_exact_mut(RUN).for_each(turn);
    let most = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let to = if most > 0.0 { 127.0 / most } else { 0.0 };
    (v.iter().map(|x| ((x * to).round_ties_even() as i32).clamp(-127, 127)).collect(), most / 127.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_turn_is_orthogonal() {
        let x: Vec<f32> = (0..RUN).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = x.clone();
        turn(&mut y);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((norm(&x) - norm(&y)).abs() < 1e-3 * norm(&x));
        // symmetric, so turning twice gives the run back
        turn(&mut y);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    fn rnd(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 16777216.0) - 0.5
            })
            .collect()
    }

    /// An int8 matrix made the way the checkpoints are: rows turned, one scale per row.
    fn int8_from(w: &[f32], n: usize, k: usize) -> Matrix {
        let (mut codes, mut scale) = (Vec::with_capacity(n * k), Vec::with_capacity(n));
        for row in w.chunks_exact(k) {
            let (q, s) = quantise(row);
            codes.extend(q.iter().map(|&c| c as i8 as u8));
            scale.push(s);
        }
        Matrix { weights: Weights::Int8 { codes, scale }, bias: None, n, k }
    }

    #[test]
    fn an_int8_matrix_turned_back() {
        let w = rnd(2 * 512, 5);
        let back = int8_from(&w, 2, 512).dense();
        assert!(w.iter().zip(&back).all(|(a, b)| (a - b).abs() < 0.02));
    }

    /// The safetensors reader turns an int8 weight back as `Matrix::dense` does.
    #[test]
    fn the_file_reader_dequantises_like_the_matrix() {
        let w = rnd(3 * 512, 9);
        let m = int8_from(&w, 3, 512);
        let Weights::Int8 { codes, scale } = &m.weights else { unreachable!() };
        let (codes, scale) = (codes.clone(), scale.clone());
        let read = ojas_formats::safetensors::convrot_dense("w", &codes, &scale).unwrap();
        assert_eq!(read, m.dense());
        assert!(ojas_formats::safetensors::convrot_dense("w", &codes[..300], &scale[..1]).is_err());
    }

    #[test]
    fn float_merge_is_exact_addition() {
        let (n, k) = (3, 4);
        let mut m = Matrix { weights: Weights::Float(vec![1.0; n * k]), bias: None, n, k };
        m.merge_delta(&vec![2.0; n * k], 0.5).unwrap();
        assert!(matches!(&m.weights, Weights::Float(w) if w.iter().all(|&v| v == 2.0)));
        assert!(m.merge_delta(&[0.0], 1.0).is_err());
    }

    /// What merging an update into an int8 weight keeps of its effect. Random uniform weights,
    /// not a released model's, fixed seeds. The effect error (0 = the update's effect is kept,
    /// 1 = lost entirely) is checked against bounds taken from a measured run (1.053, 1.052,
    /// 0.725, 0.255 for the four sizes) with a little room: an update at the int8 step is lost,
    /// a larger one is kept better, never worse. The merge error is a property of the format,
    /// not something to tune away, so the bounds describe it and do not hide it.
    /// A side path leaves the int8 product alone and adds the update on top (its device error is
    /// measured in the ojas-cuda `lora_gpu` test).
    #[test]
    fn merging_into_int8_loses_small_updates() {
        let (n, k, rows) = (96, 512, 16);
        let w = rnd(n * k, 1);
        let wrms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
        let x = rnd(rows * k, 2);
        let base = int8_from(&w, n, k);
        let y_base = base.apply(&x);
        // (update size, ceiling of the effect error), and the error of the previous size
        let mut previous = f32::INFINITY;
        for (rel, ceiling) in [(1e-3f32, 1.10f32), (3e-3, 1.10), (1e-2, 0.80), (3e-2, 0.30)] {
            // a rank-8 update whose entries are about `rel` of the weight's rms
            let r = 8;
            let (u, d) = (rnd(n * r, 3), rnd(r * k, 4));
            let mut delta = vec![0f32; n * k];
            for i in 0..n {
                for p in 0..r {
                    for j in 0..k {
                        delta[i * k + j] += u[i * r + p] * d[p * k + j];
                    }
                }
            }
            let drms = (delta.iter().map(|v| v * v).sum::<f32>() / delta.len() as f32).sqrt();
            delta.iter_mut().for_each(|v| *v *= rel * wrms / drms);
            // true effect: x . delta^T
            let mut effect = vec![0f32; rows * n];
            for r_ in 0..rows {
                for i in 0..n {
                    effect[r_ * n + i] = (0..k).map(|j| x[r_ * k + j] * delta[i * k + j]).sum();
                }
            }
            let mut merged = int8_from(&w, n, k);
            merged.merge_delta(&delta, 1.0).unwrap();
            let y_merged = merged.apply(&x);
            let want: Vec<f32> = y_base.iter().zip(&effect).map(|(a, e)| a + e).collect();
            let em = crate::lora::effect_error(&y_merged, &y_base, &want, &y_base);
            println!("update {rel:.0e} of weight rms: effect-error merged into int8 {em:.3}");
            assert!(em.is_finite() && em <= ceiling, "update {rel:e}: effect error {em} over {ceiling}");
            assert!(em <= previous + 0.01, "a larger update was kept worse: {em} after {previous}");
            previous = em;
        }
        // an update far above the step is kept to within a few percent (measured 0.021)
        let mut big = int8_from(&w, n, k);
        let delta: Vec<f32> = (0..n * k).map(|i| if i % 3 == 0 { 0.5 * wrms } else { -0.5 * wrms }).collect();
        big.merge_delta(&delta, 1.0).unwrap();
        let y_big = big.apply(&x);
        let mut effect = vec![0f32; rows * n];
        for r_ in 0..rows {
            for i in 0..n {
                effect[r_ * n + i] = (0..k).map(|j| x[r_ * k + j] * delta[i * k + j]).sum();
            }
        }
        let want: Vec<f32> = y_base.iter().zip(&effect).map(|(a, e)| a + e).collect();
        let em = crate::lora::effect_error(&y_big, &y_base, &want, &y_base);
        println!("update of half the weight rms in every entry: effect-error {em:.3}");
        assert!(em <= 0.10, "{em}");
    }
}
