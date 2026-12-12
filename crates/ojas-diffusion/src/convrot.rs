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
}
