//! A float32 CPU reference for the post-norm text encoders (BERT, RoBERTa, nomic-bert):
//! the values the CUDA path is held to. Weights are the file's own, widened to f32,
//! and every activation is f32; nothing is fused or approximated.

use anyhow::{bail, ensure, Context, Result};
use ojas_arch::text_encoder::{Layout, Pooling, TextEncoderSpec};
use ojas_formats::gguf::Gguf;

struct Mat {
    w: Vec<f32>,
    n: usize,
    k: usize,
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Block {
    qkv: Mat,
    qkv_b: Option<Vec<f32>>,
    out: Mat,
    out_b: Option<Vec<f32>>,
    attn_norm: Norm,
    /// BERT: `up`; nomic: `[gate; up]`.
    up: Mat,
    up_b: Option<Vec<f32>>,
    down: Mat,
    down_b: Option<Vec<f32>>,
    out_norm: Norm,
}

pub struct CpuEncoder {
    spec: TextEncoderSpec,
    embd: Vec<f32>,
    positions: Option<Vec<f32>>,
    type_row: Option<Vec<f32>>,
    embd_norm: Norm,
    blocks: Vec<Block>,
    dense: Vec<Mat>,
}

fn tensor(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    let (_, ty, b) = g.read_tensor(name).with_context(|| format!("reading {name}"))?;
    match ty {
        0 => Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        1 => Ok(b.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()),
        t => bail!("{name}: GGUF type {t} is not read by the reference"),
    }
}

fn mat(g: &mut Gguf, names: &[&str], k: usize) -> Result<Mat> {
    let mut w = Vec::new();
    for n in names { w.extend(tensor(g, n)?); }
    ensure!(w.len() % k == 0, "{}: not a multiple of {k}", names[0]);
    Ok(Mat { n: w.len() / k, k, w })
}

fn opt_cat(g: &mut Gguf, names: &[String]) -> Result<Option<Vec<f32>>> {
    if !g.tensors.contains_key(&names[0]) { return Ok(None); }
    let mut v = Vec::new();
    for n in names { v.extend(tensor(g, n)?); }
    Ok(Some(v))
}

fn norm(g: &mut Gguf, name: &str) -> Result<Norm> {
    Ok(Norm { w: tensor(g, &format!("{name}.weight"))?, b: tensor(g, &format!("{name}.bias"))? })
}

impl CpuEncoder {
    pub fn load(g: &mut Gguf) -> Result<CpuEncoder> {
        let spec = TextEncoderSpec::from_gguf(g)?;
        let d = spec.d as usize;
        let nomic = match spec.layout { Layout::Post => false, Layout::Nomic => true, _ => bail!("the reference covers the post-norm layouts only") };
        let mut blocks = Vec::new();
        for i in 0..spec.layers {
            let p = |t: &str| format!("blk.{i}.{t}");
            let (qkv, qkv_b, up, up_b);
            if nomic {
                qkv = mat(g, &[&p("attn_qkv.weight")], d)?;
                qkv_b = None;
                up = mat(g, &[&p("ffn_gate.weight"), &p("ffn_up.weight")], d)?;
                up_b = None;
            } else {
                qkv = mat(g, &[&p("attn_q.weight"), &p("attn_k.weight"), &p("attn_v.weight")], d)?;
                qkv_b = opt_cat(g, &["attn_q.bias", "attn_k.bias", "attn_v.bias"].map(&p))?;
                up = mat(g, &[&p("ffn_up.weight")], d)?;
                up_b = opt_cat(g, &[p("ffn_up.bias")])?;
            }
            blocks.push(Block {
                qkv, qkv_b, out: mat(g, &[&p("attn_output.weight")], d)?, out_b: opt_cat(g, &[p("attn_output.bias")])?,
                attn_norm: norm(g, &p("attn_output_norm"))?, up, up_b,
                down: mat(g, &[&p("ffn_down.weight")], spec.ffn as usize)?, down_b: opt_cat(g, &[p("ffn_down.bias")])?,
                out_norm: norm(g, &p("layer_output_norm"))?,
            });
        }
        let mut dense = Vec::new();
        for m in &spec.dense { dense.push(mat(g, &[&m.tensor], m.n_in as usize)?); }
        let types = if g.tensors.contains_key("token_types.weight") { Some(tensor(g, "token_types.weight")?[..d].to_vec()) } else { None };
        Ok(CpuEncoder {
            embd: tensor(g, "token_embd.weight")?,
            positions: if nomic { None } else { Some(tensor(g, "position_embd.weight")?) },
            type_row: types, embd_norm: norm(g, "token_embd_norm")?, blocks, dense, spec,
        })
    }

    pub fn width(&self) -> usize { self.spec.output_width() as usize }
    pub fn spec(&self) -> &TextEncoderSpec { &self.spec }

    fn linear(x: &[f32], rows: usize, w: &Mat, bias: Option<&Vec<f32>>) -> Vec<f32> {
        let mut y = vec![0f32; rows * w.n];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        let per = w.n.div_ceil(threads);
        let parts: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads).map(|t| s.spawn(move || {
                let (lo, hi) = (t * per, ((t + 1) * per).min(w.n));
                let mut out = vec![0f32; rows * hi.saturating_sub(lo)];
                for r in 0..rows {
                    let xr = &x[r * w.k..(r + 1) * w.k];
                    for j in lo..hi {
                        let wr = &w.w[j * w.k..(j + 1) * w.k];
                        let mut acc = 0f64;
                        for (a, b) in xr.iter().zip(wr) { acc += (*a as f64) * (*b as f64); }
                        out[r * (hi - lo) + (j - lo)] = acc as f32;
                    }
                }
                (lo, out)
            })).collect();
            hs.into_iter().map(|h| h.join().expect("matmul thread")).collect()
        });
        for (lo, out) in parts {
            let width = out.len() / rows.max(1);
            for r in 0..rows { y[r * w.n + lo..r * w.n + lo + width].copy_from_slice(&out[r * width..(r + 1) * width]); }
        }
        if let Some(b) = bias {
            for r in 0..rows { for j in 0..w.n { y[r * w.n + j] += b[j]; } }
        }
        y
    }

    fn layernorm(x: &mut [f32], d: usize, n: &Norm, eps: f32) {
        for row in x.chunks_exact_mut(d) {
            let mean = row.iter().map(|v| *v as f64).sum::<f64>() / d as f64;
            let var = row.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for (i, v) in row.iter_mut().enumerate() { *v = ((*v as f64 - mean) * inv) as f32 * n.w[i] + n.b[i]; }
        }
    }

    /// Final hidden states of one sequence, `[len * d]`.
    pub fn encode(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let te = &self.spec;
        let (d, m, hd, nh) = (te.d as usize, ids.len(), te.hd as usize, te.n_head as usize);
        ensure!(m > 0 && m <= te.max_positions as usize, "{m} tokens against {} positions", te.max_positions);
        let nomic = matches!(te.layout, Layout::Nomic);
        let mut x = vec![0f32; m * d];
        for (r, &t) in ids.iter().enumerate() {
            let t = t as usize;
            ensure!((t + 1) * d <= self.embd.len(), "token {t} is outside the vocabulary");
            for i in 0..d {
                let mut v = self.embd[t * d + i];
                if let Some(p) = &self.positions { v += p[r * d + i]; }
                if let Some(ty) = &self.type_row { v += ty[i]; }
                x[r * d + i] = v;
            }
        }
        Self::layernorm(&mut x, d, &self.embd_norm, te.eps);
        for b in &self.blocks {
            let mut qkv = Self::linear(&x, m, &b.qkv, b.qkv_b.as_ref());
            if nomic {
                for r in 0..m {
                    for part in 0..2 {
                        for h in 0..nh {
                            let base = r * 3 * d + part * d + h * hd;
                            for j in 0..hd / 2 {
                                let th = r as f64 * (te.rope_base as f64).powf(-2.0 * j as f64 / hd as f64);
                                let (s, c) = th.sin_cos();
                                let (x0, x1) = (qkv[base + j] as f64, qkv[base + hd / 2 + j] as f64);
                                qkv[base + j] = (x0 * c - x1 * s) as f32;
                                qkv[base + hd / 2 + j] = (x0 * s + x1 * c) as f32;
                            }
                        }
                    }
                }
            }
            let mut att = vec![0f32; m * d];
            let scale = 1.0 / (hd as f64).sqrt();
            for h in 0..nh {
                for r in 0..m {
                    let q = &qkv[r * 3 * d + h * hd..][..hd];
                    let mut sc: Vec<f64> = (0..m).map(|t| {
                        let k = &qkv[t * 3 * d + d + h * hd..][..hd];
                        q.iter().zip(k).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale
                    }).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let mut z = 0.0;
                    for s in sc.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                    for t in 0..m {
                        let v = &qkv[t * 3 * d + 2 * d + h * hd..][..hd];
                        let wgt = (sc[t] / z) as f32;
                        for j in 0..hd { att[r * d + h * hd + j] += wgt * v[j]; }
                    }
                }
            }
            let o = Self::linear(&att, m, &b.out, b.out_b.as_ref());
            for i in 0..m * d { x[i] += o[i]; }
            Self::layernorm(&mut x, d, &b.attn_norm, te.eps);
            let ffn = te.ffn as usize;
            let up = Self::linear(&x, m, &b.up, b.up_b.as_ref());
            let act: Vec<f32> = if nomic {
                (0..m * ffn).map(|i| {
                    let (r, c) = (i / ffn, i % ffn);
                    let g = up[r * 2 * ffn + c];
                    g / (1.0 + (-g).exp()) * up[r * 2 * ffn + ffn + c]
                }).collect()
            } else {
                up.iter().map(|&g| (0.5 * g as f64 * (1.0 + erf(g as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32).collect()
            };
            let dn = Self::linear(&act, m, &b.down, b.down_b.as_ref());
            for i in 0..m * d { x[i] += dn[i]; }
            Self::layernorm(&mut x, d, &b.out_norm, te.eps);
        }
        Ok(x)
    }

    /// One pooled vector (through the dense maps), not normalised.
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let d = self.spec.d as usize;
        let x = self.encode(ids)?;
        let m = ids.len();
        let mut v = match self.spec.pooling {
            Pooling::Mean => (0..d).map(|i| (0..m).map(|r| x[r * d + i] as f64).sum::<f64>() as f32 / m as f32).collect(),
            Pooling::Cls => x[..d].to_vec(),
            Pooling::Last => x[(m - 1) * d..].to_vec(),
            _ => bail!("this encoder declares no sentence pooling"),
        };
        for w in &self.dense { v = Self::linear(&v, 1, w, None); }
        Ok(v)
    }
}

/// Error function to ~1e-15 (series for small |x|, continued fraction beyond).
pub fn erf(x: f64) -> f64 {
    let ax = x.abs();
    let r = if ax < 3.0 {
        let (mut term, mut sum, x2) = (ax, ax, ax * ax);
        for n in 1..200 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-18 { break; }
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        let mut f = 0.0;
        for k in (1..60).rev() { f = k as f64 / 2.0 / (ax + f); }
        1.0 - (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * (ax + f))
    };
    if x < 0.0 { -r } else { r }
}


#[cfg(test)]
mod tests {
    #[test]
    fn erf_matches_known_values() {
        for (x, want) in [(0.0, 0.0), (0.5, 0.5204998778130465), (1.0, 0.8427007929497149), (-2.0, -0.9953222650189527), (4.0, 0.9999999845827421)] {
            assert!((super::erf(x) - want).abs() < 1e-12, "erf({x}) = {}", super::erf(x));
        }
    }
}
