//! The vision tower of Qwen3-VL on the host, as the reference implementation runs it for pictures and video blocks: patches
//! of 16 pixels (two frames deep), a learned position table interpolated to the grid, rotary
//! positions on rows and columns, pre-norm blocks of full attention within a frame, the 2x2 patch
//! merger, and the DeepStack features taken from three blocks. [`preprocess`] makes the patches of a
//! picture the way the reference implementation does. Written from the published modules; the converted released file
//! is checked against it.

use anyhow::{ensure, Result};
use ojas_formats::safetensors::SafeIndex;

pub const PATCH: usize = 16;
pub const TEMPORAL: usize = 2;
pub const MERGE: usize = 2;
const EPS: f32 = 1e-6;
/// What a picture is resized within (pixels), as the reference implementation passes to the processor.
pub const MIN_PIXELS: usize = 3136;
pub const MAX_PIXELS: usize = 12_845_056;

struct Lin {
    w: Vec<f32>,
    b: Vec<f32>,
    n: usize,
    k: usize,
}

impl Lin {
    fn load(f: &SafeIndex, name: &str) -> Result<Lin> {
        let s = f.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(s.len() >= 2, "{name}: {s:?}");
        Ok(Lin { w: f.read_f32(&format!("{name}.weight"))?, b: f.read_f32(&format!("{name}.bias"))?, n: s[0], k: s[1..].iter().product() })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.k;
        let mut out = vec![0.0; rows * self.n];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let share = rows.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (xs, ys) in x.chunks(share * self.k).zip(out.chunks_mut(share * self.n)) {
                s.spawn(move || {
                    for (r, y) in xs.chunks_exact(self.k).zip(ys.chunks_exact_mut(self.n)) {
                        for (o, v) in y.iter_mut().enumerate() {
                            *v = self.w[o * self.k..(o + 1) * self.k].iter().zip(r).map(|(a, b)| a * b).sum::<f32>() + self.b[o];
                        }
                    }
                });
            }
        });
        out
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(f: &SafeIndex, name: &str) -> Result<Norm> {
        Ok(Norm { w: f.read_f32(&format!("{name}.weight"))?, b: f.read_f32(&format!("{name}.bias"))? })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let d = self.w.len();
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks_exact(d) {
            let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / d as f64;
            let var = row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + f64::from(EPS)).sqrt();
            out.extend(row.iter().enumerate().map(|(i, v)| ((f64::from(*v) - mean) * inv) as f32 * self.w[i] + self.b[i]));
        }
        out
    }
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// The exact GELU, `x Φ(x)`.
pub(super) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(f64::from(x) / std::f64::consts::SQRT_2) as f32)
}

/// The error function to double precision's usual accuracy (series and continued fraction).
fn erf(x: f64) -> f64 {
    let a = x.abs();
    let v = if a < 3.0 {
        // Maclaurin series
        let (mut term, mut sum, mut n) = (a, a, 0.0);
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -a * a / n;
            sum += term / (2.0 * n + 1.0);
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // continued fraction of erfc
        let mut f = 0.0;
        for k in (1..60).rev() {
            f = k as f64 / 2.0 / (a + f);
        }
        1.0 - (-a * a).exp() / (std::f64::consts::PI.sqrt() * (a + f))
    };
    v.copysign(x)
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Lin,
    proj: Lin,
    fc1: Lin,
    fc2: Lin,
}

struct Merger {
    norm: Norm,
    fc1: Lin,
    fc2: Lin,
}

pub struct Vision {
    patch_embed: Lin,
    pos_embed: Vec<f32>,
    side: usize,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack: Vec<(usize, Merger)>,
    hidden: usize,
    heads: usize,
}

/// What the tower makes of a picture: the merged rows `[n / 4][out]` and the DeepStack rows of each
/// tapped block, `[n / 4][out]` each.
pub struct Features {
    pub merged: Vec<f32>,
    pub deepstack: Vec<Vec<f32>>,
    pub width: usize,
}

/// torch's `linspace(0, end, steps)` in f32.
fn linspace(end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![0.0];
    }
    let step = end / (steps - 1) as f32;
    (0..steps).map(|i| if i < steps / 2 { step * i as f32 } else { end - step * (steps - i - 1) as f32 }).collect()
}

impl Vision {
    /// `prefix` is what the tower's tensor names start with (`visual.`), `heads` its attention heads
    /// and `taps` the blocks whose features go to the language model.
    pub fn open(path: &str, prefix: &str, heads: usize, taps: &[usize]) -> Result<Vision> {
        let f = SafeIndex::open_file(path)?;
        let p = |n: &str| format!("{prefix}{n}");
        let depth = (0..).take_while(|i| f.contains(&p(&format!("blocks.{i}.norm1.weight")))).count();
        ensure!(depth > 0, "{path}: no vision blocks under {prefix:?}");
        let pe = f.shape(&p("patch_embed.proj.weight"))?.to_vec();
        ensure!(pe == [pe[0], 3, TEMPORAL, PATCH, PATCH], "a patch embedding of {pe:?}");
        let table = f.shape(&p("pos_embed.weight"))?.to_vec();
        let side = (table[0] as f64).sqrt().round() as usize;
        ensure!(side * side == table[0] && table[1] == pe[0] && pe[0] % heads == 0, "position table {table:?}, {heads} heads");
        let merger = |n: &str| -> Result<Merger> {
            Ok(Merger { norm: Norm::load(&f, &p(&format!("{n}.norm")))?, fc1: Lin::load(&f, &p(&format!("{n}.linear_fc1")))?, fc2: Lin::load(&f, &p(&format!("{n}.linear_fc2")))? })
        };
        Ok(Vision {
            patch_embed: Lin::load(&f, &p("patch_embed.proj"))?,
            pos_embed: f.read_f32(&p("pos_embed.weight"))?,
            side,
            blocks: (0..depth)
                .map(|i| {
                    let b = p(&format!("blocks.{i}"));
                    Ok(Block {
                        norm1: Norm::load(&f, &format!("{b}.norm1"))?,
                        norm2: Norm::load(&f, &format!("{b}.norm2"))?,
                        qkv: Lin::load(&f, &format!("{b}.attn.qkv"))?,
                        proj: Lin::load(&f, &format!("{b}.attn.proj"))?,
                        fc1: Lin::load(&f, &format!("{b}.mlp.linear_fc1"))?,
                        fc2: Lin::load(&f, &format!("{b}.mlp.linear_fc2"))?,
                    })
                })
                .collect::<Result<_>>()?,
            merger: merger("merger")?,
            deepstack: taps.iter().enumerate().map(|(i, &t)| Ok((t, merger(&format!("deepstack_merger_list.{i}"))?))).collect::<Result<_>>()?,
            hidden: pe[0],
            heads,
        })
    }

    /// Position embeddings of a `h x w` grid, bilinear on the learned table, in merge-block order.
    fn positions(&self, t: usize, h: usize, w: usize) -> Vec<f32> {
        let (d, side) = (self.hidden, self.side);
        let (hi, wi) = (linspace((side - 1) as f32, h), linspace((side - 1) as f32, w));
        let at = |i: usize| &self.pos_embed[i * d..(i + 1) * d];
        let mut grid = vec![0.0f32; h * w * d];
        for (y, &hy) in hi.iter().enumerate() {
            let (h0, dh) = (hy as usize, hy - (hy as usize) as f32);
            let h1 = (h0 + 1).min(side - 1);
            for (x, &wx) in wi.iter().enumerate() {
                let (w0, dw) = (wx as usize, wx - (wx as usize) as f32);
                let w1 = (w0 + 1).min(side - 1);
                let parts = [(h0 * side + w0, (1.0 - dh) * (1.0 - dw)), (h0 * side + w1, (1.0 - dh) * dw), (h1 * side + w0, dh * (1.0 - dw)), (h1 * side + w1, dh * dw)];
                let out = &mut grid[(y * w + x) * d..(y * w + x + 1) * d];
                for (idx, wt) in parts {
                    for (o, v) in out.iter_mut().zip(at(idx)) {
                        *o += v * wt;
                    }
                }
            }
        }
        // (t, h/m, m, w/m, m) to (t, h/m, w/m, m, m)
        let mut out = Vec::with_capacity(t * h * w * d);
        for _ in 0..t {
            for by in 0..h / MERGE {
                for bx in 0..w / MERGE {
                    for iy in 0..MERGE {
                        for ix in 0..MERGE {
                            let (y, x) = (by * MERGE + iy, bx * MERGE + ix);
                            out.extend_from_slice(&grid[(y * w + x) * d..(y * w + x + 1) * d]);
                        }
                    }
                }
            }
        }
        out
    }

    /// The picture's patches `[t * h * w][3 * 2 * 16 * 16]` (merge-block order, as [`preprocess`] makes
    /// them) over a grid of `[t, h, w]` patches.
    pub fn encode(&self, patches: &[f32], grid: [usize; 3]) -> Result<Features> {
        let [t, h, w] = grid;
        let n = t * h * w;
        ensure!(h % MERGE == 0 && w % MERGE == 0 && patches.len() == n * 3 * TEMPORAL * PATCH * PATCH, "{} values for a grid of {grid:?}", patches.len());
        let (d, heads) = (self.hidden, self.heads);
        let hd = d / heads;
        let mut x = self.patch_embed.apply(patches);
        x.iter_mut().zip(self.positions(t, h, w)).for_each(|(a, b)| *a += b);
        // rotary angles of each token: its row's and its column's, then the same again
        let half = hd / 2;
        let freqs: Vec<f32> = (0..half / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / half as f32)).collect();
        let mut angles = vec![0.0f32; n * hd];
        for i in 0..n {
            let within = i % (h * w);
            let (blk, inside) = (within / (MERGE * MERGE), within % (MERGE * MERGE));
            let (by, bx) = (blk / (w / MERGE), blk % (w / MERGE));
            let (row, col) = (by * MERGE + inside / MERGE, bx * MERGE + inside % MERGE);
            for (j, f) in freqs.iter().enumerate() {
                let (a, b) = (row as f32 * f, col as f32 * f);
                for rep in 0..2 {
                    angles[i * hd + rep * half + j] = a;
                    angles[i * hd + rep * half + freqs.len() + j] = b;
                }
            }
        }
        let (cos, sin): (Vec<f32>, Vec<f32>) = angles.iter().map(|a| (a.cos(), a.sin())).unzip();
        let scale = 1.0 / (hd as f32).sqrt();
        let per_frame = h * w;
        let mut deepstack = Vec::new();
        for (layer, b) in self.blocks.iter().enumerate() {
            let qkv = b.qkv.apply(&b.norm1.apply(&x));
            let mut q = vec![0.0f32; n * d];
            let mut k = vec![0.0f32; n * d];
            let mut v = vec![0.0f32; n * d];
            for r in 0..n {
                q[r * d..(r + 1) * d].copy_from_slice(&qkv[r * 3 * d..r * 3 * d + d]);
                k[r * d..(r + 1) * d].copy_from_slice(&qkv[r * 3 * d + d..r * 3 * d + 2 * d]);
                v[r * d..(r + 1) * d].copy_from_slice(&qkv[r * 3 * d + 2 * d..(r + 1) * 3 * d]);
                for m in [&mut q, &mut k] {
                    for hh in 0..heads {
                        let head = &mut m[r * d + hh * hd..r * d + (hh + 1) * hd];
                        let (c, s) = (&cos[r * hd..(r + 1) * hd], &sin[r * hd..(r + 1) * hd]);
                        let src = head.to_vec();
                        for i in 0..half {
                            head[i] = src[i] * c[i] - src[i + half] * s[i];
                            head[i + half] = src[i + half] * c[i + half] + src[i] * s[i + half];
                        }
                    }
                }
            }
            let mut att = vec![0.0f32; n * d];
            for frame in 0..t {
                let base = frame * per_frame;
                for hh in 0..heads {
                    for i in 0..per_frame {
                        let qi = &q[(base + i) * d + hh * hd..][..hd];
                        let scores: Vec<f32> = (0..per_frame).map(|j| qi.iter().zip(&k[(base + j) * d + hh * hd..][..hd]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                        let top = scores.iter().cloned().fold(f32::MIN, f32::max);
                        let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                        let sum: f32 = e.iter().sum();
                        let o = &mut att[(base + i) * d + hh * hd..][..hd];
                        for (j, wgt) in e.iter().enumerate() {
                            for (acc, val) in o.iter_mut().zip(&v[(base + j) * d + hh * hd..][..hd]) {
                                *acc += wgt / sum * val;
                            }
                        }
                    }
                }
            }
            x.iter_mut().zip(b.proj.apply(&att)).for_each(|(a, p)| *a += p);
            let mut h1 = b.fc1.apply(&b.norm2.apply(&x));
            h1.iter_mut().for_each(|v| *v = gelu_tanh(*v));
            x.iter_mut().zip(b.fc2.apply(&h1)).for_each(|(a, p)| *a += p);
            if let Some((_, m)) = self.deepstack.iter().find(|(t, _)| *t == layer) {
                // its norm is as wide as four patches: it normalises after the 2x2 grouping
                deepstack.push(merge(m, &x));
            }
        }
        let merged = merge(&self.merger, &x);
        let width = self.merger.fc2.n;
        Ok(Features { merged, deepstack, width })
    }
}

/// The 2x2 patch merger: a norm (over the width of a patch for the main merger, of four patches for
/// a DeepStack one: the file's weights say which), then two projections with a GELU between.
fn merge(m: &Merger, x: &[f32]) -> Vec<f32> {
    let mut h = m.fc1.apply(&m.norm.apply(x));
    h.iter_mut().for_each(|v| *v = gelu(*v));
    m.fc2.apply(&h)
}

/// The size a picture is resized to: multiples of `factor`, the pixel count within the limits.
pub fn smart_resize(height: usize, width: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let round = |v: f64| -> usize {
        // Python's round: half to even
        let r = v.round();
        (if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - v.signum() } else { r }) as usize
    };
    let (mut h, mut w) = (round(height as f64 / factor as f64) * factor, round(width as f64 / factor as f64) * factor);
    if h * w > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h = factor.max((height as f64 / beta / factor as f64).floor() as usize * factor);
        w = factor.max((width as f64 / beta / factor as f64).floor() as usize * factor);
    } else if h * w < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        w = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    (h, w)
}

/// torch's bilinear `interpolate` (align_corners False, no antialias) of a `[c][h][w]` picture.
fn resize(src: &[f32], c: usize, h: usize, w: usize, oh: usize, ow: usize) -> Vec<f32> {
    let axis = |n: usize, o: usize| -> Vec<(usize, usize, f32)> {
        let scale = n as f32 / o as f32;
        (0..o)
            .map(|i| {
                let s = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (s as usize).min(n - 1);
                (i0, (i0 + 1).min(n - 1), s - i0 as f32)
            })
            .collect()
    };
    let (ys, xs) = (axis(h, oh), axis(w, ow));
    let mut out = vec![0.0f32; c * oh * ow];
    for ch in 0..c {
        for (y, &(y0, y1, ly)) in ys.iter().enumerate() {
            for (x, &(x0, x1, lx)) in xs.iter().enumerate() {
                let p = |yy: usize, xx: usize| src[(ch * h + yy) * w + xx];
                let top = p(y0, x0) * (1.0 - lx) + p(y0, x1) * lx;
                let bottom = p(y1, x0) * (1.0 - lx) + p(y1, x1) * lx;
                out[(ch * oh + y) * ow + x] = top * (1.0 - ly) + bottom * ly;
            }
        }
    }
    out
}

/// A picture (`frames` of `[h][w][3]` in `0..=1`, one or two) as the tower takes it: the patches
/// `[h' * w'][1536]` in merge-block order and the grid `[1, h', w']`. One frame is repeated to
/// fill the temporal patch, two frames (a video block) fill it.
pub fn preprocess(frames: &[&[f32]], height: usize, width: usize) -> Result<(Vec<f32>, [usize; 3])> {
    ensure!((frames.len() == 1 || frames.len() == TEMPORAL) && frames.iter().all(|f| f.len() == height * width * 3), "{} frames of {height}x{width}", frames.len());
    let (oh, ow) = smart_resize(height, width, PATCH * MERGE, MIN_PIXELS, MAX_PIXELS);
    let planes: Vec<Vec<f32>> = (0..TEMPORAL)
        .map(|t| {
            let f = frames[t.min(frames.len() - 1)];
            let chw: Vec<f32> = (0..3).flat_map(|c| (0..height * width).map(move |i| (c, i))).map(|(c, i)| f[i * 3 + c]).collect();
            resize(&chw, 3, height, width, oh, ow).into_iter().map(|v| (v - 0.5) / 0.5).collect()
        })
        .collect();
    let (gh, gw) = (oh / PATCH, ow / PATCH);
    let mut out = Vec::with_capacity(gh * gw * 3 * TEMPORAL * PATCH * PATCH);
    for by in 0..gh / MERGE {
        for bx in 0..gw / MERGE {
            for iy in 0..MERGE {
                for ix in 0..MERGE {
                    for c in 0..3 {
                        for plane in &planes {
                            for py in 0..PATCH {
                                for px in 0..PATCH {
                                    out.push(plane[(c * oh + (by * MERGE + iy) * PATCH + py) * ow + (bx * MERGE + ix) * PATCH + px]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out, [1, gh, gw]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rel_l2;

    /// `python tools/minimax/vision_reference.py <the reference implementation> <dir>`, then `OJAS_MINIMAX_VISION_REF=<dir>`.
    fn reference() -> Option<(Vision, SafeIndex, serde_json::Value)> {
        let dir = std::env::var("OJAS_MINIMAX_VISION_REF").ok()?;
        let cases = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
        Some((Vision::open(&format!("{dir}/weights.safetensors"), "visual.", 2, &[1, 2, 3]).unwrap(), SafeIndex::open_file(format!("{dir}/io.safetensors")).unwrap(), cases))
    }

    #[test]
    fn the_tower_and_the_patches_match_reference() {
        let Some((vision, io, cases)) = reference() else { return };
        let mut n = 0;
        for (case, v) in cases.as_object().unwrap() {
            for (i, pic) in v["pictures"].as_array().unwrap().iter().enumerate() {
                let key = |s: &str| format!("{case}.pic{i}.{s}");
                // the patches from the pictures
                let frames = io.read_f32(&key("frames")).unwrap();
                let shape = io.shape(&key("frames")).unwrap().to_vec();
                let (nf, h, w) = if shape.len() == 4 && !pic["video"].as_bool().unwrap() { (1, shape[1], shape[2]) } else { (shape[0].min(shape[1]), shape[shape.len() - 3], shape[shape.len() - 2]) };
                let (nf, frames_in): (usize, Vec<&[f32]>) = if pic["video"].as_bool().unwrap() {
                    // a video block is two frames [2, h, w, 3]
                    let (h_, w_) = (shape[1], shape[2]);
                    let _ = (h_, w_);
                    (2, frames.chunks_exact(shape[1] * shape[2] * 3).collect())
                } else {
                    (1, vec![&frames[..]])
                };
                let _ = nf;
                let (h, w) = if pic["video"].as_bool().unwrap() { (shape[1], shape[2]) } else { (h, w) };
                let (patches, grid) = preprocess(&frames_in, h, w).unwrap();
                let want = io.read_f32(&key("patches")).unwrap();
                assert_eq!(patches.len(), want.len(), "{case} picture {i}");
                let e = rel_l2(&patches, &want);
                println!("preprocess {case} picture {i}: rel-L2 {e:.2e}");
                assert!(e < 1e-6, "{e}");
                let want_grid: Vec<usize> = pic["grid"].as_array().unwrap().iter().map(|g| g.as_u64().unwrap() as usize).collect();
                assert_eq!(grid.to_vec(), want_grid);
                // the tower
                let f = vision.encode(&want, grid).unwrap();
                let e = rel_l2(&f.merged, &io.read_f32(&key("merged")).unwrap());
                println!("tower {case} picture {i}: merged rel-L2 {e:.2e}");
                assert!(e < 1e-4, "{e}");
                for (j, d) in f.deepstack.iter().enumerate() {
                    let e = rel_l2(d, &io.read_f32(&key(&format!("deepstack{j}"))).unwrap());
                    println!("tower {case} picture {i}: deepstack {j} rel-L2 {e:.2e}");
                    assert!(e < 1e-4, "{e}");
                }
                n += 1;
            }
        }
        assert!(n >= 4);
    }

    #[test]
    fn the_resize_follows_the_published_rules() {
        assert_eq!(smart_resize(100, 100, 32, MIN_PIXELS, MAX_PIXELS), (96, 96));
        assert_eq!(smart_resize(10, 10, 32, MIN_PIXELS, MAX_PIXELS), (64, 64));
        assert_eq!(smart_resize(5000, 5000, 32, MIN_PIXELS, MAX_PIXELS), (3552, 3552));
    }

    #[test]
    fn the_error_function_and_gelu() {
        assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-12);
        assert!((erf(-2.0) + 0.995_322_265_018_952_7).abs() < 1e-12);
        assert!((erf(3.5) - 0.999_999_256_901_627_7).abs() < 1e-12);
        assert!((gelu(1.0) - 0.841_344_75).abs() < 1e-6);
    }

    #[test]
    fn linspace_is_torchs() {
        assert_eq!(linspace(47.0, 1), vec![0.0]);
        let v = linspace(47.0, 4);
        assert_eq!(v[0], 0.0);
        assert_eq!(v[3], 47.0);
    }
}
