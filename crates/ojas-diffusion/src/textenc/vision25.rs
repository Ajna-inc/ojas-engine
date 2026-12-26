//! The vision tower of Qwen2.5-VL on the host, as the reference implementation runs it for the pictures of Qwen-Image-Edit: patches of 14
//! pixels two frames deep, pre-norm blocks (RMSNorm, a fused QKV with biases, a SwiGLU feed-forward with biases)
//! with two-axis rotary positions, attention inside windows of 4x4 merged patches except in every eighth block,
//! where it spans the picture, and a 2x2 patch merger that ends in the language model's width. The patches
//! themselves are made by the reference implementation's `process_qwen2vl_images` (the node passes them in).

use anyhow::{ensure, Context, Result};

use super::vision::gelu;
use super::weights::Weights;

const EPS: f32 = 1e-6;
pub const PATCH: usize = 14;
const MERGE: usize = 2;
/// Merged patches along a side of a window (112 pixels).
const WINDOW: usize = 112 / MERGE / PATCH;
/// Width of an attention head in every Qwen2.5-VL tower.
pub const HEAD: usize = 80;
/// Values of a flattened patch: three colours, two frames, 14 x 14.
pub const PATCH_VALUES: usize = 3 * 2 * PATCH * PATCH;

/// The tower's shape, read from the file's tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub layers: usize,
    pub d: usize,
    pub heads: usize,
    pub ffn: usize,
    /// The language model's width.
    pub out: usize,
}

impl Shape {
    /// Whether block `i` attends across the whole picture.
    pub fn is_full(&self, i: usize) -> bool {
        i % 8 == 7
    }
}

pub fn shape(w: &Weights) -> Result<Shape> {
    let mut layers = 0;
    while w.st.contains(&format!("visual.blocks.{layers}.norm1.weight")) {
        layers += 1;
    }
    ensure!(layers > 0, "this file has no vision tower");
    let dims = |name: &str| -> Result<Vec<usize>> { Ok(w.st.shape(name)?.to_vec()) };
    let d = dims("visual.blocks.0.norm1.weight")?[0];
    let ffn = dims("visual.blocks.0.mlp.gate_proj.weight")?[0];
    let out = dims("visual.merger.mlp.2.weight")?[0];
    ensure!(d % HEAD == 0, "a tower {d} wide has no heads of {HEAD}");
    Ok(Shape { layers, d, heads: d / HEAD, ffn, out })
}

/// Whether the file has a tower.
pub fn present(w: &Weights) -> bool {
    w.st.contains("visual.blocks.0.norm1.weight")
}

/// `x[m][k]` times `w[n][k]` plus a bias, on every core.
fn linear(x: &[f32], w: &[f32], bias: &[f32], k: usize) -> Vec<f32> {
    let n = w.len() / k;
    let rows = x.len() / k;
    let mut out = vec![0.0f32; rows * n];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (xs, ys) in x.chunks(share * k).zip(out.chunks_mut(share * n)) {
            s.spawn(move || {
                for (r, y) in xs.chunks_exact(k).zip(ys.chunks_exact_mut(n)) {
                    for (o, v) in y.iter_mut().enumerate() {
                        *v = w[o * k..(o + 1) * k].iter().zip(r).map(|(a, b)| a * b).sum::<f32>() + bias.get(o).copied().unwrap_or(0.0);
                    }
                }
            });
        }
    });
    out
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let d = w.len();
    x.chunks_exact(d)
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + EPS).sqrt();
            row.iter().zip(w).map(move |(v, w)| v * inv * w)
        })
        .collect()
}

/// How the patches are regrouped into windows: the new order of the merged units (`window_index`) and the
/// windows' `(start, end)` rows in patches, in that order, empty ones left out.
pub fn windows(grid: [usize; 3]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let [t, h, w] = grid;
    let (lh, lw) = (h / MERGE, w / MERGE);
    let (mut order, mut segments) = (Vec::new(), Vec::new());
    let mut base = 0;
    let (mut start, unit) = (0, MERGE * MERGE);
    for _ in 0..t {
        // The reference implementation pads each side up to the next multiple, a whole window when it already is one
        let (nh, nw) = ((lh + WINDOW - lh % WINDOW) / WINDOW, (lw + WINDOW - lw % WINDOW) / WINDOW);
        for wy in 0..nh {
            for wx in 0..nw {
                let mut count = 0;
                for y in wy * WINDOW..((wy + 1) * WINDOW).min(lh) {
                    for x in wx * WINDOW..((wx + 1) * WINDOW).min(lw) {
                        order.push(base + y * lw + x);
                        count += 1;
                    }
                }
                if count > 0 {
                    segments.push((start, start + count * unit));
                    start += count * unit;
                }
            }
        }
        base += lh * lw;
    }
    (order, segments)
}

/// The rotary angles of every patch, `[rows][HEAD / 2]`, in the order of the merged units (before windowing): the
/// row's angles then the column's.
pub fn angles(grid: [usize; 3]) -> Vec<f32> {
    let [t, h, w] = grid;
    let dim = HEAD / 2;
    let freq: Vec<f32> = (0..dim / 2).map(|j| 1.0 / 10000f32.powf((2 * j) as f32 / dim as f32)).collect();
    let mut out = Vec::with_capacity(t * h * w * dim);
    for _ in 0..t {
        for by in 0..h / MERGE {
            for bx in 0..w / MERGE {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        let (row, col) = ((by * MERGE + dy) as f32, (bx * MERGE + dx) as f32);
                        out.extend(freq.iter().map(|f| row * f));
                        out.extend(freq.iter().map(|f| col * f));
                    }
                }
            }
        }
    }
    out
}

/// The tower's rows for the patches `[grid t * h * w][PATCH_VALUES]` of a picture: `[t * h * w / 4][out]`, in
/// the order of the picture's merged units.
pub fn forward(w: &Weights, patches: &[f32], grid: [usize; 3]) -> Result<Vec<f32>> {
    let s = shape(w)?;
    let seq = grid.iter().product::<usize>();
    ensure!(patches.len() == seq * PATCH_VALUES, "{} values for {seq} patches", patches.len());
    ensure!(grid[1] % MERGE == 0 && grid[2] % MERGE == 0 && seq > 0, "a grid of {grid:?} cannot be merged");
    let floats = |name: &str| w.floats(name);
    let mat = |name: &str| w.matrix(name);
    let unit = MERGE * MERGE;
    let mut x = linear(patches, &mat("visual.patch_embed.proj")?, &[], PATCH_VALUES);
    let (order, segments) = windows(grid);
    // the merged units in window order, patches and angles alike
    let regroup = |rows: &[f32], width: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(rows.len());
        for &u in &order {
            out.extend_from_slice(&rows[u * unit * width..(u + 1) * unit * width]);
        }
        out
    };
    x = regroup(&x, s.d);
    let half = HEAD / 2;
    let ang = regroup(&angles(grid), half);
    let (cos, sin): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| a.sin_cos()).map(|(s, c)| (c, s)).unzip();
    let whole = [(0, seq)];
    for i in 0..s.layers {
        let p = format!("visual.blocks.{i}.");
        let h = rms(&x, &floats(&format!("{p}norm1.weight"))?);
        let qkv = linear(&h, &mat(&format!("{p}attn.qkv"))?, &floats(&format!("{p}attn.qkv.bias"))?, s.d);
        // [seq][3][heads][HEAD]
        let part = |which: usize| -> Vec<f32> { (0..seq).flat_map(|r| qkv[(r * 3 + which) * s.d..(r * 3 + which + 1) * s.d].to_vec()).collect() };
        let (mut q, mut k, v) = (part(0), part(1), part(2));
        for buf in [&mut q, &mut k] {
            for (r, row) in buf.chunks_exact_mut(s.d).enumerate() {
                for head in row.chunks_exact_mut(HEAD) {
                    for j in 0..half {
                        let (c, sn) = (cos[r * half + j], sin[r * half + j]);
                        let (a, b) = (head[j], head[j + half]);
                        head[j] = a * c - b * sn;
                        head[j + half] = b * c + a * sn;
                    }
                }
            }
        }
        let scale = 1.0 / (HEAD as f32).sqrt();
        let mut a = vec![0.0f32; seq * s.d];
        for &(from, to) in if s.is_full(i) { &whole[..] } else { &segments[..] } {
            for r in from..to {
                for head in 0..s.heads {
                    let qr = &q[r * s.d + head * HEAD..][..HEAD];
                    let mut score: Vec<f32> = (from..to).map(|j| qr.iter().zip(&k[j * s.d + head * HEAD..][..HEAD]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                    let max = score.iter().copied().fold(f32::MIN, f32::max);
                    score.iter_mut().for_each(|v| *v = (*v - max).exp());
                    let sum: f32 = score.iter().sum();
                    let to_row = &mut a[r * s.d + head * HEAD..][..HEAD];
                    for (j, p) in (from..to).zip(&score) {
                        for (o, v) in to_row.iter_mut().zip(&v[j * s.d + head * HEAD..][..HEAD]) {
                            *o += p / sum * v;
                        }
                    }
                }
            }
        }
        let o = linear(&a, &mat(&format!("{p}attn.proj"))?, &floats(&format!("{p}attn.proj.bias"))?, s.d);
        x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        let h = rms(&x, &floats(&format!("{p}norm2.weight"))?);
        let gate = linear(&h, &mat(&format!("{p}mlp.gate_proj"))?, &floats(&format!("{p}mlp.gate_proj.bias"))?, s.d);
        let up = linear(&h, &mat(&format!("{p}mlp.up_proj"))?, &floats(&format!("{p}mlp.up_proj.bias"))?, s.d);
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        let y = linear(&hidden, &mat(&format!("{p}mlp.down_proj"))?, &floats(&format!("{p}mlp.down_proj.bias"))?, s.ffn);
        x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
    }
    // the merger: a norm of each patch, then four patches side by side through two layers
    let normed = rms(&x, &floats("visual.merger.ln_q.weight")?);
    let wide = unit * s.d;
    let mut hidden = linear(&normed, &mat("visual.merger.mlp.0")?, &floats("visual.merger.mlp.0.bias")?, wide);
    hidden.iter_mut().for_each(|v| *v = gelu(*v));
    let merged = linear(&hidden, &mat("visual.merger.mlp.2")?, &floats("visual.merger.mlp.2.bias")?, wide);
    // back to the picture's order of merged units
    let mut out = vec![0.0f32; merged.len()];
    for (at, &u) in order.iter().enumerate() {
        out[u * s.out..(u + 1) * s.out].copy_from_slice(&merged[at * s.out..(at + 1) * s.out]);
    }
    Ok(out)
}

/// Loads the picture's rows the way a [`super::Picture`] holds them: spliced at `index`, three-axis positions from `grid`.
pub fn picture(w: &Weights, patches: &[f32], grid: [usize; 3], index: usize) -> Result<super::Picture> {
    let rows = forward(w, patches, grid).context("the vision tower")?;
    Ok(super::Picture { index, rows, grid, deepstack: Vec::new() })
}
