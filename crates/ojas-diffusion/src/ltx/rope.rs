//! Rotary positions of the audio-video transformer, split-half layout.
//!
//! A token's rotation angles come from its position on each axis (time, height, width for
//! video; time alone for audio), divided by that axis's `max_pos`, mapped to [-1, 1] and
//! multiplied by a geometric frequency grid. The grid is computed in f64 and rounded to f32,
//! as the checkpoint's `frequencies_precision: float64` asks. The angles of one token are
//! laid out frequency-major (`f * axes + axis`); when that is shorter than half the stream
//! width the front is padded with identity rotations (cos 1, sin 0).

use anyhow::{ensure, Result};

/// `theta^linspace(0, 1, n)` * pi/2 for `n = width / (2 * axes)` frequencies.
pub fn freq_grid(theta: f64, axes: usize, width: usize) -> Vec<f32> {
    let n = width / (2 * axes);
    (0..n)
        .map(|i| {
            let t = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
            (theta.powf(t) * std::f64::consts::FRAC_PI_2) as f32
        })
        .collect()
}

/// Per-token cos and sin, `[tokens][width / 2]`.
pub struct RopeTable {
    pub half: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// One token's position on every axis, as `(start, end)` in the units `max_pos` is in.
pub type Pos = Vec<(f32, f32)>;

/// Build the table for `positions` (one `Pos` per token). `middle` takes the midpoint of
/// each axis's interval, otherwise its start.
pub fn table(positions: &[Pos], max_pos: &[f64], theta: f64, width: usize, middle: bool) -> Result<RopeTable> {
    let axes = max_pos.len();
    ensure!(width % 2 == 0, "stream width {width} is odd");
    let half = width / 2;
    let grid = freq_grid(theta, axes, width);
    let used = grid.len() * axes;
    ensure!(used <= half, "{used} angles do not fit in {half}");
    let pad = half - used;
    ensure!(positions.iter().all(|p| p.len() == axes), "every token needs {axes} axes");
    let mut cos = vec![1.0f32; positions.len() * half];
    let mut sin = vec![0.0f32; positions.len() * half];
    // a table has millions of angles and is built every step: one share of tokens per core
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = positions.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for ((tokens, cos), sin) in positions.chunks(share).zip(cos.chunks_mut(share * half)).zip(sin.chunks_mut(share * half)) {
            let grid = &grid;
            scope.spawn(move || {
                for (p, (cos, sin)) in tokens.iter().zip(cos.chunks_exact_mut(half).zip(sin.chunks_exact_mut(half))) {
                    let angles = grid.iter().flat_map(|f| p.iter().enumerate().map(move |(d, (s, e))| {
                        let at = if middle { (s + e) / 2.0 } else { *s };
                        f * (at / max_pos[d] as f32 * 2.0 - 1.0)
                    }));
                    for (a, (c, s)) in angles.zip(cos[pad..].iter_mut().zip(&mut sin[pad..])) {
                        (*c, *s) = (a.cos(), a.sin());
                    }
                }
            });
        }
    });
    Ok(RopeTable { half, cos, sin })
}

impl RopeTable {
    /// From the reference's rotation matrices, `[tokens][heads][half][2][2]` with
    /// `[[cos, -sin], [sin, cos]]`; the result is laid out `[tokens][heads * half]`.
    pub fn from_matrices(m: &[f32], tokens: usize, heads: usize, half_per_head: usize) -> RopeTable {
        let half = heads * half_per_head;
        assert_eq!(m.len(), tokens * half * 4, "matrix length");
        let cos = m.chunks_exact(4).map(|c| c[0]).collect();
        let sin = m.chunks_exact(4).map(|c| c[2]).collect();
        RopeTable { half, cos, sin }
    }
}

/// Rotate `x` (`[tokens][heads * head_dim]`) in place with the split-half layout: inside each
/// head, element `i` pairs with element `i + head_dim / 2`.
pub fn apply_split(x: &mut [f32], t: &RopeTable, heads: usize, head_dim: usize) {
    let width = heads * head_dim;
    let hh = head_dim / 2;
    assert_eq!(t.half, heads * hh, "table width does not match the heads");
    for (row, (c, s)) in x.chunks_exact_mut(width).zip(t.cos.chunks_exact(t.half).zip(t.sin.chunks_exact(t.half))) {
        for h in 0..heads {
            let base = h * head_dim;
            for i in 0..hh {
                let (a, b) = (row[base + i], row[base + i + hh]);
                let (co, si) = (c[h * hh + i], s[h * hh + i]);
                row[base + i] = co * a - si * b;
                row[base + i + hh] = si * a + co * b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_runs_from_pi_over_two_to_theta_pi_over_two() {
        let g = freq_grid(10000.0, 3, 4096);
        assert_eq!(g.len(), 682);
        assert!((g[0] - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert!((g[681] / (10000.0 * std::f32::consts::FRAC_PI_2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn video_width_pads_two_identity_angles() {
        let pos = vec![vec![(0.0, 1.0), (10.0, 11.0), (20.0, 21.0)]];
        let t = table(&pos, &[20.0, 2048.0, 2048.0], 10000.0, 4096, true).unwrap();
        assert_eq!(t.half, 2048);
        assert_eq!((t.cos[0], t.sin[0], t.cos[1], t.sin[1]), (1.0, 0.0, 1.0, 0.0));
    }

    #[test]
    fn rotation_keeps_the_norm_and_the_origin_of_a_zero_angle() {
        let pos: Vec<Pos> = (0..4).map(|i| vec![(i as f32, i as f32 + 1.0)]).collect();
        let t = table(&pos, &[20.0], 10000.0, 8, false).unwrap();
        let mut x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let before: Vec<f32> = x.chunks(8).map(|r| r.iter().map(|v| v * v).sum()).collect();
        apply_split(&mut x, &t, 2, 4);
        let after: Vec<f32> = x.chunks(8).map(|r| r.iter().map(|v| v * v).sum()).collect();
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn one_known_rotation() {
        // single head of 2: angle pi/2 turns (1, 0) into (0, 1)
        let t = RopeTable { half: 1, cos: vec![0.0], sin: vec![1.0] };
        let mut x = vec![1.0, 0.0];
        apply_split(&mut x, &t, 1, 2);
        assert!((x[0] - 0.0).abs() < 1e-6 && (x[1] - 1.0).abs() < 1e-6);
    }
}
