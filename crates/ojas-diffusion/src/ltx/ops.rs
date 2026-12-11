//! CPU reference for the transformer's small operators. Plain f32, one obvious loop each;
//! a device kernel is checked against these. Shapes are row-major `[tokens][width]`.
//! Per-frame tables (`[frames][width]`) are indexed by `token / tokens_per_frame`, which is
//! how a conditioned first frame keeps timestep 0 while the rest follow the sampler.

/// `x * rsqrt(mean(x^2) + eps)` over one row, no weight.
pub fn rms_row(x: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for (o, v) in out.iter_mut().zip(x) {
        *o = v * r;
    }
}

/// RMSNorm over the full row with a weight: the q/k norm, which spans all heads.
pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let width = w.len();
    let mut tmp = vec![0.0; width];
    for row in x.chunks_exact_mut(width) {
        rms_row(row, eps, &mut tmp);
        for (o, (t, w)) in row.iter_mut().zip(tmp.iter().zip(w)) {
            *o = t * w;
        }
    }
}

/// `rmsnorm(x) * (1 + scale) + shift`, scale and shift per frame.
pub fn rms_adaln(x: &[f32], scale: &[f32], shift: &[f32], width: usize, tokens_per_frame: usize, eps: f32, out: &mut [f32]) {
    for (t, (xr, or)) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)).enumerate() {
        let f = t / tokens_per_frame;
        rms_row(xr, eps, or);
        for (i, o) in or.iter_mut().enumerate() {
            *o = *o * (1.0 + scale[f * width + i]) + shift[f * width + i];
        }
    }
}

/// `x += y * gate`, gate per frame.
pub fn addcmul_frame(x: &mut [f32], y: &[f32], gate: &[f32], width: usize, tokens_per_frame: usize) {
    for (t, (xr, yr)) in x.chunks_exact_mut(width).zip(y.chunks_exact(width)).enumerate() {
        let f = t / tokens_per_frame;
        for (i, (a, b)) in xr.iter_mut().zip(yr).enumerate() {
            *a += b * gate[f * width + i];
        }
    }
}

/// Multiply each head of the attention output by `2 * sigmoid(logit)`.
pub fn head_gate(out: &mut [f32], logits: &[f32], heads: usize, head_dim: usize) {
    for (row, g) in out.chunks_exact_mut(heads * head_dim).zip(logits.chunks_exact(heads)) {
        for h in 0..heads {
            let s = 2.0 / (1.0 + (-g[h]).exp());
            for v in &mut row[h * head_dim..(h + 1) * head_dim] {
                *v *= s;
            }
        }
    }
}

/// GELU, tanh approximation.
pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_of_ones_is_one() {
        let mut o = [0.0; 4];
        rms_row(&[1.0; 4], 0.0, &mut o);
        assert_eq!(o, [1.0; 4]);
    }

    #[test]
    fn adaln_uses_each_frames_table() {
        // two frames of one token each; frame 0 has scale 0 / shift 0, frame 1 scale 1 / shift 2
        let x = [3.0, 3.0, 3.0, 3.0];
        let (scale, shift) = ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]);
        let mut o = [0.0; 4];
        rms_adaln(&x, &scale, &shift, 2, 1, 0.0, &mut o);
        assert_eq!(o, [1.0, 1.0, 4.0, 4.0]);
    }

    #[test]
    fn addcmul_gates_per_frame() {
        let mut x = [1.0, 1.0];
        addcmul_frame(&mut x, &[2.0, 2.0], &[0.5, 0.0], 1, 1);
        assert_eq!(x, [2.0, 1.0]);
    }

    #[test]
    fn gate_of_zero_logit_is_one() {
        let mut o = [5.0, 5.0, 7.0, 7.0];
        head_gate(&mut o, &[0.0, 0.0], 2, 2);
        assert_eq!(o, [5.0, 5.0, 7.0, 7.0]);
    }

    #[test]
    fn gelu_matches_known_values() {
        assert!(gelu_tanh(0.0).abs() < 1e-7);
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-4);
    }
}
