//! Rearrangements done on the host, and each model's latent format: what turns the sampler's
//! latent into the one its autoencoder reads (the reference implementation's `latent_formats.py`).

use anyhow::{ensure, Result};

use super::{Planar, Shape};

/// `ae`: `z / scale + shift`.
pub const FLUX_SCALE: f32 = 0.3611;
pub const FLUX_SHIFT: f32 = 0.1159;

/// Wan 2.1, and Qwen-Image.
pub const WAN21_MEAN: [f32; 16] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921];
pub const WAN21_STD: [f32; 16] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160];

/// `z * std + mean`, a value per channel.
pub fn denormalize(z: &mut Planar, mean: &[f32], std: &[f32]) -> Result<()> {
    ensure!(mean.len() == z.shape.c && std.len() == z.shape.c, "statistics for {} channels, a latent of {}", mean.len(), z.shape.c);
    let plane = z.shape.t * z.shape.h * z.shape.w;
    for (k, p) in z.data.chunks_exact_mut(plane).enumerate() {
        p.iter_mut().for_each(|v| *v = *v * std[k] + mean[k]);
    }
    Ok(())
}

/// Pixels `[c][t][h p][w p]` as `[c p p][t][h][w]`, a channel's number `(c * p + column) * p + row`.
pub fn patchify(x: &Planar, p: usize) -> Result<Planar> {
    if p == 1 {
        return Ok(x.clone());
    }
    let Shape { t, h, w, c } = x.shape;
    ensure!(h % p == 0 && w % p == 0, "{w}x{h} is not a multiple of {p}");
    let shape = Shape::new(t, h / p, w / p, c * p * p);
    let mut data = vec![0.0; shape.len()];
    for_patches(x.shape, shape, p, |full, folded| data[folded] = x.data[full]);
    Ok(Planar { data, shape })
}

/// The inverse of [`patchify`].
pub fn unpatchify(x: &Planar, p: usize) -> Result<Planar> {
    if p == 1 {
        return Ok(x.clone());
    }
    let Shape { t, h, w, c } = x.shape;
    ensure!(c % (p * p) == 0, "{c} channels do not unfold {p}x{p}");
    let shape = Shape::new(t, h * p, w * p, c / (p * p));
    let mut data = vec![0.0; shape.len()];
    for_patches(shape, x.shape, p, |full, folded| data[full] = x.data[folded]);
    Ok(Planar { data, shape })
}

fn for_patches(full: Shape, folded: Shape, p: usize, mut f: impl FnMut(usize, usize)) {
    for k in 0..folded.c {
        let (c, column, row) = (k / (p * p), k / p % p, k % p);
        for t in 0..full.t {
            for y in 0..folded.h {
                let a = ((c * full.t + t) * full.h + y * p + row) * full.w + column;
                let b = ((k * folded.t + t) * folded.h + y) * folded.w;
                for x in 0..folded.w {
                    f(a + x * p, b + x);
                }
            }
        }
    }
}

const BN_EPS: f32 = 1e-4;

/// FLUX.2's latent `[128][h][w]` as the decoder's `[32][2h][2w]`: the running statistics
/// undone, then channel `4c + 2 row + column` to channel `c` of that pixel of a 2 x 2 square.
pub fn flux2_unfold(z: &Planar, mean: &[f32], var: &[f32]) -> Result<Planar> {
    let s = z.shape;
    ensure!(s.c % 4 == 0 && mean.len() == s.c && var.len() == s.c, "a latent of {} channels, statistics of {}", s.c, mean.len());
    let std: Vec<f32> = var.iter().map(|v| (v + BN_EPS).sqrt()).collect();
    let mut z = z.clone();
    denormalize(&mut z, mean, &std)?;
    let out = Shape::new(s.t, 2 * s.h, 2 * s.w, s.c / 4);
    let mut data = vec![0.0; out.len()];
    flux2_places(out, s, |small, folded| data[small] = z.data[folded]);
    Ok(Planar { data, shape: out })
}

/// The inverse of [`flux2_unfold`].
pub fn flux2_fold(x: &Planar, mean: &[f32], var: &[f32]) -> Result<Planar> {
    let s = x.shape;
    ensure!(s.h % 2 == 0 && s.w % 2 == 0 && mean.len() == 4 * s.c && var.len() == 4 * s.c, "a latent of {s:?}, statistics of {}", mean.len());
    let out = Shape::new(s.t, s.h / 2, s.w / 2, 4 * s.c);
    let mut data = vec![0.0; out.len()];
    flux2_places(s, out, |small, folded| data[folded] = x.data[small]);
    let plane = out.t * out.h * out.w;
    for (k, p) in data.chunks_exact_mut(plane).enumerate() {
        let inv = 1.0 / (var[k] + BN_EPS).sqrt();
        p.iter_mut().for_each(|v| *v = (*v - mean[k]) * inv);
    }
    Ok(Planar { data, shape: out })
}

fn flux2_places(small: Shape, folded: Shape, mut f: impl FnMut(usize, usize)) {
    for k in 0..folded.c {
        let (c, row, column) = (k / 4, k / 2 % 2, k % 2);
        for t in 0..folded.t {
            for y in 0..folded.h {
                for x in 0..folded.w {
                    let a = ((c * small.t + t) * small.h + 2 * y + row) * small.w + 2 * x + column;
                    let b = ((k * folded.t + t) * folded.h + y) * folded.w + x;
                    f(a, b);
                }
            }
        }
    }
}
