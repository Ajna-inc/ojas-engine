//! Rearrangements done on the host, and each model's latent format: what turns the sampler's
//! latent into the one its autoencoder reads (the reference implementation's `latent_formats.py`).

use anyhow::{ensure, Result};

use super::{Planar, Shape};

/// `ae`: `z / scale + shift`.
pub const FLUX_SCALE: f32 = 0.3611;
pub const FLUX_SHIFT: f32 = 0.1159;

/// The autoencoders of SD 1.5 and SDXL: `z / scale`.
pub const SD15_SCALE: f32 = 0.18215;
pub const SDXL_SCALE: f32 = 0.13025;

/// Wan 2.1, and Qwen-Image.
pub const WAN21_MEAN: [f32; 16] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921];
pub const WAN21_STD: [f32; 16] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160];

/// Wan 2.2's 48-channel autoencoder (the 5B model).
pub const WAN22_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];
pub const WAN22_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// `(z - mean) / std`, the sampler's latent from the autoencoder's: [`denormalize`] undone.
pub fn normalize(z: &mut Planar, mean: &[f32], std: &[f32]) -> Result<()> {
    ensure!(mean.len() == z.shape.c && std.len() == z.shape.c, "statistics for {} channels, a latent of {}", mean.len(), z.shape.c);
    let plane = z.shape.t * z.shape.h * z.shape.w;
    for (k, p) in z.data.chunks_exact_mut(plane).enumerate() {
        p.iter_mut().for_each(|v| *v = (*v - mean[k]) / std[k]);
    }
    Ok(())
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizing_undoes_denormalizing() {
        let shape = Shape::new(1, 1, 2, 48);
        let x = Planar::new((0..96).map(|i| i as f32 / 48.0 - 1.0).collect(), shape).unwrap();
        let mut z = x.clone();
        denormalize(&mut z, &WAN22_MEAN, &WAN22_STD).unwrap();
        assert!((z.data[2] - (x.data[2] * 1.0364 - 0.0052)).abs() < 1e-6, "a channel's own statistics");
        normalize(&mut z, &WAN22_MEAN, &WAN22_STD).unwrap();
        assert!(x.data.iter().zip(&z.data).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
