//! The distilled two-stage sampler: ancestral Euler steps for rectified flow over a fixed
//! sigma list, on the video and audio latents together.

/// Stage 1 (half resolution) from pure noise.
pub const STAGE1_SIGMAS: [f32; 9] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0];
/// Stage 2 (after the latent upscaler).
pub const STAGE2_SIGMAS: [f32; 4] = [0.85, 0.7250, 0.4219, 0.0];

/// Seeded standard-normal noise (SplitMix64 + Box-Muller). Not the reference framework's
/// stream: a seed gives a different, equally distributed picture.
pub struct Noise {
    state: u64,
    spare: Option<f32>,
}

impl Noise {
    pub fn new(seed: u64) -> Self {
        Noise { state: seed, spare: None }
    }

    /// A value in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn next(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let a = std::f64::consts::TAU * self.uniform();
        self.spare = Some((r * a.sin()) as f32);
        (r * a.cos()) as f32
    }

    pub fn fill(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }

    /// `n` values from streams of their own, one per block of a fixed size, drawn on all
    /// cores: for the pixel noise, hundreds of millions of values. The result depends on the
    /// seed alone, not on the number of cores.
    pub fn fill_wide(&mut self, n: usize) -> Vec<f32> {
        const BLOCK: usize = 1 << 16;
        let mut seed = || (self.uniform() * (1u64 << 53) as f64) as u64;
        let seeds: Vec<u64> = (0..n.div_ceil(BLOCK)).map(|_| seed()).collect();
        let mut out = vec![0.0f32; n];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let share = seeds.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (part, seeds) in out.chunks_mut(share * BLOCK).zip(seeds.chunks(share)) {
                s.spawn(move || {
                    for (block, &seed) in part.chunks_mut(BLOCK).zip(seeds) {
                        let mut noise = Noise::new(seed);
                        block.iter_mut().for_each(|v| *v = noise.next());
                    }
                });
            }
        });
        out
    }
}

/// The starting point of a stage: `sigma · noise + (1 - sigma) · latent`.
pub fn renoise(latent: &[f32], sigma: f32, noise: &mut Noise) -> Vec<f32> {
    latent.iter().map(|&x| sigma * noise.next() + (1.0 - sigma) * x).collect()
}

/// One ancestral step of one stream, from `sigma` to `next`, given the predicted velocity.
pub fn euler_ancestral(x: &mut [f32], velocity: &[f32], sigma: f32, next: f32, noise: &mut Noise) {
    if next == 0.0 {
        x.iter_mut().zip(velocity).for_each(|(x, v)| *x -= sigma * v);
        return;
    }
    let down = next * (next / sigma);
    let (alpha_next, alpha_down) = (1.0 - next, 1.0 - down);
    let up = (next * next - down * down * alpha_next * alpha_next / (alpha_down * alpha_down)).max(0.0).sqrt();
    let ratio = down / sigma;
    let rescale = alpha_next / alpha_down;
    for (x, v) in x.iter_mut().zip(velocity) {
        let denoised = *x - sigma * v;
        *x = rescale * (ratio * *x + (1.0 - ratio) * denoised) + noise.next() * up;
    }
}

/// Run every step of `sigmas`. `model(video, audio, sigma)` returns both velocities.
pub fn sample<E>(
    video: &mut [f32],
    audio: &mut [f32],
    sigmas: &[f32],
    noise: &mut Noise,
    mut model: impl FnMut(&[f32], &[f32], f32) -> Result<(Vec<f32>, Vec<f32>), E>,
) -> Result<(), E> {
    for s in sigmas.windows(2) {
        let (v, a) = model(video, audio, s[0])?;
        euler_ancestral(video, &v, s[0], s[1], noise);
        euler_ancestral(audio, &a, s[0], s[1], noise);
    }
    Ok(())
}

/// Sampler space to the autoencoder's: `x · std + mean`, `x` holding `[channels, rest]`.
pub fn unnormalize(x: &mut [f32], mean: &[f32], std: &[f32]) {
    let each = x.len() / mean.len();
    for (c, plane) in x.chunks_exact_mut(each).enumerate() {
        plane.iter_mut().for_each(|v| *v = *v * std[c] + mean[c]);
    }
}

pub fn normalize(x: &mut [f32], mean: &[f32], std: &[f32]) {
    let each = x.len() / mean.len();
    for (c, plane) in x.chunks_exact_mut(each).enumerate() {
        plane.iter_mut().for_each(|v| *v = (*v - mean[c]) / std[c]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the exact velocity of a single target, every step keeps the target recoverable
    /// and the last one lands on it.
    #[test]
    fn a_perfect_model_reaches_the_target() {
        let target = [0.5f32, -1.0, 2.0, 0.0];
        let mut noise = Noise::new(7);
        let (mut v, mut a) = (noise.fill(4), noise.fill(4));
        sample::<()>(&mut v, &mut a, &STAGE1_SIGMAS, &mut noise, |v, a, s| {
            let vel = |x: &[f32]| x.iter().zip(&target).map(|(x, t)| (x - t) / s).collect();
            Ok((vel(v), vel(a)))
        })
        .unwrap();
        for (x, t) in v.iter().chain(&a).zip(target.iter().chain(&target)) {
            assert!((x - t).abs() < 1e-5, "{x} {t}");
        }
    }

    #[test]
    fn noise_is_standard_normal_and_repeatable() {
        let a = Noise::new(1).fill(100_000);
        assert_eq!(a, Noise::new(1).fill(100_000));
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        let var = a.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / a.len() as f32;
        assert!(mean.abs() < 0.02 && (var - 1.0).abs() < 0.02, "{mean} {var}");
    }

    #[test]
    fn wide_noise_is_standard_normal_and_repeatable() {
        let a = Noise::new(3).fill_wide(200_000);
        assert_eq!(a, Noise::new(3).fill_wide(200_000));
        assert_ne!(a[..1000], a[65536..66536]);
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        let var = a.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / a.len() as f32;
        assert!(mean.abs() < 0.02 && (var - 1.0).abs() < 0.02, "{mean} {var}");
    }

    #[test]
    fn statistics_round_trip_per_channel() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        unnormalize(&mut x, &[10.0, 20.0], &[2.0, 4.0]);
        assert_eq!(x, [12.0, 14.0, 32.0, 36.0]);
        normalize(&mut x, &[10.0, 20.0], &[2.0, 4.0]);
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
    }
}
