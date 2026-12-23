//! The noise schedule SD 1.5 and SDXL were trained on, and the levels a sampler steps through.

/// The noise level of each of the 1000 training steps.
pub struct Schedule {
    sigmas: Vec<f32>,
}

impl Default for Schedule {
    fn default() -> Self {
        // the square roots of the betas are evenly spaced
        let (from, to) = (0.00085f64.sqrt(), 0.012f64.sqrt());
        let mut kept = 1.0;
        let sigmas = (0..1000)
            .map(|i| {
                kept *= 1.0 - (from + (to - from) * i as f64 / 999.0).powi(2);
                ((1.0 - kept) / kept).sqrt() as f32
            })
            .collect();
        Schedule { sigmas }
    }
}

impl Schedule {
    pub fn min(&self) -> f32 {
        self.sigmas[0]
    }

    pub fn max(&self) -> f32 {
        self.sigmas[self.sigmas.len() - 1]
    }

    /// The training step, fraction included, whose noise level is `sigma`: straight lines
    /// between the logarithms.
    pub fn step(&self, sigma: f32) -> f32 {
        let last = self.sigmas.len() - 1;
        let above = self.sigmas.partition_point(|&s| s < sigma).clamp(1, last);
        let (a, b) = (self.sigmas[above - 1].ln(), self.sigmas[above].ln());
        let part = ((sigma.ln() - a) / (b - a)).clamp(0.0, 1.0);
        (above - 1) as f32 + part
    }

    /// What the latent is multiplied by before the model sees it.
    pub fn scale(sigma: f32) -> f32 {
        1.0 / (sigma * sigma + 1.0).sqrt()
    }

    /// `count` levels evenly spaced over the training steps from the last to the first, then 0.
    pub fn normal(&self, count: usize) -> Vec<f32> {
        let last = (self.sigmas.len() - 1) as f32;
        let mut out: Vec<f32> = (0..count).map(|i| self.sigma(last * (1.0 - i as f32 / (count.max(2) - 1) as f32))).collect();
        out.push(0.0);
        out
    }

    pub fn sigma(&self, step: f32) -> f32 {
        let step = step.clamp(0.0, (self.sigmas.len() - 1) as f32);
        let (low, part) = (step.floor() as usize, step.fract());
        let high = (low + 1).min(self.sigmas.len() - 1);
        ((1.0 - part) * self.sigmas[low].ln() + part * self.sigmas[high].ln()).exp()
    }
}

/// Karras' levels (arXiv 2206.00364, equation 5, rho 7) from `max` to `min`, then 0.
pub fn karras(count: usize, min: f32, max: f32) -> Vec<f32> {
    let (a, b) = (max.powf(1.0 / 7.0), min.powf(1.0 / 7.0));
    let mut out: Vec<f32> = (0..count).map(|i| (a + (b - a) * i as f32 / (count.max(2) - 1) as f32).powi(7)).collect();
    out.push(0.0);
    out
}

/// DPM-Solver++(2M) (arXiv 2211.01095, algorithm 2) over noise levels: `x` is at `sigma` with
/// the clean picture estimated as `clean`.
#[derive(Default)]
pub struct Multistep {
    /// the estimate before and its level
    last: Option<(Vec<f32>, f32)>,
}

impl Multistep {
    /// Take `x` from level `sigma` to `next`.
    pub fn step(&mut self, x: &mut [f32], clean: Vec<f32>, sigma: f32, next: f32) {
        if next == 0.0 {
            x.copy_from_slice(&clean);
        } else {
            let h = (sigma / next).ln();
            let (keep, take) = (next / sigma, -(-h).exp_m1());
            // the line through the last two estimates, read half a step ahead
            let ahead = self.last.as_ref().map(|(old, at)| (old, h / (2.0 * (at / sigma).ln())));
            for (i, v) in x.iter_mut().enumerate() {
                let d = ahead.map_or(clean[i], |(old, r)| clean[i] + r * (clean[i] - old[i]));
                *v = keep * *v + take * d;
            }
        }
        self.last = Some((clean, sigma));
    }
}

/// Euler's step from `sigma` to `next`.
pub fn euler(x: &mut [f32], clean: &[f32], sigma: f32, next: f32) {
    x.iter_mut().zip(clean).for_each(|(v, c)| *v += (*v - c) / sigma * (next - sigma));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_samplers_find_a_gaussian() {
        // data of deviation s: the best estimate is x s^2 / (s^2 + sigma^2), and the exact path
        // keeps x / sqrt(s^2 + sigma^2)
        let (s, start) = (0.5f32, 14.6f32);
        let error = |steps: usize, multi: bool| {
            let sigmas = karras(steps, 0.03, start);
            let (mut x, mut m) = (vec![start], Multistep::default());
            for w in sigmas.windows(2).take(steps - 1) {
                let clean = vec![x[0] * s * s / (s * s + w[0] * w[0])];
                if multi { m.step(&mut x, clean, w[0], w[1]) } else { euler(&mut x, &clean, w[0], w[1]) }
            }
            (x[0] - start * ((s * s + 0.03 * 0.03) / (s * s + start * start)).sqrt()).abs()
        };
        assert!(error(40, true) < 2e-3 && error(40, true) < error(40, false) / 5.0, "{} {}", error(40, true), error(40, false));
        // of second order: half the step, a quarter of the error
        assert!(error(80, true) < error(40, true) / 3.0);
    }

    #[test]
    fn steps_and_levels_agree() {
        let s = Schedule::default();
        // the published range of the models
        assert!((s.min() - 0.0292).abs() < 1e-4 && (s.max() - 14.6146).abs() < 1e-3, "{} {}", s.min(), s.max());
        for step in [0.0, 1.25, 500.5, 999.0] {
            assert!((s.step(s.sigma(step)) - step).abs() < 0.01, "{step}: {}", s.step(s.sigma(step)));
        }
        let k = karras(20, s.min(), s.max());
        assert!(k.len() == 21 && k[20] == 0.0 && k.windows(2).all(|w| w[0] > w[1]));
    }
}
