//! Noise schedules. A model's noise levels come from one of two families: the flow ("const")
//! parametrisation, x_t = sigma * noise + (1 - sigma) * clean with a shifted time axis, and the
//! discrete epsilon parametrisation of the Stable Diffusion UNets (a table of 1000 sigmas). Each
//! scheduler name turns a family and a step count into `steps + 1` sigmas, the last being 0.

/// The shift ModelSamplingAuraFlow and SD3 apply to the unit time axis.
pub fn shift_time(shift: f64, t: f64) -> f64 {
    shift * t / (1.0 + (shift - 1.0) * t)
}

/// The table of `n` discrete sigmas, ascending: sigma(i / n) for i = 1..=n.
pub fn table(shift: f64, multiplier: f64, n: usize) -> Vec<f64> {
    let _ = multiplier; // the timestep scale does not change the sigmas
    (1..=n).map(|i| shift_time(shift, i as f64 / n as f64)).collect()
}

/// The 1000 sigmas of a discrete epsilon model: sqrt((1 - a) / a) for the cumulative product a of
/// (1 - beta), with beta linear in the square root between `start` and `end` (the "linear" schedule of
/// the Stable Diffusion releases: 0.00085 and 0.012).
pub fn eps_table(start: f64, end: f64) -> Vec<f64> {
    let mut a = 1.0f64;
    (0..1000)
        .map(|i| {
            let r = start.sqrt() + (end.sqrt() - start.sqrt()) * i as f64 / 999.0;
            a *= 1.0 - r * r;
            ((1.0 - a) / a).sqrt()
        })
        .collect()
}

/// How a model maps noise levels to its time axis.
#[derive(Clone, Debug)]
pub enum Sampling {
    Flow { shift: f64, multiplier: f64, n: usize },
    Discrete { sigmas: Vec<f64> },
}

impl Sampling {
    pub fn flow(shift: f64) -> Sampling {
        Sampling::Flow { shift, multiplier: 1.0, n: 1000 }
    }
    pub fn sd_linear() -> Sampling {
        Sampling::Discrete { sigmas: eps_table(0.00085, 0.012) }
    }
    pub fn is_flow(&self) -> bool {
        matches!(self, Sampling::Flow { .. })
    }
    /// The smallest and largest sigma of the table.
    pub fn table_ends(&self) -> (f64, f64) {
        let t = self.sigmas_table();
        (t[0], t[t.len() - 1])
    }
    fn sigmas_table(&self) -> Vec<f64> {
        match self {
            Sampling::Flow { shift, multiplier, n } => table(*shift, *multiplier, *n),
            Sampling::Discrete { sigmas } => sigmas.clone(),
        }
    }
    /// The noise level at a fraction of the way through sampling (0 is the start, noisiest; 1 the end, 0).
    pub fn percent_to_sigma(&self, p: f64) -> f64 {
        if p <= 0.0 {
            return f64::INFINITY;
        }
        if p >= 1.0 {
            return 0.0;
        }
        match self {
            Sampling::Flow { multiplier, .. } => self.sigma((1.0 - p) * multiplier),
            Sampling::Discrete { .. } => self.sigma((1.0 - p) * 999.0),
        }
    }
    /// The noise level at a (fractional) time step.
    pub fn sigma(&self, t: f64) -> f64 {
        match self {
            Sampling::Flow { shift, multiplier, .. } => shift_time(*shift, t / multiplier),
            Sampling::Discrete { sigmas } => {
                let t = t.clamp(0.0, 999.0);
                let (lo, hi) = (t.floor() as usize, t.ceil() as usize);
                let w = t - lo as f64;
                ((1.0 - w) * sigmas[lo].ln() + w * sigmas[hi].ln()).exp()
            }
        }
    }
    /// The time step of a noise level (the nearest table entry for a discrete model).
    pub fn timestep(&self, sigma: f64) -> f64 {
        match self {
            Sampling::Flow { multiplier, .. } => sigma * multiplier,
            Sampling::Discrete { sigmas } => {
                let l = sigma.ln();
                let mut best = (f64::MAX, 0usize);
                for (i, s) in sigmas.iter().enumerate() {
                    let d = (l - s.ln()).abs();
                    if d < best.0 {
                        best = (d, i);
                    }
                }
                best.1 as f64
            }
        }
    }
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect()
}

fn ln_gamma(x: f64) -> f64 {
    // Lanczos approximation (g = 7, n = 9)
    const C: [f64; 9] = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The regularised incomplete beta function I_x(a, b) (continued fraction).
fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    let cf = |a: f64, b: f64, x: f64| -> f64 {
        let tiny = 1e-300;
        let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
        let mut c = 1.0;
        let mut d = 1.0 - qab * x / qap;
        if d.abs() < tiny {
            d = tiny;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..500 {
            let m = m as f64;
            let m2 = 2.0 * m;
            let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            h *= d * c;
            let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        h
    };
    if x < (a + 1.0) / (a + b + 2.0) {
        front * cf(a, b, x) / a
    } else {
        1.0 - front * cf(b, a, 1.0 - x) / b
    }
}

/// The inverse of `betainc` in x, by bisection.
fn beta_ppf(a: f64, b: f64, p: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if betainc(a, b, mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The `steps + 1` sigmas (the last is 0) of a scheduler for a model family.
pub fn sigmas_for(s: &Sampling, name: &str, steps: usize) -> Result<Vec<f64>, String> {
    let tab = s.sigmas_table();
    let (smin, smax) = (tab[0], tab[tab.len() - 1]);
    let mut out: Vec<f64> = match name {
        "simple" => {
            let ss = tab.len() as f64 / steps as f64;
            (0..steps).map(|i| tab[tab.len() - 1 - (i as f64 * ss) as usize]).collect()
        }
        "normal" => linspace(s.timestep(smax), s.timestep(smin), steps).into_iter().map(|t| s.sigma(t)).collect(),
        "sgm_uniform" => {
            let mut v = linspace(s.timestep(smax), s.timestep(smin), steps + 1);
            v.pop();
            v.into_iter().map(|t| s.sigma(t)).collect()
        }
        "karras" => {
            let rho = 7.0f64;
            let (mn, mx) = (smin.powf(1.0 / rho), smax.powf(1.0 / rho));
            (0..steps)
                .map(|i| {
                    let r = if steps == 1 { 0.0 } else { i as f64 / (steps - 1) as f64 };
                    (mx + r * (mn - mx)).powf(rho)
                })
                .collect()
        }
        "exponential" => linspace(smax.ln(), smin.ln(), steps).into_iter().map(f64::exp).collect(),
        "beta" => {
            let (alpha, beta) = (0.6, 0.6);
            let total = (tab.len() - 1) as f64;
            let mut v = vec![];
            let mut last = -1.0f64;
            for i in 0..steps {
                let p = 1.0 - i as f64 / steps as f64;
                let t = (beta_ppf(alpha, beta, p) * total).round_ties_even();
                if t != last {
                    v.push(tab[t as usize]);
                }
                last = t;
            }
            v
        }
        other => return Err(format!("scheduler '{other}' is not implemented yet (simple, normal, sgm_uniform, karras, exponential, beta are)")),
    };
    out.push(0.0);
    Ok(out)
}

/// The sigmas for a flow model with a shift (kept for callers that have only the shift).
pub fn sigmas(name: &str, shift: f64, steps: usize) -> Result<Vec<f64>, String> {
    sigmas_for(&Sampling::flow(shift), name, steps)
}

/// For denoise < 1: the last `steps + 1` sigmas of a schedule of `steps / denoise` steps.
pub fn sigmas_for_denoise(s: &Sampling, name: &str, steps: usize, denoise: f64) -> Result<Vec<f64>, String> {
    if denoise <= 0.0 {
        return Ok(vec![]);
    }
    if denoise >= 0.9999 {
        return sigmas_for(s, name, steps);
    }
    let all = sigmas_for(s, name, (steps as f64 / denoise) as usize)?;
    Ok(all[all.len() - (steps + 1)..].to_vec())
}
