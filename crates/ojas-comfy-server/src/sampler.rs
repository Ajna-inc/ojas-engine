//! The sampling loops: Euler, Euler ancestral, Heun, DPM++ 2M and RES multistep, over a
//! `denoise(x, sigma) -> denoised` function. Written from the published algorithms (the
//! k-diffusion family of samplers and the RES exponential integrator) and checked in
//! `tests/samplers.rs` against trajectories recorded from a stock install on a toy denoiser.

use anyhow::{bail, Result};

pub const SAMPLERS: &[&str] = &["euler", "euler_ancestral", "heun", "dpmpp_2m", "dpmpp_2m_sde", "res_multistep", "uni_pc", "uni_pc_bh2", "lcm", "gradient_estimation", "er_sde"];

/// What the loop needs from the model and the noise.
pub struct Run<'a> {
    /// The denoised estimate for `x` at noise level `sigma`.
    pub denoise: &'a mut dyn FnMut(&[f32], f32) -> Result<Vec<f32>>,
    /// Fresh noise of `n` values (ancestral samplers).
    pub noise: &'a mut dyn FnMut(usize) -> Vec<f32>,
    /// After each step: (step done, steps, x, denoised).
    pub step_done: &'a mut dyn FnMut(usize, usize, &[f32], &[f32]),
    /// True for the flow ("const") parametrisation, whose ancestral step differs.
    pub flow: bool,
    /// The noise level a flow model's first sigma of 1 is moved to by the samplers that cannot start at it
    /// (the model's sigma at 0.01 percent of the way through).
    pub first_sigma: f32,
}

fn to_d(x: &[f32], s: f32, den: &[f32]) -> Vec<f32> {
    x.iter().zip(den).map(|(x, d)| (x - d) / s).collect()
}

/// Splits a step into a deterministic part down to `sigma_down` and noise `sigma_up`.
fn ancestral_step(from: f32, to: f32, eta: f32) -> (f32, f32) {
    if eta == 0.0 {
        return (to, 0.0);
    }
    let up = to.min(eta * (to * to * (from * from - to * to) / (from * from)).sqrt());
    let down = (to * to - up * up).sqrt();
    (down, up)
}

pub fn sample(name: &str, x: &mut Vec<f32>, sigmas: &[f32], run: &mut Run) -> Result<()> {
    let n = sigmas.len().saturating_sub(1);
    match name {
        "euler" => {
            for i in 0..n {
                let (s, sn) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, s)?;
                let d = to_d(x, s, &den);
                for (xv, dv) in x.iter_mut().zip(&d) {
                    *xv += dv * (sn - s);
                }
                (run.step_done)(i + 1, n, x, &den);
            }
        }
        "euler_ancestral" => {
            let eta = 1.0f32;
            for i in 0..n {
                let (s, sn) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, s)?;
                if run.flow {
                    // the rectified-flow form: step to sigma_down, then renoise with the matching scale
                    if sn == 0.0 {
                        x.copy_from_slice(&den);
                    } else {
                        let ratio = 1.0 + (sn / s - 1.0) * eta;
                        let down = sn * ratio;
                        let (a_next, a_down) = (1.0 - sn, 1.0 - down);
                        let renoise = (sn * sn - down * down * a_next * a_next / (a_down * a_down)).max(0.0).sqrt();
                        let dr = down / s;
                        let nz = (run.noise)(x.len());
                        for k in 0..x.len() {
                            let v = dr * x[k] + (1.0 - dr) * den[k];
                            x[k] = (a_next / a_down) * v + nz[k] * renoise;
                        }
                    }
                } else {
                    let (down, up) = ancestral_step(s, sn, eta);
                    let d = to_d(x, s, &den);
                    for (xv, dv) in x.iter_mut().zip(&d) {
                        *xv += dv * (down - s);
                    }
                    if sn > 0.0 {
                        let nz = (run.noise)(x.len());
                        for (xv, z) in x.iter_mut().zip(&nz) {
                            *xv += z * up;
                        }
                    }
                }
                (run.step_done)(i + 1, n, x, &den);
            }
        }
        "heun" => {
            for i in 0..n {
                let (s, sn) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, s)?;
                let d = to_d(x, s, &den);
                let dt = sn - s;
                if sn == 0.0 {
                    for (xv, dv) in x.iter_mut().zip(&d) {
                        *xv += dv * dt;
                    }
                } else {
                    let x2: Vec<f32> = x.iter().zip(&d).map(|(x, d)| x + d * dt).collect();
                    let den2 = (run.denoise)(&x2, sn)?;
                    let d2 = to_d(&x2, sn, &den2);
                    for k in 0..x.len() {
                        x[k] += (d[k] + d2[k]) / 2.0 * dt;
                    }
                }
                (run.step_done)(i + 1, n, x, &den);
            }
        }
        "dpmpp_2m" => {
            let mut old: Option<Vec<f32>> = None;
            for i in 0..n {
                let (s, sn) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, s)?;
                if sn == 0.0 {
                    x.copy_from_slice(&den);
                } else {
                    let (t, tn) = (-s.ln(), -sn.ln());
                    let h = tn - t;
                    let ratio = (-tn).exp() / (-t).exp();
                    let c = -(-h).exp_m1();
                    match &old {
                        None => {
                            for k in 0..x.len() {
                                x[k] = ratio * x[k] + c * den[k];
                            }
                        }
                        Some(o) => {
                            let h_last = t - (-sigmas[i - 1].ln());
                            let r = h_last / h;
                            for k in 0..x.len() {
                                let dd = (1.0 + 1.0 / (2.0 * r)) * den[k] - (1.0 / (2.0 * r)) * o[k];
                                x[k] = ratio * x[k] + c * dd;
                            }
                        }
                    }
                }
                (run.step_done)(i + 1, n, x, &den);
                old = Some(den);
            }
        }
        // DPM-Solver++(2M) with the stochastic (SDE) step, eta 1, midpoint correction. The noise is drawn
        // from one stream per run (the stock sampler uses a Brownian tree, so a run is not seed-identical).
        "dpmpp_2m_sde" => {
            let eta = 1.0f32;
            let mut old: Option<Vec<f32>> = None;
            let mut h_last = 0f32;
            // a flow model's x = (1 - s) * x0 + s * noise is the variance-exploding form at s / (1 - s),
            // scaled by (1 - s): the same steps are taken on y = x / (1 - s)
            let to_ve = |s: f32| s / (1.0 - s);
            for i in 0..n {
                let (sf, snf) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, sf)?;
                if snf == 0.0 {
                    x.copy_from_slice(&den);
                } else {
                    let (s, sn, scale_in, scale_out) = if run.flow { (to_ve(sf), to_ve(snf), 1.0 - sf, 1.0 - snf) } else { (sf, snf, 1.0, 1.0) };
                    let (t, tn) = (-s.ln(), -sn.ln());
                    let h = tn - t;
                    let eta_h = eta * h;
                    let a = sn / s * (-eta_h).exp();
                    let c = -(-h - eta_h).exp_m1();
                    for k in 0..x.len() {
                        let y = x[k] / scale_in;
                        let mut y = a * y + c * den[k];
                        if let Some(o) = &old {
                            y += 0.5 * c * (h / h_last) * (den[k] - o[k]);
                        }
                        x[k] = y * scale_out;
                    }
                    let nz = (run.noise)(x.len());
                    let amp = sn * (-(-2.0 * eta_h).exp_m1()).sqrt() * scale_out;
                    for k in 0..x.len() {
                        x[k] += nz[k] * amp;
                    }
                    h_last = h;
                }
                (run.step_done)(i + 1, n, x, &den);
                old = Some(den);
            }
        }
        // UniPC (multistep, data prediction, order 3, a corrector after every step but the last), in the
        // variance-preserving form: for the sigma-scaled models x_vp = x / sqrt(1 + s^2), for the flow models x itself.
        "uni_pc" | "uni_pc_bh2" => {
            let bh2 = name == "uni_pc_bh2";
            let mut ts: Vec<f32> = sigmas.to_vec();
            if ts[n] == 0.0 {
                ts[n] = 1e-3;
            }
            let order = 3usize.min(n);
            // the sigmas are read as variance-exploding noise levels whatever the model's own form (a flow
            // model's too): x = x_vp * sqrt(1 + s^2), alpha = 1 / sqrt(1 + s^2), sigma = s * alpha, lambda = -ln s.
            // The coefficients are computed in double precision.
            let vp = |s: f32| 1.0 / (1.0 + s * s).sqrt();
            let alpha = |s: f32| 1.0 / (1.0 + s as f64 * s as f64).sqrt();
            let sigma = |s: f32| s as f64 * alpha(s);
            let lam = |s: f32| -(s as f64).ln();
            let mut xv: Vec<f32> = x.iter().map(|v| v * vp(ts[0])).collect();
            let mut model = |xv: &[f32], s: f32, run: &mut Run| -> Result<Vec<f32>> {
                let xs: Vec<f32> = xv.iter().map(|v| v / vp(s)).collect();
                (run.denoise)(&xs, s)
            };
            let mut models: Vec<Vec<f32>> = vec![model(&xv, ts[0], run)?];
            let mut times: Vec<f32> = vec![ts[0]];
            // one update from the last entry of the lists to time `t`; returns the new x and the model at it
            let update = |xv: &[f32], models: &[Vec<f32>], times: &[f32], t: f32, order: usize, corrector: bool, run: &mut Run, model: &mut dyn FnMut(&[f32], f32, &mut Run) -> Result<Vec<f32>>| -> Result<(Vec<f32>, Option<Vec<f32>>)> {
                let m0 = models.last().unwrap();
                let s0 = *times.last().unwrap();
                let (l0, lt) = (lam(s0), lam(t));
                let h = lt - l0;
                let (alpha_t, sig_t, sig_0) = (alpha(t), sigma(t), sigma(s0));
                let mut rks: Vec<f64> = vec![];
                let mut d1s: Vec<Vec<f32>> = vec![];
                for i in 1..order {
                    let si = times[times.len() - 1 - i];
                    let rk = (lam(si) - l0) / h;
                    rks.push(rk);
                    let mi = &models[models.len() - 1 - i];
                    d1s.push(mi.iter().zip(m0).map(|(a, b)| (a - b) / rk as f32).collect());
                }
                rks.push(1.0);
                let hh = -h;
                let h_phi_1 = hh.exp_m1();
                let mut h_phi_k = h_phi_1 / hh - 1.0;
                let mut fact = 1.0f64;
                let b_h = if bh2 { hh.exp_m1() } else { hh };
                let (mut r, mut bv) = (vec![], vec![]);
                for i in 1..=order {
                    r.push(rks.iter().map(|v| v.powi(i as i32 - 1)).collect::<Vec<f64>>());
                    bv.push(h_phi_k * fact / b_h);
                    fact *= (i + 1) as f64;
                    h_phi_k = h_phi_k / hh - 1.0 / fact;
                }
                let (c_x, c_m) = ((sig_t / sig_0) as f32, (alpha_t * h_phi_1) as f32);
                let base: Vec<f32> = xv.iter().zip(m0).map(|(x, m)| c_x * x - c_m * m).collect();
                let ab = (alpha_t * b_h) as f32;
                let combine = |rho: &[f64], extra: Option<(&[f32], f64)>| -> Vec<f32> {
                    (0..base.len())
                        .map(|k| {
                            let mut res = 0.0f32;
                            for (j, d) in d1s.iter().enumerate() {
                                res += rho[j] as f32 * d[k];
                            }
                            if let Some((mt, rl)) = extra {
                                res += rl as f32 * (mt[k] - m0[k]);
                            }
                            base[k] - ab * res
                        })
                        .collect()
                };
                let pred = if d1s.is_empty() {
                    base.clone()
                } else if order == 2 {
                    combine(&[0.5], None)
                } else {
                    let m = order - 1;
                    let a: Vec<Vec<f64>> = (0..m).map(|i| r[i][..m].to_vec()).collect();
                    combine(&solve(a, bv[..m].to_vec()), None)
                };
                if !corrector {
                    return Ok((pred, None));
                }
                let mt = model(&pred, t, run)?;
                let rho_c = if order == 1 { vec![0.5] } else { solve(r.clone(), bv.clone()) };
                let out = combine(&rho_c[..order - 1], Some((&mt, rho_c[order - 1])));
                Ok((out, Some(mt)))
            };
            for step in 1..order {
                let (nx, mx) = update(&xv, &models, &times, ts[step], step, true, run, &mut model)?;
                xv = nx;
                let mx = match mx {
                    Some(m) => m,
                    None => model(&xv, ts[step], run)?,
                };
                models.push(mx);
                times.push(ts[step]);
                (run.step_done)(step, n, &xv.iter().map(|v| v / vp(ts[step])).collect::<Vec<f32>>(), &models[step]);
            }
            for step in order..=n {
                let so = order.min(n + 1 - step);
                let (nx, mx) = update(&xv, &models, &times, ts[step], so, step != n, run, &mut model)?;
                xv = nx;
                models.remove(0);
                times.remove(0);
                times.push(ts[step]);
                if step < n {
                    let mx = match mx {
                        Some(m) => m,
                        None => model(&xv, ts[step], run)?,
                    };
                    models.push(mx);
                } else {
                    models.push(models.last().unwrap().clone());
                }
                let xs: Vec<f32> = xv.iter().map(|v| v / vp(ts[step])).collect();
                (run.step_done)(step, n, &xs, models.last().unwrap());
            }
            for (o, v) in x.iter_mut().zip(&xv) {
                *o = v / vp(ts[n]);
            }
        }
        // gradient estimation: Euler with the slope blended with the previous one (gamma 2)
        "gradient_estimation" => {
            let gamma = 2.0f32;
            let mut old: Option<Vec<f32>> = None;
            for i in 0..n {
                let (s, sn) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, s)?;
                let d = to_d(x, s, &den);
                for k in 0..x.len() {
                    let slope = match &old {
                        Some(o) => gamma * d[k] + (1.0 - gamma) * o[k],
                        None => d[k],
                    };
                    x[k] += slope * (sn - s);
                }
                // the last step lands on the denoised value
                if sn == 0.0 {
                    x.copy_from_slice(&den);
                }
                (run.step_done)(i + 1, n, x, &den);
                old = Some(d);
            }
        }
        // Extended reverse-time SDE solver (up to 3 stages), after Cui et al.; the noise scaler is the usual
        // x * (exp(x^0.3) + 10). In lambda = sigma / alpha, with alpha 1 for sigma-scaled models and 1 - sigma for flow.
        "er_sde" => {
            let mut sg: Vec<f64> = sigmas.iter().map(|v| *v as f64).collect();
            if run.flow && sg[0] >= 1.0 {
                sg[0] = run.first_sigma as f64;
            }
            let lam: Vec<f64> = sg.iter().map(|&s| if run.flow { s / (1.0 - s) } else { s }).collect();
            let scaler = |v: f64| v * ((v.powf(0.3)).exp() + 10.0);
            let points = 200usize;
            let mut old: Option<Vec<f32>> = None;
            let mut old_d: Option<Vec<f32>> = None;
            for i in 0..n {
                let den = (run.denoise)(x, sigmas[i])?;
                let stage = 3usize.min(i + 1);
                if sigmas[i + 1] == 0.0 {
                    x.copy_from_slice(&den);
                } else {
                    let (ls, lt) = (lam[i], lam[i + 1]);
                    let (a_s, a_t) = if run.flow { (1.0 - sg[i], 1.0 - sg[i + 1]) } else { (1.0, 1.0) };
                    let r_alpha = a_t / a_s;
                    let r = scaler(lt) / scaler(ls);
                    let (c1, c2) = ((r_alpha * r) as f32, (a_t * (1.0 - r)) as f32);
                    for k in 0..x.len() {
                        x[k] = c1 * x[k] + c2 * den[k];
                    }
                    let mut new_d: Option<Vec<f32>> = None;
                    if stage >= 2 {
                        let dt = lt - ls;
                        let step = -dt / points as f64;
                        let (mut s1, mut s2) = (0.0, 0.0);
                        for p in 0..points {
                            let pos = lt + p as f64 * step;
                            let sc = scaler(pos);
                            s1 += 1.0 / sc;
                            s2 += (pos - ls) / sc;
                        }
                        let (s1, s2) = (s1 * step, s2 * step);
                        let o = old.as_ref().unwrap();
                        let inv = 1.0 / (ls - lam[i - 1]);
                        let dd: Vec<f32> = (0..x.len()).map(|k| ((den[k] - o[k]) as f64 * inv) as f32).collect();
                        let c = (a_t * (dt + s1 * scaler(lt))) as f32;
                        for k in 0..x.len() {
                            x[k] += c * dd[k];
                        }
                        if stage >= 3 {
                            let od = old_d.as_ref().unwrap();
                            let inv = 1.0 / ((ls - lam[i - 2]) / 2.0);
                            let c = (a_t * (dt * dt / 2.0 + s2 * scaler(lt))) as f32;
                            for k in 0..x.len() {
                                x[k] += c * ((dd[k] - od[k]) as f64 * inv) as f32;
                            }
                        }
                        new_d = Some(dd);
                    }
                    let v = lt * lt - ls * ls * r * r;
                    let amp = (a_t * if v > 0.0 { v.sqrt() } else { 0.0 }) as f32;
                    let nz = (run.noise)(x.len());
                    for k in 0..x.len() {
                        x[k] += nz[k] * amp;
                    }
                    if new_d.is_some() {
                        old_d = new_d;
                    }
                }
                (run.step_done)(i + 1, n, x, &den);
                old = Some(den);
            }
        }
        // latent consistency: jump to the denoised value, then noise it to the next level
        "lcm" => {
            for i in 0..n {
                let (s, sn) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, s)?;
                x.copy_from_slice(&den);
                if sn > 0.0 {
                    let nz = (run.noise)(x.len());
                    for k in 0..x.len() {
                        x[k] = if run.flow { sn * nz[k] + (1.0 - sn) * den[k] } else { den[k] + nz[k] * sn };
                    }
                }
                (run.step_done)(i + 1, n, x, &den);
            }
        }
        "res_multistep" => {
            let phi1 = |t: f32| t.exp_m1() / t;
            let phi2 = |t: f32| (phi1(t) - 1.0) / t;
            let mut old: Option<Vec<f32>> = None;
            for i in 0..n {
                let (s, sn) = (sigmas[i], sigmas[i + 1]);
                let den = (run.denoise)(x, s)?;
                if sn == 0.0 || old.is_none() {
                    let d = to_d(x, s, &den);
                    for (xv, dv) in x.iter_mut().zip(&d) {
                        *xv += dv * (sn - s);
                    }
                } else {
                    let (t, tn, tp) = (-s.ln(), -sn.ln(), -sigmas[i - 1].ln());
                    let h = tn - t;
                    let c2 = (tp - t) / h;
                    let (p1, p2) = (phi1(-h), phi2(-h));
                    let nan0 = |v: f32| if v.is_nan() { 0.0 } else { v };
                    let b1 = nan0(p1 - p2 / c2);
                    let b2 = nan0(p2 / c2);
                    let ratio = (-tn).exp() / (-t).exp();
                    let o = old.as_ref().unwrap();
                    for k in 0..x.len() {
                        x[k] = ratio * x[k] + h * (b1 * den[k] + b2 * o[k]);
                    }
                }
                (run.step_done)(i + 1, n, x, &den);
                old = Some(den);
            }
        }
        other => bail!("sampler '{other}' is not implemented in the standalone server yet ({} are)", SAMPLERS.join(", ")),
    }
    Ok(())
}

/// Solves the small dense system `a * x = b` (Gaussian elimination with partial pivoting).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0f64; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    x
}
