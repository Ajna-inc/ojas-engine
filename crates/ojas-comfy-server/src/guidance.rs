//! How the outputs of a model for several conditionings are combined into one: classifier-free
//! guidance, its dual form and the CFGNorm rescaling. Every function works on the model output `o`
//! (the noise-space prediction, `denoised = x - o * sigma`) of one batch item laid out `[channels][rest]`.
//! The forms were found by running a stock install on a toy model and fitting them
//! (`tools/record_guidance.py`, checked in `tests/guidance.rs`).

/// CFGNorm: `(strength, pre_cfg)`.
pub type Norm = (f32, bool);

fn channel_norms(v: &[f32], chans: usize) -> Vec<f32> {
    let rest = v.len() / chans;
    (0..rest).map(|p| (0..chans).map(|c| v[c * rest + p] * v[c * rest + p]).sum::<f32>().sqrt()).collect()
}

/// `u + (c - u) * cfg`, then CFGNorm if set.
///
/// * after the combination (`pre_cfg` false): in the denoised space, the guided result is scaled
///   so that its norm over the channels is `strength` times the norm of the conditional
///   prediction's denoised value (no clamp: a strength above 1 scales up);
/// * before (`pre_cfg` true): in the noise space, the guided prediction is scaled by
///   `1 + (k - 1) * strength` with `k` the ratio of the conditional prediction's channel norm to its own.
pub fn guide(c: &[f32], u: &[f32], cfg: f32, norm: Option<Norm>, x: &[f32], sigma: f32, chans: usize) -> Vec<f32> {
    let mut g: Vec<f32> = c.iter().zip(u).map(|(c, u)| u + (c - u) * cfg).collect();
    let Some((strength, pre)) = norm else { return g };
    let rest = g.len() / chans;
    if pre {
        let (nc, ng) = (channel_norms(c, chans), channel_norms(&g, chans));
        for p in 0..rest {
            let k = if ng[p] > 0.0 { nc[p] / ng[p] } else { 1.0 };
            let f = 1.0 + (k - 1.0) * strength;
            for ch in 0..chans {
                g[ch * rest + p] *= f;
            }
        }
    } else {
        let den = |o: &[f32]| -> Vec<f32> { o.iter().zip(x).map(|(o, x)| x - o * sigma).collect() };
        let (dc, dg) = (den(c), den(&g));
        let (nc, ng) = (channel_norms(&dc, chans), channel_norms(&dg, chans));
        for p in 0..rest {
            let s = if ng[p] > 0.0 { strength * nc[p] / ng[p] } else { 1.0 };
            for ch in 0..chans {
                let k = ch * rest + p;
                g[k] = (x[k] - dg[k] * s) / sigma;
            }
        }
    }
    g
}

/// DualCFGGuider over the outputs for `cond1` (`e1`), `cond2` (`e2`) and the negative (`en`).
/// Regular: `en + (e2 - en) * cfg2 + (e1 - e2) * cfg1`. Nested: guide `e1` against `e2` with `cfg1`,
/// then that against `en` with `cfg2`.
pub fn dual(e1: &[f32], e2: &[f32], en: &[f32], cfg1: f32, cfg2: f32, nested: bool) -> Vec<f32> {
    (0..e1.len())
        .map(|k| {
            if nested {
                en[k] + ((e2[k] + (e1[k] - e2[k]) * cfg1) - en[k]) * cfg2
            } else {
                en[k] + (e2[k] - en[k]) * cfg2 + (e1[k] - e2[k]) * cfg1
            }
        })
        .collect()
}
