//! The sampling nodes (KSampler and the custom-sampling family) and the loop they share: noise,
//! guidance over the model's outputs, the sampler's steps, masks, previews and progress.

use crate::engine::{ControlReq, RefPic, StepReq};
use crate::nodes::*;
use crate::sampler;
use crate::sched::{self, Sampling};
use crate::value::*;
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "KSampler", def: def_ksampler, run: run_ksampler, stamp: None },
        Spec { name: "KSamplerAdvanced", def: def_ksampler_adv, run: run_ksampler_adv, stamp: None },
        Spec { name: "KSamplerSelect", def: def_sampler_select, run: run_sampler_select, stamp: None },
        Spec { name: "BasicScheduler", def: def_basic_scheduler, run: run_basic_scheduler, stamp: None },
        Spec { name: "SDTurboScheduler", def: |_| rec("SDTurboScheduler"), run: run_turbo_scheduler, stamp: None },
        Spec { name: "Flux2Scheduler", def: def_flux2_scheduler, run: run_flux2_scheduler, stamp: None },
        Spec { name: "ManualSigmas", def: def_manual_sigmas, run: run_manual_sigmas, stamp: None },
        Spec { name: "RandomNoise", def: def_random_noise, run: run_random_noise, stamp: None },
        Spec { name: "DisableNoise", def: def_disable_noise, run: run_disable_noise, stamp: None },
        Spec { name: "CFGGuider", def: def_cfg_guider, run: run_cfg_guider, stamp: None },
        Spec { name: "BasicGuider", def: def_basic_guider, run: run_basic_guider, stamp: None },
        Spec { name: "SamplerCustom", def: def_sampler_custom, run: run_sampler_custom, stamp: None },
        Spec { name: "SamplerCustomAdvanced", def: def_sampler_custom_adv, run: run_sampler_custom_adv, stamp: None },
        Spec { name: "ModelSamplingAuraFlow", def: def_aura, run: run_aura, stamp: None },
        Spec { name: "ModelSamplingSD3", def: def_sd3, run: run_sd3, stamp: None },
        Spec { name: "ModelSamplingFlux", def: def_flux, run: run_flux, stamp: None },
    ]
}

const SAMPLERS: &[&str] = &["euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp", "heun", "heunpp2", "dpm_2", "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_2m", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde", "dpmpp_3m_sde", "ddpm", "lcm", "ipndm", "deis", "res_multistep", "res_multistep_cfg_pp", "gradient_estimation", "er_sde", "seeds_2", "seeds_3", "ddim", "uni_pc", "uni_pc_bh2"];
const SCHEDULERS: &[&str] = &["simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal", "linear_quadratic", "kl_optimal"];

fn strings(l: &[&str]) -> Vec<String> {
    l.iter().map(|s| s.to_string()).collect()
}

// ---- the loop --------------------------------------------------------------------------------

pub struct SampleReq<'a> {
    pub model: &'a Model,
    pub pos: &'a Cond,
    pub neg: Option<&'a Cond>,
    pub cfg: f32,
    pub sampler: &'a str,
    pub sigmas: &'a [f32],
    pub latent: &'a Latent,
    /// None adds no noise (the latent is taken as it is, scaled to the first noise level).
    pub seed: Option<u64>,
    /// DualCFGGuider: the second conditioning, its scale against the negative, and whether the guidance is nested
    /// (`cfg` is then the scale of the first against the second).
    pub dual: Option<(&'a Cond, f32, bool)>,
}

/// A ControlNet's hint picture as `[3][h][w]` in 0..1 at the size the net reads: the picture cut to the aspect
/// (centred) and resized, nearest-exact.
fn control_hint(img: &Image, w: usize, h: usize) -> Vec<f32> {
    let fit = crate::nodes_image::scale_image(img, crate::resample::Method::NearestExact, w, h, true);
    let mut out = vec![0f32; 3 * h * w];
    for p in 0..h * w {
        for c in 0..3 {
            out[c * h * w + p] = fit.data[p * fit.c + c.min(fit.c - 1)];
        }
    }
    out
}

/// One conditioning's model output at `x`, averaged over its items.
fn cond_output(ctx: &Ctx, m: &Model, c: &Cond, x: &[f32], lat: &Latent, sigma: f32, refs: &[Vec<Vec<f32>>]) -> Result<Vec<f32>> {
    ensure!(!c.0.is_empty(), "an empty conditioning");
    let sampling = &m.sampling;
    let timestep = sampling.timestep(sigma as f64) as f32;
    let mut acc: Option<Vec<f32>> = None;
    for (k, item) in c.0.iter().enumerate() {
        // an inpainting model reads the mask and the masked picture's latent beside the noisy latent
        let joined;
        let latent: &[f32] = match &item.concat {
            Some((cat, ch)) => {
                let (hw, c0) = (lat.h * lat.w, lat.c);
                let mut v = Vec::with_capacity(x.len() + cat.len());
                v.extend_from_slice(x);
                ensure!(cat.len() == ch * hw && lat.t == 1 && c0 * hw == x.len(), "the inpainting conditioning does not fit the latent");
                v.extend_from_slice(cat);
                joined = v;
                &joined
            }
            None => x,
        };
        let ref_pics: Vec<RefPic> = refs[k].iter().enumerate().map(|(n, r)| RefPic { latent: r, h: item.refs[n].h, w: item.refs[n].w, index: n + 1 }).collect();
        // the ControlNets whose range of the sampling covers this noise level, with their hints at the picture's size
        let mut hints: Vec<(usize, Vec<f32>)> = vec![];
        for (n, (_, img, _, start, end)) in item.controls.iter().enumerate() {
            let (hi, lo) = (sampling.percent_to_sigma(*start as f64), sampling.percent_to_sigma(*end as f64));
            if (sigma as f64) <= hi * (1.0 + 1e-6) && (sigma as f64) >= lo * (1.0 - 1e-6) {
                hints.push((n, control_hint(img, lat.w * 8, lat.h * 8)));
            }
        }
        let control_reqs: Vec<ControlReq> = hints.iter().map(|(n, h)| ControlReq { path: &item.controls[*n].0.path, hint: h, strength: item.controls[*n].2 }).collect();
        let req = StepReq {
            latent,
            frames: lat.t,
            h: lat.h,
            w: lat.w,
            sigma,
            timestep,
            context: &item.data,
            pooled: item.pooled.as_deref(),
            guidance: item.guidance,
            refs: &ref_pics,
            pixels: (lat.h * m.family.spatial, lat.w * m.family.spatial),
            controls: &control_reqs,
        };
        let o = m.dit.dit.step(&req)?;
        match &mut acc {
            None => acc = Some(o),
            Some(a) => a.iter_mut().zip(&o).for_each(|(a, o)| *a += o),
        }
    }
    let mut out = acc.unwrap();
    if c.0.len() > 1 {
        let k = c.0.len() as f32;
        out.iter_mut().for_each(|v| *v /= k);
    }
    Ok(out)
}

pub fn run_sampling(ctx: &Ctx, r: &SampleReq) -> Result<(Latent, Latent)> {
    let m = r.model;
    let fam = &m.family;
    let info = m.dit.dit.info();
    // an empty (all zero) latent of another channel count is remade with the model's own: the empty-latent
    // nodes of one family can feed the sampler of another, as the reference does
    let remade;
    let lat = if r.latent.c != fam.channels && r.latent.audio.is_none() && r.latent.data.iter().all(|v| *v == 0.0) {
        remade = Latent { noise_mask: r.latent.noise_mask.clone(), ..Latent::new(vec![0.0; r.latent.b * fam.channels * r.latent.t * r.latent.h * r.latent.w], r.latent.b, fam.channels, r.latent.t, r.latent.h, r.latent.w) };
        &remade
    } else {
        r.latent
    };
    let extra_ch = r.pos.0.first().and_then(|i| i.concat.as_ref()).map_or(0, |c| c.1);
    ensure!(lat.c == fam.channels, "{} takes latents of {} channels, the latent has {}", fam.title, fam.channels, lat.c);
    ensure!(lat.c + extra_ch == info.channels, "{} reads {} channels, the latent and its conditioning give {}", fam.title, info.channels, lat.c + extra_ch);
    ensure!(lat.audio.is_none() || ctx.engine.is_stand_in(), "a joint audio-video latent is not sampled by the {} engine yet (the sound's half would need its own denoising)", ctx.engine.name());
    if lat.t > 1 {
        ensure!(info.video, "{} makes pictures, the latent has {} frames", fam.title, lat.t);
    }
    for c in std::iter::once(r.pos).chain(r.neg) {
        for item in &c.0 {
            ensure!(item.width == info.context_width, "{} takes conditioning rows of {} values, this one has {}: is it from another model's text encoder?", fam.title, info.context_width, item.width);
            ensure!(item.controls.is_empty() || ctx.engine.is_stand_in() || m.dit.dit.takes_controls(), "ControlNet conditioning is not run for {} by the {} engine yet (Stable Diffusion 1.5 and SDXL are)", fam.title, ctx.engine.name());
        }
    }
    if let Some((name, _)) = m.patches.first().filter(|_| !ctx.engine.is_stand_in()) {
        bail!("the model carries a {name} patch, which the sampler does not apply yet (the stand-in engine runs without it)");
    }
    ensure!(sampler::SAMPLERS.contains(&r.sampler), "sampler '{}' is not implemented in the standalone server yet ({} are)", r.sampler, sampler::SAMPLERS.join(", "));
    ensure!(r.sigmas.len() >= 2, "no steps to run");
    (ctx.release_text)();
    let loras: Vec<_> = m.loras.clone();
    m.dit.dit.set_loras(&loras)?;

    let (b, per) = (lat.b, lat.per());
    let n = b * per;
    // the latent in the model's space; the references too
    let mut lat_in = lat.data.clone();
    fam.process_in(&mut lat_in, b, lat.c);
    let process_refs = |c: &Cond| -> Vec<Vec<Vec<f32>>> {
        c.0.iter().map(|i| i.refs.iter().map(|l| {
            let mut d = l.data.clone();
            fam.process_in(&mut d, l.b, l.c);
            d[..l.per()].to_vec()
        }).collect()).collect()
    };
    let (pos_refs, neg_refs) = (process_refs(r.pos), r.neg.map(process_refs));
    let dual_refs = r.dual.map(|d| process_refs(d.0));
    let noise = match r.seed {
        Some(s) => crate::rng::randn(s, n),
        None => vec![0.0; n],
    };
    let s0 = r.sigmas[0];
    let mut x: Vec<f32> = if fam.flow {
        (0..n).map(|k| s0 * noise[k] + (1.0 - s0) * lat_in[k]).collect()
    } else {
        let table_max = fam.sampling.table_ends().1 as f32;
        let full = s0 >= table_max * (1.0 - 1e-5);
        let scale = if full { (1.0 + s0 * s0).sqrt() } else { s0 };
        (0..n).map(|k| lat_in[k] + noise[k] * scale).collect()
    };
    let total = r.sigmas.len() - 1;
    let guided = r.neg.is_some() && (r.dual.is_some() || (r.cfg - 1.0).abs() > 1e-6);
    let mask: Option<Vec<f32>> = lat.noise_mask.as_ref().map(|m| {
        // [h][w] over every channel and frame
        (0..per).map(|k| m[k % (lat.h * lat.w)]).collect()
    });
    let mut last_denoised = vec![0f32; n];
    let mut denoise_fn = |x: &[f32], s: f32| -> Result<Vec<f32>> {
        if ctx.interrupted.load(Ordering::Relaxed) {
            m.dit.dit.cancel();
            bail!("interrupted");
        }
        let mut out = vec![0f32; n];
        for bi in 0..b {
            let xs = &x[bi * per..(bi + 1) * per];
            let c = cond_output(ctx, m, r.pos, xs, lat, s, &pos_refs)?;
            let o = if guided {
                let u = cond_output(ctx, m, r.neg.unwrap(), xs, lat, s, neg_refs.as_ref().unwrap())?;
                match r.dual {
                    Some((cond2, cfg2, nested)) => {
                        let e2 = cond_output(ctx, m, cond2, xs, lat, s, dual_refs.as_ref().unwrap())?;
                        crate::guidance::dual(&c, &e2, &u, r.cfg, cfg2, nested)
                    }
                    // guidance is linear in the model output, which is linear in the denoised value;
                    // CFGNorm is not, so it takes the sampler's x and sigma
                    None => crate::guidance::guide(&c, &u, r.cfg, m.cfg_norm, xs, s, lat.c),
                }
            } else {
                c
            };
            for k in 0..per {
                let mut d = xs[k] - o[k] * s;
                if let Some(mk) = &mask {
                    d = d * mk[k] + lat_in[bi * per + k] * (1.0 - mk[k]);
                }
                out[bi * per + k] = d;
            }
        }
        Ok(out)
    };
    // the ancestral noise is one stream from the seed plus one (what the stock sampler seeds its own
    // generator with); drawn on the CPU, so it matches a CPU run, not a card's generator
    let mut stream: Option<(Vec<f32>, usize)> = None;
    let seed = r.seed.unwrap_or(0);
    let mut noise_fn = |k: usize| -> Vec<f32> {
        let (buf, used) = stream.get_or_insert_with(|| (crate::rng::randn(seed + 1, k * total), 0));
        let v = buf[*used..*used + k].to_vec();
        *used += k;
        v
    };
    let mut done = |step: usize, total: usize, x: &[f32], d: &[f32]| {
        last_denoised.copy_from_slice(d);
        (ctx.progress)(step as u64, total as u64);
        crate::preview::step_preview(ctx, fam, x, d, lat, step, total);
    };
    let mut run = sampler::Run { denoise: &mut denoise_fn, noise: &mut noise_fn, step_done: &mut done, flow: fam.flow, first_sigma: fam.sampling.percent_to_sigma(1e-4) as f32 };
    sampler::sample(r.sampler, &mut x, r.sigmas, &mut run)?;
    fam.process_out(&mut x, b, lat.c);
    fam.process_out(&mut last_denoised, b, lat.c);
    let mk = |d: Vec<f32>| Latent { noise_mask: None, audio: lat.audio.clone(), ..Latent::new(d, b, lat.c, lat.t, lat.h, lat.w) };
    Ok((mk(x), mk(last_denoised)))
}

/// `sigmas[start..=end]`, ending at 0 unless `leftover` (KSamplerAdvanced's step window).
fn window(mut sig: Vec<f32>, start: usize, end: usize, leftover: bool) -> Option<Vec<f32>> {
    let steps = sig.len() - 1;
    if end < steps {
        sig.truncate(end + 1);
        if !leftover {
            *sig.last_mut().unwrap() = 0.0;
        }
    }
    if start >= sig.len() - 1 {
        return None;
    }
    Some(sig[start..].to_vec())
}

fn sigmas_f32(s: &Sampling, scheduler: &str, steps: usize, denoise: f64) -> Result<Vec<f32>> {
    Ok(sched::sigmas_for_denoise(s, scheduler, steps, denoise).map_err(|e| anyhow!(e))?.into_iter().map(|v| v as f32).collect())
}

fn latent_out(l: Latent) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Latent(Arc::new(l))])
}

// ---- KSampler --------------------------------------------------------------------------------

fn def_ksampler(_: &Env) -> Json {
    D { name: "KSampler", display: "KSampler", category: "model/sampling",
        required: vec![
            ("model", json!(["MODEL", {"tooltip": "The model used for denoising the input latent."}])),
            ("seed", json!(["INT", {"default": 0, "min": 0, "max": 18446744073709551615u64, "control_after_generate": true, "tooltip": "The random seed used for creating the noise."}])),
            ("steps", json!(["INT", {"default": 20, "min": 1, "max": 10000, "tooltip": "The number of steps used in the denoising process."}])),
            ("cfg", json!(["FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}])),
            ("sampler_name", combo(strings(SAMPLERS))),
            ("scheduler", combo(strings(SCHEDULERS))),
            ("positive", typed("CONDITIONING")), ("negative", typed("CONDITIONING")), ("latent_image", typed("LATENT")),
            ("denoise", float(1.0, 0.0, 1.0, 0.01)),
        ],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false,
        description: "Uses the provided model, positive and negative conditioning to denoise the latent image." }.json()
}
fn run_ksampler(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Model(model), Value::Cond(pos), Value::Cond(neg), Value::Latent(lat)) = (i.get("model")?, i.get("positive")?, i.get("negative")?, i.get("latent_image")?) else {
        bail!("KSampler inputs of the wrong types")
    };
    let sig = sigmas_f32(&model.sampling, i.str("scheduler")?, i.int("steps")? as usize, i.float("denoise")?)?;
    if sig.is_empty() {
        return latent_out(Latent { noise_mask: lat.noise_mask.clone(), ..Latent::new(lat.data.clone(), lat.b, lat.c, lat.t, lat.h, lat.w) });
    }
    let (out, _) = run_sampling(ctx, &SampleReq { model, pos, neg: Some(neg), cfg: i.float("cfg")? as f32, sampler: i.str("sampler_name")?, sigmas: &sig, latent: lat, seed: Some(i.int("seed")? as u64), dual: None })?;
    latent_out(out)
}

fn def_ksampler_adv(_: &Env) -> Json {
    D { name: "KSamplerAdvanced", display: "KSampler (Advanced)", category: "model/sampling",
        required: vec![
            ("model", typed("MODEL")),
            ("add_noise", combo(strings(&["enable", "disable"]))),
            ("noise_seed", json!(["INT", {"default": 0, "min": 0, "max": 18446744073709551615u64, "control_after_generate": true}])),
            ("steps", int(20, 1, 10000)),
            ("cfg", json!(["FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}])),
            ("sampler_name", combo(strings(SAMPLERS))),
            ("scheduler", combo(strings(SCHEDULERS))),
            ("positive", typed("CONDITIONING")), ("negative", typed("CONDITIONING")), ("latent_image", typed("LATENT")),
            ("start_at_step", int(0, 0, 10000)), ("end_at_step", int(10000, 0, 10000)),
            ("return_with_leftover_noise", combo(strings(&["disable", "enable"]))),
        ],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
fn run_ksampler_adv(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Model(model), Value::Cond(pos), Value::Cond(neg), Value::Latent(lat)) = (i.get("model")?, i.get("positive")?, i.get("negative")?, i.get("latent_image")?) else {
        bail!("KSamplerAdvanced inputs of the wrong types")
    };
    let full = sigmas_f32(&model.sampling, i.str("scheduler")?, i.int("steps")? as usize, 1.0)?;
    let Some(sig) = window(full, i.int("start_at_step")? as usize, i.int("end_at_step")? as usize, i.str("return_with_leftover_noise")? == "enable") else {
        return latent_out(Latent { noise_mask: None, ..Latent::new(lat.data.clone(), lat.b, lat.c, lat.t, lat.h, lat.w) });
    };
    let seed = if i.str("add_noise")? == "enable" { Some(i.int("noise_seed")? as u64) } else { None };
    let (out, _) = run_sampling(ctx, &SampleReq { model, pos, neg: Some(neg), cfg: i.float("cfg")? as f32, sampler: i.str("sampler_name")?, sigmas: &sig, latent: lat, seed, dual: None })?;
    latent_out(out)
}

// ---- the custom-sampling family ----------------------------------------------------------------

fn def_sampler_select(_: &Env) -> Json {
    D { name: "KSamplerSelect", display: "KSamplerSelect", category: "sampling/custom_sampling/samplers",
        required: vec![("sampler_name", combo(strings(SAMPLERS)))], optional: vec![], outputs: vec![("SAMPLER", "SAMPLER")], output_node: false, description: "" }.json()
}
fn run_sampler_select(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Sampler(i.str("sampler_name")?.to_string())])
}

fn def_basic_scheduler(_: &Env) -> Json {
    D { name: "BasicScheduler", display: "BasicScheduler", category: "sampling/custom_sampling/schedulers",
        required: vec![("model", typed("MODEL")), ("scheduler", combo(strings(SCHEDULERS))), ("steps", int(20, 1, 10000)), ("denoise", float(1.0, 0.0, 1.0, 0.01))],
        optional: vec![], outputs: vec![("SIGMAS", "SIGMAS")], output_node: false, description: "" }.json()
}
fn run_basic_scheduler(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Model(m) = i.get("model")? else { bail!("not a model") };
    NodeOut::v(vec![Value::Sigmas(Arc::new(sigmas_f32(&m.sampling, i.str("scheduler")?, i.int("steps")? as usize, i.float("denoise")?)?))])
}

/// SD-Turbo's schedule: the noise levels at the time steps 999, 899, ... 99 of the model's table, the
/// first `10 - 10 * denoise` of them dropped, `steps` kept, and a final 0.
pub fn turbo_sigmas(s: &Sampling, steps: usize, denoise: f64) -> Vec<f32> {
    let start = 10 - ((10.0 * denoise) as usize).min(10);
    let mut v: Vec<f32> = (0..10).rev().map(|k| s.sigma(((k + 1) * 100 - 1) as f64) as f32).skip(start).take(steps).collect();
    v.push(0.0);
    v
}
fn run_turbo_scheduler(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Model(m) = i.get("model")? else { bail!("not a model") };
    NodeOut::v(vec![Value::Sigmas(Arc::new(turbo_sigmas(&m.sampling, i.int("steps")? as usize, i.float("denoise")?)))])
}

fn def_flux2_scheduler(_: &Env) -> Json {
    D { name: "Flux2Scheduler", display: "Flux2Scheduler", category: "sampling/custom_sampling/schedulers",
        required: vec![("steps", json!(["INT", {"default": 20, "min": 1, "max": 4096}])), ("width", json!(["INT", {"default": 1024, "min": 16, "max": 16384, "step": 1}])), ("height", json!(["INT", {"default": 1024, "min": 16, "max": 16384, "step": 1}]))],
        optional: vec![], outputs: vec![("SIGMAS", "SIGMAS")], output_node: false, description: "" }.json()
}

/// FLUX.2's schedule: evenly spaced from 1 to 1/steps, shifted by exp(mu); mu is fitted to the
/// number of image tokens (16-pixel squares) and, below 4300 tokens, to the step count.
pub fn flux2_sigmas(steps: usize, width: usize, height: usize) -> Vec<f32> {
    let n = ((width / 16) * (height / 16)) as f64;
    let (a1, b1, a2, b2) = (8.73809524e-05, 1.89833333, 0.00016927, 0.45666666);
    let mu = if n > 4300.0 {
        a2 * n + b2
    } else {
        let (m200, m10) = (a2 * n + b2, a1 * n + b1);
        let a = (m200 - m10) / 190.0;
        a * steps as f64 + (m200 - 200.0 * a)
    };
    let mut v: Vec<f32> = (0..steps)
        .map(|i| {
            let t = if steps > 1 { 1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps - 1) as f64 } else { 1.0 };
            (mu.exp() / (mu.exp() + (1.0 / t - 1.0))) as f32
        })
        .collect();
    v.push(0.0);
    v
}
fn run_flux2_scheduler(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Sigmas(Arc::new(flux2_sigmas(i.int("steps")?.max(1) as usize, i.int("width")? as usize, i.int("height")? as usize)))])
}

fn def_manual_sigmas(_: &Env) -> Json {
    D { name: "ManualSigmas", display: "ManualSigmas", category: "sampling/custom_sampling/sigmas",
        required: vec![("sigmas", json!(["STRING", {"multiline": false, "default": "1, 0.5"}]))], optional: vec![], outputs: vec![("SIGMAS", "SIGMAS")], output_node: false, description: "" }.json()
}
fn run_manual_sigmas(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let v: Vec<f32> = i.str("sigmas")?.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse::<f32>().map_err(|_| anyhow!("'{s}' is not a number"))).collect::<Result<_>>()?;
    NodeOut::v(vec![Value::Sigmas(Arc::new(v))])
}

fn def_random_noise(_: &Env) -> Json {
    D { name: "RandomNoise", display: "RandomNoise", category: "sampling/custom_sampling/noise",
        required: vec![("noise_seed", json!(["INT", {"default": 0, "min": 0, "max": 18446744073709551615u64, "control_after_generate": true}]))], optional: vec![], outputs: vec![("NOISE", "NOISE")], output_node: false, description: "" }.json()
}
fn run_random_noise(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Noise(Arc::new(NoiseSource { seed: i.int("noise_seed")? as u64, enabled: true }))])
}
fn def_disable_noise(_: &Env) -> Json {
    D { name: "DisableNoise", display: "DisableNoise", category: "sampling/custom_sampling/noise",
        required: vec![], optional: vec![], outputs: vec![("NOISE", "NOISE")], output_node: false, description: "" }.json()
}
fn run_disable_noise(_: &Ctx, _: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Noise(Arc::new(NoiseSource { seed: 0, enabled: false }))])
}

fn def_cfg_guider(_: &Env) -> Json {
    D { name: "CFGGuider", display: "CFGGuider", category: "sampling/custom_sampling/guiders",
        required: vec![("model", typed("MODEL")), ("positive", typed("CONDITIONING")), ("negative", typed("CONDITIONING")), ("cfg", float(8.0, 0.0, 100.0, 0.1))], optional: vec![], outputs: vec![("GUIDER", "GUIDER")], output_node: false, description: "" }.json()
}
fn run_cfg_guider(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Model(m), Value::Cond(p), Value::Cond(n)) = (i.get("model")?, i.get("positive")?, i.get("negative")?) else { bail!("CFGGuider inputs of the wrong types") };
    NodeOut::v(vec![Value::Guider(Arc::new(Guider { model: m.clone(), positive: p.clone(), kind: GuiderKind::Cfg { negative: n.clone(), cfg: i.float("cfg")? as f32 } }))])
}
fn def_basic_guider(_: &Env) -> Json {
    D { name: "BasicGuider", display: "BasicGuider", category: "sampling/custom_sampling/guiders",
        required: vec![("model", typed("MODEL")), ("conditioning", typed("CONDITIONING"))], optional: vec![], outputs: vec![("GUIDER", "GUIDER")], output_node: false, description: "" }.json()
}
fn run_basic_guider(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Model(m), Value::Cond(c)) = (i.get("model")?, i.get("conditioning")?) else { bail!("BasicGuider inputs of the wrong types") };
    NodeOut::v(vec![Value::Guider(Arc::new(Guider { model: m.clone(), positive: c.clone(), kind: GuiderKind::Basic }))])
}

fn both(out: Latent, den: Latent) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Latent(Arc::new(out)), Value::Latent(Arc::new(den))])
}

fn def_sampler_custom(_: &Env) -> Json {
    D { name: "SamplerCustom", display: "SamplerCustom", category: "sampling/custom_sampling",
        required: vec![("model", typed("MODEL")), ("add_noise", json!(["BOOLEAN", {"default": true}])), ("noise_seed", json!(["INT", {"default": 0, "min": 0, "max": 18446744073709551615u64, "control_after_generate": true}])),
            ("cfg", float(8.0, 0.0, 100.0, 0.1)), ("positive", typed("CONDITIONING")), ("negative", typed("CONDITIONING")), ("sampler", typed("SAMPLER")), ("sigmas", typed("SIGMAS")), ("latent_image", typed("LATENT"))],
        optional: vec![], outputs: vec![("LATENT", "output"), ("LATENT", "denoised_output")], output_node: false, description: "" }.json()
}
fn run_sampler_custom(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Model(model), Value::Cond(pos), Value::Cond(neg), Value::Sampler(s), Value::Sigmas(sig), Value::Latent(lat)) =
        (i.get("model")?, i.get("positive")?, i.get("negative")?, i.get("sampler")?, i.get("sigmas")?, i.get("latent_image")?) else { bail!("SamplerCustom inputs of the wrong types") };
    let seed = if matches!(i.get("add_noise")?, Value::Bool(false)) { None } else { Some(i.int("noise_seed")? as u64) };
    let (o, d) = run_sampling(ctx, &SampleReq { model, pos, neg: Some(neg), cfg: i.float("cfg")? as f32, sampler: s, sigmas: sig, latent: lat, seed, dual: None })?;
    both(o, d)
}

fn def_sampler_custom_adv(_: &Env) -> Json {
    D { name: "SamplerCustomAdvanced", display: "SamplerCustomAdvanced", category: "sampling/custom_sampling",
        required: vec![("noise", typed("NOISE")), ("guider", typed("GUIDER")), ("sampler", typed("SAMPLER")), ("sigmas", typed("SIGMAS")), ("latent_image", typed("LATENT"))],
        optional: vec![], outputs: vec![("LATENT", "output"), ("LATENT", "denoised_output")], output_node: false, description: "" }.json()
}
fn run_sampler_custom_adv(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Noise(noise), Value::Guider(g), Value::Sampler(s), Value::Sigmas(sig), Value::Latent(lat)) =
        (i.get("noise")?, i.get("guider")?, i.get("sampler")?, i.get("sigmas")?, i.get("latent_image")?) else { bail!("SamplerCustomAdvanced inputs of the wrong types") };
    let (neg, cfg, dual) = match &g.kind {
        GuiderKind::Basic => (None, 1.0, None),
        GuiderKind::Cfg { negative, cfg } => (Some(negative.as_ref()), *cfg, None),
        GuiderKind::Dual { cond2, negative, cfg_conds, cfg_cond2_negative, nested } => (Some(negative.as_ref()), *cfg_conds, Some((cond2.as_ref(), *cfg_cond2_negative, *nested))),
    };
    let seed = if noise.enabled { Some(noise.seed) } else { None };
    let (o, d) = run_sampling(ctx, &SampleReq { model: &g.model, pos: &g.positive, neg, cfg, sampler: s, sigmas: sig, latent: lat, seed, dual })?;
    both(o, d)
}

// ---- model sampling ----------------------------------------------------------------------------

fn patched(m: &Model, sampling: Sampling) -> Result<NodeOut> {
    ensure!(m.family.flow, "{} is not a flow model: this node sets the shift of a flow model's noise schedule", m.family.title);
    NodeOut::v(vec![Value::Model(Arc::new(Model { family: m.family.clone(), dit: m.dit.clone(), sampling, loras: m.loras.clone(), cfg_norm: m.cfg_norm, patches: m.patches.clone() }))])
}

fn def_aura(_: &Env) -> Json {
    D { name: "ModelSamplingAuraFlow", display: "ModelSamplingAuraFlow", category: "model/patch",
        required: vec![("model", typed("MODEL")), ("shift", float(1.73, 0.0, 100.0, 0.01))],
        optional: vec![("sampling", json!([["flow", "img_to_img_velocity"], {"default": "flow", "advanced": true}]))],
        outputs: vec![("MODEL", "MODEL")], output_node: false, description: "" }.json()
}
fn run_aura(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Model(m) = i.get("model")? else { bail!("not a model") };
    if let Ok("img_to_img_velocity") = i.str("sampling") {
        bail!("sampling 'img_to_img_velocity' is not implemented yet");
    }
    patched(m, Sampling::Flow { shift: i.float("shift")?, multiplier: 1.0, n: 1000 })
}
fn def_sd3(_: &Env) -> Json {
    D { name: "ModelSamplingSD3", display: "ModelSamplingSD3", category: "model/patch",
        required: vec![("model", typed("MODEL")), ("shift", float(3.0, 0.0, 100.0, 0.01))], optional: vec![], outputs: vec![("MODEL", "MODEL")], output_node: false, description: "" }.json()
}
fn run_sd3(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Model(m) = i.get("model")? else { bail!("not a model") };
    patched(m, Sampling::Flow { shift: i.float("shift")?, multiplier: 1000.0, n: 1000 })
}
fn def_flux(_: &Env) -> Json {
    D { name: "ModelSamplingFlux", display: "ModelSamplingFlux", category: "model/patch",
        required: vec![("model", typed("MODEL")), ("max_shift", float(1.15, 0.0, 100.0, 0.01)), ("base_shift", float(0.5, 0.0, 100.0, 0.01)), ("width", int_step(1024, 16, 16384, 8)), ("height", int_step(1024, 16, 16384, 8))],
        optional: vec![], outputs: vec![("MODEL", "MODEL")], output_node: false, description: "" }.json()
}
fn run_flux(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Model(m) = i.get("model")? else { bail!("not a model") };
    // the shift grows linearly with the number of 2x2 patches, from base_shift at 256 to max_shift at 4096
    let (max, base) = (i.float("max_shift")?, i.float("base_shift")?);
    let x = (i.int("width")? * i.int("height")?) as f64 / 256.0;
    let mm = (max - base) / (4096.0 - 256.0);
    let mu = x * mm + (base - mm * 256.0);
    patched(m, Sampling::Flow { shift: mu.exp(), multiplier: 1.0, n: 10000 })
}
