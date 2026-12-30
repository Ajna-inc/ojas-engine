//! Schedulers and samplers against a stock install, recorded on a toy denoiser
//! (tools/record_samplers.py): the sigmas of every scheduler for a flow model and a discrete
//! epsilon model, and the final latent of each sampler.
use ojas_comfy_server::{rng, sampler, sched};
use serde_json::Value;

fn fx() -> Value {
    serde_json::from_str(include_str!("fixtures/samplers.json")).unwrap()
}

fn sampling(model: &str, shift: f64) -> sched::Sampling {
    match model {
        "flow3" => sched::Sampling::flow(3.0),
        "flow1.73" => sched::Sampling::flow(1.73),
        "eps" => sched::Sampling::sd_linear(),
        "flow" => sched::Sampling::flow(shift),
        other => panic!("{other}"),
    }
}

#[test]
fn every_scheduler_matches_the_recorded_sigmas() {
    let mut checked = 0;
    for r in fx()["schedules"].as_array().unwrap() {
        let s = sampling(r["model"].as_str().unwrap(), 0.0);
        let name = r["scheduler"].as_str().unwrap();
        let steps = r["steps"].as_u64().unwrap() as usize;
        let got = sched::sigmas_for(&s, name, steps).unwrap();
        let want: Vec<f64> = r["sigmas"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(got.len(), want.len(), "{} {name} {steps}: {got:?} vs {want:?}", r["model"]);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 3e-5 * (1.0 + w.abs()), "{} {name} {steps}: {g} vs {w}", r["model"]);
        }
        checked += 1;
    }
    assert!(checked >= 50, "{checked}");
}

fn toy(x: &[f32], s: f32) -> Vec<f32> {
    x.iter().map(|x| x / (1.0 + s) + 0.1 * (3.0 * x).sin() + 0.05 * s).collect()
}

#[test]
fn every_sampler_matches_the_recorded_latents() {
    let mut checked = 0;
    for r in fx()["runs"].as_array().unwrap() {
        let name = r["sampler"].as_str().unwrap();
        let sig: Vec<f32> = r["sigmas"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let mut x: Vec<f32> = r["x0"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let want: Vec<f32> = r["final"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let n = x.len();
        let steps = sig.len() - 1;
        let stream = rng::randn(r["seed"].as_u64().unwrap() + 1, n * steps);
        let mut used = 0;
        let mut den = |x: &[f32], s: f32| -> anyhow::Result<Vec<f32>> { Ok(toy(x, s)) };
        let mut noise = |k: usize| -> Vec<f32> {
            let v = stream[used..used + k].to_vec();
            used += k;
            v
        };
        let mut seen = 0;
        let mut done = |_: usize, _: usize, _: &[f32], _: &[f32]| seen += 1;
        let mut run = sampler::Run { denoise: &mut den, noise: &mut noise, step_done: &mut done, flow: r["model"] == "flow", first_sigma: sampling(r["model"].as_str().unwrap(), r["shift"].as_f64().unwrap()).percent_to_sigma(1e-4) as f32 };
        sampler::sample(name, &mut x, &sig, &mut run).unwrap();
        assert_eq!(seen, steps);
        let worst = x.iter().zip(&want).map(|(a, b)| (a - b).abs() / (1.0 + b.abs())).fold(0f32, f32::max);
        // UniPC with the karras schedule ends on very small noise levels, where single-precision differences
        // between implementations show at the 1e-3 level
        let tol = if name.starts_with("uni_pc") { 1e-3 } else { 2e-4 };
        assert!(worst < tol, "{} {} {}: worst {worst}", r["model"], name, r["scheduler"]);
        checked += 1;
    }
    assert_eq!(checked, 66);
}
