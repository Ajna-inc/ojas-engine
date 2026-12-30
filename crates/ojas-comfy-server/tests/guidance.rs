//! Guidance and the turbo schedule against a stock install (tools/record_guidance.py): CFGNorm after and
//! before the combination, DualCFGGuider regular and nested, SDTurboScheduler.
use ojas_comfy_server::{guidance, sampling, sched};
use serde_json::Value;

fn vecf(j: &Value) -> Vec<f32> {
    j.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

#[test]
fn guidance_matches_the_recorded_runs() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/guidance.json")).unwrap();
    let mut n = 0;
    for c in fx["cases"].as_array().unwrap() {
        let shape: Vec<usize> = c["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let (b, ch) = (shape[0], shape[1]);
        let per = shape.iter().product::<usize>() / b;
        let sigma = c["sigma"].as_f64().unwrap() as f32;
        let x = vecf(&c["x"]);
        let want = vecf(&c["result"]);
        let mut got = vec![];
        for bi in 0..b {
            let sl = |k: &str| vecf(&c[k])[bi * per..(bi + 1) * per].to_vec();
            // the sampler's input at this level: sigma * noise (zero here) + (1 - sigma) * latent
            let xin: Vec<f32> = x[bi * per..(bi + 1) * per].iter().map(|v| (1.0 - sigma) * v).collect();
            let o = if c["kind"] == "cfgnorm" {
                let norm = if c["strength"].as_f64().unwrap() == 0.0 { Some((0.0, false)) } else { Some((c["strength"].as_f64().unwrap() as f32, c["pre"].as_bool().unwrap())) };
                guidance::guide(&sl("cond"), &sl("uncond"), c["cfg"].as_f64().unwrap() as f32, norm, &xin, sigma, ch)
            } else {
                guidance::dual(&sl("e1"), &sl("e2"), &sl("en"), c["cfg_conds"].as_f64().unwrap() as f32, c["cfg_cond2_negative"].as_f64().unwrap() as f32, c["style"] == "nested")
            };
            // one step to sigma 0 of the Euler sampler is the denoised value
            got.extend(xin.iter().zip(&o).map(|(x, o)| x - o * sigma));
        }
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-5, "{} {:?}: worst {worst}", c["kind"], (c["strength"].as_f64(), c["pre"].as_bool(), c["style"].as_str()));
        n += 1;
    }
    assert_eq!(n, 50);
}

#[test]
fn the_turbo_schedule_matches() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/guidance.json")).unwrap();
    let s = sched::Sampling::sd_linear();
    for t in fx["turbo"].as_array().unwrap() {
        let got = sampling::turbo_sigmas(&s, t["steps"].as_u64().unwrap() as usize, t["denoise"].as_f64().unwrap());
        let want = vecf(&t["sigmas"]);
        assert_eq!(got.len(), want.len(), "{t}");
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-3 * (1.0 + b.abs()), "{t}: {a} vs {b}");
        }
    }
}
