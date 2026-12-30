//! The noise and the schedules against values recorded from the reference implementation.
use ojas_comfy_server::{rng, sched};
use serde_json::Value;

fn close(a: f32, b: f64, tol: f64) -> bool {
    (a as f64 - b).abs() <= tol * (1.0 + b.abs())
}

#[test]
fn randn_matches_recorded_values() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/torch_randn.json")).unwrap();
    for (key, want) in fx.as_object().unwrap() {
        let (seed, n) = key.split_once('_').map(|(a, b)| (a.parse::<u64>().unwrap(), b.parse::<usize>().unwrap())).unwrap();
        let got = rng::randn(seed, n);
        for (i, w) in want["head"].as_array().unwrap().iter().enumerate() {
            assert!(close(got[i], w.as_f64().unwrap(), 1e-4), "{key} head {i}: {} vs {w}", got[i]);
        }
        for (i, w) in want["tail"].as_array().unwrap().iter().enumerate() {
            let k = n - 4 + i;
            assert!(close(got[k], w.as_f64().unwrap(), 1e-4), "{key} tail {i}: {} vs {w}", got[k]);
        }
        let sum: f64 = got.iter().map(|v| *v as f64).sum();
        assert!((sum - want["sum"].as_f64().unwrap()).abs() < 0.05 + 1e-4 * n as f64 * 0.0, "{key} sum {sum}");
    }
}

#[test]
fn schedules_match_recorded_values() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/flow_sigmas.json")).unwrap();
    let shift = fx["shift"].as_f64().unwrap();
    for (key, want) in fx["sigmas"].as_object().unwrap() {
        let (name, steps) = key.rsplit_once('_').unwrap();
        let got = sched::sigmas(name, shift, steps.parse().unwrap()).unwrap();
        let want = want.as_array().unwrap();
        assert_eq!(got.len(), want.len(), "{key}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w.as_f64().unwrap()).abs() < 2e-6, "{key}: {g} vs {w}");
        }
    }
}
