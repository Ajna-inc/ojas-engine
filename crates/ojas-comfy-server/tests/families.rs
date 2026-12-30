//! The family table (recorded from a stock install) and the model-kind dispatch.
use ojas_comfy_server::families::{family_for, recorded_keys};

#[test]
fn every_recorded_family_gives_its_recorded_noise_range() {
    let fx: serde_json::Value = serde_json::from_str(include_str!("../src/families.json")).unwrap();
    let cases = [
        ("zimage", 16, false, "zimage"),
        ("lumina2", 16, false, "lumina2"),
        ("flux1", 16, true, "flux1_dev"),
        ("flux1", 16, false, "flux1_schnell"),
        ("chroma", 16, false, "chroma"),
        ("flux2", 128, false, "flux2"),
        ("krea2", 16, false, "krea2"),
        ("qwen_image21", 64, false, "qwen_image21"),
        ("qwen_image", 16, false, "qwen_image"),
        ("sd3", 16, false, "sd3"),
        ("auraflow", 4, false, "auraflow"),
        ("wan", 16, false, "wan21"),
        ("wan", 48, false, "wan22_5b"),
        ("sdxl", 4, false, "sdxl"),
        ("sd15", 4, false, "sd15"),
    ];
    for (arch, out, guided, key) in cases {
        let f = family_for(arch, out, guided).unwrap_or_else(|| panic!("{arch}"));
        let want = &fx[key];
        let (smin, smax) = f.sampling.table_ends();
        let (wmin, wmax) = (want["sampling"]["sigma_min"].as_f64().unwrap(), want["sampling"]["sigma_max"].as_f64().unwrap());
        assert!((smin - wmin).abs() <= 1e-4 * wmin && (smax - wmax).abs() <= 1e-4 * wmax, "{key}: {smin} {smax} vs {wmin} {wmax}");
        assert_eq!(f.channels, want["channels"].as_u64().unwrap() as usize, "{key}");
        assert_eq!(f.flow, want["sampling"].get("shift").is_some(), "{key}");
        // process_in then process_out is the identity, and process_in is the recorded map
        let mut x: Vec<f32> = (0..f.channels * 6).map(|k| (k as f32 * 0.1).sin()).collect();
        let orig = x.clone();
        f.process_in(&mut x, 1, f.channels);
        for c in 0..f.channels {
            let (sc, sh) = (want["scale"][c % want["scale"].as_array().unwrap().len()].as_f64().unwrap() as f32, want["shift"][c % want["shift"].as_array().unwrap().len()].as_f64().unwrap() as f32);
            for p in 0..6 {
                assert!((x[c * 6 + p] - (orig[c * 6 + p] - sh) * sc).abs() < 1e-5, "{key} channel {c}");
            }
        }
        f.process_out(&mut x, 1, f.channels);
        assert!(x.iter().zip(&orig).all(|(a, b)| (a - b).abs() < 1e-4), "{key}");
    }
    assert!(recorded_keys().len() >= 15);
    assert!(family_for("nonsense", 16, false).is_none());
}
