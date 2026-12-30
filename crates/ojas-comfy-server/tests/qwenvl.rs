//! The Qwen2.5-VL picture preprocessing against a stock install's own function (tools/record_qwenvl.py).
use ojas_comfy_server::{qwenvl, value::Image};
use serde_json::Value;

#[test]
fn patches_match_the_recorded_preprocessing() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("fixtures/qwenvl.json")).unwrap();
    for c in &cases {
        let f = |k: &str| -> Vec<f32> { c[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect() };
        let (h, w) = (c["h"].as_u64().unwrap() as usize, c["w"].as_u64().unwrap() as usize);
        let img = Image { data: f("image"), b: 1, h, w, c: 3 };
        let (grid, got) = qwenvl::patches(&img, c["min_pixels"].as_u64().unwrap() as usize, c["max_pixels"].as_u64().unwrap() as usize);
        let want_grid: Vec<usize> = c["grid"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        assert_eq!(grid.to_vec(), want_grid, "{h}x{w}");
        let want = f("patches");
        assert_eq!(got.len(), want.len(), "{h}x{w}");
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-3, "{h}x{w}: worst {worst}");
    }
}
