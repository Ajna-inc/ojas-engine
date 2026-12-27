//! SNAC on the card against the reference package's output (see `ojas-cpu/tests/snac_golden.rs`).
//! Needs a GPU, `OJAS_SNAC_DIR` and `OJAS_SNAC_GOLDEN`; otherwise returns.

use ojas_cpu::snac::Noise;
use ojas_cuda::snac::CudaSnac;
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length");
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += f64::from(x - y).powi(2);
        n += f64::from(*y).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

#[test]
fn snac_on_the_card_matches_the_reference() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_SNAC_DIR"), std::env::var("OJAS_SNAC_GOLDEN")) else { return };
    let si = SafeIndex::open_file(&gold).unwrap();
    let ints = |n: &str| -> Vec<i32> { si.read_raw(n).unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect() };
    let codes: Vec<Vec<i32>> = (0..3).map(|i| ints(&format!("codes{i}"))).collect();
    let noises: Vec<Vec<f32>> = (0..4).map(|i| si.read_f32(&format!("noise{i}")).unwrap()).collect();
    let want = si.read_f32("audio").unwrap();
    let m = CudaSnac::new(Path::new(&dir)).unwrap();
    let got = m.decode(&codes, &Noise::Fixed(noises), 0).unwrap();
    let rel = rel_l2(&got, &want);
    eprintln!("snac card: relative L2 {rel:.3e}");
    assert!(rel < 2e-3, "relative L2 {rel}");
}
