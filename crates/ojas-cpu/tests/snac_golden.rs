//! SNAC decoder against the reference package's output on random codes with the reference's own
//! noise. Set `OJAS_SNAC_DIR` (the model directory) and `OJAS_SNAC_GOLDEN` (the dump written by
//! the reference); otherwise the test returns.

use ojas_cpu::snac::{Noise, Snac};
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

fn ints(si: &SafeIndex, name: &str) -> Vec<i32> {
    si.read_raw(name).unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
}

#[test]
fn snac_matches_the_reference() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_SNAC_DIR"), std::env::var("OJAS_SNAC_GOLDEN")) else { return };
    let si = SafeIndex::open_file(&gold).unwrap();
    let codes: Vec<Vec<i32>> = (0..3).map(|i| ints(&si, &format!("codes{i}"))).collect();
    let noises: Vec<Vec<f32>> = (0..4).map(|i| si.read_f32(&format!("noise{i}")).unwrap()).collect();
    let want = si.read_f32("audio").unwrap();
    let snac = Snac::load(Path::new(&dir)).unwrap();
    let got = snac.decode(&codes, Noise::Fixed(noises)).unwrap();
    assert_eq!(got.len(), want.len());
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in got.iter().zip(&want) {
        num += f64::from(a - b).powi(2);
        den += f64::from(*b).powi(2);
        mx = mx.max(f64::from((a - b).abs()));
    }
    eprintln!("snac host: relative L2 {:.3e}, max abs {mx:.3e}", (num / den).sqrt());
    assert!(mx < 1e-5, "max abs {mx}");
}
