//! Mimi decoder on the host against `MimiModel.decode` in transformers (tools/mimi/mimi_golden.py),
//! and chunked decoding against one pass. Set `OJAS_MIMI_DIR` (the codec folder) and
//! `OJAS_MIMI_GOLDEN` (the dump); otherwise the tests return.

use ojas_cpu::mimi::Mimi;
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

fn load() -> Option<(Mimi, Vec<Vec<i32>>, Vec<f32>)> {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_MIMI_DIR"), std::env::var("OJAS_MIMI_GOLDEN")) else { return None };
    let si = SafeIndex::open_file(&gold).unwrap();
    let shape = si.shape("codes").unwrap().to_vec();
    let raw: Vec<i32> = si.read_raw("codes").unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let codes: Vec<Vec<i32>> = (0..shape[0]).map(|q| raw[q * shape[1]..(q + 1) * shape[1]].to_vec()).collect();
    let want = si.read_f32("audio").unwrap();
    Some((Mimi::load(Path::new(&dir), Some(shape[0])).unwrap(), codes, want))
}

fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        num += f64::from(a - b).powi(2);
        den += f64::from(*b).powi(2);
        mx = mx.max(f64::from((a - b).abs()));
    }
    ((num / den).sqrt(), mx)
}

#[test]
fn mimi_matches_the_reference() {
    let Some((m, codes, want)) = load() else { return };
    let got = m.decode(&codes).unwrap();
    assert_eq!(got.len(), want.len());
    let (rel, mx) = errors(&got, &want);
    eprintln!("mimi host: relative L2 {rel:.3e}, max abs {mx:.3e}");
    assert!(rel < 1e-4 && mx < 1e-3, "rel {rel} max {mx}");
}

#[test]
fn mimi_chunks_join_like_one_pass() {
    let Some((m, codes, _)) = load() else { return };
    let whole = m.decode(&codes).unwrap();
    let mut st = m.new_state();
    let t = codes[0].len();
    let mut got = vec![];
    let mut at = 0;
    for n in [2usize, 1, 3, 17, 50, 1, 80, 1000] {
        let n = n.min(t - at);
        if n == 0 {
            break;
        }
        let part: Vec<Vec<i32>> = codes.iter().map(|r| r[at..at + n].to_vec()).collect();
        got.extend(m.decode_chunk(&mut st, &part).unwrap());
        at += n;
    }
    assert_eq!(got.len(), whole.len());
    let (rel, mx) = errors(&got, &whole);
    eprintln!("mimi host chunked vs one pass: relative L2 {rel:.3e}, max abs {mx:.3e}");
    assert!(mx < 1e-5, "max {mx}");
}
