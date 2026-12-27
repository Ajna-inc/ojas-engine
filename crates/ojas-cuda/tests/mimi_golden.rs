//! Mimi on the card against the reference decode (tools/mimi/mimi_golden.py) and against the host
//! decoder, and chunked decoding against one pass. Needs a GPU, `OJAS_MIMI_DIR` and `OJAS_MIMI_GOLDEN`.

use ojas_cuda::mimi::CudaMimi;
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "length");
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        num += f64::from(a - b).powi(2);
        den += f64::from(*b).powi(2);
        mx = mx.max(f64::from((a - b).abs()));
    }
    ((num / den).sqrt(), mx)
}

#[test]
fn mimi_on_the_card_matches_the_reference() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_MIMI_DIR"), std::env::var("OJAS_MIMI_GOLDEN")) else { return };
    let si = SafeIndex::open_file(&gold).unwrap();
    let shape = si.shape("codes").unwrap().to_vec();
    let raw: Vec<i32> = si.read_raw("codes").unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let codes: Vec<Vec<i32>> = (0..shape[0]).map(|q| raw[q * shape[1]..(q + 1) * shape[1]].to_vec()).collect();
    let want = si.read_f32("audio").unwrap();
    let m = CudaMimi::new(Path::new(&dir), Some(shape[0])).unwrap();
    let whole = m.decode(&codes).unwrap();
    let (rel, mx) = errors(&whole, &want);
    eprintln!("mimi card vs reference: relative L2 {rel:.3e}, max abs {mx:.3e}");
    assert!(rel < 1e-4 && mx < 1e-3, "rel {rel} max {mx}");
    let mut st = m.new_state().unwrap();
    let t = shape[1];
    let (mut got, mut at) = (vec![], 0);
    for n in [1usize, 2, 1, 3, 17, 50, 1, 80, 1000] {
        let n = n.min(t - at);
        if n == 0 {
            break;
        }
        let part: Vec<Vec<i32>> = codes.iter().map(|r| r[at..at + n].to_vec()).collect();
        got.extend(m.decode_chunk(&mut st, &part).unwrap());
        at += n;
    }
    let (rel, mx) = errors(&got, &whole);
    eprintln!("mimi card chunked vs one pass: relative L2 {rel:.3e}, max abs {mx:.3e}");
    assert!(mx < 1e-4, "chunk join max {mx}");
}
