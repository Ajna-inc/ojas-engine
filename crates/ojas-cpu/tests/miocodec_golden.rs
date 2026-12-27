//! The host MioCodec decoder against the reference package (tools/indic_mio/codec_golden.py), stage by stage,
//! and a piece decoded with context against the whole utterance. Needs `OJAS_MIO_CODEC` (the codec folder) and
//! `OJAS_MIO_CODEC_GOLDEN`; `OJAS_MIO_CODEC_GOLDEN_FULL` adds the piecewise test over a whole utterance.

use ojas_cpu::miocodec::{decode_pieces, MioCodec, Norm, Plan, SAMPLES_PER_CODE};
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

pub fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "length");
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        num += f64::from(a - b).powi(2);
        den += f64::from(*b).powi(2);
        mx = mx.max(f64::from((a - b).abs()));
    }
    ((num / den).sqrt(), mx)
}

fn codes_of(si: &SafeIndex) -> Vec<u32> {
    si.read_raw("codes").unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect()
}

#[test]
fn host_decoder_matches_the_reference() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_MIO_CODEC"), std::env::var("OJAS_MIO_CODEC_GOLDEN")) else { return };
    let si = SafeIndex::open_file(&gold).unwrap();
    let codes = codes_of(&si);
    let voice = si.read_f32("voice").unwrap();
    let codec = MioCodec::load(Path::new(&dir)).unwrap();
    let t0 = std::time::Instant::now();
    let (wave, st) = codec.decode_stages(&codes, &voice, Norm::Own).unwrap();
    eprintln!("host decode of {} codes in {:.2} s", codes.len(), t0.elapsed().as_secs_f64());
    for (name, got) in [("content", &st.content), ("prenet", &st.prenet), ("prior", &st.prior), ("decoder", &st.decoder), ("post", &st.post), ("head", &st.head)] {
        let want = si.read_f32(name).unwrap();
        let (rel, mx) = errors(got, &want);
        eprintln!("  {name}: relative L2 {rel:.3e}, max abs {mx:.3e}");
    }
    let want = si.read_f32("wave").unwrap();
    let (rel, mx) = errors(&wave, &want);
    eprintln!("host wave vs reference: relative L2 {rel:.3e}, max abs {mx:.3e}");
    assert!(rel < 1e-4 && mx < 1e-3, "rel {rel} max {mx}");
}

/// Pieces with context against the whole utterance, for several amounts of right context.
#[test]
fn pieces_with_context_join_the_whole() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_MIO_CODEC"), std::env::var("OJAS_MIO_CODEC_GOLDEN_FULL")) else { return };
    let si = SafeIndex::open_file(&gold).unwrap();
    let codes = codes_of(&si);
    let voice = si.read_f32("voice").unwrap();
    let codec = MioCodec::load(Path::new(&dir)).unwrap();
    let whole = codec.decode(&codes, &voice).unwrap();
    for (first, chunk, left, right, first_right) in [(4usize, 8usize, 24usize, 8usize, 8usize), (4, 8, 32, 16, 8), (4, 12, 48, 24, 8), (4, 12, 48, 24, 4), (6, 25, 64, 32, 16), (8, 25, 100, 100, 100)] {
        let got = decode_pieces(&codec, &codes, &voice, Plan { first, chunk, left, right, first_right }).unwrap();
        assert_eq!(got.len(), whole.len());
        let (rel, mx) = errors(&got, &whole);
        // the step between the two samples at each join, against the mean step around it
        let step = |v: &[f32], j: usize| (v[j] - v[j - 1]).abs();
        let mut worst = 0f32;
        let (mut at, mut size) = (0usize, first);
        while at + size < codes.len() {
            at += size;
            size = chunk;
            let j = at * SAMPLES_PER_CODE;
            let local = (j - 240..j + 240).map(|i| step(&got, i)).sum::<f32>() / 480.0;
            worst = worst.max(step(&got, j) / local.max(1e-9));
        }
        eprintln!("pieces {first}+{chunk}, left {left}, right {right} (first {first_right}): relative L2 to the whole {rel:.3e}, max abs {mx:.3e}; join step / local mean step, worst {worst:.2}");
        if left >= 32 {
            assert!(worst < 6.0, "a click at a join: {worst}");
        }
    }
    assert_eq!(whole.len(), codes.len() * SAMPLES_PER_CODE);
}
