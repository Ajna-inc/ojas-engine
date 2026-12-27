//! MioCodec on the card against the reference decode (tools/indic_mio/codec_golden.py) and against the host decoder,
//! and pieces joined as a stream against the whole. Needs a GPU, `OJAS_MIO_CODEC` (the codec folder),
//! `OJAS_MIO_CODEC_GOLDEN`; `OJAS_MIO_CODEC_GOLDEN_FULL` adds the pieces test.

use ojas_cpu::miocodec::{Joiner, MioCodec, Norm, Plan, SAMPLES_PER_CODE};
use ojas_cuda::miocodec::CudaMio;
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

fn codes_of(si: &SafeIndex) -> Vec<u32> {
    si.read_raw("codes").unwrap().chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect()
}

#[test]
fn mio_on_the_card_matches_the_reference() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_MIO_CODEC"), std::env::var("OJAS_MIO_CODEC_GOLDEN")) else { return };
    let si = SafeIndex::open_file(&gold).unwrap();
    let (codes, voice, want) = (codes_of(&si), si.read_f32("voice").unwrap(), si.read_f32("wave").unwrap());
    let t0 = std::time::Instant::now();
    let mut m = CudaMio::new(Path::new(&dir)).unwrap();
    m.set_voice_only(&voice).unwrap();
    eprintln!("codec loaded in {:.2} s, {:.0} MB of weights", t0.elapsed().as_secs_f64(), m.weight_bytes as f64 / 1e6);
    let got = m.decode(&codes, Norm::Own).unwrap();
    let (rel, mx) = errors(&got, &want);
    eprintln!("card (statistics of the utterance) vs reference: relative L2 {rel:.3e}, max abs {mx:.3e}");
    assert!(rel < 1e-3 && mx < 1e-2, "rel {rel} max {mx}");
    let host = MioCodec::load(Path::new(&dir)).unwrap();
    let hw = host.decode(&codes, &voice).unwrap();
    let cw = m.decode(&codes, Norm::Fixed).unwrap();
    let (rel, mx) = errors(&cw, &hw);
    eprintln!("card vs host (fixed statistics): relative L2 {rel:.3e}, max abs {mx:.3e}");
    assert!(rel < 1e-3, "rel {rel}");
    // speed: one decode of these codes, warm
    let t1 = std::time::Instant::now();
    for _ in 0..5 {
        m.decode(&codes, Norm::Fixed).unwrap();
    }
    let per = t1.elapsed().as_secs_f64() / 5.0;
    eprintln!("card decode of {} codes ({:.2} s of audio): {:.1} ms ({:.0}x real time)", codes.len(), codes.len() as f64 * 0.04, per * 1e3, codes.len() as f64 * 0.04 / per);
}

#[test]
fn pieces_on_the_card_join_the_whole() {
    let (Ok(dir), Ok(gold)) = (std::env::var("OJAS_MIO_CODEC"), std::env::var("OJAS_MIO_CODEC_GOLDEN_FULL")) else { return };
    let si = SafeIndex::open_file(&gold).unwrap();
    let (codes, voice) = (codes_of(&si), si.read_f32("voice").unwrap());
    let mut m = CudaMio::new(Path::new(&dir)).unwrap();
    m.set_voice_only(&voice).unwrap();
    let whole = m.decode(&codes, Norm::Fixed).unwrap();
    for plan in [Plan::default(), Plan { first: 4, chunk: 8, left: 32, right: 16, first_right: 8 }, Plan { first: 8, chunk: 25, left: 64, right: 32, first_right: 16 }] {
        let mut j = Joiner::new(plan);
        let (mut got, mut first_ms) = (vec![], None);
        let t0 = std::time::Instant::now();
        for have in 1..=codes.len() {
            while let Some(pc) = j.next(have, have == codes.len()) {
                let pcm = m.decode(&codes[pc.a..pc.b], Norm::Fixed).unwrap();
                got.extend(j.push(pc, &pcm));
                first_ms.get_or_insert(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        assert_eq!(got.len(), whole.len());
        let (rel, mx) = errors(&got, &whole);
        let step = |v: &[f32], i: usize| (v[i] - v[i - 1]).abs();
        let (mut worst, mut at, mut size) = (0f32, 0usize, plan.first);
        while at + size < codes.len() {
            at += size;
            size = plan.chunk;
            let i = at * SAMPLES_PER_CODE;
            let local = (i - 240..i + 240).map(|k| step(&got, k)).sum::<f32>() / 480.0;
            worst = worst.max(step(&got, i) / local.max(1e-9));
        }
        eprintln!("pieces {plan:?}: relative L2 to the whole {rel:.3e}, max abs {mx:.3e}, join step / local mean step worst {worst:.2}, {:.0} ms for all pieces (first piece out after {:.1} ms)", t0.elapsed().as_secs_f64() * 1e3, first_ms.unwrap_or(0.0));
        assert!(worst < 6.0, "a click at a join: {worst}");
    }
}
