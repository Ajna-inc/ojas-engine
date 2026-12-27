//! Kokoro on the card against the reference's stage outputs (see `ojas-cpu/tests/tts_golden.rs`).
//! Needs a GPU and `OJAS_TTS_DIR`, `OJAS_TTS_GOLDEN`, `OJAS_TTS_PHONEMES`; otherwise returns.

use ojas_cpu::cpu_tts::{Kokoro, Noise, Stages, Voice};
use ojas_cuda::tts::CudaKokoro;
use ojas_formats::safetensors::SafeTensors;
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
fn kokoro_on_the_card_matches_the_reference() {
    let (Ok(dir), Ok(gold), Ok(ph)) = (std::env::var("OJAS_TTS_DIR"), std::env::var("OJAS_TTS_GOLDEN"), std::env::var("OJAS_TTS_PHONEMES")) else { return };
    let host = Kokoro::load(Path::new(&dir)).unwrap();
    let m = CudaKokoro::new(Path::new(&dir)).unwrap();
    let voice = Voice::load(&Path::new(&dir).join("voices/af_heart.pt")).unwrap();
    let g = SafeTensors::open(&gold).unwrap();
    let phonemes = std::fs::read_to_string(ph).unwrap();
    let ids = host.cfg.ids(phonemes.trim());
    let style = voice.style(ids.len() - 2);
    let noise = Noise::Given { ini: g.f32("noise_ini").unwrap(), sine: g.f32("noise_sine").unwrap() };
    let mut st = Stages::default();
    let audio = m.forward(&ids, style, 1.0, &noise, Some(&mut st)).unwrap();
    let want_dur: Vec<usize> = g.f32("pred_dur").unwrap().iter().map(|&v| v as usize).collect();
    assert_eq!(st.pred_dur, want_dur, "durations");
    let mut hs = Stages::default();
    let host_audio = host.forward(&ids, style, 1.0, noise, Some(&mut hs)).unwrap();
    let checks: [(&str, &[f32]); 8] = [
        ("bert", &st.bert),
        ("duration", &st.duration),
        ("F0", &st.f0),
        ("N", &st.n),
        ("t_en", &st.t_en),
        ("dec_encode", &st.dec_encode),
        ("dec_decode", &st.dec_decode),
        ("audio", &audio),
    ];
    for (name, got) in checks {
        let e = rel_l2(got, &g.f32(name).unwrap());
        println!("{name:12} relative L2 against the reference {e:.3e}");
        let bound = if name == "audio" { 0.3 } else { 2e-3 };
        assert!(e < bound, "{name}: {e}");
    }
    println!("audio relative L2 against the host run {:.3e}", rel_l2(&audio, &host_audio));
}
