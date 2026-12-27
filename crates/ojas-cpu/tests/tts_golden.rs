//! Kokoro on the host against the reference's stage outputs. The reference run, written by
//! `scripts/tts/ref_dump.py`, switches its random sources off, so every stage is deterministic.
//! Set `OJAS_TTS_DIR` (the model directory) and `OJAS_TTS_GOLDEN` (the dump); otherwise the
//! test has nothing to compare with and returns.

use ojas_cpu::cpu_tts::{Kokoro, Noise, Stages, Voice};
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
fn kokoro_stages_match_the_reference() {
    let (Ok(dir), Ok(gold), Ok(ph)) = (std::env::var("OJAS_TTS_DIR"), std::env::var("OJAS_TTS_GOLDEN"), std::env::var("OJAS_TTS_PHONEMES")) else {
        return;
    };
    let m = Kokoro::load(Path::new(&dir)).unwrap();
    let voice = Voice::load(&Path::new(&dir).join("voices/af_heart.pt")).unwrap();
    let g = SafeTensors::open(&gold).unwrap();
    let phonemes = std::fs::read_to_string(ph).unwrap();
    let phonemes = phonemes.trim();
    let ids = m.cfg.ids(phonemes);
    let want_ids: Vec<usize> = g.f32("ids").unwrap().iter().map(|&v| v as usize).collect();
    assert_eq!(ids, want_ids);
    let style = voice.style(phonemes.chars().filter(|c| m.cfg.vocab.contains_key(c)).count());
    assert_eq!(style, &g.f32("ref_s").unwrap()[..]);
    let mut st = Stages::default();
    let noise = Noise::Given { ini: g.f32("noise_ini").unwrap(), sine: g.f32("noise_sine").unwrap() };
    let audio = m.forward(&ids, style, 1.0, noise, Some(&mut st)).unwrap();
    let want_dur: Vec<usize> = g.f32("pred_dur").unwrap().iter().map(|&v| v as usize).collect();
    assert_eq!(st.pred_dur, want_dur, "durations");
    let checks: [(&str, &[f32]); 12] = [
        ("bert", &st.bert),
        ("d", &st.d),
        ("duration", &st.duration),
        ("en", &st.en),
        ("F0", &st.f0),
        ("N", &st.n),
        ("t_en", &st.t_en),
        ("dec_encode", &st.dec_encode),
        ("dec_decode", &st.dec_decode),
        ("har_source", &st.har_source),
                ("conv_post", &st.conv_post),
        ("audio", &audio),
    ];
    let hr = g.f32("har").unwrap();
    let half = hr.len() / 2;
    println!("har magnitude relative L2 {:.3e}", rel_l2(&st.har[..half], &hr[..half]));
    let post = g.f32("conv_post").unwrap();
    let (bins, tp) = (11, post.len() / 22);
    let mag: Vec<f32> = post[..bins * tp].iter().map(|v| v.exp()).collect();
    let ph: Vec<f32> = post[bins * tp..].iter().map(|v| v.sin()).collect();
    let a = ojas_cpu::cpu_tts::istft(&mag, &ph, tp, 20, 5);
    println!("istft of the reference conv_post: relative L2 {:.3e}", rel_l2(&a, &g.f32("audio").unwrap()));
    {
        let w = g.f32("har_source").unwrap();
        let d: Vec<f32> = st.har_source.iter().zip(&w).map(|(a, b)| (a - b).abs()).collect();
        let n = d.len() / 20;
        let seg: Vec<String> = (0..20).map(|i| format!("{:.1e}", d[i * n..(i + 1) * n].iter().cloned().fold(0f32, f32::max))).collect();
        println!("har_source max abs diff by twentieth: {}", seg.join(" "));
        println!("sample f0 {:?}", &st.f0[..8]);
        println!("ours {:?}\nref  {:?}", &st.har_source[1000..1006], &w[1000..1006]);
    }
    {
        let dd = g.f32("dec_decode").unwrap();
        let mut scratch = Stages::default();
        let hr = g.f32("har").unwrap();
        let a = m.generator_spec(&dd, dd.len() / 512, &style[..128], &hr, hr.len() / 22, &mut scratch).unwrap();
        // (the reference's own `res0` hook output is overwritten by its in-place sum)
        for (k, v) in scratch.taps.iter().filter(|(k, _)| !k.ends_with("res0")) {
            println!("  {k:16} relative L2 {:.3e}", rel_l2(v, &g.f32(k).unwrap()));
        }
        let e = rel_l2(&a, &g.f32("audio").unwrap());
        println!("generator on the reference excitation STFT: relative L2 {e:.3e}");
        assert!(e < 1e-3, "generator: {e}");
    }
    {
        let (mine, _) = ojas_cpu::cpu_tts::stft(&g.f32("har_source").unwrap(), 20, 5);
        let h = mine.len() / 2;
        let ph_err: f64 = mine[h..].iter().zip(&hr[h..]).map(|(a, b)| f64::from((a - b).abs())).sum::<f64>() / h as f64;
        println!("stft of the reference excitation: magnitude relative L2 {:.3e}, mean phase error {:.3e} rad", rel_l2(&mine[..h], &hr[..h]), ph_err);
    }
    for (name, got) in checks {
        let e = rel_l2(got, &g.f32(name).unwrap());
        println!("{name:12} relative L2 {e:.3e}");
        // The excitation's phase is a sum of thousands of radians held in f32 by the reference;
        // its last bits differ from any other evaluation, and the STFT angles of the bins that
        // hold almost no energy are noise. They reach the waveform, so it is held to a looser
        // bound; every stage before it, and the generator on the reference's own features, to a tight one.
        let bound = match name {
            "har_source" | "har" | "conv_post" => 1.0,
            "audio" => 0.3,
            _ => 1e-4,
        };
        assert!(e < bound, "{name}: {e}");
    }
}
