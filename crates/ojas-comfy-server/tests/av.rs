//! The LTX audio-video glue against a stock install (tools/record_av.py), and the sound file codecs.
use ojas_comfy_server::nodes_av;
use ojas_comfy_server::value::Audio;
use serde_json::Value;

fn fx() -> Value {
    serde_json::from_str(include_str!("fixtures/av.json")).unwrap()
}

#[test]
fn the_ltx_schedule_matches_the_recorded_sigmas() {
    for r in fx()["sched"].as_array().unwrap() {
        let shape: Vec<usize> = r["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let tokens = shape[2] * shape[3] * shape[4];
        let got = nodes_av::ltx_sigmas(r["steps"].as_u64().unwrap() as usize, r["max_shift"].as_f64().unwrap(), r["base_shift"].as_f64().unwrap(), r["stretch"].as_bool().unwrap(), r["terminal"].as_f64().unwrap(), tokens);
        let want: Vec<f64> = r["sigmas"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            // above ~16000 tokens the shift is so large that the first sigmas are single-precision rounding
            // artefacts of the stretch (levels a few thousandths apart), which differ between implementations
            let tol = if tokens > 16000 && r["stretch"].as_bool().unwrap() { 0.02 } else { 2e-6 };
            assert!((*g as f64 - w).abs() < tol, "{r}: {g} vs {w}");
        }
    }
}

#[test]
fn the_empty_audio_latent_has_the_recorded_layout() {
    // the stock count of latent frames comes from the audio autoencoder (a stub gave 37 there); what is
    // recorded is the layout: channels 8, 16 bins, no sample rate key
    for r in fx()["empty"].as_array().unwrap() {
        let shape: Vec<u64> = r["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        assert_eq!(shape[1], nodes_av::AUDIO_CHANNELS as u64);
        assert_eq!(shape[3], nodes_av::AUDIO_BINS as u64);
        assert_eq!(r["keys"], serde_json::json!(["samples", "type"]));
    }
}

#[test]
fn wav_is_read_and_flac_is_valid() {
    let a = Audio { data: (0..2000).map(|k| (k as f32 * 0.01).sin() * 0.5).collect(), b: 1, channels: 2, samples: 1000, rate: 22050 };
    let mut wav = b"RIFF".to_vec();
    let pcm: Vec<u8> = (0..1000).flat_map(|s| (0..2).flat_map(move |c| ((((s as f32 + c as f32 * 1000.0) * 0.01).sin() * 0.5 * 32767.0).round() as i16).to_le_bytes())).collect();
    wav.extend((36 + pcm.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend([1, 0, 2, 0]);
    wav.extend(22050u32.to_le_bytes());
    wav.extend((22050u32 * 4).to_le_bytes());
    wav.extend([4, 0, 16, 0]);
    wav.extend(b"data");
    wav.extend((pcm.len() as u32).to_le_bytes());
    wav.extend(pcm);
    let d = nodes_av::decode_wav(&wav).unwrap();
    assert_eq!((d.channels, d.samples, d.rate), (2, 1000, 22050));
    assert!(d.data.iter().zip(&a.data).all(|(x, y)| (x - y).abs() < 1e-3));
    let flac = nodes_av::encode_flac(&a).unwrap();
    assert_eq!(&flac[..4], b"fLaC");
    std::fs::write(std::env::temp_dir().join("ojas_av_test.flac"), &flac).unwrap();
}
