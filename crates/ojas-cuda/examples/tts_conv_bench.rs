//! Times every distinct convolution of a Kokoro pass on its own (kernel only, prepared f16 input) and
//! reports the share of the pass, the rate and the fraction of the card's f16 peak.
//!
//! `OJAS_TTS_DIR=<model dir> OJAS_TTS_PHONEMES=<phonemes file> cargo run --release -p ojas-cuda --example tts_conv_bench`
//! (the voice is `voices/af_heart.pt` in the model directory; `OJAS_TTS_PEAK` is the peak in TFLOPS, default 95).

use ojas_cpu::cpu_tts::{Kokoro, Noise, Voice};
use ojas_cuda::tts::CudaKokoro;
use std::path::Path;

fn main() {
    let dir = std::env::var("OJAS_TTS_DIR").expect("OJAS_TTS_DIR");
    let ph = std::env::var("OJAS_TTS_PHONEMES").expect("OJAS_TTS_PHONEMES");
    let peak: f64 = std::env::var("OJAS_TTS_PEAK").ok().and_then(|v| v.parse().ok()).unwrap_or(95.0);
    let host = Kokoro::load(Path::new(&dir)).unwrap();
    let m = CudaKokoro::new(Path::new(&dir)).unwrap();
    let voice = Voice::load(&Path::new(&dir).join("voices/af_heart.pt")).unwrap();
    let phonemes = std::fs::read_to_string(ph).unwrap();
    let ids = host.cfg.ids(phonemes.trim());
    let style = voice.style(ids.len() - 2);
    m.record_convs(true);
    m.forward(&ids, style, 1.0, &Noise::Seed(1), None).unwrap();
    let mut rows = m.bench_convs(20).unwrap();
    rows.sort_by(|a, b| (b.1 as f64 * b.2).partial_cmp(&(a.1 as f64 * a.2)).unwrap());
    let total: f64 = rows.iter().map(|r| r.1 as f64 * r.2).sum();
    println!("{:>5} {:>5} {:>3} {:>3} {:>3} {:>3} {:>6} {:>6} {:>3} | {:>4} {:>8} {:>8} {:>7} {:>6}", "cin", "cout", "kw", "str", "pad", "dil", "tin", "tout", "res", "runs", "us/run", "total us", "TFLOPS", "%peak");
    for (k, runs, us) in &rows {
        let tf = 2.0 * k.cin as f64 * k.cout as f64 * k.kw as f64 * k.tout as f64 / (us * 1e-6) / 1e12;
        println!(
            "{:>5} {:>5} {:>3} {:>3} {:>3} {:>3} {:>6} {:>6} {:>3} | {:>4} {:>8.1} {:>8.0} {:>7.1} {:>5.0}%",
            k.cin, k.cout, k.kw, k.stride, k.pad, k.dil, k.tin, k.tout, u8::from(k.residual), runs, us, *runs as f64 * us, tf, 100.0 * tf / peak
        );
    }
    println!("sum of convolution kernels per pass: {:.2} ms", total / 1000.0);
}
