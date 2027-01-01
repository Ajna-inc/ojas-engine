//! Checks the TinyASR encoder on the card against the reference encoder of the `tinyasr` crate, step by step, and
//! times it. Usage: tinyasr_gate <pack> <vad> <clip.wav> <lang-index> [seconds] [reps]
use std::io::Read;

fn rd(p: &str) -> Vec<u8> {
    let b = std::fs::read(p).unwrap();
    if b.starts_with(&[0x1f, 0x8b]) {
        let mut o = vec![];
        flate2::read::GzDecoder::new(&b[..]).read_to_end(&mut o).unwrap();
        o
    } else {
        b
    }
}

fn wav(p: &str) -> Vec<f32> {
    let b = std::fs::read(p).unwrap();
    let mut at = 12;
    while at + 8 <= b.len() {
        let len = u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
        if &b[at..at + 4] == b"data" {
            return b[at + 8..(at + 8 + len).min(b.len())].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect();
        }
        at += 8 + len + (len & 1);
    }
    panic!("no data chunk");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (asr, vad) = (rd(&a[1]), rd(&a[2]));
    let mut audio = wav(&a[3]);
    let lang: usize = a[4].parse().unwrap();
    if let Some(s) = a.get(5).and_then(|s| s.parse::<f32>().ok()) {
        audio.truncate((s * 16000.0) as usize);
    }
    let reps: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(10);
    let m = tinyasr::Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap();
    let w = m.encoder_weights().unwrap();
    let (feats, t) = m.features(&audio);
    let t0 = std::time::Instant::now();
    let (probes, cpu, cte) = m.encode_trace(&audio, lang).unwrap();
    println!("cpu trace {:.0} ms, {} frames of features", t0.elapsed().as_secs_f64() * 1e3, t);
    let t0 = std::time::Instant::now();
    let enc = ojas_cuda::tinyasr::CudaTinyEncoder::new(0, &w).unwrap();
    println!("gpu load {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let ((gpu, gte), gp) = enc.encode_probed(&feats, t, lang).unwrap();
    assert_eq!(cte, gte, "frame counts");
    let by: std::collections::HashMap<&str, &ojas_cuda::tinyasr::Probe> = gp.iter().map(|p| (p.name.as_str(), p)).collect();
    for p in &probes {
        let Some(g) = by.get(p.name.as_str()) else { continue };
        let n = p.data.len().min(g.data.len());
        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
        for i in 0..n {
            let d = (p.data[i] - g.data[i]) as f64;
            num += d * d;
            den += (p.data[i] as f64).powi(2);
            mx = mx.max(d.abs());
        }
        println!("{:18} rel rms {:.2e}  max abs {:.2e}  (rows {} cols {})", p.name, (num / den.max(1e-30)).sqrt(), mx, p.rows, p.cols);
    }
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for i in 0..cpu.len() {
        let d = (cpu[i] - gpu[i]) as f64;
        num += d * d;
        den += (cpu[i] as f64).powi(2);
        mx = mx.max(d.abs());
    }
    println!("OUTPUT rel rms {:.2e} max abs {:.2e} ({} frames x {})", (num / den).sqrt(), mx, cte, cpu.len() / cte);
    let mut times = vec![];
    let mut differing = 0;
    let (first, _) = enc.encode(&feats, t, lang).unwrap();
    println!("unprobed run vs probed run: {}", if first == gpu { "identical" } else { "differ" });
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        let (again, _) = enc.encode(&feats, t, lang).unwrap();
        if again != first { differing += 1; }
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{differing} of {reps} repeat runs differ bitwise from the first");
    enc.report();
    println!("encode warm: min {:.2} ms median {:.2} ms", times[0], times[times.len() / 2]);
}
