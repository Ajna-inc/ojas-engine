//! Times the host Whisper stage by stage: `whisper_cpu <model.gguf|dir> <clip.f32> [runs]` (16 kHz mono f32).
use ojas_cpu::CpuWhisper;
use ojas_formats::gguf::Gguf;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let t0 = Instant::now();
    let m = CpuWhisper::load(&mut Gguf::open_speech(&a[0])?)?;
    println!("load {:.2} s", t0.elapsed().as_secs_f64());
    let pcm: Vec<f32> = std::fs::read(&a[1])?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let runs: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(3);
    for _ in 0..runs {
        let t = Instant::now();
        let mel = m.log_mel(&pcm);
        let t1 = t.elapsed().as_secs_f64();
        let stem = m.conv_stem(&mel);
        let t2 = t.elapsed().as_secs_f64();
        let enc = m.encoder_forward(&mel);
        let t3 = t.elapsed().as_secs_f64() - t2 + t1;
        m.attach_encoded(&enc);
        let t4 = t.elapsed().as_secs_f64();
        let toks = m.decode_transcript();
        let t5 = t.elapsed().as_secs_f64();
        let _ = stem;
        println!("mel {:.0} ms, stem {:.0} ms, encoder incl. stem {:.0} ms, cross kv {:.0} ms, decode {} tokens {:.0} ms ({:.1} ms/token); tokens {:?}",
            t1 * 1e3, (t2 - t1) * 1e3, (t3 - t1) * 1e3, (t4 - t3 - t1 - (t2 - t1)).max(0.0) * 1e3, toks.len(), (t5 - t4) * 1e3, (t5 - t4) * 1e3 / toks.len().max(1) as f64, toks);
    }
    Ok(())
}
