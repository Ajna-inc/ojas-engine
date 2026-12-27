//! Times the one-token matrix-vector kernels of the audio-token language model on the shapes of a
//! 3B decoder, against the card's bandwidth. Weights rotate over many copies so every launch reads
//! them from memory. `OJAS_BENCH_SRC` names a kernel source file to time instead of the built-in
//! one, `OJAS_BENCH_FAM` picks q4 or i8 (default both). Needs a GPU; returns when `OJAS_BENCH` is unset.

use ojas_core::Device;
use ojas_cuda::CudaGpu;
use std::time::Instant;

fn kernel_source() -> String {
    let path = std::env::var("OJAS_BENCH_SRC").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/src/tts_llm_kernels.rs").to_string());
    let t = std::fs::read_to_string(path).unwrap();
    let a = t.find("r#\"").unwrap() + 3;
    let b = t.rfind("\"#;").unwrap();
    let defs: String = std::env::var("OJAS_BENCH_DEFS").unwrap_or_default().split(',').filter(|d| !d.is_empty()).map(|d| format!("#define {}\n", d.replace('=', " "))).collect();
    format!("{defs}{}", &t[a..b])
}

#[test]
fn gemv_bench() {
    if std::env::var("OJAS_BENCH").is_err() {
        return;
    }
    let gpu = CudaGpu::new(0).unwrap();
    let src = kernel_source();
    let fams: Vec<&str> = match std::env::var("OJAS_BENCH_FAM").as_deref() {
        Ok("q4") => vec!["q4"],
        Ok("i8") => vec!["i8"],
        _ => vec!["q4", "i8"],
    };
    let copies = 48usize;
    // name, K, N, epilogue (0 plain, 1 residual, 2 gate+up), norm
    let shapes = [("qkv", 3072usize, 5120usize, 0, 1), ("o", 3072, 3072, 1, 0), ("gate+up", 3072, 8192, 2, 1), ("down", 8192, 3072, 1, 0), ("head", 3072, 28680, 0, 1)];
    let bw = 936e9f64;
    for fam in fams {
        for (name, k, n, epi, norm) in shapes {
            let (wb, sb) = if fam == "q4" { (n * k / 2, n * (k / 64) * 2) } else { (n * k, n * (k / 128) * 4) };
            let mats = if epi == 2 { 2 } else { 1 };
            let c = if name == "head" { 4 } else { copies };
            let pat = |len: usize, seed: usize| (0..len).map(|i| ((i.wrapping_mul(2654435761).wrapping_add(seed)) >> 7) as u8).collect::<Vec<u8>>();
            // small positive scales so the values stay finite
            let scl = |len: usize| -> Vec<u8> {
                if fam == "q4" { (0..len / 2).flat_map(|_| 0x3c00u16.to_le_bytes()).collect() } else { (0..len / 4).flat_map(|_| 0.01f32.to_le_bytes()).collect() }
            };
            let mut ws = vec![];
            for i in 0..c * mats {
                ws.push((gpu.upload_bytes(&pat(wb, i)).unwrap(), gpu.upload_bytes(&scl(sb)).unwrap()));
            }
            let x = gpu.upload_bytes(&(0..k).flat_map(|i| (((i % 17) as f32) * 0.1 - 0.8).to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let nwv = gpu.upload_bytes(&(0..k).flat_map(|_| 1.0f32.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let y = gpu.alloc_bytes(n * 4 + 64).unwrap();
            let res = gpu.alloc_bytes(n * 4 + 64).unwrap();
            let entry = format!("llm_gemv1_{fam}_{epi}");
            let pipe = gpu.pipeline(&src, &entry).unwrap();
            let nw_: u32 = std::env::var("OJAS_BENCH_NW").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
            let rpb: u32 = std::env::var("OJAS_BENCH_RPB").ok().and_then(|v| v.parse().ok()).unwrap_or(if fam == "q4" { 16 } else { nw_ });
            let grid = [(n as u32).div_ceil(rpb), 1, 1];
            let block = nw_ * 32;
            let run = |gpu: &CudaGpu| {
                for i in 0..c {
                    let (w, s) = &ws[i * mats];
                    let (w2, s2) = &ws[i * mats + mats - 1];
                    gpu.dispatch_pipeline(
                        &pipe,
                        &[(w, 0), (s, 0), (w2, 0), (s2, 0), (&x, 0), (&nwv, 0), (&y, 0), (&res, 0)],
                        &[k as u32, n as u32, 1e-5f32.to_bits(), 1, norm],
                        grid,
                        [block, 1, 1],
                        (k * 2) as u32,
                    )
                    .unwrap();
                }
            };
            let rec = gpu.capture(&mut |_| {
                run(&gpu);
                Ok(())
            })
            .unwrap()
            .unwrap();
            gpu.replay(&rec).unwrap();
            // the fastest of many replays: other programs on the card only ever slow a replay down
            let mut best = f64::MAX;
            for _ in 0..60 {
                let t0 = Instant::now();
                gpu.replay(&rec).unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let per = best / c as f64;
            let bytes = (wb + sb) as f64 * mats as f64;
            println!("{fam} {name:8} K={k:5} N={n:5}: {:7.2} us, {:6.1} GB/s, {:5.1}% of floor", per * 1e6, bytes / per / 1e9, bytes / per / bw * 100.0);
        }
    }
}
