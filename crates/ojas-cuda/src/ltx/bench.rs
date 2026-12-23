//! Matrix-multiply rates at the transformer's shapes, with no model to load:
//! `cargo test --release -p ojas-cuda --lib -- --ignored gemm_rates --nocapture`

use super::{blocks, GpuLin, LtxGpu};
use crate::qwen35::{Lin, Repr};
use crate::CudaGpu;

/// `(tokens, inputs, outputs)`: stage-2 attention and feed-forward, stage-1 attention.
const SHAPES: [(usize, usize, usize); 5] = [(14080, 4096, 4096), (14080, 4096, 16384), (14080, 16384, 4096), (3520, 4096, 4096), (1024, 4096, 4096)];

#[test]
#[ignore]
fn gemm_rates() {
    let mut gpu = CudaGpu::new(0).unwrap();
    let ltx = LtxGpu::new(&mut gpu).unwrap();
    for (m, k, n) in SHAPES {
        // any bytes make a valid matrix: Q5_K is 176 bytes, Q4_K 144, for 256 weights
        let bytes = |per_256: usize| -> Vec<u8> { (0..n * k / 256 * per_256).map(|i| (i * 7 + i / per_256) as u8 & 0x3f).collect() };
        let x = ltx.f32(&(0..m * k).map(|i| ((i * 2654435761) % 1999) as f32 / 1000.0 - 1.0).collect::<Vec<_>>()).unwrap();
        let y = ltx.alloc(m * n).unwrap();
        let w5 = ltx.gpu.upload_bytes(&bytes(176)).unwrap();
        let w4 = ltx.gpu.upload_bytes(&bytes(144)).unwrap();
        let f16 = ltx.gpu.upload_bytes(&vec![0x2cu8; n * k * 2]).unwrap();
        let consts = [k as u32, n as u32, 0, m as u32];
        let run = |what: &str, entry: &str, w: &crate::CuBuf, rows: usize| {
            let launch = || ltx.k(entry, &[(&x, 0), (w, 0), (&y, 0)], &consts, [blocks(n, 128), blocks(m, rows), 1], [256, 1, 1]).unwrap();
            launch();
            ltx.sync().unwrap();
            let clock = std::time::Instant::now();
            (0..10).for_each(|_| launch());
            ltx.sync().unwrap();
            let s = clock.elapsed().as_secs_f64() / 10.0;
            eprintln!("M={m} N={n}  {what:28} {:6.1} TFLOP/s  {:6.2} ms", 2.0 * (m * n * k) as f64 / s / 1e12, s * 1e3);
        };
        let lin = GpuLin { w: Lin { w: Repr::Q5K(ltx.gpu.upload_bytes(&bytes(176)).unwrap()), n, k }, bias: None, lora: vec![] };
        let clock_it = |what: &str, lin: &GpuLin| {
            ltx.mm(&x, lin, &y, m).unwrap();
            ltx.sync().unwrap();
            let clock = std::time::Instant::now();
            (0..10).for_each(|_| ltx.mm(&x, lin, &y, m).unwrap());
            ltx.sync().unwrap();
            let s = clock.elapsed().as_secs_f64() / 10.0;
            // nothing unless OJAS_CUDA_PROFILE is set
            ltx.profile.report(ltx.gpu, what);
            eprintln!("M={m} N={n}  {what:28} {:6.1} TFLOP/s  {:6.2} ms", 2.0 * (m * n * k) as f64 / s / 1e12, s * 1e3);
        };
        clock_it("Q5_K through half", &lin);
        // int8 rows rotated at load time, as the file holds them; any bytes are a matrix
        let int8 = Repr::S8 { w: ltx.gpu.upload_bytes(&(0..n * k).map(|i| (i.wrapping_mul(2654435761) % 255) as u8).collect::<Vec<_>>()).unwrap(), scale: ltx.f32(&vec![0.01; n]).unwrap() };
        clock_it("int8 x int8", &GpuLin { w: Lin { w: int8, n, k }, bias: None, lora: vec![] });
        let biased = GpuLin { w: Lin { w: Repr::Q5K(ltx.gpu.upload_bytes(&bytes(176)).unwrap()), n, k }, bias: Some(ltx.f32(&vec![0.5; n]).unwrap()), lora: vec![] };
        clock_it("Q5_K through half, biased", &biased);
        let through_half = ltx.download(&y, m * n).unwrap();
        ltx.k("gemm_mm_q5k", &[(&x, 0), (&w5, 0), (&y, 0)], &consts, [blocks(n, 128), blocks(m, 64), 1], [256, 1, 1]).unwrap();
        let exact = ltx.download(&y, m * n).unwrap();
        let (e, t) = through_half.iter().zip(&exact).fold((0.0f64, 0.0f64), |(e, t), (a, b)| (e + f64::from(a - b).powi(2), t + f64::from(*b).powi(2)));
        eprintln!("M={m} N={n}  through half against f32 sums: rel-L2 {:.5}", (e / t).sqrt());
        run("Q5_K, block-quantised kernel", "gemm_mm_q5k_wide", &w5, 128);
        run("Q5_K, 64-row tile", "gemm_mm_q5k", &w5, 64);
        run("Q4_K, 64-row tile", "gemm_mm_q4k", &w4, 64);
        run("Q4_K, 64-row, f16 sums", "gemm_mm_q4k_h", &w4, 64);
        run("f16, 64-row tile", "gemm_mm_f16w", &f16, 64);
        run("f16, 128-row (gemm_mm_f16)", "gemm_mm_f16", &f16, 128);
    }
}

/// The int8 multiply against the same thing worked out on the host.
#[test]
#[ignore = "needs a card"]
fn int8_matmul_is_the_host_product() {
    let mut gpu = CudaGpu::new(0).unwrap();
    let ltx = LtxGpu::new(&mut gpu).unwrap();
    let mut seed = 1u64;
    let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0 };
    for (m, n, k) in [(1usize, 2048usize, 2048usize), (7, 128, 256), (1030, 512, 768), (3520, 4096, 4096)] {
        let x: Vec<f32> = (0..m * k).map(|_| next() * 3.0).collect();
        let w: Vec<i8> = (0..n * k).map(|_| (next() * 127.0) as i8).collect();
        let ws: Vec<f32> = (0..n).map(|_| 0.001 + next().abs() * 0.01).collect();
        let bias: Vec<f32> = (0..n).map(|_| next()).collect();
        let bytes: Vec<u8> = w.iter().map(|v| *v as u8).collect();
        let lin = GpuLin { w: Lin { w: Repr::S8 { w: ltx.gpu.upload_bytes(&bytes).unwrap(), scale: ltx.f32(&ws).unwrap() }, n, k }, bias: Some(ltx.f32(&bias).unwrap()), lora: vec![] };
        let (xb, y) = (ltx.f32(&x).unwrap(), ltx.alloc(m * n).unwrap());
        ltx.mm(&xb, &lin, &y, m).unwrap();
        let got = ltx.download(&y, m * n).unwrap();
        // a few rows are enough, the first and the last among them
        let (mut worst, mut most) = (0.0f32, 0.0f32);
        for r in [0, m / 3, m / 2, m - 1] {
            let mut row = x[r * k..(r + 1) * k].to_vec();
            for run in row.chunks_mut(256) {
                for stride in [1usize, 4, 16, 64] {
                    for first in (0..256).step_by(4 * stride).flat_map(|g| g..g + stride) {
                        let v = [0, 1, 2, 3].map(|p| run[first + p * stride]);
                        let half = 0.5 * v.iter().sum::<f32>();
                        for p in 0..4 { run[first + p * stride] = half - v[3 - p]; }
                    }
                }
            }
            let top = row.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let q: Vec<i32> = row.iter().map(|v| (v * (127.0 / top)).round_ties_even() as i32).collect();
            for c in (0..n).step_by(1 + n / 97).chain([n - 1]) {
                let dot: i32 = q.iter().zip(&w[c * k..(c + 1) * k]).map(|(a, b)| a * *b as i32).sum();
                let want = dot as f32 * ws[c] * (top / 127.0) + bias[c];
                worst = worst.max((got[r * n + c] - want).abs());
                most = most.max(want.abs());
            }
        }
        println!("{m}x{k}x{n}: worst {worst:.5} of {most:.3}");
        assert!(most > 0.0 && most.is_finite() && worst <= most * 2e-3, "{m}x{k}x{n}");
    }
}

/// A second-stage step's shapes (1280x704, 121 frames), filled with a sawtooth.
fn full_size(c: &ojas_diffusion::ltx::LtxConfig) -> [Vec<f32>; 3] {
    let wave = |n: usize| -> Vec<f32> { (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect() };
    [wave(128 * 16 * 22 * 40), wave(8 * 126 * 16), wave(1024 * (c.video.width() + c.audio.width()))]
}

/// The stages around the blocks on the device against the host's, then what one block costs,
/// at a clip's second-stage size. `OJAS_LTX_GGUF` is the transformer; `OJAS_CUDA_PROFILE=1`
/// names the block's kernels.
#[test]
#[ignore]
fn ends_match_the_host_and_a_block_is_timed() {
    use ojas_diffusion::ltx::model::{self, StepIn};
    use ojas_diffusion::ltx::LtxConfig;
    let Ok(path) = std::env::var("OJAS_LTX_GGUF") else { return };
    let mut gpu = CudaGpu::new(0).unwrap();
    let ltx = LtxGpu::new(&mut gpu).unwrap();
    let mut g = LtxConfig::open_weights(&path).unwrap();
    let c = LtxConfig::from_gguf(&g).unwrap();
    let host = model::Host::load(&mut g, &c).unwrap();
    let ends = ltx.load_ends(&mut g).unwrap();
    let block = ltx.load_block(&mut g, 0, &c).unwrap();
    let [video, audio, context] = full_size(&c);
    let x = StepIn { video: &video, video_shape: [16, 22, 40], audio: &audio, audio_shape: [8, 126, 16], sigma: 0.9, context: &context, fps: 24.0, first_frame: 0.0, layout: Default::default() };
    let apart = |a: &[f32], b: &[f32]| {
        let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + f64::from(a - b).powi(2), d + f64::from(*b).powi(2)));
        (n / d).sqrt()
    };

    let want = model::prepare(&host, &c, &x).unwrap();
    // once first, so the timed calls do not compile kernels
    let (p, vx, ax) = ltx.enter(&host, &ends, &c, &x).unwrap();
    ltx.leave(&host, &ends, &c, &x, &p, &vx, &ax).unwrap();
    let clock = std::time::Instant::now();
    let (p, vx, ax) = ltx.enter(&host, &ends, &c, &x).unwrap();
    ltx.sync().unwrap();
    let entered = clock.elapsed();
    let (v, a) = (ltx.download(&vx, want.vx.len()).unwrap(), ltx.download(&ax, want.ax.len()).unwrap());
    let into = [apart(&v, &want.vx), apart(&a, &want.ax)];

    let wanted = model::finish(&host, &c, &x, &want, &v, &a).unwrap();
    let clock = std::time::Instant::now();
    let got = ltx.leave(&host, &ends, &c, &x, &p, &vx, &ax).unwrap();
    let left = clock.elapsed();
    let out = [apart(&got.0, &wanted.0), apart(&got.1, &wanted.1)];
    eprintln!("in: {entered:.1?}, rel-L2 {into:?}; out: {left:.1?}, rel-L2 {out:?}");
    assert!(into.iter().chain(&out).all(|e| *e < 1e-5));

    let b = p.block_in();
    let step = ltx.step(&b, c.video.width()).unwrap();
    ltx.forward(&block, &vx, 14080, &ax, 126, &step, &b).unwrap();
    ltx.sync().unwrap();
    ltx.profile.report(ltx.gpu, "first block");
    let clock = std::time::Instant::now();
    for _ in 0..8 {
        ltx.forward(&block, &vx, 14080, &ax, 126, &step, &b).unwrap();
    }
    ltx.sync().unwrap();
    eprintln!("{:.1?} a block", clock.elapsed() / 8);
    ltx.profile.report(ltx.gpu, "eight blocks");
}

/// Samples this process's private host memory (anonymous and shared pages; mapped files and
/// their cache are not counted) until dropped, keeping the most seen.
struct HostPeak {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    most: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// CUDA and NVIDIA files seen mapped at any sample.
    mapped: std::sync::Arc<std::sync::Mutex<std::collections::BTreeSet<String>>>,
}

/// The files of CUDA or of the NVIDIA driver this process has mapped now.
fn mapped_now(into: &std::sync::Mutex<std::collections::BTreeSet<String>>) {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let named = maps.lines().filter_map(|l| l.split_whitespace().nth(5)).filter_map(|p| p.rsplit('/').next());
    into.lock().unwrap().extend(named.filter(|f| f.starts_with("libcuda") || f.starts_with("libnv") || f.starts_with("nvidia")).map(String::from));
}

fn host_private_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().filter(|l| l.starts_with("RssAnon:") || l.starts_with("RssShmem:")).filter_map(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).sum()
}

impl HostPeak {
    fn start() -> HostPeak {
        use std::sync::atomic::Ordering::Relaxed;
        let (stop, most) = (std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)), std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)));
        let mapped = std::sync::Arc::new(std::sync::Mutex::default());
        let (s, m, f) = (stop.clone(), most.clone(), mapped.clone());
        std::thread::spawn(move || {
            while !s.load(Relaxed) {
                m.fetch_max(host_private_kb(), Relaxed);
                mapped_now(&f);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        HostPeak { stop, most, mapped }
    }

    /// GiB at most since the last call.
    fn take(&self) -> f64 {
        self.most.swap(host_private_kb(), std::sync::atomic::Ordering::Relaxed).max(host_private_kb()) as f64 / (1 << 20) as f64
    }
}

impl Drop for HostPeak {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// What a host program does with the transformer, timed: loading every block, steps at both
/// stages of a clip (1280x704, 121 frames), giving the blocks up and taking them back.
/// `OJAS_LTX_GGUF` is the transformer. `OJAS_LTX_OUT` names a directory the steps' outputs
/// are written to, to compare two runs byte for byte. `OJAS_LTX_STEPS` steps a stage (5),
/// `OJAS_LTX_RELOADS` rounds of unload and load (3).
#[test]
#[ignore]
fn transformer_costs() {
    use ojas_diffusion::ltx::model::StepIn;
    let Ok(path) = std::env::var("OJAS_LTX_GGUF") else { return };
    let number = |n: &str, or: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let (steps, reloads) = (number("OJAS_LTX_STEPS", 5), number("OJAS_LTX_RELOADS", 3));
    let out = std::env::var("OJAS_LTX_OUT").ok();
    let peak = HostPeak::start();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;

    let t = std::time::Instant::now();
    let mut gpu = CudaGpu::new(0).unwrap();
    let ltx = LtxGpu::new(&mut gpu).unwrap();
    eprintln!("device and kernel families: {:.0} ms", ms(t));
    let t = std::time::Instant::now();
    let mut model = ltx.open_transformer(&path).unwrap();
    eprintln!("open: {:.0} ms, host peak {:.2} GiB", ms(t), peak.take());
    let t = std::time::Instant::now();
    ltx.transformer_load(&mut model).unwrap();
    let (free, total) = ltx.gpu.mem_info().unwrap();
    eprintln!("load {} bytes: {:.0} ms, host peak {:.2} GiB, card in use {} MiB", model.resident(), ms(t), peak.take(), (total - free) >> 20);

    // numbers with no pattern, the same in every run
    let noise = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed | 1;
        (0..len).map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }).collect()
    };
    let (v, a) = model.widths();
    let context = noise(1024 * (v + a), 3);
    let audio = noise(8 * 126 * 16, 2);
    for (stage, shape) in [(1, [16, 11, 20]), (2, [16, 22, 40])] {
        let video = noise(128 * shape.iter().product::<usize>(), 1);
        let x = StepIn { video: &video, video_shape: shape, audio: &audio, audio_shape: [8, 126, 16], sigma: 0.9, context: &context, fps: 24.0, first_frame: 0.0, layout: Default::default() };
        let mut took = Vec::new();
        let mut first: Option<Vec<u32>> = None;
        for _ in 0..steps {
            let t = std::time::Instant::now();
            let (v, a) = ltx.transformer_step(&mut model, &x).unwrap();
            took.push(ms(t));
            assert!(v.iter().chain(&a).all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0), "no output");
            let bits: Vec<u32> = v.iter().chain(&a).map(|x| x.to_bits()).collect();
            match &first {
                Some(f) => {
                    let differ = f.iter().zip(&bits).filter(|(a, b)| a != b).count();
                    if differ > 0 {
                        eprintln!("stage {stage}: a repeat differs in {differ} of {} values", bits.len());
                    }
                }
                None => first = Some(bits),
            }
        }
        if let (Some(dir), Some(f)) = (&out, &first) {
            std::fs::write(format!("{dir}/stage{stage}.f32"), f.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        eprintln!("stage {stage}: {} video tokens, ms per step {took:.0?}, host peak {:.2} GiB", shape.iter().product::<usize>(), peak.take());
    }

    for _ in 0..reloads {
        let t = std::time::Instant::now();
        let freed = ltx.transformer_unload(&mut model, u64::MAX).unwrap();
        let dropped = ms(t);
        let (free, total) = ltx.gpu.mem_info().unwrap();
        let t = std::time::Instant::now();
        ltx.transformer_load(&mut model).unwrap();
        eprintln!("drop {freed} bytes: {dropped:.0} ms, card then in use {} MiB; load: {:.0} ms", (total - free) >> 20, ms(t));
    }
    eprintln!("host peak while reloading {:.2} GiB", peak.take());
    mapped_now(&peak.mapped);
    eprintln!("mapped at any time: {:?}", peak.mapped.lock().unwrap());
}
