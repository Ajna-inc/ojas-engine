//! What one camera costs on a plain multi-camera path: its own thread, GPU handle and
//! decoder with a 16-frame ring, and every sampled frame converted to full-size RGB and
//! copied to the CPU.
//!
//! `camera_path <stream.h264> <cameras> <seconds> <sample_every (0: decode only)> [fps] [warm]`
//! (`fps`: each camera is fed no faster than this, as a live one is, 0 for flat out;
//! `warm`: the kernels are compiled once before the cameras open)

use anyhow::Result;
use ojas_core::KernelRuntime;
use ojas_cuda::nvdec::{Codec, NvDecoder};
use ojas_cuda::CudaGpu;
use ojas_vision::gpu_pre::{frame_to_rgb8, DevFrame, PixFmt};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let stream = Arc::new(std::fs::read(&a[1])?);
    let (cams, secs, every): (usize, f64, u64) = (a[2].parse()?, a[3].parse()?, a[4].parse()?);
    let fps: f64 = a.get(5).map_or(Ok(0.0), |v| v.parse())?;
    let ready = Arc::new(Barrier::new(cams));
    if a.get(6).is_some_and(|v| v == "warm") {
        CudaGpu::new(0)?.ensure_family("cnn")?;
    }
    let opening = Instant::now();
    let threads: Vec<_> = (0..cams)
        .map(|i| {
            let (stream, ready) = (stream.clone(), ready.clone());
            std::thread::spawn(move || -> Result<(u64, u64, f64, f64, usize)> {
                let t = Instant::now();
                let mut gpu = CudaGpu::new(0)?;
                gpu.ensure_family("cnn")?;
                let gpu = Arc::new(gpu);
                let mut dec = NvDecoder::new(gpu.clone(), Codec::H264, 16)?;
                let open = t.elapsed().as_secs_f64();
                ready.wait();
                let (mut scratch, mut rgb) = (None, Vec::new());
                let (mut frames, mut sampled, mut converting, mut width) = (0u64, 0u64, 0f64, 0usize);
                let mut at = (i * 997 * 4096) % stream.len();
                let begun = Instant::now();
                let end = begun + Duration::from_secs_f64(secs);
                while Instant::now() < end {
                    if at >= stream.len() {
                        at = 0;
                    }
                    let to = (at + 4096).min(stream.len());
                    for f in dec.decode(&stream[at..to], 0, false)? {
                        frames += 1;
                        width = f.w;
                        if every > 0 && frames % every == 0 {
                            let t = Instant::now();
                            let df = DevFrame { ptr: f.ptr, pitch: f.pitch, w: f.w, h: f.h, fmt: PixFmt::Nv12 { uv_off: f.uv_off } };
                            frame_to_rgb8(&*gpu, &df, 1, &mut scratch, &mut rgb)?;
                            converting += t.elapsed().as_secs_f64();
                            sampled += 1;
                        }
                    }
                    at = to;
                    if fps > 0.0 {
                        std::thread::sleep((begun + Duration::from_secs_f64(frames as f64 / fps)).saturating_duration_since(Instant::now()));
                    }
                }
                Ok((frames, sampled, converting, open, width))
            })
        })
        .collect();
    let (mut frames, mut sampled, mut converting, mut open, mut width) = (0, 0, 0.0, 0f64, 0);
    for t in threads {
        let r = t.join().expect("camera thread")?;
        (frames, sampled, converting, open, width) = (frames + r.0, sampled + r.1, converting + r.2, open.max(r.3), r.4);
    }
    println!(
        "{cams} cameras ({width} wide), sample every {every}: {:.0} frames/s = {:.0} cameras at 15 fps; {:.0} sampled/s, {:.2} ms each to RGB on the CPU; slowest camera opened in {:.2} s; all done in {:.1} s",
        frames as f64 / secs,
        frames as f64 / secs / 15.0,
        sampled as f64 / secs,
        1e3 * converting / sampled.max(1) as f64,
        open,
        opening.elapsed().as_secs_f64()
    );
    Ok(())
}
