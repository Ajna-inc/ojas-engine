//! How many frames a second a detector gets through on frames already on the GPU, by batch
//! size: no decoding or copying in the timed loop.
//!
//! `detect_rate <model.onnx> <stream.h264> <seconds> <batch>...`

use anyhow::{ensure, Result};
use ojas_core::KernelRuntime;
use ojas_cuda::nvdec::{Codec, NvDecoder};
use ojas_cuda::CudaGpu;
use ojas_vision::gpu_pre::{DevFrame, PixFmt};
use ojas_vision::{DetectorCfg, Device, Runtime, RuntimeCfg};
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 5, "usage: detect_rate <model.onnx> <stream.h264> <seconds> <batch>...");
    let stream = std::fs::read(&a[2])?;
    let secs: f64 = a[3].parse()?;
    let mut gpu = CudaGpu::new(0)?;
    gpu.ensure_family("cnn")?;
    let gpu = Arc::new(gpu);
    let mut detector = Runtime::new(RuntimeCfg { threads: Some(4), device: Device::Cuda(0) })?.detector(&a[1], DetectorCfg { conf: 0.4, ..Default::default() })?;
    // 32 frames, kept in the decoder's ring: it is not fed again
    let mut dec = NvDecoder::new(gpu.clone(), Codec::H264, 64)?;
    let mut frames = Vec::new();
    for piece in stream.chunks(1024) {
        frames.extend(dec.decode(piece, 0, false)?);
        if frames.len() >= 32 {
            break;
        }
    }
    ensure!(frames.len() >= 32, "the stream is too short");
    let dev: Vec<DevFrame> = frames.iter().map(|f| DevFrame { ptr: f.ptr, pitch: f.pitch, w: f.w, h: f.h, fmt: PixFmt::Nv12 { uv_off: f.uv_off } }).collect();
    println!("{} input {}, {} head, frames {}x{}", a[1].rsplit('/').next().unwrap_or(""), detector.input_size(), detector.head(), dev[0].w, dev[0].h);
    for b in &a[4..] {
        let b: usize = b.parse()?;
        ensure!((1..=32).contains(&b), "batch 1 to 32");
        detector.run_device(&dev[..b])?;
        let (start, mut n, mut at) = (Instant::now(), 0usize, 0usize);
        while start.elapsed().as_secs_f64() < secs {
            if at + b > dev.len() {
                at = 0;
            }
            detector.run_device(&dev[at..at + b])?;
            at += b;
            n += b;
        }
        let t = start.elapsed().as_secs_f64();
        println!("batch {b:2}: {:6.0} frames/s, {:.2} ms a frame", n as f64 / t, 1e3 * t / n as f64);
    }
    Ok(())
}
