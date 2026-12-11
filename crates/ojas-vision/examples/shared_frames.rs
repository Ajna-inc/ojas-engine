//! Decoder to detector, two ways. `host`: each frame is converted to full-size RGB, copied to
//! the CPU and uploaded again by the detector. `device`: the detector reads the decoder's frame
//! where it is, and only a small copy comes back (as a motion check needs). Both ways run on
//! the same frames first and their detections are compared.
//!
//! Each way is timed twice: `serial` decodes a batch and then detects on it in one thread, so
//! the decode engine idles while the detector works and the other way round; `overlapped`
//! decodes on a thread of its own, one batch ahead.
//!
//! `shared_frames <model.onnx> <stream.h264> <batch (cameras)> <seconds> [sample_every]`

use anyhow::{ensure, Context, Result};
use ojas_core::KernelRuntime;
use ojas_cuda::nvdec::{Codec, DecodedFrame, NvDecoder};
use ojas_cuda::CudaGpu;
use ojas_vision::gpu_pre::{frame_to_rgb8, DevFrame, PixFmt};
use ojas_vision::{Detection, DetectorCfg, Device, Frame, Runtime, RuntimeCfg};
use std::sync::Arc;
use std::time::Instant;

struct Camera {
    dec: NvDecoder,
    at: usize,
    seen: u64,
}

impl Camera {
    /// The next sampled frame, still on the device.
    fn next(&mut self, stream: &[u8], every: u64) -> Result<DecodedFrame> {
        let mut chosen = None;
        while chosen.is_none() {
            if self.at >= stream.len() {
                self.at = 0;
            }
            let to = (self.at + 1024).min(stream.len());
            for f in self.dec.decode(&stream[self.at..to], 0, false)? {
                self.seen += 1;
                if self.seen % every == 0 {
                    chosen = Some(f);
                }
            }
            self.at = to;
        }
        chosen.context("no frame")
    }
}

fn device_frame(f: &DecodedFrame) -> DevFrame {
    DevFrame { ptr: f.ptr, pitch: f.pitch, w: f.w, h: f.h, fmt: PixFmt::Nv12 { uv_off: f.uv_off } }
}

fn overlap(a: &Detection, b: &Detection) -> f32 {
    let w = (a.x1.min(b.x1) - a.x0.max(b.x0)).max(0.0);
    let h = (a.y1.min(b.y1) - a.y0.max(b.y0)).max(0.0);
    let both = w * h;
    both / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - both).max(1e-6)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 5, "usage: shared_frames <model.onnx> <stream.h264> <batch> <seconds> [sample_every]");
    let stream = std::fs::read(&a[2])?;
    let (batch, secs): (usize, f64) = (a[3].parse()?, a[4].parse()?);
    let every: u64 = a.get(5).map_or(Ok(3), |v| v.parse())?;
    let mut gpu = CudaGpu::new(0)?;
    gpu.ensure_family("cnn")?;
    let gpu = Arc::new(gpu);
    let mut detector = Runtime::new(RuntimeCfg { threads: Some(4), device: Device::Cuda(0) })?.detector(&a[1], DetectorCfg { conf: 0.4, ..Default::default() })?;
    println!("{} head on {}, batch {batch}", detector.head(), detector.backend());
    let mut cameras: Vec<Camera> = (0..batch).map(|_| Ok(Camera { dec: NvDecoder::new(gpu.clone(), Codec::H264, 16)?, at: 0, seen: 0 })).collect::<Result<_>>()?;
    let (mut scratch, mut small) = (None, None);
    let mut rgb: Vec<Vec<u8>> = vec![Vec::new(); batch];
    let mut thumb = Vec::new();

    // the same frames both ways
    let (mut host_boxes, mut dev_boxes, mut matched) = (0usize, 0usize, 0usize);
    let mut worst = 0f32;
    for _ in 0..25 {
        let frames: Vec<DecodedFrame> = cameras.iter_mut().map(|c| c.next(&stream, every)).collect::<Result<_>>()?;
        let dev: Vec<DevFrame> = frames.iter().map(device_frame).collect();
        for (d, out) in dev.iter().zip(rgb.iter_mut()) {
            frame_to_rgb8(&*gpu, d, 1, &mut scratch, out)?;
        }
        let host: Vec<Frame> = dev.iter().zip(&rgb).map(|(d, p)| Frame::Rgb8 { w: d.w, h: d.h, data: p }).collect();
        let x = detector.run(&host)?;
        let y = detector.run_device(&dev)?;
        for (x, y) in x.iter().zip(&y) {
            host_boxes += x.len();
            dev_boxes += y.len();
            for b in x {
                if let Some(c) = y.iter().find(|c| c.class == b.class && overlap(b, c) > 0.99) {
                    matched += 1;
                    worst = worst.max((b.score - c.score).abs());
                }
            }
        }
    }
    println!("same frames: {host_boxes} boxes by the host path, {dev_boxes} by the device path, {matched} the same, scores differ by at most {worst:.4}");

    // the overlapped runs convert on a handle of their own: the decoder thread is using the other
    let mut own = CudaGpu::new(0)?;
    own.ensure_family("cnn")?;
    for (way, overlapped) in [("host", false), ("device", false), ("host", true), ("device", true), ("host", true), ("device", true)] {
        let (mut n, mut wait, mut copy, mut detect) = (0usize, 0f64, 0f64, 0f64);
        let converter: &CudaGpu = if overlapped { &own } else { &gpu };
        let mut work = |dev: &[DevFrame], copy: &mut f64, detect: &mut f64| -> Result<()> {
            let t = Instant::now();
            if way == "host" {
                for (d, out) in dev.iter().zip(rgb.iter_mut()) {
                    frame_to_rgb8(converter, d, 1, &mut scratch, out)?;
                }
            } else {
                for d in dev {
                    frame_to_rgb8(converter, d, 8, &mut small, &mut thumb)?;
                }
            }
            *copy += t.elapsed().as_secs_f64();
            let t = Instant::now();
            if way == "host" {
                let host: Vec<Frame> = dev.iter().zip(&rgb).map(|(d, p)| Frame::Rgb8 { w: d.w, h: d.h, data: p }).collect();
                detector.run(&host)?;
            } else {
                detector.run_device(dev)?;
            }
            *detect += t.elapsed().as_secs_f64();
            Ok(())
        };
        let mut next = || -> Result<Vec<DevFrame>> { cameras.iter_mut().map(|c| Ok(device_frame(&c.next(&stream, every)?))).collect() };
        let start = Instant::now();
        if overlapped {
            // one batch waiting and one being decoded behind the one in the detector: a frame
            // is at most three samples old, well inside the decoder's ring of 16
            ensure!(every <= 4, "overlapped runs need sample_every of at most 4");
            let (send, receive) = std::sync::mpsc::sync_channel::<Result<Vec<DevFrame>>>(1);
            std::thread::scope(|scope| -> Result<()> {
                scope.spawn(move || while send.send(next()).is_ok() {});
                let receive = receive;
                while start.elapsed().as_secs_f64() < secs {
                    let t = Instant::now();
                    let dev = receive.recv()??;
                    wait += t.elapsed().as_secs_f64();
                    work(&dev, &mut copy, &mut detect)?;
                    n += dev.len();
                }
                Ok(())
            })?;
        } else {
            while start.elapsed().as_secs_f64() < secs {
                let t = Instant::now();
                let dev = next()?;
                wait += t.elapsed().as_secs_f64();
                work(&dev, &mut copy, &mut detect)?;
                n += dev.len();
            }
        }
        let total = start.elapsed().as_secs_f64();
        let each = |s: f64| 1e3 * s / n as f64;
        let how = if overlapped { "overlapped" } else { "serial" };
        println!("{way:6} {how:10}: {:6.1} analysed frames/s ({:4.0} decoded); per frame: waiting for decode {:.2} ms, copy down {:.2} ms, detect {:.2} ms", n as f64 / total, (n as u64 * every) as f64 / total, each(wait), each(copy), each(detect));
    }
    Ok(())
}
