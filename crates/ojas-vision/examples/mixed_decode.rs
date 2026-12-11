//! One detector fed by several video decoders at once: the card's own decoder (frames stay on
//! the device), software decoding on the processor, and another graphics adapter through VA-API.
//! The last two run in `ffmpeg` processes that hand over only the sampled frames as NV12; each
//! is uploaded on its own thread, ahead of the detector.
//!
//! `mixed_decode <model.onnx> <video.mp4> <stream.h264> <ffmpeg> <seconds> <sample_every> <batch>
//!  <card decoders> <processor decoders> <vaapi decoders> [render node]`
//!
//! `<video.mp4>` and `<stream.h264>` are the same video; `MIXED_THREADS` limits each software
//! decoder's threads. `MIXED_CHECK=1` first compares the
//! detections on the same frames from all three.

use anyhow::{ensure, Context, Result};
use ojas_core::KernelRuntime;
use ojas_cuda::nvdec::{Codec, DecodedFrame, NvDecoder};
use ojas_cuda::CudaGpu;
use ojas_vision::gpu_pre::{DevFrame, PixFmt};
use ojas_vision::{Detection, DetectorCfg, Device, Runtime, RuntimeCfg};
use std::collections::VecDeque;
use std::io::Read;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Frames a software decoder may have waiting for the detector.
const SLOTS: usize = 8;
/// Frames a card decoder may have waiting: they stay in its ring of 16, so `2 * every` must be below that.
const CARD_SLOTS: usize = 2;
const W: usize = 1920;
const H: usize = 1080;
const BYTES: usize = W * H * 3 / 2;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Card,
    Processor,
    Vaapi,
}

struct Ready {
    from: usize,
    slot: usize,
    frame: DevFrame,
}

struct Camera {
    dec: NvDecoder,
    stream: Arc<Vec<u8>>,
    at: usize,
    seen: u64,
    /// sampled frames already decoded: one piece of the stream can finish more than one
    waiting: VecDeque<DecodedFrame>,
}

impl Camera {
    fn new(gpu: Arc<CudaGpu>, stream: Arc<Vec<u8>>) -> Result<Camera> {
        Ok(Camera { dec: NvDecoder::new(gpu, Codec::H264, 16)?, stream, at: 0, seen: 0, waiting: VecDeque::new() })
    }

    fn next(&mut self, every: u64) -> Result<DecodedFrame> {
        while self.waiting.is_empty() {
            if self.at >= self.stream.len() {
                self.at = 0;
            }
            let to = (self.at + 1024).min(self.stream.len());
            for f in self.dec.decode(&self.stream[self.at..to], 0, false)? {
                if self.seen % every == 0 {
                    self.waiting.push_back(f);
                }
                self.seen += 1;
            }
            self.at = to;
        }
        self.waiting.pop_front().context("no frame")
    }
}

struct Software {
    child: Child,
    out: ChildStdout,
}

impl Software {
    fn new(ffmpeg: &str, video: &str, every: u64, node: Option<&str>) -> Result<Software> {
        // below the detector and the card's decoder threads when the processor is short
        let mut c = Command::new("nice");
        c.args(["-n", "10", ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]);
        if let (None, Ok(threads)) = (node, std::env::var("MIXED_THREADS")) {
            c.args(["-threads", &threads]);
        }
        if let Some(node) = node {
            c.args(["-hwaccel", "vaapi", "-hwaccel_device", node, "-hwaccel_output_format", "vaapi"]);
        }
        let mut filter = format!("select=not(mod(n\\,{every}))");
        if node.is_some() {
            filter.push_str(",hwdownload,format=nv12");
        }
        c.args(["-stream_loop", "-1", "-i", video, "-an", "-vf", &filter, "-fps_mode", "passthrough", "-pix_fmt", "nv12", "-f", "rawvideo", "-"]);
        let mut child = c.stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn().context("starting ffmpeg")?;
        let out = child.stdout.take().context("no pipe")?;
        Ok(Software { child, out })
    }
}

impl Drop for Software {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn on_card(f: &DecodedFrame) -> DevFrame {
    DevFrame { ptr: f.ptr, pitch: f.pitch, w: f.w, h: f.h, fmt: PixFmt::Nv12 { uv_off: f.uv_off } }
}

fn uploaded(ptr: u64) -> DevFrame {
    DevFrame { ptr, pitch: W, w: W, h: H, fmt: PixFmt::Nv12 { uv_off: W * H } }
}

struct Job {
    kind: Kind,
    ffmpeg: String,
    video: String,
    node: String,
    every: u64,
    stream: Arc<Vec<u8>>,
}

fn produce(job: Job, from: usize, free: Receiver<usize>, ready: Sender<Ready>, stop: &AtomicBool) -> Result<()> {
    let mut gpu = CudaGpu::new(0)?;
    gpu.ensure_family("cnn")?;
    let gpu = Arc::new(gpu);
    if job.kind == Kind::Card {
        let mut camera = Camera::new(gpu.clone(), job.stream)?;
        while let Ok(slot) = free.recv() {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let frame = on_card(&camera.next(job.every)?);
            if ready.send(Ready { from, slot, frame }).is_err() {
                break;
            }
        }
        return Ok(());
    }
    let mut software = Software::new(&job.ffmpeg, &job.video, job.every, (job.kind == Kind::Vaapi).then_some(job.node.as_str()))?;
    let mut host = Vec::new();
    let mut card = Vec::new();
    for _ in 0..SLOTS {
        host.push(gpu.alloc_pinned(BYTES)?);
        card.push(gpu.alloc_bytes(BYTES)?);
    }
    while let Ok(slot) = free.recv() {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        software.out.read_exact(host[slot].as_mut_slice().map_err(|e| anyhow::anyhow!("pinned: {e:?}"))?).context("ffmpeg stopped")?;
        gpu.upload_pinned_async(&host[slot], &mut card[slot])?;
        gpu.sync()?;
        let frame = uploaded(gpu.device_ptr(&card[slot]));
        if ready.send(Ready { from, slot, frame }).is_err() {
            break;
        }
    }
    // the detector may still be reading these buffers: wait until it has let go of the channel
    while free.recv().is_ok() {}
    Ok(())
}

fn overlap(a: &Detection, b: &Detection) -> f32 {
    let w = (a.x1.min(b.x1) - a.x0.max(b.x0)).max(0.0);
    let h = (a.y1.min(b.y1) - a.y0.max(b.y0)).max(0.0);
    let both = w * h;
    both / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - both).max(1e-6)
}

/// Busy and total processor time so far, in ticks.
fn processor() -> Result<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/stat")?;
    let v: Vec<u64> = text.lines().next().context("empty /proc/stat")?.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
    let total: u64 = v.iter().take(8).sum();
    Ok((total - v[3] - v[4], total))
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 11, "usage: mixed_decode <model> <video.mp4> <stream.h264> <ffmpeg> <seconds> <every> <batch> <card> <processor> <vaapi> [render node]");
    let (video, ffmpeg) = (a[2].clone(), a[4].clone());
    let stream = Arc::new(std::fs::read(&a[3])?);
    let secs: f64 = a[5].parse()?;
    let every: u64 = a[6].parse()?;
    let batch: usize = a[7].parse()?;
    let counts: [usize; 3] = [a[8].parse()?, a[9].parse()?, a[10].parse()?];
    let node = a.get(11).cloned().unwrap_or_else(|| "/dev/dri/renderD128".into());
    ensure!(every >= 1 && (CARD_SLOTS as u64 + 1) * every < 16, "sample_every must be 1..5");
    let mut detector = Runtime::new(RuntimeCfg { threads: Some(4), device: Device::Cuda(0) })?.detector(&a[1], DetectorCfg { conf: 0.4, ..Default::default() })?;

    if std::env::var("MIXED_CHECK").is_ok_and(|v| v == "1") {
        let mut gpu = CudaGpu::new(0)?;
        gpu.ensure_family("cnn")?;
        let gpu = Arc::new(gpu);
        for (name, hardware) in [("processor", None), ("vaapi", Some(node.as_str()))] {
            let mut camera = Camera::new(gpu.clone(), stream.clone())?;
            let mut software = Software::new(&ffmpeg, &video, 1, hardware)?;
            let mut host = vec![0u8; BYTES];
            let mut buf = gpu.alloc_bytes(BYTES)?;
            let (mut x_n, mut y_n, mut same, mut worst) = (0, 0, 0, 0f32);
            for _ in 0..100 {
                let f = camera.next(1)?;
                ensure!(f.w == W && f.h == H, "the check needs a 1920x1080 video, got {}x{}", f.w, f.h);
                software.out.read_exact(&mut host)?;
                gpu.write_bytes(&mut buf, 0, &host)?;
                gpu.sync()?;
                let x = detector.run_device(&[on_card(&f)])?.remove(0);
                let y = detector.run_device(&[uploaded(gpu.device_ptr(&buf))])?.remove(0);
                x_n += x.len();
                y_n += y.len();
                for b in &x {
                    if let Some(c) = y.iter().find(|c| c.class == b.class && overlap(b, c) > 0.99) {
                        same += 1;
                        worst = worst.max((b.score - c.score).abs());
                    }
                }
            }
            println!("check {name}: {x_n} boxes from the card's decoder, {y_n} from {name}, {same} the same, scores differ by at most {worst:.4}");
        }
    }

    let stop = AtomicBool::new(false);
    let (ready_send, ready) = channel::<Ready>();
    std::thread::scope(|scope| -> Result<()> {
        let mut free = Vec::new();
        let mut kinds = Vec::new();
        for (kind, count) in [Kind::Card, Kind::Processor, Kind::Vaapi].into_iter().zip(counts) {
            for _ in 0..count {
                let from = kinds.len();
                let (send, receive) = channel();
                for slot in 0..if kind == Kind::Card { CARD_SLOTS } else { SLOTS } {
                    send.send(slot)?;
                }
                free.push(send);
                kinds.push(kind);
                let job = Job { kind, ffmpeg: ffmpeg.clone(), video: video.clone(), node: node.clone(), every, stream: stream.clone() };
                let (ready, stop) = (ready_send.clone(), &stop);
                scope.spawn(move || {
                    if let Err(e) = produce(job, from, receive, ready, stop) {
                        if !stop.load(Ordering::Relaxed) {
                            eprintln!("decoder {from}: {e:#}");
                        }
                    }
                });
            }
        }
        drop(ready_send);
        let warm = 4.0;
        let start = Instant::now();
        let mut measured: Option<(Instant, (u64, u64))> = None;
        let mut frames = vec![0usize; kinds.len()];
        let (mut batches, mut busy) = (0usize, 0f64);
        let mut result = Ok(());
        while start.elapsed().as_secs_f64() < warm + secs {
            let first = match ready.recv_timeout(Duration::from_secs(20)) {
                Ok(r) => r,
                Err(RecvTimeoutError::Timeout) => {
                    result = Err(anyhow::anyhow!("no frame for 20 s"));
                    break;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    result = Err(anyhow::anyhow!("every decoder stopped"));
                    break;
                }
            };
            let mut got = vec![first];
            let linger = Instant::now() + Duration::from_millis(10);
            while got.len() < batch {
                match ready.recv_timeout(linger.saturating_duration_since(Instant::now())) {
                    Ok(r) => got.push(r),
                    Err(_) => break,
                }
            }
            if measured.is_none() && start.elapsed().as_secs_f64() >= warm {
                measured = Some((Instant::now(), processor()?));
            }
            let dev: Vec<DevFrame> = got.iter().map(|r| r.frame).collect();
            let t = Instant::now();
            if let Err(e) = detector.run_device(&dev) {
                result = Err(e);
                break;
            }
            if measured.is_some() {
                busy += t.elapsed().as_secs_f64();
                batches += 1;
                for r in &got {
                    frames[r.from] += 1;
                }
            }
            for r in got {
                let _ = free[r.from].send(r.slot);
            }
        }
        stop.store(true, Ordering::Relaxed);
        let end = (Instant::now(), processor()?);
        drop(free);
        drop(ready);
        result?;
        let (since, before) = measured.context("nothing measured")?;
        let wall = end.0.duration_since(since).as_secs_f64();
        let of = |kind: Kind| frames.iter().zip(&kinds).filter(|(_, k)| **k == kind).map(|(n, _)| *n).sum::<usize>() as f64 / wall;
        let total: usize = frames.iter().sum();
        println!(
            "card {} processor {} vaapi {}: {:5.1} detections of frames/s (card {:5.1}, processor {:5.1}, vaapi {:5.1}); {:4.0} frames/s decoded; mean batch {:.1}; detector busy {:2.0}%; processor busy {:2.0}%",
            counts[0], counts[1], counts[2], total as f64 / wall, of(Kind::Card), of(Kind::Processor), of(Kind::Vaapi),
            total as f64 * every as f64 / wall, total as f64 / batches as f64, 100.0 * busy / wall,
            100.0 * (end.1 .0 - before.0) as f64 / (end.1 .1 - before.1).max(1) as f64
        );
        Ok(())
    })
}
