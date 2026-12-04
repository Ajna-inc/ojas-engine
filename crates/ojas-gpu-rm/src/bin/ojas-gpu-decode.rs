//! Decodes an H.264 Annex B file on the card's video decoder and writes NV12 frames in display
//! order, for comparing with a software decoder. Stops at the first frame the engine does not
//! decode whole.
//!
//! usage: ojas-gpu-decode <in.h264> <out.nv12|-> [frames]

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::{mem::Gpu, video::H264};
use ojas_video::h264::{Decoder, Reorder};
use std::io::Write;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "usage: ojas-gpu-decode <in.h264> <out.nv12|-> [frames]");
    let limit: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(usize::MAX);
    let stream = std::fs::read(&args[0]).with_context(|| args[0].clone())?;
    let mut out: Box<dyn Write> = if args[1] == "-" { Box::new(std::io::sink()) } else { Box::new(std::io::BufWriter::new(std::fs::File::create(&args[1])?)) };
    let gpu = Gpu::open(0)?;
    let mut engine = H264::new(&gpu)?;
    let mut order = Reorder::default();
    let (mut frames, mut cycles, mut busy) = (0usize, 0u64, 0f64);
    let mut stopped = false;
    let start = std::time::Instant::now();
    let parsed = Decoder::new().decode(&stream, |p| {
        if frames >= limit {
            stopped = true;
            anyhow::bail!("frame limit");
        }
        let t = std::time::Instant::now();
        let s = engine.decode(&p).with_context(|| format!("frame {frames}"))?;
        busy += t.elapsed().as_secs_f64();
        let all = p.layout.width_mbs * p.layout.height_mbs;
        if frames == 0 {
            println!("{}x{} coded, {} slice(s): {:?}", p.layout.width_mbs * 16, p.layout.height_mbs * 16, p.slices.len(), s);
        }
        ensure!(s.macroblocks_in_error == 0 && s.error == 0 && s.macroblocks_decoded == all, "frame {frames}: {s:?}, expected {all} macroblocks");
        cycles += u64::from(s.cycles);
        let frame = engine.read(&p)?;
        for f in order.push(p.display, p.reorder, frame) {
            out.write_all(&f)?;
        }
        frames += 1;
        Ok(())
    });
    if !stopped {
        parsed?;
    }
    for f in order.drain() {
        out.write_all(&f)?;
    }
    out.flush()?;
    let all = start.elapsed().as_secs_f64();
    println!("{frames} frames: {:.0} frames/s decoding, {:.0} with read-back to the CPU, {:.0} engine cycles a frame", frames as f64 / busy, frames as f64 / all, cycles as f64 / frames.max(1) as f64);
    Ok(())
}
