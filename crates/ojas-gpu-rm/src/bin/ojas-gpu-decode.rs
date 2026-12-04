//! Decodes an H.264 or H.265 Annex B file on the card's video decoder and writes NV12 frames in display
//! order, for comparing with a software decoder. Stops at the first frame the engine does not
//! decode whole.
//!
//! With `-` for the output nothing is copied back from the card, which times the decoding alone.
//! `OJAS_VIDEO_TILED=<file>` also writes the first decoded picture as it lies in video memory.
//!
//! usage: ojas-gpu-decode <in.h264|in.h265> <out.nv12|-> [frames]

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::{mem::Gpu, video::Video};
use ojas_video::picture::{Codec, Picture, Reorder};
use ojas_video::{h264, h265};
use std::io::Write;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "usage: ojas-gpu-decode <in.h264|in.h265> <out.nv12|-> [frames]");
    let limit: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(usize::MAX);
    let stream = std::fs::read(&args[0]).with_context(|| args[0].clone())?;
    let keep = args[1] != "-";
    let mut out: Box<dyn Write> = if !keep { Box::new(std::io::sink()) } else { Box::new(std::io::BufWriter::new(std::fs::File::create(&args[1])?)) };
    let gpu = Gpu::open(0)?;
    let mut engine = Video::new(&gpu)?;
    let mut order = Reorder::default();
    let (mut frames, mut cycles, mut busy) = (0usize, 0u64, 0f64);
    let mut stopped = false;
    let start = std::time::Instant::now();
    let each = |p: Picture| {
        if frames >= limit {
            stopped = true;
            anyhow::bail!("frame limit");
        }
        let t = std::time::Instant::now();
        let s = engine.decode(&p).with_context(|| format!("frame {frames}"))?;
        busy += t.elapsed().as_secs_f64();
        let macroblocks = p.layout.width.div_ceil(16) * p.layout.height.div_ceil(16);
        if frames == 0 {
            println!("{:?} {}x{} coded: {:?}", p.layout.codec, p.layout.width, p.layout.height, s);
        }
        // for H.265 the engine writes the count and the cycles but leaves both error words alone
        let errors = p.layout.codec == Codec::H264 && (s.macroblocks_in_error != 0 || s.error != 0);
        ensure!(!errors && s.macroblocks_decoded == macroblocks, "frame {frames}: {s:?} of {macroblocks} macroblocks");
        cycles += u64::from(s.cycles);
        if let (0, Ok(path)) = (frames, std::env::var("OJAS_VIDEO_TILED")) {
            std::fs::write(&path, engine.read_tiled(&p)?).with_context(|| path.clone())?;
            println!("tiled picture: {path}, {} bytes a row, chroma at {:#x}", p.layout.pitch(), p.layout.chroma_offset());
        }
        let frame = if keep { engine.read(&p)? } else { Vec::new() };
        for f in order.push(p.display, p.reorder, p.shown.then_some(frame)).into_iter().flatten() {
            out.write_all(&f)?;
        }
        frames += 1;
        Ok(())
    };
    let parsed = if args[0].ends_with("265") || args[0].ends_with("hevc") { h265::Decoder::new().decode(&stream, each) } else { h264::Decoder::new().decode(&stream, each) };
    if !stopped {
        parsed?;
    }
    for f in order.drain().into_iter().flatten() {
        out.write_all(&f)?;
    }
    out.flush()?;
    let all = start.elapsed().as_secs_f64();
    let what = if keep { "with read-back to the CPU and writing" } else { "overall, with parsing" };
    println!("card memory for the stream: {:.1} MB", engine.card_bytes() as f64 / 1e6);
    println!("{frames} frames: {:.0} frames/s decoding, {:.0} {what}, {:.0} engine cycles a frame", frames as f64 / busy, frames as f64 / all, cycles as f64 / frames.max(1) as f64);
    Ok(())
}
