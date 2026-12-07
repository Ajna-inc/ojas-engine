//! Decodes an H.264 or H.265 Annex B file on the card's video decoder and writes NV12 frames in display
//! order, for comparing with a software decoder. Stops at the first frame the engine does not
//! decode whole.
//!
//! With `-` for the output nothing is copied back from the card, which times the decoding alone.
//! `OJAS_VIDEO_TILED=<file>` also writes the first decoded picture as it lies in video memory.
//! On Blackwell, H.264 uses application id 8: `OJAS_H264_LEGACY=1` for the older id 3,
//! `OJAS_H264_LAYOUT=blocks|columns` for the picture layout the newer setup asks for.
//!
//! usage: ojas-gpu-decode <in.h264|in.h265> <out.nv12|-> [frames]

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::{mem::Gpu, video::Video};
use ojas_video::picture::{Picture, Reorder};
use ojas_video::h265;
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
    let mut h264 = engine.h264_parser()?;
    let mut order = Reorder::default();
    let (mut frames, mut cycles, mut busy) = (0usize, 0u64, 0f64);
    let mut stopped = false;
    // `OJAS_VIDEO_DEPTH=n`: frames handed to the engine before the oldest is waited for
    let depth = std::env::var("OJAS_VIDEO_DEPTH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, ojas_gpu_rm::channel::VIDEO_QUEUE);
    let mut pending: std::collections::VecDeque<Picture> = Default::default();
    let mut finish = |engine: &mut Video, p: Picture, frames: &mut usize, order: &mut Reorder<Option<Vec<u8>>>, out: &mut Box<dyn Write>| -> Result<()> {
        let s = engine.complete().with_context(|| format!("frame {frames}"))?.context("nothing queued")?;
        let macroblocks = p.layout.width.div_ceil(16) * p.layout.height.div_ceil(16);
        if *frames == 0 {
            println!("{:?} {}x{} coded: {:?}", p.layout.codec, p.layout.width, p.layout.height, s);
        }
        // for H.265 the engine writes the count and the cycles but leaves both error words alone
        let errors = p.layout.codec.is_h264() && (s.macroblocks_in_error != 0 || s.error != 0);
        // written before the check, so that a first frame decoded wrong can be looked at
        if let (0, Ok(path)) = (*frames, std::env::var("OJAS_VIDEO_TILED")) {
            std::fs::write(&path, engine.read_tiled(&p)?).with_context(|| path.clone())?;
            println!("tiled picture: {path}, {} bytes a row, chroma at {:#x}", p.layout.pitch(), p.layout.chroma_offset());
        }
        // the newer H.264 path writes the error words and leaves the macroblock count at zero
        ensure!(!errors && (matches!(p.layout.codec, ojas_video::picture::Codec::H264New) || s.macroblocks_decoded == macroblocks), "frame {frames}: {s:?} of {macroblocks} macroblocks");
        cycles += u64::from(s.cycles);
        let frame = if keep { engine.read(&p)? } else { Vec::new() };
        for f in order.push(p.display, p.reorder, p.shown.then_some(frame)).into_iter().flatten() {
            out.write_all(&f)?;
        }
        *frames += 1;
        Ok(())
    };
    let mut submitted = 0usize;
    let start = std::time::Instant::now();
    let each = |p: Picture| {
        if submitted >= limit {
            stopped = true;
            anyhow::bail!("frame limit");
        }
        // a slot about to be written must have been read first, and the queue has its depth
        while pending.len() >= depth || (keep && pending.iter().any(|q| q.slot == p.slot)) {
            let q = pending.pop_front().context("queue")?;
            finish(&mut engine, q, &mut frames, &mut order, &mut out)?;
        }
        engine.submit(&p).with_context(|| format!("frame {submitted}"))?;
        pending.push_back(p);
        submitted += 1;
        Ok(())
    };
    let parsed = if args[0].ends_with("265") || args[0].ends_with("hevc") { h265::Decoder::new().decode(&stream, each) } else { h264.decode(&stream, each) };
    if !stopped {
        parsed?;
    }
    while let Some(q) = pending.pop_front() {
        finish(&mut engine, q, &mut frames, &mut order, &mut out)?;
    }
    busy += start.elapsed().as_secs_f64();
    for f in order.drain().into_iter().flatten() {
        out.write_all(&f)?;
    }
    out.flush()?;
    let all = start.elapsed().as_secs_f64();
    let what = if keep { "with read-back to the CPU and writing" } else { "overall, with parsing" };
    println!("card memory for the stream: {:.1} MB", engine.card_bytes() as f64 / 1e6);
    println!("{frames} frames at depth {depth}: {:.0} frames/s, {what}, {:.0} engine cycles a frame", frames as f64 / busy, cycles as f64 / frames.max(1) as f64);
    let _ = all;
    Ok(())
}
