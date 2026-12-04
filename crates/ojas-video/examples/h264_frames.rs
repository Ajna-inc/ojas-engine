//! Parses an H.264 Annex B file and prints what the decoder engine would be given, no GPU.
//!
//! usage: h264_frames <in.h264> [lines]

use ojas_video::h264::Decoder;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stream = std::fs::read(args.first().ok_or_else(|| anyhow::anyhow!("usage: h264_frames <in.h264> [lines]"))?)?;
    let lines: u32 = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(8);
    let mut frames = 0;
    Decoder::new().decode(&stream, |p| {
        if p.index < lines {
            let held: Vec<usize> = (0..p.referenced.len()).filter(|&i| p.referenced[i]).collect();
            println!("{:4} idr {} slot {:2} refs {held:?} shown {:?} reorder {} slices {} bytes {} {}x{} crop {:?}", p.index, p.idr as u8, p.slot, p.display, p.reorder, p.slices.len(), p.stream.len(), p.layout.width_mbs * 16, p.layout.height_mbs * 16, p.crop);
        }
        frames += 1;
        Ok(())
    })?;
    println!("{frames} frames");
    Ok(())
}
