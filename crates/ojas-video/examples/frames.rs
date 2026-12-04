//! Parses an H.264 or H.265 Annex B file and prints what the decoder engine would be given, no
//! GPU.
//!
//! usage: frames <in.h264|in.h265> [lines]

use ojas_video::{h264, h265, picture::Picture};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let name = args.first().ok_or_else(|| anyhow::anyhow!("usage: frames <in.h264|in.h265> [lines]"))?;
    let stream = std::fs::read(name)?;
    let lines: u32 = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(8);
    let mut frames = 0;
    let each = |p: Picture| {
        if p.index < lines {
            let held: Vec<usize> = (0..p.referenced.len()).filter(|&i| p.referenced[i]).collect();
            println!("{:4} key {} slot {:2} refs {held:?} order {:?} reorder {} bytes {} {}x{} crop {:?}", p.index, p.key as u8, p.slot, p.display, p.reorder, p.stream.len(), p.layout.width, p.layout.height, p.crop);
        }
        frames += 1;
        Ok(())
    };
    if name.ends_with("265") || name.ends_with("hevc") {
        h265::Decoder::new().decode(&stream, each)?;
    } else {
        h264::Decoder::new().decode(&stream, each)?;
    }
    println!("{frames} frames");
    Ok(())
}
