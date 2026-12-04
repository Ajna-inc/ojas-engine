//! H.264 and H.265 decoding on the card's video decoder (NVDEC), one frame at a time. The
//! stream is parsed by `ojas-video`; this holds the buffers and tells the engine where they are.
//!
//! Ampere (`C7B0`) is run on hardware. On Blackwell consumer parts (`CFB0`) nothing has run:
//!
//! - H.265 sends what tinygrad sends there: the methods of Ampere, one further buffer at method
//!   0x4dc and a few bytes behind the public setup ([`h265::blackwell_tail`]).
//! - H.264 sends exactly what Ampere sends (application id 3, `nvdec_h264_pic_s`). No public
//!   source drives H.264 on this class; nvrm reports NVIDIA's library using application id 8
//!   with a layout of its own for progressive pictures, and id 3 for interlaced ones.
//! - Pictures are assumed to come in the same block-linear layout as on Ampere, as tinygrad's
//!   H.265 de-tiling does on both. The setups name no other plane layout.

use crate::arch::Generation;
use crate::channel::{CopyChannel, VideoChannel};
use crate::mem::{Gpu, HostBuffer, VramBuffer};
use anyhow::{ensure, Context, Result};
use ojas_video::picture::{Codec, Layout, Picture, H264_SLICE_OFFSETS, H265_SCALING_LIST, H265_TILE_SIZES, SETUP_BYTES, SLOTS};
use ojas_video::{h264, h265, tiled};

// NVC7B0 methods (clc7b0.h)
const SET_APPLICATION_ID: u32 = 0x200;
const EXECUTE: u32 = 0x300;
const SET_CONTROL_PARAMS: u32 = 0x400;
const SET_DRV_PIC_SETUP_OFFSET: u32 = 0x404;
const SET_IN_BUF_BASE_OFFSET: u32 = 0x408;
const SET_PICTURE_INDEX: u32 = 0x40c;
const SET_SLICE_OFFSETS_BUF_OFFSET: u32 = 0x410;
const SET_COLOC_DATA_OFFSET: u32 = 0x414;
const SET_HISTORY_OFFSET: u32 = 0x418;
const SET_NVDEC_STATUS_OFFSET: u32 = 0x424;
const SET_PICTURE_LUMA_OFFSET0: u32 = 0x430;
const SET_PICTURE_CHROMA_OFFSET0: u32 = 0x474;
const H264_SET_MBHIST_BUF_OFFSET: u32 = 0x500;
const HEVC_SET_SCALING_LIST_OFFSET: u32 = 0x580;
const HEVC_SET_TILE_SIZES_OFFSET: u32 = 0x584;
const HEVC_SET_FILTER_BUFFER_OFFSET: u32 = 0x588;
const HEVC_SET_INTRA_TOP_BUF_OFFSET: u32 = 0x4c8;
/// Blackwell consumer parts only; the public headers do not name it (tinygrad writes it).
const HEVC_SET_BLACKWELL_BUF_OFFSET: u32 = 0x4dc;

// the engine's report goes after the setup, in the same buffer
const STATUS: usize = SETUP_BYTES;
const SETUP_BUFFER: usize = 2 * 4096;
const SMALLEST_STREAM: usize = 1 << 20;
/// Kept free past the stream, which the engine may read ahead into.
const STREAM_SLACK: usize = 4096;

/// What the engine reported about one frame.
#[derive(Copy, Clone, Debug)]
pub struct Status {
    pub macroblocks_decoded: u32,
    pub macroblocks_in_error: u32,
    pub cycles: u32,
    pub error: u32,
}

struct Buffers<'g> {
    layout: Layout,
    pictures: Vec<VramBuffer<'g>>,
    motion: VramBuffer<'g>,
    /// H.264: macroblock history and history. H.265: the filter buffer.
    work: Vec<VramBuffer<'g>>,
    setup: HostBuffer<'g>,
    out: HostBuffer<'g>,
}

/// Where a frame's buffers are in the GPU's address space.
struct Addresses {
    setup: u64,
    stream: u64,
    pictures: Vec<u64>,
    motion: u64,
    /// As `Buffers::work`.
    work: Vec<u64>,
}

/// The decoder methods of one frame.
fn frame_methods(generation: Generation, p: &Picture, a: &Addresses) -> Result<Vec<(u32, u32)>> {
    let base = a.setup;
    let application = match p.layout.codec {
        Codec::H264 => h264::APPLICATION_ID,
        Codec::H265 => h265::APPLICATION_ID,
    };
    let mut methods = vec![
        (SET_APPLICATION_ID, application),
        (SET_CONTROL_PARAMS, p.control),
        (SET_DRV_PIC_SETUP_OFFSET, page(base)?),
        (SET_IN_BUF_BASE_OFFSET, page(a.stream)?),
    ];
    let current = usize::from(p.slot);
    for slot in 0..SLOTS {
        // slots holding nothing this frame refers to name the frame itself
        let picture = a.pictures[if p.referenced[slot] { slot } else { current }];
        methods.push((SET_PICTURE_LUMA_OFFSET0 + 4 * slot as u32, page(picture)?));
        methods.push((SET_PICTURE_CHROMA_OFFSET0 + 4 * slot as u32, page(picture + p.layout.chroma_offset() as u64)?));
    }
    methods.extend([
        (SET_COLOC_DATA_OFFSET, page(a.motion)?),
        (SET_NVDEC_STATUS_OFFSET, page(base + STATUS as u64)?),
        (SET_PICTURE_INDEX, p.index),
    ]);
    match p.layout.codec {
        Codec::H264 => methods.extend([
            (SET_SLICE_OFFSETS_BUF_OFFSET, page(base + H264_SLICE_OFFSETS as u64)?),
            (H264_SET_MBHIST_BUF_OFFSET, page(a.work[0])?),
            (SET_HISTORY_OFFSET, page(a.work[1])?),
        ]),
        Codec::H265 => methods.extend([
            (HEVC_SET_SCALING_LIST_OFFSET, page(base + H265_SCALING_LIST as u64)?),
            (HEVC_SET_TILE_SIZES_OFFSET, page(base + H265_TILE_SIZES as u64)?),
            (HEVC_SET_FILTER_BUFFER_OFFSET, page(a.work[0])?),
            (HEVC_SET_INTRA_TOP_BUF_OFFSET, page(a.work[0] + p.layout.filter().intra_top as u64)?),
        ]),
    }
    if generation == Generation::Blackwell && p.layout.codec == Codec::H265 {
        methods.push((HEVC_SET_BLACKWELL_BUF_OFFSET, page(a.work[0] + p.layout.filter().blackwell() as u64)?));
    }
    methods.push((EXECUTE, 0));
    Ok(methods)
}

pub struct Video<'g> {
    gpu: &'g Gpu,
    // the channels go before the buffers their commands name
    video: VideoChannel<'g>,
    copy: CopyChannel<'g>,
    stream: Option<HostBuffer<'g>>,
    buffers: Option<Buffers<'g>>,
}

/// An address as the decoder's methods take it.
fn page(address: u64) -> Result<u32> {
    ensure!(address % 256 == 0 && address < 1 << 40, "{address:#x} cannot be given to the video decoder");
    Ok((address >> 8) as u32)
}

impl<'g> Video<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Self> {
        Ok(Video { gpu, video: VideoChannel::new(gpu)?, copy: CopyChannel::new(gpu)?, stream: None, buffers: None })
    }

    /// The card memory the current stream holds.
    pub fn card_bytes(&self) -> usize {
        self.buffers.as_ref().map_or(0, |b| b.pictures.iter().chain([&b.motion]).chain(&b.work).map(VramBuffer::len).sum())
    }

    fn buffers(&mut self, layout: Layout) -> Result<()> {
        if self.buffers.as_ref().is_some_and(|b| b.layout == layout) {
            return Ok(());
        }
        self.buffers = None;
        let gpu = self.gpu;
        let b = Buffers {
            layout,
            pictures: (0..layout.slots).map(|_| gpu.alloc_vram(layout.picture_bytes())).collect::<Result<_>>()?,
            motion: gpu.alloc_vram(layout.motion_bytes())?,
            work: match layout.codec {
                Codec::H264 => vec![gpu.alloc_vram(layout.macroblock_history_bytes())?, gpu.alloc_vram(layout.history_bytes())?],
                Codec::H265 => vec![gpu.alloc_vram(layout.filter().bytes)?],
            },
            setup: gpu.alloc_host(SETUP_BUFFER)?,
            out: gpu.alloc_host(layout.picture_bytes())?,
        };
        // The engine reads nothing another process left behind.
        let longest = b.pictures.iter().chain([&b.motion]).chain(&b.work).map(VramBuffer::len).max().context("no buffers")?;
        let zeros = gpu.alloc_host(longest)?;
        for v in b.pictures.iter().chain([&b.motion]).chain(&b.work) {
            // SAFETY: both are live mappings at least `v.len()` long.
            unsafe { self.copy.copy(v.gpu_address(), zeros.gpu_address(), v.len())? };
        }
        self.buffers = Some(b);
        Ok(())
    }

    /// Decode one frame into its slot and wait for it. Frames come in the order the parser
    /// gives them: each refers to slots the earlier ones filled.
    pub fn decode(&mut self, p: &Picture) -> Result<Status> {
        self.buffers(p.layout)?;
        let needed = p.stream.len() + STREAM_SLACK;
        if self.stream.as_ref().is_none_or(|s| s.as_slice().len() < needed) {
            self.stream = None;
            self.stream = Some(self.gpu.alloc_host(needed.next_power_of_two().max(SMALLEST_STREAM))?);
        }
        let stream = self.stream.as_mut().context("no stream buffer")?;
        let bytes = stream.as_mut_slice();
        bytes[..p.stream.len()].copy_from_slice(&p.stream);
        bytes[p.stream.len()..needed].fill(0);

        let b = self.buffers.as_mut().context("no buffers")?;
        ensure!(p.setup.len() <= SETUP_BYTES && usize::from(p.slot) < b.pictures.len(), "a frame outside the decoder's limits");
        let setup = b.setup.as_mut_slice();
        setup.fill(0);
        setup[..p.setup.len()].copy_from_slice(&p.setup);
        let generation = self.gpu.classes().generation;
        if generation == Generation::Blackwell && p.layout.codec == Codec::H265 {
            h265::blackwell_tail(setup, p.layout.width);
        }
        // so that a status the engine never wrote cannot pass for success
        setup[STATUS..STATUS + 32].fill(0xff);

        let addresses = Addresses {
            setup: b.setup.gpu_address(),
            stream: stream.gpu_address(),
            pictures: b.pictures.iter().map(VramBuffer::gpu_address).collect(),
            motion: b.motion.gpu_address(),
            work: b.work.iter().map(VramBuffer::gpu_address).collect(),
        };
        let methods = frame_methods(generation, p, &addresses)?;
        // SAFETY: the buffers are live, sized from the frame's layout by `buffers`, and the
        // channel waits for the engine before they can change.
        unsafe { self.video.run(&methods)? };
        if let Some(e) = self.video.error() {
            anyhow::bail!("the decoder channel reported: {e}");
        }
        let status = &b.setup.as_slice()[STATUS..STATUS + 16];
        let word = |i: usize| u32::from_le_bytes([status[4 * i], status[4 * i + 1], status[4 * i + 2], status[4 * i + 3]]);
        Ok(Status { macroblocks_decoded: word(0), macroblocks_in_error: word(1), cycles: word(2), error: word(3) })
    }

    /// The whole decoded picture as it lies in video memory, tiled and uncropped: what to look
    /// at if `read` does not match on an engine whose layout is not yet known.
    pub fn read_tiled(&mut self, p: &Picture) -> Result<Vec<u8>> {
        let b = self.buffers.as_mut().context("nothing decoded yet")?;
        ensure!(b.layout == p.layout, "that frame's buffers are gone");
        let picture = &b.pictures[usize::from(p.slot)];
        // SAFETY: both are live mappings of at least a picture.
        unsafe { self.copy.copy(b.out.gpu_address(), picture.gpu_address(), p.layout.picture_bytes())? };
        Ok(b.out.as_slice()[..p.layout.picture_bytes()].to_vec())
    }

    /// The shown part of a decoded frame as NV12: the luma rows, then rows of interleaved
    /// chroma.
    pub fn read(&mut self, p: &Picture) -> Result<Vec<u8>> {
        let b = self.buffers.as_mut().context("nothing decoded yet")?;
        ensure!(b.layout == p.layout, "that frame's buffers are gone");
        let picture = &b.pictures[usize::from(p.slot)];
        // SAFETY: both are live mappings of at least a picture.
        unsafe { self.copy.copy(b.out.gpu_address(), picture.gpu_address(), p.layout.picture_bytes())? };
        let [left, top, width, height] = p.crop.map(|v| v as usize);
        let pitch = p.layout.pitch() as usize;
        let (luma, chroma) = b.out.as_slice().split_at(p.layout.chroma_offset());
        let mut nv12 = Vec::with_capacity(width * height * 3 / 2);
        tiled::rows(luma, pitch, left, top, width, height, &mut nv12);
        tiled::rows(chroma, pitch, left, top / 2, width, height / 2, &mut nv12);
        Ok(nv12)
    }
}

/// The Ampere decoder's methods, pinned: recorded before a second GPU generation was added.
#[cfg(test)]
mod ampere_pins {
    use super::*;

    fn methods(codec: Codec) -> Vec<(u32, u32)> { methods_on(Generation::Ampere, codec) }

    pub(super) fn methods_on(generation: Generation, codec: Codec) -> Vec<(u32, u32)> {
        let layout = Layout { codec, width: 1920, height: 1088, slots: 3 };
        let mut referenced = [false; SLOTS];
        (referenced[0], referenced[2]) = (true, true);
        let p = Picture { stream: Vec::new(), setup: Vec::new(), control: 0x52053, layout, slot: 1, referenced, index: 5, crop: [0, 0, 1920, 1080], display: (0, 0), reorder: 0, shown: true, key: false };
        let a = Addresses { setup: 0x1_0000_0000, stream: 0x1_0010_0000, pictures: vec![0x2_0000_0000, 0x2_0040_0000, 0x2_0080_0000], motion: 0x3_0000_0000, work: vec![0x4_0000_0000, 0x4_1000_0000] };
        frame_methods(generation, &p, &a).unwrap()
    }

    #[test]
    fn frames_of_both_codecs() {
        assert_eq!(methods(Codec::H264), [
            (0x200, 0x3), (0x400, 0x52053), (0x404, 0x1000000), (0x408, 0x1001000), (0x430, 0x2000000), (0x474, 0x2001fe0), (0x434, 0x2004000),
            (0x478, 0x2005fe0), (0x438, 0x2008000), (0x47c, 0x2009fe0), (0x43c, 0x2004000), (0x480, 0x2005fe0), (0x440, 0x2004000),
            (0x484, 0x2005fe0), (0x444, 0x2004000), (0x488, 0x2005fe0), (0x448, 0x2004000), (0x48c, 0x2005fe0), (0x44c, 0x2004000),
            (0x490, 0x2005fe0), (0x450, 0x2004000), (0x494, 0x2005fe0), (0x454, 0x2004000), (0x498, 0x2005fe0), (0x458, 0x2004000),
            (0x49c, 0x2005fe0), (0x45c, 0x2004000), (0x4a0, 0x2005fe0), (0x460, 0x2004000), (0x4a4, 0x2005fe0), (0x464, 0x2004000),
            (0x4a8, 0x2005fe0), (0x468, 0x2004000), (0x4ac, 0x2005fe0), (0x46c, 0x2004000), (0x4b0, 0x2005fe0), (0x470, 0x2004000),
            (0x4b4, 0x2005fe0), (0x414, 0x3000000), (0x424, 0x100000d), (0x40c, 0x5), (0x410, 0x1000003), (0x500, 0x4000000), (0x418, 0x4100000),
            (0x300, 0x0),
        ]);
        assert_eq!(methods(Codec::H265), [
            (0x200, 0x7), (0x400, 0x52053), (0x404, 0x1000000), (0x408, 0x1001000), (0x430, 0x2000000), (0x474, 0x2001fe0), (0x434, 0x2004000),
            (0x478, 0x2005fe0), (0x438, 0x2008000), (0x47c, 0x2009fe0), (0x43c, 0x2004000), (0x480, 0x2005fe0), (0x440, 0x2004000),
            (0x484, 0x2005fe0), (0x444, 0x2004000), (0x488, 0x2005fe0), (0x448, 0x2004000), (0x48c, 0x2005fe0), (0x44c, 0x2004000),
            (0x490, 0x2005fe0), (0x450, 0x2004000), (0x494, 0x2005fe0), (0x454, 0x2004000), (0x498, 0x2005fe0), (0x458, 0x2004000),
            (0x49c, 0x2005fe0), (0x45c, 0x2004000), (0x4a0, 0x2005fe0), (0x460, 0x2004000), (0x4a4, 0x2005fe0), (0x464, 0x2004000),
            (0x4a8, 0x2005fe0), (0x468, 0x2004000), (0x4ac, 0x2005fe0), (0x46c, 0x2004000), (0x4b0, 0x2005fe0), (0x470, 0x2004000),
            (0x4b4, 0x2005fe0), (0x414, 0x3000000), (0x424, 0x100000d), (0x40c, 0x5), (0x580, 0x1000002), (0x584, 0x1000006), (0x588, 0x4000000),
            (0x4c8, 0x4007e92), (0x300, 0x0),
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// H.264 as on Ampere; H.265 with the one further buffer before the launch.
    #[test]
    fn blackwell_methods() {
        use super::ampere_pins::methods_on;
        let on = |g, c| methods_on(g, c);
        assert_eq!(on(Generation::Blackwell, Codec::H264), on(Generation::Ampere, Codec::H264));
        let (mut new, old) = (on(Generation::Blackwell, Codec::H265), on(Generation::Ampere, Codec::H265));
        let added = new.remove(new.len() - 2);
        assert_eq!(new, old);
        let filter = Layout { codec: Codec::H265, width: 1920, height: 1088, slots: 3 }.filter();
        assert_eq!(added, (HEVC_SET_BLACKWELL_BUF_OFFSET, ((0x4_0000_0000 + filter.blackwell() as u64) >> 8) as u32));
    }
}
