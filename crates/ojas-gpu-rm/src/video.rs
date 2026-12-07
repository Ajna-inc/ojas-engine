//! H.264 and H.265 decoding on the card's video decoder (NVDEC), one frame at a time. The
//! stream is parsed by `ojas-video`; this holds the buffers and tells the engine where they are.
//!
//! Ampere (`C7B0`) is run on hardware. On Blackwell consumer parts (`CFB0`) nothing has run:
//!
//! - H.265 sends what tinygrad sends there: the methods of Ampere, one further buffer at method
//!   0x4dc and a few bytes behind the public setup ([`h265::blackwell_tail`]).
//! - H.264 uses application id 8, the path NVIDIA's library takes there for progressive
//!   pictures, as nvrm (MIT, part of waydroid-nvidia; `LICENSE.nvrm` beside this crate's
//!   manifest) drives it: another setup, other work buffers and methods. Not yet run on hardware.
//!   `OJAS_H264_LEGACY=1` goes back to what Ampere sends (application id 3,
//!   `nvdec_h264_pic_s`), which decodes correctly there at about half the rated speed.
//! - The older H.264 path writes pictures in columns inside each block group
//!   ([`tiled::column_rows`]). The newer setup names the block kinds it wants:
//!   `OJAS_H264_LAYOUT=columns` (the default, what NVIDIA's library asks for) or `blocks` (the
//!   layout of Ampere and of H.265; untried). Read-back follows the setup.

use crate::arch::Generation;
use crate::channel::{CopyChannel, VideoChannel, VIDEO_QUEUE};
use crate::mem::{Gpu, HostBuffer, VramBuffer};
use anyhow::{ensure, Context, Result};
use ojas_video::picture::{Codec, Layout, Picture, H264_NEW_SCALING_LIST, H264_NEW_STATUS, H264_SLICE_OFFSETS, H265_SCALING_LIST, H265_TILE_SIZES, SETUP_BYTES, SLOTS};
use ojas_video::h264::OutputLayout;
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
// The newer H.264 path (method numbers and order after nvrm): the filter's buffer and the
// scaling matrices have their own, the intra row's and the further buffer are H.265's.
const H264_SET_FILTER_BUFFER_OFFSET: u32 = 0x4d0;
const H264_SET_SCALING_LIST_OFFSET: u32 = 0x680;

// the engine's report goes after the setup, in the same buffer
const STATUS: usize = SETUP_BYTES;
const SETUP_BUFFER: usize = 2 * 4096;

/// Where in a frame's setup buffer the engine writes its report.
fn status_at(codec: Codec) -> usize {
    match codec {
        Codec::H264New => H264_NEW_STATUS,
        Codec::H264 | Codec::H265 => STATUS,
    }
}

/// How the pictures of a frame lie in video memory.
fn picture_layout(generation: Generation, p: &Picture) -> OutputLayout {
    match p.layout.codec {
        Codec::H264New => ojas_video::h264::output_layout(&p.setup),
        Codec::H264 if generation == Generation::Blackwell => OutputLayout::Columns,
        Codec::H264 | Codec::H265 => OutputLayout::Blocks,
    }
}

/// The H.264 parser for a generation, given `OJAS_H264_LEGACY` and `OJAS_H264_LAYOUT`.
fn h264_parser_for(generation: Generation, legacy: Option<&str>, layout: Option<&str>) -> Result<h264::Decoder> {
    let layout = match layout {
        None | Some("columns") => OutputLayout::Columns,
        Some("blocks") => OutputLayout::Blocks,
        Some(other) => anyhow::bail!("OJAS_H264_LAYOUT is 'columns' or 'blocks', not '{other}'"),
    };
    Ok(if generation == Generation::Blackwell && legacy != Some("1") { h264::Decoder::with_new_setup(layout) } else { h264::Decoder::new() })
}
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
    setups: Vec<HostBuffer<'g>>,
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
        Codec::H264New => h264::NEW_APPLICATION_ID,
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
        (SET_NVDEC_STATUS_OFFSET, page(base + status_at(p.layout.codec) as u64)?),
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
        Codec::H264New => {
            ensure!(generation == Generation::Blackwell, "the newer H.264 setup is for the Blackwell decoder");
            let work = p.layout.h264_new_work();
            methods.extend([
                (H264_SET_SCALING_LIST_OFFSET, page(base + H264_NEW_SCALING_LIST as u64)?),
                (H264_SET_FILTER_BUFFER_OFFSET, page(a.work[0])?),
                (HEVC_SET_INTRA_TOP_BUF_OFFSET, page(a.work[0] + work.intra_top as u64)?),
                (HEVC_SET_BLACKWELL_BUF_OFFSET, page(a.work[0] + work.further as u64)?),
            ]);
        }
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
    /// One bitstream buffer and one setup buffer for each frame that may be unfinished.
    streams: [Option<HostBuffer<'g>>; VIDEO_QUEUE],
    buffers: Option<Buffers<'g>>,
    /// Places and sequence numbers of the unfinished frames, oldest first.
    queued: std::collections::VecDeque<(usize, u32)>,
    next: usize,
}

/// An address as the decoder's methods take it.
fn page(address: u64) -> Result<u32> {
    ensure!(address % 256 == 0 && address < 1 << 40, "{address:#x} cannot be given to the video decoder");
    Ok((address >> 8) as u32)
}

impl<'g> Video<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Self> {
        Ok(Video { gpu, video: VideoChannel::new(gpu)?, copy: CopyChannel::new(gpu)?, streams: std::array::from_fn(|_| None), buffers: None, queued: Default::default(), next: 0 })
    }

    /// An H.264 parser making frames for this card's decoder. On Blackwell it uses the newer
    /// setup unless `OJAS_H264_LEGACY=1`; `OJAS_H264_LAYOUT=blocks|columns` chooses the picture
    /// layout that setup asks for.
    pub fn h264_parser(&self) -> Result<h264::Decoder> {
        let var = |name| std::env::var(name).ok();
        h264_parser_for(self.gpu.classes().generation, var("OJAS_H264_LEGACY").as_deref(), var("OJAS_H264_LAYOUT").as_deref())
    }

    /// The card memory the current stream holds.
    pub fn card_bytes(&self) -> usize {
        self.buffers.as_ref().map_or(0, |b| b.pictures.iter().chain([&b.motion]).chain(&b.work).map(VramBuffer::len).sum())
    }

    fn buffers(&mut self, layout: Layout) -> Result<()> {
        if self.buffers.as_ref().is_some_and(|b| b.layout == layout) {
            return Ok(());
        }
        ensure!(self.queued.is_empty(), "the picture layout changed with frames unfinished");
        self.buffers = None;
        let gpu = self.gpu;
        let b = Buffers {
            layout,
            pictures: (0..layout.slots).map(|_| gpu.alloc_vram(layout.picture_bytes())).collect::<Result<_>>()?,
            motion: gpu.alloc_vram(layout.motion_bytes())?,
            work: match layout.codec {
                Codec::H264 => vec![gpu.alloc_vram(layout.macroblock_history_bytes())?, gpu.alloc_vram(layout.history_bytes())?],
                Codec::H265 => vec![gpu.alloc_vram(layout.filter().bytes)?],
                Codec::H264New => vec![gpu.alloc_vram(layout.h264_new_work().bytes)?],
            },
            setups: (0..VIDEO_QUEUE).map(|_| gpu.alloc_host(SETUP_BUFFER)).collect::<Result<_>>()?,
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
        ensure!(self.queued.is_empty(), "frames are still unfinished");
        self.submit(p)?;
        self.complete()?.context("no frame was queued")
    }

    /// Frames handed to the engine and not yet collected by [`complete`](Self::complete).
    pub fn unfinished(&self) -> usize {
        self.queued.len()
    }

    /// Hand one frame to the engine without waiting for it. The engine takes frames in order,
    /// so a later one may refer to an earlier one still unfinished. At most [`VIDEO_QUEUE`]
    /// may be unfinished. A picture read back must be read before a later frame overwrites its
    /// slot, so `read` belongs with a queue of one, or a lag the caller accounts for.
    pub fn submit(&mut self, p: &Picture) -> Result<()> {
        ensure!(self.queued.len() < VIDEO_QUEUE, "the decoder's queue is full");
        if self.buffers.as_ref().is_some_and(|b| b.layout != p.layout) {
            while self.complete()?.is_some() {}
        }
        self.buffers(p.layout)?;
        let place = self.next % VIDEO_QUEUE;
        let needed = p.stream.len() + STREAM_SLACK;
        if self.streams[place].as_ref().is_none_or(|s| s.as_slice().len() < needed) {
            self.streams[place] = None;
            self.streams[place] = Some(self.gpu.alloc_host(needed.next_power_of_two().max(SMALLEST_STREAM))?);
        }
        let stream = self.streams[place].as_mut().context("no stream buffer")?;
        let bytes = stream.as_mut_slice();
        bytes[..p.stream.len()].copy_from_slice(&p.stream);
        bytes[p.stream.len()..needed].fill(0);

        let b = self.buffers.as_mut().context("no buffers")?;
        let status = status_at(p.layout.codec);
        ensure!(p.setup.len() <= status && usize::from(p.slot) < b.pictures.len(), "a frame outside the decoder's limits");
        let setup = b.setups[place].as_mut_slice();
        setup.fill(0);
        setup[..p.setup.len()].copy_from_slice(&p.setup);
        let generation = self.gpu.classes().generation;
        if generation == Generation::Blackwell && p.layout.codec == Codec::H265 {
            h265::blackwell_tail(setup, p.layout.width);
        }
        // so that a status the engine never wrote cannot pass for success
        setup[status..status + 32].fill(0xff);

        let addresses = Addresses {
            setup: b.setups[place].gpu_address(),
            stream: stream.gpu_address(),
            pictures: b.pictures.iter().map(VramBuffer::gpu_address).collect(),
            motion: b.motion.gpu_address(),
            work: b.work.iter().map(VramBuffer::gpu_address).collect(),
        };
        let methods = frame_methods(generation, p, &addresses)?;
        // SAFETY: the buffers are live, sized from the frame's layout by `buffers`; this place's
        // setup and bitstream are not touched again before its sequence number is waited for.
        let wide: fn(u32) -> bool = if p.layout.codec == Codec::H264New && !std::env::var("OJAS_H264_NARROW").is_ok_and(|v| v == "1") {
            |m| ![SET_APPLICATION_ID, SET_CONTROL_PARAMS, SET_PICTURE_INDEX, EXECUTE].contains(&m)
        } else {
            |_| false
        };
        let sequence = unsafe { self.video.start(place, &methods, wide)? };
        self.queued.push_back((place, sequence));
        self.next += 1;
        Ok(())
    }

    /// Wait for the oldest unfinished frame and give its status.
    pub fn complete(&mut self) -> Result<Option<Status>> {
        let Some((place, sequence)) = self.queued.pop_front() else { return Ok(None) };
        self.video.wait(sequence)?;
        if let Some(e) = self.video.error() {
            anyhow::bail!("the decoder channel reported: {e}");
        }
        let b = self.buffers.as_ref().context("no buffers")?;
        let status = &b.setups[place].as_slice()[status_at(b.layout.codec)..][..16];
        let word = |i: usize| u32::from_le_bytes([status[4 * i], status[4 * i + 1], status[4 * i + 2], status[4 * i + 3]]);
        Ok(Some(Status { macroblocks_decoded: word(0), macroblocks_in_error: word(1), cycles: word(2), error: word(3) }))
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
        if picture_layout(self.gpu.classes().generation, p) == OutputLayout::Columns {
            tiled::column_rows(luma, pitch, 8, left, top, width, height, &mut nv12);
            tiled::column_rows(chroma, pitch, 16, left, top / 2, width, height / 2, &mut nv12);
        } else {
            tiled::rows(luma, pitch, left, top, width, height, &mut nv12);
            tiled::rows(chroma, pitch, left, top / 2, width, height / 2, &mut nv12);
        }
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

    /// The older H.264 setup as on Ampere; H.265 with the one further buffer before the launch.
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

    /// The newer H.264 path against the method list nvrm's own code builds for the `CFB0` class
    /// from the same stream (the second picture of its 160x144 test stream, which refers to the
    /// first), at the same buffer addresses.
    #[test]
    fn newer_h264_methods_are_nvrms() {
        let mut second = None;
        let stream = include_bytes!("../../ojas-video/src/h264/testdata/h264_160x144.h264");
        h264::Decoder::with_new_setup(OutputLayout::Columns)
            .decode(stream, |p| {
                if p.index == 1 {
                    second = Some(p);
                }
                Ok(())
            })
            .unwrap();
        let p = second.unwrap();
        let pictures: Vec<u64> = (0..u64::from(p.layout.slots)).map(|i| 0x20_0000_0000 + i * 0x1_0000).collect();
        assert_eq!(p.layout.chroma_offset(), 0x9000);
        let a = Addresses { setup: 0x30_0000_0000, stream: 0x40_0000_0000, pictures, motion: 0x10_0000_0000, work: vec![0x10_0003_0000] };
        let mut want = vec![(0x200, 8), (0x400, 0x52053), (0x404, 0x3000_0000), (0x408, 0x4000_0000)];
        for slot in 0..17u32 {
            // only slot 0 is a reference; the others name the frame itself, in slot 1
            let picture = if slot == 0 { 0x2000_0000 } else { 0x2000_0100 };
            want.extend([(0x430 + 4 * slot, picture), (0x474 + 4 * slot, picture + 0x90)]);
        }
        want.extend([(0x414, 0x1000_0000), (0x424, 0x3000_0007), (0x40c, 1), (0x680, 0x3000_0002), (0x4d0, 0x1000_0300), (0x4c8, 0x1000_030b), (0x4dc, 0x1000_030e), (0x300, 0)]);
        assert_eq!(frame_methods(Generation::Blackwell, &p, &a).unwrap(), want);
        assert!(frame_methods(Generation::Ampere, &p, &a).is_err());
        assert_eq!(status_at(p.layout.codec), 0x700);
        assert_eq!(picture_layout(Generation::Blackwell, &p), OutputLayout::Columns);
        let work = p.layout.h264_new_work();
        assert_eq!((work.intra_top, work.further), (0xb00, 0xe00));
        assert!(work.bytes >= work.further + (2 << 20));
        assert!(p.layout.motion_bytes() >= 0x2fd00);
    }

    #[test]
    fn the_h264_path_is_chosen_by_generation_and_environment() {
        let first = |g, legacy, layout| {
            let mut first = None;
            let stream = include_bytes!("../../ojas-video/src/h264/testdata/h264_160x144.h264");
            h264_parser_for(g, legacy, layout)
                .unwrap()
                .decode(stream, |p| {
                    first.get_or_insert(p);
                    Ok(())
                })
                .unwrap();
            let p = first.unwrap();
            (p.layout.codec, picture_layout(g, &p))
        };
        use OutputLayout::{Blocks, Columns};
        assert_eq!(first(Generation::Ampere, None, None), (Codec::H264, Blocks));
        assert_eq!(first(Generation::Ampere, None, Some("columns")), (Codec::H264, Blocks));
        assert_eq!(first(Generation::Blackwell, None, None), (Codec::H264New, Columns));
        assert_eq!(first(Generation::Blackwell, Some("0"), Some("blocks")), (Codec::H264New, Blocks));
        assert_eq!(first(Generation::Blackwell, Some("1"), Some("blocks")), (Codec::H264, Columns));
        assert!(h264_parser_for(Generation::Blackwell, None, Some("rows")).is_err());
    }
}
