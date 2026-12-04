//! H.264 decoding on the card's video decoder (NVDEC), one frame at a time. The stream is
//! parsed by `ojas-video`; this holds the buffers and tells the engine where they are.

use crate::channel::{CopyChannel, VideoChannel};
use crate::mem::{Gpu, HostBuffer, VramBuffer};
use anyhow::{ensure, Context, Result};
use ojas_video::h264::{Layout, Picture, APPLICATION_ID, MAX_SLICES, SLOTS};
use ojas_video::tiled;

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

// inside the setup buffer
const SLICE_OFFSETS: usize = 0x300;
const STATUS: usize = SLICE_OFFSETS + 4 * MAX_SLICES;
const SETUP_BYTES: usize = 4096;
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
    macroblock_history: VramBuffer<'g>,
    history: VramBuffer<'g>,
    setup: HostBuffer<'g>,
    out: HostBuffer<'g>,
}

pub struct H264<'g> {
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

impl<'g> H264<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Self> {
        Ok(H264 { gpu, video: VideoChannel::new(gpu)?, copy: CopyChannel::new(gpu)?, stream: None, buffers: None })
    }

    fn buffers(&mut self, layout: Layout) -> Result<()> {
        if self.buffers.as_ref().is_some_and(|b| b.layout == layout) {
            return Ok(());
        }
        self.buffers = None;
        let gpu = self.gpu;
        let b = Buffers {
            layout,
            pictures: (0..SLOTS).map(|_| gpu.alloc_vram(layout.picture_bytes())).collect::<Result<_>>()?,
            motion: gpu.alloc_vram(layout.motion_bytes(SLOTS))?,
            macroblock_history: gpu.alloc_vram(layout.macroblock_history)?,
            history: gpu.alloc_vram(layout.history_bytes())?,
            setup: gpu.alloc_host(SETUP_BYTES)?,
            out: gpu.alloc_host(layout.picture_bytes())?,
        };
        // The engine reads nothing another process left behind.
        let longest = b.pictures.iter().chain([&b.motion, &b.macroblock_history, &b.history]).map(VramBuffer::len).max().context("no buffers")?;
        let zeros = gpu.alloc_host(longest)?;
        for v in b.pictures.iter().chain([&b.motion, &b.macroblock_history, &b.history]) {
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
        ensure!(p.slices.len() <= MAX_SLICES && p.setup.len() <= SLICE_OFFSETS && usize::from(p.slot) < SLOTS, "a frame outside the decoder's limits");
        let setup = b.setup.as_mut_slice();
        setup.fill(0);
        setup[..p.setup.len()].copy_from_slice(&p.setup);
        for (i, &at) in p.slices.iter().enumerate() {
            setup[SLICE_OFFSETS + 4 * i..SLICE_OFFSETS + 4 * i + 4].copy_from_slice(&at.to_le_bytes());
        }
        // so that a status the engine never wrote cannot pass for success
        setup[STATUS..STATUS + 32].fill(0xff);

        let base = b.setup.gpu_address();
        let mut methods = vec![
            (SET_APPLICATION_ID, APPLICATION_ID),
            (SET_CONTROL_PARAMS, p.control),
            (SET_DRV_PIC_SETUP_OFFSET, page(base)?),
            (SET_IN_BUF_BASE_OFFSET, page(stream.gpu_address())?),
            (SET_SLICE_OFFSETS_BUF_OFFSET, page(base + SLICE_OFFSETS as u64)?),
        ];
        let current = usize::from(p.slot);
        for slot in 0..SLOTS {
            // slots holding nothing this frame refers to name the frame itself
            let picture = b.pictures[if p.referenced[slot] { slot } else { current }].gpu_address();
            methods.push((SET_PICTURE_LUMA_OFFSET0 + 4 * slot as u32, page(picture)?));
            methods.push((SET_PICTURE_CHROMA_OFFSET0 + 4 * slot as u32, page(picture + p.layout.chroma_offset() as u64)?));
        }
        methods.extend([
            (SET_COLOC_DATA_OFFSET, page(b.motion.gpu_address())?),
            (SET_NVDEC_STATUS_OFFSET, page(base + STATUS as u64)?),
            (SET_PICTURE_INDEX, p.index),
            (H264_SET_MBHIST_BUF_OFFSET, page(b.macroblock_history.gpu_address())?),
            (SET_HISTORY_OFFSET, page(b.history.gpu_address())?),
            (EXECUTE, 0),
        ]);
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

    /// The shown part of a decoded frame as NV12: the luma rows, then rows of interleaved
    /// chroma.
    pub fn read(&mut self, p: &Picture) -> Result<Vec<u8>> {
        let b = self.buffers.as_mut().context("nothing decoded yet")?;
        ensure!(b.layout == p.layout, "that frame's buffers are gone");
        let picture = &b.pictures[usize::from(p.slot)];
        // SAFETY: both are live mappings of at least a picture.
        unsafe { self.copy.copy(b.out.gpu_address(), picture.gpu_address(), p.layout.picture_bytes())? };
        let [left, top, width, height] = p.crop.map(|v| v as usize);
        let pitch = p.layout.pitch as usize;
        let (luma, chroma) = b.out.as_slice().split_at(p.layout.chroma_offset());
        let mut nv12 = Vec::with_capacity(width * height * 3 / 2);
        tiled::rows(luma, pitch, left, top, width, height, &mut nv12);
        tiled::rows(chroma, pitch, left, top / 2, width, height / 2, &mut nv12);
        Ok(nv12)
    }
}
