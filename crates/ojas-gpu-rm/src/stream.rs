//! A video stream decoded on the card one packet at a time, as a live source delivers it: the
//! parser's state, the engine and the display order held together, each stream on a client of
//! its own so that streams on different threads share nothing.

use crate::mem::Gpu;
use crate::video::Video;
use anyhow::{bail, ensure, Result};
use ojas_video::picture::{Codec, Picture, Reorder};
use ojas_video::{h264, h265};

enum Parser {
    H264(h264::Decoder),
    H265(h265::Decoder),
}

enum Pixels {
    /// Still in the card's picture slot, which holds until the next packet.
    Card(Box<Picture>, u64),
    /// Read back when it was decoded: it had to wait for its turn to be shown.
    Host(Vec<u8>),
}

/// A decoded frame, in display order.
pub struct Frame {
    /// The timestamp of the packet it came in.
    pub timestamp: i64,
    /// The shown size.
    pub width: u32,
    pub height: u32,
    pixels: Pixels,
}

pub struct Stream {
    // Dropped before `_gpu`, which it borrows.
    video: Video<'static>,
    _gpu: Box<Gpu>,
    parser: Parser,
    order: Reorder<Option<Frame>>,
    packets: u64,
    broken: bool,
}

// SAFETY: the mappings and channels behind these belong to this value alone, and every method
// that touches them takes `&mut self`.
unsafe impl Send for Stream {}

impl Stream {
    pub fn open(card: usize, codec: Codec) -> Result<Self> {
        let gpu = Box::new(Gpu::open(card)?);
        // SAFETY: the box keeps the device at one address until `Stream` is dropped, and the
        // field order drops `video`, the only borrower, first.
        let device: &'static Gpu = unsafe { &*std::ptr::from_ref::<Gpu>(gpu.as_ref()) };
        let video = Video::new(device)?;
        // either H.264 name asks for H.264: which path is the card's business
        let parser = match codec {
            Codec::H264 | Codec::H264New => Parser::H264(video.h264_parser()?),
            Codec::H265 => Parser::H265(h265::Decoder::new()),
        };
        Ok(Stream { video, _gpu: gpu, parser, order: Reorder::default(), packets: 0, broken: false })
    }

    /// Decode one Annex B access unit; the frames now due are added to `out`. After an error the
    /// stream is not to be used again.
    pub fn decode(&mut self, packet: &[u8], timestamp: i64, out: &mut Vec<Frame>) -> Result<()> {
        ensure!(!self.broken, "this stream already failed");
        self.packets += 1;
        let (video, order, serial) = (&mut self.video, &mut self.order, self.packets);
        let mut decoded = 0;
        let each = |p: Picture| {
            // a second picture in one packet may take the slot of the first
            decoded += 1;
            if decoded > 1 {
                bail!("more than one picture in a packet");
            }
            let status = video.decode(&p)?;
            let blocks = p.layout.width.div_ceil(16) * p.layout.height.div_ceil(16);
            // for H.265 the engine writes the count but leaves both error words alone, and the
            // newer H.264 path writes the error words and leaves the count at zero
            let errors = p.layout.codec.is_h264() && (status.macroblocks_in_error != 0 || status.error != 0);
            ensure!(!errors && (p.layout.codec == Codec::H264New || status.macroblocks_decoded == blocks), "the engine did not decode the frame whole: {status:?} of {blocks} macroblocks");
            let (display, reorder, shown) = (p.display, p.reorder, p.shown);
            let (width, height) = (p.crop[2], p.crop[3]);
            let pixels = if !shown {
                None
            } else if reorder == 0 {
                Some(Pixels::Card(Box::new(p), serial))
            } else {
                Some(Pixels::Host(video.read(&p)?))
            };
            for f in order.push(display, reorder, pixels.map(|pixels| Frame { timestamp, width, height, pixels })).into_iter().flatten() {
                out.push(f);
            }
            Ok(())
        };
        let parsed = match &mut self.parser {
            Parser::H264(d) => d.decode(packet, each),
            Parser::H265(d) => d.decode(packet, each),
        };
        self.broken = parsed.is_err();
        parsed
    }

    /// The frames still waiting for their turn, at the end of a stream.
    pub fn flush(&mut self, out: &mut Vec<Frame>) {
        out.extend(self.order.drain().into_iter().flatten());
    }

    /// The frame as NV12: `height` rows of luma, then the interleaved chroma rows, `width`
    /// bytes each. A frame that did not have to wait is only readable until the next packet.
    pub fn nv12(&mut self, frame: &Frame) -> Result<Vec<u8>> {
        match &frame.pixels {
            Pixels::Host(v) => Ok(v.clone()),
            Pixels::Card(p, serial) => {
                ensure!(*serial == self.packets, "the frame's slot has been decoded into again");
                self.video.read(p)
            }
        }
    }
}
