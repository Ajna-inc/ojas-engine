//! H.264: an Annex B stream in, one [`Picture`] out per frame to decode, in decoding order.
//! `parser` and `nalu` come from cros-codecs.

#[allow(dead_code, clippy::all)]
mod nalu;
#[allow(dead_code, clippy::all)]
mod parser;
mod refs;
mod setup;

use anyhow::{anyhow, bail, ensure, Result};
use parser::{Nalu, NaluType, Parser, Pps, SliceHeader, Sps};
use refs::References;
pub use refs::SLOTS;
pub use setup::{Layout, APPLICATION_ID};
use std::io::Cursor;
use std::rc::Rc;

/// Which part of a frame a picture is.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Field {
    #[default]
    Frame,
    Top,
    Bottom,
}

/// The most slices one picture may have here.
pub const MAX_SLICES: usize = 256;

/// One frame, ready for the decoder engine.
pub struct Picture {
    /// The slice NAL units, each behind a three byte start code.
    pub stream: Vec<u8>,
    /// Where each slice starts in `stream`.
    pub slices: Vec<u32>,
    pub setup: Vec<u8>,
    pub control: u32,
    pub layout: Layout,
    /// The slot this frame is decoded into.
    pub slot: u8,
    /// Which slots hold pictures this frame may refer to.
    pub referenced: [bool; SLOTS],
    /// Frames decoded before this one.
    pub index: u32,
    /// The part of the coded picture that is shown: left, top, width, height.
    pub crop: [u32; 4],
    /// Frames are shown in order of this.
    pub display: (u32, i32),
    /// How many decoded frames may have to wait for an earlier-shown one.
    pub reorder: usize,
    pub idr: bool,
}

struct Pending {
    header: SliceHeader,
    sps: Rc<Sps>,
    pps: Rc<Pps>,
    idr: bool,
    reference: bool,
    stream: Vec<u8>,
    slices: Vec<u32>,
}

#[derive(Default)]
pub struct Decoder {
    parser: Parser,
    references: References,
    pending: Option<Pending>,
    last_reference_slot: u8,
    pictures: u32,
    epoch: u32,
    started: bool,
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take a whole Annex B stream and call `each` for every frame in it, in decoding order.
    pub fn decode(&mut self, stream: &[u8], mut each: impl FnMut(Picture) -> Result<()>) -> Result<()> {
        let mut cursor = Cursor::new(stream);
        while let Ok(nalu) = Nalu::next(&mut cursor) {
            if let Some(p) = self.unit(nalu)? {
                each(p)?;
            }
        }
        if let Some(p) = self.finish()? {
            each(p)?;
        }
        Ok(())
    }

    fn unit(&mut self, nalu: Nalu) -> Result<Option<Picture>> {
        match nalu.header.type_ {
            NaluType::Sps => {
                let done = self.finish()?;
                self.parser.parse_sps(&nalu).map_err(|e| anyhow!("sequence parameter set: {e}"))?;
                Ok(done)
            }
            NaluType::Pps => {
                let done = self.finish()?;
                self.parser.parse_pps(&nalu).map_err(|e| anyhow!("picture parameter set: {e}"))?;
                Ok(done)
            }
            NaluType::AuDelimiter | NaluType::Sei | NaluType::SeqEnd | NaluType::StreamEnd => self.finish(),
            NaluType::SliceDpa | NaluType::SliceDpb | NaluType::SliceDpc => bail!("data partitioning is not supported"),
            NaluType::Slice | NaluType::SliceIdr => self.slice(nalu),
            _ => Ok(None),
        }
    }

    fn slice(&mut self, nalu: Nalu) -> Result<Option<Picture>> {
        let idr = nalu.header.idr_pic_flag;
        let reference = nalu.header.ref_idc != 0;
        // a stream joined in the middle has nothing to refer to until its first IDR
        if !self.started && !idr {
            return Ok(None);
        }
        let bytes = nalu.as_ref().to_vec();
        let header = self.parser.parse_slice_header(nalu).map_err(|e| anyhow!("slice header: {e}"))?.header;
        let same = self.pending.as_ref().is_some_and(|p| {
            header.first_mb_in_slice != 0
                && header.frame_num == p.header.frame_num
                && header.pic_parameter_set_id == p.header.pic_parameter_set_id
                && idr == p.idr
        });
        let done = if same { None } else { self.finish()? };
        if !same {
            let pps = self.parser.get_pps(header.pic_parameter_set_id).ok_or_else(|| anyhow!("slice names a missing parameter set"))?;
            let sps = pps.sps.clone();
            ensure!(sps.frame_mbs_only_flag, "interlaced streams are not supported yet");
            ensure!(sps.chroma_format_idc == 1, "only 4:2:0 is supported");
            ensure!(sps.bit_depth_luma_minus8 == 0 && sps.bit_depth_chroma_minus8 == 0, "only 8-bit streams are supported");
            ensure!(pps.num_slice_groups_minus1 == 0, "slice groups are not supported");
            ensure!(sps.width() <= 4096 && sps.height() <= 4096, "{}x{} is above 4096x4096", sps.width(), sps.height());
            ensure!(header.first_mb_in_slice == 0, "the first slice of a frame is missing");
            let pps = pps.clone();
            self.pending = Some(Pending { header: header.clone(), sps, pps, idr, reference, stream: Vec::new(), slices: Vec::new() });
        }
        let p = self.pending.as_mut().expect("just made or matched");
        ensure!(p.slices.len() < MAX_SLICES, "more than {MAX_SLICES} slices in a frame");
        p.slices.push(p.stream.len() as u32);
        p.stream.extend_from_slice(&[0, 0, 1]);
        p.stream.extend_from_slice(&bytes);
        self.started = true;
        Ok(done)
    }

    fn finish(&mut self) -> Result<Option<Picture>> {
        let Some(p) = self.pending.take() else { return Ok(None) };
        let (h, sps) = (&p.header, &p.sps);
        if p.idr {
            self.references.clear();
            self.epoch += 1;
        } else {
            self.references.check_gap(h, sps)?;
        }
        let order = self.references.order(h, sps, p.idr, p.reference)?;
        let slot = self.references.free_slot();
        let layout = Layout::new(sps.width() / 16, sps.height() / 16);
        let mut referenced = [false; SLOTS];
        for r in self.references.entries.iter().flatten() {
            referenced[usize::from(r.slot)] = true;
        }
        let setup = setup::build(&setup::Input {
            sps,
            pps: &p.pps,
            layout,
            references: &self.references.entries,
            last_reference_slot: self.last_reference_slot,
            slot,
            slices: p.slices.len() as u32,
            stream_bytes: p.stream.len() as u32,
            frame_num: u32::from(h.frame_num),
            is_reference: p.reference,
            poc: order.poc,
        });
        let control = setup::control_params(self.last_reference_slot);
        let reset = self.references.mark(h, sps, order, p.idr, p.reference, slot)?;
        if reset {
            self.epoch += 1;
        }
        let shown = sps.visible_rectangle();
        let picture = Picture {
            stream: p.stream,
            slices: p.slices,
            setup,
            control,
            layout,
            slot,
            referenced,
            index: self.pictures,
            crop: [shown.min.x, shown.min.y, shown.max.x, shown.max.y],
            display: (self.epoch, if reset { 0 } else { order.poc[0].min(order.poc[1]) }),
            reorder: sps.max_num_order_frames() as usize,
            idr: p.idr,
        };
        self.pictures = self.pictures.wrapping_add(1);
        if p.reference {
            self.last_reference_slot = slot;
        }
        Ok(Some(picture))
    }
}

/// Holds decoded frames until their turn to be shown.
pub struct Reorder<T> {
    waiting: Vec<((u32, i32), T)>,
}

impl<T> Default for Reorder<T> {
    fn default() -> Self {
        Reorder { waiting: Vec::new() }
    }
}

impl<T> Reorder<T> {
    /// Add a frame; returns those that are now due, earliest first.
    pub fn push(&mut self, display: (u32, i32), reorder: usize, frame: T) -> Vec<T> {
        let mut due = Vec::new();
        // a new sequence starts: everything before it is due
        while let Some(i) = self.earliest().filter(|&i| self.waiting[i].0 .0 < display.0) {
            due.push(self.waiting.remove(i).1);
        }
        self.waiting.push((display, frame));
        while self.waiting.len() > reorder {
            let i = self.earliest().expect("not empty");
            due.push(self.waiting.remove(i).1);
        }
        due
    }

    pub fn drain(&mut self) -> Vec<T> {
        self.waiting.sort_by_key(|w| w.0);
        self.waiting.drain(..).map(|w| w.1).collect()
    }

    fn earliest(&self) -> Option<usize> {
        (0..self.waiting.len()).min_by_key(|&i| self.waiting[i].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_leave_in_display_order() {
        let mut r = Reorder::default();
        let mut shown = Vec::new();
        for (poc, name) in [(0, 'a'), (6, 'd'), (2, 'b'), (4, 'c'), (8, 'e')] {
            shown.extend(r.push((1, poc), 2, name));
        }
        shown.extend(r.push((2, 0), 2, 'f'));
        shown.extend(r.drain());
        assert_eq!(shown, ['a', 'b', 'c', 'd', 'e', 'f']);
    }
}
