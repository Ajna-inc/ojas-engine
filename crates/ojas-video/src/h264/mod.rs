//! H.264: an Annex B stream in, one [`Picture`] out per frame to decode, in decoding order.
//! `parser` and `nalu` come from cros-codecs.

#[allow(dead_code, clippy::all)]
pub(crate) mod nalu;
#[allow(dead_code, clippy::all)]
pub(crate) mod parser;
mod new_setup;
mod refs;
mod setup;

use crate::picture::{Codec, Layout, Picture, H264_SLICE_OFFSETS, MAX_SLICES, SLOTS};
use anyhow::{anyhow, bail, ensure, Result};
use parser::{Nalu, NaluType, Parser, Pps, SliceHeader, Sps};
use refs::References;
pub use new_setup::{output_layout, OutputLayout, APPLICATION_ID as NEW_APPLICATION_ID};
pub use setup::APPLICATION_ID;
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

struct Pending {
    header: SliceHeader,
    sps: Rc<Sps>,
    pps: Rc<Pps>,
    idr: bool,
    reference: bool,
    stream: Vec<u8>,
    slices: Vec<u32>,
    /// Every slice so far is an I or SI slice.
    intra: bool,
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
    /// Set: progressive frames get the newer setup, asking for pictures in this layout.
    new_path: Option<OutputLayout>,
    /// For the newer setup, which carries these over an IDR: the slot of the last reference
    /// picture, and the slot named for hiding errors.
    previous_reference_slot: u8,
    conceal_slot: u8,
}

impl Decoder {
    /// A decoder giving every frame the setup of application id 3 ([`APPLICATION_ID`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder giving frames the newer setup of the Blackwell decoders
    /// ([`NEW_APPLICATION_ID`], [`Codec::H264New`]), which asks for pictures in `layout`.
    /// Pictures below that path's smallest size, 48x64, still get the older one.
    pub fn with_new_setup(layout: OutputLayout) -> Self {
        Decoder { new_path: Some(layout), ..Self::default() }
    }

    /// Take a whole Annex B stream and call `each` for every frame in it, in decoding order.
    pub fn decode(&mut self, stream: &[u8], mut each: impl FnMut(Picture) -> Result<()>) -> Result<()> {
        let mut cursor = Cursor::new(stream);
        while let Ok(nalu) = Nalu::next(&mut cursor) {
            if let Some(p) = crate::guarded(|| self.unit(nalu))? {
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
            self.pending = Some(Pending { header: header.clone(), sps, pps, idr, reference, stream: Vec::new(), slices: Vec::new(), intra: true });
        }
        let p = self.pending.as_mut().expect("just made or matched");
        ensure!(p.slices.len() < MAX_SLICES, "more than {MAX_SLICES} slices in a frame");
        p.intra &= header.slice_type.is_i() || header.slice_type.is_si();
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
        let slots = u32::from(sps.max_num_ref_frames).clamp(1, refs::MAX_REFS as u32) + 1;
        let new_path = self.new_path.filter(|_| sps.width() >= new_setup::MIN_WIDTH && sps.height() >= new_setup::MIN_HEIGHT);
        let codec = if new_path.is_some() { Codec::H264New } else { Codec::H264 };
        let layout = Layout { codec, width: sps.width(), height: sps.height(), slots };
        ensure!(u32::from(slot) < slots, "the stream keeps more pictures than it declares");
        if p.idr {
            // the slot an earlier sequence ended on may be past this one's pictures
            self.last_reference_slot = 0;
        }
        let mut referenced = [false; SLOTS];
        for r in self.references.entries.iter().flatten() {
            referenced[usize::from(r.slot)] = true;
        }
        let last = if new_path.is_some() { self.previous_reference_slot } else { self.last_reference_slot };
        let input = setup::Input {
            sps,
            pps: &p.pps,
            layout,
            references: &self.references.entries,
            // the slot an earlier sequence ended on may be past this one's pictures
            last_reference_slot: if u32::from(last) < slots { last } else { 0 },
            slot,
            slices: p.slices.len() as u32,
            stream_bytes: p.stream.len() as u32,
            frame_num: u32::from(h.frame_num),
            is_reference: p.reference,
            poc: order.poc,
        };
        let (setup, control) = match new_path {
            Some(output) => {
                // errors are hidden from the first reference elsewhere than the frame itself;
                // without one the last choice stays
                if let Some(r) = self.references.entries.iter().flatten().find(|r| r.slot != slot) {
                    self.conceal_slot = r.slot;
                }
                if u32::from(self.conceal_slot) >= slots {
                    self.conceal_slot = 0;
                }
                (new_setup::build(&input, p.intra, output), new_setup::control_params(self.conceal_slot))
            }
            None => {
                let mut setup = setup::build(&input);
                setup.resize(H264_SLICE_OFFSETS + 4 * p.slices.len(), 0);
                for (i, at) in p.slices.iter().enumerate() {
                    setup[H264_SLICE_OFFSETS + 4 * i..H264_SLICE_OFFSETS + 4 * i + 4].copy_from_slice(&at.to_le_bytes());
                }
                (setup, setup::control_params(input.last_reference_slot))
            }
        };
        let reset = self.references.mark(h, sps, order, p.idr, p.reference, slot)?;
        if reset {
            self.epoch += 1;
        }
        let shown = sps.visible_rectangle();
        let picture = Picture {
            stream: p.stream,
            setup,
            control,
            layout,
            slot,
            referenced,
            index: self.pictures,
            crop: [shown.min.x, shown.min.y, shown.max.x, shown.max.y],
            display: (self.epoch, if reset { 0 } else { order.poc[0].min(order.poc[1]) }),
            reorder: sps.max_num_order_frames() as usize,
            shown: true,
            key: p.idr,
        };
        self.pictures = self.pictures.wrapping_add(1);
        if p.reference {
            self.last_reference_slot = slot;
            self.previous_reference_slot = slot;
        }
        Ok(Some(picture))
    }
}

#[cfg(test)]
mod new_path_tests;
