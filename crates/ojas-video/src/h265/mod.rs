//! H.265: an Annex B stream in, one [`Picture`] out per frame to decode, in decoding order.
//! `parser` comes from cros-codecs. Reference marking is by the reference picture set of each
//! picture (H.265 8.3); the engine builds the final reference lists itself.

#[allow(dead_code, clippy::all)]
mod parser;
mod setup;

use crate::h264::nalu::Header;
use crate::picture::{Codec, Layout, Picture, SLOTS};
use anyhow::{anyhow, bail, ensure, Context, Result};
use parser::{Nalu, NaluType, Parser, Pps, ShortTermRefPicSet, SliceHeader, Sps};
pub use setup::{blackwell_tail, APPLICATION_ID};
use std::io::Cursor;
use std::rc::Rc;

#[derive(Copy, Clone)]
struct Held {
    slot: u8,
    poc: i32,
}

struct Pending {
    header: SliceHeader,
    sps: Rc<Sps>,
    pps: Rc<Pps>,
    kind: NaluType,
    temporal_id: u8,
    stream: Vec<u8>,
}

#[derive(Default)]
pub struct Decoder {
    parser: Parser,
    held: Vec<Held>,
    pending: Option<Pending>,
    /// Order count of the last picture the next count is worked out from.
    anchor: i32,
    /// A sequence has started, so pictures other than random access points make sense.
    inside: bool,
    /// A picture has been decoded since the stream began or last ended.
    running: bool,
    /// Pictures that lean on references from before the random access point are dropped.
    skip_leading: bool,
    pictures: u32,
    epoch: u32,
}

fn number(t: NaluType) -> u8 {
    t as u8
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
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
        // enhancement layers are not decoded
        if nalu.header.nuh_layer_id != 0 {
            return Ok(None);
        }
        let t = number(nalu.header.type_);
        match t {
            32 => {
                let done = self.finish()?;
                self.parser.parse_vps(&nalu).map_err(|e| anyhow!("video parameter set: {e}"))?;
                Ok(done)
            }
            33 => {
                let done = self.finish()?;
                self.parser.parse_sps(&nalu).map_err(|e| anyhow!("sequence parameter set: {e}"))?;
                Ok(done)
            }
            34 => {
                let done = self.finish()?;
                self.parser.parse_pps(&nalu).map_err(|e| anyhow!("picture parameter set: {e}"))?;
                Ok(done)
            }
            35 | 39 => self.finish(),
            36 | 37 => {
                let done = self.finish()?;
                self.inside = false;
                self.running = false;
                Ok(done)
            }
            0..=9 | 16..=21 => self.slice(nalu, t),
            _ => Ok(None),
        }
    }

    fn slice(&mut self, nalu: Nalu, t: u8) -> Result<Option<Picture>> {
        // a stream joined in the middle has nothing to refer to until a random access point
        if !self.inside && self.pending.is_none() && !(16..=23).contains(&t) {
            return Ok(None);
        }
        let kind = nalu.header.type_;
        let temporal_id = nalu.header.nuh_temporal_id_plus1.checked_sub(1).context("temporal id")?;
        let bytes = nalu.as_ref().to_vec();
        ensure!(bytes.len() > nalu.header.len(), "an empty slice");
        // the first bit of a slice header says whether it opens a picture
        let first = bytes[nalu.header.len()] & 0x80 != 0;
        let done = if first { self.finish()? } else { None };
        let header = self.parser.parse_slice_header(nalu).map_err(|e| anyhow!("slice header: {e}"))?.header;
        if first {
            let pps = self.parser.get_pps(header.pic_parameter_set_id).context("slice names a missing parameter set")?.clone();
            let sps = pps.sps.clone();
            ensure!(sps.chroma_format_idc == 1, "only 4:2:0 is supported");
            ensure!(sps.bit_depth_luma_minus8 == 0 && sps.bit_depth_chroma_minus8 == 0, "only 8-bit streams are supported");
            ensure!(!sps.pcm_enabled_flag, "PCM blocks are not supported");
            ensure!(!sps.range_extension_flag && !pps.range_extension_flag && !sps.scc_extension_flag && !pps.scc_extension_flag, "range and screen content extensions are not supported");
            ensure!(sps.width() <= 4096 && sps.height() <= 4096, "{}x{} is above 4096x4096", sps.width(), sps.height());
            self.pending = Some(Pending { header, sps, pps, kind, temporal_id, stream: Vec::new() });
            self.inside = true;
        }
        let p = self.pending.as_mut().context("the first slice of a frame is missing")?;
        ensure!(kind as u8 == p.kind as u8, "slices of one picture differ in kind");
        p.stream.extend_from_slice(&[0, 0, 1]);
        p.stream.extend_from_slice(&bytes);
        Ok(done)
    }

    fn finish(&mut self) -> Result<Option<Picture>> {
        let Some(p) = self.pending.take() else { return Ok(None) };
        let (h, sps, pps) = (&p.header, &p.sps, &p.pps);
        let t = number(p.kind);
        let idr = t == 19 || t == 20;
        let irap = (16..=23).contains(&t);
        let leading_skipped = t == 8 || t == 9;
        let leading = (6..=9).contains(&t);
        // whether this random access point cuts off what came before it (8.1.3)
        let restart = irap && (idr || (16..=18).contains(&t) || !self.running);
        if irap {
            self.skip_leading = restart;
        }
        if leading_skipped && self.skip_leading {
            return Ok(None);
        }
        // picture order count (8.3.1)
        let lsbs = 1i32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
        let lsb = i32::from(h.pic_order_cnt_lsb);
        let msb = if restart {
            0
        } else {
            let previous_lsb = self.anchor & (lsbs - 1);
            let previous_msb = self.anchor - previous_lsb;
            if lsb < previous_lsb && previous_lsb - lsb >= lsbs / 2 {
                previous_msb + lsbs
            } else if lsb > previous_lsb && lsb - previous_lsb > lsbs / 2 {
                previous_msb - lsbs
            } else {
                previous_msb
            }
        };
        let poc = if idr { 0 } else { msb + lsb };
        let sub_layer_only = t <= 14 && t % 2 == 0;
        if p.temporal_id == 0 && !leading && !sub_layer_only {
            self.anchor = poc;
        }
        if restart {
            self.held.clear();
            self.epoch += 1;
        }
        // the reference picture set: what stays, and what this picture uses (8.3.2)
        let set: &ShortTermRefPicSet = if h.short_term_ref_pic_set_sps_flag {
            sps.short_term_ref_pic_set.get(usize::from(h.short_term_ref_pic_set_idx)).context("no such reference set")?
        } else {
            &h.short_term_ref_pic_set
        };
        ensure!(h.num_long_term_sps == 0 && h.num_long_term_pics == 0, "long-term reference pictures are not supported yet");
        let (mut before, mut after, mut keep) = (Vec::new(), Vec::new(), Vec::new());
        if !idr {
            let negative = (0..usize::from(set.num_negative_pics)).map(|i| (set.delta_poc_s0[i], set.used_by_curr_pic_s0[i], true));
            let positive = (0..usize::from(set.num_positive_pics)).map(|i| (set.delta_poc_s1[i], set.used_by_curr_pic_s1[i], false));
            for (delta, used, earlier) in negative.chain(positive) {
                match self.held.iter().find(|x| x.poc == poc + delta) {
                    Some(x) => {
                        keep.push(x.slot);
                        if used {
                            if earlier { before.push(x.slot) } else { after.push(x.slot) }
                        }
                    }
                    None if used => bail!("the reference with order count {} is missing", poc + delta),
                    None => {}
                }
            }
        }
        self.held.retain(|x| keep.contains(&x.slot));
        let slot = (0..setup::REFERENCE_SLOTS as u8).find(|s| self.held.iter().all(|x| x.slot != *s)).context("the stream keeps too many pictures")?;
        let mut distance = [0i16; setup::REFERENCE_SLOTS];
        let mut referenced = [false; SLOTS];
        for x in &self.held {
            distance[usize::from(x.slot)] = i16::try_from(poc - x.poc).context("references too far apart")?;
            referenced[usize::from(x.slot)] = true;
        }
        // how many slice header bits the engine is to skip
        let sets = u32::from(sps.num_short_term_ref_pic_sets);
        let (set_bits, skip_bits) = if idr {
            (0, 0)
        } else {
            let set_bits = if !h.short_term_ref_pic_set_sps_flag {
                h.st_rps_bits
            } else if sets > 1 {
                32 - (sets - 1).leading_zeros()
            } else {
                0
            };
            // with no long-term pictures their syntax is one or two empty counts of one bit
            let long_term = if sps.long_term_ref_pics_present_flag { 1 + u32::from(sps.num_long_term_ref_pics_sps > 0) } else { 0 };
            (set_bits, u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4 + 1 + set_bits + long_term)
        };
        let predicted_from_entries = if !idr && !h.short_term_ref_pic_set_sps_flag && set.inter_ref_pic_set_prediction_flag {
            let from = sets.checked_sub(u32::from(set.delta_idx_minus1) + 1).context("reference set prediction")?;
            sps.short_term_ref_pic_set.get(from as usize).context("reference set prediction")?.num_delta_pocs
        } else {
            0
        };
        let declared = sps.max_dec_pic_buffering_minus1[usize::from(sps.max_sub_layers_minus1)];
        let slots = (u32::from(declared) + 1).min(SLOTS as u32);
        ensure!(u32::from(slot) < slots, "the stream keeps more pictures than it declares");
        let layout = Layout { codec: Codec::H265, width: u32::from(sps.width()), height: u32::from(sps.height()), slots };
        let setup = setup::build(&setup::Input {
            sps,
            pps,
            layout,
            stream_bytes: p.stream.len() as u32,
            idr,
            irap,
            slot,
            before: &before,
            after: &after,
            distance,
            header_skip_bits: skip_bits,
            set_bits,
            predicted_from_entries,
        })?;
        // errors are hidden from the first picture of the first list
        let conceal = u32::from(before.first().or(after.first()).copied().unwrap_or(0));
        self.held.push(Held { slot, poc });
        let shown = sps.visible_rectangle();
        let picture = Picture {
            stream: p.stream,
            setup,
            control: 0x52057 | (conceal & 0x1f) << 7,
            layout,
            slot,
            referenced,
            index: self.pictures,
            crop: [shown.min.x, shown.min.y, shown.max.x, shown.max.y],
            display: (self.epoch, poc),
            reorder: usize::from(sps.max_num_reorder_pics[usize::from(sps.max_sub_layers_minus1)]),
            shown: h.pic_output_flag,
            key: irap,
        };
        self.pictures = self.pictures.wrapping_add(1);
        self.running = true;
        Ok(Some(picture))
    }
}
