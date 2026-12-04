//! Picture order counts (H.264 8.2.1) and reference picture marking (8.2.5), for frames.
//!
//! The decoder engine builds its own reference lists from the slice headers; what it has to be
//! told is which earlier pictures are references, where each one is, and their numbers.

use super::parser::{MaxLongTermFrameIdx, SliceHeader, Sps};
use anyhow::{bail, Context, Result};

/// The most references a stream may hold.
pub const MAX_REFS: usize = 16;
/// Pictures the decoder keeps: every reference and the one being decoded.
pub const SLOTS: usize = MAX_REFS + 1;

#[derive(Copy, Clone, Debug)]
pub struct Reference {
    /// Which of the decoder's pictures this is.
    pub slot: u8,
    pub frame_num: u32,
    /// `LongTermFrameIdx` of a long-term reference.
    pub long_term: Option<u32>,
    /// Top and bottom field order counts.
    pub poc: [i32; 2],
}

#[derive(Default)]
pub struct References {
    /// Positions are kept from picture to picture; the engine is told them as they are.
    pub entries: [Option<Reference>; MAX_REFS],
    max_long_term: Option<u32>,
    previous: Previous,
}

#[derive(Default)]
struct Previous {
    // of the last reference picture, for pic_order_cnt_type 0
    msb: i32,
    lsb: i32,
    // of the last picture, for types 1 and 2 and for gaps
    frame_num: u32,
    frame_num_offset: i32,
    reset: bool,
    /// frame_num of the last reference picture.
    reference_frame_num: u32,
}

/// The order counts of one picture and what the next one needs from working them out.
#[derive(Copy, Clone, Debug)]
pub struct Order {
    pub poc: [i32; 2],
    msb: i32,
    frame_num_offset: i32,
}

impl References {
    pub fn order(&self, h: &SliceHeader, sps: &Sps, idr: bool, reference: bool) -> Result<Order> {
        let p = &self.previous;
        let frame_num = i32::from(h.frame_num);
        let max_frame_num = sps.max_frame_num() as i32;
        let offset = if idr || p.reset {
            0
        } else if p.frame_num > u32::from(h.frame_num) {
            p.frame_num_offset + max_frame_num
        } else {
            p.frame_num_offset
        };
        let (poc, msb) = match sps.pic_order_cnt_type {
            0 => {
                let max = 1i32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
                let (prev_msb, prev_lsb) = if idr { (0, 0) } else { (p.msb, p.lsb) };
                let lsb = i32::from(h.pic_order_cnt_lsb);
                let msb = if lsb < prev_lsb && prev_lsb - lsb >= max / 2 {
                    prev_msb.wrapping_add(max)
                } else if lsb > prev_lsb && lsb - prev_lsb > max / 2 {
                    prev_msb.wrapping_sub(max)
                } else {
                    prev_msb
                };
                let top = msb.wrapping_add(lsb);
                ([top, top.wrapping_add(h.delta_pic_order_cnt_bottom)], msb)
            }
            1 => {
                let cycle = i32::from(sps.num_ref_frames_in_pic_order_cnt_cycle);
                let mut absolute = if cycle != 0 { offset.wrapping_add(frame_num) } else { 0 };
                if !reference && absolute > 0 {
                    absolute -= 1;
                }
                let mut expected = 0i32;
                if absolute > 0 {
                    let cycles = (absolute - 1) / cycle;
                    let within = ((absolute - 1) % cycle) as usize;
                    expected = cycles.wrapping_mul(sps.expected_delta_per_pic_order_cnt_cycle);
                    for i in 0..=within {
                        expected = expected.wrapping_add(sps.offset_for_ref_frame[i]);
                    }
                }
                if !reference {
                    expected = expected.wrapping_add(sps.offset_for_non_ref_pic);
                }
                let top = expected.wrapping_add(h.delta_pic_order_cnt[0]);
                ([top, top.wrapping_add(sps.offset_for_top_to_bottom_field).wrapping_add(h.delta_pic_order_cnt[1])], 0)
            }
            2 => {
                let n = if idr { 0 } else { offset.wrapping_add(frame_num).wrapping_mul(2) - i32::from(!reference) };
                ([n, n], 0)
            }
            other => bail!("pic_order_cnt_type {other}"),
        };
        Ok(Order { poc, msb, frame_num_offset: offset })
    }

    /// Fail if pictures are missing between the last reference picture and this one.
    pub fn check_gap(&self, h: &SliceHeader, sps: &Sps) -> Result<()> {
        let frame_num = u32::from(h.frame_num);
        let previous = self.previous.reference_frame_num;
        if frame_num != previous && frame_num != (previous + 1) % sps.max_frame_num() {
            if sps.gaps_in_frame_num_value_allowed_flag {
                bail!("streams with gaps in frame_num are not supported yet");
            }
            bail!("pictures are missing: frame_num {frame_num} after {previous}");
        }
        Ok(())
    }

    /// A slot no reference occupies.
    pub fn free_slot(&self) -> u8 {
        (0..SLOTS as u8).find(|s| self.entries.iter().flatten().all(|r| r.slot != *s)).expect("16 references leave one of 17 slots")
    }

    pub fn clear(&mut self) {
        *self = References::default();
    }

    /// Mark references as the decoded picture in `slot` asks. Returns whether it reset the
    /// numbering (memory_management_control_operation 5).
    pub fn mark(&mut self, h: &SliceHeader, sps: &Sps, order: Order, idr: bool, reference: bool, slot: u8) -> Result<bool> {
        let max_frame_num = sps.max_frame_num() as i32;
        let current = i32::from(h.frame_num);
        let mut frame_num = u32::from(h.frame_num);
        let mut poc = order.poc;
        let mut reset = false;
        if reference {
            let mut long_term = None;
            let marking = &h.dec_ref_pic_marking;
            if idr {
                self.entries = [None; MAX_REFS];
                self.max_long_term = None;
                if marking.long_term_reference_flag {
                    long_term = Some(0);
                    self.max_long_term = Some(0);
                }
            } else if marking.adaptive_ref_pic_marking_mode_flag {
                // PicNum of a short-term reference, as seen from the current frame.
                let number = |r: &Reference| if r.frame_num as i32 > current { r.frame_num as i32 - max_frame_num } else { r.frame_num as i32 };
                for op in &marking.inner {
                    let short = |entries: &[Option<Reference>; MAX_REFS]| {
                        let wanted = current - (op.difference_of_pic_nums_minus1 as i32 + 1);
                        entries.iter().position(|e| e.is_some_and(|r| r.long_term.is_none() && number(&r) == wanted)).context("marking names a short-term picture that is not there")
                    };
                    match op.memory_management_control_operation {
                        1 => {
                            let i = short(&self.entries)?;
                            self.entries[i] = None;
                        }
                        2 => {
                            let i = self.entries.iter().position(|e| e.is_some_and(|r| r.long_term == Some(op.long_term_pic_num))).context("marking names a long-term picture that is not there")?;
                            self.entries[i] = None;
                        }
                        3 => {
                            let i = short(&self.entries)?;
                            let index = op.long_term_frame_idx;
                            if self.max_long_term.is_none_or(|m| index > m) {
                                bail!("long-term index {index} above the stream's maximum");
                            }
                            self.drop_where(|r| r.long_term == Some(index));
                            self.entries[i].as_mut().context("reference vanished")?.long_term = Some(index);
                        }
                        4 => {
                            self.max_long_term = match op.max_long_term_frame_idx {
                                MaxLongTermFrameIdx::NoLongTermFrameIndices => None,
                                MaxLongTermFrameIdx::Idx(i) => Some(i),
                            };
                            let max = self.max_long_term;
                            self.drop_where(|r| r.long_term.is_some_and(|i| max.is_none_or(|m| i > m)));
                        }
                        5 => {
                            self.entries = [None; MAX_REFS];
                            self.max_long_term = None;
                            reset = true;
                        }
                        6 => {
                            let index = op.long_term_frame_idx;
                            self.drop_where(|r| r.long_term == Some(index));
                            long_term = Some(index);
                        }
                        other => bail!("memory_management_control_operation {other}"),
                    }
                }
            }
            if reset {
                let first = poc[0].min(poc[1]);
                poc = [poc[0] - first, poc[1] - first];
                frame_num = 0;
            }
            let limit = usize::from(sps.max_num_ref_frames).clamp(1, MAX_REFS);
            // The sliding window: the oldest short-term reference leaves.
            while self.entries.iter().flatten().count() >= limit {
                let oldest = self
                    .entries
                    .iter()
                    .enumerate()
                    .filter_map(|(i, e)| e.filter(|r| r.long_term.is_none()).map(|r| (i, r.frame_num as i32)))
                    .min_by_key(|&(_, n)| if n > current { n - max_frame_num } else { n })
                    .context("the references are full of long-term pictures")?;
                self.entries[oldest.0] = None;
            }
            let free = self.entries.iter().position(Option::is_none).context("no room for a reference")?;
            self.entries[free] = Some(Reference { slot, frame_num, long_term, poc });
        }
        let p = &mut self.previous;
        if reference {
            (p.msb, p.lsb) = if reset { (0, poc[0]) } else { (order.msb, i32::from(h.pic_order_cnt_lsb)) };
            p.reference_frame_num = frame_num;
        }
        p.frame_num = frame_num;
        p.frame_num_offset = if reset { 0 } else { order.frame_num_offset };
        p.reset = false;
        Ok(reset)
    }

    fn drop_where(&mut self, which: impl Fn(&Reference) -> bool) {
        for e in &mut self.entries {
            if e.as_ref().is_some_and(&which) {
                *e = None;
            }
        }
    }
}
