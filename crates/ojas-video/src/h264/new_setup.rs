//! The picture setup of the newer H.264 path of the Blackwell decoders, application id 8: 0x200
//! bytes and the scaling matrices behind them. NVIDIA's public headers do not describe it.
//!
//! Derived from nvrm's `src/video/h264/desc.rs` (MIT, part of waydroid-nvidia, copyright
//! waydroid-nvidia contributors; `LICENSE.nvrm` beside this crate's manifest), whose author
//! compared it byte for byte with captures of NVIDIA's own library. Nothing here has run on
//! hardware.
//!
//! | offset | field |
//! |---|---|
//! | 0x040 | 16 reference entries of 16 bytes, as in the older setup |
//! | 0x140, 0x160, 0x180 | initial RefPicList0 of a P slice, RefPicList0 and 1 of a B slice: 32 positions, unused 0x1f |
//! | 0x1a0, 0x1b0 | inter-view lists, unused (0x1f) |
//! | 0x1c0 | the engine's watchdog |
//! | 0x1c4 | bytes of stream |
//! | 0x1c9 bits 6-7, 0x1ca bits 0-1 | block kinds asked of the luma and chroma planes |
//! | 0x1cc | slot, surface, flags |
//! | 0x1d0, 0x1d4 | bytes a row / 16; 0x1d2 is 0xffff |
//! | 0x1d8 | bit depths, size in macroblocks, chroma format |
//! | 0x1de | 64 bits of parameter set fields |
//! | 0x1e6 | a motion vector row in 256 byte units, flags |
//! | 0x1e8, 0x1ea | frame_num, picture flags |
//! | 0x1ec, 0x1f0 | order counts |
//! | 0x1fc | a term of the width |

use super::refs::MAX_REFS;
use super::setup::{self, put, Input, ORDER_BIAS};

/// `SET_APPLICATION_ID` for this setup.
pub const APPLICATION_ID: u32 = 8;
const SCALING: usize = 0x200;
pub(super) const SIZE: usize = SCALING + 0xe0;
/// The smallest picture NVIDIA's library gives this path.
pub(super) const MIN_WIDTH: u32 = 48;
pub(super) const MIN_HEIGHT: u32 = 64;

/// How the engine is asked to lay out the pictures it writes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum OutputLayout {
    /// The block kinds NVIDIA's library asks for, 1 for the luma and 2 for the chroma plane:
    /// [`crate::tiled::column_rows`].
    #[default]
    Columns,
    /// Kind 0 for both planes, the layout of earlier generations ([`crate::tiled::rows`]); the
    /// H.265 setup, which names no kind, gets it. Whether this path honours it is untried.
    Blocks,
}

impl OutputLayout {
    fn kinds(self) -> [u8; 2] {
        match self {
            OutputLayout::Columns => [1, 2],
            OutputLayout::Blocks => [0, 0],
        }
    }
}

/// The layout a setup of this path asks for.
pub fn output_layout(setup: &[u8]) -> OutputLayout {
    if setup[0x1c9] >> 6 == 0 {
        OutputLayout::Blocks
    } else {
        OutputLayout::Columns
    }
}

/// `SET_CONTROL_PARAMS`: as on the older path; the slot is the one errors are hidden from.
pub(super) fn control_params(conceal_from_slot: u8) -> u32 {
    setup::control_params(conceal_from_slot)
}

/// The initial reference lists of a frame (H.264 8.2.4.2) as positions among the reference
/// entries: P list, then the two B lists. Every reference is listed, however many the slices use.
fn initial_lists(i: &Input) -> [Vec<u8>; 3] {
    let max_frame_num = i.sps.max_frame_num() as i32;
    let current = i.poc[0].min(i.poc[1]);
    let held = || i.references.iter().enumerate().filter_map(|(at, r)| r.map(|r| (at as u8, r)));
    let mut long: Vec<_> = held().filter(|(_, r)| r.long_term.is_some()).collect();
    long.sort_by_key(|(_, r)| r.long_term);
    let mut short: Vec<_> = held().filter(|(_, r)| r.long_term.is_none()).collect();
    short.sort_by_key(|(_, r)| {
        let n = r.frame_num as i32;
        std::cmp::Reverse(if r.frame_num > i.frame_num { n - max_frame_num } else { n })
    });
    let p = short.iter().chain(&long).map(|&(at, _)| at).collect();
    let order = |r: &super::refs::Reference| r.poc[0].min(r.poc[1]);
    let mut before: Vec<_> = short.iter().filter(|(_, r)| order(r) < current).collect();
    before.sort_by_key(|(_, r)| std::cmp::Reverse(order(r)));
    let mut after: Vec<_> = short.iter().filter(|(_, r)| order(r) > current).collect();
    after.sort_by_key(|(_, r)| order(r));
    let b0: Vec<u8> = before.iter().chain(&after).map(|r| r.0).chain(long.iter().map(|r| r.0)).collect();
    let mut b1: Vec<u8> = after.iter().chain(&before).map(|r| r.0).chain(long.iter().map(|r| r.0)).collect();
    if b1.len() > 1 && b1 == b0 {
        b1.swap(0, 1);
    }
    [p, b0, b1]
}

fn put16(d: &mut [u8], at: usize, value: u16) {
    d[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

/// The setup and the scaling matrices of one frame; `intra` says every slice is I or SI.
pub(super) fn build(i: &Input, intra: bool, output: OutputLayout) -> Vec<u8> {
    let (sps, pps, l) = (i.sps, i.pps, i.layout);
    let bias = if sps.pic_order_cnt_type == 0 { ORDER_BIAS } else { 0 };
    let (width_mbs, height_mbs) = (l.width / 16, l.height / 16);
    let mut d = vec![0u8; SIZE];
    setup::references(&mut d[0x40..0x40 + 16 * MAX_REFS], i, bias);
    d[0x140..0x1c0].fill(0x1f);
    for (k, list) in initial_lists(i).iter().enumerate() {
        d[0x140 + 0x20 * k..][..list.len()].copy_from_slice(list);
    }
    // The engine's own watchdog: without it a wedged decode never ends.
    put(&mut d, 0x1c0, (width_mbs * height_mbs).max(8100).saturating_mul(10000));
    put(&mut d, 0x1c4, i.stream_bytes);
    let slot = u32::from(i.slot) & 0x1f;
    // here a slot and the picture's surface are the same number
    put(&mut d, 0x1cc, slot | slot << 5 | 1 << 10 | 1 << 18);
    let pitch = ((l.pitch() >> 4) & 0xfff) as u16;
    put16(&mut d, 0x1d0, pitch);
    put16(&mut d, 0x1d2, 0xffff);
    put16(&mut d, 0x1d4, pitch);
    let [luma_kind, chroma_kind] = output.kinds();
    d[0x1c9] |= luma_kind << 6;
    d[0x1ca] |= chroma_kind;
    let depth = u32::from(sps.bit_depth_luma_minus8 + 8) | u32::from(sps.bit_depth_chroma_minus8 + 8) << 4;
    put(&mut d, 0x1d8, depth | (width_mbs & 0x3ff) << 8 | (height_mbs & 0x3ff) << 18 | (u32::from(sps.chroma_format_idc) & 3) << 28);
    let bit = |v: bool, at: u32| u64::from(v) << at;
    // signed values are cut to their field's width
    let field = |v: i32, width: u32, at: u32| (v as u64 & ((1 << width) - 1)) << at;
    let fields = field(sps.log2_max_frame_num_minus4.into(), 4, 0)
        | field(sps.log2_max_pic_order_cnt_lsb_minus4.into(), 4, 4)
        | field(sps.pic_order_cnt_type.into(), 2, 8)
        | bit(sps.delta_pic_order_always_zero_flag, 10)
        | field(sps.max_num_ref_frames as i32, 5, 11)
        | field(pps.num_ref_idx_l0_default_active_minus1.into(), 5, 16)
        | field(pps.num_ref_idx_l1_default_active_minus1.into(), 5, 21)
        | field(pps.chroma_qp_index_offset.into(), 5, 26)
        | field(pps.second_chroma_qp_index_offset.into(), 5, 31)
        | field(pps.pic_init_qp_minus26.into(), 7, 36)
        | bit(pps.bottom_field_pic_order_in_frame_present_flag, 43)
        | bit(pps.deblocking_filter_control_present_flag, 44)
        | bit(pps.redundant_pic_cnt_present_flag, 45)
        | bit(pps.transform_8x8_mode_flag, 46)
        | bit(pps.constrained_intra_pred_flag, 47)
        | bit(pps.entropy_coding_mode_flag, 48)
        | bit(pps.weighted_pred_flag, 49)
        | field(pps.weighted_bipred_idc.into(), 2, 50)
        | bit(sps.direct_8x8_inference_flag, 62)
        | bit(sps.frame_mbs_only_flag, 63);
    d[0x1de..0x1e6].copy_from_slice(&fields.to_le_bytes());
    // motion vectors are kept for every fourth block of a macroblock when the stream allows it
    let coarse = sps.direct_8x8_inference_flag && sps.frame_mbs_only_flag;
    let row = (width_mbs * if coarse { 4 } else { 16 } * 8).div_ceil(256) & 0x3ff;
    put16(&mut d, 0x1e6, row as u16 | u16::from(!coarse) << 10 | u16::from(sps.qpprime_y_zero_transform_bypass_flag) << 11);
    put16(&mut d, 0x1e8, i.frame_num as u16);
    d[0x1ea] = u8::from(i.is_reference) << 3 | u8::from(intra) << 4;
    put(&mut d, 0x1ec, (i.poc[0] + bias) as u32);
    put(&mut d, 0x1f0, (i.poc[1] + bias) as u32);
    let w = (width_mbs & 0x3ff) << 4;
    put(&mut d, 0x1fc, (((w * 2 + 0x7e) & 0xff80) + 0x13f) >> 8);
    setup::scaling_matrices(&mut d[SCALING..], pps);
    // a picture parameter set with matrices of its own but no 8x8 transform sends no 8x8 ones
    if pps.pic_scaling_matrix_present_flag && !pps.transform_8x8_mode_flag {
        d[SCALING + 96..SIZE].fill(16);
    }
    d
}
