//! The picture setup NVIDIA's decoder reads for H.264 before the Blackwell generation:
//! `nvdec_h264_pic_s` of NVIDIA's `nvdec_drv.h` (MIT), application id 3. Which values go where
//! was checked against nvrm (MIT, part of waydroid-nvidia), which compared its output with
//! captures of NVIDIA's own library.

use super::parser::{Pps, Sps};
use super::refs::{Reference, MAX_REFS};

/// `SET_APPLICATION_ID` for this setup.
pub const APPLICATION_ID: u32 = 3;
pub const SIZE: usize = 0x2fc;
/// Order counts of `pic_order_cnt_type` 0 are given to the engine moved up by this.
const ORDER_BIAS: i32 = 1 << 16;
/// Two end-of-stream NAL units, which the engine's firmware looks for past the last slice.
const END_OF_STREAM: [u8; 16] = [0, 0, 1, 0x0b, 0, 0, 0, 0, 0, 0, 1, 0x0b, 0, 0, 0, 0];

const ZIGZAG_4X4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const ZIGZAG_8X8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55,
    62, 63,
];

/// How the decoder's pictures and work buffers are laid out.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub width_mbs: u32,
    pub height_mbs: u32,
    /// Bytes per row of a picture plane: a multiple of 64, one block of the engine's tiling.
    pub pitch: u32,
    pub luma_rows: u32,
    pub chroma_rows: u32,
    /// Bytes of the buffer for per-macroblock-row history.
    pub macroblock_history: usize,
}

impl Layout {
    pub fn new(width_mbs: u32, height_mbs: u32) -> Self {
        let (width, height) = (width_mbs * 16, height_mbs * 16);
        Layout {
            width_mbs,
            height_mbs,
            pitch: width.next_multiple_of(64),
            luma_rows: height.next_multiple_of(64),
            chroma_rows: (height / 2).next_multiple_of(64),
            // the open drivers disagree on this one; the larger of their two sizes
            macroblock_history: (width_mbs * 104).max(height_mbs * 128).next_multiple_of(256) as usize,
        }
    }

    pub fn chroma_offset(&self) -> usize {
        (self.pitch * self.luma_rows) as usize
    }

    pub fn picture_bytes(&self) -> usize {
        (self.chroma_offset() + (self.pitch * self.chroma_rows) as usize).next_multiple_of(1 << 16)
    }

    /// Motion vectors kept beside each picture, for all slots.
    pub fn motion_bytes(&self, slots: usize) -> usize {
        (self.width_mbs * 128).next_multiple_of(256) as usize * self.height_mbs.next_multiple_of(2) as usize * slots
    }

    pub fn history_bytes(&self) -> usize {
        (self.width_mbs * 768).next_multiple_of(512) as usize
    }
}

pub struct Input<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub layout: Layout,
    pub references: &'a [Option<Reference>; MAX_REFS],
    /// The slot named in unused reference positions and for hiding errors.
    pub last_reference_slot: u8,
    pub slot: u8,
    pub slices: u32,
    pub stream_bytes: u32,
    pub frame_num: u32,
    pub is_reference: bool,
    pub poc: [i32; 2],
}

fn put(d: &mut [u8], at: usize, value: u32) {
    d[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

pub fn build(i: &Input) -> Vec<u8> {
    let (sps, pps, l) = (i.sps, i.pps, i.layout);
    let bias = if sps.pic_order_cnt_type == 0 { ORDER_BIAS } else { 0 };
    let mut d = vec![0u8; SIZE];
    d[0x34..0x44].copy_from_slice(&END_OF_STREAM);
    d[0x44] = 1; // explicitEOSPresentFlag
    put(&mut d, 0x48, i.stream_bytes);
    put(&mut d, 0x4c, i.slices);
    put(&mut d, 0x50, l.macroblock_history as u32);
    // The engine's own watchdog: without it a wedged decode never ends.
    put(&mut d, 0x54, (l.width_mbs * l.height_mbs).max(8100).saturating_mul(10000));
    put(&mut d, 0x58, u32::from(sps.log2_max_pic_order_cnt_lsb_minus4));
    put(&mut d, 0x5c, u32::from(sps.delta_pic_order_always_zero_flag));
    put(&mut d, 0x60, u32::from(sps.frame_mbs_only_flag));
    put(&mut d, 0x64, l.width_mbs);
    put(&mut d, 0x68, l.height_mbs);
    put(&mut d, 0x6c, 1); // tileFormat KBL, GOB height 2
    put(&mut d, 0x70, u32::from(pps.entropy_coding_mode_flag));
    put(&mut d, 0x74, u32::from(pps.bottom_field_pic_order_in_frame_present_flag));
    put(&mut d, 0x78, u32::from(pps.num_ref_idx_l0_default_active_minus1));
    put(&mut d, 0x7c, u32::from(pps.num_ref_idx_l1_default_active_minus1));
    put(&mut d, 0x80, u32::from(pps.deblocking_filter_control_present_flag));
    put(&mut d, 0x84, u32::from(pps.redundant_pic_cnt_present_flag));
    put(&mut d, 0x88, u32::from(pps.transform_8x8_mode_flag));
    put(&mut d, 0x8c, l.pitch);
    put(&mut d, 0x90, l.pitch);
    // bottom field offsets, in 256-byte units
    put(&mut d, 0x98, l.pitch * (l.height_mbs * 8).next_multiple_of(16) / 256);
    put(&mut d, 0xa4, l.pitch * (l.height_mbs * 4).next_multiple_of(16) / 256);
    put(&mut d, 0xac, (l.history_bytes() / 256) as u32);
    let five = |v: i8| u32::from(v as u8) & 0x1f;
    let flags = u32::from(sps.direct_8x8_inference_flag) << 1
        | u32::from(pps.weighted_pred_flag) << 2
        | u32::from(pps.constrained_intra_pred_flag) << 3
        | u32::from(i.is_reference) << 4
        | (u32::from(sps.log2_max_frame_num_minus4) & 0xf) << 8
        | (u32::from(sps.chroma_format_idc) & 3) << 12
        | (u32::from(sps.pic_order_cnt_type) & 3) << 14
        | (u32::from(pps.pic_init_qp_minus26 as u8) & 0x3f) << 16
        | five(pps.chroma_qp_index_offset) << 22
        | five(pps.second_chroma_qp_index_offset) << 27;
    put(&mut d, 0xb0, flags);
    let picture = u32::from(pps.weighted_bipred_idc & 3)
        | u32::from(i.slot) << 2 // CurrPicIdx
        | u32::from(i.slot) << 9 // CurrColIdx
        | (i.frame_num & 0xffff) << 14;
    put(&mut d, 0xb4, picture);
    put(&mut d, 0xb8, (i.poc[0] + bias) as u32);
    put(&mut d, 0xbc, (i.poc[1] + bias) as u32);
    for (k, entry) in i.references.iter().enumerate() {
        let at = 0xc0 + 16 * k;
        let Some(r) = entry else {
            let s = u32::from(i.last_reference_slot);
            put(&mut d, at, s | s << 7);
            continue;
        };
        let s = u32::from(r.slot);
        let marking = 1 + u32::from(r.long_term.is_some());
        put(&mut d, at, s | s << 7 | 3 << 12 | u32::from(r.long_term.is_some()) << 14 | marking << 17 | marking << 21);
        put(&mut d, at + 4, (r.poc[0] + bias) as u32);
        put(&mut d, at + 8, (r.poc[1] + bias) as u32);
        put(&mut d, at + 12, r.long_term.unwrap_or(r.frame_num));
    }
    // Scaling matrices in raster order; the parser keeps them in the order they are coded.
    for (m, list) in pps.scaling_lists_4x4.iter().enumerate() {
        for (j, &v) in list.iter().enumerate() {
            d[0x1c0 + 16 * m + usize::from(ZIGZAG_4X4[j])] = v;
        }
    }
    for m in 0..2 {
        for (j, &v) in pps.scaling_lists_8x8[m].iter().enumerate() {
            d[0x220 + 64 * m + usize::from(ZIGZAG_8X8[j])] = v;
        }
    }
    // end of the histogram window; the rest of the display parameters stay zero
    put(&mut d, 0x2ec, ((l.width_mbs * 16 - 1) & 0xfff) | ((l.height_mbs * 16 - 1) & 0xfff) << 12);
    d
}

/// `SET_CONTROL_PARAMS`: H.264, with the engine's watchdog and error concealment on.
pub fn control_params(conceal_from_slot: u8) -> u32 {
    0x52053 | u32::from(conceal_from_slot & 0x1f) << 7
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_orders_are_permutations() {
        let mut four = ZIGZAG_4X4;
        four.sort_unstable();
        assert!(four.iter().enumerate().all(|(i, &v)| usize::from(v) == i));
        let mut eight = ZIGZAG_8X8;
        eight.sort_unstable();
        assert!(eight.iter().enumerate().all(|(i, &v)| usize::from(v) == i));
    }

    #[test]
    fn layout_of_small_and_full_hd() {
        let l = Layout::new(11, 9);
        assert_eq!((l.pitch, l.luma_rows, l.chroma_rows, l.picture_bytes()), (192, 192, 128, 1 << 16));
        let l = Layout::new(120, 68);
        assert_eq!((l.pitch, l.luma_rows, l.chroma_rows), (1920, 1088, 576));
    }
}
