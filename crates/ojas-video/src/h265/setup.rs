//! The picture setup NVIDIA's decoder reads for H.265: `nvdec_hevc_pic_s` of NVIDIA's
//! `nvdec_drv.h` (MIT), then the scaling matrices and the tile sizes. Which values go where
//! follows nvrm (MIT, part of waydroid-nvidia), which compared its output with captures of
//! NVIDIA's own library.

use super::parser::{Pps, ScalingLists, Sps};
use crate::picture::{Layout, H265_SCALING_LIST, H265_TILE_SIZES, SETUP_BYTES};
use anyhow::{ensure, Result};

/// `SET_APPLICATION_ID` for this setup.
pub const APPLICATION_ID: u32 = 7;
/// Reference slots the setup can name.
pub const REFERENCE_SLOTS: usize = 16;

pub struct Input<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub layout: Layout,
    pub stream_bytes: u32,
    pub idr: bool,
    pub irap: bool,
    pub slot: u8,
    /// Slots of the pictures this one refers to: those shown before it, then those after.
    pub before: &'a [u8],
    pub after: &'a [u8],
    /// This picture's order count less that of the picture in each slot.
    pub distance: [i16; REFERENCE_SLOTS],
    /// Slice header bits from `slice_pic_order_cnt_lsb` to the end of the reference set.
    pub header_skip_bits: u32,
    /// Of those, the bits of the short-term set or of the index naming one.
    pub set_bits: u32,
    /// Entries of the set an inline predicted set was predicted from.
    pub predicted_from_entries: u32,
}

fn put(d: &mut [u8], at: usize, value: u32) {
    d[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn half(d: &mut [u8], at: usize, value: u16) {
    d[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

/// Pack `(value, bits)` fields into a word from the lowest bit up.
fn pack(fields: &[(u32, u32)]) -> Result<u32> {
    let (mut word, mut at) = (0u32, 0);
    for &(value, bits) in fields {
        ensure!(bits == 32 || value < 1 << bits, "a value of {value} does not fit its {bits} bit field");
        word |= value << at;
        at += bits;
    }
    Ok(word)
}

pub fn build(i: &Input) -> Result<Vec<u8>> {
    let (sps, pps) = (i.sps, i.pps);
    let flag = u32::from;
    let signed = |v: i8| v as u8;
    let (width, height) = (i.layout.width, i.layout.height);
    let filter = i.layout.filter();
    let mut d = vec![0u8; SETUP_BYTES];
    put(&mut d, 0x30, i.stream_bytes.max(16));
    // The engine's own watchdog: without it a wedged decode never ends.
    put(&mut d, 0x3c, (width / 16 * (height / 16)).max(8100).saturating_mul(10000));
    d[0x40] = 1; // tileFormat KBL, GOB height 2
    d[0x41] = 1; // slices carry start codes
    put(&mut d, 0x44, i.layout.pitch());
    put(&mut d, 0x48, i.layout.pitch());
    put(&mut d, 0x4c, width.next_multiple_of(64) * height.next_multiple_of(64) / 16 / 256);
    put(&mut d, 0x50, filter.sao);
    put(&mut d, 0x54, filter.bsd_control);
    half(&mut d, 0x58, width as u16);
    half(&mut d, 0x5a, height as u16);
    let log2_min_block = u32::from(sps.log2_min_luma_coding_block_size_minus3) + 3;
    let log2_min_transform = u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
    put(&mut d, 0x5c, pack(&[
        (u32::from(sps.chroma_format_idc), 4),
        (u32::from(sps.bit_depth_luma_minus8) + 8, 4),
        (u32::from(sps.bit_depth_chroma_minus8) + 8, 4),
        (log2_min_block, 4),
        (log2_min_block + u32::from(sps.log2_diff_max_min_luma_coding_block_size), 4),
        (log2_min_transform, 4),
        (log2_min_transform + u32::from(sps.log2_diff_max_min_luma_transform_block_size), 4),
    ])?);
    put(&mut d, 0x60, pack(&[
        (u32::from(sps.max_transform_hierarchy_depth_inter), 3),
        (u32::from(sps.max_transform_hierarchy_depth_intra), 3),
        (flag(sps.scaling_list_enabled_flag), 1),
        (flag(sps.amp_enabled_flag), 1),
        (flag(sps.sample_adaptive_offset_enabled_flag), 1),
        (0, 18), // PCM
        (flag(sps.temporal_mvp_enabled_flag), 1),
        (flag(sps.strong_intra_smoothing_enabled_flag), 1),
    ])?);
    put(&mut d, 0x64, pack(&[
        (flag(pps.dependent_slice_segments_enabled_flag), 1),
        (flag(pps.output_flag_present_flag), 1),
        (u32::from(pps.num_extra_slice_header_bits), 3),
        (flag(pps.sign_data_hiding_enabled_flag), 1),
        (flag(pps.cabac_init_present_flag), 1),
        (u32::from(pps.num_ref_idx_l0_default_active_minus1) + 1, 4),
        (u32::from(pps.num_ref_idx_l1_default_active_minus1) + 1, 4),
        ((26 + i32::from(pps.init_qp_minus26)) as u32, 7),
        (flag(pps.constrained_intra_pred_flag), 1),
        (flag(pps.transform_skip_enabled_flag), 1),
        (flag(pps.cu_qp_delta_enabled_flag), 1),
        (u32::from(pps.diff_cu_qp_delta_depth), 2),
    ])?);
    d[0x68] = signed(pps.cb_qp_offset);
    d[0x69] = signed(pps.cr_qp_offset);
    d[0x6a] = signed(pps.beta_offset_div2);
    d[0x6b] = signed(pps.tc_offset_div2);
    let tiles = pps.tiles_enabled_flag;
    let (columns, rows) = if tiles { (u32::from(pps.num_tile_columns_minus1) + 1, u32::from(pps.num_tile_rows_minus1) + 1) } else { (1, 1) };
    ensure!(columns <= 20 && rows <= 22, "{columns}x{rows} tiles");
    put(&mut d, 0x6c, pack(&[
        (flag(pps.slice_chroma_qp_offsets_present_flag), 1),
        (flag(pps.weighted_pred_flag), 1),
        (flag(pps.weighted_bipred_flag), 1),
        (flag(pps.transquant_bypass_enabled_flag), 1),
        (flag(tiles), 1),
        (flag(pps.entropy_coding_sync_enabled_flag), 1),
        (if tiles { columns } else { 0 }, 5),
        (if tiles { rows } else { 0 }, 5),
        (flag(!tiles || pps.loop_filter_across_tiles_enabled_flag), 1),
        (flag(pps.loop_filter_across_slices_enabled_flag), 1),
        (flag(pps.deblocking_filter_control_present_flag), 1),
        (flag(pps.deblocking_filter_override_enabled_flag), 1),
        (flag(pps.deblocking_filter_disabled_flag), 1),
        (flag(pps.lists_modification_present_flag), 1),
        (u32::from(pps.log2_parallel_merge_level_minus2) + 2, 3),
        (flag(pps.slice_segment_header_extension_present_flag), 1),
    ])?);
    let references = i.before.len() + i.after.len();
    d[0x70] = references.min(8) as u8;
    // the initial reference lists, repeated until they fill all sixteen places
    for (at, first, second) in [(0x74, i.before, i.after), (0x84, i.after, i.before)] {
        if references > 0 {
            for (place, &slot) in d[at..at + 16].iter_mut().zip(first.iter().chain(second).cycle()) {
                *place = slot;
            }
        }
    }
    for (k, v) in i.distance.iter().enumerate() {
        half(&mut d, 0x94 + 2 * k, *v as u16);
    }
    d[0xb4] = u8::from(i.idr);
    d[0xb5] = u8::from(i.irap);
    d[0xb6] = i.slot;
    half(&mut d, 0xb8, u16::try_from(i.header_skip_bits)?);
    put(&mut d, 0xd4, pack(&[
        (flag(sps.separate_colour_plane_flag), 1),
        (u32::from(sps.log2_max_pic_order_cnt_lsb_minus4), 4),
        (u32::from(sps.num_short_term_ref_pic_sets), 7),
        (u32::from(sps.num_long_term_ref_pics_sps), 6),
        (0, 1), // parsing not disabled
        (i.predicted_from_entries, 8),
        (flag(sps.long_term_ref_pics_present_flag), 1),
    ])?);
    put(&mut d, 0xd8, i.set_bits);
    put(&mut d, 0xe0, 2); // Log2MaxTransformSkipSize without the range extension
    put(&mut d, 0xf0, filter.above);
    put(&mut d, 0xf4, filter.sao_above);
    put(&mut d, 0x100, 4 | u32::from(references == 0) << 5);
    put(&mut d, 0x104, filter.sao_above);
    if sps.scaling_list_enabled_flag {
        // the picture's own matrices, else the sequence's, else the defaults, which the parser
        // has put in the picture's
        let lists = if pps.scaling_list_data_present_flag || !sps.scaling_list_data_present_flag { &pps.scaling_list } else { &sps.scaling_list };
        scaling(&mut d[H265_SCALING_LIST..H265_TILE_SIZES], lists);
    }
    let widths = sizes(tiles && !pps.uniform_spacing_flag, columns, u32::from(sps.pic_width_in_ctbs_y as u16), &pps.column_width_minus1);
    let heights = sizes(tiles && !pps.uniform_spacing_flag, rows, u32::from(sps.pic_height_in_ctbs_y as u16), &pps.row_height_minus1);
    let mut at = H265_TILE_SIZES;
    for &h in &heights {
        for &w in &widths {
            half(&mut d, at, u16::try_from(w)?);
            half(&mut d, at + 2, u16::try_from(h)?);
            at += 4;
        }
    }
    Ok(d)
}

/// What the Blackwell consumer decoder reads behind the public `nvdec_hevc_pic_s`, for a
/// picture `width` luma samples wide: a width term at 0x11c and a half word of ones at 0x120.
/// tinygrad's HEVC decoder writes the term for 1920 wide pictures (0x10) and leaves 0x120 zero;
/// the formula and the ones are nvrm's, which compared them with NVIDIA's own library.
pub fn blackwell_tail(setup: &mut [u8], width: u32) {
    put(setup, 0x11c, (((width * 2 + 0x7e) & 0x3ff80) + 0x13f) >> 8);
    half(setup, 0x120, 0xffff);
}

/// The sizes, in coding tree blocks, of `count` tiles across `total`.
fn sizes(explicit: bool, count: u32, total: u32, minus1: &[u32]) -> Vec<u32> {
    if !explicit {
        return (0..count).map(|i| (i + 1) * total / count - i * total / count).collect();
    }
    let mut v: Vec<u32> = minus1[..count as usize - 1].iter().map(|&x| x + 1).collect();
    v.push(total.saturating_sub(v.iter().sum()));
    v
}

/// The up-right diagonal scan of an `n` by `n` block, as (x, y).
fn diagonal(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..2 * n - 1).flat_map(move |sum| (0..=sum).filter(move |&x| x < n && sum - x < n).map(move |x| (x, sum - x)))
}

/// The engine's scaling block: the DC values of the six 16x16 and two 32x32 matrices, eight
/// zero bytes, then every matrix column by column.
fn scaling(out: &mut [u8], l: &ScalingLists) {
    for m in 0..6 {
        out[m] = (l.scaling_list_dc_coef_minus8_16x16[m] + 8) as u8;
    }
    out[6] = (l.scaling_list_dc_coef_minus8_32x32[0] + 8) as u8;
    out[7] = (l.scaling_list_dc_coef_minus8_32x32[3] + 8) as u8;
    let mut at = 16;
    for m in 0..6 {
        for (i, (x, y)) in diagonal(4).enumerate() {
            out[at + x * 4 + y] = l.scaling_list_4x4[m][i];
        }
        at += 16;
    }
    let larger = l.scaling_list_8x8.iter().chain(&l.scaling_list_16x16).chain([&l.scaling_list_32x32[0], &l.scaling_list_32x32[3]]);
    for list in larger {
        for (i, (x, y)) in diagonal(8).enumerate() {
            out[at + x * 8 + y] = list[i];
        }
        at += 64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_scan_goes_up_and_to_the_right() {
        let first: Vec<_> = diagonal(4).take(6).collect();
        assert_eq!(first, [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]);
        assert_eq!(diagonal(8).count(), 64);
    }

    #[test]
    fn the_blackwell_tail() {
        let mut d = [0u8; 0x130];
        blackwell_tail(&mut d, 1920);
        assert_eq!(d[0x11c..0x124], [0x10, 0, 0, 0, 0xff, 0xff, 0, 0]);
        assert!(d[..0x11c].iter().all(|&b| b == 0));
        blackwell_tail(&mut d, 3840);
        assert_eq!(d[0x11c], 31);
    }

    #[test]
    fn tiles_cover_the_picture() {
        assert_eq!(sizes(false, 3, 10, &[]), [3, 3, 4]);
        assert_eq!(sizes(true, 3, 10, &[1, 4]), [2, 5, 3]);
    }
}
