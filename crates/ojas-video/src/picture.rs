//! One frame as the decoder engine is given it, whatever the codec.

/// The most references either codec keeps, and the frame being decoded.
pub const SLOTS: usize = 17;
/// The most slices one H.264 frame may have here.
pub const MAX_SLICES: usize = 256;

// Places inside `Picture::setup`.
/// H.264: where each slice starts.
pub const H264_SLICE_OFFSETS: usize = 0x300;
/// H.265: the scaling matrices.
pub const H265_SCALING_LIST: usize = 0x200;
/// H.265: the sizes of the tiles.
pub const H265_TILE_SIZES: usize = 0x600;
/// H.264, newer path: the scaling matrices.
pub const H264_NEW_SCALING_LIST: usize = 0x200;
/// H.264, newer path: where the engine's report goes, in the setup's buffer.
pub const H264_NEW_STATUS: usize = 0x700;
/// The longest setup of either codec.
pub const SETUP_BYTES: usize = 0xd00;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Codec {
    H264,
    H265,
    /// H.264 through the newer path of the Blackwell decoders (application id 8): another setup,
    /// other work buffers.
    H264New,
}

impl Codec {
    /// H.264 by either path.
    pub fn is_h264(self) -> bool {
        matches!(self, Codec::H264 | Codec::H264New)
    }
}

/// How the decoder's pictures and work buffers are laid out.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub codec: Codec,
    /// The coded size in luma samples.
    pub width: u32,
    pub height: u32,
    /// How many pictures the stream needs at once: those it may refer to and the one being
    /// decoded. `SLOTS` at most.
    pub slots: u32,
}

impl Layout {
    /// Bytes per row of a picture plane: a multiple of 64, one block of the engine's tiling.
    pub fn pitch(&self) -> u32 {
        self.width.next_multiple_of(64)
    }

    fn luma_rows(&self) -> u32 {
        self.height.next_multiple_of(64)
    }

    pub fn chroma_offset(&self) -> usize {
        self.pitch() as usize * self.luma_rows() as usize
    }

    pub fn picture_bytes(&self) -> usize {
        let chroma = self.pitch() as usize * (self.height / 2).next_multiple_of(64) as usize;
        (self.chroma_offset() + chroma).next_multiple_of(1 << 16)
    }

    /// Motion vectors kept beside the pictures, for all slots.
    pub fn motion_bytes(&self) -> usize {
        match self.codec {
            Codec::H264 => (self.width / 16 * 128).next_multiple_of(256) as usize * (self.height / 16).next_multiple_of(2) as usize * self.slots as usize,
            // room for every slot there can be, as nvrm gives the newer path
            Codec::H264New => Layout { codec: Codec::H264, slots: SLOTS as u32, ..*self }.motion_bytes(),
            Codec::H265 => {
                let (w, h) = (self.width.next_multiple_of(64) as usize, self.height.next_multiple_of(64) as usize);
                (h * h + w * h / 16).max(SLOTS * w * h / 16).next_multiple_of(2 << 20)
            }
        }
    }

    /// H.264: the per-macroblock-row history. The open drivers disagree on its size; this is
    /// the larger of their two.
    pub fn macroblock_history_bytes(&self) -> usize {
        (self.width / 16 * 104).max(self.height / 16 * 128).next_multiple_of(256) as usize
    }

    /// H.264: the history buffer.
    pub fn history_bytes(&self) -> usize {
        (self.width / 16 * 768).next_multiple_of(512) as usize
    }

    /// H.264, newer path: the one work buffer, holding the filter's part, the intra row's and
    /// the further buffer of the Blackwell consumer decoder, one behind the other. Sizes after
    /// nvrm (MIT, `LICENSE.nvrm`).
    pub fn h264_new_work(&self) -> H264NewWork {
        let width = self.width.next_multiple_of(16) as usize;
        let intra_top = width * 16 + 256;
        let further = intra_top + (width * 4).next_multiple_of(256);
        H264NewWork { intra_top, further, bytes: (further + (2 << 20)).next_multiple_of(1 << 16) }
    }

    /// H.265: the in-loop filter's buffer, and where its part above the intra row starts.
    pub fn filter(&self) -> Filter {
        let rows = u64::from(self.height.next_multiple_of(64));
        // bytes for each luma row of the four parts, in order
        let after = |offset: u32, per_row: u64| (((u64::from(offset) << 8) + per_row * rows) >> 8) as u32;
        let sao = after(0, 608);
        let bsd_control = after(sao, 4864);
        let above = after(bsd_control, 152);
        let sao_above = after(above, 2000);
        let intra_top = (rows * (608 + 4864 + 152 + 2000)) as usize;
        Filter { sao, bsd_control, above, sao_above, intra_top, bytes: (intra_top.next_multiple_of(1 << 16) + (2 << 20) + (64 << 10)).next_multiple_of(2 << 20) }
    }
}

impl Filter {
    /// Where the further buffer the Blackwell consumer decoder takes starts: 64 KiB past the
    /// next 64 KiB boundary behind the intra row's part. It is 2 MiB, which `bytes` holds.
    pub fn blackwell(&self) -> usize {
        self.intra_top.next_multiple_of(1 << 16) + (64 << 10)
    }
}

/// Where the parts of [`Layout::h264_new_work`] start; the filter's is at 0.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct H264NewWork {
    pub intra_top: usize,
    /// 2 MiB.
    pub further: usize,
    pub bytes: usize,
}

/// The parts of the H.265 filter buffer; the first four are in units of 256 bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Filter {
    pub sao: u32,
    pub bsd_control: u32,
    pub above: u32,
    pub sao_above: u32,
    pub intra_top: usize,
    pub bytes: usize,
}

/// One frame, ready for the decoder engine.
pub struct Picture {
    /// The slice NAL units, each behind a three byte start code.
    pub stream: Vec<u8>,
    /// The setup block with everything that follows it, `SETUP_BYTES` at most.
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
    /// Whether the stream wants the frame shown at all.
    pub shown: bool,
    /// A picture decoding can start from.
    pub key: bool,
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

    #[test]
    fn the_blackwell_buffer_fits_the_filter() {
        for (width, height) in [(64, 64), (1920, 1088), (2560, 1440), (4096, 2176)] {
            let f = Layout { codec: Codec::H265, width, height, slots: 2 }.filter();
            assert!(f.blackwell() % 256 == 0 && f.blackwell() > f.intra_top && f.blackwell() + (2 << 20) <= f.bytes, "{width}x{height}: {f:?}");
        }
    }

    #[test]
    fn layout_of_small_and_full_hd() {
        let l = Layout { codec: Codec::H264, width: 176, height: 144, slots: 2 };
        assert_eq!((l.pitch(), l.chroma_offset(), l.picture_bytes()), (192, 192 * 192, 1 << 16));
        let l = Layout { codec: Codec::H264, width: 1920, height: 1088, slots: 5 };
        assert_eq!((l.pitch(), l.chroma_offset()), (1920, 1920 * 1088));
    }
}
