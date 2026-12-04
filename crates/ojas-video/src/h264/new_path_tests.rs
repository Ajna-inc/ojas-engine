//! The newer setup against the bytes nvrm's own code (MIT, see `LICENSE.nvrm`) builds for the
//! `CFB0` class from its test stream: `testdata/h264_160x144.golden` holds, for each of the four
//! pictures, the control word and the 0x2e0 bytes of setup and scaling matrices.

use super::*;
use crate::picture::{Picture, H264_NEW_STATUS};

const STREAM: &[u8] = include_bytes!("testdata/h264_160x144.h264");
const GOLDEN: &[u8] = include_bytes!("testdata/h264_160x144.golden");

fn pictures(mut decoder: Decoder, stream: &[u8]) -> Vec<Picture> {
    let mut all = Vec::new();
    decoder
        .decode(stream, |p| {
            all.push(p);
            Ok(())
        })
        .unwrap();
    all
}

#[test]
fn setups_and_control_words_are_nvrms() {
    let ours = pictures(Decoder::with_new_setup(OutputLayout::Columns), STREAM);
    assert_eq!((ours.len(), GOLDEN.len()), (4, 4 * (4 + new_setup::SIZE)));
    for (k, (p, want)) in ours.iter().zip(GOLDEN.chunks(4 + new_setup::SIZE)).enumerate() {
        assert_eq!(p.layout.codec, Codec::H264New);
        assert_eq!(p.control, u32::from_le_bytes(want[..4].try_into().unwrap()), "control word of picture {k}");
        assert_eq!(p.setup.len(), new_setup::SIZE);
        assert!(p.setup.len() <= H264_NEW_STATUS);
        for (at, (a, b)) in p.setup.iter().zip(&want[4..]).enumerate() {
            assert_eq!(a, b, "picture {k}, byte {at:#x}");
        }
    }
}

/// The two layouts differ in the block kinds asked for and nowhere else; the stream and the
/// references are those of the older path.
#[test]
fn layouts_and_the_older_path() {
    let columns = pictures(Decoder::with_new_setup(OutputLayout::Columns), STREAM);
    let blocks = pictures(Decoder::with_new_setup(OutputLayout::Blocks), STREAM);
    let old = pictures(Decoder::new(), STREAM);
    for ((c, b), o) in columns.iter().zip(&blocks).zip(&old) {
        assert_eq!((output_layout(&c.setup), output_layout(&b.setup)), (OutputLayout::Columns, OutputLayout::Blocks));
        let differing: Vec<usize> = (0..c.setup.len()).filter(|&i| c.setup[i] != b.setup[i]).collect();
        assert_eq!(differing, [0x1c9, 0x1ca]);
        assert_eq!((c.setup[0x1c9], c.setup[0x1ca]), (0x40, 2));
        assert_eq!(o.layout.codec, Codec::H264);
        assert_eq!((c.slot, c.referenced, &c.stream, c.display), (o.slot, o.referenced, &o.stream, o.display));
        // the reference entries and the scaling matrices are the same in both setups
        assert_eq!(c.setup[0x200..0x2e0], o.setup[0x1c0..0x2a0]);
        if c.index > 0 {
            assert_eq!(c.setup[0x40..0x140], o.setup[0xc0..0x1c0]);
        }
    }
}
