//! The block layout the decoder engine writes pictures in: blocks of 64 bytes by 16 rows, each
//! two 512-byte groups of 64 bytes by 8 rows. After tinygrad's `extra/hevc` (MIT).

/// Where byte `x` of row `y` lies in a plane of `pitch` bytes a row; `pitch` is a multiple of 64.
pub fn offset(x: usize, y: usize, pitch: usize) -> usize {
    let block = (y / 16) * (pitch / 64) + x / 64;
    let (x, y) = (x % 64, y % 16);
    block * 1024 + (y / 8) * 512 + ((x & 0x0f) | ((y & 0x03) << 4) | ((x & 0x10) << 2) | ((y & 0x04) << 5) | ((x & 0x20) << 3))
}

/// The same blocks as the Blackwell consumer decoder (`CFB0`) writes H.264 pictures: inside each
/// 512-byte group, columns of `column` bytes by 8 rows lie one after another (8 bytes wide in the
/// luma plane, 16 in the interleaved chroma plane). Found on hardware by matching decoded
/// pictures against software decoding. These are what the copy engine's class header calls the
/// 8-bit and 16-bit block kinds, which the newer H.264 setup asks for by number.
pub fn column_offset(x: usize, y: usize, pitch: usize, column: usize) -> usize {
    let block = (y / 16) * (pitch / 64) + x / 64;
    let (x, y) = (x % 64, y % 16);
    block * 1024 + (y / 8) * 512 + (x / column) * column * 8 + (y % 8) * column + x % column
}

/// [`rows`] for a plane laid out by [`column_offset`].
pub fn column_rows(plane: &[u8], pitch: usize, column: usize, left: usize, top: usize, width: usize, rows: usize, out: &mut Vec<u8>) {
    for y in top..top + rows {
        let mut x = left;
        while x < left + width {
            let n = (column - x % column).min(left + width - x);
            let at = column_offset(x, y, pitch, column);
            out.extend_from_slice(&plane[at..at + n]);
            x += n;
        }
    }
}

/// Copy `rows` rows of `width` bytes, starting at (`left`, `top`) of the tiled `plane`, to the
/// end of `out`.
pub fn rows(plane: &[u8], pitch: usize, left: usize, top: usize, width: usize, rows: usize, out: &mut Vec<u8>) {
    for y in top..top + rows {
        // sixteen bytes at a time lie together
        let mut x = left;
        while x < left + width {
            let n = (16 - x % 16).min(left + width - x);
            let at = offset(x, y, pitch);
            out.extend_from_slice(&plane[at..at + n]);
            x += n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_layouts_give_every_byte_its_own_place() {
        for column in [8, 16] {
            let mut seen = vec![false; 192 * 32];
            for y in 0..32 {
                for x in 0..192 {
                    assert!(!std::mem::replace(&mut seen[column_offset(x, y, 192, column)], true));
                }
            }
            // eight bytes along a row stay together; the next row of the column follows
            assert_eq!(column_offset(0, 1, 192, column), column);
            assert_eq!(column_offset(column, 0, 192, column), column * 8);
        }
    }

    #[test]
    fn every_byte_of_a_block_row_has_its_own_place() {
        let mut seen = vec![false; 192 * 32];
        for y in 0..32 {
            for x in 0..192 {
                let at = offset(x, y, 192);
                assert!(!std::mem::replace(&mut seen[at], true));
            }
        }
    }
}
