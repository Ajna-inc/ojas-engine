//! The block layout the decoder engine writes pictures in: blocks of 64 bytes by 16 rows, each
//! two 512-byte groups of 64 bytes by 8 rows. After tinygrad's `extra/hevc` (MIT).

/// Where byte `x` of row `y` lies in a plane of `pitch` bytes a row; `pitch` is a multiple of 64.
pub fn offset(x: usize, y: usize, pitch: usize) -> usize {
    let block = (y / 16) * (pitch / 64) + x / 64;
    let (x, y) = (x % 64, y % 16);
    block * 1024 + (y / 8) * 512 + ((x & 0x0f) | ((y & 0x03) << 4) | ((x & 0x10) << 2) | ((y & 0x04) << 5) | ((x & 0x20) << 3))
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
