//! Z-Image's host side: the latent as tokens and back, the rotary tables over the caption and
//! the picture's grid, and the padding to whole runs of tokens. The blocks run on the device
//! (`ojas_cuda::zimage`); the reference implementation's `lumina/model.py` is the reference.

/// Latent channels, and the side of the square of latent pixels in one token.
pub const CHANNELS: usize = 16;
pub const PATCH: usize = 2;
/// Numbers in one picture token.
pub const TOKEN: usize = PATCH * PATCH * CHANNELS;
/// Caption and picture are each padded to a multiple of this many tokens.
pub const MULTIPLE: usize = 32;
const HEAD: usize = 128;
/// Rotary axes (frame, row, column): how many of a head's 128 values each turns.
const AXES: [usize; 3] = [32, 48, 48];
const THETA: f64 = 256.0;

pub fn padded(tokens: usize) -> usize {
    tokens.div_ceil(MULTIPLE) * MULTIPLE
}

/// A latent `[16][height][width]` as `[height/2 * width/2][64]`, a token's numbers ordered
/// patch row, patch column, channel.
pub fn patchify(x: &[f32], height: usize, width: usize) -> Vec<f32> {
    let (h, w) = (height / PATCH, width / PATCH);
    let mut out = vec![0.0; h * w * TOKEN];
    each(height, width, |token, latent| out[token] = x[latent]);
    out
}

/// The inverse of [`patchify`].
pub fn unpatchify(tokens: &[f32], height: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0; CHANNELS * height * width];
    each(height, width, |token, latent| out[latent] = tokens[token]);
    out
}

/// Every (index among the tokens' numbers, index in the latent) pair.
fn each(height: usize, width: usize, mut f: impl FnMut(usize, usize)) {
    let w = width / PATCH;
    for c in 0..CHANNELS {
        for y in 0..height {
            for x in 0..width {
                let token = (y / PATCH) * w + x / PATCH;
                f(token * TOKEN + ((y % PATCH) * PATCH + x % PATCH) * CHANNELS + c, (c * height + y) * width + x);
            }
        }
    }
}

/// Per-token `(cos, sin)`, each `[tokens][64]`, for positions (frame, row, column): a head's
/// values turn in adjacent pairs, the axes taking consecutive runs of them.
pub fn rope(positions: &[[u32; 3]]) -> (Vec<f32>, Vec<f32>) {
    let half = HEAD / 2;
    let (mut cos, mut sin) = (vec![0.0f32; positions.len() * half], vec![0.0f32; positions.len() * half]);
    for (t, position) in positions.iter().enumerate() {
        let mut at = t * half;
        for (&dim, &p) in AXES.iter().zip(position) {
            for i in 0..dim / 2 {
                let angle = p as f64 / THETA.powf((2 * i) as f64 / dim as f64);
                (cos[at], sin[at]) = (angle.cos() as f32, angle.sin() as f32);
                at += 1;
            }
        }
    }
    (cos, sin)
}

/// The caption's positions, padding included: frames 1 to its padded length.
pub fn caption_positions(tokens: usize) -> Vec<[u32; 3]> {
    (0..padded(tokens)).map(|i| [i as u32 + 1, 0, 0]).collect()
}

/// The picture's positions on the frame after the caption, row by row; padding sits at zero.
pub fn picture_positions(caption: usize, height: usize, width: usize) -> Vec<[u32; 3]> {
    let (h, w) = (height / PATCH, width / PATCH);
    let frame = padded(caption) as u32 + 1;
    let mut out: Vec<[u32; 3]> = (0..h * w).map(|i| [frame, (i / w) as u32, (i % w) as u32]).collect();
    out.resize(padded(h * w), [0; 3]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_go_back_to_the_latent() {
        let x: Vec<f32> = (0..CHANNELS * 4 * 6).map(|i| i as f32).collect();
        let tokens = patchify(&x, 4, 6);
        // the first token's first numbers are the first pixel's channels
        assert_eq!(&tokens[..2], [x[0], x[4 * 6]]);
        assert_eq!(unpatchify(&tokens, 4, 6), x);
    }

    #[test]
    fn padding_and_positions() {
        assert_eq!((padded(1), padded(32), padded(33)), (32, 32, 64));
        let p = picture_positions(5, 4, 4);
        assert_eq!((p.len(), p[0], p[3], p[4]), (32, [33, 0, 0], [33, 1, 1], [0, 0, 0]));
        let (cos, sin) = rope(&[[0, 0, 0]]);
        assert!(cos.iter().all(|&c| c == 1.0) && sin.iter().all(|&s| s == 0.0));
    }
}
