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

pub fn padded(tokens: usize) -> usize {
    tokens.div_ceil(MULTIPLE) * MULTIPLE
}

/// What differs between the models of this transformer (the reference implementation's `NextDiT`): Z-Image has heads
/// of 128, one key/value head to a query head, padding of both streams to whole runs of 32, a
/// noise level scaled by 1000 and a modulation made straight from its embedding; Lumina-Image 2
/// has heads of 96 with three query heads to a key/value head, no padding, the noise level as it
/// is, and a modulation made after a SiLU of its (wider) embedding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// Width of a head, and the number of key/value heads (the query heads are the width / head).
    pub head: usize,
    pub kv_heads: usize,
    /// Rotary axes (frame, row, column): how many of a head's values each turns, and the base.
    pub axes: [usize; 3],
    pub theta: f64,
    /// The noise level `1 - sigma` is multiplied by this before it is embedded.
    pub time_scale: f32,
    /// Both streams are padded to a multiple of this many tokens (1: not padded) with pad tokens.
    pub multiple: usize,
    /// The blocks' modulation takes a SiLU of the noise level's embedding (Lumina 2).
    pub silu_modulation: bool,
}

impl Config {
    pub const Z_IMAGE: Config = Config { head: 128, kv_heads: 30, axes: [32, 48, 48], theta: 256.0, time_scale: 1000.0, multiple: MULTIPLE, silu_modulation: false };

    /// From the shapes of a file: the width of a head (the query norm's length), the rows of the
    /// first block's joined projection, the model's width, and whether the blocks' modulation
    /// is `adaLN_modulation.1` (after a SiLU) rather than `.0`.
    pub fn from_shapes(head: usize, qkv_rows: usize, dim: usize, silu_modulation: bool) -> anyhow::Result<Config> {
        anyhow::ensure!(head > 0 && dim % head == 0 && qkv_rows > dim && (qkv_rows - dim) % (2 * head) == 0, "a joined projection of {qkv_rows} rows in a model {dim} wide with heads of {head}");
        let kv_heads = (qkv_rows - dim) / (2 * head);
        anyhow::ensure!((dim / head) % kv_heads == 0, "{} query heads over {kv_heads} key/value heads", dim / head);
        Ok(match head {
            128 => Config { kv_heads, ..Config::Z_IMAGE },
            96 => Config { head, kv_heads, axes: [32, 32, 32], theta: 10000.0, time_scale: 1.0, multiple: 1, silu_modulation },
            _ => anyhow::bail!("heads of {head} are not in a model of this family (Z-Image has 128, Lumina-Image 2 has 96)"),
        })
    }

    pub fn padded(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.multiple) * self.multiple
    }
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
    rope_with(&Config::Z_IMAGE, positions)
}

/// [`rope`] for a model of configuration `c`.
pub fn rope_with(c: &Config, positions: &[[u32; 3]]) -> (Vec<f32>, Vec<f32>) {
    let half = c.head / 2;
    let (mut cos, mut sin) = (vec![0.0f32; positions.len() * half], vec![0.0f32; positions.len() * half]);
    for (t, position) in positions.iter().enumerate() {
        let mut at = t * half;
        for (&dim, &p) in c.axes.iter().zip(position) {
            for i in 0..dim / 2 {
                let angle = p as f64 / c.theta.powf((2 * i) as f64 / dim as f64);
                (cos[at], sin[at]) = (angle.cos() as f32, angle.sin() as f32);
                at += 1;
            }
        }
    }
    (cos, sin)
}

/// The caption's positions, padding included: frames 1 to its padded length.
pub fn caption_positions(tokens: usize) -> Vec<[u32; 3]> {
    caption_positions_with(&Config::Z_IMAGE, tokens)
}

pub fn caption_positions_with(c: &Config, tokens: usize) -> Vec<[u32; 3]> {
    (0..c.padded(tokens)).map(|i| [i as u32 + 1, 0, 0]).collect()
}

/// The picture's positions on the frame after the caption, row by row; padding sits at zero.
pub fn picture_positions(caption: usize, height: usize, width: usize) -> Vec<[u32; 3]> {
    picture_positions_with(&Config::Z_IMAGE, caption, height, width)
}

pub fn picture_positions_with(c: &Config, caption: usize, height: usize, width: usize) -> Vec<[u32; 3]> {
    let (h, w) = (height / PATCH, width / PATCH);
    let frame = c.padded(caption) as u32 + 1;
    let mut out: Vec<[u32; 3]> = (0..h * w).map(|i| [frame, (i / w) as u32, (i % w) as u32]).collect();
    out.resize(c.padded(h * w), [0; 3]);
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
        let lumina = Config::from_shapes(96, 3840, 2304, true).unwrap();
        assert_eq!((lumina.kv_heads, lumina.padded(5), lumina.axes), (8, 5, [32, 32, 32]));
        assert_eq!(picture_positions_with(&lumina, 5, 4, 4)[0], [6, 0, 0]);
        assert_eq!(rope_with(&lumina, &[[0, 0, 0]]).0.len(), 48);
        assert!(Config::from_shapes(64, 3840, 2304, true).is_err());
        let (cos, sin) = rope(&[[0, 0, 0]]);
        assert!(cos.iter().all(|&c| c == 1.0) && sin.iter().all(|&s| s == 0.0));
    }
}
