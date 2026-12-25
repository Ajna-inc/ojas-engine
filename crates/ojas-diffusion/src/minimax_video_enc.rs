//! The video encoder of MiniMax-H3 on the host: a causal 3-D convolutional network (`EncoderFCN3D`)
//! over clips of 17 frames, run on overlapping spatial tiles that are blended in latent space as
//! the published code does, and the temporal clips joined with the last tokens dropped. Written from
//! the published modules; a device version and the converted released file are checked against it.
//!
//! Pixels are `[3][frames][height][width]` in `-1..=1`, latents `[24][frames][height/16][width/16]`
//! normalised by the file's statistics.

use std::path::Path;

use anyhow::{ensure, Result};
use ojas_formats::safetensors::SafeIndex;

use crate::minimax_video::{blend, split_tiles, Video};

const SPACE: usize = 16;
const EMBED: usize = 24;
const CLIP_LENGTH: usize = 17;
const TOKEN_DROP: usize = 3;
const GROUPS: usize = 32;
const NORM_EPS: f32 = 1e-6;
const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Per level: the spatial and temporal stride of the downsampling convolution (1 and 1: none).
pub const SPACE_DOWN: [usize; 6] = [2, 2, 2, 2, 1, 1];
pub const TIME_DOWN: [usize; 6] = [1, 2, 2, 1, 1, 1];

/// A convolution `[out][in][kt][kh][kw]`.
#[derive(Clone)]
pub struct Conv3 {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub cout: usize,
    pub cin: usize,
    pub k: [usize; 3],
}

impl Conv3 {
    pub fn load(f: &SafeIndex, name: &str) -> Result<Conv3> {
        let s = f.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(s.len() == 5, "{name}: {s:?}");
        Ok(Conv3 { w: f.read_f32(&format!("{name}.weight"))?, b: f.read_f32(&format!("{name}.bias"))?, cout: s[0], cin: s[1], k: [s[2], s[3], s[4]] })
    }
}

pub struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Norm {
    pub fn load(f: &SafeIndex, name: &str) -> Result<Norm> {
        Ok(Norm { w: f.read_f32(&format!("{name}.weight"))?, b: f.read_f32(&format!("{name}.bias"))? })
    }
}

pub enum Block {
    /// `norm1, conv1, norm2, conv2` and a 1x1 shortcut when the width changes
    Res { norm1: Norm, conv1: Conv3, norm2: Norm, conv2: Conv3, shortcut: Option<Conv3> },
    /// a block pruned to its shortcut (the small encoders)
    Shortcut(Option<Conv3>),
}

pub struct Down {
    pub conv: Conv3,
    pub time: usize,
    pub space: usize,
}

pub struct Level {
    pub blocks: Vec<Block>,
    pub down: Option<Down>,
}

/// What the file holds of the encoder.
pub struct Net {
    pub conv_in: Conv3,
    pub levels: Vec<Level>,
    pub norm_out: Norm,
    pub conv_out: Conv3,
    pub quant: Conv3,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl Net {
    pub fn load(f: &SafeIndex) -> Result<Net> {
        let mut levels = Vec::new();
        for i in 0.. {
            let p = format!("encoder.down.{i}");
            let mut blocks = Vec::new();
            for j in 0.. {
                let b = format!("{p}.block.{j}");
                if f.contains(&format!("{b}.norm1.weight")) {
                    let shortcut = f.contains(&format!("{b}.nin_shortcut.weight")).then(|| Conv3::load(f, &format!("{b}.nin_shortcut"))).transpose()?;
                    blocks.push(Block::Res {
                        norm1: Norm::load(f, &format!("{b}.norm1"))?,
                        conv1: Conv3::load(f, &format!("{b}.conv1"))?,
                        norm2: Norm::load(f, &format!("{b}.norm2"))?,
                        conv2: Conv3::load(f, &format!("{b}.conv2"))?,
                        shortcut,
                    });
                } else if f.contains(&format!("{b}.nin_shortcut.weight")) {
                    blocks.push(Block::Shortcut(Some(Conv3::load(f, &format!("{b}.nin_shortcut"))?)));
                } else {
                    break;
                }
            }
            if blocks.is_empty() {
                break;
            }
            ensure!(i < SPACE_DOWN.len(), "more levels than the published encoder has");
            let down = f.contains(&format!("{p}.downsample.conv.weight")).then(|| Conv3::load(f, &format!("{p}.downsample.conv"))).transpose()?.map(|conv| Down { conv, time: TIME_DOWN[i], space: SPACE_DOWN[i] });
            levels.push(Level { blocks, down });
        }
        ensure!(!levels.is_empty(), "no encoder levels in the file");
        Ok(Net {
            conv_in: Conv3::load(f, "encoder.conv_in")?,
            levels,
            norm_out: Norm::load(f, "encoder.norm_out")?,
            conv_out: Conv3::load(f, "encoder.conv_out")?,
            quant: Conv3::load(f, "quant_conv")?,
            mean: f.read_f32("latents_mean")?,
            std: f.read_f32("latents_std")?,
        })
    }
}

/// Reflect `p` entries at the start (`before`) and end of a side of `len`.
pub fn reflect(i: isize, len: usize) -> usize {
    let len = len as isize;
    let mut i = i;
    if i < 0 {
        i = -i;
    }
    if i >= len {
        i = 2 * (len - 1) - i;
    }
    i as usize
}

/// The causal convolution: reflect padding in space `(left, right, top, bottom)`, `front` zero frames
/// in time, then the strided convolution without padding.
pub fn causal_conv(x: &Video, conv: &Conv3, stride: [usize; 3], spatial: [usize; 4], front: usize) -> Video {
    let [c, t, h, w] = x.shape;
    assert_eq!(c, conv.cin, "convolution over {} channels, the tensor has {c}", conv.cin);
    let [kt, kh, kw] = conv.k;
    let (ph, pw) = (h + spatial[2] + spatial[3], w + spatial[0] + spatial[1]);
    let pt = t + front;
    // the padded input, once
    let mut padded = vec![0.0f32; c * pt * ph * pw];
    for ci in 0..c {
        for f in 0..t {
            for y in 0..ph {
                let sy = reflect(y as isize - spatial[2] as isize, h);
                for xx in 0..pw {
                    let sx = reflect(xx as isize - spatial[0] as isize, w);
                    padded[((ci * pt + f + front) * ph + y) * pw + xx] = x.data[((ci * t + f) * h + sy) * w + sx];
                }
            }
        }
    }
    let (ot, oh, ow) = ((pt - kt) / stride[0] + 1, (ph - kh) / stride[1] + 1, (pw - kw) / stride[2] + 1);
    let mut out = Video::zeros([conv.cout, ot, oh, ow]);
    let per = ot * oh * ow;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = conv.cout.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (g, chunk) in out.data.chunks_mut(share * per).enumerate() {
            let padded = &padded;
            s.spawn(move || {
                for (i, plane) in chunk.chunks_exact_mut(per).enumerate() {
                    let o = g * share + i;
                    plane.iter_mut().for_each(|v| *v = conv.b[o]);
                    for ci in 0..c {
                        for dt in 0..kt {
                            for dy in 0..kh {
                                for dx in 0..kw {
                                    let wt = conv.w[(((o * c + ci) * kt + dt) * kh + dy) * kw + dx];
                                    for f in 0..ot {
                                        for y in 0..oh {
                                            let row = &padded[((ci * pt + f * stride[0] + dt) * ph + y * stride[1] + dy) * pw + dx..];
                                            let dst = &mut plane[(f * oh + y) * ow..(f * oh + y + 1) * ow];
                                            for (xx, d) in dst.iter_mut().enumerate() {
                                                *d += wt * row[xx * stride[2]];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// A convolution of the encoder: `pad` on both sides of a side in space, and the causal front.
pub fn conv_same(x: &Video, conv: &Conv3, pad: [usize; 3]) -> Video {
    causal_conv(x, conv, [1; 3], [pad[2], pad[2], pad[1], pad[1]], pad[0] * 2)
}

/// Group normalisation per frame, then SiLU.
pub fn norm_silu(x: &Video, n: &Norm) -> Video {
    let [c, t, h, w] = x.shape;
    let per = h * w;
    let cg = c / GROUPS;
    let mut out = x.clone();
    for f in 0..t {
        for g in 0..GROUPS {
            let at = |ci: usize, i: usize| (ci * t + f) * per + i;
            let (mut sum, mut sq) = (0.0f64, 0.0f64);
            for ci in g * cg..(g + 1) * cg {
                for i in 0..per {
                    let v = f64::from(x.data[at(ci, i)]);
                    sum += v;
                    sq += v * v;
                }
            }
            let count = (cg * per) as f64;
            let mean = sum / count;
            let inv = (1.0 / ((sq / count - mean * mean).max(0.0) + f64::from(NORM_EPS)).sqrt()) as f32;
            for ci in g * cg..(g + 1) * cg {
                for i in 0..per {
                    let v = (x.data[at(ci, i)] - mean as f32) * inv * n.w[ci] + n.b[ci];
                    out.data[at(ci, i)] = v / (1.0 + (-v).exp());
                }
            }
        }
    }
    out
}

fn add(a: &mut Video, b: &Video) {
    a.data.iter_mut().zip(&b.data).for_each(|(x, y)| *x += y);
}

impl Net {
    /// Moments `[2 * 24][t'][h / 16][w / 16]` of one clip of normalised pixels.
    pub fn moments(&self, x: &Video) -> Video {
        let mut h = conv_same(x, &self.conv_in, [1, 1, 1]);
        for level in &self.levels {
            for block in &level.blocks {
                h = match block {
                    Block::Res { norm1, conv1, norm2, conv2, shortcut } => {
                        let y = conv_same(&norm_silu(&h, norm1), conv1, [1, 1, 1]);
                        let skip = match shortcut {
                            Some(s) => conv_same(&h, s, [0, 0, 0]),
                            None => h.clone(),
                        };
                        let mut y = conv_same(&norm_silu(&y, norm2), conv2, [1, 1, 1]);
                        add(&mut y, &skip);
                        y
                    }
                    Block::Shortcut(Some(s)) => conv_same(&h, s, [0, 0, 0]),
                    Block::Shortcut(None) => h,
                };
            }
            if let Some(d) = &level.down {
                // a stride of two pads one more entry at the end of a side, not at the start
                let spatial = if d.space == 2 { [0, 1, 0, 1] } else { [0; 4] };
                h = causal_conv(&h, &d.conv, [d.time, d.space, d.space], spatial, 2);
            }
        }
        let y = conv_same(&norm_silu(&h, &self.norm_out), &self.conv_out, [1, 1, 1]);
        conv_same(&y, &self.quant, [0, 0, 0])
    }
}

pub struct VideoEncoder {
    net: Option<Net>,
    mean: Vec<f32>,
    std: Vec<f32>,
    tile: usize,
    tile_overlap: usize,
}

impl VideoEncoder {
    /// Tiles of `tile` pixels sharing at least `tile_overlap` (the released encoder: 256 and 64).
    pub fn open(path: impl AsRef<Path>, tile: usize, tile_overlap: usize) -> Result<VideoEncoder> {
        let f = SafeIndex::open_file(path.as_ref())?;
        let net = Net::load(&f)?;
        Ok(VideoEncoder { mean: net.mean.clone(), std: net.std.clone(), net: Some(net), tile, tile_overlap })
    }

    /// The tiling and the clips only, for [`Self::encode_with`].
    pub fn tiling(path: impl AsRef<Path>, tile: usize, tile_overlap: usize) -> Result<VideoEncoder> {
        let f = SafeIndex::open_file(path.as_ref())?;
        Ok(VideoEncoder { net: None, mean: f.read_f32("latents_mean")?, std: f.read_f32("latents_std")?, tile, tile_overlap })
    }

    /// The moments of a tile of normalised pixels `[3][clip][h][w]`.
    fn tile_moments(&self, x: &Video) -> Video {
        self.net.as_ref().expect("an encoder with weights").moments(x)
    }

    fn tiled(&self, x: &Video, run: &mut dyn FnMut(&Video) -> Result<Video>) -> Result<Video> {
        let (height, width) = (x.shape[2], x.shape[3]);
        let (y_idx, y_len, y_over) = split_tiles(height, self.tile, self.tile_overlap);
        let (x_idx, x_len, x_over) = split_tiles(width, self.tile, self.tile_overlap);
        let mut rows: Vec<Vec<Video>> = Vec::new();
        for (&yp, &yl) in y_idx.iter().zip(&y_len) {
            let strip = x.slice(2, yp, yp + yl);
            let mut row = Vec::new();
            for (&xp, &xl) in x_idx.iter().zip(&x_len) {
                row.push(run(&strip.slice(3, xp, xp + xl))?);
            }
            rows.push(row);
        }
        let (ly, lx): (Vec<usize>, Vec<usize>) = (y_over.iter().map(|o| o / SPACE).collect(), x_over.iter().map(|o| o / SPACE).collect());
        let mut result: Option<Video> = None;
        for (i, row) in rows.iter().enumerate() {
            let mut line: Option<Video> = None;
            for (j, tile) in row.iter().enumerate() {
                let mut tile = tile.clone();
                if i > 0 {
                    tile = blend(&rows[i - 1][j], &tile, ly[i - 1], 2);
                }
                if j > 0 {
                    tile = blend(&row[j - 1], &tile, lx[j - 1], 3);
                }
                if i < rows.len() - 1 {
                    tile = tile.slice(2, 0, tile.shape[2] - ly[i]);
                }
                if j < row.len() - 1 {
                    tile = tile.slice(3, 0, tile.shape[3] - lx[j]);
                }
                line = Some(match line {
                    Some(l) => l.cat(3, &tile),
                    None => tile,
                });
            }
            let line = line.expect("a row");
            result = Some(match result {
                Some(r) => r.cat(2, &line),
                None => line,
            });
        }
        Ok(result.expect("a picture"))
    }

    pub fn encode(&self, pixels: &Video) -> Result<Video> {
        self.encode_with(pixels, &mut |tile| Ok(self.tile_moments(tile)))
    }

    /// [`Self::encode`] with `run` making the moments of each tile of normalised pixels.
    /// `pixels` is `[3][frames][h][w]` in `-1..=1`, the sides multiples of 16.
    pub fn encode_with(&self, pixels: &Video, run: &mut dyn FnMut(&Video) -> Result<Video>) -> Result<Video> {
        let [c, frames, h, w] = pixels.shape;
        ensure!(c == 3 && frames > 0 && h % SPACE == 0 && w % SPACE == 0 && h > 0 && w > 0, "pixels of shape {:?}", pixels.shape);
        let mut x = pixels.clone();
        let per = frames * h * w;
        for (ch, plane) in x.data.chunks_exact_mut(per).enumerate() {
            plane.iter_mut().for_each(|v| *v = ((*v + 1.0) * 0.5 - PIXEL_MEAN[ch]) / PIXEL_STD[ch]);
        }
        let moments = if frames == 1 {
            let m = self.tiled(&x, run)?;
            m.slice(1, m.shape[1] - 1, m.shape[1])
        } else {
            let mut joined: Option<Video> = None;
            for i in 0..frames.div_ceil(CLIP_LENGTH) {
                let mut clip = x.slice(1, i * CLIP_LENGTH, ((i + 1) * CLIP_LENGTH).min(frames));
                if clip.shape[1] < CLIP_LENGTH {
                    let last = clip.slice(1, clip.shape[1] - 1, clip.shape[1]);
                    while clip.shape[1] < CLIP_LENGTH {
                        clip = clip.cat(1, &last);
                    }
                }
                let m = self.tiled(&clip, run)?;
                joined = Some(match joined {
                    Some(j) => j.cat(1, &m),
                    None => m,
                });
            }
            let j = joined.expect("a clip");
            j.slice(1, 0, j.shape[1] - TOKEN_DROP)
        };
        // the mean half of the moments, normalised
        let [mc, mt, mh, mw] = moments.shape;
        ensure!(mc == 2 * EMBED, "{mc} moment channels");
        let per = mt * mh * mw;
        let mut out = Video::zeros([EMBED, mt, mh, mw]);
        for ch in 0..EMBED {
            for i in 0..per {
                out.data[ch * per + i] = (moments.data[ch * per + i] - self.mean[ch]) / self.std[ch];
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rel_l2;

    fn reference() -> Option<(VideoEncoder, SafeIndex)> {
        let dir = std::env::var("OJAS_MINIMAX_VIDEO_ENC_REF").ok()?;
        Some((VideoEncoder::open(format!("{dir}/weights.safetensors"), 48, 32).unwrap(), SafeIndex::open_file(format!("{dir}/io.safetensors")).unwrap()))
    }

    fn pixels(io: &SafeIndex, name: &str) -> Video {
        let s = io.shape(name).unwrap();
        Video { shape: [s[1], s[2], s[3], s[4]], data: io.read_f32(name).unwrap() }
    }

    /// `python tools/minimax/video_encoder_reference.py <the reference implementation> <dir>`, then `OJAS_MINIMAX_VIDEO_ENC_REF=<dir>`.
    #[test]
    fn a_clip_matches_reference() {
        let Some((enc, io)) = reference() else { return };
        let got = enc.encode(&pixels(&io, "clip")).unwrap();
        let want = io.read_f32("clip_z").unwrap();
        assert_eq!(got.data.len(), want.len(), "{:?}", got.shape);
        let err = rel_l2(&got.data, &want);
        println!("MiniMax video encoder, a clip to {:?}, against the reference implementation: rel-L2 {err:.2e}", got.shape);
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn a_still_matches_reference() {
        let Some((enc, io)) = reference() else { return };
        let got = enc.encode(&pixels(&io, "still")).unwrap();
        let want = io.read_f32("still_z").unwrap();
        assert_eq!(got.data.len(), want.len());
        let err = rel_l2(&got.data, &want);
        println!("MiniMax video encoder, a still, against the reference implementation: rel-L2 {err:.2e}");
        assert!(err < 1e-4, "{err}");
    }
}
