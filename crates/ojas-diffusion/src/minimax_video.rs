//! The video decoder of MiniMax-H3 on the host: a ViT over the latent tokens (with register
//! tokens and a 3-D rotary embedding), unpatchified into pixels, run on overlapping spatial tiles
//! and temporal chunks that are blended together as the published code does. Written from the
//! published modules; a device kernel and the converted released file are checked against it.
//!
//! A latent is `[24][frames][height][width]`, pixels are `[3][frames][height][width]` in `0..=1`.

use std::f64::consts::PI;
use std::path::Path;

use anyhow::{ensure, Result};
use ojas_formats::safetensors::SafeIndex;

const SPACE: usize = 16;
const TIME: usize = 4;
const Z_CHANNELS: usize = 24;
const OUT_CHANNELS: usize = 3;
pub(crate) const REGISTERS: usize = 4;
const EPS: f32 = 1e-5;
pub(crate) const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub(crate) const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Latent frames of a clip the encoder was trained on, and the tokens it drops from the end.
const CLIP_LENGTH: usize = 17;
const TOKEN_DROP: usize = 3;

/// The decoder's shape that the file does not say, and the tiling.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub heads: usize,
    pub dim_head: usize,
    /// Pixels of a tile's side, and the least two tiles share.
    pub tile: usize,
    pub tile_overlap: usize,
}

impl Config {
    /// What the released decoder is: 32 heads of 64, tiles of 256 pixels sharing 64.
    pub const RELEASED: Config = Config { heads: 32, dim_head: 64, tile: 256, tile_overlap: 64 };
}

/// `[c][frames][height][width]`
#[derive(Clone, Debug)]
pub struct Video {
    pub shape: [usize; 4],
    pub data: Vec<f32>,
}

impl Video {
    pub(crate) fn zeros(shape: [usize; 4]) -> Video {
        Video { shape, data: vec![0.0; shape.iter().product()] }
    }

    pub(crate) fn at(&self, c: usize, f: usize, y: usize, x: usize) -> usize {
        let [_, nf, h, w] = self.shape;
        ((c * nf + f) * h + y) * w + x
    }

    /// `from..to` along `dim` (1 frames, 2 rows, 3 columns).
    pub fn slice(&self, dim: usize, from: usize, to: usize) -> Video {
        let mut shape = self.shape;
        shape[dim] = to - from;
        let mut out = Video::zeros(shape);
        let off = |d: usize| if d == dim { from } else { 0 };
        for c in 0..shape[0] {
            for f in 0..shape[1] {
                for y in 0..shape[2] {
                    for x in 0..shape[3] {
                        let to = out.at(c, f, y, x);
                        out.data[to] = self.data[self.at(c, f + off(1), y + off(2), x + off(3))];
                    }
                }
            }
        }
        out
    }

    /// `other` after `self` along `dim`.
    pub fn cat(&self, dim: usize, other: &Video) -> Video {
        let mut shape = self.shape;
        shape[dim] += other.shape[dim];
        let mut out = Video::zeros(shape);
        out.put(self, [0; 4]);
        let mut at = [0; 4];
        at[dim] = self.shape[dim];
        out.put(other, at);
        out
    }

    /// Write `src` at `at`.
    pub(crate) fn put(&mut self, src: &Video, at: [usize; 4]) {
        for c in 0..src.shape[0] {
            for f in 0..src.shape[1] {
                for y in 0..src.shape[2] {
                    for x in 0..src.shape[3] {
                        let i = self.at(c + at[0], f + at[1], y + at[2], x + at[3]);
                        self.data[i] = src.data[src.at(c, f, y, x)];
                    }
                }
            }
        }
    }
}

/// The tail of `a` fades into the head of `b` over `extent` entries along `dim`; the result is as
/// long as `b`.
pub(crate) fn blend(a: &Video, b: &Video, extent: usize, dim: usize) -> Video {
    let extent = extent.min(a.shape[dim]).min(b.shape[dim]);
    let (tail, head) = (a.slice(dim, a.shape[dim] - extent, a.shape[dim]), b.slice(dim, 0, extent));
    let mut mixed = head.clone();
    for c in 0..mixed.shape[0] {
        for f in 0..mixed.shape[1] {
            for y in 0..mixed.shape[2] {
                for x in 0..mixed.shape[3] {
                    let pos = [0, f, y, x][dim];
                    let w = pos as f32 / extent as f32;
                    let i = mixed.at(c, f, y, x);
                    mixed.data[i] = tail.data[i] * (1.0 - w) + head.data[i] * w;
                }
            }
        }
    }
    if extent < b.shape[dim] {
        mixed.cat(dim, &b.slice(dim, extent, b.shape[dim]))
    } else {
        mixed
    }
}

/// Starts, lengths and overlaps of the tiles along a side of `len` pixels.
pub(crate) fn split_tiles(len: usize, tile: usize, least: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if tile >= len {
        return (vec![0], vec![len], vec![]);
    }
    let mut n = len.div_ceil(tile);
    let (mut overlaps, remaining) = loop {
        let overlaps = vec![least; n - 1];
        let total = (tile * n) as isize - (least * (n - 1)) as isize - len as isize;
        if total < 0 {
            n += 1;
        } else {
            break (overlaps, total as usize);
        }
    };
    for i in 0..remaining / SPACE {
        overlaps[i % (n - 1)] += SPACE;
    }
    let mut starts = vec![0];
    for o in &overlaps {
        starts.push(starts.last().expect("one start") + tile - o);
    }
    (starts, vec![tile; n], overlaps)
}

pub(crate) struct Linear {
    pub(crate) w: Vec<f32>,
    pub(crate) b: Option<Vec<f32>>,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

impl Linear {
    pub(crate) fn load(f: &SafeIndex, name: &str) -> Result<Linear> {
        let shape = f.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(shape.len() >= 2, "{name}: {shape:?}");
        let (n, k) = (shape[0], shape[1..].iter().product());
        let b = f.contains(&format!("{name}.bias")).then(|| f.read_f32(&format!("{name}.bias"))).transpose()?;
        Ok(Linear { w: f.read_f32(&format!("{name}.weight"))?, b, n, k })
    }

    pub(crate) fn apply(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.k;
        let mut out = vec![0.0; rows * self.n];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let share = rows.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (xs, ys) in x.chunks(share * self.k).zip(out.chunks_mut(share * self.n)) {
                s.spawn(move || {
                    for (r, y) in xs.chunks_exact(self.k).zip(ys.chunks_exact_mut(self.n)) {
                        for (o, v) in y.iter_mut().enumerate() {
                            let w = &self.w[o * self.k..(o + 1) * self.k];
                            *v = w.iter().zip(r).map(|(a, b)| a * b).sum::<f32>() + self.b.as_ref().map_or(0.0, |b| b[o]);
                        }
                    }
                });
            }
        });
        out
    }
}

pub(crate) fn rms_norm(x: &mut [f32], width: usize, weight: Option<&[f32]>) {
    for row in x.chunks_exact_mut(width) {
        let ms = row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / width as f64;
        let inv = (1.0 / (ms + f64::from(EPS)).sqrt()) as f32;
        for (i, v) in row.iter_mut().enumerate() {
            *v *= inv * weight.map_or(1.0, |w| w[i]);
        }
    }
}

/// `1 / 100^(i * step)` for each rotary frequency of an axis: a head turns 3/4 of its width, in
/// pairs, over three axes.
pub(crate) fn frequencies(dim_head: usize) -> Vec<f64> {
    let rope_dim = (dim_head as f64 * 0.75) as usize;
    let step = 6.0 / rope_dim as f64;
    (0..).map(|i| i as f64 * step).take_while(|e| *e < 1.0).map(|e| 1.0 / 100f64.powf(e)).collect()
}

/// The turn of every token of a tile of `[t, h, w]` latent tokens, the registers and the last
/// token after them: `(pairs, [tokens][cosines then sines])`. Entry `i` of a head is turned with
/// entry `i + pairs`.
pub fn rope_table(dim_head: usize, shape: [usize; 3]) -> (usize, Vec<f32>) {
    let freqs = frequencies(dim_head);
    let pairs = 3 * freqs.len();
    let axis = |n: usize, i: usize| ((i as f64 + 0.5) / n as f64) * 2.0 - 1.0;
    let mut out = Vec::new();
    let mut push = |angles: Vec<f64>| {
        out.extend(angles.iter().map(|a| a.cos() as f32));
        out.extend(angles.iter().map(|a| a.sin() as f32));
    };
    for a in 0..shape[0] {
        for b in 0..shape[1] {
            for c in 0..shape[2] {
                let ids = [axis(shape[0], a), axis(shape[1], b), axis(shape[2], c)];
                push(ids.iter().flat_map(|id| freqs.iter().map(move |f| 2.0 * PI * id * f)).collect());
            }
        }
    }
    for _ in 0..REGISTERS + 1 {
        push(vec![0.0; pairs]);
    }
    (pairs, out)
}

/// Pixel patches `[t * h * w][3 * 4 * 16 * 16]` (a token each) to pixels `[3][4t][16h][16w]`.
pub fn unpatchify(patches: &[f32], [t, h, w]: [usize; 3]) -> Video {
    let per = OUT_CHANNELS * TIME * SPACE * SPACE;
    let mut out = Video::zeros([OUT_CHANNELS, t * TIME, h * SPACE, w * SPACE]);
    for ti in 0..t {
        for yi in 0..h {
            for xi in 0..w {
                let row = &patches[((ti * h + yi) * w + xi) * per..][..per];
                for c in 0..OUT_CHANNELS {
                    for pt in 0..TIME {
                        for py in 0..SPACE {
                            for px in 0..SPACE {
                                let i = out.at(c, ti * TIME + pt, yi * SPACE + py, xi * SPACE + px);
                                out.data[i] = row[((c * TIME + pt) * SPACE + py) * SPACE + px];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

pub(crate) struct Block {
    pub(crate) norm1: Vec<f32>,
    pub(crate) qkv: Linear,
    pub(crate) out: Linear,
    pub(crate) scale1: Vec<f32>,
    pub(crate) norm2: Vec<f32>,
    pub(crate) w1: Linear,
    pub(crate) w2: Linear,
    pub(crate) scale2: Vec<f32>,
}

impl Block {
    pub(crate) fn load(f: &SafeIndex, p: &str) -> Result<Block> {
        Ok(Block {
            norm1: f.read_f32(&format!("{p}.norm1.weight"))?,
            qkv: Linear::load(f, &format!("{p}.attn.to_qkv"))?,
            out: Linear::load(f, &format!("{p}.attn.to_out"))?,
            scale1: f.read_f32(&format!("{p}.scale1"))?,
            norm2: f.read_f32(&format!("{p}.norm2.weight"))?,
            w1: Linear::load(f, &format!("{p}.ff.w1"))?,
            w2: Linear::load(f, &format!("{p}.ff.w2"))?,
            scale2: f.read_f32(&format!("{p}.scale2"))?,
        })
    }
}

struct Decoder {
    embed: Linear,
    registers: Vec<f32>,
    blocks: Vec<Block>,
    norm_out: (Vec<f32>, Vec<f32>),
    proj_out: Linear,
    dim: usize,
    heads: usize,
    dim_head: usize,
    /// `1 / base^(i * step)` for each of the rotary frequencies of an axis
    freqs: Vec<f64>,
}

impl Decoder {
    fn load(f: &SafeIndex, c: Config) -> Result<Decoder> {
        let embed = Linear::load(f, "decoder.x_embedder")?;
        let dim = embed.n;
        ensure!(dim == c.heads * c.dim_head, "a width of {dim} is not {} heads of {}", c.heads, c.dim_head);
        let layers = (0..).take_while(|i| f.contains(&format!("decoder.transformer_blocks.{i}.norm1.weight"))).count();
        ensure!(layers > 0, "no transformer blocks in the file");
        let blocks = (0..layers)
            .map(|i| {
                let p = format!("decoder.transformer_blocks.{i}");
                Ok(Block {
                    norm1: f.read_f32(&format!("{p}.norm1.weight"))?,
                    qkv: Linear::load(f, &format!("{p}.attn.to_qkv"))?,
                    out: Linear::load(f, &format!("{p}.attn.to_out"))?,
                    scale1: f.read_f32(&format!("{p}.scale1"))?,
                    norm2: f.read_f32(&format!("{p}.norm2.weight"))?,
                    w1: Linear::load(f, &format!("{p}.ff.w1"))?,
                    w2: Linear::load(f, &format!("{p}.ff.w2"))?,
                    scale2: f.read_f32(&format!("{p}.scale2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // the rotary embedding turns 3/4 of a head, on pairs: `arange(0, 1, 6 / rope_dim)` frequencies a axis
        let freqs = frequencies(c.dim_head);
        Ok(Decoder {
            embed,
            registers: f.read_f32("decoder.register_tokens")?,
            blocks,
            norm_out: (f.read_f32("decoder.norm_out.weight")?, f.read_f32("decoder.norm_out.bias")?),
            proj_out: Linear::load(f, "decoder.proj_out")?,
            dim,
            heads: c.heads,
            dim_head: c.dim_head,
            freqs,
        })
    }

    /// Angles of every pair of the rotated part of a head, for each token: three axes of
    /// `freqs.len()` each. Tokens are `(t, y, x)` in order, then the registers and the last one at 0.
    fn angles(&self, [t, h, w]: [usize; 3]) -> Vec<Vec<f64>> {
        let axis = |n: usize, i: usize| ((i as f64 + 0.5) / n as f64) * 2.0 - 1.0;
        let mut out = Vec::new();
        for a in 0..t {
            for b in 0..h {
                for c in 0..w {
                    let ids = [axis(t, a), axis(h, b), axis(w, c)];
                    out.push(ids.iter().flat_map(|id| self.freqs.iter().map(move |f| 2.0 * PI * id * f)).collect());
                }
            }
        }
        out.extend((0..REGISTERS + 1).map(|_| vec![0.0; 3 * self.freqs.len()]));
        out
    }

    /// Normalise a head, then turn its first `2 * angles.len()` entries pairwise (entry `i` with `i + pairs`).
    fn rms_rope(&self, head: &mut [f32], angles: &[f64]) {
        rms_norm(head, self.dim_head, None);
        let pairs = angles.len();
        for (i, a) in angles.iter().enumerate() {
            let (c, s) = (a.cos() as f32, a.sin() as f32);
            let (x1, x2) = (head[i], head[i + pairs]);
            head[i] = c * x1 - s * x2;
            head[i + pairs] = c * x2 + s * x1;
        }
    }

    /// `z` is `[24][t][h][w]` after the 1x1x1 convolution; pixels come out `[3][4t][16h][16w]`.
    fn run(&self, z: &Video) -> Video {
        let [_, t, h, w] = z.shape;
        let n = t * h * w;
        let rows: Vec<f32> = (0..n).flat_map(|i| (0..Z_CHANNELS).map(move |c| (c, i))).map(|(c, i)| z.data[c * n + i]).collect();
        let mut x = self.embed.apply(&rows);
        x.extend_from_slice(&self.registers);
        x.extend(std::iter::repeat(0.0).take(self.dim));
        let s = x.len() / self.dim;
        let angles = self.angles([t, h, w]);
        let (d, dh) = (self.dim, self.dim_head);
        for b in &self.blocks {
            let mut h1 = x.clone();
            rms_norm(&mut h1, d, Some(&b.norm1));
            let qkv = b.qkv.apply(&h1);
            // per head `[q, k, v]` of a head's width each
            let mut q = vec![0.0f32; s * d];
            let mut k = vec![0.0f32; s * d];
            let mut v = vec![0.0f32; s * d];
            for r in 0..s {
                for hd in 0..self.heads {
                    let base = r * 3 * d + hd * 3 * dh;
                    q[r * d + hd * dh..][..dh].copy_from_slice(&qkv[base..base + dh]);
                    k[r * d + hd * dh..][..dh].copy_from_slice(&qkv[base + dh..base + 2 * dh]);
                    v[r * d + hd * dh..][..dh].copy_from_slice(&qkv[base + 2 * dh..base + 3 * dh]);
                    self.rms_rope(&mut q[r * d + hd * dh..][..dh], &angles[r]);
                    self.rms_rope(&mut k[r * d + hd * dh..][..dh], &angles[r]);
                }
            }
            let mut att = vec![0.0f32; s * d];
            let scale = 1.0 / (dh as f32).sqrt();
            for hd in 0..self.heads {
                for i in 0..s {
                    let qi = &q[i * d + hd * dh..][..dh];
                    let scores: Vec<f32> = (0..s).map(|j| qi.iter().zip(&k[j * d + hd * dh..][..dh]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                    let top = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let e: Vec<f32> = scores.iter().map(|v| (v - top).exp()).collect();
                    let sum: f32 = e.iter().sum();
                    let o = &mut att[i * d + hd * dh..][..dh];
                    for (j, wgt) in e.iter().enumerate() {
                        for (acc, val) in o.iter_mut().zip(&v[j * d + hd * dh..][..dh]) {
                            *acc += wgt / sum * val;
                        }
                    }
                }
            }
            let proj = b.out.apply(&att);
            for (i, (xv, p)) in x.iter_mut().zip(&proj).enumerate() {
                *xv += b.scale1[i % d] * p;
            }
            let mut h2 = x.clone();
            rms_norm(&mut h2, d, Some(&b.norm2));
            let up = b.w1.apply(&h2);
            let inner = b.w1.n / 2;
            let act: Vec<f32> = up.chunks_exact(2 * inner).flat_map(|r| (0..inner).map(move |i| r[i] / (1.0 + (-r[i]).exp()) * r[inner + i])).collect();
            let down = b.w2.apply(&act);
            for (i, (xv, p)) in x.iter_mut().zip(&down).enumerate() {
                *xv += b.scale2[i % d] * p;
            }
        }
        // LayerNorm, then the head, over the picture's tokens only
        let mut tokens = x[..n * d].to_vec();
        for row in tokens.chunks_exact_mut(d) {
            let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / d as f64;
            let var = row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + f64::from(EPS)).sqrt();
            for (i, v) in row.iter_mut().enumerate() {
                *v = ((f64::from(*v) - mean) * inv) as f32 * self.norm_out.0[i] + self.norm_out.1[i];
            }
        }
        unpatchify(&self.proj_out.apply(&tokens), [t, h, w])
    }
}

/// The decoder and its tiling.
pub struct VideoDecoder {
    /// The network on the host; a decoder whose tiles run elsewhere ([`Self::tiling`]) has none.
    net: Option<(Linear, Decoder)>,
    mean: Vec<f32>,
    std: Vec<f32>,
    config: Config,
}

impl VideoDecoder {
    pub fn open(path: impl AsRef<Path>, config: Config) -> Result<VideoDecoder> {
        let f = SafeIndex::open_file(path.as_ref())?;
        Ok(VideoDecoder { net: Some((Linear::load(&f, "post_quant_conv")?, Decoder::load(&f, config)?)), mean: f.read_f32("latents_mean")?, std: f.read_f32("latents_std")?, config })
    }

    /// The tiling and the temporal chunks only, for [`Self::decode_with`]: no weight is read but the
    /// latents' statistics.
    pub fn tiling(path: impl AsRef<Path>, config: Config) -> Result<VideoDecoder> {
        let f = SafeIndex::open_file(path.as_ref())?;
        Ok(VideoDecoder { net: None, mean: f.read_f32("latents_mean")?, std: f.read_f32("latents_std")?, config })
    }

    /// One tile of latents (after the denormalisation) to raw decoder output.
    fn tile(&self, z: &Video) -> Video {
        let (post_quant, decoder) = self.net.as_ref().expect("a decoder with weights");
        let [_, t, h, w] = z.shape;
        let n = t * h * w;
        let rows: Vec<f32> = (0..n).flat_map(|i| (0..Z_CHANNELS).map(move |c| (c, i))).map(|(c, i)| z.data[c * n + i]).collect();
        let moved = post_quant.apply(&rows);
        let mut m = Video::zeros([Z_CHANNELS, t, h, w]);
        for i in 0..n {
            for c in 0..Z_CHANNELS {
                m.data[c * n + i] = moved[i * Z_CHANNELS + c];
            }
        }
        decoder.run(&m)
    }

    /// Tiles of the picture decoded one by one and blended; `frames` are those kept of each.
    fn tiled(&self, z: &Video, frames: std::ops::Range<usize>, run: &mut dyn FnMut(&Video) -> Result<Video>) -> Result<Video> {
        let [_, _, zh, zw] = z.shape;
        let (height, width) = (zh * SPACE, zw * SPACE);
        let (c, least) = (self.config.tile, self.config.tile_overlap);
        let (y_idx, y_len, y_over) = split_tiles(height, c, least);
        let (x_idx, x_len, x_over) = split_tiles(width, c, least);
        let mut canvas: Option<Video> = None;
        let mut strip: Option<Video> = None;
        let mut out_y = 0;
        for (i, (&y_pos, &y_size)) in y_idx.iter().zip(&y_len).enumerate() {
            let rows = z.slice(2, y_pos / SPACE, (y_pos + y_size) / SPACE);
            let mut new_strip: Option<Video> = None;
            let mut left_tail: Option<Video> = None;
            let mut out_x = 0;
            let mut tile_height = 0;
            for j in 0..x_idx.len() {
                let part = rows.slice(3, x_idx[j] / SPACE, (x_idx[j] + x_len[j]) / SPACE);
                let all = run(&part)?;
                let mut tile = all.slice(1, frames.start.min(all.shape[1]), frames.end.min(all.shape[1]));
                if i > 0 {
                    let above = strip.as_ref().expect("a strip").slice(3, x_idx[j], x_idx[j] + x_len[j]);
                    tile = blend(&above, &tile, y_over[i - 1], 2);
                }
                if j > 0 {
                    tile = blend(left_tail.as_ref().expect("a tail"), &tile, x_over[j - 1], 3);
                }
                let last_x = j == x_idx.len() - 1;
                if !last_x {
                    left_tail = Some(tile.slice(3, tile.shape[3] - x_over[j], tile.shape[3]));
                    tile = tile.slice(3, 0, tile.shape[3] - x_over[j]);
                }
                let canvas = canvas.get_or_insert_with(|| Video::zeros([tile.shape[0], tile.shape[1], height, width]));
                if i < y_idx.len() - 1 {
                    let s = new_strip.get_or_insert_with(|| Video::zeros([tile.shape[0], tile.shape[1], y_over[i], width]));
                    s.put(&tile.slice(2, tile.shape[2] - y_over[i], tile.shape[2]), [0, 0, 0, out_x]);
                    tile = tile.slice(2, 0, tile.shape[2] - y_over[i]);
                }
                canvas.put(&tile, [0, 0, out_y, out_x]);
                tile_height = tile.shape[2];
                out_x += tile.shape[3];
            }
            strip = new_strip;
            out_y += tile_height;
        }
        Ok(canvas.expect("a picture"))
    }

    fn finalise(&self, part: &Video) -> Video {
        let mut out = part.clone();
        let per = part.shape[1] * part.shape[2] * part.shape[3];
        for (c, plane) in out.data.chunks_exact_mut(per).enumerate() {
            plane.iter_mut().for_each(|v| *v = (*v * PIXEL_STD[c] + PIXEL_MEAN[c]).clamp(0.0, 1.0));
        }
        out
    }

    fn denormalise(&self, z: &Video) -> Video {
        let mut out = z.clone();
        let per = z.shape[1] * z.shape[2] * z.shape[3];
        for (c, plane) in out.data.chunks_exact_mut(per).enumerate() {
            plane.iter_mut().for_each(|v| *v = *v * self.std[c] + self.mean[c]);
        }
        out
    }

    /// Latent frames per chunk of the encoder's clips, and the clip's frames the decoder pads in front.
    fn plan() -> (usize, usize, usize, usize) {
        let pre_padding = (TIME - CLIP_LENGTH % TIME) % TIME;
        let chunk = CLIP_LENGTH.div_ceil(TIME);
        let overlap = (chunk - TOKEN_DROP % chunk) % chunk;
        let frame_overlap = (overlap * TIME).saturating_sub(pre_padding);
        (pre_padding, chunk, overlap, frame_overlap)
    }

    fn chunks(z_len: usize, chunk: usize) -> (usize, usize) {
        let total = z_len + TOKEN_DROP;
        let mut pad = (chunk - total % chunk) % chunk;
        let mut chunks = (total + pad) / chunk - 1;
        if chunks < 1 {
            pad += chunk;
            chunks += 1;
        }
        (pad, chunks)
    }

    fn pad_frames(z_len: usize, pad: usize, chunk: usize) -> usize {
        if pad == 0 {
            return 0;
        }
        let tail = CLIP_LENGTH % TIME;
        if tail == 0 {
            return pad * TIME;
        }
        let before = z_len - pad;
        (0..pad).map(|k| if (before + k) % chunk == 0 { tail } else { TIME }).sum()
    }

    /// Frames a clip of `z_len` latent frames decodes to.
    pub fn frames(z_len: usize) -> usize {
        if z_len == 1 {
            return 1;
        }
        let (pre, chunk, overlap, _) = Self::plan();
        let (pad, n) = Self::chunks(z_len, chunk);
        let z_len = z_len + pad;
        let chunk_dec = chunk * TIME;
        let (mut total, mut last) = (0, 0);
        for i in 0..n {
            let (start, end) = (i * chunk, i * chunk + chunk + overlap);
            let len = (end.min(z_len) - start.min(z_len)) * TIME;
            for j in 0..2 {
                let (from, to) = (j * chunk_dec, (j * chunk_dec + chunk_dec).min(len));
                let frames = (to.saturating_sub(from)).saturating_sub(pre);
                if j == 0 {
                    total += frames;
                } else {
                    last = frames;
                }
            }
        }
        total + last - Self::pad_frames(z_len, pad, chunk)
    }

    /// `z` are normalised latents `[24][t][h][w]`; the pixels are `[3][frames][16h][16w]` in `0..=1`.
    pub fn decode(&self, z: &Video) -> Result<Video> {
        self.decode_with(z, &mut |tile| Ok(self.tile(tile)))
    }

    /// [`Self::decode`] with `run` making the raw decoder output `[3][4t][16h][16w]` of each tile of
    /// denormalised latents `[24][t][h][w]`.
    pub fn decode_with(&self, z: &Video, run: &mut dyn FnMut(&Video) -> Result<Video>) -> Result<Video> {
        ensure!(z.shape[0] == Z_CHANNELS && z.shape[1] > 0, "latents of shape {:?}", z.shape);
        let z = self.denormalise(z);
        let (pre, chunk, overlap, frame_overlap) = Self::plan();
        if z.shape[1] == 1 {
            let mut copies = z.clone();
            for _ in 1..chunk {
                copies = copies.cat(1, &z);
            }
            return Ok(self.finalise(&self.tiled(&copies, pre..pre + 1, run)?));
        }
        let t = z.shape[1];
        let (pad, n) = Self::chunks(t, chunk);
        let mut z = z;
        let last = z.slice(1, t - 1, t);
        for _ in 0..pad {
            z = z.cat(1, &last);
        }
        let frames = Self::frames(t);
        let mut out = Video::zeros([OUT_CHANNELS, frames, z.shape[2] * SPACE, z.shape[3] * SPACE]);
        let (chunk_dec, mut written) = (chunk * TIME, 0);
        let mut held: Option<Video> = None;
        let mut write = |part: &Video, out: &mut Video, written: &mut usize| {
            if part.shape[1] == 0 {
                return;
            }
            let part = self.finalise(part);
            let n = part.shape[1].min(out.shape[1].saturating_sub(*written));
            if n > 0 {
                out.put(&part.slice(1, 0, n), [0, *written, 0, 0]);
                *written += n;
            }
        };
        for i in 0..n {
            let (start, end) = (i * chunk, (i * chunk + chunk + overlap).min(z.shape[1]));
            let decoded = self.tiled(&z.slice(1, start, end), 0..usize::MAX, run)?;
            for j in 0..2 {
                let (from, to) = ((j * chunk_dec).min(decoded.shape[1]), (j * chunk_dec + chunk_dec).min(decoded.shape[1]));
                let part = decoded.slice(1, from, to);
                let part = part.slice(1, pre.min(part.shape[1]), part.shape[1]);
                if j == 0 {
                    let part = match held.take() {
                        Some(h) => blend(&h, &part, frame_overlap, 1),
                        None => part,
                    };
                    write(&part, &mut out, &mut written);
                } else {
                    held = Some(part);
                }
            }
            if i == n - 1 {
                if let Some(h) = held.take() {
                    write(&h, &mut out, &mut written);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rel_l2;

    fn reference() -> Option<(VideoDecoder, SafeIndex)> {
        let dir = std::env::var("OJAS_MINIMAX_VIDEO_REF").ok()?;
        let config = Config { heads: 2, dim_head: 16, tile: 64, tile_overlap: 32 };
        Some((VideoDecoder::open(format!("{dir}/weights.safetensors"), config).unwrap(), SafeIndex::open_file(format!("{dir}/io.safetensors")).unwrap()))
    }

    fn latent(io: &SafeIndex, name: &str) -> Video {
        let shape = io.shape(name).unwrap();
        Video { shape: [shape[1], shape[2], shape[3], shape[4]], data: io.read_f32(name).unwrap() }
    }

    /// `python tools/minimax/video_decoder_reference.py <the reference implementation> <dir>`, then `OJAS_MINIMAX_VIDEO_REF=<dir>`.
    #[test]
    fn a_clip_matches_reference() {
        let Some((vae, io)) = reference() else { return };
        let got = vae.decode(&latent(&io, "z")).unwrap();
        let want = io.read_f32("clip").unwrap();
        assert_eq!(got.data.len(), want.len());
        let err = rel_l2(&got.data, &want);
        println!("MiniMax video decoder, a clip of {:?}, against the reference implementation: rel-L2 {err:.2e}", got.shape);
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn a_still_matches_reference() {
        let Some((vae, io)) = reference() else { return };
        let got = vae.decode(&latent(&io, "still_z")).unwrap();
        let want = io.read_f32("still").unwrap();
        assert_eq!(got.data.len(), want.len());
        let err = rel_l2(&got.data, &want);
        println!("MiniMax video decoder, a still, against the reference implementation: rel-L2 {err:.2e}");
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn the_tiles_and_the_frames_are_those_of_the_published_plan() {
        // 112 pixels in tiles of 64 that share 32: three tiles, the first pair sharing 48
        assert_eq!(split_tiles(112, 64, 32), (vec![0, 16, 48], vec![64; 3], vec![48, 32]));
        assert_eq!(split_tiles(96, 64, 32), (vec![0, 32], vec![64; 2], vec![32]));
        assert_eq!(split_tiles(48, 64, 32), (vec![0], vec![48], vec![]));
        assert_eq!(VideoDecoder::frames(9), 30);
        assert_eq!(VideoDecoder::frames(1), 1);
    }
}
