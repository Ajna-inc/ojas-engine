//! The non-causal decoder of MiniMax-H3 on the host (the distilled "Sol" variant): a ViT decoder that
//! takes a whole clip at once, with attention in windows (16x16 tokens in space, one block of 5 latent
//! frames in time; every other layer shifts both by half a window) and 5 global tokens per block that
//! see their whole block and are seen by every window of it. Written from the published module; a
//! device version and the converted released file are checked against it.
//!
//! A latent is `[24][frames][height][width]`, pixels `[3][frames][height][width]` in `0..=1`.

use std::f64::consts::PI;
use std::path::Path;

use anyhow::{ensure, Result};
use ojas_formats::safetensors::SafeIndex;

use crate::minimax_video::{frequencies, rms_norm, unpatchify, Block, Linear, Video, PIXEL_MEAN, PIXEL_STD, REGISTERS};

const EPS: f32 = 1e-5;
const Z_CHANNELS: usize = 24;
const SPACE: usize = 16;
const TIME: usize = 4;
const GLOBALS: usize = REGISTERS + 1;

#[derive(Clone, Copy, Debug)]
pub struct SolConfig {
    pub heads: usize,
    pub dim_head: usize,
    /// side of an attention window, in tokens
    pub window: usize,
    /// latent frames of a block
    pub block: usize,
    /// shift of the odd layers' windows in time
    pub time_shift: usize,
    /// frames dropped from the start of the pixels of every block
    pub frames_to_trim: usize,
}

impl SolConfig {
    pub const RELEASED: SolConfig = SolConfig { heads: 32, dim_head: 64, window: 16, block: 5, time_shift: 2, frames_to_trim: 3 };
}

/// `[lo, hi)` of the windows along an axis of `n`, shifted back by `shift`, clipped to `0..n`.
pub fn spans(n: usize, shift: usize, size: usize) -> Vec<(usize, usize)> {
    (0..(n + shift).div_ceil(size)).map(|i| ((i * size).saturating_sub(shift), ((i + 1) * size).saturating_sub(shift).min(n))).filter(|(lo, hi)| hi > lo).collect()
}

/// One layer's attention: queries and the keys each sees, as rows of the clip's token list (the
/// `t * h * w` tokens in order, then the `5` global rows of every block).
pub struct Plan {
    pub windows: Vec<(Vec<usize>, Vec<usize>)>,
    /// rotation ids of every row: the three axes
    pub ids: Vec<[f64; 3]>,
}

/// The windows and the rope ids of a layer (`odd`: shifted) over a clip of `[t, h, w]` latents.
pub fn plan(c: &SolConfig, [t, h, w]: [usize; 3], odd: bool) -> Plan {
    let (ws, tb) = (c.window, c.block);
    let (s, st) = if odd { (ws / 2, c.time_shift) } else { (0, 0) };
    let n = t * h * w;
    let nb = t.div_ceil(tb);
    let row = |f: usize, y: usize, x: usize| (f * h + y) * w + x;
    let global = |b: usize, g: usize| n + b * GLOBALS + g;
    let axis = |i: usize, o: usize, m: usize| (((i + o) % m) as f64 + 0.5) / m as f64 * 2.0 - 1.0;
    let mut ids = vec![[0.0; 3]; n + nb * GLOBALS];
    for f in 0..t {
        for y in 0..h {
            for x in 0..w {
                ids[row(f, y, x)] = [axis(f, st, tb), axis(y, s, ws), axis(x, s, ws)];
            }
        }
    }
    let mut windows = Vec::new();
    for (t_lo, t_hi) in spans(t, st, tb) {
        let mut blocks = vec![t_lo / tb, (t_hi - 1) / tb];
        blocks.dedup();
        let keys: Vec<usize> = blocks.iter().flat_map(|&b| (0..GLOBALS).map(move |g| global(b, g))).collect();
        for (y_lo, y_hi) in spans(h, s, ws) {
            for (x_lo, x_hi) in spans(w, s, ws) {
                let q: Vec<usize> = (t_lo..t_hi).flat_map(|f| (y_lo..y_hi).flat_map(move |y| (x_lo..x_hi).map(move |x| row(f, y, x)))).collect();
                let k = q.iter().copied().chain(keys.iter().copied()).collect();
                windows.push((q, k));
            }
        }
    }
    // the global rows of a block see the whole block and their own rows
    for b in 0..nb {
        let (f0, f1) = (b * tb, ((b + 1) * tb).min(t));
        let q: Vec<usize> = (0..GLOBALS).map(|g| global(b, g)).collect();
        let k = (f0 * h * w..f1 * h * w).chain(q.iter().copied()).collect();
        windows.push((q, k));
    }
    Plan { windows, ids }
}

/// The turn of every row, as `ojas_diffusion::minimax_video::rope_table`'s: `(pairs, [rows][cosines then sines])`.
pub fn rope_rows(dim_head: usize, ids: &[[f64; 3]]) -> (usize, Vec<f32>) {
    let freqs = frequencies(dim_head);
    let mut out = Vec::new();
    for id in ids {
        let angles: Vec<f64> = id.iter().flat_map(|id| freqs.iter().map(move |f| 2.0 * PI * id * f)).collect();
        out.extend(angles.iter().map(|a| a.cos() as f32));
        out.extend(angles.iter().map(|a| a.sin() as f32));
    }
    (3 * freqs.len(), out)
}

/// Frames a clip of `t` latent frames decodes to.
pub fn frames(c: &SolConfig, t: usize) -> usize {
    t * TIME - c.frames_to_trim * t.div_ceil(c.block)
}

struct Net {
    post_quant: Linear,
    embed: Linear,
    registers: Vec<f32>,
    blocks: Vec<Block>,
    norm_out: (Vec<f32>, Vec<f32>),
    proj_out: Linear,
    freqs: Vec<f64>,
    dim: usize,
}

pub struct SolDecoder {
    /// the network on the host; a decoder whose layers run elsewhere ([`Self::tiling`]) has none
    net: Option<Net>,
    mean: Vec<f32>,
    std: Vec<f32>,
    config: SolConfig,
}

impl SolDecoder {
    pub fn open(path: impl AsRef<Path>, config: SolConfig) -> Result<SolDecoder> {
        let f = SafeIndex::open_file(path.as_ref())?;
        let embed = Linear::load(&f, "decoder.x_embedder")?;
        let dim = embed.n;
        ensure!(dim == config.heads * config.dim_head, "a width of {dim} is not {} heads of {}", config.heads, config.dim_head);
        let layers = (0..).take_while(|i| f.contains(&format!("decoder.blocks.{i}.norm1.weight"))).count();
        ensure!(layers > 0, "no blocks in the file");
        let net = Net {
            post_quant: Linear::load(&f, "post_quant_conv")?,
            embed,
            registers: f.read_f32("decoder.register_tokens")?,
            blocks: (0..layers).map(|i| Block::load(&f, &format!("decoder.blocks.{i}"))).collect::<Result<_>>()?,
            norm_out: (f.read_f32("decoder.norm_out.weight")?, f.read_f32("decoder.norm_out.bias")?),
            proj_out: Linear::load(&f, "decoder.proj_out")?,
            freqs: frequencies(config.dim_head),
            dim,
        };
        Ok(SolDecoder { net: Some(net), mean: f.read_f32("latents_mean")?, std: f.read_f32("latents_std")?, config })
    }

    /// The latents' statistics and the plan only, for [`Self::decode_with`]: no weight is read.
    pub fn tiling(path: impl AsRef<Path>, config: SolConfig) -> Result<SolDecoder> {
        let f = SafeIndex::open_file(path.as_ref())?;
        Ok(SolDecoder { net: None, mean: f.read_f32("latents_mean")?, std: f.read_f32("latents_std")?, config })
    }

    /// Normalised latents `[24][t][h][w]` to pixels `[3][frames][16h][16w]` in `0..=1`.
    pub fn decode(&self, z: &Video) -> Result<Video> {
        let net = self.net.as_ref().expect("a decoder with weights");
        self.decode_with(z, &mut |z| Ok(net.run(&self.config, z)))
    }

    /// [`Self::decode`] with `run` making the raw output `[3][frames][16h][16w]` (the blocks' pixels
    /// with the first frames dropped, before the mean and deviation) of the denormalised latents
    /// `[24][t][h][w]` of the whole clip, or of a block of copies of a still.
    pub fn decode_with(&self, z: &Video, run: &mut dyn FnMut(&Video) -> Result<Video>) -> Result<Video> {
        ensure!(z.shape[0] == Z_CHANNELS && z.shape[1] > 0, "latents of shape {:?}", z.shape);
        let c = &self.config;
        let per = z.shape[1] * z.shape[2] * z.shape[3];
        let mut z = z.clone();
        for (ch, plane) in z.data.chunks_exact_mut(per).enumerate() {
            plane.iter_mut().for_each(|v| *v = *v * self.std[ch] + self.mean[ch]);
        }
        // a lone latent decodes badly: a block of copies, and the first frame of it
        let still = z.shape[1] == 1;
        if still {
            let one = z.clone();
            for _ in 1..c.block {
                z = z.cat(1, &one);
            }
        }
        let mut out = run(&z)?;
        ensure!(out.shape[1] == frames(c, z.shape[1]), "{} frames of a clip of {} latents", out.shape[1], z.shape[1]);
        if still {
            out = out.slice(1, 0, 1);
        }
        let per = out.shape[1] * out.shape[2] * out.shape[3];
        for (ch, plane) in out.data.chunks_exact_mut(per).enumerate() {
            plane.iter_mut().for_each(|v| *v = (*v * PIXEL_STD[ch] + PIXEL_MEAN[ch]).clamp(0.0, 1.0));
        }
        Ok(out)
    }
}

impl Net {
    fn rope(&self, ids: &[f64; 3]) -> Vec<f64> {
        ids.iter().flat_map(|id| self.freqs.iter().map(move |f| 2.0 * PI * id * f)).collect()
    }

    fn run(&self, c: &SolConfig, z: &Video) -> Video {
        let [_, t, h, w] = z.shape;
        let (heads, dh, d, tb) = (c.heads, c.dim_head, self.dim, c.block);
        let n = t * h * w;
        let nb = t.div_ceil(tb);
        let rows_n = n + nb * GLOBALS;
        let tokens: Vec<f32> = (0..n).flat_map(|i| (0..Z_CHANNELS).map(move |c| (c, i))).map(|(c, i)| z.data[c * n + i]).collect();
        let moved = self.post_quant.apply(&tokens);
        let mut x = self.embed.apply(&moved);
        for _ in 0..nb {
            x.extend_from_slice(&self.registers);
            x.extend(std::iter::repeat(0.0).take(d));
        }
        for (li, b) in self.blocks.iter().enumerate() {
            let plan = plan(c, [t, h, w], li % 2 == 1);
            let angles: Vec<Vec<f64>> = plan.ids.iter().map(|ids| self.rope(ids)).collect();
            let mut h1 = x.clone();
            rms_norm(&mut h1, d, Some(&b.norm1));
            let qkv = b.qkv.apply(&h1);
            let (mut q, mut k, mut v) = (vec![0.0f32; rows_n * d], vec![0.0f32; rows_n * d], vec![0.0f32; rows_n * d]);
            for r in 0..rows_n {
                for hd in 0..heads {
                    let base = r * 3 * d + hd * 3 * dh;
                    q[r * d + hd * dh..][..dh].copy_from_slice(&qkv[base..base + dh]);
                    k[r * d + hd * dh..][..dh].copy_from_slice(&qkv[base + dh..base + 2 * dh]);
                    v[r * d + hd * dh..][..dh].copy_from_slice(&qkv[base + 2 * dh..base + 3 * dh]);
                    rms_rope(&mut q[r * d + hd * dh..][..dh], &angles[r]);
                    rms_rope(&mut k[r * d + hd * dh..][..dh], &angles[r]);
                }
            }
            let mut att = vec![0.0f32; rows_n * d];
            let scale = 1.0 / (dh as f32).sqrt();
            for (qs, ks) in &plan.windows {
                for hd in 0..heads {
                    for &i in qs {
                        let qi = &q[i * d + hd * dh..][..dh];
                        let scores: Vec<f32> = ks.iter().map(|&j| qi.iter().zip(&k[j * d + hd * dh..][..dh]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                        let top = scores.iter().cloned().fold(f32::MIN, f32::max);
                        let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                        let sum: f32 = e.iter().sum();
                        let o = &mut att[i * d + hd * dh..][..dh];
                        for (&j, wgt) in ks.iter().zip(&e) {
                            for (acc, val) in o.iter_mut().zip(&v[j * d + hd * dh..][..dh]) {
                                *acc += wgt / sum * val;
                            }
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
        let mut normed = x[..n * d].to_vec();
        for row in normed.chunks_exact_mut(d) {
            let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / d as f64;
            let var = row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + f64::from(EPS)).sqrt();
            for (i, v) in row.iter_mut().enumerate() {
                *v = ((f64::from(*v) - mean) * inv) as f32 * self.norm_out.0[i] + self.norm_out.1[i];
            }
        }
        let patches = self.proj_out.apply(&normed);
        let per = patches.len() / n;
        let mut out: Option<Video> = None;
        for b in 0..nb {
            let (f0, f1) = (b * tb, ((b + 1) * tb).min(t));
            let part = unpatchify(&patches[f0 * h * w * per..f1 * h * w * per], [f1 - f0, h, w]);
            let part = part.slice(1, c.frames_to_trim.min(part.shape[1]), part.shape[1]);
            out = Some(match out {
                Some(o) => o.cat(1, &part),
                None => part,
            });
        }
        out.expect("a block")
    }
}

/// Normalise a head, then turn its first `2 * angles.len()` entries pairwise.
fn rms_rope(head: &mut [f32], angles: &[f64]) {
    let dh = head.len();
    rms_norm(head, dh, None);
    let pairs = angles.len();
    for (i, a) in angles.iter().enumerate() {
        let (c, s) = (a.cos() as f32, a.sin() as f32);
        let (x1, x2) = (head[i], head[i + pairs]);
        head[i] = c * x1 - s * x2;
        head[i + pairs] = c * x2 + s * x1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rel_l2;

    fn reference() -> Option<(SolDecoder, SafeIndex)> {
        let dir = std::env::var("OJAS_MINIMAX_SOL_REF").ok()?;
        let config = SolConfig { heads: 2, dim_head: 16, window: 4, block: 3, time_shift: 2, frames_to_trim: 3 };
        Some((SolDecoder::open(format!("{dir}/weights.safetensors"), config).unwrap(), SafeIndex::open_file(format!("{dir}/io.safetensors")).unwrap()))
    }

    fn latent(io: &SafeIndex, name: &str) -> Video {
        let s = io.shape(name).unwrap();
        Video { shape: [s[1], s[2], s[3], s[4]], data: io.read_f32(name).unwrap() }
    }

    /// `python tools/minimax/sol_decoder_reference.py <the reference implementation> <dir>`, then `OJAS_MINIMAX_SOL_REF=<dir>`.
    #[test]
    fn a_clip_matches_reference() {
        let Some((vae, io)) = reference() else { return };
        let got = vae.decode(&latent(&io, "z")).unwrap();
        let want = io.read_f32("clip").unwrap();
        assert_eq!(got.data.len(), want.len(), "{:?}", got.shape);
        let err = rel_l2(&got.data, &want);
        println!("MiniMax Sol decoder, a clip of {:?}, against the reference implementation: rel-L2 {err:.2e}", got.shape);
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn a_still_matches_reference() {
        let Some((vae, io)) = reference() else { return };
        let got = vae.decode(&latent(&io, "still_z")).unwrap();
        let want = io.read_f32("still").unwrap();
        assert_eq!(got.data.len(), want.len());
        let err = rel_l2(&got.data, &want);
        println!("MiniMax Sol decoder, a still, against the reference implementation: rel-L2 {err:.2e}");
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn windows_cover_every_token_once_a_layer() {
        let c = SolConfig { heads: 2, dim_head: 16, window: 4, block: 3, time_shift: 2, frames_to_trim: 3 };
        for odd in [false, true] {
            let p = plan(&c, [7, 6, 7], odd);
            let mut seen = vec![0; 7 * 6 * 7 + 3 * GLOBALS];
            for (q, _) in &p.windows {
                q.iter().for_each(|&i| seen[i] += 1);
            }
            assert!(seen.iter().all(|&n| n == 1), "odd {odd}");
        }
        assert_eq!(spans(7, 2, 3), vec![(0, 1), (1, 4), (4, 7)]);
        assert_eq!(frames(&c, 7), 7 * 4 - 3 * 3);
    }
}
