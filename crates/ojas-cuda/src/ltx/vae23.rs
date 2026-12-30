//! The LTX 2.3 convolutional video autoencoder on the card: the host module's network
//! (`ojas_diffusion::ltx::vae23`, which this is checked against, and that against the reference implementation) with its
//! convolutions as gathers of taps and one f16 product, in runs of tokens.
//!
//! A clip is held whole on the card, channel-last: the released decoder's widest tensor is the last stage's
//! `[121 frames x 176 x 112, 128]` of an 704x448 clip (1.2 GB in f32). Residual depth-to-space blocks (not in the
//! released file) are read by the host module only.

use anyhow::{bail, ensure, Context, Result};
use ojas_diffusion::ltx::vae23::{patchify, unpatchify, Block, Clip, VaeConfig};
use ojas_formats::safetensors::SafeTensors;

use super::ops::{Conv, Tensor};
use super::LtxGpu;
use crate::qwen35::blocks;

enum Stage {
    Res(Vec<(Conv, Conv)>),
    Down { conv: Conv, stride: [usize; 3], group: usize },
    Up { conv: Conv, stride: [usize; 3] },
}

pub struct VideoVae23 {
    config: VaeConfig,
    dec_in: Conv,
    dec: Vec<Stage>,
    dec_out: Conv,
    enc_in: Conv,
    enc: Vec<Stage>,
    enc_out: Conv,
    mean: Vec<f32>,
    std: Vec<f32>,
}

/// Source frames for the padded convolution: `front` copies of the first, the clip, `back` copies of the last.
fn frame_map(f: usize, front: usize, back: usize) -> Vec<usize> {
    (0..f + front + back).map(|q| q.saturating_sub(front).min(f - 1)).collect()
}

impl LtxGpu<'_> {
    /// `path` is a one-file checkpoint (`vae.` names, `config` in the header) or a file of the autoencoder alone.
    pub fn load_video_vae23(&self, path: &str) -> Result<VideoVae23> {
        let st = SafeTensors::open_prefixed(path, "vae.").with_context(|| format!("opening {path}"))?;
        let config = VaeConfig::from_json(st.metadata("config").context("the file has no `config` in its header")?)?;
        let conv = |p: String| self.conv(&st, &format!("{p}.conv"));
        let res = |p: &str, n: usize| -> Result<Stage> {
            Ok(Stage::Res((0..n).map(|i| Ok((conv(format!("{p}.res_blocks.{i}.conv1"))?, conv(format!("{p}.res_blocks.{i}.conv2"))?))).collect::<Result<_>>()?))
        };
        let mut dec = vec![];
        for (i, b) in config.decoder.iter().rev().enumerate() {
            let p = format!("decoder.up_blocks.{i}");
            dec.push(match b {
                Block::ResX(n) => res(&p, *n)?,
                Block::Up { stride, multiplier, residual } => {
                    ensure!(!residual, "{p}: residual depth-to-space blocks are not on the card (the released file has none)");
                    ensure!(*multiplier >= 1, "{p}: multiplier 0");
                    Stage::Up { conv: conv(format!("{p}.conv"))?, stride: *stride }
                }
                Block::Down { .. } => bail!("a downsampling block in the decoder"),
            });
        }
        let mut enc = vec![];
        let mut width = config.encoder_base;
        for (i, b) in config.encoder.iter().enumerate() {
            let p = format!("encoder.down_blocks.{i}");
            enc.push(match b {
                Block::ResX(n) => res(&p, *n)?,
                Block::Down { stride, multiplier } => {
                    let out = width * multiplier;
                    let group = width * stride.iter().product::<usize>() / out;
                    width = out;
                    Stage::Down { conv: conv(format!("{p}.conv"))?, stride: *stride, group }
                }
                Block::Up { .. } => bail!("an upsampling block in the encoder"),
            });
        }
        Ok(VideoVae23 {
            dec_in: conv("decoder.conv_in".into())?,
            dec,
            dec_out: conv("decoder.conv_out".into())?,
            enc_in: conv("encoder.conv_in".into())?,
            enc,
            enc_out: conv("encoder.conv_out".into())?,
            mean: st.f32("per_channel_statistics.mean-of-means")?,
            std: st.f32("per_channel_statistics.std-of-means")?,
            config,
        })
    }

    /// `silu(x / sqrt(mean over channels of x^2 + 1e-8))`
    fn pixel_norm_silu(&self, x: &Tensor) -> Result<Tensor> {
        let ones = self.f32(&vec![1.0; x.c])?;
        let normed = self.alloc(x.tokens() * x.c)?;
        self.k("rmsnorm_m", &[(&x.buf, 0), (&ones, 0), (&normed, 0)], &[x.c as u32, 1e-8f32.to_bits()], [x.tokens() as u32, 1, 1], [256, 1, 1])?;
        self.add_silu(&Tensor { buf: normed, shape: x.shape, c: x.c }, None)
    }

    fn residual_block(&self, x: Tensor, (c1, c2): &(Conv, Conv), front: usize, back: usize, reflect: bool) -> Result<Tensor> {
        let map = frame_map(x.shape[0], front, back);
        let h = self.apply_conv_frames(&self.pixel_norm_silu(&x)?, c1, &map, reflect)?;
        let h = self.apply_conv_frames(&self.pixel_norm_silu(&h)?, c2, &map, reflect)?;
        let total = h.tokens() * h.c;
        self.k("add_inplace", &[(&h.buf, 0), (&x.buf, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(h)
    }

    fn upload_clip(&self, c: &Clip) -> Result<Tensor> {
        let n = c.f * c.h * c.w;
        let mut last = vec![0.0f32; c.data.len()];
        for t in 0..n {
            for k in 0..c.c {
                last[t * c.c + k] = c.data[k * n + t];
            }
        }
        Ok(Tensor { buf: self.f32(&last)?, shape: [c.f, c.h, c.w], c: c.c })
    }

    fn download_clip(&self, t: &Tensor, channels: usize) -> Result<Clip> {
        ensure!(t.c >= channels, "{} channels of {}", channels, t.c);
        let n = t.tokens();
        let last = self.download(&t.buf, n * t.c)?;
        let mut data = vec![0.0f32; channels * n];
        for i in 0..n {
            for k in 0..channels {
                data[k * n + i] = last[i * t.c + k];
            }
        }
        Ok(Clip::new(channels, t.shape[0], t.shape[1], t.shape[2], data))
    }

    /// Normalised latent `[128][f][h][w]` to pixels `[3][1 + 8 (f - 1)][32 h][32 w]`.
    pub fn decode_video23(&self, v: &VideoVae23, z: &Clip) -> Result<Clip> {
        ensure!(z.c == v.config.latent_channels, "a latent of {} channels", z.c);
        let reflect = v.config.reflect;
        let mut z = z.clone();
        let n = z.f * z.h * z.w;
        for c in 0..z.c {
            z.data[c * n..(c + 1) * n].iter_mut().for_each(|x| *x = *x * v.std[c] + v.mean[c]);
        }
        let mut x = self.apply_conv_frames(&self.upload_clip(&z)?, &v.dec_in, &frame_map(z.f, 1, 1), reflect)?;
        for s in &v.dec {
            x = match s {
                Stage::Res(blocks) => {
                    let mut x = x;
                    for b in blocks {
                        x = self.residual_block(x, b, 1, 1, reflect)?;
                    }
                    x
                }
                Stage::Up { conv, stride } => {
                    let y = self.apply_conv_frames(&x, conv, &frame_map(x.shape[0], 1, 1), reflect)?;
                    self.depth_to_space(&y, *stride, stride[0] == 2)?
                }
                Stage::Down { .. } => unreachable!("checked at load"),
            };
        }
        let x = self.apply_conv_frames(&self.pixel_norm_silu(&x)?, &v.dec_out, &frame_map(x.shape[0], 1, 1), reflect)?;
        let out = self.download_clip(&x, x.c)?;
        Ok(unpatchify(&out, v.config.patch))
    }

    /// [`Self::decode_video23`] in spatial tiles of `tile` latent cells (height, width) that overlap by `overlap` cells, the overlaps
    /// blended with linear ramps in pixels, so that the card holds one tile's activations at a time and not the whole clip's. A tile
    /// that is the whole latent is decoded as it is. The decoder's receptive field reaches past a tile's border, so the border cells
    /// differ from a whole decode; the overlap hides most of that.
    pub fn decode_video23_tiled(&self, v: &VideoVae23, z: &Clip, tile: [usize; 2], overlap: usize) -> Result<Clip> {
        let (th, tw) = (tile[0].max(1), tile[1].max(1));
        if th >= z.h && tw >= z.w {
            return self.decode_video23(v, z);
        }
        ensure!(overlap * 2 < th.min(tw) || (th >= z.h && overlap * 2 < tw) || (tw >= z.w && overlap * 2 < th), "an overlap of {overlap} cells in tiles of {th}x{tw}");
        const SCALE: usize = 32;
        let starts = |len: usize, size: usize| -> Vec<usize> {
            if size >= len {
                return vec![0];
            }
            let step = size - overlap;
            let mut out: Vec<usize> = (0..).map(|i| i * step).take_while(|s| s + size < len).collect();
            out.push(len - size);
            out
        };
        let (ys, xs) = (starts(z.h, th.min(z.h)), starts(z.w, tw.min(z.w)));
        let (frames, ph, pw) = (1 + (z.f - 1) * 8, z.h * SCALE, z.w * SCALE);
        let mut sum = vec![0.0f32; 3 * frames * ph * pw];
        let mut weight = vec![0.0f32; ph * pw];
        let ramp = |i: usize, len: usize, first: bool, last: bool| -> f32 {
            let o = overlap * SCALE;
            let (a, b) = (if first || o == 0 { 1.0 } else { ((i + 1) as f32 / (o + 1) as f32).min(1.0) }, if last || o == 0 { 1.0 } else { ((len - i) as f32 / (o + 1) as f32).min(1.0) });
            a.min(b)
        };
        for &y0 in &ys {
            for &x0 in &xs {
                let (h, w) = (th.min(z.h), tw.min(z.w));
                let mut sub = Vec::with_capacity(z.c * z.f * h * w);
                for c in 0..z.c {
                    for f in 0..z.f {
                        for y in 0..h {
                            let row = ((c * z.f + f) * z.h + y0 + y) * z.w + x0;
                            sub.extend_from_slice(&z.data[row..row + w]);
                        }
                    }
                }
                let px = self.decode_video23(v, &Clip::new(z.c, z.f, h, w, sub))?;
                let (first_y, last_y, first_x, last_x) = (y0 == 0, y0 + h == z.h, x0 == 0, x0 + w == z.w);
                for y in 0..h * SCALE {
                    let wy = ramp(y, h * SCALE, first_y, last_y);
                    for x in 0..w * SCALE {
                        let wgt = wy * ramp(x, w * SCALE, first_x, last_x);
                        let at = (y0 * SCALE + y) * pw + x0 * SCALE + x;
                        weight[at] += wgt;
                        for c in 0..3 {
                            for f in 0..frames {
                                sum[(c * frames + f) * ph * pw + at] += wgt * px.data[((c * frames + f) * h * SCALE + y) * w * SCALE + x];
                            }
                        }
                    }
                }
            }
        }
        for (i, v) in sum.iter_mut().enumerate() {
            *v /= weight[i % (ph * pw)];
        }
        Ok(Clip::new(3, frames, ph, pw, sum))
    }

    /// Pixels `[3][frames][h][w]` to the normalised latent `[128][1 + (frames - 1) / 8][h / 32][w / 32]`.
    pub fn encode_video23(&self, v: &VideoVae23, clip: &Clip) -> Result<Clip> {
        let reflect = v.config.reflect;
        let keep = 1 + (clip.f - 1) / 8 * 8;
        let n = clip.h * clip.w;
        let used = Clip::new(clip.c, keep, clip.h, clip.w, (0..clip.c).flat_map(|c| clip.data[c * clip.f * n..][..keep * n].to_vec()).collect());
        let mut x = self.apply_conv_frames(&self.upload_clip(&patchify(&used, v.config.patch))?, &v.enc_in, &frame_map(keep, 2, 0), reflect)?;
        for s in &v.enc {
            x = match s {
                Stage::Res(blocks) => {
                    let mut x = x;
                    for b in blocks {
                        x = self.residual_block(x, b, 2, 0, reflect)?;
                    }
                    x
                }
                Stage::Down { conv, stride, group } => {
                    let k: usize = stride.iter().product();
                    let [f, h, w] = x.shape;
                    // a time stride of two doubles the first frame first, so that the frames pair up
                    let doubled = usize::from(stride[0] == 2);
                    let stored = |d: usize| d.saturating_sub(doubled);
                    let f2 = f + doubled;
                    ensure!(f2 % stride[0] == 0 && h % stride[1] == 0 && w % stride[2] == 0, "a clip of {f2}x{h}x{w} does not divide by {stride:?}");
                    let grid = [f2 / stride[0], h / stride[1], w / stride[2]];
                    let table = |frame: &dyn Fn(usize) -> usize, c: usize| -> Vec<i32> {
                        let mut tab = Vec::with_capacity(grid.iter().product::<usize>() * k);
                        for t in 0..grid[0] {
                            for y in 0..grid[1] {
                                for xx in 0..grid[2] {
                                    for p in 0..k {
                                        let (p1, p2, p3) = (p / (stride[1] * stride[2]), p / stride[2] % stride[1], p % stride[2]);
                                        let at = (frame(t * stride[0] + p1) * h + y * stride[1] + p2) * w + xx * stride[2] + p3;
                                        tab.push((at * c) as i32);
                                    }
                                }
                            }
                        }
                        tab
                    };
                    let skip = self.space_to_depth(&x.buf, x.c, &table(&stored, x.c), k, *group, grid)?;
                    let map: Vec<usize> = (0..f2 + 2).map(|q| stored(q.saturating_sub(2))).collect();
                    let y = self.apply_conv_frames(&x, conv, &map, reflect)?;
                    let y = self.space_to_depth(&y.buf, y.c, &table(&|d| d, y.c), k, 1, grid)?;
                    ensure!(y.c == skip.c, "the convolution gives {} channels, the shortcut {}", y.c, skip.c);
                    let total = y.tokens() * y.c;
                    self.k("add_inplace", &[(&y.buf, 0), (&skip.buf, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                    y
                }
                Stage::Up { .. } => unreachable!("checked at load"),
            };
        }
        let x = self.apply_conv_frames(&self.pixel_norm_silu(&x)?, &v.enc_out, &frame_map(x.shape[0], 2, 0), reflect)?;
        let mut out = self.download_clip(&x, v.config.latent_channels)?;
        let n = out.f * out.h * out.w;
        for c in 0..out.c {
            out.data[c * n..(c + 1) * n].iter_mut().for_each(|x| *x = (*x - v.mean[c]) / v.std[c]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len(), "length");
        let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    fn clip(io: &SafeTensors, name: &str) -> Clip {
        let s = io.shape(name).unwrap().to_vec();
        Clip::new(s[1], s[2], s[3], s[4], io.f32(name).unwrap())
    }

    /// `OJAS_LTX23_VAE` is the output folder of `tools/ltx/vae23_reference.py`.
    #[test]
    #[ignore]
    fn video_vae23_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_LTX23_VAE") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let v = ltx.load_video_vae23(&format!("{dir}/vae23.safetensors")).unwrap();
        let io = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        let (want, got) = (clip(&io, "pixels"), ltx.decode_video23(&v, &clip(&io, "z")).unwrap());
        let want_pixels = want.data.clone();
        assert_eq!((got.c, got.f, got.h, got.w), (want.c, want.f, want.h, want.w));
        let d = rel_l2(&got.data, &want.data);
        let t = std::time::Instant::now();
        ltx.decode_video23(&v, &clip(&io, "z")).unwrap();
        eprintln!("decode {:?}: rel-L2 {d:.2e} ({:.1?} second run)", (got.c, got.f, got.h, got.w), t.elapsed());
        let (want, got) = (clip(&io, "latent"), ltx.encode_video23(&v, &clip(&io, "x")).unwrap());
        assert_eq!((got.c, got.f, got.h, got.w), (want.c, want.f, want.h, want.w));
        let e = rel_l2(&got.data, &want.data);
        eprintln!("encode {:?}: rel-L2 {e:.2e}", (got.c, got.f, got.h, got.w));
        assert!(d < 0.02 && e < 0.02);
        // the same networks opened from a one-file checkpoint (`tools/ltx/onefile23.py`): the `vae.` names are found
        if let Ok(one) = std::env::var("OJAS_LTX23_ONEFILE") {
            let v = ltx.load_video_vae23(&one).unwrap();
            let again = ltx.decode_video23(&v, &clip(&io, "z")).unwrap();
            let same = rel_l2(&again.data, &want_pixels);
            eprintln!("one file {one}: decode rel-L2 {same:.2e}");
            assert!(same < 0.02);
        }
    }
}
