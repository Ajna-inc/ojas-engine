//! The video encoder on one picture, giving the latent frame a clip can start from.
//!
//! Its convolutions are causal in time with the first frame repeated, and a lone picture is
//! only repeats, so every 3-D kernel reduces to the sum of its frame slices and the whole
//! encoder is a 2-D network.

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeTensors;

use super::ops::{Conv, Tensor};
use super::LtxGpu;
use crate::qwen35::blocks;

const PATCH: usize = 4;
const LATENT: usize = 128;

enum Stage {
    /// residual blocks of two convolutions
    Res(Vec<(Conv, Conv)>),
    /// halves frames (`t`) and/or rows and columns (`r`) by moving them into channels
    Down { conv: Conv, t: usize, r: usize, group: usize },
}

pub struct VideoEncoder {
    first: Conv,
    stages: Vec<Stage>,
    last: Conv,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl LtxGpu<'_> {
    pub fn load_video_encoder(&self, path: &str) -> Result<VideoEncoder> {
        let st = SafeTensors::open(path)?;
        let conv = |p: String| self.conv_still(&st, &p);
        let has = |p: String| st.shape(&format!("{p}.weight")).is_ok();
        // time and space strides of the four downsampling convolutions, in file order
        let strides = [(1usize, 2usize), (2, 1), (2, 2), (2, 2)];
        let mut stages = Vec::new();
        let mut downs = 0;
        for i in 0.. {
            let p = format!("encoder.down_blocks.{i}");
            if has(format!("{p}.conv.conv")) {
                let (t, r) = *strides.get(downs).context("more downsampling blocks than this encoder has")?;
                downs += 1;
                let s = st.shape(&format!("{p}.conv.conv.weight"))?;
                let (cout, cin) = (s[0] * t * r * r, s[1]);
                ensure!(cout > 0 && (cin * t * r * r).is_multiple_of(cout), "{p}: {cin} channels do not group into {cout}");
                stages.push(Stage::Down { conv: conv(format!("{p}.conv.conv"))?, t, r, group: cin * t * r * r / cout });
            } else if has(format!("{p}.res_blocks.0.conv1.conv")) {
                let n = (0..).take_while(|j| has(format!("{p}.res_blocks.{j}.conv1.conv"))).count();
                let blocks = (0..n).map(|j| Ok((conv(format!("{p}.res_blocks.{j}.conv1.conv"))?, conv(format!("{p}.res_blocks.{j}.conv2.conv"))?))).collect::<Result<_>>()?;
                stages.push(Stage::Res(blocks));
            } else {
                break;
            }
        }
        ensure!(downs == strides.len(), "{path}: {downs} downsampling blocks, expected {}", strides.len());
        Ok(VideoEncoder {
            first: conv("encoder.conv_in.conv".into())?,
            stages,
            last: conv("encoder.conv_out.conv".into())?,
            mean: st.f32("per_channel_statistics.mean-of-means")?,
            std: st.f32("per_channel_statistics.std-of-means")?,
        })
    }

    /// `silu(x / rms over channels)`
    fn norm_silu(&self, x: &Tensor, ones: &crate::CuBuf) -> Result<Tensor> {
        let n = x.tokens();
        let y = self.alloc(n * x.c)?;
        self.k("rmsnorm_m", &[(&x.buf, 0), (ones, 0), (&y, 0)], &[x.c as u32, 1e-8f32.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        let total = n * x.c;
        let out = self.alloc(total)?;
        self.k("dit_add_silu", &[(&y, 0), (&y, 0), (&out, 0)], &[0, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: x.shape, c: x.c })
    }

    /// Space (and time) to depth, plus the grouped mean of the input laid out the same way.
    fn downsample(&self, x: &Tensor, conv: &Conv, t: usize, r: usize, group: usize) -> Result<Tensor> {
        let y = self.apply_conv(x, conv)?;
        let [_, h, w] = x.shape;
        ensure!(h.is_multiple_of(r) && w.is_multiple_of(r), "{w}x{h} does not divide by {r}");
        let (xv, yv) = (self.download(&x.buf, h * w * x.c)?, self.download(&y.buf, h * w * y.c)?);
        let (oh, ow) = (h / r, w / r);
        let out_c = x.c * t * r * r / group;
        let mut out = vec![0.0f32; oh * ow * out_c];
        // channel `((c t + p1) r + p2) r + p3` of the unshuffled layout
        let at = |src: &[f32], sc: usize, row: usize, col: usize, k: usize| {
            let (c, p2, p3) = (k / (t * r * r), (k / r) % r, k % r);
            src[((row * r + p2) * w + col * r + p3) * sc + c]
        };
        for row in 0..oh {
            for col in 0..ow {
                for o in 0..out_c {
                    let skip: f32 = (0..group).map(|g| at(&xv, x.c, row, col, o * group + g)).sum::<f32>() / group as f32;
                    out[(row * ow + col) * out_c + o] = skip + at(&yv, y.c, row, col, o);
                }
            }
        }
        Ok(Tensor { buf: self.f32(&out)?, shape: [1, oh, ow], c: out_c })
    }

    /// `rgb` is `[3, height, width]` in -1..1, both sides multiples of 32. Returns the
    /// latent frame `[128, height / 32, width / 32]` in sampler space.
    pub fn encode_picture(&self, e: &VideoEncoder, rgb: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        ensure!(width.is_multiple_of(32) && height.is_multiple_of(32) && width > 0 && height > 0, "picture sides must be multiples of 32");
        ensure!(rgb.len() == 3 * width * height, "picture holds {} values", rgb.len());
        let (h, w) = (height / PATCH, width / PATCH);
        let c = 3 * PATCH * PATCH;
        let mut patches = vec![0.0f32; h * w * c];
        for row in 0..h {
            for col in 0..w {
                for k in 0..c {
                    // channel (colour, column offset, row offset)
                    let (colour, dx, dy) = (k / (PATCH * PATCH), (k / PATCH) % PATCH, k % PATCH);
                    patches[(row * w + col) * c + k] = rgb[(colour * height + row * PATCH + dy) * width + col * PATCH + dx];
                }
            }
        }
        let ones = self.f32(&vec![1.0; 2048])?;
        let mut x = self.apply_conv(&Tensor { buf: self.f32(&patches)?, shape: [1, h, w], c }, &e.first)?;
        for stage in &e.stages {
            match stage {
                Stage::Res(pairs) => {
                    for (conv1, conv2) in pairs {
                        let y = self.apply_conv(&self.norm_silu(&x, &ones)?, conv1)?;
                        let y = self.apply_conv(&self.norm_silu(&y, &ones)?, conv2)?;
                        let total = x.tokens() * x.c;
                        self.k("na_add", &[(&y.buf, 0), (&x.buf, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                        x = y;
                    }
                }
                Stage::Down { conv, t, r, group } => x = self.downsample(&x, conv, *t, *r, *group)?,
            }
        }
        let y = self.apply_conv(&self.norm_silu(&x, &ones)?, &e.last)?;
        // the channels past the means are the variance, unused
        let v = self.download(&y.buf, y.tokens() * y.c)?;
        let n = y.tokens();
        let mut out = vec![0.0f32; LATENT * n];
        for k in 0..LATENT {
            for i in 0..n {
                out[k * n + i] = (v[i * y.c + k] - e.mean[k]) / e.std[k];
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;

    /// Against `tools/ltx/reference_vae.py` with `ONLY=encoder` (`OJAS_LTX_VAE`,
    /// `OJAS_LTX_DUMP`).
    #[test]
    #[ignore]
    fn encoder_matches_the_reference() {
        let (Ok(vae), Ok(dir)) = (std::env::var("OJAS_LTX_VAE"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let st = SafeTensors::open(&format!("{dir}/video_encoder.safetensors")).unwrap();
        let (image, want) = (st.f32("image").unwrap(), st.f32("latent").unwrap());
        let s = st.shape("image").unwrap().to_vec();
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let e = ltx.load_video_encoder(&vae).unwrap();
        let t = std::time::Instant::now();
        let got = ltx.encode_picture(&e, &image, s[4], s[3]).unwrap();
        ltx.sync().unwrap();
        assert!(want.iter().all(|x| x.is_finite()) && want.iter().any(|x| *x != 0.0), "reference output is empty");
        assert_eq!(got.len(), want.len());
        let num: f32 = got.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f32 = want.iter().map(|b| b * b).sum();
        let err = (num / den).sqrt();
        eprintln!("encoder: {:?} -> latent rel-L2 {err:.5} in {:.0?}", &s[3..], t.elapsed());
        assert!(err < 0.02, "{err}");
    }
}
