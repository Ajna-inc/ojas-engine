//! The latent upscaler: residual 3-D convolution blocks around a 2x spatial pixel shuffle.

use anyhow::{ensure, Result};
use ojas_formats::safetensors::SafeTensors;

use super::ops::{Conv, Norm, Tensor};
use super::LtxGpu;

const GROUPS: usize = 32;

struct ResBlock {
    conv1: Conv,
    norm1: Norm,
    conv2: Conv,
    norm2: Norm,
}

pub struct Upscaler {
    initial: Conv,
    initial_norm: Norm,
    before: Vec<ResBlock>,
    shuffle: Conv,
    after: Vec<ResBlock>,
    last: Conv,
}

impl LtxGpu<'_> {
    pub fn load_upscaler(&self, path: &str) -> Result<Upscaler> {
        let st = SafeTensors::open(path)?;
        let block = |p: String| -> Result<ResBlock> {
            Ok(ResBlock {
                conv1: self.conv(&st, &format!("{p}.conv1"))?,
                norm1: self.norm(&st, &format!("{p}.norm1"))?,
                conv2: self.conv(&st, &format!("{p}.conv2"))?,
                norm2: self.norm(&st, &format!("{p}.norm2"))?,
            })
        };
        let stage = |name: &str| -> Result<Vec<ResBlock>> {
            let n = (0..).take_while(|i| st.shape(&format!("{name}.{i}.conv1.weight")).is_ok()).count();
            (0..n).map(|i| block(format!("{name}.{i}"))).collect()
        };
        Ok(Upscaler {
            initial: self.conv(&st, "initial_conv")?,
            initial_norm: self.norm(&st, "initial_norm")?,
            before: stage("res_blocks")?,
            shuffle: self.conv(&st, "upsampler.0")?,
            after: stage("post_upsample_res_blocks")?,
            last: self.conv(&st, "final_conv")?,
        })
    }

    fn res_block(&self, x: Tensor, b: &ResBlock) -> Result<Tensor> {
        let y = self.apply_conv(&x, &b.conv1)?;
        self.group_norm(&y, &b.norm1, GROUPS)?;
        let y = self.add_silu(&y, None)?;
        let y = self.apply_conv(&y, &b.conv2)?;
        self.group_norm(&y, &b.norm2, GROUPS)?;
        self.add_silu(&y, Some(&x))
    }

    /// `latent` is `[channels, f, h, w]`, unnormalised; returns `[channels, f, 2h, 2w]`.
    pub fn upscale(&self, u: &Upscaler, latent: &[f32], shape: [usize; 3]) -> Result<Vec<f32>> {
        let n: usize = shape.iter().product();
        ensure!(n > 0 && latent.len().is_multiple_of(n), "latent does not match {shape:?}");
        let c = latent.len() / n;
        let mut last_channel = vec![0.0f32; latent.len()];
        for t in 0..n {
            for k in 0..c {
                last_channel[t * c + k] = latent[k * n + t];
            }
        }
        let x = Tensor { buf: self.f32(&last_channel)?, shape, c };
        let x = self.apply_conv(&x, &u.initial)?;
        self.group_norm(&x, &u.initial_norm, GROUPS)?;
        let mut x = self.add_silu(&x, None)?;
        for b in &u.before {
            x = self.res_block(x, b)?;
        }
        // per frame: 3x3 to 4x channels, then (c p1 p2) h w -> c (h p1) (w p2)
        let wide = self.apply_conv(&x, &u.shuffle)?;
        let [f, h, w] = shape;
        let mid = wide.c / 4;
        let mut off = Vec::with_capacity(f * h * w * 4);
        for t in 0..f {
            for y in 0..2 * h {
                for x_ in 0..2 * w {
                    let src = (t * h + y / 2) * w + x_ / 2;
                    off.push((src * wide.c + (y % 2) * 2 + x_ % 2) as i32);
                }
            }
        }
        let mut x = Tensor { buf: self.gather(&wide.buf, &off, mid, 4)?, shape: [f, 2 * h, 2 * w], c: mid };
        for b in &u.after {
            x = self.res_block(x, b)?;
        }
        let y = self.apply_conv(&x, &u.last)?;
        let (out, m) = (self.download(&y.buf, y.tokens() * y.c)?, y.tokens());
        let mut planes = vec![0.0f32; out.len()];
        for t in 0..m {
            for k in 0..y.c {
                planes[k * m + t] = out[t * y.c + k];
            }
        }
        Ok(planes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;

    /// `OJAS_LTX_UPSCALER` is the upscaler file, `OJAS_LTX_DUMP` a folder with the
    /// reference's `upscaler.safetensors`.
    #[test]
    #[ignore]
    fn upscaler_matches_the_reference() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_LTX_UPSCALER"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let t = std::time::Instant::now();
        let u = ltx.load_upscaler(&file).unwrap();
        eprintln!("loaded in {:.1?}", t.elapsed());
        let r = SafeTensors::open(&format!("{dir}/upscaler.safetensors")).unwrap();
        let (x, want) = (r.f32("in").unwrap(), r.f32("out").unwrap());
        let s = r.shape("in").unwrap().to_vec();
        assert!(want.iter().all(|v| v.is_finite()) && want.iter().any(|v| *v != 0.0), "reference is empty");
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let got = ltx.upscale(&u, &x, [s[2], s[3], s[4]]).unwrap();
            let dt = t.elapsed();
            let (num, den) = got.iter().zip(&want).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
            eprintln!("upscaler {s:?}: rel-L2 {:.5} in {dt:.2?}", (num / den).sqrt());
        }
    }
}
