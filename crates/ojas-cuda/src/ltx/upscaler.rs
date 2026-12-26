//! The latent upscalers: residual convolution blocks around one upsampling step, which is one of
//! * a 2x spatial pixel shuffle (LTX-2.5's and 2.3's x2),
//! * a rational spatial resampler (2.3's x1.5: a shuffle by 3, then a binomial blur with stride 2),
//! * a 2x temporal pixel shuffle that drops the first frame (2.3's temporal x2), or
//! * both shuffles at once.
//! The step is found by the weights' names and shapes; the file's `config` (when it has one) gives the rational scale.

use anyhow::{bail, ensure, Context, Result};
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

/// What the middle of the network does to the latent.
enum Step {
    Spatial2(Conv),
    /// shuffle by `num`, then blur and keep every `den`-th row and column
    Rational { conv: Conv, num: usize, den: usize },
    Temporal(Conv),
    Both(Conv),
}

pub struct Upscaler {
    initial: Conv,
    initial_norm: Norm,
    before: Vec<ResBlock>,
    step: Step,
    after: Vec<ResBlock>,
    last: Conv,
}

impl Upscaler {
    /// The shape `[frames, height, width]` of the latent that `shape` becomes.
    pub fn output_shape(&self, [f, h, w]: [usize; 3]) -> [usize; 3] {
        match &self.step {
            Step::Spatial2(_) => [f, 2 * h, 2 * w],
            Step::Rational { num, den, .. } => {
                let side = |n: usize| if *den == 1 { n * num } else { (n * num + 4 - 5) / den + 1 };
                [f, side(h), side(w)]
            }
            Step::Temporal(_) => [2 * f - 1, h, w],
            Step::Both(_) => [2 * f - 1, 2 * h, 2 * w],
        }
    }
}

impl LtxGpu<'_> {
    /// `path` is an upscaler file or a one-file checkpoint (no upscaler is in one; its prefix is not looked for).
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
        let mid = st.shape("initial_conv.weight")?[0];
        let config: Option<serde_json::Value> = st.metadata("config").and_then(|c| serde_json::from_str(c).ok());
        let step = if st.shape("upsampler.conv.weight").is_ok() {
            let cout = st.shape("upsampler.conv.weight")?[0];
            let num = (1..=8).find(|n| n * n * mid == cout).with_context(|| format!("a resampler of {cout} outputs over {mid} channels"))?;
            let scale = config.as_ref().and_then(|c| c["spatial_scale"].as_f64());
            let den = match scale {
                Some(s) => {
                    let (n, d) = match s {
                        s if s == 0.75 => (3, 4),
                        s if s == 1.5 => (3, 2),
                        s if s == 2.0 => (2, 1),
                        s if s == 4.0 => (4, 1),
                        s => bail!("spatial_scale {s} is not one of 0.75, 1.5, 2, 4"),
                    };
                    ensure!(n == num, "spatial_scale {s} needs a shuffle by {n}, the weights shuffle by {num}");
                    d
                }
                None => if num == 3 { 2 } else { 1 },
            };
            Step::Rational { conv: self.conv(&st, "upsampler.conv")?, num, den }
        } else {
            let s = st.shape("upsampler.0.weight")?.to_vec();
            let conv = self.conv(&st, "upsampler.0")?;
            match (s.len(), s[0] / mid) {
                (4, 4) => Step::Spatial2(conv),
                (5, 2) => Step::Temporal(conv),
                (5, 8) => Step::Both(conv),
                (d, r) => bail!("an upsampler of {d} dimensions with {r} times the channels is not read"),
            }
        };
        Ok(Upscaler {
            initial: self.conv(&st, "initial_conv")?,
            initial_norm: self.norm(&st, "initial_norm")?,
            before: stage("res_blocks")?,
            step,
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

    /// `latent` is `[channels, f, h, w]`, unnormalised; returns `[channels, f', h', w']`, the shape
    /// [`Upscaler::output_shape`] gives.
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
        let mut x = match &u.step {
            Step::Spatial2(conv) => self.depth_to_space(&self.apply_conv(&x, conv)?, [1, 2, 2], false)?,
            Step::Rational { conv, num, den } => {
                let y = self.depth_to_space(&self.apply_conv(&x, conv)?, [1, *num, *num], false)?;
                if *den == 1 { y } else { self.blur5(&y, *den)? }
            }
            Step::Temporal(conv) => self.depth_to_space(&self.apply_conv(&x, conv)?, [2, 1, 1], true)?,
            Step::Both(conv) => self.depth_to_space(&self.apply_conv(&x, conv)?, [2, 2, 2], true)?,
        };
        for b in &u.after {
            x = self.res_block(x, b)?;
        }
        let y = self.apply_conv(&x, &u.last)?;
        debug_assert_eq!(y.shape, u.output_shape(shape));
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

    /// `OJAS_LTX23_UPSCALERS` is the output folder of `tools/ltx/upscaler23_reference.py`: `<kind>.safetensors` (weights,
    /// header `config`) and `<kind>.io.safetensors` (`in`, `out`) for each kind.
    #[test]
    #[ignore]
    fn ltx23_upscalers_match_reference() {
        let Ok(dir) = std::env::var("OJAS_LTX23_UPSCALERS") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        for kind in ["spatial2", "rational15", "rational075", "temporal2", "both"] {
            let u = ltx.load_upscaler(&format!("{dir}/{kind}.safetensors")).unwrap();
            let r = SafeTensors::open(&format!("{dir}/{kind}.io.safetensors")).unwrap();
            let (x, want) = (r.f32("in").unwrap(), r.f32("out").unwrap());
            let (s, o) = (r.shape("in").unwrap().to_vec(), r.shape("out").unwrap().to_vec());
            assert_eq!(u.output_shape([s[2], s[3], s[4]]), [o[2], o[3], o[4]], "{kind}: output shape");
            let got = ltx.upscale(&u, &x, [s[2], s[3], s[4]]).unwrap();
            let (num, den) = got.iter().zip(&want).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
            let rel = (num / den).sqrt();
            eprintln!("{kind} {s:?} -> {o:?}: rel-L2 {rel:.2e}");
            assert!(rel < 0.02, "{kind}");
        }
    }
}
