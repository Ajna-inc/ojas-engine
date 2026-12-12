//! Device tensors for the parts around the transformer: the latent upscaler and the
//! autoencoders. A tensor is channel-last f32, `[tokens, channels]`; a convolution is a
//! gather of its taps followed by the shared f16 GEMM.

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeTensors;

use super::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::CuBuf;

pub(crate) struct Tensor {
    pub buf: CuBuf,
    /// frames, height, width
    pub shape: [usize; 3],
    pub c: usize,
}

impl Tensor {
    pub fn tokens(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A convolution with its weight permuted to `[out, taps * in]`, the gather's order.
pub(crate) struct Conv {
    lin: GpuLin,
    kernel: [usize; 3],
    cin: usize,
}

pub(crate) struct Norm {
    w: CuBuf,
    b: CuBuf,
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl LtxGpu<'_> {
    /// An f16 weight `[n, k]` with its bias.
    pub(crate) fn lin_f16(&self, weight: &[f32], n: usize, k: usize, bias: Option<&[f32]>) -> Result<GpuLin> {
        ensure!(weight.len() == n * k, "weight holds {} values, not {n}x{k}", weight.len());
        let bytes: Vec<u8> = weight.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
        let w = Lin { w: Repr::F16(self.gpu.upload_bytes(&bytes)?), n, k };
        Ok(GpuLin { w, bias: bias.map(|b| self.f32(b)).transpose()? })
    }

    /// `[out, in, (depth,) height, width]` from a safetensors file.
    pub(crate) fn conv(&self, st: &SafeTensors, prefix: &str) -> Result<Conv> {
        let name = format!("{prefix}.weight");
        let s = st.shape(&name)?.to_vec();
        ensure!(s.len() == 4 || s.len() == 5, "{name}: {} dimensions", s.len());
        let kernel = if s.len() == 5 { [s[2], s[3], s[4]] } else { [1, s[2], s[3]] };
        let (cout, cin, taps) = (s[0], s[1], kernel.iter().product::<usize>());
        let src = st.f32(&name)?;
        let mut w = vec![0.0f32; src.len()];
        for o in 0..cout {
            for i in 0..cin {
                for t in 0..taps {
                    w[o * taps * cin + t * cin + i] = src[o * cin * taps + i * taps + t];
                }
            }
        }
        let bias = st.f32(&format!("{prefix}.bias")).with_context(|| format!("{prefix}.bias"))?;
        Ok(Conv { lin: self.lin_f16(&w, cout, taps * cin, Some(&bias))?, kernel, cin })
    }

    pub(crate) fn norm(&self, st: &SafeTensors, prefix: &str) -> Result<Norm> {
        Ok(Norm { w: self.f32(&st.f32(&format!("{prefix}.weight"))?)?, b: self.f32(&st.f32(&format!("{prefix}.bias"))?)? })
    }

    /// `out[i] = in[offsets[i] ..]`, `chunk` elements `stride` apart per offset, zero where
    /// the offset is negative.
    pub(crate) fn gather(&self, x: &CuBuf, offsets: &[i32], chunk: usize, stride: usize) -> Result<CuBuf> {
        let total = offsets.len() * chunk;
        ensure!(total <= u32::MAX as usize, "gather of {total} elements");
        let out = self.alloc(total)?;
        let off = self.gpu.upload_bytes(&i32_bytes(offsets))?;
        self.k("dit_gather", &[(x, 0), (&off, 0), (&out, 0)], &[chunk as u32, stride as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// Stride one, same output size, zero padding.
    pub(crate) fn apply_conv(&self, x: &Tensor, c: &Conv) -> Result<Tensor> {
        ensure!(x.c == c.cin, "convolution over {} channels, the tensor has {}", c.cin, x.c);
        let [f, h, w] = x.shape;
        let [kf, kh, kw] = c.kernel;
        let taps = kf * kh * kw;
        let n = x.tokens();
        ensure!(n * x.c <= i32::MAX as usize, "tensor too large to index");
        let mut off = Vec::with_capacity(n * taps);
        for t in 0..f {
            for y in 0..h {
                for x_ in 0..w {
                    for dt in 0..kf {
                        for dy in 0..kh {
                            for dx in 0..kw {
                                let at = |p: usize, d: usize, k: usize, len: usize| (p + d).checked_sub(k / 2).filter(|&q| q < len);
                                off.push(match (at(t, dt, kf, f), at(y, dy, kh, h), at(x_, dx, kw, w)) {
                                    (Some(a), Some(b), Some(d)) => (((a * h + b) * w + d) * x.c) as i32,
                                    _ => -1,
                                });
                            }
                        }
                    }
                }
            }
        }
        let patches = self.gather(&x.buf, &off, x.c, 1)?;
        let y = self.alloc(n * c.lin.w.n)?;
        self.mm(&patches, &c.lin, &y, n)?;
        Ok(Tensor { buf: y, shape: x.shape, c: c.lin.w.n })
    }

    pub(crate) fn group_norm(&self, x: &Tensor, n: &Norm, groups: usize) -> Result<()> {
        ensure!(x.c.is_multiple_of(groups), "{} channels in {groups} groups", x.c);
        let consts = [x.tokens() as u32, x.c as u32, (x.c / groups) as u32, 1e-5f32.to_bits()];
        self.k("dit_group_norm", &[(&x.buf, 0), (&n.w, 0), (&n.b, 0)], &consts, [groups as u32, 1, 1], [256, 1, 1])
    }

    /// `out = silu(a + b)`
    pub(crate) fn add_silu(&self, a: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
        let total = a.tokens() * a.c;
        let out = self.alloc(total)?;
        let other = b.map_or(&a.buf, |t| &t.buf);
        self.k("dit_add_silu", &[(&a.buf, 0), (other, 0), (&out, 0)], &[b.is_some() as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: a.shape, c: a.c })
    }
}
