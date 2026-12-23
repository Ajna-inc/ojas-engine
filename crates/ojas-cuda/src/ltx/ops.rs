//! Device tensors for the parts around the transformer: the latent upscaler and the
//! autoencoders. A tensor is channel-last f32, `[tokens, channels]`; a convolution is a
//! gather of its taps followed by the shared f16 GEMM.

use super::video_vae::in_parallel;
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

impl Conv {
    /// taps along frames, rows, columns
    pub fn kernel(&self) -> [usize; 3] {
        self.kernel
    }
}

pub(crate) struct ConvTranspose {
    lin: GpuLin,
    stride: usize,
    kernel: usize,
    cin: usize,
    cout: usize,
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
        // on every core: the autoencoders' and upscaler's weights are hundreds of millions of values
        const RUN: usize = 1 << 16;
        let mut bytes = vec![0u8; weight.len() * 2];
        in_parallel(bytes.chunks_mut(2 * RUN).zip(weight.chunks(RUN)).collect(), |(out, values): (&mut [u8], &[f32])| {
            for (b, v) in out.chunks_exact_mut(2).zip(values) {
                b.copy_from_slice(&half::f16::from_f32(*v).to_bits().to_le_bytes());
            }
        });
        let w = Lin { w: Repr::F16(self.gpu.upload_bytes(&bytes)?), n, k };
        Ok(GpuLin { w, bias: bias.map(|b| self.f32(b)).transpose()?, lora: vec![] })
    }

    /// `[out, in, ((depth,) height,) width]` from a safetensors file.
    pub(crate) fn conv(&self, st: &SafeTensors, prefix: &str) -> Result<Conv> {
        let name = format!("{prefix}.weight");
        let s = st.shape(&name)?.to_vec();
        ensure!((3..=5).contains(&s.len()), "{name}: {} dimensions", s.len());
        let mut kernel = [1; 3];
        kernel[5 - s.len()..].copy_from_slice(&s[2..]);
        let (cout, cin, taps) = (s[0], s[1], kernel.iter().product::<usize>());
        let src = st.f32(&name)?;
        let mut w = vec![0.0f32; src.len()];
        ensure!(src.len() == cout * cin * taps && cin * taps > 0, "{name}: {} values", src.len());
        in_parallel(w.chunks_mut(cin * taps).zip(src.chunks(cin * taps)).collect(), |(to, from): (&mut [f32], &[f32])| {
            for i in 0..cin {
                for t in 0..taps {
                    to[t * cin + i] = from[i * taps + t];
                }
            }
        });
        let bname = format!("{prefix}.bias");
        let bias = if st.shape(&bname).is_ok() { Some(st.f32(&bname).with_context(|| bname.clone())?) } else { None };
        Ok(Conv { lin: self.lin_f16(&w, cout, taps * cin, bias.as_deref())?, kernel, cin })
    }

    /// A 3-D convolution as it acts on a clip that repeats one frame: the frame slices summed.
    pub(crate) fn conv_still(&self, st: &SafeTensors, prefix: &str) -> Result<Conv> {
        let name = format!("{prefix}.weight");
        let s = st.shape(&name)?.to_vec();
        ensure!(s.len() == 5, "{name}: {} dimensions", s.len());
        let (cout, cin, frames, taps) = (s[0], s[1], s[2], s[3] * s[4]);
        let src = st.f32(&name)?;
        let mut w = vec![0.0f32; cout * taps * cin];
        for o in 0..cout {
            for i in 0..cin {
                for f in 0..frames {
                    for t in 0..taps {
                        w[o * taps * cin + t * cin + i] += src[((o * cin + i) * frames + f) * taps + t];
                    }
                }
            }
        }
        let bias = st.f32(&format!("{prefix}.bias"))?;
        Ok(Conv { lin: self.lin_f16(&w, cout, taps * cin, Some(&bias))?, kernel: [1, s[3], s[4]], cin })
    }

    /// A 1-D transposed convolution `[in, out, k]` with stride `s`, held as one matrix from
    /// `taps` input samples to the `s` output samples they share.
    pub(crate) fn conv_transpose(&self, st: &SafeTensors, prefix: &str, stride: usize) -> Result<ConvTranspose> {
        let name = format!("{prefix}.weight");
        let d = st.shape(&name)?.to_vec();
        ensure!(d.len() == 3, "{name}: {} dimensions", d.len());
        let (cin, cout, k) = (d[0], d[1], d[2]);
        ensure!(stride > 0 && k >= stride, "{name}: kernel {k} under stride {stride}");
        let (src, taps) = (st.f32(&name)?, k.div_ceil(stride));
        let mut w = vec![0.0f32; stride * cout * taps * cin];
        for phase in 0..stride {
            for o in 0..cout {
                let row = (phase * cout + o) * taps * cin;
                for t in 0..taps {
                    let r = phase + t * stride;
                    if r < k {
                        for i in 0..cin {
                            w[row + t * cin + i] = src[(i * cout + o) * k + r];
                        }
                    }
                }
            }
        }
        // the bias is per output channel, the matrix's rows hold `stride` of them
        let bias = st.f32(&format!("{prefix}.bias"))?.repeat(stride);
        Ok(ConvTranspose { lin: self.lin_f16(&w, stride * cout, taps * cin, Some(&bias))?, stride, kernel: k, cin, cout })
    }

    /// `[len, c]` to `[(len - 1) s - 2 padding + k, out]`, padding `(k - s) / 2`.
    pub(crate) fn apply_conv_transpose(&self, x: &Tensor, c: &ConvTranspose) -> Result<Tensor> {
        ensure!(x.c == c.cin && x.shape[0] == 1 && x.shape[1] == 1, "transposed convolution wants [len, {}]", c.cin);
        let (len, s, k) = (x.shape[2], c.stride, c.kernel);
        let pad = (k - s) / 2;
        let out_len = (len - 1) * s + k - 2 * pad;
        let rows = (out_len - 1 + pad) / s + 1;
        let taps = k.div_ceil(s);
        let mut off = Vec::with_capacity(rows * taps);
        for m in 0..rows {
            for t in 0..taps {
                off.push(match m.checked_sub(t) {
                    Some(i) if i < len => (i * x.c) as i32,
                    _ => -1,
                });
            }
        }
        let patches = self.gather(&x.buf, &off, x.c, 1)?;
        let wide = self.alloc(rows * c.lin.w.n)?;
        self.mm(&patches, &c.lin, &wide, rows)?;
        // rows of `s` outputs are consecutive samples; drop `pad` of them at the front
        let keep: Vec<i32> = (0..out_len).map(|n| ((n + pad) * c.cout) as i32).collect();
        Ok(Tensor { buf: self.gather(&wide, &keep, c.cout, 1)?, shape: [1, 1, out_len], c: c.cout })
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
        let lead = [c.kernel[0] / 2, c.kernel[1] / 2, c.kernel[2] / 2];
        self.apply_conv_at(x, c, [1; 3], lead)
    }

    /// Output sample `p` reads `p + d * dilation - lead` for every tap `d`.
    pub(crate) fn apply_conv_at(&self, x: &Tensor, c: &Conv, dilation: [usize; 3], lead: [usize; 3]) -> Result<Tensor> {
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
                                let at = |p: usize, d: usize, axis: usize, len: usize| (p + d * dilation[axis]).checked_sub(lead[axis]).filter(|&q| q < len);
                                off.push(match (at(t, dt, 0, f), at(y, dy, 1, h), at(x_, dx, 2, w)) {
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
