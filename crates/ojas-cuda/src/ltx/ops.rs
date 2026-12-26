//! Device tensors for the parts around the transformer: the latent upscaler and the
//! autoencoders. A tensor is channel-last f32, `[tokens, channels]`; a convolution is a
//! gather of its taps followed by the shared f16 GEMM.

use super::video_vae::in_parallel;
use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeTensors;

use super::{Dense, GpuLin, LtxGpu};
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
    exact: Option<Exact>,
}

/// A product in f32 (weights and sums), for convolutions whose f16 products cost accuracy.
pub(crate) struct Exact {
    d: Dense,
    /// outputs wanted of the `d.n` (a multiple of four) computed
    cout: usize,
    /// taps of zeros the gather appends so that a row of the matrix is a multiple of four long
    extra: usize,
}

impl Conv {
    /// taps along frames, rows, columns
    pub fn kernel(&self) -> [usize; 3] {
        self.kernel
    }
}

pub(crate) struct ConvTranspose {
    lin: GpuLin,
    exact: Option<Exact>,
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
        self.conv_with(st, prefix, false)
    }

    /// [`Self::conv`] with f32 weights and products.
    pub(crate) fn conv_f32(&self, st: &SafeTensors, prefix: &str) -> Result<Conv> {
        self.conv_with(st, prefix, true)
    }

    /// An f32 weight `[n, k]` with its bias; `n` is padded to a multiple of four with zero rows.
    fn exact_of(&self, w: &[f32], n: usize, k: usize, bias: &[f32]) -> Result<Exact> {
        ensure!(k % 4 == 0 && w.len() == n * k, "an f32 product of {n} x {k}");
        let extra = 0;
        let np = n.next_multiple_of(4);
        let mut wp = w.to_vec();
        wp.resize(np * k, 0.0);
        let mut bp = bias.to_vec();
        bp.resize(np, 0.0);
        Ok(Exact { d: Dense { w: self.f32(&wp)?, bias: self.f32(&bp)?, n: np, k, lora: vec![] }, cout: n, extra })
    }

    /// `patches` (`m` rows) through the convolution's matrix: `m` rows of its outputs.
    fn product(&self, patches: &crate::CuBuf, lin: &GpuLin, exact: &Option<Exact>, m: usize) -> Result<crate::CuBuf> {
        match exact {
            None => {
                let y = self.alloc(m * lin.w.n)?;
                self.mm(patches, lin, &y, m)?;
                Ok(y)
            }
            Some(e) => {
                let y = self.dense(patches, &e.d, m)?;
                if e.d.n == e.cout {
                    return Ok(y);
                }
                let off: Vec<i32> = (0..m).map(|i| (i * e.d.n) as i32).collect();
                self.gather(&y, &off, e.cout, 1)
            }
        }
    }

    fn conv_with(&self, st: &SafeTensors, prefix: &str, exact: bool) -> Result<Conv> {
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
        let zeros = vec![0.0; cout];
        let exact = if exact {
            // zero taps at the end make the row a multiple of four long
            let extra = (0..4).find(|e| ((taps + e) * cin) % 4 == 0).unwrap_or(0);
            let mut wide = Vec::with_capacity(cout * (taps + extra) * cin);
            for row in w.chunks(taps * cin) {
                wide.extend_from_slice(row);
                wide.extend(std::iter::repeat(0.0).take(extra * cin));
            }
            let mut e = self.exact_of(&wide, cout, (taps + extra) * cin, bias.as_deref().unwrap_or(&zeros))?;
            e.extra = extra;
            Some(e)
        } else {
            None
        };
        // the f16 copy is not made when the product is f32
        let lin = if exact.is_some() { self.lin_f16(&[0.0; 4], 1, 4, None)? } else { self.lin_f16(&w, cout, taps * cin, bias.as_deref())? };
        Ok(Conv { lin, kernel, cin, exact })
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
        Ok(Conv { lin: self.lin_f16(&w, cout, taps * cin, Some(&bias))?, kernel: [1, s[3], s[4]], cin, exact: None })
    }

    /// A 1-D transposed convolution `[in, out, k]` with stride `s`, held as one matrix from
    /// `taps` input samples to the `s` output samples they share.
    pub(crate) fn conv_transpose(&self, st: &SafeTensors, prefix: &str, stride: usize) -> Result<ConvTranspose> {
        self.conv_transpose_with(st, prefix, stride, false)
    }

    pub(crate) fn conv_transpose_f32(&self, st: &SafeTensors, prefix: &str, stride: usize) -> Result<ConvTranspose> {
        self.conv_transpose_with(st, prefix, stride, true)
    }

    fn conv_transpose_with(&self, st: &SafeTensors, prefix: &str, stride: usize, exact: bool) -> Result<ConvTranspose> {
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
        let exact = if exact { Some(self.exact_of(&w, stride * cout, taps * cin, &bias)?) } else { None };
        let lin = if exact.is_some() { self.lin_f16(&[0.0; 4], 1, 4, None)? } else { self.lin_f16(&w, stride * cout, taps * cin, Some(&bias))? };
        Ok(ConvTranspose { lin, exact, stride, kernel: k, cin, cout })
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
        let wide = self.product(&patches, &c.lin, &c.exact, rows)?;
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
        let extra = c.exact.as_ref().map_or(0, |e| e.extra);
        let n = x.tokens();
        ensure!(n * x.c <= i32::MAX as usize, "tensor too large to index");
        let mut off = Vec::with_capacity(n * (taps + extra));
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
                    off.extend(std::iter::repeat(-1).take(extra));
                }
            }
        }
        let patches = self.gather(&x.buf, &off, x.c, 1)?;
        let y = self.product(&patches, &c.lin, &c.exact, n)?;
        let cout = c.exact.as_ref().map_or(c.lin.w.n, |e| e.cout);
        Ok(Tensor { buf: y, shape: x.shape, c: cout })
    }


    /// A 3x3x3 convolution, stride one, with the clip's frames chosen by `frames`: output frame `t` reads the stored
    /// frames `frames[t]`, `frames[t + 1]`, `frames[t + 2]` (so `frames.len() - 2` frames come out; repeating the end
    /// frames is the causal or centred padding), and a column and row of padding in space, zeros or mirrored. The
    /// taps are gathered and multiplied in runs of tokens, so the matrix of patches stays a few hundred megabytes.
    pub(crate) fn apply_conv_frames(&self, x: &Tensor, c: &Conv, frames: &[usize], reflect: bool) -> Result<Tensor> {
        ensure!(x.c == c.cin && c.kernel == [3, 3, 3], "a 3x3x3 convolution over {} channels, the tensor has {}", c.cin, x.c);
        ensure!(frames.len() >= 3 && frames.iter().all(|&f| f < x.shape[0]), "frame map {frames:?} for {} frames", x.shape[0]);
        let [f, h, w] = x.shape;
        let fo = frames.len() - 2;
        let n = fo * h * w;
        let (taps, cout) = (27 + c.exact.as_ref().map_or(0, |e| e.extra), c.exact.as_ref().map_or(c.lin.w.n, |e| e.cout));
        ensure!(x.tokens() * x.c <= i32::MAX as usize, "tensor too large to index");
        let run = std::env::var("OJAS_VAE_RUN").ok().and_then(|v| v.parse().ok()).unwrap_or(((1usize << 26) / (taps * x.c)).max(1)).min(n);
        let out = self.alloc(n * cout)?;
        let side = |p: usize, d: usize, len: usize| -> Option<usize> {
            let q = p as isize + d as isize - 1;
            if (0..len as isize).contains(&q) {
                Some(q as usize)
            } else if reflect && len > 1 {
                Some(if q < 0 { -q } else { 2 * (len as isize - 1) - q }.clamp(0, len as isize - 1) as usize)
            } else {
                None
            }
        };
        let _ = f;
        let mut start = 0;
        while start < n {
            let m = run.min(n - start);
            let mut off = Vec::with_capacity(m * taps);
            for i in start..start + m {
                let (t, y, x_) = (i / (h * w), i / w % h, i % w);
                for dt in 0..3 {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            off.push(match (side(y, dy, h), side(x_, dx, w)) {
                                (Some(b), Some(d)) => (((frames[t + dt] * h + b) * w + d) * x.c) as i32,
                                _ => -1,
                            });
                        }
                    }
                }
                off.extend(std::iter::repeat(-1).take(taps - 27));
            }
            let patches = self.gather(&x.buf, &off, x.c, 1)?;
            let y = self.product(&patches, &c.lin, &c.exact, m)?;
            self.k("copy_buf", &[(&out, (start * cout * 4) as u64), (&y, 0)], &[(m * cout) as u32], [blocks(m * cout, 256), 1, 1], [256, 1, 1])?;
            start += m;
        }
        Ok(Tensor { buf: out, shape: [fo, h, w], c: cout })
    }

    /// Space to depth with the channels grouped and averaged (`group` 1: plain). `tab[i * k + p]` is the element offset of
    /// the stored token that sub-position `p` of output token `i` reads; the result has `cin * k / group` channels.
    pub(crate) fn space_to_depth(&self, x: &CuBuf, cin: usize, tab: &[i32], k: usize, group: usize, shape: [usize; 3]) -> Result<Tensor> {
        let tokens = tab.len() / k;
        let co = cin * k / group;
        ensure!(tab.len() == tokens * k && (cin * k) % group == 0, "space to depth of {cin} channels in {k}s, groups of {group}");
        let out = self.alloc(tokens * co)?;
        let off = self.gpu.upload_bytes(&i32_bytes(tab))?;
        self.k("dit_s2d_mean", &[(x, 0), (&off, 0), (&out, 0)], &[cin as u32, k as u32, group as u32, (tokens * co) as u32], [blocks(tokens * co, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape, c: co })
    }

    /// `(c p1 p2 p3) d h w` to `c (d p1) (h p2) (w p3)` of a channel-last tensor, without the first frame when `drop_first`.
    pub(crate) fn depth_to_space(&self, y: &Tensor, stride: [usize; 3], drop_first: bool) -> Result<Tensor> {
        let k: usize = stride.iter().product();
        ensure!(y.c % k == 0, "{} channels do not divide into {k} sub-positions", y.c);
        let [f, h, w] = y.shape;
        let first = usize::from(drop_first);
        ensure!(f * stride[0] > first, "no frames left");
        let mut off = Vec::with_capacity((f * stride[0] - first) * h * stride[1] * w * stride[2]);
        for t in first..f * stride[0] {
            for yy in 0..h * stride[1] {
                for xx in 0..w * stride[2] {
                    let src = ((t / stride[0]) * h + yy / stride[1]) * w + xx / stride[2];
                    let p = ((t % stride[0]) * stride[1] + yy % stride[1]) * stride[2] + xx % stride[2];
                    off.push((src * y.c + p) as i32);
                }
            }
        }
        let buf = self.gather(&y.buf, &off, y.c / k, k)?;
        Ok(Tensor { buf, shape: [f * stride[0] - first, h * stride[1], w * stride[2]], c: y.c / k })
    }

    /// The binomial 5x5 blur of each frame and channel, stride `s`, zero padding 2.
    pub(crate) fn blur5(&self, x: &Tensor, s: usize) -> Result<Tensor> {
        let [f, h, w] = x.shape;
        ensure!(s >= 1 && h + 4 >= 5 && w + 4 >= 5, "a blur of {h}x{w} by {s}");
        let (oh, ow) = ((h + 4 - 5) / s + 1, (w + 4 - 5) / s + 1);
        let total = f * oh * ow * x.c;
        let out = self.alloc(total)?;
        self.k("dit_blur5", &[(&x.buf, 0), (&out, 0)], &[h as u32, w as u32, x.c as u32, s as u32, oh as u32, ow as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: [f, oh, ow], c: x.c })
    }

    /// A 1-D convolution `[len, c]` with `stride` and zero padding `pad` on both sides.
    pub(crate) fn conv1d_strided(&self, x: &Tensor, c: &Conv, stride: usize, pad: usize) -> Result<Tensor> {
        ensure!(x.c == c.cin && x.shape[0] == 1 && x.shape[1] == 1, "convolution over {} channels, the tensor has {}", c.cin, x.c);
        let (len, k) = (x.shape[2], c.kernel[2]);
        ensure!(len + 2 * pad >= k, "a signal of {len} for a convolution {k} wide");
        let out_len = (len + 2 * pad - k) / stride + 1;
        let extra = c.exact.as_ref().map_or(0, |e| e.extra);
        let mut off = Vec::with_capacity(out_len * (k + extra));
        for j in 0..out_len {
            for d in 0..k {
                off.push(match (j * stride + d).checked_sub(pad).filter(|&q| q < len) {
                    Some(q) => (q * x.c) as i32,
                    None => -1,
                });
            }
            off.extend(std::iter::repeat(-1).take(extra));
        }
        let patches = self.gather(&x.buf, &off, x.c, 1)?;
        let y = self.product(&patches, &c.lin, &c.exact, out_len)?;
        let cout = c.exact.as_ref().map_or(c.lin.w.n, |e| e.cout);
        Ok(Tensor { buf: y, shape: [1, 1, out_len], c: cout })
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
