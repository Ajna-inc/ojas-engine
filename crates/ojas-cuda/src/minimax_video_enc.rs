//! The video encoder of MiniMax-H3 on the card: the causal 3-D network of one tile of normalised
//! pixels, as the convolutions' gather of taps and the shared f16 GEMM. The tiling, the clips and
//! the statistics are `ojas_diffusion::minimax_video_enc`'s, which calls
//! [`LtxGpu::minimax_video_tile_moments`] for each tile.

use anyhow::{ensure, Result};
use ojas_diffusion::minimax_video::Video;
use ojas_diffusion::minimax_video_enc::{reflect, Block, Conv3, Net, Norm};
use ojas_formats::safetensors::SafeIndex;

use crate::ltx::ops::Tensor;
use crate::ltx::{GpuLin, LtxGpu};
use crate::qwen35::blocks;
use crate::CuBuf;

const GROUPS: usize = 32;
const NORM_EPS: f32 = 1e-6;
/// Rows of a convolution's gathered taps held at once (f32): 256 MB.
const GATHER_BYTES: usize = 256 << 20;

struct EncConv {
    lin: GpuLin,
    k: [usize; 3],
    cin: usize,
}

struct EncNorm {
    w: CuBuf,
    b: CuBuf,
}

enum EncBlock {
    Res { norm1: EncNorm, conv1: EncConv, norm2: EncNorm, conv2: EncConv, shortcut: Option<EncConv> },
    Shortcut(Option<EncConv>),
}

pub struct MinimaxVideoEncoder {
    conv_in: EncConv,
    levels: Vec<(Vec<EncBlock>, Option<(EncConv, usize, usize)>)>,
    norm_out: EncNorm,
    conv_out: EncConv,
    quant: EncConv,
}

impl LtxGpu<'_> {
    fn enc_conv(&self, c: &Conv3) -> Result<EncConv> {
        let taps = c.k.iter().product::<usize>();
        let mut w = vec![0.0f32; c.w.len()];
        for o in 0..c.cout {
            for i in 0..c.cin {
                for t in 0..taps {
                    w[(o * taps + t) * c.cin + i] = c.w[(o * c.cin + i) * taps + t];
                }
            }
        }
        Ok(EncConv { lin: self.lin_f16(&w, c.cout, taps * c.cin, Some(&c.b))?, k: c.k, cin: c.cin })
    }

    fn enc_norm(&self, n: &Norm) -> Result<EncNorm> {
        Ok(EncNorm { w: self.f32(&n.w)?, b: self.f32(&n.b)? })
    }

    pub fn load_minimax_video_encoder(&self, path: &str) -> Result<MinimaxVideoEncoder> {
        let net = Net::load(&SafeIndex::open_file(path)?)?;
        let opt = |c: &Option<Conv3>| c.as_ref().map(|c| self.enc_conv(c)).transpose();
        let levels = net
            .levels
            .iter()
            .map(|l| {
                let blocks = l
                    .blocks
                    .iter()
                    .map(|b| {
                        Ok(match b {
                            Block::Res { norm1, conv1, norm2, conv2, shortcut } => EncBlock::Res {
                                norm1: self.enc_norm(norm1)?,
                                conv1: self.enc_conv(conv1)?,
                                norm2: self.enc_norm(norm2)?,
                                conv2: self.enc_conv(conv2)?,
                                shortcut: opt(shortcut)?,
                            },
                            Block::Shortcut(s) => EncBlock::Shortcut(opt(s)?),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let down = l.down.as_ref().map(|d| Ok::<_, anyhow::Error>((self.enc_conv(&d.conv)?, d.time, d.space))).transpose()?;
                Ok((blocks, down))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MinimaxVideoEncoder {
            conv_in: self.enc_conv(&net.conv_in)?,
            levels,
            norm_out: self.enc_norm(&net.norm_out)?,
            conv_out: self.enc_conv(&net.conv_out)?,
            quant: self.enc_conv(&net.quant)?,
        })
    }

    /// Reflect padding in space `(left, right, top, bottom)`, `front` zero frames, strides, no padding after.
    fn enc_apply(&self, x: &Tensor, c: &EncConv, stride: [usize; 3], spatial: [usize; 4], front: usize) -> Result<Tensor> {
        ensure!(x.c == c.cin, "convolution over {} channels, the tensor has {}", c.cin, x.c);
        let [t, h, w] = x.shape;
        let [kt, kh, kw] = c.k;
        let (pt, ph, pw) = (t + front, h + spatial[2] + spatial[3], w + spatial[0] + spatial[1]);
        let (ot, oh, ow) = ((pt - kt) / stride[0] + 1, (ph - kh) / stride[1] + 1, (pw - kw) / stride[2] + 1);
        let n = ot * oh * ow;
        let taps = kt * kh * kw;
        ensure!(t * h * w * x.c <= i32::MAX as usize, "tensor too large to index");
        let cout = c.lin.w.n;
        let out = self.zeros(n * cout)?;
        let rows = (GATHER_BYTES / (taps * c.cin * 4)).clamp(1, n);
        let mut from = 0;
        while from < n {
            let m = rows.min(n - from);
            let mut off = Vec::with_capacity(m * taps);
            for i in from..from + m {
                let (f, y, xx) = (i / (oh * ow), (i / ow) % oh, i % ow);
                for dt in 0..kt {
                    let sf = (f * stride[0] + dt).checked_sub(front).filter(|&s| s < t);
                    for dy in 0..kh {
                        let sy = reflect((y * stride[1] + dy) as isize - spatial[2] as isize, h);
                        for dx in 0..kw {
                            let sx = reflect((xx * stride[2] + dx) as isize - spatial[0] as isize, w);
                            off.push(sf.map_or(-1, |sf| (((sf * h + sy) * w + sx) * x.c) as i32));
                        }
                    }
                }
            }
            let patches = self.gather(&x.buf, &off, x.c, 1)?;
            let y = self.alloc(m * cout)?;
            self.mm(&patches, &c.lin, &y, m)?;
            // the output starts as zeros: adding the chunk puts it in place
            let at = (from * cout * 4) as u64;
            self.k("na_add", &[(&out, at), (&y, 0)], &[(m * cout) as u32], [blocks(m * cout, 256), 1, 1], [256, 1, 1])?;
            from += m;
        }
        Ok(Tensor { buf: out, shape: [ot, oh, ow], c: cout })
    }

    fn enc_same(&self, x: &Tensor, c: &EncConv, pad: [usize; 3]) -> Result<Tensor> {
        self.enc_apply(x, c, [1; 3], [pad[2], pad[2], pad[1], pad[1]], pad[0] * 2)
    }

    fn copy_tensor(&self, x: &Tensor) -> Result<CuBuf> {
        let total = x.tokens() * x.c;
        let out = self.zeros(total)?;
        self.k("na_add", &[(&out, 0), (&x.buf, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// Group norm per frame, then SiLU, into a new tensor.
    fn enc_norm_silu(&self, x: &Tensor, n: &EncNorm) -> Result<Tensor> {
        ensure!(x.c % GROUPS == 0, "{} channels in {GROUPS} groups", x.c);
        let [t, h, w] = x.shape;
        let copy = self.copy_tensor(x)?;
        for f in 0..t {
            let consts = [(h * w) as u32, x.c as u32, (x.c / GROUPS) as u32, NORM_EPS.to_bits()];
            self.k("dit_group_norm", &[(&copy, (f * h * w * x.c * 4) as u64), (&n.w, 0), (&n.b, 0)], &consts, [GROUPS as u32, 1, 1], [256, 1, 1])?;
        }
        let total = x.tokens() * x.c;
        let out = self.alloc(total)?;
        self.k("dit_add_silu", &[(&copy, 0), (&copy, 0), (&out, 0)], &[0, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: x.shape, c: x.c })
    }

    /// Moments `[2 * 24][t'][h / 16][w / 16]` of one tile of normalised pixels `[3][frames][h][w]`.
    pub fn minimax_video_tile_moments(&self, e: &MinimaxVideoEncoder, x: &Video) -> Result<Video> {
        let [c, t, h, w] = x.shape;
        ensure!(c == 3, "{c} colour channels");
        let n = t * h * w;
        let rows: Vec<f32> = (0..n).flat_map(|i| (0..c).map(move |ch| (ch, i))).map(|(ch, i)| x.data[ch * n + i]).collect();
        let mut x = self.enc_same(&Tensor { buf: self.f32(&rows)?, shape: [t, h, w], c }, &e.conv_in, [1, 1, 1])?;
        for (blocks, down) in &e.levels {
            for b in blocks {
                x = match b {
                    EncBlock::Res { norm1, conv1, norm2, conv2, shortcut } => {
                        let y = self.enc_same(&self.enc_norm_silu(&x, norm1)?, conv1, [1, 1, 1])?;
                        let skip = match shortcut {
                            Some(s) => self.enc_same(&x, s, [0, 0, 0])?,
                            None => x,
                        };
                        let y = self.enc_same(&self.enc_norm_silu(&y, norm2)?, conv2, [1, 1, 1])?;
                        let total = y.tokens() * y.c;
                        self.k("na_add", &[(&y.buf, 0), (&skip.buf, 0)], &[total as u32], [blocks_of(total), 1, 1], [256, 1, 1])?;
                        y
                    }
                    EncBlock::Shortcut(Some(s)) => self.enc_same(&x, s, [0, 0, 0])?,
                    EncBlock::Shortcut(None) => x,
                };
            }
            if let Some((conv, time, space)) = down {
                let spatial = if *space == 2 { [0, 1, 0, 1] } else { [0; 4] };
                x = self.enc_apply(&x, conv, [*time, *space, *space], spatial, 2)?;
            }
        }
        let y = self.enc_same(&self.enc_norm_silu(&x, &e.norm_out)?, &e.conv_out, [1, 1, 1])?;
        let m = self.enc_same(&y, &e.quant, [0, 0, 0])?;
        let [mt, mh, mw] = m.shape;
        let per = mt * mh * mw;
        let v = self.download(&m.buf, per * m.c)?;
        let mut out = Video { shape: [m.c, mt, mh, mw], data: vec![0.0; per * m.c] };
        for i in 0..per {
            for ch in 0..m.c {
                out.data[ch * per + i] = v[i * m.c + ch];
            }
        }
        Ok(out)
    }
}

fn blocks_of(total: usize) -> u32 {
    blocks(total, 256)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::minimax_video_enc::VideoEncoder;
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + f64::from(a - b).powi(2), d + f64::from(*b).powi(2)));
        (n / d).sqrt()
    }

    /// `OJAS_MINIMAX_VIDEO_ENC_REF` is the folder `tools/minimax/video_encoder_reference.py` wrote.
    #[test]
    #[ignore]
    fn minimax_video_encoder_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_VIDEO_ENC_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let file = format!("{dir}/weights.safetensors");
        let net = ltx.load_minimax_video_encoder(&file).unwrap();
        let tiling = VideoEncoder::tiling(&file, 48, 32).unwrap();
        let r = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for (input, output) in [("clip", "clip_z"), ("still", "still_z")] {
            let s = r.shape(input).unwrap();
            let x = Video { shape: [s[1], s[2], s[3], s[4]], data: r.f32(input).unwrap() };
            let got = tiling.encode_with(&x, &mut |tile| ltx.minimax_video_tile_moments(&net, tile)).unwrap();
            let want = r.f32(output).unwrap();
            assert_eq!(got.data.len(), want.len());
            let err = rel_l2(&got.data, &want);
            eprintln!("MiniMax video encoder on the card, {input} to {:?}: rel-L2 {err:.2e}", got.shape);
            assert!(err < 1e-2, "{err}");
        }
    }
}
