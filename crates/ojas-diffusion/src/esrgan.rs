//! The RRDB super-resolution networks (ESRGAN, Real-ESRGAN, UltraSharp and the other 4x-style
//! upscalers): the file's layers found by name, a host reference written from the published
//! module (leaky ReLU of slope 0.2, residual scale 0.2), the pixel (un)shuffle of the x1 and x2
//! models, and the tiling that bounds memory.
//!
//! Two naming schemes exist and both are read: the old ESRGAN one (`model.0`, `model.1.sub.N.RDBk.convj.0`,
//! `model.3` ...) and the newer one of Real-ESRGAN (`conv_first`, `body.N.rdbk.convj`, `conv_up1` ...).
//! Pictures are `[height][width][3]`, 0..1, as the reference implementation's IMAGE is.

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::safetensors::SafeTensors;

use crate::vae::cpu::{Cpu, Tensor};
use crate::vae::{Backend, ConvDef, Shape};

/// The slope of the leaky ReLU and the scale of the residual branches.
pub const SLOPE: f32 = 0.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// feature channels
    pub nf: usize,
    /// growth channels of a dense layer
    pub gc: usize,
    pub blocks: usize,
    /// channels read by the first convolution (3, or 12 and 48 after a pixel unshuffle)
    pub in_channels: usize,
    /// side of the pixel unshuffle in front of the network (1, 2 or 4)
    pub unshuffle: usize,
    /// doublings of the picture inside the network
    pub ups: usize,
}

impl Config {
    /// What one pixel of the input becomes per side.
    pub fn scale(&self) -> usize {
        (1 << self.ups) / self.unshuffle
    }
}

pub struct Net {
    pub cfg: Config,
    pub first: ConvDef,
    /// `[block][rdb][conv 1..5]`
    pub blocks: Vec<[[ConvDef; 5]; 3]>,
    pub body: ConvDef,
    pub ups: Vec<ConvDef>,
    pub hr: ConvDef,
    pub last: ConvDef,
}

fn conv(f: &SafeTensors, prefix: &str) -> Result<ConvDef> {
    let shape = f.shape(&format!("{prefix}.weight"))?.to_vec();
    ensure!(shape.len() == 4 && shape[2] == 3 && shape[3] == 3, "{prefix}: not a 3 x 3 convolution ({shape:?})");
    let bias = f.f32(&format!("{prefix}.bias")).with_context(|| format!("{prefix}.bias"))?;
    ensure!(bias.len() == shape[0], "{prefix}: bias size");
    Ok(ConvDef { weight: f.f32(&format!("{prefix}.weight"))?, dims: [shape[0], shape[1], 1, 3, 3], bias, stride: 1, stride_t: 1, centred: false })
}

impl Net {
    pub fn load(path: &str) -> Result<Net> {
        let f = SafeTensors::open(path).with_context(|| format!("opening {path}"))?;
        // strip a leading `params_ema.` / `params.` / `module.` a converter may have left
        let mut prefix = "";
        for p in ["params_ema.", "params.", "module."] {
            if f.names().any(|n| n.starts_with(p)) {
                prefix = p;
                break;
            }
        }
        let names: BTreeSet<String> = f.names().filter_map(|n| n.strip_prefix(prefix).map(str::to_string)).collect();
        let g = |n: &str| conv(&f, &format!("{prefix}{n}"));
        let rdbs = |at: &dyn Fn(usize, usize, usize) -> String, blocks: usize| -> Result<Vec<[[ConvDef; 5]; 3]>> {
            (0..blocks)
                .map(|b| {
                    let rdb = |r: usize| -> Result<[ConvDef; 5]> {
                        let c: Vec<ConvDef> = (1..=5).map(|j| g(&at(b, r, j))).collect::<Result<_>>()?;
                        c.try_into().map_err(|_| anyhow::anyhow!("five convolutions"))
                    };
                    Ok([rdb(1)?, rdb(2)?, rdb(3)?])
                })
                .collect()
        };
        let net = if names.contains("conv_first.weight") {
            let blocks = (0..).take_while(|b| names.contains(&format!("body.{b}.rdb1.conv1.weight"))).count();
            let ups = (1..).take_while(|u| names.contains(&format!("conv_up{u}.weight"))).count();
            let first = g("conv_first")?;
            let gc = g("body.0.rdb1.conv1")?.dims[0];
            let in_channels = first.dims[1];
            let unshuffle = match in_channels {
                3 => 1,
                12 => 2,
                48 => 4,
                n => bail!("a first convolution that reads {n} channels"),
            };
            Net {
                cfg: Config { nf: first.dims[0], gc, blocks, in_channels, unshuffle, ups },
                blocks: rdbs(&|b, r, j| format!("body.{b}.rdb{r}.conv{j}"), blocks)?,
                body: g("conv_body")?,
                ups: (1..=ups).map(|u| g(&format!("conv_up{u}"))).collect::<Result<_>>()?,
                hr: g("conv_hr")?,
                last: g("conv_last")?,
                first,
            }
        } else if names.contains("model.0.weight") {
            let blocks = (0..).take_while(|b| names.contains(&format!("model.1.sub.{b}.RDB1.conv1.0.weight"))).count();
            ensure!(blocks > 0 && names.contains(&format!("model.1.sub.{blocks}.weight")), "an old-scheme file without its trunk convolution");
            // after the first convolution (0) and the trunk (1): the up convolutions, then the HR one and the last
            let rest: BTreeSet<usize> = names
                .iter()
                .filter_map(|n| n.strip_prefix("model.")?.strip_suffix(".weight")?.parse::<usize>().ok())
                .filter(|&i| i > 1)
                .collect();
            let rest: Vec<usize> = rest.into_iter().collect();
            ensure!(rest.len() >= 3, "an old-scheme file with {} layers after the trunk", rest.len());
            let ups = rest.len() - 2;
            let first = g("model.0")?;
            let gc = g("model.1.sub.0.RDB1.conv1.0")?.dims[0];
            Net {
                cfg: Config { nf: first.dims[0], gc, blocks, in_channels: first.dims[1], unshuffle: 1, ups },
                blocks: rdbs(&|b, r, j| format!("model.1.sub.{b}.RDB{r}.conv{j}.0"), blocks)?,
                body: g(&format!("model.1.sub.{blocks}"))?,
                ups: rest[..ups].iter().map(|i| g(&format!("model.{i}"))).collect::<Result<_>>()?,
                hr: g(&format!("model.{}", rest[ups]))?,
                last: g(&format!("model.{}", rest[ups + 1]))?,
                first,
            }
        } else {
            bail!("{path}: neither the Real-ESRGAN nor the ESRGAN tensor names");
        };
        net.check()?;
        Ok(net)
    }

    fn check(&self) -> Result<()> {
        let c = self.cfg;
        ensure!(c.blocks > 0 && c.ups >= 1 && c.ups <= 3, "{} blocks and {} up convolutions", c.blocks, c.ups);
        ensure!(c.nf % 8 == 0 && c.gc % 8 == 0, "channels {} and growth {} must be multiples of 8", c.nf, c.gc);
        for rdb in self.blocks.iter().flatten() {
            for (j, d) in rdb.iter().enumerate() {
                let (cin, cout) = (c.nf + j * c.gc, if j < 4 { c.gc } else { c.nf });
                ensure!(d.dims[0] == cout && d.dims[1] == cin, "a dense convolution of {:?} where {cout} from {cin} is due", d.dims);
            }
        }
        ensure!(self.last.dims[0] == 3, "the last convolution writes {} channels", self.last.dims[0]);
        Ok(())
    }

    /// The tensor names' quantities, for the header probe: parameter count.
    pub fn parameters(&self) -> usize {
        let n = |c: &ConvDef| c.weight.len() + c.bias.len();
        n(&self.first) + n(&self.body) + n(&self.hr) + n(&self.last) + self.ups.iter().map(n).sum::<usize>() + self.blocks.iter().flatten().flatten().map(n).sum::<usize>()
    }

    /// The whole picture on the host, in f32: the reference the device is checked against.
    pub fn forward_host(&self, img: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let (x, _, _) = prepare(img, h, w, self.cfg.unshuffle)?;
        let y = self.forward_tensor(&x)?;
        Ok(crop(&y.data, y.shape.w, h * self.cfg.scale(), w * self.cfg.scale()))
    }

    /// The network on a picture already folded by [`prepare`]; `[h * 2^ups][w * 2^ups][3]`.
    pub fn forward_folded(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_tensor(x)
    }

    fn forward_tensor(&self, x: &Tensor) -> Result<Tensor> {
        let cpu = Cpu;
        let c = |x: &Tensor, d: &ConvDef| cpu.conv(x, d, None);
        let fea = c(x, &self.first)?;
        let mut t = fea.clone();
        for block in &self.blocks {
            let input = t.clone();
            for rdb in block {
                t = rdb_host(&cpu, &t, rdb)?;
            }
            t = axpby(&t, SLOPE, &input);
        }
        let trunk = c(&t, &self.body)?;
        let mut f = cpu.add(fea, &trunk)?;
        for up in &self.ups {
            let u = cpu.upsample(&f, None)?;
            f = leaky(c(&u, up)?);
        }
        c(&leaky(c(&f, &self.hr)?), &self.last)
    }
}

fn leaky(mut x: Tensor) -> Tensor {
    x.data.iter_mut().for_each(|v| *v = if *v < 0.0 { *v * SLOPE } else { *v });
    x
}

/// `a * s + b`
fn axpby(a: &Tensor, s: f32, b: &Tensor) -> Tensor {
    let mut out = a.clone();
    out.data.iter_mut().zip(&b.data).for_each(|(o, b)| *o = *o * s + b);
    out
}

fn cat(a: &Tensor, b: &Tensor) -> Tensor {
    let (ca, cb) = (a.shape.c, b.shape.c);
    let mut out = Tensor { data: Vec::with_capacity(a.data.len() + b.data.len()), shape: Shape { c: ca + cb, ..a.shape } };
    for (pa, pb) in a.data.chunks_exact(ca).zip(b.data.chunks_exact(cb)) {
        out.data.extend_from_slice(pa);
        out.data.extend_from_slice(pb);
    }
    out
}

fn rdb_host(cpu: &Cpu, x: &Tensor, convs: &[ConvDef; 5]) -> Result<Tensor> {
    let mut dense = x.clone();
    for d in &convs[..4] {
        let y = leaky(cpu.conv(&dense, d, None)?);
        dense = cat(&dense, &y);
    }
    let y = cpu.conv(&dense, &convs[4], None)?;
    Ok(axpby(&y, SLOPE, x))
}

/// The input as the network reads it: reflected to a multiple of `unshuffle` on both sides,
/// then folded (`torch.pixel_unshuffle`: channel `c * f * f + i * f + j`). Returns the tensor
/// and the padded size.
pub fn prepare(img: &[f32], h: usize, w: usize, f: usize) -> Result<(Tensor, usize, usize)> {
    ensure!(img.len() == h * w * 3 && h > 0 && w > 0, "{} values for a picture of {h} x {w}", img.len());
    let (ph, pw) = (h.div_ceil(f) * f, w.div_ceil(f) * f);
    let reflect = |i: usize, n: usize| if i < n { i } else { (2 * n).saturating_sub(i + 2).min(n - 1) };
    let at = |y: usize, x: usize, c: usize| img[(reflect(y, h) * w + reflect(x, w)) * 3 + c];
    let (oh, ow) = (ph / f, pw / f);
    let mut data = vec![0.0f32; oh * ow * 3 * f * f];
    for y in 0..oh {
        for x in 0..ow {
            for c in 0..3 {
                for i in 0..f {
                    for j in 0..f {
                        data[(y * ow + x) * 3 * f * f + c * f * f + i * f + j] = at(y * f + i, x * f + j, c);
                    }
                }
            }
        }
    }
    Ok((Tensor { data, shape: Shape::new(1, oh, ow, 3 * f * f) }, ph, pw))
}

/// The top left `[h][w][3]` of a picture `width` wide.
pub fn crop(y: &[f32], width: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(h * w * 3);
    for r in 0..h {
        out.extend_from_slice(&y[r * width * 3..(r * width + w) * 3]);
    }
    out
}

/// Input tile origins along one side, as the reference implementation's `tiled_scale` places them: steps of
/// `tile - overlap`, the last one pulled back to end at the edge of the picture.
pub fn tile_starts(len: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let step = tile - overlap;
    (0..len - overlap).step_by(step).map(|p| p.min(len - overlap)).collect()
}

/// A picture upscaled tile by tile: `run(tile pixels, h, w)` returns `[h * scale][w * scale][3]`.
/// Overlaps are blended with ramps of `overlap * scale` pixels on every edge, as the reference implementation does,
/// so that the result matches the stock node's. Only one tile's pixels are in flight.
pub fn tiled(img: &[f32], h: usize, w: usize, scale: usize, tile: usize, overlap: usize, mut run: impl FnMut(&[f32], usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    ensure!(img.len() == h * w * 3 && h > 0 && w > 0, "{} values for a picture of {h} x {w}", img.len());
    ensure!(tile > overlap * 2 && tile >= 16, "a tile of {tile} with an overlap of {overlap}");
    if h <= tile && w <= tile {
        return run(img, h, w);
    }
    let (oh, ow) = (h * scale, w * scale);
    let mut out = vec![0.0f32; oh * ow * 3];
    let mut div = vec![0.0f32; oh * ow];
    let feather = overlap * scale;
    for &y0 in &tile_starts(h, tile, overlap) {
        let y0 = y0.min(h.saturating_sub(overlap));
        let th = tile.min(h - y0);
        for &x0 in &tile_starts(w, tile, overlap) {
            let x0 = x0.min(w.saturating_sub(overlap));
            let tw = tile.min(w - x0);
            let mut piece = Vec::with_capacity(th * tw * 3);
            for y in y0..y0 + th {
                piece.extend_from_slice(&img[(y * w + x0) * 3..(y * w + x0 + tw) * 3]);
            }
            let ps = run(&piece, th, tw)?;
            let (ph, pw) = (th * scale, tw * scale);
            ensure!(ps.len() == ph * pw * 3, "a tile of {th} x {tw} came back as {} values", ps.len());
            let ramp = |i: usize, n: usize| -> f32 {
                if feather >= n {
                    return 1.0;
                }
                let e = i.min(n - 1 - i);
                if e < feather { (e + 1) as f32 / feather as f32 } else { 1.0 }
            };
            let (gy, gx) = (y0 * scale, x0 * scale);
            for y in 0..ph.min(oh - gy) {
                let my = ramp(y, ph);
                for x in 0..pw.min(ow - gx) {
                    let m = my * ramp(x, pw);
                    let o = (gy + y) * ow + gx + x;
                    div[o] += m;
                    for c in 0..3 {
                        out[o * 3 + c] += ps[(y * pw + x) * 3 + c] * m;
                    }
                }
            }
        }
    }
    for (o, d) in out.chunks_exact_mut(3).zip(&div) {
        o.iter_mut().for_each(|v| *v /= d);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_starts_follow_the_stock_positions() {
        assert_eq!(tile_starts(100, 128, 8), vec![0]);
        // 1000 wide, tiles of 512, overlap 32: steps of 480 up to 968
        assert_eq!(tile_starts(1000, 512, 32), vec![0, 480, 960]);
        assert_eq!(tile_starts(1024, 512, 32), vec![0, 480, 960]);
    }

    #[test]
    fn tiling_a_linear_upscaler_changes_nothing() {
        // nearest x2: a tile's result is the same cut anywhere, so the blend must be exact
        let (h, w) = (37, 53);
        let img: Vec<f32> = (0..h * w * 3).map(|i| (i % 251) as f32 / 251.0).collect();
        let near = |p: &[f32], th: usize, tw: usize| -> Result<Vec<f32>> {
            let mut o = vec![0.0; th * 2 * tw * 2 * 3];
            for y in 0..th * 2 {
                for x in 0..tw * 2 {
                    for c in 0..3 {
                        o[(y * tw * 2 + x) * 3 + c] = p[((y / 2) * tw + x / 2) * 3 + c];
                    }
                }
            }
            Ok(o)
        };
        let whole = near(&img, h, w).unwrap();
        let tiled = tiled(&img, h, w, 2, 24, 4, near).unwrap();
        assert_eq!(whole.len(), tiled.len());
        let worst = whole.iter().zip(&tiled).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "{worst}");
    }

    #[test]
    fn unshuffle_orders_channels_like_torch() {
        let img: Vec<f32> = (0..4 * 4 * 3).map(|i| i as f32).collect();
        let (x, ph, pw) = prepare(&img, 4, 4, 2).unwrap();
        assert_eq!((ph, pw, x.shape.c, x.shape.h), (4, 4, 12, 2));
        // output pixel (0, 0): channel c * 4 + i * 2 + j reads input (i, j) colour c
        assert_eq!(x.data[1 * 4 + 1 * 2 + 1], img[(1 * 4 + 1) * 3 + 1]);
    }
}
