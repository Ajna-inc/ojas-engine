//! The RRDB upscalers on CUDA: `ojas_diffusion::esrgan`'s network over f16 volumes, with f32
//! sums in the convolutions (the autoencoders' implicit GEMM).
//!
//! A residual dense block keeps its features in one volume of `nf + 4 * gc` channels: the input
//! in the first `nf`, and each dense layer reads the channels so far (a prefix of every pixel) and
//! writes its `gc` next ones in place, so nothing is concatenated or copied. Only one tile's
//! volumes are alive at a time; `tile` bounds the picture the caller hands in.

use std::cell::RefCell;
use std::collections::HashMap;

use anyhow::{ensure, Result};
use ojas_diffusion::esrgan::{Net, SLOPE};
use ojas_diffusion::vae::{Backend, ConvDef, Shape};

use crate::qwen35::blocks;
use crate::vae::{Conv, CudaVae, Gemm, Pad, Tensor, Tile, View};
use crate::{CuBuf, CudaGpu};

const PAD1: Pad = Pad { front: 0, top: 1, left: 1, bottom: 1, right: 1 };

/// One layer: the device convolution and, for the dense ones, how many channels it reads.
struct Layer(Conv);

pub struct CudaEsr<'a> {
    v: CudaVae<'a>,
    cfg: ojas_diffusion::esrgan::Config,
    first: Layer,
    blocks: Vec<[[Layer; 5]; 3]>,
    body: Layer,
    ups: Vec<Layer>,
    hr: Layer,
    last: Layer,
    taps: RefCell<HashMap<(usize, usize), CuBuf>>,
    /// bytes of weights on the device
    pub weight_bytes: usize,
}

fn upload(v: &CudaVae, d: &ConvDef) -> Result<Layer> {
    // the copy is needed: the Backend takes the definition by value
    Ok(Layer(v.conv_def(ConvDef { weight: d.weight.clone(), dims: d.dims, bias: d.bias.clone(), stride: d.stride, stride_t: d.stride_t, centred: d.centred })?))
}

impl<'a> CudaEsr<'a> {
    pub fn new(gpu: &'a mut CudaGpu, net: &Net) -> Result<Self> {
        use ojas_core::KernelRuntime;
        for family in ["cnn", "vae", "esr"] {
            gpu.ensure_family(family)?;
        }
        let v = CudaVae::shared(gpu, Tile::Narrow)?;
        let block = |b: &[[ConvDef; 5]; 3]| -> Result<[[Layer; 5]; 3]> {
            let rdb = |r: &[ConvDef; 5]| -> Result<[Layer; 5]> {
                let l: Vec<Layer> = r.iter().map(|d| upload(&v, d)).collect::<Result<_>>()?;
                l.try_into().map_err(|_| anyhow::anyhow!("five"))
            };
            Ok([rdb(&b[0])?, rdb(&b[1])?, rdb(&b[2])?])
        };
        let weight_bytes = net.parameters() * 2;
        Ok(CudaEsr {
            cfg: net.cfg,
            first: upload(&v, &net.first)?,
            blocks: net.blocks.iter().map(block).collect::<Result<_>>()?,
            body: upload(&v, &net.body)?,
            ups: net.ups.iter().map(|d| upload(&v, d)).collect::<Result<_>>()?,
            hr: upload(&v, &net.hr)?,
            last: upload(&v, &net.last)?,
            taps: Default::default(),
            weight_bytes,
            v,
        })
    }

    pub fn gpu(&self) -> &CudaGpu {
        self.v.gpu()
    }

    pub fn config(&self) -> ojas_diffusion::esrgan::Config {
        self.cfg
    }

    /// `x` reads `cin` channels of every pixel of the view (padded by one), `y` receives the
    /// convolution's channels in the view of `out`.
    fn conv(&self, l: &Layer, x: (&CuBuf, View), y: (&CuBuf, View), h: usize, w: usize) -> Result<()> {
        let c = &l.0;
        let (xb, xv) = x;
        let m = h * w;
        let origin = View { base: xv.base - xv.y - xv.x, ..xv };
        let (xoff, yoff) = (self.v.gpu().alloc_uninit(m)?, self.v.gpu().alloc_uninit(m)?);
        let mut consts = vec![m as u32, h as u32, w as u32, 1, 1];
        consts.extend(origin.consts().into_iter().chain(y.1.consts()));
        self.v.k("vae_offsets", &[(&xoff, 0), (&yoff, 0)], &consts, blocks(m, 256))?;
        let mut taps = self.taps.borrow_mut();
        let toff = match taps.entry((xv.y, xv.x)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let mut t = vec![0i32; 128];
                for (i, o) in t.iter_mut().take(9).enumerate() {
                    *o = ((i / 3) * xv.y + (i % 3) * xv.x) as i32;
                }
                let bytes: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
                e.insert(self.v.gpu().upload_bytes(&bytes)?)
            }
        };
        self.v.gemm(&Gemm { x: (xb, 0), w: &c.w, y: y.0, xoff: &xoff, yoff: &yoff, toff, bias: Some(&c.bias), m, n: c.cout, k: 9 * c.cin, opix: m, iimg: 0, oimg: 0, cin: c.cin, taps: 9 })
    }

    fn lrelu(&self, y: (&CuBuf, View), cs: usize, h: usize, w: usize) -> Result<()> {
        let total = h * w * cs / 8;
        let mut consts = vec![total as u32, h as u32, w as u32, (cs / 8) as u32, y.1.base as u32, y.1.y as u32, y.1.x as u32];
        consts.push(SLOPE.to_bits());
        self.v.k("esr_lrelu", &[(y.0, 0)], &consts, blocks(total, 256))
    }

    /// `dst = a * scale + b` over `cs` channels.
    fn axpby(&self, dst: (&CuBuf, View), a: (&CuBuf, View), b: (&CuBuf, View), scale: f32, cs: usize, h: usize, w: usize) -> Result<()> {
        let total = h * w * cs / 8;
        let mut consts = vec![total as u32, h as u32, w as u32, (cs / 8) as u32];
        for v in [dst.1, a.1, b.1] {
            consts.extend([v.base as u32, v.y as u32, v.x as u32]);
        }
        consts.push(scale.to_bits());
        self.v.k("esr_axpby", &[(dst.0, 0), (a.0, 0), (b.0, 0)], &consts, blocks(total, 256))
    }

    fn slice(t: &Tensor, channel: usize) -> View {
        View { base: t.view().base + channel, ..t.view() }
    }

    /// The picture `[h][w][cin]` as the network reads it (after the unshuffle) to `[h * 2^ups][w * 2^ups][3]`.
    pub fn run(&self, x: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let c = self.cfg;
        ensure!(x.len() == h * w * c.in_channels && h > 0 && w > 0, "{} values for {h} x {w} x {}", x.len(), c.in_channels);
        let (nf, gc) = (c.nf, c.gc);
        let cat = nf + 4 * gc;
        let v = &self.v;
        let raw = v.upload(x, Shape::new(1, h, w, c.in_channels))?;
        let img = v.volume(Shape::new(1, h, w, c.in_channels), PAD1)?;
        v.copy((&raw.buf, raw.view()), (&img.buf, img.view()), [1, h, w], raw.cs, 1)?;
        drop(raw);
        let plane = |h: usize, w: usize, ch: usize| v.volume(Shape::new(1, h, w, ch), PAD1);
        let fea = plane(h, w, nf)?;
        self.conv(&self.first, (&img.buf, img.view()), (&fea.buf, fea.view()), h, w)?;
        drop(img);
        let f = plane(h, w, nf)?;
        v.copy((&fea.buf, fea.view()), (&f.buf, f.view()), [1, h, w], nf, 1)?;
        let t = plane(h, w, nf)?;
        let d = [plane(h, w, cat)?, plane(h, w, cat)?];
        let dense = |n: usize| (&d[n].buf, d[n].view());
        for block in &self.blocks {
            v.copy((&f.buf, f.view()), (&d[0].buf, d[0].view()), [1, h, w], nf, 1)?;
            for (r, rdb) in block.iter().enumerate() {
                let (from, to) = (r % 2, (r + 1) % 2);
                let dv = &d[from];
                for (j, layer) in rdb[..4].iter().enumerate() {
                    let at = Self::slice(dv, nf + j * gc);
                    self.conv(layer, dense(from), (&dv.buf, at), h, w)?;
                    self.lrelu((&dv.buf, at), gc, h, w)?;
                }
                self.conv(&rdb[4], dense(from), (&t.buf, t.view()), h, w)?;
                let x0 = (&dv.buf, dv.view());
                if r < 2 {
                    // the next block's dense volume receives this one's result
                    self.axpby((&d[to].buf, d[to].view()), (&t.buf, t.view()), x0, SLOPE, nf, h, w)?;
                } else {
                    self.axpby((&t.buf, t.view()), (&t.buf, t.view()), x0, SLOPE, nf, h, w)?;
                }
            }
            // the block's input plus a fifth of what the third block made
            self.axpby((&f.buf, f.view()), (&t.buf, t.view()), (&f.buf, f.view()), SLOPE, nf, h, w)?;
        }
        drop(d);
        self.conv(&self.body, (&f.buf, f.view()), (&t.buf, t.view()), h, w)?;
        self.axpby((&fea.buf, fea.view()), (&t.buf, t.view()), (&fea.buf, fea.view()), 1.0, nf, h, w)?;
        drop((f, t));
        let (mut cur, mut ch, mut cw) = (fea, h, w);
        for up in &self.ups {
            let (nh, nw) = (ch * 2, cw * 2);
            let u = plane(nh, nw, nf)?;
            v.copy((&cur.buf, cur.view()), (&u.buf, u.view()), [1, nh, nw], nf, 2)?;
            let o = plane(nh, nw, nf)?;
            self.conv(up, (&u.buf, u.view()), (&o.buf, o.view()), nh, nw)?;
            self.lrelu((&o.buf, o.view()), nf, nh, nw)?;
            (cur, ch, cw) = (o, nh, nw);
        }
        let hr = plane(ch, cw, nf)?;
        self.conv(&self.hr, (&cur.buf, cur.view()), (&hr.buf, hr.view()), ch, cw)?;
        self.lrelu((&hr.buf, hr.view()), nf, ch, cw)?;
        drop(cur);
        let out = v.volume(Shape::new(1, ch, cw, 3), Pad::default())?;
        self.conv(&self.last, (&hr.buf, hr.view()), (&out.buf, out.view()), ch, cw)?;
        v.download(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_diffusion::esrgan::{crop, prepare};
    use ojas_diffusion::rel_l2;

    fn floats(path: &str) -> Vec<f32> {
        std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    /// `OJAS_ESR_TINY` holds the folders `f1`, `f2`, `f4` of `scripts/esrgan_reference.py`: the device
    /// against the reference framework's picture (f16 storage: well under 1e-2).
    #[test]
    #[ignore = "needs a card and the fixtures"]
    fn the_device_matches_reference() {
        let Ok(root) = std::env::var("OJAS_ESR_TINY") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        for (dir, file) in [("f1", "new"), ("f1", "old"), ("f2", "new"), ("f4", "new")] {
            let dir = format!("{root}/{dir}");
            let net = Net::load(&format!("{dir}/{file}.safetensors")).unwrap();
            let meta: Vec<usize> = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
            let (x, want) = (floats(&format!("{dir}/in.f32")), floats(&format!("{dir}/ref.f32")));
            let e = CudaEsr::new(&mut gpu, &net).unwrap();
            let (f, h, w) = (net.cfg.unshuffle, meta[0], meta[1]);
            let (xf, ph, pw) = prepare(&x, h, w, f).unwrap();
            let (ih, iw) = (ph / f, pw / f);
            let y = e.run(&xf.data, ih, iw).unwrap();
            let got = crop(&y, iw << net.cfg.ups, h * meta[2], w * meta[2]);
            let err = rel_l2(&got, &want);
            eprintln!("{dir}/{file}: rel-L2 {err:.3e}");
            assert!(err < 5e-3, "{dir}/{file}: {err}");
        }
    }
}
