//! The SD 1.5 / SDXL UNet on CUDA: `ojas_diffusion::unet`'s network over the autoencoders' f16
//! volumes. Matrices and convolutions are implicit GEMMs with f32 sums (`kernels::cnn`), the
//! attentions the tensor-core kernel of half-precision batches (`kernels::attn_bidir`).

use anyhow::{ensure, Context, Result};
use ojas_diffusion::source::Values;
use ojas_diffusion::unet::{AttnDef, Backend, LinDef};
use ojas_diffusion::vae::Shape;

use crate::qwen35::{blocks, f32_bytes};
use crate::vae::{f16_bytes, Conv, CudaVae, Gemm, Norm, Pad, Tensor, Tile, View};
use crate::{CuBuf, CudaGpu};

/// Pixels a block of `unet_sums` adds up.
const SUM_PIXELS: usize = 2048;
/// Runs of 8 channels a block of `unet_sums` takes.
const SUM_RUNS: usize = 64;
/// Head widths there is an attention kernel for; a head between two of them is filled up with
/// zeros to the next.
const HEAD_WIDTHS: [usize; 5] = [32, 48, 64, 80, 160];

/// `[n][k]` halves and their bias.
pub struct Lin {
    w: CuBuf,
    bias: Option<CuBuf>,
    pub n: usize,
    pub k: usize,
}

pub struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    heads: usize,
    /// a head's width in the kernel
    width: usize,
    /// `1 / sqrt` of its real width
    scale: f32,
}

pub struct LayerNorm {
    w: CuBuf,
    b: CuBuf,
    d: usize,
    eps: f32,
}

fn halves(v: Values) -> Vec<u8> {
    match v {
        Values::Half(b) => b,
        Values::Float(v) => f16_bytes(&v),
    }
}

/// `[n][k]` halves with rows and columns moved: `[to_n][to_k]`, the value at `(row, column)` from
/// `at(row, column)`, zero where that is none.
fn spread(w: &[u8], k: usize, to_n: usize, to_k: usize, at: impl Fn(usize, usize) -> Option<(usize, usize)>) -> Vec<u8> {
    let mut out = vec![0u8; to_n * to_k * 2];
    for (i, to) in out.chunks_exact_mut(2).enumerate() {
        if let Some((row, column)) = at(i / to_k, i % to_k) {
            to.copy_from_slice(&w[(row * k + column) * 2..][..2]);
        }
    }
    out
}

impl<'a> CudaVae<'a> {
    /// The device with the UNet's kernels beside the autoencoders'.
    pub fn with_unet(gpu: &'a mut CudaGpu) -> Result<Self> {
        gpu.ensure_families(&["cnn", "vae", "unet", "attn_bidir"])?;
        Self::for_unet(gpu)
    }

    /// Over a device others use too, whose families `cnn`, `vae`, `unet` and `attn_bidir` are
    /// compiled. The large products sum in f16 (`Tile::Half`), the tensor cores' full rate:
    /// SDXL's released weights stay as near the reference framework as the published half-precision run.
    /// `OJAS_UNET_SUMS=f32` or `narrow` sums in f32.
    pub(crate) fn for_unet(gpu: &'a CudaGpu) -> Result<Self> {
        CudaVae::shared(gpu, Tile::asked("OJAS_UNET_SUMS", Tile::Half)?)
    }

    /// What `run` gives. If that is not finite and the large products sum in f16, where a partial
    /// sum can pass the type's range though the result does not, they sum in f32 from here on and
    /// it runs again.
    pub(crate) fn finite(&mut self, run: impl Fn(&Self) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        let mut y = run(self)?;
        if self.tile == Tile::Half && !y.iter().all(|v| v.is_finite()) {
            tracing::warn!("the network's sums passed the range of f16: summing in f32 from here on, which is slower");
            self.tile = Tile::Wide;
            y = run(self)?;
        }
        ensure!(y.iter().all(|v| v.is_finite()), "the network gave values that are not finite");
        Ok(y)
    }

    fn lin(&self, w: &[u8], bias: Option<Vec<f32>>, n: usize, k: usize) -> Result<Lin> {
        ensure!(k % 32 == 0 && n % 8 == 0 && w.len() == n * k * 2, "a matrix of {n}x{k} in {} bytes", w.len());
        ensure!(bias.as_ref().is_none_or(|b| b.len() == n), "a bias that is not {n} long");
        Ok(Lin { w: self.gpu().upload_bytes(w)?, bias: bias.map(|b| self.gpu().upload_bytes(&f16_bytes(&b))).transpose()?, n, k })
    }

    /// Every row of `x`, packed and `lin.k` wide, through the matrix.
    fn rows_through(&self, x: &Tensor, lin: &Lin) -> Result<Tensor> {
        let s = x.shape;
        ensure!(s.c == lin.k && x.packed(), "{s:?} into a matrix of {}", lin.k);
        let y = self.volume(Shape { c: lin.n, ..s }, Pad::default())?;
        let zero = self.zero_offsets()?;
        self.gemm(&Gemm { x: (&x.buf, 0), w: &lin.w, y: &y.buf, xoff: &zero, yoff: &zero, toff: &zero, bias: lin.bias.as_ref(), m: x.pixels(), n: lin.n, k: lin.k, opix: 1, iimg: lin.k, oimg: lin.n, cin: lin.k, taps: 1 })?;
        Ok(y)
    }
}

impl Backend for CudaVae<'_> {
    type Lin = Lin;
    type Attn = Attn;
    type LayerNorm = LayerNorm;

    fn lin_def(&self, def: LinDef) -> Result<Lin> {
        self.lin(&halves(def.weight), def.bias, def.n, def.k)
    }

    fn attn_def(&self, def: AttnDef) -> Result<Attn> {
        let heads = def.heads;
        let real = def.q.n / heads;
        ensure!(def.q.n == real * heads && def.k.n == def.q.n && def.v.n == def.q.n && def.out.k == def.q.n, "an attention {} wide in {heads} heads", def.q.n);
        let width = *HEAD_WIDTHS.iter().find(|&&w| w >= real).with_context(|| format!("no attention kernel for heads of {real}"))?;
        let wide = heads * width;
        let inside = |i: usize| (i % width < real).then(|| i / width * real + i % width);
        let part = |d: LinDef| -> Result<Lin> {
            ensure!(d.bias.is_none() || width == real, "a bias on heads of {real}");
            let w = halves(d.weight);
            let w = if width == real { w } else { spread(&w, d.k, wide, d.k, |r, c| Some((inside(r)?, c))) };
            self.lin(&w, d.bias, wide, d.k)
        };
        let out = halves(def.out.weight);
        let out = if width == real { out } else { spread(&out, def.out.k, def.out.n, wide, |r, c| Some((r, inside(c)?))) };
        Ok(Attn { q: part(def.q)?, k: part(def.k)?, v: part(def.v)?, out: self.lin(&out, def.out.bias, def.out.n, wide)?, heads, width, scale: 1.0 / (real as f32).sqrt() })
    }

    fn layer_norm_def(&self, weight: Vec<f32>, bias: Vec<f32>, eps: f32) -> Result<LayerNorm> {
        ensure!(weight.len() % 8 == 0 && weight.len() == bias.len(), "a layer norm of {}", weight.len());
        Ok(LayerNorm { d: weight.len(), w: self.gpu().upload_bytes(&f32_bytes(&weight))?, b: self.gpu().upload_bytes(&f32_bytes(&bias))?, eps })
    }

    fn linear(&self, x: &Tensor, lin: &Lin) -> Result<Tensor> {
        self.rows_through(x, lin)
    }

    fn silu(&self, x: Tensor) -> Result<Tensor> {
        ensure!(x.packed(), "a SiLU over a bordered volume");
        let total = x.pixels() * x.cs;
        self.k("unet_silu_f16", &[(&x.buf, 0)], &[total as u32], blocks(total, 256))?;
        Ok(x)
    }

    fn image_norm(&self, x: &Tensor, shift: Option<&Tensor>, norm: &Norm, silu: bool, next: Option<&Conv>) -> Result<Tensor> {
        let Norm::Group { w, b, groups, eps, c } = norm else { anyhow::bail!("the UNet has group norms only") };
        let s = x.shape;
        ensure!(*c == s.c && *c == x.cs, "a norm of {c} channels over {}", s.c);
        ensure!(shift.is_none_or(|e| e.shape == Shape { h: 1, w: 1, ..s } && e.packed()), "a shift for {s:?}");
        let out = self.volume(s, next.map(Pad::of).unwrap_or_default())?;
        let (pixels, cv, gc) = (s.h * s.w, x.cs / 8, c / groups);
        let runs = pixels.div_ceil(SUM_PIXELS);
        let parts = cv.div_ceil(SUM_RUNS);
        let part = self.gpu().alloc_uninit(s.t * runs * c * 2)?;
        let mut consts = [pixels, SUM_PIXELS, runs, s.w, cv, cv.div_ceil(parts)].map(|v| v as u32).to_vec();
        consts.extend(x.view().consts());
        self.k3("unet_sums", &[(&x.buf, 0), (&part, 0)], &consts, [runs as u32, s.t as u32, parts as u32])?;
        let stats = self.gpu().alloc_uninit(s.t * groups * 2)?;
        let by = shift.map_or(&x.buf, |e| &e.buf);
        let shifted = u32::from(shift.is_some());
        self.k3("unet_gn_stats", &[(&part, 0), (by, 0), (&stats, 0)], &[runs as u32, *c as u32, gc as u32, pixels as u32, eps.to_bits(), shifted], [*groups as u32, s.t as u32, 1])?;
        let total = x.pixels() * cv;
        let mut consts = vec![total as u32, s.h as u32, s.w as u32, cv as u32, gc as u32, u32::from(silu), shifted];
        consts.extend(x.view().consts().into_iter().chain(out.view().consts()));
        self.k("unet_gn_apply", &[(&x.buf, 0), (by, 0), (&stats, 0), (w, 0), (b, 0), (&out.buf, 0)], &consts, blocks(total, 256))?;
        Ok(out)
    }

    fn layer_norm(&self, x: &Tensor, norm: &LayerNorm) -> Result<Tensor> {
        ensure!(x.shape.c == norm.d && x.packed(), "a layer norm of {} over {:?}", norm.d, x.shape);
        let out = self.volume(x.shape, Pad::default())?;
        let rows = x.pixels();
        self.k("unet_layer_norm", &[(&x.buf, 0), (&norm.w, 0), (&norm.b, 0), (&out.buf, 0)], &[rows as u32, norm.d as u32, norm.eps.to_bits()], blocks(rows, 8))?;
        Ok(out)
    }

    fn attend(&self, x: &Tensor, context: Option<&Tensor>, a: &Attn) -> Result<Tensor> {
        let from = context.unwrap_or(x);
        let s = x.shape;
        ensure!(from.shape.t == s.t, "{s:?} attending to {:?}", from.shape);
        let (q, k, v) = (self.rows_through(x, &a.q)?, self.rows_through(from, &a.k)?, self.rows_through(from, &a.v)?);
        let (rows, keys) = (s.h * s.w, from.shape.h * from.shape.w);
        let y = self.volume(q.shape, Pad::default())?;
        // the kernel's warps have 16 query rows each: 8 to a block where the shared memory of
        // the head's tiles is small enough to have more than one block on a core, else 4
        let (block, warps) = if a.width <= 64 { (256, 8) } else { (128, 4) };
        let grid = [blocks(rows, warps * 16), a.heads as u32, s.t as u32];
        let name = format!("attention_m_mma_batch_{}", a.width);
        let launch = || self.gpu().dispatch_dyn_shared(&name, &[(&q.buf, 0), (&k.buf, 0), (&v.buf, 0), (&y.buf, 0)], &[keys as u32, rows as u32, a.heads as u32, a.scale.to_bits()], grid, [block, 1, 1], 0);
        self.profile.span(self.gpu(), &name, launch).with_context(|| format!("launching {name}"))?;
        self.rows_through(&y, &a.out)
    }

    fn feed_forward(&self, x: &Tensor, up: &Lin, down: &Lin) -> Result<Tensor> {
        ensure!(up.n == 2 * down.k, "{} values to gate {}", up.n, down.k);
        let both = self.rows_through(x, up)?;
        let hidden = self.volume(Shape { c: down.k, ..x.shape }, Pad::default())?;
        let total = x.pixels() * down.k / 8;
        self.k("unet_geglu", &[(&both.buf, 0), (&hidden.buf, 0)], &[total as u32, down.k as u32], blocks(total, 256))?;
        self.rows_through(&hidden, down)
    }

    fn concat_channels(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let s = a.shape;
        ensure!(Shape { c: 0, ..s } == Shape { c: 0, ..b.shape } && a.cs == s.c, "{s:?} beside {:?}", b.shape);
        let out = self.volume(Shape { c: s.c + b.shape.c, ..s }, Pad::default())?;
        let to = out.view();
        self.copy((&a.buf, a.view()), (&out.buf, to), [s.t, s.h, s.w], a.cs, 1)?;
        self.copy((&b.buf, b.view()), (&out.buf, View { base: to.base + a.cs, ..to }), [s.t, s.h, s.w], b.cs, 1)?;
        Ok(out)
    }

    fn upsample_to(&self, x: &Tensor, h: usize, w: usize, next: Option<&Conv>) -> Result<Tensor> {
        let s = x.shape;
        ensure!(h.div_ceil(2) == s.h && w.div_ceil(2) == s.w, "{s:?} does not double to {h}x{w}");
        let out = self.volume(Shape { h, w, ..s }, next.map(Pad::of).unwrap_or_default())?;
        self.copy((&x.buf, x.view()), (&out.buf, out.view()), [s.t, h, w], x.cs, 2)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ojas_diffusion::rel_l2;
    use ojas_diffusion::source::Source;
    use ojas_diffusion::unet::{Control, Heads, Input, UNet};
    use ojas_diffusion::vae::cpu::{Cpu, Tensor as HostTensor};
    use ojas_diffusion::vae::{Backend as _, ConvDef, NormDef};
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut uniform = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        (0..n).map(|_| (0..4).map(|_| uniform()).sum::<f32>() * 1.7).collect()
    }

    /// Every operator on the device against the host, at the widths of the published models.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn the_operators_match_the_host() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::with_unet(&mut gpu).unwrap();
        let mut worst = 0.0f64;
        let mut same = |what: String, got: &Tensor, want: &HostTensor| {
            assert_eq!(b.shape(got), Cpu.shape(want), "{what}");
            let e = rel_l2(&b.download(got).unwrap(), &Cpu.download(want).unwrap());
            eprintln!("{what}: rel-L2 {e:.2e}");
            assert!(e < 3e-3, "{what}: {e}");
            worst = worst.max(e);
        };
        let both = |shape: Shape, seed: u64| {
            // halves on both sides, so that only the operator differs
            let x: Vec<f32> = noise(shape.len(), seed).iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
            (b.upload(&x, shape).unwrap(), Cpu.upload(&x, shape).unwrap())
        };
        let lin = |n: usize, k: usize, seed: u64, bias: bool| LinDef {
            weight: Values::Float(noise(n * k, seed).iter().map(|v| v / (k as f32).sqrt()).collect()),
            bias: bias.then(|| noise(n, seed + 1)),
            n,
            k,
        };
        for (shape, c) in [(Shape::new(2, 40, 33, 320), 320), (Shape::new(2, 9, 7, 1280), 1280), (Shape::new(1, 16, 16, 2560), 2560), (Shape::new(3, 5, 6, 960), 960)] {
            let (x, hx) = both(shape, 1);
            let (e, he) = both(Shape { h: 1, w: 1, ..shape }, 2);
            let def = || NormDef::Group { weight: noise(c, 3), bias: noise(c, 4), groups: 32, eps: 1e-5 };
            let (n, hn) = (b.norm_def(def()).unwrap(), Cpu.norm_def(def()).unwrap());
            same(format!("group norm {shape:?}"), &b.image_norm(&x, None, &n, false, None).unwrap(), &Cpu.image_norm(&hx, None, &hn, false, None).unwrap());
            same(format!("group norm, shift, SiLU {shape:?}"), &b.image_norm(&x, Some(&e), &n, true, None).unwrap(), &Cpu.image_norm(&hx, Some(&he), &hn, true, None).unwrap());
            let (l, hl) = (b.layer_norm_def(noise(c, 5), noise(c, 6), 1e-5).unwrap(), Cpu.layer_norm_def(noise(c, 5), noise(c, 6), 1e-5).unwrap());
            same(format!("layer norm {shape:?}"), &b.layer_norm(&x, &l).unwrap(), &Cpu.layer_norm(&hx, &hl).unwrap());
            same(format!("concat {shape:?}"), &b.concat_channels(&x, &x).unwrap(), &Cpu.concat_channels(&hx, &hx).unwrap());
            let (up, hup) = (b.upsample_to(&x, 2 * shape.h - 1, 2 * shape.w, None).unwrap(), Cpu.upsample_to(&hx, 2 * shape.h - 1, 2 * shape.w, None).unwrap());
            same(format!("upsample {shape:?}"), &up, &hup);
        }
        // SD 1.5's eight heads at each level, and SDXL's heads of 64; short and long keys; pictures
        // on either side of the wide tile's threshold
        for (c, heads, context, h, w) in [(320, 8, 768, 11, 13), (640, 8, 768, 11, 13), (1280, 8, 768, 11, 13), (640, 10, 2048, 11, 13), (1280, 20, 2048, 11, 13), (640, 10, 2048, 40, 33), (1280, 20, 2048, 32, 35), (320, 8, 768, 32, 35)] {
            let shape = Shape::new(2, h, w, c);
            let (x, hx) = both(shape, 7);
            for keys in [None, Some(77), Some(154)] {
                let from = keys.map_or(c, |_| context);
                let def = || AttnDef { q: lin(c, c, 8, false), k: lin(c, from, 9, false), v: lin(c, from, 10, false), out: lin(c, c, 11, true), heads };
                let (a, ha) = (b.attn_def(def()).unwrap(), Cpu.attn_def(def()).unwrap());
                let text = keys.map(|t| both(Shape::new(2, 1, t, context), 12));
                let (t, ht) = (text.as_ref().map(|t| &t.0), text.as_ref().map(|t| &t.1));
                same(format!("attention {c} in {heads} heads, {h}x{w}, keys {keys:?}"), &b.attend(&x, t, &a).unwrap(), &Cpu.attend(&hx, ht, &ha).unwrap());
            }
            let (u, d) = (lin(8 * c, c, 13, true), lin(c, 4 * c, 14, true));
            let (hu, hd) = (lin(8 * c, c, 13, true), lin(c, 4 * c, 14, true));
            let got = b.feed_forward(&x, &b.lin_def(u).unwrap(), &b.lin_def(d).unwrap()).unwrap();
            same(format!("feed forward {c}, {h}x{w}"), &got, &Cpu.feed_forward(&hx, &Cpu.lin_def(hu).unwrap(), &Cpu.lin_def(hd).unwrap()).unwrap());
        }
        for (cin, cout, stride, k, h, w) in [(4, 320, 1, 3, 21, 18), (320, 320, 2, 3, 21, 18), (960, 640, 1, 3, 21, 18), (1920, 1280, 1, 1, 21, 18), (320, 4, 1, 3, 21, 18), (320, 320, 1, 3, 64, 48), (960, 320, 1, 3, 40, 33), (2560, 1280, 1, 3, 32, 35), (1920, 640, 1, 1, 40, 33), (640, 640, 2, 3, 70, 66)] {
            let shape = Shape::new(2, h, w, cin);
            let (x, hx) = both(shape, 15);
            let def = || ConvDef { weight: noise(cout * cin * k * k, 16).iter().map(|v| v / ((cin * k * k) as f32).sqrt()).collect(), dims: [cout, cin, 1, k, k], bias: noise(cout, 17), stride, stride_t: 1, centred: true };
            let (c, hc) = (b.conv_def(def()).unwrap(), Cpu.conv_def(def()).unwrap());
            same(format!("conv {cin} to {cout}, stride {stride}, kernel {k}, {h}x{w}"), &b.conv(&x, &c, None).unwrap(), &Cpu.conv(&hx, &hc, None).unwrap());
        }
        eprintln!("worst {worst:.2e}");
    }

    /// The tiny networks of `tools/unet/reference.py` against the reference framework (`OJAS_UNET_REF`).
    #[test]
    #[ignore = "needs a CUDA device and the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn the_networks_match_the_reference() {
        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::with_unet(&mut gpu).unwrap();
        for (case, heads) in [("unet_sd15", Heads::Count(8)), ("unet_sdxl", Heads::Width(64))] {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let w = Source::under(Arc::new(SafeIndex::open_file(format!("{dir}/{case}.safetensors")).unwrap()), "model.diffusion_model.").unwrap();
            let net = UNet::load(&b, &w, Some(heads)).unwrap();
            for run in 0..2 {
                let f = |n: &str| r.f32(&format!("{run}.{n}")).unwrap();
                let shape = r.shape(&format!("{run}.latent")).unwrap();
                let (latent, steps, context, vector) = (f("latent"), f("steps"), f("context"), r.f32(&format!("{run}.vector")).ok());
                let got = net.predict(&b, &Input { latent: &latent, batch: shape[0], height: shape[2], width: shape[3], steps: &steps, context: &context, vector: vector.as_deref() }).unwrap();
                let e = rel_l2(&got, &f("out"));
                eprintln!("{case} {shape:?}: rel-L2 {e:.2e}");
                assert!(e < 3e-3, "{case}: {e}");

                // the same with what a ControlNet adds, in some places and not others
                let n = r.names().filter(|k| k.starts_with(&format!("{run}.ctl.res.")) || k.starts_with(&format!("{run}.ctl.in."))).count();
                if n > 0 {
                    let blocks = w.count("input_blocks");
                    let place = |k: String| r.f32(&k).ok();
                    let input: Vec<Option<Vec<f32>>> = (0..blocks).map(|i| place(format!("{run}.ctl.in.{i}"))).collect();
                    let output: Vec<Option<Vec<f32>>> = (0..blocks).map(|j| place(format!("{run}.ctl.res.{j}"))).collect();
                    let middle = place(format!("{run}.ctl.mid"));
                    let control = Control { input: input.iter().map(|v| v.as_deref()).collect(), middle: middle.as_deref(), output: output.iter().map(|v| v.as_deref()).collect() };
                    let got = net.predict_with(&b, &Input { latent: &latent, batch: shape[0], height: shape[2], width: shape[3], steps: &steps, context: &context, vector: vector.as_deref() }, Some(&control)).unwrap();
                    let moved = rel_l2(&got, &f("out"));
                    let e = rel_l2(&got, &f("ctl.out"));
                    eprintln!("{case} {shape:?} with control: rel-L2 {e:.2e} (the control moves the answer by {moved:.2})");
                    assert!(moved > 0.05 && e < 3e-3, "{case} with control: {e}");
                }
            }
        }
    }

    /// The small ControlNets of `tools/unet/reference.py` in both of their layouts against the reference implementation.
    #[test]
    #[ignore = "needs a CUDA device and the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn controlnets_match_the_published_module() {
        use ojas_diffusion::unet::control;

        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::with_unet(&mut gpu).unwrap();
        for (case, heads) in [("control_sd15", Heads::Count(8)), ("control_sdxl", Heads::Width(64))] {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let f = |n: &str| r.f32(n).unwrap();
            let shape = r.shape("latent").unwrap();
            let (latent, steps, context, vector, hint) = (f("latent"), f("steps"), f("context"), r.f32("vector").ok(), f("hint"));
            let input = Input { latent: &latent, batch: shape[0], height: shape[2], width: shape[3], steps: &steps, context: &context, vector: vector.as_deref() };
            for layout in ["", "_diffusers"] {
                let w = control::source(Arc::new(SafeIndex::open_file(format!("{dir}/{case}{layout}.safetensors")).unwrap())).unwrap();
                let net = UNet::load(&b, &w, Some(heads)).unwrap();
                assert!(net.is_control());
                let got = net.control_residuals(&b, &input, &hint).unwrap();
                assert_eq!(got.len(), r.names().filter(|n| n.starts_with("out.")).count());
                for (i, (values, sides)) in got.iter().enumerate() {
                    let want = f(&format!("out.{i}"));
                    assert_eq!(r.shape(&format!("out.{i}")).unwrap()[1..], sides[..], "{case}{layout} output {i}");
                    let e = rel_l2(values, &want);
                    assert!(e < 3e-3, "{case}{layout} output {i}: {e}");
                }
                let worst = got.iter().enumerate().map(|(i, (v, _))| rel_l2(v, &f(&format!("out.{i}")))).fold(0.0, f64::max);
                eprintln!("{case}{layout}: {} residuals, worst rel-L2 {worst:.2e}", got.len());
            }
        }
    }

    /// Residuals left on the device give the answer of the host's round trip, bit for bit, with strengths and sums.
    #[test]
    #[ignore = "needs a CUDA device and the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn device_residuals_equal_the_host_round_trip() {
        use ojas_diffusion::unet::{control, DeviceControl};

        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::with_unet(&mut gpu).unwrap();
        let r = SafeTensors::open(&format!("{dir}/control_sdxl.ref.safetensors")).unwrap();
        let f = |n: &str| r.f32(n).unwrap();
        let shape = r.shape("latent").unwrap();
        let (latent, steps, context, vector, hint) = (f("latent"), f("steps"), f("context"), r.f32("vector").ok(), f("hint"));
        let input = Input { latent: &latent, batch: shape[0], height: shape[2], width: shape[3], steps: &steps, context: &context, vector: vector.as_deref() };
        let w = control::source(Arc::new(SafeIndex::open_file(format!("{dir}/control_sdxl.safetensors")).unwrap())).unwrap();
        let ctl = UNet::load(&b, &w, Some(Heads::Width(64))).unwrap();
        let w = Source::under(Arc::new(SafeIndex::open_file(format!("{dir}/unet_sdxl.safetensors")).unwrap()), "model.diffusion_model.").unwrap();
        let net = UNet::load(&b, &w, Some(Heads::Width(64))).unwrap();
        let guide = ctl.control_guide(&b, input.batch, input.height, input.width, &hint).unwrap();
        let tensors = ctl.control_tensors(&b, &input, &guide).unwrap();
        let host = ctl.control_residuals(&b, &input, &hint).unwrap();
        assert_eq!(tensors.len(), host.len());
        let n = host.len();
        for (case, scale) in [("strength 1", 1.0f32), ("strength 0.6", 0.6)] {
            // the output blocks take the input blocks' residuals from the last; the middle block's is the last of all
            let scaled: Vec<Vec<f32>> = host.iter().map(|(v, _)| v.iter().map(|x| x * scale).collect()).collect();
            let control = Control { input: vec![], middle: Some(&scaled[n - 1][..]), output: scaled[..n - 1].iter().rev().map(|v| Some(&v[..])).collect() };
            let want = net.predict_with(&b, &input, Some(&control)).unwrap();
            let made: Vec<_> = tensors.iter().map(|t| if scale == 1.0 { None } else { Some(b.scale(t, scale).unwrap()) }).collect();
            let pick = |i: usize| made[i].as_ref().unwrap_or(&tensors[i]);
            let device = DeviceControl { input: vec![], middle: Some(pick(n - 1)), output: (0..n - 1).rev().map(|i| Some(pick(i))).collect() };
            let got = net.predict_device(&b, &input, &device).unwrap();
            let e = rel_l2(&got, &want);
            eprintln!("{case}: device against host round trip rel-L2 {e:.2e}, identical: {}", got == want);
            assert!(e < 1e-6, "{case}: {e}");
        }
        // a sum of two terms is one rounding, the host's two roundings differ by the last bit of f16 at most
        let both = b.sum_scaled(&[(&tensors[n - 1], 0.5), (&tensors[n - 1], 0.25)]).unwrap();
        let back = b.download(&both).unwrap();
        let once = b.download(&tensors[n - 1]).unwrap();
        let e = rel_l2(&back, &once.iter().map(|v| 0.75 * v).collect::<Vec<_>>());
        eprintln!("scale and add_scaled: rel-L2 {e:.2e}");
        assert!(e < 1e-3);
    }

    /// A LoRA put on, changed in strength and taken off a loaded network, against the host's.
    #[test]
    #[ignore = "needs a CUDA device and the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn adapters_come_and_go() {
        use ojas_diffusion::lora::LoraFile;
        use ojas_diffusion::source::{patches, Patches};
        use ojas_diffusion::unet::adapter_names;

        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        let file = Arc::new(SafeIndex::open_file(format!("{dir}/unet_sdxl.safetensors")).unwrap());
        let r = SafeTensors::open(&format!("{dir}/unet_sdxl.ref.safetensors")).unwrap();
        let open = || Source::under(file.clone(), "model.diffusion_model.").unwrap();
        let mut w = open();
        // the flat spelling of the reference library's names, latent-diffusion's, and a convolution
        let (mut tensors, rank) = (Vec::new(), 4);
        for (i, (name, layer)) in [
            ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q", "input_blocks.4.1.transformer_blocks.0.attn1.to_q"),
            ("lora_unet_mid_block_attentions_0_transformer_blocks_1_ff_net_2", "middle_block.1.transformer_blocks.1.ff.net.2"),
            ("lora_unet_output_blocks_3_1_transformer_blocks_0_attn2_to_k", "output_blocks.3.1.transformer_blocks.0.attn2.to_k"),
            ("lora_unet_input_blocks_1_0_in_layers_2", "input_blocks.1.0.in_layers.2"),
        ]
        .into_iter()
        .enumerate()
        {
            let s = w.shape(&format!("{layer}.weight")).unwrap();
            let inner: usize = s[1..].iter().product();
            let mut up = vec![s[0], rank];
            up.resize(s.len(), 1);
            let mut down = s.clone();
            down[0] = rank;
            tensors.push((format!("{name}.lora_up.weight"), up, noise(s[0] * rank, 30 + i as u64)));
            tensors.push((format!("{name}.lora_down.weight"), down, noise(rank * inner, 40 + i as u64).iter().map(|v| v / (inner as f32).sqrt()).collect()));
            tensors.push((format!("{name}.alpha"), vec![], vec![2.0]));
        }
        let path = std::env::temp_dir().join(format!("ojas-unet-lora-{}.safetensors", std::process::id()));
        ojas_formats::safetensors::write_f32(&path, &tensors).unwrap();
        let lora = LoraFile::open(&path);
        std::fs::remove_file(&path).unwrap();
        let layers = patches(&lora.unwrap(), &[adapter_names(&w)]).unwrap().remove(0);
        assert_eq!(layers.len(), 4);
        let at = |strength: f32| -> Patches { layers.iter().map(|(n, a)| (n.clone(), vec![(a.clone(), strength)])).collect() };

        let f = |n: &str| r.f32(&format!("0.{n}")).unwrap();
        let (latent, steps, context, vector, s) = (f("latent"), f("steps"), f("context"), f("vector"), r.shape("0.latent").unwrap());
        let input = Input { latent: &latent, batch: s[0], height: s[2], width: s[3], steps: &steps, context: &context, vector: Some(&vector) };
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::with_unet(&mut gpu).unwrap();
        let mut net = UNet::load(&b, &w, None).unwrap();
        let plain = net.predict(&b, &input).unwrap();
        for strength in [1.0, -0.5] {
            let changed = w.set_adapters(at(strength)).unwrap();
            assert_eq!(net.reload(&b, &w, &changed).unwrap(), 4);
            let mut host = open();
            host.set_adapters(at(strength)).unwrap();
            let want = UNet::load(&Cpu, &host, None).unwrap().predict(&Cpu, &input).unwrap();
            let (e, moved) = (rel_l2(&net.predict(&b, &input).unwrap(), &want), rel_l2(&plain, &want));
            eprintln!("strength {strength}: rel-L2 {e:.2e}, the LoRA moves the output by {moved:.2e}");
            assert!(e < 3e-3 && moved > 0.05);
        }
        assert!(w.set_adapters(at(-0.5)).unwrap().is_empty(), "the same adapters change nothing");
        let changed = w.set_adapters(Patches::new()).unwrap();
        net.reload(&b, &w, &changed).unwrap();
        assert!(net.predict(&b, &input).unwrap() == plain, "the plain network is back");
    }

    /// The wide tile gives what the narrow one does, for sources made one after another as
    /// `CudaVae::gemm` makes them.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn the_tiles_agree() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let mut b = CudaVae::with_unet(&mut gpu).unwrap();
        for (n, cin, taps, m) in [(640, 640, 9, 2310), (320, 320, 9, 8192), (640, 640, 9, 8192), (256, 256, 9, 8192), (640, 960, 9, 8192), (1280, 1280, 9, 2048), (640, 640, 1, 8192), (320, 640, 1, 8192), (1280, 1280, 1, 2048), (2560, 640, 1, 8192), (5120, 640, 1, 8192), (640, 2560, 1, 8192)] {
            let k = taps * cin;
            let x = noise((m + taps) * cin, 1);
            let w: Vec<f32> = noise(n * k, 2).iter().map(|v| v / (k as f32).sqrt()).collect();
            let i32s = |v: Vec<i32>| b.gpu().upload_bytes(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            let (x, w) = (b.gpu().upload_bytes(&f16_bytes(&x)).unwrap(), b.gpu().upload_bytes(&f16_bytes(&w)).unwrap());
            // an output's taps are the rows from its own on
            let xoff = i32s((0..m as i32).map(|p| p * cin as i32).collect());
            let yoff = i32s((0..m as i32).map(|p| p * n as i32).collect());
            let toff = i32s((0..128).map(|t| if t < taps as i32 { t * cin as i32 } else { 0 }).collect());
            let y = b.gpu().alloc_uninit(m * n / 2).unwrap();
            let mut run = |tile: Tile| -> Vec<f32> {
                b.tile = tile;
                b.gemm(&Gemm { x: (&x, 0), w: &w, y: &y, xoff: &xoff, yoff: &yoff, toff: &toff, bias: None, m, n, k, opix: m, iimg: 0, oimg: 0, cin, taps }).unwrap();
                let mut bytes = vec![0u8; m * n * 2];
                b.gpu().read_bytes(&y, 0, &mut bytes).unwrap();
                bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
            };
            let want = run(Tile::Narrow);
            let (wide, half) = (rel_l2(&run(Tile::Wide), &want), rel_l2(&run(Tile::Half), &want));
            eprintln!("{m} rows of {taps} x {cin} to {n}: sums in f32 {wide:.2e}, in f16 {half:.2e}");
            assert!(wide < 5e-4 && half < 3e-3);
            assert!(half > 0.0, "the same kernel ran twice");
        }
    }

    /// Sums whose first half alone passes f16's range: not finite there, right after the retry.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_sum_past_f16_runs_again_in_f32() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let mut b = CudaVae::with_unet(&mut gpu).unwrap();
        let (m, n, k) = (2048, 128, 256);
        // 96 inputs of +1000, 96 of -1000, the rest 1: the sum is 64
        let row = |i: usize| match i { 0..96 => 1000.0, 96..192 => -1000.0, _ => 1.0 };
        let x = b.gpu().upload_bytes(&f16_bytes(&(0..m * k).map(|i| row(i % k)).collect::<Vec<_>>())).unwrap();
        let w = b.gpu().upload_bytes(&f16_bytes(&vec![1.0; n * k])).unwrap();
        let zero = b.gpu().upload_bytes(&[0u8; 256]).unwrap();
        let run = |b: &CudaVae| -> Result<Vec<f32>> {
            let y = b.gpu().alloc_uninit(m * n / 2)?;
            b.gemm(&Gemm { x: (&x, 0), w: &w, y: &y, xoff: &zero, yoff: &zero, toff: &zero, bias: None, m, n, k, opix: 1, iimg: k, oimg: n, cin: k, taps: 1 })?;
            let mut bytes = vec![0u8; m * n * 2];
            b.gpu().read_bytes(&y, 0, &mut bytes)?;
            Ok(bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
        };
        b.tile = Tile::Half;
        assert!(run(&b).unwrap().iter().any(|v| !v.is_finite()), "nothing passed f16's range, so the test shows nothing");
        assert!(b.finite(run).unwrap().iter().all(|&v| v == 64.0));
        assert_eq!(b.tile, Tile::Wide);
    }

    /// (name, cin, cout, kernel, stride, input side, times per evaluation) of SD 1.5's UNet convolutions at 64x64 latents.
    fn conv_layers() -> Vec<(&'static str, usize, usize, usize, usize, usize, usize)> {
        vec![
            ("in", 8, 320, 3, 1, 64, 1),
            ("3x3 320@64", 320, 320, 3, 1, 64, 8),
            ("down 320", 320, 320, 3, 2, 64, 1),
            ("320->640@32", 320, 640, 3, 1, 32, 1),
            ("640@32", 640, 640, 3, 1, 32, 8),
            ("down 640", 640, 640, 3, 2, 32, 1),
            ("640->1280@16", 640, 1280, 3, 1, 16, 1),
            ("1280@16", 1280, 1280, 3, 1, 16, 8),
            ("down 1280", 1280, 1280, 3, 2, 16, 1),
            ("1280@8", 1280, 1280, 3, 1, 8, 9),
            ("2560->1280@8", 2560, 1280, 3, 1, 8, 3),
            ("up 1280@16", 1280, 1280, 3, 1, 16, 1),
            ("2560->1280@16", 2560, 1280, 3, 1, 16, 2),
            ("1920->1280@16", 1920, 1280, 3, 1, 16, 1),
            ("up 1280@32", 1280, 1280, 3, 1, 32, 1),
            ("1920->640@32", 1920, 640, 3, 1, 32, 1),
            ("1280->640@32", 1280, 640, 3, 1, 32, 1),
            ("960->640@32", 960, 640, 3, 1, 32, 1),
            ("up 640@64", 640, 640, 3, 1, 64, 1),
            ("960->320@64", 960, 320, 3, 1, 64, 1),
            ("640->320@64", 640, 320, 3, 1, 64, 2),
            ("1x1 2560->1280@8", 2560, 1280, 1, 1, 8, 3),
            ("1x1 1920->1280@16", 1920, 1280, 1, 1, 16, 1),
            ("1x1 1280->640@32", 1280, 640, 1, 1, 32, 1),
            ("1x1 960->640@32", 960, 640, 1, 1, 32, 1),
            ("1x1 960->320@64", 960, 320, 1, 1, 64, 1),
            ("1x1 640->320@64", 640, 320, 1, 1, 64, 2),
            ("1x1 320->320@64", 320, 320, 1, 1, 64, 4),
            ("1x1 640@32", 640, 640, 1, 1, 32, 4),
            ("1x1 1280@16", 1280, 1280, 1, 1, 16, 4),
            ("SDXL 640@128", 640, 640, 3, 1, 128, 1),
            ("SDXL 1280@64", 1280, 1280, 3, 1, 64, 1),
            ("SDXL 1920->640@64", 1920, 640, 3, 1, 64, 1),
        ]
    }

    /// Every convolution shape of SD 1.5's UNet at batch 2 (and SDXL's widest): milliseconds and TFLOPS.
    #[test]
    #[ignore = "needs a CUDA device; prints times"]
    fn conv_cost() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::with_unet(&mut gpu).unwrap();
        let shapes = conv_layers();
        let (mut total_ms, mut total_flop) = (0.0, 0.0);
        for (name, cin, cout, k, stride, h, count) in shapes {
            let pad = k / 2;
            let def = || ConvDef { weight: noise(cout * cin * k * k, 16).iter().map(|v| v / ((cin * k * k) as f32).sqrt()).collect(), dims: [cout, cin, 1, k, k], bias: noise(cout, 17), stride, stride_t: 1, centred: true };
            let c = b.conv_def(def()).unwrap();
            let x = b.upload(&noise(2 * h * h * cin, 1), Shape::new(2, h, h, cin)).unwrap();
            let mut runs: Vec<f64> = (0..7).map(|_| {
                let start = std::time::Instant::now();
                for _ in 0..10 { b.conv(&x, &c, None).unwrap(); }
                let y = b.conv(&x, &c, None).unwrap();
                b.gpu().read_bytes(&y.buf, 0, &mut [0u8; 4]).unwrap();
                start.elapsed().as_secs_f64() * 1000.0 / 11.0
            }).collect();
            runs.sort_by(f64::total_cmp);
            let ms = runs[3];
            let oh = (h + 2 * pad - k) / stride + 1;
            let flop = 2.0 * (2 * oh * oh) as f64 * cout as f64 * (cin * k * k) as f64;
            eprintln!("{name:>14} {cin:>4} -> {cout:>4} k{k} s{stride} @{h:>2}  m={:>5}: {ms:.3} ms  {:.1} TFLOPS  x{count}", 2 * oh * oh, flop / ms / 1e9);
            total_ms += ms * count as f64;
            total_flop += flop * count as f64;
        }
        eprintln!("sum {total_ms:.2} ms, {:.1} TFLOPS", total_flop / total_ms / 1e9);
    }

    /// Every `cnn_cv` tile and split of K, on convolutions of the UNet and autoencoder shapes (3 x 3 and 1 x 1, strides 1
    /// and 2, one and two images, 8 x 8 to 64 x 64, 4 to 2560 channels), against the host's convolution and against the
    /// older tiles: the f32-sum tiles to 5e-4 of the host, the f16-sum ones to 1.2e-3 (the older f16-sum tile gives up to 1.3e-3 on its own shapes, and its bar is 3e-3).
    #[test]
    #[ignore = "needs a CUDA device"]
    fn the_conv_tiles_agree() {
        use crate::vae::CV_FORCE;
        let mut gpu = CudaGpu::new(0).unwrap();
        let mut b = CudaVae::with_unet(&mut gpu).unwrap();
        let mut checked = 0;
        // (cin, cout, kernel, stride, side, images)
        for (cin, cout, k, stride, h, n) in [
            (4, 320, 3, 1, 64, 1), (8, 320, 3, 1, 64, 2), (320, 320, 3, 1, 64, 1), (320, 320, 3, 2, 64, 2), (320, 640, 3, 1, 32, 2),
            (640, 640, 3, 1, 32, 1), (640, 640, 3, 2, 32, 2), (1280, 1280, 3, 1, 16, 2), (1280, 1280, 3, 2, 16, 1), (1280, 1280, 3, 1, 8, 1),
            (2560, 1280, 3, 1, 8, 2), (1920, 640, 3, 1, 32, 1), (960, 320, 3, 1, 64, 1), (640, 8, 3, 1, 24, 2), (128, 3, 3, 1, 40, 1),
            (2560, 1280, 1, 1, 8, 2), (960, 320, 1, 1, 64, 2), (320, 320, 1, 1, 64, 1), (1280, 640, 1, 1, 32, 2), (640, 4, 1, 1, 16, 2),
        ] {
            let def = || ConvDef { weight: noise(cout * cin * k * k, 16).iter().map(|v| v / ((cin * k * k) as f32).sqrt()).collect(), dims: [cout, cin, 1, k, k], bias: noise(cout, 17), stride, stride_t: 1, centred: true };
            let shape = Shape::new(n, h, h, cin);
            let x: Vec<f32> = noise(shape.len(), 1).iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
            let (c, hc) = (b.conv_def(def()).unwrap(), Cpu.conv_def(def()).unwrap());
            let want = Cpu.download(&Cpu.conv(&Cpu.upload(&x, shape).unwrap(), &hc, None).unwrap()).unwrap();
            let dx = b.upload(&x, shape).unwrap();
            let mut tiles: Vec<Option<Option<(u16, u16, u16, u16)>>> = vec![None, Some(None)];
            for (bm, bn, st) in crate::kernels::cnn::CV_TILES {
                for sp in [1u16, 3, 8] {
                    if usize::from(sp) * 32 <= cin * k * k { tiles.push(Some(Some((bm, bn, st, sp)))); }
                }
            }
            for sums in [Tile::Wide, Tile::Half] {
                b.tile = sums;
                CV_FORCE.with(|f| f.set(Some(None)));
                let old = rel_l2(&b.download(&b.conv(&dx, &c, None).unwrap()).unwrap(), &want);
                for t in &tiles {
                    CV_FORCE.with(|f| f.set(*t));
                    let got = rel_l2(&b.download(&b.conv(&dx, &c, None).unwrap()).unwrap(), &want);
                    let bar = if sums == Tile::Wide { 5e-4 } else if matches!(t, Some(Some(_))) { 1.2e-3 } else { 3e-3 };
                    assert!(got < bar, "{cin} to {cout} k{k} s{stride} @{h} x{n} {sums:?} {t:?}: {got:.2e}, older tile {old:.2e}");
                    checked += 1;
                }
                eprintln!("{cin} to {cout} k{k} s{stride} @{h} x{n} {sums:?}: older tile {old:.2e} from the host");
            }
        }
        CV_FORCE.with(|f| f.set(None));
        eprintln!("{checked} runs");
    }

    /// Every tile of `cnn_cv` and each split of K on every convolution of `conv_layers`, against the
    /// tile the rule picks: milliseconds. Prints the best per layer.
    #[test]
    #[ignore = "needs a CUDA device; prints times"]
    fn conv_sweep() {
        use crate::vae::CV_FORCE;
        let mut gpu = CudaGpu::new(0).unwrap();
        let mut b = CudaVae::with_unet(&mut gpu).unwrap();
        if let Ok(t) = std::env::var("SWEEP_TILE") {
            b.tile = Tile::asked("SWEEP_TILE", Tile::Half).unwrap_or(Tile::Half);
            let _ = t;
        }
        let only = std::env::var("SWEEP_ONLY").ok();
        for (name, cin, cout, k, stride, h, _count) in conv_layers() {
            if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
                continue;
            }
            let pad = k / 2;
            let def = || ConvDef { weight: noise(cout * cin * k * k, 16).iter().map(|v| v / ((cin * k * k) as f32).sqrt()).collect(), dims: [cout, cin, 1, k, k], bias: noise(cout, 17), stride, stride_t: 1, centred: true };
            let c = b.conv_def(def()).unwrap();
            let x = b.upload(&noise(2 * h * h * cin, 1), Shape::new(2, h, h, cin)).unwrap();
            let oh = (h + 2 * pad - k) / stride + 1;
            let flop = 2.0 * (2 * oh * oh) as f64 * cout as f64 * (cin * k * k) as f64;
            let mut time = |force: Option<Option<(u16, u16, u16, u16)>>| -> f64 {
                CV_FORCE.with(|f| f.set(force));
                let mut runs: Vec<f64> = (0..5).map(|_| {
                    let start = std::time::Instant::now();
                    for _ in 0..10 { b.conv(&x, &c, None).unwrap(); }
                    let y = b.conv(&x, &c, None).unwrap();
                    b.gpu().read_bytes(&y.buf, 0, &mut [0u8; 4]).unwrap();
                    start.elapsed().as_secs_f64() * 1000.0 / 11.0
                }).collect();
                runs.sort_by(f64::total_cmp);
                runs[2]
            };
            let old = time(Some(None));
            let rule = time(None);
            let mut best = (f64::MAX, (0, 0, 0, 0));
            let kk = cin * k * k;
            for (bm, bn, st) in crate::kernels::cnn::CV_TILES {
                for sp in [1u16, 2, 3, 4, 6, 8, 12, 16] {
                    if usize::from(sp) * 32 > kk { continue; }
                    let t = time(Some(Some((bm, bn, st, sp))));
                    eprintln!("CSV,{name},{},{cout},{kk},{bm},{bn},{st},{sp},{t:.4},{old:.4}", 2 * oh * oh);
                    if t < best.0 { best = (t, (bm, bn, st, sp)); }
                }
            }
            eprintln!("{name:>18} m={:>5}: old {old:.3} ({:.0} TF)  rule {rule:.3}  best {:.3} ms ({:.0} TF) {:?}", 2 * oh * oh, flop / old / 1e9, best.0, flop / best.0 / 1e9, best.1);
        }
        CV_FORCE.with(|f| f.set(None));
    }

    /// Milliseconds of each tile over the rows a picture's levels have, for `WIDE_PIXELS`.
    #[test]
    #[ignore = "needs a CUDA device; prints times"]
    fn tile_cost() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let mut b = CudaVae::with_unet(&mut gpu).unwrap();
        for (n, k) in [(1280, 1280), (5120, 1280), (1280, 5120), (640, 640)] {
            let w = b.gpu().upload_bytes(&f16_bytes(&noise(n * k, 2))).unwrap();
            for m in [512, 600, 800, 1024, 1152, 1536, 1976, 2048, 4096] {
                let x = b.gpu().upload_bytes(&f16_bytes(&noise(m * k, 1))).unwrap();
                let y = b.gpu().alloc_uninit(m * n / 2).unwrap();
                let zero = b.gpu().upload_bytes(&[0u8; 256]).unwrap();
                let mut time = |tile: Tile| {
                    b.tile = tile;
                    let mut runs: Vec<f64> = (0..9).map(|_| {
                        let start = std::time::Instant::now();
                        for _ in 0..20 {
                            b.gemm(&Gemm { x: (&x, 0), w: &w, y: &y, xoff: &zero, yoff: &zero, toff: &zero, bias: None, m, n, k, opix: 1, iimg: k, oimg: n, cin: k, taps: 1 }).unwrap();
                        }
                        b.gpu().read_bytes(&y, 0, &mut [0u8; 4]).unwrap();
                        start.elapsed().as_secs_f64() * 50.0
                    }).collect();
                    runs.sort_by(f64::total_cmp);
                    runs[4]
                };
                let (narrow, half) = (time(Tile::Narrow), time(Tile::Half));
                eprintln!("{m} rows of {k} to {n}: narrow {narrow:.3} ms, wide in f16 {half:.3} ms");
            }
        }
    }
}
