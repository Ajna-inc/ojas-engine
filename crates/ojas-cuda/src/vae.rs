//! The autoencoders on CUDA: `ojas_diffusion::vae`'s networks over f16 volumes.
//!
//! A convolution of any of the shapes (2-D, causal 3-D, strided) is one implicit GEMM with f32
//! sums: the `cnn` family's kernels take, for every output pixel, the offset of its patch and,
//! for every tap, the offset from there, so a 3-D tap is one more offset. Normalisations,
//! upsampling and the rest write straight into the padded layout the next convolution reads.
//! Attention is two such GEMMs around a softmax, a run of query rows at a time.

use std::cell::RefCell;
use std::collections::HashMap;

use anyhow::{ensure, Context, Result};
use ojas_diffusion::vae::{Backend, ConvDef, NormDef, Shape};

use crate::kernels::cnn;
use crate::qwen35::{blocks, f32_bytes};
use crate::{CuBuf, CuPipeline, CudaGpu};

/// Query rows an attention scores at a time.
const QUERY_ROWS: usize = 1024;
/// Pixels a block of `vae_sums` adds up.
const SUM_PIXELS: usize = 4096;
/// Output pixels from which the 256 x 128 tile is used: faster from two blocks of them on.
const WIDE_PIXELS: usize = 512;

thread_local! {
    /// A tile (or none) the tests make every product use.
    pub(crate) static CV_FORCE: std::cell::Cell<Option<Option<(u16, u16, u16, u16)>>> = const { std::cell::Cell::new(None) };
}

/// What the `cnn_cv` tiles cost, fitted to the times of every tile and split on the UNet's convolutions
/// (3090 Ti, 84 multiprocessors; `unet::tests::conv_sweep` makes the table): `(bm, bn, stages, blocks a
/// multiprocessor holds, rate with sums in f16, rate with sums in f32)`, the rates in Mflop per microsecond
/// of a multiprocessor with every warp it needs.
const CV_COST: [(u16, u16, u16, usize, f64, f64); 9] = [
    (64, 64, 3, 4, 1.483, 1.409),
    (64, 64, 4, 3, 1.701, 1.484),
    (64, 128, 3, 2, 1.802, 1.450),
    (64, 128, 4, 2, 1.832, 1.432),
    (128, 64, 3, 2, 1.745, 1.447),
    (128, 64, 4, 2, 1.762, 1.437),
    (128, 128, 3, 1, 1.850, 1.318),
    (128, 128, 4, 1, 1.889, 1.316),
    (256, 64, 3, 1, 1.775, 1.315),
];
const SMS: usize = 84;

/// The `cnn_cv` tile `(bm, bn, stages, parts of K)` for a product of `m` rows, `n` columns and `k`
/// inputs, or none where the older tiles do as well: the cheapest of the tiles and splits by the
/// cost fitted above, against the 256 x 128 tile's, which fills the card (125 TFLOPS with sums in f16) when
/// there are blocks enough and none to spare.
fn cv_rule(m: usize, n: usize, k: usize, half: bool) -> Option<(u16, u16, u16, u16)> {
    let (cost, tile) = cv_search(m, n, k, half, &[])?;
    let c0 = if half { 9.468 } else { 9.203 };
    // the 256 x 128 tile, where this product has the shape for it
    if m >= WIDE_PIXELS && n >= 128 && n % 8 == 0 {
        let blocks = m.div_ceil(256) * n.div_ceil(128);
        let flops = 2.0 * 256.0 * 128.0 * k as f64 / 1e6;
        let old = blocks.div_ceil(SMS) as f64 * flops * if half { 0.68 } else { 1.07 } + c0;
        if old <= cost {
            return None;
        }
    }
    Some(tile)
}

/// The cheapest `cnn_cv` tile and split of K by the fitted cost, and that cost in microseconds. Only the tiles
/// in `whole` are looked at, when it is not empty.
pub(crate) fn cv_search(m: usize, n: usize, k: usize, half: bool, whole: &[(u16, u16, u16)]) -> Option<(f64, (u16, u16, u16, u16))> {
    // the older tiles keep what is thin: a few channels, a short K
    if n < 64 || k < 128 {
        return None;
    }
    let (w0, c0, c2) = if half { (4.356, 9.468, 2.126) } else { (5.077, 9.203, 2.033) };
    let mut best: Option<(f64, (u16, u16, u16, u16))> = None;
    for (bm, bn, stages, capacity, rate_half, rate_f32) in CV_COST {
        let rate = if half { rate_half } else { rate_f32 };
        let threads = usize::from(bm / 32 * (bn / 64) * 32);
        let blocks = m.div_ceil(usize::from(bm)) * n.div_ceil(usize::from(bn));
        for parts in [1usize, 2, 3, 4, 6, 8, 12, 16] {
            if parts > 1 && (n % 8 != 0 || parts * 128 > k) {
                continue;
            }
            if !whole.is_empty() && !whole.contains(&(bm, bn, stages)) {
                continue;
            }
            let all = blocks * parts;
            let per_sm = all.div_ceil(SMS);
            let held = capacity.min(per_sm);
            let rounds = per_sm.div_ceil(held);
            let warps = (held * threads / 32) as f64;
            let flops = 2.0 * f64::from(bm) * f64::from(bn) * (k as f64 / parts as f64) / 1e6;
            let split = if parts > 1 { c2 * (m * n * 4 * parts) as f64 / 1e6 } else { 0.0 };
            let cost = (rounds * held) as f64 * flops / (rate * warps / (warps + w0)) + c0 + split;
            if best.is_none_or(|(c, _)| cost < c) {
                best = Some((cost, (bm, bn, stages, parts as u16)));
            }
        }
    }
    best
}

/// Zero borders around a volume.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Pad {
    pub(crate) front: usize,
    pub(crate) top: usize,
    pub(crate) left: usize,
    pub(crate) bottom: usize,
    pub(crate) right: usize,
}

impl Pad {
    /// What `conv` reads past its input.
    pub(crate) fn of(conv: &Conv) -> Pad {
        let front = if conv.stride_t == 1 { conv.kernel[0] - 1 } else { 0 };
        let (before, after) = conv.border;
        Pad { front, top: before, left: before, bottom: after, right: after }
    }

    fn covers(&self, o: &Pad) -> bool {
        self.front >= o.front && self.top >= o.top && self.left >= o.left && self.bottom >= o.bottom && self.right >= o.right
    }
}

pub struct Tensor {
    pub(crate) buf: CuBuf,
    pub(crate) shape: Shape,
    /// channels stored to a pixel: a multiple of 8
    pub(crate) cs: usize,
    pad: Pad,
}

/// Offset of pixel (0, 0, 0) and the steps of a frame, a row and a pixel, in elements.
#[derive(Debug, Clone, Copy)]
pub(crate) struct View {
    pub(crate) base: usize,
    pub(crate) t: usize,
    pub(crate) y: usize,
    pub(crate) x: usize,
}

impl View {
    pub(crate) fn consts(&self) -> [u32; 4] {
        [self.base, self.t, self.y, self.x].map(|v| v as u32)
    }
}

impl Tensor {
    pub(crate) fn view(&self) -> View {
        let x = self.cs;
        let y = (self.shape.w + self.pad.left + self.pad.right) * x;
        let t = (self.shape.h + self.pad.top + self.pad.bottom) * y;
        View { base: self.pad.front * t + self.pad.top * y + self.pad.left * x, t, y, x }
    }

    pub(crate) fn pixels(&self) -> usize {
        self.shape.t * self.shape.h * self.shape.w
    }

    /// Nothing between the pixels and no channels beside the shape's.
    pub(crate) fn packed(&self) -> bool {
        let v = self.view();
        self.cs == self.shape.c && v.base == 0 && v.y == self.shape.w * v.x && v.t == self.shape.h * v.y
    }
}

pub struct Conv {
    /// `[n][kpad]`, a row's values in tap-major order
    pub(crate) w: CuBuf,
    pub(crate) bias: CuBuf,
    pub(crate) cout: usize,
    /// input channels as stored, the file's padded with zero weights
    pub(crate) cin: usize,
    kernel: [usize; 3],
    stride: usize,
    stride_t: usize,
    /// zeros before and after along a side
    border: (usize, usize),
}

pub enum Norm {
    Group { w: CuBuf, b: CuBuf, groups: usize, eps: f32, c: usize },
    Rms { w: CuBuf, c: usize },
}

/// Which implicit GEMM the large products run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tile {
    /// 128 x 128, sums in f32
    Narrow,
    /// 256 x 128, sums in f32
    Wide,
    /// 256 x 128, sums of 128 inputs in f16 and then of those: the tensor cores' full rate
    Half,
}

impl Tile {
    /// `narrow`, `f32` (wide, sums in f32) or `half` as the variable says, else `usual`.
    pub(crate) fn asked(variable: &str, usual: Tile) -> Result<Tile> {
        Ok(match std::env::var(variable).as_deref() {
            Err(_) => usual,
            Ok("narrow") => Tile::Narrow,
            Ok("f32") => Tile::Wide,
            Ok("half") => Tile::Half,
            Ok(v) => anyhow::bail!("{variable}={v} is none of half, f32 and narrow"),
        })
    }
}

/// The device side of the autoencoders.
pub struct CudaVae<'a> {
    gpu: &'a CudaGpu,
    /// the 256 x 128 tile compiled for a conv's numbers: `[n, k, taps, cin, bias, f16 sums]`
    /// (none where it cannot be compiled: the 128-row tile then runs)
    wide: RefCell<HashMap<[usize; 6], Option<CuPipeline>>>,
    pub(crate) tile: Tile,
    pub(crate) profile: crate::KernelProfile,
}

/// One implicit GEMM: `y[p][n] = x[taps of p] . w[n] + bias`.
pub(crate) struct Gemm<'a> {
    pub(crate) x: (&'a CuBuf, u64),
    pub(crate) w: &'a CuBuf,
    pub(crate) y: &'a CuBuf,
    pub(crate) xoff: &'a CuBuf,
    pub(crate) yoff: &'a CuBuf,
    pub(crate) toff: &'a CuBuf,
    pub(crate) bias: Option<&'a CuBuf>,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// rows to an image and the distance of two images: a dense matrix is images of one row
    pub(crate) opix: usize,
    pub(crate) iimg: usize,
    pub(crate) oimg: usize,
    pub(crate) cin: usize,
    pub(crate) taps: usize,
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect()
}

impl<'a> CudaVae<'a> {
    pub fn new(gpu: &'a mut CudaGpu) -> Result<Self> {
        gpu.ensure_families(&["cnn", "vae"])?;
        // not yet measured on the wide tile with every family's released weights
        Self::shared(gpu, Tile::asked("OJAS_VAE_SUMS", Tile::Narrow)?)
    }

    /// Over a device others use too, whose families `cnn` and `vae` are compiled.
    pub(crate) fn shared(gpu: &'a CudaGpu, tile: Tile) -> Result<Self> {
        // chunks of a clip allocate the same sizes again and again
        gpu.keep_pool_memory()?;
        Ok(CudaVae { gpu, wide: Default::default(), tile, profile: crate::KernelProfile::from_env() })
    }

    /// Sums of 128 inputs in f16 on the tensor cores' full rate, unless `OJAS_VAE_SUMS` chose a tile. Released Wan clips
    /// differ from the f32-sum tile by 61 dB (PSNR) and decode in half the time (49 frames of 640 x 640: 7.3 s to 3.9 s).
    pub fn prefer_half_sums(&mut self) {
        if std::env::var_os("OJAS_VAE_SUMS").is_none() {
            self.tile = Tile::Half;
        }
    }

    pub fn gpu(&self) -> &CudaGpu {
        self.gpu
    }

    pub(crate) fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: u32) -> Result<()> {
        self.k3(name, bufs, consts, [grid, 1, 1])
    }

    /// [`Self::k`] over a grid of three dimensions.
    pub(crate) fn k3(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3]) -> Result<()> {
        let launch = || self.gpu.dispatch_dyn_shared(name, bufs, consts, grid, [256, 1, 1], 0);
        self.profile.span(self.gpu, name, launch).with_context(|| format!("launching {name}"))
    }

    /// The offset tables of a dense product, whose rows need none.
    pub(crate) fn zero_offsets(&self) -> Result<CuBuf> {
        self.gpu.alloc_bytes(256)
    }

    /// `elements` of f16, not initialised.
    fn scratch(&self, elements: usize) -> Result<CuBuf> {
        self.gpu.alloc_uninit(elements.div_ceil(2))
    }

    /// A volume for a kernel to fill: borders and channels past `shape.c` are zero.
    pub(crate) fn volume(&self, shape: Shape, pad: Pad) -> Result<Tensor> {
        let cs = shape.c.div_ceil(8) * 8;
        let len = (shape.t + pad.front) * (shape.h + pad.top + pad.bottom) * (shape.w + pad.left + pad.right) * cs;
        ensure!(len <= i32::MAX as usize, "a volume of {len} values cannot be indexed");
        let bordered = cs != shape.c || pad.front + pad.top + pad.left + pad.bottom + pad.right > 0;
        let buf = if bordered { self.gpu.alloc_bytes(len * 2)? } else { self.scratch(len)? };
        Ok(Tensor { buf, shape, cs, pad })
    }

    /// `[t][h][w]` pixels of `cs` channels of `x` at `from` into `y` at `to`, rows and
    /// columns read `fs` times.
    pub(crate) fn copy(&self, (x, from): (&CuBuf, View), (y, to): (&CuBuf, View), [t, h, w]: [usize; 3], cs: usize, fs: usize) -> Result<()> {
        let cv = cs / 8;
        let total = t * h * w * cv;
        let mut consts = vec![total as u32, h as u32, w as u32, cv as u32, fs as u32];
        consts.extend(from.consts().into_iter().chain(to.consts()));
        self.k("vae_copy", &[(x, 0), (y, 0)], &consts, blocks(total, 256))
    }

    /// `x` copied into a volume with `pad` around it.
    fn padded(&self, x: &Tensor, pad: Pad) -> Result<Tensor> {
        let y = self.volume(x.shape, pad)?;
        self.copy((&x.buf, x.view()), (&y.buf, y.view()), [x.shape.t, x.shape.h, x.shape.w], x.cs, 1)?;
        Ok(y)
    }

    pub(crate) fn gemm(&self, g: &Gemm) -> Result<()> {
        let what = match (g.taps, g.opix) {
            (1, 1) => "a matrix",
            (1, _) => "a 1 x 1 convolution",
            _ => "a convolution",
        };
        self.profile.span(self.gpu, what, || self.gemm_launch(g))
    }

    fn gemm_launch(&self, g: &Gemm) -> Result<()> {
        let kpad = g.k.div_ceil(32) * 32;
        let has_bias = g.bias.is_some();
        let consts = [g.m, g.n, g.k, kpad, g.opix, g.iimg, g.oimg, g.cin, g.taps, 0, usize::from(has_bias)].map(|c| c as u32);
        let bias = g.bias.unwrap_or(g.w);
        let bufs = [g.x, (g.w, 0), (g.y, 0), (g.xoff, 0), (g.yoff, 0), (g.toff, 0), (bias, 0)];
        if let Some((bm, bn, stages, splits)) = self.cv_plan(g) {
            return self.cv_launch(g, &bufs, &consts, (bm, bn, stages, splits));
        }
        if self.tile != Tile::Narrow && g.m >= WIDE_PIXELS && g.n >= 128 && g.n % 8 == 0 && g.k >= 128 {
            let key = [g.n, g.k, g.taps, g.cin, usize::from(has_bias), usize::from(self.tile == Tile::Half)];
            let entry = cnn::igemm_entry(256, 128, 32, 3, 4);
            let cached = self.wide.borrow().get(&key).cloned();
            let f = match cached {
                Some(f) => f,
                None => {
                    let kind = cnn::SpecKind::Igemm { bm: 256, bn: 128, stages: 3, bk: 32, mw: 4, acc16: self.tile == Tile::Half };
                    let fixed = [("N", g.n), ("K", g.k), ("kpad", kpad), ("cin", g.cin), ("ntaps", g.taps), ("act", 0), ("has_bias", usize::from(has_bias))].map(|(n, v)| (n, v as u32));
                    let source = format!("{}{}", if self.tile == Tile::Half { "#define OJAS_TN_BLOCKS 1\n" } else { "" }, cnn::spec_source(kind, &fixed));
                    let f = match self.gpu.kept_pipeline(&source, &entry) {
                        Err(e) if crate::kernel_cache::is_missing(&e) => None,
                        made => Some(made?),
                    };
                    self.wide.borrow_mut().insert(key, f.clone());
                    f
                }
            };
            if let Some(f) = f {
                // 3 stages of 256 + 128 rows of 32 halves
                return self.gpu.dispatch_pipeline(&f, &bufs, &consts, cnn::igemm_grid(g.m, g.n, 256, 128), [256, 1, 1], 3 * 384 * 64);
            }
        }
        let bn: u16 = match g.n {
            0..=32 => 32,
            33..=64 => 64,
            _ => 128,
        };
        // 2 stages of 128 + bn rows of 40 halves
        let shared = 2 * (128 + u32::from(bn)) * 40 * 2;
        let name = cnn::igemm_entry(128, bn, 32, 2, 2);
        self.gpu.dispatch_dyn_shared(&name, &bufs, &consts, cnn::igemm_grid(g.m, g.n, 128, bn), [256, 1, 1], shared).with_context(|| format!("launching {name}"))
    }

    /// The `cnn_cv` tile and the parts of K for this product, if one is to run: `OJAS_CV=off` or
    /// `bm,bn,stages,splits` decide, else the rule of `cv_rule`.
    fn cv_plan(&self, g: &Gemm) -> Option<(u16, u16, u16, u16)> {
        if self.tile == Tile::Narrow {
            return None;
        }
        if let Some(forced) = CV_FORCE.with(|c| c.get()) {
            // the parts are added by a kernel that takes 8 channels at a time
            return forced.map(|(bm, bn, st, sp)| (bm, bn, st, if g.n % 8 == 0 { sp } else { 1 }));
        }
        match std::env::var("OJAS_CV").as_deref() {
            Ok("off") => return None,
            Ok(v) => {
                let p: Vec<u16> = v.split(',').filter_map(|p| p.parse().ok()).collect();
                if let [bm, bn, st, sp] = p[..] {
                    return Some((bm, bn, st, if g.n % 8 == 0 { sp } else { 1 }));
                }
            }
            Err(_) => {}
        }
        cv_rule(g.m, g.n, g.k, self.cv_half(g))
    }

    /// Sums in f16 only where the older tiles had them: the products with the rows, columns and inputs
    /// for the wide tile. The rest sum in f32, as they did.
    fn cv_half(&self, g: &Gemm) -> bool {
        self.tile == Tile::Half && g.m >= WIDE_PIXELS && g.n >= 128 && g.n % 8 == 0 && g.k >= 128
    }

    fn cv_launch(&self, g: &Gemm, bufs: &[(&CuBuf, u64); 7], consts: &[u32; 11], (bm, bn, stages, splits): (u16, u16, u16, u16)) -> Result<()> {
        let half = self.cv_half(g);
        let split = splits > 1;
        let name = cnn::cv_entry(bm, bn, stages, half, split);
        let shared = u32::from(stages) * u32::from(bm + bn) * 64;
        let mut grid = cnn::igemm_grid(g.m, g.n, bm, bn);
        grid[2] = u32::from(splits.max(1));
        let mut all = consts.to_vec();
        all.push(u32::from(splits.max(1)));
        if !split {
            return self.gpu.dispatch_dyn_shared(&name, bufs, &all, grid, [u32::from(bm / 32 * bn / 64 * 32), 1, 1], shared).with_context(|| format!("launching {name}"));
        }
        let part = self.gpu.alloc_uninit(usize::from(splits) * g.m * g.n)?;
        let mut parts = *bufs;
        parts[2] = (&part, 0);
        self.gpu.dispatch_dyn_shared(&name, &parts, &all, grid, [u32::from(bm / 32 * bn / 64 * 32), 1, 1], shared).with_context(|| format!("launching {name}"))?;
        let rows = (g.m * (g.n / 8)).div_ceil(256) as u32;
        let fin = [consts[0], consts[1], u32::from(splits), consts[4], consts[6], consts[9], consts[10]];
        self.k("cnn_cv_fin_f16", &[(&part, 0), (bufs[6].0, 0), (bufs[2].0, 0), (bufs[4].0, 0)], &fin, rows)
    }

    /// `y[m][n] = x[m][k] . w[n][k]`, all f16, `x` starting at a byte offset.
    fn matmul(&self, x: (&CuBuf, u64), w: &CuBuf, y: &CuBuf, m: usize, n: usize, k: usize) -> Result<()> {
        ensure!(k % 32 == 0, "a width of {k} is not a multiple of 32");
        let zero = self.gpu.upload_bytes(&i32_bytes(&[0; 64]))?;
        self.gemm(&Gemm { x, w, y, xoff: &zero, yoff: &zero, toff: &zero, bias: None, m, n, k, opix: 1, iimg: k, oimg: n, cin: k, taps: 1 })
    }
}

impl Backend for CudaVae<'_> {
    type T = Tensor;
    type Conv = Conv;
    type Norm = Norm;

    fn conv_def(&self, def: ConvDef) -> Result<Conv> {
        let [cout, file_cin, kt, kh, kw] = def.dims;
        let cin = file_cin.div_ceil(8) * 8;
        let taps = kt * kh * kw;
        ensure!(taps <= 64, "a kernel of {taps} taps");
        let kpad = (taps * cin).div_ceil(32) * 32;
        let npad = cout.div_ceil(128) * 128;
        let mut w = vec![0.0f32; npad * kpad];
        for o in 0..cout {
            for i in 0..file_cin {
                for t in 0..taps {
                    w[o * kpad + t * cin + i] = def.weight[(o * file_cin + i) * taps + t];
                }
            }
        }
        let border = def.border();
        let mut bias = def.bias;
        bias.resize(npad, 0.0);
        Ok(Conv {
            w: self.gpu.upload_bytes(&f16_bytes(&w))?,
            bias: self.gpu.upload_bytes(&f16_bytes(&bias))?,
            cout,
            cin,
            kernel: [kt, kh, kw],
            stride: def.stride,
            stride_t: def.stride_t,
            border,
        })
    }

    fn norm_def(&self, def: NormDef) -> Result<Norm> {
        let f32s = |v: &[f32]| self.gpu.upload_bytes(&f32_bytes(v));
        Ok(match def {
            NormDef::Group { weight, bias, groups, eps } => {
                ensure!(weight.len() % 8 == 0 && weight.len() % groups == 0, "{} channels in {groups} groups", weight.len());
                Norm::Group { c: weight.len(), w: f32s(&weight)?, b: f32s(&bias)?, groups, eps }
            }
            NormDef::Rms { weight } => {
                ensure!(weight.len() % 8 == 0, "a norm over {} channels", weight.len());
                Norm::Rms { c: weight.len(), w: f32s(&weight)? }
            }
        })
    }

    fn upload(&self, x: &[f32], shape: Shape) -> Result<Tensor> {
        ensure!(x.len() == shape.len() && !shape.is_empty(), "{} values for {shape:?}", x.len());
        let cs = shape.c.div_ceil(8) * 8;
        let mut bytes = vec![0u8; shape.t * shape.h * shape.w * cs * 2];
        for (from, to) in x.chunks_exact(shape.c).zip(bytes.chunks_exact_mut(cs * 2)) {
            for (v, b) in from.iter().zip(to.chunks_exact_mut(2)) {
                b.copy_from_slice(&half::f16::from_f32(*v).to_bits().to_le_bytes());
            }
        }
        Ok(Tensor { buf: self.gpu.upload_bytes(&bytes)?, shape, cs, pad: Pad::default() })
    }

    fn download(&self, x: &Tensor) -> Result<Vec<f32>> {
        let packed;
        let x = if x.pad.front + x.pad.top + x.pad.left + x.pad.bottom + x.pad.right > 0 {
            packed = self.padded(x, Pad::default())?;
            &packed
        } else {
            x
        };
        let mut bytes = vec![0u8; x.pixels() * x.cs * 2];
        self.gpu.read_bytes(&x.buf, 0, &mut bytes)?;
        let mut out = Vec::with_capacity(x.shape.len());
        for px in bytes.chunks_exact(x.cs * 2) {
            out.extend(px[..x.shape.c * 2].chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()));
        }
        Ok(out)
    }

    fn shape(&self, x: &Tensor) -> Shape {
        x.shape
    }

    fn conv(&self, x: &Tensor, conv: &Conv, history: Option<&mut Option<Tensor>>) -> Result<Tensor> {
        ensure!(x.cs == conv.cin, "{} channels into a convolution of {}", x.shape.c, conv.cin);
        let need = Pad::of(conv);
        let s = x.shape;
        let moved;
        let x = if x.pad.covers(&need) {
            x
        } else {
            moved = self.padded(x, need)?;
            &moved
        };
        let [kt, kh, kw] = conv.kernel;
        let view = x.view();
        // the first tap of output pixel (0, 0, 0)
        let origin = View { base: view.base - need.front * view.t - need.top * view.y - need.left * view.x, ..view };
        if let (Some(history), true) = (history, need.front > 0) {
            let lead = need.front;
            let shape = Shape { t: lead, ..s };
            if let Some(h) = history.as_ref() {
                ensure!(h.shape == shape, "a history of {:?} before {s:?}", h.shape);
                let front = View { base: view.base - lead * view.t, ..view };
                self.copy((&h.buf, h.view()), (&x.buf, front), [lead, s.h, s.w], x.cs, 1)?;
            }
            let keep = self.volume(shape, Pad::default())?;
            let last = View { base: view.base + s.t * view.t - lead * view.t, ..view };
            self.copy((&x.buf, last), (&keep.buf, keep.view()), [lead, s.h, s.w], x.cs, 1)?;
            *history = Some(keep);
        }
        let frames = s.t + need.front;
        ensure!(frames >= kt, "{frames} frames for a kernel of {kt}");
        let out_shape = Shape::new(
            (frames - kt) / conv.stride_t + 1,
            (s.h + need.top + need.bottom - kh) / conv.stride + 1,
            (s.w + need.left + need.right - kw) / conv.stride + 1,
            conv.cout,
        );
        let out = self.volume(out_shape, Pad::default())?;
        let m = out.pixels();
        let (xoff, yoff) = (self.gpu.alloc_uninit(m)?, self.gpu.alloc_uninit(m)?);
        let mut consts = vec![m as u32, out_shape.h as u32, out_shape.w as u32, conv.stride_t as u32, conv.stride as u32];
        consts.extend(origin.consts().into_iter().chain(out.view().consts()));
        self.k("vae_offsets", &[(&xoff, 0), (&yoff, 0)], &consts, blocks(m, 256))?;
        // room past the taps for the reads of a K padded to 32
        let mut toff = vec![0i32; 128];
        for (i, o) in toff.iter_mut().take(kt * kh * kw).enumerate() {
            *o = ((i / (kh * kw)) * view.t + (i / kw % kh) * view.y + (i % kw) * view.x) as i32;
        }
        let toff = self.gpu.upload_bytes(&i32_bytes(&toff))?;
        let taps = kt * kh * kw;
        self.gemm(&Gemm {
            x: (&x.buf, 0),
            w: &conv.w,
            y: &out.buf,
            xoff: &xoff,
            yoff: &yoff,
            toff: &toff,
            bias: Some(&conv.bias),
            m,
            n: conv.cout,
            k: taps * conv.cin,
            opix: m,
            iimg: 0,
            oimg: 0,
            cin: conv.cin,
            taps,
        })?;
        Ok(out)
    }

    fn norm(&self, x: &Tensor, norm: &Norm, silu: bool, next: Option<&Conv>) -> Result<Tensor> {
        let out = self.volume(x.shape, next.map(Pad::of).unwrap_or_default())?;
        let s = x.shape;
        let pixels = x.pixels();
        let cv = x.cs / 8;
        let views = x.view().consts().into_iter().chain(out.view().consts());
        match norm {
            Norm::Group { w, b, groups, eps, c } => {
                ensure!(*c == s.c && *c == x.cs, "a norm of {c} channels over {}", s.c);
                let nb = pixels.div_ceil(SUM_PIXELS);
                let part = self.gpu.alloc_uninit(nb * c * 2)?;
                let mut consts = vec![pixels as u32, SUM_PIXELS as u32, s.h as u32, s.w as u32, cv as u32];
                consts.extend(x.view().consts());
                self.k("vae_sums", &[(&x.buf, 0), (&part, 0)], &consts, nb as u32)?;
                let stats = self.gpu.alloc_uninit(groups * 2)?;
                let gc = c / groups;
                self.k("vae_gn_stats", &[(&part, 0), (&stats, 0)], &[nb as u32, *c as u32, gc as u32, pixels as u32, eps.to_bits()], *groups as u32)?;
                let total = pixels * cv;
                let mut consts = vec![total as u32, s.h as u32, s.w as u32, cv as u32, gc as u32, u32::from(silu)];
                consts.extend(views);
                self.k("vae_gn_apply", &[(&x.buf, 0), (&stats, 0), (w, 0), (b, 0), (&out.buf, 0)], &consts, blocks(total, 256))?;
            }
            Norm::Rms { w, c } => {
                ensure!(*c == s.c && *c == x.cs, "a norm of {c} channels over {}", s.c);
                let mut consts = vec![pixels as u32, s.h as u32, s.w as u32, cv as u32, u32::from(silu)];
                consts.extend(views);
                self.k("vae_rms", &[(&x.buf, 0), (w, 0), (&out.buf, 0)], &consts, blocks(pixels, 8))?;
            }
        }
        Ok(out)
    }

    fn add(&self, a: Tensor, b: &Tensor) -> Result<Tensor> {
        ensure!(a.shape == b.shape, "{:?} + {:?}", a.shape, b.shape);
        let s = a.shape;
        let total = a.pixels() * a.cs / 8;
        let mut consts = vec![total as u32, s.h as u32, s.w as u32, (a.cs / 8) as u32];
        consts.extend(a.view().consts().into_iter().chain(b.view().consts()));
        self.k("vae_add", &[(&a.buf, 0), (&b.buf, 0)], &consts, blocks(total, 256))?;
        Ok(a)
    }

    fn scale(&self, x: &Tensor, factor: f32) -> Result<Tensor> {
        let s = x.shape;
        let y = self.volume(s, Pad::default())?;
        let total = x.pixels() * x.cs / 8;
        let mut consts = vec![factor.to_bits(), total as u32, s.h as u32, s.w as u32, (x.cs / 8) as u32];
        consts.extend(x.view().consts().into_iter().chain(y.view().consts()));
        self.k("vae_scale", &[(&x.buf, 0), (&y.buf, 0)], &consts, blocks(total, 256))?;
        Ok(y)
    }

    fn sum_scaled(&self, terms: &[(&Tensor, f32)]) -> Result<Tensor> {
        ensure!(!terms.is_empty() && terms.len() <= 4, "a sum of {} terms", terms.len());
        let first = terms[0].0;
        let s = first.shape;
        ensure!(terms.iter().all(|(t, _)| t.shape == s), "terms of different shapes");
        let y = self.volume(s, Pad::default())?;
        let total = first.pixels() * first.cs / 8;
        // missing terms read the first with a factor of 0
        let at = |i: usize| terms.get(i).copied().unwrap_or((first, 0.0));
        let mut consts: Vec<u32> = (0..4).map(|i| at(i).1.to_bits()).collect();
        consts.extend([total as u32, s.h as u32, s.w as u32, (first.cs / 8) as u32]);
        consts.extend(y.view().consts());
        for i in 0..4 {
            consts.extend(at(i).0.view().consts());
        }
        let bufs: Vec<(&CuBuf, u64)> = std::iter::once((&y.buf, 0)).chain((0..4).map(|i| (&at(i).0.buf, 0))).collect();
        self.k("vae_sum4", &bufs, &consts, blocks(total, 256))?;
        Ok(y)
    }

    fn add_scaled(&self, a: Tensor, b: &Tensor, factor: f32) -> Result<Tensor> {
        ensure!(a.shape == b.shape, "{:?} + {:?}", a.shape, b.shape);
        let s = a.shape;
        let total = a.pixels() * a.cs / 8;
        let mut consts = vec![factor.to_bits(), total as u32, s.h as u32, s.w as u32, (a.cs / 8) as u32];
        consts.extend(a.view().consts().into_iter().chain(b.view().consts()));
        self.k("vae_axpy", &[(&a.buf, 0), (&b.buf, 0)], &consts, blocks(total, 256))?;
        Ok(a)
    }

    fn upsample(&self, x: &Tensor, next: Option<&Conv>) -> Result<Tensor> {
        let s = x.shape;
        let out = self.volume(Shape { h: 2 * s.h, w: 2 * s.w, ..s }, next.map(Pad::of).unwrap_or_default())?;
        self.copy((&x.buf, x.view()), (&out.buf, out.view()), [s.t, 2 * s.h, 2 * s.w], x.cs, 2)?;
        Ok(out)
    }

    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let s = q.shape;
        ensure!(k.shape == s && v.shape == s, "q, k and v differ");
        ensure!(s.c % 32 == 0, "attention over {} channels", s.c);
        ensure!([q, k, v].iter().all(|x| x.view().base == 0 && x.view().t == s.h * s.w * s.c), "q, k and v are packed");
        let (n, c) = (s.h * s.w, s.c);
        let np = n.div_ceil(32) * 32;
        let scale = 1.0 / (c as f32).sqrt();
        let out = self.volume(s, Pad::default())?;
        for t in 0..s.t {
            let frame = View { base: t * n * c, t: n * c, y: s.w * c, x: c };
            // zero keys past n: their scores are computed and then left out by the softmax
            let keys = self.gpu.alloc_bytes(np * c * 2)?;
            let packed = View { base: 0, t: n * c, y: s.w * c, x: c };
            self.copy((&k.buf, frame), (&keys, packed), [1, s.h, s.w], c, 1)?;
            let values = self.scratch(c * np)?;
            {
                // [n][c] to [c][np]
                let from = self.scratch(n * c)?;
                self.copy((&v.buf, frame), (&from, packed), [1, s.h, s.w], c, 1)?;
                let total = c * np;
                self.k("vae_transpose", &[(&from, 0), (&values, 0)], &[total as u32, n as u32, c as u32, np as u32], blocks(total, 256))?;
            }
            for q0 in (0..n).step_by(QUERY_ROWS) {
                let m = QUERY_ROWS.min(n - q0);
                // f32: q . k of the real autoencoders does not fit an f16
                let scores = self.gpu.alloc_uninit(m * np)?;
                let rows = (&q.buf, ((t * n + q0) * c * 2) as u64);
                self.k("vae_scores", &[rows, (&keys, 0), (&scores, 0)], &[m as u32, np as u32, c as u32], (m.div_ceil(64) * np.div_ceil(64)) as u32)?;
                let weights = self.scratch(m * np)?;
                self.k("vae_softmax", &[(&scores, 0), (&weights, 0)], &[n as u32, np as u32, scale.to_bits()], m as u32)?;
                let attended = self.scratch(m * c)?;
                self.matmul((&weights, 0), &values, &attended, m, c, np)?;
                let to = View { base: (t * n + q0) * c, t: m * c, y: m * c, x: c };
                self.copy((&attended, View { base: 0, t: m * c, y: m * c, x: c }), (&out.buf, to), [1, 1, m], c, 1)?;
            }
        }
        Ok(out)
    }

    fn split_frames(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape;
        ensure!(x.cs == s.c && s.c % 16 == 0, "{} channels do not split", s.c);
        let out = self.volume(Shape { t: 2 * s.t, c: s.c / 2, ..s }, Pad::default())?;
        let (from, to) = (x.view(), out.view());
        for half in 0..2 {
            let from = View { base: from.base + half * out.cs, ..from };
            let to = View { base: to.base + half * to.t, t: 2 * to.t, ..to };
            self.copy((&x.buf, from), (&out.buf, to), [s.t, s.h, s.w], out.cs, 1)?;
        }
        Ok(out)
    }

    fn frames(&self, x: &Tensor, first: usize, count: usize) -> Result<Tensor> {
        let s = x.shape;
        ensure!(first + count <= s.t, "frames {first}+{count} of {}", s.t);
        let out = self.volume(Shape { t: count, ..s }, Pad::default())?;
        let from = x.view();
        let from = View { base: from.base + first * from.t, ..from };
        self.copy((&x.buf, from), (&out.buf, out.view()), [count, s.h, s.w], x.cs, 1)?;
        Ok(out)
    }

    fn concat_frames(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ensure!(Shape { t: 0, ..a.shape } == Shape { t: 0, ..b.shape }, "{:?} and {:?}", a.shape, b.shape);
        let s = a.shape;
        let out = self.volume(Shape { t: s.t + b.shape.t, ..s }, Pad::default())?;
        let to = out.view();
        self.copy((&a.buf, a.view()), (&out.buf, to), [s.t, s.h, s.w], a.cs, 1)?;
        let after = View { base: to.base + s.t * to.t, ..to };
        self.copy((&b.buf, b.view()), (&out.buf, after), [b.shape.t, s.h, s.w], b.cs, 1)?;
        Ok(out)
    }

    fn dup_up(&self, x: &Tensor, c: usize, ft: usize, fs: usize, skip: usize) -> Result<Tensor> {
        let s = x.shape;
        let factor = ft * fs * fs;
        ensure!(c * factor % s.c == 0 && skip < ft * s.t, "{} channels do not repeat into {c} x {factor}", s.c);
        let out = self.volume(Shape::new(ft * s.t - skip, fs * s.h, fs * s.w, c), Pad::default())?;
        let o = out.shape;
        let total = out.pixels() * c;
        let mut consts = [total, o.h, o.w, c, ft, fs, skip, c * factor / s.c].map(|v| v as u32).to_vec();
        consts.extend(x.view().consts().into_iter().chain(out.view().consts()));
        self.k("vae_dup_up", &[(&x.buf, 0), (&out.buf, 0)], &consts, blocks(total, 256))?;
        Ok(out)
    }

    fn avg_down(&self, x: &Tensor, c: usize, ft: usize, fs: usize) -> Result<Tensor> {
        let s = x.shape;
        let factor = ft * fs * fs;
        ensure!(s.c * factor % c == 0 && s.h % fs == 0 && s.w % fs == 0, "{s:?} does not fold into {c}");
        let lead = (ft - s.t % ft) % ft;
        let out = self.volume(Shape::new((s.t + lead) / ft, s.h / fs, s.w / fs, c), Pad::default())?;
        let o = out.shape;
        let total = out.pixels() * c;
        let mut consts = [total, o.h, o.w, c, ft, fs, lead, s.c * factor / c].map(|v| v as u32).to_vec();
        consts.extend(x.view().consts().into_iter().chain(out.view().consts()));
        self.k("vae_avg_down", &[(&x.buf, 0), (&out.buf, 0)], &consts, blocks(total, 256))?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use ojas_diffusion::vae::cpu::Cpu;
    use ojas_diffusion::vae::{Planar, Vae};
    use ojas_formats::safetensors::SafeTensors;

    use super::*;

    /// NVRTC needs no device, so this runs anywhere the compiler library is.
    #[test]
    #[ignore = "needs libnvrtc (CUDA_PATH)"]
    fn the_kernels_compile_without_a_device() {
        let include = [format!("{}/include", std::env::var("CUDA_PATH").expect("CUDA_PATH"))];
        let compile = |source: &str| crate::compile_cubin(source, "sm_86", &include).unwrap_or_else(|e| panic!("{e:#}"));
        compile(crate::kernels::family_source("vae").unwrap());
        // the wide tile as `gemm` specialises it: a 3-D and a 1 x 1 convolution
        for (n, k, taps, cin, bias) in [(512, 27 * 512, 27, 512, 1), (128, 9 * 128, 9, 128, 1), (4096, 512, 1, 512, 0)] {
            let kind = cnn::SpecKind::Igemm { bm: 256, bn: 128, stages: 3, bk: 32, mw: 4, acc16: false };
            let fixed = [("N", n), ("K", k), ("kpad", k), ("cin", cin), ("ntaps", taps), ("act", 0), ("has_bias", bias)];
            compile(&cnn::spec_source(kind, &fixed));
        }
    }

    fn planar(r: &SafeTensors, name: &str) -> Planar {
        let s = r.shape(name).unwrap().to_vec();
        let shape = match s[..] {
            [_, c, h, w] => Shape::new(1, h, w, c),
            [_, c, t, h, w] => Shape::new(t, h, w, c),
            _ => panic!("{name}: {s:?}"),
        };
        Planar::new(r.f32(name).unwrap(), shape).unwrap()
    }

    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        assert_eq!(got.len(), want.len());
        let (n, d) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
        (n / d).sqrt()
    }

    /// Every case of `OJAS_VAE_REF` (see `tools/vae/reference.py`), device against the
    /// published modules' outputs.
    #[test]
    #[ignore = "needs a CUDA device and the folder tools/vae/reference.py writes (OJAS_VAE_REF)"]
    fn the_device_matches_the_reference() {
        let dir = std::env::var("OJAS_VAE_REF").expect("OJAS_VAE_REF");
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::new(&mut gpu).unwrap();
        let mut cases: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.unwrap().file_name().into_string().ok()?.strip_suffix(".ref.safetensors").map(String::from))
            .collect();
        cases.sort();
        assert!(!cases.is_empty(), "no cases in {dir}");
        let mut failed = vec![];
        for case in cases {
            let r = SafeTensors::open(&format!("{dir}/{case}.ref.safetensors")).unwrap();
            let own = format!("{dir}/{case}.safetensors");
            let file = std::fs::read_to_string(format!("{dir}/{case}.path")).map(|p| p.trim().to_string()).unwrap_or(own);
            let has = |n: &str| r.shape(n).is_ok();
            let vae = Vae::load(&b, &file, has("pixels"), has("image")).unwrap();
            let mut check = |what: &str, got: &Planar, want: Planar| {
                let error = rel_l2(&got.data, &want.data);
                eprintln!("{case} {what} {:?}: rel-L2 {error:.2e}", got.shape);
                // f16 activations; the reference is f32
                if !(error < 2e-2) {
                    failed.push(format!("{case} {what}: {error}"));
                }
            };
            if has("pixels") {
                check("decode", &vae.decode(&b, &planar(&r, "latent")).unwrap(), planar(&r, "pixels"));
            }
            if has("image") {
                let got = vae.encode(&b, &planar(&r, "image")).unwrap();
                check("encode", &vae.latent_of(&got, None).unwrap(), planar(&r, "mean"));
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// Every operator on the device against the host, on values with no structure.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn the_operators_match_the_host() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::new(&mut gpu).unwrap();
        let noise = |n: usize, seed: usize| -> Vec<f32> { (0..n).map(|i| (((i + seed) * 7919 % 1009) as f32 - 504.0) / 504.0).collect() };
        let def = |cout: usize, cin: usize, kt: usize, k: usize, stride: usize, stride_t: usize| ConvDef {
            weight: noise(cout * cin * kt * k * k, 3).iter().map(|v| v * 0.05).collect(),
            dims: [cout, cin, kt, k, k],
            bias: noise(cout, 5),
            stride,
            stride_t,
            centred: false,
        };
        let same = |what: &str, got: &Tensor, want: &ojas_diffusion::vae::cpu::Tensor| {
            assert_eq!(b.shape(got), Cpu.shape(want), "{what}");
            let error = rel_l2(&b.download(got).unwrap(), &Cpu.download(want).unwrap());
            eprintln!("{what} {:?}: rel-L2 {error:.2e}", b.shape(got));
            assert!(error < 5e-3, "{what}: {error}");
        };
        let both = |shape: Shape, seed: usize| {
            let x = noise(shape.len(), seed);
            (b.upload(&x, shape).unwrap(), Cpu.upload(&x, shape).unwrap())
        };
        // shapes on both sides of the wide tile, and three colours in and out
        for (shape, cout, kt, k, stride, stride_t) in [
            (Shape::new(1, 7, 9, 16), 24, 1, 3, 1, 1),
            (Shape::new(1, 64, 48, 128), 256, 1, 3, 1, 1),
            (Shape::new(5, 24, 32, 64), 128, 3, 3, 1, 1),
            (Shape::new(1, 16, 20, 3), 128, 1, 3, 1, 1),
            (Shape::new(1, 40, 56, 128), 3, 1, 3, 1, 1),
            (Shape::new(1, 30, 44, 64), 64, 1, 3, 2, 1),
            (Shape::new(5, 6, 7, 32), 32, 3, 1, 1, 2),
        ] {
            let (x, hx) = both(shape, 1);
            let (c, hc) = (b.conv_def(def(cout, shape.c, kt, k, stride, stride_t)).unwrap(), Cpu.conv_def(def(cout, shape.c, kt, k, stride, stride_t)).unwrap());
            same("conv", &b.conv(&x, &c, None).unwrap(), &Cpu.conv(&hx, &hc, None).unwrap());
            if kt > 1 && stride_t == 1 {
                let (mut h, mut hh) = (None, None);
                for round in 0..2 {
                    let (x, hx) = both(Shape { t: 1, ..shape }, 11 + round);
                    same("conv after history", &b.conv(&x, &c, Some(&mut h)).unwrap(), &Cpu.conv(&hx, &hc, Some(&mut hh)).unwrap());
                }
            }
        }
        let (x, hx) = both(Shape::new(2, 33, 70, 128), 2);
        let group = || NormDef::Group { weight: noise(128, 7), bias: noise(128, 9), groups: 32, eps: 1e-6 };
        let rms = || NormDef::Rms { weight: noise(128, 7) };
        for (name, d, hd) in [("group norm", group(), group()), ("rms norm", rms(), rms())] {
            let (n, hn) = (b.norm_def(d).unwrap(), Cpu.norm_def(hd).unwrap());
            same(name, &b.norm(&x, &n, true, None).unwrap(), &Cpu.norm(&hx, &hn, true, None).unwrap());
        }
        same("upsample", &b.upsample(&x, None).unwrap(), &Cpu.upsample(&hx, None).unwrap());
        same("split", &b.split_frames(&x).unwrap(), &Cpu.split_frames(&hx).unwrap());
        same("frames", &b.frames(&x, 1, 1).unwrap(), &Cpu.frames(&hx, 1, 1).unwrap());
        same("concat", &b.concat_frames(&x, &x).unwrap(), &Cpu.concat_frames(&hx, &hx).unwrap());
        same("add", &b.add(b.frames(&x, 0, 2).unwrap(), &x).unwrap(), &Cpu.add(hx.clone(), &hx).unwrap());
        same("dup up", &b.dup_up(&x, 64, 2, 2, 1).unwrap(), &Cpu.dup_up(&hx, 64, 2, 2, 1).unwrap());
        let (e, he) = both(Shape::new(3, 8, 12, 32), 4);
        same("avg down", &b.avg_down(&e, 64, 2, 2).unwrap(), &Cpu.avg_down(&he, 64, 2, 2).unwrap());
        for shape in [Shape::new(1, 9, 11, 64), Shape::new(2, 40, 40, 512)] {
            let ((q, hq), (k, hk), (v, hv)) = (both(shape, 1), both(shape, 2), both(shape, 3));
            same("attention", &b.attention(&q, &k, &v).unwrap(), &Cpu.attention(&hq, &hk, &hv).unwrap());
        }
    }

    /// One picture decoded and encoded, timed: `OJAS_VAE_FILE` an autoencoder file,
    /// `OJAS_VAE_SIDE` its pixels per side (1024), `OJAS_VAE_FRAMES` latent frames (1).
    #[test]
    #[ignore = "needs a CUDA device and a model file (OJAS_VAE_FILE)"]
    fn decode_cost() {
        let file = std::env::var("OJAS_VAE_FILE").expect("OJAS_VAE_FILE");
        let env = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (side, frames) = (env("OJAS_VAE_SIDE", 1024), env("OJAS_VAE_FRAMES", 1));
        let mut gpu = CudaGpu::new(0).unwrap();
        let b = CudaVae::new(&mut gpu).unwrap();
        let vae = Vae::load(&b, &file, true, false).unwrap();
        let shape = Shape::new(frames, side / vae.scale, side / vae.scale, vae.z);
        let z = Planar::new((0..shape.len()).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect(), shape).unwrap();
        let free = b.gpu().mem_info().unwrap().0;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let px = vae.decode(&b, &z).unwrap();
            assert!(px.data.iter().all(|v| v.is_finite()));
            eprintln!("{:?}: {:.2?}", px.shape, t.elapsed());
        }
        eprintln!("device memory taken: {:.2} GB", (free - b.gpu().mem_info().unwrap().0) as f64 / 1e9);
    }
}
