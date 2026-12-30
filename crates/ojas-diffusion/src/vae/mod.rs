//! The convolutional autoencoders of the image and video models: the 16-channel `ae`, the
//! FLUX.2 autoencoder, and the causal 3-D family (Wan 2.1, which Qwen-Image also uses, Wan 2.2
//! and Qwen-Image 2.1).
//!
//! A network is a list of stages of a few kinds of modules, built from the tensor names of its
//! file and run over a [`Backend`]: [`cpu::Cpu`] here is the reference, checked against the
//! published the reference framework modules, and `ojas_cuda::vae` runs the same networks on the device.
//! A tensor is `[frames, height, width, channels]`, channels last; an image has one frame.

use anyhow::{ensure, Context, Result};

pub mod cpu;
pub mod latent;
mod load;
#[cfg(test)]
mod meter;

pub use load::Weights;

/// Frames, rows, columns and channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Shape {
    pub fn new(t: usize, h: usize, w: usize, c: usize) -> Self {
        Shape { t, h, w, c }
    }

    pub fn len(&self) -> usize {
        self.t * self.h * self.w * self.c
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A convolution as the file holds it.
///
/// Space: a 3 x 3 kernel of stride 1 is padded by one on every side; of stride 2, by one at
/// the bottom and the right only, or on every side if `centred`; a 1 x 1 kernel by nothing. Time: stride 1 is causal, `kt - 1`
/// earlier frames (zeros where there are none) before the input; stride 2 takes no padding.
pub struct ConvDef {
    /// `[out, in, kt, kh, kw]`, row-major
    pub weight: Vec<f32>,
    pub dims: [usize; 5],
    pub bias: Vec<f32>,
    pub stride: usize,
    pub stride_t: usize,
    pub centred: bool,
}

impl ConvDef {
    /// Zeros before and after each row and each column.
    pub fn border(&self) -> (usize, usize) {
        match (self.dims[3], self.stride) {
            (1, _) => (0, 0),
            (_, 1) => (1, 1),
            _ => (usize::from(self.centred), 1),
        }
    }
}

pub enum NormDef {
    /// group normalisation over all of a tensor's pixels
    Group { weight: Vec<f32>, bias: Vec<f32>, groups: usize, eps: f32 },
    /// each pixel's channels to unit L2 norm, times `sqrt(channels)` and a weight
    Rms { weight: Vec<f32> },
}

/// What the networks are made of.
pub trait Backend {
    type T;
    type Conv;
    type Norm;

    fn conv_def(&self, def: ConvDef) -> Result<Self::Conv>;
    fn norm_def(&self, def: NormDef) -> Result<Self::Norm>;
    fn upload(&self, x: &[f32], shape: Shape) -> Result<Self::T>;
    fn download(&self, x: &Self::T) -> Result<Vec<f32>>;
    fn shape(&self, x: &Self::T) -> Shape;
    /// `history` holds the frames before `x` for a causal convolution in a clip run in chunks:
    /// read as the padding, and replaced by the last `kt - 1` frames seen.
    fn conv(&self, x: &Self::T, conv: &Self::Conv, history: Option<&mut Option<Self::T>>) -> Result<Self::T>;
    /// Normalisation, then SiLU if asked. `next` is the convolution that reads the result,
    /// for a backend that lays its tensors out for it.
    fn norm(&self, x: &Self::T, norm: &Self::Norm, silu: bool, next: Option<&Self::Conv>) -> Result<Self::T>;
    fn add(&self, a: Self::T, b: &Self::T) -> Result<Self::T>;
    /// `factor x`, as a new tensor (the strength of a ControlNet's residual).
    fn scale(&self, _x: &Self::T, _factor: f32) -> Result<Self::T> {
        anyhow::bail!("this backend cannot scale a tensor")
    }
    /// The sum of the terms' tensors times their factors, rounded once (at most four at a time where the backend limits it).
    fn sum_scaled(&self, _terms: &[(&Self::T, f32)]) -> Result<Self::T> {
        anyhow::bail!("this backend cannot sum scaled tensors")
    }
    /// `a + factor b`, rounded once.
    fn add_scaled(&self, _a: Self::T, _b: &Self::T, _factor: f32) -> Result<Self::T> {
        anyhow::bail!("this backend cannot add a scaled tensor")
    }
    /// Nearest-neighbour, rows and columns doubled.
    fn upsample(&self, x: &Self::T, next: Option<&Self::Conv>) -> Result<Self::T>;
    /// One head over the pixels of each frame.
    fn attention(&self, q: &Self::T, k: &Self::T, v: &Self::T) -> Result<Self::T>;
    /// `2c` channels to two frames of `c`: frame `2i` the first half of frame `i`.
    fn split_frames(&self, x: &Self::T) -> Result<Self::T>;
    /// `count` frames from `first`.
    fn frames(&self, x: &Self::T, first: usize, count: usize) -> Result<Self::T>;
    fn concat_frames(&self, a: &Self::T, b: &Self::T) -> Result<Self::T>;
    /// The parameterless shortcut of a Wan 2.2 upsampling block: channels repeated, then
    /// shuffled into `ft` frames and `fs` x `fs` pixels; the first `skip` frames dropped.
    fn dup_up(&self, x: &Self::T, c: usize, ft: usize, fs: usize, skip: usize) -> Result<Self::T>;
    /// The reverse: `ft` frames and `fs` x `fs` pixels folded into channels and averaged in
    /// groups down to `c`; zero frames go in front to make the count a multiple of `ft`.
    fn avg_down(&self, x: &Self::T, c: usize, ft: usize, fs: usize) -> Result<Self::T>;
}

struct Res<B: Backend> {
    norm1: B::Norm,
    conv1: B::Conv,
    norm2: B::Norm,
    conv2: B::Conv,
    shortcut: Option<B::Conv>,
}

struct Attention<B: Backend> {
    norm: B::Norm,
    q: B::Conv,
    k: B::Conv,
    v: B::Conv,
    out: B::Conv,
}

/// A convolution over time with its slot in [`State::history`].
type TimeConv<B> = Option<(<B as Backend>::Conv, usize)>;

enum Module<B: Backend> {
    Res(Res<B>, [usize; 2]),
    Attention(Attention<B>),
    Up { time: TimeConv<B>, conv: B::Conv },
    Down { conv: B::Conv, time: TimeConv<B> },
}

/// Channels out, frames and pixels per side.
#[derive(Debug, Clone, Copy)]
struct Shortcut {
    c: usize,
    ft: usize,
    fs: usize,
}

struct Stage<B: Backend> {
    modules: Vec<Module<B>>,
    up: Option<Shortcut>,
    down: Option<Shortcut>,
}

/// An encoder or a decoder.
struct Coder<B: Backend> {
    conv_in: (B::Conv, usize),
    stages: Vec<Stage<B>>,
    norm_out: B::Norm,
    conv_out: (B::Conv, usize),
    slots: usize,
}

/// What a clip run in chunks carries from one chunk to the next.
struct State<B: Backend> {
    history: Vec<Option<B::T>>,
    first: bool,
}

impl<B: Backend> Coder<B> {
    fn state(&self) -> State<B> {
        State { history: (0..self.slots).map(|_| None).collect(), first: true }
    }

    fn res(&self, b: &B, r: &Res<B>, slots: [usize; 2], x: B::T, s: &mut State<B>) -> Result<B::T> {
        let h = b.norm(&x, &r.norm1, true, Some(&r.conv1))?;
        let h = b.conv(&h, &r.conv1, Some(&mut s.history[slots[0]]))?;
        let h = b.norm(&h, &r.norm2, true, Some(&r.conv2))?;
        let h = b.conv(&h, &r.conv2, Some(&mut s.history[slots[1]]))?;
        match &r.shortcut {
            Some(c) => b.add(h, &b.conv(&x, c, None)?),
            None => b.add(h, &x),
        }
    }

    fn module(&self, b: &B, m: &Module<B>, mut x: B::T, s: &mut State<B>) -> Result<B::T> {
        Ok(match m {
            Module::Res(r, slots) => self.res(b, r, *slots, x, s)?,
            Module::Attention(a) => {
                let n = b.norm(&x, &a.norm, false, None)?;
                let (q, k, v) = (b.conv(&n, &a.q, None)?, b.conv(&n, &a.k, None)?, b.conv(&n, &a.v, None)?);
                drop(n);
                let h = b.attention(&q, &k, &v)?;
                let h = b.conv(&h, &a.out, None)?;
                b.add(h, &x)?
            }
            Module::Up { time, conv } => {
                // the first chunk's frame is not doubled in time, and leaves no history
                if let (Some((t, slot)), false) = (time, s.first) {
                    let wide = b.conv(&x, t, Some(&mut s.history[*slot]))?;
                    x = b.split_frames(&wide)?;
                }
                let wide = b.upsample(&x, Some(conv))?;
                b.conv(&wide, conv, None)?
            }
            Module::Down { conv, time } => {
                let y = b.conv(&x, conv, None)?;
                let Some((t, slot)) = time else { return Ok(y) };
                let n = b.shape(&y).t;
                let last = b.frames(&y, n - 1, 1)?;
                match s.history[*slot].replace(last) {
                    None => y,
                    Some(before) => {
                        let joined = b.concat_frames(&before, &y)?;
                        b.conv(&joined, t, None)?
                    }
                }
            }
        })
    }

    /// One chunk of frames.
    fn chunk(&self, b: &B, x: B::T, s: &mut State<B>) -> Result<B::T> {
        let (conv_in, slot) = &self.conv_in;
        let mut x = b.conv(&x, conv_in, Some(&mut s.history[*slot]))?;
        for stage in &self.stages {
            let shortcut = match (stage.up, stage.down) {
                (Some(u), _) => Some(b.dup_up(&x, u.c, u.ft, u.fs, if s.first { u.ft - 1 } else { 0 })?),
                (_, Some(d)) => Some(b.avg_down(&x, d.c, d.ft, d.fs)?),
                _ => None,
            };
            for m in &stage.modules {
                x = self.module(b, m, x, s)?;
            }
            if let Some(cut) = shortcut {
                x = b.add(x, &cut)?;
            }
        }
        let (conv_out, slot) = &self.conv_out;
        let h = b.norm(&x, &self.norm_out, true, Some(conv_out))?;
        drop(x);
        let y = b.conv(&h, conv_out, Some(&mut s.history[*slot]))?;
        s.first = false;
        Ok(y)
    }
}

/// How the file maps latents to pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `ae`: a 2-D autoencoder
    Image,
    /// FLUX.2: the same, its latent normalised and folded 2 x 2
    Flux2,
    /// Wan 2.1 (also Qwen-Image): causal in time, 8x in space
    Wan21,
    /// Wan 2.2 (16x, 4x in time) and Qwen-Image 2.1 (16x, one frame)
    Wan22,
}

/// An autoencoder loaded into a backend. Either half may be absent (not asked for).
pub struct Vae<B: Backend> {
    pub family: Family,
    decoder: Option<Coder<B>>,
    encoder: Option<Coder<B>>,
    /// 1 x 1 convolution before the decoder and after the encoder
    pre: Option<B::Conv>,
    post: Option<B::Conv>,
    /// FLUX.2's running mean and variance of the folded latent
    norm: Option<(Vec<f32>, Vec<f32>)>,
    /// latent channels
    pub z: usize,
    /// pixels are handled in `patch` x `patch` squares folded into channels
    pub patch: usize,
    /// colour channels of a picture: 3, or 4 with alpha
    pub colours: usize,
    /// pixels per latent pixel along a side
    pub scale: usize,
    /// frames per latent frame after the first
    pub time_scale: usize,
}

/// A planar `[c][t][h][w]` array and its sizes.
#[derive(Debug, Clone)]
pub struct Planar {
    pub data: Vec<f32>,
    pub shape: Shape,
}

impl Planar {
    pub fn new(data: Vec<f32>, shape: Shape) -> Result<Self> {
        ensure!(data.len() == shape.len(), "{} values for {shape:?}", data.len());
        Ok(Planar { data, shape })
    }

    /// Channel-last, the backends' order.
    pub fn interleaved(&self) -> Vec<f32> {
        let Shape { t, h, w, c } = self.shape;
        let plane = t * h * w;
        let mut out = vec![0.0; self.data.len()];
        for (i, px) in out.chunks_exact_mut(c).enumerate() {
            for (k, v) in px.iter_mut().enumerate() {
                *v = self.data[k * plane + i];
            }
        }
        out
    }

    pub fn from_interleaved(x: &[f32], shape: Shape) -> Self {
        let Shape { t, h, w, c } = shape;
        let plane = t * h * w;
        let mut data = vec![0.0; x.len()];
        for (i, px) in x.chunks_exact(c).enumerate() {
            for (k, v) in px.iter().enumerate() {
                data[k * plane + i] = *v;
            }
        }
        Planar { data, shape }
    }
}

impl<B: Backend> Vae<B> {
    /// The pixels, -1..1 and not clamped, of a latent as the sampler leaves it after the
    /// model's latent format ([`latent`]). A clip's latent frames are decoded one at a time,
    /// each giving [`Self::time_scale`] frames (the first, one).
    pub fn decode(&self, b: &B, z: &Planar) -> Result<Planar> {
        let d = self.decoder.as_ref().context("the decoder was not loaded")?;
        let z = match self.family {
            Family::Flux2 => {
                let (mean, var) = self.norm.as_ref().context("no latent statistics")?;
                latent::flux2_unfold(z, mean, var)?
            }
            _ => z.clone(),
        };
        let s = z.shape;
        ensure!(s.t >= 1 && s.h >= 1 && s.w >= 1, "an empty latent");
        ensure!(self.family == Family::Wan21 || self.family == Family::Wan22 || s.t == 1, "an image autoencoder takes one frame");
        let clock = std::time::Instant::now();
        let timed = std::env::var_os("OJAS_TIMINGS").is_some();
        let interleaved = z.interleaved();
        let per = s.h * s.w * s.c;
        let mut state = d.state();
        let mut out: Vec<f32> = Vec::new();
        let (mut frames, mut size) = (0, None);
        for t in 0..s.t {
            let x = b.upload(&interleaved[t * per..(t + 1) * per], Shape { t: 1, ..s })?;
            let x = match &self.pre {
                Some(c) => b.conv(&x, c, None)?,
                None => x,
            };
            let y = d.chunk(b, x, &mut state)?;
            let ys = b.shape(&y);
            frames += ys.t;
            size = Some(ys);
            out.extend(b.download(&y)?);
            if timed {
                eprintln!("ojas vae decode: latent frame {t} done at {:.2?}", clock.elapsed());
            }
        }
        let ys = size.context("no frames")?;
        let on_card = clock.elapsed();
        let y = Planar::from_interleaved(&out, Shape { t: frames, ..ys });
        // a long clip's pixels are a gigabyte: not three times
        drop(out);
        let y = if self.patch == 1 { y } else { latent::unpatchify(&y, self.patch)? };
        if timed {
            eprintln!("ojas vae decode: card {on_card:.2?}, then the host's reordering {:.2?}", clock.elapsed() - on_card);
        }
        Ok(y)
    }

    /// The encoder's output for pixels `[c][t][h][w]` in -1..1, `1 + time_scale * n` frames:
    /// for the image autoencoders the mean then the log variance of each latent channel, for
    /// the others the mean. [`Self::latent_of`] makes the latent of it.
    pub fn encode(&self, b: &B, x: &Planar) -> Result<Planar> {
        let e = self.encoder.as_ref().context("the encoder was not loaded")?;
        let s = x.shape;
        ensure!(s.c == self.colours, "{} colour channels, this file takes {}", s.c, self.colours);
        ensure!(s.h % self.scale == 0 && s.w % self.scale == 0, "{}x{} is not a multiple of {}", s.w, s.h, self.scale);
        ensure!(s.t >= 1 && (s.t - 1) % self.time_scale == 0, "{} frames are not 1 + a multiple of {}", s.t, self.time_scale);
        let x = latent::patchify(x, self.patch)?;
        let s = x.shape;
        let interleaved = x.interleaved();
        let per = s.h * s.w * s.c;
        let mut state = e.state();
        let mut out: Vec<f32> = Vec::new();
        let (mut frames, mut size, mut at) = (0, None, 0);
        while at < s.t {
            let n = if at == 0 { 1 } else { self.time_scale.min(s.t - at) };
            let c = b.upload(&interleaved[at * per..(at + n) * per], Shape { t: n, ..s })?;
            let y = e.chunk(b, c, &mut state)?;
            let y = match &self.post {
                Some(c) => b.conv(&y, c, None)?,
                None => y,
            };
            let ys = b.shape(&y);
            frames += ys.t;
            size = Some(ys);
            out.extend(b.download(&y)?);
            at += n;
        }
        let ys = size.context("no frames")?;
        let mut y = Planar::from_interleaved(&out, Shape { t: frames, ..ys });
        if matches!(self.family, Family::Wan21 | Family::Wan22) {
            // the mean is the first half
            y.shape.c /= 2;
            y.data.truncate(y.shape.len());
        }
        Ok(y)
    }

    /// The latent in the decoder's terms from [`Self::encode`]'s output. `noise`, of the
    /// latent's size before FLUX.2's folding, samples the image autoencoders' distribution;
    /// without it the mean is taken. The others always give the mean.
    pub fn latent_of(&self, moments: &Planar, noise: Option<&[f32]>) -> Result<Planar> {
        if matches!(self.family, Family::Wan21 | Family::Wan22) {
            return Ok(moments.clone());
        }
        let shape = Shape { c: moments.shape.c / 2, ..moments.shape };
        let (mean, logvar) = moments.data.split_at(shape.len());
        let data = match noise {
            None => mean.to_vec(),
            Some(n) => {
                ensure!(n.len() == mean.len(), "noise of {} values for a latent of {}", n.len(), mean.len());
                mean.iter().zip(logvar).zip(n).map(|((m, v), n)| m + (0.5 * v.clamp(-30.0, 20.0)).exp() * n).collect()
            }
        };
        let z = Planar::new(data, shape)?;
        match &self.norm {
            Some((mean, var)) => latent::flux2_fold(&z, mean, var),
            None => Ok(z),
        }
    }
}
