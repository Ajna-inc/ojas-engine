//! The audio autoencoder of MiniMax-H3 on the host: a waveform encoder (convolutions with a
//! periodic activation, then an attention projection) and a BigVGAN decoder with anti-aliased
//! activations. Written from the published modules; a device kernel and the converted released
//! file are checked against it. Stereo is two mono signals through the same network.
//!
//! A tensor is `[channels][length]`. Weights are the file's, with the weight norm folded in.

use std::f64::consts::PI;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;

/// Samples a latent frame stands for.
pub const SAMPLES_PER_LATENT: usize = 800;
/// Latent channels.
pub const LATENT_CHANNELS: usize = 32;
/// The decoder's upsampling rate at each stage; their product is [`SAMPLES_PER_LATENT`].
pub const UPSAMPLE_RATES: [usize; 7] = [5, 5, 2, 2, 2, 2, 2];
const RATES: [usize; 7] = UPSAMPLE_RATES;
const KERNELS: [usize; 7] = [9, 9, 4, 4, 4, 4, 4];
const RESBLOCK_KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];
pub const ENCODER_STRIDES: [usize; 5] = [2, 4, 4, 5, 5];

/// A signal `[c][len]`.
#[derive(Clone, Debug)]
pub struct Signal {
    pub c: usize,
    pub len: usize,
    pub data: Vec<f32>,
}

impl Signal {
    fn zeros(c: usize, len: usize) -> Signal {
        Signal { c, len, data: vec![0.0; c * len] }
    }
    fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.len..(i + 1) * self.len]
    }
    fn add(&mut self, other: &Signal) {
        self.data.iter_mut().zip(&other.data).for_each(|(a, b)| *a += b);
    }
}

#[derive(Clone)]
struct Conv {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    cout: usize,
    cin: usize,
    k: usize,
}

impl Conv {
    fn load(f: &SafeIndex, name: &str) -> Result<Conv> {
        let shape = f.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(shape.len() == 3, "{name}: {shape:?}");
        let b = f.contains(&format!("{name}.bias")).then(|| f.read_f32(&format!("{name}.bias"))).transpose()?;
        Ok(Conv { w: f.read_f32(&format!("{name}.weight"))?, b, cout: shape[0], cin: shape[1], k: shape[2] })
    }

    /// Zero padding `pad` on both sides.
    fn apply(&self, x: &Signal, stride: usize, dilation: usize, pad: usize) -> Result<Signal> {
        ensure!(x.c == self.cin, "{} channels into a convolution of {}", x.c, self.cin);
        let span = dilation * (self.k - 1) + 1;
        ensure!(x.len + 2 * pad >= span, "a signal of {} for a convolution {span} wide", x.len);
        let out_len = (x.len + 2 * pad - span) / stride + 1;
        let mut out = Signal::zeros(self.cout, out_len);
        for o in 0..self.cout {
            let row = &mut out.data[o * out_len..(o + 1) * out_len];
            if let Some(b) = &self.b {
                row.fill(b[o]);
            }
            for i in 0..self.cin {
                let src = x.row(i);
                for t in 0..self.k {
                    let w = self.w[(o * self.cin + i) * self.k + t];
                    let shift = (t * dilation) as isize - pad as isize;
                    for (j, y) in row.iter_mut().enumerate() {
                        let at = (j * stride) as isize + shift;
                        if at >= 0 && (at as usize) < x.len {
                            *y += w * src[at as usize];
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

struct ConvTranspose {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    cin: usize,
    cout: usize,
    k: usize,
}

impl ConvTranspose {
    fn load(f: &SafeIndex, name: &str) -> Result<ConvTranspose> {
        let shape = f.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(shape.len() == 3, "{name}: {shape:?}");
        let b = f.contains(&format!("{name}.bias")).then(|| f.read_f32(&format!("{name}.bias"))).transpose()?;
        Ok(ConvTranspose { w: f.read_f32(&format!("{name}.weight"))?, b, cin: shape[0], cout: shape[1], k: shape[2] })
    }

    fn apply(&self, x: &Signal, stride: usize, padding: usize) -> Result<Signal> {
        ensure!(x.c == self.cin, "{} channels into a transposed convolution of {}", x.c, self.cin);
        let full = (x.len - 1) * stride + self.k;
        let out_len = full - 2 * padding;
        let mut out = Signal::zeros(self.cout, out_len);
        for o in 0..self.cout {
            let mut row = vec![0.0f32; full];
            for i in 0..self.cin {
                let src = x.row(i);
                for t in 0..self.k {
                    let w = self.w[(i * self.cout + o) * self.k + t];
                    for (j, v) in src.iter().enumerate() {
                        row[j * stride + t] += w * v;
                    }
                }
            }
            let dst = &mut out.data[o * out_len..(o + 1) * out_len];
            dst.copy_from_slice(&row[padding..padding + out_len]);
            if let Some(b) = &self.b {
                dst.iter_mut().for_each(|v| *v += b[o]);
            }
        }
        Ok(out)
    }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..200 {
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The Kaiser-windowed sinc low-pass of BigVGAN's resampler, as the published code makes it.
pub fn kaiser_sinc_filter(cutoff: f64, half_width: f64, kernel: usize) -> Vec<f32> {
    let half = kernel / 2;
    let delta_f = 4.0 * half_width;
    let a = 2.285 * (half as f64 - 1.0) * PI * delta_f + 7.95;
    let beta = if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a >= 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    };
    let n = (kernel - 1) as f64;
    let window = |i: usize| bessel_i0(beta * (1.0 - ((i as f64 - n / 2.0) / (n / 2.0)).powi(2)).max(0.0).sqrt()) / bessel_i0(beta);
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
    let mut f: Vec<f64> = (0..kernel)
        .map(|i| {
            let t = if kernel % 2 == 0 { i as f64 - half as f64 + 0.5 } else { i as f64 - half as f64 };
            2.0 * cutoff * window(i) * sinc(2.0 * cutoff * t)
        })
        .collect();
    let sum: f64 = f.iter().sum();
    f.iter_mut().for_each(|v| *v /= sum);
    f.into_iter().map(|v| v as f32).collect()
}

/// `x + sin(a x)^2 / b`, a channel's own `a` and `b`.
fn snake(x: &mut Signal, a: &[f32], b: &[f32]) {
    let len = x.len;
    for (c, row) in x.data.chunks_exact_mut(len).enumerate() {
        for v in row {
            let s = (a[c] * *v).sin();
            *v += s * s / b[c];
        }
    }
}

/// Upsample by two, the periodic activation, low-pass and keep every other sample.
struct Anti {
    /// `exp(alpha)` and `exp(beta) + 1e-9`
    a: Vec<f32>,
    b: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

const RATIO: usize = 2;

impl Anti {
    fn load(f: &SafeIndex, p: &str) -> Result<Anti> {
        let log = |name: &str| -> Result<Vec<f32>> { Ok(f.read_f32(&format!("{p}.act.{name}"))?.into_iter().map(f32::exp).collect()) };
        let (a, mut b) = (log("alpha")?, log("beta")?);
        b.iter_mut().for_each(|v| *v += 1e-9);
        let taps = |name: &str, cutoff: f64, half_width: f64| -> Result<Vec<f32>> {
            Ok(if f.contains(name) { f.read_f32(name)? } else { kaiser_sinc_filter(cutoff, half_width, 12) })
        };
        let r = RATIO as f64;
        Ok(Anti { a, b, up: taps(&format!("{p}.upsample.filter"), 0.5 / r, 0.6 / r)?, down: taps(&format!("{p}.downsample.lowpass.filter"), 0.5 / r, 0.6 / r)? })
    }

    fn apply(&self, x: &Signal) -> Signal {
        let (k, c, len) = (self.up.len(), x.c, x.len);
        let pad = k / RATIO - 1;
        let (left, right) = (pad * RATIO + (k - RATIO) / 2, pad * RATIO + (k - RATIO + 1) / 2);
        // replicate-pad, transposed convolution with stride 2, scaled, cropped
        let padded = len + 2 * pad;
        let full = (padded - 1) * RATIO + k;
        let out_len = full - left - right;
        let mut up = Signal::zeros(c, out_len);
        for ch in 0..c {
            let src = x.row(ch);
            let at = |j: usize| src[j.saturating_sub(pad).min(len - 1)];
            let mut row = vec![0.0f32; full];
            for j in 0..padded {
                let v = at(j);
                for (t, w) in self.up.iter().enumerate() {
                    row[j * RATIO + t] += w * v;
                }
            }
            for (o, v) in up.data[ch * out_len..(ch + 1) * out_len].iter_mut().zip(&row[left..left + out_len]) {
                *o = v * RATIO as f32;
            }
        }
        snake(&mut up, &self.a, &self.b);
        // replicate-pad, low-pass, every other sample
        let (pl, pr) = (k / 2 - usize::from(k % 2 == 0), k / 2);
        let n = up.len;
        let out_len = (n + pl + pr - k) / RATIO + 1;
        let mut out = Signal::zeros(c, out_len);
        for ch in 0..c {
            let src = up.row(ch);
            for j in 0..out_len {
                let mut s = 0.0;
                for (t, w) in self.down.iter().enumerate() {
                    let at = (j * RATIO + t).saturating_sub(pl).min(n - 1);
                    s += w * src[at];
                }
                out.data[ch * out_len + j] = s;
            }
        }
        out
    }
}

struct Amp {
    convs1: Vec<(Conv, usize)>,
    convs2: Vec<Conv>,
    acts: Vec<Anti>,
    k: usize,
}

impl Amp {
    fn load(f: &SafeIndex, p: &str, k: usize) -> Result<Amp> {
        let mut convs1 = vec![];
        let mut convs2 = vec![];
        for (n, d) in DILATIONS.iter().enumerate() {
            convs1.push((Conv::load(f, &format!("{p}.convs1.{n}"))?, *d));
            convs2.push(Conv::load(f, &format!("{p}.convs2.{n}"))?);
        }
        let acts = (0..2 * DILATIONS.len()).map(|n| Anti::load(f, &format!("{p}.activations.{n}"))).collect::<Result<_>>()?;
        Ok(Amp { convs1, convs2, acts, k })
    }

    fn apply(&self, mut x: Signal) -> Result<Signal> {
        for (n, ((c1, d), c2)) in self.convs1.iter().zip(&self.convs2).enumerate() {
            let mut y = self.acts[2 * n].apply(&x);
            y = c1.apply(&y, 1, *d, (self.k * d - d) / 2)?;
            y = self.acts[2 * n + 1].apply(&y);
            y = c2.apply(&y, 1, 1, (self.k - 1) / 2)?;
            y.add(&x);
            x = y;
        }
        Ok(x)
    }
}

struct Decoder {
    pre: Conv,
    ups: Vec<ConvTranspose>,
    res: Vec<Amp>,
    post_act: Anti,
    post: Conv,
}

impl Decoder {
    fn load(f: &SafeIndex, p: &str) -> Result<Decoder> {
        let pre = Conv::load(f, &format!("{p}.conv_pre"))?;
        let ups = (0..RATES.len()).map(|i| ConvTranspose::load(f, &format!("{p}.ups.{i}.0"))).collect::<Result<_>>()?;
        let mut res = vec![];
        for i in 0..RATES.len() {
            for (j, k) in RESBLOCK_KERNELS.iter().enumerate() {
                res.push(Amp::load(f, &format!("{p}.resblocks.{}", i * RESBLOCK_KERNELS.len() + j), *k)?);
            }
        }
        Ok(Decoder { pre, ups, res, post_act: Anti::load(f, &format!("{p}.activation_post"))?, post: Conv::load(f, &format!("{p}.conv_post"))? })
    }

    fn run(&self, x: &Signal) -> Result<Signal> {
        let mut x = self.pre.apply(x, 1, 1, 3)?;
        for (i, up) in self.ups.iter().enumerate() {
            x = up.apply(&x, RATES[i], (KERNELS[i] - RATES[i]) / 2)?;
            let mut sum: Option<Signal> = None;
            for j in 0..RESBLOCK_KERNELS.len() {
                let y = self.res[i * RESBLOCK_KERNELS.len() + j].apply(x.clone())?;
                match &mut sum {
                    Some(s) => s.add(&y),
                    None => sum = Some(y),
                }
            }
            let mut s = sum.context("a stage without blocks")?;
            s.data.iter_mut().for_each(|v| *v /= RESBLOCK_KERNELS.len() as f32);
            x = s;
        }
        let x = self.post_act.apply(&x);
        let mut y = self.post.apply(&x, 1, 1, 3)?;
        y.data.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        Ok(y)
    }
}

struct Linear {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    n: usize,
    k: usize,
}

impl Linear {
    fn load(f: &SafeIndex, name: &str) -> Result<Linear> {
        let shape = f.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(shape.len() == 2, "{name}: {shape:?}");
        let b = f.contains(&format!("{name}.bias")).then(|| f.read_f32(&format!("{name}.bias"))).transpose()?;
        Ok(Linear { w: f.read_f32(&format!("{name}.weight"))?, b, n: shape[0], k: shape[1] })
    }

    /// `rows` rows of `k` values, on every core.
    fn apply(&self, x: &[f32], extra_bias: Option<&[f32]>) -> Vec<f32> {
        let rows = x.len() / self.k;
        let mut out = vec![0.0; rows * self.n];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let share = rows.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (xs, ys) in x.chunks(share * self.k).zip(out.chunks_mut(share * self.n)) {
                s.spawn(move || {
                    for (r, y) in xs.chunks_exact(self.k).zip(ys.chunks_exact_mut(self.n)) {
                        for (o, v) in y.iter_mut().enumerate() {
                            let w = &self.w[o * self.k..(o + 1) * self.k];
                            let mut s: f32 = w.iter().zip(r).map(|(a, b)| a * b).sum();
                            if let Some(b) = &self.b {
                                s += b[o];
                            }
                            if let Some(b) = extra_bias {
                                s += b[o];
                            }
                            *v = s;
                        }
                    }
                });
            }
        });
        out
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(f: &SafeIndex, name: &str) -> Result<Norm> {
        Ok(Norm { w: f.read_f32(&format!("{name}.weight"))?, b: f.read_f32(&format!("{name}.bias"))? })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let d = self.w.len();
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks_exact(d) {
            let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / d as f64;
            let var = row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + 1e-5).sqrt();
            out.extend(row.iter().enumerate().map(|(i, v)| ((f64::from(*v) - mean) * inv) as f32 * self.w[i] + self.b[i]));
        }
        out
    }
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

struct Attention {
    qkv: Linear,
    bias: Vec<f32>,
    proj: Linear,
    heads: usize,
}

struct AttnProjection {
    norm1: Norm,
    norm2: Norm,
    norm3: Norm,
    attn: Attention,
    proj: Linear,
    mlp_norm: Norm,
    w0: Linear,
    w1: Linear,
    w2: Linear,
}

impl AttnProjection {
    fn load(f: &SafeIndex, p: &str, heads: usize) -> Result<AttnProjection> {
        let dim = f.shape(&format!("{p}.norm1.weight"))?[0];
        let (q, v) = (f.read_f32(&format!("{p}.attn.q_bias"))?, f.read_f32(&format!("{p}.attn.v_bias"))?);
        let zero = f.read_f32(&format!("{p}.attn.zero_k_bias"))?;
        ensure!(q.len() == dim && v.len() == dim && zero.len() == dim, "{p}: attention biases");
        Ok(AttnProjection {
            norm1: Norm::load(f, &format!("{p}.norm1"))?,
            norm2: Norm::load(f, &format!("{p}.norm2"))?,
            norm3: Norm::load(f, &format!("{p}.norm3"))?,
            attn: Attention { qkv: Linear::load(f, &format!("{p}.attn.qkv"))?, bias: [q, zero, v].concat(), proj: Linear::load(f, &format!("{p}.attn.proj"))?, heads },
            proj: Linear::load(f, &format!("{p}.proj"))?,
            mlp_norm: Norm::load(f, &format!("{p}.mlp.norm"))?,
            w0: Linear::load(f, &format!("{p}.mlp.w0"))?,
            w1: Linear::load(f, &format!("{p}.mlp.w1"))?,
            w2: Linear::load(f, &format!("{p}.mlp.w2"))?,
        })
    }

    /// `[t][in]` to `[t][out]`.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let a = &self.attn;
        let (d, out) = (a.qkv.k, a.proj.n);
        let t = x.len() / d;
        let hd = d / a.heads;
        let qkv = a.qkv.apply(&self.norm1.apply(x), Some(&a.bias));
        // causal attention; the heads' outputs are averaged
        let mut mean = vec![0.0f32; t * hd];
        for h in 0..a.heads {
            let get = |part: usize, row: usize| &qkv[row * 3 * d + part * d + h * hd..][..hd];
            for i in 0..t {
                let scores: Vec<f32> = (0..=i).map(|j| get(0, i).iter().zip(get(1, j)).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
                let top = scores.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                let sum: f32 = e.iter().sum();
                for (j, w) in e.iter().enumerate() {
                    for (m, v) in mean[i * hd..(i + 1) * hd].iter_mut().zip(get(2, j)) {
                        *m += w / sum * v / a.heads as f32;
                    }
                }
            }
        }
        // adaptive average pooling of the last dimension from `hd` to `out`
        let mut pooled = vec![0.0f32; t * out];
        for i in 0..t {
            for o in 0..out {
                let (s, e) = (o * hd / out, ((o + 1) * hd).div_ceil(out));
                pooled[i * out + o] = mean[i * hd + s..i * hd + e].iter().sum::<f32>() / (e - s) as f32;
            }
        }
        let attn = a.proj.apply(&pooled, None);
        let mut y = self.proj.apply(&self.norm3.apply(x), None);
        y.iter_mut().zip(&attn).for_each(|(a, b)| *a += b);
        let h = self.norm2.apply(&y);
        let h = self.mlp_norm.apply(&h);
        let (g, u) = (self.w0.apply(&h, None), self.w1.apply(&h, None));
        let m: Vec<f32> = g.iter().zip(&u).map(|(g, u)| gelu_tanh(*g) * u).collect();
        let m = self.w2.apply(&m, None);
        y.iter_mut().zip(&m).for_each(|(a, b)| *a += b);
        y
    }
}

struct Snake1d {
    alpha: Vec<f32>,
}

impl Snake1d {
    fn load(f: &SafeIndex, p: &str) -> Result<Snake1d> {
        Ok(Snake1d { alpha: f.read_f32(&format!("{p}.alpha"))? })
    }
    fn apply(&self, x: &mut Signal) {
        let b: Vec<f32> = self.alpha.iter().map(|a| a + 1e-9).collect();
        snake(x, &self.alpha, &b);
    }
}

struct Unit {
    s1: Snake1d,
    c1: Conv,
    s2: Snake1d,
    c2: Conv,
    dilation: usize,
}

struct Encoder {
    first: Conv,
    blocks: Vec<(Vec<Unit>, Snake1d, Conv, usize)>,
    last_snake: Snake1d,
    last: Conv,
}

impl Encoder {
    fn load(f: &SafeIndex, p: &str) -> Result<Encoder> {
        let mut blocks = vec![];
        for (i, stride) in ENCODER_STRIDES.iter().enumerate() {
            let b = format!("{p}.block.{}.block", i + 1);
            let units = [1, 3, 9]
                .iter()
                .enumerate()
                .map(|(n, d)| {
                    Ok(Unit {
                        s1: Snake1d::load(f, &format!("{b}.{n}.block.0"))?,
                        c1: Conv::load(f, &format!("{b}.{n}.block.1"))?,
                        s2: Snake1d::load(f, &format!("{b}.{n}.block.2"))?,
                        c2: Conv::load(f, &format!("{b}.{n}.block.3"))?,
                        dilation: *d,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            blocks.push((units, Snake1d::load(f, &format!("{b}.3"))?, Conv::load(f, &format!("{b}.4"))?, *stride));
        }
        let n = ENCODER_STRIDES.len() + 1;
        Ok(Encoder { first: Conv::load(f, &format!("{p}.block.0"))?, blocks, last_snake: Snake1d::load(f, &format!("{p}.block.{n}"))?, last: Conv::load(f, &format!("{p}.block.{}", n + 1))? })
    }

    fn run(&self, x: &Signal) -> Result<Signal> {
        let mut x = self.first.apply(x, 1, 1, 3)?;
        for (units, snake, down, stride) in &self.blocks {
            for u in units {
                let mut y = x.clone();
                u.s1.apply(&mut y);
                let mut y = u.c1.apply(&y, 1, u.dilation, 6 * u.dilation / 2)?;
                u.s2.apply(&mut y);
                let y = u.c2.apply(&y, 1, 1, 0)?;
                x.add(&y);
            }
            snake.apply(&mut x);
            x = down.apply(&x, *stride, 1, stride.div_ceil(2))?;
        }
        self.last_snake.apply(&mut x);
        self.last.apply(&x, 1, 1, 1)
    }
}

/// The autoencoder: `decode` and `encode` between `[32][2][frames]` latents and stereo waveforms.
pub struct AudioVae {
    encoder: Encoder,
    pre_block: AttnProjection,
    mean_proj: Conv,
    dec_in: Conv,
    decoder: Decoder,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl AudioVae {
    pub fn open(path: impl AsRef<Path>) -> Result<AudioVae> {
        let f = SafeIndex::open_file(path.as_ref())?;
        let heads = 8;
        Ok(AudioVae {
            encoder: Encoder::load(&f, "encoder")?,
            pre_block: AttnProjection::load(&f, "pre_block", heads)?,
            mean_proj: Conv::load(&f, "mean_proj")?,
            dec_in: Conv::load(&f, "dec_in_proj")?,
            decoder: Decoder::load(&f, "decoder")?,
            mean: f.read_f32("latents_mean")?,
            std: f.read_f32("latents_std")?,
        })
    }

    /// `z` is `[32][2][frames]`; the waveform is `[2][frames * 800]`, in `-1..=1`.
    pub fn decode(&self, z: &[f32], frames: usize) -> Result<Vec<f32>> {
        let ch = self.mean.len();
        ensure!(z.len() == ch * 2 * frames, "{} values for a latent of {ch} x 2 x {frames}", z.len());
        let mut out = Vec::new();
        for side in 0..2 {
            let mut x = Signal::zeros(ch, frames);
            for c in 0..ch {
                for t in 0..frames {
                    x.data[c * frames + t] = z[(c * 2 + side) * frames + t] * self.std[c] + self.mean[c];
                }
            }
            let x = self.dec_in.apply(&x, 1, 1, 0)?;
            out.extend(self.decoder.run(&x)?.data);
        }
        Ok(out)
    }

    /// `wave` is `[2][len]`; the latents are `[32][2][ceil(len / 800)]`, the right end padded with silence.
    pub fn encode(&self, wave: &[f32], len: usize) -> Result<Vec<f32>> {
        self.encode_with(wave, len, &mut |x| Ok(self.encoder.run(x)?.data))
    }

    /// [`Self::encode`] with `run` making the convolutional encoder's output `[latent_dim][frames]` of
    /// one side's waveform (`[1][frames * 800]`); the attention head after it stays here.
    pub fn encode_with(&self, wave: &[f32], len: usize, run: &mut dyn FnMut(&Signal) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        ensure!(wave.len() == 2 * len, "{} values for 2 x {len} samples", wave.len());
        let frames = len.div_ceil(SAMPLES_PER_LATENT);
        let ch = self.mean.len();
        let mut out = vec![0.0; ch * 2 * frames];
        for side in 0..2 {
            let mut x = Signal::zeros(1, frames * SAMPLES_PER_LATENT);
            x.data[..len].copy_from_slice(&wave[side * len..(side + 1) * len]);
            let e = run(&x)?;
            ensure!(e.len() % frames == 0 && e.len() > 0, "the encoder gave {} values for {frames} frames", e.len());
            let width = e.len() / frames;
            // `[latent_dim][frames]` to rows of the projection
            let rows: Vec<f32> = (0..frames).flat_map(|t| (0..width).map(move |c| (c, t))).map(|(c, t)| e[c * frames + t]).collect();
            let y = self.pre_block.apply(&rows);
            let mut m = Signal::zeros(ch, frames);
            for t in 0..frames {
                for c in 0..ch {
                    m.data[c * frames + t] = y[t * ch + c];
                }
            }
            let z = self.mean_proj.apply(&m, 1, 1, 0)?;
            for c in 0..ch {
                for t in 0..frames {
                    out[(c * 2 + side) * frames + t] = (z.data[c * frames + t] - self.mean[c]) / self.std[c];
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rel_l2;

    fn reference() -> Option<(AudioVae, SafeIndex)> {
        let dir = std::env::var("OJAS_MINIMAX_AUDIO_REF").ok()?;
        Some((AudioVae::open(format!("{dir}/weights.safetensors")).unwrap(), SafeIndex::open_file(format!("{dir}/io.safetensors")).unwrap()))
    }

    /// `python tools/minimax/audio_reference.py <the reference implementation> <dir>`, then `OJAS_MINIMAX_AUDIO_REF=<dir>`.
    #[test]
    fn the_decoder_matches_reference() {
        let Some((vae, io)) = reference() else { return };
        let z = io.read_f32("z").unwrap();
        let frames = io.shape("z").unwrap()[3];
        let got = vae.decode(&z, frames).unwrap();
        let want = io.read_f32("decoded").unwrap();
        assert_eq!(got.len(), want.len());
        let err = rel_l2(&got, &want);
        println!("MiniMax audio decoder against the reference implementation: rel-L2 {err:.2e}");
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn the_encoder_matches_reference() {
        let Some((vae, io)) = reference() else { return };
        let wave = io.read_f32("wave").unwrap();
        let len = io.shape("wave").unwrap()[2];
        let got = vae.encode(&wave, len).unwrap();
        let want = io.read_f32("encoded").unwrap();
        assert_eq!(got.len(), want.len());
        let err = rel_l2(&got, &want);
        println!("MiniMax audio encoder against the reference implementation: rel-L2 {err:.2e}");
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn the_filter_made_here_is_the_one_in_the_file() {
        let Some((_, _)) = reference() else { return };
        let dir = std::env::var("OJAS_MINIMAX_AUDIO_REF").unwrap();
        let f = SafeIndex::open_file(format!("{dir}/weights.safetensors")).unwrap();
        let want = f.read_f32("decoder.resblocks.0.activations.0.upsample.filter").unwrap();
        let got = kaiser_sinc_filter(0.25, 0.3, 12);
        assert!(rel_l2(&got, &want) < 1e-6);
    }
}
