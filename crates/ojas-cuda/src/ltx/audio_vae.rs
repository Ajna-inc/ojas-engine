//! The audio side: a causal 2-D convolutional decoder from latent to a stereo mel
//! spectrogram, a vocoder from mel to a 16 kHz waveform, and a second vocoder that adds the
//! band above 8 kHz while the waveform is resampled to 48 kHz.

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeTensors;

use super::ops::{Conv, ConvTranspose, Tensor};
use super::LtxGpu;
use crate::qwen35::blocks;
use crate::CuBuf;

pub const SAMPLE_RATE: usize = 48_000;
const MELS: usize = 64;
const FFT: usize = 512;
const HOP: usize = 80;

struct Res {
    conv1: Conv,
    conv2: Conv,
    shortcut: Option<Conv>,
}

/// An anti-aliased periodic activation: upsample by two, snake, low-pass and keep every other.
struct Act {
    a: CuBuf,
    inv_b: CuBuf,
    up: CuBuf,
    down: CuBuf,
    taps: usize,
}

struct AmpBlock {
    layers: Vec<(Act, Conv, usize, Act, Conv)>,
}

struct Vocoder {
    pre: Conv,
    stages: Vec<(ConvTranspose, Vec<AmpBlock>)>,
    post_act: Act,
    post: Conv,
}

pub struct AudioDecoder {
    conv_in: Conv,
    mid: [Res; 2],
    /// finest level first, as the file numbers them
    up: Vec<(Vec<Res>, Option<Conv>)>,
    conv_out: Conv,
    mean: Vec<f32>,
    std: Vec<f32>,
    vocoder: Vocoder,
    extension: Vocoder,
    stft_basis: Vec<f32>,
    mel_basis: Vec<f32>,
}

/// The resampler's windowed sinc (Hann, 6 zero crossings, roll-off 0.99) for a ratio of `r`.
fn hann_sinc(r: usize) -> (Vec<f32>, usize, usize) {
    let (rolloff, zeros) = (0.99f64, 6.0f64);
    let width = (zeros / rolloff).ceil() as usize;
    let k = 2 * width * r + 1;
    let filter = (0..k)
        .map(|i| {
            let t = (i as f64 / r as f64 - width as f64) * rolloff;
            let window = (t.clamp(-zeros, zeros) * std::f64::consts::PI / zeros / 2.0).cos().powi(2);
            let x = std::f64::consts::PI * t;
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            (sinc * window * rolloff / r as f64) as f32
        })
        .collect();
    (filter, width, 2 * width * r)
}

impl LtxGpu<'_> {
    fn act(&self, st: &SafeTensors, p: &str) -> Result<Act> {
        let alpha = st.f32(&format!("{p}.act.alpha"))?;
        let beta = st.f32(&format!("{p}.act.beta"))?;
        let up = st.f32(&format!("{p}.upsample.filter"))?;
        let down = st.f32(&format!("{p}.downsample.lowpass.filter"))?;
        ensure!(up.len() == down.len(), "{p}: filters differ in length");
        Ok(Act {
            a: self.f32(&alpha.iter().map(|v| v.exp()).collect::<Vec<_>>())?,
            inv_b: self.f32(&beta.iter().map(|v| 1.0 / (v.exp() + 1e-9)).collect::<Vec<_>>())?,
            taps: up.len(),
            up: self.f32(&up)?,
            down: self.f32(&down)?,
        })
    }

    fn vocoder(&self, st: &SafeTensors, p: &str, rates: &[usize]) -> Result<Vocoder> {
        let mut stages = vec![];
        for (i, &rate) in rates.iter().enumerate() {
            let blocks = (0..3)
                .map(|j| {
                    let b = format!("{p}.resblocks.{}", i * 3 + j);
                    let dilations = [1usize, 3, 5];
                    let layers = (0..3)
                        .map(|l| {
                            Ok((
                                self.act(st, &format!("{b}.acts1.{l}"))?,
                                self.conv(st, &format!("{b}.convs1.{l}"))?,
                                dilations[l],
                                self.act(st, &format!("{b}.acts2.{l}"))?,
                                self.conv(st, &format!("{b}.convs2.{l}"))?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(AmpBlock { layers })
                })
                .collect::<Result<Vec<_>>>()?;
            stages.push((self.conv_transpose(st, &format!("{p}.ups.{i}"), rate)?, blocks));
        }
        Ok(Vocoder {
            pre: self.conv(st, &format!("{p}.conv_pre"))?,
            stages,
            post_act: self.act(st, &format!("{p}.act_post"))?,
            post: self.conv(st, &format!("{p}.conv_post"))?,
        })
    }

    pub fn load_audio_decoder(&self, path: &str) -> Result<AudioDecoder> {
        let st = SafeTensors::open(path).with_context(|| format!("opening {path}"))?;
        let conv = |p: &str| self.conv(&st, &format!("audio_vae.decoder.{p}.conv"));
        let res = |p: String| -> Result<Res> {
            let short = format!("{p}.nin_shortcut");
            let has = st.shape(&format!("audio_vae.decoder.{short}.conv.weight")).is_ok();
            Ok(Res { conv1: conv(&format!("{p}.conv1"))?, conv2: conv(&format!("{p}.conv2"))?, shortcut: has.then(|| conv(&short)).transpose()? })
        };
        let up = (0..3)
            .map(|level| {
                let blocks = (0..3).map(|i| res(format!("up.{level}.block.{i}"))).collect::<Result<Vec<_>>>()?;
                let upsample = if level > 0 { Some(conv(&format!("up.{level}.upsample.conv"))?) } else { None };
                Ok((blocks, upsample))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(AudioDecoder {
            conv_in: conv("conv_in")?,
            mid: [res("mid.block_1".into())?, res("mid.block_2".into())?],
            up,
            conv_out: conv("conv_out")?,
            mean: st.f32("audio_vae.per_channel_statistics.mean-of-means")?,
            std: st.f32("audio_vae.per_channel_statistics.std-of-means")?,
            vocoder: self.vocoder(&st, "vocoder.vocoder", &[5, 2, 2, 2, 2, 2])?,
            extension: self.vocoder(&st, "vocoder.bwe_generator", &[6, 5, 2, 2, 2])?,
            stft_basis: st.f32("vocoder.mel_stft.stft_fn.forward_basis")?,
            mel_basis: st.f32("vocoder.mel_stft.mel_basis")?,
        })
    }

    /// A norm over each token's channels, without weight.
    fn pixel_norm(&self, x: &Tensor) -> Result<Tensor> {
        let ones = self.f32(&vec![1.0; x.c])?;
        let out = self.alloc(x.tokens() * x.c)?;
        self.k("rmsnorm_m", &[(&x.buf, 0), (&ones, 0), (&out, 0)], &[x.c as u32, 1e-6f32.to_bits()], [x.tokens() as u32, 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: x.shape, c: x.c })
    }

    /// Causal in time (the height axis), centred in frequency.
    fn causal(&self, x: &Tensor, c: &Conv) -> Result<Tensor> {
        let k = c.kernel();
        self.apply_conv_at(x, c, [1; 3], [0, k[1] - 1, k[2] / 2])
    }

    fn audio_res(&self, x: Tensor, r: &Res) -> Result<Tensor> {
        let h = self.add_silu(&self.pixel_norm(&x)?, None)?;
        let h = self.causal(&h, &r.conv1)?;
        let h = self.add_silu(&self.pixel_norm(&h)?, None)?;
        let h = self.causal(&h, &r.conv2)?;
        let x = match &r.shortcut {
            Some(c) => self.causal(&x, c)?,
            None => x,
        };
        self.add(&h, &x)?;
        Ok(h)
    }

    /// `x += y`
    fn add(&self, x: &Tensor, y: &Tensor) -> Result<()> {
        ensure!(x.tokens() == y.tokens() && x.c == y.c, "shapes differ");
        let total = x.tokens() * x.c;
        self.k("na_add", &[(&x.buf, 0), (&y.buf, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    fn scale_clamp(&self, x: &Tensor, s: f32, lo: f32, hi: f32) -> Result<()> {
        let total = x.tokens() * x.c;
        self.k("dit_scale_clamp", &[(&x.buf, 0)], &[s.to_bits(), lo.to_bits(), hi.to_bits(), total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    fn resample_up(&self, x: &Tensor, filter: &CuBuf, k: usize, r: usize, pad: usize, left: usize, right: usize) -> Result<Tensor> {
        let (len, c) = (x.shape[2], x.c);
        let out_len = (len + 2 * pad - 1) * r + k - left - right;
        let total = out_len * c;
        let out = self.alloc(total)?;
        let consts = [c as u32, len as u32, k as u32, r as u32, pad as u32, left as u32, total as u32];
        self.k("dit_fir_up", &[(&x.buf, 0), (filter, 0), (&out, 0)], &consts, [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: [1, 1, out_len], c })
    }

    fn activate(&self, x: &Tensor, a: &Act) -> Result<Tensor> {
        let k = a.taps;
        // twice the rate with a Kaiser sinc ...
        let pad = k / 2 - 1;
        let up = self.resample_up(x, &a.up, k, 2, pad, pad * 2 + (k - 2) / 2, pad * 2 + (k - 1) / 2)?;
        let total = up.tokens() * up.c;
        self.k("dit_snake", &[(&up.buf, 0), (&a.a, 0), (&a.inv_b, 0)], &[up.c as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        // ... and back
        let len = up.shape[2];
        let (left, right) = (k / 2 - 1, k / 2);
        let out_len = (len + left + right - k) / 2 + 1;
        let total = out_len * x.c;
        let out = self.alloc(total)?;
        let consts = [x.c as u32, len as u32, k as u32, 2, left as u32, total as u32];
        self.k("dit_fir_down", &[(&up.buf, 0), (&a.down, 0), (&out, 0)], &consts, [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: [1, 1, out_len], c: x.c })
    }

    fn conv1d(&self, x: &Tensor, c: &Conv, dilation: usize) -> Result<Tensor> {
        self.apply_conv_at(x, c, [1, 1, dilation], [0, 0, dilation * (c.kernel()[2] / 2)])
    }

    /// `[frames, 128]` mel (both channels side by side) to `[samples, 2]`.
    fn vocode(&self, v: &Vocoder, mel: &[f32], frames: usize) -> Result<Tensor> {
        let x = Tensor { buf: self.f32(mel)?, shape: [1, 1, frames], c: 2 * MELS };
        self.vocode_tensor(v, &x)
    }

    /// [`Self::vocode`] for a spectrogram that is already on the device, `[frames, channels]`.
    fn vocode_tensor(&self, v: &Vocoder, x: &Tensor) -> Result<Tensor> {
        let mut x = self.conv1d(x, &v.pre, 1)?;
        for (up, amps) in &v.stages {
            x = self.apply_conv_transpose(&x, up)?;
            let mut sum: Option<Tensor> = None;
            for amp in amps {
                let mut y = Tensor { buf: self.rows(&x, 0, x.tokens())?, shape: x.shape, c: x.c };
                for (a1, c1, dilation, a2, c2) in &amp.layers {
                    let h = self.activate(&y, a1)?;
                    let h = self.conv1d(&h, c1, *dilation)?;
                    let h = self.activate(&h, a2)?;
                    let h = self.conv1d(&h, c2, 1)?;
                    self.add(&h, &y)?;
                    y = h;
                }
                match &sum {
                    Some(s) => self.add(s, &y)?,
                    None => sum = Some(y),
                }
            }
            x = sum.context("a stage without blocks")?;
            self.scale_clamp(&x, 1.0 / amps.len() as f32, f32::MIN, f32::MAX)?;
        }
        let x = self.activate(&x, &v.post_act)?;
        self.conv1d(&x, &v.post, 1)
    }

    /// `rows` rows of `x` from `first`.
    fn rows(&self, x: &Tensor, first: usize, rows: usize) -> Result<CuBuf> {
        let off: Vec<i32> = (first..first + rows).map(|i| (i * x.c) as i32).collect();
        self.gather(&x.buf, &off, x.c, 1)
    }

    /// The mel spectrogram `[frames, 128]` of a `[samples, 2]` 16 kHz waveform: a causal
    /// STFT through the file's windowed DFT basis, then its mel filter bank.
    fn mel(&self, d: &AudioDecoder, wave: &[f32], samples: usize) -> (Vec<f32>, usize) {
        let pad = FFT - HOP;
        let padded = samples.div_ceil(HOP) * HOP;
        let frames = (padded + pad - FFT) / HOP + 1;
        let bins = FFT / 2 + 1;
        let mut out = vec![0.0f32; frames * 2 * MELS];
        for ch in 0..2 {
            let mut signal = vec![0.0f32; pad + padded];
            for n in 0..samples {
                signal[pad + n] = wave[n * 2 + ch];
            }
            for t in 0..frames {
                let window = &signal[t * HOP..t * HOP + FFT];
                let dot = |row: usize| d.stft_basis[row * FFT..(row + 1) * FFT].iter().zip(window).map(|(a, b)| a * b).sum::<f32>();
                let magnitude: Vec<f32> = (0..bins).map(|b| dot(b).hypot(dot(bins + b))).collect();
                for m in 0..MELS {
                    let e: f32 = d.mel_basis[m * bins..(m + 1) * bins].iter().zip(&magnitude).map(|(a, b)| a * b).sum();
                    out[t * 2 * MELS + ch * MELS + m] = e.max(1e-5).ln();
                }
            }
        }
        (out, frames)
    }

    /// The stereo mel `[frames, 128]` of a sampler latent `[8, t, 16]`.
    pub fn audio_mel(&self, d: &AudioDecoder, latent: &[f32], t: usize) -> Result<(Vec<f32>, usize)> {
        const C: usize = 8;
        const F: usize = 16;
        ensure!(t > 0 && latent.len() == C * t * F, "latent is not [8, {t}, 16]");
        let mut x = Vec::with_capacity(latent.len());
        for time in 0..t {
            for f in 0..F {
                for c in 0..C {
                    let k = c * F + f;
                    x.push(latent[(c * t + time) * F + f] * d.std[k] + d.mean[k]);
                }
            }
        }
        let x = Tensor { buf: self.f32(&x)?, shape: [1, t, F], c: C };
        let mut x = self.causal(&x, &d.conv_in)?;
        for r in &d.mid {
            x = self.audio_res(x, r)?;
        }
        for (level, upsample) in d.up.iter().rev() {
            for r in level {
                x = self.audio_res(x, r)?;
            }
            if let Some(c) = upsample {
                let [_, time, freq] = x.shape;
                let mut off = Vec::with_capacity(4 * time * freq);
                for y in 0..2 * time {
                    for f in 0..2 * freq {
                        off.push((((y / 2) * freq + f / 2) * x.c) as i32);
                    }
                }
                let wide = Tensor { buf: self.gather(&x.buf, &off, x.c, 1)?, shape: [1, 2 * time, 2 * freq], c: x.c };
                let wide = self.causal(&wide, c)?;
                // the first row in time has no causal counterpart
                let row = wide.shape[2];
                let kept = self.rows(&wide, row, (wide.shape[1] - 1) * row)?;
                x = Tensor { buf: kept, shape: [1, wide.shape[1] - 1, wide.shape[2]], c: wide.c };
            }
        }
        let x = self.add_silu(&self.pixel_norm(&x)?, None)?;
        let y = self.causal(&x, &d.conv_out)?;
        let [_, frames, mels] = y.shape;
        ensure!(mels == MELS && y.c == 2, "decoder produced {mels} bins, {} channels", y.c);
        let out = self.download(&y.buf, frames * mels * 2)?;
        // the latent covers 4t - 3 frames
        let keep = (4 * t - 3).min(frames);
        let mut mel = vec![0.0f32; keep * 2 * MELS];
        for time in 0..keep {
            for c in 0..2 {
                for m in 0..MELS {
                    mel[time * 2 * MELS + c * MELS + m] = out[(time * MELS + m) * 2 + c];
                }
            }
        }
        Ok((mel, keep))
    }

    /// Sampler latent `[8, t, 16]` to interleaved stereo samples at [`SAMPLE_RATE`].
    pub fn decode_audio(&self, d: &AudioDecoder, latent: &[f32], t: usize) -> Result<Vec<f32>> {
        let (mel, frames) = self.audio_mel(d, latent, t)?;
        let low = self.vocode(&d.vocoder, &mel, frames)?;
        self.scale_clamp(&low, 1.0, -1.0, 1.0)?;
        let samples = low.shape[2];
        let out_len = samples * (SAMPLE_RATE / 16_000);
        // whole hops for the extension's spectrogram
        let padded = samples.div_ceil(HOP) * HOP;
        let mut wave = self.download(&low.buf, samples * 2)?;
        wave.resize(padded * 2, 0.0);
        let (mel, frames) = self.mel(d, &wave, padded);
        let high = self.vocode(&d.extension, &mel, frames)?;
        let (filter, pad, left) = hann_sinc(3);
        let base = Tensor { buf: self.f32(&wave)?, shape: [1, 1, padded], c: 2 };
        let skip = self.resample_up(&base, &self.f32(&filter)?, filter.len(), 3, pad, left, filter.len() - 3)?;
        ensure!(skip.shape == high.shape, "resampled {:?} against {:?}", skip.shape, high.shape);
        self.add(&high, &skip)?;
        self.scale_clamp(&high, 1.0, -1.0, 1.0)?;
        let mut out = self.download(&high.buf, high.tokens() * 2)?;
        out.truncate(out_len * 2);
        Ok(out)
    }
}

/// The BigVGAN decoder of the MiniMax-H3 audio autoencoder: latent frames of 32 channels to a
/// 32 kHz waveform, 800 samples a frame; the two stereo sides go through it one after the other.
pub struct MinimaxAudioDecoder {
    dec_in: Conv,
    vocoder: Vocoder,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl LtxGpu<'_> {
    /// An anti-aliased activation of the published file; a filter the file does not hold is made.
    fn minimax_act(&self, st: &SafeTensors, p: &str) -> Result<Act> {
        let alpha = st.f32(&format!("{p}.act.alpha"))?;
        let beta = st.f32(&format!("{p}.act.beta"))?;
        let taps = |name: String| -> Result<Vec<f32>> {
            if st.shape(&name).is_ok() {
                return st.f32(&name);
            }
            Ok(ojas_diffusion::minimax_audio::kaiser_sinc_filter(0.25, 0.3, 12))
        };
        let up = taps(format!("{p}.upsample.filter"))?;
        let down = taps(format!("{p}.downsample.lowpass.filter"))?;
        ensure!(up.len() == down.len(), "{p}: filters differ in length");
        Ok(Act {
            a: self.f32(&alpha.iter().map(|v| v.exp()).collect::<Vec<_>>())?,
            inv_b: self.f32(&beta.iter().map(|v| 1.0 / (v.exp() + 1e-9)).collect::<Vec<_>>())?,
            taps: up.len(),
            up: self.f32(&up)?,
            down: self.f32(&down)?,
        })
    }

    pub fn load_minimax_audio_decoder(&self, path: &str) -> Result<MinimaxAudioDecoder> {
        let st = SafeTensors::open(path).with_context(|| format!("opening {path}"))?;
        let rates = ojas_diffusion::minimax_audio::UPSAMPLE_RATES;
        let mut stages = vec![];
        for (i, &rate) in rates.iter().enumerate() {
            let blocks = (0..3)
                .map(|j| {
                    let b = format!("decoder.resblocks.{}", i * 3 + j);
                    let layers = (0..3)
                        .map(|l| {
                            Ok((
                                self.minimax_act(&st, &format!("{b}.activations.{}", 2 * l))?,
                                self.conv_f32(&st, &format!("{b}.convs1.{l}"))?,
                                [1usize, 3, 5][l],
                                self.minimax_act(&st, &format!("{b}.activations.{}", 2 * l + 1))?,
                                self.conv_f32(&st, &format!("{b}.convs2.{l}"))?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(AmpBlock { layers })
                })
                .collect::<Result<Vec<_>>>()?;
            stages.push((self.conv_transpose_f32(&st, &format!("decoder.ups.{i}.0"), rate)?, blocks));
        }
        let vocoder = Vocoder { pre: self.conv_f32(&st, "decoder.conv_pre")?, stages, post_act: self.minimax_act(&st, "decoder.activation_post")?, post: self.conv_f32(&st, "decoder.conv_post")? };
        Ok(MinimaxAudioDecoder { dec_in: self.conv_f32(&st, "dec_in_proj")?, vocoder, mean: st.f32("latents_mean")?, std: st.f32("latents_std")? })
    }

    /// `z` is `[32][2][frames]`, as the sampler leaves it; the waveform is `[2][frames * 800]`,
    /// in `-1..=1`.
    pub fn decode_minimax_audio(&self, d: &MinimaxAudioDecoder, z: &[f32], frames: usize) -> Result<Vec<f32>> {
        let ch = d.mean.len();
        ensure!(frames > 0 && z.len() == ch * 2 * frames, "{} values for a latent of {ch} x 2 x {frames}", z.len());
        let mut out = Vec::with_capacity(2 * frames * 800);
        for side in 0..2 {
            let rows: Vec<f32> = (0..frames).flat_map(|t| (0..ch).map(move |c| (c, t))).map(|(c, t)| z[(c * 2 + side) * frames + t] * d.std[c] + d.mean[c]).collect();
            let x = Tensor { buf: self.f32(&rows)?, shape: [1, 1, frames], c: ch };
            let x = self.conv1d(&x, &d.dec_in, 1)?;
            let wave = self.vocode_tensor(&d.vocoder, &x)?;
            self.scale_clamp(&wave, 1.0, -1.0, 1.0)?;
            ensure!(wave.c == 1, "the decoder ends in {} channels", wave.c);
            out.extend(self.download(&wave.buf, wave.tokens())?);
        }
        Ok(out)
    }
}

struct Snake {
    a: CuBuf,
    inv_b: CuBuf,
}

struct EncUnit {
    s1: Snake,
    c1: Conv,
    s2: Snake,
    c2: Conv,
    dilation: usize,
}

/// The convolutional encoder of the MiniMax-H3 audio autoencoder: a waveform of one side to
/// `latent_dim` channels, 800 samples a frame. The attention head after it is
/// `ojas_diffusion::minimax_audio::AudioVae::encode_with`'s, on the host.
pub struct MinimaxAudioEncoder {
    first: Conv,
    blocks: Vec<(Vec<EncUnit>, Snake, Conv, usize)>,
    last_snake: Snake,
    last: Conv,
}

impl LtxGpu<'_> {
    fn enc_snake(&self, st: &SafeTensors, p: &str) -> Result<Snake> {
        let alpha = st.f32(&format!("{p}.alpha"))?;
        Ok(Snake { a: self.f32(&alpha)?, inv_b: self.f32(&alpha.iter().map(|a| 1.0 / (a + 1e-9)).collect::<Vec<_>>())? })
    }

    pub fn load_minimax_audio_encoder(&self, path: &str) -> Result<MinimaxAudioEncoder> {
        let st = SafeTensors::open(path).with_context(|| format!("opening {path}"))?;
        let strides = ojas_diffusion::minimax_audio::ENCODER_STRIDES;
        let mut blocks = vec![];
        for (i, &stride) in strides.iter().enumerate() {
            let b = format!("encoder.block.{}.block", i + 1);
            let units = [1usize, 3, 9]
                .iter()
                .enumerate()
                .map(|(n, &dilation)| {
                    Ok(EncUnit {
                        s1: self.enc_snake(&st, &format!("{b}.{n}.block.0"))?,
                        c1: self.conv_f32(&st, &format!("{b}.{n}.block.1"))?,
                        s2: self.enc_snake(&st, &format!("{b}.{n}.block.2"))?,
                        c2: self.conv_f32(&st, &format!("{b}.{n}.block.3"))?,
                        dilation,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            blocks.push((units, self.enc_snake(&st, &format!("{b}.3"))?, self.conv_f32(&st, &format!("{b}.4"))?, stride));
        }
        let n = strides.len() + 1;
        Ok(MinimaxAudioEncoder {
            first: self.conv_f32(&st, "encoder.block.0")?,
            blocks,
            last_snake: self.enc_snake(&st, &format!("encoder.block.{n}"))?,
            last: self.conv_f32(&st, &format!("encoder.block.{}", n + 1))?,
        })
    }

    /// `x` through snake: a new tensor.
    fn snaked(&self, x: &Tensor, s: &Snake) -> Result<Tensor> {
        let total = x.tokens() * x.c;
        let out = self.zeros(total)?;
        self.k("na_add", &[(&out, 0), (&x.buf, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        self.k("dit_snake", &[(&out, 0), (&s.a, 0), (&s.inv_b, 0)], &[x.c as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(Tensor { buf: out, shape: x.shape, c: x.c })
    }

    /// One side's waveform (`frames * 800` samples) to the encoder's output `[latent_dim][frames]`.
    pub fn encode_minimax_audio_conv(&self, e: &MinimaxAudioEncoder, wave: &[f32]) -> Result<Vec<f32>> {
        let len = wave.len();
        let x = Tensor { buf: self.f32(wave)?, shape: [1, 1, len], c: 1 };
        let mut x = self.conv1d(&x, &e.first, 1)?;
        for (units, snake, down, stride) in &e.blocks {
            for u in units {
                let y = self.snaked(&x, &u.s1)?;
                let y = self.conv1d(&y, &u.c1, u.dilation)?;
                let y = self.snaked(&y, &u.s2)?;
                let y = self.conv1d(&y, &u.c2, 1)?;
                self.add(&x, &y)?;
            }
            let y = self.snaked(&x, snake)?;
            x = self.conv1d_strided(&y, down, *stride, stride.div_ceil(2))?;
        }
        let y = self.snaked(&x, &e.last_snake)?;
        let y = self.conv1d(&y, &e.last, 1)?;
        let (frames, c) = (y.shape[2], y.c);
        let v = self.download(&y.buf, frames * c)?;
        Ok((0..c).flat_map(|k| (0..frames).map(move |t| (k, t))).map(|(k, t)| v[t * c + k]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
        (n / d).sqrt()
    }

    /// `[channels, len]` (and `[channels, time, mels]`) references to channel-last.
    fn last(v: &[f32], c: usize) -> Vec<f32> {
        let n = v.len() / c;
        (0..n).flat_map(|i| (0..c).map(move |k| v[k * n + i])).collect()
    }

    /// `OJAS_LTX_AUDIO_VAE` is the audio autoencoder file, `OJAS_LTX_DUMP` a folder with
    /// `audio_decoder.safetensors` from `tools/ltx/reference_vae.py`.
    #[test]
    #[ignore]
    fn audio_decoder_matches_the_reference() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_LTX_AUDIO_VAE"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let d = ltx.load_audio_decoder(&file).unwrap();
        let r = SafeTensors::open(&format!("{dir}/audio_decoder.safetensors")).unwrap();
        let latent = r.f32("latent").unwrap();
        let t = r.shape("latent").unwrap()[2];
        let (mel, frames) = ltx.audio_mel(&d, &latent, t).unwrap();
        // the reference holds [1, 2, frames, 64]
        let want = r.f32("mel").unwrap();
        let want: Vec<f32> = (0..frames).flat_map(|f| (0..2).flat_map(move |c| (0..MELS).map(move |m| (c, f, m)))).map(|(c, f, m)| want[(c * frames + f) * MELS + m]).collect();
        eprintln!("mel {frames} frames: rel-L2 {:.5}", rel_l2(&mel, &want));
        let low = ltx.vocode(&d.vocoder, &mel, frames).unwrap();
        ltx.scale_clamp(&low, 1.0, -1.0, 1.0).unwrap();
        let got = ltx.download(&low.buf, low.tokens() * 2).unwrap();
        let want_low = last(&r.f32("low").unwrap(), 2);
        eprintln!("16 kHz: {} samples (reference {}), rel-L2 {:.5}", got.len() / 2, want_low.len() / 2, rel_l2(&got, &want_low));
        let want = last(&r.f32("waveform").unwrap(), 2);
        assert!(want.iter().any(|v| *v != 0.0), "reference is empty");
        for _ in 0..2 {
            let clock = std::time::Instant::now();
            let wave = ltx.decode_audio(&d, &latent, t).unwrap();
            eprintln!("48 kHz: {} samples (reference {}), rel-L2 {:.5} in {:.2?}", wave.len() / 2, want.len() / 2, rel_l2(&wave, &want), clock.elapsed());
        }
    }

    /// `OJAS_LTX23_AUDIO` is the output folder of `tools/ltx/audio23_reference.py golden`: a tiny audio autoencoder and
    /// vocoders with the released layout (names as in the one-file 2.3 checkpoint), from the reference implementation's `AudioVAE`.
    #[test]
    #[ignore]
    fn ltx23_audio_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_LTX23_AUDIO") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let d = ltx.load_audio_decoder(&format!("{dir}/audio23.safetensors")).unwrap();
        let r = SafeTensors::open(&format!("{dir}/audio23.io.safetensors")).unwrap();
        let latent = r.f32("latent").unwrap();
        let t = r.shape("latent").unwrap()[2];
        let (mel, frames) = ltx.audio_mel(&d, &latent, t).unwrap();
        let want = r.f32("mel").unwrap();
        let want: Vec<f32> = (0..frames).flat_map(|f| (0..2).flat_map(move |c| (0..MELS).map(move |m| (c, f, m)))).map(|(c, f, m)| want[(c * frames + f) * MELS + m]).collect();
        let e_mel = rel_l2(&mel, &want);
        let low = ltx.vocode(&d.vocoder, &mel, frames).unwrap();
        ltx.scale_clamp(&low, 1.0, -1.0, 1.0).unwrap();
        let got = ltx.download(&low.buf, low.tokens() * 2).unwrap();
        let want_low = last(&r.f32("low").unwrap(), 2);
        let e_low = rel_l2(&got, &want_low);
        let wave = ltx.decode_audio(&d, &latent, t).unwrap();
        let want = last(&r.f32("waveform").unwrap(), 2);
        assert_eq!(wave.len(), want.len(), "samples");
        let e_wave = rel_l2(&wave, &want);
        eprintln!("2.3 audio: mel {frames} frames {e_mel:.2e}, 16 kHz {} samples {e_low:.2e}, 48 kHz {} samples {e_wave:.2e}", want_low.len() / 2, want.len() / 2);
        assert!(e_mel < 0.02 && e_low < 0.02 && e_wave < 0.02);
        // from a one-file checkpoint (`tools/ltx/onefile23.py`): the `audio_vae.` and `vocoder.` names are where they were
        if let Ok(one) = std::env::var("OJAS_LTX23_ONEFILE") {
            let d = ltx.load_audio_decoder(&one).unwrap();
            let e = rel_l2(&ltx.decode_audio(&d, &latent, t).unwrap(), &want);
            eprintln!("2.3 audio from one file {one}: waveform {e:.2e}");
            assert!(e < 0.02);
        }
    }

    /// `OJAS_MINIMAX_AUDIO_REF` is the folder `tools/minimax/audio_reference.py` wrote.
    #[test]
    #[ignore]
    fn minimax_audio_decoder_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_AUDIO_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let d = ltx.load_minimax_audio_decoder(&format!("{dir}/weights.safetensors")).unwrap();
        let r = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        let z = r.f32("z").unwrap();
        let frames = r.shape("z").unwrap()[3];
        let got = ltx.decode_minimax_audio(&d, &z, frames).unwrap();
        let want = r.f32("decoded").unwrap();
        assert_eq!(got.len(), want.len());
        let err = rel_l2(&got, &want);
        eprintln!("MiniMax audio decoder on the card against the reference implementation: rel-L2 {err:.2e}");
        // the convolutions run as f32 products on the card; the host is within 1.3e-5 of the reference
        assert!(err < 5e-3, "{err}");
    }

    #[test]
    #[ignore]
    fn minimax_audio_encoder_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_AUDIO_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let file = format!("{dir}/weights.safetensors");
        let e = ltx.load_minimax_audio_encoder(&file).unwrap();
        let host = ojas_diffusion::minimax_audio::AudioVae::open(&file).unwrap();
        let r = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        let wave = r.f32("wave").unwrap();
        let len = r.shape("wave").unwrap()[2];
        let got = host.encode_with(&wave, len, &mut |x| ltx.encode_minimax_audio_conv(&e, &x.data)).unwrap();
        let want = r.f32("encoded").unwrap();
        assert_eq!(got.len(), want.len());
        let err = rel_l2(&got, &want);
        eprintln!("MiniMax audio encoder on the card against the reference implementation: rel-L2 {err:.2e}");
        assert!(err < 5e-3, "{err}");
    }
}
