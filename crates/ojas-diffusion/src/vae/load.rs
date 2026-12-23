//! The networks of a file, found by its tensor names and shapes.

use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;

use super::*;
use crate::source::Source;

/// Where the tensors come from: an open safetensors file, or the part of a checkpoint under a
/// prefix (`first_stage_model.`).
pub struct Weights(Source);

impl Weights {
    pub fn open(path: &str) -> Result<Self> {
        Self::under(Arc::new(SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?), "")
    }

    pub fn under(file: Arc<SafeIndex>, prefix: &str) -> Result<Self> {
        Ok(Weights(Source::under(file, prefix)?))
    }

    fn has(&self, name: &str) -> bool {
        self.0.has(name)
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        self.0.shape(name)
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.0.f32(name)
    }

    /// How many of `{prefix}.0`, `{prefix}.1`, ... exist.
    fn count(&self, prefix: &str) -> usize {
        self.0.count(prefix)
    }

    /// The `[out, in, kt, kh, kw]` of a convolution's weight.
    fn dims(&self, prefix: &str) -> Result<[usize; 5]> {
        let s = self.shape(&format!("{prefix}.weight"))?;
        Ok(match s[..] {
            [o, i, h, w] => [o, i, 1, h, w],
            [o, i, t, h, w] => [o, i, t, h, w],
            _ => bail!("{prefix}: a convolution of {} dimensions", s.len()),
        })
    }
}

struct Loader<'a, B: Backend> {
    b: &'a B,
    w: &'a Weights,
    slots: usize,
    /// The image coders carry their features divided by this. Every branch starts with a group
    /// norm, so dividing what the convolutions write (and the norms' `eps` by its square) gives
    /// the same picture, from features that stay inside half precision.
    down: f32,
}

/// [`Loader::down`] for the four-channel autoencoders: SDXL's reaches past 65504, the largest half.
const FOUR_CHANNEL_DOWN: f32 = 32.0;

impl<B: Backend> Loader<'_, B> {
    fn def(&self, prefix: &str, stride: usize, stride_t: usize) -> Result<ConvDef> {
        let dims = self.w.dims(prefix)?;
        let weight = self.w.f32(&format!("{prefix}.weight"))?;
        ensure!(weight.len() == dims.iter().product::<usize>(), "{prefix}: weight size");
        let bias = self.w.f32(&format!("{prefix}.bias"))?;
        ensure!(bias.len() == dims[0], "{prefix}: bias size");
        ensure!(dims[3] == dims[4] && (dims[3] == 1 || dims[3] == 3), "{prefix}: a kernel of {}x{}", dims[3], dims[4]);
        Ok(ConvDef { weight, dims, bias, stride, stride_t, centred: false })
    }

    fn conv(&self, prefix: &str) -> Result<B::Conv> {
        self.b.conv_def(self.def(prefix, 1, 1)?)
    }

    /// A convolution that writes features read from a norm: its result divided by `down`.
    fn writes(&self, prefix: &str) -> Result<B::Conv> {
        let mut def = self.def(prefix, 1, 1)?;
        def.weight.iter_mut().chain(&mut def.bias).for_each(|v| *v /= self.down);
        self.b.conv_def(def)
    }

    /// A convolution from features to features: only the bias is to divide.
    fn carries(&self, prefix: &str, stride: usize) -> Result<B::Conv> {
        let mut def = self.def(prefix, stride, 1)?;
        def.bias.iter_mut().for_each(|v| *v /= self.down);
        self.b.conv_def(def)
    }

    fn optional(&self, prefix: &str) -> Result<Option<B::Conv>> {
        self.w.has(&format!("{prefix}.weight")).then(|| self.conv(prefix)).transpose()
    }

    fn slot(&mut self) -> usize {
        self.slots += 1;
        self.slots - 1
    }

    fn group(&self, prefix: &str) -> Result<B::Norm> {
        let (weight, bias) = (self.w.f32(&format!("{prefix}.weight"))?, self.w.f32(&format!("{prefix}.bias"))?);
        ensure!(weight.len() % 32 == 0, "{prefix}: {} channels in 32 groups", weight.len());
        self.b.norm_def(NormDef::Group { weight, bias, groups: 32, eps: 1e-6 / (self.down * self.down) })
    }

    fn rms(&self, prefix: &str) -> Result<B::Norm> {
        self.b.norm_def(NormDef::Rms { weight: self.w.f32(&format!("{prefix}.gamma"))? })
    }

    fn image_res(&mut self, p: &str) -> Result<Module<B>> {
        let slots = [self.slot(), self.slot()];
        Ok(Module::Res(
            Res {
                norm1: self.group(&format!("{p}.norm1"))?,
                conv1: self.writes(&format!("{p}.conv1"))?,
                norm2: self.group(&format!("{p}.norm2"))?,
                conv2: self.writes(&format!("{p}.conv2"))?,
                shortcut: if self.w.has(&format!("{p}.nin_shortcut.weight")) { Some(self.carries(&format!("{p}.nin_shortcut"), 1)?) } else { None },
            },
            slots,
        ))
    }

    fn image_attention(&self, p: &str) -> Result<Module<B>> {
        Ok(Module::Attention(Attention {
            norm: self.group(&format!("{p}.norm"))?,
            q: self.conv(&format!("{p}.q"))?,
            k: self.conv(&format!("{p}.k"))?,
            v: self.conv(&format!("{p}.v"))?,
            out: self.writes(&format!("{p}.proj_out"))?,
        }))
    }

    fn image_middle(&mut self, p: &str) -> Result<Stage<B>> {
        let modules = vec![self.image_res(&format!("{p}.block_1"))?, self.image_attention(&format!("{p}.attn_1"))?, self.image_res(&format!("{p}.block_2"))?];
        Ok(Stage { modules, up: None, down: None })
    }

    fn image_level(&mut self, p: &str) -> Result<Vec<Module<B>>> {
        let mut modules = vec![];
        for j in 0..self.w.count(&format!("{p}.block")) {
            modules.push(self.image_res(&format!("{p}.block.{j}"))?);
            if self.w.has(&format!("{p}.attn.{j}.q.weight")) {
                modules.push(self.image_attention(&format!("{p}.attn.{j}"))?);
            }
        }
        Ok(modules)
    }

    fn image_coder(&mut self, p: &str, decoder: bool) -> Result<Coder<B>> {
        self.slots = 0;
        let conv_in = (self.writes(&format!("{p}.conv_in"))?, self.slot());
        let mut stages = vec![];
        if decoder {
            stages.push(self.image_middle(&format!("{p}.mid"))?);
            for i in (0..self.w.count(&format!("{p}.up"))).rev() {
                let level = format!("{p}.up.{i}");
                let mut modules = self.image_level(&level)?;
                if self.w.has(&format!("{level}.upsample.conv.weight")) {
                    modules.push(Module::Up { time: None, conv: self.carries(&format!("{level}.upsample.conv"), 1)? });
                }
                stages.push(Stage { modules, up: None, down: None });
            }
        } else {
            for i in 0..self.w.count(&format!("{p}.down")) {
                let level = format!("{p}.down.{i}");
                let mut modules = self.image_level(&level)?;
                if self.w.has(&format!("{level}.downsample.conv.weight")) {
                    let conv = self.carries(&format!("{level}.downsample.conv"), 2)?;
                    modules.push(Module::Down { conv, time: None });
                }
                stages.push(Stage { modules, up: None, down: None });
            }
            stages.push(self.image_middle(&format!("{p}.mid"))?);
        }
        let norm_out = self.group(&format!("{p}.norm_out"))?;
        let conv_out = (self.conv(&format!("{p}.conv_out"))?, self.slot());
        Ok(Coder { conv_in, stages, norm_out, conv_out, slots: self.slots })
    }

    fn wan_res(&mut self, p: &str) -> Result<Module<B>> {
        let slots = [self.slot(), self.slot()];
        Ok(Module::Res(
            Res {
                norm1: self.rms(&format!("{p}.residual.0"))?,
                conv1: self.conv(&format!("{p}.residual.2"))?,
                norm2: self.rms(&format!("{p}.residual.3"))?,
                conv2: self.conv(&format!("{p}.residual.6"))?,
                shortcut: self.optional(&format!("{p}.shortcut"))?,
            },
            slots,
        ))
    }

    /// One attention block: queries, keys and values are one convolution in the file.
    fn wan_attention(&self, p: &str) -> Result<Module<B>> {
        let all = self.def(&format!("{p}.to_qkv"), 1, 1)?;
        let c = all.dims[1];
        ensure!(all.dims[0] == 3 * c, "{p}: {} values for q, k and v of {c}", all.dims[0]);
        let part = |i: usize| {
            let per = all.weight.len() / 3;
            self.b.conv_def(ConvDef {
                weight: all.weight[i * per..(i + 1) * per].to_vec(),
                dims: [c, c, all.dims[2], all.dims[3], all.dims[4]],
                bias: all.bias[i * c..(i + 1) * c].to_vec(),
                stride: 1,
                stride_t: 1,
                centred: false,
            })
        };
        Ok(Module::Attention(Attention { norm: self.rms(&format!("{p}.norm"))?, q: part(0)?, k: part(1)?, v: part(2)?, out: self.conv(&format!("{p}.proj"))? }))
    }

    /// The module at `p`, whichever it is. `down`: resampling goes down.
    fn wan_module(&mut self, p: &str, down: bool) -> Result<Module<B>> {
        if self.w.has(&format!("{p}.residual.2.weight")) {
            return self.wan_res(p);
        }
        if self.w.has(&format!("{p}.to_qkv.weight")) {
            return self.wan_attention(p);
        }
        ensure!(self.w.has(&format!("{p}.resample.1.weight")), "{p} is no module this knows");
        let time_name = format!("{p}.time_conv");
        let time = match self.w.has(&format!("{time_name}.weight")) {
            true => {
                let conv = self.b.conv_def(self.def(&time_name, 1, if down { 2 } else { 1 })?)?;
                Some((conv, self.slot()))
            }
            false => None,
        };
        let resample = format!("{p}.resample.1");
        Ok(if down {
            Module::Down { conv: self.b.conv_def(self.def(&resample, 2, 1)?)?, time }
        } else {
            Module::Up { time, conv: self.conv(&resample)? }
        })
    }

    fn wan_coder(&mut self, p: &str, down: bool) -> Result<Coder<B>> {
        self.slots = 0;
        let conv_in = (self.conv(&format!("{p}.conv1"))?, self.slot());
        let middle = |l: &mut Self| -> Result<Stage<B>> {
            let modules = (0..3).map(|i| l.wan_module(&format!("{p}.middle.{i}"), down)).collect::<Result<_>>()?;
            Ok(Stage { modules, up: None, down: None })
        };
        let mut stages = vec![];
        if !down {
            stages.push(middle(self)?);
        }
        let list = if down { "downsamples" } else { "upsamples" };
        let top = format!("{p}.{list}");
        for i in 0..self.w.count(&top) {
            let s = format!("{top}.{i}");
            let inner = format!("{s}.{list}");
            let n = self.w.count(&inner);
            if n == 0 {
                // Wan 2.1: a flat list of modules
                stages.push(Stage { modules: vec![self.wan_module(&s, down)?], up: None, down: None });
                continue;
            }
            // Wan 2.2: blocks of modules with a shortcut around each
            let modules = (0..n).map(|j| self.wan_module(&format!("{inner}.{j}"), down)).collect::<Result<Vec<_>>>()?;
            let c = self.w.dims(&format!("{inner}.0.residual.2"))?[0];
            let last = format!("{inner}.{}", n - 1);
            let resampled = self.w.has(&format!("{last}.resample.1.weight"));
            let ft = if self.w.has(&format!("{last}.time_conv.weight")) { 2 } else { 1 };
            let cut = Shortcut { c, ft, fs: if resampled { 2 } else { 1 } };
            stages.push(Stage { modules, up: (!down && resampled).then_some(cut), down: down.then_some(cut) });
        }
        if down {
            stages.push(middle(self)?);
        }
        let norm_out = self.rms(&format!("{p}.head.0"))?;
        let conv_out = (self.conv(&format!("{p}.head.2"))?, self.slot());
        Ok(Coder { conv_in, stages, norm_out, conv_out, slots: self.slots })
    }
}

impl<B: Backend> Vae<B> {
    /// The autoencoder of `file`, its decoder and/or its encoder.
    pub fn load(b: &B, file: &str, decoder: bool, encoder: bool) -> Result<Self> {
        Self::load_from(b, &Weights::open(file)?, decoder, encoder).with_context(|| format!("the autoencoder of {file}"))
    }

    /// [`Self::load`] from weights already open.
    pub fn load_from(b: &B, w: &Weights, decoder: bool, encoder: bool) -> Result<Self> {
        let mut l = Loader { b, w, slots: 0, down: 1.0 };
        if w.has("decoder.middle.0.residual.2.weight") || w.has("encoder.middle.0.residual.2.weight") {
            let nested = w.has("decoder.upsamples.0.upsamples.0.residual.2.weight") || w.has("encoder.downsamples.0.downsamples.0.residual.2.weight");
            let z = w.dims("conv2")?[1];
            let out = w.dims("decoder.head.2")?;
            let image_in = w.dims("encoder.conv1")?[1];
            // a Wan 2.2 file folds 2x2 pixels into channels and convolves over time; Qwen-Image
            // 2.1 does neither
            let patch = if nested && out[2] > 1 { 2 } else { 1 };
            let colours = image_in / (patch * patch);
            let count = |p: &str, inner: &str, what: &str| -> usize {
                (0..w.count(p))
                    .map(|i| {
                        let s = format!("{p}.{i}");
                        match w.count(&format!("{s}.{inner}")) {
                            0 => usize::from(w.has(&format!("{s}.{what}.weight"))),
                            n => (0..n).filter(|j| w.has(&format!("{s}.{inner}.{j}.{what}.weight"))).count(),
                        }
                    })
                    .sum()
            };
            let ups = count("decoder.upsamples", "upsamples", "resample.1");
            let times = count("decoder.upsamples", "upsamples", "time_conv");
            let temporal = out[2] > 1;
            return Ok(Vae {
                family: if nested { Family::Wan22 } else { Family::Wan21 },
                decoder: decoder.then(|| l.wan_coder("decoder", false)).transpose()?,
                encoder: encoder.then(|| l.wan_coder("encoder", true)).transpose()?,
                pre: decoder.then(|| l.conv("conv2")).transpose()?,
                post: encoder.then(|| l.conv("conv1")).transpose()?,
                norm: None,
                z,
                patch,
                colours,
                scale: patch << ups,
                time_scale: if temporal { 1 << times } else { 1 },
            });
        }
        ensure!(w.has("decoder.conv_in.weight"), "no autoencoder this knows");
        let norm = match w.has("bn.running_mean") {
            true => Some((w.f32("bn.running_mean")?, w.f32("bn.running_var")?)),
            false => None,
        };
        let either = |a: &str, b: &str| if w.has(&format!("{a}.weight")) { a.to_string() } else { b.to_string() };
        let z = w.dims("decoder.conv_in")?[1];
        if z == 4 {
            l.down = FOUR_CHANNEL_DOWN;
        }
        let levels = w.count("decoder.up");
        ensure!(levels > 0, "no upsampling levels");
        Ok(Vae {
            family: if norm.is_some() { Family::Flux2 } else { Family::Image },
            decoder: decoder.then(|| l.image_coder("decoder", true)).transpose()?,
            encoder: encoder.then(|| l.image_coder("encoder", false)).transpose()?,
            pre: if decoder { l.optional(&either("post_quant_conv", "decoder.post_quant_conv"))? } else { None },
            post: if encoder { l.optional(&either("quant_conv", "encoder.quant_conv"))? } else { None },
            z: if norm.is_some() { 4 * z } else { z },
            patch: 1,
            colours: w.dims("decoder.conv_out")?[0],
            scale: (1 << (levels - 1)) * if norm.is_some() { 2 } else { 1 },
            time_scale: 1,
            norm,
        })
    }
}
