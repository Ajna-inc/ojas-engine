//! ControlNet of the SD family (SD 1.5, SD 2, SDXL): the UNet's way down with a hint added after its first
//! convolution, and a 1 x 1 convolution on each feature it hands on, the last one on the middle block's.
//! The files come in latent-diffusion's names (`input_hint_block`, `zero_convs`, `middle_block_out`, under
//! `control_model.` or none) or in the reference library's (`controlnet_cond_embedding`, `controlnet_down_blocks`).
//!
//! What the network gives is what the reference pipeline's ControlNet class gives to the UNet: one residual for each
//! input block and one for the middle block, before they are scaled by the strength.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;

use super::{interleave, planar, Backend, ConvId, ConvKind, Input, Loader, UNet};
use crate::ltx::embed::timestep_embedding;
use crate::source::{Place, Source};
use crate::vae::Shape;

pub(super) struct Parts {
    hint: Vec<ConvId>,
    zero: Vec<ConvId>,
    mid_out: ConvId,
}

impl Parts {
    pub(super) fn load<B: Backend>(l: &mut Loader<B>) -> Result<Parts> {
        for union in ["task_embedding", "control_add_embedding.linear_1.weight", "spatial_ch_projs.weight"] {
            ensure!(!l.w.has(union), "a union ControlNet ({union}) is not supported: it takes several hints through a transformer");
        }
        ensure!(l.w.shape("input_hint_block.0.weight")?[1] == 3, "a ControlNet whose hint has {} channels (3 are taken)", l.w.shape("input_hint_block.0.weight")?[1]);
        let n = (0..).take_while(|k| l.w.has(&format!("input_hint_block.{}.weight", 2 * k))).count();
        ensure!(n >= 2, "a ControlNet whose hint goes through {n} convolutions");
        // the first convolution keeps the size, a pair of the same width and one that halves follow, and the last
        // one hands the hint to the first level
        let hint = (0..n)
            .map(|k| l.conv(format!("input_hint_block.{}", 2 * k), if k >= 2 && k + 1 < n && k % 2 == 0 { ConvKind::Down } else { ConvKind::Plain }))
            .collect::<Result<Vec<_>>>()?;
        let blocks = l.net.input.len();
        let zero = (0..blocks).map(|i| l.conv(format!("zero_convs.{i}.0"), ConvKind::Plain)).collect::<Result<Vec<_>>>()?;
        let mid_out = l.conv("middle_block_out.0".into(), ConvKind::Plain)?;
        Ok(Parts { hint, zero, mid_out })
    }
}

impl<B: Backend> UNet<B> {
    /// If this is a ControlNet.
    pub fn is_control(&self) -> bool {
        self.control.is_some()
    }

    /// How many residuals it gives: one for each input block and the middle block's.
    pub fn control_count(&self) -> usize {
        self.input.len() + 1
    }

    /// The residuals for a batch of latents: a feature for each input block and the middle block's, each
    /// `[batch][channels][height][width]`, with their channels and sides. `hint` is `[batch][3][h][w]` of eight
    /// times the latent's sides, in 0..1 as the reference pipeline hands it.
    pub fn control_residuals(&self, b: &B, x: &Input, hint: &[f32]) -> Result<Vec<(Vec<f32>, [usize; 3])>> {
        let guide = self.control_guide(b, x.batch, x.height, x.width, hint)?;
        let tensors = self.control_tensors(b, x, &guide)?;
        tensors
            .iter()
            .map(|r| {
                let s = b.shape(r);
                Ok((planar(&b.download(r)?, s), [s.c, s.h, s.w]))
            })
            .collect()
    }

    /// What the hint becomes at the first level: it does not change from one step to the next.
    pub fn control_guide(&self, b: &B, batch: usize, height: usize, width: usize, hint: &[f32]) -> Result<B::T> {
        let parts = self.control.as_ref().context("not a ControlNet")?;
        ensure!(batch > 0 && height > 0 && width > 0 && hint.len() == batch * 3 * 64 * height * width, "a hint of {} values is not {batch} pictures of 3x{}x{}", hint.len(), 8 * height, 8 * width);
        let side = Shape::new(batch, 8 * height, 8 * width, 3);
        let mut guide = b.upload(&interleave(hint, side), side)?;
        for (i, id) in parts.hint.iter().enumerate() {
            guide = b.conv(&guide, &self.convs[id.0].2, None)?;
            if i + 1 < parts.hint.len() {
                guide = b.silu(guide)?;
            }
        }
        Ok(guide)
    }

    /// [`Self::control_residuals`] left where the backend keeps them, from a hint's [`Self::control_guide`].
    pub fn control_tensors(&self, b: &B, x: &Input, guide: &B::T) -> Result<Vec<B::T>> {
        let (c, parts) = (&self.config, self.control.as_ref().context("not a ControlNet")?);
        ensure!(x.batch > 0 && x.height > 0 && x.width > 0 && x.latent.len() == x.batch * c.channels_in * x.height * x.width, "a latent of {} values is not {}x{}x{}x{}", x.latent.len(), x.batch, c.channels_in, x.height, x.width);
        ensure!(b.shape(guide).t == x.batch, "a hint for {} pictures, {} latents", b.shape(guide).t, x.batch);
        ensure!(x.steps.len() == x.batch, "{} noise levels for {} latents", x.steps.len(), x.batch);
        // a network without cross-attention reads no text: the rows given are not looked at
        ensure!(c.context == 0 || !x.context.is_empty() && x.context.len() % (x.batch * c.context) == 0, "the text is not {} rows of {}", x.batch, c.context);
        ensure!(x.vector.map(<[f32]>::len) == c.vector.map(|v| v * x.batch), "this model takes {:?} values a latent beside the text", c.vector);

        let vector = |v: &[f32], width: usize| b.upload(v, Shape::new(x.batch, 1, 1, width));
        let two = |v: &B::T, [first, second]: [super::LinId; 2]| -> Result<B::T> {
            let h = b.linear(v, &self.lins[first.0].1)?;
            b.linear(&b.silu(h)?, &self.lins[second.0].1)
        };
        let steps: Vec<f32> = x.steps.iter().flat_map(|&t| timestep_embedding(t, c.width)).collect();
        let mut emb = two(&vector(&steps, c.width)?, self.time)?;
        if let (Some(v), Some(lins), Some(width)) = (x.vector, self.vector, c.vector) {
            emb = b.add(emb, &two(&vector(v, width)?, lins)?)?;
        }
        let emb = b.silu(emb)?;
        let context = if c.context == 0 {
            b.upload(&vec![0.0; x.batch * 8], Shape::new(x.batch, 1, 1, 8))?
        } else {
            b.upload(x.context, Shape::new(x.batch, 1, x.context.len() / (x.batch * c.context), c.context))?
        };

        let shape = Shape::new(x.batch, x.height, x.width, c.channels_in);
        let x0 = b.upload(&interleave(x.latent, shape), shape)?;
        let mut out = Vec::with_capacity(self.input.len() + 1);
        let mut last: Option<B::T> = None;
        for (i, modules) in self.input.iter().enumerate() {
            let mut y = self.run(b, modules, last.as_ref().unwrap_or(&x0), &emb, &context, None).with_context(|| format!("input block {i}"))?;
            if i == 0 {
                y = b.add(y, guide)?;
            }
            out.push(b.conv(&y, &self.convs[parts.zero[i].0].2, None)?);
            last = Some(y);
        }
        let h = self.run(b, &self.middle, last.as_ref().unwrap_or(&x0), &emb, &context, None).context("the middle block")?;
        out.push(b.conv(&h, &self.convs[parts.mid_out.0].2, None)?);
        Ok(out)
    }
}

/// The inverse of the reference library's names for the UNet's layers: where latent-diffusion's name for a tensor is.
fn ldm_of(name: &str, per: usize) -> Option<String> {
    let whole = match name {
        "conv_in.weight" => "input_blocks.0.0.weight",
        "conv_in.bias" => "input_blocks.0.0.bias",
        _ => "",
    };
    if !whole.is_empty() {
        return Some(whole.into());
    }
    let (stem, kind) = name.rsplit_once('.')?;
    let first = |from: &str, to: &str| stem.strip_prefix(from).map(|rest| format!("{to}{rest}.{kind}"));
    if let Some(n) = first("time_embedding.linear_1", "time_embed.0").or_else(|| first("time_embedding.linear_2", "time_embed.2")) {
        return Some(n);
    }
    if let Some(n) = first("add_embedding.linear_1", "label_emb.0.0").or_else(|| first("add_embedding.linear_2", "label_emb.0.2")) {
        return Some(n);
    }
    if let Some(rest) = stem.strip_prefix("controlnet_cond_embedding.") {
        let k = match rest {
            "conv_in" => 0,
            r if r.starts_with("blocks.") => r.strip_prefix("blocks.")?.parse::<usize>().ok()? + 1,
            // conv_out is the last: the caller knows how many blocks there are and passes it as `per == 0` territory
            _ => return None,
        };
        return Some(format!("input_hint_block.{}.{kind}", 2 * k));
    }
    if let Some(i) = stem.strip_prefix("controlnet_down_blocks.") {
        return Some(format!("zero_convs.{}.0.{kind}", i.parse::<usize>().ok()?));
    }
    if stem == "controlnet_mid_block" {
        return Some(format!("middle_block_out.0.{kind}"));
    }
    let resnet = |x: &str| {
        Some(match x {
            "norm1" => "in_layers.0",
            "conv1" => "in_layers.2",
            "time_emb_proj" => "emb_layers.1",
            "norm2" => "out_layers.0",
            "conv2" => "out_layers.3",
            "conv_shortcut" => "skip_connection",
            _ => return None,
        })
    };
    if let Some(rest) = stem.strip_prefix("mid_block.") {
        let (what, rest) = rest.split_once('.')?;
        let (k, rest) = rest.split_once('.')?;
        let k: usize = k.parse().ok()?;
        return match what {
            "resnets" => Some(format!("middle_block.{}.{}.{kind}", 2 * k, resnet(rest)?)),
            "attentions" => Some(format!("middle_block.1.{rest}.{kind}")),
            _ => None,
        };
    }
    let rest = stem.strip_prefix("down_blocks.")?;
    let (level, rest) = rest.split_once('.')?;
    let level: usize = level.parse().ok()?;
    let (what, rest) = rest.split_once('.')?;
    if what == "downsamplers" {
        return Some(format!("input_blocks.{}.0.op.{kind}", (level + 1) * per));
    }
    let (j, rest) = rest.split_once('.')?;
    let block = 1 + level * per + j.parse::<usize>().ok()?;
    match what {
        "resnets" => Some(format!("input_blocks.{block}.0.{}.{kind}", resnet(rest)?)),
        "attentions" => Some(format!("input_blocks.{block}.1.{rest}.{kind}")),
        _ => None,
    }
}

/// The ControlNet in `file` under latent-diffusion's names, whichever it was written in.
pub fn source(file: Arc<SafeIndex>) -> Result<Source> {
    for prefix in ["control_model.", ""] {
        if file.contains(&format!("{prefix}zero_convs.0.0.weight")) {
            return Source::under(file, prefix);
        }
    }
    ensure!(file.contains("controlnet_cond_embedding.conv_in.weight"), "no ControlNet of the SD family in this file (no zero_convs, no controlnet_cond_embedding)");
    // resnets a level: the first level's, and one more block for the downsampling
    let per = 1 + (0..).take_while(|j| file.contains(&format!("down_blocks.0.resnets.{j}.conv1.weight"))).count();
    let blocks = (0..).take_while(|k| file.contains(&format!("controlnet_cond_embedding.blocks.{k}.weight"))).count();
    let mut places = HashMap::new();
    for name in file.names() {
        let theirs = if let Some(rest) = name.strip_prefix("controlnet_cond_embedding.conv_out.") {
            Some(format!("input_hint_block.{}.{rest}", 2 * (blocks + 1)))
        } else {
            ldm_of(name, per)
        };
        match theirs {
            Some(ours) => {
                places.insert(ours, Place::whole(name.as_str()));
            }
            None => bail!("{name}: a tensor of a ControlNet that is not one of the SD family's"),
        }
    }
    Source::new(file, places)
}

#[cfg(test)]
mod tests {
    use super::ldm_of;

    #[test]
    fn names_go_back_to_latent_diffusions() {
        for (theirs, ours) in [
            ("down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight", "input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight"),
            ("down_blocks.0.downsamplers.0.conv.weight", "input_blocks.3.0.op.weight"),
            ("down_blocks.2.resnets.1.conv1.bias", "input_blocks.8.0.in_layers.2.bias"),
            ("down_blocks.1.resnets.0.conv_shortcut.weight", "input_blocks.4.0.skip_connection.weight"),
            ("mid_block.attentions.0.proj_in.weight", "middle_block.1.proj_in.weight"),
            ("mid_block.resnets.1.time_emb_proj.bias", "middle_block.2.emb_layers.1.bias"),
            ("controlnet_down_blocks.7.weight", "zero_convs.7.0.weight"),
            ("controlnet_mid_block.bias", "middle_block_out.0.bias"),
            ("controlnet_cond_embedding.blocks.2.weight", "input_hint_block.6.weight"),
            ("time_embedding.linear_2.bias", "time_embed.2.bias"),
            ("add_embedding.linear_1.weight", "label_emb.0.0.weight"),
        ] {
            assert_eq!(ldm_of(theirs, 3).as_deref(), Some(ours), "{theirs}");
        }
        assert_eq!(ldm_of("mystery.weight", 3), None);
    }
}
