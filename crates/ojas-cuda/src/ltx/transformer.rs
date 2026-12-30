//! The LTX transformer alone, for a host program that has its own text encoder, sampler and
//! decoders. A block that leaves the device to make room is copied to host memory, up to a
//! budget (`OJAS_LTX_HOST_GB`, 10) and while the machine can spare it, and comes back from the
//! copy; past that it is dropped and read from the file again. Weights do not change, so a
//! copy is made once.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::convrot::Matrix;
use ojas_diffusion::ltx::model::{self, StepIn};
use ojas_diffusion::ltx::LtxConfig;
use ojas_diffusion::placing::{Placed, Sites};
use ojas_diffusion::update::Base;
use ojas_formats::gguf::Gguf;

use super::session::Weights;
use super::{Attn, Ends, LtxBlock, LtxGpu};
use crate::adapt::{self, Attached, Part};
use crate::CuBuf;

/// Host memory left to the rest of the machine.
const HOST_SPARE: u64 = 8 << 30;

fn host_budget() -> u64 {
    let gb = std::env::var("OJAS_LTX_HOST_GB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(10.0);
    (gb.max(0.0) * (1u64 << 30) as f64) as u64
}

/// `MemAvailable` in bytes; unknown counts as none.
fn host_available() -> u64 {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let line = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"));
    line.and_then(|l| l.split_whitespace().next()?.parse::<u64>().ok()).map_or(0, |kb| kb * 1024)
}

struct Slot {
    /// its buffers hold nothing while it is off the device
    block: LtxBlock,
    /// the buffers' bytes, in the order `Weights` lists them
    copy: Option<Vec<Vec<u8>>>,
}

pub struct Transformer {
    weights: Gguf,
    config: LtxConfig,
    host: model::Host,
    ends: Ends,
    /// every block that was loaded, in order; the first `on` are on the device
    blocks: Vec<Slot>,
    on: usize,
    /// device bytes of each block, from the file
    sizes: Vec<u64>,
    /// The adapters beside the weights, each with its strength. A block that leaves the device
    /// gives its adapters back with it and gets them again when it returns.
    adapters: Vec<(Vec<Placed>, f32)>,
    held: Attached,
    /// Matrices are quantised to int8 as they are read (a float or fp8 file too big for the card as f16).
    int8: bool,
}

/// The matrices of a block that adapters can be put beside, by their names in the file.
fn block_parts<'b>(i: usize, b: &'b mut LtxBlock) -> Vec<Part<'b>> {
    let p = format!("transformer_blocks.{i}");
    let mut out: Vec<Part> = Vec::new();
    let attns: [(&str, &'b mut Attn); 6] = [
        ("attn1", &mut b.attn1),
        ("attn2", &mut b.attn2),
        ("audio_attn1", &mut b.audio_attn1),
        ("audio_attn2", &mut b.audio_attn2),
        ("audio_to_video_attn", &mut b.a2v),
        ("video_to_audio_attn", &mut b.v2a),
    ];
    for (name, a) in attns {
        out.push(Part::new(format!("{p}.{name}.to_q"), &mut a.to_q));
        out.push(Part::new(format!("{p}.{name}.to_k"), &mut a.to_k));
        out.push(Part::new(format!("{p}.{name}.to_v"), &mut a.to_v));
        out.push(Part::new(format!("{p}.{name}.to_out.0"), &mut a.to_out));
        if let Some(g) = &mut a.gate {
            out.push(Part::new(format!("{p}.{name}.to_gate_logits"), g));
        }
    }
    for (name, f) in [("ff", &mut b.ff), ("audio_ff", &mut b.audio_ff)] {
        out.push(Part::new(format!("{p}.{name}.net.0.proj"), &mut f.up));
        out.push(Part::new(format!("{p}.{name}.net.2"), &mut f.down));
    }
    out
}

fn ends_parts(e: &mut Ends) -> Vec<Part<'_>> {
    vec![
        Part::new("patchify_proj", &mut e.patchify),
        Part::new("audio_patchify_proj", &mut e.audio_patchify),
        Part::new("proj_out", &mut e.proj_out),
        Part::new("audio_proj_out", &mut e.audio_proj_out),
    ]
}

/// Whether a weight of the file is a matrix an adapter can be put beside.
fn takes_adapters(name: &str) -> bool {
    let Some(rest) = name.strip_suffix(".weight") else { return false };
    if let Some(rest) = rest.strip_prefix("transformer_blocks.") {
        let Some((n, rest)) = rest.split_once('.') else { return false };
        let (attn, ff) = (rest.split_once('.'), rest);
        let in_attn = matches!(attn, Some(("attn1" | "attn2" | "audio_attn1" | "audio_attn2" | "audio_to_video_attn" | "video_to_audio_attn", r)) if matches!(r, "to_q" | "to_k" | "to_v" | "to_out.0" | "to_gate_logits"));
        return n.parse::<usize>().is_ok() && (in_attn || matches!(ff, "ff.net.0.proj" | "ff.net.2" | "audio_ff.net.0.proj" | "audio_ff.net.2"));
    }
    matches!(rest, "patchify_proj" | "audio_patchify_proj" | "proj_out" | "audio_proj_out")
}

impl Transformer {
    /// Video and audio widths of a context row.
    pub fn widths(&self) -> (usize, usize) {
        (self.config.video.width(), self.config.audio.width())
    }

    /// Device bytes of all blocks.
    pub fn size(&self) -> u64 {
        self.sizes.iter().sum()
    }

    /// Device bytes of the blocks now on the device.
    pub fn resident(&self) -> u64 {
        self.sizes[..self.on].iter().sum()
    }

    /// The weights adapters can change: the name in the file without `.weight`, and the size
    /// `(rows, columns)`. Every other weight of the file is refused by name when an adapter has
    /// a module for it.
    pub fn sites(&self) -> Sites {
        let mut out = Sites::new();
        for (name, t) in &self.weights.tensors {
            if takes_adapters(name) && t.dims.len() == 2 {
                out.insert(name.strip_suffix(".weight").expect("checked").to_string(), (t.dims[1] as usize, t.dims[0] as usize));
            }
        }
        out
    }

    /// Host bytes held in copies of blocks.
    fn held(&self) -> u64 {
        self.blocks.iter().zip(&self.sizes).filter(|(s, _)| s.copy.is_some()).map(|(_, n)| n).sum()
    }
}

impl LtxGpu<'_> {
    /// Open a transformer file (GGUF, or the official int8 safetensors). No block is loaded.
    pub fn open_transformer(&self, path: &str) -> Result<Transformer> {
        let mut weights = LtxConfig::open_weights(path).with_context(|| format!("opening {path}"))?;
        let config = LtxConfig::from_gguf(&weights)?;
        let mut sizes = vec![0u64; config.layers];
        // matrices of blocks, as f16, to decide whether the file is quantised to int8 at load
        let as_f16: u64 = weights.tensors.iter().filter(|(n, _)| n.starts_with("transformer_blocks.")).map(|(_, t)| t.dims.iter().product::<u64>() * 2).sum();
        let want = match std::env::var("OJAS_LTX_INT8_LOAD").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => as_f16 > (24u64 << 30),
        };
        for name in weights.tensors.keys() {
            let block = name.strip_prefix("transformer_blocks.").and_then(|r| r.split('.').next()?.parse::<usize>().ok());
            if let Some(size) = block.and_then(|i| sizes.get_mut(i)) {
                // an fp8 weight is held widened to f16
                let info = &weights.tensors[name];
                if want && name.ends_with(".weight") && super::int8_target(info.ggml_type, &info.dims) {
                    // one byte a weight and a scale a row
                    *size += info.dims.iter().product::<u64>() + 4 * info.dims[1];
                    continue;
                }
                let widen = if info.ggml_type == ojas_formats::gguf::FP8_SCALED { 2 } else { 1 };
                *size += widen * weights.tensor_bytes(name).with_context(|| format!("{name}: unknown type"))?;
            }
        }
        ensure!(sizes.iter().all(|s| *s > 0), "{path}: not every block has tensors");
        let host = model::Host::load(&mut weights, &config)?;
        let ends = self.load_ends(&mut weights)?;
        Ok(Transformer { weights, config, host, ends, blocks: Vec::new(), on: 0, sizes, adapters: Vec::new(), held: Attached::default(), int8: want })
    }

    /// Put every block on the device.
    pub fn transformer_load(&self, t: &mut Transformer) -> Result<()> {
        for i in t.on..t.config.layers {
            match t.blocks.get_mut(i) {
                Some(Slot { block, copy: Some(copy) }) => {
                    for (b, bytes) in block.buffers().into_iter().zip(copy.iter()) {
                        let f16 = b.f16;
                        *b = self.gpu.upload_bytes(bytes)?;
                        b.f16 = f16;
                    }
                }
                _ => {
                    // the setting is for this model's blocks only: other models read their weights through the same function
                    super::set_int8_at_load(t.int8);
                    let block = self.load_block(&mut t.weights, i, &t.config).with_context(|| format!("loading block {i}"));
                    super::set_int8_at_load(false);
                    let block = block?;
                    let slot = Slot { block, copy: None };
                    match t.blocks.get_mut(i) {
                        Some(old) => *old = slot,
                        None => t.blocks.push(slot),
                    }
                }
            }
            t.on = i + 1;
            if !t.adapters.is_empty() {
                self.attach_block(t, i).with_context(|| format!("the adapters of block {i}"))?;
            }
        }
        self.sync()
    }

    fn attach_block(&self, t: &mut Transformer, i: usize) -> Result<()> {
        let Transformer { weights, blocks, adapters, held, .. } = t;
        let mut base = |name: &str| -> Result<Base> {
            let mut m = Matrix::load(weights, name)?;
            Ok(Base { bias: m.bias.take(), values: m.dense() })
        };
        let block = &mut blocks[i].block;
        adapt::clear(block_parts(i, block));
        let done = adapt::attach_some(self, block_parts(i, block), adapters, held, &mut base);
        if done.is_err() {
            adapt::clear(block_parts(i, block));
        }
        done
    }

    /// Exactly these adapters, each with its strength, from the next step on, in place of those
    /// before. After an error there are none.
    pub fn transformer_set_adapters(&self, t: &mut Transformer, adapters: Vec<(Vec<Placed>, f32)>) -> Result<()> {
        self.sync()?;
        let sites = t.sites();
        for name in adapters.iter().flat_map(|(placed, _)| placed).map(|p| p.weight.as_str()) {
            ensure!(sites.contains_key(name), "{name} cannot take an adapter");
        }
        for (i, slot) in t.blocks.iter_mut().enumerate() {
            adapt::clear(block_parts(i, &mut slot.block));
        }
        adapt::clear(ends_parts(&mut t.ends));
        t.held = Attached::default();
        t.adapters = adapters;
        let done = self.attach_all(t);
        if done.is_err() {
            for (i, slot) in t.blocks.iter_mut().enumerate() {
                adapt::clear(block_parts(i, &mut slot.block));
            }
            adapt::clear(ends_parts(&mut t.ends));
            t.adapters.clear();
        }
        done
    }

    fn attach_all(&self, t: &mut Transformer) -> Result<()> {
        if t.adapters.is_empty() {
            return Ok(());
        }
        {
            let Transformer { weights, ends, adapters, held, .. } = &mut *t;
            let mut base = |name: &str| -> Result<Base> {
                let mut m = Matrix::load(weights, name)?;
                Ok(Base { bias: m.bias.take(), values: m.dense() })
            };
            adapt::attach_some(self, ends_parts(ends), adapters, held, &mut base)?;
        }
        for i in 0..t.on {
            self.attach_block(t, i).with_context(|| format!("the adapters of block {i}"))?;
        }
        self.sync()
    }

    /// Other strengths for the adapters that are there, in the order they were given; `false`,
    /// and nothing changed, if [`Self::transformer_set_adapters`] is needed for that.
    pub fn transformer_set_strengths(&self, t: &mut Transformer, strengths: &[f32]) -> Result<bool> {
        ensure!(strengths.len() == t.adapters.len(), "{} strengths for {} adapters", strengths.len(), t.adapters.len());
        if t.held.fixed() {
            return Ok(false);
        }
        for (a, s) in t.adapters.iter_mut().zip(strengths) {
            a.1 = *s;
        }
        let mut parts = ends_parts(&mut t.ends);
        for (i, slot) in t.blocks[..t.on].iter_mut().enumerate() {
            parts.extend(block_parts(i, &mut slot.block));
        }
        adapt::restrength(self, parts, &t.held, strengths)
    }

    /// Take blocks off the device, last first, until `bytes` of the device are free of them.
    /// Returns what was freed.
    pub fn transformer_unload(&self, t: &mut Transformer, bytes: u64) -> Result<u64> {
        self.sync()?;
        let budget = host_budget();
        let mut held = t.held();
        let mut freed = 0;
        while freed < bytes && t.on > 0 {
            let i = t.on - 1;
            let size = t.sizes[i];
            let slot = &mut t.blocks[i];
            if slot.copy.is_none() && held + size <= budget && host_available() > size + HOST_SPARE {
                let mut copy = Vec::new();
                for b in slot.block.buffers() {
                    let mut data = vec![0u8; b.len()];
                    self.gpu.read_bytes(b, 0, &mut data)?;
                    copy.push(data);
                }
                slot.copy = Some(copy);
                held += size;
            }
            for b in slot.block.buffers() {
                let f16 = b.f16;
                *b = CuBuf::gone();
                b.f16 = f16;
            }
            // they are attached again when the block returns
            adapt::clear(block_parts(i, &mut slot.block));
            t.on = i;
            freed += size;
        }
        t.ends.forget();
        self.gpu.release_pool_memory()?;
        Ok(freed)
    }

    /// The context the steps read, for the text encoder's `[tokens][video + audio width]`.
    pub fn transformer_context(&self, t: &mut Transformer, features: &[f32]) -> Result<Vec<f32>> {
        let (v, a) = t.widths();
        ensure!(!features.is_empty() && features.len() % (v + a) == 0, "text features are not {} wide", v + a);
        let connectors = self.load_connectors(&mut t.weights, &t.config)?;
        let context = self.connect_with(&connectors, &t.config, features)?;
        self.sync()?;
        drop(connectors);
        self.gpu.release_pool_memory()?;
        Ok(context)
    }

    /// One denoising step: the velocity of the video and audio latents.
    pub fn transformer_step(&self, t: &mut Transformer, x: &StepIn) -> Result<(Vec<f32>, Vec<f32>)> {
        self.transformer_load(t)?;
        let blocks: Vec<&LtxBlock> = t.blocks[..t.on].iter().map(|s| &s.block).collect();
        let out = self.denoise(&t.host, &t.ends, &t.config, &blocks, x);
        // the host program counts what the pool holds as taken
        self.sync()?;
        self.gpu.release_pool_memory()?;
        out
    }
}
