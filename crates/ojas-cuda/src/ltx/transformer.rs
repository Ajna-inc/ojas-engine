//! The LTX transformer alone, for a host program that has its own text encoder, sampler and
//! decoders. Blocks leave the device by being dropped and come back from the file, so room
//! made for someone else costs no host memory.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::model::{self, StepIn};
use ojas_diffusion::ltx::LtxConfig;
use ojas_formats::gguf::Gguf;

use super::{Ends, LtxBlock, LtxGpu};

pub struct Transformer {
    weights: Gguf,
    config: LtxConfig,
    host: model::Host,
    ends: Ends,
    /// in order; empty from the first block that is not on the device
    blocks: Vec<LtxBlock>,
    /// device bytes of each block, from the file
    sizes: Vec<u64>,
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
        self.sizes[..self.blocks.len()].iter().sum()
    }
}

impl LtxGpu<'_> {
    /// Open a transformer file (GGUF, or the official int8 safetensors). No block is loaded.
    pub fn open_transformer(&self, path: &str) -> Result<Transformer> {
        let mut weights = LtxConfig::open_weights(path).with_context(|| format!("opening {path}"))?;
        let config = LtxConfig::from_gguf(&weights)?;
        let mut sizes = vec![0u64; config.layers];
        for name in weights.tensors.keys() {
            let block = name.strip_prefix("transformer_blocks.").and_then(|r| r.split('.').next()?.parse::<usize>().ok());
            if let Some(size) = block.and_then(|i| sizes.get_mut(i)) {
                *size += weights.tensor_bytes(name).with_context(|| format!("{name}: unknown type"))?;
            }
        }
        ensure!(sizes.iter().all(|s| *s > 0), "{path}: not every block has tensors");
        let host = model::Host::load(&mut weights, &config)?;
        let ends = self.load_ends(&mut weights)?;
        Ok(Transformer { weights, config, host, ends, blocks: Vec::new(), sizes })
    }

    /// Put every block on the device.
    pub fn transformer_load(&self, t: &mut Transformer) -> Result<()> {
        for i in t.blocks.len()..t.config.layers {
            let block = self.load_block(&mut t.weights, i, &t.config).with_context(|| format!("loading block {i}"))?;
            t.blocks.push(block);
        }
        self.sync()
    }

    /// Drop blocks, last first, until `bytes` of the device are free of them. Returns what
    /// was freed.
    pub fn transformer_unload(&self, t: &mut Transformer, bytes: u64) -> Result<u64> {
        self.sync()?;
        let mut freed = 0;
        while freed < bytes && t.blocks.pop().is_some() {
            freed += t.sizes[t.blocks.len()];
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
        let blocks: Vec<&LtxBlock> = t.blocks.iter().collect();
        let out = self.denoise(&t.host, &t.ends, &t.config, &blocks, x);
        // the host program counts what the pool holds as taken
        self.sync()?;
        self.gpu.release_pool_memory()?;
        out
    }
}
