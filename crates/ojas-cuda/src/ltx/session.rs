//! Everything the pipeline needs, loaded once: the transformer's blocks and the decoders stay
//! on the device from one clip to the next, the text connectors wait in host memory for a new
//! prompt, and weights that would crowd out a phase are moved to host memory for its length.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::model;
use ojas_diffusion::ltx::LtxConfig;

use super::connector::Connectors;
use super::text::TextEncoder;
use super::upscaler::Upscaler;
use super::video_enc::VideoEncoder;
use super::{Attn, AudioDecoder, Ff, GpuLin, LtxBlock, LtxGpu, VideoDecoder};
use crate::qwen35::{Lin, Repr};
use crate::CuBuf;

/// The model's files.
pub struct LtxFiles<'a> {
    pub transformer: &'a str,
    pub upscaler: &'a str,
    pub video_vae: &'a str,
    pub audio_vae: &'a str,
    pub text_encoder: &'a str,
    /// the small instruction-tuned model that writes prompts out
    pub enhancer: Option<&'a str>,
}

/// Prompts whose context is kept.
const CONTEXTS: usize = 32;

pub(crate) trait Weights {
    fn buffers(&mut self) -> Vec<&mut CuBuf>;
}

fn lin_buffers<'a>(l: &'a mut Lin, out: &mut Vec<&'a mut CuBuf>) {
    match &mut l.w {
        Repr::F16(b) | Repr::Q6K(b) | Repr::Q80(b) | Repr::Q5K(b) | Repr::Iq4Xs(b) | Repr::Iq4Nl(b) => out.push(b),
        Repr::S8 { w, scale } => out.extend([w, scale]),
        Repr::Q4L { w4, qa, qb } => out.extend([w4, qa, qb]),
        Repr::Pq(parts) => parts.iter_mut().for_each(|p| out.push(&mut p.buf)),
        Repr::Nv4(w) => out.extend(w.buffers()),
        Repr::Multi(parts) => parts.iter_mut().for_each(|p| lin_buffers(p, out)),
    }
}

fn gpu_lin<'a>(l: &'a mut GpuLin, out: &mut Vec<&'a mut CuBuf>) {
    lin_buffers(&mut l.w, out);
    out.extend(l.bias.as_mut());
}

pub(crate) fn attn_buffers<'a>(a: &'a mut Attn, out: &mut Vec<&'a mut CuBuf>) {
    out.extend([&mut a.q_norm, &mut a.k_norm]);
    for l in [&mut a.to_q, &mut a.to_k, &mut a.to_v, &mut a.to_out] {
        gpu_lin(l, out);
    }
    if let Some(g) = &mut a.gate {
        gpu_lin(g, out);
    }
}

pub(crate) fn ff_buffers<'a>(f: &'a mut Ff, out: &mut Vec<&'a mut CuBuf>) {
    gpu_lin(&mut f.up, out);
    gpu_lin(&mut f.down, out);
}

impl Weights for LtxBlock {
    fn buffers(&mut self) -> Vec<&mut CuBuf> {
        let mut out = Vec::new();
        for a in [&mut self.attn1, &mut self.attn2, &mut self.audio_attn1, &mut self.audio_attn2, &mut self.a2v, &mut self.v2a] {
            attn_buffers(a, &mut out);
        }
        ff_buffers(&mut self.ff, &mut out);
        ff_buffers(&mut self.audio_ff, &mut out);
        out
    }
}

/// Weights that can leave the device and come back.
pub(crate) struct Movable<T> {
    pub item: T,
    host: Option<Vec<Vec<u8>>>,
}

impl<T: Weights> Movable<T> {
    pub fn new(item: T) -> Self {
        Movable { item, host: None }
    }

    pub fn parked(&self) -> bool {
        self.host.is_some()
    }
}

pub struct Session {
    pub(crate) config: LtxConfig,
    pub(crate) host: model::Host,
    pub(crate) ends: super::Ends,
    pub(crate) blocks: Vec<Movable<LtxBlock>>,
    connectors: Movable<Connectors>,
    pub(crate) upscaler: Upscaler,
    pub(crate) audio: AudioDecoder,
    pub(crate) video: VideoDecoder,
    pub(crate) encoder: VideoEncoder,
    text: TextEncoder,
    /// the small model that writes prompts out, when its file is there
    pub(super) enhancer: Option<String>,
    /// `(prompt, context)`, newest last
    contexts: Vec<(String, Vec<f32>)>,
}

impl LtxGpu<'_> {
    pub(crate) fn park<T: Weights>(&self, m: &mut Movable<T>) -> Result<()> {
        if m.parked() {
            return Ok(());
        }
        // take every copy before replacing any buffer: a failed read leaves the weights whole
        let mut host = Vec::new();
        for b in m.item.buffers() {
            let mut bytes = vec![0u8; b.len()];
            self.gpu.read_bytes(b, 0, &mut bytes)?;
            host.push(bytes);
        }
        for b in m.item.buffers() {
            let f16 = b.f16;
            *b = CuBuf::gone();
            b.f16 = f16;
        }
        m.host = Some(host);
        Ok(())
    }

    pub(crate) fn restore<T: Weights>(&self, m: &mut Movable<T>) -> Result<()> {
        let Some(host) = &m.host else { return Ok(()) };
        for (b, bytes) in m.item.buffers().into_iter().zip(host) {
            let f16 = b.f16;
            *b = self.gpu.upload_bytes(bytes)?;
            b.f16 = f16;
        }
        // the copies read the host buffers until the stream reaches them
        self.gpu.sync()?;
        m.host = None;
        Ok(())
    }

    /// Move blocks to host memory, last first, until `need` bytes of the device are free.
    pub(crate) fn make_room(&self, s: &mut Session, need: usize) -> Result<usize> {
        let mut moved = 0;
        self.gpu.release_pool_memory()?;
        for i in (0..s.blocks.len()).rev() {
            if self.gpu.mem_info()?.0 >= need {
                break;
            }
            self.park(&mut s.blocks[i])?;
            moved += 1;
            self.gpu.release_pool_memory()?;
        }
        Ok(moved)
    }

    /// Load every model; the text encoder is only opened, and read as a prompt needs it.
    pub fn load_session(&self, files: &LtxFiles, log: &mut dyn FnMut(String)) -> Result<Session> {
        let clock = std::time::Instant::now();
        let mut lap = |log: &mut dyn FnMut(String), what: &str| log(format!("{what}: {:.1} s", clock.elapsed().as_secs_f64()));
        let mut g = LtxConfig::open_weights(files.transformer).with_context(|| format!("opening {}", files.transformer))?;
        let config = LtxConfig::from_gguf(&g)?;
        let mut connectors = Movable::new(self.load_connectors(&mut g, &config)?);
        self.park(&mut connectors)?;
        let host = model::Host::load(&mut g, &config)?;
        let ends = self.load_ends(&mut g)?;
        let blocks = (0..config.layers).map(|i| Ok(Movable::new(self.load_block(&mut g, i, &config)?))).collect::<Result<_>>()?;
        lap(log, "transformer loaded");
        let upscaler = self.load_upscaler(files.upscaler)?;
        let audio = self.load_audio_decoder(files.audio_vae)?;
        let video = self.load_video_decoder(files.video_vae)?;
        let encoder = self.load_video_encoder(files.video_vae)?;
        lap(log, "autoencoders and upscaler loaded");
        let text = TextEncoder::open(files.text_encoder)?;
        Ok(Session { config, host, ends, blocks, connectors, upscaler, audio, video, encoder, text, enhancer: files.enhancer.map(str::to_string), contexts: Vec::new() })
    }

    /// Read the text encoder's file once, so the first prompt finds it in the file cache.
    pub fn warm_text(&self, s: &Session) -> Result<()> {
        s.text.warm()
    }

    /// The transformer's context for the text encoder's `[tokens][6144]`.
    pub fn context_from_features(&self, s: &mut Session, features: &[f32]) -> Result<Vec<f32>> {
        self.restore(&mut s.connectors)?;
        let context = self.connect_with(&s.connectors.item, &s.config, features);
        self.park(&mut s.connectors)?;
        context
    }

    /// The transformer's context for a prompt, from the cache when it was asked before.
    pub fn prompt_context(&self, s: &mut Session, prompt: &str) -> Result<Vec<f32>> {
        if let Some(i) = s.contexts.iter().position(|c| c.0 == prompt) {
            let found = s.contexts.remove(i);
            s.contexts.push(found);
        } else {
            let features = self.encode_text(&s.text, prompt)?;
            ensure!(!features.is_empty(), "the prompt has no tokens");
            let context = self.context_from_features(s, &features)?;
            if s.contexts.len() == CONTEXTS {
                s.contexts.remove(0);
            }
            s.contexts.push((prompt.to_string(), context));
        }
        Ok(s.contexts.last().expect("just pushed").1.clone())
    }
}
