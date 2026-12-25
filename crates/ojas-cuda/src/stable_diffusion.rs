//! SD 1.5 and SDXL from one checkpoint file: the text encoders, the UNet and the autoencoder
//! behind prompts, latents and pictures.
//!
//! [`StableDiffusion::open`] reads the file's header only; each part goes to the device when it
//! is first used and leaves with [`StableDiffusion::release`]. Latents are `[n][4][h/8][w/8]` in
//! the model's scale, what a sampler works on; pictures are planar in -1..1.
//!
//! LoRAs are added to the weights on the host: [`StableDiffusion::set_loras`] builds the layers
//! again whose sum changed, and only those.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ojas_diffusion::lora::{Adapter, LoraFile};
use ojas_diffusion::source::{patches, Patches, Source};
use ojas_diffusion::textenc::clip as host_clip;
use ojas_diffusion::unet::{self, sdxl_vector, Input, Schedule, UNet};
use ojas_diffusion::vae::latent::{SD15_SCALE, SDXL_SCALE};
use ojas_diffusion::vae::{Backend as _, Planar, Shape, Vae, Weights};
use ojas_formats::safetensors::SafeIndex;
use ojas_tokenize::ClipTokenizer;

use crate::clip::ClipText;
use crate::ltx::LtxGpu;
use crate::vae::{CudaVae, Tensor, Tile};
use crate::CudaGpu;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Sd15,
    /// SD 2.x: one OpenCLIP-H tower (1024 wide), no vector beside the text
    Sd2,
    /// SDXL base and its relatives with the same widths (SSD-1B, Vega, the fine-tunes)
    Sdxl,
    /// the SDXL refiner: bigG alone, a vector of 2560
    Refiner,
}

impl Kind {
    /// Width of a row of the text.
    pub fn context(self) -> usize {
        match self {
            Kind::Sd15 => 768,
            Kind::Sd2 => 1024,
            Kind::Sdxl => 2048,
            Kind::Refiner => 1280,
        }
    }

    /// Values of the vector beside the text.
    pub fn vector(self) -> usize {
        match self {
            Kind::Sdxl => 2816,
            Kind::Refiner => 2560,
            _ => 0,
        }
    }

    /// Where each text encoder's tensors are, and the token that fills its windows.
    fn towers(self) -> &'static [(&'static str, u32)] {
        match self {
            Kind::Sd15 => &[("cond_stage_model.transformer.", host_clip::END)],
            Kind::Sd2 => &[("cond_stage_model.model.", 0)],
            Kind::Sdxl => &[("conditioner.embedders.0.transformer.", host_clip::END), ("conditioner.embedders.1.model.", 0)],
            Kind::Refiner => &[("conditioner.embedders.0.model.", 0)],
        }
    }

    pub fn tower_count(self) -> usize {
        self.towers().len()
    }

    /// Which tower's end token is the pooled text.
    fn pooled_tower(self) -> Option<usize> {
        match self {
            Kind::Sdxl => Some(1),
            Kind::Refiner => Some(0),
            _ => None,
        }
    }

    /// The state of the text encoders the model reads, `skip` layers short of the last if given.
    fn tap(self, skip: Option<usize>) -> host_clip::Tap {
        let usual = match self {
            Kind::Sd15 => host_clip::SD15,
            Kind::Sd2 => host_clip::Tap { skip: 1, normed: true },
            Kind::Sdxl | Kind::Refiner => host_clip::SDXL,
        };
        host_clip::Tap { skip: skip.unwrap_or(usual.skip), normed: usual.normed }
    }
}

/// A part of the model that can leave the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Text,
    UNet,
    Autoencoder,
}

/// A window of 77 tokens, each with its weight.
pub type Window = Vec<(u32, f32)>;

/// An encoded prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Text {
    /// `[tokens][width]`
    pub rows: Vec<f32>,
    pub tokens: usize,
    /// SDXL: bigG's pooled state, 1280 values
    pub pooled: Option<Vec<f32>>,
}

/// SDXL is told the size of the picture its training crop came from, the crop's corner and the
/// size aimed for, each (height, width).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Framing {
    pub size: [u32; 2],
    pub corner: [u32; 2],
    pub target: [u32; 2],
}

impl Framing {
    /// A whole picture of `height` x `width`.
    pub fn whole(height: u32, width: u32) -> Self {
        Framing { size: [height, width], corner: [0, 0], target: [height, width] }
    }
}

/// What a prediction is conditioned on.
#[derive(Clone, Copy)]
pub struct Condition<'a> {
    pub text: &'a Text,
    pub framing: Framing,
}

/// A batch of latents, `[n][4][h][w]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Latents {
    pub data: Vec<f32>,
    pub n: usize,
    pub h: usize,
    pub w: usize,
}

/// A LoRA and its strengths on the UNet and on the text encoders.
pub type Lora = (Arc<LoraFile>, f32, f32);

/// The layers of one LoRA file, by model: the UNet, then the text encoders.
type Matched = Vec<HashMap<String, Arc<Adapter>>>;

const CHANNELS: usize = 4;

pub struct StableDiffusion<'a> {
    pub kind: Kind,
    pub schedule: Schedule,
    /// the autoencoder's device and the UNet's. The decoder's features reach a third of f16's
    /// range, so its products sum in f32 where the UNet's sum in f16
    images: CudaVae<'a>,
    net: CudaVae<'a>,
    texts: LtxGpu<'a>,
    file: Arc<SafeIndex>,
    tokenizer: Option<ClipTokenizer>,
    towers: Vec<(Source, Option<ClipText>)>,
    unet_weights: Source,
    unet: Option<UNet<CudaVae<'a>>>,
    /// the autoencoder and whether its encoder is loaded too
    vae: Option<(Vae<CudaVae<'a>>, bool)>,
    /// the LoRA files matched to layers so far
    loras: Vec<(Arc<LoraFile>, Matched)>,
    /// ControlNets on the device, by the number their opening gave; a closed one leaves a hole
    controls: Vec<Option<UNet<CudaVae<'a>>>>,
    /// what each ControlNet made of its hint, with the key the caller gave it and the picture's size
    guides: HashMap<usize, Guide>,
    /// residuals left on the device between a ControlNet and the UNet, by number
    sets: HashMap<u64, Vec<Tensor>>,
    next_set: u64,
}

struct Guide {
    key: u64,
    size: [usize; 3],
    tensor: Tensor,
}

/// One residual a step adds at one place: entry `index` of set `set` times `scale`.
#[derive(Debug, Clone, Copy)]
pub struct Term {
    pub place: usize,
    pub set: u64,
    pub index: usize,
    pub scale: f32,
}

/// Residual sets a caller may hold at once.
const MAX_SETS: usize = 64;

const UNET: &str = "model.diffusion_model.";
const VAE: &str = "first_stage_model.";

/// What a checkpoint's header says.
struct Header {
    file: Arc<SafeIndex>,
    kind: Kind,
    unet: Source,
    towers: Vec<Source>,
    channels: usize,
}

impl Header {
    fn read(path: &str) -> Result<Header> {
        let file = Arc::new(SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?);
        let unet = Source::under(file.clone(), UNET)?;
        let config = unet::config(&unet, None).with_context(|| format!("{path} is no SD 1.5 or SDXL checkpoint"))?;
        let kind = match (config.context, config.vector) {
            (768, None) => Kind::Sd15,
            (1024, None) => Kind::Sd2,
            (2048, Some(2816)) => Kind::Sdxl,
            (1280, Some(2560)) => Kind::Refiner,
            (c, v) => bail!("a UNet reading text {c} wide and a vector of {v:?}: only SD 1.5 (768, none), SD 2.x (1024, none), SDXL (2048, 2816) and the SDXL refiner (1280, 2560) are supported"),
        };
        // 4 channels, or the latent beside a mask and the masked picture's (inpainting, 9) or the
        // picture's (editing, 8): the caller joins them, as the reference implementation's model classes do
        ensure!(matches!(config.channels_in, 4 | 8 | 9) && config.channels_out == CHANNELS, "a UNet from {} to {} channels is not supported", config.channels_in, config.channels_out);
        // v prediction only changes what the sampler makes of the output: the network is the same
        for marker in ["edm_vpred.sigma_max", "edm_mean"] {
            ensure!(!file.contains(marker), "{path} predicts something else than noise or velocity ({marker}), which is not supported");
        }
        let towers = kind.towers().iter().map(|(p, _)| host_clip::source(file.clone(), p)).collect::<Result<_>>()?;
        Ok(Header { file, kind, unet, towers, channels: config.channels_in })
    }
}

/// The layers of each model by the names adapter files use for them: the UNet, then the text
/// encoders.
fn layer_names<'s>(unet: &Source, towers: impl Iterator<Item = &'s Source>) -> Vec<HashMap<String, String>> {
    std::iter::once(unet::adapter_names(unet)).chain(towers.enumerate().map(|(i, w)| host_clip::adapter_names(w, i + 1))).collect()
}

/// A checkpoint as its header describes it; no device is needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct About {
    pub kind: Kind,
    /// Width of a row of the text.
    pub context: usize,
    /// Values of the vector beside it, 0 for SD 1.5.
    pub vector: usize,
    /// Channels of the latent the UNet takes: 4, or 9 for an inpainting model, 8 for an editing one.
    pub channels: usize,
    /// The file says its noise estimate is a velocity (`v_pred`) or has the zero terminal SNR schedule (`ztsnr`).
    pub v_pred: bool,
    pub zsnr: bool,
    /// What each part's weights take on the device: text encoders, UNet, autoencoder.
    pub bytes: [u64; 3],
}

impl About {
    pub fn read(path: &str) -> Result<About> {
        let h = Header::read(path)?;
        // all weights are held in f16
        let bytes = |under: &[&str]| h.file.names().filter(|n| under.iter().any(|p| n.starts_with(p))).filter_map(|n| h.file.get(n)).map(|t| 2 * t.numel() as u64).sum();
        Ok(About { kind: h.kind, context: h.kind.context(), vector: h.kind.vector(), channels: h.channels, v_pred: h.file.contains("v_pred"), zsnr: h.file.contains("ztsnr"), bytes: [bytes(&["cond_stage_model.", "conditioner."]), bytes(&[UNET]), bytes(&[VAE])] })
    }
}

/// How many layers of the checkpoint at `path` the LoRA changes; an error if any part of it has no
/// place there. No device is needed.
pub fn check_lora(path: &str, lora: &LoraFile) -> Result<usize> {
    let h = Header::read(path)?;
    Ok(patches(lora, &layer_names(&h.unet, h.towers.iter()))?.iter().map(HashMap::len).sum())
}

impl<'a> StableDiffusion<'a> {
    /// The checkpoint at `path`. `merges`: CLIP's `merges.txt`, needed for [`Self::encode`] but
    /// not for [`Self::encode_windows`].
    pub fn open(gpu: &'a mut CudaGpu, path: &str, merges: Option<&str>) -> Result<Self> {
        let Header { file, kind, unet: unet_weights, towers, .. } = Header::read(path)?;
        let towers = towers.into_iter().map(|w| (w, None)).collect();
        let tokenizer = merges.map(ClipTokenizer::open).transpose()?;

        gpu.ensure_families(&["cnn", "vae", "unet"].into_iter().chain(LtxGpu::FAMILIES).collect::<Vec<_>>())?;
        let gpu: &'a CudaGpu = gpu;
        Ok(StableDiffusion { kind, schedule: Schedule::default(), images: CudaVae::shared(gpu, Tile::asked("OJAS_VAE_SUMS", Tile::Wide)?)?, net: CudaVae::for_unet(gpu)?, texts: LtxGpu::shared(gpu), file, tokenizer, towers, unet_weights, unet: None, vae: None, loras: vec![], controls: vec![], guides: HashMap::new(), sets: HashMap::new(), next_set: 0 })
    }

    /// Take a part off the device. It comes back by itself when it is next needed.
    pub fn release(&mut self, part: Part) -> Result<()> {
        match part {
            Part::Text => self.towers.iter_mut().for_each(|t| t.1 = None),
            Part::UNet => self.unet = None,
            Part::Autoencoder => self.vae = None,
        }
        self.images.gpu().release_pool_memory()
    }

    /// Put a part on the device now rather than at its first use. The autoencoder's encoder is
    /// left for [`Self::encode_image`].
    pub fn load(&mut self, part: Part) -> Result<()> {
        match part {
            Part::Text => {
                for (w, tower) in &mut self.towers {
                    if tower.is_none() {
                        *tower = Some(self.texts.load_clip(w)?);
                    }
                }
            }
            Part::UNet => {
                if self.unet.is_none() {
                    self.unet = Some(UNet::load(&self.net, &self.unet_weights, None)?);
                }
            }
            Part::Autoencoder => self.load_vae(false)?,
        }
        Ok(())
    }

    fn load_vae(&mut self, encoder: bool) -> Result<()> {
        if self.vae.as_ref().is_none_or(|(_, has)| encoder && !has) {
            let w = Weights::under(self.file.clone(), VAE)?;
            let vae = Vae::load_from(&self.images, &w, true, encoder).context("the checkpoint's autoencoder")?;
            ensure!(vae.z == CHANNELS, "an autoencoder of {} channels", vae.z);
            self.vae = Some((vae, encoder));
        }
        Ok(())
    }

    /// The LoRAs to apply from now on, in place of those before. A file with a module for a layer
    /// the model does not have is refused and changes nothing. Returns how many layers on the
    /// device were built again.
    pub fn set_loras(&mut self, loras: &[Lora]) -> Result<usize> {
        let names = layer_names(&self.unet_weights, self.towers.iter().map(|t| &t.0));
        let mut matched: Vec<(Arc<LoraFile>, Matched)> = Vec::new();
        for (file, _, _) in loras {
            if matched.iter().any(|(f, _)| Arc::ptr_eq(f, file)) {
                continue;
            }
            // the same adapters as before for a file seen before, so that its layers stay as
            // they are if its strength does
            let known = self.loras.iter().find(|(f, _)| Arc::ptr_eq(f, file)).map(|(_, m)| m.clone());
            let layers = match known {
                Some(m) => m,
                None => patches(file, &names)?,
            };
            matched.push((file.clone(), layers));
        }
        let mut sums: Vec<Patches> = names.iter().map(|_| Patches::new()).collect();
        for (file, on_unet, on_text) in loras {
            let (_, layers) = matched.iter().find(|(f, _)| Arc::ptr_eq(f, file)).context("a LoRA was not matched")?;
            for (model, layers) in layers.iter().enumerate() {
                let strength = if model == 0 { *on_unet } else { *on_text };
                if strength == 0.0 {
                    continue;
                }
                for (name, adapter) in layers {
                    sums[model].entry(name.clone()).or_default().push((adapter.clone(), strength));
                }
            }
        }
        let mut sums = sums.into_iter();
        let changed: BTreeSet<String> = self.unet_weights.set_adapters(sums.next().unwrap_or_default())?;
        let mut built = match &mut self.unet {
            Some(net) => net.reload(&self.net, &self.unet_weights, &changed)?,
            None => 0,
        };
        for ((w, tower), sum) in self.towers.iter_mut().zip(sums) {
            let changed = w.set_adapters(sum)?;
            if let Some(t) = tower {
                built += self.texts.reload_clip(t, w, &changed)?;
            }
        }
        self.loras = matched;
        Ok(built)
    }

    /// Encode a prompt. `(words)` and `(words:1.3)` weigh as in the stock nodes; a prompt longer
    /// than 75 tokens takes several windows.
    pub fn encode(&mut self, prompt: &str) -> Result<Text> {
        let t = self.tokenizer.as_ref().context("no merges.txt was given to read prompts with")?;
        // CLIP-L is filled up with end tokens, bigG and OpenCLIP-H with zeros
        let windows = self.kind.towers().iter().map(|(_, pad)| t.prompt(prompt, *pad)).collect::<Result<Vec<_>>>()?;
        self.encode_windows(&windows)
    }

    /// Encode tokens: for each text encoder (SDXL: CLIP-L, bigG) the same number of windows,
    /// start, end and padding tokens included.
    pub fn encode_windows(&mut self, windows: &[Vec<Window>]) -> Result<Text> {
        self.encode_windows_at(windows, None)
    }

    /// [`Self::encode_windows`] reading the state `skip` layers short of the last (the model's own
    /// layer if `None`): "clip skip" is `skip` of the layer's number from the end, less one.
    pub fn encode_windows_at(&mut self, windows: &[Vec<Window>], skip: Option<usize>) -> Result<Text> {
        ensure!(windows.len() == self.towers.len(), "tokens for {} text encoders, the model has {}", windows.len(), self.towers.len());
        let count = windows[0].len();
        ensure!(count > 0 && windows.iter().all(|w| w.len() == count), "the text encoders' windows differ in number");
        self.load(Part::Text)?;
        let tap = self.kind.tap(skip);
        if let Some(n) = skip {
            let layers = self.towers.iter().filter_map(|t| t.1.as_ref()).map(|t| t.shape.layers).min().unwrap_or(0);
            ensure!(n < layers, "a text encoder of {layers} layers cannot be read {n} layers short of its last");
        }
        let mut parts: Vec<(Vec<f32>, usize)> = Vec::new();
        let mut pooled = None;
        for (tower, windows) in windows.iter().enumerate() {
            let (w, net) = &self.towers[tower];
            let net = net.as_ref().context("a text encoder is not loaded")?;
            let run = |ids: &[u32]| self.texts.encode_clip(net, w, ids, tap);
            let mut rows = Vec::new();
            for (i, window) in windows.iter().enumerate() {
                ensure!(window.len() == net.shape.positions, "a window of {} tokens, the encoder takes {}", window.len(), net.shape.positions);
                let ids: Vec<u32> = window.iter().map(|t| t.0).collect();
                let mut e = run(&ids)?;
                if i == 0 && self.kind.pooled_tower() == Some(tower) {
                    pooled = Some(std::mem::take(&mut e.pooled));
                }
                if window.iter().any(|t| t.1 != 1.0) {
                    // a weight moves a row away from an empty prompt's
                    let pad = self.kind.towers()[tower].1;
                    let mut empty = vec![pad; ids.len()];
                    (empty[0], empty[1]) = (host_clip::END - 1, host_clip::END);
                    let empty = run(&empty)?.hidden;
                    let d = net.shape.d;
                    for ((row, base), t) in e.hidden.chunks_exact_mut(d).zip(empty.chunks_exact(d)).zip(window) {
                        if t.1 != 1.0 {
                            row.iter_mut().zip(base).for_each(|(v, b)| *v = (*v - b) * t.1 + b);
                        }
                    }
                }
                rows.extend(e.hidden);
            }
            parts.push((rows, net.shape.d));
        }
        let tokens = parts[0].0.len() / parts[0].1;
        let rows = match &parts[..] {
            [(rows, _)] => rows.clone(),
            _ => (0..tokens).flat_map(|i| parts.iter().flat_map(move |(rows, d)| &rows[i * d..(i + 1) * d])).copied().collect(),
        };
        Ok(Text { rows, tokens, pooled })
    }

    /// The model's estimate of the clean latents from `x` at noise level `sigma`, for each of
    /// `conditions`, all in one run of the network.
    pub fn denoise(&mut self, x: &Latents, sigma: f32, conditions: &[Condition]) -> Result<Vec<Vec<f32>>> {
        ensure!(x.n > 0 && x.data.len() == x.n * CHANNELS * x.h * x.w, "{} values are not {} latents of {CHANNELS}x{}x{}", x.data.len(), x.n, x.h, x.w);
        ensure!(!conditions.is_empty() && sigma > 0.0, "no condition, or a noise level of {sigma}");
        ensure!(matches!(self.kind, Kind::Sd15 | Kind::Sdxl), "denoise is for SD 1.5 and SDXL; the others are driven through predict");
        let width = self.kind.context();
        let batch = x.n * conditions.len();
        // texts of different lengths are repeated to a common one, which changes no attention
        let tokens = conditions.iter().fold(1, |a, c| lcm(a, c.text.tokens));
        let scale = Schedule::scale(sigma);
        let one: Vec<f32> = x.data.iter().map(|v| v * scale).collect();
        let (mut latent, mut context, mut vector) = (Vec::with_capacity(one.len() * conditions.len()), Vec::new(), Vec::new());
        for c in conditions {
            latent.extend_from_slice(&one);
            ensure!(c.text.tokens > 0 && c.text.rows.len() == c.text.tokens * width, "a text of {} values in {} rows is not this model's", c.text.rows.len(), c.text.tokens);
            for _ in 0..x.n {
                for _ in 0..tokens / c.text.tokens {
                    context.extend_from_slice(&c.text.rows);
                }
                if self.kind == Kind::Sdxl {
                    let pooled = c.text.pooled.as_ref().context("SDXL needs the pooled text")?;
                    vector.extend(sdxl_vector(pooled, c.framing.size, c.framing.corner, c.framing.target));
                }
            }
        }
        let steps = vec![self.schedule.step(sigma); batch];
        let input = Input { latent: &latent, batch, height: x.h, width: x.w, steps: &steps, context: &context, vector: (self.kind == Kind::Sdxl).then_some(&vector[..]) };
        let noise = self.predict(&input)?;
        Ok(noise.chunks_exact(x.data.len()).map(|e| x.data.iter().zip(e).map(|(x, e)| x - sigma * e).collect()).collect())
    }

    /// The noise the UNet finds in latents already scaled for their noise level.
    pub fn predict(&mut self, input: &Input) -> Result<Vec<f32>> {
        self.predict_with(input, None)
    }

    /// [`Self::predict`] with residuals added by a ControlNet or an adapter.
    pub fn predict_with(&mut self, input: &Input, control: Option<&unet::Control>) -> Result<Vec<f32>> {
        self.load(Part::UNet)?;
        let net = self.unet.as_ref().context("the UNet is not loaded")?;
        let noise = self.net.finite(|b| net.predict_with(b, input, control))?;
        self.net.profile.report(self.net.gpu(), "UNet");
        Ok(noise)
    }

    /// Put the ControlNet of the file at `path` on the device: its number, how many residuals it gives and what its
    /// weights take there. Its text must be this model's.
    pub fn open_control(&mut self, path: &str) -> Result<(usize, usize, u64)> {
        let file = Arc::new(SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?);
        let w = unet::control::source(file).with_context(|| format!("{path} is no ControlNet of the SD family"))?;
        let config = unet::config(&w, None)?;
        ensure!((config.context == self.kind.context() || config.context == 0) && config.vector.unwrap_or(0) == self.kind.vector(), "{path} is a ControlNet for text {} wide and a vector of {:?}; this model's are {} and {}", config.context, config.vector, self.kind.context(), self.kind.vector());
        ensure!(config.channels_in == CHANNELS, "{path} takes {} channels of latent", config.channels_in);
        let bytes = w.names().filter_map(|n| w.shape(n).ok()).map(|s| 2 * s.iter().product::<usize>() as u64).sum();
        let net = UNet::load(&self.net, &w, None)?;
        ensure!(net.is_control(), "{path} has no zero convolutions");
        let count = net.control_count();
        let id = self.controls.iter().position(Option::is_none).unwrap_or(self.controls.len());
        if id == self.controls.len() {
            self.controls.push(None);
        }
        self.controls[id] = Some(net);
        Ok((id, count, bytes))
    }

    /// Take a ControlNet off the device.
    pub fn close_control(&mut self, id: usize) -> Result<()> {
        ensure!(self.controls.get_mut(id).and_then(Option::take).is_some(), "no ControlNet {id}");
        self.guides.remove(&id);
        self.images.gpu().release_pool_memory()
    }

    /// What ControlNet `id` gives for latents already scaled for their noise level and a hint of eight times
    /// their sides: a residual for each input block and the middle block's.
    pub fn control_residuals(&mut self, id: usize, input: &Input, hint: &[f32]) -> Result<Vec<(Vec<f32>, [usize; 3])>> {
        let net = self.controls.get(id).and_then(Option::as_ref).with_context(|| format!("no ControlNet {id}"))?;
        let shapes = std::cell::RefCell::new(Vec::new());
        let flat = self.net.finite(|b| {
            let residuals = net.control_residuals(b, input, hint)?;
            *shapes.borrow_mut() = residuals.iter().map(|(v, s)| (v.len(), *s)).collect::<Vec<_>>();
            Ok(residuals.into_iter().flat_map(|(v, _)| v).collect())
        })?;
        self.net.profile.report(self.net.gpu(), "ControlNet");
        let mut rest = &flat[..];
        Ok(shapes.into_inner().into_iter().map(|(n, s)| {
            let (now, later) = rest.split_at(n);
            rest = later;
            (now.to_vec(), s)
        }).collect())
    }

    /// [`Self::control_residuals`] with the residuals left on the device: the number of the set they are in. The hint
    /// (`None` to use the one of the last call with the same `key`) is kept as what it becomes at the first level.
    pub fn control_run_device(&mut self, id: usize, input: &Input, hint: Option<&[f32]>, key: u64) -> Result<(u64, Vec<[usize; 3]>)> {
        ensure!(self.sets.len() < MAX_SETS, "{} sets of residuals are held and not released", self.sets.len());
        let net = self.controls.get(id).and_then(Option::as_ref).with_context(|| format!("no ControlNet {id}"))?;
        let size = [input.batch, input.height, input.width];
        let cached = self.guides.get(&id).is_some_and(|g| g.key == key && g.size == size);
        if !cached {
            let hint = hint.with_context(|| format!("no hint for key {key} and {size:?} is held"))?;
            let tensor = net.control_guide(&self.net, size[0], size[1], size[2], hint)?;
            self.guides.insert(id, Guide { key, size, tensor });
        }
        let guide = &self.guides[&id].tensor;
        let tensors = net.control_tensors(&self.net, input, guide)?;
        self.net.profile.report(self.net.gpu(), "ControlNet");
        let shapes = tensors.iter().map(|t| { let s = self.net.shape(t); [s.c, s.h, s.w] }).collect();
        let set = self.next_set;
        self.next_set += 1;
        self.sets.insert(set, tensors);
        Ok((set, shapes))
    }

    /// One residual of a set, `[batch][channels][height][width]`, with its channels, height and width.
    pub fn fetch_residual(&self, set: u64, index: usize) -> Result<(Vec<f32>, [usize; 3])> {
        let t = self.sets.get(&set).with_context(|| format!("no set of residuals {set}"))?.get(index).with_context(|| format!("no residual {index} in set {set}"))?;
        let s = self.net.shape(t);
        Ok((unet::planar(&self.net.download(t)?, s), [s.c, s.h, s.w]))
    }

    /// Let go of a set of residuals.
    pub fn free_set(&mut self, set: u64) -> Result<()> {
        ensure!(self.sets.remove(&set).is_some(), "no set of residuals {set}");
        Ok(())
    }

    /// [`Self::predict`] with residuals from sets on the device: each place (`inputs` before the middle block's, then
    /// the output blocks') gets the sum of its terms; `places` is how many there are.
    pub fn predict_device(&mut self, input: &Input, places: usize, inputs: usize, terms: &[Term]) -> Result<Vec<f32>> {
        self.load(Part::UNet)?;
        ensure!(places > inputs, "control for {places} places with {inputs} before the middle one");
        let mut owned: Vec<Option<Tensor>> = (0..places).map(|_| None).collect();
        let mut single: Vec<Option<&Tensor>> = vec![None; places];
        let net = &self.net;
        for place in 0..places {
            let mine: Vec<&Term> = terms.iter().filter(|t| t.place == place).collect();
            let mut parts = Vec::with_capacity(mine.len());
            for t in &mine {
                let set = self.sets.get(&t.set).with_context(|| format!("no set of residuals {}", t.set))?;
                parts.push((set.get(t.index).with_context(|| format!("set {} has {} residuals, not {}", t.set, set.len(), t.index))?, t.scale));
            }
            match parts[..] {
                [] => {}
                [(r, 1.0)] => single[place] = Some(r),
                _ => {
                    // more than four terms (a long chain of ControlNets) cost one more rounding for each three
                    let take = parts.len().min(4);
                    let mut sum = net.sum_scaled(&parts[..take])?;
                    let mut rest = &parts[take..];
                    while !rest.is_empty() {
                        let take = rest.len().min(3);
                        let mut group = vec![(&sum, 1.0f32)];
                        group.extend_from_slice(&rest[..take]);
                        sum = net.sum_scaled(&group)?;
                        rest = &rest[take..];
                    }
                    owned[place] = Some(sum);
                }
            }
        }
        ensure!(terms.iter().all(|t| t.place < places), "a term for a place past the {places}");
        let pick = |p: usize| owned[p].as_ref().or(single[p]);
        let control = unet::DeviceControl { input: (0..inputs).map(pick).collect(), middle: pick(inputs), output: (inputs + 1..places).map(pick).collect() };
        let unet = self.unet.as_ref().context("the UNet is not loaded")?;
        let noise = self.net.finite(|b| unet.predict_device(b, input, &control))?;
        self.net.profile.report(self.net.gpu(), "UNet");
        Ok(noise)
    }

    /// If a part is on the device.
    pub fn has(&self, part: Part) -> bool {
        match part {
            Part::Text => self.towers.iter().any(|t| t.1.is_some()),
            Part::UNet => self.unet.is_some(),
            Part::Autoencoder => self.vae.is_some(),
        }
    }

    /// The factor between the autoencoder's latents and the model's.
    pub fn latent_scale(&self) -> f32 {
        if matches!(self.kind, Kind::Sdxl | Kind::Refiner) { SDXL_SCALE } else { SD15_SCALE }
    }

    /// The pictures of clean latents, one `[3][1][8h][8w]` each, not clamped to -1..1.
    pub fn decode(&mut self, x: &Latents) -> Result<Vec<Planar>> {
        ensure!(x.n > 0 && x.data.len() == x.n * CHANNELS * x.h * x.w, "{} values are not {} latents of {CHANNELS}x{}x{}", x.data.len(), x.n, x.h, x.w);
        self.load_vae(false)?;
        let (vae, _) = self.vae.as_ref().context("the autoencoder is not loaded")?;
        let scale = self.latent_scale();
        let decode = |z: &[f32]| {
            let y = vae.decode(&self.images, &Planar::new(z.iter().map(|v| v / scale).collect(), Shape::new(1, x.h, x.w, CHANNELS))?)?;
            ensure!(y.data.iter().all(|v| v.is_finite()), "the decoder gave values that are not finite");
            Ok(y)
        };
        let out = x.data.chunks_exact(CHANNELS * x.h * x.w).map(decode).collect();
        self.images.profile.report(self.images.gpu(), "decoder");
        out
    }

    /// The latent of a picture `[3][1][h][w]` in -1..1, sides multiples of 8: the mean, or a
    /// sample if `noise` gives 4 h/8 w/8 normal values.
    pub fn encode_image(&mut self, picture: &Planar, noise: Option<&[f32]>) -> Result<Latents> {
        self.load_vae(true)?;
        let (vae, _) = self.vae.as_ref().context("the autoencoder is not loaded")?;
        let mut z = vae.latent_of(&vae.encode(&self.images, picture)?, noise)?;
        let scale = self.latent_scale();
        z.data.iter_mut().for_each(|v| *v *= scale);
        ensure!(z.data.iter().all(|v| v.is_finite()), "the encoder gave values that are not finite");
        Ok(Latents { n: 1, h: z.shape.h, w: z.shape.w, data: z.data })
    }
}

fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x.max(1) * b
}

#[cfg(test)]
mod tests {
    use ojas_diffusion::rel_l2;
    use ojas_formats::safetensors::SafeTensors;

    use super::*;

    /// The released SDXL weights (`OJAS_SDXL`) against `real.safetensors` of
    /// `tools/unet/reference.py real` (`OJAS_SDXL_REF`): each stage from the reference's input.
    #[test]
    #[ignore = "needs a CUDA device, OJAS_SDXL and OJAS_SDXL_REF"]
    fn sdxl_matches_the_reference() {
        let r = SafeTensors::open(&std::env::var("OJAS_SDXL_REF").expect("OJAS_SDXL_REF")).unwrap();
        let f = |n: &str| r.f32(n).unwrap();
        let mut gpu = CudaGpu::new(0).unwrap();
        let mut sd = StableDiffusion::open(&mut gpu, &std::env::var("OJAS_SDXL").expect("OJAS_SDXL"), None).unwrap();
        let mut worst = Vec::new();
        let mut check = |what: String, got: &[f32], want: &[f32], limit: f64| {
            let e = rel_l2(got, want);
            eprintln!("{what}: rel-L2 {e:.2e} (limit {limit})");
            if !(e <= limit) {
                worst.push(what);
            }
        };

        sd.load(Part::Text).unwrap();
        for (i, name) in ["clip_l", "clip_g"].iter().enumerate() {
            let (w, net) = &sd.towers[i];
            for p in 0..2 {
                let ids: Vec<u32> = f(&format!("{name}.{p}.ids")).iter().map(|&v| v as u32).collect();
                let e = sd.texts.encode_clip(net.as_ref().unwrap(), w, &ids, host_clip::SDXL).unwrap();
                let limit = [0.002, 0.003][i];
                check(format!("{name} prompt {p}, state"), &e.hidden, &f(&format!("{name}.{p}.hidden")), limit);
                check(format!("{name} prompt {p}, pooled"), &e.pooled, &f(&format!("{name}.{p}.pooled")), limit);
            }
        }
        sd.release(Part::Text).unwrap();

        sd.load(Part::UNet).unwrap();
        let (context, vector) = (f("context"), f("vector"));
        for run in 0..3 {
            let (latent, steps, s) = (f(&format!("{run}.latent")), f(&format!("{run}.steps")), r.shape(&format!("{run}.latent")).unwrap());
            let input = Input { latent: &latent, batch: s[0], height: s[2], width: s[3], steps: &steps, context: &context, vector: Some(&vector) };
            let net = sd.unet.as_ref().unwrap();
            net.predict(&sd.net, &input).unwrap();
            let t = std::time::Instant::now();
            let got = net.predict(&sd.net, &input).unwrap();
            sd.net.profile.report(sd.net.gpu(), "two calls");
            eprintln!("a call of {s:?} in {:.4} s", t.elapsed().as_secs_f64());
            check(format!("UNet, step {}", steps[0]), &got, &f(&format!("{run}.out")), 0.01);
        }
        eprintln!("stock at half precision, step 999: rel-L2 {:.2e}", rel_l2(&f("0.stock_half"), &f("0.out")));
        sd.release(Part::UNet).unwrap();

        let s = r.shape("vae.z").unwrap();
        let z: Vec<f32> = f("vae.z").iter().map(|v| v * SDXL_SCALE).collect();
        let y = sd.decode(&Latents { data: z, n: 1, h: s[2], w: s[3] }).unwrap().remove(0);
        check("autoencoder, decoder".into(), &y.data, &f("vae.pixels"), 0.003);
        let image = Planar::new(f("vae.image"), Shape::new(1, 8 * s[2], 8 * s[3], 3)).unwrap();
        let z = sd.encode_image(&image, None).unwrap();
        // the network magnifies rounding (halving the picture's precision alone moves its latent by
        // 0.02), so the measure is the stock nodes' own distance from float32
        let stock = rel_l2(&f("vae.stock_z"), &f("vae.z"));
        let got: Vec<f32> = z.data.iter().map(|v| v / SDXL_SCALE).collect();
        check("autoencoder, encoder, against half of stock's error".into(), &got, &f("vae.z"), stock / 2.0);
        assert!(worst.is_empty(), "over the limit: {worst:?}");
    }

    /// A small random checkpoint laid out as SD 1.5's (`tools/unet/reference.py tiny`), each
    /// call of the session against the reference framework.
    #[test]
    #[ignore = "needs a CUDA device and the folder tools/unet/reference.py writes (OJAS_UNET_REF)"]
    fn an_sd15_checkpoint_matches_the_reference() {
        let dir = std::env::var("OJAS_UNET_REF").expect("OJAS_UNET_REF");
        let r = SafeTensors::open(&format!("{dir}/checkpoint_sd15.ref.safetensors")).unwrap();
        let f = |n: &str| r.f32(n).unwrap();
        let close = |what: &str, got: &[f32], want: &[f32]| {
            let e = rel_l2(got, want);
            eprintln!("{what}: rel-L2 {e:.2e}");
            assert!(e < 3e-3, "{what}: {e}");
        };
        let mut gpu = CudaGpu::new(0).unwrap();
        let mut sd = StableDiffusion::open(&mut gpu, &format!("{dir}/checkpoint_sd15.safetensors"), None).unwrap();
        assert_eq!(sd.kind, Kind::Sd15);
        assert!(sd.encode("a prompt").is_err(), "a prompt without merges.txt");
        let texts: Vec<Text> = f("ids").chunks_exact(77).map(|ids| sd.encode_windows(&[vec![ids.iter().map(|&i| (i as u32, 1.0)).collect()]]).unwrap()).collect();
        assert!(texts.iter().all(|t| t.tokens == 77 && t.pooled.is_none()));
        close("text", &texts.iter().flat_map(|t| t.rows.clone()).collect::<Vec<_>>(), &f("text"));
        let framing = Framing::whole(128, 192);
        let conditions: Vec<Condition> = texts.iter().map(|text| Condition { text, framing }).collect();
        let latents = |n: &str| Latents { data: f(n), n: 1, h: 16, w: 24 };
        let clean = sd.denoise(&latents("x"), f("sigma")[0], &conditions).unwrap();
        close("clean latents", &clean.concat(), &f("clean"));
        // a text twice as long that repeats itself is the same text
        let twice = Text { rows: texts[0].rows.repeat(2), tokens: 154, pooled: None };
        let long = sd.denoise(&latents("x"), f("sigma")[0], &[Condition { text: &twice, framing }, conditions[1]]).unwrap();
        close("texts of two lengths", &long.concat(), &f("clean"));
        close("picture", &sd.decode(&latents("z")).unwrap()[0].data, &f("pixels"));
        let z = sd.encode_image(&Planar::new(f("image"), Shape::new(1, 128, 192, 3)).unwrap(), None).unwrap();
        close("latent of a picture", &z.data, &f("latent"));
        // released and used again
        sd.release(Part::UNet).unwrap();
        assert_eq!(sd.denoise(&latents("x"), f("sigma")[0], &conditions).unwrap(), clean);
    }
}
