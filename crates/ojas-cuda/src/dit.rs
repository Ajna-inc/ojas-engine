//! One interface over the picture and video transformers: what a file holds, from its header
//! alone ([`Info::read`]); the model on the device ([`Dit`]); a denoising step for a caption;
//! and adapters beside the weights. Another thread can follow a step and stop it ([`Watch`]).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use ojas_diffusion::control::{self as control, ControlInfo, Family};
use ojas_diffusion::convrot::Matrix;
use ojas_diffusion::mmdit::Reference;
use ojas_diffusion::placing::{self, Alias, Placed, Sites};
use ojas_diffusion::update::Base;
use ojas_diffusion::qwen_image::{Picture, Step};
use ojas_diffusion::qwen_image_v1 as qv1;
use ojas_diffusion::auraflow::{self, Step as AuraStep};
use ojas_diffusion::hidream::{self, Step as HiDreamStep};
use ojas_diffusion::kandinsky5::{self, Step as KandinskyStep};
use ojas_diffusion::omnigen2::{self, Step as OmniStep};
use ojas_diffusion::pixart::{self, Step as PixArtStep};
use ojas_diffusion::sd3::{self, Step as Sd3Step};
use ojas_diffusion::wan::WanConfig;
use ojas_diffusion::{chroma as chroma_host, flux1, flux2, krea2, moss as moss_host, qwen_image, zimage as zhost};
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeIndex;

use crate::adapt::{self, Attached, Part, Small};
use crate::control::{Control, QRun, ZRun};
use crate::chroma::{Chroma, ChromaText};
use crate::flux1::{Flux1, Flux1Text};
use crate::moss::{Moss, MossText};
use crate::flux2::{Flux2, Flux2Text};
use crate::krea2::{Krea2, Krea2Text};
use crate::lora::LoraSlot;
use crate::ltx::LtxGpu;
use crate::qwen_image::QwenImage;
use crate::auraflow::AuraFlow;
use crate::hidream::HiDream;
use crate::kandinsky5::Kandinsky5;
use crate::omnigen2::OmniGen2;
use crate::cosmos2::Cosmos2;
use crate::hydit::HunyuanDit;
use ojas_diffusion::hydit::{self, Step as HyStep};
use ojas_diffusion::cosmos2::{self, Step as CosmosStep};
use crate::pixart::PixArt;
use crate::sd3::Sd3;
use crate::qwen_image_v1::QwenImage1;
use crate::wan::Wan;
use crate::zimage::ZImage;
use crate::CudaGpu;

/// Captions kept ready on the device; a guided step has two.
const CAPTIONS: usize = 8;

/// How far a step is, and the wish to stop it. The step looks at the wish before every block it
/// queues, and waits for the device only once in about [`WAIT`]: a stop takes that long.
#[derive(Default, Debug)]
pub struct Watch {
    stop: AtomicBool,
    done: AtomicUsize,
    total: AtomicUsize,
}

/// Work queued ahead of what the device does, at most, but for a block that takes longer.
const WAIT: Duration = Duration::from_millis(100);

/// The device's pace in the step that runs.
#[derive(Clone, Copy)]
pub(crate) struct Pace {
    /// The last wait's end, and the blocks done then.
    since: Instant,
    done: usize,
    /// The block before which to wait next.
    next: usize,
}

impl Watch {
    /// Before a step: nothing done, no wish to stop.
    pub fn reset(&self) {
        self.stop.store(false, Ordering::SeqCst);
        self.done.store(0, Ordering::SeqCst);
        self.total.store(0, Ordering::SeqCst);
    }
    pub fn cancel(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }
    /// Blocks done and blocks in all, of the step that runs or ran last.
    pub fn progress(&self) -> (usize, usize) {
        (self.done.load(Ordering::SeqCst), self.total.load(Ordering::SeqCst))
    }
}

/// The error of a step that was stopped through its [`Watch`].
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("the step was cancelled")
    }
}

impl std::error::Error for Cancelled {}

impl LtxGpu<'_> {
    /// Before queueing block `done` of `total`: with a watcher, stop if asked to, and now and
    /// then wait for the blocks before it and say how many they are.
    pub(crate) fn tick(&self, done: usize, total: usize) -> Result<()> {
        let Some(w) = &self.watch else { return Ok(()) };
        w.total.store(total, Ordering::SeqCst);
        let stopped = || if w.stop.load(Ordering::SeqCst) { Err(Cancelled.into()) } else { Ok(()) };
        stopped()?;
        let last = self.pace.get().filter(|p| done > p.done);
        if last.is_some_and(|p| done < p.next) {
            return Ok(());
        }
        self.sync()?;
        w.done.store(done, Ordering::SeqCst);
        // what one block took since the last wait; before the first block there was no wait
        let ahead = last.map_or(1, |p| blocks_in(WAIT, p.since.elapsed() / (done - p.done) as u32));
        self.pace.set(Some(Pace { since: Instant::now(), done, next: done + ahead }));
        stopped()
    }
}

/// How many blocks that take `each` fit into `time`; one at least.
fn blocks_in(time: Duration, each: Duration) -> usize {
    (time.as_nanos() / each.as_nanos().max(1)).clamp(1, 1 << 16) as usize
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    ZImage,
    /// Lumina-Image 2: the blocks of Z-Image with heads of 96, grouped key/value heads and no padding.
    Lumina2,
    Flux1,
    /// Chroma: FLUX.1 with its modulations made by a small network; no pooled vector.
    Chroma,
    /// MOSS-Image: one stream of blocks, a shared modulation, FLUX.2's autoencoder.
    Moss,
    Flux2,
    Krea2,
    QwenImage21,
    /// The original Qwen-Image and its Edit variants.
    QwenImage,
    Sd3,
    /// PixArt-Alpha and PixArt-Sigma: epsilon prediction, a T5 caption, 4 latent channels.
    PixArt,
    /// AuraFlow: a velocity, a T5 caption, 4 latent channels.
    AuraFlow,
    /// HiDream-I1: a negated velocity, T5 states, Llama states of 32 layers and a pooled CLIP vector (the last two as the pooled input).
    HiDream,
    /// Kandinsky 5 Image Lite: a velocity, Qwen2.5-VL text states, the pooled CLIP-L vector.
    Kandinsky5,
    /// OmniGen2 (text to image): a negated velocity, Qwen2.5-VL text states.
    OmniGen2,
    /// Cosmos-Predict2 and Anima: a velocity, text rows of 1024 (Anima: Qwen3 states, with the T5 token ids as the pooled input), 16 latent channels.
    Cosmos2,
    /// Hunyuan-DiT: noise prediction, CLIP and T5 rows packed as one caption (333 rows of 2048), the size values and masks as the pooled input.
    HunyuanDit,
    Wan,
}

impl Kind {
    pub const ALL: [Kind; 18] = [Kind::ZImage, Kind::Lumina2, Kind::Flux1, Kind::Chroma, Kind::Moss, Kind::Flux2, Kind::Krea2, Kind::QwenImage21, Kind::QwenImage, Kind::Sd3, Kind::PixArt, Kind::AuraFlow, Kind::HiDream, Kind::Kandinsky5, Kind::OmniGen2, Kind::Cosmos2, Kind::HunyuanDit, Kind::Wan];

    pub fn name(self) -> &'static str {
        match self {
            Kind::ZImage => "zimage",
            Kind::Lumina2 => "lumina2",
            Kind::Flux1 => "flux1",
            Kind::Chroma => "chroma",
            Kind::Moss => "moss",
            Kind::Flux2 => "flux2",
            Kind::Krea2 => "krea2",
            Kind::QwenImage21 => "qwen_image21",
            Kind::QwenImage => "qwen_image",
            Kind::Sd3 => "sd3",
            Kind::PixArt => "pixart",
            Kind::AuraFlow => "auraflow",
            Kind::HiDream => "hidream",
            Kind::Kandinsky5 => "kandinsky5",
            Kind::OmniGen2 => "omnigen2",
            Kind::Cosmos2 => "cosmos2",
            Kind::HunyuanDit => "hydit",
            Kind::Wan => "wan",
        }
    }

    pub fn from_name(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == name)
    }

    /// The other names adapter files have for a model's weights.
    fn names(self, sites: &Sites) -> Vec<Alias> {
        match self {
            Kind::ZImage | Kind::Lumina2 => placing::zimage_names(sites),
            Kind::Flux2 => placing::flux2_names(sites),
            Kind::Krea2 => placing::krea2_names(sites),
            Kind::QwenImage21 => placing::qwen_image_names(sites),
            Kind::Flux1 | Kind::Chroma => placing::flux1_names(sites),
            Kind::QwenImage | Kind::Sd3 | Kind::PixArt | Kind::AuraFlow | Kind::HiDream | Kind::Kandinsky5 | Kind::OmniGen2 | Kind::Cosmos2 | Kind::HunyuanDit | Kind::Wan | Kind::Moss => vec![],
        }
    }
}

/// What a transformer's file holds, from its header.
#[derive(Clone, Debug)]
pub struct Info {
    pub kind: Kind,
    pub path: String,
    /// What the names in the file have in front of the model's own.
    prefix: &'static str,
    /// Latent channels in and out.
    pub channels: usize,
    pub out_channels: usize,
    /// A latent's sides are multiples of this.
    pub patch: usize,
    /// Width of a caption row.
    pub context: usize,
    /// Width of the pooled caption vector a step takes beside the caption (FLUX.1), else 0.
    pub pooled: usize,
    /// Takes the prompt's token ids as the pooled input, as many as the prompt has (Anima).
    pub ids: bool,
    /// Takes a guidance scale (FLUX.1 dev).
    pub guided: bool,
    /// Takes clips, and a noise level for every latent frame.
    pub video: bool,
    /// Takes reference pictures.
    pub references: bool,
    /// A Wan file's extra inputs: the channels of the reference picture's latent, whether it has a camera adapter (24 channels at 8
    /// times the latent's sides), the channels of VACE's second video, the width of the model; 0 for what the file does not take.
    pub wan_inputs: [usize; 4],
    /// Width of the model, and its blocks of the stack that control files are added to (Z-Image's
    /// main layers, Qwen-Image's blocks); zero for a model that takes no control files.
    pub dim: usize,
    pub layers: usize,
    /// Bytes of the file, which is about what the weights take on the device.
    pub bytes: u64,
    /// The weights an adapter may change.
    pub sites: Sites,
    pub aliases: Vec<Alias>,
}

impl Info {
    /// Reads the header of a safetensors file; no weights and no device.
    pub fn read(kind: Kind, path: &str) -> Result<Info> {
        let mut magic = [0; 4];
        std::io::Read::read_exact(&mut std::fs::File::open(path)?, &mut magic)?;
        ensure!(&magic != b"GGUF", "a GGUF file: {} models are read from safetensors files only", kind.name());
        let ix = if kind == Kind::Wan { ojas_diffusion::wan::open(path)? } else { SafeIndex::open_file(path)? };
        let prefix = ["model.diffusion_model.net.", "diffusion_model.net.", "net.", "model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.names().any(|n| n.starts_with(p))).unwrap_or("");
        let g = || Gguf::open_safetensors(path, prefix);
        let (mut pooled, mut guided, mut ids) = (0, false, false);
        let mut wan_inputs = [0; 4];
        let (channels, out_channels, patch, context) = match kind {
            Kind::ZImage | Kind::Lumina2 => {
                let (context, _) = ojas_diffusion::convrot::shape(&g()?, "cap_embedder.1")?;
                (zhost::CHANNELS, zhost::CHANNELS, 2, context)
            }
            Kind::Flux1 => {
                let c = flux1::Config::read(&ix)?;
                (pooled, guided) = (c.pooled, c.guidance);
                (c.channels, c.out_channels, flux1::PATCH, c.context)
            }
            Kind::Chroma => {
                let c = chroma_host::Config::read(&ix)?;
                // a guidance scale goes through the approximator (0 in practice)
                guided = true;
                (c.channels, c.channels, flux1::PATCH, c.context)
            }
            Kind::Moss => {
                let c = moss_host::Config::from_weights(&g()?)?;
                (c.channels, c.channels, 1, c.text)
            }
            Kind::Flux2 => {
                let c = flux2::Config::from_weights(&g()?)?;
                // FLUX.2 dev has a guidance embedding
                guided = ix.contains(&format!("{prefix}guidance_in.in_layer.weight"));
                (c.channels, c.channels, 1, c.context)
            }
            Kind::Krea2 => {
                let c = krea2::Config::from_weights(&g()?)?;
                (c.channels, c.channels, krea2::PATCH, c.text_layers * c.text)
            }
            Kind::QwenImage21 => {
                let c = qwen_image::Config::read(&g()?)?;
                (c.channels, c.channels, 1, c.text)
            }
            Kind::QwenImage => {
                let c = qv1::Config::read(&qv1::Named { ix: &ix, prefix })?;
                (c.channels, c.channels, qv1::PATCH, c.text)
            }
            Kind::PixArt => {
                let c = pixart::Config::read(&qv1::Named { ix: &ix, prefix })?;
                // Alpha takes the picture's size and aspect ratio beside the caption
                pooled = if c.micro { 3 } else { 0 };
                (c.channels, c.channels, pixart::PATCH, c.context)
            }
            Kind::OmniGen2 => {
                let c = omnigen2::Config::read(&qv1::Named { ix: &ix, prefix })?;
                (c.channels, c.channels, omnigen2::PATCH, c.context)
            }
            Kind::HunyuanDit => {
                let c = hydit::Config::read(&qv1::Named { ix: &ix, prefix })?;
                pooled = hydit::POOLED;
                (c.channels, c.channels, hydit::PATCH, hydit::T5_WIDTH)
            }
            Kind::Cosmos2 => {
                let c = cosmos2::Config::read(&qv1::Named { ix: &ix, prefix })?;
                ids = c.adapter > 0;
                (c.channels, c.channels, cosmos2::PATCH, c.context)
            }
            Kind::Kandinsky5 => {
                let c = kandinsky5::Config::read(&qv1::Named { ix: &ix, prefix })?;
                pooled = c.pooled;
                (c.channels, c.channels, kandinsky5::PATCH, c.context)
            }
            Kind::HiDream => {
                let c = hidream::Config::read(&qv1::Named { ix: &ix, prefix })?;
                pooled = hidream::POOLED;
                (c.channels, c.channels, hidream::PATCH, 4096)
            }
            Kind::AuraFlow => {
                let c = auraflow::Config::read(&qv1::Named { ix: &ix, prefix })?;
                (c.channels, c.channels, auraflow::PATCH, c.context)
            }
            Kind::Sd3 => {
                let c = sd3::Config::read(&qv1::Named { ix: &ix, prefix })?;
                pooled = c.pooled;
                (c.channels, c.channels, sd3::PATCH, c.context)
            }
            Kind::Wan => {
                ensure!(prefix.is_empty(), "a Wan file whose tensors are named {prefix}... (a whole checkpoint) is not supported: use the transformer's own file");
                let c = WanConfig::read(&ix)?;
                wan_inputs = [c.ref_in, usize::from(c.camera_in > 0), c.vace_in, c.dim];
                // a picture encoder takes the CLIP vision features of the start picture beside the caption, as FLUX.1 takes its pooled vector
                pooled = c.img_tokens * ojas_diffusion::wan::CLIP_DIM;
                (c.in_dim, c.out_dim, ojas_diffusion::wan::PATCH, c.text_dim)
            }
        };
        let mut sites = Sites::new();
        for name in ix.names() {
            let Some(weight) = name.strip_prefix(prefix).and_then(|n| n.strip_suffix(".weight")) else { continue };
            // Fun camera's control adapter is run by the caller, not by the engine: no adapter reaches it
            if kind == Kind::Wan && weight.starts_with("control_adapter.") {
                continue;
            }
            let shape = ix.shape(name)?;
            if shape.len() >= 2 {
                sites.insert(weight.to_string(), (shape[0], shape[1..].iter().product()));
            }
        }
        let aliases = kind.names(&sites);
        // the transformer's own tensors: a whole checkpoint also holds the text encoders and the autoencoder
        let bytes = if prefix.is_empty() { std::fs::metadata(path)?.len() } else { ix.names().filter(|n| n.starts_with(prefix)).filter_map(|n| ix.get(n)).map(|t| t.nbytes() as u64).sum() };
        let (dim, layers) = match kind {
            Kind::ZImage | Kind::Lumina2 => (ix.shape(&format!("{prefix}x_embedder.weight"))?[0], (0..).take_while(|i| ix.contains(&format!("{prefix}layers.{i}.attention.qkv.weight"))).count()),
            Kind::QwenImage21 => {
                let c = qwen_image::Config::read(&g()?)?;
                (c.dim, c.layers)
            }
            Kind::Flux1 => {
                let c = flux1::Config::read(&ix)?;
                (c.hidden, c.double + c.single)
            }
            Kind::QwenImage => {
                let c = qv1::Config::read(&qv1::Named { ix: &ix, prefix })?;
                (c.dim, c.layers)
            }
            Kind::Sd3 => {
                let c = sd3::Config::read(&qv1::Named { ix: &ix, prefix })?;
                (c.dim, c.depth)
            }
            Kind::HunyuanDit => {
                let c = hydit::Config::read(&qv1::Named { ix: &ix, prefix })?;
                (c.dim, c.depth)
            }
            _ => (0, 0),
        };
        Ok(Info { kind, path: path.to_string(), prefix, channels, out_channels, patch, context, pooled, ids, guided, video: kind == Kind::Wan, references: matches!(kind, Kind::Flux1 | Kind::Flux2 | Kind::Krea2 | Kind::QwenImage21 | Kind::QwenImage | Kind::OmniGen2), wan_inputs, dim, layers, bytes, sites, aliases })
    }

    /// The weight `name` of the file as float32, and its bias. `open` keeps the file open.
    fn weight(&self, open: &mut Option<Gguf>, name: &str) -> Result<Base> {
        if self.kind == Kind::Wan {
            let ix = ojas_diffusion::wan::open(&self.path)?;
            let bias = format!("{name}.bias");
            let bias = ix.contains(&bias).then(|| ix.read_f32(&bias)).transpose()?;
            return Ok(Base { values: ojas_diffusion::wan::read(&ix, &format!("{name}.weight"))?, bias });
        }
        if matches!(self.kind, Kind::QwenImage | Kind::Sd3 | Kind::PixArt | Kind::AuraFlow | Kind::HiDream | Kind::Kandinsky5 | Kind::OmniGen2 | Kind::Cosmos2 | Kind::HunyuanDit) {
            let ix = SafeIndex::open_file(&self.path)?;
            let f = qv1::Named { ix: &ix, prefix: self.prefix };
            let bias = f.has(&format!("{name}.bias")).then(|| f.f32(&format!("{name}.bias"))).transpose()?;
            return Ok(Base { values: f.f32(&format!("{name}.weight"))?, bias });
        }
        if matches!(self.kind, Kind::Flux1 | Kind::Chroma) {
            // fp8 weights are read with their scales; the file may be a whole checkpoint
            let ix = SafeIndex::open_file(&self.path)?;
            let bias = format!("{}{name}.bias", self.prefix);
            let bias = ix.contains(&bias).then(|| ojas_diffusion::flux1::read(&ix, &bias)).transpose()?;
            return Ok(Base { values: ojas_diffusion::flux1::read(&ix, &format!("{}{name}.weight", self.prefix))?, bias });
        }
        if open.is_none() {
            *open = Some(Gguf::open_safetensors(&self.path, self.prefix)?);
        }
        let mut m = Matrix::load(open.as_mut().expect("just opened"), name)?;
        Ok(Base { bias: m.bias.take(), values: m.dense() })
    }

    /// Whether `len` values are what a step takes beside the caption: `pooled` of them, or for HiDream the CLIP vector and
    /// then Llama states of 32 layers in rows of 4096.
    pub fn pooled_fits(&self, len: usize) -> bool {
        if self.kind == Kind::HiDream {
            len > self.pooled && (len - self.pooled) % (ojas_diffusion::hidream::LLAMA_LAYERS * 4096) == 0
        } else if self.ids {
            len > 0
        } else {
            len == self.pooled
        }
    }

    /// What [`Self::pooled_fits`] wants, for a message.
    pub fn pooled_wanted(&self) -> String {
        if self.kind == Kind::HiDream {
            format!("{} CLIP values, then {} layers of Llama rows of 4096", self.pooled, ojas_diffusion::hidream::LLAMA_LAYERS)
        } else if self.ids {
            "the prompt's token ids".to_string()
        } else {
            self.pooled.to_string()
        }
    }

    /// Whether a step with these sizes can be run; says what is wrong with them otherwise.
    pub fn check(&self, x: &StepIn) -> Result<()> {
        let (name, StepIn { frames, height, width, .. }) = (self.kind.name(), *x);
        let len = [frames, height, width].iter().try_fold(self.channels, |a, &b| a.checked_mul(b)).context("a latent of that size")?;
        ensure!(len > 0 && x.latent.len() == len, "{name}: a latent of {} values is not {}x{frames}x{height}x{width}", x.latent.len(), self.channels);
        ensure!(height % self.patch == 0 && width % self.patch == 0, "{name}: the latent's sides, {width}x{height}, are not multiples of {}", self.patch);
        ensure!(self.video || frames == 1, "{name} makes pictures: {frames} frames");
        ensure!(x.sigmas.len() == 1 || self.video && x.sigmas.len() == frames, "{name}: {} noise levels for {frames} latent frames", x.sigmas.len());
        // Cosmos-Predict2's network is given the sampler's own sigma (up to 80), not a level in 0..1
        let top = if self.kind == Kind::Cosmos2 { 100.0 } else { 1.0 };
        ensure!(x.sigmas.iter().all(|s| (0.0..=top).contains(s)), "{name}: the noise levels {:?} are not all in 0..{top}", x.sigmas);
        ensure!(self.references || x.references.is_empty(), "{name} takes no reference pictures");
        let wan = &x.wan;
        ensure!(self.kind == Kind::Wan || (wan.reference.is_none() && wan.addend.is_none() && wan.vace.is_empty()), "{name} takes no Wan inputs");
        if self.kind == Kind::Wan {
            let [ref_in, camera, vace_in, wan_dim] = self.wan_inputs;
            if let Some(r) = wan.reference {
                ensure!(ref_in > 0, "{name}: this file has no reference convolution");
                ensure!(r.len() == ref_in * height * width, "{name}: a reference of {} values is not {ref_in}x{height}x{width}", r.len());
                ensure!(x.sigmas.len() == 1, "{name}: a reference picture with {} noise levels", x.sigmas.len());
            }
            if let Some(a) = wan.addend {
                ensure!(camera > 0, "{name}: this file has no camera adapter");
                ensure!(a.len() == frames * (height / self.patch) * (width / self.patch) * wan_dim, "{name}: {} camera values are not {frames} frames of tokens", a.len());
                ensure!(wan.reference.is_none(), "{name}: a reference picture with a camera adapter");
            }
            ensure!(vace_in > 0 || wan.vace.is_empty(), "{name}: this file has no VACE blocks");
            ensure!(vace_in == 0 || !wan.vace.is_empty(), "{name}: a VACE file needs a second video (zeros for none)");
            for (i, (v, s)) in wan.vace.iter().enumerate() {
                ensure!(v.len() == vace_in * frames * height * width && s.is_finite(), "{name}: VACE video {i} has {} values, not {vace_in}x{frames}x{height}x{width} (strength {s})", v.len());
            }
        }
        ensure!(self.pooled_fits(x.pooled.len()), "{name}: {} values of pooled text, {} wanted", x.pooled.len(), self.pooled_wanted());
        ensure!(self.guided || x.guidance.is_none(), "{name} has no guidance embedding: it takes no guidance scale");
        // Chroma takes a guidance scale too but is trained with none: 0 when it is not given
        ensure!(!self.guided || (self.kind == Kind::Chroma && x.guidance.is_none()) || x.guidance.is_some_and(f32::is_finite), "{name} is guidance-distilled: it needs a guidance scale");
        for (i, r) in x.references.iter().map(|r| &r.picture).enumerate() {
            let len = [r.height, r.width].iter().try_fold(self.channels, |a, &b| a.checked_mul(b)).context("a reference of that size")?;
            ensure!(len > 0 && r.latent.len() == len, "{name}: reference {i} has {} values, not {}x{}x{}", r.latent.len(), self.channels, r.height, r.width);
            ensure!(r.height % self.patch == 0 && r.width % self.patch == 0, "{name}: the sides of reference {i}, {}x{}, are not multiples of {}", r.width, r.height, self.patch);
        }
        for (i, c) in x.controls.iter().enumerate() {
            let family = match self.kind {
                Kind::ZImage => Family::ZImage,
                Kind::QwenImage21 => Family::QwenImage21,
                Kind::Flux1 => Family::Flux1,
                Kind::QwenImage => Family::QwenImage,
                Kind::Sd3 => Family::Sd3,
                Kind::HunyuanDit => Family::HunyuanDit,
                _ => anyhow::bail!("{name} takes no control files"),
            };
            c.info.check_for(family, self.dim, self.layers)?;
            ensure!(c.strength.is_finite(), "{name}: control {i} has a strength of {}", c.strength);
            // FLUX.1 files of XLabs take a picture eight times the latent's sides in 3 channels
            let want = if c.info.picture_hint { 3 * 64 * height * width } else { c.info.channels * height * width };
            ensure!(c.strength == 0.0 || c.latent.len() == want, "{name}: control {i} has {} values, not {want} ({}x{height}x{width} latent{})", c.latent.len(), c.info.channels, if c.info.picture_hint { " or a picture of 3 channels at 8 times the size" } else { "" });
            ensure!(c.mode < 0 || (c.mode as usize) < c.info.modes, "{name}: control {i} asks for mode {} of {}", c.mode, c.info.modes);
        }
        let slots: Vec<usize> = x.references.iter().map(|r| r.words_before).collect();
        ensure!(self.kind != Kind::QwenImage21 || slots.is_sorted() && slots.iter().all(|&s| s <= x.caption.len() / self.context), "{name}: the references do not follow each other in the caption");
        self.check_caption(x.caption)
    }

    pub fn check_caption(&self, caption: &[f32]) -> Result<()> {
        ensure!(!caption.is_empty() && caption.len() % self.context == 0, "{}: a caption of {} values is not rows of {}", self.kind.name(), caption.len(), self.context);
        Ok(())
    }
}

/// One denoising step's inputs. `latent` is `[channels][frames][height][width]`; `sigmas` is
/// one noise level in `[0, 1]`, or for a clip one a latent frame. `id` names the caption's
/// content: a step with an id seen before uses what was made of the caption then.
#[derive(Clone, Copy)]
pub struct StepIn<'a> {
    pub latent: &'a [f32],
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub sigmas: &'a [f32],
    pub caption: &'a [f32],
    pub id: u64,
    /// FLUX.1: the caption's pooled vector, and for dev the guidance scale. Empty and `None`
    /// for the others.
    pub pooled: &'a [f32],
    pub guidance: Option<f32>,
    pub references: &'a [Beside<'a>],
    /// Control files and the control pictures' latents (`[channels][height][width]`, the
    /// target's height and width) of this step. One of strength zero is not run, and not loaded
    /// if it was not; those the step does not list are given up.
    pub controls: &'a [ControlIn<'a>],
    /// FLUX.2 and Krea-2: modulate the references as at noise level zero. Qwen-Image always
    /// does.
    pub clean: bool,
    /// Wan models with more than a plain Wan model has: what they are given besides the latent and the caption.
    pub wan: WanIn<'a>,
}

/// What a step of a Wan file with a reference convolution, a camera adapter or VACE blocks is given (see `ojas_dit_set_wan`).
#[derive(Clone, Copy, Default)]
pub struct WanIn<'a> {
    /// The reference picture's latent `[ref_in][height][width]`.
    pub reference: Option<&'a [f32]>,
    /// The camera adapter's tokens `[frames * grid][dim]`.
    pub addend: Option<&'a [f32]>,
    /// VACE's second videos `[vace_in][frames][height][width]`, each with its strength.
    pub vace: &'a [(&'a [f32], f32)],
}

/// A control file and what it is given for one step.
#[derive(Clone, Copy)]
pub struct ControlIn<'a> {
    pub info: &'a ControlInfo,
    pub latent: &'a [f32],
    pub strength: f32,
    /// FLUX.1 union ControlNets: the control type (`-1`: none).
    pub mode: i32,
}

/// A reference picture and its place: FLUX.2 and Krea-2 put its tokens at `picture.at`,
/// Qwen-Image 2.1 puts them behind `words_before` rows of the caption.
#[derive(Clone, Copy)]
pub struct Beside<'a> {
    pub picture: Reference<'a>,
    pub words_before: usize,
}

enum Model {
    ZImage(ZImage),
    Flux1(Flux1),
    Chroma(Chroma),
    Moss(Moss),
    Flux2(Flux2),
    Krea2(Krea2),
    QwenImage21(QwenImage),
    QwenImage(QwenImage1),
    Sd3(Sd3),
    PixArt(PixArt),
    AuraFlow(AuraFlow),
    HiDream(HiDream),
    Kandinsky5(Kandinsky5),
    OmniGen2(OmniGen2),
    Cosmos2(Cosmos2),
    HunyuanDit(HunyuanDit),
    Wan(Wan),
}

impl Model {
    fn parts(&mut self) -> Vec<Part<'_>> {
        match self {
            Model::ZImage(m) => m.parts(),
            Model::Flux1(m) => m.parts(),
            Model::Chroma(m) => m.parts(),
            Model::Moss(m) => m.parts(),
            Model::Flux2(m) => m.parts(),
            Model::Krea2(m) => m.parts(),
            Model::QwenImage21(m) => m.parts(),
            Model::QwenImage(m) => m.parts(),
            Model::Sd3(m) => m.parts(),
            Model::PixArt(m) => m.parts(),
            Model::AuraFlow(m) => m.parts(),
            Model::HiDream(m) => m.parts(),
            Model::Kandinsky5(m) => m.parts(),
            Model::OmniGen2(m) => m.parts(),
            Model::Cosmos2(m) => m.parts(),
            Model::HunyuanDit(m) => m.parts(),
            Model::Wan(m) => m.parts(),
        }
    }

    /// The weights that are not among the parts.
    fn small(&mut self) -> Vec<Small<'_>> {
        match self {
            Model::ZImage(m) => m.small(),
            Model::Krea2(m) => m.small(),
            Model::QwenImage21(m) => m.small(),
            Model::QwenImage(m) => m.small(),
            Model::Sd3(m) => m.small(),
            Model::PixArt(m) => m.small(),
            Model::AuraFlow(m) => m.small(),
            Model::HiDream(m) => m.small(),
            Model::Kandinsky5(m) => m.small(),
            Model::OmniGen2(m) => m.small(),
            Model::Cosmos2(m) => m.small(),
            Model::HunyuanDit(m) => m.small(),
            Model::Flux1(_) | Model::Chroma(_) | Model::Moss(_) | Model::Flux2(_) | Model::Wan(_) => vec![],
        }
    }
}

/// What is made of a caption once for all steps.
enum Ready {
    Flux1(Flux1Text),
    Chroma(ChromaText),
    Moss(MossText),
    Flux2(Flux2Text),
    Krea2(Krea2Text),
}

/// Card memory left for a FLUX.2 step's activations, the caption and the pictures when its blocks are streamed.
const FLUX2_ACTIVATIONS: u64 = 6 << 30;

/// A transformer on the device.
pub struct Dit<'a> {
    gpu: LtxGpu<'a>,
    model: Model,
    info: Info,
    ready: Vec<(u64, Ready)>,
    attached: Attached,
    /// The control files on the device, by their path and size.
    controls: Vec<((String, u64), Control)>,
}

impl<'a> Dit<'a> {
    pub fn load(gpu: &'a mut CudaGpu, info: &Info, watch: Option<Arc<Watch>>) -> Result<Dit<'a>> {
        crate::read_ahead::finish(info.path.as_ref())?;
        LoraSlot::prepare(gpu)?;
        // the fp8 kernels are in the Wan family's
        let mut g = if matches!(info.kind, Kind::Wan | Kind::Flux1 | Kind::Chroma | Kind::QwenImage | Kind::Sd3 | Kind::PixArt | Kind::AuraFlow | Kind::HiDream | Kind::Kandinsky5 | Kind::OmniGen2 | Kind::Cosmos2 | Kind::HunyuanDit) { LtxGpu::for_wan(gpu)? } else { LtxGpu::new(gpu)? };
        let file = || Gguf::open_safetensors(&info.path, info.prefix);
        let model = match info.kind {
            Kind::ZImage | Kind::Lumina2 => Model::ZImage(g.load_zimage(&mut file()?)?),
            Kind::Flux1 => Model::Flux1(g.load_flux1(&info.path)?),
            Kind::Chroma => Model::Chroma(g.load_chroma(&info.path)?),
            Kind::Moss => Model::Moss(g.load_moss(&mut file()?)?),
            Kind::Flux2 => {
                // a transformer whose weights in f16 would not fit the card is held as int8, as many blocks as fit, and the rest is
                // streamed from the file for every step (FLUX.2 dev: 32 billion weights)
                let mut f = file()?;
                let c = ojas_diffusion::flux2::Config::from_weights(&f)?;
                let (double, single) = crate::flux2::block_bytes(&c);
                let params = c.double as u64 * double + c.single as u64 * single;
                let free = g.gpu_free()? as u64;
                let margin = FLUX2_ACTIVATIONS;
                let forced = std::env::var("OJAS_FLUX2_RESIDENT_GB").ok().and_then(|v| v.parse::<f64>().ok()).map(|gb| (gb * 1e9) as u64);
                let keep = match forced {
                    Some(bytes) => crate::flux2::Keep::Bytes(bytes),
                    None if 2 * params + margin <= free => crate::flux2::Keep::All,
                    None => crate::flux2::Keep::Bytes(free.saturating_sub(margin)),
                };
                let int8 = keep != crate::flux2::Keep::All || forced.is_some();
                crate::ltx::set_int8_at_load(int8);
                let loaded = g.load_flux2_keeping(&mut f, &info.path, info.prefix, keep);
                crate::ltx::set_int8_at_load(false);
                Model::Flux2(loaded?)
            }
            Kind::Krea2 => Model::Krea2(g.load_krea2(&mut file()?)?),
            Kind::QwenImage21 => Model::QwenImage21(g.load_qwen_image(&mut file()?)?),
            Kind::QwenImage => Model::QwenImage(g.load_qwen_image_v1(&info.path)?),
            Kind::Sd3 => Model::Sd3(g.load_sd3(&info.path)?),
            Kind::PixArt => Model::PixArt(g.load_pixart(&info.path)?),
            Kind::AuraFlow => Model::AuraFlow(g.load_auraflow(&info.path)?),
            Kind::HiDream => Model::HiDream(g.load_hidream(&info.path)?),
            Kind::Kandinsky5 => Model::Kandinsky5(g.load_kandinsky5(&info.path)?),
            Kind::OmniGen2 => Model::OmniGen2(g.load_omnigen2(&info.path)?),
            Kind::Cosmos2 => Model::Cosmos2(g.load_cosmos2(&info.path)?),
            Kind::HunyuanDit => Model::HunyuanDit(g.load_hydit(&info.path)?),
            Kind::Wan => Model::Wan(g.load_wan(&info.path)?),
        };
        g.watch = watch;
        Ok(Dit { gpu: g, model, info: info.clone(), ready: Vec::new(), attached: Attached::default(), controls: Vec::new() })
    }

    /// The adapters beside the weights, each with its strength, in place of those before. After
    /// an error there are none.
    pub fn set_adapters(&mut self, adapters: &[(Vec<Placed>, f32)]) -> Result<()> {
        self.gpu.sync()?;
        // the captions went through adapted weights
        self.ready.clear();
        adapt::clear(self.model.parts());
        adapt::restore(&self.gpu, self.model.small(), &mut self.attached)?;
        let done = self.attach(adapters);
        if done.is_err() {
            adapt::clear(self.model.parts());
            adapt::restore(&self.gpu, self.model.small(), &mut self.attached)?;
        }
        done
    }

    fn attach(&mut self, adapters: &[(Vec<Placed>, f32)]) -> Result<()> {
        let info = &self.info;
        let mut file = None;
        let mut base = |name: &str| info.weight(&mut file, name);
        adapt::attach_small(&self.gpu, self.model.small(), adapters, &mut self.attached, &mut base)?;
        adapt::attach(&self.gpu, self.model.parts(), adapters, &mut self.attached, &mut base)
    }

    /// Other strengths for the adapters that are there; `false` if [`Self::set_adapters`] is
    /// needed for that.
    pub fn set_strengths(&mut self, strengths: &[f32]) -> Result<bool> {
        self.ready.clear();
        Ok(adapt::restrength(&self.gpu, self.model.parts(), &self.attached, strengths)? && adapt::mix_small(&self.gpu, self.model.small(), &self.attached, strengths)?)
    }

    /// The velocity of a latent: `[out channels][frames][height][width]`.
    pub fn step(&mut self, x: &StepIn) -> Result<Vec<f32>> {
        self.info.check(x)?;
        // without this every wait gives the free memory back, to be mapped again by the next block
        self.gpu.gpu.keep_pool_memory()?;
        self.gpu.pace.set(None);
        let out = self.run(x);
        self.gpu.profile.report(self.gpu.gpu, "step");
        // experiment: keep the step's buffers on the device for the next step
        if std::env::var("OJAS_DIT_KEEP_POOL").is_ok_and(|v| v == "1") {
            self.gpu.gpu.sync()?;
        } else {
            self.gpu.gpu.release_pool_memory()?;
        }
        if let (Ok(_), Some(w)) = (&out, &self.gpu.watch) {
            w.done.store(w.total.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        out
    }

    /// The control files of the step on the device, those that the step does not list given up.
    fn hold_controls(&mut self, x: &StepIn) -> Result<()> {
        let key = |c: &ControlIn| (c.info.path.clone(), c.info.bytes);
        self.controls.retain(|(k, _)| x.controls.iter().any(|c| key(c) == *k));
        for c in x.controls.iter().filter(|c| c.strength != 0.0) {
            if !self.controls.iter().any(|(k, _)| *k == key(c)) {
                let loaded = self.gpu.load_control(c.info).with_context(|| format!("loading the control file {}", c.info.path))?;
                self.controls.push((key(c), loaded));
            }
        }
        Ok(())
    }

    fn run(&mut self, x: &StepIn) -> Result<Vec<f32>> {
        let (h, w, sigma) = (x.height, x.width, x.sigmas[0]);
        self.hold_controls(x)?;
        let at = self.prepare(x)?;
        let loaded = |c: &ControlIn| self.controls.iter().find(|(k, _)| *k == (c.info.path.clone(), c.info.bytes)).map(|(_, m)| m);
        let beside: Vec<Reference> = x.references.iter().map(|r| r.picture).collect();
        let g = &self.gpu;
        match (&self.model, at.map(|i| &self.ready[i].1)) {
            (Model::ZImage(m), _) => {
                let tokens: Vec<Vec<f32>> = x.controls.iter().map(|c| if c.strength == 0.0 { vec![] } else { control::z_patchify(c.latent, c.info.channels, h, w) }).collect();
                let runs: Vec<ZRun> = x.controls.iter().zip(&tokens).filter_map(|(c, t)| match loaded(c) {
                    Some(Control::Z(model)) => Some(ZRun { model, tokens: t, strength: c.strength }),
                    _ => None,
                }).collect();
                g.zimage_step_with(m, x.latent, h, w, sigma, x.caption, &runs)
            }
            (Model::Flux1(m), Some(Ready::Flux1(text))) => {
                let mut outs = Vec::new();
                for c in x.controls.iter().filter(|c| c.strength != 0.0) {
                    if let Some(Control::Flux(net)) = loaded(c) {
                        let types: Vec<usize> = if c.mode >= 0 { vec![c.mode as usize] } else { vec![] };
                        outs.push((g.flux1_control_outputs(net, x.latent, h, w, c.latent, sigma, x.guidance, x.pooled, x.caption, &types)?, c.strength));
                    }
                }
                let controls: Vec<(&crate::flux1::Flux1ControlOut, f32)> = outs.iter().map(|(o, s)| (o, *s)).collect();
                g.flux1_step_controlled(m, x.latent, h, w, sigma, x.guidance, x.pooled, text, &beside, &controls)
            }
            (Model::Chroma(m), Some(Ready::Chroma(text))) => g.chroma_step(m, x.latent, h, w, sigma, x.guidance.unwrap_or(0.0), text),
            (Model::Moss(m), Some(Ready::Moss(text))) => g.moss_step(m, x.latent, h, w, sigma, text),
            (Model::Flux2(m), Some(Ready::Flux2(text))) => g.flux2_step_guided(m, x.latent, h, w, sigma, x.guidance, text, &beside, x.clean),
            (Model::Krea2(m), Some(Ready::Krea2(text))) => g.krea2_step_beside(m, x.latent, h, w, sigma, text, &beside, x.clean),
            (Model::QwenImage21(m), _) => {
                let target = Picture { latent: x.latent, height: h, width: w };
                let references: Vec<Picture> = beside.iter().map(|r| Picture { latent: r.latent, height: r.height, width: r.width }).collect();
                let slots: Vec<usize> = x.references.iter().map(|r| r.words_before).collect();
                let tokens: Vec<Vec<f32>> = x.controls.iter().map(|c| if c.strength == 0.0 { vec![] } else { qwen_image::tokens(c.latent, c.info.channels) }).collect();
                let runs: Vec<QRun> = x.controls.iter().zip(&tokens).filter_map(|(c, t)| match loaded(c) {
                    Some(Control::Qwen(model)) => Some(QRun { model, tokens: t, strength: c.strength }),
                    _ => None,
                }).collect();
                g.qwen_image_step_with(m, &Step { target, sigma, context: x.caption, references: &references, slots: &slots }, &runs)
            }
            (Model::QwenImage(m), _) => {
                let target = qv1::Picture { latent: x.latent, height: h, width: w, at: [0; 3] };
                let references: Vec<qv1::Picture> = x.references.iter().map(|r| qv1::Picture { latent: r.picture.latent, height: r.picture.height, width: r.picture.width, at: r.picture.at.map(|v| v as i32) }).collect();
                let step = qv1::Step { target, sigma, context: x.caption, references: &references, zero_references: x.clean };
                let mut outs = Vec::new();
                for c in x.controls.iter().filter(|c| c.strength != 0.0) {
                    if let Some(Control::QwenV1(net)) = loaded(c) {
                        outs.push((g.qwen_image_v1_control_outputs(net, &qv1::Step { target, sigma, context: x.caption, references: &[], zero_references: false }, c.latent)?, c.strength));
                    }
                }
                let controls: Vec<(&crate::qwen_image_v1::QwenImage1ControlOut, f32)> = outs.iter().map(|(o, s)| (o, *s)).collect();
                g.qwen_image_v1_step_controlled(m, &step, &controls)
            }
            (Model::HunyuanDit(m), _) => {
                let mut step = HyStep { latent: x.latent, height: h, width: w, sigma, context: x.caption, pooled: x.pooled, controls: &[] };
                // each ControlNet's outputs scaled by its strength, summed
                let mut summed: Vec<Vec<f32>> = Vec::new();
                for c in x.controls.iter().filter(|c| c.strength != 0.0) {
                    if let Some(Control::Hydit(net)) = loaded(c) {
                        for (i, o) in g.hydit_control_outputs(net, &step, c.latent)?.into_iter().enumerate() {
                            if summed.len() <= i {
                                summed.push(vec![0.0; o.len()]);
                            }
                            summed[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b * c.strength);
                        }
                    }
                }
                step.controls = &summed;
                g.hydit_step(m, &step)
            }
            (Model::Cosmos2(m), _) => g.cosmos2_step(m, &CosmosStep { latent: x.latent, height: h, width: w, sigma, context: x.caption, ids: x.pooled }),
            (Model::OmniGen2(m), _) => g.omnigen2_step(m, &OmniStep { latent: x.latent, height: h, width: w, sigma, context: x.caption, references: &beside }),
            (Model::Kandinsky5(m), _) => g.kandinsky5_step(m, &KandinskyStep { latent: x.latent, height: h, width: w, sigma, context: x.caption, pooled: x.pooled }),
            (Model::HiDream(m), _) => g.hidream_step(m, &HiDreamStep { latent: x.latent, height: h, width: w, sigma, context: x.caption, pooled: x.pooled }),
            (Model::AuraFlow(m), _) => g.auraflow_step(m, &AuraStep { latent: x.latent, height: h, width: w, sigma, context: x.caption }),
            (Model::PixArt(m), _) => g.pixart_step(m, &PixArtStep { latent: x.latent, height: h, width: w, sigma, context: x.caption, size: x.pooled }),
            (Model::Sd3(m), _) => {
                let step = Sd3Step { latent: x.latent, height: h, width: w, sigma, context: x.caption, pooled: x.pooled };
                let mut outs = Vec::new();
                for c in x.controls.iter().filter(|c| c.strength != 0.0) {
                    if let Some(Control::Sd3(net)) = loaded(c) {
                        outs.push((g.sd3_control_outputs(net, &step, c.latent)?, c.strength));
                    }
                }
                let controls: Vec<(&crate::sd3::Sd3ControlOut, f32)> = outs.iter().map(|(o, s)| (o, *s)).collect();
                g.sd3_step_controlled(m, &step, &controls)
            }
            (Model::Wan(m), _) => {
                let vace: Vec<ojas_diffusion::wan::Vace> = x.wan.vace.iter().map(|(context, strength)| ojas_diffusion::wan::Vace { context, strength: *strength }).collect();
                let extras = ojas_diffusion::wan::Extras { reference: x.wan.reference, addend: x.wan.addend, vace: &vace };
                g.wan_step_extras(m, x.latent, x.frames, h, w, x.sigmas, x.caption, x.pooled, &extras)
            }
            _ => anyhow::bail!("a caption made for another model"),
        }
    }

    /// Where the caption's rows are in `ready`, made now if they are not there; `None` for a
    /// model that takes the caption as it is.
    fn prepare(&mut self, x: &StepIn) -> Result<Option<usize>> {
        if let Some(i) = self.ready.iter().position(|(id, _)| *id == x.id) {
            return Ok(Some(i));
        }
        let made = match &self.model {
            Model::Flux1(m) => Ready::Flux1(self.gpu.flux1_text(m, x.caption)?),
            Model::Chroma(m) => Ready::Chroma(self.gpu.chroma_text(m, x.caption)?),
            Model::Moss(m) => Ready::Moss(self.gpu.moss_text(m, x.caption)?),
            Model::Flux2(m) => Ready::Flux2(self.gpu.flux2_text(m, x.caption)?),
            Model::Krea2(m) => Ready::Krea2(self.gpu.krea2_text(m, x.caption)?),
            _ => return Ok(None),
        };
        if self.ready.len() == CAPTIONS {
            self.ready.remove(0);
        }
        self.ready.push((x.id, made));
        Ok(Some(self.ready.len() - 1))
    }

    /// Give the device memory back.
    pub fn close(self) -> Result<()> {
        let Dit { gpu, model, ready, controls, .. } = self;
        gpu.sync()?;
        drop((model, ready, controls));
        gpu.gpu.release_pool_memory()
    }
}
