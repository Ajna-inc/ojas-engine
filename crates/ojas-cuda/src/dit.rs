//! One interface over the picture and video transformers: what a file holds, from its header
//! alone ([`Info::read`]); the model on the device ([`Dit`]); a denoising step for a caption;
//! and adapters beside the weights. Another thread can follow a step and stop it ([`Watch`]).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use ojas_diffusion::convrot::Matrix;
use ojas_diffusion::mmdit::Reference;
use ojas_diffusion::placing::{self, Alias, Placed, Sites};
use ojas_diffusion::update::Base;
use ojas_diffusion::qwen_image::{Picture, Step};
use ojas_diffusion::wan::WanConfig;
use ojas_diffusion::{flux1, flux2, krea2, qwen_image, zimage as zhost};
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeIndex;

use crate::adapt::{self, Attached, Part, Small};
use crate::flux1::{Flux1, Flux1Text};
use crate::flux2::{Flux2, Flux2Text};
use crate::krea2::{Krea2, Krea2Text};
use crate::lora::LoraSlot;
use crate::ltx::LtxGpu;
use crate::qwen_image::QwenImage;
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
    Flux1,
    Flux2,
    Krea2,
    QwenImage21,
    Wan,
}

impl Kind {
    pub const ALL: [Kind; 6] = [Kind::ZImage, Kind::Flux1, Kind::Flux2, Kind::Krea2, Kind::QwenImage21, Kind::Wan];

    pub fn name(self) -> &'static str {
        match self {
            Kind::ZImage => "zimage",
            Kind::Flux1 => "flux1",
            Kind::Flux2 => "flux2",
            Kind::Krea2 => "krea2",
            Kind::QwenImage21 => "qwen_image21",
            Kind::Wan => "wan",
        }
    }

    pub fn from_name(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == name)
    }

    /// The other names adapter files have for a model's weights.
    fn names(self, sites: &Sites) -> Vec<Alias> {
        match self {
            Kind::ZImage => placing::zimage_names(sites),
            Kind::Flux2 => placing::flux2_names(sites),
            Kind::Krea2 => placing::krea2_names(sites),
            Kind::QwenImage21 => placing::qwen_image_names(sites),
            Kind::Wan | Kind::Flux1 => vec![],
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
    /// Takes a guidance scale (FLUX.1 dev).
    pub guided: bool,
    /// Takes clips, and a noise level for every latent frame.
    pub video: bool,
    /// Takes reference pictures.
    pub references: bool,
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
        let ix = SafeIndex::open_file(path)?;
        let prefix = ["model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.names().any(|n| n.starts_with(p))).unwrap_or("");
        let g = || Gguf::open_safetensors(path, prefix);
        let (mut pooled, mut guided) = (0, false);
        let (channels, out_channels, patch, context) = match kind {
            Kind::ZImage => {
                let (context, _) = ojas_diffusion::convrot::shape(&g()?, "cap_embedder.1")?;
                (zhost::CHANNELS, zhost::CHANNELS, 2, context)
            }
            Kind::Flux1 => {
                let c = flux1::Config::read(&ix)?;
                (pooled, guided) = (c.pooled, c.guidance);
                (c.channels, c.channels, flux1::PATCH, c.context)
            }
            Kind::Flux2 => {
                let c = flux2::Config::from_weights(&g()?)?;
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
            Kind::Wan => {
                ensure!(prefix.is_empty(), "a Wan file whose tensors are named {prefix}... (a whole checkpoint) is not supported: use the transformer's own file");
                let c = WanConfig::read(&ix)?;
                (c.in_dim, c.out_dim, ojas_diffusion::wan::PATCH, c.text_dim)
            }
        };
        let mut sites = Sites::new();
        for name in ix.names() {
            let Some(weight) = name.strip_prefix(prefix).and_then(|n| n.strip_suffix(".weight")) else { continue };
            let shape = ix.shape(name)?;
            if shape.len() >= 2 {
                sites.insert(weight.to_string(), (shape[0], shape[1..].iter().product()));
            }
        }
        let aliases = kind.names(&sites);
        let bytes = std::fs::metadata(path)?.len();
        Ok(Info { kind, path: path.to_string(), prefix, channels, out_channels, patch, context, pooled, guided, video: kind == Kind::Wan, references: matches!(kind, Kind::Flux2 | Kind::Krea2 | Kind::QwenImage21), bytes, sites, aliases })
    }

    /// The weight `name` of the file as float32, and its bias. `open` keeps the file open.
    fn weight(&self, open: &mut Option<Gguf>, name: &str) -> Result<Base> {
        if self.kind == Kind::Wan {
            let ix = SafeIndex::open_file(&self.path)?;
            let bias = format!("{name}.bias");
            let bias = ix.contains(&bias).then(|| ix.read_f32(&bias)).transpose()?;
            return Ok(Base { values: ojas_diffusion::wan::read(&ix, &format!("{name}.weight"))?, bias });
        }
        if open.is_none() {
            *open = Some(Gguf::open_safetensors(&self.path, self.prefix)?);
        }
        let mut m = Matrix::load(open.as_mut().expect("just opened"), name)?;
        Ok(Base { bias: m.bias.take(), values: m.dense() })
    }

    /// Whether a step with these sizes can be run; says what is wrong with them otherwise.
    pub fn check(&self, x: &StepIn) -> Result<()> {
        let (name, StepIn { frames, height, width, .. }) = (self.kind.name(), *x);
        let len = [frames, height, width].iter().try_fold(self.channels, |a, &b| a.checked_mul(b)).context("a latent of that size")?;
        ensure!(len > 0 && x.latent.len() == len, "{name}: a latent of {} values is not {}x{frames}x{height}x{width}", x.latent.len(), self.channels);
        ensure!(height % self.patch == 0 && width % self.patch == 0, "{name}: the latent's sides, {width}x{height}, are not multiples of {}", self.patch);
        ensure!(self.video || frames == 1, "{name} makes pictures: {frames} frames");
        ensure!(x.sigmas.len() == 1 || self.video && x.sigmas.len() == frames, "{name}: {} noise levels for {frames} latent frames", x.sigmas.len());
        ensure!(x.sigmas.iter().all(|s| (0.0..=1.0).contains(s)), "{name}: the noise levels {:?} are not all in 0..1", x.sigmas);
        ensure!(self.references || x.references.is_empty(), "{name} takes no reference pictures");
        ensure!(x.pooled.len() == self.pooled, "{name}: a pooled vector of {} values, {} wanted", x.pooled.len(), self.pooled);
        ensure!(self.guided || x.guidance.is_none(), "{name} has no guidance embedding: it takes no guidance scale");
        ensure!(!self.guided || x.guidance.is_some_and(f32::is_finite), "{name} is guidance-distilled: it needs a guidance scale");
        for (i, r) in x.references.iter().map(|r| &r.picture).enumerate() {
            let len = [r.height, r.width].iter().try_fold(self.channels, |a, &b| a.checked_mul(b)).context("a reference of that size")?;
            ensure!(len > 0 && r.latent.len() == len, "{name}: reference {i} has {} values, not {}x{}x{}", r.latent.len(), self.channels, r.height, r.width);
            ensure!(r.height % self.patch == 0 && r.width % self.patch == 0, "{name}: the sides of reference {i}, {}x{}, are not multiples of {}", r.width, r.height, self.patch);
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
    /// FLUX.2 and Krea-2: modulate the references as at noise level zero. Qwen-Image always
    /// does.
    pub clean: bool,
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
    Flux2(Flux2),
    Krea2(Krea2),
    QwenImage21(QwenImage),
    Wan(Wan),
}

impl Model {
    fn parts(&mut self) -> Vec<Part<'_>> {
        match self {
            Model::ZImage(m) => m.parts(),
            Model::Flux1(_) => Vec::new(),
            Model::Flux2(m) => m.parts(),
            Model::Krea2(m) => m.parts(),
            Model::QwenImage21(m) => m.parts(),
            Model::Wan(m) => m.parts(),
        }
    }

    /// The weights that are not among the parts.
    fn small(&mut self) -> Vec<Small<'_>> {
        match self {
            Model::ZImage(m) => m.small(),
            Model::Krea2(m) => m.small(),
            Model::QwenImage21(m) => m.small(),
            Model::Flux1(_) | Model::Flux2(_) | Model::Wan(_) => vec![],
        }
    }
}

/// What is made of a caption once for all steps.
enum Ready {
    Flux1(Flux1Text),
    Flux2(Flux2Text),
    Krea2(Krea2Text),
}

/// A transformer on the device.
pub struct Dit<'a> {
    gpu: LtxGpu<'a>,
    model: Model,
    info: Info,
    ready: Vec<(u64, Ready)>,
    attached: Attached,
}

impl<'a> Dit<'a> {
    pub fn load(gpu: &'a mut CudaGpu, info: &Info, watch: Option<Arc<Watch>>) -> Result<Dit<'a>> {
        crate::read_ahead::finish(info.path.as_ref())?;
        LoraSlot::prepare(gpu)?;
        // the fp8 kernels are in the Wan family's
        let mut g = if matches!(info.kind, Kind::Wan | Kind::Flux1) { LtxGpu::for_wan(gpu)? } else { LtxGpu::new(gpu)? };
        let file = || Gguf::open_safetensors(&info.path, info.prefix);
        let model = match info.kind {
            Kind::ZImage => Model::ZImage(g.load_zimage(&mut file()?)?),
            Kind::Flux1 => Model::Flux1(g.load_flux1(&info.path)?),
            Kind::Flux2 => Model::Flux2(g.load_flux2(&mut file()?)?),
            Kind::Krea2 => Model::Krea2(g.load_krea2(&mut file()?)?),
            Kind::QwenImage21 => Model::QwenImage21(g.load_qwen_image(&mut file()?)?),
            Kind::Wan => Model::Wan(g.load_wan(&info.path)?),
        };
        g.watch = watch;
        Ok(Dit { gpu: g, model, info: info.clone(), ready: Vec::new(), attached: Attached::default() })
    }

    /// The adapters beside the weights, each with its strength, in place of those before. After
    /// an error there are none.
    pub fn set_adapters(&mut self, adapters: &[(Vec<Placed>, f32)]) -> Result<()> {
        ensure!(adapters.is_empty() || self.info.kind != Kind::Flux1, "adapters beside FLUX.1 weights are not supported yet");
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
        self.gpu.gpu.release_pool_memory()?;
        if let (Ok(_), Some(w)) = (&out, &self.gpu.watch) {
            w.done.store(w.total.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        out
    }

    fn run(&mut self, x: &StepIn) -> Result<Vec<f32>> {
        let (h, w, sigma) = (x.height, x.width, x.sigmas[0]);
        let at = self.prepare(x)?;
        let beside: Vec<Reference> = x.references.iter().map(|r| r.picture).collect();
        let g = &self.gpu;
        match (&self.model, at.map(|i| &self.ready[i].1)) {
            (Model::ZImage(m), _) => g.zimage_step(m, x.latent, h, w, sigma, x.caption),
            (Model::Flux1(m), Some(Ready::Flux1(text))) => g.flux1_step(m, x.latent, h, w, sigma, x.guidance, x.pooled, text),
            (Model::Flux2(m), Some(Ready::Flux2(text))) => g.flux2_step_beside(m, x.latent, h, w, sigma, text, &beside, x.clean),
            (Model::Krea2(m), Some(Ready::Krea2(text))) => g.krea2_step_beside(m, x.latent, h, w, sigma, text, &beside, x.clean),
            (Model::QwenImage21(m), _) => {
                let target = Picture { latent: x.latent, height: h, width: w };
                let references: Vec<Picture> = beside.iter().map(|r| Picture { latent: r.latent, height: r.height, width: r.width }).collect();
                let slots: Vec<usize> = x.references.iter().map(|r| r.words_before).collect();
                g.qwen_image_step(m, &Step { target, sigma, context: x.caption, references: &references, slots: &slots })
            }
            (Model::Wan(m), _) => g.wan_step(m, x.latent, x.frames, h, w, x.sigmas, x.caption),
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
        let Dit { gpu, model, ready, .. } = self;
        gpu.sync()?;
        drop((model, ready));
        gpu.gpu.release_pool_memory()
    }
}
