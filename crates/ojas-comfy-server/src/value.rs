//! The values that flow along the links of a prompt graph.

use crate::engine::{Dit, Text, Upscaler, VaeCodec};
use crate::families::Family;
use crate::sched::Sampling;
use serde_json::Value as Json;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Model(Arc<Model>),
    Clip(Arc<Clip>),
    Vae(Arc<Vae>),
    Cond(Arc<Cond>),
    Latent(Arc<Latent>),
    Image(Arc<Image>),
    Mask(Arc<Image>),
    Sampler(String),
    Sigmas(Arc<Vec<f32>>),
    Noise(Arc<NoiseSource>),
    Guider(Arc<Guider>),
    Control(Arc<ControlNet>),
    UpscaleModel(Arc<UpscaleModel>),
    Video(Arc<Video>),
    Audio(Arc<Audio>),
    /// A loaded file of a kind the engine does not run itself yet (a vision encoder, a model patch...):
    /// the nodes that pass it on and the ones that read its name see it as its own type.
    Handle(Arc<Handle>),
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "INT",
            Value::Float(_) => "FLOAT",
            Value::Str(_) => "STRING",
            Value::Bool(_) => "BOOLEAN",
            Value::Model(_) => "MODEL",
            Value::Clip(_) => "CLIP",
            Value::Vae(_) => "VAE",
            Value::Cond(_) => "CONDITIONING",
            Value::Latent(_) => "LATENT",
            Value::Image(_) => "IMAGE",
            Value::Mask(_) => "MASK",
            Value::Sampler(_) => "SAMPLER",
            Value::Sigmas(_) => "SIGMAS",
            Value::Noise(_) => "NOISE",
            Value::Guider(_) => "GUIDER",
            Value::Control(_) => "CONTROL_NET",
            Value::UpscaleModel(_) => "UPSCALE_MODEL",
            Value::Video(_) => "VIDEO",
            Value::Audio(_) => "AUDIO",
            Value::Handle(h) => h.ty,
        }
    }
    pub fn from_json(j: &Json) -> Option<Value> {
        match j {
            Json::Bool(b) => Some(Value::Bool(*b)),
            Json::Number(n) => match n.as_i64() {
                Some(i) => Some(Value::Int(i)),
                None => n.as_f64().map(Value::Float),
            },
            Json::String(s) => Some(Value::Str(s.clone())),
            _ => None,
        }
    }
}

/// The diffusion model of a loaded file, opened (header only) when the loader runs; its weights go
/// to the device with the first step.
pub struct DitSlot {
    pub path: PathBuf,
    pub dit: Arc<dyn Dit>,
}

pub struct Model {
    pub family: Arc<Family>,
    pub dit: Arc<DitSlot>,
    /// The noise table (a loader's, or a ModelSampling node's).
    pub sampling: Sampling,
    /// LoRA files in the order they were applied: path, strength for the model, strength for the text encoders.
    pub loras: Vec<(PathBuf, f32, f32)>,
    /// CFGNorm: the strength, if the model was patched with it.
    pub cfg_norm: Option<(f32, bool)>,
    /// Patches the graph applied that the sampler does not carry out yet (a name and its strength); the
    /// stand-in engine runs without them, a real engine refuses the sampling instead of ignoring them.
    pub patches: Vec<(String, f32)>,
}

pub struct Clip {
    pub path: PathBuf,
    /// The other files of a text encoder made of several (DualCLIPLoader, QuadrupleCLIPLoader).
    pub extra: Vec<PathBuf>,
    pub target: String,
    pub handle: Mutex<Option<Arc<dyn Text>>>,
}

pub struct Vae {
    pub path: PathBuf,
    pub handle: Mutex<Option<Arc<dyn VaeCodec>>>,
}

pub struct UpscaleModel {
    pub path: PathBuf,
    pub handle: Mutex<Option<Arc<dyn Upscaler>>>,
}

#[derive(Clone)]
pub struct CondItem {
    pub data: Vec<f32>,
    pub rows: usize,
    pub width: usize,
    /// The pooled text vector some models take beside the rows.
    pub pooled: Option<Vec<f32>>,
    /// FluxGuidance's value.
    pub guidance: Option<f32>,
    /// ReferenceLatent: pictures the model sees beside the one it makes.
    pub refs: Vec<Arc<Latent>>,
    /// ControlNetApply: (control, hint image, strength, start, end).
    pub controls: Vec<(Arc<ControlNet>, Arc<Image>, f32, f32, f32)>,
    /// LTXVConditioning and similar scalar side values by name.
    pub extra: Vec<(String, f64)>,
    /// InpaintModelConditioning: what an inpainting model concatenates to its input, `[channels][h][w]` at the latent's size, and its channel count.
    pub concat: Option<(Arc<Vec<f32>>, usize)>,
}

impl CondItem {
    pub fn new(data: Vec<f32>, rows: usize, width: usize) -> CondItem {
        CondItem { data, rows, width, pooled: None, guidance: None, refs: vec![], controls: vec![], extra: vec![], concat: None }
    }
}

pub struct Cond(pub Vec<CondItem>);

pub struct ControlNet {
    pub path: PathBuf,
}

/// `[batch][channels][frames][height][width]`
pub struct Latent {
    pub data: Vec<f32>,
    pub b: usize,
    pub c: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    /// SetLatentNoiseMask: `[h][w]` in 0..1 at the latent's size; 1 is where the sampler may change the latent.
    pub noise_mask: Option<Arc<Vec<f32>>>,
    /// A second array: the sound's latent of a joint audio-video latent (`[b][8][tokens][16]`, stored as
    /// channels 8, frames = tokens, height 16, width 1), as LTXVConcatAVLatent makes it.
    pub audio: Option<Arc<Latent>>,
    /// True for a latent that is only a sound's (LTXVEmptyLatentAudio), whose layout is the one above.
    pub audio_only: bool,
}

impl Latent {
    pub fn new(data: Vec<f32>, b: usize, c: usize, t: usize, h: usize, w: usize) -> Latent {
        Latent { data, b, c, t, h, w, noise_mask: None, audio: None, audio_only: false }
    }
    pub fn per(&self) -> usize {
        self.c * self.t * self.h * self.w
    }
}

/// `[batch][height][width][channels]`, 0..1
pub struct Image {
    pub data: Vec<f32>,
    pub b: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

pub struct NoiseSource {
    pub seed: u64,
    pub enabled: bool,
}

pub enum GuiderKind {
    Basic,
    Cfg { negative: Arc<Cond>, cfg: f32 },
    /// DualCFGGuider: the second conditioning, the negative, the two scales and the style.
    Dual { cond2: Arc<Cond>, negative: Arc<Cond>, cfg_conds: f32, cfg_cond2_negative: f32, nested: bool },
}

pub struct Guider {
    pub model: Arc<Model>,
    pub positive: Arc<Cond>,
    pub kind: GuiderKind,
}

/// `[frames][height][width][3]` pictures at a frame rate, with the sound that goes with them.
pub struct Video {
    pub frames: Arc<Image>,
    pub fps: f64,
    pub audio: Option<Arc<Audio>>,
}

/// `[batch][channels][samples]`, -1..1
pub struct Audio {
    pub data: Vec<f32>,
    pub b: usize,
    pub channels: usize,
    pub samples: usize,
    pub rate: u32,
}

pub struct Handle {
    pub ty: &'static str,
    pub path: PathBuf,
    /// What the loader was told besides the file (a type name, ...).
    pub tag: String,
}
