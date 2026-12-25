//! The latent-diffusion UNet of SD 1.5 and SDXL: residual blocks and transformers over a
//! pyramid of feature maps, each level of the way down joined to its twin on the way up.
//!
//! The network is built from the tensor names of its file, as [`crate::vae`]'s are, and runs
//! over a [`Backend`]: [`cpu`] here is the reference, checked against the reference framework, and
//! `ojas_cuda::unet` the device. Written from CompVis' latent-diffusion and OpenAI's
//! guided-diffusion (both MIT). A batch of latents is a [`Shape`]'s frames.
//!
//! Layers are kept by the name of their weight, so that those an adapter touches can be built
//! again by themselves ([`UNet::reload`]).

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::source::{Source, Values};
use crate::vae::{self, ConvDef, NormDef, Shape};

pub mod control;
pub mod cpu;
mod names;
mod schedule;

pub use names::adapter_names;
pub use schedule::{euler, karras, Multistep, Schedule};

/// `[n][k]` and a bias, both as the file has them.
pub struct LinDef {
    pub weight: Values,
    pub bias: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
}

/// An attention's four matrices. Queries come from the `k` values of `q`, keys and values from
/// those of the context.
pub struct AttnDef {
    pub q: LinDef,
    pub k: LinDef,
    pub v: LinDef,
    pub out: LinDef,
    pub heads: usize,
}

/// What the UNet needs beside the autoencoders' operators.
pub trait Backend: vae::Backend {
    type Lin;
    type Attn;
    type LayerNorm;

    fn lin_def(&self, def: LinDef) -> Result<Self::Lin>;
    fn attn_def(&self, def: AttnDef) -> Result<Self::Attn>;
    fn layer_norm_def(&self, weight: Vec<f32>, bias: Vec<f32>, eps: f32) -> Result<Self::LayerNorm>;

    /// Every pixel's channels through a matrix.
    fn linear(&self, x: &Self::T, lin: &Self::Lin) -> Result<Self::T>;
    fn silu(&self, x: Self::T) -> Result<Self::T>;
    /// Group normalisation of each image by itself, of `x + shift` if there is a shift (a pixel
    /// an image), then SiLU if asked.
    fn image_norm(&self, x: &Self::T, shift: Option<&Self::T>, norm: &Self::Norm, silu: bool, next: Option<&Self::Conv>) -> Result<Self::T>;
    fn layer_norm(&self, x: &Self::T, norm: &Self::LayerNorm) -> Result<Self::T>;
    /// Every image's pixels attend to `context`'s of the same image, or to their own.
    fn attend(&self, x: &Self::T, context: Option<&Self::T>, attn: &Self::Attn) -> Result<Self::T>;
    /// `a gelu(b)` through `down`, `a` and `b` the halves of `x` through `up`.
    fn feed_forward(&self, x: &Self::T, up: &Self::Lin, down: &Self::Lin) -> Result<Self::T>;
    fn concat_channels(&self, a: &Self::T, b: &Self::T) -> Result<Self::T>;
    /// Nearest-neighbour, rows and columns doubled and then cut to `h` x `w`.
    fn upsample_to(&self, x: &Self::T, h: usize, w: usize, next: Option<&Self::Conv>) -> Result<Self::T>;
}

/// How wide an attention's heads are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Heads {
    /// so many a layer, whatever its width (SD 1.5: 8)
    Count(usize),
    /// so many channels each (SDXL: 64)
    Width(usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// channels of the latent in, and of the prediction
    pub channels_in: usize,
    pub channels_out: usize,
    /// width of the first level, and of the embedded time step
    pub width: usize,
    /// width of the text encoder's rows
    pub context: usize,
    /// width of the vector beside the time step (SDXL: 2816)
    pub vector: Option<usize>,
    pub heads: Heads,
    /// latent sides are halved this often
    pub levels: usize,
}

/// Indices into the lists of layers.
#[derive(Debug, Clone, Copy)]
struct ConvId(usize);
#[derive(Debug, Clone, Copy)]
struct NormId(usize);
#[derive(Debug, Clone, Copy)]
struct LinId(usize);
#[derive(Debug, Clone, Copy)]
struct AttnId(usize);
#[derive(Debug, Clone, Copy)]
struct LayerNormId(usize);

struct Res {
    norm1: NormId,
    conv1: ConvId,
    time: LinId,
    norm2: NormId,
    conv2: ConvId,
    skip: Option<ConvId>,
}

struct Block {
    norms: [LayerNormId; 3],
    own: AttnId,
    cross: AttnId,
    up: LinId,
    down: LinId,
}

struct Transformer {
    norm: NormId,
    into: LinId,
    blocks: Vec<Block>,
    out: LinId,
}

enum Module {
    Conv(ConvId),
    Res(Res),
    Transformer(Transformer),
    Down(ConvId),
    Up(ConvId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvKind {
    Plain,
    Down,
}

pub struct UNet<B: Backend> {
    pub config: Config,
    convs: Vec<(String, ConvKind, B::Conv)>,
    norms: Vec<(String, f32, B::Norm)>,
    lins: Vec<(String, B::Lin)>,
    attns: Vec<(String, B::Attn)>,
    layer_norms: Vec<(String, B::LayerNorm)>,
    time: [LinId; 2],
    vector: Option<[LinId; 2]>,
    input: Vec<Vec<Module>>,
    middle: Vec<Module>,
    output: Vec<Vec<Module>>,
    norm_out: NormId,
    conv_out: ConvId,
    /// a ControlNet: the hint's convolutions, the one after each input block, the one after the
    /// middle block (the network has no way up)
    control: Option<control::Parts>,
}

/// `eps` of the residual blocks' norms, the transformers' and the layer norms.
const RES_EPS: f32 = 1e-5;
const TRANSFORMER_EPS: f32 = 1e-6;
const LAYER_EPS: f32 = 1e-5;

/// The configuration the tensors of `w` say; `heads` cannot be told from them for a model that
/// is none of the published ones.
pub fn config(w: &Source, heads: Option<Heads>) -> Result<Config> {
    let first = w.shape("input_blocks.0.0.weight").context("no UNet of the latent-diffusion family")?;
    // a ControlNet has no way up
    let last = w.shape("out.2.weight").ok();
    // a small ControlNet may have no cross-attention at all: it reads no text (width 0)
    let context = match w.names().find(|n| n.ends_with(".attn2.to_k.weight")) {
        Some(key) => w.shape(key)?[1],
        None if w.has("zero_convs.0.0.weight") => 0,
        None => bail!("a UNet without cross-attention"),
    };
    let vector = w.has("label_emb.0.0.weight").then(|| w.shape("label_emb.0.0.weight").map(|s| s[1])).transpose()?;
    let levels = w.names().filter(|n| n.starts_with("input_blocks.") && n.ends_with(".op.weight")).count();
    Ok(Config {
        channels_in: first[1],
        channels_out: last.map_or(first[1], |l| l[0]),
        width: first[0],
        context,
        vector,
        // SD 1.x reads CLIP-L, 768 wide, with 8 heads a layer; its successors have heads of 64
        heads: heads.unwrap_or(if context == 768 { Heads::Count(8) } else { Heads::Width(64) }),
        levels,
    })
}

struct Loader<'a, B: Backend> {
    b: &'a B,
    w: &'a Source,
    net: UNet<B>,
}

fn weight(stem: &str) -> String {
    format!("{stem}.weight")
}

fn bias(w: &Source, stem: &str) -> Result<Option<Vec<f32>>> {
    let name = format!("{stem}.bias");
    w.has(&name).then(|| w.f32(&name)).transpose()
}

fn conv_def(w: &Source, stem: &str, kind: ConvKind) -> Result<ConvDef> {
    let s = w.shape(&weight(stem))?;
    ensure!(s.len() == 4 && s[2] == s[3] && (s[2] == 1 || s[2] == 3), "{stem}: a convolution of {s:?}");
    Ok(ConvDef {
        weight: w.f32(&weight(stem))?,
        dims: [s[0], s[1], 1, s[2], s[3]],
        bias: bias(w, stem)?.unwrap_or_else(|| vec![0.0; s[0]]),
        stride: if kind == ConvKind::Down { 2 } else { 1 },
        stride_t: 1,
        centred: true,
    })
}

fn lin_def(w: &Source, stem: &str) -> Result<LinDef> {
    let s = w.shape(&weight(stem))?;
    // SD 1.5 writes the transformers' projections as 1 x 1 convolutions
    ensure!(s.len() >= 2 && s[2..].iter().all(|&d| d == 1), "{stem}: a matrix of {s:?}");
    Ok(LinDef { weight: w.values(&weight(stem))?, bias: bias(w, stem)?, n: s[0], k: s[1] })
}

fn attn_def(w: &Source, stem: &str, heads: Heads) -> Result<AttnDef> {
    let part = |p: &str| lin_def(w, &format!("{stem}.{p}"));
    let q = part("to_q")?;
    let heads = match heads {
        Heads::Count(n) => n,
        Heads::Width(d) => q.n / d,
    };
    ensure!(heads > 0 && q.n % heads == 0, "{stem}: {} channels in {heads} heads", q.n);
    Ok(AttnDef { k: part("to_k")?, v: part("to_v")?, out: part("to_out.0")?, q, heads })
}

fn norm_def(w: &Source, stem: &str, eps: f32) -> Result<NormDef> {
    Ok(NormDef::Group { weight: w.f32(&weight(stem))?, bias: bias(w, stem)?.with_context(|| format!("{stem} has no bias"))?, groups: 32, eps })
}

fn layer_norm<B: Backend>(b: &B, w: &Source, stem: &str) -> Result<B::LayerNorm> {
    b.layer_norm_def(w.f32(&weight(stem))?, bias(w, stem)?.with_context(|| format!("{stem} has no bias"))?, LAYER_EPS)
}

impl<B: Backend> Loader<'_, B> {
    fn conv(&mut self, stem: String, kind: ConvKind) -> Result<ConvId> {
        let c = self.b.conv_def(conv_def(self.w, &stem, kind)?)?;
        self.net.convs.push((stem, kind, c));
        Ok(ConvId(self.net.convs.len() - 1))
    }

    fn norm(&mut self, stem: String, eps: f32) -> Result<NormId> {
        let n = self.b.norm_def(norm_def(self.w, &stem, eps)?)?;
        self.net.norms.push((stem, eps, n));
        Ok(NormId(self.net.norms.len() - 1))
    }

    fn lin(&mut self, stem: String) -> Result<LinId> {
        let l = self.b.lin_def(lin_def(self.w, &stem)?)?;
        self.net.lins.push((stem, l));
        Ok(LinId(self.net.lins.len() - 1))
    }

    fn attn(&mut self, stem: String) -> Result<AttnId> {
        let a = self.b.attn_def(attn_def(self.w, &stem, self.net.config.heads)?)?;
        self.net.attns.push((stem, a));
        Ok(AttnId(self.net.attns.len() - 1))
    }

    fn layer_norm(&mut self, stem: String) -> Result<LayerNormId> {
        let n = layer_norm(self.b, self.w, &stem)?;
        self.net.layer_norms.push((stem, n));
        Ok(LayerNormId(self.net.layer_norms.len() - 1))
    }

    fn block(&mut self, p: &str) -> Result<Block> {
        Ok(Block {
            norms: [self.layer_norm(format!("{p}.norm1"))?, self.layer_norm(format!("{p}.norm2"))?, self.layer_norm(format!("{p}.norm3"))?],
            own: self.attn(format!("{p}.attn1"))?,
            cross: self.attn(format!("{p}.attn2"))?,
            up: self.lin(format!("{p}.ff.net.0.proj"))?,
            down: self.lin(format!("{p}.ff.net.2"))?,
        })
    }

    /// The module at `p`, whichever it is.
    fn module(&mut self, p: &str) -> Result<Module> {
        let has = |n: &str| self.w.has(&format!("{p}.{n}.weight"));
        if has("in_layers.0") {
            let skip = has("skip_connection");
            return Ok(Module::Res(Res {
                norm1: self.norm(format!("{p}.in_layers.0"), RES_EPS)?,
                conv1: self.conv(format!("{p}.in_layers.2"), ConvKind::Plain)?,
                time: self.lin(format!("{p}.emb_layers.1"))?,
                norm2: self.norm(format!("{p}.out_layers.0"), RES_EPS)?,
                conv2: self.conv(format!("{p}.out_layers.3"), ConvKind::Plain)?,
                skip: skip.then(|| self.conv(format!("{p}.skip_connection"), ConvKind::Plain)).transpose()?,
            }));
        }
        if has("proj_in") {
            return Ok(Module::Transformer(Transformer {
                norm: self.norm(format!("{p}.norm"), TRANSFORMER_EPS)?,
                into: self.lin(format!("{p}.proj_in"))?,
                blocks: (0..self.w.count(&format!("{p}.transformer_blocks"))).map(|i| self.block(&format!("{p}.transformer_blocks.{i}"))).collect::<Result<_>>()?,
                out: self.lin(format!("{p}.proj_out"))?,
            }));
        }
        if has("op") {
            return Ok(Module::Down(self.conv(format!("{p}.op"), ConvKind::Down)?));
        }
        if has("conv") {
            return Ok(Module::Up(self.conv(format!("{p}.conv"), ConvKind::Plain)?));
        }
        if self.w.has(&weight(p)) {
            return Ok(Module::Conv(self.conv(p.to_string(), ConvKind::Plain)?));
        }
        bail!("{p} is no module of a latent-diffusion UNet")
    }

    fn modules(&mut self, p: &str) -> Result<Vec<Module>> {
        (0..self.w.count(p)).map(|i| self.module(&format!("{p}.{i}"))).collect()
    }
}

/// The inputs of one call, a value or a row for every latent of the batch.
pub struct Input<'a> {
    /// `[batch][channels][height][width]`
    pub latent: &'a [f32],
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    /// the noise level as a training step, 0 to 999, fractions included
    pub steps: &'a [f32],
    /// the text, `[batch][tokens][context]`
    pub context: &'a [f32],
    /// SDXL: `[batch][2816]`, see [`sdxl_vector`]
    pub vector: Option<&'a [f32]>,
}

/// What a ControlNet or a T2I-adapter adds to the UNet's features, as the reference implementation applies it: after
/// each input block, after the middle block, and to each skip an output block joins. Every
/// entry is `[batch][channels][height][width]` of the feature it joins, or `None`.
#[derive(Default)]
pub struct Control<'a> {
    pub input: Vec<Option<&'a [f32]>>,
    pub middle: Option<&'a [f32]>,
    pub output: Vec<Option<&'a [f32]>>,
}

/// What a ControlNet or an adapter adds, as tensors the backend already holds (one for each place, strengths
/// and sums done).
pub struct DeviceControl<'a, T> {
    pub input: Vec<Option<&'a T>>,
    pub middle: Option<&'a T>,
    pub output: Vec<Option<&'a T>>,
}

enum Place {
    Input(usize),
    Middle,
    Output(usize),
}

enum Residual<'a, T> {
    Host(&'a [f32]),
    Device(&'a T),
}

impl<B: Backend> UNet<B> {
    /// The network whose tensors `w` holds under latent-diffusion's names (`input_blocks.0.0`).
    pub fn load(b: &B, w: &Source, heads: Option<Heads>) -> Result<Self> {
        let config = config(w, heads)?;
        let none = usize::MAX;
        let net = UNet {
            config,
            convs: vec![],
            norms: vec![],
            lins: vec![],
            attns: vec![],
            layer_norms: vec![],
            time: [LinId(none); 2],
            vector: None,
            input: vec![],
            middle: vec![],
            output: vec![],
            norm_out: NormId(none),
            conv_out: ConvId(none),
            control: None,
        };
        let mut l = Loader { b, w, net };
        l.net.time = [l.lin("time_embed.0".into())?, l.lin("time_embed.2".into())?];
        if config.vector.is_some() {
            l.net.vector = Some([l.lin("label_emb.0.0".into())?, l.lin("label_emb.0.2".into())?]);
        }
        l.net.input = (0..w.count("input_blocks")).map(|i| l.modules(&format!("input_blocks.{i}"))).collect::<Result<_>>()?;
        l.net.middle = l.modules("middle_block")?;
        if w.has("zero_convs.0.0.weight") {
            l.net.control = Some(control::Parts::load(&mut l)?);
            ensure!(!l.net.middle.is_empty(), "a ControlNet without a middle block");
            return Ok(l.net);
        }
        l.net.output = (0..w.count("output_blocks")).map(|i| l.modules(&format!("output_blocks.{i}"))).collect::<Result<_>>()?;
        l.net.norm_out = l.norm("out.0".into(), RES_EPS)?;
        l.net.conv_out = l.conv("out.2".into(), ConvKind::Plain)?;
        ensure!(l.net.input.len() == l.net.output.len() && !l.net.middle.is_empty(), "{} blocks down and {} up", l.net.input.len(), l.net.output.len());
        Ok(l.net)
    }

    /// Build again the layers whose tensors are in `changed` ([`Source::set_adapters`]).
    /// Returns how many there were.
    pub fn reload(&mut self, b: &B, w: &Source, changed: &BTreeSet<String>) -> Result<usize> {
        let stems: BTreeSet<&str> = changed.iter().filter_map(|n| n.strip_suffix(".weight").or_else(|| n.strip_suffix(".bias"))).collect();
        let mut built = 0;
        for (stem, kind, c) in self.convs.iter_mut().filter(|c| stems.contains(c.0.as_str())) {
            *c = b.conv_def(conv_def(w, stem, *kind)?)?;
            built += 1;
        }
        for (stem, eps, n) in self.norms.iter_mut().filter(|n| stems.contains(n.0.as_str())) {
            *n = b.norm_def(norm_def(w, stem, *eps)?)?;
            built += 1;
        }
        for (stem, l) in self.lins.iter_mut().filter(|l| stems.contains(l.0.as_str())) {
            *l = b.lin_def(lin_def(w, stem)?)?;
            built += 1;
        }
        for (stem, n) in self.layer_norms.iter_mut().filter(|n| stems.contains(n.0.as_str())) {
            *n = layer_norm(b, w, stem)?;
            built += 1;
        }
        for (stem, a) in &mut self.attns {
            if ["to_q", "to_k", "to_v", "to_out.0"].iter().any(|p| stems.contains(format!("{stem}.{p}").as_str())) {
                *a = b.attn_def(attn_def(w, stem, self.config.heads)?)?;
                built += 1;
            }
        }
        Ok(built)
    }

    fn conv(&self, b: &B, x: &B::T, id: ConvId) -> Result<B::T> {
        b.conv(x, &self.convs[id.0].2, None)
    }

    fn res(&self, b: &B, r: &Res, x: &B::T, emb: &B::T) -> Result<B::T> {
        let conv = |id: ConvId| &self.convs[id.0].2;
        let h = b.image_norm(x, None, &self.norms[r.norm1.0].2, true, Some(conv(r.conv1)))?;
        let h = b.conv(&h, conv(r.conv1), None)?;
        // `emb` has been through the SiLU
        let shift = b.linear(emb, &self.lins[r.time.0].1)?;
        let h = b.image_norm(&h, Some(&shift), &self.norms[r.norm2.0].2, true, Some(conv(r.conv2)))?;
        let h = b.conv(&h, conv(r.conv2), None)?;
        match r.skip {
            Some(c) => b.add(h, &self.conv(b, x, c)?),
            None => b.add(h, x),
        }
    }

    fn transformer(&self, b: &B, t: &Transformer, x: &B::T, context: &B::T) -> Result<B::T> {
        let lin = |id: LinId| &self.lins[id.0].1;
        let h = b.image_norm(x, None, &self.norms[t.norm.0].2, false, None)?;
        let mut h = b.linear(&h, lin(t.into))?;
        for block in &t.blocks {
            let normed = |h: &B::T, i: usize| b.layer_norm(h, &self.layer_norms[block.norms[i].0].1);
            let y = b.attend(&normed(&h, 0)?, None, &self.attns[block.own.0].1)?;
            h = b.add(h, &y)?;
            let y = b.attend(&normed(&h, 1)?, Some(context), &self.attns[block.cross.0].1)?;
            h = b.add(h, &y)?;
            let y = b.feed_forward(&normed(&h, 2)?, lin(block.up), lin(block.down))?;
            h = b.add(h, &y)?;
        }
        b.add(b.linear(&h, lin(t.out))?, x)
    }

    /// `x` through `modules`. `size`: the sides an upsampling ends at.
    fn run(&self, b: &B, modules: &[Module], x: &B::T, emb: &B::T, context: &B::T, size: Option<(usize, usize)>) -> Result<B::T> {
        let mut last: Option<B::T> = None;
        for m in modules {
            let x = last.as_ref().unwrap_or(x);
            last = Some(match m {
                Module::Conv(c) | Module::Down(c) => self.conv(b, x, *c)?,
                Module::Res(r) => self.res(b, r, x, emb)?,
                Module::Transformer(t) => self.transformer(b, t, x, context)?,
                Module::Up(c) => {
                    let (h, w) = size.context("an upsampling with no level above it")?;
                    let conv = &self.convs[c.0].2;
                    b.conv(&b.upsample_to(x, h, w, Some(conv))?, conv, None)?
                }
            });
        }
        last.context("a block without modules")
    }

    /// The model's prediction for a batch of latents, `[batch][channels][height][width]`: the
    /// noise in them, for the published models. The latent goes in scaled by
    /// `1 / sqrt(sigma^2 + 1)` ([`crate::unet::Schedule`]).
    pub fn predict(&self, b: &B, x: &Input) -> Result<Vec<f32>> {
        self.predict_with(b, x, None)
    }

    /// Adds `residual` (planar, one of the batch's) to the feature `h`.
    fn add_residual(b: &B, h: B::T, residual: Option<Residual<B::T>>, batch: usize, what: &str) -> Result<B::T> {
        let Some(r) = residual else { return Ok(h) };
        let s = b.shape(&h);
        match r {
            Residual::Host(r) => {
                ensure!(r.len() == batch * s.c * s.h * s.w, "{what}: {} values for a feature of {batch}x{}x{}x{}", r.len(), s.c, s.h, s.w);
                b.add(h, &b.upload(&interleave(r, Shape::new(batch, s.h, s.w, s.c)), Shape::new(batch, s.h, s.w, s.c))?)
            }
            Residual::Device(r) => {
                ensure!(b.shape(r) == s, "{what}: a residual of {:?} for a feature of {s:?}", b.shape(r));
                b.add(h, r)
            }
        }
    }

    /// [`Self::predict`] with a ControlNet's or an adapter's residuals.
    pub fn predict_with(&self, b: &B, x: &Input, control: Option<&Control>) -> Result<Vec<f32>> {
        if let Some(k) = control {
            ensure!(k.input.len() <= self.input.len() && k.output.len() <= self.output.len(), "control for {} input and {} output blocks, the network has {} and {}", k.input.len(), k.output.len(), self.input.len(), self.output.len());
        }
        self.predict_places(b, x, |place| match place {
            Place::Input(i) => control.and_then(|k| k.input.get(i).copied().flatten()).map(Residual::Host),
            Place::Middle => control.and_then(|k| k.middle).map(Residual::Host),
            Place::Output(i) => control.and_then(|k| k.output.get(i).copied().flatten()).map(Residual::Host),
        })
    }

    /// [`Self::predict_with`] with residuals that are already on the device (a feature's channels last, as the
    /// backend keeps it).
    pub fn predict_device(&self, b: &B, x: &Input, control: &DeviceControl<B::T>) -> Result<Vec<f32>> {
        ensure!(control.input.len() <= self.input.len() && control.output.len() <= self.output.len(), "control for {} input and {} output blocks, the network has {} and {}", control.input.len(), control.output.len(), self.input.len(), self.output.len());
        self.predict_places(b, x, |place| match place {
            Place::Input(i) => control.input.get(i).copied().flatten().map(Residual::Device),
            Place::Middle => control.middle.map(Residual::Device),
            Place::Output(i) => control.output.get(i).copied().flatten().map(Residual::Device),
        })
    }

    fn predict_places<'r>(&self, b: &B, x: &Input, control: impl Fn(Place) -> Option<Residual<'r, B::T>>) -> Result<Vec<f32>>
    where
        B::T: 'r,
    {
        let c = &self.config;
        let batch = x.batch;
        ensure!(x.batch > 0 && x.height > 0 && x.width > 0 && x.latent.len() == x.batch * c.channels_in * x.height * x.width, "a latent of {} values is not {}x{}x{}x{}", x.latent.len(), x.batch, c.channels_in, x.height, x.width);
        ensure!(x.steps.len() == x.batch, "{} noise levels for {} latents", x.steps.len(), x.batch);
        ensure!(!x.context.is_empty() && x.context.len() % (x.batch * c.context) == 0, "the text is not {} rows of {}", x.batch, c.context);
        ensure!(x.vector.map(<[f32]>::len) == c.vector.map(|v| v * x.batch), "this model takes {:?} values a latent beside the text", c.vector);

        let vector = |v: &[f32], width: usize| b.upload(v, Shape::new(x.batch, 1, 1, width));
        let two = |v: &B::T, [first, second]: [LinId; 2]| -> Result<B::T> {
            let h = b.linear(v, &self.lins[first.0].1)?;
            b.linear(&b.silu(h)?, &self.lins[second.0].1)
        };
        let steps: Vec<f32> = x.steps.iter().flat_map(|&t| timestep_embedding(t, c.width)).collect();
        let mut emb = two(&vector(&steps, c.width)?, self.time)?;
        if let (Some(v), Some(lins), Some(width)) = (x.vector, self.vector, c.vector) {
            emb = b.add(emb, &two(&vector(v, width)?, lins)?)?;
        }
        let emb = b.silu(emb)?;
        let context = b.upload(x.context, Shape::new(x.batch, 1, x.context.len() / (x.batch * c.context), c.context))?;

        let shape = Shape::new(x.batch, x.height, x.width, c.channels_in);
        let x = b.upload(&interleave(x.latent, shape), shape)?;
        let mut skips: Vec<B::T> = Vec::with_capacity(self.input.len());
        for (i, modules) in self.input.iter().enumerate() {
            let mut y = self.run(b, modules, skips.last().unwrap_or(&x), &emb, &context, None).with_context(|| format!("input block {i}"))?;
            if let Some(r) = control(Place::Input(i)) {
                y = Self::add_residual(b, y, Some(r), batch, &format!("control of input block {i}"))?;
            }
            skips.push(y);
        }
        let mut h = self.run(b, &self.middle, skips.last().unwrap_or(&x), &emb, &context, None).context("the middle block")?;
        h = Self::add_residual(b, h, control(Place::Middle), batch, "control of the middle block")?;
        for (i, modules) in self.output.iter().enumerate() {
            let mut skip = skips.pop().context("a level without its twin")?;
            if let Some(r) = control(Place::Output(i)) {
                skip = Self::add_residual(b, skip, Some(r), batch, &format!("control of output block {i}"))?;
            }
            h = b.concat_channels(&h, &skip)?;
            drop(skip);
            let size = skips.last().map(|s| b.shape(s)).map(|s| (s.h, s.w));
            h = self.run(b, modules, &h, &emb, &context, size).with_context(|| format!("output block {i}"))?;
        }
        let conv = &self.convs[self.conv_out.0].2;
        let h = b.image_norm(&h, None, &self.norms[self.norm_out.0].2, true, Some(conv))?;
        let y = b.conv(&h, conv, None)?;
        let s = b.shape(&y);
        Ok(planar(&b.download(&y)?, s))
    }
}

/// `[batch][channels][height][width]` to channels last.
fn interleave(x: &[f32], s: Shape) -> Vec<f32> {
    let plane = s.h * s.w;
    let mut out = vec![0.0; x.len()];
    for (image, to) in x.chunks_exact(plane * s.c).zip(out.chunks_exact_mut(plane * s.c)) {
        for (i, px) in to.chunks_exact_mut(s.c).enumerate() {
            px.iter_mut().enumerate().for_each(|(k, v)| *v = image[k * plane + i]);
        }
    }
    out
}

/// The inverse of [`interleave`].
pub fn planar(x: &[f32], s: Shape) -> Vec<f32> {
    let plane = s.h * s.w;
    let mut out = vec![0.0; x.len()];
    for (image, to) in x.chunks_exact(plane * s.c).zip(out.chunks_exact_mut(plane * s.c)) {
        for (i, px) in image.chunks_exact(s.c).enumerate() {
            px.iter().enumerate().for_each(|(k, v)| to[k * plane + i] = *v);
        }
    }
    out
}

/// SDXL's vector beside the time step: the pooled text, then the picture's size, the corner it
/// was cut at and the size aimed for, each (height, width) and embedded 256 wide.
pub fn sdxl_vector(pooled: &[f32], size: [u32; 2], corner: [u32; 2], target: [u32; 2]) -> Vec<f32> {
    let mut out = pooled.to_vec();
    for v in [size, corner, target].concat() {
        out.extend(timestep_embedding(v as f32, 256));
    }
    out
}
