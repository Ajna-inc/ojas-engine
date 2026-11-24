//! A two-tower image–text model (the SigLIP family) from one GGUF file, on the CPU: an image
//! and a free text each become a unit vector in one space, so a text query ranks image
//! embeddings by cosine — those of this file's image tower, and those a device lane computed
//! from the same checkpoint's image tower (`person.rs`, `pipeline.rs`).
//!
//! `scripts/convert_image_text.py` writes the file. What makes a file one of these is its
//! metadata, never its name: `general.architecture = "clip"` with `clip.has_text_encoder` and
//! `clip.has_vision_encoder` both true. Per tower (`vision`, `text`) the file gives
//! `clip.<tower>.block_count`, `.attention.head_count`, `.attention.layer_norm_epsilon` and
//! `.activation`; every other size is read from the tensors.
//!
//! | Tensors | What |
//! |---|---|
//! | `v.patch_embd`, `v.position_embd` | patches of the square `clip.vision.image_size` input, one learned position each |
//! | `t.token_embd`, `t.position_embd` | token rows (read from the file as needed, never held), one position per context slot |
//! | `{v,t}.blk.N.{ln1,attn_q,attn_k,attn_v,attn_out,ln2,fc1,fc2}` | pre-norm transformer blocks |
//! | `{v,t}.post_ln` | the norm after the last block |
//! | `v.head.{probe,attn_*,ln,fc1,fc2}` | attention pooling: one learned query over the patch states |
//! | `t.head` | the map from the pooled text state into the shared space |
//!
//! A text is tokenized by the file's own tokenizer, wrapped in the special tokens it asks
//! for, padded to the context and pooled at the last position (`clip.text.pooling_type = 3`),
//! as the towers were trained. An image is stretched to the input with the crop kernel's
//! bilinear resize (`pre::window_into`), the same pixels the device lanes feed.

use std::sync::Mutex;

use anyhow::{bail, ensure, Context, Result};
use ojas_cpu::cpu_cnn::{self, Act};
use ojas_formats::gguf::{Gguf, Meta};
use ojas_tokenize::Bpe;

use crate::model::{TensorHead, TensorSpec};
use crate::pre::{window_geom, window_into, Window};
use crate::Frame;

const ARCH: &str = "clip";

/// Last-token pooling, in the numbering `<arch>.pooling_type` uses.
const POOLING_LAST: u32 = 3;

fn has_both_towers(g: &Gguf) -> bool {
    g.arch() == ARCH && ["text", "vision"].iter().all(|t| g.meta_bool(&format!("{ARCH}.has_{t}_encoder")) == Some(true))
}

/// Whether `path` is a two-tower image–text model, read from the header alone.
pub fn is_image_text(path: &str) -> bool {
    Gguf::open(path).is_ok_and(|g| has_both_towers(&g))
}

/// A tensor as f32, its shape outermost axis first.
fn tensor(g: &mut Gguf, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let (dims, kind, bytes) = g.read_tensor(name)?;
    let data = match kind {
        0 => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        _ => bytes.as_chunks::<2>().0.iter().map(|&c| half::f16::from_le_bytes(c).to_f32()).collect(),
    };
    Ok((dims.iter().rev().map(|&d| d as usize).collect(), data))
}

/// `v` scaled to unit length.
fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// The GELU a tower was trained with.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Gelu {
    Tanh,
    Erf,
}

impl Gelu {
    fn named(name: &str) -> Result<Gelu> {
        Ok(match name {
            "gelu_tanh" => Gelu::Tanh,
            "gelu" => Gelu::Erf,
            other => bail!("activation \"{other}\" is not supported (gelu_tanh, gelu)"),
        })
    }

    fn apply(self, x: &mut [f32]) {
        match self {
            Gelu::Tanh => x.iter_mut().for_each(|v| *v = cpu_cnn::gelu_tanh(*v)),
            Gelu::Erf => x.iter_mut().for_each(|v| *v = cpu_cnn::gelu_erf(*v)),
        }
    }
}

/// y = x·wᵀ + b, `w` stored `[outputs, inputs]`.
struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    inputs: usize,
    outputs: usize,
}

impl Linear {
    /// `name.weight` (any axes after the first are flattened into the inputs) and `name.bias`.
    fn load(g: &mut Gguf, name: &str) -> Result<Linear> {
        let (shape, w) = tensor(g, &format!("{name}.weight"))?;
        let (_, b) = tensor(g, &format!("{name}.bias"))?;
        ensure!(shape.len() >= 2 && b.len() == shape[0], "{name}: weight {shape:?} with {} biases", b.len());
        Ok(Linear { inputs: shape[1..].iter().product(), outputs: shape[0], w, b })
    }

    /// Rows of `inputs` values to rows of `outputs`.
    fn apply(&self, x: &[f32], threads: usize) -> Vec<f32> {
        let rows = x.len() / self.inputs;
        let mut out = vec![0.0; rows * self.outputs];
        cpu_cnn::gemm_nt(x, &self.w, Some(&self.b), rows, self.inputs, self.outputs, Act::None, threads, &mut out);
        out
    }
}

/// LayerNorm over each row.
struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(g: &mut Gguf, name: &str, width: usize) -> Result<Norm> {
        let (w, b) = (tensor(g, &format!("{name}.weight"))?.1, tensor(g, &format!("{name}.bias"))?.1);
        ensure!(w.len() == width && b.len() == width, "{name}: {} weights for width {width}", w.len());
        Ok(Norm { w, b })
    }

    fn apply(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        cpu_cnn::layernorm_lastaxis(x, self.w.len(), &self.w, Some(&self.b), eps, &mut out);
        out
    }
}

/// Multi-head attention with a bias on every projection.
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
}

impl Attention {
    fn load(g: &mut Gguf, prefix: &str, width: usize) -> Result<Attention> {
        let mut part = |name: &str| -> Result<Linear> {
            let l = Linear::load(g, &format!("{prefix}.attn_{name}"))?;
            ensure!(l.inputs == width && l.outputs == width, "{prefix}.attn_{name}: {}x{} for width {width}", l.outputs, l.inputs);
            Ok(l)
        };
        Ok(Attention { q: part("q")?, k: part("k")?, v: part("v")?, out: part("out")? })
    }

    /// Each row of `query` attends over every row of `memory`: one output row per query row.
    fn apply(&self, query: &[f32], memory: &[f32], heads: usize, threads: usize) -> Vec<f32> {
        let width = self.q.outputs;
        let (tq, tk, hd) = (query.len() / width, memory.len() / width, width / heads);
        let mut q = self.q.apply(query, threads);
        let scale = (hd as f32).powf(-0.5);
        q.iter_mut().for_each(|v| *v *= scale);
        let (k, v) = (self.k.apply(memory, threads), self.v.apply(memory, threads));
        // rows of [heads, hd] regrouped per head: q [heads, tq, hd], kᵀ [heads, hd, tk], v [heads, tk, hd]
        let per_head = |x: &[f32], rows: usize, perm: [usize; 3]| {
            let mut out = vec![0.0; x.len()];
            cpu_cnn::transpose(x, &[rows, heads, hd], &perm, &mut out);
            out
        };
        let (q, kt, v) = (per_head(&q, tq, [1, 0, 2]), per_head(&k, tk, [1, 2, 0]), per_head(&v, tk, [1, 0, 2]));
        let mut scores = vec![0.0; heads * tq * tk];
        cpu_cnn::matmul_batched(&q, &kt, heads, heads, tq, hd, tk, threads, &mut scores);
        let mut weights = vec![0.0; scores.len()];
        cpu_cnn::softmax_axis(&scores, &[heads, tq, tk], 2, &mut weights);
        let mut mixed = vec![0.0; heads * tq * hd];
        cpu_cnn::matmul_batched(&weights, &v, heads, heads, tq, tk, hd, threads, &mut mixed);
        let mut rows = vec![0.0; mixed.len()];
        cpu_cnn::transpose(&mixed, &[heads, tq, hd], &[1, 0, 2], &mut rows);
        self.out.apply(&rows, threads)
    }
}

struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn load(g: &mut Gguf, prefix: &str, width: usize) -> Result<Mlp> {
        let (fc1, fc2) = (Linear::load(g, &format!("{prefix}.fc1"))?, Linear::load(g, &format!("{prefix}.fc2"))?);
        ensure!(fc1.inputs == width && fc2.inputs == fc1.outputs && fc2.outputs == width,
                "{prefix}: fc1 {}x{}, fc2 {}x{} for width {width}", fc1.outputs, fc1.inputs, fc2.outputs, fc2.inputs);
        Ok(Mlp { fc1, fc2 })
    }

    fn apply(&self, x: &[f32], act: Gelu, threads: usize) -> Vec<f32> {
        let mut h = self.fc1.apply(x, threads);
        act.apply(&mut h);
        self.fc2.apply(&h, threads)
    }
}

struct Block {
    ln1: Norm,
    attn: Attention,
    ln2: Norm,
    mlp: Mlp,
}

/// A tower's blocks and the norm after them; every position attends to every other.
struct Encoder {
    blocks: Vec<Block>,
    post: Norm,
    heads: usize,
    eps: f32,
    act: Gelu,
}

impl Encoder {
    /// The tower whose tensors start with `tensors` (`v`, `t`) and whose keys are
    /// `clip.<keys>.*`, `width` wide.
    fn load(g: &mut Gguf, tensors: &str, keys: &str, width: usize) -> Result<Encoder> {
        let key = |k: &str| format!("{ARCH}.{keys}.{k}");
        let count = |k: &str| g.meta_u32(&key(k)).map(|n| n as usize).with_context(|| format!("no {}", key(k)));
        let (blocks, heads) = (count("block_count")?, count("attention.head_count")?);
        let eps = g.meta_f32(&key("attention.layer_norm_epsilon")).with_context(|| format!("no {}", key("attention.layer_norm_epsilon")))?;
        let act = match g.meta.get(&key("activation")) {
            Some(Meta::Str(name)) => Gelu::named(name)?,
            _ => bail!("no {}", key("activation")),
        };
        ensure!(blocks > 0 && heads > 0 && width % heads == 0, "{keys} tower: {blocks} blocks, {heads} heads, width {width}");
        let blocks = (0..blocks).map(|i| {
            let p = format!("{tensors}.blk.{i}");
            Ok(Block {
                ln1: Norm::load(g, &format!("{p}.ln1"), width)?,
                attn: Attention::load(g, &p, width)?,
                ln2: Norm::load(g, &format!("{p}.ln2"), width)?,
                mlp: Mlp::load(g, &p, width)?,
            })
        }).collect::<Result<_>>()?;
        Ok(Encoder { blocks, post: Norm::load(g, &format!("{tensors}.post_ln"), width)?, heads, eps, act })
    }

    /// Rows in, their final states out.
    fn apply(&self, mut x: Vec<f32>, threads: usize) -> Vec<f32> {
        for b in &self.blocks {
            let h = b.ln1.apply(&x, self.eps);
            add(&mut x, &b.attn.apply(&h, &h, self.heads, threads));
            let h = b.ln2.apply(&x, self.eps);
            add(&mut x, &b.mlp.apply(&h, self.act, threads));
        }
        self.post.apply(&x, self.eps)
    }
}

/// Planar `[3, size, size]` pixels as one row per `patch`×`patch` square, row-major over the
/// grid, each row in the patch convolution's weight order (channel, y, x).
fn patches(chw: &[f32], size: usize, patch: usize) -> Vec<f32> {
    let grid = size / patch;
    let mut out = Vec::with_capacity(grid * grid * 3 * patch * patch);
    for (py, px) in (0..grid).flat_map(|py| (0..grid).map(move |px| (py, px))) {
        for (c, ky) in (0..3).flat_map(|c| (0..patch).map(move |ky| (c, ky))) {
            let at = c * size * size + (py * patch + ky) * size + px * patch;
            out.extend_from_slice(&chw[at..at + patch]);
        }
    }
    out
}

struct ImageTower {
    /// side of the square input, pixels
    size: usize,
    patch_size: usize,
    patch: Linear,
    positions: Vec<f32>,
    encoder: Encoder,
    /// the pooling head's learned query, one row
    probe: Vec<f32>,
    pool: Attention,
    pool_ln: Norm,
    pool_mlp: Mlp,
    mean_std: ([f32; 3], [f32; 3]),
}

impl ImageTower {
    fn load(g: &mut Gguf) -> Result<ImageTower> {
        let size = g.meta_u32("clip.vision.image_size").context("no clip.vision.image_size")? as usize;
        let per_channel = |key: &str| -> Result<[f32; 3]> {
            let v = g.f32_arr(key).with_context(|| format!("no {key}"))?;
            <[f32; 3]>::try_from(v.as_slice()).map_err(|_| anyhow::anyhow!("{key}: {} values, not one per channel", v.len()))
        };
        let mean_std = (per_channel("clip.vision.image_mean")?, per_channel("clip.vision.image_std")?);
        // stored fastest axis first: [patch, patch, 3, width]
        let dims: Vec<usize> = g.tensors.get("v.patch_embd.weight").context("no v.patch_embd.weight")?.dims.iter().map(|&d| d as usize).collect();
        ensure!(dims.len() == 4 && dims[2] == 3 && dims[0] == dims[1], "v.patch_embd.weight {dims:?}: expected a square patch over 3 channels");
        let (width, patch_size) = (dims[3], dims[0]);
        let patch = Linear::load(g, "v.patch_embd")?;
        let (pshape, positions) = tensor(g, "v.position_embd.weight")?;
        ensure!(size % patch_size == 0 && pshape == [(size / patch_size).pow(2), width],
                "v.position_embd.weight {pshape:?}: a {size}-pixel input in {patch_size}-pixel patches needs [{}, {width}]", (size / patch_size).pow(2));
        ensure!(g.tensors.contains_key("v.head.probe"), "the image tower has no attention-pooling head (v.head.probe)");
        let (_, probe) = tensor(g, "v.head.probe")?;
        ensure!(probe.len() == width, "v.head.probe: {} values for width {width}", probe.len());
        Ok(ImageTower {
            size, patch_size, patch, positions,
            encoder: Encoder::load(g, "v", "vision", width)?,
            probe,
            pool: Attention::load(g, "v.head", width)?,
            pool_ln: Norm::load(g, "v.head.ln", width)?,
            pool_mlp: Mlp::load(g, "v.head", width)?,
            mean_std,
        })
    }

    fn embed(&self, chw: &[f32], threads: usize) -> Vec<f32> {
        let mut x = self.patch.apply(&patches(chw, self.size, self.patch_size), threads);
        add(&mut x, &self.positions);
        let states = self.encoder.apply(x, threads);
        let (enc, mut pooled) = (&self.encoder, self.pool.apply(&self.probe, &states, self.encoder.heads, threads));
        let h = self.pool_ln.apply(&pooled, enc.eps);
        add(&mut pooled, &self.pool_mlp.apply(&h, enc.act, threads));
        unit(pooled)
    }
}

/// `ids` followed by `pad` up to `context` entries; an input with more is refused, not cut.
fn padded(ids: &[u32], pad: u32, context: usize) -> Result<Vec<u32>> {
    ensure!(!ids.is_empty(), "a text has no tokens");
    ensure!(ids.len() <= context, "a text is {} tokens; the model takes at most {context}", ids.len());
    Ok(ids.iter().copied().chain(std::iter::repeat(pad)).take(context).collect())
}

struct TextTower {
    /// The open file: token rows are read from it as texts arrive.
    table: Mutex<Gguf>,
    vocab: usize,
    positions: Vec<f32>,
    encoder: Encoder,
    head: Linear,
    tok: Bpe,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: u32,
    /// The tokenizer was trained on lower-cased text.
    lowercase: bool,
}

impl TextTower {
    fn load(mut g: Gguf) -> Result<TextTower> {
        let pooling = g.meta_u32("clip.text.pooling_type").context("no clip.text.pooling_type")?;
        ensure!(pooling == POOLING_LAST, "text pooling type {pooling} is not supported; only last-token pooling ({POOLING_LAST}) is");
        let table = g.tensors.get("t.token_embd.weight").context("no t.token_embd.weight")?;
        ensure!(table.dims.len() == 2, "t.token_embd.weight {:?}: expected [vocab, width]", table.dims);
        let (width, vocab) = (table.dims[0] as usize, table.dims[1] as usize);
        let (pshape, positions) = tensor(&mut g, "t.position_embd.weight")?;
        ensure!(pshape.len() == 2 && pshape[1] == width, "t.position_embd.weight {pshape:?} for width {width}");
        let special = |k: &str| -> Result<Option<u32>> {
            if g.meta_bool(&format!("tokenizer.ggml.add_{k}_token")) != Some(true) { return Ok(None); }
            g.meta_u32(&format!("tokenizer.ggml.{k}_token_id")).map(Some).with_context(|| format!("no tokenizer.ggml.{k}_token_id"))
        };
        let (bos, eos) = (special("bos")?, special("eos")?);
        let pad = g.meta_u32("tokenizer.ggml.padding_token_id").context("no tokenizer.ggml.padding_token_id")?;
        let tok = Bpe::from_gguf(&g);
        ensure!(tok.len() == vocab, "the tokenizer has {} tokens, the embedding table {vocab}", tok.len());
        let head = Linear::load(&mut g, "t.head")?;
        ensure!(head.inputs == width, "t.head: {} inputs for width {width}", head.inputs);
        let encoder = Encoder::load(&mut g, "t", "text", width)?;
        let lowercase = g.meta_bool("tokenizer.ggml.lowercase") == Some(true);
        Ok(TextTower { table: Mutex::new(g), vocab, positions, encoder, head, tok, bos, eos, pad, lowercase })
    }

    fn context(&self) -> usize {
        self.positions.len() / self.head.inputs
    }

    fn tokens(&self, text: &str) -> Vec<u32> {
        let ids = if self.lowercase { self.tok.encode(&text.to_lowercase()) } else { self.tok.encode(text) };
        self.bos.into_iter().chain(ids.into_iter().map(|t| t as u32)).chain(self.eos).collect()
    }

    fn embed(&self, ids: &[u32], threads: usize) -> Result<Vec<f32>> {
        let ids = padded(ids, self.pad, self.context())?;
        if let Some(bad) = ids.iter().find(|&&t| t as usize >= self.vocab) {
            bail!("token id {bad} is outside the vocabulary of {}", self.vocab);
        }
        let rows: Vec<usize> = ids.iter().map(|&t| t as usize).collect();
        let mut x = self.table.lock().unwrap_or_else(|e| e.into_inner()).read_rows("t.token_embd.weight", &rows)?.concat();
        add(&mut x, &self.positions);
        let states = self.encoder.apply(x, threads);
        let width = self.head.inputs;
        Ok(unit(self.head.apply(&states[states.len() - width..], threads)))
    }
}

/// Both towers of one file.
pub struct ImageText {
    /// `general.name`, when the file has one.
    name: Option<String>,
    image: ImageTower,
    text: TextTower,
    threads: usize,
    /// The trained calibration of a cosine: see [`ImageText::match_probability`].
    logit_scale: f32,
    logit_bias: f32,
}

impl ImageText {
    /// Load both towers of `path` to run on `threads` CPU threads.
    pub fn load(path: &str, threads: usize) -> Result<ImageText> {
        let mut g = Gguf::open(path)?;
        ensure!(has_both_towers(&g), "{path} is not a two-tower image-text model (clip.has_text_encoder and clip.has_vision_encoder)");
        let scalar = |k: &str| g.meta_f32(k).with_context(|| format!("no {k}"));
        let (logit_scale, logit_bias) = (scalar("clip.logit_scale")?, scalar("clip.logit_bias")?);
        let name = match g.meta.get("general.name") {
            Some(Meta::Str(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        };
        let image = ImageTower::load(&mut g).with_context(|| format!("loading the image tower of {path}"))?;
        let text = TextTower::load(g).with_context(|| format!("loading the text tower of {path}"))?;
        ensure!(image.patch.outputs == text.head.outputs,
                "{path}: image embeddings are {} wide, text embeddings {}", image.patch.outputs, text.head.outputs);
        Ok(ImageText { name, image, text, threads: threads.max(1), logit_scale, logit_bias })
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Width of every embedding, image or text.
    pub fn width(&self) -> usize {
        self.text.head.outputs
    }

    /// Longest text, in tokens, the special tokens included.
    pub fn max_tokens(&self) -> usize {
        self.text.context()
    }

    /// How an image is placed into the image tower's input.
    pub fn spec(&self) -> TensorSpec {
        TensorSpec { width: self.image.size, height: self.image.size, mean_std: Some(self.image.mean_std), window: Window::Stretch, head: TensorHead::Embed, ..Default::default() }
    }

    /// `text` as the ids the text tower reads, before padding.
    pub fn tokens(&self, text: &str) -> Vec<u32> {
        self.text.tokens(text)
    }

    /// The unit embedding of a text given as [`ImageText::tokens`].
    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.text.embed(ids, self.threads)
    }

    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_tokens(&self.tokens(text))
    }

    /// The unit embedding of an input already placed and normalised: planar `[3, size, size]`.
    pub fn embed_pixels(&self, chw: &[f32]) -> Result<Vec<f32>> {
        let size = self.image.size;
        ensure!(chw.len() == 3 * size * size, "{} values are not a [3, {size}, {size}] input", chw.len());
        Ok(self.image.embed(chw, self.threads))
    }

    /// An image as the image tower's input: the whole frame stretched to it, normalised,
    /// planar `[3, size, size]`.
    pub fn place(&self, frame: &Frame) -> Result<Vec<f32>> {
        let spec = self.spec();
        let (w, h) = frame.dims();
        ensure!(w > 0 && h > 0, "an image of {w}x{h} has no pixels");
        let mut scratch = vec![];
        let geom = window_geom([0.0, 0.0, w as f32, h as f32], w, h, spec.width, spec.height, spec.window);
        let mut chw = vec![0.0; 3 * spec.height * spec.width];
        window_into(frame.packed(&mut scratch)?, w, h, &geom, spec.width, spec.height, &spec.chan_norm(), spec.fill_u8, spec.bgr, &mut chw);
        Ok(chw)
    }

    /// The unit embedding of an image.
    pub fn embed_image(&self, frame: &Frame) -> Result<Vec<f32>> {
        self.embed_pixels(&self.place(frame)?)
    }

    /// The probability the towers were trained to give an image and a text whose embeddings
    /// have this cosine: a pair that matches scores high alone, whatever else is compared.
    pub fn match_probability(&self, cosine: f32) -> f32 {
        cpu_cnn::sigmoid(cosine * self.logit_scale.exp() + self.logit_bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(w: Vec<f32>, outputs: usize) -> Linear {
        Linear { inputs: w.len() / outputs, outputs, b: vec![0.0; outputs], w }
    }

    fn identity(n: usize) -> Linear {
        linear((0..n * n).map(|i| (i % (n + 1) == 0) as u8 as f32).collect(), n)
    }

    #[test]
    fn patches_are_rows_in_the_convolution_weight_order() {
        // 4×4, three channels, value = 100·channel + 10·y + x
        let chw: Vec<f32> = (0..3).flat_map(|c| (0..4).flat_map(move |y| (0..4).map(move |x| (100 * c + 10 * y + x) as f32))).collect();
        let rows = patches(&chw, 4, 2);
        assert_eq!(rows.len(), 4 * 12);
        assert_eq!(rows[..12], [0.0, 1.0, 10.0, 11.0, 100.0, 101.0, 110.0, 111.0, 200.0, 201.0, 210.0, 211.0]);
        // the patch right of it, then the one below
        assert_eq!(rows[12..16], [2.0, 3.0, 12.0, 13.0]);
        assert_eq!(rows[24..28], [20.0, 21.0, 30.0, 31.0]);
    }

    #[test]
    fn attention_that_scores_every_row_alike_averages_the_memory() {
        let zero = || linear(vec![0.0; 16], 4);
        let attn = Attention { q: zero(), k: zero(), v: identity(4), out: identity(4) };
        let memory = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0];
        let out = attn.apply(&[9.0, 9.0, 9.0, 9.0], &memory, 2, 1);
        assert_eq!(out, [2.0, 2.0, 2.0, 2.0]);
    }

    #[test]
    fn attention_matches_a_head_by_head_sum() {
        let (width, heads, hd) = (4, 2, 2);
        let wave = |seed: f32, n: usize| -> Vec<f32> { (0..n).map(|i| (seed + i as f32 * 0.7).sin()).collect() };
        let attn = Attention { q: linear(wave(0.1, 16), 4), k: linear(wave(1.3, 16), 4), v: linear(wave(2.9, 16), 4), out: identity(4) };
        let (query, memory) = (wave(0.5, 2 * width), wave(4.0, 3 * width));
        let got = attn.apply(&query, &memory, heads, 2);
        let (q, k, v) = (attn.q.apply(&query, 1), attn.k.apply(&memory, 1), attn.v.apply(&memory, 1));
        for (qi, h) in (0..2).flat_map(|qi| (0..heads).map(move |h| (qi, h))) {
            let at = |x: &[f32], row: usize| x[row * width + h * hd..row * width + (h + 1) * hd].to_vec();
            let scores: Vec<f32> = (0..3).map(|ki| cpu_cnn::dot(&at(&q, qi), &at(&k, ki)) / (hd as f32).sqrt()).collect();
            let total: f32 = scores.iter().map(|s| s.exp()).sum();
            for j in 0..hd {
                let want: f32 = (0..3).map(|ki| scores[ki].exp() / total * at(&v, ki)[j]).sum();
                assert!((got[qi * width + h * hd + j] - want).abs() < 1e-5, "query {qi} head {h} value {j}");
            }
        }
    }

    #[test]
    fn a_text_is_padded_to_the_context_and_never_cut() {
        assert_eq!(padded(&[7, 8, 1], 0, 5).unwrap(), [7, 8, 1, 0, 0]);
        assert_eq!(padded(&[7, 8, 1], 0, 3).unwrap(), [7, 8, 1]);
        assert!(padded(&[7, 8, 1, 2], 0, 3).unwrap_err().to_string().contains("at most 3"));
        assert!(padded(&[], 0, 3).is_err());
    }

    #[test]
    fn embeddings_are_unit_length() {
        assert_eq!(unit(vec![3.0, 4.0]), [0.6, 0.8]);
        assert_eq!(unit(vec![0.0, 0.0]), [0.0, 0.0]);
    }

    #[test]
    fn only_the_activations_the_towers_use_are_taken() {
        assert_eq!(Gelu::named("gelu_tanh").unwrap(), Gelu::Tanh);
        assert_eq!(Gelu::named("gelu").unwrap(), Gelu::Erf);
        assert!(Gelu::named("quick_gelu").is_err());
    }
}
