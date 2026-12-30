//! Text encoders that condition picture and video models: Qwen3, the text path of
//! Qwen3-VL, and UMT5. This module is everything but the forward pass: what a prompt
//! becomes (chat template and token ids), which layers' states a model reads, and how
//! those states are cut and laid out, as the reference pipeline does each. [`reference`] is the forward
//! pass on the CPU, which the device one is checked against.

pub mod cache;
pub mod clip;
pub mod gemma;
pub mod ltx;
pub mod reference;
pub mod set;
pub mod tokens;
pub mod vision;
pub mod vision25;
pub mod weights;

use anyhow::{ensure, Result};

pub use tokens::{QwenTokenizer, Tokens};

/// Keys a query can attend to on the device.
pub const MAX_TOKENS: usize = 4096;
/// `eps` of every norm in these encoders.
pub const EPS: f32 = 1e-6;

const IM_START: u32 = 151644;
const USER: u32 = 872;
const NEWLINE: u32 = 198;
pub(crate) const PAD: u32 = 151643;
/// `<|endoftext|>` of Qwen3.5's vocabulary.
pub const MOSS_PAD: u32 = 248044;
pub const T5_EOS: u32 = 1;

/// The model a prompt conditions; it fixes the encoder, the template and the layers read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// Qwen3 4B: the next-to-last layer.
    ZImage,
    /// Qwen3 4B (FLUX.2 klein): layers 9, 18 and 27, at least 512 tokens.
    Klein,
    /// Qwen3-VL 4B: twelve layers.
    Krea2,
    /// Qwen3-VL 8B: the last layer, before the final norm.
    QwenImage21,
    /// UMT5-XXL (Wan): the last layer, at least 512 rows.
    Wan,
    /// Qwen3-VL 32B cut after 50 layers: the last one.
    MiniMaxH3,
    /// T5-XXL (Flux.1): the last layer, at least 256 rows, padding included (every row is
    /// read by attention, as the reference pipeline runs it).
    Flux1,
    /// T5-XXL as SD3 reads it: the last layer, at least 77 rows, padding included.
    Sd3T5,
    /// T5-XXL (Chroma): the last layer, the prompt's own tokens only, with no padding.
    Chroma,
    /// Qwen3.5 9B (MOSS-Image): the last layer after the final norm, every row of the chat
    /// template, whose assistant turn is left open in a think block.
    Moss,
    /// Qwen2.5-VL 7B (Qwen-Image), text only: the last layer after the final norm, from after the
    /// user turn's opening.
    QwenImage,
    /// The same encoder under the instruction of Qwen-Image-Edit Plus, text only.
    QwenImageEdit,
    /// Gemma-2 2B (Lumina-Image 2): the next-to-last layer, the prompt's own tokens.
    Lumina2,
    /// Gemma 3 (4B, 12B), as the reference pipeline's text-to-image encoders read it: the next-to-last layer.
    Gemma3,
    /// Gemma 3 12B as LTX reads it: every layer's state (the last one normalized), the prompt
    /// padded on the left to 1024 rows.
    Gemma3All,
}

impl Target {
    pub const ALL: [Target; 10] = [Target::ZImage, Target::Klein, Target::Krea2, Target::QwenImage21, Target::Wan, Target::MiniMaxH3, Target::Flux1, Target::Moss, Target::QwenImage, Target::QwenImageEdit];

    pub fn name(self) -> &'static str {
        match self {
            Target::ZImage => "z-image",
            Target::Klein => "flux2-klein",
            Target::Krea2 => "krea2",
            Target::QwenImage21 => "qwen-image-2.1",
            Target::Wan => "wan",
            Target::MiniMaxH3 => "minimax-h3",
            Target::Flux1 => "flux1",
            Target::Sd3T5 => "sd3-t5",
            Target::Chroma => "chroma",
            Target::Moss => "moss-image",
            Target::QwenImage => "qwen-image",
            Target::QwenImageEdit => "qwen-image-edit",
            Target::Lumina2 => "lumina2",
            Target::Gemma3 => "gemma3",
            Target::Gemma3All => "gemma3-all",
        }
    }

    pub fn from_name(name: &str) -> Option<Target> {
        Target::ALL.into_iter().chain([Target::Chroma, Target::Sd3T5, Target::Lumina2, Target::Gemma3, Target::Gemma3All]).find(|t| t.name() == name)
    }

    /// Whether the encoder is a Gemma stack.
    pub fn is_gemma(self) -> bool {
        matches!(self, Target::Lumina2 | Target::Gemma3 | Target::Gemma3All)
    }

    /// The rotary base of its Qwen encoder.
    pub fn rope_theta(self) -> f64 {
        match self {
            Target::ZImage | Target::Klein | Target::QwenImage | Target::QwenImageEdit => 1e6,
            Target::Moss => 1e7,
            _ => 5e6,
        }
    }

    /// Whether an encoder of this shape is the one the target's model is trained on: Qwen3.5 for MOSS-Image,
    /// Qwen2 (biases, no head norms) for the Qwen-Image pair, Qwen3 for the other Qwen targets.
    pub fn runs_on(self, shape: &weights::Shape) -> bool {
        match self {
            Target::Moss => shape.hybrid.is_some(),
            Target::QwenImage | Target::QwenImageEdit => shape.hybrid.is_none() && shape.qkv_bias,
            Target::Wan | Target::Flux1 | Target::Sd3T5 => false,
            _ => shape.hybrid.is_none() && !shape.qkv_bias,
        }
    }

    /// Whether the last layer's state is read after the stack's final norm (the reference implementation).
    pub fn final_norm(self) -> bool {
        matches!(self, Target::Moss | Target::QwenImage | Target::QwenImageEdit)
    }

    /// The token the reference pipeline pads with and ends the attended rows at.
    pub fn pad_id(self) -> u32 {
        if self == Target::Moss {
            MOSS_PAD
        } else {
            PAD
        }
    }

    /// The states read from a Qwen stack of `layers`: state `i` is what layer `i` takes in,
    /// state `layers` the last layer's output. No final norm is applied to any of them.
    pub fn taps(self, layers: usize) -> Result<Vec<usize>> {
        let taps = match self {
            Target::ZImage | Target::Lumina2 | Target::Gemma3 => vec![layers.saturating_sub(1)],
            Target::Gemma3All => (0..=layers).collect(),
            Target::Klein => vec![9, 18, 27],
            Target::Krea2 => (0..12).map(|i| 2 + 3 * i).collect(),
            Target::QwenImage21 | Target::MiniMaxH3 | Target::Wan | Target::Flux1 | Target::Sd3T5 | Target::Chroma | Target::Moss | Target::QwenImage | Target::QwenImageEdit => vec![layers],
        };
        ensure!(taps.iter().all(|&t| t <= layers), "{} reads layer states {taps:?}, the encoder has {layers} layers", self.name());
        Ok(taps)
    }
}

/// A prompt as the encoder runs it.
#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    /// The tokens to run. Qwen keeps its padding here; UMT5 does not.
    pub ids: Vec<u32>,
    /// The leading tokens that attention may read; the rest are padding.
    pub real: usize,
    /// The first row the model is given; those before it are the template's.
    pub from: usize,
    /// Rows the model is given (more than `ids.len() - from` only for UMT5, whose padded
    /// rows are zero).
    pub rows: usize,
    /// Per-token weights of a `(text:1.2)` prompt, when any differs from one (Wan and Gemma).
    pub weights: Option<Vec<f32>>,
    /// Leading rows that are padding: attention reads none of them (Gemma 3 for LTX).
    pub start: usize,
}

/// The tokenizers a target may need.
pub enum Tokenizer<'a> {
    Qwen(&'a QwenTokenizer),
    Umt5(&'a ojas_tokenize::Unigram),
    Gemma(&'a gemma::GemmaTokenizer),
}

/// What `text` becomes for `target`.
pub fn prompt(target: Target, tokenizer: &Tokenizer, text: &str) -> Result<Prompt> {
    let p = match (target, tokenizer) {
        (Target::Wan, Tokenizer::Umt5(t)) => tokens::umt5_prompt(t, text)?,
        (Target::Flux1, Tokenizer::Umt5(t)) => tokens::t5_prompt(t, text, 256)?,
        (Target::Sd3T5, Tokenizer::Umt5(t)) => tokens::t5_prompt(t, text, 77)?,
        (Target::Chroma, Tokenizer::Umt5(t)) => tokens::t5_prompt(t, text, 1)?,
        (t, Tokenizer::Gemma(g)) if t.is_gemma() => g.prompt(target, text)?,
        (Target::Wan | Target::Flux1 | Target::Sd3T5 | Target::Chroma, _) | (_, Tokenizer::Umt5(_)) | (_, Tokenizer::Gemma(_)) => anyhow::bail!("{} does not use this tokenizer", target.name()),
        (t, Tokenizer::Qwen(_)) if t.is_gemma() => anyhow::bail!("{} does not use this tokenizer", target.name()),
        (_, Tokenizer::Qwen(t)) => qwen_prompt(target, t, text)?,
    };
    ensure!(p.real <= MAX_TOKENS && p.ids.len() <= MAX_TOKENS, "a prompt of {} tokens is longer than {MAX_TOKENS}", p.ids.len());
    Ok(p)
}

const DESCRIBE: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n";
const KEY_FEATURES: &str = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n";
const COMPREHEND: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

fn user_turn(text: &str) -> String {
    format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
}

/// The string a Qwen target tokenizes: its chat template around the prompt.
pub fn templated(target: Target, text: &str) -> Result<String> {
    let text = tokens::plain(text)?;
    // a prompt that brings its own turns is used as it is, by the Qwen3-VL pipelines
    let own = text.starts_with("<|im_start|>");
    Ok(match target {
        Target::ZImage => user_turn(&text),
        Target::Klein => user_turn(&text) + "<think>\n\n</think>\n\n",
        Target::Krea2 | Target::QwenImage21 | Target::QwenImage | Target::QwenImageEdit | Target::Moss if own => text,
        Target::Krea2 | Target::QwenImage => format!("{DESCRIBE}{}", user_turn(&text)),
        Target::QwenImageEdit => format!("{KEY_FEATURES}{}", user_turn(&text)),
        // the chat template with thinking on: the user turn trimmed, a think block left open
        Target::Moss => format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n", text.trim()),
        Target::QwenImage21 => format!("{COMPREHEND}{}", user_turn(&text)),
        Target::MiniMaxH3 => text,
        Target::Wan | Target::Flux1 | Target::Sd3T5 | Target::Chroma | Target::Lumina2 | Target::Gemma3 | Target::Gemma3All => anyhow::bail!("{} has no chat template", target.name()),
    })
}

fn qwen_prompt(target: Target, tokenizer: &QwenTokenizer, text: &str) -> Result<Prompt> {
    let extra: &[(&str, u32)] = if target == Target::MiniMaxH3 { &tokens::MINIMAX_TOKENS } else { &[] };
    let ids = tokenizer.encode_with(&templated(target, text)?, extra);
    Ok(qwen_rows(target, ids))
}

/// Which of a prompt's tokens attention reads and which the model is given, for the ids of a Qwen target.
fn qwen_rows(target: Target, mut ids: Vec<u32>) -> Prompt {
    if ids.is_empty() {
        ids.push(target.pad_id());
    }
    // The reference pipeline masks everything after the first end-of-text token, which is also its padding
    let pad = target.pad_id();
    let real = ids.iter().skip(1).position(|&i| i == pad).map_or(ids.len(), |p| p + 1);
    if target == Target::Klein && ids.len() < 512 {
        ids.resize(512, PAD);
    }
    let turns: Vec<usize> = ids.iter().enumerate().filter(|(_, &i)| i == IM_START).map(|(at, _)| at).take(2).collect();
    let from = match target {
        // the system turn and the user turn's opening
        Target::Krea2 | Target::QwenImage | Target::QwenImageEdit => match turns.last() {
            Some(&at) if ids.len() > at + 3 && ids[at + 1] == USER && ids[at + 2] == NEWLINE => at + 3,
            Some(&at) => at,
            None => ids.len() - 1,
        },
        // the system turn
        Target::QwenImage21 => turns.get(1).copied().unwrap_or(0),
        _ => 0,
    };
    let rows = ids.len() - from;
    Prompt { ids, real, from, rows, weights: None, start: 0 }
}

/// `<|image_pad|>`: one in the prompt for each picture, replaced by the picture's rows.
pub const IMAGE_PAD: u32 = 151655;
const VISION_BLOCK: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The prompt of a Qwen-Image target with pictures. `sizes` are the rows each picture's tower made, in order.
/// Qwen-Image takes one picture, in its user turn; Qwen-Image-Edit numbers its pictures ("Picture 1: ...") before
/// the text. Each picture's place in the ids (the index of its first row) is returned with them, and the ids hold
/// its rows' places as padding.
pub fn prompt_with_pictures(target: Target, tokenizer: &QwenTokenizer, text: &str, sizes: &[usize]) -> Result<(Prompt, Vec<usize>)> {
    ensure!(matches!(target, Target::QwenImage | Target::QwenImageEdit), "{} does not take pictures", target.name());
    let text = tokens::plain(text)?;
    let used = if target == Target::QwenImage { &sizes[..sizes.len().min(1)] } else { sizes };
    let own = text.starts_with("<|im_start|>");
    let full = if own {
        text
    } else if target == Target::QwenImage {
        match used.len() {
            0 => format!("{DESCRIBE}{}", user_turn(&text)),
            _ => format!("{KEY_FEATURES}{}", user_turn(&format!("{VISION_BLOCK}{text}"))),
        }
    } else {
        let numbered: String = (1..=used.len()).map(|i| format!("Picture {i}: {VISION_BLOCK}")).collect();
        format!("{KEY_FEATURES}{}", user_turn(&format!("{numbered}{text}")))
    };
    let mut p = qwen_rows(target, tokenizer.encode(&full));
    // the places of the pictures: each image pad, in order, becomes its picture's rows
    let (mut ids, mut places, mut grown) = (Vec::with_capacity(p.ids.len()), Vec::new(), 0usize);
    let real_before = p.real;
    let mut real = p.real;
    for (at, &id) in p.ids.iter().enumerate() {
        if id == IMAGE_PAD && places.len() < used.len() {
            let size = used[places.len()];
            places.push(ids.len());
            ids.extend(std::iter::repeat_n(PAD, size));
            grown += size - 1;
            if at < real_before {
                real += size - 1;
            }
        } else {
            ids.push(id);
        }
    }
    ensure!(places.len() == used.len(), "{} pictures but {} places for them in the prompt", used.len(), places.len());
    p.rows = ids.len() - p.from;
    p.ids = ids;
    p.real = real;
    let _ = grown;
    Ok((p, places))
}

/// The states of the tapped layers, `[tokens][d]` each, as the model takes them:
/// `[rows][taps * d]`, a token's layers side by side.
pub fn arrange(p: &Prompt, taps: &[Vec<f32>], d: usize) -> Vec<f32> {
    let width = taps.len() * d;
    let mut out = vec![0.0f32; p.rows * width];
    let held = p.ids.len() - p.from;
    for (t, state) in taps.iter().enumerate() {
        for row in 0..held.min(p.rows) {
            let from = (p.from + row) * d;
            out[row * width + t * d..row * width + (t + 1) * d].copy_from_slice(&state[from..from + d]);
        }
    }
    out
}

/// The reference pipeline's prompt weighting: each row moves from the empty prompt's towards its own by
/// its token's weight. `empty` is row 0 of the empty prompt's encoding; its other rows
/// are padding, which is zero.
pub fn weigh(out: &mut [f32], weights: &[f32], empty: &[f32]) {
    for (row, (values, &w)) in out.chunks_exact_mut(empty.len()).zip(weights).enumerate() {
        if w == 1.0 {
            continue;
        }
        for (i, v) in values.iter_mut().enumerate() {
            let e = if row == 0 { empty[i] } else { 0.0 };
            *v = (*v - e) * w + e;
        }
    }
}

/// `weigh` for `target`: `empty` is what the encoder made of `empty_ids`, `[rows][d]`. T5-XXL
/// (Flux.1) reads a whole empty prompt, so every row moves from its own row of it.
pub fn weigh_for(target: Target, out: &mut [f32], weights: &[f32], empty: &[f32], d: usize) {
    if matches!(target, Target::Flux1 | Target::Sd3T5 | Target::Chroma) || target.is_gemma() {
        for (row, (values, &w)) in out.chunks_exact_mut(d).zip(weights).enumerate() {
            if w != 1.0 {
                for (v, &e) in values.iter_mut().zip(&empty[row * d..]) {
                    *v = (*v - e) * w + e;
                }
            }
        }
    } else {
        weigh(out, weights, &empty[..d]);
    }
}

impl Target {
    /// Whether the encoder is T5-family (names `encoder.block.*`).
    pub fn is_t5(self) -> bool {
        matches!(self, Target::Wan | Target::Flux1 | Target::Sd3T5 | Target::Chroma)
    }
}

/// The tokens the reference pipeline weighs a prompt against: an empty prompt's, as long as `p`'s.
/// UMT5 (Wan) is given one end token; T5-XXL (Flux.1) an end token and the padding,
/// every row of it read.
pub fn empty_ids(target: Target, p: &Prompt) -> (Vec<u32>, usize) {
    if target.is_gemma() {
        // a start token and padding, of which only the start token is read
        let mut ids = vec![0; p.ids.len()];
        ids[0] = gemma::BOS;
        (ids, 1)
    } else if target == Target::Chroma {
        // PixArt's and Chroma's empty prompt is all padding
        (vec![0; p.ids.len()], p.ids.len())
    } else if matches!(target, Target::Flux1 | Target::Sd3T5) {
        let mut ids = vec![0; p.ids.len()];
        ids[0] = T5_EOS;
        (ids, p.ids.len())
    } else {
        (vec![T5_EOS], 1)
    }
}

/// Split-half rotary angles of `rows` positions, `(cos, sin)` as `[rows][hd / 2]`.
pub fn rotary(rows: usize, hd: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    // the frequencies are rounded to f32 before they meet the position, as the reference does
    let freq: Vec<f32> = (0..hd / 2).map(|j| 1.0 / (theta as f32).powf((2 * j) as f32 / hd as f32)).collect();
    (0..rows)
        .flat_map(|p| freq.iter().map(move |f| (p as f32 * f).sin_cos()))
        .map(|(s, c)| (c, s))
        .unzip()
}

/// Rotary dimensions of the time, row and column axes of Qwen3-VL's three-axis positions.
pub const MROPE_SECTIONS: [usize; 3] = [24, 20, 20];

/// A picture or video block spliced into a prompt: the rows the tower made, where they go, and the
/// DeepStack rows added after each of the first layers.
#[derive(Clone, Debug)]
pub struct Picture {
    /// the first token of its span (after the vision-start token)
    pub index: usize,
    /// `[size][d]`
    pub rows: Vec<f32>,
    /// the patch grid `[t, h, w]` before the 2x2 merge
    pub grid: [usize; 3],
    /// per layer, `[size][d]`
    pub deepstack: Vec<Vec<f32>>,
}

impl Picture {
    pub fn size(&self) -> usize {
        self.grid[0] * self.grid[1] * self.grid[2] / 4
    }
}

/// The three-axis position of every token (time, row, column), as the reference implementation
/// makes them: text runs on, a picture's rows and columns count from where it starts, and the text
/// after it resumes past the longest side of its grid.
pub fn mrope_positions(pictures: &[Picture], seq: usize) -> [Vec<i64>; 3] {
    let mut pos: [Vec<i64>; 3] = [vec![0; seq], vec![0; seq], vec![0; seq]];
    let mut offset = 0i64;
    for (k, p) in pictures.iter().enumerate() {
        let (start, size) = (p.index, p.size());
        if k == 0 {
            for axis in pos.iter_mut() {
                for (i, v) in axis.iter_mut().enumerate().take(start) {
                    *v = i as i64;
                }
            }
        }
        let end = start + size;
        let len_max = (*p.grid.iter().max().expect("a grid") / 2) as i64;
        let start_next = len_max + start as i64;
        for axis in pos.iter_mut() {
            for (j, v) in axis[end..].iter_mut().enumerate() {
                *v = start_next + offset + j as i64;
            }
        }
        for v in &mut pos[0][start..end] {
            *v = start as i64 + offset;
        }
        let rows = (p.grid[1] / 2).max(1);
        let cols = (p.grid[2] / 2).max(1);
        let row_rep = size.div_ceil(rows);
        for j in 0..size {
            pos[1][start + j] = start as i64 + offset + (j / row_rep) as i64;
            pos[2][start + j] = start as i64 + offset + (j % cols) as i64;
        }
        offset += len_max - size as i64;
    }
    pos
}

/// Split-half rotary angles for three-axis positions with the interleaved sections of Qwen3-VL:
/// the time axis everywhere but every third entry of the row and column sections.
pub fn rotary_mrope(pos: &[Vec<i64>; 3], hd: usize, theta: f64, sections: [usize; 3]) -> (Vec<f32>, Vec<f32>) {
    let freq: Vec<f32> = (0..hd / 2).map(|j| 1.0 / (theta as f32).powf((2 * j) as f32 / hd as f32)).collect();
    let axis_of = |j: usize| -> usize {
        if j % 3 == 1 && j < sections[1] * 3 {
            1
        } else if j % 3 == 2 && j < sections[2] * 3 {
            2
        } else {
            0
        }
    };
    (0..pos[0].len())
        .flat_map(|r| freq.iter().enumerate().map(move |(j, f)| (pos[axis_of(j)][r] as f32 * f).sin_cos()))
        .map(|(s, c)| (c, s))
        .unzip()
}

/// Rotary dimensions of the time, row and column axes of Qwen2.5-VL's three-axis positions.
pub const MROPE_SECTIONS_QWEN2: [usize; 3] = [16, 24, 24];

/// Split-half rotary angles for three-axis positions in Qwen2.5-VL's layout: the first `sections[0]` angles of a
/// head's half follow the time axis, the next `sections[1]` the row axis and the last the column axis.
pub fn rotary_mrope_sectioned(pos: &[Vec<i64>; 3], hd: usize, theta: f64, sections: [usize; 3]) -> (Vec<f32>, Vec<f32>) {
    let freq: Vec<f32> = (0..hd / 2).map(|j| 1.0 / (theta as f32).powf((2 * j) as f32 / hd as f32)).collect();
    let axis_of = |j: usize| -> usize {
        if j < sections[0] {
            0
        } else if j < sections[0] + sections[1] {
            1
        } else {
            2
        }
    };
    (0..pos[0].len())
        .flat_map(|r| freq.iter().enumerate().map(move |(j, f)| (pos[axis_of(j)][r] as f32 * f).sin_cos()))
        .map(|(s, c)| (c, s))
        .unzip()
}

impl Target {
    /// Whether the encoder lays its three-axis positions out as Qwen2.5-VL does (sections in order) and not as
    /// Qwen3-VL (interleaved).
    pub fn sectioned_positions(self) -> bool {
        matches!(self, Target::QwenImage | Target::QwenImageEdit)
    }

    /// The three-axis rotary angles of `pictures` in `seq` rows, as this target's encoder reads them.
    pub fn picture_rotary(self, pictures: &[Picture], seq: usize, hd: usize) -> (Vec<f32>, Vec<f32>) {
        let pos = mrope_positions(pictures, seq);
        if self.sectioned_positions() {
            rotary_mrope_sectioned(&pos, hd, self.rope_theta(), MROPE_SECTIONS_QWEN2)
        } else {
            rotary_mrope(&pos, hd, self.rope_theta(), MROPE_SECTIONS)
        }
    }
}

/// The adaLN tags of MiniMax-H3's tokens: 0 over a vision block and the tokens flanking it, 1 elsewhere.
pub fn token_tags(seq: usize, pictures: &[Picture]) -> Vec<u8> {
    let mut tags = vec![1u8; seq];
    for p in pictures {
        let (from, to) = (p.index.saturating_sub(1), (p.index + p.size() + 1).min(seq));
        tags[from..to].fill(0);
    }
    tags
}

/// T5's bucket of the offset `key - query`: 32 buckets, both directions, out to 128.
pub fn relative_bucket(offset: isize) -> usize {
    let side = if offset > 0 { 16 } else { 0 };
    let n = offset.unsigned_abs();
    let within = if n < 8 {
        n
    } else {
        (8 + ((n as f32 / 8.0).ln() / 16f32.ln() * 8.0) as usize).min(15)
    };
    side + within
}

/// A block's relative position bias over `n` tokens, from its `[32][heads]` table:
/// `[heads][2n - 1]`, offset `key - query + n - 1`.
pub fn relative_bias(table: &[f32], heads: usize, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(heads * (2 * n - 1));
    for head in 0..heads {
        out.extend((0..2 * n - 1).map(|i| table[relative_bucket(i as isize - (n as isize - 1)) * heads + head]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_buckets_are_exact_near_and_logarithmic_far() {
        assert_eq!([0, -1, -7, -8, -11, -12, -127, -4000].map(relative_bucket), [0, 1, 7, 8, 8, 9, 15, 15]);
        assert_eq!([1, 8, 4000].map(relative_bucket), [17, 24, 31]);
    }

    #[test]
    fn rows_take_each_layer_side_by_side_and_pad_with_zero() {
        let p = Prompt { ids: vec![5, 6, 7], real: 3, from: 1, rows: 3, weights: None, start: 0 };
        let taps = [vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        assert_eq!(arrange(&p, &taps, 1), [2.0, 5.0, 3.0, 6.0, 0.0, 0.0]);
    }
}
