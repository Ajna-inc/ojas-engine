//! MiniMax-H3's video-and-audio transformer: its host side (the packed sequence, rotary
//! tables, noise levels and modulations) and a CPU reference of the whole forward pass. The
//! device pass is `ojas_cuda::minimax`; the reference implementation's `minimax/model.py` is what both follow.
//!
//! One sequence holds `[text | keyframes | references | audio | video]`. A video latent is
//! `[24][frames][height][width]` with 2x2 pixels a token; an audio latent is
//! `[32][2][tokens]`, its rows one stereo channel after the other.

use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;

use crate::convrot::{shape, Matrix};
use crate::ltx::ops::rms_row;

pub const HEAD: usize = 128;
pub const VIDEO_CHANNELS: usize = 24;
pub const AUDIO_CHANNELS: usize = 32;
/// Numbers in one video token.
pub const VIDEO_TOKEN: usize = VIDEO_CHANNELS * 4;
/// Of every norm in the model.
pub const EPS: f32 = 1e-5;
/// Pixel frames of each latent frame, repeating.
const FRAMES_PER_TOKEN: [usize; 5] = [1, 4, 4, 4, 4];
/// Positions along time per pixel frame (an audio token is one).
const FRAME_RESCALE: f64 = 5.0 / 3.0;
/// Noise levels conditioning rows are labelled with, at least.
pub const VISUAL_COND_TIMESTEP: f32 = 0.999;
pub const AUDIO_COND_TIMESTEP: f32 = 1.0;

/// The sizes, read from the file.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub refiners: usize,
    /// Inner width of the gated feed-forwards.
    pub hidden: usize,
    /// Width of the text encoder's hidden states.
    pub text: usize,
    /// Width of the table the modulations are computed from.
    pub basis: usize,
    /// Whether the file has an audio stream; the image checkpoints have none.
    pub audio: bool,
    /// Output heads stacked in `final_layer.video_out` (one for the video checkpoints; six for the image one):
    /// the first is a whole head, each later one an offset from it, see [`merge_heads`].
    pub pdd_steps: usize,
}

impl Config {
    pub fn read(g: &Gguf) -> Result<Config> {
        let (text, dim) = shape(g, "condition_proj")?;
        let layers = (0..).take_while(|i| g.tensors.contains_key(&format!("blocks.{i}.attn.qkv_proj.weight"))).count();
        let refiners = (0..).take_while(|i| g.tensors.contains_key(&format!("token_refiner.blocks.{i}.attn.qkv_proj.weight"))).count();
        ensure!(layers > 0 && g.tensors.contains_key("adaln_t_table"), "not a pruned MiniMax-H3 transformer (one with adaln_t_table)");
        let (_, three) = shape(g, "blocks.0.attn.qkv_proj")?;
        let (_, gate_up) = shape(g, "blocks.0.mlp.fc1")?;
        let (basis, _) = shape(g, "final_layer.adaln_proj.linear")?;
        let audio = g.tensors.contains_key("audio_patch_proj.weight");
        let (_, out) = shape(g, "final_layer.video_out")?;
        ensure!(out % VIDEO_TOKEN == 0 && out > 0, "final_layer.video_out has {out} rows, not a multiple of {VIDEO_TOKEN}");
        let pdd_steps = out / VIDEO_TOKEN;
        // the heads are stacked in a checkpoint that declares them in its config; a stack is only read where the reference implementation's
        // reference is (the image model, which has no audio stream)
        ensure!(pdd_steps == 1 || !audio, "stacked output heads on a model with an audio stream are not supported");
        ensure!(!audio || g.tensors.contains_key("final_layer.audio_out.weight"), "an audio stream without final_layer.audio_out");
        Ok(Config { dim, heads: three / 3 / HEAD, layers, refiners, hidden: gate_up / 2, text, basis, audio, pdd_steps })
    }

    /// Width of the attention's queries, over all heads.
    pub fn inner(&self) -> usize {
        self.heads * HEAD
    }
}

/// A picture, clip or soundtrack anchored at a frame of the target.
#[derive(Clone, Copy, Default)]
pub struct Keyframe {
    pub frame: usize,
    /// latent frames of video, at the target's size
    pub video: Option<usize>,
    /// latent tokens of audio
    pub audio: Option<usize>,
}

/// A reference packed ahead of the targets.
#[derive(Clone, Copy)]
pub enum Reference {
    Image { height: usize, width: usize },
    Audio { tokens: usize },
    Video { frames: usize, height: usize, width: usize, audio: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    /// Keyframe and reference pictures.
    CondVideo,
    CondAudio,
    Audio,
    Video,
}

impl Kind {
    /// The modality a row is modulated as.
    fn tag(self) -> usize {
        match self {
            Kind::Text => 1,
            Kind::CondVideo | Kind::Video => 0,
            Kind::Audio | Kind::CondAudio => 2,
        }
    }
}

/// The packed sequence of one shape and conditioning.
pub struct Layout {
    /// `(first row, rows, kind)`, covering every row in order.
    pub segments: Vec<(usize, usize, Kind)>,
    /// (time, height, width) of every row.
    pub positions: Vec<[f64; 3]>,
}

/// Coordinates of one axis of `dim` latent pixels, two a token, normalised by the area.
fn axis(dim: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / 2;
    (0..n).map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0).collect()
}

fn frame_grid(height: usize, width: usize) -> Vec<(f64, f64)> {
    let area = ((height * width) as f64).sqrt();
    let w = axis(width, area);
    axis(height, area).iter().flat_map(|&y| w.iter().map(move |&x| (y, x))).collect()
}

/// The first and last column coordinate: where the two stereo channels sit.
fn sides(height: usize, width: usize) -> (f64, f64) {
    let w = axis(width, ((height * width) as f64).sqrt());
    (w[0], w[w.len() - 1])
}

fn video_span(frames: usize) -> f64 {
    (0..frames).map(|k| FRAME_RESCALE * FRAMES_PER_TOKEN[k % 5] as f64).sum()
}

fn video_positions(frames: usize, grid: &[(f64, f64)], at: f64, out: &mut Vec<[f64; 3]>) {
    let mut t = 0.0;
    for k in 0..frames {
        out.extend(grid.iter().map(|&(h, w)| [at + t, h, w]));
        t += FRAME_RESCALE * FRAMES_PER_TOKEN[k % 5] as f64;
    }
}

fn audio_positions(at: f64, tokens: usize, sides: (f64, f64), out: &mut Vec<[f64; 3]>) {
    for w in [sides.0, sides.1] {
        out.extend((0..tokens).map(|t| [at + t as f64, 0.0, w]));
    }
}

impl Layout {
    /// `height` and `width` are the latent's, even.
    pub fn new(text: usize, frames: usize, height: usize, width: usize, audio: usize, keyframes: &[Keyframe], references: &[Reference]) -> Layout {
        let (grid, target_sides) = (frame_grid(height, width), sides(height, width));
        let mut positions: Vec<[f64; 3]> = (0..text).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut segments = vec![(0, text, Kind::Text)];
        let close = |segments: &mut Vec<(usize, usize, Kind)>, positions: &Vec<[f64; 3]>, kind: Kind| {
            let (first, rows, _) = *segments.last().expect("text");
            let from = first + rows;
            if positions.len() > from {
                segments.push((from, positions.len() - from, kind));
            }
        };
        // the target timeline starts after the references'
        let span = |r: &Reference| match *r {
            Reference::Image { .. } => 1.0,
            Reference::Audio { tokens } => tokens as f64,
            Reference::Video { frames, audio, .. } => (audio as f64).max(video_span(frames)),
        };
        let start = text as f64 + references.iter().map(span).sum::<f64>();
        for k in keyframes {
            let at = start + FRAME_RESCALE * k.frame as f64;
            if let Some(n) = k.video {
                video_positions(n, &grid, at, &mut positions);
                close(&mut segments, &positions, Kind::CondVideo);
            }
            if let Some(n) = k.audio {
                audio_positions(at, n, target_sides, &mut positions);
                close(&mut segments, &positions, Kind::CondAudio);
            }
        }
        let mut cursor = text as f64;
        for r in references {
            match *r {
                Reference::Image { height, width } => {
                    positions.extend(frame_grid(height, width).iter().map(|&(h, w)| [cursor, h, w]));
                    close(&mut segments, &positions, Kind::CondVideo);
                }
                Reference::Audio { tokens } => {
                    audio_positions(cursor, tokens, target_sides, &mut positions);
                    close(&mut segments, &positions, Kind::CondAudio);
                }
                Reference::Video { frames, height, width, audio } => {
                    audio_positions(cursor, audio, sides(height, width), &mut positions);
                    close(&mut segments, &positions, Kind::CondAudio);
                    video_positions(frames, &frame_grid(height, width), cursor, &mut positions);
                    close(&mut segments, &positions, Kind::CondVideo);
                }
            }
            cursor += span(r);
        }
        audio_positions(cursor, audio, target_sides, &mut positions);
        close(&mut segments, &positions, Kind::Audio);
        video_positions(frames, &grid, cursor, &mut positions);
        close(&mut segments, &positions, Kind::Video);
        Layout { segments, positions }
    }

    pub fn rows(&self) -> usize {
        self.positions.len()
    }

    /// Per-row `(cos, sin)`, each `[rows][48]`: of a head's 128 values the first 48 turn with
    /// the next 48, and the last 32 do not turn.
    pub fn rope(&self, inv_freq: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut cos = Vec::with_capacity(self.rows() * 3 * inv_freq.len());
        let mut sin = Vec::with_capacity(cos.capacity());
        for p in &self.positions {
            for &axis in p {
                for &f in inv_freq {
                    let angle = axis as f32 * f;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
        (cos, sin)
    }
}

/// The noise levels of a step: each row's modulation row.
pub struct Levels {
    /// The distinct timesteps (`1 - sigma`), ascending.
    pub times: Vec<f32>,
    /// `(first row, rows, modulation row)`: a modulation row is `3 * time index + modality`.
    pub runs: Vec<(usize, usize, usize)>,
    /// Index into `times` of the target video's and audio's.
    pub video: usize,
    pub audio: usize,
}

fn shift_sigma(sigma: f32, from: f32, to: f32) -> f32 {
    let base = sigma / (from + sigma * (1.0 - from));
    to * base / (1.0 + (to - 1.0) * base)
}

/// One denoising step's inputs: what the reference's `_forward` takes.
pub struct Step<'a> {
    /// `[24][frames][height][width]`.
    pub video: &'a [f32],
    pub shape: [usize; 3],
    /// `[32][2][audio_tokens]`, at the audio stream's own scale.
    pub audio: &'a [f32],
    pub audio_tokens: usize,
    /// The video noise level; the audio's follows from the two shifts.
    pub sigma: f32,
    pub shift_video: f32,
    pub shift_audio: f32,
    /// The refined text, `[tokens][dim]`: [`refine_text`] once per prompt.
    pub text: &'a [f32],
    /// Modality per text token (1 text, 0 picture pads); all text if `None`.
    pub text_tags: Option<&'a [u8]>,
    pub keyframes: &'a [Keyframe],
    pub references: &'a [Reference],
    /// Token rows of the conditioning pictures (`[rows][96]`) and sounds (`[rows][32]`) in
    /// sequence order, with their noise augmentation already mixed in.
    pub cond_video: &'a [f32],
    pub cond_audio: &'a [f32],
    /// The levels those were augmented to (the model's defaults are the constants here).
    pub visual_aug: f32,
    pub audio_aug: f32,
    /// The sampler's whole noise schedule, which a model with stacked output heads reads to know which grid
    /// intervals a step spans (the reference implementation's `sample_sigmas`); empty where the heads are not stacked.
    pub schedule: &'a [f32],
}

/// The grid the stacked heads were distilled on: `pdd_sigmas` of the file's `config`, decreasing from 1 to 0,
/// `steps + 1` values.
pub fn pdd_grid(g: &Gguf, steps: usize) -> Result<Vec<f32>> {
    let Some(ojas_formats::gguf::Meta::Str(config)) = g.meta.get("config") else { anyhow::bail!("the file's header has no config with pdd_sigmas") };
    let config: serde_json::Value = serde_json::from_str(config)?;
    let sigmas = config["transformer"]["pdd_sigmas"].as_array().context("the config has no transformer.pdd_sigmas")?;
    let grid: Vec<f32> = sigmas.iter().map(|v| v.as_f64().map(|v| v as f32).context("a pdd_sigmas entry that is no number")).collect::<Result<_>>()?;
    ensure!(grid.len() == steps + 1, "{} pdd_sigmas for {steps} stacked heads", grid.len());
    ensure!(grid.windows(2).all(|w| w[0] > w[1]), "pdd_sigmas do not decrease");
    Ok(grid)
}

fn nearest(grid: &[f32], sigma: f32) -> usize {
    let mut best = 0;
    for (k, &g) in grid.iter().enumerate() {
        if (g - sigma).abs() < (grid[best] - sigma).abs() {
            best = k;
        }
    }
    best
}

/// The intervals `start..stop` of the grid a step from `sigma` spans: the schedule's entry nearest `sigma` and the
/// next one, each moved to the grid's nearest point (the reference implementation's `FinalLayer.forward`).
pub fn pdd_span(grid: &[f32], schedule: &[f32], sigma: f32) -> Result<(usize, usize)> {
    ensure!(!schedule.is_empty(), "the stacked output heads need the sampler's sigma schedule");
    let n = grid.len() - 1;
    let i = schedule.iter().enumerate().fold(0, |b, (i, s)| if (s - sigma).abs() < (schedule[b] - sigma).abs() { i } else { b });
    let next = schedule[(i + 1).min(schedule.len() - 1)];
    let start = nearest(grid, sigma).min(n - 1);
    let stop = nearest(grid, next).max(start + 1);
    Ok((start, stop))
}

/// The head one step uses out of a stack of `n` (`weight` `[n * rows][k]`, `bias` `[n * rows]`): the first head plus the
/// mean, weighted by the grid's gaps, of the offsets the step spans (the first head itself is the offset of interval 0).
pub fn merge_heads(weight: &[f32], bias: &[f32], n: usize, grid: &[f32], (start, stop): (usize, usize)) -> (Vec<f32>, Vec<f32>) {
    let (rows, k) = (bias.len() / n, weight.len() / bias.len());
    let gaps: Vec<f32> = (start..stop).map(|j| grid[j] - grid[j + 1]).collect();
    let total: f32 = gaps.iter().sum();
    let mut w = weight[..rows * k].to_vec();
    let mut b = bias[..rows].to_vec();
    for j in start.max(1)..stop {
        let at = gaps[j - start] / total;
        w.iter_mut().zip(&weight[j * rows * k..(j + 1) * rows * k]).for_each(|(a, x)| *a += at * x);
        b.iter_mut().zip(&bias[j * rows..(j + 1) * rows]).for_each(|(a, x)| *a += at * x);
    }
    (w, b)
}

/// The output head of video, for a step: the single head, or the merge of a stack.
pub fn video_head(g: &mut Gguf, c: &Config, x: &Step) -> Result<Matrix> {
    let m = Matrix::load(g, "final_layer.video_out")?;
    if c.pdd_steps == 1 {
        return Ok(m);
    }
    let (n, k) = (m.n, m.k);
    let bias = m.bias.clone().unwrap_or_else(|| vec![0.0; n]);
    let grid = pdd_grid(g, c.pdd_steps)?;
    let span = pdd_span(&grid, x.schedule, x.sigma.max(1e-6))?;
    let (weight, bias) = merge_heads(&m.dense(), &bias, c.pdd_steps, &grid, span);
    Ok(Matrix { weights: crate::convrot::Weights::Float(weight), bias: Some(bias), n: n / c.pdd_steps, k })
}

pub fn levels(layout: &Layout, x: &Step) -> Levels {
    let sigma = x.sigma.max(1e-6);
    let video = 1.0 - sigma;
    let audio = 1.0 - shift_sigma(sigma, x.shift_video, x.shift_audio);
    let of = |kind: Kind| match kind {
        Kind::Text | Kind::Video => video,
        Kind::Audio => audio,
        Kind::CondVideo => video.max(x.visual_aug),
        Kind::CondAudio => audio.max(x.audio_aug),
    };
    let mut times: Vec<f32> = [video, audio].into_iter().chain(layout.segments.iter().map(|s| of(s.2))).collect();
    times.sort_by(f32::total_cmp);
    times.dedup();
    let index = |t: f32| times.iter().position(|&v| v == t).expect("listed");
    let mut runs = Vec::new();
    for &(first, rows, kind) in &layout.segments {
        let base = 3 * index(of(kind));
        match (kind, x.text_tags) {
            // the text's span holds picture pads, which are modulated as video
            (Kind::Text, Some(tags)) => {
                let mut start = 0;
                for i in 1..=rows {
                    if i == rows || tags[i] != tags[start] {
                        runs.push((first + start, i - start, base + usize::from(tags[start])));
                        start = i;
                    }
                }
            }
            _ => runs.push((first, rows, base + kind.tag())),
        }
    }
    let (video, audio) = (index(video), index(audio));
    Levels { times, runs, video, audio }
}

/// The curve form of the time embedding: `[times][basis]`, linearly between the table's rows.
pub fn time_basis(table: &[f32], basis: usize, times: &[f32]) -> Vec<f32> {
    let rows = table.len() / basis;
    times
        .iter()
        .flat_map(|&t| {
            let at = t.clamp(0.0, 1.0) * (rows - 1) as f32;
            let i = (at.floor() as usize).min(rows - 2);
            let part = at - i as f32;
            (0..basis).map(move |j| table[i * basis + j] + part * (table[(i + 1) * basis + j] - table[i * basis + j]))
        })
        .collect()
}

/// Check the sizes of a step's inputs against each other; returns the layout. `height` and
/// `width` must be even: pad the latent first ([`pad`]).
pub fn layout(c: &Config, x: &Step) -> Result<Layout> {
    let [t, h, w] = x.shape;
    ensure!(t * h * w > 0 && h % 2 == 0 && w % 2 == 0, "a video latent of {t}x{h}x{w}");
    ensure!(x.video.len() == VIDEO_CHANNELS * t * h * w, "the video latent has {} values", x.video.len());
    if c.audio {
        ensure!(x.audio_tokens > 0 && x.audio.len() == AUDIO_CHANNELS * 2 * x.audio_tokens, "the audio latent has {} values", x.audio.len());
    } else {
        ensure!(x.audio_tokens == 0 && x.audio.is_empty() && x.cond_audio.is_empty() && x.keyframes.iter().all(|k| k.audio.is_none()), "this model has no audio stream");
    }
    ensure!(!x.text.is_empty() && x.text.len() % c.dim == 0, "the refined text is not {} wide", c.dim);
    let words = x.text.len() / c.dim;
    ensure!(x.text_tags.is_none_or(|tags| tags.len() == words && tags.iter().all(|&t| t < 3)), "one tag in 0..3 per text token");
    let layout = Layout::new(words, t, h, w, x.audio_tokens, x.keyframes, x.references);
    let count = |kind: Kind| layout.segments.iter().filter(|s| s.2 == kind).map(|s| s.1).sum::<usize>();
    let (video, audio) = (count(Kind::CondVideo), count(Kind::CondAudio));
    ensure!(c.audio || audio == 0, "this model has no audio stream, and a reference holds sound");
    ensure!(x.cond_video.len() == video * VIDEO_TOKEN, "{video} conditioning picture rows, {} values", x.cond_video.len());
    ensure!(x.cond_audio.len() == audio * AUDIO_CHANNELS, "{audio} conditioning audio rows, {} values", x.cond_audio.len());
    Ok(layout)
}

/// A latent padded circularly to even height and width, as the model's patches need.
pub fn pad(video: &[f32], [t, h, w]: [usize; 3]) -> (Vec<f32>, [usize; 3]) {
    let (ph, pw) = (h + h % 2, w + w % 2);
    let mut out = Vec::with_capacity(video.len() / (h * w) * ph * pw);
    for plane in video.chunks_exact(h * w) {
        for y in 0..ph {
            let row = &plane[(y % h) * w..][..w];
            out.extend((0..pw).map(|x| row[x % w]));
        }
    }
    (out, [t, ph, pw])
}

/// Undo [`pad`] on a `[24][t][ph][pw]` result.
pub fn crop(video: &[f32], [_, ph, pw]: [usize; 3], [_, h, w]: [usize; 3]) -> Vec<f32> {
    video.chunks_exact(ph * pw).flat_map(|plane| (0..h).flat_map(move |y| plane[y * pw..][..w].iter().copied())).collect()
}

/// Every (index among the video tokens' numbers, index in the latent).
fn each([t, h, w]: [usize; 3], mut f: impl FnMut(usize, usize)) {
    let (th, tw) = (h / 2, w / 2);
    for c in 0..VIDEO_CHANNELS {
        for n in 0..t {
            for y in 0..h {
                for x in 0..w {
                    let row = (n * th + y / 2) * tw + x / 2;
                    f(row * VIDEO_TOKEN + c * 4 + (y % 2) * 2 + x % 2, ((c * t + n) * h + y) * w + x);
                }
            }
        }
    }
}

/// The video latent as `[tokens][96]`: a token's numbers ordered channel, row, column.
pub fn patchify(video: &[f32], shape: [usize; 3]) -> Vec<f32> {
    let mut out = vec![0.0; video.len()];
    each(shape, |token, latent| out[token] = video[latent]);
    out
}

pub fn unpatchify(tokens: &[f32], shape: [usize; 3]) -> Vec<f32> {
    let mut out = vec![0.0; tokens.len()];
    each(shape, |token, latent| out[latent] = tokens[token]);
    out
}

/// `[32][2][t]` as `[2 t][32]`, and back.
pub fn pack_audio(x: &[f32]) -> Vec<f32> {
    crate::qwen_image::tokens(x, AUDIO_CHANNELS)
}

pub fn unpack_audio(rows: &[f32]) -> Vec<f32> {
    crate::qwen_image::latent(rows, AUDIO_CHANNELS)
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

fn rms(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (r, o) in x.chunks_exact(weight.len()).zip(out.chunks_exact_mut(weight.len())) {
        rms_row(r, EPS, o);
        o.iter_mut().zip(weight).for_each(|(o, w)| *o *= w);
    }
    out
}

/// Turn the first `2 n` values of each head with their partners `n` further, `n` per row.
fn turn(x: &mut [f32], heads: usize, cos: &[f32], sin: &[f32], n: usize) {
    for (i, head) in x.chunks_exact_mut(HEAD).enumerate() {
        let at = i / heads * n;
        for p in 0..n {
            let (a, b) = (head[p], head[p + n]);
            head[p] = cos[at + p] * a - sin[at + p] * b;
            head[p + n] = sin[at + p] * a + cos[at + p] * b;
        }
    }
}

fn attention(q: &[f32], k: &[f32], v: &[f32], width: usize) -> Vec<f32> {
    let rows = q.len() / width;
    let mut out = vec![0.0f32; q.len()];
    for (row, o) in out.chunks_exact_mut(width).enumerate() {
        for h in 0..width / HEAD {
            let query = &q[row * width + h * HEAD..][..HEAD];
            let mut score: Vec<f32> = (0..rows).map(|j| query.iter().zip(&k[j * width + h * HEAD..][..HEAD]).map(|(a, b)| a * b).sum::<f32>() / (HEAD as f32).sqrt()).collect();
            let top = score.iter().fold(f32::MIN, |m, &s| m.max(s));
            let mut sum = 0.0;
            for s in &mut score {
                *s = (*s - top).exp();
                sum += *s;
            }
            for (j, s) in score.iter().enumerate() {
                for (a, b) in o[h * HEAD..][..HEAD].iter_mut().zip(&v[j * width + h * HEAD..][..HEAD]) {
                    *a += s / sum * b;
                }
            }
        }
    }
    out
}

/// Attention of one block over its (already normalised) input.
fn self_attention(g: &mut Gguf, p: &str, c: &Config, x: &[f32], rope: Option<&(Vec<f32>, Vec<f32>)>) -> Result<Vec<f32>> {
    let (inner, name) = (c.inner(), format!("{p}.attn.qkv_proj"));
    let mut q = Matrix::load_rows(g, &name, 0..inner)?.apply(x);
    let mut k = Matrix::load_rows(g, &name, inner..2 * inner)?.apply(x);
    let v = Matrix::load_rows(g, &name, 2 * inner..3 * inner)?.apply(x);
    q = rms(&q, &g.read_f32(&format!("{p}.attn.q_norm.weight"))?);
    k = rms(&k, &g.read_f32(&format!("{p}.attn.k_norm.weight"))?);
    if let Some((cos, sin)) = rope {
        let n = cos.len() / (x.len() / c.dim);
        turn(&mut q, c.heads, cos, sin, n);
        turn(&mut k, c.heads, cos, sin, n);
    }
    Ok(Matrix::load(g, &format!("{p}.attn.out_proj"))?.apply(&attention(&q, &k, &v, inner)))
}

fn feed_forward(g: &mut Gguf, p: &str, c: &Config, x: &[f32]) -> Result<Vec<f32>> {
    let name = format!("{p}.mlp.fc1");
    let mut gate = Matrix::load_rows(g, &name, 0..c.hidden)?.apply(x);
    let up = Matrix::load_rows(g, &name, c.hidden..2 * c.hidden)?.apply(x);
    silu(&mut gate);
    gate.iter_mut().zip(&up).for_each(|(a, b)| *a *= b);
    Ok(Matrix::load(g, &format!("{p}.mlp.fc2"))?.apply(&gate))
}

/// The text encoder's `[tokens][text width]` through the projection and the token refiner.
pub fn refine_text(g: &mut Gguf, states: &[f32]) -> Result<Vec<f32>> {
    let c = Config::read(g)?;
    ensure!(!states.is_empty() && states.len() % c.text == 0, "the text states are not {} wide", c.text);
    let mut x = Matrix::load(g, "condition_proj")?.apply(states);
    for i in 0..c.refiners {
        let p = format!("token_refiner.blocks.{i}");
        let n = rms(&x, &g.read_f32(&format!("{p}.norm1.weight"))?);
        let y = self_attention(g, &p, &c, &n, None)?;
        x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
        let n = rms(&x, &g.read_f32(&format!("{p}.norm2.weight"))?);
        let y = feed_forward(g, &p, &c, &n)?;
        x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
    }
    Ok(rms(&x, &g.read_f32("token_refiner.final_norm.weight")?))
}

/// The embedded rows of the sequence, `[rows][dim]`.
fn embed(g: &mut Gguf, c: &Config, layout: &Layout, x: &Step) -> Result<Vec<f32>> {
    let video = Matrix::load(g, "video_patch_proj")?;
    let audio = if c.audio { Some(Matrix::load(g, "audio_patch_proj")?) } else { None };
    let tokens = patchify(x.video, x.shape);
    let sound = pack_audio(x.audio);
    let (mut vat, mut aat) = (0, 0);
    let mut h = Vec::with_capacity(layout.rows() * c.dim);
    for &(_, rows, kind) in &layout.segments {
        match kind {
            Kind::Text => h.extend_from_slice(x.text),
            Kind::Video => h.extend(video.apply(&tokens)),
            Kind::Audio => h.extend(audio.as_ref().context("no audio stream")?.apply(&sound)),
            Kind::CondVideo => {
                h.extend(video.apply(&x.cond_video[vat * VIDEO_TOKEN..][..rows * VIDEO_TOKEN]));
                vat += rows;
            }
            Kind::CondAudio => {
                h.extend(audio.as_ref().context("no audio stream")?.apply(&x.cond_audio[aat * AUDIO_CHANNELS..][..rows * AUDIO_CHANNELS]));
                aat += rows;
            }
        }
    }
    Ok(h)
}

/// The velocities of the video and audio latents, on the CPU, one block loaded at a time.
pub fn reference(g: &mut Gguf, x: &Step) -> Result<(Vec<f32>, Vec<f32>)> {
    let c = Config::read(g)?;
    let layout = layout(&c, x)?;
    let d = c.dim;
    let levels = levels(&layout, x);
    let rope = layout.rope(&g.read_f32("rope.inv_freq")?);
    let basis = time_basis(&g.read_f32("adaln_t_table")?, c.basis, &levels.times);
    let mut h = embed(g, &c, &layout, x)?;

    for i in 0..c.layers {
        let p = format!("blocks.{i}");
        // [times * 3 modalities][6][dim]
        let m = Matrix::load(g, &format!("{p}.adaln_proj.linear"))?.apply(&basis);
        let part = |row: usize, i: usize| &m[(row * 6 + i) * d..][..d];
        let modulate = |n: &mut [f32], shift: usize| {
            for &(first, rows, row) in &levels.runs {
                let (sh, sc) = (part(row, shift), part(row, shift + 1));
                for r in n[first * d..(first + rows) * d].chunks_exact_mut(d) {
                    r.iter_mut().zip(sc).zip(sh).for_each(|((v, sc), sh)| *v = *v * (1.0 + sc) + sh);
                }
            }
        };
        let gate = |h: &mut [f32], y: &[f32], at: usize| {
            for &(first, rows, row) in &levels.runs {
                let g = part(row, at);
                for (r, y) in h[first * d..(first + rows) * d].chunks_exact_mut(d).zip(y[first * d..].chunks_exact(d)) {
                    r.iter_mut().zip(y).zip(g).for_each(|((r, y), g)| *r += y * g);
                }
            }
        };
        let mut n = rms(&h, &g.read_f32(&format!("{p}.norm1.weight"))?);
        modulate(&mut n, 0);
        let y = self_attention(g, &p, &c, &n, Some(&rope))?;
        gate(&mut h, &y, 2);
        let mut n = rms(&h, &g.read_f32(&format!("{p}.norm2.weight"))?);
        modulate(&mut n, 3);
        let y = feed_forward(g, &p, &c, &n)?;
        gate(&mut h, &y, 5);
    }

    // [times][shift, scale][dim]
    let m = Matrix::load(g, "final_layer.adaln_proj.linear")?.apply(&basis);
    let norm = g.read_f32("final_layer.norm.weight")?;
    let head = |kind: Kind, time: usize, matrix: Matrix| -> Result<Vec<f32>> {
        let &(first, rows, _) = layout.segments.iter().find(|s| s.2 == kind).expect("both targets are present");
        let mut n = rms(&h[first * d..(first + rows) * d], &norm);
        for r in n.chunks_exact_mut(d) {
            let (sh, sc) = m[time * 2 * d..][..2 * d].split_at(d);
            r.iter_mut().zip(sc).zip(sh).for_each(|((v, sc), sh)| *v = *v * (1.0 + sc) + sh);
        }
        // the model predicts the direction towards the data; the velocity is its opposite
        Ok(matrix.apply(&n).iter().map(|v| -v).collect())
    };
    let video = head(Kind::Video, levels.video, video_head(g, &c, x)?)?;
    let audio = if c.audio { head(Kind::Audio, levels.audio, Matrix::load(g, "final_layer.audio_out")?)? } else { Vec::new() };
    Ok((unpatchify(&video, x.shape), unpack_audio(&audio)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sequence_of_a_five_second_clip() {
        // 1344x768, 124 frames: 37 latent frames, 207 audio tokens
        let l = Layout::new(100, 37, 48, 84, 207, &[], &[]);
        assert_eq!(l.segments, vec![(0, 100, Kind::Text), (100, 414, Kind::Audio), (514, 37 * 24 * 42, Kind::Video)]);
        assert_eq!(l.rows(), 100 + 414 + 37296);
        assert_eq!((l.positions[100][0], l.positions[307][0], l.positions[514][0]), (100.0, 100.0, 100.0));
    }

    #[test]
    fn tokens_go_back_to_the_latent() {
        let x: Vec<f32> = (0..VIDEO_CHANNELS * 2 * 3 * 5).map(|i| i as f32).collect();
        let (padded, shape) = pad(&x, [2, 3, 5]);
        assert_eq!((shape, padded[5], padded[3 * 6]), ([2, 4, 6], x[0], x[0]));
        assert_eq!(unpatchify(&patchify(&padded, shape), shape), padded);
        assert_eq!(crop(&padded, shape, [2, 3, 5]), x);
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        (num / b.iter().map(|y| y * y).sum::<f32>()).sqrt()
    }

    /// The CPU pass against the reference implementation's, on a tiny model with random weights: the directory
    /// `scripts/minimax_h3_reference.py` writes, as `OJAS_MINIMAX_REF`.
    #[test]
    fn reference_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_REF") else { return };
        let mut g = Gguf::open_safetensors(&format!("{dir}/weights.safetensors"), "").unwrap();
        let st = ojas_formats::safetensors::SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in ["t2va", "fl2va"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let opt = |n: &str| st.f32(&format!("{case}.{n}")).unwrap_or_default();
            let video = get("video");
            let s = st.shape(&format!("{case}.video")).unwrap().to_vec();
            let (audio, states) = (get("audio"), get("states"));
            let text = refine_text(&mut g, &states).unwrap();
            let refined = rel_l2(&text, &get("text"));
            let tags: Option<Vec<u8>> = st.f32(&format!("{case}.tags")).ok().map(|t| t.iter().map(|&v| v as u8).collect());
            let (cond_video, cond_audio) = (opt("cond_video"), opt("cond_audio"));
            // as the script builds them: a first and a last picture, and a sound at the start
            let keyframes = if case == "fl2va" { vec![Keyframe { frame: 0, video: Some(1), audio: Some(5) }, Keyframe { frame: 16, video: Some(1), audio: None }] } else { vec![] };
            let step = Step {
                video: &video,
                shape: [s[1], s[2], s[3]],
                audio: &audio,
                audio_tokens: audio.len() / (2 * AUDIO_CHANNELS),
                sigma: get("sigma")[0],
                shift_video: 12.0,
                shift_audio: 3.0,
                text: &text,
                text_tags: tags.as_deref(),
                keyframes: &keyframes,
                references: &[],
                cond_video: &cond_video,
                cond_audio: &cond_audio,
                visual_aug: VISUAL_COND_TIMESTEP,
                audio_aug: AUDIO_COND_TIMESTEP,
                schedule: &[],
            };
            let (v, a) = reference(&mut g, &step).unwrap();
            let (ev, ea) = (rel_l2(&v, &get("out_video")), rel_l2(&a, &get("out_audio")));
            eprintln!("{case}: rel-L2 text {refined:.6}, video {ev:.6}, audio {ea:.6}");
            // with int8 weights the reference implementation moves this much against itself for inputs moved by
            // 3e-7; a `float` dump agrees to 1e-6
            assert!(refined < 2e-3 && ev < 2e-2 && ea < 2e-2, "{case}");
        }
    }

    #[test]
    fn stacked_heads_take_the_first_plus_the_weighted_offsets() {
        // three heads of two rows over one input: head 0 is whole, 1 and 2 are offsets from it
        let (w, b) = ([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0], [0.5, 0.6, 1.0, 2.0, 10.0, 20.0]);
        let grid = [1.0, 0.75, 0.25, 0.0];
        // one interval: the first head, plus that interval's offset in full
        assert_eq!(merge_heads(&w, &b, 3, &grid, (1, 2)), (vec![11.0, 22.0, 33.0, 44.0], vec![1.5, 2.6]));
        // intervals 0 and 1 (gaps .25 and .5): the first head is the offset of interval 0, the other has weight 2/3
        let (m, mb) = merge_heads(&w, &b, 3, &grid, (0, 2));
        assert!((m[0] - (1.0 + 20.0 / 3.0)).abs() < 1e-5 && (mb[1] - (0.6 + 4.0 / 3.0)).abs() < 1e-5);
        // the span: the schedule entry nearest the step's sigma and the one after it, moved to the grid
        assert_eq!(pdd_span(&grid, &[1.0, 0.25, 0.0], 1.0).unwrap(), (0, 2));
        assert_eq!(pdd_span(&grid, &[1.0, 0.25, 0.0], 0.25).unwrap(), (2, 3));
        assert_eq!(pdd_span(&grid, &[1.0, 0.75, 0.25, 0.0], 0.0).unwrap(), (2, 3));
    }

    /// The image checkpoint's pass against the reference implementation's `MiniMaxH3ImageModel` (`scripts/minimax_h3_image_reference.py`,
    /// as `OJAS_MINIMAX_IMAGE_REF`): six stacked heads, no audio stream, a reference picture.
    #[test]
    fn image_reference_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_IMAGE_REF") else { return };
        let mut g = Gguf::open_safetensors(&format!("{dir}/weights.safetensors"), "").unwrap();
        let st = ojas_formats::safetensors::SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        let c = Config::read(&g).unwrap();
        assert!(!c.audio && c.pdd_steps == 6);
        for case in ["interval2", "first", "last", "coarse", "coarse_mid", "ref"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let opt = |n: &str| st.f32(&format!("{case}.{n}")).unwrap_or_default();
            let video = get("video");
            let s = st.shape(&format!("{case}.video")).unwrap().to_vec();
            let text = refine_text(&mut g, &get("states")).unwrap();
            let refined = rel_l2(&text, &get("text"));
            let (cond_video, schedule) = (opt("cond_video"), get("schedule"));
            let references = if case == "ref" { vec![Reference::Image { height: 6, width: 8 }] } else { vec![] };
            let step = Step {
                video: &video,
                shape: [s[1], s[2], s[3]],
                audio: &[],
                audio_tokens: 0,
                sigma: get("sigma")[0],
                shift_video: 1.0,
                shift_audio: 1.0,
                text: &text,
                text_tags: None,
                keyframes: &[],
                references: &references,
                cond_video: &cond_video,
                cond_audio: &[],
                visual_aug: VISUAL_COND_TIMESTEP,
                audio_aug: AUDIO_COND_TIMESTEP,
                schedule: &schedule,
            };
            let (v, a) = reference(&mut g, &step).unwrap();
            let ev = rel_l2(&v, &get("out_video"));
            eprintln!("{case}: rel-L2 text {refined:.6}, video {ev:.6}");
            assert!(a.is_empty() && refined < 2e-3 && ev < 2e-2, "{case}");
        }
    }
}
