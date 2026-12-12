//! Qwen-Image 2.1's transformer: its host side (the order of text, reference pictures and the
//! target picture in one sequence, which rows each row attends to, and the rotary tables) and a
//! CPU reference of the whole forward pass. The device pass is `ojas_cuda::qwen_image`;
//! The reference implementation's `qwen_image21/model.py` is what both follow.
//!
//! Latents are `[channels][height][width]`, one token a latent pixel.

use anyhow::{ensure, Result};
use ojas_formats::gguf::Gguf;

use crate::convrot::{shape, Matrix};
use crate::ltx::embed::timestep_embedding;
use crate::ltx::ops::rms_row;

/// Width of an attention head.
pub const HEAD: usize = 128;
/// Rotary axes (position, row, column): how many of a head's values each turns.
const AXES: [usize; 3] = [16, 56, 56];
const THETA: f64 = 10_000.0;
/// Of every norm in the model.
pub const EPS: f32 = 1e-6;
/// Width of the embedded noise level.
pub const TIME: usize = 256;

/// The sizes, read from the file.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    /// Latent channels.
    pub channels: usize,
    /// Width of the text encoder's hidden states.
    pub text: usize,
    /// Inner width of the gated feed-forward.
    pub hidden: usize,
}

impl Config {
    pub fn read(g: &Gguf) -> Result<Config> {
        let (channels, dim) = shape(g, "img_in")?;
        let (text, _) = shape(g, "txt_in.in_layer")?;
        let layers = (0..).take_while(|i| g.tensors.contains_key(&format!("transformer_blocks.{i}.attn.to_q.weight"))).count();
        ensure!(layers > 0 && dim % HEAD == 0, "not a Qwen-Image 2.1 transformer");
        let (_, gate_up) = shape(g, "transformer_blocks.0.img_mlp.gate_up")?;
        Ok(Config { dim, heads: dim / HEAD, layers, channels, text, hidden: gate_up / 2 })
    }
}

/// A reference picture's latent.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
}

/// One denoising step's inputs.
pub struct Step<'a> {
    pub target: Picture<'a>,
    /// Noise level in `[0, 1]`.
    pub sigma: f32,
    /// `[tokens][text width]`.
    pub context: &'a [f32],
    /// Pictures spliced into the text, and how many text tokens stand before each.
    pub references: &'a [Picture<'a>],
    pub slots: &'a [usize],
}

/// Where a run of the sequence comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    /// These rows of the projected text.
    Text(usize, usize),
    /// A picture's tokens: a reference's index, or the number of references for the target.
    Picture(usize),
}

pub struct Sequence {
    /// The runs in order, each with its first row, row count and whether its rows see only
    /// themselves and what came before (text); a picture's rows see all of their own picture.
    pub parts: Vec<(Part, usize, usize)>,
    /// (position, row, column) of every row.
    pub positions: Vec<[f32; 3]>,
    pub rows: usize,
    /// Rows before the target picture: the ones modulated from noise level zero.
    pub prefix: usize,
}

impl Sequence {
    /// `pictures` are `(height, width)`, the target last.
    pub fn new(text: usize, pictures: &[(usize, usize)], slots: &[usize]) -> Result<Sequence> {
        ensure!(!pictures.is_empty(), "no target picture");
        let references = pictures.len() - 1;
        // a reference without a slot goes after the text
        let slots: Vec<usize> = slots.iter().copied().chain(std::iter::repeat(text)).take(references).collect();
        ensure!(slots.windows(2).all(|w| w[0] <= w[1]) && slots.iter().all(|&s| s <= text), "slots {slots:?} for {text} text tokens");
        let target = *pictures.last().expect("checked");
        let (mut parts, mut positions, mut at) = (Vec::new(), Vec::new(), 0usize);
        let mut start = 0;
        for (i, &(h, w)) in pictures.iter().enumerate() {
            let end = slots.get(i).copied().unwrap_or(text);
            if end > start {
                parts.push((Part::Text(start, end), positions.len(), end - start));
                positions.extend((at..at + end - start).map(|p| [p as f32; 3]));
                at += end - start;
            }
            start = end;
            parts.push((Part::Picture(i), positions.len(), h * w));
            // half a token where a reference's grid has the other parity, so it centres on the target
            let centre = |n: usize, t: usize| -(((n - n / 2) as f32)) + 0.5 * ((n % 2) as f32 - (t % 2) as f32);
            let (top, left) = (centre(h, target.0), centre(w, target.1));
            positions.extend((0..h * w).map(|j| [at as f32, (j / w) as f32 + top, (j % w) as f32 + left]));
            at += h.max(w);
        }
        let rows = positions.len();
        Ok(Sequence { parts, positions, rows, prefix: rows - target.0 * target.1 })
    }

    /// The keys each row attends to, as `(first, past the last)`.
    pub fn spans(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(self.rows);
        for &(part, first, n) in &self.parts {
            match part {
                Part::Text(..) => out.extend((first..first + n).map(|i| (0, i as u32 + 1))),
                Part::Picture(_) => out.extend((0..n).map(|_| (0, (first + n) as u32))),
            }
        }
        out
    }

    /// Per-row `(cos, sin)`, each `[rows][64]`: a head's values turn in adjacent pairs, the
    /// same for every head.
    pub fn rope(&self) -> (Vec<f32>, Vec<f32>) {
        let half = HEAD / 2;
        let (mut cos, mut sin) = (vec![0.0f32; self.rows * half], vec![0.0f32; self.rows * half]);
        for (row, position) in self.positions.iter().enumerate() {
            let mut at = row * half;
            for (&dim, &p) in AXES.iter().zip(position) {
                for i in 0..dim / 2 {
                    let angle = f64::from(p) / THETA.powf((2 * i) as f64 / dim as f64);
                    (cos[at], sin[at]) = (angle.cos() as f32, angle.sin() as f32);
                    at += 1;
                }
            }
        }
        (cos, sin)
    }
}

/// `[channels][height][width]` as `[height * width][channels]`.
pub fn tokens(latent: &[f32], channels: usize) -> Vec<f32> {
    let n = latent.len() / channels;
    (0..n * channels).map(|i| latent[(i % channels) * n + i / channels]).collect()
}

/// The inverse of [`tokens`].
pub fn latent(tokens: &[f32], channels: usize) -> Vec<f32> {
    let n = tokens.len() / channels;
    (0..n * channels).map(|i| tokens[(i % n) * channels + i / n]).collect()
}

/// Check the sizes of a step's inputs against each other.
pub fn check(c: &Config, x: &Step) -> Result<()> {
    for p in x.references.iter().chain([&x.target]) {
        ensure!(p.height * p.width > 0 && p.latent.len() == c.channels * p.height * p.width, "a latent of {} values is not {}x{}x{}", p.latent.len(), c.channels, p.height, p.width);
    }
    ensure!(!x.context.is_empty() && x.context.len() % c.text == 0, "the context is not {} wide", c.text);
    Ok(())
}

pub fn sequence(c: &Config, x: &Step) -> Result<Sequence> {
    let sizes: Vec<(usize, usize)> = x.references.iter().chain([&x.target]).map(|p| (p.height, p.width)).collect();
    Sequence::new(x.context.len() / c.text, &sizes, x.slots)
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

fn layer_norm_scaled(x: &[f32], d: usize, scale_of: impl Fn(usize) -> Vec<f32>) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (row, (r, o)) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)).enumerate() {
        let mean = r.iter().sum::<f32>() / d as f32;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + EPS).sqrt();
        let scale = scale_of(row);
        for ((o, v), s) in o.iter_mut().zip(r).zip(&scale) {
            *o = (v - mean) * inv * (1.0 + s);
        }
    }
    out
}

/// RMSNorm over each head with `weight`, then the rotation of adjacent pairs.
fn norm_and_turn(x: &mut [f32], weight: &[f32], heads: usize, cos: &[f32], sin: &[f32]) {
    let half = HEAD / 2;
    let mut normed = vec![0.0; HEAD];
    for (i, head) in x.chunks_exact_mut(HEAD).enumerate() {
        rms_row(head, EPS, &mut normed);
        for ((h, v), w) in head.iter_mut().zip(&normed).zip(weight) {
            *h = v * w;
        }
        let at = i / heads * half;
        for p in 0..half {
            let (a, b) = (head[2 * p], head[2 * p + 1]);
            head[2 * p] = cos[at + p] * a - sin[at + p] * b;
            head[2 * p + 1] = sin[at + p] * a + cos[at + p] * b;
        }
    }
}

/// Softmax attention of each row's heads over the keys of its span.
fn attention(q: &[f32], k: &[f32], v: &[f32], heads: usize, spans: &[(u32, u32)]) -> Vec<f32> {
    let width = heads * HEAD;
    let mut out = vec![0.0f32; q.len()];
    for (row, o) in out.chunks_exact_mut(width).enumerate() {
        let (lo, hi) = (spans[row].0 as usize, spans[row].1 as usize);
        for h in 0..heads {
            let query = &q[row * width + h * HEAD..][..HEAD];
            let mut score: Vec<f32> = (lo..hi).map(|j| query.iter().zip(&k[j * width + h * HEAD..][..HEAD]).map(|(a, b)| a * b).sum::<f32>() / (HEAD as f32).sqrt()).collect();
            let top = score.iter().fold(f32::MIN, |m, &s| m.max(s));
            let mut sum = 0.0;
            for s in &mut score {
                *s = (*s - top).exp();
                sum += *s;
            }
            for (j, s) in (lo..hi).zip(&score) {
                for (a, b) in o[h * HEAD..][..HEAD].iter_mut().zip(&v[j * width + h * HEAD..][..HEAD]) {
                    *a += s / sum * b;
                }
            }
        }
    }
    out
}

/// The velocity of the target latent, on the CPU, one block loaded at a time.
pub fn reference(g: &mut Gguf, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(g)?;
    check(&c, x)?;
    let d = c.dim;
    let seq = sequence(&c, x)?;
    let spans = seq.spans();
    let (cos, sin) = seq.rope();

    let norm: Vec<f32> = g.read_f32("txt_in.text_norm.weight")?.iter().map(|w| w + 1.0).collect();
    let mut context = vec![0.0; x.context.len()];
    for (r, o) in x.context.chunks_exact(c.text).zip(context.chunks_exact_mut(c.text)) {
        rms_row(r, EPS, o);
        o.iter_mut().zip(&norm).for_each(|(o, w)| *o *= w);
    }
    let mut text = Matrix::load(g, "txt_in.in_layer")?.apply(&context);
    text.iter_mut().for_each(|v| *v = crate::ltx::ops::gelu_tanh(*v));
    let text = Matrix::load(g, "txt_in.out_layer")?.apply(&text);

    let img_in = Matrix::load(g, "img_in")?;
    let pictures: Vec<&Picture> = x.references.iter().chain([&x.target]).collect();
    let mut h = Vec::with_capacity(seq.rows * d);
    for &(part, _, _) in &seq.parts {
        match part {
            Part::Text(a, b) => h.extend_from_slice(&text[a * d..b * d]),
            Part::Picture(i) => h.extend(img_in.apply(&tokens(pictures[i].latent, c.channels))),
        }
    }

    // row 0 is the noise level, row 1 the zero the text and references are modulated from
    let levels = [timestep_embedding(x.sigma * 1000.0, TIME), timestep_embedding(0.0, TIME)].concat();
    let mut temb = Matrix::load(g, "time_text_embed.timestep_embedder.linear_1")?.apply(&levels);
    silu(&mut temb);
    let temb = Matrix::load(g, "time_text_embed.timestep_embedder.linear_2")?.apply(&temb);
    let mut condition = temb.clone();
    silu(&mut condition);
    let mut m = Matrix::load(g, "modulation.1")?.apply(&condition);
    for row in m.chunks_exact_mut(4 * d) {
        for part in [1, 3] {
            row[part * d..(part + 1) * d].iter_mut().for_each(|v| *v = v.tanh());
        }
    }
    let prefix = seq.prefix;
    let of = |part: usize, row: usize| {
        let level = usize::from(row < prefix);
        m[level * 4 * d + part * d..][..d].to_vec()
    };
    let gated = |h: &mut [f32], y: &[f32], part: usize| {
        for (row, (h, y)) in h.chunks_exact_mut(d).zip(y.chunks_exact(d)).enumerate() {
            h.iter_mut().zip(y).zip(of(part, row)).for_each(|((h, y), g)| *h += y * g);
        }
    };

    for i in 0..c.layers {
        let p = format!("transformer_blocks.{i}");
        let n = layer_norm_scaled(&h, d, |row| of(0, row));
        let mut q = Matrix::load(g, &format!("{p}.attn.to_q"))?.apply(&n);
        let mut k = Matrix::load(g, &format!("{p}.attn.to_k"))?.apply(&n);
        let v = Matrix::load(g, &format!("{p}.attn.to_v"))?.apply(&n);
        norm_and_turn(&mut q, &g.read_f32(&format!("{p}.attn.norm_q.weight"))?, c.heads, &cos, &sin);
        norm_and_turn(&mut k, &g.read_f32(&format!("{p}.attn.norm_k.weight"))?, c.heads, &cos, &sin);
        let y = Matrix::load(g, &format!("{p}.attn.to_out.0"))?.apply(&attention(&q, &k, &v, c.heads, &spans));
        gated(&mut h, &y, 1);

        let n = layer_norm_scaled(&h, d, |row| of(2, row));
        let gate_up = format!("{p}.img_mlp.gate_up");
        let mut gate = Matrix::load_rows(g, &gate_up, 0..c.hidden)?.apply(&n);
        let up = Matrix::load_rows(g, &gate_up, c.hidden..2 * c.hidden)?.apply(&n);
        silu(&mut gate);
        gate.iter_mut().zip(&up).for_each(|(a, b)| *a *= b);
        let y = Matrix::load(g, &format!("{p}.img_mlp.out"))?.apply(&gate);
        gated(&mut h, &y, 3);
    }

    let scale = Matrix::load(g, "norm_out.linear")?.apply(&condition[..d]);
    let normed = layer_norm_scaled(&h[prefix * d..], d, |_| scale.clone());
    Ok(latent(&Matrix::load(g, "proj_out")?.apply(&normed), c.channels))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reference_picture_is_spliced_into_the_text() {
        let s = Sequence::new(5, &[(2, 3), (4, 4)], &[2]).unwrap();
        assert_eq!(s.parts, vec![(Part::Text(0, 2), 0, 2), (Part::Picture(0), 2, 6), (Part::Text(2, 5), 8, 3), (Part::Picture(1), 11, 16)]);
        assert_eq!((s.rows, s.prefix), (27, 11));
        // text sees up to itself, a picture all of itself and before
        let spans = s.spans();
        assert_eq!((spans[1], spans[2], spans[7], spans[8], spans[11], spans[26]), ((0, 2), (0, 8), (0, 8), (0, 9), (0, 27), (0, 27)));
        // the text goes on after the picture's longer side; the target is centred
        assert_eq!((s.positions[8], s.positions[11]), ([5.0; 3], [8.0, -2.0, -2.0]));
    }

    #[test]
    fn tokens_go_back_to_the_latent() {
        let x: Vec<f32> = (0..3 * 4).map(|i| i as f32).collect();
        assert_eq!(tokens(&x, 3)[..3], [0.0, 4.0, 8.0]);
        assert_eq!(latent(&tokens(&x, 3), 3), x);
    }

    /// The CPU pass against the reference implementation's, on a tiny model with random weights: the directory
    /// `scripts/qwen_image21_reference.py` writes, as `OJAS_QWEN_IMAGE_REF`.
    #[test]
    fn reference_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_QWEN_IMAGE_REF") else { return };
        let mut g = Gguf::open_safetensors(&format!("{dir}/weights.safetensors"), "").unwrap();
        let st = ojas_formats::safetensors::SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in ["t2i", "edit"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let picture = |n: &str| {
                let s = st.shape(&format!("{case}.{n}")).unwrap();
                (get(n), s[1], s[2])
            };
            let (x, h, w) = picture("x");
            let refs: Vec<_> = (0..).map(|i| format!("ref{i}")).take_while(|n| st.shape(&format!("{case}.{n}")).is_ok()).map(|n| picture(&n)).collect();
            let references: Vec<Picture> = refs.iter().map(|(l, h, w)| Picture { latent: l, height: *h, width: *w }).collect();
            let slots: Vec<usize> = if references.is_empty() { vec![] } else { get("slots").iter().map(|&v| v as usize).collect() };
            let context = get("context");
            let step = Step { target: Picture { latent: &x, height: h, width: w }, sigma: get("sigma")[0], context: &context, references: &references, slots: &slots };
            let (ours, theirs) = (reference(&mut g, &step).unwrap(), get("out"));
            let num: f32 = ours.iter().zip(&theirs).map(|(a, b)| (a - b) * (a - b)).sum();
            let error = (num / theirs.iter().map(|b| b * b).sum::<f32>()).sqrt();
            eprintln!("{case}: rel-L2 {error:.6}");
            assert!(error < 2e-3, "{case}: {error}");
        }
    }
}
