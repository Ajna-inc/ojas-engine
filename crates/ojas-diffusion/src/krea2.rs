//! The Krea-2 transformer: the latent as tokens, the positions, and the CPU reference of the
//! text adapter and of one denoising step. The device pass is `ojas_cuda::krea2`; the reference implementation's
//! `krea2/model.py` is the reference for both.

use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;

use crate::ltx::embed::timestep_embedding;
use crate::ltx::ops::gelu_tanh;
use crate::mmdit::{add_gated, apply_rope, attention, rms_norm, rope, shape_of, silu, Lin};

/// Width of the embedded noise level.
pub const TIME: usize = 256;
pub const EPS: f32 = 1e-5;
const THETA: f64 = 1000.0;
/// Latent pixels on a side of one token.
pub const PATCH: usize = 2;

/// The model's shape, read from its weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    /// Key and value heads, each shared by `heads / kv_heads` query heads.
    pub kv_heads: usize,
    pub head: usize,
    pub mlp: usize,
    pub channels: usize,
    pub layers: usize,
    /// Width of the text encoder's states, how many of its layers are taken, and the
    /// adapter's own heads.
    pub text: usize,
    pub text_layers: usize,
    pub text_heads: usize,
    pub text_kv_heads: usize,
}

impl Config {
    pub fn from_weights(g: &Gguf) -> Result<Self> {
        let (patch, hidden) = shape_of(g, "first")?;
        let head = g.tensors.get("blocks.0.attn.qknorm.qnorm.scale").context("no blocks.0.attn.qknorm.qnorm.scale: not a Krea-2 transformer")?.dims[0] as usize;
        let layers = (0..).take_while(|i| g.tensors.contains_key(&format!("blocks.{i}.attn.wq.weight"))).count();
        let text = shape_of(g, "txtmlp.1")?.0;
        let text_layers = shape_of(g, "txtfusion.projector")?.0;
        let kv = shape_of(g, "blocks.0.attn.wk")?.1;
        let text_kv = shape_of(g, "txtfusion.layerwise_blocks.0.attn.wk")?.1;
        ensure!(layers > 0 && patch % (PATCH * PATCH) == 0 && hidden % head == 0 && text % head == 0, "{layers} blocks, {hidden} wide, text {text} wide, heads of {head}");
        Ok(Config {
            hidden,
            heads: hidden / head,
            kv_heads: kv / head,
            head,
            mlp: shape_of(g, "blocks.0.mlp.down")?.0,
            channels: patch / (PATCH * PATCH),
            layers,
            text,
            text_layers,
            text_heads: text / head,
            text_kv_heads: text_kv / head,
        })
    }

    /// Numbers in one picture token.
    pub fn token(&self) -> usize {
        self.channels * PATCH * PATCH
    }

    /// Rotary axes (reference index, row, column).
    pub fn axes(&self) -> [usize; 3] {
        let six = self.head / 16 * 6;
        [self.head - 2 * six, six, six]
    }

    pub fn rope(&self, positions: &[[u32; 3]]) -> (Vec<f32>, Vec<f32>) {
        rope(positions, &self.axes(), THETA)
    }
}

/// The caption's tokens all sit at zero, then the picture row by row; `height` and `width`
/// are the latent's.
pub fn positions(words: usize, height: usize, width: usize) -> Vec<[u32; 3]> {
    let (h, w) = (height / PATCH, width / PATCH);
    let mut out = vec![[0; 3]; words];
    out.extend((0..h * w).map(|i| [0, (i / w) as u32, (i % w) as u32]));
    out
}

/// Every (index among the tokens' numbers, index in the latent) pair: a token's numbers are
/// ordered channel, patch row, patch column.
fn each(channels: usize, height: usize, width: usize, mut f: impl FnMut(usize, usize)) {
    let (w, token) = (width / PATCH, channels * PATCH * PATCH);
    for c in 0..channels {
        for y in 0..height {
            for x in 0..width {
                let at = (y / PATCH) * w + x / PATCH;
                f(at * token + (c * PATCH + y % PATCH) * PATCH + x % PATCH, (c * height + y) * width + x);
            }
        }
    }
}

/// A latent `[channels][height][width]` as `[height/2 * width/2][4 * channels]`.
pub fn patchify(latent: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0; latent.len()];
    each(channels, height, width, |token, l| out[token] = latent[l]);
    out
}

/// The inverse of [`patchify`].
pub fn unpatchify(tokens: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0; tokens.len()];
    each(channels, height, width, |token, l| out[l] = tokens[token]);
    out
}

/// The attention and feed-forward every block has.
struct Core {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    gate: Lin,
    wo: Lin,
    ff_gate: Lin,
    ff_up: Lin,
    ff_down: Lin,
    pre_norm: Vec<f32>,
    post_norm: Vec<f32>,
}

/// An RMSNorm weight as the file stores it: less one.
pub fn norm_weight(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    Ok(g.read_f32(&format!("{name}.scale"))?.into_iter().map(|v| v + 1.0).collect())
}

impl Core {
    fn load(g: &mut Gguf, p: &str) -> Result<Self> {
        Ok(Core {
            q_norm: norm_weight(g, &format!("{p}.attn.qknorm.qnorm"))?,
            k_norm: norm_weight(g, &format!("{p}.attn.qknorm.knorm"))?,
            wq: Lin::load(g, &format!("{p}.attn.wq"))?,
            wk: Lin::load(g, &format!("{p}.attn.wk"))?,
            wv: Lin::load(g, &format!("{p}.attn.wv"))?,
            gate: Lin::load(g, &format!("{p}.attn.gate"))?,
            wo: Lin::load(g, &format!("{p}.attn.wo"))?,
            ff_gate: Lin::load(g, &format!("{p}.mlp.gate"))?,
            ff_up: Lin::load(g, &format!("{p}.mlp.up"))?,
            ff_down: Lin::load(g, &format!("{p}.mlp.down"))?,
            pre_norm: norm_weight(g, &format!("{p}.prenorm"))?,
            post_norm: norm_weight(g, &format!("{p}.postnorm"))?,
        })
    }

    fn attention(&self, x: &[f32], heads: usize, kv_heads: usize, head: usize, pe: Option<&(Vec<f32>, Vec<f32>)>, group: usize) -> Vec<f32> {
        let (mut q, mut k, v) = (self.wq.apply(x), self.wk.apply(x), self.wv.apply(x));
        rms_norm(&mut q, &self.q_norm, EPS);
        rms_norm(&mut k, &self.k_norm, EPS);
        if let Some(pe) = pe {
            apply_rope(&mut q, pe, heads, head);
            apply_rope(&mut k, pe, kv_heads, head);
        }
        let mut out = attention(&q, &k, &v, heads, kv_heads, head, group);
        for (o, g) in out.iter_mut().zip(self.gate.apply(x)) {
            *o /= 1.0 + (-g).exp();
        }
        self.wo.apply(&out)
    }

    fn feed_forward(&self, x: &[f32]) -> Vec<f32> {
        let mut a = self.ff_gate.apply(x);
        silu(&mut a);
        for (a, b) in a.iter_mut().zip(self.ff_up.apply(x)) {
            *a *= b;
        }
        self.ff_down.apply(&a)
    }

    /// One block on `x` in place. `modulation` is `[pre scale, shift, gate, post scale,
    /// shift, gate]`, each a row; the text adapter has none.
    #[allow(clippy::too_many_arguments)]
    fn forward(&self, x: &mut [f32], modulation: Option<&[f32]>, heads: usize, kv_heads: usize, head: usize, pe: Option<&(Vec<f32>, Vec<f32>)>, group: usize) {
        let d = self.pre_norm.len();
        let zero = vec![0.0; d];
        let one = vec![1.0; d];
        let part = |i: usize, or: &'static str| -> Vec<f32> {
            match modulation {
                Some(m) => m[i * d..(i + 1) * d].to_vec(),
                None if or == "one" => one.clone(),
                None => zero.clone(),
            }
        };
        let normed = |x: &[f32], w: &[f32], scale: Vec<f32>, shift: Vec<f32>| {
            let mut h = x.to_vec();
            rms_norm(&mut h, w, EPS);
            for (i, h) in h.iter_mut().enumerate() {
                *h = *h * (1.0 + scale[i % d]) + shift[i % d];
            }
            h
        };
        let h = normed(x, &self.pre_norm, part(0, "zero"), part(1, "zero"));
        add_gated(x, &self.attention(&h, heads, kv_heads, head, pe, group), &part(2, "one"));
        let h = normed(x, &self.post_norm, part(3, "zero"), part(4, "zero"));
        add_gated(x, &self.feed_forward(&h), &part(5, "one"));
    }
}

pub struct Model {
    pub config: Config,
    first: Lin,
    time: [Lin; 2],
    time_proj: Lin,
    layerwise: Vec<Core>,
    projector: Lin,
    refiner: Vec<Core>,
    text_norm: Vec<f32>,
    text_in: [Lin; 2],
    /// Each with what it adds to the shared modulation, `[6][hidden]`.
    blocks: Vec<(Core, Vec<f32>)>,
    last_norm: Vec<f32>,
    last_linear: Lin,
    /// `[2][hidden]`: scale, shift.
    last_modulation: Vec<f32>,
}

fn gelu(x: &mut [f32]) {
    for v in x {
        *v = gelu_tanh(*v);
    }
}

impl Model {
    pub fn load(g: &mut Gguf) -> Result<Self> {
        let config = Config::from_weights(g)?;
        let cores = |g: &mut Gguf, name: &str| -> Result<Vec<Core>> { (0..2).map(|i| Core::load(g, &format!("txtfusion.{name}.{i}"))).collect() };
        Ok(Model {
            config,
            first: Lin::load(g, "first")?,
            time: [Lin::load(g, "tmlp.0")?, Lin::load(g, "tmlp.2")?],
            time_proj: Lin::load(g, "tproj.1")?,
            layerwise: cores(g, "layerwise_blocks")?,
            projector: Lin::load(g, "txtfusion.projector")?,
            refiner: cores(g, "refiner_blocks")?,
            text_norm: norm_weight(g, "txtmlp.0")?,
            text_in: [Lin::load(g, "txtmlp.1")?, Lin::load(g, "txtmlp.3")?],
            blocks: (0..config.layers).map(|i| Ok((Core::load(g, &format!("blocks.{i}"))?, g.read_f32(&format!("blocks.{i}.mod.lin"))?))).collect::<Result<_>>()?,
            last_norm: norm_weight(g, "last.norm")?,
            last_linear: Lin::load(g, "last.linear")?,
            last_modulation: g.read_f32("last.modulation.lin")?,
        })
    }

    /// The caption's rows `[tokens][hidden]` from the text encoder's states
    /// `[tokens][text_layers * text]`. It does not depend on the noise level.
    pub fn text(&self, context: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        ensure!(!context.is_empty() && context.len() % (c.text_layers * c.text) == 0, "the caption is not {}x{} wide", c.text_layers, c.text);
        // one token's layers attend among themselves
        let mut x = context.to_vec();
        for b in &self.layerwise {
            b.forward(&mut x, None, c.text_heads, c.text_kv_heads, c.head, None, c.text_layers);
        }
        let weights = match &self.projector.w {
            crate::mmdit::Weights::Float(w) => w,
            _ => anyhow::bail!("the layer projector is not float"),
        };
        let mut mixed = Vec::with_capacity(x.len() / c.text_layers);
        for token in x.chunks_exact(c.text_layers * c.text) {
            mixed.extend((0..c.text).map(|j| (0..c.text_layers).map(|l| token[l * c.text + j] * weights[l]).sum::<f32>()));
        }
        for b in &self.refiner {
            b.forward(&mut mixed, None, c.text_heads, c.text_kv_heads, c.head, None, 0);
        }
        rms_norm(&mut mixed, &self.text_norm, EPS);
        let mut h = self.text_in[0].apply(&mixed);
        gelu(&mut h);
        Ok(self.text_in[1].apply(&h))
    }

    /// The velocity of `latent` (`[channels][height][width]`, sizes even) at noise level
    /// `sigma`, for the caption's rows from [`Model::text`].
    pub fn step(&self, latent: &[f32], height: usize, width: usize, sigma: f32, text: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        ensure!(height % PATCH == 0 && width % PATCH == 0 && !latent.is_empty() && latent.len() == c.channels * height * width, "a latent of {} values is not {}x{height}x{width}", latent.len(), c.channels);
        ensure!(!text.is_empty() && text.len() % c.hidden == 0, "the caption's rows are not {} wide", c.hidden);
        let d = c.hidden;
        let words = text.len() / d;

        let mut h = self.time[0].apply(&timestep_embedding(sigma * 1000.0, TIME));
        gelu(&mut h);
        let t = self.time[1].apply(&h);
        let mut gt = t.clone();
        gelu(&mut gt);
        let shared = self.time_proj.apply(&gt);

        let mut x = text.to_vec();
        x.extend(self.first.apply(&patchify(latent, c.channels, height, width)));
        let pe = c.rope(&positions(words, height, width));
        for (b, own) in &self.blocks {
            let modulation: Vec<f32> = shared.iter().zip(own).map(|(a, b)| a + b).collect();
            b.forward(&mut x, Some(&modulation), c.heads, c.kv_heads, c.head, Some(&pe), 0);
        }

        let mut out = x[words * d..].to_vec();
        rms_norm(&mut out, &self.last_norm, EPS);
        for (i, v) in out.iter_mut().enumerate() {
            let j = i % d;
            *v = *v * (1.0 + t[j] + self.last_modulation[j]) + t[j] + self.last_modulation[d + j];
        }
        Ok(unpatchify(&self.last_linear.apply(&out), c.channels, height, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_takes_its_channels_first() {
        let x: Vec<f32> = (0..2 * 4 * 6).map(|i| i as f32).collect();
        let t = patchify(&x, 2, 4, 6);
        // the first token: channel 0's four pixels, then channel 1's
        assert_eq!(&t[..8], [0.0, 1.0, 6.0, 7.0, 24.0, 25.0, 30.0, 31.0]);
        assert_eq!(unpatchify(&t, 2, 4, 6), x);
    }

    #[test]
    fn the_caption_sits_at_zero() {
        let p = positions(2, 4, 6);
        assert_eq!((p.len(), p[1], p[2], p[6]), (8, [0, 0, 0], [0, 0, 0], [0, 1, 1]));
    }
}
