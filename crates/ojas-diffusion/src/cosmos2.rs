//! Cosmos-Predict2 (text to image) and Anima: a DiT of 28 blocks (2B: width 2048, 16 heads of 128), each a
//! self-attention under a 3-axis rotary turn, a cross-attention over the text rows and a GELU
//! feed-forward, every one modulated (shift, scale, gate) from one embedding of the noise level through a
//! small low-rank network of the block's own plus a vector the noise level's embedding makes for all
//! of them (adaLN-LoRA). A CPU reference of the whole pass after the reference implementation's the reference implementation
//! (`MiniTrainDIT`) and the reference implementation; the device pass is `ojas_cuda::cosmos2`.
//!
//! Anima is that model with an "LLM adapter" in front of the cross-attention: six blocks of width 1024
//! that turn the hidden states of Qwen3-0.6B and the T5 token ids of the same prompt into the 1024-wide
//! rows the blocks read (a prompt's rows are padded with zeros to 512).
//!
//! The time the model reads is the flow's own (0 to 1; Predict2 reads `sigma / (1 + sigma)`, Anima
//! its shifted sigma, which is the same thing for a sampler working in flow time). The weights' names
//! may carry a `net.` in front, as Cosmos files do.
//!
//! Licence: Cosmos-Predict2 is under NVIDIA's open model licence; Anima's weights are marked non-commercial
//! by their publisher. Neither is shipped or converted by this code.

use anyhow::{ensure, Context, Result};

use crate::kandinsky5::gelu;
use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{add_gated, attention, layer_norm_mod, rms_norm, silu};
use crate::qwen_image_v1::{lin, Named};

pub const PATCH: usize = 2;
pub const EPS: f32 = 1e-6;
/// Rows of text the blocks read when an adapter makes them.
pub const ADAPTER_ROWS: usize = 512;
/// Heads of the adapter, 64 wide at the released width.
const ADAPTER_HEADS: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// The names start with `net.`.
    pub net: bool,
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    /// Latent channels in (the padding mask's channel is added here, not counted) and out.
    pub channels: usize,
    pub context: usize,
    pub mlp: usize,
    pub lora: usize,
    /// The rotary turn's stretch of the picture's rows and columns (4 for a text-to-image model).
    pub rope_ratio: f64,
    /// Anima: blocks in the adapter.
    pub adapter: usize,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let net = f.has("net.x_embedder.proj.1.weight");
        let n = |s: &str| if net { format!("net.{s}") } else { s.to_string() };
        let proj = f.shape(&n("x_embedder.proj.1.weight")).context("not a Cosmos-Predict2 transformer")?;
        let dim = proj[0];
        ensure!(proj[1] % 4 == 0 && proj[1] / 4 > 1, "x_embedder.proj.1 is {proj:?}");
        let channels = proj[1] / 4 - 1;
        let depth = (0..).take_while(|i| f.has(&n(&format!("blocks.{i}.mlp.layer1.weight")))).count();
        ensure!(depth > 0, "no blocks");
        let heads = match dim {
            2048 => 16,
            5120 => 40,
            d => d / 128,
        };
        ensure!(dim % heads == 0, "{heads} heads of {dim}");
        let adapter = (0..).take_while(|i| f.has(&n(&format!("llm_adapter.blocks.{i}.cross_attn.q_proj.weight")))).count();
        Ok(Config {
            net,
            dim,
            depth,
            heads,
            channels,
            context: f.shape(&n("blocks.0.cross_attn.k_proj.weight"))?[1],
            mlp: f.shape(&n("blocks.0.mlp.layer1.weight"))?[0],
            lora: f.shape(&n("blocks.0.adaln_modulation_self_attn.1.weight"))?[0],
            rope_ratio: if channels == 16 { 4.0 } else { 3.0 },
            adapter,
        })
    }

    pub fn head(&self) -> usize {
        self.dim / self.heads
    }

    /// `name` as the file has it.
    pub fn at(&self, name: &str) -> String {
        if self.net { format!("net.{name}") } else { name.to_string() }
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// The model's own time.
    pub sigma: f32,
    /// `[rows][context]`: what the blocks read (Predict2), or Qwen3's hidden states (Anima, with `ids`).
    pub context: &'a [f32],
    /// Anima: the T5 token ids of the prompt.
    pub ids: &'a [f32],
}

/// The rotary turn of every picture token, `(cos, sin)` each `[tokens][head / 2]`: the frame's pairs
/// first, then the row's, then the column's. A pair `i` turns elements `i` and `i + head / 2`.
pub fn rope(head: usize, ratio: f64, gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let dim_h = head / 6 * 2;
    let dim_t = head - 2 * dim_h;
    let ntk_h = ratio.powf(dim_h as f64 / (dim_h as f64 - 2.0));
    let freq = |dim: usize, theta: f64| -> Vec<f64> { (0..dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f64 / dim as f64)).collect() };
    let (fh, ft) = (freq(dim_h, 10000.0 * ntk_h), freq(dim_t, 10000.0));
    let (mut cos, mut sin) = (Vec::with_capacity(gh * gw * head / 2), Vec::with_capacity(gh * gw * head / 2));
    for i in 0..gh {
        for j in 0..gw {
            // the frame is the first and only: angle zero
            for _ in &ft {
                cos.push(1.0);
                sin.push(0.0);
            }
            for f in &fh {
                let a = i as f64 * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
            for f in &fh {
                let a = j as f64 * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
    }
    (cos, sin)
}

/// Every head's turn of `x` (`[rows][heads * head]`) in place by `(cos, sin)` (`[rows][head / 2]`).
pub fn turn(x: &mut [f32], heads: usize, head: usize, cos: &[f32], sin: &[f32]) {
    let half = head / 2;
    for (r, row) in x.chunks_exact_mut(heads * head).enumerate() {
        for h in 0..heads {
            let p = &mut row[h * head..(h + 1) * head];
            for i in 0..half {
                let (a, b, c, s) = (p[i], p[i + half], cos[r * half + i], sin[r * half + i]);
                p[i] = c * a - s * b;
                p[i + half] = s * a + c * b;
            }
        }
    }
}

fn columns(x: &[f32], width: usize, from: usize, count: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| r[from..from + count].iter().copied()).collect()
}

/// The embedded noise level `[dim]` the norm makes, and the vector `[3 * dim]` every modulation adds to.
pub fn time_vectors(f: &Named, c: &Config, sigma: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    let sample = timestep_embedding(sigma, c.dim);
    let mut h = lin(f, &c.at("t_embedder.1.linear_1"), &sample)?;
    silu(&mut h);
    let lora = lin(f, &c.at("t_embedder.1.linear_2"), &h)?;
    let mut emb = sample;
    rms_norm(&mut emb, &f.f32(&c.at("t_embedding_norm.weight"))?, EPS);
    Ok((emb, lora))
}

/// A block's modulation `[9][dim]` (shift, scale, gate of the self-attention, the cross-attention, the feed-forward).
pub fn block_modulation(f: &Named, c: &Config, i: usize, emb: &[f32], lora: &[f32]) -> Result<Vec<f32>> {
    let mut s = emb.to_vec();
    silu(&mut s);
    let mut out = Vec::with_capacity(9 * c.dim);
    for which in ["self_attn", "cross_attn", "mlp"] {
        let mid = lin(f, &c.at(&format!("blocks.{i}.adaln_modulation_{which}.1")), &s)?;
        let m = lin(f, &c.at(&format!("blocks.{i}.adaln_modulation_{which}.2")), &mid)?;
        out.extend(m.iter().zip(lora).map(|(a, b)| a + b));
    }
    Ok(out)
}

/// Rotary turn of the adapter: the turn of position `p`'s pair `i` is `p / 10000^(2i / head)`.
fn adapter_turn(x: &mut [f32], heads: usize, head: usize, rows: usize) {
    let half = head / 2;
    let cos: Vec<f32> = (0..rows).flat_map(|p| (0..half).map(move |i| (p as f64 / 10000f64.powf((2 * i) as f64 / head as f64)).cos() as f32)).collect();
    let sin: Vec<f32> = (0..rows).flat_map(|p| (0..half).map(move |i| (p as f64 / 10000f64.powf((2 * i) as f64 / head as f64)).sin() as f32)).collect();
    turn(x, heads, head, &cos, &sin);
}

/// Anima's adapter: Qwen3's hidden states `[ns][1024]` and the T5 token ids give the text rows `[ADAPTER_ROWS][1024]`
/// the blocks read (zero rows after the prompt's own), each row first scaled by `weights` (one a token) if given.
pub fn adapter(f: &Named, c: &Config, source: &[f32], ids: &[f32], weights: &[f32]) -> Result<Vec<f32>> {
    ensure!(c.adapter > 0, "no adapter in this model");
    let embed = f.shape(&c.at("llm_adapter.embed.weight"))?;
    let (vocab, target) = (embed[0], embed[1]);
    let table = f.f32(&c.at("llm_adapter.embed.weight"))?;
    let mut x = Vec::with_capacity(ids.len() * target);
    for &id in ids {
        let id = id as usize;
        ensure!(id < vocab, "token {id} of {vocab}");
        x.extend_from_slice(&table[id * target..(id + 1) * target]);
    }
    if f.has(&c.at("llm_adapter.in_proj.weight")) {
        x = lin(f, &c.at("llm_adapter.in_proj"), &x)?;
    }
    let model = x.len() / ids.len();
    let (heads, head) = (ADAPTER_HEADS, model / ADAPTER_HEADS);
    let (nt, ns) = (ids.len(), source.len() / f.shape(&c.at("llm_adapter.blocks.0.cross_attn.k_proj.weight"))?[1]);
    for i in 0..c.adapter {
        let b = c.at(&format!("llm_adapter.blocks.{i}"));
        let rms = |x: &[f32], name: &str| -> Result<Vec<f32>> {
            let mut y = x.to_vec();
            rms_norm(&mut y, &f.f32(&format!("{b}.{name}.weight"))?, EPS);
            Ok(y)
        };
        let attn = |p: &str, x: &[f32], ctx: &[f32], rows_q: usize, rows_k: usize| -> Result<Vec<f32>> {
            let mut q = lin(f, &format!("{b}.{p}.q_proj"), x)?;
            let mut k = lin(f, &format!("{b}.{p}.k_proj"), ctx)?;
            let v = lin(f, &format!("{b}.{p}.v_proj"), ctx)?;
            rms_norm(&mut q, &f.f32(&format!("{b}.{p}.q_norm.weight"))?, EPS);
            rms_norm(&mut k, &f.f32(&format!("{b}.{p}.k_norm.weight"))?, EPS);
            adapter_turn(&mut q, heads, head, rows_q);
            adapter_turn(&mut k, heads, head, rows_k);
            lin(f, &format!("{b}.{p}.o_proj"), &attention(&q, &k, &v, heads, heads, head, 0))
        };
        let normed = rms(&x, "norm_self_attn")?;
        let a = attn("self_attn", &normed, &normed, nt, nt)?;
        x.iter_mut().zip(a).for_each(|(a, b)| *a += b);
        let normed = rms(&x, "norm_cross_attn")?;
        let a = attn("cross_attn", &normed, source, nt, ns)?;
        x.iter_mut().zip(a).for_each(|(a, b)| *a += b);
        let normed = rms(&x, "norm_mlp")?;
        let mut up = lin(f, &format!("{b}.mlp.0"), &normed)?;
        up.iter_mut().for_each(|v| *v = gelu(*v));
        let down = lin(f, &format!("{b}.mlp.2"), &up)?;
        x.iter_mut().zip(down).for_each(|(a, b)| *a += b);
    }
    let mut out = lin(f, &c.at("llm_adapter.out_proj"), &x)?;
    rms_norm(&mut out, &f.f32(&c.at("llm_adapter.norm.weight"))?, EPS);
    let width = out.len() / nt;
    if !weights.is_empty() {
        ensure!(weights.len() == nt, "{} weights for {nt} tokens", weights.len());
        out.chunks_exact_mut(width).zip(weights).for_each(|(r, w)| r.iter_mut().for_each(|v| *v *= w));
    }
    if nt < ADAPTER_ROWS {
        out.resize(ADAPTER_ROWS * width, 0.0);
    }
    Ok(out)
}

/// Tokens `[gh * gw][(channels + 1) * 4]` of the latent with the padding mask's channel (zeros) after its own;
/// a token's values go channel, row, column.
pub fn tokens(latent: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let mut padded = latent.to_vec();
    padded.resize((channels + 1) * height * width, 0.0);
    crate::qwen_image_v1::patches(&padded, channels + 1, height, width)
}

/// The final layer's tokens (rows of `PATCH * PATCH * channels`, ordered row, column, channel) as `[channels][height][width]`.
pub fn unpatch(out: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let per = PATCH * PATCH * channels;
    let mut y = vec![0.0; channels * height * width];
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for p in 0..PATCH {
            for q in 0..PATCH {
                for c in 0..channels {
                    y[(c * height + i * PATCH + p) * width + j * PATCH + q] = out[t * per + (p * PATCH + q) * channels + c];
                }
            }
        }
    }
    y
}

/// The velocity for the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let (d, head, heads) = (c.dim, c.head(), c.heads);
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let context = if c.adapter > 0 { adapter(f, &c, x.context, x.ids, &[])? } else { x.context.to_vec() };
    ensure!(!context.is_empty() && context.len() % c.context == 0, "context rows of {}", c.context);

    let mut h = lin(f, &c.at("x_embedder.proj.1"), &tokens(x.latent, c.channels, x.height, x.width))?;
    let (emb, lora) = time_vectors(f, &c, x.sigma)?;
    let (cos, sin) = rope(head, c.rope_ratio, gh, gw);

    for i in 0..c.depth {
        let b = c.at(&format!("blocks.{i}"));
        let m = block_modulation(f, &c, i, &emb, &lora)?;
        let part = |k: usize| &m[k * d..(k + 1) * d];

        let normed = layer_norm_mod(&h, part(1), part(0), EPS);
        let (mut q, mut k, v) = (lin(f, &format!("{b}.self_attn.q_proj"), &normed)?, lin(f, &format!("{b}.self_attn.k_proj"), &normed)?, lin(f, &format!("{b}.self_attn.v_proj"), &normed)?);
        rms_norm(&mut q, &f.f32(&format!("{b}.self_attn.q_norm.weight"))?, EPS);
        rms_norm(&mut k, &f.f32(&format!("{b}.self_attn.k_norm.weight"))?, EPS);
        turn(&mut q, heads, head, &cos, &sin);
        turn(&mut k, heads, head, &cos, &sin);
        let a = lin(f, &format!("{b}.self_attn.output_proj"), &attention(&q, &k, &v, heads, heads, head, 0))?;
        add_gated(&mut h, &a, part(2));

        let normed = layer_norm_mod(&h, part(4), part(3), EPS);
        let mut q = lin(f, &format!("{b}.cross_attn.q_proj"), &normed)?;
        let mut k = lin(f, &format!("{b}.cross_attn.k_proj"), &context)?;
        let v = lin(f, &format!("{b}.cross_attn.v_proj"), &context)?;
        rms_norm(&mut q, &f.f32(&format!("{b}.cross_attn.q_norm.weight"))?, EPS);
        rms_norm(&mut k, &f.f32(&format!("{b}.cross_attn.k_norm.weight"))?, EPS);
        let a = lin(f, &format!("{b}.cross_attn.output_proj"), &attention(&q, &k, &v, heads, heads, head, 0))?;
        add_gated(&mut h, &a, part(5));

        let normed = layer_norm_mod(&h, part(7), part(6), EPS);
        let mut up = lin(f, &format!("{b}.mlp.layer1"), &normed)?;
        up.iter_mut().for_each(|v| *v = gelu(*v));
        add_gated(&mut h, &lin(f, &format!("{b}.mlp.layer2"), &up)?, part(8));
    }

    let mut s = emb;
    silu(&mut s);
    let mid = lin(f, &c.at("final_layer.adaln_modulation.1"), &s)?;
    let mut fm = lin(f, &c.at("final_layer.adaln_modulation.2"), &mid)?;
    fm.iter_mut().zip(&lora[..2 * d]).for_each(|(a, b)| *a += b);
    let out = lin(f, &c.at("final_layer.linear"), &layer_norm_mod(&h, &fm[d..], &fm[..d], EPS))?;
    debug_assert_eq!(out.len(), gh * gw * PATCH * PATCH * c.channels);
    Ok(unpatch(&out, c.channels, x.height, x.width))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn the_first_token_is_not_turned() {
        let (cos, sin) = rope(128, 4.0, 2, 3);
        assert_eq!(cos.len(), 6 * 64);
        assert!(cos[..64].iter().all(|&c| c == 1.0) && sin[..64].iter().all(|&s| s == 0.0));
        // the next column turns the column pairs only
        assert!(cos[64..64 + 43].iter().all(|&c| c == 1.0));
        assert!(cos[64 + 43..128].iter().any(|&c| c != 1.0));
    }

    #[test]
    fn the_final_tokens_unpatch_row_column_channel() {
        // one token of 2 x 2 positions of 2 channels
        let t: Vec<f32> = (0..8).map(|i| i as f32).collect();
        assert_eq!(unpatch(&t, 2, 2, 2), vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]);
    }

    /// `tools/cosmos2/reference.py` writes the directory: `OJAS_COSMOS2_REF=<dir>`.
    #[test]
    fn reference_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_COSMOS2_REF") else { return };
        for name in ["cosmos2", "anima"] {
            let ix = SafeIndex::open_file(format!("{dir}/{name}.safetensors")).unwrap();
            let f = Named { ix: &ix, prefix: "" };
            let st = SafeTensors::open(&format!("{dir}/{name}_io.safetensors")).unwrap();
            for case in 0..2 {
                let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
                let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
                let (x, context) = (get("x"), get("context"));
                let ids = if name == "anima" { get("ids") } else { vec![] };
                let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0], context: &context, ids: &ids };
                let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e}");
                assert!(e < 2e-4, "{name} {case}: {e}");
            }
        }
    }
}
