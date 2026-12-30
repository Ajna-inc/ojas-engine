//! HiDream-I1 (Full, Dev, Fast): 16 joint blocks and 32 single blocks of width 2560 (20 heads of 128),
//! the picture's feed-forward a mixture of experts (4 of them, 2 chosen for each row by a softmax gate,
//! plus one every row passes through) in every block. A CPU reference of the whole pass after the reference implementation's
//! the reference implementation; the device pass is `ojas_cuda::hidream`.
//!
//! Text enters in three parts: the T5-XXL states, the Llama-3.1-8B states of 32 layers, and a pooled vector
//! of the two CLIP encoders (2048 values). Every block reads one Llama layer of its own through a product of
//! its own (`caption_projection.<block>`); the T5 states and the last block's Llama layer ride through
//! all the joint blocks as the text stream, the block's own layer is added in front of each block's attention and left out afterwards. In the single
//! blocks the text rows are simply more rows of the one stream.
//!
//! The model predicts the negated flow velocity of the sampler; a noise level is the sampler's sigma (the
//! timestep is 1000 times it).

use anyhow::{ensure, Context, Result};

use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{apply_rope, attention, layer_norm_mod, rms_norm, rope, silu};
use crate::qwen_image_v1::{lin, Named};

pub const PATCH: usize = 2;
pub const HEAD: usize = 128;
pub const AXES: [usize; 3] = [64, 32, 32];
pub const THETA: f64 = 10000.0;
pub const EPS: f32 = 1e-6;
pub const TIME: usize = 256;
/// Llama hidden states a conditioning holds, and the one the last 16 blocks and later read.
pub const LLAMA_LAYERS: usize = 32;
/// Values of the pooled CLIP vector.
pub const POOLED: usize = 2048;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub double: usize,
    pub single: usize,
    /// Latent channels (the patch embedding reads `4 *` this).
    pub channels: usize,
    /// Experts in each picture feed-forward, and how many a row uses.
    pub experts: usize,
    pub active: usize,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        let proj = f.shape("x_embedder.proj.weight").context("not a HiDream transformer")?;
        let dim = proj[0];
        let count = |p: &str| (0..).take_while(|i| f.has(&format!("{p}.{i}.block.adaLN_modulation.1.weight"))).count();
        let (double, single) = (count("double_stream_blocks"), count("single_stream_blocks"));
        ensure!(double + single > 0 && dim % HEAD == 0 && proj[1] % (PATCH * PATCH) == 0, "{double} + {single} blocks of width {dim}");
        let experts = f.shape("double_stream_blocks.0.block.ff_i.gate.weight").or_else(|_| f.shape("single_stream_blocks.0.block.ff_i.gate.weight"))?[0];
        Ok(Config { dim, double, single, channels: proj[1] / (PATCH * PATCH), experts, active: 2 })
    }

    pub fn heads(&self) -> usize {
        self.dim / HEAD
    }

    /// The Llama layer block `i` reads: the model's table is 0 to 31 and then 31 again.
    pub fn llama_layer(i: usize) -> usize {
        i.min(LLAMA_LAYERS - 1)
    }
}

pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    /// The sampler's sigma, 0 to 1.
    pub sigma: f32,
    /// T5 states `[tokens][4096]`.
    pub context: &'a [f32],
    /// The pooled CLIP vector (2048), then the Llama states `[32][tokens][4096]`.
    pub pooled: &'a [f32],
}

impl Step<'_> {
    /// Rows of Llama states: `(rows, the states)`.
    pub fn llama(&self) -> Result<(usize, &[f32])> {
        let rest = self.pooled.get(POOLED..).context("the pooled vector is shorter than the two CLIP encoders'")?;
        ensure!(!rest.is_empty() && rest.len() % (LLAMA_LAYERS * 4096) == 0, "{} Llama values: {LLAMA_LAYERS} layers of rows of 4096", rest.len());
        Ok((rest.len() / (LLAMA_LAYERS * 4096), rest))
    }
}

/// Patches as the model reads them: row by row of the grid, each patch's values as (row, column, channel).
pub fn patches(latent: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = Vec::with_capacity(latent.len());
    for t in 0..gh * gw {
        let (i, j) = (t / gw, t % gw);
        for p in 0..PATCH {
            for q in 0..PATCH {
                for c in 0..channels {
                    out.push(latent[(c * height + i * PATCH + p) * width + j * PATCH + q]);
                }
            }
        }
    }
    out
}

/// Rotation of the rows: the picture's grid (0, row, column) then `text` rows at the origin.
pub fn positions(gh: usize, gw: usize, text: usize) -> (Vec<f32>, Vec<f32>) {
    let at: Vec<[u32; 3]> = (0..gh * gw).map(|i| [0, (i / gw) as u32, (i % gw) as u32]).chain((0..text).map(|_| [0, 0, 0])).collect();
    rope(&at, &AXES, THETA)
}

/// The gate's choice for a row of logits: the two largest softmax probabilities (the weights are not renormalised),
/// as `(expert, weight)`, the larger first.
pub fn choose(logits: &[f32], active: usize) -> Vec<(usize, f32)> {
    let max = logits.iter().fold(f32::MIN, |m, &v| m.max(v));
    let exp: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| exp[b].partial_cmp(&exp[a]).unwrap().then(a.cmp(&b)));
    order[..active].iter().map(|&e| (e, exp[e] / sum)).collect()
}

fn swiglu(f: &Named, p: &str, x: &[f32]) -> Result<Vec<f32>> {
    let mut a = lin(f, &format!("{p}.w1"), x)?;
    let b = lin(f, &format!("{p}.w3"), x)?;
    silu(&mut a);
    a.iter_mut().zip(b).for_each(|(a, b)| *a *= b);
    lin(f, &format!("{p}.w2"), &a)
}

/// The picture's feed-forward: the chosen experts' results weighted, plus the shared expert's.
fn moe(f: &Named, p: &str, c: &Config, x: &[f32]) -> Result<Vec<f32>> {
    let d = c.dim;
    let logits = lin(f, &format!("{p}.gate"), x)?;
    let rows = x.len() / d;
    let mut out = swiglu(f, &format!("{p}.shared_experts"), x)?;
    for e in 0..c.experts {
        let mine: Vec<(usize, f32)> = (0..rows).filter_map(|r| choose(&logits[r * c.experts..(r + 1) * c.experts], c.active).into_iter().find(|(k, _)| *k == e).map(|(_, w)| (r, w))).collect();
        if mine.is_empty() {
            continue;
        }
        let input: Vec<f32> = mine.iter().flat_map(|&(r, _)| x[r * d..(r + 1) * d].iter().copied()).collect();
        let y = swiglu(f, &format!("{p}.experts.{e}"), &input)?;
        for (k, &(r, w)) in mine.iter().enumerate() {
            out[r * d..(r + 1) * d].iter_mut().zip(&y[k * d..(k + 1) * d]).for_each(|(o, y)| *o += y * w);
        }
    }
    Ok(out)
}

fn part(m: &[f32], dim: usize, k: usize) -> &[f32] {
    &m[k * dim..(k + 1) * dim]
}

/// `res + gate * y`, the gate the same for every row.
fn gated(res: &[f32], y: &[f32], gate: &[f32]) -> Vec<f32> {
    res.iter().zip(y).enumerate().map(|(i, (r, y))| r + y * gate[i % gate.len()]).collect()
}

/// Queries, keys and values of a stream's rows through the products of the attention `p` (`_t` for the text stream),
/// the queries and keys normed over their whole width.
fn qkv(f: &Named, p: &str, suffix: &str, x: &[f32]) -> Result<[Vec<f32>; 3]> {
    let norm = |name: &str, mut v: Vec<f32>| -> Result<Vec<f32>> {
        rms_norm(&mut v, &f.f32(&format!("{p}.{name}.weight"))?, 1e-5);
        Ok(v)
    };
    let q = norm(&format!("q_rms_norm{suffix}"), lin(f, &format!("{p}.to_q{suffix}"), x)?)?;
    let k = norm(&format!("k_rms_norm{suffix}"), lin(f, &format!("{p}.to_k{suffix}"), x)?)?;
    let v = lin(f, &format!("{p}.to_v{suffix}"), x)?;
    Ok([q, k, v])
}

fn rotate(x: &mut [f32], pe: &(Vec<f32>, Vec<f32>), from: usize, c: &Config) {
    let half = HEAD / 2;
    let rows = x.len() / c.dim;
    let slice = (pe.0[from * half..(from + rows) * half].to_vec(), pe.1[from * half..(from + rows) * half].to_vec());
    apply_rope(x, &slice, c.heads(), HEAD);
}

/// The negated velocity for the latent, on the CPU.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let d = c.dim;
    ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
    ensure!(!x.context.is_empty() && x.context.len() % 4096 == 0, "T5 rows of 4096");
    let (llama_rows, llama) = x.llama()?;
    let (gh, gw) = (x.height / PATCH, x.width / PATCH);
    let n = gh * gw;
    let blocks = c.double + c.single;

    let mut img = lin(f, "x_embedder.proj", &patches(x.latent, c.channels, x.height, x.width))?;

    // the noise level and the pooled text make the vector every block's modulation reads
    let mut t = lin(f, "t_embedder.timestep_embedder.linear_1", &timestep_embedding(x.sigma * 1000.0, TIME))?;
    silu(&mut t);
    let mut vec = lin(f, "t_embedder.timestep_embedder.linear_2", &t)?;
    let mut p = lin(f, "p_embedder.pooled_embedder.linear_1", &x.pooled[..POOLED])?;
    silu(&mut p);
    let p = lin(f, "p_embedder.pooled_embedder.linear_2", &p)?;
    vec.iter_mut().zip(p).for_each(|(a, b)| *a += b);
    let mut s = vec.clone();
    silu(&mut s);

    // the text: block `b` reads Llama layer `llama_layer(b)` through product `b`; the T5 states through the last product
    let layer = |b: usize| -> Result<Vec<f32>> {
        let at = Config::llama_layer(b) * llama_rows * 4096;
        lin(f, &format!("caption_projection.{b}.linear"), &llama[at..at + llama_rows * 4096])
    };
    let t5 = lin(f, &format!("caption_projection.{blocks}.linear"), x.context)?;
    let mut text = [t5, layer(blocks - 1)?].concat();
    let initial = text.len() / d;
    let pe = positions(gh, gw, initial + llama_rows);

    let ln = |x: &[f32], shift: &[f32], scale: &[f32]| layer_norm_mod(x, scale, shift, EPS);
    let mut block = 0;
    for i in 0..c.double {
        let p = format!("double_stream_blocks.{i}.block");
        let m = lin(f, &format!("{p}.adaLN_modulation.1"), &s)?;
        let cur = [text.as_slice(), &layer(block)?].concat();
        let (xi, xt) = (ln(&img, part(&m, d, 0), part(&m, d, 1)), ln(&cur, part(&m, d, 6), part(&m, d, 7)));
        let a = format!("{p}.attn1");
        let [qi, ki, vi] = qkv(f, &a, "", &xi)?;
        let [qt, kt, vt] = qkv(f, &a, "_t", &xt)?;
        let (mut q, mut k) = ([qi.as_slice(), &qt].concat(), [ki.as_slice(), &kt].concat());
        rotate(&mut q, &pe, 0, &c);
        rotate(&mut k, &pe, 0, &c);
        let o = attention(&q, &k, &[vi.as_slice(), &vt].concat(), c.heads(), c.heads(), HEAD, 0);
        let (oi, ot) = o.split_at(n * d);
        img = gated(&img, &lin(f, &format!("{a}.to_out"), oi)?, part(&m, d, 2));
        let cur = gated(&cur, &lin(f, &format!("{a}.to_out_t"), ot)?, part(&m, d, 8));
        let xi = ln(&img, part(&m, d, 3), part(&m, d, 4));
        let xt = ln(&cur, part(&m, d, 9), part(&m, d, 10));
        img = gated(&img, &moe(f, &format!("{p}.ff_i"), &c, &xi)?, part(&m, d, 5));
        let cur = gated(&cur, &swiglu(f, &format!("{p}.ff_t"), &xt)?, part(&m, d, 11));
        text = cur[..initial * d].to_vec();
        block += 1;
    }

    let mut stream = [img.as_slice(), &text].concat();
    let keep = stream.len() / d;
    for i in 0..c.single {
        let p = format!("single_stream_blocks.{i}.block");
        let m = lin(f, &format!("{p}.adaLN_modulation.1"), &s)?;
        stream.extend(layer(block)?);
        let x = ln(&stream, part(&m, d, 0), part(&m, d, 1));
        let [mut q, mut k, v] = qkv(f, &format!("{p}.attn1"), "", &x)?;
        rotate(&mut q, &pe, 0, &c);
        rotate(&mut k, &pe, 0, &c);
        let o = lin(f, &format!("{p}.attn1.to_out"), &attention(&q, &k, &v, c.heads(), c.heads(), HEAD, 0))?;
        stream = gated(&stream, &o, part(&m, d, 2));
        let x = ln(&stream, part(&m, d, 3), part(&m, d, 4));
        stream = gated(&stream, &moe(f, &format!("{p}.ff_i"), &c, &x)?, part(&m, d, 5));
        stream.truncate(keep * d);
        block += 1;
    }

    let m = lin(f, "final_layer.adaLN_modulation.1", &s)?;
    let out = lin(f, "final_layer.linear", &ln(&stream[..n * d], part(&m, d, 0), part(&m, d, 1)))?;
    let mut out = crate::pixart::unpatch(&out, c.channels, c.channels, x.height, x.width);
    out.iter_mut().for_each(|v| *v = -*v);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn the_gate_takes_the_two_largest_and_keeps_their_probabilities() {
        let w = choose(&[0.0, 2.0, 1.0, -1.0], 2);
        let sum: f32 = [0.0f32, 2.0, 1.0, -1.0].iter().map(|v| v.exp()).sum();
        assert_eq!(w.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
        assert!((w[0].1 - 2f32.exp() / sum).abs() < 1e-6 && (w[1].1 - 1f32.exp() / sum).abs() < 1e-6);
    }

    #[test]
    fn patches_are_row_column_channel() {
        // 2 channels of a 2 x 2 latent: one patch, values (p, q, c)
        let latent: Vec<f32> = (0..8).map(|i| i as f32).collect();
        assert_eq!(patches(&latent, 2, 2, 2), vec![0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]);
    }

    /// `tools/hidream/reference.py` writes the directory: `OJAS_HIDREAM_REF=<dir>`.
    #[test]
    fn reference_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_HIDREAM_REF") else { return };
        let ix = SafeIndex::open_file(format!("{dir}/hidream.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        let st = SafeTensors::open(&format!("{dir}/hidream_io.safetensors")).unwrap();
        for case in 0..2 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, pooled: &pooled };
            let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
            eprintln!("hidream case {case}: rel-L2 {e:.2e}");
            assert!(e < 2e-3, "{case}: {e}");
        }
    }
}
