//! The prompt enhancer: Gemma 4 E2B, instruction-tuned. It reads a short request, and the
//! first frame when there is one, and writes the long description the video model was
//! trained on. (The 12B that encodes prompts is an encoder only and cannot write.)
//!
//! Its layers are the encoder's kind, smaller, with two additions: a per-layer input made
//! from the token embeddings, and later layers that read an earlier layer's keys and values.
//! Pictures go through a 16-layer vision transformer of their own.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::enhance::{next_token, Sampling, PATCH, WRITE_FROM_PICTURE, WRITE_FROM_TEXT};
use ojas_diffusion::ltx::sampler::Noise;

use super::session::Session;
use super::text::{Cache, Layer, TextEncoder};
use super::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::CuBuf;

const D: usize = 1536;
const LAYERS: usize = 35;
const HEADS: usize = 8;
const WINDOW: usize = 512;
/// layers from this one on read the keys and values of layer 13 (sliding) or 14 (full)
const SHARED: usize = 15;
/// width of one layer's per-layer input
const PER_LAYER: usize = 256;
const ALL_LAYERS: usize = LAYERS * PER_LAYER;
const EPS: f32 = 1e-6;
/// the final logits are squashed into (-CAP, CAP)
const CAP: f32 = 30.0;

const SIGHT: usize = 768;
const SIGHT_LAYERS: usize = 16;
const SIGHT_HEADS: usize = 12;
const SIGHT_HEAD: usize = 64;
/// pixels a side of a vision patch; 3x3 of them make one token
const CUT: usize = 16;
const POSITIONS: usize = 10240;

const BOS: usize = 2;
const TURN: usize = 105;
const END_TURN: usize = 106;
const CHANNEL: usize = 100;
/// closes a section of the answer: what follows a written one only repeats it
const END_CHANNEL: usize = 101;
const PICTURE_START: usize = 255_999;
const PICTURE_END: usize = 258_882;
const STOP: [usize; 3] = [1, END_TURN, 50];
/// device memory the model and its work need
const ROOM: usize = 5 << 30;
const MAX_TOKENS: usize = 600;

/// A picture at the size [`ojas_diffusion::ltx::enhance::picture_size`] gives.
pub struct Look<'a> {
    /// `[height][width][3]` in 0..1
    pub rgb: &'a [f32],
    pub height: usize,
    pub width: usize,
}

struct Model {
    layers: Vec<Layer>,
    /// the token embeddings, tied
    head: GpuLin,
    norm: CuBuf,
    per_layer: GpuLin,
    per_layer_norm: Vec<f32>,
}

fn bf16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect()
}

/// The ids of the conversation, the picture's `looks` token places (as id 0) included, and
/// where those places start.
fn conversation(e: &TextEncoder, system: &str, request: &str, looks: usize) -> (Vec<usize>, usize) {
    let words = |t: &str| e.bpe.encode(t);
    let mut ids = vec![BOS, TURN];
    ids.extend(words(&format!("system\n{system}")));
    ids.push(END_TURN);
    ids.extend(words("\n"));
    ids.push(TURN);
    ids.extend(words("user\n"));
    let mut at = 0;
    if looks > 0 {
        ids.push(PICTURE_START);
        at = ids.len();
        ids.extend(std::iter::repeat_n(0, looks));
        ids.push(PICTURE_END);
        ids.extend(words(&format!("\n\nUser Raw Input Prompt: {request}.")));
    } else {
        ids.extend(words(&format!("user prompt: {request}")));
    }
    ids.push(END_TURN);
    ids.extend(words("\n"));
    ids.push(TURN);
    ids.extend(words("model\n"));
    ids.push(CHANNEL);
    ids.extend(words("final\n"));
    (ids, at)
}

impl LtxGpu<'_> {
    fn weight(&self, e: &TextEncoder, name: &str) -> Result<CuBuf> {
        self.f32(&e.floats(name)?)
    }

    /// A BF16 `[n][k]` matrix as half.
    fn half_lin(&self, e: &TextEncoder, name: &str, n: usize, k: usize) -> Result<GpuLin> {
        let bytes = e.f16(name)?;
        ensure!(bytes.len() == n * k * 2, "{name}: not {n}x{k}");
        Ok(GpuLin { w: Lin { w: Repr::F16(self.gpu.upload_bytes(&bytes)?), n, k }, bias: None })
    }

    fn load_enhancer(&self, e: &TextEncoder) -> Result<Model> {
        let layers = (0..LAYERS)
            .map(|i| {
                let p = format!("model.layers.{i}");
                let global = i % 5 == 4;
                let norm = |n: &str| self.weight(e, &format!("{p}.{n}.weight"));
                let lin = |n: &str| self.int8_lin(e, &format!("{p}.{n}"));
                let own = i < SHARED;
                Ok(Layer {
                    global,
                    d: D,
                    heads: HEADS,
                    kv_heads: 1,
                    window: if global { usize::MAX } else { WINDOW },
                    norms: [norm("input_layernorm")?, norm("self_attn.q_norm")?, norm("self_attn.k_norm")?, norm("post_attention_layernorm")?, norm("pre_feedforward_layernorm")?, norm("post_feedforward_layernorm")?],
                    q: lin("self_attn.q_proj")?,
                    k: own.then(|| lin("self_attn.k_proj")).transpose()?,
                    v: own.then(|| lin("self_attn.v_proj")).transpose()?,
                    o: lin("self_attn.o_proj")?,
                    gate: lin("mlp.gate_proj")?,
                    up: lin("mlp.up_proj")?,
                    down: lin("mlp.down_proj")?,
                    ple: Some((lin("per_layer_input_gate")?, lin("per_layer_projection")?, norm("post_per_layer_input_norm")?)),
                    scale: e.floats(&format!("{p}.layer_scalar"))?[0],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Model {
            layers,
            head: self.int8_lin(e, "model.embed_tokens")?,
            norm: self.weight(e, "model.norm.weight")?,
            per_layer: self.half_lin(e, "model.per_layer_model_projection.weight", ALL_LAYERS, D)?,
            per_layer_norm: e.floats("model.per_layer_projection_norm.weight")?,
        })
    }

    /// Rows of a rotated int8 embedding table, `[ids][width]`, times `scale`.
    fn table_rows(&self, e: &TextEncoder, table: &str, ids: &[usize], width: usize, scale: f32) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(ids.len() * width);
        for &id in ids {
            let s = e.st.read_slice(&format!("{table}.weight_scale"), id * 4, 4)?;
            let s = f32::from_le_bytes([s[0], s[1], s[2], s[3]]) * scale;
            let row = e.st.read_slice(&format!("{table}.weight"), id * width, width)?;
            out.extend(row.iter().map(|&b| f32::from(b as i8) * s));
        }
        let turned = self.turn(&self.f32(&out)?, out.len())?;
        self.download(&turned, out.len())
    }

    /// What the layers take for `ids`: the embeddings `[n][width]`, with `picture` in its
    /// places, and each layer's per-layer input `[n][256]`.
    fn embed(&self, e: &TextEncoder, m: &Model, ids: &[usize], picture: Option<(usize, &[f32])>) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let n = ids.len();
        let mut x = self.table_rows(e, "model.embed_tokens", ids, D, (D as f32).sqrt())?;
        if let Some((at, look)) = picture {
            x[at * D..at * D + look.len()].copy_from_slice(look);
        }
        let projected = self.alloc(n * ALL_LAYERS)?;
        self.mm(&self.f32(&x)?, &m.per_layer, &projected, n)?;
        let projected = self.download(&projected, n * ALL_LAYERS)?;
        let table = self.table_rows(e, "model.embed_tokens_per_layer", ids, ALL_LAYERS, (PER_LAYER as f32).sqrt())?;
        let mut layers = vec![Vec::with_capacity(n * PER_LAYER); LAYERS];
        for (row, from_table) in projected.chunks_exact(ALL_LAYERS).zip(table.chunks_exact(ALL_LAYERS)) {
            for (i, (p, t)) in row.chunks_exact(PER_LAYER).zip(from_table.chunks_exact(PER_LAYER)).enumerate() {
                let p: Vec<f32> = p.iter().map(|v| v / (D as f32).sqrt()).collect();
                let inv = 1.0 / (p.iter().map(|v| v * v).sum::<f32>() / PER_LAYER as f32 + EPS).sqrt();
                layers[i].extend(p.iter().zip(&m.per_layer_norm).zip(t).map(|((p, w), t)| (p * inv * w + t) * std::f32::consts::FRAC_1_SQRT_2));
            }
        }
        Ok((x, layers))
    }

    /// The model's continuation of `ids`.
    fn continue_text(&self, e: &TextEncoder, m: &Model, ids: &[usize], picture: Option<(usize, &[f32])>, sampling: &Sampling, seed: u64) -> Result<Vec<usize>> {
        let n = ids.len();
        let capacity = (n + MAX_TOKENS + 1).min(4096);
        ensure!(n < capacity, "a request of {n} tokens is too long");
        let caches = m.layers[..SHARED].iter().map(|l| self.cache(l, capacity)).collect::<Result<Vec<Cache>>>()?;
        let mut seen = vec![false; m.head.w.n];
        ids.iter().for_each(|&id| seen[id] = true);

        let mut noise = Noise::new(seed);
        let mut out = Vec::new();
        let (mut x, mut per_layer) = self.embed(e, m, ids, picture)?;
        let (mut pos, mut rows) = (0, n);
        loop {
            let buf = self.f32(&x)?;
            let at = self.positions(pos, rows, (0, 0), HEADS, [1, 1])?;
            for (i, layer) in m.layers.iter().enumerate() {
                let cache = &caches[if i < SHARED { i } else if layer.global { SHARED - 1 } else { SHARED - 2 }];
                self.run_layer(layer, &buf, &at, cache, Some(&self.f32(&per_layer[i])?))?;
            }
            let last = self.gpu.alloc_bytes(D * 4)?;
            self.map("na_add", &[(&last, 0), (&buf, ((rows - 1) * D * 4) as u64)], D)?;
            let last = self.weighted_rms(&last, &m.norm, D, 1)?;
            let y = self.text_mm(&last, &m.head, 1)?;
            let mut logits = self.download(&y, m.head.w.n)?;
            logits.iter_mut().for_each(|l| *l = CAP * (*l / CAP).tanh());
            let id = next_token(&mut logits, &seen, sampling, &mut noise);
            pos += rows;
            let closed = id == END_CHANNEL && !out.is_empty();
            if STOP.contains(&id) || closed || pos + 1 >= capacity || out.len() >= MAX_TOKENS {
                return Ok(out);
            }
            seen[id] = true;
            if id != END_CHANNEL {
                out.push(id);
            }
            (x, per_layer) = self.embed(e, m, &[id], None)?;
            rows = 1;
        }
    }

    /// A linear layer of the vision tower: its input and output are held in a range.
    fn clipped(&self, e: &TextEncoder, x: &CuBuf, name: &str, rows: usize) -> Result<CuBuf> {
        let lin = self.int8_lin(e, &format!("{name}.linear"))?;
        let limit = |which: &str| -> Result<f32> { Ok(e.floats(&format!("{name}.{which}"))?[0]) };
        let clamp = |buf: &CuBuf, total: usize, lo: f32, hi: f32| self.k("dit_scale_clamp", &[(buf, 0)], &[1.0f32.to_bits(), lo.to_bits(), hi.to_bits(), total as u32], [blocks(total, 256), 1, 1], [256, 1, 1]);
        // a copy: the same input feeds matrices with other ranges
        let held = self.gpu.alloc_bytes(rows * lin.w.k * 4)?;
        self.map("na_add", &[(&held, 0), (x, 0)], rows * lin.w.k)?;
        clamp(&held, rows * lin.w.k, limit("input_min")?, limit("input_max")?)?;
        let y = self.text_mm(&held, &lin, rows)?;
        clamp(&y, rows * lin.w.n, limit("output_min")?, limit("output_max")?)?;
        Ok(y)
    }

    /// A picture as soft tokens `[tokens][width]`.
    fn picture_tokens(&self, e: &TextEncoder, look: &Look) -> Result<Vec<f32>> {
        let (h, w) = (look.height, look.width);
        ensure!(h % PATCH == 0 && w % PATCH == 0 && look.rgb.len() == h * w * 3, "a {w}x{h} picture cannot be cut into patches");
        let (rows, cols) = (h / CUT, w / CUT);
        let (n, values) = (rows * cols, CUT * CUT * 3);
        ensure!(n <= 4096, "the picture is too large");
        let mut x = Vec::with_capacity(n * values);
        for r in 0..rows {
            for c in 0..cols {
                for y in 0..CUT {
                    let at = ((r * CUT + y) * w + c * CUT) * 3;
                    x.extend(look.rgb[at..at + CUT * 3].iter().map(|v| 2.0 * (v - 0.5)));
                }
            }
        }
        let embed = self.half_lin(e, "vision_model.patch_embedder.input_proj.weight", SIGHT, values)?;
        let y = self.alloc(n * SIGHT)?;
        self.mm(&self.f32(&x)?, &embed, &y, n)?;
        let mut x = self.download(&y, n * SIGHT)?;
        // a learned position for each column and each row
        let table = "vision_model.patch_embedder.position_embedding_table";
        for (i, row) in x.chunks_exact_mut(SIGHT).enumerate() {
            for (axis, at) in [i % cols, i / cols].into_iter().enumerate() {
                let p = bf16(&e.st.read_slice(table, (axis * POSITIONS + at) * SIGHT * 2, SIGHT * 2)?);
                row.iter_mut().zip(p).for_each(|(v, p)| *v += p);
            }
        }
        let x = self.f32(&x)?;

        // 2-D rotary: each half of a head turns by one coordinate, a run of 32 at a time
        let segments = SIGHT_HEADS * 2;
        let (mut cs, mut sn) = (Vec::with_capacity(n * segments * 16), Vec::with_capacity(n * segments * 16));
        for i in 0..n {
            for segment in 0..segments {
                let at = if segment % 2 == 0 { i % cols } else { i / cols };
                for j in 0..16 {
                    let angle = at as f64 / 100f64.powf((2 * j) as f64 / 32.0);
                    cs.push(angle.cos() as f32);
                    sn.push(angle.sin() as f32);
                }
            }
        }
        let (cs, sn) = (self.f32(&cs)?, self.f32(&sn)?);
        let ones = self.f32(&vec![1.0; SIGHT_HEAD])?;
        for i in 0..SIGHT_LAYERS {
            let p = format!("vision_model.encoder.layers.{i}");
            let norm = |name: &str| self.weight(e, &format!("{p}.{name}.weight"));
            let h = self.weighted_rms(&x, &norm("input_layernorm")?, SIGHT, n)?;
            let q = self.clipped(e, &h, &format!("{p}.self_attn.q_proj"), n)?;
            let k = self.clipped(e, &h, &format!("{p}.self_attn.k_proj"), n)?;
            let v = self.clipped(e, &h, &format!("{p}.self_attn.v_proj"), n)?;
            let q = self.weighted_rms(&q, &norm("self_attn.q_norm")?, SIGHT_HEAD, n * SIGHT_HEADS)?;
            let k = self.weighted_rms(&k, &norm("self_attn.k_norm")?, SIGHT_HEAD, n * SIGHT_HEADS)?;
            let v = self.weighted_rms(&v, &ones, SIGHT_HEAD, n * SIGHT_HEADS)?;
            for buf in [&q, &k] {
                let total = n * segments * 16;
                self.k("dit_rope_split", &[(buf, 0), (&cs, 0), (&sn, 0)], &[segments as u32, 32, n as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            }
            let out = self.alloc(n * SIGHT)?;
            // every patch sees every patch
            let consts = [SIGHT_HEAD, SIGHT_HEADS, SIGHT_HEADS, n, 0, 0, n].map(|v| v as u32);
            self.k("dit_causal_attention", &[(&q, 0), (&k, 0), (&v, 0), (&out, 0)], &consts, [n as u32, SIGHT_HEADS as u32, 1], [256, 1, 1])?;
            let o = self.clipped(e, &out, &format!("{p}.self_attn.o_proj"), n)?;
            let o = self.weighted_rms(&o, &norm("post_attention_layernorm")?, SIGHT, n)?;
            self.sum_into(&x, &o, n * SIGHT)?;

            let h = self.weighted_rms(&x, &norm("pre_feedforward_layernorm")?, SIGHT, n)?;
            let gate = self.clipped(e, &h, &format!("{p}.mlp.gate_proj"), n)?;
            let up = self.clipped(e, &h, &format!("{p}.mlp.up_proj"), n)?;
            let total = n * SIGHT * 4;
            self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, super::ACT_GELU_TANH], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let hidden = self.alloc(total)?;
            self.k("dit_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let y = self.clipped(e, &hidden, &format!("{p}.mlp.down_proj"), n)?;
            let y = self.weighted_rms(&y, &norm("post_feedforward_layernorm")?, SIGHT, n)?;
            self.sum_into(&x, &y, n * SIGHT)?;
        }

        // one token per 3x3 patches: their mean, scaled up, then into the language model
        let x = self.download(&x, n * SIGHT)?;
        let side = PATCH / CUT;
        let (out_rows, out_cols) = (rows / side, cols / side);
        let mut pooled = vec![0.0f32; out_rows * out_cols * SIGHT];
        let gain = (SIGHT as f32).sqrt() / (side * side) as f32;
        for (i, patch) in x.chunks_exact(SIGHT).enumerate() {
            let to = (i / cols / side) * out_cols + i % cols / side;
            pooled[to * SIGHT..(to + 1) * SIGHT].iter_mut().zip(patch).for_each(|(p, v)| *p += v * gain);
        }
        let tokens = out_rows * out_cols;
        for row in pooled.chunks_exact_mut(SIGHT) {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / SIGHT as f32 + EPS).sqrt();
            row.iter_mut().for_each(|v| *v *= inv);
        }
        let project = self.half_lin(e, "multi_modal_projector.embedding_projection.weight", D, SIGHT)?;
        let y = self.alloc(tokens * D)?;
        self.mm(&self.f32(&pooled)?, &project, &y, tokens)?;
        self.download(&y, tokens * D)
    }

    /// `request`, written out at length.
    pub fn enhance(&self, s: &mut Session, request: &str, look: Option<&Look>, sampling: &Sampling, seed: u64) -> Result<String> {
        let path = s.enhancer.clone().context("no enhancer model: put gemma4_e2b_it_int8_convrot.safetensors in the model folder")?;
        self.gpu.release_pool_memory()?;
        self.make_room(s, ROOM)?;
        let written = (|| -> Result<String> {
            let e = TextEncoder::open(&path, false)?;
            let tokens = look.map(|l| self.picture_tokens(&e, l)).transpose()?;
            let m = self.load_enhancer(&e)?;
            let system = if look.is_some() { WRITE_FROM_PICTURE } else { WRITE_FROM_TEXT };
            let (ids, at) = conversation(&e, system, request.trim().trim_end_matches('.'), tokens.as_ref().map_or(0, |t| t.len() / D));
            let out = self.continue_text(&e, &m, &ids, tokens.as_deref().map(|t| (at, t)), sampling, seed)?;
            let text: Vec<u8> = out.iter().flat_map(|&id| e.bpe.decode_bytes(id)).collect();
            Ok(String::from_utf8_lossy(&text).trim().to_string())
        })();
        self.gpu.release_pool_memory()?;
        let written = written?;
        Ok(if written.is_empty() { request.to_string() } else { written })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// One token at a time takes the matrix-vector kernel, a run of them the GEMM: the same
    /// product, also for a width that is not a multiple of 1024.
    #[test]
    #[ignore]
    fn one_row_matches_many() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        for k in [1024usize, 1536, 3840] {
            let n = 96;
            let mut noise = Noise::new(k as u64);
            // Q8_0 blocks: a half scale and 32 bytes
            let mut w = Vec::new();
            for _ in 0..n * k / 32 {
                w.extend(half::f16::from_f32(0.01).to_bits().to_le_bytes());
                w.extend((0..32).map(|_| ((noise.uniform() * 255.0) as i32 - 127) as i8 as u8));
            }
            let lin = GpuLin { w: Lin { w: Repr::Q80(ltx.gpu.upload_bytes(&w).unwrap()), n, k }, bias: None };
            let x: Vec<f32> = (0..k).map(|_| noise.next()).collect();
            let two = ltx.f32(&[x.clone(), x.clone()].concat()).unwrap();
            let one = ltx.text_mm(&ltx.f32(&x).unwrap(), &lin, 1).unwrap();
            let many = ltx.text_mm(&two, &lin, 2).unwrap();
            let (a, b) = (ltx.download(&one, n).unwrap(), ltx.download(&many, n).unwrap());
            let (err, size) = a.iter().zip(&b).fold((0.0f64, 0.0f64), |(e, s), (a, b)| (e + f64::from(a - b).powi(2), s + f64::from(*b).powi(2)));
            eprintln!("k {k}: rel-L2 {:.5}", (err / size).sqrt());
            assert!((err / size).sqrt() < 0.01);
        }
    }

    /// `OJAS_LTX_ENHANCER` is the model file, `OJAS_LTX_DUMP` a folder with what
    /// `tools/ltx/reference_enhance.py` wrote: the pictures' pixels and tokens, the prompt
    /// ids, and the reference's greedy continuation.
    #[test]
    #[ignore]
    fn enhancer_matches_the_reference() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_LTX_ENHANCER"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let e = TextEncoder::open(&file, false).unwrap();
        let st = SafeTensors::open(&format!("{dir}/enhance.safetensors")).unwrap();
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/enhance.json")).unwrap()).unwrap();
        let pixels = st.f32("pixels").unwrap();
        let (height, width) = (576, 1056);
        assert_eq!(pixels.len(), height * width * 3);
        let want = st.f32("image_embeds").unwrap();
        let clock = std::time::Instant::now();
        let look = ltx.picture_tokens(&e, &Look { rgb: &pixels, height, width }).unwrap();
        assert_eq!(look.len(), want.len());
        let (n, d) = look.iter().zip(&want).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
        eprintln!("picture tokens: rel-L2 {:.5} in {:.1?}", (n / d).sqrt(), clock.elapsed());
        assert!((n / d).sqrt() < 0.05);

        let clock = std::time::Instant::now();
        let m = ltx.load_enhancer(&e).unwrap();
        eprintln!("model loaded in {:.1?}", clock.elapsed());
        let request = meta["request"].as_str().unwrap();
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        for (tag, picture) in [("t2v", false), ("i2v", true)] {
            let list = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect::<Vec<_>>();
            // the reference pads on the left, and holds the whole picture in one place (-1)
            let given = list(&meta[tag]["prompt_ids"]);
            let mut ids = Vec::new();
            for &id in given.iter().skip_while(|&&id| id == 0) {
                match id {
                    -1 => ids.extend(std::iter::repeat_n(0, look.len() / D)),
                    id => ids.push(id as usize),
                }
            }
            let system = meta[format!("system_{tag}")].as_str().unwrap();
            let (mine, at) = conversation(&e, system, request, if picture { look.len() / D } else { 0 });
            let same = mine.iter().zip(&ids).take_while(|(a, b)| a == b).count();
            eprintln!("{tag}: ids {} (reference {}), the first {same} equal", mine.len(), ids.len());
            let pads = given.iter().take_while(|&&id| id == 0).count();
            eprintln!("{tag}: the reference padded {pads}");
            let clock = std::time::Instant::now();
            let got = ltx.continue_text(&e, &m, &ids, picture.then_some((at, look.as_slice())), &greedy, 0).unwrap();
            let took = clock.elapsed();
            let want: Vec<usize> = list(&meta[tag]["output_ids"]).into_iter().map(|v| v as usize).filter(|id| !STOP.contains(id)).collect();
            let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            let text: Vec<u8> = got.iter().flat_map(|&id| e.bpe.decode_bytes(id)).collect();
            eprintln!("{tag}: {} tokens in {took:.1?} (reference {}), the first {same} equal", got.len(), want.len());
            eprintln!("{tag}: {}", String::from_utf8_lossy(&text));
        }
    }
}
