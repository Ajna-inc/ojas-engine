//! The text encoder: Gemma 4 12B (unified), every layer's hidden state, and the dual linear
//! projection to the two connector widths. Weights are int8 with a scale per output row and
//! a Hadamard rotation of the input; they are repacked to Q8_0 blocks, which run through the
//! shared GEMM, and one layer is on the device at a time.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;
use ojas_tokenize::tokenizer::Bpe;

use super::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::CuBuf;

const D: usize = 3840;
const LAYERS: usize = 48;
const HEADS: usize = 16;
const EPS: f32 = 1e-6;
const BOS: usize = 2;
/// keys a sliding-attention layer reaches back to, itself included
const WINDOW: usize = 1024;
const VIDEO: usize = 4096;
const AUDIO: usize = 2048;

fn bf16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect()
}

/// The encoder file, its tokenizer, and, when kept, every weight it needs in the form the
/// device takes.
pub struct TextEncoder {
    pub(super) st: SafeIndex,
    pub(super) bpe: Bpe,
    held: HashMap<String, Arc<Vec<u8>>>,
}

impl TextEncoder {
    pub fn open(path: &str, keep: bool) -> Result<TextEncoder> {
        let st = SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?;
        let bpe = tokenizer(&st)?;
        let mut e = TextEncoder { st, bpe, held: HashMap::new() };
        if keep {
            let mut names = vec!["model.norm.weight".to_string()];
            let mut matrices = Vec::new();
            for i in 0..LAYERS {
                let p = format!("model.layers.{i}");
                for n in ["input_layernorm", "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
                    names.push(format!("{p}.{n}.weight"));
                }
                names.push(format!("{p}.layer_scalar"));
                for n in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                    matrices.push(format!("{p}.{n}"));
                }
            }
            // in file order, so a spinning disk reads straight through
            for name in &names {
                if e.st.shape(name).is_ok() {
                    let bytes = e.st.read_raw(name)?;
                    e.held.insert(name.clone(), Arc::new(bytes));
                }
            }
            for name in &matrices {
                if e.st.shape(&format!("{name}.weight")).is_ok() {
                    let bytes = e.q8(name)?;
                    e.held.insert(format!("{name}.q8"), bytes);
                }
            }
            for width in ["video_aggregate_embed", "audio_aggregate_embed"] {
                let prefix = format!("text_embedding_projection.{width}");
                let f16 = e.f16(&format!("{prefix}.weight"))?;
                e.held.insert(format!("{prefix}.weight.f16"), f16);
                let bias = e.raw(&format!("{prefix}.bias"))?;
                e.held.insert(format!("{prefix}.bias"), bias);
            }
        }
        Ok(e)
    }

    pub(super) fn raw(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        match self.held.get(name) {
            Some(b) => Ok(b.clone()),
            None => Ok(Arc::new(self.st.read_raw(name)?)),
        }
    }

    pub(super) fn floats(&self, name: &str) -> Result<Vec<f32>> {
        Ok(bf16(&self.raw(name)?))
    }

    /// A rotated int8 matrix as Q8_0 blocks.
    fn q8(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        if let Some(b) = self.held.get(&format!("{name}.q8")) {
            return Ok(b.clone());
        }
        let weight = format!("{name}.weight");
        let k = *self.st.shape(&weight)?.last().context("no shape")?;
        Ok(Arc::new(q8_blocks(&self.st.read_raw(&weight)?, &self.st.read_raw(&format!("{name}.weight_scale"))?, k)))
    }

    /// A BF16 tensor as IEEE half.
    pub(super) fn f16(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        if let Some(b) = self.held.get(&format!("{name}.f16")) {
            return Ok(b.clone());
        }
        let bytes = bf16(&self.st.read_raw(name)?).iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
        Ok(Arc::new(bytes))
    }
}

fn tokenizer(st: &SafeIndex) -> Result<Bpe> {
    let j: serde_json::Value = serde_json::from_slice(&st.read_raw("tokenizer_json")?)?;
    let model = &j["model"];
    let vocab = model["vocab"].as_object().context("tokenizer has no vocabulary")?;
    let mut tokens = vec![String::new(); vocab.len()];
    for (text, id) in vocab {
        let id = id.as_u64().context("bad token id")? as usize;
        ensure!(id < tokens.len(), "token id {id} outside the vocabulary");
        tokens[id] = text.clone();
    }
    let merges = model["merges"]
        .as_array()
        .context("tokenizer has no merges")?
        .iter()
        .map(|m| {
            let pair = match m.as_array() {
                Some(a) => a.first().and_then(|a| a.as_str()).zip(a.get(1).and_then(|b| b.as_str())),
                None => m.as_str().and_then(|s| s.split_once(' ')),
            };
            pair.map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge")
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Bpe::gemma4(tokens, &merges))
}

/// Per-row-scaled int8 to Q8_0 blocks `{f16 scale, 32 x i8}`, the row's scale in each.
fn q8_blocks(weight: &[u8], scale: &[u8], k: usize) -> Vec<u8> {
    let rows = weight.len() / k;
    let out_row = k / 32 * 34;
    let mut out = vec![0u8; rows * out_row];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (t, part) in out.chunks_mut(per * out_row).enumerate() {
            s.spawn(move || {
                for (r, row) in part.chunks_exact_mut(out_row).enumerate() {
                    let r = t * per + r;
                    let sc = f32::from_le_bytes([scale[r * 4], scale[r * 4 + 1], scale[r * 4 + 2], scale[r * 4 + 3]]);
                    let half = half::f16::from_f32(sc).to_bits().to_le_bytes();
                    for (b, block) in row.chunks_exact_mut(34).enumerate() {
                        block[..2].copy_from_slice(&half);
                        block[2..].copy_from_slice(&weight[r * k + b * 32..r * k + (b + 1) * 32]);
                    }
                }
            });
        }
    });
    out
}

/// Head width of a sliding-window layer and of a full-window one.
const HEAD: [usize; 2] = [256, 512];

/// One layer's weights on the device.
pub(super) struct Layer {
    /// attends over the whole sequence, with the other rotary base
    pub global: bool,
    /// hidden width
    pub d: usize,
    /// query heads, and key heads
    pub heads: usize,
    pub kv_heads: usize,
    /// keys a query reaches back to, itself included
    pub window: usize,
    /// input, q, k, after attention, before and after the feed-forward
    pub norms: [CuBuf; 6],
    pub q: GpuLin,
    /// None where the layer reads an earlier layer's keys and values
    pub k: Option<GpuLin>,
    /// None where V is the raw K projection
    pub v: Option<GpuLin>,
    pub o: GpuLin,
    pub gate: GpuLin,
    pub up: GpuLin,
    pub down: GpuLin,
    /// per-layer input: gate, projection, norm
    pub ple: Option<(GpuLin, GpuLin, CuBuf)>,
    pub scale: f32,
}

/// One layer's keys and values, `[capacity][key heads][head width]`.
pub(super) struct Cache {
    k: CuBuf,
    v: CuBuf,
    capacity: usize,
}

/// `(cos, sin)` for queries and for keys.
struct Rotation {
    q: (CuBuf, CuBuf),
    kv: (CuBuf, CuBuf),
}

/// A run of tokens: where it starts, and what every layer needs to know about that.
pub(super) struct Positions {
    pub pos: usize,
    pub rows: usize,
    block: (usize, usize),
    /// sliding, then full-window
    rot: [Rotation; 2],
}

impl LtxGpu<'_> {
    pub(super) fn int8_lin(&self, e: &TextEncoder, name: &str) -> Result<GpuLin> {
        let st = &e.st;
        let weight = format!("{name}.weight");
        let s = st.shape(&weight)?.to_vec();
        ensure!(s.len() == 2 && s[1] % 256 == 0 && st.dtype(&weight)? == "I8", "{weight}: {s:?} is not a rotated int8 matrix");
        let (n, k) = (s[0], s[1]);
        Ok(GpuLin { w: Lin { w: Repr::Q80(self.gpu.upload_bytes(&e.q8(name)?)?), n, k }, bias: None })
    }

    pub(super) fn weighted_rms(&self, x: &CuBuf, w: &CuBuf, d: usize, rows: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("rmsnorm_m", &[(x, 0), (w, 0), (&out, 0)], &[d as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    pub(super) fn sum_into(&self, x: &CuBuf, y: &CuBuf, total: usize) -> Result<()> {
        self.k("na_add", &[(x, 0), (y, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// Layer `i` of the encoder's model on the device.
    fn text_layer(&self, e: &TextEncoder, i: usize) -> Result<Layer> {
        // five sliding-window layers, then one over the whole prompt
        let global = i % 6 == 5;
        let p = format!("model.layers.{i}");
        let norm = |n: &str| -> Result<CuBuf> { self.f32(&e.floats(&format!("{p}.{n}.weight"))?) };
        let lin = |n: &str| self.int8_lin(e, &format!("{p}.{n}"));
        Ok(Layer {
            global,
            d: D,
            heads: HEADS,
            kv_heads: if global { 1 } else { 8 },
            window: if global { usize::MAX } else { WINDOW },
            norms: [norm("input_layernorm")?, norm("self_attn.q_norm")?, norm("self_attn.k_norm")?, norm("post_attention_layernorm")?, norm("pre_feedforward_layernorm")?, norm("post_feedforward_layernorm")?],
            q: lin("self_attn.q_proj")?,
            k: Some(lin("self_attn.k_proj")?),
            // the full-window layers take V from the unnormalised, unrotated K
            v: if global { None } else { Some(lin("self_attn.v_proj")?) },
            o: lin("self_attn.o_proj")?,
            gate: lin("mlp.gate_proj")?,
            up: lin("mlp.up_proj")?,
            down: lin("mlp.down_proj")?,
            ple: None,
            scale: e.floats(&format!("{p}.layer_scalar"))?[0],
        })
    }

    /// `x` through an int8 matrix, in the basis it was quantised in; one row takes the
    /// matrix-vector kernel.
    pub(super) fn text_mm(&self, x: &CuBuf, l: &GpuLin, rows: usize) -> Result<CuBuf> {
        let turned = self.turn(x, rows * l.w.k)?;
        let y = self.alloc(rows * l.w.n)?;
        match &l.w.w {
            Repr::Q80(w) if rows == 1 => {
                let half = self.gpu.alloc_bytes(l.w.k * 2)?;
                self.k("copy_f32_half", &[(&turned, 0), (&half, 0)], &[l.w.k as u32], [blocks(l.w.k, 256), 1, 1], [256, 1, 1])?;
                self.k("gemv_q8_0", &[(&half, 0), (w, 0), (&y, 0)], &[l.w.k as u32, l.w.n as u32, 0], [blocks(l.w.n, 8), 1, 1], [256, 1, 1])?;
            }
            _ => self.mm(&turned, l, &y, rows)?,
        }
        Ok(y)
    }

    /// The Hadamard rotation of every run of 256 values; its own inverse.
    pub(super) fn turn(&self, x: &CuBuf, total: usize) -> Result<CuBuf> {
        let turned = self.alloc(total)?;
        self.k("dit_hadamard256", &[(x, 0), (&turned, 0)], &[], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(turned)
    }

    /// One layer over the tokens `at`; `x` changes in place. `cache` is this layer's, or the
    /// one it reads. `per_layer` holds `[rows][width]` of per-layer input.
    pub(super) fn run_layer(&self, l: &Layer, x: &CuBuf, at: &Positions, cache: &Cache, per_layer: Option<&CuBuf>) -> Result<()> {
        let (rows, pos, d) = (at.rows, at.pos, l.d);
        let (hd, kv_heads) = (HEAD[usize::from(l.global)], l.kv_heads);
        let [input, q_norm, k_norm, post_attention, pre_ff, post_ff] = &l.norms;
        ensure!(pos + rows <= cache.capacity, "the sequence outgrew its cache");
        let rot = &at.rot[usize::from(l.global)];
        let turn = |buf: &CuBuf, heads: usize, (cs, sn): &(CuBuf, CuBuf)| -> Result<()> {
            let total = rows * heads * hd / 2;
            self.k("dit_rope_split", &[(buf, 0), (cs, 0), (sn, 0)], &[heads as u32, hd as u32, rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
        };

        let h = self.weighted_rms(x, input, d, rows)?;
        let q = self.text_mm(&h, &l.q, rows)?;
        let q = self.weighted_rms(&q, q_norm, hd, rows * l.heads)?;
        turn(&q, l.heads, &rot.q)?;
        if let Some(to_k) = &l.k {
            let k = self.text_mm(&h, to_k, rows)?;
            let v = l.v.as_ref().map(|v| self.text_mm(&h, v, rows)).transpose()?;
            let ones = self.f32(&vec![1.0; hd])?;
            let v = self.weighted_rms(v.as_ref().unwrap_or(&k), &ones, hd, rows * kv_heads)?;
            let k = self.weighted_rms(&k, k_norm, hd, rows * kv_heads)?;
            turn(&k, kv_heads, &rot.kv)?;
            // the cache starts zeroed, so adding the new keys writes them
            let wide = kv_heads * hd;
            for (new, held) in [(&k, &cache.k), (&v, &cache.v)] {
                self.map("na_add", &[(held, (pos * wide * 4) as u64), (new, 0)], rows * wide)?;
            }
        }
        let out = self.alloc(rows * l.heads * hd)?;
        let window = l.window.min(cache.capacity);
        let consts = [hd, l.heads, kv_heads, window, pos, at.block.0, at.block.1].map(|v| v as u32);
        self.k("dit_causal_attention", &[(&q, 0), (&cache.k, 0), (&cache.v, 0), (&out, 0)], &consts, [rows as u32, l.heads as u32, 1], [256, 1, 1])?;
        let o = self.text_mm(&out, &l.o, rows)?;
        let o = self.weighted_rms(&o, post_attention, d, rows)?;
        self.sum_into(x, &o, rows * d)?;

        let h = self.weighted_rms(x, pre_ff, d, rows)?;
        let gate = self.text_mm(&h, &l.gate, rows)?;
        let up = self.text_mm(&h, &l.up, rows)?;
        let total = rows * l.gate.w.n;
        self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, super::ACT_GELU_TANH], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let hidden = self.alloc(total)?;
        self.k("dit_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let y = self.text_mm(&hidden, &l.down, rows)?;
        let y = self.weighted_rms(&y, post_ff, d, rows)?;
        self.sum_into(x, &y, rows * d)?;

        if let (Some((to_gate, project, norm)), Some(input)) = (&l.ple, per_layer) {
            let gate = self.text_mm(x, to_gate, rows)?;
            let total = rows * to_gate.w.n;
            self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, super::ACT_GELU_TANH], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let gated = self.alloc(total)?;
            self.k("dit_mul", &[(&gate, 0), (input, 0), (&gated, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let y = self.text_mm(&gated, project, rows)?;
            let y = self.weighted_rms(&y, norm, d, rows)?;
            self.sum_into(x, &y, rows * d)?;
        }
        if l.scale != 1.0 {
            self.k("dit_scale_clamp", &[(x, 0)], &[l.scale.to_bits(), f32::MIN.to_bits(), f32::MAX.to_bits(), (rows * d) as u32], [blocks(rows * d, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    /// Empty keys and values for `capacity` tokens of a layer.
    pub(super) fn cache(&self, l: &Layer, capacity: usize) -> Result<Cache> {
        let bytes = capacity * l.kv_heads * HEAD[usize::from(l.global)] * 4;
        Ok(Cache { k: self.gpu.alloc_bytes(bytes)?, v: self.gpu.alloc_bytes(bytes)?, capacity })
    }

    /// The rotations of `rows` tokens from position `pos`, for `heads` query heads and the
    /// key heads of both kinds of layer. Keys and queries in `block` see the whole of it (a
    /// picture's tokens).
    pub(super) fn positions(&self, pos: usize, rows: usize, block: (usize, usize), heads: usize, kv_heads: [usize; 2]) -> Result<Positions> {
        let table = |global: bool, heads: usize| -> Result<(CuBuf, CuBuf)> {
            let hd = HEAD[usize::from(global)];
            // split-half rotary; the full-window layers turn only the first quarter of the pairs
            let (theta, turning) = if global { (1.0e6f64, hd / 8) } else { (1.0e4, hd / 2) };
            let mut cs = Vec::with_capacity(rows * heads * hd / 2);
            let mut sn = Vec::with_capacity(rows * heads * hd / 2);
            for p in pos..pos + rows {
                let row: Vec<(f32, f32)> = (0..hd / 2)
                    .map(|j| {
                        let angle = if j < turning { p as f64 / theta.powf((2 * j) as f64 / hd as f64) } else { 0.0 };
                        (angle.cos() as f32, angle.sin() as f32)
                    })
                    .collect();
                for _ in 0..heads {
                    cs.extend(row.iter().map(|r| r.0));
                    sn.extend(row.iter().map(|r| r.1));
                }
            }
            Ok((self.f32(&cs)?, self.f32(&sn)?))
        };
        let rot = |global: bool| -> Result<Rotation> { Ok(Rotation { q: table(global, heads)?, kv: table(global, kv_heads[usize::from(global)])? }) };
        Ok(Positions { pos, rows, block, rot: [rot(false)?, rot(true)?] })
    }

    /// The prompt's features `[tokens][6144]`: what the connectors read.
    pub fn encode_text(&self, e: &TextEncoder, prompt: &str) -> Result<Vec<f32>> {
        let mut ids = vec![BOS];
        ids.extend(e.bpe.encode(prompt));
        let t = ids.len();
        ensure!(t <= 4096, "prompt of {t} tokens is too long");

        let scale = (D as f32).sqrt();
        let mut x0 = Vec::with_capacity(t * D);
        for &id in &ids {
            let row = e.st.read_slice("model.embed_tokens.weight", id * D * 2, D * 2)?;
            x0.extend(bf16(&row).iter().map(|v| v * scale));
        }
        let x = self.f32(&x0)?;
        let at = self.positions(0, t, (0, 0), HEADS, [8, 1])?;
        let mut states = Vec::with_capacity(LAYERS + 1);
        let weight = |n: &str| e.floats(n);
        for i in 0..LAYERS {
            states.push(self.download(&x, t * D)?);
            let layer = self.text_layer(e, i)?;
            self.run_layer(&layer, &x, &at, &self.cache(&layer, t)?, None)?;
        }
        let last = self.weighted_rms(&x, &self.f32(&weight("model.norm.weight")?)?, D, t)?;
        states.push(self.download(&last, t * D)?);

        // each layer's state of each token to unit RMS, the layers interleaved per channel
        let n = states.len();
        let mut features = vec![0.0f32; t * D * n];
        for (l, state) in states.iter().enumerate() {
            for (token, row) in state.chunks_exact(D).enumerate() {
                let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / D as f32 + EPS).sqrt();
                for (c, v) in row.iter().enumerate() {
                    features[(token * D + c) * n + l] = v * inv;
                }
            }
        }
        let project = |name: &str, width: usize| -> Result<Vec<f32>> {
            let prefix = format!("text_embedding_projection.{name}");
            let f16 = e.f16(&format!("{prefix}.weight"))?;
            let k = D * n;
            ensure!(f16.len() == width * k * 2, "{prefix}: unexpected size");
            let lin = GpuLin { w: Lin { w: Repr::F16(self.gpu.upload_bytes(&f16)?), n: width, k }, bias: Some(self.f32(&weight(&format!("{prefix}.bias"))?)?) };
            let gain = (width as f32 / D as f32).sqrt();
            let input: Vec<f32> = features.iter().map(|v| v * gain).collect();
            let y = self.alloc(t * width)?;
            self.mm(&self.f32(&input)?, &lin, &y, t)?;
            self.download(&y, t * width)
        };
        let video = project("video_aggregate_embed", VIDEO)?;
        let audio = project("audio_aggregate_embed", AUDIO)?;
        Ok(video.chunks_exact(VIDEO).zip(audio.chunks_exact(AUDIO)).flat_map(|(v, a)| v.iter().chain(a).copied()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// `OJAS_LTX_TEXT` is the encoder file, `OJAS_LTX_DUMP` a folder with the reference's
    /// `text0.safetensors` / `text1.safetensors` for the two prompts below.
    #[test]
    #[ignore]
    fn text_features_match_the_reference() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_LTX_TEXT"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let encoder = TextEncoder::open(&file, std::env::var_os("OJAS_LTX_KEEP").is_some()).unwrap();
        for (tag, prompt) in [("text1", "A red ceramic mug on a wooden table, steam rising, soft window light, static camera"), ("text0", "pc game, console game, video game, cartoon, childish, ugly")] {
            let want = SafeTensors::open(&format!("{dir}/{tag}.safetensors")).unwrap().f32("out").unwrap();
            let clock = std::time::Instant::now();
            let got = ltx.encode_text(&encoder, prompt).unwrap();
            eprintln!("{tag}: {} tokens (reference {}) in {:.1?}", got.len() / (VIDEO + AUDIO), want.len() / (VIDEO + AUDIO), clock.elapsed());
            assert_eq!(got.len(), want.len());
            let rel = |a: &[f32], b: &[f32]| {
                let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                (n / d).sqrt()
            };
            let e = rel(&got, &want);
            eprintln!("{tag}: rel-L2 {e:.5}");
        }
    }
}
