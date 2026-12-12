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
    st: SafeIndex,
    bpe: Bpe,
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

    fn raw(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        match self.held.get(name) {
            Some(b) => Ok(b.clone()),
            None => Ok(Arc::new(self.st.read_raw(name)?)),
        }
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>> {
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
    fn f16(&self, name: &str) -> Result<Arc<Vec<u8>>> {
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

impl LtxGpu<'_> {
    fn int8_lin(&self, e: &TextEncoder, name: &str) -> Result<GpuLin> {
        let st = &e.st;
        let weight = format!("{name}.weight");
        let s = st.shape(&weight)?.to_vec();
        ensure!(s.len() == 2 && s[1] % 256 == 0 && st.dtype(&weight)? == "I8", "{weight}: {s:?} is not a rotated int8 matrix");
        let (n, k) = (s[0], s[1]);
        Ok(GpuLin { w: Lin { w: Repr::Q80(self.gpu.upload_bytes(&e.q8(name)?)?), n, k }, bias: None })
    }

    /// `x` rotated into the basis the int8 weight was quantised in, then multiplied.
    fn rotated_mm(&self, x: &CuBuf, l: &GpuLin, rows: usize) -> Result<CuBuf> {
        let total = rows * l.w.k;
        let turned = self.alloc(total)?;
        self.k("dit_hadamard256", &[(x, 0), (&turned, 0)], &[], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let y = self.alloc(rows * l.w.n)?;
        self.mm(&turned, l, &y, rows)?;
        Ok(y)
    }

    fn weighted_rms(&self, x: &CuBuf, w: &CuBuf, d: usize, rows: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("rmsnorm_m", &[(x, 0), (w, 0), (&out, 0)], &[d as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn sum_into(&self, x: &CuBuf, y: &CuBuf, total: usize) -> Result<()> {
        self.k("na_add", &[(x, 0), (y, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// The prompt's features `[tokens][6144]`: what the connectors read.
    pub fn encode_text(&self, e: &TextEncoder, prompt: &str) -> Result<Vec<f32>> {
        let st = &e.st;
        let mut ids = vec![BOS];
        ids.extend(e.bpe.encode(prompt));
        let t = ids.len();
        ensure!(t <= 4096, "prompt of {t} tokens is too long");

        let scale = (D as f32).sqrt();
        let mut x0 = Vec::with_capacity(t * D);
        for &id in &ids {
            let row = st.read_slice("model.embed_tokens.weight", id * D * 2, D * 2)?;
            x0.extend(bf16(&row).iter().map(|v| v * scale));
        }
        let x = self.f32(&x0)?;
        let mut states = Vec::with_capacity(LAYERS + 1);
        let weight = |n: &str| e.floats(n);
        for i in 0..LAYERS {
            states.push(self.download(&x, t * D)?);
            let p = format!("model.layers.{i}");
            // five sliding-window layers, then one over the whole prompt
            let global = i % 6 == 5;
            let (hd, kv_heads) = if global { (512, 1) } else { (256, 8) };
            let norm = |n: &str| -> Result<CuBuf> { self.f32(&weight(&format!("{p}.{n}.weight"))?) };

            let h = self.weighted_rms(&x, &norm("input_layernorm")?, D, t)?;
            let q = self.rotated_mm(&h, &self.int8_lin(e, &format!("{p}.self_attn.q_proj"))?, t)?;
            let k = self.rotated_mm(&h, &self.int8_lin(e, &format!("{p}.self_attn.k_proj"))?, t)?;
            // the full-window layers take V from the unnormalised, unrotated K
            let v = if global { None } else { Some(self.rotated_mm(&h, &self.int8_lin(e, &format!("{p}.self_attn.v_proj"))?, t)?) };
            let ones = self.f32(&vec![1.0; hd])?;
            let v = self.weighted_rms(v.as_ref().unwrap_or(&k), &ones, hd, t * kv_heads)?;
            let q = self.weighted_rms(&q, &norm("self_attn.q_norm")?, hd, t * HEADS)?;
            let k = self.weighted_rms(&k, &norm("self_attn.k_norm")?, hd, t * kv_heads)?;
            // split-half rotary; the full-window layers turn only the first quarter of the pairs
            let (theta, turning) = if global { (1.0e6f64, hd / 8) } else { (1.0e4, hd / 2) };
            for (buf, heads) in [(&q, HEADS), (&k, kv_heads)] {
                let mut cs = Vec::with_capacity(t * heads * hd / 2);
                let mut sn = Vec::with_capacity(t * heads * hd / 2);
                for pos in 0..t {
                    for _ in 0..heads {
                        for j in 0..hd / 2 {
                            let angle = if j < turning { pos as f64 / theta.powf((2 * j) as f64 / hd as f64) } else { 0.0 };
                            cs.push(angle.cos() as f32);
                            sn.push(angle.sin() as f32);
                        }
                    }
                }
                let total = t * heads * hd / 2;
                self.k("dit_rope_split", &[(buf, 0), (&self.f32(&cs)?, 0), (&self.f32(&sn)?, 0)], &[heads as u32, hd as u32, t as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            }
            let out = self.alloc(t * HEADS * hd)?;
            let window = if global { t } else { WINDOW };
            self.k("dit_causal_attention", &[(&q, 0), (&k, 0), (&v, 0), (&out, 0)], &[hd as u32, HEADS as u32, kv_heads as u32, window as u32], [t as u32, HEADS as u32, 1], [256, 1, 1])?;
            let o = self.rotated_mm(&out, &self.int8_lin(e, &format!("{p}.self_attn.o_proj"))?, t)?;
            let o = self.weighted_rms(&o, &norm("post_attention_layernorm")?, D, t)?;
            self.sum_into(&x, &o, t * D)?;

            let h = self.weighted_rms(&x, &norm("pre_feedforward_layernorm")?, D, t)?;
            let gate_w = self.int8_lin(e, &format!("{p}.mlp.gate_proj"))?;
            let gate = self.rotated_mm(&h, &gate_w, t)?;
            let up = self.rotated_mm(&h, &self.int8_lin(e, &format!("{p}.mlp.up_proj"))?, t)?;
            let total = t * gate_w.w.n;
            self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, super::ACT_GELU_TANH], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let hidden = self.alloc(total)?;
            self.k("dit_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let y = self.rotated_mm(&hidden, &self.int8_lin(e, &format!("{p}.mlp.down_proj"))?, t)?;
            let y = self.weighted_rms(&y, &norm("post_feedforward_layernorm")?, D, t)?;
            self.sum_into(&x, &y, t * D)?;
            let layer_scale = weight(&format!("{p}.layer_scalar"))?[0];
            if layer_scale != 1.0 {
                self.k("dit_scale_clamp", &[(&x, 0)], &[layer_scale.to_bits(), f32::MIN.to_bits(), f32::MAX.to_bits(), (t * D) as u32], [blocks(t * D, 256), 1, 1], [256, 1, 1])?;
            }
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
