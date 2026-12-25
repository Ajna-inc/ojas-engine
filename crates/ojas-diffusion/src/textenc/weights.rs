//! An encoder's weight file, as the reference implementation ships it: matrices in BF16/F16, or int8 with a
//! scale per output row and a Hadamard rotation of the input.

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;
use ojas_tokenize::Unigram;

/// How a matrix is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Float,
    /// `W = scale[row] * q`, and when `rotated` the stored rows are the Hadamard rotation
    /// of the real ones, so inputs are rotated to meet them.
    Int8 { rotated: bool },
}

/// The stack's shape, read from the tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub layers: usize,
    /// Hidden width.
    pub d: usize,
    pub heads: usize,
    /// Key heads.
    pub kv_heads: usize,
    /// Head width.
    pub hd: usize,
    /// Feed-forward width.
    pub ffn: usize,
}

pub struct Weights {
    pub st: SafeIndex,
    /// A T5-family encoder (UMT5 for Wan, T5-XXL for Flux.1): `encoder.block.*` names.
    pub umt5: bool,
    /// T5-XXL keeps one relative position table, in block 0, for every layer; UMT5 has one
    /// a layer.
    pub shared_bias: bool,
    /// What the language model's tensor names start with (Qwen).
    pub prefix: &'static str,
    pub shape: Shape,
}

fn widen(dtype: &str, b: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "BF16" => b.as_chunks::<2>().0.iter().map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16)).collect(),
        "F16" => b.as_chunks::<2>().0.iter().map(|&c| half(u16::from_le_bytes(c))).collect(),
        "F32" => b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        "F8_E4M3" => b.iter().map(|&c| crate::wan::e4m3(c)).collect(),
        t => anyhow::bail!("a float tensor of dtype {t}"),
    })
}

fn half(h: u16) -> f32 {
    let (sign, exp, man) = (u32::from(h >> 15) << 31, u32::from(h >> 10) & 31, u32::from(h) & 1023);
    f32::from_bits(match exp {
        0 => sign | (man as f32 * 2f32.powi(-24)).to_bits(),
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    })
}

/// The Sylvester-Hadamard rotation of every run of 256 values, scaled to be orthogonal: its
/// own inverse. The order of the sums is the device kernel's.
pub fn hadamard256(x: &mut [f32]) {
    for run in x.as_chunks_mut::<256>().0 {
        let mut from = *run;
        for stride in [1, 4, 16, 64] {
            let mut to = [0.0f32; 256];
            for (i, out) in to.iter_mut().enumerate() {
                let p = (i / stride) % 4;
                let first = i - p * stride;
                let s = from[first] + from[first + stride] + from[first + 2 * stride] + from[first + 3 * stride];
                *out = 0.5 * s - from[first + (3 - p) * stride];
            }
            from = to;
        }
        *run = from;
    }
}

impl Weights {
    pub fn open(path: &str) -> Result<Weights> {
        let st = SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?;
        let umt5 = st.contains("shared.weight");
        let prefix = if st.contains("model.language_model.norm.weight") || st.contains("model.language_model.layers.0.self_attn.q_proj.weight") {
            "model.language_model."
        } else {
            "model."
        };
        let shared_bias = umt5 && !st.contains("encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight");
        let mut w = Weights { st, umt5, shared_bias, prefix, shape: Shape { layers: 0, d: 0, heads: 0, kv_heads: 0, hd: 0, ffn: 0 } };
        let mut layers = 0;
        while w.st.contains(&format!("{}.weight", w.linear(layers, "q"))) {
            layers += 1;
        }
        ensure!(layers > 0, "{path}: no text encoder layers");
        let dims = |name: String| -> Result<Vec<usize>> { Ok(w.st.shape(&name)?.to_vec()) };
        let q = dims(format!("{}.weight", w.linear(0, "q")))?;
        let k = dims(format!("{}.weight", w.linear(0, "k")))?;
        let up = dims(format!("{}.weight", w.linear(0, "up")))?;
        let (heads, kv_heads, hd) = if umt5 {
            let table = dims(w.relative_bias(0))?;
            ensure!(table[0] == 32 && q[0] % table[1] == 0, "a relative bias of {table:?}");
            (table[1], table[1], q[0] / table[1])
        } else {
            let hd = dims(format!("{}layers.0.self_attn.q_norm.weight", w.prefix))?[0];
            ensure!(q[0] % hd == 0 && k[0] % hd == 0, "projections of {} and {} rows with heads {hd} wide", q[0], k[0]);
            (q[0] / hd, k[0] / hd, hd)
        };
        ensure!(heads % kv_heads == 0 && k[0] == kv_heads * hd, "{heads} heads over {kv_heads} key heads");
        w.shape = Shape { layers, d: q[1], heads, kv_heads, hd, ffn: up[0] };
        Ok(w)
    }

    /// The name of layer `i`'s matrix: `q`, `k`, `v`, `o`, `gate`, `up` or `down`.
    pub fn linear(&self, i: usize, which: &str) -> String {
        if self.umt5 {
            let p = format!("encoder.block.{i}.layer");
            match which {
                "gate" => format!("{p}.1.DenseReluDense.wi_0"),
                "up" => format!("{p}.1.DenseReluDense.wi_1"),
                "down" => format!("{p}.1.DenseReluDense.wo"),
                _ => format!("{p}.0.SelfAttention.{which}"),
            }
        } else {
            let p = format!("{}layers.{i}", self.prefix);
            match which {
                "gate" | "up" | "down" => format!("{p}.mlp.{which}_proj"),
                _ => format!("{p}.self_attn.{which}_proj"),
            }
        }
    }

    /// The norm before layer `i`'s attention, and the one before its feed-forward.
    pub fn norms(&self, i: usize) -> [String; 2] {
        if self.umt5 {
            [0, 1].map(|s| format!("encoder.block.{i}.layer.{s}.layer_norm.weight"))
        } else {
            ["input_layernorm", "post_attention_layernorm"].map(|n| format!("{}layers.{i}.{n}.weight", self.prefix))
        }
    }

    pub fn relative_bias(&self, i: usize) -> String {
        let i = if self.shared_bias { 0 } else { i };
        format!("encoder.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight")
    }

    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        if self.st.dtype(name)? == "F8_E4M3" {
            // a weight times its scale, when the file has one
            return crate::wan::read(&self.st, name);
        }
        widen(self.st.dtype(name)?, &self.st.read_raw(name)?)
    }

    /// How `{name}.weight` is stored.
    pub fn kind(&self, name: &str) -> Result<Kind> {
        let weight = format!("{name}.weight");
        if self.st.dtype(&weight)? != "I8" {
            return Ok(Kind::Float);
        }
        let conf: serde_json::Value = serde_json::from_slice(&self.st.read_raw(&format!("{name}.reference_quant"))?)?;
        ensure!(conf["format"] == "int8_tensorwise", "{name}: quantization {conf}");
        let rotated = conf["convrot"].as_bool().unwrap_or(false);
        ensure!(!rotated || conf["convrot_groupsize"].as_u64().unwrap_or(256) == 256, "{name}: {conf}");
        Ok(Kind::Int8 { rotated })
    }

    /// `{name}.weight` as `[n][k]` floats, in the basis of its inputs.
    pub fn matrix(&self, name: &str) -> Result<Vec<f32>> {
        let weight = format!("{name}.weight");
        match self.kind(name)? {
            Kind::Float => self.floats(&weight),
            Kind::Int8 { rotated } => {
                let [n, k] = self.st.shape(&weight)?[..] else { anyhow::bail!("{weight} is not a matrix") };
                let scale = self.floats(&format!("{name}.weight_scale"))?;
                ensure!(scale.len() == n, "{name}: {} scales for {n} rows", scale.len());
                let raw = self.st.read_raw(&weight)?;
                let mut out: Vec<f32> = raw.iter().enumerate().map(|(i, &v)| f32::from(v as i8) * scale[i / k]).collect();
                if rotated {
                    ensure!(k % 256 == 0, "{name}: a width of {k} is not made of runs of 256");
                    hadamard256(&mut out);
                }
                Ok(out)
            }
        }
    }

    /// Whether the file carries its SentencePiece model (UMT5's do, T5-XXL's do not).
    pub fn has_spiece(&self) -> bool {
        self.st.contains("spiece_model")
    }

    /// A SentencePiece model file (`spiece.model`).
    pub fn spiece_file(path: &str) -> Result<Unigram> {
        Unigram::from_spm(&std::fs::read(path).with_context(|| format!("reading {path}"))?).with_context(|| format!("{path} is not a SentencePiece model"))
    }

    /// UMT5's tokenizer: the SentencePiece model the file carries.
    pub fn spiece(&self) -> Result<Unigram> {
        Unigram::from_spm(&self.st.read_raw("spiece_model")?).context("spiece_model is not a SentencePiece model")
    }

    /// The embeddings of `ids`, `[ids][d]`; only those rows are read.
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let name = if self.umt5 { "shared".to_string() } else { format!("{}embed_tokens", self.prefix) };
        let weight = format!("{name}.weight");
        let [vocab, d] = self.st.shape(&weight)?[..] else { anyhow::bail!("{weight} is not a matrix") };
        let dtype = self.st.dtype(&weight)?;
        let kind = self.kind(&name)?;
        let scale = match kind {
            Kind::Int8 { .. } => Some(self.floats(&format!("{name}.weight_scale"))?),
            Kind::Float => None,
        };
        let size = match dtype {
            "I8" | "F8_E4M3" => 1,
            "F32" => 4,
            _ => 2,
        };
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            let id = id as usize;
            ensure!(id < vocab, "token id {id} outside the {vocab} embeddings");
            let row = self.st.read_slice(&weight, id * d * size, d * size)?;
            match &scale {
                Some(scale) => {
                    let at = out.len();
                    out.extend(row.iter().map(|&v| f32::from(v as i8) * scale[id]));
                    if kind == (Kind::Int8 { rotated: true }) {
                        ensure!(d % 256 == 0, "{name}: a width of {d} is not made of runs of 256");
                        hadamard256(&mut out[at..]);
                    }
                }
                None if dtype == "F8_E4M3" => {
                    let scale = crate::wan::weight_scale(&self.st, &name)?;
                    out.extend(widen(dtype, &row)?.into_iter().map(|v| v * scale));
                }
                None => out.extend(widen(dtype, &row)?),
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rotation_is_its_own_inverse_and_keeps_length() {
        let x: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0).collect();
        let mut y = x.clone();
        hadamard256(&mut y);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((norm(&y) - norm(&x)).abs() < 1e-3 * norm(&x));
        hadamard256(&mut y);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn half_floats_widen() {
        assert_eq!([0x3c00, 0xc000, 0x0001, 0x7bff].map(half), [1.0, -2.0, 2f32.powi(-24), 65504.0]);
    }
}
