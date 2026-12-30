//! An encoder's weight file, as the reference pipeline ships it: matrices in BF16/F16, or int8 with a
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
    /// Qwen2 has a bias on Q, K and V, and no norm of either's heads.
    pub qkv_bias: bool,
    /// Qwen3.5's linear-attention layers, when the stack has them.
    pub hybrid: Option<Hybrid>,
}

/// What Qwen3.5's gated delta-rule layers are made of, read from the tensors of the first one.
/// Every `interval`-th layer (the last of each run) is full attention instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hybrid {
    pub interval: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
}

impl Hybrid {
    /// Rows of the fused convolution input: q, k and v.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }
}

impl Shape {
    /// Whether layer `i` is a linear-attention layer.
    pub fn is_linear(&self, i: usize) -> bool {
        self.hybrid.is_some_and(|h| (i + 1) % h.interval != 0)
    }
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
    /// A Gemma stack: which generation.
    pub gemma: Option<Gemma>,
}

/// The generations of Gemma stack the encoders run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma {
    /// Four norms a block, no norms on queries and keys.
    Two,
    /// Norms on queries and keys, local and global layers.
    Three,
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
        Weights::open_prefixed(path, "")
    }

    /// An encoder whose tensors a checkpoint keeps under `prefix` (`text_encoders.t5xxl.transformer.`).
    pub fn open_prefixed(path: &str, prefix: &str) -> Result<Weights> {
        let st = SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?;
        let st = if prefix.is_empty() { st } else { st.without_prefix(prefix) };
        let umt5 = st.contains("shared.weight");
        let prefix = if st.contains("model.language_model.norm.weight") || st.contains("model.language_model.layers.0.self_attn.q_proj.weight") {
            "model.language_model."
        } else {
            "model."
        };
        let shared_bias = umt5 && !st.contains("encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight");
        let gemma = (!umt5 && st.contains(&format!("{prefix}layers.0.pre_feedforward_layernorm.weight")))
            .then(|| if st.contains(&format!("{prefix}layers.0.self_attn.q_norm.weight")) { Gemma::Three } else { Gemma::Two });
        let mut w = Weights { st, umt5, shared_bias, prefix, shape: Shape { layers: 0, d: 0, heads: 0, kv_heads: 0, hd: 0, ffn: 0, qkv_bias: false, hybrid: None }, gemma };
        let hybrid = !umt5 && gemma.is_none() && w.st.contains(&format!("{prefix}layers.0.linear_attn.A_log"));
        let mut layers = 0;
        if hybrid {
            while w.st.contains(&format!("{prefix}layers.{layers}.input_layernorm.weight")) {
                layers += 1;
            }
        } else {
            while w.st.contains(&format!("{}.weight", w.linear(layers, "q"))) {
                layers += 1;
            }
        }
        ensure!(layers > 0, "{path}: no text encoder layers");
        let dims = |w: &Weights, name: String| -> Result<Vec<usize>> { Ok(w.st.shape(&name)?.to_vec()) };
        // the first full-attention layer: 0 in a plain stack, the last of the first run in Qwen3.5
        let first = if hybrid {
            (0..layers).find(|i| w.st.contains(&format!("{}.weight", w.linear(*i, "q")))).context("a hybrid stack with no full-attention layer")?
        } else {
            0
        };
        let q = dims(&w, format!("{}.weight", w.linear(first, "q")))?;
        let k = dims(&w, format!("{}.weight", w.linear(first, "k")))?;
        let up = dims(&w, format!("{}.weight", w.linear(first, "up")))?;
        let qkv_bias = !umt5 && w.st.contains(&format!("{}.bias", w.linear(first, "q")));
        let (heads, kv_heads, hd) = if umt5 {
            let table = dims(&w, w.relative_bias(0))?;
            ensure!(table[0] == 32 && q[0] % table[1] == 0, "a relative bias of {table:?}");
            (table[1], table[1], q[0] / table[1])
        } else if gemma == Some(Gemma::Two) {
            // The reference pipeline's Gemma-2 configuration: heads of 256
            ensure!(q[0] % 256 == 0 && k[0] % 256 == 0, "projections of {} and {} rows with heads 256 wide", q[0], k[0]);
            (q[0] / 256, k[0] / 256, 256)
        } else {
            // Qwen3 norms each head; Qwen2 does not, and its heads are 128 wide
            let norm = format!("{}layers.{first}.self_attn.q_norm.weight", w.prefix);
            let hd = if w.st.contains(&norm) { dims(&w, norm)?[0] } else { 128 };
            // Qwen3.5's query projection holds a gate beside each head
            let q_rows = if hybrid { q[0] / 2 } else { q[0] };
            ensure!(q_rows % hd == 0 && k[0] % hd == 0, "projections of {} and {} rows with heads {hd} wide", q[0], k[0]);
            (q_rows / hd, k[0] / hd, hd)
        };
        ensure!(heads % kv_heads == 0 && k[0] == kv_heads * hd, "{heads} heads over {kv_heads} key heads");
        let hybrid = if hybrid {
            let conv = dims(&w, format!("{prefix}layers.0.linear_attn.conv1d.weight"))?;
            let z = dims(&w, format!("{prefix}layers.0.linear_attn.in_proj_z.weight"))?;
            let b = dims(&w, format!("{prefix}layers.0.linear_attn.in_proj_b.weight"))?;
            let a = dims(&w, format!("{prefix}layers.0.linear_attn.A_log"))?;
            let value_heads = b[0];
            ensure!(a == [value_heads] && z[0] % value_heads == 0 && conv.len() == 3 && conv[1] == 1, "linear attention tensors z {z:?}, b {b:?}, A_log {a:?}, conv {conv:?}");
            // Qwen3.5 keeps key and value heads of one width
            let (value_dim, key_dim) = (z[0] / value_heads, z[0] / value_heads);
            let key_heads = conv[0].checked_sub(z[0]).filter(|r| r % (2 * key_dim) == 0).map(|r| r / (2 * key_dim)).context("a convolution that is not q, k and v wide")?;
            ensure!(key_heads > 0 && value_heads % key_heads == 0, "{value_heads} value heads over {key_heads} key heads");
            Some(Hybrid { interval: first + 1, key_heads, value_heads, key_dim, value_dim, conv_kernel: conv[2] })
        } else {
            None
        };
        w.shape = Shape { layers, d: q[1], heads, kv_heads, hd, ffn: up[0], qkv_bias, hybrid };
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

    /// The names (without `.weight`) of every matrix layer `i` multiplies by: attention's, then the feed-forward's.
    pub fn matrices(&self, i: usize) -> Vec<String> {
        if self.shape.is_linear(i) {
            let a = |n: &str| format!("{}layers.{i}.linear_attn.{n}", self.prefix);
            vec![a("in_proj_qkv"), a("in_proj_z"), a("out_proj"), self.linear(i, "gate"), self.linear(i, "up"), self.linear(i, "down")]
        } else {
            ["q", "k", "v", "o", "gate", "up", "down"].map(|which| self.linear(i, which)).to_vec()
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

    /// A Gemma block's four norms, in the order they act: before attention, after it (before
    /// the residual add), before the feed-forward, after it.
    pub fn gemma_norms(&self, i: usize) -> [String; 4] {
        ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"].map(|n| format!("{}layers.{i}.{n}.weight", self.prefix))
    }

    /// A weight of a norm with its `+1` (Gemma's RMSNorm scales by `1 + w`).
    pub fn plus_one(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.floats(name)?.into_iter().map(|v| v + 1.0).collect())
    }

    /// Gemma's tokenizer, which the file carries.
    pub fn gemma_spiece(&self) -> Result<crate::textenc::gemma::GemmaTokenizer> {
        crate::textenc::gemma::GemmaTokenizer::from_model(&self.st.read_raw("spiece_model")?)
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
        let conf: serde_json::Value = serde_json::from_slice(&self.st.read_raw(&format!("{name}.comfy_quant"))?)?;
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

    /// The embeddings of `ids` times `sqrt(d)`, as Gemma takes them in.
    pub fn embed_scaled(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = self.embed(ids)?;
        let scale = (self.shape.d as f32).sqrt();
        out.iter_mut().for_each(|v| *v *= scale);
        Ok(out)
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
