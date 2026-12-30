//! Bidirectional text encoders and the ModernBERT marker decision head (Laya), as data.
//!
//! Three block layouts share one description. [`Layout::Fused`] is ModernBERT's;
//! [`Layout::Split`] is a decoder-style stack (separate Q/K/V projections with
//! grouped-query heads, RMSNorm, sandwich norms, per-layer inputs) whose file declares
//! `<arch>.attention.causal = false`, such as a Gemma 4 stack trained as an embedder;
//! [`Layout::Post`] is the original BERT block (learned absolute positions, biased
//! projections, LayerNorm after each residual add), which RoBERTa and XLM-RoBERTa share.
//! Which one a file is follows from its tensors, not its name.
//!
//! [`ClassifierSpec`] describes a classification head over the first token, the part
//! that makes an encoder a cross-encoder reranker or a text classifier.
//!
//! Shapes are checked against the tensors here, so a truncated or foreign file fails
//! with a key name rather than inside graph construction.

use anyhow::{anyhow, bail, ensure, Result};
use ojas_formats::gguf::{Gguf, Meta};

/// A bidirectional text encoder, read from the same GGUF keys the reference reads. It
/// runs through its own entry on each backend (`ojas-models/src/decoder/text_encoder.rs`,
/// and for the fused layout `ojas-cuda/src/bert.rs`), not the decoder graph, because it
/// has no KV cache, no causal mask and no LM head.
#[derive(Clone, Debug)]
pub struct TextEncoderSpec {
    pub d: u32,
    pub layers: u32,
    pub n_head: u32,
    /// Head width; for a split layout whose layers differ, the widest.
    pub hd: u32,
    /// Per half of the gated MLP: `ffn_up` produces `2 * ffn` columns.
    pub ffn: u32,
    pub eps: f32,
    /// RoPE base of the global-attention layers.
    pub rope_base: f32,
    /// RoPE base of the sliding-window layers.
    pub rope_base_local: f32,
    /// Keys a local layer's query sees on each side: `|i - j| <= window`.
    /// `attention.sliding_window` is the full width (128), this is half of it.
    pub window: u32,
    /// Layer `l` is local when `l % swa_pattern != 0` (the reference's dense-first
    /// rule); 0 means every layer is global.
    pub swa_pattern: u32,
    pub max_positions: u32,
    /// The decision head read at marker tokens, when the file carries one.
    pub marker_head: Option<MarkerHeadSpec>,
    /// How per-token states become one vector per sequence (`<arch>.pooling_type`).
    pub pooling: Pooling,
    /// Linear maps applied to the pooled vector, in order (`dense_2`, then `dense_3`).
    pub dense: Vec<Dense>,
    pub layout: Layout,
}

impl TextEncoderSpec {
    pub fn is_local(&self, layer: usize) -> bool {
        match &self.layout {
            Layout::Split(s) => self.window > 0 && s.layers.get(layer).is_some_and(|l| l.local),
            Layout::Post | Layout::Nomic => false,
            Layout::Fused => self.swa_pattern > 0 && self.window > 0 && !(layer as u32).is_multiple_of(self.swa_pattern),
        }
    }

    /// Every head width the layers use, ascending and without repeats.
    pub fn head_dims(&self) -> Vec<u32> {
        let mut v: Vec<u32> = match &self.layout {
            Layout::Split(s) => s.layers.iter().map(|l| l.hd).collect(),
            Layout::Fused | Layout::Post | Layout::Nomic => vec![self.hd],
        };
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Width of the sentence vector: the last dense map's output, else the hidden width.
    pub fn output_width(&self) -> u32 {
        self.dense.last().map_or(self.d, |m| m.n_out)
    }
}

/// Whether a file is a bidirectional text encoder rather than a decoder: it declares
/// non-causal attention, whatever its block layout. ModernBERT files predate the key
/// in some conversions.
pub fn is_text_encoder(g: &Gguf) -> bool {
    let arch = g.arch();
    arch == "modern-bert" || g.meta_bool(&format!("{arch}.attention.causal")) == Some(false)
}

/// The reference's pooling enum (`<arch>.pooling_type`): 0 none, 1 mean, 2 first token
/// (CLS), 3 last token, 4 rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// The file declares none; per-token states are the output.
    None,
    Mean,
    Cls,
    Last,
    /// The states feed a classification head ([`ClassifierSpec`]), not a sentence vector.
    Rank,
}

/// One linear map over the pooled vector, `[n_in] -> [n_out]`, without bias.
#[derive(Clone, Debug)]
pub struct Dense {
    pub tensor: String,
    pub n_in: u32,
    pub n_out: u32,
}

/// The block layout of the encoder.
#[derive(Clone, Debug)]
pub enum Layout {
    /// ModernBERT: one fused `attn_qkv` projection, LayerNorm without bias (none before
    /// layer 0's attention), a gated MLP over one fused `ffn_up` with the first half
    /// activated by erf GELU, uniform heads, and layer `l` local when
    /// `l % swa_pattern != 0`.
    Fused,
    Split(SplitStack),
    /// BERT, RoBERTa, XLM-RoBERTa: per block
    ///
    /// ```text
    /// x = norm(x + attn_output(attention(attn_q(x), attn_k(x), attn_v(x))))
    /// x = norm(x + ffn_down(gelu(ffn_up(x))))
    /// ```
    ///
    /// over `norm(token + position + type)`, every projection and LayerNorm biased, no
    /// final norm. Positions are rows of `position_embd.weight`, row 0 for the first
    /// token: a conversion drops the rows a padding offset leaves unused.
    Post,
    /// nomic-bert: the BERT block's post-norm residual structure with rotary positions
    /// (no position table), one fused bias-free `attn_qkv`, and a SwiGLU MLP over
    /// separate `ffn_gate` and `ffn_up`:
    ///
    /// ```text
    /// x = norm(x + attn_output(attention(rope(qkv(x)))))
    /// x = norm(x + ffn_down(silu(ffn_gate(x)) * ffn_up(x)))
    /// ```
    ///
    /// over `norm(token + type)`; the rotation is the NEOX one at `rope.freq_base`.
    Nomic,
}

/// A decoder-style stack run bidirectionally: per block
///
/// ```text
/// h = rms(x);  x += post_attn_norm(o_proj(attention(rope(qk_norm(q, k)), v_norm(v))))
/// h = rms(x);  x += post_ffw_norm(down(act(gate(h)) * up(h)))
/// x += post_norm(proj(act(inp_gate(x)) * ple[l]))        (with per-layer inputs)
/// x *= layer_scale[l]
/// ```
///
/// with the embedding scaled by `embed_scale` and, when per-layer inputs are present,
/// `ple = rms(per_layer_model_proj(x0) / sqrt(d))` split into one `ple_width` slice
/// per layer.
#[derive(Clone, Debug)]
pub struct SplitStack {
    pub layers: Vec<SplitLayer>,
    pub embed_scale: f32,
    /// Activation of the MLP gate and of the per-layer input gate.
    pub act: crate::Act,
    /// Weighted per-head RMSNorm on Q and K (`attn_q_norm`, `attn_k_norm`).
    pub qk_norm: bool,
    /// Per-head RMSNorm without a weight on V.
    pub v_norm: bool,
    /// Attention logits are not scaled (Q and K are RMS-normed); otherwise `1/sqrt(hd)`.
    pub unit_scale: bool,
    /// RMSNorm on each sub-block's output before its residual add (`post_attention_norm`,
    /// `post_ffw_norm`).
    pub sandwich: bool,
    /// Width of each layer's per-layer input when the file carries them.
    pub ple_width: Option<u32>,
    /// Each block's output is multiplied by `blk.N.layer_output_scale`.
    pub layer_scale: bool,
}

/// Attention geometry of one split-layout layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitLayer {
    pub n_kv: u32,
    pub hd: u32,
    /// Sliding-window layer: keys within `window` of the query on each side.
    pub local: bool,
    pub rope_base: f32,
}

/// Geometry of a decision head read at marker tokens: the encoder's last `blocks`
/// blocks are the reference framework `nn.TransformerEncoderLayer` blocks (pre-norm, ReLU, biased,
/// no RoPE) over the encoder output plus a per-question-type embedding
/// (`token_types`), followed by a scorer (`cls.*`).
#[derive(Clone, Debug)]
pub struct MarkerHeadSpec {
    /// Index of the first head block; the encoder blocks are the ones before it.
    pub first: u32,
    pub blocks: u32,
    pub n_head: u32,
    pub ffn: u32,
    pub eps: f32,
}

impl TextEncoderSpec {
    /// The `<arch>.*` encoder keys, and the `<arch>.decision.*` keys of a decision
    /// head over the last blocks. Shapes are checked against the tensors here, so a
    /// truncated or foreign file fails with a key name rather than inside graph
    /// construction.
    pub fn from_gguf(g: &Gguf) -> Result<TextEncoderSpec> {
        if g.tensors.contains_key("blk.0.ffn_gate.weight") && g.tensors.contains_key("blk.0.layer_output_norm.weight")
            && g.tensors.contains_key("blk.0.attn_qkv.weight") {
            return Self::nomic_from_gguf(g);
        }
        if g.tensors.contains_key("position_embd.weight") && g.tensors.contains_key("blk.0.layer_output_norm.weight") {
            return Self::post_from_gguf(g);
        }
        if g.tensors.contains_key("blk.0.attn_q.weight") && !g.tensors.contains_key("blk.0.attn_qkv.weight") {
            return Self::split_from_gguf(g);
        }
        let arch = g.arch();
        let mu = |k: &str| g.meta_u32(&format!("{arch}.{k}"));
        let total = mu("block_count").unwrap_or(0);
        let head_blocks = mu("decision.block_count").unwrap_or(0);
        ensure!(head_blocks < total, "{arch}: decision.block_count {head_blocks} leaves no encoder blocks");
        let layers = total - head_blocks;
        // One width for every encoder block; the head's blocks have their own.
        let ffn = match g.meta.get(&format!("{arch}.feed_forward_length")) {
            Some(Meta::IntArr(per_block)) => {
                let encoder = &per_block[..(layers as usize).min(per_block.len())];
                ensure!(!encoder.is_empty() && encoder.iter().all(|&f| f == encoder[0]),
                    "{arch}: the encoder blocks do not share one feed_forward_length");
                encoder[0] as u32
            }
            _ => mu("feed_forward_length").unwrap_or(0),
        };
        let (d, n_head) = (mu("embedding_length").unwrap_or(0), mu("attention.head_count").unwrap_or(0));
        ensure!(d > 0 && layers > 0 && n_head > 0 && ffn > 0 && d % n_head == 0,
            "{arch}: incomplete encoder metadata (embd={d} blocks={layers} heads={n_head} ffn={ffn})");
        let hd = d / n_head;
        // The bidirectional attention kernels keep a head in 16 accumulators per lane
        // across a 32-lane simdgroup: hd % 32 == 0 and hd <= 512.
        ensure!(hd % 32 == 0 && hd <= 512,
            "{arch}: head_dim {hd} is not supported by the bidirectional attention kernels");
        let act = match g.meta.get(&format!("{arch}.hidden_activation")) {
            Some(Meta::Str(s)) => s.clone(),
            _ => "gelu".to_string(),
        };
        ensure!(act == "gelu", "{arch}: hidden_activation {act:?} is not implemented (only \"gelu\", the erf form)");
        let eps = g.meta_f32(&format!("{arch}.attention.layer_norm_epsilon")).unwrap_or(1e-5);
        let rope_base = g.meta_f32(&format!("{arch}.rope.freq_base")).unwrap_or(160000.0);
        let rope_base_local = g.meta_f32(&format!("{arch}.rope.freq_base_swa")).unwrap_or(rope_base);
        let sliding = mu("attention.sliding_window").unwrap_or(0);
        let swa_pattern = if sliding > 0 { mu("attention.sliding_window_pattern").unwrap_or(3) } else { 0 };
        let max_positions = mu("context_length").unwrap_or(8192);
        for (name, want) in [("blk.0.attn_qkv.weight", [d as u64, 3 * d as u64]),
                             ("blk.0.ffn_up.weight", [d as u64, 2 * ffn as u64]),
                             ("blk.0.ffn_down.weight", [ffn as u64, d as u64])] {
            let t = g.tensors.get(name).ok_or_else(|| anyhow!("{arch}: missing {name}"))?;
            ensure!(t.dims == want, "{arch}: {name} is {:?}, expected {want:?}", t.dims);
        }
        let marker_head = if head_blocks == 0 {
            None
        } else {
            let up = format!("blk.{layers}.ffn_up.weight");
            let t = g.tensors.get(&up).ok_or_else(|| anyhow!("decision head: missing {up}"))?;
            ensure!(t.dims.len() == 2 && t.dims[0] == d as u64, "decision head: {up} is {:?}", t.dims);
            let head = MarkerHeadSpec { first: layers, blocks: head_blocks, n_head, ffn: t.dims[1] as u32, eps };
            for i in layers..total {
                let name = format!("blk.{i}.ffn_up.weight");
                let t = g.tensors.get(&name).ok_or_else(|| anyhow!("decision head: missing {name}"))?;
                ensure!(t.dims == [d as u64, head.ffn as u64], "decision head: {name} is {:?}", t.dims);
            }
            for name in ["token_types.weight", "cls.norm.weight", "cls.weight", "cls.output.weight"] {
                ensure!(g.tensors.contains_key(name), "decision head: missing {name}");
            }
            Some(head)
        };
        Ok(TextEncoderSpec {
            d, layers, n_head, hd, ffn, eps, rope_base, rope_base_local,
            window: sliding / 2, swa_pattern, max_positions, marker_head,
            pooling: pooling(g)?, dense: dense(g, d)?, layout: Layout::Fused,
        })
    }

    /// nomic-bert.
    fn nomic_from_gguf(g: &Gguf) -> Result<TextEncoderSpec> {
        let arch = g.arch();
        let mu = |k: &str| g.meta_u32(&format!("{arch}.{k}"));
        let dims = |t: &str| g.tensors.get(t).map(|i| i.dims.clone()).ok_or_else(|| anyhow!("{arch}: missing {t}"));
        let (layers, d, n_head, ffn) = (mu("block_count").unwrap_or(0), mu("embedding_length").unwrap_or(0),
                                        mu("attention.head_count").unwrap_or(0), mu("feed_forward_length").unwrap_or(0));
        ensure!(d > 0 && layers > 0 && n_head > 0 && ffn > 0 && d % n_head == 0,
            "{arch}: incomplete encoder metadata (embd={d} blocks={layers} heads={n_head} ffn={ffn})");
        let hd = d / n_head;
        ensure!(hd % 32 == 0 && hd <= 512, "{arch}: head_dim {hd} is not supported by the bidirectional attention kernels");
        let (wide, mlp) = (d as u64, ffn as u64);
        for l in 0..layers {
            for (t, want) in [("attn_qkv", vec![wide, 3 * wide]), ("attn_output", vec![wide, wide]), ("ffn_gate", vec![wide, mlp]),
                              ("ffn_up", vec![wide, mlp]), ("ffn_down", vec![mlp, wide])] {
                let name = format!("blk.{l}.{t}.weight");
                let got = dims(&name)?;
                ensure!(got == want, "{arch}: {name} is {got:?}, expected {want:?}");
            }
            for t in ["attn_output_norm", "layer_output_norm"] {
                for kind in ["weight", "bias"] { dims(&format!("blk.{l}.{t}.{kind}"))?; }
            }
        }
        for t in ["token_embd.weight", "token_embd_norm.weight", "token_embd_norm.bias"] { dims(t)?; }
        let rope_base = g.meta_f32(&format!("{arch}.rope.freq_base")).unwrap_or(1000.0);
        Ok(TextEncoderSpec {
            d, layers, n_head, hd, ffn,
            eps: g.meta_f32(&format!("{arch}.attention.layer_norm_epsilon")).unwrap_or(1e-12),
            rope_base, rope_base_local: rope_base, window: 0, swa_pattern: 0,
            max_positions: mu("context_length").unwrap_or(2048),
            marker_head: None, pooling: pooling(g)?, dense: dense(g, d)?, layout: Layout::Nomic,
        })
    }

    /// The post-norm layout. The longest input is what both the declared context and
    /// the position table hold.
    fn post_from_gguf(g: &Gguf) -> Result<TextEncoderSpec> {
        let arch = g.arch();
        let mu = |k: &str| g.meta_u32(&format!("{arch}.{k}"));
        let dims = |t: &str| g.tensors.get(t).map(|i| i.dims.clone()).ok_or_else(|| anyhow!("{arch}: missing {t}"));
        let (layers, d, n_head, ffn) = (mu("block_count").unwrap_or(0), mu("embedding_length").unwrap_or(0),
                                        mu("attention.head_count").unwrap_or(0), mu("feed_forward_length").unwrap_or(0));
        ensure!(d > 0 && layers > 0 && n_head > 0 && ffn > 0 && d % n_head == 0,
            "{arch}: incomplete encoder metadata (embd={d} blocks={layers} heads={n_head} ffn={ffn})");
        let hd = d / n_head;
        // The bidirectional attention kernels keep a head in 16 accumulators per lane
        // across a 32-lane simdgroup.
        ensure!(hd % 32 == 0 && hd <= 512, "{arch}: head_dim {hd} is not supported by the bidirectional attention kernels");
        if let Some(Meta::Str(act)) = g.meta.get(&format!("{arch}.hidden_activation")) {
            ensure!(act == "gelu", "{arch}: hidden_activation {act:?} is not implemented (only \"gelu\", the erf form)");
        }
        let (wide, mlp) = (d as u64, ffn as u64);
        for l in 0..layers {
            for (t, want) in [("attn_q", [wide, wide]), ("attn_k", [wide, wide]), ("attn_v", [wide, wide]),
                              ("attn_output", [wide, wide]), ("ffn_up", [wide, mlp]), ("ffn_down", [mlp, wide])] {
                let name = format!("blk.{l}.{t}.weight");
                let got = dims(&name)?;
                ensure!(got == want, "{arch}: {name} is {got:?}, expected {want:?}");
                dims(&format!("blk.{l}.{t}.bias"))?;
            }
            for t in ["attn_output_norm", "layer_output_norm"] {
                for kind in ["weight", "bias"] { dims(&format!("blk.{l}.{t}.{kind}"))?; }
            }
        }
        for t in ["token_embd.weight", "token_embd_norm.weight", "token_embd_norm.bias"] { dims(t)?; }
        let positions = dims("position_embd.weight")?;
        ensure!(positions.len() == 2 && positions[0] == wide, "{arch}: position_embd.weight is {positions:?}, expected [{d}, n]");
        if let Some(types) = g.tensors.get("token_types.weight") {
            ensure!(types.dims[0] == wide, "{arch}: token_types.weight is {:?}, expected {d} wide", types.dims);
        }
        let max_positions = mu("context_length").map_or(positions[1], |n| positions[1].min(n as u64)) as u32;
        Ok(TextEncoderSpec {
            d, layers, n_head, hd, ffn,
            eps: g.meta_f32(&format!("{arch}.attention.layer_norm_epsilon")).unwrap_or(1e-12),
            rope_base: 0.0, rope_base_local: 0.0, window: 0, swa_pattern: 0, max_positions,
            marker_head: None, pooling: pooling(g)?, dense: dense(g, d)?, layout: Layout::Post,
        })
    }

    /// The split layout. Per-layer geometry uses the Gemma 4 keys: `head_count_kv` and
    /// `sliding_window_pattern` per layer (an array, or one value for every layer),
    /// `key_length` / `key_length_swa` and `rope.freq_base` / `rope.freq_base_swa` for
    /// the global and the sliding layers. `attention.sliding_window` is the full
    /// symmetric width of a local layer, as for ModernBERT: the reach on each side is
    /// half of it.
    fn split_from_gguf(g: &Gguf) -> Result<TextEncoderSpec> {
        let arch = g.arch();
        let key = |k: &str| format!("{arch}.{k}");
        let mu = |k: &str| g.meta_u32(&key(k));
        let has = |t: &str| g.tensors.contains_key(t);
        let dims = |t: &str| g.tensors.get(t).map(|i| i.dims.clone()).ok_or_else(|| anyhow!("{arch}: missing {t}"));
        let layers = mu("block_count").unwrap_or(0);
        let (d, n_head) = (mu("embedding_length").unwrap_or(0), mu("attention.head_count").unwrap_or(0));
        let ffn = match g.meta.get(&key("feed_forward_length")) {
            Some(Meta::IntArr(per)) => {
                ensure!(!per.is_empty() && per.iter().all(|&f| f == per[0]), "{arch}: blocks of different MLP widths are not implemented");
                per[0] as u32
            }
            _ => mu("feed_forward_length").unwrap_or(0),
        };
        ensure!(d > 0 && layers > 0 && n_head > 0 && ffn > 0,
            "{arch}: incomplete encoder metadata (embd={d} blocks={layers} heads={n_head} ffn={ffn})");
        // Features of a decoder stack the encoder does not implement; each would be
        // silently wrong if ignored.
        ensure!(mu("expert_count").unwrap_or(0) == 0, "{arch}: a mixture-of-experts encoder is not implemented");
        ensure!(mu("attention.shared_kv_layers").unwrap_or(0) == 0, "{arch}: shared KV layers are not implemented in the encoder");
        ensure!(g.meta_f32(&key("attn_logit_softcapping")).is_none(), "{arch}: attention logit soft-capping is not implemented");
        for t in ["rope_freqs.weight", "per_layer_token_embd.weight", "blk.0.laurel_l.weight"] {
            ensure!(!has(t), "{arch}: {t} is not implemented in the encoder");
        }
        let per_layer = |k: &str, default: u32| -> Vec<u32> {
            match g.meta.get(&key(k)) {
                Some(Meta::IntArr(a)) => (0..layers as usize).map(|l| a.get(l).map_or(default, |&v| v as u32)).collect(),
                Some(_) => vec![mu(k).unwrap_or(default); layers as usize],
                None => vec![default; layers as usize],
            }
        };
        let n_kv = per_layer("attention.head_count_kv", n_head);
        let sliding = mu("attention.sliding_window").unwrap_or(0);
        // A per-layer array marks the sliding layers; without one, no layer slides.
        let local: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")) {
            Some(Meta::IntArr(a)) => (0..layers as usize).map(|l| a.get(l).is_some_and(|&v| v != 0) && sliding > 0).collect(),
            _ => vec![false; layers as usize],
        };
        let hd_full = mu("attention.key_length").unwrap_or(d / n_head);
        let hd_swa = mu("attention.key_length_swa").unwrap_or(hd_full);
        let rope_full = g.meta_f32(&key("rope.freq_base")).unwrap_or(10000.0);
        let rope_swa = g.meta_f32(&key("rope.freq_base_swa")).unwrap_or(rope_full);
        let rot_full = mu("rope.dimension_count").unwrap_or(hd_full);
        let rot_swa = mu("rope.dimension_count_swa").unwrap_or(hd_swa);
        ensure!(rot_full == hd_full && rot_swa == hd_swa,
            "{arch}: partial rotary embedding ({rot_full}/{hd_full}, {rot_swa}/{hd_swa}) is not implemented in the encoder");
        let eps = g.meta_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let ple = mu("embedding_length_per_layer_input").unwrap_or(0);
        let ple_width = (ple > 0 && has("per_layer_model_proj.weight")).then_some(ple);
        let spec_layers: Vec<SplitLayer> = (0..layers as usize).map(|l| {
            let hd = if local[l] { hd_swa } else { hd_full };
            SplitLayer { n_kv: n_kv[l], hd, local: local[l], rope_base: if local[l] { rope_swa } else { rope_full } }
        }).collect();
        let sandwich = has("blk.0.post_attention_norm.weight") && has("blk.0.post_ffw_norm.weight");
        let qk_norm = has("blk.0.attn_q_norm.weight");
        for (l, sl) in spec_layers.iter().enumerate() {
            let (nkv, hd) = (sl.n_kv as u64, sl.hd as u64);
            // The bidirectional attention kernels keep a head in 16 accumulators per lane
            // across a 32-lane simdgroup.
            ensure!(hd % 32 == 0 && hd <= 512, "{arch}: layer {l} head_dim {hd} is not supported by the attention kernels");
            ensure!(nkv > 0 && (n_head as u64).is_multiple_of(nkv), "{arch}: layer {l} has {n_head} heads over {nkv} KV heads");
            let p = |t: &str| format!("blk.{l}.{t}.weight");
            let (d, nh, f) = (d as u64, n_head as u64, ffn as u64);
            for (t, want) in [("attn_q", [d, nh * hd]), ("attn_k", [d, nkv * hd]), ("attn_v", [d, nkv * hd]),
                              ("attn_output", [nh * hd, d]), ("ffn_gate", [d, f]), ("ffn_up", [d, f]), ("ffn_down", [f, d])] {
                let got = dims(&p(t))?;
                ensure!(got == want, "{arch}: {} is {got:?}, expected {want:?}", p(t));
            }
            let mut norms = vec![p("attn_norm"), p("ffn_norm")];
            if qk_norm { norms.extend([p("attn_q_norm"), p("attn_k_norm")]); }
            if sandwich { norms.extend([p("post_attention_norm"), p("post_ffw_norm")]); }
            if let Some(w) = ple_width {
                ensure!(dims(&p("inp_gate"))? == [d, w as u64] && dims(&p("proj"))? == [w as u64, d],
                    "{arch}: layer {l} per-layer input projections do not match width {w}");
                norms.push(p("post_norm"));
            }
            for n in norms { dims(&n)?; }
        }
        if let Some(w) = ple_width {
            let want = [d as u64, layers as u64 * w as u64];
            let got = dims("per_layer_model_proj.weight")?;
            ensure!(got == want, "{arch}: per_layer_model_proj.weight is {got:?}, expected {want:?}");
            dims("per_layer_proj_norm.weight")?;
        }
        dims("output_norm.weight")?;
        // Gemma 4 normalizes V without a weight and attends at scale 1 (its Q and K are
        // RMS-normed); no tensor carries either, so they follow from the architecture,
        // as they do for the decoder (`ojas-models/src/decoder/load.rs`).
        let gemma4 = arch == "gemma4";
        let family = crate::ArchSpec::from_gguf(g)?;
        let hd = spec_layers.iter().map(|l| l.hd).max().unwrap_or(hd_full);
        Ok(TextEncoderSpec {
            d, layers, n_head, hd, ffn, eps, rope_base: rope_full, rope_base_local: rope_swa,
            window: sliding / 2, swa_pattern: 0, max_positions: mu("context_length").unwrap_or(8192),
            marker_head: None, pooling: pooling(g)?, dense: dense(g, d)?,
            layout: Layout::Split(SplitStack {
                layers: spec_layers, embed_scale: family.embed_scale, act: family.act, qk_norm,
                v_norm: gemma4, unit_scale: gemma4, sandwich, ple_width,
                layer_scale: has("blk.0.layer_output_scale.weight"),
            }),
        })
    }
}

/// `<arch>.pooling_type`, absent meaning none.
fn pooling(g: &Gguf) -> Result<Pooling> {
    let arch = g.arch();
    let value = match g.meta.get(&format!("{arch}.pooling_type")) {
        None => return Ok(Pooling::None),
        Some(Meta::U32(v)) => *v as i64,
        Some(Meta::I32(v)) => *v as i64,
        Some(other) => bail!("{arch}: pooling_type {other:?} is not an integer"),
    };
    Ok(match value {
        -1 | 0 => Pooling::None,
        1 => Pooling::Mean,
        2 => Pooling::Cls,
        3 => Pooling::Last,
        4 => Pooling::Rank,
        other => bail!("{arch}: pooling_type {other} is not implemented"),
    })
}

/// The sentence-transformers dense maps (`dense_2`, then `dense_3`), each checked to
/// take the previous width.
fn dense(g: &Gguf, d: u32) -> Result<Vec<Dense>> {
    let mut maps = Vec::new();
    let mut width = d;
    for name in ["dense_2.weight", "dense_3.weight"] {
        let Some(t) = g.tensors.get(name) else { continue };
        ensure!(t.dims.len() == 2 && t.dims[0] == width as u64, "{name} is {:?}, expected [{width}, n]", t.dims);
        maps.push(Dense { tensor: name.to_string(), n_in: width, n_out: t.dims[1] as u32 });
        width = t.dims[1] as u32;
    }
    Ok(maps)
}

/// A classification head over the first token's final state `x`:
///
/// ```text
/// logits = cls.output(tanh(cls(x)))        with the hidden map `cls`
/// logits = cls.output(x)                   without it
/// ```
///
/// One logit makes the file a cross-encoder: the logit scores a (query, document)
/// pair. Several make it a classifier, one logit per label.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassifierSpec {
    /// The file carries the hidden map and its bias (`cls.weight`, `cls.bias`).
    pub hidden: bool,
    /// Width of the state the head reads.
    pub d: u32,
    /// One name per logit: `<arch>.classifier.output_labels`, else `LABEL_i`.
    pub labels: Vec<String>,
}

impl ClassifierSpec {
    /// `None` for a file without such a head. A decision model's scorer shares the
    /// tensor names and is told apart by its `<arch>.decision.type`.
    pub fn from_gguf(g: &Gguf) -> Result<Option<ClassifierSpec>> {
        let arch = g.arch();
        let Some(out) = g.tensors.get("cls.output.weight") else { return Ok(None) };
        if g.meta.contains_key(&format!("{arch}.decision.type")) { return Ok(None); }
        let d = g.meta_u32(&format!("{arch}.embedding_length")).unwrap_or(0);
        ensure!(d > 0 && out.dims[0] == d as u64 && out.dims.len() <= 2,
            "{arch}: cls.output.weight is {:?}, expected [{d}] or [{d}, labels]", out.dims);
        let n = out.dims.get(1).copied().unwrap_or(1) as usize;
        ensure!(g.tensors.contains_key("cls.output.bias"), "{arch}: missing cls.output.bias");
        let hidden = match g.tensors.get("cls.weight") {
            Some(t) => {
                ensure!(t.dims == [d as u64, d as u64], "{arch}: cls.weight is {:?}, expected [{d}, {d}]", t.dims);
                ensure!(g.tensors.contains_key("cls.bias"), "{arch}: missing cls.bias");
                true
            }
            None => false,
        };
        let labels = match g.str_arr(&format!("{arch}.classifier.output_labels")) {
            Some(names) => {
                ensure!(names.len() == n, "{arch}: {} label names for {n} outputs", names.len());
                names.clone()
            }
            None => (0..n).map(|i| format!("LABEL_{i}")).collect(),
        };
        Ok(Some(ClassifierSpec { hidden, d, labels }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    enum Value<'a> {
        U32(u32),
        Bool(bool),
        Str(&'a str),
        Strs(&'a [&'a str]),
    }

    type Shapes = Vec<(&'static str, &'static [u64])>;

    /// A GGUF of architecture `bert` with the given keys under `bert.` and tensors of
    /// the given shapes, all F32 and zero.
    fn file(test: &str, meta: &[(&str, Value)], tensors: &Shapes) -> Gguf {
        fn string(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((meta.len() as u64 + 1).to_le_bytes());
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, "bert");
        for (key, value) in meta {
            string(&mut b, &format!("bert.{key}"));
            match value {
                Value::U32(v) => { b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); }
                Value::Bool(v) => { b.extend(7u32.to_le_bytes()); b.push(*v as u8); }
                Value::Str(v) => { b.extend(8u32.to_le_bytes()); string(&mut b, v); }
                Value::Strs(v) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(8u32.to_le_bytes());
                    b.extend((v.len() as u64).to_le_bytes());
                    for s in *v { string(&mut b, s); }
                }
            }
        }
        let mut offset = 0u64;
        for (name, dims) in tensors {
            string(&mut b, name);
            b.extend((dims.len() as u32).to_le_bytes());
            for d in *dims { b.extend(d.to_le_bytes()); }
            b.extend(0u32.to_le_bytes());
            b.extend(offset.to_le_bytes());
            offset += (dims.iter().product::<u64>() * 4).div_ceil(32) * 32;
        }
        b.resize(b.len().div_ceil(32) * 32 + offset as usize + 32, 0);
        let path = std::env::temp_dir().join(format!("ojas-text-encoder-{test}-{}.gguf", std::process::id()));
        std::fs::write(&path, b).unwrap();
        let g = Gguf::open(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(path);
        g
    }

    fn shape() -> Vec<(&'static str, Value<'static>)> {
        vec![("block_count", Value::U32(1)), ("embedding_length", Value::U32(64)), ("attention.head_count", Value::U32(2)),
             ("feed_forward_length", Value::U32(128)), ("context_length", Value::U32(40))]
    }

    /// One post-norm block 64 wide over a 48-row position table.
    fn post_tensors() -> Shapes {
        vec![
            ("token_embd.weight", &[64, 10]), ("token_embd_norm.weight", &[64]), ("token_embd_norm.bias", &[64]),
            ("position_embd.weight", &[64, 48]), ("token_types.weight", &[64]),
            ("blk.0.attn_q.weight", &[64, 64]), ("blk.0.attn_q.bias", &[64]),
            ("blk.0.attn_k.weight", &[64, 64]), ("blk.0.attn_k.bias", &[64]),
            ("blk.0.attn_v.weight", &[64, 64]), ("blk.0.attn_v.bias", &[64]),
            ("blk.0.attn_output.weight", &[64, 64]), ("blk.0.attn_output.bias", &[64]),
            ("blk.0.attn_output_norm.weight", &[64]), ("blk.0.attn_output_norm.bias", &[64]),
            ("blk.0.ffn_up.weight", &[64, 128]), ("blk.0.ffn_up.bias", &[128]),
            ("blk.0.ffn_down.weight", &[128, 64]), ("blk.0.ffn_down.bias", &[64]),
            ("blk.0.layer_output_norm.weight", &[64]), ("blk.0.layer_output_norm.bias", &[64]),
        ]
    }

    #[test]
    fn a_post_norm_file_is_read_from_its_tensors() {
        let te = TextEncoderSpec::from_gguf(&file("post", &shape(), &post_tensors())).unwrap();
        assert!(matches!(te.layout, Layout::Post));
        assert_eq!((te.d, te.layers, te.n_head, te.hd, te.ffn), (64, 1, 2, 32, 128));
        // The shorter of the declared context and the position table.
        assert_eq!(te.max_positions, 40);
        assert_eq!(te.pooling, Pooling::None);
        assert!(!te.is_local(0));

        let mut cut = post_tensors();
        cut.retain(|(name, _)| *name != "blk.0.ffn_down.bias");
        let err = TextEncoderSpec::from_gguf(&file("post-cut", &shape(), &cut)).unwrap_err().to_string();
        assert!(err.contains("blk.0.ffn_down.bias"), "{err}");

        let mut rank = shape();
        rank.extend([("pooling_type", Value::U32(4)), ("attention.causal", Value::Bool(false))]);
        assert_eq!(TextEncoderSpec::from_gguf(&file("rank", &rank, &post_tensors())).unwrap().pooling, Pooling::Rank);
    }

    #[test]
    fn a_classification_head_is_one_output_or_one_per_label() {
        let with = |test: &str, head: Shapes, meta: Vec<(&str, Value)>| {
            let mut tensors = post_tensors();
            tensors.extend(head);
            ClassifierSpec::from_gguf(&file(test, &meta, &tensors))
        };
        assert_eq!(with("none", vec![], shape()).unwrap(), None);

        let one = || -> Shapes { vec![("cls.weight", &[64, 64]), ("cls.bias", &[64]), ("cls.output.weight", &[64]), ("cls.output.bias", &[1])] };
        assert_eq!(with("one", one(), shape()).unwrap(),
            Some(ClassifierSpec { hidden: true, d: 64, labels: vec!["LABEL_0".into()] }));

        let three = || -> Shapes { vec![("cls.output.weight", &[64, 3]), ("cls.output.bias", &[3])] };
        let mut named = shape();
        named.push(("classifier.output_labels", Value::Strs(&["neg", "neutral", "pos"])));
        assert_eq!(with("three", three(), named).unwrap(),
            Some(ClassifierSpec { hidden: false, d: 64, labels: vec!["neg".into(), "neutral".into(), "pos".into()] }));
        assert_eq!(with("unnamed", three(), shape()).unwrap().unwrap().labels, ["LABEL_0", "LABEL_1", "LABEL_2"]);

        let mut short = shape();
        short.push(("classifier.output_labels", Value::Strs(&["neg", "pos"])));
        assert!(with("short", three(), short).is_err());
        assert!(with("no-bias", vec![("cls.output.weight", &[64, 3])], shape()).is_err());
        assert!(with("narrow", vec![("cls.output.weight", &[32, 3]), ("cls.output.bias", &[3])], shape()).is_err());

        // A decision model's scorer has the same tensor names.
        let mut decision = shape();
        decision.push(("decision.type", Value::Str("markers")));
        assert_eq!(with("decision", one(), decision).unwrap(), None);
    }
}
