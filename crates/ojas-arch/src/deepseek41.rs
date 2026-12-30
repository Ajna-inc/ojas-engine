//! The `deepseek41` architecture: configuration, source-layer derivation and the tensor table.
//!
//! Pure data and checks, no device. Every refusal names the metadata key or tensor it is
//! about, so a file this port cannot run fails at load with a reason instead of producing
//! fluent output from the wrong model.
//!
//! What the file means, in short: a residual of `hc_mult` parallel streams per token
//! (hyper-connections), attention whose keys and values are one shared 512-wide vector per
//! token with optional compression (ratio 2) and a top-k indexer, a mixture of 192 experts
//! (6 routed plus 1 shared) with a sqrt-softplus router, and an n-gram "Engram" table added
//! into the stream on two layers.

use anyhow::{anyhow, bail, ensure, Result};
use ojas_formats::gguf::{Gguf, Meta};
use std::collections::HashMap;

pub const ARCH: &str = "deepseek41";

/// Why a dense runner must refuse this architecture (shown by `ArchSpec::require_dense`).
pub const NON_DENSE_REASON: &str = "hyper-connections, shared-KV CSA2 attention, Engram";

// GGUF tensor type ids used by the table below.
pub const T_F32: u32 = 0;
pub const T_F16: u32 = 1;
pub const T_Q8_0: u32 = 8;
pub const T_Q4_K: u32 = 12;
pub const T_Q5_K: u32 = 13;
pub const T_Q6_K: u32 = 14;
pub const T_IQ2_XXS: u32 = 16;
pub const T_IQ2_XS: u32 = 17;
pub const T_IQ4_NL: u32 = 20;
pub const T_IQ1_M: u32 = 29;
pub const T_BF16: u32 = 30;

/// `expert_gating_func` value for sqrt(softplus(x)) scoring.
pub const GATING_SQRT_SOFTPLUS: u32 = 4;

/// Rope scaling (YaRN) as stored in the file.
#[derive(Clone, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    pub original_context: u32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

/// The index-candidate selection of the long-context layers (keys optional as a group).
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub source_layer: usize,
    pub top_k_blocks: u32,
    pub block_size: u32,
}

/// Engram (n-gram hashed embedding) configuration. One set of hash constants per Engram layer,
/// stored back to back.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramConfig {
    /// Layers that add an Engram value, strictly increasing.
    pub layers: Vec<usize>,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    /// Row width of the table (`embedding_length_per_layer_input`).
    pub head_dim: u32,
    /// `layers.len() * ngram_size` hash multipliers.
    pub multipliers: Vec<u64>,
    /// `layers.len() * n_heads` first-row offsets into the table.
    pub head_offsets: Vec<u64>,
    /// `layers.len() * n_heads` bucket counts.
    pub head_vocab_sizes: Vec<u64>,
    pub pad_token_id: u32,
    /// Length of the token map (the vocabulary the hash sees).
    pub token_map_len: usize,
}

impl EngramConfig {
    /// Columns (heads) per Engram layer: `(ngram_size - 1) * heads_per_ngram`.
    pub fn n_heads(&self) -> usize {
        (self.ngram_size as usize - 1) * self.heads_per_ngram as usize
    }
    /// Rows the table must have at least: the end of the last bucket range.
    pub fn min_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(o, p)| o + p)
            .max()
            .unwrap_or(0)
    }
    /// Index of `layer` among the Engram layers, `None` if it has no Engram.
    pub fn index_of(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == layer)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ds41Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub context_length: u32,
    pub n_head: usize,
    /// Head width of keys and values (they are the same vector).
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub compress_rope_base: f32,
    pub yarn: Option<Yarn>,
    pub rms_eps: f32,
    pub q_lora_rank: usize,
    pub sliding_window: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    /// Per layer, `block_count` entries (the file may carry extra ones for absent layers).
    pub compress_ratios: Vec<u32>,
    /// Layer whose compressed keys layer `il` reads, `-1` when it has none (ratio 0).
    pub kv_src: Vec<i32>,
    /// Layer whose index top-k layer `il` reads, `-1` when it has none.
    pub topk_src: Vec<i32>,
    pub candidate: Option<Candidate>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: u32,
    pub hc_eps: f32,
    pub engram: Option<EngramConfig>,
}

/// Typed access to a metadata map, so the parser runs on parsed JSON in tests as well as on a
/// real [`Gguf`].
struct M<'a>(&'a HashMap<String, Meta>);

impl M<'_> {
    fn key(k: &str) -> String {
        format!("{ARCH}.{k}")
    }
    fn u32(&self, k: &str) -> Option<u32> {
        match self.0.get(&Self::key(k))? {
            Meta::U32(v) => Some(*v),
            Meta::U64(v) => u32::try_from(*v).ok(),
            Meta::I32(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }
    fn req_u32(&self, k: &str) -> Result<u32> {
        self.u32(k).ok_or_else(|| anyhow!("{ARCH}: missing or non-integer key {}", Self::key(k)))
    }
    fn req_pos(&self, k: &str) -> Result<usize> {
        let v = self.req_u32(k)?;
        ensure!(v > 0, "{ARCH}: key {} must be > 0", Self::key(k));
        Ok(v as usize)
    }
    fn f32(&self, k: &str) -> Option<f32> {
        match self.0.get(&Self::key(k))? {
            Meta::F32(v) => Some(*v),
            _ => None,
        }
    }
    fn req_f32(&self, k: &str) -> Result<f32> {
        self.f32(k).ok_or_else(|| anyhow!("{ARCH}: missing or non-float key {}", Self::key(k)))
    }
    fn bool(&self, k: &str) -> Option<bool> {
        match self.0.get(&Self::key(k))? {
            Meta::Bool(v) => Some(*v),
            _ => None,
        }
    }
    fn ints(&self, k: &str) -> Option<&Vec<i64>> {
        match self.0.get(&Self::key(k))? {
            Meta::IntArr(v) => Some(v),
            _ => None,
        }
    }
    fn req_ints(&self, k: &str) -> Result<&Vec<i64>> {
        self.ints(k).ok_or_else(|| anyhow!("{ARCH}: missing or non-integer-array key {}", Self::key(k)))
    }
    fn present(&self, k: &str) -> bool {
        self.0.contains_key(&Self::key(k))
    }
    /// A float array of `n` entries, or a scalar broadcast to `n` (both forms occur).
    fn floats_or_scalar(&self, k: &str, n: usize) -> Result<Option<Vec<f32>>> {
        match self.0.get(&Self::key(k)) {
            None => Ok(None),
            Some(Meta::FloatArr(v)) => {
                ensure!(v.len() >= n, "{ARCH}: key {} has {} entries, need {n}", Self::key(k), v.len());
                Ok(Some(v[..n].to_vec()))
            }
            Some(Meta::F32(v)) => Ok(Some(vec![*v; n])),
            Some(_) => bail!("{ARCH}: key {} is neither a float nor a float array", Self::key(k)),
        }
    }
}

fn to_usizes(k: &str, v: &[i64]) -> Result<Vec<usize>> {
    v.iter()
        .map(|&x| usize::try_from(x).map_err(|_| anyhow!("{ARCH}: key {} has a negative entry {x}", M::key(k))))
        .collect()
}

fn to_u64s(k: &str, v: &[i64]) -> Result<Vec<u64>> {
    v.iter()
        .map(|&x| u64::try_from(x).map_err(|_| anyhow!("{ARCH}: key {} has a negative entry {x}", M::key(k))))
        .collect()
}

impl Ds41Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(g.arch() == ARCH, "architecture is {:?}, not {ARCH}", g.arch());
        let mut c = Self::from_meta(&g.meta)?;
        // The tokenizer list is the authority for the vocabulary when the file has one.
        if let Some(t) = g.str_arr("tokenizer.ggml.tokens").filter(|t| !t.is_empty()) {
            c.n_vocab = t.len();
        }
        Ok(c)
    }

    /// Parse and validate the `deepseek41.*` keys. Unsupported variants (hash layers, other
    /// gating, more than one KV head, MTP layers) are refused, never guessed.
    pub fn from_meta(meta: &HashMap<String, Meta>) -> Result<Self> {
        let m = M(meta);
        let n_layer = m.req_pos("block_count")?;
        // Layers past `block_count` in `compress_ratios` belong to absent next-token layers.
        let nextn = m.u32("nextn_predict_layers").unwrap_or(0);
        ensure!(nextn == 0, "{ARCH}: {} = {nextn}: next-token prediction layers are not supported", M::key("nextn_predict_layers"));
        let n_embd = m.req_pos("embedding_length")?;
        let n_head = m.req_pos("attention.head_count")?;
        let kv_heads = m.u32("attention.head_count_kv").unwrap_or(1);
        ensure!(kv_heads == 1, "{ARCH}: {} = {kv_heads}: keys and values are one shared head", M::key("attention.head_count_kv"));
        let head_dim = m.req_pos("attention.key_length")?;
        let value_len = m.req_u32("attention.value_length")? as usize;
        ensure!(value_len == head_dim, "{ARCH}: attention.value_length {value_len} != key_length {head_dim}");
        let rope_dim = m.req_pos("rope.dimension_count")?;
        ensure!(rope_dim <= head_dim, "{ARCH}: rope.dimension_count {rope_dim} > key_length {head_dim}");

        let gating = m.req_u32("expert_gating_func")?;
        ensure!(
            gating == GATING_SQRT_SOFTPLUS,
            "{ARCH}: {} = {gating}: only sqrt-softplus ({GATING_SQRT_SOFTPLUS}) scoring is implemented",
            M::key("expert_gating_func")
        );
        let hash_layers = m.u32("hash_layer_count").unwrap_or(0);
        ensure!(hash_layers == 0, "{ARCH}: {} = {hash_layers}: hash-routed layers are not supported", M::key("hash_layer_count"));
        ensure!(
            !m.present("expert_group_count") && !m.present("expert_group_used_count"),
            "{ARCH}: expert groups are not supported"
        );

        let n_expert = m.req_pos("expert_count")?;
        let n_expert_used = m.req_pos("expert_used_count")?;
        ensure!(n_expert_used <= n_expert, "{ARCH}: expert_used_count {n_expert_used} > expert_count {n_expert}");
        let n_expert_shared = m.u32("expert_shared_count").unwrap_or(0) as usize;
        let n_ff_exp = m.req_pos("expert_feed_forward_length")?;

        let swiglu_clamp_exp = m
            .floats_or_scalar("swiglu_clamp_exp", n_layer)?
            .ok_or_else(|| anyhow!("{ARCH}: missing key {}", M::key("swiglu_clamp_exp")))?;
        let swiglu_clamp_shexp =
            m.floats_or_scalar("swiglu_clamp_shexp", n_layer)?.unwrap_or_else(|| swiglu_clamp_exp.clone());

        let hc_mult = m.req_pos("hyper_connection.count")?;
        ensure!(hc_mult == 4, "{ARCH}: {} = {hc_mult}: the mixing kernels are written for 4 streams", M::key("hyper_connection.count"));
        let hc_sinkhorn_iters = m.req_u32("hyper_connection.sinkhorn_iterations")?;
        ensure!(hc_sinkhorn_iters >= 1, "{ARCH}: hyper_connection.sinkhorn_iterations must be >= 1");

        // Compression ratios: one per layer, the file may carry extra trailing entries.
        let ratios_raw = m.req_ints("attention.compress_ratios")?;
        ensure!(
            ratios_raw.len() >= n_layer,
            "{ARCH}: attention.compress_ratios has {} entries, block_count is {n_layer}",
            ratios_raw.len()
        );
        let compress_ratios: Vec<u32> = ratios_raw[..n_layer]
            .iter()
            .map(|&r| u32::try_from(r).map_err(|_| anyhow!("{ARCH}: attention.compress_ratios has entry {r}")))
            .collect::<Result<_>>()?;

        let indexer_top_k = m.req_pos("attention.indexer.top_k")?;
        let kv_layers = to_usizes("attention.kv_source_layers", m.req_ints("attention.kv_source_layers")?)?;
        let idx_layers = to_usizes("attention.indexer.source_layers", m.req_ints("attention.indexer.source_layers")?)?;
        for (k, v) in [("attention.kv_source_layers", &kv_layers), ("attention.indexer.source_layers", &idx_layers)] {
            ensure!(v.iter().all(|&l| l < n_layer), "{ARCH}: {} has a layer >= block_count {n_layer}", M::key(k));
        }
        let (kv_src, topk_src) = derive_sources(&compress_ratios, &kv_layers, &idx_layers)?;

        let candidate = if let Some(cs) = m.u32("attention.indexer.candidate_source_layer") {
            let cs = cs as usize;
            let top_k_blocks = m.req_u32("attention.indexer.candidate_top_k_blocks")?;
            let block_size = m.req_u32("attention.indexer.candidate_block_size")?;
            ensure!(
                cs < n_layer && topk_src[cs] == cs as i32 && block_size > 0 && top_k_blocks > 0,
                "{ARCH}: invalid candidate selection (source must be an index source; block size and top-k blocks must be > 0)"
            );
            for il in cs + 1..n_layer {
                ensure!(
                    topk_src[il] != il as i32 || compress_ratios[il] == compress_ratios[cs],
                    "{ARCH}: candidate consumers must share the source's compress ratio (layer {il})"
                );
            }
            Some(Candidate { source_layer: cs, top_k_blocks, block_size })
        } else {
            None
        };

        let yarn = match meta.get(&M::key("rope.scaling.type")) {
            Some(Meta::Str(s)) if s == "yarn" => Some(Yarn {
                factor: m.req_f32("rope.scaling.factor")?,
                original_context: m.req_u32("rope.scaling.original_context_length")?,
                beta_fast: m.f32("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                beta_slow: m.f32("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            }),
            Some(Meta::Str(s)) if s == "none" => None,
            Some(Meta::Str(s)) => bail!("{ARCH}: {} = {s:?} is not supported", M::key("rope.scaling.type")),
            Some(_) => bail!("{ARCH}: {} is not a string", M::key("rope.scaling.type")),
            None => None,
        };

        let engram = Self::engram_from_meta(&m, meta, n_layer)?;
        let n_vocab = match (&engram, meta.get("tokenizer.ggml.tokens")) {
            (_, Some(Meta::StrArr(t))) if !t.is_empty() => t.len(),
            (Some(e), _) => e.token_map_len,
            _ => 0,
        };

        Ok(Self {
            n_layer,
            n_embd,
            n_vocab,
            context_length: m.req_u32("context_length")?,
            n_head,
            head_dim,
            rope_dim,
            rope_base: m.req_f32("rope.freq_base")?,
            compress_rope_base: m.req_f32("attention.compress_rope_freq_base")?,
            yarn,
            rms_eps: m.req_f32("attention.layer_norm_rms_epsilon")?,
            q_lora_rank: m.req_pos("attention.q_lora_rank")?,
            sliding_window: m.req_pos("attention.sliding_window")?,
            o_groups: m.req_pos("attention.output_group_count")?,
            o_lora_rank: m.req_pos("attention.output_lora_rank")?,
            indexer_n_head: m.req_pos("attention.indexer.head_count")?,
            indexer_head_dim: m.req_pos("attention.indexer.key_length")?,
            indexer_top_k,
            compress_ratios,
            kv_src,
            topk_src,
            candidate,
            n_expert,
            n_expert_used,
            n_expert_shared,
            n_ff_exp,
            expert_weights_scale: m.req_f32("expert_weights_scale")?,
            expert_weights_norm: m.bool("expert_weights_norm").unwrap_or(false),
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps: m.req_f32("hyper_connection.epsilon")?,
            engram,
        })
    }

    fn engram_from_meta(m: &M, meta: &HashMap<String, Meta>, n_layer: usize) -> Result<Option<EngramConfig>> {
        let Some(layers_raw) = m.ints("ple.layers") else { return Ok(None) };
        if layers_raw.is_empty() {
            return Ok(None);
        }
        let layers = to_usizes("ple.layers", layers_raw)?;
        let ngram_size = m.req_u32("ple.ngram_size")?;
        let heads_per_ngram = m.req_u32("ple.heads_per_ngram")?;
        let head_dim = m.req_u32("embedding_length_per_layer_input")?;
        let multipliers = to_u64s("ple.layer_multipliers", m.req_ints("ple.layer_multipliers")?)?;
        let head_offsets = to_u64s("ple.head_offsets", m.req_ints("ple.head_offsets")?)?;
        let head_vocab_sizes = to_u64s("ple.head_vocab_sizes", m.req_ints("ple.head_vocab_sizes")?)?;
        let pad_token_id = m.req_u32("engram.pad_token_id")?;
        let token_map_len = match meta.get(&M::key("engram.token_map")) {
            Some(Meta::IntArr(v)) => v.len(),
            _ => bail!("{ARCH}: missing or non-integer-array key {}", M::key("engram.token_map")),
        };

        let n_e = layers.len();
        let n_cols = if ngram_size >= 2 { (ngram_size as usize - 1) * heads_per_ngram as usize } else { 0 };
        ensure!(
            n_cols > 0 && head_dim > 0 && multipliers.len() == n_e * ngram_size as usize,
            "{ARCH}: engram metadata is inconsistent (ple.ngram_size {ngram_size}, heads_per_ngram {heads_per_ngram}, \
             embedding_length_per_layer_input {head_dim}, {} layer_multipliers for {n_e} layers)",
            multipliers.len()
        );
        ensure!(
            head_offsets.len() == n_e * n_cols && head_vocab_sizes.len() == n_e * n_cols,
            "{ARCH}: ple.head_offsets ({}) / ple.head_vocab_sizes ({}) must each have {} entries",
            head_offsets.len(),
            head_vocab_sizes.len(),
            n_e * n_cols
        );
        ensure!(
            (pad_token_id as usize) < token_map_len,
            "{ARCH}: engram.pad_token_id {pad_token_id} is outside engram.token_map ({token_map_len} entries)"
        );
        for (e, &l) in layers.iter().enumerate() {
            ensure!(
                l < n_layer && (e == 0 || l > layers[e - 1]),
                "{ARCH}: ple.layers entry {l} is out of range or out of order"
            );
        }
        for (c, (&o, &p)) in head_offsets.iter().zip(&head_vocab_sizes).enumerate() {
            // A bucket count below 2 traps the hash; row ids are int32.
            ensure!(p >= 2 && o + p <= i32::MAX as u64, "{ARCH}: engram head {c}: bucket range out of range");
        }
        Ok(Some(EngramConfig {
            layers,
            ngram_size,
            heads_per_ngram,
            head_dim,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            pad_token_id,
            token_map_len,
        }))
    }

    /// Whether layer `il` writes its own compressed keys (is a KV source).
    pub fn is_kv_source(&self, il: usize) -> bool {
        self.kv_src[il] == il as i32
    }
    /// Whether layer `il` runs the indexer (is a top-k source).
    pub fn is_index_source(&self, il: usize) -> bool {
        self.topk_src[il] == il as i32
    }
    /// Width of the mixing vector of one hyper-connection sublayer: `(2 + hc) * hc`.
    pub fn hc_mix_dim(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }
}

/// What a layer's attention computes. The names are this port's, not metadata fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerMode {
    /// Compress ratio 0: sliding-window attention only.
    Window,
    /// Writes its own compressed rows and index keys, scores and selects its own top-k.
    Full,
    /// Reads another layer's compressed rows but scores with its own indexer.
    Reindex,
    /// Reads another layer's compressed rows and that layer's top-k selection.
    Reuse,
}

impl Ds41Config {
    pub fn mode(&self, il: usize) -> LayerMode {
        if self.compress_ratios[il] == 0 {
            LayerMode::Window
        } else if self.is_kv_source(il) {
            LayerMode::Full
        } else if self.is_index_source(il) {
            LayerMode::Reindex
        } else {
            LayerMode::Reuse
        }
    }

    /// Whether layer `il` restricts its scoring to the blocks the candidate source selected.
    pub fn uses_candidates(&self, il: usize) -> bool {
        self.candidate.as_ref().is_some_and(|c| il > c.source_layer) && self.mode(il) == LayerMode::Reindex
    }

    /// Number of compressed rows a query at position `pos` sees in a layer of `ratio`: rows
    /// `0 .. (pos + 1) / ratio` (a row is complete once its last token has been seen).
    pub fn visible_rows(pos: usize, ratio: u32) -> usize {
        if ratio == 0 {
            0
        } else {
            (pos + 1) / ratio as usize
        }
    }

    /// First window key position visible to a query at `pos`: `pos - window + 1`, clamped to 0.
    pub fn window_start(&self, pos: usize) -> usize {
        (pos + 1).saturating_sub(self.sliding_window)
    }
}

/// Derive, per layer, which layer's compressed keys and which layer's index top-k it reads.
/// Each compressed layer reads the latest source at or before it with the same ratio.
pub fn derive_sources(ratios: &[u32], kv_layers: &[usize], idx_layers: &[usize]) -> Result<(Vec<i32>, Vec<i32>)> {
    let n = ratios.len();
    let mut kv_src = vec![-1i32; n];
    let mut topk_src = vec![-1i32; n];
    let (mut last_kv, mut last_idx) = (-1i32, -1i32);
    for il in 0..n {
        let ratio = ratios[il];
        let is_kv = kv_layers.contains(&il);
        let is_idx = idx_layers.contains(&il);
        ensure!(!((is_kv || is_idx) && ratio == 0), "{ARCH}: source layer {il} has compress ratio 0");
        if is_kv {
            last_kv = il as i32;
        }
        if is_idx {
            last_idx = il as i32;
        }
        if ratio == 0 {
            continue;
        }
        ensure!(
            ratio <= 2
                && last_kv >= 0
                && last_idx >= last_kv
                && ratios[last_kv as usize] == ratio
                && ratios[last_idx as usize] == ratio,
            "{ARCH}: layer {il}: ratio {ratio} without a matching kv/index source"
        );
        kv_src[il] = last_kv;
        topk_src[il] = last_idx;
    }
    Ok((kv_src, topk_src))
}

/// What storage types a tensor may be in. The runner decides per type; the table only refuses
/// what no kernel could read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Norm weights, biases, hyper-connection parameters, sinks: F32 only.
    Vector,
    /// Dense projections read by the quantised matvecs (also F32/F16/BF16).
    Dense,
    /// Small matrices the reference computes in float (router, indexer, compressor).
    FloatMat,
    /// A stacked expert tensor, expert slowest: IQ2_XXS, IQ2_XS or IQ1_M.
    Expert,
    /// The Engram table: F32 or IQ4_NL rows.
    EngramTable,
}

impl Kind {
    pub fn allows(self, ty: u32) -> bool {
        match self {
            Kind::Vector => ty == T_F32,
            Kind::Dense => matches!(ty, T_F32 | T_F16 | T_BF16 | T_Q8_0 | T_Q4_K | T_Q5_K | T_Q6_K),
            Kind::FloatMat => matches!(ty, T_F32 | T_F16 | T_BF16),
            Kind::Expert => matches!(ty, T_IQ2_XXS | T_IQ2_XS | T_IQ1_M),
            Kind::EngramTable => matches!(ty, T_F32 | T_IQ4_NL),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorSpec {
    pub name: String,
    /// GGUF order: fastest dimension first.
    pub dims: Vec<u64>,
    pub kind: Kind,
    /// Present in some files and unused here (loaded only if present).
    pub optional: bool,
}

fn spec(name: String, dims: &[u64], kind: Kind) -> TensorSpec {
    TensorSpec { name, dims: dims.to_vec(), kind, optional: false }
}

/// The per-layer tensors of layer `il`, derived from the config exactly as the reference
/// loader decides which exist.
pub fn layer_tensors(c: &Ds41Config, il: usize) -> Vec<TensorSpec> {
    use Kind::*;
    let n = |s: &str| format!("blk.{il}.{s}");
    let d = c.n_embd as u64;
    let hd = c.head_dim as u64;
    let qr = c.q_lora_rank as u64;
    let nh = c.n_head as u64;
    let hc_dim = c.hc_mult as u64 * d;
    let mix = c.hc_mix_dim() as u64;
    let ne = c.n_expert as u64;
    let ff = c.n_ff_exp as u64;
    let sh = ff * c.n_expert_shared as u64;
    let og = c.o_groups as u64;
    let mut v = vec![
        spec(n("attn_norm.weight"), &[d], Vector),
        spec(n("attn_sinks.weight"), &[nh], Vector),
        spec(n("attn_q_a.weight"), &[d, qr], Dense),
        spec(n("attn_q_a_norm.weight"), &[qr], Vector),
        spec(n("attn_q_b.weight"), &[qr, nh * hd], Dense),
        spec(n("attn_kv.weight"), &[d, hd], Dense),
        spec(n("attn_kv_a_norm.weight"), &[hd], Vector),
        // Stored 2-D in the file; the reference reshapes it to [nh*hd/groups, rank, groups].
        spec(n("attn_output_a.weight"), &[nh * hd / og, og * c.o_lora_rank as u64], Dense),
        spec(n("attn_output_b.weight"), &[og * c.o_lora_rank as u64, d], Dense),
        spec(n("hc_attn_fn.weight"), &[hc_dim, mix], Vector),
        spec(n("hc_attn_base.weight"), &[mix], Vector),
        spec(n("hc_attn_scale.weight"), &[3], Vector),
        spec(n("hc_ffn_fn.weight"), &[hc_dim, mix], Vector),
        spec(n("hc_ffn_base.weight"), &[mix], Vector),
        spec(n("hc_ffn_scale.weight"), &[3], Vector),
    ];
    if c.is_kv_source(il) {
        v.push(spec(n("attn_compressor_kv.weight"), &[d, hd], FloatMat));
        v.push(spec(n("attn_compressor_norm.weight"), &[hd], Vector));
        if c.compress_ratios[il] > 1 {
            v.push(spec(n("attn_compressor_gate.weight"), &[d, hd], FloatMat));
        }
        v.push(spec(n("indexer.attn_k.weight"), &[hd, c.indexer_head_dim as u64], FloatMat));
        v.push(spec(n("indexer.k_norm.weight"), &[c.indexer_head_dim as u64], Vector));
    }
    if c.is_index_source(il) {
        let ih = c.indexer_n_head as u64;
        v.push(spec(n("indexer.attn_q_b.weight"), &[qr, ih * c.indexer_head_dim as u64], FloatMat));
        v.push(spec(n("indexer.proj.weight"), &[d, ih], FloatMat));
    }
    if let Some(e) = c.engram.as_ref().filter(|e| e.index_of(il).is_some()) {
        v.push(spec(
            n("engram_kv.weight"),
            &[e.n_heads() as u64 * e.head_dim as u64, d * (c.hc_mult as u64 + 1)],
            Dense,
        ));
        v.push(spec(n("engram_gate.weight"), &[d, c.hc_mult as u64], Vector));
    }
    v.push(spec(n("ffn_gate_inp.weight"), &[d, ne], FloatMat));
    v.push(spec(n("exp_probs_b.bias"), &[ne], Vector));
    v.push(TensorSpec { optional: true, ..spec(n("exp_probs_b_vl.bias"), &[ne], Vector) });
    v.push(spec(n("ffn_norm.weight"), &[d], Vector));
    v.push(spec(n("ffn_gate_exps.weight"), &[d, ff, ne], Expert));
    v.push(spec(n("ffn_up_exps.weight"), &[d, ff, ne], Expert));
    v.push(spec(n("ffn_down_exps.weight"), &[ff, d, ne], Expert));
    if c.n_expert_shared > 0 {
        v.push(spec(n("ffn_gate_shexp.weight"), &[d, sh], Dense));
        v.push(spec(n("ffn_up_shexp.weight"), &[d, sh], Dense));
        v.push(spec(n("ffn_down_shexp.weight"), &[sh, d], Dense));
    }
    v
}

/// Every tensor the model needs, global ones first. `engram_rows` is the real row count of the
/// Engram table when known (the file may have more rows than the heads need).
pub fn tensor_table(c: &Ds41Config) -> Vec<TensorSpec> {
    let d = c.n_embd as u64;
    let mut v = vec![
        spec("token_embd.weight".into(), &[d, c.n_vocab as u64], Kind::Dense),
        spec("output_norm.weight".into(), &[d], Kind::Vector),
        spec("output.weight".into(), &[d, c.n_vocab as u64], Kind::Dense),
    ];
    for il in 0..c.n_layer {
        v.extend(layer_tensors(c, il));
    }
    v
}

/// Check a tensor listing against the table. `lookup(name)` returns `(dims, ggml_type)`.
/// Fails on the first missing tensor, wrong shape or type no kernel reads, naming the tensor.
/// Also checks the Engram table (width and enough rows) when the config has one.
pub fn validate_tensors(c: &Ds41Config, lookup: impl Fn(&str) -> Option<(Vec<u64>, u32)>) -> Result<()> {
    for t in tensor_table(c) {
        let Some((dims, ty)) = lookup(&t.name) else {
            if t.optional {
                continue;
            }
            bail!("{ARCH}: tensor {} is missing", t.name);
        };
        ensure!(dims == t.dims, "{ARCH}: tensor {} has shape {dims:?}, expected {:?}", t.name, t.dims);
        ensure!(
            t.kind.allows(ty),
            "{ARCH}: tensor {} has type {ty}, which no kernel for a {:?} tensor reads",
            t.name,
            t.kind
        );
    }
    if let Some(e) = &c.engram {
        let name = "per_layer_token_embd.weight";
        let (dims, ty) = lookup(name).ok_or_else(|| anyhow!("{ARCH}: tensor {name} is missing"))?;
        ensure!(Kind::EngramTable.allows(ty), "{ARCH}: tensor {name} has type {ty}, expected F32 or IQ4_NL");
        ensure!(
            dims.len() == 2 && dims[0] == e.head_dim as u64,
            "{ARCH}: tensor {name} has shape {dims:?}, expected row width {}",
            e.head_dim
        );
        ensure!(
            dims[1] >= e.min_rows(),
            "{ARCH}: tensor {name} has {} rows, too few for the Engram heads ({})",
            dims[1],
            e.min_rows()
        );
    }
    Ok(())
}

/// Rows of the Engram table read for the token at `pos` by Engram layer number `ei` (its index
/// among `cfg.layers`): `n_heads()` row ids, `heads_per_ngram` per n-gram order 2 ..= ngram_size.
///
/// `token_map` maps a vocabulary id to the id the hash sees (negative or out of range = dead).
/// Tokens are taken at shifts 0 ..= ngram_size - 1 back from `pos`. A shift that falls before the
/// start of the text or on a dead token, and every longer shift, is replaced by the pad token's
/// mapped id. The mixing is `rolling = t0 * m0`, then per order `o`: `rolling ^= t_o * m_o` and
/// per head `h` the row `rolling % size + offset` of column `(o - 1) * heads + h`; all in
/// wrapping u64.
pub fn engram_rows(e: &EngramConfig, ei: usize, token_map: &[i64], toks: &[u32], pos: usize) -> Vec<u64> {
    let n = e.ngram_size as usize;
    let per = e.heads_per_ngram as usize;
    let cols = e.n_heads();
    let map = |t: u32| -> Option<u64> { token_map.get(t as usize).and_then(|v| u64::try_from(*v).ok()) };
    let pad = map(e.pad_token_id).unwrap_or(0);
    let mut mapped = vec![pad; n];
    let mut cut = false;
    for (s, slot) in mapped.iter_mut().enumerate() {
        if cut || pos < s {
            cut = true;
            continue;
        }
        match map(toks[pos - s]) {
            Some(v) => *slot = v,
            None => cut = true,
        }
    }
    let mult = &e.multipliers[ei * n..(ei + 1) * n];
    let mut rolling = mapped[0].wrapping_mul(mult[0]);
    let mut rows = Vec::with_capacity(cols);
    for o in 1..n {
        rolling ^= mapped[o].wrapping_mul(mult[o]);
        for h in 0..per {
            let col = ei * cols + (o - 1) * per + h;
            rows.push(rolling % e.head_vocab_sizes[col] + e.head_offsets[col]);
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Metadata of the real file (golden/ds41/meta.json, written by scripts/ds41_meta_golden.py).
    pub(crate) fn golden_meta() -> HashMap<String, Meta> {
        let text = include_str!("../../../golden/ds41/meta.json");
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        let mut out = HashMap::new();
        for (k, e) in v.as_object().unwrap() {
            let m = if let Some(x) = e.get("u") {
                Meta::U32(x.as_u64().unwrap() as u32)
            } else if let Some(x) = e.get("x") {
                Meta::F32(x.as_f64().unwrap() as f32)
            } else if let Some(x) = e.get("b") {
                Meta::Bool(x.as_bool().unwrap())
            } else if let Some(x) = e.get("s") {
                Meta::Str(x.as_str().unwrap().into())
            } else if let Some(x) = e.get("i") {
                Meta::IntArr(x.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
            } else if let Some(x) = e.get("f") {
                Meta::FloatArr(x.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
            } else {
                // the token map is recorded as length and maximum only
                Meta::IntArr(vec![0; e["len"].as_u64().unwrap() as usize])
            };
            out.insert(k.clone(), m);
        }
        out
    }

    fn real() -> Ds41Config {
        Ds41Config::from_meta(&golden_meta()).unwrap()
    }

    fn err_of(meta: HashMap<String, Meta>) -> String {
        format!("{:#}", Ds41Config::from_meta(&meta).unwrap_err())
    }

    fn set(m: &mut HashMap<String, Meta>, k: &str, v: Meta) {
        m.insert(format!("{ARCH}.{k}"), v);
    }

    #[test]
    fn real_metadata_parses() {
        let c = real();
        assert_eq!((c.n_layer, c.n_embd, c.n_vocab), (40, 5120, 129280));
        assert_eq!((c.n_head, c.head_dim, c.rope_dim), (64, 512, 64));
        assert_eq!((c.n_expert, c.n_expert_used, c.n_expert_shared, c.n_ff_exp), (192, 6, 1, 2304));
        assert_eq!((c.q_lora_rank, c.o_groups, c.o_lora_rank), (1280, 8, 1024));
        assert_eq!((c.indexer_n_head, c.indexer_head_dim, c.indexer_top_k), (32, 128, 512));
        assert_eq!((c.hc_mult, c.hc_sinkhorn_iters, c.sliding_window), (4, 20, 128));
        assert_eq!(c.expert_weights_scale, 1.5);
        assert!(c.expert_weights_norm);
        assert_eq!(c.swiglu_clamp_exp, vec![10.0; 40]);
        assert_eq!(c.swiglu_clamp_shexp, vec![10.0; 40]);
        assert_eq!(c.hc_mix_dim(), 24);
        // 43 ratios in the file, 40 layers used
        assert_eq!(c.compress_ratios.len(), 40);
        assert_eq!(c.compress_ratios[..4], [0, 0, 2, 2]);
        assert_eq!(c.compress_ratios[19], 2);
        assert_eq!(c.compress_ratios[20], 1);
        assert_eq!(c.compress_ratios[39], 1);
        let y = c.yarn.clone().unwrap();
        assert_eq!((y.factor, y.original_context), (16.0, 65536));
        assert_eq!(c.candidate, Some(Candidate { source_layer: 20, top_k_blocks: 2048, block_size: 8 }));
    }

    #[test]
    fn source_layers_are_derived_as_upstream() {
        let c = real();
        let mut want_kv = vec![-1, -1];
        for (src, n) in [(2, 6), (8, 6), (14, 6), (20, 20)] {
            want_kv.extend(std::iter::repeat(src).take(n));
        }
        assert_eq!(c.kv_src, want_kv);
        let mut want_topk = vec![-1, -1];
        for (src, n) in [(2, 6), (8, 6), (14, 6), (20, 4), (24, 4), (28, 4), (32, 4), (36, 4)] {
            want_topk.extend(std::iter::repeat(src).take(n));
        }
        assert_eq!(c.topk_src, want_topk);
        let kv: Vec<usize> = (0..40).filter(|&l| c.is_kv_source(l)).collect();
        let idx: Vec<usize> = (0..40).filter(|&l| c.is_index_source(l)).collect();
        assert_eq!(kv, [2, 8, 14, 20]);
        assert_eq!(idx, [2, 8, 14, 20, 24, 28, 32, 36]);
    }

    #[test]
    fn layer_modes_match_the_plan_counts() {
        let c = real();
        let modes: Vec<LayerMode> = (0..40).map(|l| c.mode(l)).collect();
        let n = |m: LayerMode| modes.iter().filter(|&&x| x == m).count();
        assert_eq!((n(LayerMode::Window), n(LayerMode::Full), n(LayerMode::Reindex), n(LayerMode::Reuse)), (2, 4, 4, 30));
        let at = |m: LayerMode| (0..40).filter(|&l| c.mode(l) == m).collect::<Vec<_>>();
        assert_eq!(at(LayerMode::Window), [0, 1]);
        assert_eq!(at(LayerMode::Full), [2, 8, 14, 20]);
        assert_eq!(at(LayerMode::Reindex), [24, 28, 32, 36]);
        assert_eq!(at(LayerMode::Reuse).len(), 30);
        assert!(at(LayerMode::Reuse).contains(&3) && at(LayerMode::Reuse).contains(&39));
        // only the index sources after layer 20 use the candidate blocks
        let cand: Vec<usize> = (0..40).filter(|&l| c.uses_candidates(l)).collect();
        assert_eq!(cand, [24, 28, 32, 36]);
    }

    #[test]
    fn visibility_at_group_and_window_edges() {
        // ratio 2: the first row is complete once position 1 is seen
        assert_eq!(Ds41Config::visible_rows(0, 2), 0);
        assert_eq!(Ds41Config::visible_rows(1, 2), 1);
        assert_eq!(Ds41Config::visible_rows(2, 2), 1);
        assert_eq!(Ds41Config::visible_rows(3, 2), 2);
        // ratio 1: a query sees its own row
        assert_eq!(Ds41Config::visible_rows(0, 1), 1);
        assert_eq!(Ds41Config::visible_rows(9, 1), 10);
        assert_eq!(Ds41Config::visible_rows(9, 0), 0);
        let c = real();
        assert_eq!(c.window_start(0), 0);
        assert_eq!(c.window_start(127), 0);
        assert_eq!(c.window_start(128), 1);
        assert_eq!(c.window_start(1000), 873);
    }

    #[test]
    fn engram_config_parses() {
        let c = real();
        let e = c.engram.unwrap();
        assert_eq!(e.layers, [1, 14]);
        assert_eq!((e.ngram_size, e.heads_per_ngram, e.head_dim), (4, 8, 256));
        assert_eq!(e.n_heads(), 24);
        assert_eq!((e.multipliers.len(), e.head_offsets.len(), e.head_vocab_sizes.len()), (8, 48, 48));
        assert_eq!(e.multipliers[0], 76632096046245);
        assert_eq!((e.pad_token_id, e.token_map_len), (2, 129280));
        assert_eq!(e.index_of(14), Some(1));
        assert_eq!(e.index_of(3), None);
        // the real table is [256, 768022850]
        assert!(e.min_rows() <= 768_022_850, "min rows {}", e.min_rows());
    }

    #[test]
    fn negative_ratio_three() {
        let mut m = golden_meta();
        let mut r = vec![0i64, 0];
        r.extend(vec![3; 38]);
        r.extend([0, 0, 0]);
        set(&mut m, "attention.compress_ratios", Meta::IntArr(r));
        let e = err_of(m);
        assert!(e.contains("ratio 3"), "{e}");
    }

    #[test]
    fn negative_ratio_zero_source() {
        let mut m = golden_meta();
        set(&mut m, "attention.kv_source_layers", Meta::IntArr(vec![0, 2, 8, 14, 20]));
        let e = err_of(m);
        assert!(e.contains("source layer 0 has compress ratio 0"), "{e}");
    }

    #[test]
    fn negative_missing_keys() {
        for key in [
            "attention.indexer.top_k",
            "attention.kv_source_layers",
            "attention.indexer.source_layers",
            "expert_count",
            "attention.compress_ratios",
            "hyper_connection.count",
        ] {
            let mut m = golden_meta();
            m.remove(&format!("{ARCH}.{key}"));
            let e = err_of(m);
            assert!(e.contains(key), "{key}: {e}");
        }
        // candidate source present but its companions are not
        let mut m = golden_meta();
        m.remove(&format!("{ARCH}.attention.indexer.candidate_block_size"));
        let e = err_of(m);
        assert!(e.contains("candidate_block_size"), "{e}");
    }

    #[test]
    fn negative_engram_arrays() {
        let cases: Vec<(&str, Meta)> = vec![
            ("ple.layer_multipliers", Meta::IntArr(vec![1; 7])),
            ("ple.head_offsets", Meta::IntArr(vec![0; 47])),
            ("ple.head_vocab_sizes", Meta::IntArr(vec![5; 47])),
            ("ple.layers", Meta::IntArr(vec![14, 1])),
            ("ple.layers", Meta::IntArr(vec![1, 40])),
            ("engram.pad_token_id", Meta::U32(129280)),
            ("ple.ngram_size", Meta::U32(1)),
        ];
        for (k, v) in cases {
            let mut m = golden_meta();
            set(&mut m, k, v);
            let e = err_of(m);
            assert!(e.contains("engram") || e.contains("ple."), "{k}: {e}");
        }
        // a bucket count of 1 would trap the hash
        let mut m = golden_meta();
        let mut p = match m.get(&format!("{ARCH}.ple.head_vocab_sizes")) {
            Some(Meta::IntArr(v)) => v.clone(),
            _ => unreachable!(),
        };
        p[3] = 1;
        set(&mut m, "ple.head_vocab_sizes", Meta::IntArr(p));
        assert!(err_of(m).contains("bucket range"));
    }

    #[test]
    fn negative_short_ratios_and_unsupported_variants() {
        let mut m = golden_meta();
        set(&mut m, "attention.compress_ratios", Meta::IntArr(vec![0; 39]));
        let e = err_of(m);
        assert!(e.contains("compress_ratios has 39 entries"), "{e}");

        let mut m = golden_meta();
        set(&mut m, "expert_gating_func", Meta::U32(1));
        assert!(err_of(m).contains("expert_gating_func"));
        let mut m = golden_meta();
        set(&mut m, "hash_layer_count", Meta::U32(3));
        assert!(err_of(m).contains("hash_layer_count"));
        let mut m = golden_meta();
        set(&mut m, "attention.head_count_kv", Meta::U32(8));
        assert!(err_of(m).contains("head_count_kv"));
        let mut m = golden_meta();
        set(&mut m, "nextn_predict_layers", Meta::U32(1));
        assert!(err_of(m).contains("nextn_predict_layers"));
        let mut m = golden_meta();
        set(&mut m, "attention.indexer.candidate_source_layer", Meta::U32(21));
        assert!(err_of(m).contains("candidate"));
    }

    /// The table a real file would present: derive it from the config itself.
    fn synthetic(c: &Ds41Config) -> HashMap<String, (Vec<u64>, u32)> {
        tensor_table(c)
            .into_iter()
            .map(|t| {
                let ty = match t.kind {
                    Kind::Vector => T_F32,
                    Kind::Dense => T_Q5_K,
                    Kind::FloatMat => T_BF16,
                    Kind::Expert => T_IQ2_XXS,
                    Kind::EngramTable => T_IQ4_NL,
                };
                (t.name, (t.dims, ty))
            })
            .collect()
    }

    fn with_engram(c: &Ds41Config, mut t: HashMap<String, (Vec<u64>, u32)>) -> HashMap<String, (Vec<u64>, u32)> {
        let e = c.engram.as_ref().unwrap();
        t.insert("per_layer_token_embd.weight".into(), (vec![e.head_dim as u64, 768_022_850], T_IQ4_NL));
        t
    }

    #[test]
    fn tensor_table_counts_match_the_real_file() {
        let c = real();
        let table = tensor_table(&c);
        // 1043 tensors in the file: the table minus the optional image-token bias, plus the
        // Engram table.
        let required = table.iter().filter(|t| !t.optional).count();
        assert_eq!(required + 1, 1043 - 40, "required tensors without the 40 optional biases");
        assert_eq!(table.len() + 1, 1043);
        let n = |s: &str| table.iter().filter(|t| t.name.ends_with(s)).count();
        assert_eq!(n("attn_compressor_gate.weight"), 3);
        assert_eq!(n("attn_compressor_kv.weight"), 4);
        assert_eq!(n("indexer.attn_k.weight"), 4);
        assert_eq!(n("indexer.attn_q_b.weight"), 8);
        assert_eq!(n("engram_kv.weight"), 2);
        assert_eq!(n("ffn_gate_exps.weight"), 40);
    }

    #[test]
    fn validation_accepts_a_consistent_listing_and_names_the_broken_tensor() {
        let c = real();
        let good = with_engram(&c, synthetic(&c));
        validate_tensors(&c, |n| good.get(n).cloned()).unwrap();

        let mut t = good.clone();
        t.remove("blk.7.ffn_norm.weight");
        let e = validate_tensors(&c, |n| t.get(n).cloned()).unwrap_err().to_string();
        assert!(e.contains("blk.7.ffn_norm.weight") && e.contains("missing"), "{e}");

        let mut t = good.clone();
        t.get_mut("blk.3.ffn_gate_exps.weight").unwrap().0 = vec![5120, 2304, 191];
        let e = validate_tensors(&c, |n| t.get(n).cloned()).unwrap_err().to_string();
        assert!(e.contains("blk.3.ffn_gate_exps.weight") && e.contains("shape"), "{e}");

        let mut t = good.clone();
        t.get_mut("blk.3.ffn_down_exps.weight").unwrap().1 = T_Q5_K;
        let e = validate_tensors(&c, |n| t.get(n).cloned()).unwrap_err().to_string();
        assert!(e.contains("blk.3.ffn_down_exps.weight") && e.contains("type"), "{e}");

        let mut t = good.clone();
        t.get_mut("blk.0.hc_attn_fn.weight").unwrap().1 = T_F16;
        assert!(validate_tensors(&c, |n| t.get(n).cloned()).is_err());

        let mut t = good.clone();
        t.get_mut("per_layer_token_embd.weight").unwrap().0 = vec![256, 1000];
        let e = validate_tensors(&c, |n| t.get(n).cloned()).unwrap_err().to_string();
        assert!(e.contains("too few"), "{e}");

        // a layer-20 compressor gate would mean ratio 2 there; the table must not expect one
        assert!(!good.contains_key("blk.20.attn_compressor_gate.weight"));
        // the optional image-token bias may be absent
        let mut t = good.clone();
        t.remove("blk.0.exp_probs_b_vl.bias");
        validate_tensors(&c, |n| t.get(n).cloned()).unwrap();
    }

    /// Header-only check against the real six-shard file: config, every tensor shape and type,
    /// and the per-type expert tensor counts. No tensor data is read.
    /// `OJAS_DS41_GGUF=<path of shard 00001>` names the file.
    #[test]
    #[ignore = "needs the real deepseek41 GGUF shards"]
    fn real_file_headers() {
        let path = std::env::var("OJAS_DS41_GGUF").expect("set OJAS_DS41_GGUF to the first shard");
        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.tensors.len(), 1043);
        let c = Ds41Config::from_gguf(&g).unwrap();
        assert_eq!(c, real(), "config from the file differs from the golden metadata");
        validate_tensors(&c, |n| g.tensors.get(n).map(|t| (t.dims.clone(), t.ggml_type))).unwrap();
        let mut counts = std::collections::BTreeMap::new();
        for il in 0..c.n_layer {
            for part in ["gate", "up", "down"] {
                let t = &g.tensors[&format!("blk.{il}.ffn_{part}_exps.weight")];
                *counts.entry(t.ggml_type).or_insert(0usize) += 1;
            }
        }
        assert_eq!(counts.get(&T_IQ1_M), Some(&60));
        assert_eq!(counts.get(&T_IQ2_XXS), Some(&42));
        assert_eq!(counts.get(&T_IQ2_XS), Some(&18));
    }

    #[test]
    fn engram_rows_follow_the_definition() {
        let e = EngramConfig {
            layers: vec![1, 14], ngram_size: 4, heads_per_ngram: 2, head_dim: 256,
            multipliers: vec![3, 5, 7, 11, 13, 17, 19, 23],
            head_offsets: (0..12).map(|i| 1000 * i).collect(),
            head_vocab_sizes: (0..12).map(|i| 97 + i).collect(),
            pad_token_id: 2, token_map_len: 10,
        };
        let map: Vec<i64> = vec![0, 1, 2, 3, 4, 5, 6, -1, 8, 9];
        let toks = [4u32, 5, 6, 7, 3];
        let by_hand = |ei: usize, m: [u64; 4]| -> Vec<u64> {
            let mu = &e.multipliers[ei * 4..ei * 4 + 4];
            let mut r = m[0] * mu[0];
            let mut out = vec![];
            for o in 1..4 {
                r ^= m[o] * mu[o];
                for h in 0..2 {
                    let c = ei * 6 + (o - 1) * 2 + h;
                    out.push(r % e.head_vocab_sizes[c] + e.head_offsets[c]);
                }
            }
            out
        };
        // pos 2: full window 6,5,4 then the start of the text -> pad (id 2)
        assert_eq!(engram_rows(&e, 0, &map, &toks, 2), by_hand(0, [6, 5, 4, 2]));
        // pos 3 is token 7 (dead): every shift is pad
        assert_eq!(engram_rows(&e, 1, &map, &toks, 3), by_hand(1, [2, 2, 2, 2]));
        // pos 4: token 3, then dead token 7 at shift 1 cuts shifts 1.. to pad
        assert_eq!(engram_rows(&e, 0, &map, &toks, 4), by_hand(0, [3, 2, 2, 2]));
        // pos 0: only the token itself
        assert_eq!(engram_rows(&e, 0, &map, &toks, 0), by_hand(0, [4, 2, 2, 2]));
        // every row stays inside its own bucket range
        for (i, r) in engram_rows(&e, 1, &map, &toks, 2).iter().enumerate() {
            let c = 6 + i;
            assert!(*r >= e.head_offsets[c] && *r < e.head_offsets[c] + e.head_vocab_sizes[c]);
        }
    }
}
