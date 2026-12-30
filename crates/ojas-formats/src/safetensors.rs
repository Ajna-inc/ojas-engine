//! Minimal safetensors reader (header JSON + raw little-endian data). Enough
//! to load reference checkpoints (Mimi codec) directly without a GGUF
//! conversion pass: F32 and BF16 tensors → Vec<f32>.

use anyhow::{anyhow, bail, ensure, Result};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub struct SafeTensors {
    data: Backing,
    /// the header's `__metadata__` strings
    metadata: HashMap<String, String>,
    /// name → (dtype, shape, byte range)
    index: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

/// The file's bytes: mapped, so that a tensor is read from the page cache when it is asked
/// for and nothing is copied up front (a file read whole is as much anonymous memory as the
/// file is long, for as long as the reader lives). A file that cannot be mapped is read.
enum Backing {
    Map(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Backing {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Backing::Map(m) => m,
            Backing::Owned(v) => v,
        }
    }
}

/// The weight of an int8 "convrot" tensor (`[n][k]` codes, one scale a row, every run of 256 columns turned by a
/// normalised Hadamard matrix before it was quantised) as float32, turned back. The turn is its own inverse.
pub fn convrot_dense(name: &str, codes: &[u8], scale: &[f32]) -> Result<Vec<f32>> {
    const RUN: usize = 256;
    ensure!(!scale.is_empty() && codes.len() % scale.len() == 0, "{name}: {} codes for {} scales", codes.len(), scale.len());
    let k = codes.len() / scale.len();
    ensure!(k % RUN == 0, "{name}: int8 weights {k} wide, not in runs of {RUN}");
    let mut w: Vec<f32> = codes.chunks_exact(k).zip(scale).flat_map(|(row, s)| row.iter().map(move |&c| f32::from(c as i8) * s)).collect();
    for v in w.chunks_exact_mut(RUN) {
        for stride in [1, 4, 16, 64] {
            for group in (0..RUN).step_by(4 * stride) {
                for f in group..group + stride {
                    let [a, b, c, d] = [v[f], v[f + stride], v[f + 2 * stride], v[f + 3 * stride]];
                    let h = 0.5 * (a + b + c + d);
                    (v[f], v[f + stride], v[f + 2 * stride], v[f + 3 * stride]) = (h - d, h - c, h - b, h - a);
                }
            }
        }
    }
    Ok(w)
}

/// An `F8_E4M3` byte: a sign, 4 exponent bits biased by 7, 3 of mantissa; only `S.1111.111` is not a number.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from(b >> 3 & 15), f32::from(b & 7));
    sign * match e {
        0 => m / 512.0,
        15 if m == 7.0 => f32::NAN,
        _ => (1.0 + m / 8.0) * 2.0f32.powi(e - 7),
    }
}

impl SafeTensors {
    /// [`Self::open`] for a file that holds several models' tensors under prefixes (`vae.`, `audio_vae.`, ...): when any
    /// name starts with `prefix`, only those are kept, with the prefix taken off; a file without any is opened as it is.
    pub fn open_prefixed(path: &str, prefix: &str) -> Result<SafeTensors> {
        let mut st = Self::open(path)?;
        if st.index.keys().any(|k| k.starts_with(prefix)) {
            let old = std::mem::take(&mut st.index);
            st.index = old.into_iter().filter_map(|(k, v)| k.strip_prefix(prefix).map(|k| (k.to_string(), v))).collect();
        }
        Ok(st)
    }

    /// A string of the header's `__metadata__` (the released checkpoints carry their `config` there).
    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn open(path: &str) -> Result<SafeTensors> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the file is only read; a file cut short by someone else while mapped is a
        // fault the caller shares with every reader that maps a model.
        let data = match unsafe { memmap2::Mmap::map(&file) } {
            Ok(m) if m.len() >= 8 => Backing::Map(m),
            _ => Backing::Owned(std::fs::read(path)?),
        };
        ensure!(data.len() >= 8, "{path}: not a safetensors file");
        let n = u64::from_le_bytes(data[..8].try_into()?) as usize;
        ensure!(n <= data.len() - 8, "{path}: the header is longer than the file");
        let hdr: serde_json::Value = serde_json::from_slice(&data[8..8 + n])?;
        let base = 8 + n;
        let mut index = HashMap::new();
        let mut metadata = HashMap::new();
        for (k, v) in hdr.as_object().ok_or_else(|| anyhow!("bad header"))? {
            if k == "__metadata__" {
                metadata.extend(v.as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))));
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect()).unwrap_or_default();
            let offs = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{k}: no offsets"))?;
            let (s, e) = (offs[0].as_u64().unwrap() as usize, offs[1].as_u64().unwrap() as usize);
            index.insert(k.clone(), (dtype, shape, base + s, base + e));
        }
        Ok(SafeTensors { data, metadata, index })
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.index.get(name).map(|(_, s, _, _)| s.as_slice()).ok_or_else(|| anyhow!("tensor {name} not found"))
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    /// Tensor as f32 (F32 pass-through, BF16 widened).
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (dtype, _shape, s, e) = self.index.get(name).ok_or_else(|| anyhow!("tensor {name} not found"))?;
        let b = &self.data[*s..*e];
        Ok(match dtype.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
            "F16" => b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            // an int8 weight with its row scales beside it (`x.weight` and `x.weight_scale`)
            "I8" => convrot_dense(name, b, &self.f32(&format!("{name}_scale"))?)?,
            // an fp8 weight with its one scale beside it (`x.weight` and `x.weight_scale`), as the released LTX 2.3 file
            // has it; without a scale the bytes are the values
            "F8_E4M3" => {
                let scale = match self.index.contains_key(&format!("{name}_scale")) {
                    true => self.f32(&format!("{name}_scale"))?.first().copied().unwrap_or(1.0),
                    false => 1.0,
                };
                b.iter().map(|&v| e4m3_to_f32(v) * scale).collect()
            }
            t => bail!("{name}: unsupported dtype {t}"),
        })
    }
}

/// Load a (possibly sharded) published checkpoint directory: every tensor whose name
/// passes `want` → (shape, f32 data). Shards are opened one at a time so peak
/// memory is one shard + the harvested tensors. Falls back to a single
/// `model.safetensors` when there is no index.json.
pub fn load_dir_f32(
    dir: &str,
    want: impl Fn(&str) -> bool,
) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
    let idx_path = format!("{dir}/model.safetensors.index.json");
    let shards: Vec<String> = if let Ok(bytes) = std::fs::read(&idx_path) {
        let idx: serde_json::Value = serde_json::from_slice(&bytes)?;
        let map = idx["weight_map"].as_object().ok_or_else(|| anyhow!("bad index.json"))?;
        let mut files: Vec<String> =
            map.values().filter_map(|v| v.as_str().map(String::from)).collect();
        files.sort();
        files.dedup();
        files
    } else {
        vec!["model.safetensors".to_string()]
    };
    let mut out = HashMap::new();
    for f in &shards {
        let st = SafeTensors::open(&format!("{dir}/{f}"))?;
        let names: Vec<String> = st.names().filter(|n| want(n)).cloned().collect();
        for n in names {
            let shape = st.shape(&n)?.to_vec();
            out.insert(n.clone(), (shape, st.f32(&n)?));
        }
    }
    Ok(out)
}

// ============================================================================
// Multi-shard reader for published checkpoints (`model.safetensors.index.json`)
// ============================================================================
//
// The helper above reads one file fully into RAM and only widens floats. Modern
// open-weight checkpoints (gpt-oss and friends) are sharded across several
// multi-GB `.safetensors` files indexed by `model.safetensors.index.json`, and
// carry non-float dtypes — `U8` for packed 4-bit weights, `F8_E4M3`/`F8_E5M2`
// for FP8 scales/weights, alongside `BF16`/`F16`/`F32`. `SafeIndex` parses the
// index (or a single `model.safetensors`), records every tensor's dtype, shape
// and byte range without reading the data, and reads a tensor's raw bytes on
// demand by seeking into its shard — so peak memory is one tensor, not one
// shard. `config.json` alongside is exposed for arch detection.

/// One tensor's location, as recorded from a shard header. `begin`/`end` are
/// byte offsets into the shard's data section, i.e. already past the header.
#[derive(Clone, Debug)]
pub struct STensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Shard file name (relative to the checkpoint dir).
    pub shard: String,
    pub begin: usize,
    pub end: usize,
}

impl STensor {
    /// Number of elements (product of the shape; scalars are 1).
    pub fn numel(&self) -> usize {
        self.shape.iter().product::<usize>().max(if self.shape.is_empty() { 1 } else { 0 })
    }
    /// Size in bytes of the on-disk tensor.
    pub fn nbytes(&self) -> usize {
        self.end - self.begin
    }
}

/// Bytes per element for a safetensors dtype, or `None` for unknown/bool-packed.
pub fn dtype_size(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E5M2" | "I8" | "U8" | "BOOL" => 1,
        _ => return None,
    })
}

/// A parsed (possibly sharded) safetensors checkpoint directory.
pub struct SafeIndex {
    dir: PathBuf,
    /// tensor name -> location.
    tensors: HashMap<String, STensor>,
    /// `__metadata__` from the shard headers / index (merged).
    metadata: HashMap<String, String>,
    /// shard file name -> data-section base offset (`8 + header_len`).
    shard_base: HashMap<String, usize>,
}

impl SafeIndex {
    /// Open a checkpoint directory. Uses `model.safetensors.index.json` when
    /// present (the sharded layout), else a single `model.safetensors`.
    pub fn open(dir: impl AsRef<Path>) -> Result<SafeIndex> {
        let dir = dir.as_ref().to_path_buf();
        let idx_path = dir.join("model.safetensors.index.json");
        let shards: Vec<String> = if let Ok(bytes) = std::fs::read(&idx_path) {
            let idx: serde_json::Value = serde_json::from_slice(&bytes)?;
            let map = idx
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| anyhow!("index.json: no weight_map object"))?;
            let mut files: Vec<String> =
                map.values().filter_map(|v| v.as_str().map(String::from)).collect();
            files.sort();
            files.dedup();
            if files.is_empty() {
                bail!("index.json: weight_map is empty");
            }
            files
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                bail!("no model.safetensors.index.json and no model.safetensors in {}", dir.display());
            }
            vec!["model.safetensors".to_string()]
        };

        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        let mut shard_base = HashMap::new();
        for shard in &shards {
            let (base, hdr) = read_header(&dir.join(shard))?;
            shard_base.insert(shard.clone(), base);
            let obj = hdr.as_object().ok_or_else(|| anyhow!("{shard}: header not an object"))?;
            for (k, v) in obj {
                if k == "__metadata__" {
                    if let Some(m) = v.as_object() {
                        for (mk, mv) in m {
                            if let Some(s) = mv.as_str() {
                                metadata.insert(mk.clone(), s.to_string());
                            }
                        }
                    }
                    continue;
                }
                let dtype = v["dtype"].as_str().unwrap_or("").to_string();
                let shape: Vec<usize> = v["shape"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
                    .unwrap_or_default();
                let offs = v["data_offsets"]
                    .as_array()
                    .ok_or_else(|| anyhow!("{shard}:{k}: no data_offsets"))?;
                // A malformed header must be a clean error, not a panic on `offs[1]`
                // or a `begin > end` underflow that `nbytes()` turns into a huge
                // `vec!` alloc. Validate the pair before trusting it.
                if offs.len() != 2 {
                    bail!("{shard}:{k}: data_offsets must have exactly 2 elements, got {}", offs.len());
                }
                let begin = offs[0].as_u64().ok_or_else(|| anyhow!("{shard}:{k}: bad begin offset"))? as usize;
                let end = offs[1].as_u64().ok_or_else(|| anyhow!("{shard}:{k}: bad end offset"))? as usize;
                if begin > end {
                    bail!("{shard}:{k}: data_offsets begin {begin} > end {end}");
                }
                let t = STensor { dtype, shape, shard: shard.clone(), begin, end };
                // Cross-check the byte span against dtype × element count when the
                // dtype is known — catches a header whose offsets disagree with the
                // declared shape before a later read walks off the tensor.
                if let Some(esz) = dtype_size(&t.dtype) {
                    let expect = t.numel() * esz;
                    if t.nbytes() != expect {
                        bail!(
                            "{shard}:{}: byte span {} ≠ numel {} × {} = {expect}",
                            k, t.nbytes(), t.numel(), esz
                        );
                    }
                }
                tensors.insert(k.clone(), t);
            }
        }
        Ok(SafeIndex { dir, tensors, metadata, shard_base })
    }

    /// One `.safetensors` file whatever its name, read tensor by tensor like a directory.
    pub fn open_file(path: impl AsRef<Path>) -> Result<SafeIndex> {
        let path = path.as_ref();
        let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let shard = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| anyhow!("not a file path"))?.to_string();
        let (base, hdr) = read_header(path)?;
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        for (k, v) in hdr.as_object().ok_or_else(|| anyhow!("{shard}: header not an object"))? {
            if k == "__metadata__" {
                for (mk, mv) in v.as_object().into_iter().flatten() {
                    if let Some(t) = mv.as_str() {
                        metadata.insert(mk.clone(), t.to_string());
                    }
                }
                continue;
            }
            let offs = v["data_offsets"].as_array().filter(|o| o.len() == 2).ok_or_else(|| anyhow!("{shard}:{k}: no data_offsets"))?;
            let (Some(begin), Some(end)) = (offs[0].as_u64(), offs[1].as_u64()) else { bail!("{shard}:{k}: bad offsets") };
            if begin > end {
                bail!("{shard}:{k}: data_offsets begin {begin} > end {end}");
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect()).unwrap_or_default();
            tensors.insert(k.clone(), STensor { dtype, shape, shard: shard.clone(), begin: begin as usize, end: end as usize });
        }
        let shard_base = HashMap::from([(shard, base)]);
        Ok(SafeIndex { dir, tensors, metadata, shard_base })
    }

    /// The same index with `prefix` taken off the front of every name that has it (a whole checkpoint's
    /// `model.diffusion_model.` is one of them); names without it stay.
    pub fn without_prefix(mut self, prefix: &str) -> SafeIndex {
        self.tensors = self.tensors.into_iter().map(|(k, v)| (k.strip_prefix(prefix).map_or(k.clone(), String::from), v)).collect();
        self
    }

    /// `len` bytes of a tensor from byte `offset`.
    pub fn read_slice(&self, name: &str, offset: usize, len: usize) -> Result<Vec<u8>> {
        let t = self.tensors.get(name).ok_or_else(|| anyhow!("{name} not found"))?;
        if offset.checked_add(len).is_none_or(|end| end > t.nbytes()) {
            bail!("{name}: bytes {offset}+{len} are outside its {}", t.nbytes());
        }
        let base = *self.shard_base.get(&t.shard).ok_or_else(|| anyhow!("{name}: shard {} not indexed", t.shard))?;
        let mut f = std::fs::File::open(self.dir.join(&t.shard))?;
        f.seek(SeekFrom::Start((base + t.begin + offset) as u64))?;
        let mut out = vec![0; len];
        f.read_exact(&mut out)?;
        Ok(out)
    }

    /// Where a tensor's bytes are: its file, and their range in it.
    pub fn span(&self, name: &str) -> Result<(PathBuf, std::ops::Range<usize>)> {
        let t = self.tensors.get(name).ok_or_else(|| anyhow!("{name} not found"))?;
        let base = *self.shard_base.get(&t.shard).ok_or_else(|| anyhow!("{name}: shard {} not indexed", t.shard))? as usize;
        Ok((self.dir.join(&t.shard), base + t.begin..base + t.end))
    }

    /// Checkpoint directory.
    pub fn dir(&self) -> &Path { &self.dir }

    /// Every tensor name.
    pub fn names(&self) -> impl Iterator<Item = &String> { self.tensors.keys() }

    /// Number of tensors.
    pub fn len(&self) -> usize { self.tensors.len() }
    pub fn is_empty(&self) -> bool { self.tensors.is_empty() }

    /// Tensor location, if present.
    pub fn get(&self, name: &str) -> Option<&STensor> { self.tensors.get(name) }

    pub fn contains(&self, name: &str) -> bool { self.tensors.contains_key(name) }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice()).ok_or_else(|| anyhow!("{name} not found"))
    }
    pub fn dtype(&self, name: &str) -> Result<&str> {
        self.tensors.get(name).map(|t| t.dtype.as_str()).ok_or_else(|| anyhow!("{name} not found"))
    }

    /// Merged `__metadata__` entries.
    pub fn metadata(&self) -> &HashMap<String, String> { &self.metadata }

    /// Raw on-disk bytes of a tensor, read by seeking into its shard.
    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.tensors.get(name).ok_or_else(|| anyhow!("{name} not found"))?;
        let base = *self
            .shard_base
            .get(&t.shard)
            .ok_or_else(|| anyhow!("{name}: shard {} not indexed", t.shard))?;
        let mut f = std::fs::File::open(self.dir.join(&t.shard))?;
        f.seek(SeekFrom::Start((base + t.begin) as u64))?;
        let mut buf = vec![0u8; t.nbytes()];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Tensor widened to f32. Handles the float dtypes; errors for the packed /
    /// integer dtypes, which have no single f32 interpretation (use `read_raw`
    /// and decode with the format-specific path, e.g. `crate::mxfp4`).
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let dtype = self.dtype(name)?.to_string();
        let b = self.read_raw(name)?;
        Ok(match dtype.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "F16" => b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
            "I8" if self.tensors.contains_key(&format!("{name}_scale")) => convrot_dense(name, &b, &self.read_f32(&format!("{name}_scale"))?)?,
            t => bail!("{name}: read_f32 does not handle dtype {t}"),
        })
    }

    /// Parse `config.json` from the checkpoint dir (the published sidecar).
    pub fn config(&self) -> Result<serde_json::Value> {
        let bytes = std::fs::read(self.dir.join("config.json"))
            .map_err(|e| anyhow!("config.json: {e}"))?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Parse the common `config.json` fields used for arch detection. Keeps
    /// `serde_json` inside this crate so backend crates need not depend on it.
    pub fn hf_config(&self) -> Result<HfConfig> {
        Ok(HfConfig::from_value(&self.config()?))
    }
}

/// A handful of common published `config.json` fields, parsed once for arch detection.
/// Zero for anything the file does not carry — callers check what they need.
#[derive(Clone, Debug, Default)]
pub struct HfConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub hidden_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub intermediate_size: u64,
    pub num_local_experts: u64,
    pub num_experts_per_tok: u64,
    pub vocab_size: u64,
    /// `quantization_config.quant_method` (e.g. "mxfp4"), lower-cased.
    pub quant_method: String,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    /// `sliding_window` / attention-sink presence hints (gpt-oss).
    pub sliding_window: u64,
}

impl HfConfig {
    pub fn from_value(v: &serde_json::Value) -> HfConfig {
        let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
        let f = |k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
        HfConfig {
            architectures: v
                .get("architectures")
                .and_then(|a| a.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default(),
            model_type: s("model_type"),
            hidden_size: u("hidden_size"),
            num_hidden_layers: u("num_hidden_layers"),
            num_attention_heads: u("num_attention_heads"),
            num_key_value_heads: u("num_key_value_heads"),
            head_dim: u("head_dim"),
            intermediate_size: u("intermediate_size"),
            num_local_experts: u("num_local_experts"),
            num_experts_per_tok: u("num_experts_per_tok"),
            vocab_size: u("vocab_size"),
            quant_method: v
                .get("quantization_config")
                .and_then(|q| q.get("quant_method"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_lowercase(),
            rope_theta: f("rope_theta"),
            rms_norm_eps: f("rms_norm_eps"),
            sliding_window: u("sliding_window"),
        }
    }

    /// True for a gpt-oss checkpoint (arch name or model_type).
    pub fn is_gpt_oss(&self) -> bool {
        self.model_type.contains("gpt_oss")
            || self.architectures.iter().any(|a| a.to_lowercase().contains("gptoss"))
    }
}

/// Read a safetensors file header: returns `(data_base, header_json)` where
/// `data_base = 8 + header_len`. Only the header is read, not the tensor data.
fn read_header(path: &Path) -> Result<(usize, serde_json::Value)> {
    let mut f = std::fs::File::open(path)
        .map_err(|e| anyhow!("open {}: {e}", path.display()))?;
    let mut len_bytes = [0u8; 8];
    f.read_exact(&mut len_bytes)?;
    let n = u64::from_le_bytes(len_bytes) as usize;
    let mut hdr = vec![0u8; n];
    f.read_exact(&mut hdr)?;
    let json: serde_json::Value = serde_json::from_slice(&hdr)
        .map_err(|e| anyhow!("{}: bad header json: {e}", path.display()))?;
    Ok((8 + n, json))
}

/// Serialize tensors into safetensors bytes. Header + little-endian data, in the
/// declaration order given. Exposed so tests (and future writers) can build a
/// checkpoint without a Python dependency. `(name, dtype, shape, data)`.
pub fn serialize(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
    let mut meta = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dtype, shape, data) in tensors {
        let begin = off;
        off += data.len();
        meta.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [begin, off],
            }),
        );
    }
    let hdr = serde_json::to_vec(&serde_json::Value::Object(meta)).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr);
    for (_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    out
}

/// Write f32 tensors as a safetensors file (readable by any safetensors loader).
pub fn write_f32(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, shape, data) in tensors {
        let n = data.len() * 4;
        header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + n]}));
        off += n;
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + off);
    out.extend((h.len() as u64).to_le_bytes());
    out.extend(&h);
    for (_, _, data) in tensors {
        for v in data {
            out.extend(v.to_le_bytes());
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// Every F32 tensor of a safetensors file (name, shape, data).
pub fn read_all_f32(path: &str) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>> {
    let st = SafeTensors::open(path)?;
    let mut names: Vec<String> = st.names().cloned().collect();
    names.sort();
    names.into_iter().map(|n| Ok((n.clone(), st.shape(&n)?.to_vec(), st.f32(&n)?))).collect()
}

#[cfg(test)]
mod mapped_tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("ojas-st-{}-{name}", std::process::id()))
    }

    #[test]
    fn a_mapped_file_gives_its_tensors_back() {
        let path = temp("roundtrip.safetensors");
        let a: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5).collect();
        let b = vec![-1.0f32, 2.5, 7.0];
        write_f32(&path, &[("a".into(), vec![10, 100], a.clone()), ("b".into(), vec![3], b.clone())]).unwrap();
        let st = SafeTensors::open(path.to_str().unwrap()).unwrap();
        assert!(matches!(st.data, Backing::Map(_)), "a file is mapped, not read whole");
        assert_eq!(st.shape("a").unwrap(), &[10, 100]);
        assert_eq!(st.f32("a").unwrap(), a);
        assert_eq!(st.f32("b").unwrap(), b);
        assert!(st.f32("c").is_err());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn a_file_too_short_is_an_error_not_a_panic() {
        let path = temp("short.safetensors");
        std::fs::write(&path, [1u8, 2, 3]).unwrap();
        assert!(SafeTensors::open(path.to_str().unwrap()).is_err());
        // a header that claims more than the file holds
        let mut v = (1u64 << 40).to_le_bytes().to_vec();
        v.extend_from_slice(b"{}");
        std::fs::write(&path, v).unwrap();
        assert!(SafeTensors::open(path.to_str().unwrap()).is_err());
        std::fs::remove_file(path).ok();
    }
}
