//! Header-level loader for the `deepseek41` GGUF (any number of shards).
//!
//! Dense tensors are located here and uploaded by the runner in their file format; the three
//! stacked expert tensors of every layer are never read by the loader. It records
//! `(shard, offset, bytes, type)` per tensor, and an expert's bytes are the contiguous range
//! `offset + e * bytes / n_expert` (the expert index is the slowest dimension).

use anyhow::{anyhow, bail, ensure, Result};
use half::f16;
use ojas_arch::deepseek41::{self as arch, Ds41Config};
use ojas_formats::gguf::Gguf;

/// Where a tensor's bytes sit in the split file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorLoc {
    pub name: String,
    /// Shard index (0-based).
    pub part: usize,
    /// Absolute byte offset inside that shard.
    pub offset: u64,
    pub bytes: u64,
    pub ggml_type: u32,
    pub dims: Vec<u64>,
}

/// One stacked expert tensor (`gate`, `up` or `down` of one layer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertTensor {
    pub loc: TensorLoc,
    pub n_expert: usize,
}

impl ExpertTensor {
    /// Bytes of one expert's slice.
    pub fn expert_bytes(&self) -> u64 {
        self.loc.bytes / self.n_expert as u64
    }
    /// `(shard, absolute offset, length)` of expert `e`.
    pub fn expert_range(&self, e: usize) -> (usize, u64, u64) {
        assert!(e < self.n_expert, "expert {e} out of {}", self.n_expert);
        let n = self.expert_bytes();
        (self.loc.part, self.loc.offset + e as u64 * n, n)
    }
}

/// Everything the runner needs to know about the file, with no weight data in it.
pub struct Ds41Layout {
    pub cfg: Ds41Config,
    /// Every tensor of the table that is present, keyed by name.
    pub tensors: std::collections::HashMap<String, TensorLoc>,
    /// Per layer: `[gate, up, down]` expert tensors.
    pub experts: Vec<[ExpertTensor; 3]>,
    /// The Engram table location, when the config has Engram layers.
    pub engram_table: Option<TensorLoc>,
    gguf: Gguf,
}

impl Ds41Layout {
    /// Open shard 1 of the model (the other shards are found from its name), parse and validate.
    pub fn open(path: &str) -> Result<Self> {
        Self::from_gguf(Gguf::open(path)?)
    }

    pub fn from_gguf(gguf: Gguf) -> Result<Self> {
        let cfg = Ds41Config::from_gguf(&gguf)?;
        arch::validate_tensors(&cfg, |n| gguf.tensors.get(n).map(|t| (t.dims.clone(), t.ggml_type)))?;
        let loc = |name: &str| -> Result<TensorLoc> {
            let (part, offset, bytes, ggml_type) =
                gguf.tensor_meta(name).ok_or_else(|| anyhow!("tensor {name} has a type with no known size"))?;
            Ok(TensorLoc { name: name.into(), part, offset, bytes, ggml_type, dims: gguf.tensors[name].dims.clone() })
        };
        let mut tensors = std::collections::HashMap::new();
        for t in arch::tensor_table(&cfg) {
            if gguf.tensors.contains_key(&t.name) {
                tensors.insert(t.name.clone(), loc(&t.name)?);
            }
        }
        let mut experts = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let mk = |part: &str| -> Result<ExpertTensor> {
                let l = tensors[&format!("blk.{il}.ffn_{part}_exps.weight")].clone();
                ensure!(
                    l.bytes % cfg.n_expert as u64 == 0,
                    "tensor {} has {} bytes, not a multiple of {} experts",
                    l.name,
                    l.bytes,
                    cfg.n_expert
                );
                Ok(ExpertTensor { loc: l, n_expert: cfg.n_expert })
            };
            experts.push([mk("gate")?, mk("up")?, mk("down")?]);
        }
        let engram_table = if cfg.engram.is_some() { Some(loc("per_layer_token_embd.weight")?) } else { None };
        Ok(Self { cfg, tensors, experts, engram_table, gguf })
    }

    pub fn loc(&self, name: &str) -> Result<&TensorLoc> {
        self.tensors.get(name).ok_or_else(|| anyhow!("deepseek41: tensor {name} is not part of the model"))
    }

    /// Paths of the shards, in shard order.
    pub fn shard_paths(&self) -> Vec<std::path::PathBuf> {
        self.gguf.shard_paths()
    }

    /// The reader, for the small tensors the runner reads whole or by row.
    pub fn gguf_mut(&mut self) -> &mut Gguf {
        &mut self.gguf
    }

    /// The Engram token map (`engram.token_map`), when the file has one.
    pub fn token_map(&self) -> Option<Vec<i64>> {
        self.gguf.int_arr(&format!("{}.engram.token_map", arch::ARCH)).cloned()
    }

    /// Read a small tensor's raw file bytes. Refuses expert tensors and the Engram table:
    /// those are streamed, never read whole.
    pub fn read_raw(&mut self, name: &str) -> Result<Vec<u8>> {
        if name == "per_layer_token_embd.weight" || name.contains("_exps.") {
            bail!("deepseek41: {name} is streamed by range, not read whole");
        }
        let (_, _, bytes) = self.gguf.read_tensor_raw(name)?;
        Ok(bytes)
    }

    /// Read `out.len()` bytes of expert `e` of one expert tensor starting `skip` bytes into the
    /// slice. Used by tests and the streamer's byte-exact checks.
    pub fn read_expert_at(&self, t: &ExpertTensor, e: usize, skip: u64, out: &mut [u8]) -> Result<()> {
        let (part, off, len) = t.expert_range(e);
        ensure!(skip + out.len() as u64 <= len, "read past the end of expert {e} of {}", t.loc.name);
        self.gguf.read_at(part, off + skip, out)?;
        Ok(())
    }

    /// Expert tensor type per layer, `[gate, up, down]`.
    pub fn expert_types(&self) -> Vec<[u32; 3]> {
        self.experts.iter().map(|l| [l[0].loc.ggml_type, l[1].loc.ggml_type, l[2].loc.ggml_type]).collect()
    }
}

/// A BF16 matrix as the runner will hold it.
#[derive(Clone, Debug, PartialEq)]
pub enum Bf16Weights {
    /// Every weight is representable in f16 range: stored as f16.
    F16(Vec<f16>),
    /// At least one weight is outside f16's finite range: kept as f32 so no value saturates.
    /// Only produced under [`RangePolicy::KeepF32`].
    F32(Vec<f32>),
}

/// What to do with a BF16 matrix holding a finite weight beyond the f16 range (|w| > 65504).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RangePolicy {
    /// Refuse the matrix: the load aborts, naming the tensor. The plan's rule and the default.
    #[default]
    Abort,
    /// Keep the whole matrix as f32, and say so in the report (and on stderr).
    KeepF32,
}

/// What `convert_bf16` found, returned with the weights so a fallback is never silent.
#[derive(Clone, Debug, PartialEq)]
pub struct Bf16Report {
    pub elements: usize,
    /// Largest finite magnitude seen.
    pub max_abs: f32,
    /// Finite weights with `|w| > 65504`.
    pub out_of_range: usize,
    /// True when the matrix is held as f32 because of them.
    pub kept_f32: bool,
}

impl Bf16Report {
    /// The line to log when the matrix did not become f16; `None` when it did.
    pub fn log_line(&self, name: &str) -> Option<String> {
        self.kept_f32.then(|| {
            format!("deepseek41: {name}: {} of {} BF16 weights exceed the f16 range (max |w| {}); kept as f32",
                    self.out_of_range, self.elements, self.max_abs)
        })
    }
}

/// A converted BF16 matrix and the report of how.
#[derive(Clone, Debug, PartialEq)]
pub struct Bf16Conversion {
    pub weights: Bf16Weights,
    pub report: Bf16Report,
}

/// Convert a little-endian BF16 byte slice of tensor `name`. f16 is chosen only when every
/// `|w| <= 65504`. A weight beyond that aborts under [`RangePolicy::Abort`] (the default); under
/// [`RangePolicy::KeepF32`] the whole matrix stays f32, the report says so and the line is
/// written to stderr. A non-finite weight is a corrupt file and aborts under either policy.
pub fn convert_bf16(name: &str, bytes: &[u8], policy: RangePolicy) -> Result<Bf16Conversion> {
    ensure!(bytes.len() % 2 == 0, "deepseek41: {name}: BF16 data has an odd byte count {}", bytes.len());
    let f: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect();
    ensure!(f.iter().all(|v| v.is_finite()), "deepseek41: {name}: BF16 weights are not all finite");
    let max_abs = f.iter().fold(0f32, |m, v| m.max(v.abs()));
    let out_of_range = f.iter().filter(|v| v.abs() > 65504.0).count();
    let mut report = Bf16Report { elements: f.len(), max_abs, out_of_range, kept_f32: false };
    if out_of_range == 0 {
        return Ok(Bf16Conversion { weights: Bf16Weights::F16(f.iter().map(|&v| f16::from_f32(v)).collect()), report });
    }
    match policy {
        RangePolicy::Abort => bail!(
            "deepseek41: {name}: {out_of_range} of {} BF16 weights exceed the f16 range (max |w| {max_abs}); \
             set RangePolicy::KeepF32 to keep this matrix as f32",
            f.len()),
        RangePolicy::KeepF32 => {
            report.kept_f32 = true;
            eprintln!("{}", report.log_line(name).unwrap());
            Ok(Bf16Conversion { weights: Bf16Weights::F32(f), report })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(v: f32) -> [u8; 2] {
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    }

    #[test]
    fn bf16_in_range_becomes_f16() {
        let bytes: Vec<u8> = [1.0f32, -2.5, 0.0, 65280.0].iter().flat_map(|&v| bf16(v)).collect();
        match convert_bf16("w", &bytes, RangePolicy::Abort).unwrap().weights {
            Bf16Weights::F16(v) => {
                assert_eq!(v.iter().map(|x| x.to_f32()).collect::<Vec<_>>(), vec![1.0, -2.5, 0.0, 65280.0]);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn bf16_out_of_range_aborts_by_default_and_names_the_tensor() {
        for bad in [70000.0f32, -1.0e9] {
            let bytes: Vec<u8> = [1.0f32, bad].iter().flat_map(|&v| bf16(v)).collect();
            let err = convert_bf16("blk.3.ffn_gate_inp.weight", &bytes, RangePolicy::default()).unwrap_err().to_string();
            assert!(err.contains("blk.3.ffn_gate_inp.weight") && err.contains("f16 range"), "{err}");
        }
        assert!(convert_bf16("t", &[0u8; 3], RangePolicy::Abort).is_err());
    }

    #[test]
    fn bf16_fallback_to_f32_is_explicit_and_reported() {
        let bytes: Vec<u8> = [1.0f32, 70000.0, -2.0].iter().flat_map(|&v| bf16(v)).collect();
        let c = convert_bf16("w", &bytes, RangePolicy::KeepF32).unwrap();
        assert!(matches!(&c.weights, Bf16Weights::F32(v) if v[0] == 1.0));
        assert_eq!((c.report.elements, c.report.out_of_range, c.report.kept_f32), (3, 1, true));
        assert!(c.report.max_abs > 65504.0);
        let line = c.report.log_line("w").unwrap();
        assert!(line.contains("kept as f32") && line.contains("1 of 3"), "{line}");
        // an in-range matrix is f16 under either policy, with no log line
        let ok: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|&v| bf16(v)).collect();
        for p in [RangePolicy::Abort, RangePolicy::KeepF32] {
            let c = convert_bf16("w", &ok, p).unwrap();
            assert!(matches!(c.weights, Bf16Weights::F16(_)) && c.report.log_line("w").is_none());
        }
    }

    #[test]
    fn bf16_non_finite_is_corrupt_under_either_policy() {
        let bytes: Vec<u8> = [1.0f32, f32::INFINITY].iter().flat_map(|&v| bf16(v)).collect();
        for p in [RangePolicy::Abort, RangePolicy::KeepF32] {
            assert!(convert_bf16("w", &bytes, p).is_err());
        }
    }

    #[test]
    fn expert_ranges_tile_the_tensor() {
        let t = ExpertTensor {
            loc: TensorLoc { name: "x".into(), part: 2, offset: 1000, bytes: 192 * 40, ggml_type: 16, dims: vec![] },
            n_expert: 192,
        };
        assert_eq!(t.expert_bytes(), 40);
        assert_eq!(t.expert_range(0), (2, 1000, 40));
        assert_eq!(t.expert_range(191), (2, 1000 + 191 * 40, 40));
    }

    /// Opens the six real shards (headers only) and checks the layout. No GPU.
    #[test]
    #[ignore = "needs the real deepseek41 GGUF shards"]
    fn real_layout() {
        let path = std::env::var("OJAS_DS41_GGUF").expect("set OJAS_DS41_GGUF to the first shard");
        let mut l = Ds41Layout::open(&path).unwrap();
        assert_eq!(l.cfg.n_layer, 40);
        let mut counts = std::collections::BTreeMap::new();
        for t in l.expert_types().iter().flatten() {
            *counts.entry(*t).or_insert(0usize) += 1;
        }
        assert_eq!(counts[&arch::T_IQ1_M], 60);
        assert_eq!(counts[&arch::T_IQ2_XXS], 42);
        assert_eq!(counts[&arch::T_IQ2_XS], 18);
        // per-expert slices are whole blocks: 66 B / 256 weights for IQ2_XXS, and so on
        for il in 0..40 {
            for t in &l.experts[il] {
                let elems = t.loc.dims[0] * t.loc.dims[1];
                assert_eq!(t.expert_bytes() * 256 % elems, 0, "{}", t.loc.name);
                let (_, off, n) = t.expert_range(t.n_expert - 1);
                assert_eq!(off + n, t.loc.offset + t.loc.bytes);
            }
        }
        // the Engram table is placed in the last shard and is not read whole
        let e = l.engram_table.clone().unwrap();
        assert_eq!(e.part, 5);
        assert!(l.read_raw(&e.name).is_err());
        // a real expert slice reads back and is not all zeros
        let t = l.experts[0][0].clone();
        let mut buf = vec![0u8; 4096];
        l.read_expert_at(&t, 191, 0, &mut buf).unwrap();
        assert!(buf.iter().any(|&b| b != 0));
        // the router of layer 0 is BF16 and converts
        let raw = l.read_raw("blk.0.ffn_gate_inp.weight").unwrap();
        assert_eq!(raw.len(), 5120 * 192 * 2);
        let w = convert_bf16("blk.0.ffn_gate_inp.weight", &raw, RangePolicy::Abort).unwrap().weights;
        eprintln!("layer 0 router converted to {}", match w { Bf16Weights::F16(_) => "f16", Bf16Weights::F32(_) => "f32" });
    }
}
