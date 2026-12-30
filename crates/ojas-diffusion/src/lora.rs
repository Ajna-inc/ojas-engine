//! Low-rank and related weight adapters: reading, key resolution and a CPU reference.
//!
//! Supported kinds: LoRA (also with a `lora_mid` tensor), LoKr, LoHa, and full differences
//! (`.diff`, `.diff_b`, `.set_weight`). The maths follows the adapter classes in the reference pipeline's
//! `weight_adapter` package: for a weight `W [n][k]`, strength `s`,
//! `W' = W + s * alpha/rank * delta`, where `delta` is `up * down` (LoRA), a Kronecker product
//! (LoKr) or a Hadamard product of two low-rank products (LoHa). A missing `alpha` means a
//! scale of 1. DoRA (`dora_scale` beside any of the first three) is read here and applied by
//! `crate::update`. GLoRA, OFT and BOFT files are refused with [`LoraUnsupported`].
//!
//! Everything here is f32 on the CPU. A device kernel is checked against these functions, and
//! the golden files under `tests/data` were produced by `tools/lora/reference.py` from the
//! The reference pipeline code itself.

use anyhow::{anyhow, bail, Result};
use ojas_formats::safetensors::SafeIndex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::path::Path;

/// A feature of an adapter file that is not implemented. Carries the offending key or kind.
#[derive(Debug)]
pub struct LoraUnsupported(pub String);

impl fmt::Display for LoraUnsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unsupported adapter feature: {}", self.0)
    }
}

impl std::error::Error for LoraUnsupported {}

/// A dense f32 tensor, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Tensor> {
        if shape.iter().product::<usize>() != data.len() {
            bail!("tensor shape {shape:?} does not hold {} values", data.len());
        }
        Ok(Tensor { shape, data })
    }

    fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    /// Elements per leading index: the width after flattening every dimension but the first.
    fn cols(&self) -> usize {
        self.data.len() / self.rows().max(1)
    }

    fn dim(&self, i: usize) -> Result<usize> {
        self.shape.get(i).copied().ok_or_else(|| anyhow!("tensor of shape {:?} has no dimension {i}", self.shape))
    }

    /// Elements per `[i][j]` cell: the product of the dimensions after the second.
    fn spatial(&self) -> usize {
        self.shape.iter().skip(2).product()
    }
}

/// Row-major `[m][k] x [k][n]`.
fn mm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            if av != 0.0 {
                let row = &b[p * n..(p + 1) * n];
                for (o, bv) in out[i * n..(i + 1) * n].iter_mut().zip(row) {
                    *o += av * bv;
                }
            }
        }
    }
    out
}

/// `out[p][r][s] = sum_{i,j} t[i][j][s] * b[j][r] * a[i][p]` (the Tucker core expansion in
/// The reference implementation), returned flattened as `[p][r * s]`.
fn tucker(t: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (ii, jj, s) = (t.dim(0)?, t.dim(1)?, t.spatial());
    let (p, r) = (a.dim(1)?, b.dim(1)?);
    if a.dim(0)? != ii || b.dim(0)? != jj {
        bail!("tucker shapes {:?} {:?} {:?} do not agree", t.shape, a.shape, b.shape);
    }
    let mut out = vec![0f32; p * r * s];
    for i in 0..ii {
        for j in 0..jj {
            for pp in 0..p {
                let ai = a.data[i * p + pp];
                for rr in 0..r {
                    let w = ai * b.data[j * r + rr];
                    let src = &t.data[(i * jj + j) * s..(i * jj + j + 1) * s];
                    let dst = &mut out[(pp * r + rr) * s..(pp * r + rr + 1) * s];
                    for (d, v) in dst.iter_mut().zip(src) {
                        *d += w * v;
                    }
                }
            }
        }
    }
    Tensor::new(vec![p, r, s], out)
}

#[derive(Clone, Debug)]
pub struct LoraParts {
    /// `[n][r]` (extra trailing dimensions of size 1 allowed).
    pub up: Tensor,
    /// `[r][k]`, or `[r][in][1..]` when a mid tensor is present.
    pub down: Tensor,
    /// `[r][r][..spatial]` core of a convolution adapter.
    pub mid: Option<Tensor>,
    pub alpha: Option<f32>,
    /// Shape the weight is padded to before the delta is added. Not applied: see `delta`.
    pub reshape: Option<Vec<usize>>,
}

#[derive(Clone, Debug, Default)]
pub struct LokrParts {
    pub w1: Option<Tensor>,
    pub w2: Option<Tensor>,
    pub w1_a: Option<Tensor>,
    pub w1_b: Option<Tensor>,
    pub w2_a: Option<Tensor>,
    pub w2_b: Option<Tensor>,
    pub t2: Option<Tensor>,
    pub alpha: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct LohaParts {
    pub w1_a: Tensor,
    pub w1_b: Tensor,
    pub w2_a: Tensor,
    pub w2_b: Tensor,
    pub t1: Option<Tensor>,
    pub t2: Option<Tensor>,
    pub alpha: Option<f32>,
}

/// What an adapter does to one weight tensor.
#[derive(Clone, Debug)]
pub enum Adapter {
    Lora(LoraParts),
    Lokr(LokrParts),
    Loha(LohaParts),
    /// Added to the weight, scaled by the strength only.
    Diff(Tensor),
    /// Replaces the weight.
    Set(Tensor),
}

fn alpha_scale(alpha: Option<f32>, rank: usize) -> f32 {
    alpha.map_or(1.0, |a| a / rank as f32)
}

impl Adapter {
    pub fn kind(&self) -> &'static str {
        match self {
            Adapter::Lora(_) => "lora",
            Adapter::Lokr(_) => "lokr",
            Adapter::Loha(_) => "loha",
            Adapter::Diff(_) => "diff",
            Adapter::Set(_) => "set",
        }
    }

    /// The dense update for a weight with `numel` elements at strength 1, `alpha/rank`
    /// included, flattened row-major in the weight's own layout. For [`Adapter::Set`] it is the
    /// replacement weight itself.
    pub fn delta(&self, numel: usize) -> Result<Vec<f32>> {
        let (data, scale) = match self {
            Adapter::Lora(p) => {
                if p.reshape.is_some() {
                    return Err(LoraUnsupported("reshape_weight (an adapter wider than the weight)".into()).into());
                }
                let r = p.down.rows();
                let n = p.up.rows();
                if p.up.cols() != r {
                    bail!("lora up {:?} and down {:?} disagree on the rank", p.up.shape, p.down.shape);
                }
                let down = match &p.mid {
                    None => p.down.data.clone(),
                    Some(mid) => {
                        // D'[j][i][t] = sum_a mid[j][a][t] * down[a][i]
                        let (inp, s) = (p.down.cols(), mid.spatial());
                        if mid.dim(0)? != r || mid.dim(1)? != r {
                            bail!("lora mid {:?} does not match rank {r}", mid.shape);
                        }
                        let mut d = vec![0f32; r * inp * s];
                        for j in 0..r {
                            for a in 0..r {
                                let m = &mid.data[(j * r + a) * s..(j * r + a + 1) * s];
                                for i in 0..inp {
                                    let dv = p.down.data[a * inp + i];
                                    let dst = &mut d[(j * inp + i) * s..(j * inp + i + 1) * s];
                                    for (o, mv) in dst.iter_mut().zip(m) {
                                        *o += mv * dv;
                                    }
                                }
                            }
                        }
                        d
                    }
                };
                let k = down.len() / r;
                (mm(&p.up.data, &down, n, r, k), alpha_scale(p.alpha, r))
            }
            Adapter::Lokr(p) => {
                let mut dim = None;
                let w1 = match (&p.w1, &p.w1_a, &p.w1_b) {
                    (Some(w), ..) => w.clone(),
                    (None, Some(a), Some(b)) => {
                        dim = Some(b.rows());
                        Tensor::new(vec![a.rows(), b.cols()], mm(&a.data, &b.data, a.rows(), a.cols(), b.cols()))?
                    }
                    _ => bail!("lokr adapter without w1"),
                };
                let w2 = match (&p.w2, &p.w2_a, &p.w2_b, &p.t2) {
                    (Some(w), ..) => w.clone(),
                    (None, Some(a), Some(b), None) => {
                        dim = Some(b.rows());
                        Tensor::new(vec![a.rows(), b.cols()], mm(&a.data, &b.data, a.rows(), a.cols(), b.cols()))?
                    }
                    (None, Some(a), Some(b), Some(t)) => {
                        dim = Some(b.rows());
                        tucker(t, a, b)?
                    }
                    _ => bail!("lokr adapter without w2"),
                };
                // w1 [o1][i1], w2 [o2][i2][s]: delta[(a,b)][(c,d,t)] = w1[a][c] * w2[b][d][t]
                let (o1, i1) = (w1.dim(0)?, w1.cols());
                let (o2, s) = (w2.dim(0)?, w2.spatial().max(1));
                let i2 = w2.data.len() / (o2 * s);
                let width = i1 * i2 * s;
                let mut out = vec![0f32; o1 * o2 * width];
                for a in 0..o1 {
                    for b in 0..o2 {
                        let row = &mut out[(a * o2 + b) * width..(a * o2 + b + 1) * width];
                        for c in 0..i1 {
                            let x = w1.data[a * i1 + c];
                            let src = &w2.data[b * i2 * s..(b + 1) * i2 * s];
                            for (o, v) in row[c * i2 * s..(c + 1) * i2 * s].iter_mut().zip(src) {
                                *o = x * v;
                            }
                        }
                    }
                }
                let scale = match (p.alpha, dim) {
                    (Some(a), Some(d)) => a / d as f32,
                    _ => 1.0,
                };
                (out, scale)
            }
            Adapter::Loha(p) => {
                let side = |a: &Tensor, b: &Tensor, t: &Option<Tensor>| -> Result<Vec<f32>> {
                    Ok(match t {
                        Some(t) => tucker(t, a, b)?.data,
                        None => mm(&a.data, &b.data, a.rows(), a.cols(), b.cols()),
                    })
                };
                let m1 = side(&p.w1_a, &p.w1_b, &p.t1)?;
                let m2 = side(&p.w2_a, &p.w2_b, &p.t2)?;
                if m1.len() != m2.len() {
                    bail!("loha products of {} and {} elements cannot be multiplied", m1.len(), m2.len());
                }
                (m1.iter().zip(&m2).map(|(a, b)| a * b).collect(), alpha_scale(p.alpha, p.w1_b.rows()))
            }
            Adapter::Diff(t) | Adapter::Set(t) => (t.data.clone(), 1.0),
        };
        if data.len() != numel {
            bail!("{} adapter has {} elements but the weight has {numel}", self.kind(), data.len());
        }
        Ok(data.into_iter().map(|v| v * scale).collect())
    }

    /// `w += strength * delta` in place (`w` replaced for [`Adapter::Set`]).
    pub fn apply(&self, w: &mut [f32], strength: f32) -> Result<()> {
        let d = self.delta(w.len())?;
        if matches!(self, Adapter::Set(_)) {
            w.copy_from_slice(&d);
        } else {
            for (x, v) in w.iter_mut().zip(&d) {
                *x += strength * v;
            }
        }
        Ok(())
    }

    /// The low-rank factors of a LoRA, for the run-time side path. A LoRA with a mid tensor is
    /// composed into one `down` first. Other kinds have no low-rank form: `None`.
    pub fn factors(&self) -> Result<Option<Factors>> {
        let Adapter::Lora(p) = self else { return Ok(None) };
        let (r, n) = (p.down.rows(), p.up.rows());
        let down = if p.mid.is_none() {
            p.down.data.clone()
        } else {
            // Compose through the dense path with an identity on the output side.
            let eye: Vec<f32> = (0..r * r).map(|i| if i / r == i % r { 1.0 } else { 0.0 }).collect();
            let id = Adapter::Lora(LoraParts {
                up: Tensor::new(vec![r, r], eye)?,
                down: p.down.clone(),
                mid: p.mid.clone(),
                alpha: None,
                reshape: None,
            });
            id.delta(r * p.down.cols() * p.mid.as_ref().map_or(1, |m| m.spatial()))?
        };
        let k = down.len() / r;
        Ok(Some(Factors { n, k, rank: r, up: p.up.data.clone(), down, scale: vec![alpha_scale(p.alpha, r); r] }))
    }
}

/// `delta = up * diag(scale) * down`, `up [n][R]`, `down [R][k]`, one scale per rank entry.
#[derive(Clone, Debug)]
pub struct Factors {
    pub n: usize,
    pub k: usize,
    pub rank: usize,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub scale: Vec<f32>,
}

impl Factors {
    /// Several adapters on one weight as one adapter of rank `sum r`, each strength folded
    /// into its scale entries.
    pub fn concat(parts: &[(&Factors, f32)]) -> Result<Factors> {
        let first = parts.first().ok_or_else(|| anyhow!("no adapters to combine"))?.0;
        let total: usize = parts.iter().map(|(f, _)| f.rank).sum();
        let (n, k) = (first.n, first.k);
        let mut up = vec![0f32; n * total];
        let mut down = Vec::with_capacity(total * k);
        let mut scale = Vec::with_capacity(total);
        let mut at = 0;
        for (f, s) in parts {
            if f.n != n || f.k != k {
                bail!("adapters on one weight disagree on its shape: {}x{} and {}x{}", n, k, f.n, f.k);
            }
            for row in 0..n {
                up[row * total + at..row * total + at + f.rank].copy_from_slice(&f.up[row * f.rank..(row + 1) * f.rank]);
            }
            down.extend_from_slice(&f.down);
            scale.extend(f.scale.iter().map(|v| v * s));
            at += f.rank;
        }
        Ok(Factors { n, k, rank: total, up, down, scale })
    }

    /// `y[rows][n] += (x[rows][k] down^T * scale) up^T`.
    pub fn side_path(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        let mut h = vec![0f32; rows * self.rank];
        for r in 0..rows {
            for j in 0..self.rank {
                let d = &self.down[j * self.k..(j + 1) * self.k];
                let dot: f32 = x[r * self.k..(r + 1) * self.k].iter().zip(d).map(|(a, b)| a * b).sum();
                h[r * self.rank + j] = dot * self.scale[j];
            }
        }
        for r in 0..rows {
            for o in 0..self.n {
                let u = &self.up[o * self.rank..(o + 1) * self.rank];
                y[r * self.n + o] += h[r * self.rank..(r + 1) * self.rank].iter().zip(u).map(|(a, b)| a * b).sum::<f32>();
            }
        }
    }

    /// The same update as one dense matrix `[n][k]`.
    pub fn dense(&self) -> Vec<f32> {
        let scaled: Vec<f32> = self.down.chunks(self.k).zip(&self.scale).flat_map(|(row, s)| row.iter().map(move |v| v * s)).collect();
        mm(&self.up, &scaled, self.n, self.rank, self.k)
    }
}

/// How far the adapter's effect on an output differs from a reference effect:
/// `||(lora - base) - (ref_lora - ref_base)|| / ||ref_lora - ref_base||`. A plain relative
/// error of the adapted output hides a missing adapter when the update is small; this does not.
pub fn effect_error(lora: &[f32], base: &[f32], ref_lora: &[f32], ref_base: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for i in 0..lora.len() {
        let e = f64::from(lora[i]) - f64::from(base[i]);
        let r = f64::from(ref_lora[i]) - f64::from(ref_base[i]);
        num += (e - r) * (e - r);
        den += r * r;
    }
    (num.sqrt() / den.sqrt().max(1e-30)) as f32
}

/// Everything an adapter file holds for one module.
#[derive(Clone, Debug, Default)]
pub struct Module {
    pub weight: Option<Adapter>,
    /// `.diff_b`: a difference added to the bias.
    pub bias_diff: Option<Tensor>,
    /// `.dora_scale`: the magnitudes of the updated weight's rows `[n, 1]` or columns `[1, k]`.
    pub dora: Option<Tensor>,
}

/// A parsed adapter file: modules by the key prefix the file uses (the key without its
/// tensor-role suffix), sorted by name.
#[derive(Debug, Default)]
pub struct LoraFile {
    pub modules: BTreeMap<String, Module>,
    /// Keys no role was recognised for.
    pub unused: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    Up,
    Down,
    Mid,
    Alpha,
    Reshape,
    Dora,
    Lokr(&'static str),
    Hada(&'static str),
    Diff,
    DiffB,
    Set,
    Refused,
}

/// Suffix of a key, and the role of the tensor. Longer suffixes come before the shorter ones
/// they end with.
const SUFFIXES: &[(&str, Part)] = &[
    (".lora_linear_layer.up.weight", Part::Up),
    (".lora_linear_layer.down.weight", Part::Down),
    (".lora_B.default.weight", Part::Up),
    (".lora_A.default.weight", Part::Down),
    (".lora_up.weight", Part::Up),
    (".lora_down.weight", Part::Down),
    (".lora_mid.weight", Part::Mid),
    ("_lora.up.weight", Part::Up),
    ("_lora.down.weight", Part::Down),
    (".lora.up.weight", Part::Up),
    (".lora.down.weight", Part::Down),
    (".lora_B.weight", Part::Up),
    (".lora_A.weight", Part::Down),
    (".lora_B", Part::Up),
    (".lora_A", Part::Down),
    (".alpha", Part::Alpha),
    (".dora_scale", Part::Dora),
    (".reshape_weight", Part::Reshape),
    (".lokr_w1_a", Part::Lokr("w1_a")),
    (".lokr_w1_b", Part::Lokr("w1_b")),
    (".lokr_w2_a", Part::Lokr("w2_a")),
    (".lokr_w2_b", Part::Lokr("w2_b")),
    (".lokr_w1", Part::Lokr("w1")),
    (".lokr_w2", Part::Lokr("w2")),
    (".lokr_t2", Part::Lokr("t2")),
    (".hada_w1_a", Part::Hada("w1_a")),
    (".hada_w1_b", Part::Hada("w1_b")),
    (".hada_w2_a", Part::Hada("w2_a")),
    (".hada_w2_b", Part::Hada("w2_b")),
    (".hada_t1", Part::Hada("t1")),
    (".hada_t2", Part::Hada("t2")),
    (".diff_b", Part::DiffB),
    (".diff", Part::Diff),
    (".set_weight", Part::Set),
    (".oft_blocks", Part::Refused),
    (".oft_diag", Part::Refused),
    (".boft_blocks", Part::Refused),
    (".a1.weight", Part::Refused),
    (".a2.weight", Part::Refused),
    (".b1.weight", Part::Refused),
    (".b2.weight", Part::Refused),
];

fn split_key(key: &str) -> Option<(&str, Part)> {
    SUFFIXES.iter().find_map(|(s, p)| key.strip_suffix(s).map(|prefix| (prefix, *p)))
}

/// The values of a small tensor that some files store as whole numbers or in double precision.
fn numbers(idx: &SafeIndex, key: &str) -> Result<Vec<f32>> {
    Ok(match idx.dtype(key)? {
        "I64" => idx.read_raw(key)?.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().expect("8 bytes")) as f32).collect(),
        "I32" => idx.read_raw(key)?.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().expect("4 bytes")) as f32).collect(),
        "F64" => idx.read_raw(key)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")) as f32).collect(),
        _ => idx.read_f32(key)?,
    })
}

/// Tensors of one module, by role, while a file is being read.
#[derive(Default)]
struct Pending {
    up: Option<Tensor>,
    down: Option<Tensor>,
    mid: Option<Tensor>,
    alpha: Option<f32>,
    reshape: Option<Vec<usize>>,
    lokr: HashMap<&'static str, Tensor>,
    hada: HashMap<&'static str, Tensor>,
    diff: Option<Tensor>,
    diff_b: Option<Tensor>,
    set: Option<Tensor>,
    dora: Option<Tensor>,
}

impl LoraFile {
    /// Read a `.safetensors` adapter file (f32, f16 or bf16 tensors).
    pub fn open(path: impl AsRef<Path>) -> Result<LoraFile> {
        let idx = SafeIndex::open_file(path.as_ref())?;
        let mut names: Vec<&String> = idx.names().collect();
        names.sort();
        let mut pending: BTreeMap<String, Pending> = BTreeMap::new();
        let mut unused = Vec::new();
        for key in names {
            if key.starts_with("__") {
                continue;
            }
            let Some((prefix, part)) = split_key(key) else {
                unused.push(key.clone());
                continue;
            };
            let load = || -> Result<Tensor> { Tensor::new(idx.shape(key)?.to_vec(), idx.read_f32(key)?) };
            let m = pending.entry(prefix.to_string()).or_default();
            match part {
                Part::Dora => m.dora = Some(load()?),
                Part::Refused => return Err(LoraUnsupported(format!("glora, oft or boft ({key})")).into()),
                Part::Up => m.up = Some(load()?),
                Part::Down => m.down = Some(load()?),
                Part::Mid => m.mid = Some(load()?),
                Part::Alpha => {
                    m.alpha = Some(*numbers(&idx, key)?.first().ok_or_else(|| anyhow!("{key}: empty alpha"))?);
                }
                Part::Reshape => {
                    m.reshape = Some(numbers(&idx, key)?.into_iter().map(|v| v as usize).collect());
                }
                Part::Lokr(r) => {
                    m.lokr.insert(r, load()?);
                }
                Part::Hada(r) => {
                    m.hada.insert(r, load()?);
                }
                Part::Diff => m.diff = Some(load()?),
                Part::DiffB => m.diff_b = Some(load()?),
                Part::Set => m.set = Some(load()?),
            }
        }
        let mut modules = BTreeMap::new();
        for (prefix, mut p) in pending {
            if p.up.is_some() != p.down.is_some() {
                bail!("{prefix}: lora has only one of its up and down tensors");
            }
            let weight = if let (Some(up), Some(down)) = (p.up.take(), p.down.take()) {
                Some(Adapter::Lora(LoraParts { up, down, mid: p.mid.take(), alpha: p.alpha, reshape: p.reshape.take() }))
            } else if !p.hada.is_empty() {
                let mut take = |k: &str| p.hada.remove(k).ok_or_else(|| anyhow!("{prefix}: loha without hada_{k}"));
                Some(Adapter::Loha(LohaParts {
                    w1_a: take("w1_a")?,
                    w1_b: take("w1_b")?,
                    w2_a: take("w2_a")?,
                    w2_b: take("w2_b")?,
                    t1: p.hada.remove("t1"),
                    t2: p.hada.remove("t2"),
                    alpha: p.alpha,
                }))
            } else if !p.lokr.is_empty() {
                let mut t = |k: &str| p.lokr.remove(k);
                let parts = LokrParts {
                    w1: t("w1"),
                    w2: t("w2"),
                    w1_a: t("w1_a"),
                    w1_b: t("w1_b"),
                    w2_a: t("w2_a"),
                    w2_b: t("w2_b"),
                    t2: t("t2"),
                    alpha: p.alpha,
                };
                if parts.w1.is_none() && (parts.w1_a.is_none() || parts.w1_b.is_none()) || parts.w2.is_none() && (parts.w2_a.is_none() || parts.w2_b.is_none()) {
                    bail!("{prefix}: lokr is missing a factor");
                }
                Some(Adapter::Lokr(parts))
            } else if let Some(t) = p.set.take() {
                Some(Adapter::Set(t))
            } else {
                p.diff.take().map(Adapter::Diff)
            };
            if p.dora.is_some() && !matches!(weight, Some(Adapter::Lora(_) | Adapter::Lokr(_) | Adapter::Loha(_))) {
                bail!("{prefix}: a dora_scale without a LoRA, LoKr or LoHa beside it");
            }
            if weight.is_none() && p.diff_b.is_none() {
                continue; // only an alpha or a reshape: nothing to apply
            }
            modules.insert(prefix, Module { weight, bias_diff: p.diff_b.take(), dora: p.dora.take() });
        }
        Ok(LoraFile { modules, unused })
    }

    /// Match modules to the weight tensors of a model. `weights` are the model's weight names
    /// (`blocks.3.attn.q.weight`). A module prefix matches when it equals the weight name
    /// without `.weight`, after dropping a leading `diffusion_model.`, `transformer.`,
    /// `base_model.model.` or `unet.`, or in the flat spelling `lora_unet_` /
    /// `lora_transformer_` / `lycoris_` followed by the name with dots written as underscores.
    pub fn resolve<'a>(&'a self, weights: &[&str]) -> Resolved<'a> {
        let known: HashSet<&str> = weights.iter().copied().collect();
        let mut spelled: HashMap<String, &str> = HashMap::new();
        for w in weights {
            if let Some(stem) = w.strip_suffix(".weight") {
                let flat = stem.replace('.', "_");
                spelled.insert(format!("lora_unet_{flat}"), w);
                spelled.insert(format!("lora_unet__{flat}"), w);
                spelled.insert(format!("lycoris_{flat}"), w);
                spelled.insert(format!("lora_transformer_{flat}"), w);
                // Cosmos files keep the whole model under `net.`
                spelled.insert(format!("lora_unet_net_{flat}"), w);
            }
        }
        const DROP: &[&str] = &["diffusion_model.", "model.diffusion_model.", "transformer.", "base_model.model.", "unet."];
        let mut matched = Vec::new();
        let mut missing = Vec::new();
        for (prefix, module) in &self.modules {
            let mut cands = vec![prefix.as_str()];
            cands.extend(DROP.iter().filter_map(|d| prefix.strip_prefix(d)));
            // Cosmos files keep the whole model under `net.`
            let inner: Vec<&str> = cands.iter().filter_map(|c| c.strip_prefix("net.")).collect();
            cands.extend(inner);
            let hit = cands
                .iter()
                .find_map(|c| known.get(format!("{c}.weight").as_str()).map(|w| w.to_string()))
                .or_else(|| spelled.get(prefix.as_str()).map(|w| w.to_string()));
            match hit {
                Some(model_key) => matched.push(Matched { module_name: prefix.as_str(), model_key, module }),
                None => missing.push(prefix.clone()),
            }
        }
        Resolved { matched, missing }
    }
}

/// One adapter module paired with the model weight it applies to.
#[derive(Debug)]
pub struct Matched<'a> {
    pub module_name: &'a str,
    pub model_key: String,
    pub module: &'a Module,
}

impl Matched<'_> {
    /// The bias tensor name that goes with `model_key`.
    pub fn bias_key(&self) -> String {
        format!("{}.bias", self.model_key.strip_suffix(".weight").unwrap_or(&self.model_key))
    }
}

#[derive(Debug)]
pub struct Resolved<'a> {
    pub matched: Vec<Matched<'a>>,
    /// Module names no model weight was found for.
    pub missing: Vec<String>,
}

impl Resolved<'_> {
    /// An error that names up to ten unmatched modules; a half-applied adapter is worse than none.
    pub fn require_all(&self) -> Result<()> {
        if self.missing.is_empty() {
            return Ok(());
        }
        let shown: Vec<&str> = self.missing.iter().take(10).map(String::as_str).collect();
        bail!("{} adapter modules match no model weight, for example: {}", self.missing.len(), shown.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn data_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
    }

    /// Write f32 tensors as a safetensors file.
    fn write_st(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, shape, data) in tensors {
            let begin = body.len();
            for v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(name.to_string(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, body.len()]}));
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&h).unwrap();
        f.write_all(&body).unwrap();
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("ojas-lora-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    fn rnd(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 16777216.0) - 0.5
            })
            .collect()
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
        let den: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt().max(1e-12);
        assert!(num / den <= tol, "relative error {} over {tol}", num / den);
    }

    #[test]
    fn lora_matches_naive_dense() {
        let (n, k, r) = (5, 7, 3);
        let (up, down) = (rnd(n * r, 1), rnd(r * k, 2));
        let a = Adapter::Lora(LoraParts {
            up: Tensor::new(vec![n, r], up.clone()).unwrap(),
            down: Tensor::new(vec![r, k], down.clone()).unwrap(),
            mid: None,
            alpha: Some(6.0),
            reshape: None,
        });
        let mut w = rnd(n * k, 3);
        let base = w.clone();
        a.apply(&mut w, 0.5).unwrap();
        for i in 0..n {
            for j in 0..k {
                let d: f32 = (0..r).map(|p| up[i * r + p] * down[p * k + j]).sum();
                let want = base[i * k + j] + 0.5 * (6.0 / 3.0) * d;
                assert!((w[i * k + j] - want).abs() < 1e-5);
            }
        }
        // no alpha: scale 1
        let b = Adapter::Lora(LoraParts { alpha: None, ..match &a { Adapter::Lora(p) => p.clone(), _ => unreachable!() } });
        let d = b.delta(n * k).unwrap();
        assert!((d[0] - (0..r).map(|p| up[p] * down[p * k]).sum::<f32>()).abs() < 1e-5);
    }

    #[test]
    fn lokr_matches_kron_definition() {
        let (w1, w2) = (rnd(2 * 3, 4), rnd(4 * 5, 5));
        let a = Adapter::Lokr(LokrParts {
            w1: Some(Tensor::new(vec![2, 3], w1.clone()).unwrap()),
            w2: Some(Tensor::new(vec![4, 5], w2.clone()).unwrap()),
            ..Default::default()
        });
        let d = a.delta(8 * 15).unwrap();
        for i in 0..8 {
            for j in 0..15 {
                let want = w1[(i / 4) * 3 + j / 5] * w2[(i % 4) * 5 + j % 5];
                assert!((d[i * 15 + j] - want).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn lokr_tucker_matches_einsum_definition() {
        let (a2, b2, t2, w1) = (rnd(3 * 2, 6), rnd(3 * 3, 7), rnd(3 * 3 * 4, 8), rnd(2 * 3, 9));
        let a = Adapter::Lokr(LokrParts {
            w1: Some(Tensor::new(vec![2, 3], w1.clone()).unwrap()),
            w2_a: Some(Tensor::new(vec![3, 2], a2.clone()).unwrap()),
            w2_b: Some(Tensor::new(vec![3, 3], b2.clone()).unwrap()),
            t2: Some(Tensor::new(vec![3, 3, 2, 2], t2.clone()).unwrap()),
            alpha: Some(3.0),
            ..Default::default()
        });
        // w2[p][r][s] = sum_ij t2[i][j][s] b[j][r] a[i][p]; out [4][9][2][2]
        let d = a.delta(4 * 9 * 4).unwrap();
        for o in 0..4 {
            for c in 0..9 {
                for s in 0..4 {
                    let (o1, o2, c1, c2) = (o / 2, o % 2, c / 3, c % 3);
                    let mut w2 = 0f32;
                    for i in 0..3 {
                        for j in 0..3 {
                            w2 += t2[(i * 3 + j) * 4 + s] * b2[j * 3 + c2] * a2[i * 2 + o2];
                        }
                    }
                    let want = w1[o1 * 3 + c1] * w2 * (3.0 / 3.0);
                    assert!((d[(o * 9 + c) * 4 + s] - want).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn loha_is_hadamard_of_two_products() {
        let (n, k, r) = (4, 6, 2);
        let t = |len, s| rnd(len, s);
        let (a1, b1, a2, b2) = (t(n * r, 10), t(r * k, 11), t(n * r, 12), t(r * k, 13));
        let a = Adapter::Loha(LohaParts {
            w1_a: Tensor::new(vec![n, r], a1.clone()).unwrap(),
            w1_b: Tensor::new(vec![r, k], b1.clone()).unwrap(),
            w2_a: Tensor::new(vec![n, r], a2.clone()).unwrap(),
            w2_b: Tensor::new(vec![r, k], b2.clone()).unwrap(),
            t1: None,
            t2: None,
            alpha: Some(1.0),
        });
        let d = a.delta(n * k).unwrap();
        for i in 0..n {
            for j in 0..k {
                let m1: f32 = (0..r).map(|p| a1[i * r + p] * b1[p * k + j]).sum();
                let m2: f32 = (0..r).map(|p| a2[i * r + p] * b2[p * k + j]).sum();
                assert!((d[i * k + j] - m1 * m2 * 0.5).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn diff_and_set() {
        let d = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut w = vec![10.0; 4];
        Adapter::Diff(d.clone()).apply(&mut w, 0.5).unwrap();
        assert_eq!(w, vec![10.5, 11.0, 11.5, 12.0]);
        Adapter::Set(d).apply(&mut w, 0.5).unwrap();
        assert_eq!(w, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(Adapter::Diff(Tensor::new(vec![3], vec![0.0; 3]).unwrap()).delta(4).is_err());
    }

    #[test]
    fn matches_comfyui_golden_deltas() {
        let lora = LoraFile::open(data_dir().join("lora_cases.safetensors")).unwrap();
        let gold = SafeIndex::open_file(data_dir().join("lora_golden.safetensors")).unwrap();
        let mut names: Vec<&String> = gold.names().collect();
        names.sort();
        assert!(names.len() >= 11);
        assert!(lora.unused.is_empty(), "{:?}", lora.unused);
        for name in names {
            let want = gold.read_f32(name).unwrap();
            let module = lora.modules.get(name.as_str()).unwrap_or_else(|| panic!("{name} not parsed"));
            let mut w = vec![0f32; want.len()];
            module.weight.as_ref().unwrap().apply(&mut w, 0.75).unwrap();
            close(&w, &want, 1e-5);
        }
    }

    #[test]
    fn key_families_all_parse_and_resolve() {
        let (up, down) = (rnd(4 * 2, 20), rnd(2 * 3, 21));
        let one = vec![1.0f32];
        let families: &[(&str, &str, &str)] = &[
            ("blocks.0.q.lora_up.weight", "blocks.0.q.lora_down.weight", "blocks.0.q"),
            ("blocks.1.q.lora_B.weight", "blocks.1.q.lora_A.weight", "blocks.1.q"),
            ("blocks.2.q_lora.up.weight", "blocks.2.q_lora.down.weight", "blocks.2.q"),
            ("blocks.3.q.lora.up.weight", "blocks.3.q.lora.down.weight", "blocks.3.q"),
            ("blocks.4.q.lora_B", "blocks.4.q.lora_A", "blocks.4.q"),
            ("blocks.5.q.lora_linear_layer.up.weight", "blocks.5.q.lora_linear_layer.down.weight", "blocks.5.q"),
            ("blocks.6.q.lora_B.default.weight", "blocks.6.q.lora_A.default.weight", "blocks.6.q"),
            ("diffusion_model.blocks.7.q.lora_B.weight", "diffusion_model.blocks.7.q.lora_A.weight", "blocks.7.q"),
            ("lora_unet_blocks_8_q.lora_up.weight", "lora_unet_blocks_8_q.lora_down.weight", "blocks.8.q"),
        ];
        let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = Vec::new();
        for (u, d, _) in families {
            tensors.push((u, vec![4, 2], up.clone()));
            tensors.push((d, vec![2, 3], down.clone()));
        }
        tensors.push(("blocks.0.q.alpha", vec![], one.clone()));
        let p = tmp("families.safetensors");
        write_st(&p, &tensors);
        let f = LoraFile::open(&p).unwrap();
        assert_eq!(f.modules.len(), 9);
        let names: Vec<String> = families.iter().map(|(_, _, m)| format!("{m}.weight")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let r = f.resolve(&refs);
        r.require_all().unwrap();
        let mut got: Vec<String> = r.matched.iter().map(|m| m.model_key.clone()).collect();
        got.sort();
        let mut want = names.clone();
        want.sort();
        assert_eq!(got, want);
        match &f.modules["blocks.0.q"].weight {
            Some(Adapter::Lora(p)) => assert_eq!(p.alpha, Some(1.0)),
            other => panic!("{other:?}"),
        }
        // an unknown module is reported, not dropped
        let r = f.resolve(&refs[..8]);
        assert_eq!(r.missing, vec!["lora_unet_blocks_8_q".to_string()]);
        let err = r.require_all().unwrap_err().to_string();
        assert!(err.contains("lora_unet_blocks_8_q"), "{err}");
    }

    /// Some files store `alpha` as a whole number.
    #[test]
    fn alphas_of_any_type_scale_the_same() {
        for (dtype, alpha) in [("I64", 8i64.to_le_bytes().to_vec()), ("I32", 8i32.to_le_bytes().to_vec()), ("F64", 8f64.to_le_bytes().to_vec()), ("F32", 8f32.to_le_bytes().to_vec())] {
            let p = tmp(&format!("alpha_{dtype}.safetensors"));
            let ones = |n: usize| [1.0f32; 4][..n].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            let tensors = [("m.lora_up.weight", "F32", vec![2, 2], ones(4)), ("m.lora_down.weight", "F32", vec![2, 2], ones(4)), ("m.alpha", dtype, vec![], alpha)];
            std::fs::write(&p, ojas_formats::safetensors::serialize(&tensors)).unwrap();
            let f = LoraFile::open(&p).unwrap_or_else(|e| panic!("{dtype}: {e}"));
            match &f.modules["m"].weight {
                Some(Adapter::Lora(l)) => assert_eq!(l.alpha, Some(8.0), "{dtype}"),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn refused_kinds_name_the_key() {
        for (key, what) in [("blocks.0.q.oft_blocks", "oft"), ("blocks.0.q.a1.weight", "glora")] {
            let p = tmp("refused.safetensors");
            write_st(&p, &[("blocks.0.q.lora_up.weight", vec![2, 1], vec![1.0, 1.0]), ("blocks.0.q.lora_down.weight", vec![1, 2], vec![1.0, 1.0]), (key, vec![2], vec![1.0, 1.0])]);
            let e = LoraFile::open(&p).unwrap_err();
            assert!(e.downcast_ref::<LoraUnsupported>().is_some(), "{what}: {e}");
            assert!(e.to_string().contains(key), "{e}");
        }
    }

    #[test]
    fn one_sided_lora_and_unknown_keys() {
        let p = tmp("odd.safetensors");
        write_st(&p, &[("m.lora_up.weight", vec![2, 1], vec![1.0, 1.0]), ("something.else", vec![1], vec![0.0])]);
        assert!(LoraFile::open(&p).is_err());
        write_st(&p, &[("m.diff", vec![2], vec![1.0, 1.0]), ("m.diff_b", vec![2], vec![0.5, 0.5]), ("something.else", vec![1], vec![0.0])]);
        let f = LoraFile::open(&p).unwrap();
        assert_eq!(f.unused, vec!["something.else".to_string()]);
        let m = &f.modules["m"];
        assert!(matches!(m.weight, Some(Adapter::Diff(_))) && m.bias_diff.is_some());
        let r = f.resolve(&["m.weight"]);
        assert_eq!(r.matched[0].bias_key(), "m.bias");
    }

    #[test]
    fn side_path_equals_dense_and_stacking_adds() {
        let (n, k, rows) = (6, 9, 4);
        let mk = |r: usize, seed: u32, alpha: Option<f32>| {
            Adapter::Lora(LoraParts {
                up: Tensor::new(vec![n, r], rnd(n * r, seed)).unwrap(),
                down: Tensor::new(vec![r, k], rnd(r * k, seed + 1)).unwrap(),
                mid: None,
                alpha,
                reshape: None,
            })
        };
        let (a, b) = (mk(3, 30, Some(3.0)), mk(2, 40, None));
        let (fa, fb) = (a.factors().unwrap().unwrap(), b.factors().unwrap().unwrap());
        let both = Factors::concat(&[(&fa, 0.5), (&fb, 0.5)]).unwrap();
        assert_eq!(both.rank, 5);
        // dense reference: W' = W + 0.5 dA + 0.5 dB, y = W' x
        let mut w = rnd(n * k, 50);
        let w0 = w.clone();
        a.apply(&mut w, 0.5).unwrap();
        b.apply(&mut w, 0.5).unwrap();
        let x = rnd(rows * k, 51);
        let mut want = vec![0f32; rows * n];
        for r in 0..rows {
            for o in 0..n {
                want[r * n + o] = (0..k).map(|j| w[o * k + j] * x[r * k + j]).sum();
            }
        }
        let mut got = vec![0f32; rows * n];
        for r in 0..rows {
            for o in 0..n {
                got[r * n + o] = (0..k).map(|j| w0[o * k + j] * x[r * k + j]).sum();
            }
        }
        both.side_path(&x, rows, &mut got);
        close(&got, &want, 1e-5);
        // dense() of the stack is the summed delta
        let mut dsum = vec![0f32; n * k];
        a.apply(&mut dsum, 0.5).unwrap();
        b.apply(&mut dsum, 0.5).unwrap();
        close(&both.dense(), &dsum, 1e-5);
    }

    #[test]
    fn mid_factors_equal_dense_delta() {
        let (n, inp, r) = (4, 3, 2);
        let a = Adapter::Lora(LoraParts {
            up: Tensor::new(vec![n, r, 1, 1], rnd(n * r, 60)).unwrap(),
            down: Tensor::new(vec![r, inp, 1, 1], rnd(r * inp, 61)).unwrap(),
            mid: Some(Tensor::new(vec![r, r, 2, 2], rnd(r * r * 4, 62)).unwrap()),
            alpha: Some(1.0),
            reshape: None,
        });
        let f = a.factors().unwrap().unwrap();
        assert_eq!(f.k, inp * 4);
        close(&f.dense(), &a.delta(n * inp * 4).unwrap(), 1e-5);
    }

    #[test]
    fn effect_error_sees_a_missing_adapter() {
        let base = vec![1000.0f32, -2000.0, 3000.0];
        let r_lora: Vec<f32> = base.iter().map(|v| v + 1.0).collect();
        // output equal to the base to six digits, but the adapter was not applied
        let e = effect_error(&base, &base, &r_lora, &base);
        assert!((e - 1.0).abs() < 1e-6);
        assert!(effect_error(&r_lora, &base, &r_lora, &base) < 1e-9);
    }
}
