//! Adapters beside a transformer's matrices: each model lists its matrices by the names its
//! file gives them ([`Part`]), and [`attach`] puts the layers of the adapters on them. The
//! products then add them ([`LtxGpu::lora_add`]); a base weight on the device is never changed.
//! The few small weights without a product of their own ([`Small`]) get the adapters mixed in.

use std::collections::{BTreeMap, HashSet};

use anyhow::{ensure, Context, Result};
use ojas_core::{Device, KernelRuntime};
use ojas_diffusion::lora::Factors;
use ojas_diffusion::placing::Placed;
use ojas_diffusion::update::{lay, mix, Base, Kron, Layer, Update};

use crate::lora::{LoraSlot, MAX_RANK};
use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::qwen35::blocks;
use crate::CuBuf;

/// Ranks are padded to this many: the large f16 tile writes whole groups of outputs.
const RANK_STEP: usize = 4;

/// Floats an intermediate of a Kronecker or dense product takes at most.
const SCRATCH: usize = 16 << 20;

/// One layer of one adapter on one matrix.
pub(crate) struct Beside {
    what: What,
    /// Which of the attached adapters it belongs to.
    adapter: usize,
    strength: f32,
}

/// `at` is the first column of the output a layer changes.
enum What {
    /// Up to [`MAX_RANK`] ranks, and their scales at strength 1.
    Low { slot: LoraSlot, base: Vec<f32> },
    /// `inner` `[o2][i2]` f16, `outer` `[o1][i1]`, the rows `first..first + count` of their
    /// product.
    Kron { outer: CuBuf, inner: CuBuf, gain: Option<CuBuf>, i1: usize, o2: usize, i2: usize, first: usize, count: usize, at: usize },
    /// `[count][k]` f16, to be multiplied by `scale`.
    Dense { w: CuBuf, scale: f32, count: usize, at: usize },
    /// `y += strength * (gain * y + offset)`
    Rows { gain: CuBuf, offset: CuBuf, count: usize, at: usize },
}

/// A matrix adapters can be put beside.
pub(crate) trait Adapted {
    fn slots(&mut self) -> &mut Vec<Beside>;
    /// Outputs, inputs as the file has them, and inputs as the device holds them (padded).
    fn size(&self) -> (usize, usize, usize);
}

impl Adapted for GpuLin {
    fn slots(&mut self) -> &mut Vec<Beside> {
        &mut self.lora
    }
    fn size(&self) -> (usize, usize, usize) {
        (self.w.n, self.w.k, self.w.k)
    }
}

impl Adapted for Dense {
    fn slots(&mut self) -> &mut Vec<Beside> {
        &mut self.lora
    }
    fn size(&self) -> (usize, usize, usize) {
        (self.n, self.k, self.k)
    }
}

/// A model's matrix: some rows, from `first`, of the weight `name` in its file.
pub(crate) struct Part<'m> {
    pub name: String,
    pub first: usize,
    pub matrix: &'m mut dyn Adapted,
}

impl<'m> Part<'m> {
    pub fn new(name: impl Into<String>, matrix: &'m mut dyn Adapted) -> Part<'m> {
        Part { name: name.into(), first: 0, matrix }
    }
    pub fn from_row(self, first: usize) -> Part<'m> {
        Part { first, ..self }
    }
}

/// The rows `from..from + count` of what `f` adds, for a matrix of `n` rows whose row `at` is
/// the first of them, `k` wide on the device, and only the ranks `ranks`.
fn cut(f: &Factors, from: usize, count: usize, n: usize, at: usize, k: usize, ranks: std::ops::Range<usize>) -> Factors {
    let rank = ranks.len().next_multiple_of(RANK_STEP);
    let mut up = vec![0.0; n * rank];
    for row in 0..count {
        let src = &f.up[(from + row) * f.rank..][ranks.clone()];
        up[(at + row) * rank..][..src.len()].copy_from_slice(src);
    }
    let mut down = vec![0.0; rank * k];
    for (to, r) in ranks.clone().enumerate() {
        down[to * k..][..f.k].copy_from_slice(&f.down[r * f.k..(r + 1) * f.k]);
    }
    let mut scale = f.scale[ranks].to_vec();
    scale.resize(rank, 0.0);
    Factors { n, k, rank, up, down, scale }
}

/// A small weight applied outside the blocks' products, by its name in the file.
pub(crate) struct Small<'m> {
    pub name: &'static str,
    pub held: Held<'m>,
}

pub(crate) enum Held<'m> {
    Host(&'m mut Vec<f32>),
    Device(&'m mut CuBuf),
}

impl Small<'_> {
    fn set(&mut self, g: &LtxGpu, values: Vec<f32>) -> Result<()> {
        match &mut self.held {
            Held::Host(v) => **v = values,
            Held::Device(b) => **b = g.f32(&values)?,
        }
        Ok(())
    }
}

/// What stays on the host of the adapters that are attached.
#[derive(Default)]
pub(crate) struct Attached {
    mixed: Vec<Mixed>,
    /// Other strengths need the adapters attached anew: a DoRA lies on another adapter.
    fixed: bool,
}

impl Attached {
    /// Other strengths need the adapters attached anew.
    pub(crate) fn fixed(&self) -> bool {
        self.fixed
    }
}

/// A [`Small`] weight as the file has it, and what is mixed into it.
struct Mixed {
    name: String,
    k: usize,
    base: Vec<f32>,
    layers: Vec<(usize, Layer)>,
}

/// Every matrix without adapters.
pub(crate) fn clear(parts: Vec<Part>) {
    for p in parts {
        p.matrix.slots().clear();
    }
}

/// The small weights as in the file again.
pub(crate) fn restore(g: &LtxGpu, small: Vec<Small>, held: &mut Attached) -> Result<()> {
    for mut s in small {
        if let Some(m) = held.mixed.iter().find(|m| m.name == s.name) {
            s.set(g, m.base.clone())?;
        }
    }
    *held = Attached::default();
    Ok(())
}

/// The strips of `layer` for a matrix of `n` rows, the weight's from row `top` on, `k` wide on
/// the device.
fn strips(g: &LtxGpu, layer: Layer, (n, narrow, k): (usize, usize, usize), top: usize) -> Result<Vec<What>> {
    let (first, rows) = match &layer {
        Layer::Add { first, update } => (*first, update.size().0),
        Layer::Rows { first, gain, .. } => (*first, gain.len()),
    };
    // the rows both have
    let (from, to) = (first.max(top), (first + rows).min(top + n));
    if from >= to {
        return Ok(vec![]);
    }
    let (skip, count, at) = (from - first, to - from, from - top);
    let update = match layer {
        Layer::Rows { gain, offset, .. } => {
            let cut = |v: &[f32]| g.f32(&v[skip..skip + count]);
            return Ok(vec![What::Rows { gain: cut(&gain)?, offset: cut(&offset)?, count, at }]);
        }
        Layer::Add { update, .. } => update,
    };
    ensure!(update.size().1 == narrow, "an adapter {} wide on a matrix {narrow} wide", update.size().1);
    let half = |v: &[f32]| -> Result<CuBuf> {
        ensure!(v.iter().all(|v| v.is_finite()), "an adapter holds numbers that are not finite");
        Ok(g.gpu.upload_f16(v))
    };
    Ok(match update {
        Update::Low(f) => (0..f.rank)
            .step_by(MAX_RANK)
            .map(|r| {
                let some = cut(&f, skip, count, n, at, k, r..(r + MAX_RANK).min(f.rank));
                Ok(What::Low { base: some.scale.clone(), slot: LoraSlot::new(g.gpu, &some)? })
            })
            .collect::<Result<_>>()?,
        Update::Kron(Kron { outer, inner, i1, o2, i2, gain, .. }) if narrow == k => {
            let gain = gain.map(|v| g.f32(&v)).transpose()?;
            vec![What::Kron { outer: g.f32(&outer)?, inner: half(&inner)?, gain, i1, o2, i2, first: skip, count, at }]
        }
        other => {
            let mut w = vec![0.0; count * k];
            for (to, from) in w.chunks_exact_mut(k).zip(other.dense().chunks_exact(narrow).skip(skip)) {
                to[..narrow].copy_from_slice(from);
            }
            // brought to a largest entry of 1: half has few bits for small numbers
            let most = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = if most > 0.0 { most } else { 1.0 };
            w.iter_mut().for_each(|v| *v /= scale);
            vec![What::Dense { w: half(&w)?, scale, count, at }]
        }
    })
}

/// The weights that adapters change.
fn wanted(adapters: &[(Vec<Placed>, f32)]) -> HashSet<&str> {
    adapters.iter().flat_map(|(placed, _)| placed).map(|p| p.weight.as_str()).collect()
}

/// Mix adapters, each with its strength, into the weights of `small`, which are as in the file
/// before. `base` reads a weight of the file. After an error: [`restore`].
pub(crate) fn attach_small(g: &LtxGpu, small: Vec<Small>, adapters: &[(Vec<Placed>, f32)], held: &mut Attached, base: &mut dyn FnMut(&str) -> Result<Base>) -> Result<()> {
    let wanted = wanted(adapters);
    let strengths: Vec<f32> = adapters.iter().map(|a| a.1).collect();
    for mut s in small.into_iter().filter(|s| wanted.contains(s.name)) {
        let b = base(s.name)?;
        let whole = b.values.clone();
        let k = adapters.iter().flat_map(|(placed, _)| placed).find(|p| p.weight == s.name).map(|p| ojas_diffusion::update::size(&p.adapter)).context("an adapter")??.1;
        let laid = lay(s.name, k, adapters, || Ok(b))?;
        held.fixed |= laid.fixed;
        held.mixed.push(Mixed { name: s.name.to_string(), k, base: whole, layers: laid.layers });
        let m = held.mixed.last().expect("just pushed");
        s.set(g, mix(&m.base, k, &m.layers, &strengths))?;
    }
    Ok(())
}

/// Put adapters, each with its strength, beside the matrices of `parts`, after
/// [`attach_small`]. After an error some may be attached: [`clear`] before the next product.
pub(crate) fn attach(g: &LtxGpu, parts: Vec<Part>, adapters: &[(Vec<Placed>, f32)], held: &mut Attached, base: &mut dyn FnMut(&str) -> Result<Base>) -> Result<()> {
    for name in wanted(adapters) {
        ensure!(parts.iter().any(|p| p.name == name) || held.mixed.iter().any(|m| m.name == name), "{name} cannot take an adapter");
    }
    attach_some(g, parts, adapters, held, base)
}

/// [`attach`] for some of a model's matrices (a block of a model whose blocks come and go):
/// adapters on weights that are not among `parts` are left for the other parts, so the caller
/// has seen to it that every weight an adapter changes is a part of one of them.
pub(crate) fn attach_some(g: &LtxGpu, parts: Vec<Part>, adapters: &[(Vec<Placed>, f32)], held: &mut Attached, base: &mut dyn FnMut(&str) -> Result<Base>) -> Result<()> {
    let wanted = wanted(adapters);
    let strengths: Vec<f32> = adapters.iter().map(|a| a.1).collect();
    // the parts of one weight share its layers
    let mut by_name: BTreeMap<String, Vec<Part>> = BTreeMap::new();
    for p in parts.into_iter().filter(|p| wanted.contains(p.name.as_str())) {
        by_name.entry(p.name.clone()).or_default().push(p);
    }
    for (name, mut parts) in by_name {
        let laid = lay(&name, parts[0].matrix.size().1, adapters, || base(&name)).with_context(|| format!("the adapter of {name}"))?;
        held.fixed |= laid.fixed;
        for (adapter, layer) in laid.layers {
            for part in &mut parts {
                let size = part.matrix.size();
                for what in strips(g, layer.clone(), size, part.first).with_context(|| format!("the adapter of {name}"))? {
                    let mut b = Beside { what, adapter, strength: 0.0 };
                    b.set(g, strengths[adapter])?;
                    part.matrix.slots().push(b);
                }
            }
        }
    }
    g.sync()
}

/// Change the strengths of the adapters that are attached, in the order they were given;
/// `false`, and nothing changed, if they have to be attached anew.
pub(crate) fn restrength(g: &LtxGpu, parts: Vec<Part>, held: &Attached, strengths: &[f32]) -> Result<bool> {
    if held.fixed {
        return Ok(false);
    }
    g.sync()?;
    for part in parts {
        for b in part.matrix.slots() {
            b.set(g, *strengths.get(b.adapter).context("a strength for every adapter")?)?;
        }
    }
    g.sync()?;
    Ok(true)
}

/// [`restrength`] for the small weights.
pub(crate) fn mix_small(g: &LtxGpu, small: Vec<Small>, held: &Attached, strengths: &[f32]) -> Result<bool> {
    for mut s in small {
        if let Some(m) = held.mixed.iter().find(|m| m.name == s.name) {
            s.set(g, mix(&m.base, m.k, &m.layers, strengths))?;
        }
    }
    g.sync()?;
    Ok(!held.fixed)
}

impl Beside {
    fn set(&mut self, g: &LtxGpu, strength: f32) -> Result<()> {
        self.strength = strength;
        if let What::Low { slot, base } = &mut self.what {
            slot.set_scale(g.gpu, &base.iter().map(|b| b * strength).collect::<Vec<_>>())?;
        }
        Ok(())
    }
}

/// Rows of activations, from a byte offset into their buffer.
#[derive(Clone, Copy)]
enum Rows<'b> {
    Float(&'b CuBuf, u64),
    Half(&'b CuBuf),
}

impl LtxGpu<'_> {
    /// `y[m][n] +=` what the adapters make of `m` rows of `x`, from a byte offset into it. `y`
    /// is the product with its bias.
    pub(crate) fn lora_add(&self, adapters: &[Beside], (x, at): (&CuBuf, u64), y: (&CuBuf, usize), k: usize, m: usize) -> Result<()> {
        self.lora_layers(adapters, Rows::Float(x, at), y, k, m)
    }

    /// [`Self::lora_add`] for f16 rows.
    pub(crate) fn lora_add_half(&self, adapters: &[Beside], x: &CuBuf, y: (&CuBuf, usize), k: usize, m: usize) -> Result<()> {
        self.lora_layers(adapters, Rows::Half(x), y, k, m)
    }

    /// Rows `from..from + m` as float32.
    fn float_rows<'b>(&self, x: Rows<'b>, k: usize, from: usize, m: usize, made: &'b mut Option<CuBuf>) -> Result<(&'b CuBuf, u64)> {
        Ok(match x {
            Rows::Float(x, at) => (x, at + (from * k * 4) as u64),
            Rows::Half(x) => {
                let out = self.alloc(m * k)?;
                self.each("lora_half_to_float", &[(x, (from * k * 2) as u64), (&out, 0)], &[(m * k) as u32], m * k)?;
                (made.insert(out), 0)
            }
        })
    }

    /// A kernel with a thread for each of `total` values.
    fn each(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], total: usize) -> Result<()> {
        self.k(name, bufs, consts, [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    fn lora_layers(&self, adapters: &[Beside], x: Rows, (y, n): (&CuBuf, usize), k: usize, m: usize) -> Result<()> {
        for b in adapters.iter().filter(|b| b.strength != 0.0) {
            let s = b.strength;
            match &b.what {
                What::Low { slot, .. } => {
                    let h = self.alloc(slot.scratch_len(m))?;
                    let enc = self.gpu.begin();
                    match x {
                        Rows::Float(x, at) => slot.add_at(self.gpu, &enc, (x, at), &h, y, m)?,
                        Rows::Half(x) => slot.add_half(self.gpu, &enc, x, &h, y, m)?,
                    }
                }
                What::Kron { outer, inner, gain, i1, o2, i2, first, count, at } => {
                    let step = (SCRATCH / (i1 * o2)).clamp(4, m.max(4)).next_multiple_of(4);
                    for from in (0..m).step_by(step) {
                        let rows = step.min(m - from);
                        let mut made = None;
                        let x = self.float_rows(x, k, from, rows, &mut made)?;
                        let h = self.alloc(rows * i1 * o2)?;
                        self.k("gemm_mm_f16", &[x, (inner, 0), (&h, 0)], &[*i2 as u32, *o2 as u32, 0, (rows * i1) as u32], [blocks(*o2, 128), blocks(rows * i1, 128), 1], [256, 1, 1])?;
                        let to = ((from * n + at) * 4) as u64;
                        let consts = [*i1 as u32, *o2 as u32, n as u32, *count as u32, *first as u32, (rows * count) as u32, s.to_bits(), u32::from(gain.is_some())];
                        self.each("lora_kron_add", &[(&h, 0), (outer, 0), (gain.as_ref().unwrap_or(outer), 0), (y, to)], &consts, rows * count)?;
                    }
                }
                What::Dense { w, scale, count, at } => {
                    let step = (SCRATCH / count).clamp(4, m.max(4)).next_multiple_of(4);
                    for from in (0..m).step_by(step) {
                        let rows = step.min(m - from);
                        let mut made = None;
                        let x = self.float_rows(x, k, from, rows, &mut made)?;
                        let h = self.alloc(rows * count)?;
                        self.k("gemm_mm_f16", &[x, (w, 0), (&h, 0)], &[k as u32, *count as u32, 0, rows as u32], [blocks(*count, 128), blocks(rows, 128), 1], [256, 1, 1])?;
                        let to = ((from * n + at) * 4) as u64;
                        self.each("lora_cols_add", &[(&h, 0), (y, to)], &[n as u32, *count as u32, (rows * count) as u32, (s * scale).to_bits()], rows * count)?;
                    }
                }
                What::Rows { gain, offset, count, at } => {
                    self.each("lora_rows_gain", &[(y, (at * 4) as u64), (gain, 0), (offset, 0)], &[n as u32, *count as u32, (m * count) as u32, s.to_bits()], m * count)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_keeps_the_products_of_its_rows() {
        // 6 rows of a weight 4 wide at rank 3; the matrix holds rows 2..7 of the weight
        let f = Factors { n: 6, k: 4, rank: 3, up: (0..18).map(|v| v as f32).collect(), down: (0..12).map(|v| v as f32 * 0.1).collect(), scale: vec![1.0, 2.0, 0.5] };
        let whole = f.dense();
        let some = cut(&f, 2, 4, 5, 0, 8, 0..2);
        let rest = cut(&f, 2, 4, 5, 0, 8, 2..3);
        assert_eq!((some.rank, rest.rank), (4, 4));
        let (a, b) = (some.dense(), rest.dense());
        for row in 0..5 {
            for col in 0..8 {
                let want = if row < 4 && col < 4 { whole[(row + 2) * 4 + col] } else { 0.0 };
                assert!((a[row * 8 + col] + b[row * 8 + col] - want).abs() < 1e-4);
            }
        }
    }
}
