//! Low-rank adapters beside a transformer's matrices: each model lists its matrices by the
//! names its file gives them ([`Part`]), and [`attach`] puts the placed factors on them. The
//! products then add them ([`LtxGpu::lora_add`]); a base weight is never changed.

use std::collections::HashSet;

use anyhow::{ensure, Context, Result};
use ojas_core::KernelRuntime;
use ojas_diffusion::lora::Factors;
use ojas_diffusion::placing::Placed;

use crate::lora::{LoraSlot, MAX_RANK};
use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::CuBuf;

/// Ranks are padded to this many: the large f16 tile writes whole groups of outputs.
const RANK_STEP: usize = 4;

/// Up to [`MAX_RANK`] ranks of one adapter on one matrix.
pub(crate) struct Beside {
    slot: LoraSlot,
    /// The scales at strength 1.
    base: Vec<f32>,
    /// Which of the attached adapters it belongs to.
    adapter: usize,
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

pub(crate) fn clear(parts: Vec<Part>) {
    for p in parts {
        p.matrix.slots().clear();
    }
}

/// Put adapters, each with its strength, beside the matrices of `parts`, in place of any that
/// are there. After an error some of them may be attached: [`clear`] before the next product.
pub(crate) fn attach(g: &LtxGpu, mut parts: Vec<Part>, adapters: &[(Vec<Placed>, f32)]) -> Result<()> {
    for p in &mut parts {
        p.matrix.slots().clear();
    }
    let known: HashSet<&str> = parts.iter().map(|p| p.name.as_str()).collect();
    for placed in adapters.iter().flat_map(|(placed, _)| placed) {
        ensure!(known.contains(placed.weight.as_str()), "{} cannot take an adapter", placed.weight);
    }
    drop(known);
    for part in &mut parts {
        let (n, narrow, k) = part.matrix.size();
        for (adapter, (placed, strength)) in adapters.iter().enumerate() {
            for p in placed.iter().filter(|p| p.weight == part.name) {
                let f = &p.factors;
                ensure!(f.k == narrow, "{}: an adapter {} wide on a matrix {narrow} wide", part.name, f.k);
                // the rows both have
                let (from, to) = (p.first.max(part.first), (p.first + f.n).min(part.first + n));
                if from >= to {
                    continue;
                }
                for r in (0..f.rank).step_by(MAX_RANK) {
                    let some = cut(f, from - p.first, to - from, n, from - part.first, k, r..(r + MAX_RANK).min(f.rank));
                    let base = some.scale.clone();
                    let mut slot = LoraSlot::new(g.gpu, &some).with_context(|| format!("the adapter of {}", part.name))?;
                    slot.set_scale(g.gpu, &base.iter().map(|b| b * strength).collect::<Vec<_>>())?;
                    part.matrix.slots().push(Beside { slot, base, adapter });
                }
            }
        }
    }
    g.sync()
}

/// Change the strengths of the adapters that are attached, in the order they were given.
pub(crate) fn restrength(g: &LtxGpu, parts: Vec<Part>, strengths: &[f32]) -> Result<()> {
    g.sync()?;
    for part in parts {
        for b in part.matrix.slots() {
            let s = *strengths.get(b.adapter).context("a strength for every adapter")?;
            b.slot.set_scale(g.gpu, &b.base.iter().map(|v| v * s).collect::<Vec<_>>())?;
        }
    }
    g.sync()
}

impl LtxGpu<'_> {
    /// `y[m][n] +=` what the adapters make of `m` rows of `x`, from a byte offset into it.
    pub(crate) fn lora_add(&self, adapters: &[Beside], x: (&CuBuf, u64), y: &CuBuf, m: usize) -> Result<()> {
        for b in adapters.iter().filter(|b| !b.slot.is_silent()) {
            let h = self.alloc(b.slot.scratch_len(m))?;
            b.slot.add_at(self.gpu, &self.gpu.begin(), x, &h, y, m)?;
        }
        Ok(())
    }

    /// [`Self::lora_add`] for f16 rows.
    pub(crate) fn lora_add_half(&self, adapters: &[Beside], x: &CuBuf, y: &CuBuf, m: usize) -> Result<()> {
        for b in adapters.iter().filter(|b| !b.slot.is_silent()) {
            let h = self.alloc(b.slot.scratch_len(m))?;
            b.slot.add_half(self.gpu, &self.gpu.begin(), x, &h, y, m)?;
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
