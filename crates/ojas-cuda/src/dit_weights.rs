//! A diffusion transformer's matrices from the host to the device, in the forms the shared
//! products take: int8 convrot kept as it is, anything else in f16, or f32 for the small
//! projections that are multiplied exactly.

use anyhow::{bail, ensure, Context, Result};
use ojas_diffusion::convrot::{Matrix, Weights};
use ojas_formats::gguf::Gguf;

use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::qwen35::{Lin, Repr};

impl LtxGpu<'_> {
    pub(crate) fn gpu_lin(&self, m: &Matrix) -> Result<GpuLin> {
        let w = match &m.weights {
            Weights::Int8 { codes, scale } => Repr::S8 { w: self.gpu.upload_bytes(codes)?, scale: self.f32(scale)? },
            Weights::Float(w) => {
                let half: Vec<u8> = w.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
                Repr::F16(self.gpu.upload_bytes(&half)?)
            }
        };
        let bias = m.bias.as_ref().map(|b| self.f32(b)).transpose()?;
        Ok(GpuLin { w: Lin { w, n: m.n, k: m.k }, bias, lora: vec![] })
    }

    /// Rows `rows` of `{prefix}.weight`, or all of them.
    pub(crate) fn matrix_lin(&self, g: &mut Gguf, prefix: &str, rows: Option<std::ops::Range<usize>>) -> Result<GpuLin> {
        let m = match rows {
            Some(rows) => Matrix::load_rows(g, prefix, rows),
            None => Matrix::load(g, prefix),
        };
        self.gpu_lin(&m.with_context(|| format!("loading {prefix}"))?)
    }

    pub(crate) fn matrix_dense(&self, g: &mut Gguf, prefix: &str) -> Result<Dense> {
        let m = Matrix::load(g, prefix)?;
        let Weights::Float(w) = &m.weights else { bail!("{prefix} is int8, not one of the small projections") };
        ensure!(m.k % 4 == 0 && m.n % 4 == 0, "{prefix} is {}x{}", m.n, m.k);
        let bias = m.bias.clone().unwrap_or_else(|| vec![0.0; m.n]);
        Ok(Dense { w: self.f32(w)?, bias: self.f32(&bias)?, n: m.n, k: m.k, lora: vec![] })
    }

    /// Rows `[from, from + rows)` of `x` through `l`, written to `y` from row `to`.
    pub(crate) fn dense_at(&self, x: &crate::CuBuf, from: usize, l: &Dense, y: &crate::CuBuf, to: usize, rows: usize) -> Result<()> {
        let tiles = rows.div_ceil(4) * (l.n / 4);
        self.k("dit_dense_f32", &[(x, (from * l.k * 4) as u64), (&l.w, 0), (&l.bias, 0), (y, (to * l.n * 4) as u64)], &[rows as u32, l.k as u32, l.n as u32], [tiles.div_ceil(256) as u32, 1, 1], [256, 1, 1])
    }
}
