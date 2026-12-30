//! Device helpers the FLUX.2 and Krea-2 transformers share: a product that takes the large
//! half-precision tile for long batches, moving columns and rows between buffers, and
//! attention over rotated queries and keys.

use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;

use crate::kernels::attn_bidir::{mma_bidir_launch, mma_span_tiles};
use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::qwen35::{blocks, Repr};
use crate::CuBuf;

/// Float weights are multiplied on the 256x128 tile from this many rows on.
const LARGE_M: usize = 1024;

/// Attention over groups of rows that see only their own group: the kernel's tiles and each
/// row's key span.
pub(crate) struct Groups {
    tiles: CuBuf,
    count: usize,
    span: CuBuf,
}

impl LtxGpu<'_> {
    /// An exact float32 product for the small projections into and out of the blocks.
    pub(crate) fn mmdit_dense(&self, g: &mut Gguf, prefix: &str) -> Result<Dense> {
        let l = ojas_diffusion::ltx::block::Lin::load(g, prefix)?;
        ensure!(l.k % 4 == 0 && l.n % 4 == 0, "{prefix} is {}x{}", l.n, l.k);
        let bias = l.bias.unwrap_or_else(|| vec![0.0; l.n]);
        Ok(Dense { w: self.f32(&l.w)?, bias: self.f32(&bias)?, n: l.n, k: l.k, lora: vec![] })
    }

    /// `x[m, k] · Wᵀ + bias` with `x` starting `at` bytes (a multiple of 16) into its buffer.
    pub(crate) fn mmdit_mm(&self, (x, at): (&CuBuf, u64), l: &GpuLin, m: usize) -> Result<CuBuf> {
        let (k, n) = (l.w.k, l.w.n);
        let y = self.alloc(m * n)?;
        match &l.w.w {
            // int8 rows are rotated and quantised from where they start
            Repr::S8 { .. } => {
                let rows = self.rows_int8((x, at), m, k)?;
                self.mm_int8(&rows, l, &y, m)?;
                self.lora_add(&l.lora, (x, at), (&y, n), k, m)?;
            }
            Repr::F16(w) if m >= LARGE_M && k % 32 == 0 => {
                let rows = self.gpu.alloc_uninit((m * k).div_ceil(2))?;
                self.k("copy_f32_half", &[(x, at), (&rows, 0)], &[(m * k) as u32], [blocks(m * k, 256), 1, 1], [256, 1, 1])?;
                self.profile.span(self.gpu, &format!("gemm_half {m}x{k}x{n}"), || crate::conv::matmul_half(self.gpu, &rows, w, &y, l.bias.as_ref(), m, n, k))?;
                self.lora_add(&l.lora, (x, at), (&y, n), k, m)?;
            }
            Repr::F16(w) => {
                self.k("gemm_mm_f16", &[(x, at), (w, 0), (&y, 0)], &[k as u32, n as u32, 0, m as u32], [blocks(n, 128), blocks(m, 128), 1], [256, 1, 1])?;
                if let Some(b) = &l.bias {
                    self.k("add_rowbias_m", &[(&y, 0), (b, 0)], &[n as u32, (m * n) as u32], [blocks(m * n, 256), 1, 1], [256, 1, 1])?;
                }
                self.lora_add(&l.lora, (x, at), (&y, n), k, m)?;
            }
            _ => {
                ensure!(at == 0, "a block-quantised product from inside a buffer");
                self.mm(x, l, &y, m)?;
            }
        }
        Ok(y)
    }

    /// Several products of the same rows; int8 weights share the rows' preparation.
    pub(crate) fn mmdit_products<const N: usize>(&self, x: &CuBuf, weights: [&GpuLin; N], m: usize) -> Result<[CuBuf; N]> {
        if weights.iter().all(|l| matches!(l.w.w, Repr::S8 { .. })) {
            let out = weights.iter().map(|l| self.alloc(m * l.w.n)).collect::<Result<Vec<_>>>()?;
            let products: Vec<(&GpuLin, &CuBuf)> = weights.iter().copied().zip(&out).collect();
            self.mm_shared(x, &products, m)?;
            return Ok(out.try_into().ok().context("one output a product")?);
        }
        let out = weights.iter().map(|l| self.mmdit_mm((x, 0), l, m)).collect::<Result<Vec<_>>>()?;
        out.try_into().ok().context("one output a product")
    }

    /// Copy the first `count` values of `rows` rows from one layout to another; the offsets
    /// are in values.
    pub(crate) fn mmdit_copy(&self, (x, from, in_width): (&CuBuf, usize, usize), (y, to, out_width): (&CuBuf, usize, usize), count: usize, rows: usize) -> Result<()> {
        let total = rows * count;
        self.k("mmdit_copy2d", &[(x, from as u64 * 4), (y, to as u64 * 4)], &[in_width as u32, out_width as u32, count as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// `silu(a) * b` where each input row, `from` values into `x`'s, holds `a` then `b`, both
    /// `count` wide; written `to` values into `y`'s rows.
    pub(crate) fn mmdit_gate(&self, (x, from, in_width): (&CuBuf, usize, usize), (y, to, out_width): (&CuBuf, usize, usize), count: usize, rows: usize) -> Result<()> {
        let total = rows * count;
        self.k("mmdit_silu_gate", &[(x, from as u64 * 4), (y, to as u64 * 4)], &[in_width as u32, out_width as u32, count as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// RMS norm times a weight over `rows` rows of `width`, `at` values into `x`, written at
    /// the same place in `out` (which may be `x`).
    pub(crate) fn mmdit_rms(&self, x: &CuBuf, at: usize, w: &CuBuf, out: &CuBuf, rows: usize, width: usize, eps: f32) -> Result<()> {
        let at = at as u64 * 4;
        self.k("rmsnorm_m", &[(x, at), (w, 0), (out, at)], &[width as u32, eps.to_bits()], [rows as u32, 1, 1], [256, 1, 1])
    }

    /// Turn the adjacent pairs of `rows` rows of `heads` heads in place.
    pub(crate) fn mmdit_rope(&self, x: &CuBuf, pe: &(CuBuf, CuBuf), heads: usize, head: usize, rows: usize) -> Result<()> {
        let total = rows * heads * head / 2;
        self.k("dit_rope_pairs", &[(x, 0), (&pe.0, 0), (&pe.1, 0)], &[heads as u32, head as u32, rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    pub(crate) fn mmdit_groups(&self, rows: usize, group: usize) -> Result<Groups> {
        let span: Vec<u32> = (0..rows).flat_map(|r| [(r / group * group) as u32, (r / group * group + group) as u32]).collect();
        let tiles = mma_span_tiles(&[rows], &span);
        let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        Ok(Groups { count: tiles.len() / 4, tiles: self.gpu.upload_bytes(&bytes(&tiles))?, span: self.gpu.upload_bytes(&bytes(&span))? })
    }

    /// `q` `[rows][heads * head]` over `k` and `v` `[rows][kv_heads * head]`, all f32; with
    /// `groups`, each row attends within its group only.
    pub(crate) fn mmdit_attention(&self, q: &CuBuf, k: &CuBuf, v: &CuBuf, rows: usize, heads: usize, kv_heads: usize, head: usize, groups: Option<&Groups>) -> Result<CuBuf> {
        ensure!(head == 64 || head == 128, "no attention kernel for heads of {head}");
        let kv = kv_heads * head;
        // K and V as f16, with the slack the tiled kernels read into
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let total = rows * kv;
            let out = self.gpu.alloc_bytes((rows + 64) * kv * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&out, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        let (kh, vh) = (half(k)?, half(v)?);
        let out = self.alloc(rows * heads * head)?;
        let scale = 1.0 / (head as f32).sqrt();
        let consts = [head as u32, kv as u32, rows as u32, (heads / kv_heads) as u32, scale.to_bits(), heads as u32, rows as u32];
        match groups {
            None => {
                let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
                self.k(&crate::kernels::attn_bidir::bidir_entry(head), &[(q, 0), (&kh, 0), (&vh, 0), (&out, 0)], &consts, grid, block)?;
            }
            Some(g) => self.k(&format!("attention_m_mma_span_{head}"), &[(q, 0), (&kh, 0), (&vh, 0), (&out, 0), (&g.tiles, 0), (&g.span, 0)], &consts, [g.count as u32, heads as u32, 1], [128, 1, 1])?,
        }
        Ok(out)
    }
}
