//! The hyper-connection reads of [`super`] for many rows with the bits of a step's read (`kernels::qwen4_exact`).
use super::*;

/// The family whose kernels these launch.
pub const FAMILIES: &[&str] = &["qwen4_exact"];

/// What exact reads of up to `rows` rows work in.
pub struct HcExactRoom {
    rows: usize,
    inv: CuBuf,
    pz: CuBuf,
    low: CuBuf,
}

impl HcExactRoom {
    /// For tests: the norms' factors, the down products' sums and the low rank's values.
    #[doc(hidden)]
    pub fn debug(&self) -> (&CuBuf, &CuBuf, &CuBuf) { (&self.inv, &self.pz, &self.low) }

    pub fn alloc(gpu: &CudaGpu, rows: usize) -> Result<HcExactRoom> {
        Ok(HcExactRoom { rows, inv: gpu.alloc_bytes(4 * rows * HC_STREAMS)?, pz: gpu.alloc_bytes(4 * rows * PZ_ROWS * HC_STREAMS)?, low: gpu.alloc_bytes(4 * rows * HC_RANK)? })
    }
}

impl HcMix {
    /// [`HcMix::read`] of `m` rows with the same bits as a step's, in the same arguments (`res_out` may not be `res`).
    /// Weights in other formats than `Q8_0` are not taken (see [`Self::exact_many_ok`]).
    #[allow(clippy::too_many_arguments)]
    pub fn read_exact_many(&self, s: &HcExactRoom, res: (&CuBuf, u64), prev: Option<((&CuBuf, u64), (&CuBuf, u64))>, res_out: (&CuBuf, u64),
                           mixed: (&CuBuf, u64), inject: (&CuBuf, u64), act: Option<&PqAct>, m: usize, launch: &Launch) -> Result<()> {
        ensure!((1..=s.rows).contains(&m) && self.exact_many_ok(), "{m} rows in room for {}", s.rows);
        let (d, u) = (planes(&self.down), planes(&self.up));
        let (blk, jp) = prev.unwrap_or((res, res));
        let mu = m as u32;
        launch("q4x_hc_prep", &[res, blk, jp, res_out, (&self.gamma, 0), (&s.inv, 0)], &[prev.is_some() as u32, EPS.to_bits(), mu], [mu, HC_STREAMS as u32, 1], [256, 1, 1])?;
        launch("q4x_hc_down", &[res_out, (&self.gamma, 0), d[0], d[2], (&s.inv, 0), (&s.pz, 0)], &[self.n as u32, mu],
               [m.div_ceil(64) as u32, self.n.div_ceil(52) as u32, HC_STREAMS as u32], [208, 1, 1])?;
        launch("q4x_hc_low", &[(&s.pz, 0), (&s.low, 0), inject], &[self.n as u32, mu], [(m * 260).div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
        let (hi, lo, meta) = act.map_or((&s.low, &s.low, &s.low), |a| (&a.hi, &a.lo, &a.meta));
        launch("q4x_hc_up", &[res_out, (&self.gamma, 0), (&s.inv, 0), (&s.low, 0), u[0], u[2], mixed, (hi, 0), (lo, 0), (meta, 0)], &[act.is_some() as u32, mu],
               [(HC_D / 32) as u32, m.div_ceil(32) as u32, 1], [256, 1, 1])
    }

    /// Whether [`Self::read_exact_many`] takes this mixer: its matrices are `Q8_0` and it has the injection's four rows.
    pub fn exact_many_ok(&self) -> bool { self.any.is_none() && self.n == HC_RANK + HC_STREAMS }
}
