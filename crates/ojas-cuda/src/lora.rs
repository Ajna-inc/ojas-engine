//! The run-time side path of a low-rank adapter: `y += up * diag(scale) * (down * x)` beside
//! the base product, so a quantised or fp8 base weight is never touched.
//!
//! `down [R][k]` and `up [n][R]` are held as f16, the scales as f32, one per rank entry. A
//! strength change or a schedule step is a new scale vector ([`LoraSlot::set_scale`]), not new
//! weights; several adapters on one weight are one slot of rank `sum r` (see
//! `ojas_diffusion::lora::Factors::concat`). A slot whose scales are all zero adds nothing and
//! launches nothing, so strength 0 leaves the base output bit for bit.
//!
//! Both products run on `gemm_mm_f16` (f32 activations, rounded to f16 inside the tile, f32
//! accumulation, `accum` for the second one); `lora_scale_cols` applies the scales between them.
use crate::device::CudaGpu;
use anyhow::{ensure, Result};
use ojas_core::{Device, KernelRuntime};
use ojas_diffusion::lora::Factors;

type Buf = <CudaGpu as Device>::Buf;
type Enc = <CudaGpu as Device>::Enc;

/// The largest finite f16 value; what an f16 operand or result is held at.
pub const F16_MAX: f32 = 65504.0;

/// The adapter's largest rank. The intermediate is `[rows][R]` and the second product has
/// K = R; nothing in the kernels depends on it, it bounds the scratch buffer a caller sizes.
pub const MAX_RANK: usize = 128;

pub struct LoraSlot {
    down: Buf,
    up: Buf,
    scale: Buf,
    host_scale: Vec<f32>,
    pub n: usize,
    pub k: usize,
    /// The adapter's own rank.
    pub rank: usize,
    /// The rank held, `rank` brought to a multiple of 4 with zeros: [`crate::conv::matmul_half`]
    /// writes its outputs four at a time and leaves out a remainder.
    held: usize,
}

impl LoraSlot {
    /// Compile the kernels the side path needs (`gemm_f16`, `lora`). Call once per device.
    pub fn prepare(gpu: &mut CudaGpu) -> Result<()> {
        gpu.ensure_family("gemm_f16")?;
        gpu.ensure_family("lora")
    }

    pub fn new(gpu: &CudaGpu, f: &Factors) -> Result<LoraSlot> {
        ensure!(f.rank > 0 && f.rank <= MAX_RANK, "adapter rank {} is outside 1..={MAX_RANK}", f.rank);
        ensure!(f.up.len() == f.n * f.rank && f.down.len() == f.rank * f.k && f.scale.len() == f.rank, "adapter factors have inconsistent sizes");
        ensure!(f.scale.iter().all(|s| s.is_finite()), "an adapter scale is not finite");
        ensure!(f.down.iter().chain(&f.up).all(|v| v.abs() <= F16_MAX), "an adapter factor exceeds the f16 range ({F16_MAX})");
        let held = f.rank.next_multiple_of(4);
        let mut down = f.down.clone();
        down.resize(held * f.k, 0.0);
        let mut up = vec![0.0; f.n * held];
        for (from, to) in f.up.chunks_exact(f.rank).zip(up.chunks_exact_mut(held)) {
            to[..f.rank].copy_from_slice(from);
        }
        Ok(LoraSlot {
            down: gpu.upload_f16(&down),
            up: gpu.upload_f16(&up),
            scale: gpu.upload(&padded(&f.scale, held)),
            host_scale: f.scale.clone(),
            n: f.n,
            k: f.k,
            rank: f.rank,
            held,
        })
    }

    /// Replace the per-rank scales (strength folded in).
    pub fn set_scale(&mut self, gpu: &CudaGpu, scale: &[f32]) -> Result<()> {
        ensure!(scale.len() == self.rank, "{} scales for rank {}", scale.len(), self.rank);
        ensure!(scale.iter().all(|s| s.is_finite()), "an adapter scale is not finite");
        self.scale = gpu.upload(&padded(scale, self.held));
        self.host_scale = scale.to_vec();
        Ok(())
    }

    /// Floats of scratch `add` needs for `rows` rows.
    pub fn scratch_len(&self, rows: usize) -> usize {
        rows * self.held
    }

    /// Every scale is zero: the slot adds nothing.
    pub fn is_silent(&self) -> bool {
        self.host_scale.iter().all(|&s| s == 0.0)
    }

    /// `y[rows][n] += lora(x[rows][k])`, f32 activations. `h` is scratch of at least
    /// [`LoraSlot::scratch_len`] floats.
    pub fn add(&self, gpu: &CudaGpu, enc: &Enc, x: &Buf, h: &Buf, y: &Buf, rows: usize) -> Result<()> {
        self.add_at(gpu, enc, (x, 0), h, y, rows)
    }

    /// [`Self::add`] with `x` starting at a byte offset (a multiple of 16) into its buffer.
    pub fn add_at(&self, gpu: &CudaGpu, enc: &Enc, x: (&Buf, u64), h: &Buf, y: &Buf, rows: usize) -> Result<()> {
        if rows == 0 || self.is_silent() {
            return Ok(());
        }
        gpu.dispatch(enc, "gemm_mm_f16", &[x, (&self.down, 0), (h, 0)], &[self.k as u32, self.held as u32, 0, rows as u32], grid(rows, self.held), [256, 1, 1])?;
        self.widen(gpu, enc, h, y, rows)
    }

    /// [`Self::add`] with f16 activations; `k` is a multiple of 32.
    pub fn add_half(&self, gpu: &CudaGpu, enc: &Enc, x: &Buf, h: &Buf, y: &Buf, rows: usize) -> Result<()> {
        if rows == 0 || self.is_silent() {
            return Ok(());
        }
        crate::conv::matmul_half(gpu, x, &self.down, h, None, rows, self.held, self.k)?;
        self.widen(gpu, enc, h, y, rows)
    }

    /// `y += up * diag(scale) * h`.
    fn widen(&self, gpu: &CudaGpu, enc: &Enc, h: &Buf, y: &Buf, rows: usize) -> Result<()> {
        let total = rows * self.held;
        gpu.dispatch(enc, "lora_scale_cols", &[(h, 0), (&self.scale, 0)], &[total as u32, self.held as u32], [total.div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
        gpu.dispatch(enc, "gemm_mm_f16", &[(h, 0), (&self.up, 0), (y, 0)], &[self.held as u32, self.n as u32, 1, rows as u32], grid(rows, self.n), [256, 1, 1])
    }
}

fn padded(scale: &[f32], held: usize) -> Vec<f32> {
    let mut scale = scale.to_vec();
    scale.resize(held, 0.0);
    scale
}

/// The launch grid of the 128x128 f16 tile for an `[m][n]` product.
fn grid(m: usize, n: usize) -> [u32; 3] {
    [n.div_ceil(128) as u32, m.div_ceil(128) as u32, 1]
}

/// How many times an f16 weight may have an adapter merged in and taken out again before it
/// should be reloaded from its file: every merge rounds to f16, and the rounding of a merge and
/// of its reverse do not cancel exactly.
pub const MAX_MERGE_CYCLES: u32 = 4;

/// An adapter merged into a resident f16 weight `[n][k]`, with the strength now in the weight.
pub struct Merge {
    n: usize,
    k: usize,
    rank: usize,
    up: Buf,
    /// `diag(scale) down` transposed, `[k][R]` f16: the weight operand of the delta product.
    down_t: Buf,
    applied: f32,
    merged_once: bool,
    cycles: u32,
}

impl Merge {
    /// `f.scale` carries `alpha/rank`; the strength is given to [`Merge::set_strength`].
    pub fn new(gpu: &CudaGpu, f: &Factors) -> Result<Merge> {
        ensure!(f.up.len() == f.n * f.rank && f.down.len() == f.rank * f.k && f.scale.len() == f.rank, "adapter factors have inconsistent sizes");
        let mut down_t = vec![0f32; f.k * f.rank];
        for j in 0..f.rank {
            for c in 0..f.k {
                down_t[c * f.rank + j] = f.down[j * f.k + c] * f.scale[j];
            }
        }
        // `diag(scale) down` is held as f16: an entry past its range would be infinity, and the
        // delta of the whole row with it. The check is on the host, before anything is uploaded.
        ensure!(down_t.iter().all(|v| v.abs() <= F16_MAX),
                "an adapter's scaled down factor exceeds the f16 range ({F16_MAX}): the scale is too large to merge, use the side path");
        Ok(Merge { n: f.n, k: f.k, rank: f.rank, up: gpu.upload(&f.up), down_t: gpu.upload_f16(&down_t), applied: 0.0, merged_once: false, cycles: 0 })
    }

    /// Strength currently merged into the weight.
    pub fn applied(&self) -> f32 {
        self.applied
    }

    /// Changes of strength made after the first merge, each of which rounds the weight again.
    pub fn cycles(&self) -> u32 {
        self.cycles
    }

    /// True once the weight has been through [`MAX_MERGE_CYCLES`] changes of strength.
    pub fn needs_reload(&self) -> bool {
        self.cycles >= MAX_MERGE_CYCLES
    }

    /// Bring the weight to `strength`: add `(strength - applied) * delta`. The dense delta is
    /// formed in f32 by one tensor-core product into `tmp` (`n * k` floats), and added to the
    /// f16 weight `w [n][k]` with one rounding. Going back to 0 is the reverse merge.
    pub fn set_strength(&mut self, gpu: &CudaGpu, enc: &Enc, w: &Buf, tmp: &Buf, strength: f32) -> Result<()> {
        ensure!(strength.is_finite(), "the strength is not finite");
        let step = strength - self.applied;
        if step == 0.0 {
            return Ok(());
        }
        let (n, k, r) = (self.n, self.k, self.rank);
        // delta[n][k] = up[n][R] . (diag(scale) down)[R][k]; the weight operand of the product
        // is stored [N = k][K = R].
        let g = |m: usize, nn: usize| [nn.div_ceil(128) as u32, m.div_ceil(128) as u32, 1];
        gpu.dispatch(enc, "gemm_mm_f16", &[(&self.up, 0), (&self.down_t, 0), (tmp, 0)], &[r as u32, k as u32, 0, n as u32], g(n, k), [256, 1, 1])?;
        let total = n * k;
        gpu.dispatch(enc, "lora_merge_f16", &[(w, 0), (tmp, 0)], &[total as u32, step.to_bits()], [total.div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
        if self.merged_once {
            self.cycles += 1;
        }
        self.merged_once = true;
        self.applied = strength;
        Ok(())
    }
}
