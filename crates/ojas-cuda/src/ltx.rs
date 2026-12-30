//! The LTX audio-video transformer block on CUDA. Weights stay in the file's quantised formats
//! (Q4_K relaid, Q5_K, Q6_K, Q8_0, F16) and run through the shared GEMMs; attention is the
//! text encoder's bidirectional tensor-core flash kernel. `ojas_diffusion::ltx::block` is the
//! CPU reference, operation for operation.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::block::BlockIn;
use ojas_diffusion::ltx::model::{self, StepIn};
use ojas_diffusion::ltx::rope::RopeTable;
use ojas_diffusion::ltx::LtxConfig;
use ojas_formats::gguf::Gguf;

use crate::kernels::attn_bidir::mma_bidir_launch;
use crate::adapt::Beside;
use crate::qwen35::{blocks, f32_bytes, gemm_rows, Lin, Repr, u32s_bytes};
use crate::{CuBuf, CudaGpu};

#[cfg(test)]
mod bench;
mod enhance;
pub(crate) mod ops;
mod upscaler;
pub use upscaler::Upscaler;
mod video_vae;
mod vae23;
pub use vae23::VideoVae23;
pub use video_vae::VideoDecoder;
mod connector;
mod text;
mod video_enc;
pub use video_enc::VideoEncoder;
mod audio_vae;
pub use audio_vae::{AudioDecoder, MinimaxAudioDecoder, MinimaxAudioEncoder, SAMPLE_RATE};
mod pipeline;
pub use pipeline::{Picture, Clip, Generated};
mod session;
mod transformer;
pub use transformer::Transformer;
pub use enhance::Look;
pub use session::{LtxFiles, Session};
pub use text::{ProjectionFile, TextEncoder};

pub(crate) const ACT_GELU_TANH: u32 = 1;

static INT8_AT_LOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether float weights are quantised to int8 as they are read (`OJAS_LTX_INT8_LOAD=1`, or
/// automatically for a file whose blocks would be over 24 GB as f16; `=0` never).
pub(crate) fn int8_at_load() -> bool {
    INT8_AT_LOAD.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_int8_at_load(on: bool) {
    INT8_AT_LOAD.store(on, std::sync::atomic::Ordering::Relaxed)
}

/// Is a weight of this type and shape one that is quantised at load: a float or fp8 matrix whose
/// rows are whole runs of 256 and that has at least 256 rows (the small gate matrices stay float).
pub(crate) fn int8_target(ty: u32, dims: &[u64]) -> bool {
    matches!(ty, 0 | 1 | 30 | ojas_formats::gguf::FP8_SCALED) && dims.len() == 2 && dims[0] % 256 == 0 && dims[1] >= 256
}

impl LtxGpu<'_> {
    /// Bytes free on the card.
    pub(crate) fn gpu_free(&self) -> Result<usize> {
        Ok(self.gpu.mem_info()?.0)
    }

    /// Gives the pool's free memory back to the card.
    pub fn release_pool(&self) -> Result<()> {
        self.gpu.release_pool_memory()
    }
}

pub(crate) struct GpuLin {
    pub(crate) w: Lin,
    pub(crate) bias: Option<CuBuf>,
    /// Adapters whose products are added to this one's.
    pub(crate) lora: Vec<Beside>,
}

struct Attn {
    q_norm: CuBuf,
    k_norm: CuBuf,
    to_q: GpuLin,
    to_k: GpuLin,
    to_v: GpuLin,
    to_out: GpuLin,
    gate: Option<GpuLin>,
    heads: usize,
    hd: usize,
}

struct Ff {
    up: GpuLin,
    down: GpuLin,
}

pub struct LtxBlock {
    attn1: Attn,
    attn2: Attn,
    audio_attn1: Attn,
    audio_attn2: Attn,
    a2v: Attn,
    v2a: Attn,
    ff: Ff,
    audio_ff: Ff,
    scale_shift: Vec<f32>,
    audio_scale_shift: Vec<f32>,
    prompt_scale_shift: Vec<f32>,
    audio_prompt_scale_shift: Vec<f32>,
    ca_audio: Vec<f32>,
    ca_video: Vec<f32>,
    vd: usize,
    ad: usize,
    norm_eps: f32,
    qk_eps: f32,
}

/// The parts of a step's inputs that every block reads, uploaded once.
pub struct LtxStep {
    v_context: CuBuf,
    a_context: CuBuf,
    ctx_rows: usize,
    pe: Rc<Rotary>,
    /// Which row of the video's timestep tables each token uses, if they are not split evenly.
    levels: Option<CuBuf>,
}

/// How the rows of a stream are spread over the rows of its timestep tables.
#[derive(Clone, Copy)]
pub(crate) enum By<'b> {
    /// So many after each other.
    Run(usize),
    At(&'b CuBuf),
}

/// The rotary tables on the device, `(cos, sin)`.
struct Rotary {
    v_pe: (CuBuf, CuBuf),
    a_pe: (CuBuf, CuBuf),
    v_cross_pe: (CuBuf, CuBuf),
    a_cross_pe: (CuBuf, CuBuf),
}

/// The CUDA side of the block: the device and the launch helpers.
pub struct LtxGpu<'a> {
    pub(crate) gpu: &'a CudaGpu,
    pub(crate) profile: crate::KernelProfile,
    pub(crate) watch: Option<Arc<crate::dit::Watch>>,
    pub(crate) pace: Cell<Option<crate::dit::Pace>>,
    /// `(used when measuring began, most used since)` bytes of the card, when a run is being measured
    pub(crate) vram: Cell<Option<(usize, usize)>>,
}

fn ada(table: &[f32], ts: &[f32], frames: usize, n: usize, d: usize, idx: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * d);
    for f in 0..frames {
        let t = &ts[f * n * d + idx * d..f * n * d + (idx + 1) * d];
        out.extend(table[idx * d..(idx + 1) * d].iter().zip(t).map(|(a, b)| a + b));
    }
    out
}

/// Row counts from here on are multiplied through half (see [`LtxGpu::mm_half`]).
const LARGE_M: usize = 1024;

fn through_half(m: usize, k: usize) -> bool {
    m >= LARGE_M && k % 32 == 0
}

/// The projections into the block stack and out of it.
pub struct Ends {
    patchify: Dense,
    audio_patchify: Dense,
    proj_out: Dense,
    audio_proj_out: Dense,
    /// The last step's rotary tables, and the host's they were copied from.
    rotary: RefCell<Option<(Arc<model::Positions>, Rc<Rotary>)>>,
}

impl Ends {
    /// Free the device memory a run of steps over one grid keeps.
    pub fn forget(&self) {
        self.rotary.borrow_mut().take();
    }
}

/// A float32 matrix `[n][k]` and its bias, multiplied exactly.
pub(crate) struct Dense {
    pub(crate) w: CuBuf,
    pub(crate) bias: CuBuf,
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// Adapters whose products are added to this one's.
    pub(crate) lora: Vec<Beside>,
}

impl<'a> LtxGpu<'a> {
    pub fn new(gpu: &'a mut CudaGpu) -> Result<Self> {
        gpu.ensure_families(&Self::FAMILIES)?;
        Ok(Self::shared(gpu))
    }

    pub const FAMILIES: [&'static str; 14] = ["ops", "gemm_f16", "gemm_q", "vision", "bert", "attn_bidir", "dit", "mmdit", "moss", "pixart", "hidream", "na", "textenc", "minimax"];

    /// Over a device others use too, whose [`Self::FAMILIES`] are compiled.
    pub(crate) fn shared(gpu: &'a CudaGpu) -> Self {
        LtxGpu { gpu, profile: crate::KernelProfile::from_env(), watch: None, pace: Cell::new(None), vram: Cell::new(None) }
    }

    pub(crate) fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        self.gpu.dispatch_profiled(&self.profile, name, bufs, consts, grid, block).with_context(|| format!("launching {name}"))
    }

    pub(crate) fn f32(&self, v: &[f32]) -> Result<CuBuf> {
        self.gpu.upload_bytes(&f32_bytes(v))
    }

    /// `len` zeros.
    pub(crate) fn zeros(&self, len: usize) -> Result<CuBuf> {
        self.gpu.alloc_bytes(len * 4)
    }

    pub(crate) fn alloc(&self, len: usize) -> Result<CuBuf> {
        self.gpu.alloc_uninit(len)
    }

    pub(crate) fn lin(&self, g: &mut Gguf, prefix: &str) -> Result<GpuLin> {
        let name = format!("{prefix}.weight");
        let dims = g.tensors.get(&name).map(|t| t.dims.clone()).with_context(|| format!("no tensor {name}"))?;
        let ty = g.tensors[&name].ggml_type;
        if int8_at_load() && int8_target(ty, &dims) {
            // fp8 or bf16 or f16 weights are turned and quantised to int8 as they are read, so a
            // 22B file fits the card
            let (k, n) = (dims[0] as usize, dims[1] as usize);
            let (codes, scale) = ojas_diffusion::convrot::quantise_matrix(&g.read_f32(&name)?, n, k);
            let w = Lin { w: Repr::S8 { w: self.gpu.upload_bytes(&codes)?, scale: self.f32(&scale)? }, n, k };
            let bname = format!("{prefix}.bias");
            let bias = if g.tensors.contains_key(&bname) { Some(self.f32(&g.read_f32(&bname)?)?) } else { None };
            return Ok(GpuLin { w, bias, lora: vec![] });
        }
        let w = Lin::load(self.gpu, g, std::slice::from_ref(&name))?;
        ensure!(w.k as u64 == dims[0] && w.n as u64 == dims[1], "{name}: loaded {}x{}", w.n, w.k);
        let bname = format!("{prefix}.bias");
        let bias = if g.tensors.contains_key(&bname) { Some(self.f32(&g.read_f32(&bname)?)?) } else { None };
        Ok(GpuLin { w, bias, lora: vec![] })
    }

    /// `y[m, n] = x[m, k] · Wᵀ + bias`
    pub(crate) fn mm(&self, x: &CuBuf, l: &GpuLin, y: &CuBuf, m: usize) -> Result<()> {
        self.mm_at((x, 0), l, y, m)
    }

    /// The rows of an int8 product: rotated into the weights' basis and scaled, one by
    /// one. Returns them with their scales.
    pub(crate) fn rows_int8(&self, (x, at): (&CuBuf, u64), m: usize, k: usize) -> Result<(CuBuf, CuBuf)> {
        ensure!(k % 256 == 0, "a width of {k} cannot be rotated in runs of 256");
        let top = self.gpu.alloc_bytes(m * 4)?;
        let scale = self.alloc(m)?;
        let rows = self.gpu.alloc_uninit((m * k).div_ceil(4))?;
        let grid = [blocks(m * k / 256, 8), 1, 1];
        let turn = |name: &str, bufs: &[(&CuBuf, u64)]| self.k(name, bufs, &[m as u32, k as u32], grid, [256, 1, 1]);
        turn("dit_turn_top", &[(x, at), (&top, 0)])?;
        turn("dit_turn_q8", &[(x, at), (&top, 0), (&scale, 0), (&rows, 0)])?;
        Ok((rows, scale))
    }

    pub(crate) fn mm_int8(&self, (rows, scale): &(CuBuf, CuBuf), l: &GpuLin, y: &CuBuf, m: usize) -> Result<()> {
        let Repr::S8 { w, scale: wscale } = &l.w.w else { anyhow::bail!("these weights are not int8") };
        let (k, n) = (l.w.k, l.w.n);
        self.profile.span(self.gpu, &format!("gemm_int8 {m}x{k}x{n}"), || crate::conv::matmul_int8(self.gpu, rows, scale, w, wscale, y, l.bias.as_ref(), m, n, k))
    }

    /// Several products of the same `m` rows: what each path does to the rows before it
    /// multiplies them is done once.
    pub(crate) fn mm_shared(&self, x: &CuBuf, products: &[(&GpuLin, &CuBuf)], m: usize) -> Result<()> {
        let (mut int8, mut half) = (None, None);
        for &(l, y) in products {
            let k = l.w.k;
            match l.w.w {
                Repr::S8 { .. } => {
                    if int8.is_none() {
                        int8 = Some(self.rows_int8((x, 0), m, k)?);
                    }
                    self.mm_int8(int8.as_ref().expect("just made"), l, y, m)?;
                    self.lora_add(&l.lora, (x, 0), (y, l.w.n), k, m)?;
                }
                Repr::Q4L { .. } | Repr::Q5K(_) | Repr::Q6K(_) if through_half(m, k) => {
                    if half.is_none() {
                        half = Some(self.rows_half((x, 0), m, k)?);
                    }
                    self.mm_half(half.as_ref().expect("just made"), &l.w, l.bias.as_ref(), y, m)?;
                    self.lora_add(&l.lora, (x, 0), (y, l.w.n), k, m)?;
                }
                _ => self.mm(x, l, y, m)?,
            }
        }
        Ok(())
    }

    fn rows_half(&self, (x, at): (&CuBuf, u64), m: usize, k: usize) -> Result<CuBuf> {
        let rows = self.gpu.alloc_uninit(m * k / 2)?;
        self.k("copy_f32_half", &[(x, at), (&rows, 0)], &[(m * k) as u32], [blocks(m * k, 256), 1, 1], [256, 1, 1])?;
        Ok(rows)
    }

    /// The product through half: the weights unpacked once, the rows converted once, then
    /// the large tile. A block-quantised kernel unpacks its weights again for every 128
    /// rows and tops out at under half the rate.
    fn mm_half(&self, rows: &CuBuf, l: &Lin, bias: Option<&CuBuf>, y: &CuBuf, m: usize) -> Result<()> {
        let (k, n) = (l.k, l.n);
        let weights = self.gpu.alloc_uninit(k * n / 2)?;
        let grid = [blocks(k * n / 32, 256), 1, 1];
        let consts = [k as u32, n as u32];
        match &l.w {
            Repr::Q4L { w4, qa, qb } => self.k("unpack_q4l", &[(w4, 0), (&weights, 0), (qa, 0), (qb, 0)], &consts, grid, [256, 1, 1])?,
            Repr::Q5K(w) => self.k("unpack_q5k", &[(w, 0), (&weights, 0)], &consts, grid, [256, 1, 1])?,
            Repr::Q6K(w) => self.k("unpack_q6k", &[(w, 0), (&weights, 0)], &consts, grid, [256, 1, 1])?,
            _ => anyhow::bail!("these weights are not block-quantised"),
        }
        self.profile.span(self.gpu, &format!("gemm_half {m}x{k}x{n}"), || crate::conv::matmul_half(self.gpu, rows, &weights, y, bias, m, n, k))
    }

    /// [`Self::mm`] with `x` starting at a byte offset into its buffer.
    pub(crate) fn mm_at(&self, x: (&CuBuf, u64), l: &GpuLin, y: &CuBuf, m: usize) -> Result<()> {
        self.mm_base(x, l, y, m)?;
        self.lora_add(&l.lora, x, (y, l.w.n), l.w.k, m)
    }

    fn mm_base(&self, (x, at): (&CuBuf, u64), l: &GpuLin, y: &CuBuf, m: usize) -> Result<()> {
        ensure!(!matches!(l.w.w, Repr::Multi(_)), "fused weights are not used here");
        // the block-quantised formats take the wide-tile entries; the rest the shared ones
        if let Repr::S8 { .. } = l.w.w {
            let rows = self.rows_int8((x, at), m, l.w.k)?;
            return self.mm_int8(&rows, l, y, m);
        }
        let (k, n) = (l.w.k as u32, l.w.n as u32);
        let grid = [blocks(l.w.n, 128), blocks(m, 128), 1];
        let consts = [k, n, 0, m as u32];
        if through_half(m, l.w.k) && matches!(l.w.w, Repr::Q4L { .. } | Repr::Q5K(_) | Repr::Q6K(_)) {
            let rows = self.rows_half((x, at), m, l.w.k)?;
            return self.mm_half(&rows, &l.w, l.bias.as_ref(), y, m);
        } else { match &l.w.w {
            Repr::Q4L { w4, qa, qb } => self.k("gemm_mm_q4l_wide", &[(x, at), (w4, 0), (y, 0), (qa, 0), (qb, 0)], &consts, grid, [256, 1, 1])?,
            Repr::Q5K(w) => self.k("gemm_mm_q5k_wide", &[(x, at), (w, 0), (y, 0)], &consts, grid, [256, 1, 1])?,
            Repr::Q6K(w) => self.k("gemm_mm_q6k_wide", &[(x, at), (w, 0), (y, 0)], &consts, grid, [256, 1, 1])?,
            // the shared dispatch launches over `x` from its start: move the first buffer along
            _ => gemm_rows(&l.w, (x, 0), y, m, 0, "", &|name, bufs, consts, grid, block| {
                let mut bufs = bufs.to_vec();
                bufs[0].1 += at;
                self.k(name, &bufs, consts, grid, block)
            })?,
        } }
        if let Some(b) = &l.bias {
            let t = m * l.w.n;
            self.k("add_rowbias_m", &[(y, 0), (b, 0)], &[l.w.n as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    fn attn(&self, g: &mut Gguf, p: &str, heads: usize, hd: usize) -> Result<Attn> {
        Ok(Attn {
            q_norm: self.f32(&g.read_f32(&format!("{p}.q_norm.weight"))?)?,
            k_norm: self.f32(&g.read_f32(&format!("{p}.k_norm.weight"))?)?,
            to_q: self.lin(g, &format!("{p}.to_q"))?,
            to_k: self.lin(g, &format!("{p}.to_k"))?,
            to_v: self.lin(g, &format!("{p}.to_v"))?,
            to_out: self.lin(g, &format!("{p}.to_out.0"))?,
            gate: g.tensors.contains_key(&format!("{p}.to_gate_logits.weight")).then(|| self.lin(g, &format!("{p}.to_gate_logits"))).transpose()?,
            heads,
            hd,
        })
    }

    fn ff(&self, g: &mut Gguf, p: &str) -> Result<Ff> {
        Ok(Ff { up: self.lin(g, &format!("{p}.net.0.proj"))?, down: self.lin(g, &format!("{p}.net.2"))? })
    }

    pub fn load_block(&self, g: &mut Gguf, i: usize, c: &LtxConfig) -> Result<LtxBlock> {
        let p = format!("transformer_blocks.{i}");
        let (v, a) = (&c.video, &c.audio);
        Ok(LtxBlock {
            attn1: self.attn(g, &format!("{p}.attn1"), v.heads, v.head_dim)?,
            attn2: self.attn(g, &format!("{p}.attn2"), v.heads, v.head_dim)?,
            audio_attn1: self.attn(g, &format!("{p}.audio_attn1"), a.heads, a.head_dim)?,
            audio_attn2: self.attn(g, &format!("{p}.audio_attn2"), a.heads, a.head_dim)?,
            a2v: self.attn(g, &format!("{p}.audio_to_video_attn"), a.heads, a.head_dim)?,
            v2a: self.attn(g, &format!("{p}.video_to_audio_attn"), a.heads, a.head_dim)?,
            ff: self.ff(g, &format!("{p}.ff"))?,
            audio_ff: self.ff(g, &format!("{p}.audio_ff"))?,
            scale_shift: g.read_f32(&format!("{p}.scale_shift_table"))?,
            audio_scale_shift: g.read_f32(&format!("{p}.audio_scale_shift_table"))?,
            prompt_scale_shift: g.read_f32(&format!("{p}.prompt_scale_shift_table"))?,
            audio_prompt_scale_shift: g.read_f32(&format!("{p}.audio_prompt_scale_shift_table"))?,
            ca_audio: g.read_f32(&format!("{p}.scale_shift_table_a2v_ca_audio"))?,
            ca_video: g.read_f32(&format!("{p}.scale_shift_table_a2v_ca_video"))?,
            vd: v.width(),
            ad: a.width(),
            norm_eps: c.norm_eps,
            qk_eps: c.qk_norm_eps,
        })
    }

    /// The four projections between the latents and the block stack.
    pub fn load_ends(&self, g: &mut Gguf) -> Result<Ends> {
        let mut load = |prefix: &str| -> Result<Dense> {
            let name = format!("{prefix}.weight");
            let dims = g.tensors.get(&name).map(|t| t.dims.clone()).with_context(|| format!("no tensor {name}"))?;
            ensure!(dims.len() == 2 && dims.iter().all(|d| d % 4 == 0), "{name} is {dims:?}");
            let (k, n) = (dims[0] as usize, dims[1] as usize);
            let w = self.f32(&g.read_f32(&name)?)?;
            let bname = format!("{prefix}.bias");
            let bias = if g.tensors.contains_key(&bname) { g.read_f32(&bname)? } else { vec![0.0; n] };
            Ok(Dense { w, bias: self.f32(&bias)?, n, k, lora: vec![] })
        };
        Ok(Ends { patchify: load("patchify_proj")?, audio_patchify: load("audio_patchify_proj")?, proj_out: load("proj_out")?, audio_proj_out: load("audio_proj_out")?, rotary: RefCell::new(None) })
    }

    pub(crate) fn dense(&self, x: &CuBuf, l: &Dense, rows: usize) -> Result<CuBuf> {
        let y = self.alloc(rows * l.n)?;
        let tiles = rows.div_ceil(4) * (l.n / 4);
        self.k("dit_dense_f32", &[(x, 0), (&l.w, 0), (&l.bias, 0), (&y, 0)], &[rows as u32, l.k as u32, l.n as u32], [tiles.div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
        self.lora_add(&l.lora, (x, 0), (&y, l.n), l.k, rows)?;
        Ok(y)
    }

    /// The latents as the two streams entering block 0, with what the blocks read.
    fn enter(&self, host: &model::Host, ends: &Ends, c: &LtxConfig, x: &StepIn) -> Result<(model::Prepared, CuBuf, CuBuf)> {
        let p = model::condition(host, c, x)?;
        let [frames, h, w] = x.video_shape;
        let (vt, at) = (frames * h * w, x.audio_shape[1]);
        let (vin, ain) = model::tokens(c, x)?;
        let vx = self.dense(&self.f32(&vin)?, &ends.patchify, vt)?;
        let ax = self.dense(&self.f32(&ain)?, &ends.audio_patchify, at)?;
        if let Some(mark) = host.keyframe_mark() {
            let (vd, mark) = (c.video.width(), self.f32(mark)?);
            for (first, count) in x.marked().into_iter().filter(|(_, count)| *count > 0) {
                let total = count * vd;
                self.k("add_rowbias_m", &[(&vx, (first * vd * 4) as u64), (&mark, 0)], &[vd as u32, total as u32], [total.div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
            }
        }
        Ok((p, vx, ax))
    }

    /// The streams leaving the last block as the velocity of both latents.
    fn leave(&self, host: &model::Host, ends: &Ends, c: &LtxConfig, x: &StepIn, p: &model::Prepared, vx: &CuBuf, ax: &CuBuf) -> Result<(Vec<f32>, Vec<f32>)> {
        let [frames, h, w] = x.video_shape;
        let [video, audio] = host.head_modulations(p);
        let levels = p.video_levels().map(|l| self.gpu.upload_bytes(&u32s_bytes(l))).transpose()?;
        let head = |x: &CuBuf, (scale, shift): &(Vec<f32>, Vec<f32>), l: &Dense, rows: usize, levels: Option<&CuBuf>| -> Result<Vec<f32>> {
            let d = l.k;
            let normed = self.alloc(rows * d)?;
            let by = levels.map_or(By::Run(rows / (scale.len() / d)), By::At);
            self.adaln("dit_norm_adaln", x, scale, shift, &normed, d, rows, by, 1e-6)?;
            self.download(&self.dense(&normed, l, rows)?, rows * l.n)
        };
        let v = head(vx, &video, &ends.proj_out, frames * h * w, levels.as_ref())?;
        let a = head(ax, &audio, &ends.audio_proj_out, x.audio_shape[1], None)?;
        Ok(model::latents(c, x, &v, &a))
    }

    /// One denoising step through `blocks`: the velocity of both latents. The streams stay on
    /// the device from the latents' projection in to the velocity's projection out.
    pub fn denoise(&self, host: &model::Host, ends: &Ends, c: &LtxConfig, blocks: &[impl std::borrow::Borrow<LtxBlock>], x: &StepIn) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(blocks.len() == c.layers, "{} blocks loaded, the model has {}", blocks.len(), c.layers);
        let (p, vx, ax) = self.enter(host, ends, c, x)?;
        let b = p.block_in();
        let [frames, h, w] = x.video_shape;
        let grid = p.positions();
        let held = ends.rotary.borrow().as_ref().filter(|(of, _)| Arc::ptr_eq(of, grid)).map(|(_, pe)| pe.clone());
        let pe = match held {
            Some(pe) => pe,
            None => {
                ends.forget();
                let pe = Rc::new(self.rotary(&b)?);
                *ends.rotary.borrow_mut() = Some((grid.clone(), pe.clone()));
                pe
            }
        };
        let mut s = self.step_over(&b, c.video.width(), pe)?;
        s.levels = p.video_levels().map(|l| self.gpu.upload_bytes(&u32s_bytes(l))).transpose()?;
        for blk in blocks {
            self.forward(blk.borrow(), &vx, frames * h * w, &ax, x.audio_shape[1], &s, &b)?;
        }
        self.leave(host, ends, c, x, &p, &vx, &ax)
    }

    pub fn step(&self, b: &BlockIn, vd: usize) -> Result<LtxStep> {
        self.step_over(b, vd, Rc::new(self.rotary(b)?))
    }

    fn rotary(&self, b: &BlockIn) -> Result<Rotary> {
        let pe = |t: &RopeTable| -> Result<(CuBuf, CuBuf)> { Ok((self.f32(&t.cos)?, self.f32(&t.sin)?)) };
        Ok(Rotary { v_pe: pe(b.v_pe)?, a_pe: pe(b.a_pe)?, v_cross_pe: pe(b.v_cross_pe)?, a_cross_pe: pe(b.a_cross_pe)? })
    }

    fn step_over(&self, b: &BlockIn, vd: usize, pe: Rc<Rotary>) -> Result<LtxStep> {
        Ok(LtxStep { v_context: self.f32(b.v_context)?, a_context: self.f32(b.a_context)?, ctx_rows: b.v_context.len() / vd, pe, levels: None })
    }

    /// Wait for the queued kernels.
    pub fn sync(&self) -> Result<()> {
        self.gpu.sync()
    }

    pub fn upload(&self, v: &[f32]) -> Result<CuBuf> {
        self.f32(v)
    }

    pub fn download(&self, b: &CuBuf, len: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; len];
        // SAFETY: any four bytes are an f32, and the view covers `out` exactly
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), len * 4) };
        self.gpu.read_bytes(b, 0, bytes)?;
        Ok(out)
    }

    fn rms_adaln(&self, x: &CuBuf, scale: &[f32], shift: &[f32], d: usize, rows: usize, by: By, eps: f32) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.adaln("dit_rms_adaln", x, scale, shift, &out, d, rows, by, eps)?;
        Ok(out)
    }

    /// The kernel `name`, a norm of the rows followed by their modulation.
    #[allow(clippy::too_many_arguments)]
    fn adaln(&self, name: &str, x: &CuBuf, scale: &[f32], shift: &[f32], out: &CuBuf, d: usize, rows: usize, by: By, eps: f32) -> Result<()> {
        let (sc, sh) = (self.f32(scale)?, self.f32(shift)?);
        let grid = [rows as u32, 1, 1];
        match by {
            By::Run(tpf) => self.k(name, &[(x, 0), (&sc, 0), (&sh, 0), (out, 0)], &[d as u32, tpf as u32, eps.to_bits()], grid, [256, 1, 1]),
            By::At(of) => self.k(&format!("{name}_at"), &[(x, 0), (&sc, 0), (&sh, 0), (out, 0), (of, 0)], &[d as u32, eps.to_bits()], grid, [256, 1, 1]),
        }
    }

    pub(crate) fn modulate(&self, x: &CuBuf, scale: &[f32], shift: &[f32], d: usize, rows: usize, tpf: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        let (sc, sh) = (self.f32(scale)?, self.f32(shift)?);
        let t = rows * d;
        self.k("dit_modulate", &[(x, 0), (&sc, 0), (&sh, 0), (&out, 0)], &[d as u32, tpf as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    pub(crate) fn addcmul(&self, x: &CuBuf, y: &CuBuf, gate: &[f32], d: usize, rows: usize, by: By) -> Result<()> {
        let g = self.f32(gate)?;
        let t = rows * d;
        let grid = [blocks(t, 256), 1, 1];
        match by {
            By::Run(tpf) => self.k("dit_addcmul", &[(x, 0), (y, 0), (&g, 0)], &[d as u32, tpf as u32, t as u32], grid, [256, 1, 1]),
            By::At(of) => self.k("dit_addcmul_at", &[(x, 0), (y, 0), (&g, 0), (of, 0)], &[d as u32, t as u32], grid, [256, 1, 1]),
        }
    }

    /// Attention of `x`'s rows over `ctx`'s rows; returns `[tq, query width]`.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, a: &Attn, x: &CuBuf, tq: usize, ctx: &CuBuf, tk: usize, pe_q: Option<&(CuBuf, CuBuf)>, pe_k: Option<&(CuBuf, CuBuf)>, eps: f32) -> Result<CuBuf> {
        let inner = a.heads * a.hd;
        let (q, k, v) = (self.alloc(tq * inner)?, self.alloc(tk * inner)?, self.alloc(tk * inner)?);
        if std::ptr::eq(x, ctx) {
            self.mm_shared(x, &[(&a.to_q, &q), (&a.to_k, &k), (&a.to_v, &v)], tq)?;
        } else {
            self.mm(x, &a.to_q, &q, tq)?;
            self.mm_shared(ctx, &[(&a.to_k, &k), (&a.to_v, &v)], tk)?;
        }
        let (qn, kn) = (self.alloc(tq * inner)?, self.alloc(tk * inner)?);
        for (src, w, dst, rows) in [(&q, &a.q_norm, &qn, tq), (&k, &a.k_norm, &kn, tk)] {
            self.k("rmsnorm_m", &[(src, 0), (w, 0), (dst, 0)], &[inner as u32, eps.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        }
        for (buf, pe, rows) in [(&qn, pe_q, tq), (&kn, pe_k, tk)] {
            if let Some((c, s)) = pe {
                let t = rows * a.heads * a.hd / 2;
                self.k("dit_rope_split", &[(buf, 0), (c, 0), (s, 0)], &[a.heads as u32, a.hd as u32, rows as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            }
        }
        // K and V as f16, with the slack the tiled attention kernels read into
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let t = tk * inner;
            let dst = self.gpu.alloc_bytes((tk + 64) * inner * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let (kh, vh) = (half(&kn)?, half(&v)?);
        let out = self.alloc(tq * inner)?;
        let (grid, block) = mma_bidir_launch(a.heads as u32, tq as u32);
        let scale = 1.0 / (a.hd as f32).sqrt();
        self.k(
            &format!("attention_m_mma_bidir_{}", a.hd),
            &[(&qn, 0), (&kh, 0), (&vh, 0), (&out, 0)],
            &[a.hd as u32, inner as u32, tk as u32, 1, scale.to_bits(), a.heads as u32, tq as u32],
            grid,
            block,
        )?;
        if let Some(gate) = &a.gate {
            let logits = self.alloc(tq * a.heads)?;
            self.mm(x, gate, &logits, tq)?;
            let t = tq * inner;
            self.k("dit_head_gate", &[(&out, 0), (&logits, 0)], &[a.heads as u32, a.hd as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        }
        let y = self.alloc(tq * a.to_out.w.n)?;
        self.mm(&out, &a.to_out, &y, tq)?;
        Ok(y)
    }

    fn feed_forward(&self, f: &Ff, x: &CuBuf, rows: usize) -> Result<CuBuf> {
        let h = self.alloc(rows * f.up.w.n)?;
        self.mm(x, &f.up, &h, rows)?;
        let t = rows * f.up.w.n;
        self.k("act_m", &[(&h, 0), (&h, 0)], &[t as u32, ACT_GELU_TANH], [blocks(t, 256), 1, 1], [256, 1, 1])?;
        let y = self.alloc(rows * f.down.w.n)?;
        self.mm(&h, &f.down, &y, rows)?;
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    fn text_ca(&self, blk: &LtxBlock, a: &Attn, x: &CuBuf, rows: usize, ctx: &CuBuf, ctx_rows: usize, table: &[f32], ptable: &[f32], ts: &[f32], pts: &[f32], d: usize, frames: usize, by: By) -> Result<()> {
        let col = |i| ada(table, ts, frames, 9, d, i);
        let q = self.rms_adaln(x, &col(7), &col(6), d, rows, by, blk.norm_eps)?;
        // the prompt timestep is one for the whole grid
        let (shift_kv, scale_kv) = (ada(ptable, pts, 1, 2, d, 0), ada(ptable, pts, 1, 2, d, 1));
        let kv = self.modulate(ctx, &scale_kv, &shift_kv, d, ctx_rows, ctx_rows)?;
        let out = self.attention(a, &q, rows, &kv, ctx_rows, None, None, blk.qk_eps)?;
        self.addcmul(x, &out, &col(8), d, rows, by)
    }

    /// Run one block in place on the two streams (`vx` is `[v_rows, vd]`, `ax` `[a_rows, ad]`).
    pub fn forward(&self, blk: &LtxBlock, vx: &CuBuf, v_rows: usize, ax: &CuBuf, a_rows: usize, s: &LtxStep, b: &BlockIn) -> Result<()> {
        let (vd, ad, e, qe) = (blk.vd, blk.ad, blk.norm_eps, blk.qk_eps);
        let (vf, af) = (b.v_frames, b.a_frames);
        let (vt, at) = (s.levels.as_ref().map_or(By::Run(v_rows / vf), By::At), By::Run(a_rows / af));
        let v = |i| ada(&blk.scale_shift, b.v_timestep, vf, 9, vd, i);
        let a = |i| ada(&blk.audio_scale_shift, b.a_timestep, af, 9, ad, i);

        let n = self.rms_adaln(vx, &v(1), &v(0), vd, v_rows, vt, e)?;
        let o = self.attention(&blk.attn1, &n, v_rows, &n, v_rows, Some(&s.pe.v_pe), Some(&s.pe.v_pe), qe)?;
        self.addcmul(vx, &o, &v(2), vd, v_rows, vt)?;
        self.text_ca(blk, &blk.attn2, vx, v_rows, &s.v_context, s.ctx_rows, &blk.scale_shift, &blk.prompt_scale_shift, b.v_timestep, b.v_prompt_timestep, vd, vf, vt)?;

        let n = self.rms_adaln(ax, &a(1), &a(0), ad, a_rows, at, e)?;
        let o = self.attention(&blk.audio_attn1, &n, a_rows, &n, a_rows, Some(&s.pe.a_pe), Some(&s.pe.a_pe), qe)?;
        self.addcmul(ax, &o, &a(2), ad, a_rows, at)?;
        self.text_ca(blk, &blk.audio_attn2, ax, a_rows, &s.a_context, s.ctx_rows, &blk.audio_scale_shift, &blk.audio_prompt_scale_shift, b.a_timestep, b.a_prompt_timestep, ad, af, at)?;

        // audio <-> video
        let zero = vec![0.0f32; af * ad];
        let ax_norm = self.rms_adaln(ax, &zero, &zero, ad, a_rows, at, e)?;
        let ca_a = |i| ada(&blk.ca_audio, b.a_cross_scale_shift, af, 4, ad, i);
        let ca_v = |i| ada(&blk.ca_video, b.v_cross_scale_shift, vf, 4, vd, i);
        let vs = self.rms_adaln(vx, &ca_v(0), &ca_v(1), vd, v_rows, vt, e)?;
        let as_ = self.modulate(&ax_norm, &ca_a(0), &ca_a(1), ad, a_rows, a_rows / af)?;
        let o = self.attention(&blk.a2v, &vs, v_rows, &as_, a_rows, Some(&s.pe.v_cross_pe), Some(&s.pe.a_cross_pe), qe)?;
        self.addcmul(vx, &o, &ada(&blk.ca_video[4 * vd..], b.v_cross_gate, vf, 1, vd, 0), vd, v_rows, vt)?;
        let as_ = self.modulate(&ax_norm, &ca_a(2), &ca_a(3), ad, a_rows, a_rows / af)?;
        let vs = self.rms_adaln(vx, &ca_v(2), &ca_v(3), vd, v_rows, vt, e)?;
        let o = self.attention(&blk.v2a, &as_, a_rows, &vs, v_rows, Some(&s.pe.a_cross_pe), Some(&s.pe.v_cross_pe), qe)?;
        self.addcmul(ax, &o, &ada(&blk.ca_audio[4 * ad..], b.a_cross_gate, af, 1, ad, 0), ad, a_rows, at)?;

        let n = self.rms_adaln(vx, &v(4), &v(3), vd, v_rows, vt, e)?;
        let o = self.feed_forward(&blk.ff, &n, v_rows)?;
        self.addcmul(vx, &o, &v(5), vd, v_rows, vt)?;
        let n = self.rms_adaln(ax, &a(4), &a(3), ad, a_rows, at, e)?;
        let o = self.feed_forward(&blk.audio_ff, &n, a_rows)?;
        self.addcmul(ax, &o, &a(5), ad, a_rows, at)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length");
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = b.iter().map(|y| y * y).sum();
        (num / den).sqrt()
    }

    /// Block `OJAS_LTX_BLOCK` on the GPU against a reference dump (`OJAS_LTX_GGUF`,
    /// `OJAS_LTX_DUMP`):
    /// `cargo test -p ojas-cuda --release -- --ignored ltx_block --nocapture`
    #[test]
    #[ignore]
    fn ltx_block_matches_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let idx: usize = std::env::var("OJAS_LTX_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut g = LtxConfig::open_weights(&gg).unwrap();
        let cfg = LtxConfig::from_gguf(&g).unwrap();
        let blk = ltx.load_block(&mut g, idx, &cfg).unwrap();
        let st = SafeTensors::open(&format!("{dir}/dit0.block{idx}.safetensors")).unwrap();
        let f = |n: &str| st.f32(n).unwrap();
        let (vx0, ax0) = (f("in.0.0"), f("in.0.1"));
        let (vt, at) = (vx0.len() / cfg.video.width(), ax0.len() / cfg.audio.width());
        let tab = |n: &str, t: usize, hd: usize| RopeTable::from_matrices(&f(n), t, 32, hd / 2);
        let (v_pe, a_pe) = (tab("kw.v_pe.0", vt, 128), tab("kw.a_pe.0", at, 64));
        let (vc, ac) = (tab("kw.v_cross_pe.0", vt, 64), tab("kw.a_cross_pe.0", at, 64));
        let (v_ctx, a_ctx) = (f("kw.v_context"), f("kw.a_context"));
        let (vts, ats, vpt, apt) = (f("kw.v_timestep"), f("kw.a_timestep"), f("kw.v_prompt_timestep"), f("kw.a_prompt_timestep"));
        let (vss, ass, vg, ag) = (f("kw.v_cross_scale_shift_timestep"), f("kw.a_cross_scale_shift_timestep"), f("kw.v_cross_gate_timestep"), f("kw.a_cross_gate_timestep"));
        let b = BlockIn {
            v_context: &v_ctx, a_context: &a_ctx, v_timestep: &vts, a_timestep: &ats,
            v_prompt_timestep: &vpt, a_prompt_timestep: &apt, v_cross_scale_shift: &vss, a_cross_scale_shift: &ass,
            v_cross_gate: &vg, a_cross_gate: &ag, v_pe: &v_pe, a_pe: &a_pe, v_cross_pe: &vc, a_cross_pe: &ac,
            v_frames: 1, a_frames: 1,
        };
        let step = ltx.step(&b, cfg.video.width()).unwrap();
        let mut times = vec![];
        let (mut v, mut a) = (vec![], vec![]);
        for _ in 0..4 {
            let (vx, ax) = (ltx.upload(&vx0).unwrap(), ltx.upload(&ax0).unwrap());
            ltx.sync().unwrap();
            let t = std::time::Instant::now();
            ltx.forward(&blk, &vx, vt, &ax, at, &step, &b).unwrap();
            ltx.sync().unwrap();
            times.push(t.elapsed().as_secs_f64() * 1e3);
            v = ltx.download(&vx, vx0.len()).unwrap();
            a = ltx.download(&ax, ax0.len()).unwrap();
        }
        let (rv, ra) = (f("out.0"), f("out.1"));
        assert!(rv.iter().all(|x| x.is_finite()) && rv.iter().any(|x| *x != 0.0), "reference output is empty");
        let (ev, ea) = (rel_l2(&v, &rv), rel_l2(&a, &ra));
        eprintln!("block {idx}: video rel-L2 {ev:.5}, audio rel-L2 {ea:.5}; ms per forward {times:.1?}");
        assert!(ev < 0.03 && ea < 0.03, "video {ev}, audio {ea}");
    }

    /// All blocks on the device, one step, against the reference's output. `OJAS_LTX_FPS`
    /// is the frame rate the dump was made at (24).
    #[test]
    #[ignore]
    fn ltx_step_matches_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut g = LtxConfig::open_weights(&gg).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        let t = std::time::Instant::now();
        let blocks: Vec<LtxBlock> = (0..c.layers).map(|i| ltx.load_block(&mut g, i, &c).unwrap()).collect();
        eprintln!("loaded {} blocks in {:.0?}", blocks.len(), t.elapsed());
        let host = model::Host::load(&mut g, &c).unwrap();
        let ends = ltx.load_ends(&mut g).unwrap();
        for tag in ["dit0", "dit1"].into_iter().filter(|t| std::path::Path::new(&format!("{dir}/{t}.in.safetensors")).exists()) {
            let i = SafeTensors::open(&format!("{dir}/{tag}.in.safetensors")).unwrap();
            let o = SafeTensors::open(&format!("{dir}/{tag}.out.safetensors")).unwrap();
            let (video, audio, context) = (i.f32("x.0").unwrap(), i.f32("x.1").unwrap(), i.f32("context").unwrap());
            let (vs, as_) = (i.shape("x.0").unwrap().to_vec(), i.shape("x.1").unwrap().to_vec());
            let x = StepIn {
                video: &video,
                video_shape: [vs[2], vs[3], vs[4]],
                audio: &audio,
                audio_shape: [as_[1], as_[2], as_[3]],
                sigma: i.f32("timestep.0").unwrap()[0],
                context: &context,
                fps: 24.0,
                first_frame: 1.0,
                layout: Default::default(),
            };
            let mut out = None;
            let mut secs = vec![];
            for _ in 0..2 {
                let t = std::time::Instant::now();
                out = Some(ltx.denoise(&host, &ends, &c, &blocks, &x).unwrap());
                secs.push(t.elapsed().as_secs_f64());
            }
            let (v, a) = out.unwrap();
            if std::env::var_os("OJAS_LTX_VS_CPU").is_some() {
                let (cv, ca) = model::step(&mut g, &c, &x).unwrap();
                eprintln!("{tag}: GPU against CPU: video rel-L2 {:.5}, audio {:.5}", rel_l2(&v, &cv), rel_l2(&a, &ca));
            }
            let (rv, ra) = (o.f32("out.0").unwrap(), o.f32("out.1").unwrap());
            assert!(rv.iter().all(|x| x.is_finite()) && rv.iter().any(|x| *x != 0.0), "reference output is empty");
            let (ev, ea) = (rel_l2(&v, &rv), rel_l2(&a, &ra));
            eprintln!("{tag}: {} video tokens, sigma {:.3}: video rel-L2 {ev:.5}, audio rel-L2 {ea:.5}; seconds per step {secs:.2?}", vs[2] * vs[3] * vs[4], x.sigma);
        }
    }
}
