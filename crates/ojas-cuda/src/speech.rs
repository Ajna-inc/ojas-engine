//! A speech model's transformer encoder on CUDA: the pre-norm blocks over the frames
//! its convolution stem makes, and the final LayerNorm. The stem, with the positions it
//! adds, and the decoder stay on the CPU: `ojas_cpu::CpuWhisper::conv_stem` gives this
//! encoder its input and `attach_encoded` takes its output.
//!
//! A block is the text encoder's head block (`crate::bert`) with exact GELU: LayerNorm
//! with bias, biased projections, attention of every frame over every frame without
//! rotary positions, a plain MLP. It runs on that encoder's kernels, launched as it
//! launches them; none is this file's own. Q, K and V are fused at load into one
//! projection, as the file stores the text encoder's; K has no bias, so its third of
//! the fused bias is zero.
//!
//! Weights are held in f16. Matmuls follow `OJAS_CUDA_GEMM` ([`GemmMode`]): two
//! tensor-core passes carrying each activation's f32 value unless it says otherwise.

use crate::kernels::attn_bidir::{mma_span_tiles, MMA_SPAN_BQ};
use crate::qwen35::{blocks, bytes_f32, f32_bytes, read_f32_tensor, u32s_bytes, GemmMode, Lin, Repr};
use crate::{CuBuf, CudaGpu};
use anyhow::{bail, ensure, Context, Result};
use ojas_core::KernelRuntime;
use ojas_formats::gguf::Gguf;
use std::cell::{Cell, RefCell};

/// `act_m`'s code for the exact GELU, the form the model is trained with and `CpuWhisper` evaluates.
const ACT_GELU_ERF: u32 = 3;

/// The LayerNorm epsilon of these models; the file does not carry it.
const EPS: f32 = 1e-5;

/// A LayerNorm's weight and bias.
pub(crate) struct Norm {
    pub(crate) w: CuBuf,
    pub(crate) b: CuBuf,
}

struct Block {
    attn_norm: Norm,
    /// `[attn_q | attn_k | attn_v]`, and their biases with zeros for K.
    qkv: Lin,
    qkv_b: CuBuf,
    out: Lin,
    out_b: CuBuf,
    mlp_norm: Norm,
    up: Lin,
    up_b: CuBuf,
    down: Lin,
    down_b: CuBuf,
}

/// Row buffers for `frames` rows.
pub(crate) struct Rows {
    pub(crate) x: CuBuf,
    h: CuBuf,
    qkv: CuBuf,
    q: CuBuf,
    kb: CuBuf,
    vb: CuBuf,
    /// K and V as f16, `frames + 64` rows: the layout the tiled attention kernels share.
    kh: CuBuf,
    vh: CuBuf,
    ffn: CuBuf,
    /// Split-precision scratch (`GemmMode::Split`), the widest `[frames, k]` input.
    lo: Option<CuBuf>,
    /// GEMV staging (`GemmMode::Exact`).
    tmp: Option<CuBuf>,
    /// `[0, rows)` for every row: each frame attends to all of them.
    span: CuBuf,
    /// `attention_m_mma_span` tiles and their count; `None` where the head width has no
    /// tiled kernel.
    tiles: Option<CuBuf>,
    n_tiles: usize,
}

pub struct CudaSpeechEncoder {
    gpu: CudaGpu,
    gemm: GemmMode,
    d: usize,
    n_head: usize,
    ffn: usize,
    /// Most frames an input holds.
    frames: usize,
    blocks: Vec<Block>,
    post_norm: Norm,
    rows: RefCell<Rows>,
    /// Wall time of the passes so far, seconds.
    gpu_s: Cell<f64>,
    profile: crate::KernelProfile,
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect()
}

impl CudaSpeechEncoder {
    /// The encoder of the speech model in `g`, on device `ordinal`.
    pub fn load(ordinal: usize, g: &mut Gguf) -> Result<CudaSpeechEncoder> {
        Self::load_with(ordinal, g, GemmMode::from_env(), false, true)
    }

    /// [`Self::load`] with the matmul mode given. `lean` leaves out the f32 scratch only
    /// [`Self::encode`] uses, for a caller that runs the blocks itself on f16 rows. Without
    /// `f16_weights` the blocks' matrices are not uploaded (the caller holds them another way).
    pub fn load_with(ordinal: usize, g: &mut Gguf, gemm: GemmMode, lean: bool, f16_weights: bool) -> Result<CudaSpeechEncoder> {
        let arch = g.arch();
        let mu = |g: &Gguf, k: &str| g.meta_u32(&format!("{arch}.{k}")).unwrap_or(0) as usize;
        let (d, layers, n_head, frames) = (mu(g, "d_model"), mu(g, "encoder_layers"), mu(g, "attention.head_count"), mu(g, "max_source_positions"));
        ensure!(d > 0 && layers > 0 && n_head > 0 && frames > 0 && d % n_head == 0,
            "{arch}: incomplete speech encoder metadata (d_model={d} encoder_layers={layers} heads={n_head} max_source_positions={frames})");
        let hd = d / n_head;
        // `attention_m_bidir_span` keeps a head in 16 accumulators per lane of a warp.
        ensure!(hd % 32 == 0 && hd <= 512, "{arch}: head_dim {hd} is not supported by the bidirectional attention kernels");
        let mut gpu = CudaGpu::new(ordinal)?;
        for fam in ["ops", "gemm_f16", "vision", "bert", "attn_bidir", "qwen35"] {
            gpu.ensure_family(fam).with_context(|| format!("compiling CUDA family {fam}"))?;
        }
        let t0 = std::time::Instant::now();
        // `[n, k]` f16 from one or more `[n_i, k]` tensors stacked along n.
        let lin = |g: &mut Gguf, names: &[String], k: usize| -> Result<Lin> {
            let (mut w, mut n) = (Vec::new(), 0usize);
            for name in names {
                // a pack keeps the encoder's matrices in 8 bits only, under `<name>#q8`
                let info = g.tensors.get(name).or_else(|| g.tensors.get(&format!("{name}#q8"))).with_context(|| format!("missing tensor {name}"))?;
                ensure!(info.dims.first().copied() == Some(k as u64), "{name} is {:?}, expected [{k}, n]", info.dims);
                n += info.dims.iter().skip(1).product::<u64>() as usize;
                if f16_weights {
                    ensure!(g.tensors.contains_key(name), "{name}: this model file holds its encoder in 8 bits only; OJAS_STT_F16 needs the original file");
                    w.extend(read_f32_tensor(g, name)?);
                }
            }
            if !f16_weights { return Lin::f16(&gpu, &[0u8; 2], n, k); }
            Lin::f16(&gpu, &f16_bytes(&w), w.len() / k, k)
        };
        let vf = |g: &mut Gguf, name: &str, n: usize| -> Result<Vec<f32>> {
            let v = read_f32_tensor(g, name)?;
            ensure!(v.len() == n, "{name} has {} values, expected {n}", v.len());
            Ok(v)
        };
        let up = |v: &[f32]| gpu.upload_bytes(&f32_bytes(v));
        let norm = |g: &mut Gguf, name: &str| -> Result<Norm> {
            Ok(Norm { w: up(&vf(g, &format!("{name}.weight"), d)?)?, b: up(&vf(g, &format!("{name}.bias"), d)?)? })
        };
        let ffn = g.tensors.get("enc.0.fc1.bias").map(|t| t.dims.iter().product::<u64>() as usize).context("missing tensor enc.0.fc1.bias")?;
        ensure!(ffn > 0, "{arch}: enc.0.fc1.bias is empty");
        let mut blocks_v = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = |t: &str| format!("enc.{i}.{t}");
            let mut qkv_b = vf(g, &p("attn_q.bias"), d)?;
            qkv_b.resize(2 * d, 0.0);
            qkv_b.extend(vf(g, &p("attn_v.bias"), d)?);
            blocks_v.push(Block {
                attn_norm: norm(g, &p("attn_ln"))?,
                qkv: lin(g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")], d)?,
                qkv_b: up(&qkv_b)?,
                out: lin(g, &[p("attn_o.weight")], d)?,
                out_b: up(&vf(g, &p("attn_o.bias"), d)?)?,
                mlp_norm: norm(g, &p("mlp_ln"))?,
                up: lin(g, &[p("fc1.weight")], d)?,
                up_b: up(&vf(g, &p("fc1.bias"), ffn)?)?,
                down: lin(g, &[p("fc2.weight")], ffn)?,
                down_b: up(&vf(g, &p("fc2.bias"), d)?)?,
            });
        }
        for b in &blocks_v {
            ensure!((b.qkv.n, b.out.n, b.up.n, b.down.n) == (3 * d, d, ffn, d), "{arch}: an encoder block's projections do not match width {d} and MLP {ffn}");
        }
        let post_norm = norm(g, "enc_ln")?;
        let f = |n: usize| gpu.alloc_bytes(n * 4);
        let wide = d.max(ffn);
        let tiled = gpu.has_kernel(&format!("attention_m_mma_span_{hd}"));
        let rows = Rows {
            x: f(frames * d)?, h: f(frames * d)?, qkv: if lean { f(frames * 3 * d / 2)? } else { f(frames * 3 * d)? }, q: f(frames * d)?,
            kb: if lean { f(1)? } else { f(frames * d)? }, vb: if lean { f(1)? } else { f(frames * d)? },
            kh: gpu.alloc_bytes((frames + 64) * d * 2)?, vh: gpu.alloc_bytes((frames + 64) * d * 2)?,
            ffn: if lean { f(1)? } else { f(frames * ffn)? },
            lo: if gemm == GemmMode::Split && !lean { Some(f(frames * wide)?) } else { None },
            tmp: if gemm == GemmMode::Exact { Some(f(frames * wide)?) } else { None },
            span: f(2 * frames)?,
            tiles: if tiled { Some(f(4 * (frames / MMA_SPAN_BQ + frames))?) } else { None },
            n_tiles: 0,
        };
        gpu.sync()?;
        tracing::info!(target: "cuda:speech", "loaded {layers} encoder blocks in {:.1}s | d={d} heads={n_head} ffn={ffn} frames={frames} gemm={gemm:?}",
            t0.elapsed().as_secs_f64());
        Ok(CudaSpeechEncoder {
            gemm, d, n_head, ffn, frames, blocks: blocks_v, post_norm, rows: RefCell::new(rows),
            gpu_s: Cell::new(0.0), profile: crate::KernelProfile::from_env(), gpu,
        })
    }

    pub(crate) fn span_bytes(&self) -> usize { (2 + 4) * self.frames * 4 * 2 }
    pub fn width(&self) -> usize { self.d }
    pub fn layers(&self) -> usize { self.blocks.len() }
    pub fn gemm(&self) -> GemmMode { self.gemm }
    /// Wall time of the passes so far, seconds.
    pub fn gpu_seconds(&self) -> f64 { self.gpu_s.get() }

    pub(crate) fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        self.gpu.dispatch_profiled(&self.profile, name, bufs, consts, grid, block).with_context(|| format!("launching {name}"))
    }

    /// `y[rows, n] (+)= x[rows, :] · W[n, :]`.
    pub(crate) fn mm(&self, r: &Rows, x: &CuBuf, w: &Lin, y: &CuBuf, rows: usize, accum: bool) -> Result<()> {
        let (k, n) = (w.k as u32, w.n as u32);
        let el = |t: usize| [blocks(t, 256), 1, 1];
        let Repr::F16(wb) = &w.w else { bail!("the encoder's weights are held in f16") };
        match self.gemm {
            GemmMode::Exact => {
                let dst = if accum { r.tmp.as_ref().expect("exact-mode staging") } else { y };
                self.k("gemv_m_f16", &[(x, 0), (wb, 0), (dst, 0)], &[k, n, rows as u32], [blocks(w.n, 8), 1, 1], [256, 1, 1])?;
                if accum {
                    let t = rows * w.n;
                    self.k("add_inplace", &[(y, 0), (dst, 0)], &[t as u32], el(t), [256, 1, 1])?;
                }
            }
            mode => {
                let grid = [blocks(w.n, 128), blocks(rows, 128), 1];
                self.k("gemm_mm_f16", &[(x, 0), (wb, 0), (y, 0)], &[k, n, accum as u32, rows as u32], grid, [256, 1, 1])?;
                if mode == GemmMode::Split {
                    let lo = r.lo.as_ref().expect("split-mode scratch");
                    let t = rows * w.k;
                    self.k("q35_split_lo", &[(x, 0), (lo, 0)], &[t as u32], el(t), [256, 1, 1])?;
                    self.k("gemm_mm_f16", &[(lo, 0), (wb, 0), (y, 0)], &[k, n, 1, rows as u32], grid, [256, 1, 1])?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn layernorm(&self, src: &CuBuf, dst: &CuBuf, n: &Norm, rows: usize) -> Result<()> {
        self.k("bert_layernorm_m", &[(src, 0), (&n.w, 0), (dst, 0), (&n.b, 0)], &[self.d as u32, EPS.to_bits(), 1], [rows as u32, 1, 1], [256, 1, 1])
    }

    fn bias(&self, y: &CuBuf, b: &CuBuf, n: usize, rows: usize) -> Result<()> {
        let t = n * rows;
        self.k("add_rowbias_m", &[(y, 0), (b, 0)], &[n as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])
    }


    /// The blocks and final norm over the `m` frames already in `r.x`, left there.
    pub(crate) fn run_blocks(&self, r: &mut Rows, m: usize) -> Result<()> {
        let (d, n_head, ffn) = (self.d, self.n_head, self.ffn);
        let (hd, d32, m32) = (d / n_head, d as u32, m as u32);
        let el = |t: usize| [blocks(t, 256), 1, 1];
        let span = [0u32, m32].repeat(m);
        self.gpu.write_bytes(&mut r.span, 0, &u32s_bytes(&span))?;
        if let Some(tiles) = r.tiles.as_mut() {
            let t = mma_span_tiles(&[m], &span);
            r.n_tiles = t.len() / 4;
            self.gpu.write_bytes(tiles, 0, &u32s_bytes(&t))?;
        }
        let r: &Rows = r;
        let scale = 1.0 / (hd as f32).sqrt();
        for b in &self.blocks {
            self.layernorm(&r.x, &r.h, &b.attn_norm, m)?;
            self.mm(r, &r.h, &b.qkv, &r.qkv, m, false)?;
            self.bias(&r.qkv, &b.qkv_b, 3 * d, m)?;
            self.k("vit_qkv_split", &[(&r.qkv, 0), (&r.q, 0), (&r.kb, 0), (&r.vb, 0)], &[d32, (m * d) as u32], el(m * d), [256, 1, 1])?;
            self.k("copy_f32_half", &[(&r.kb, 0), (&r.kh, 0)], &[(m * d) as u32], el(m * d), [256, 1, 1])?;
            self.k("copy_f32_half", &[(&r.vb, 0), (&r.vh, 0)], &[(m * d) as u32], el(m * d), [256, 1, 1])?;
            match &r.tiles {
                Some(tiles) => self.k(&format!("attention_m_mma_span_{hd}"), &[(&r.q, 0), (&r.kh, 0), (&r.vh, 0), (&r.h, 0), (tiles, 0), (&r.span, 0)],
                    &[hd as u32, d32, m32, 1, scale.to_bits(), n_head as u32, m32], [r.n_tiles as u32, n_head as u32, 1], [128, 1, 1])?,
                None => self.k("attention_m_bidir_span", &[(&r.q, 0), (&r.kh, 0), (&r.vh, 0), (&r.h, 0), (&r.span, 0)],
                    &[hd as u32, d32, m32, 1, scale.to_bits(), n_head as u32], [(m * n_head) as u32, 1, 1], [256, 1, 1])?,
            }
            self.mm(r, &r.h, &b.out, &r.x, m, true)?;
            self.bias(&r.x, &b.out_b, d, m)?;
            self.layernorm(&r.x, &r.h, &b.mlp_norm, m)?;
            self.mm(r, &r.h, &b.up, &r.ffn, m, false)?;
            self.bias(&r.ffn, &b.up_b, ffn, m)?;
            let t = m * ffn;
            self.k("act_m", &[(&r.ffn, 0), (&r.ffn, 0)], &[t as u32, ACT_GELU_ERF], el(t), [256, 1, 1])?;
            self.mm(r, &r.ffn, &b.down, &r.x, m, true)?;
            self.bias(&r.x, &b.down_b, d, m)?;
        }
        self.layernorm(&r.x, &r.x, &self.post_norm, m)?;
        Ok(())
    }

    /// The encoder over `x`, the stem's frames with their positions added (`[rows, d]`,
    /// at most the model's source positions): every block, then the final LayerNorm.
    pub fn encode(&self, x: &[f32]) -> Result<Vec<f32>> {
        let d = self.d;
        ensure!(!x.is_empty() && x.len() % d == 0 && x.len() / d <= self.frames,
            "encode: {} values are not 1..={} frames of {d}", x.len(), self.frames);
        let m = x.len() / d;
        let t0 = std::time::Instant::now();
        let r = &mut *self.rows.borrow_mut();
        self.gpu.write_bytes(&mut r.x, 0, &f32_bytes(x))?;
        self.run_blocks(r, m)?;
        let r: &Rows = r;
        let mut out = vec![0u8; m * d * 4];
        self.gpu.read_bytes(&r.x, 0, &mut out)?;
        let s = t0.elapsed().as_secs_f64();
        self.gpu_s.set(self.gpu_s.get() + s);
        self.profile.report(&self.gpu, &format!("speech encoder, {m} frames in {:.1} ms", s * 1e3));
        Ok(bytes_f32(&out))
    }
}

mod whisper;
pub use whisper::CudaWhisper;
