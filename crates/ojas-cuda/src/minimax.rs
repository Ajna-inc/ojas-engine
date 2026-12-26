//! The pruned MiniMax-H3 transformer on CUDA: one packed sequence of text, conditioning, audio
//! and video, int8 blocks with a modulation per noise level and modality. `ojas_diffusion::
//! minimax` holds the host side and the CPU reference.
//!
//! The file's blocks alone are about the size of a 24 GB card, so as many blocks as fit beside
//! the step's activations stay on the device and the rest wait in page-locked host memory,
//! copied in turn into one set of device buffers. Keys and values are held in f16, and the
//! queries and the feed-forwards run in chunks of rows.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::convrot::{shape, Matrix, Weights};
use ojas_diffusion::minimax::{self as host, Config, Kind, Layout, Levels, Step, AUDIO_CHANNELS, EPS, HEAD, VIDEO_TOKEN};
use ojas_formats::gguf::Gguf;

use crate::kernels::attn_bidir::mma_bidir_launch;
use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::qwen35::{blocks, f32_bytes, Repr};
use crate::{CuBuf, PinnedBuf};

/// Rows the queries and the feed-forwards take at a time.
const CHUNK: usize = 4096;
/// Rotated pairs of a head.
const PAIRS: usize = 48;
/// Left free beside what a step is counted to use.
const MARGIN: u64 = 1 << 30;

/// q, k, v, out, gate, up, down.
type BlockWeights = [GpuLin; 7];

/// The small parts of a block, always in place.
struct Norms {
    norm1: CuBuf,
    norm2: CuBuf,
    q: CuBuf,
    k: CuBuf,
    /// applied on the host: it has `basis` inputs
    adaln: Matrix,
}

/// `pdd_steps` output heads in one matrix, and the grid they were distilled on.
struct Stack {
    weight: Vec<f32>,
    bias: Vec<f32>,
    grid: Vec<f32>,
    heads: usize,
    k: usize,
}

pub struct MiniMax {
    config: Config,
    file: Gguf,
    inv_freq: Vec<f32>,
    table: Vec<f32>,
    video_in: Dense,
    audio_in: Option<Dense>,
    /// the one output head of a video checkpoint; none where the heads are stacked
    video_out: Option<Dense>,
    /// the stacked heads of an image checkpoint, merged on the host for each step
    stack: Option<Stack>,
    audio_out: Option<Dense>,
    final_norm: CuBuf,
    final_adaln: Matrix,
    norms: Vec<Norms>,
    /// the first blocks, on the device
    resident: Vec<BlockWeights>,
    /// by block number: the bytes of each block that is not resident
    parked: Vec<Option<PinnedBuf>>,
    /// where a parked block is put to run
    slot: Option<BlockWeights>,
    block_bytes: u64,
    budget: Option<u64>,
}

impl MiniMax {
    pub fn config(&self) -> Config {
        self.config
    }

    /// Blocks now on the device.
    pub fn resident(&self) -> usize {
        self.resident.len()
    }

    /// Device bytes the blocks may take, instead of what the card has free.
    pub fn set_budget(&mut self, bytes: Option<u64>) {
        self.budget = bytes;
    }
}

/// What the blocks of one step share.
struct Joint {
    rows: usize,
    cos: CuBuf,
    sin: CuBuf,
    levels: Levels,
    basis: Vec<f32>,
}

fn host_block(g: &mut Gguf, i: usize, c: &Config) -> Result<[Matrix; 7]> {
    let p = format!("blocks.{i}");
    let (qkv, fc1, inner, hidden) = (format!("{p}.attn.qkv_proj"), format!("{p}.mlp.fc1"), c.inner(), c.hidden);
    ensure!(shape(g, &qkv)?.1 == 3 * inner && shape(g, &fc1)?.1 == 2 * hidden, "block {i} is not the size of block 0");
    Ok([
        Matrix::load_rows(g, &qkv, 0..inner)?,
        Matrix::load_rows(g, &qkv, inner..2 * inner)?,
        Matrix::load_rows(g, &qkv, 2 * inner..3 * inner)?,
        Matrix::load(g, &format!("{p}.attn.out_proj"))?,
        Matrix::load_rows(g, &fc1, 0..hidden)?,
        Matrix::load_rows(g, &fc1, hidden..2 * hidden)?,
        Matrix::load(g, &format!("{p}.mlp.fc2"))?,
    ])
}

/// A block's device buffers as bytes, in the order they are parked.
fn parts(block: &[Matrix; 7]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for m in block {
        match &m.weights {
            Weights::Int8 { codes, scale } => {
                out.push(codes.clone());
                out.push(f32_bytes(scale).to_vec());
            }
            Weights::Float(w) => out.push(w.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect()),
        }
    }
    out
}

/// The buffers of a device block with their lengths, in the order of [`parts`].
fn buffers(block: &BlockWeights) -> Vec<(&CuBuf, usize)> {
    let mut out = Vec::new();
    for l in block {
        let (n, k) = (l.w.n, l.w.k);
        match &l.w.w {
            Repr::S8 { w, scale } => out.extend([(w, n * k), (scale, n * 4)]),
            Repr::F16(w) => out.push((w, n * k * 2)),
            _ => unreachable!("blocks are int8 or f16"),
        }
    }
    out
}

/// Where each part starts in the parked bytes.
fn offsets(lengths: impl Iterator<Item = usize>) -> (Vec<usize>, usize) {
    let mut at = 0;
    let starts = lengths.map(|n| {
        let start = at;
        at += n.next_multiple_of(64);
        start
    });
    let starts: Vec<usize> = starts.collect();
    (starts, at)
}

/// The part of each run of rows that lies in `[base, base + count)`: `(first, rows, mod row)`.
fn within(levels: &Levels, base: usize, count: usize) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    levels.runs.iter().filter_map(move |&(first, rows, level)| {
        let (lo, hi) = (first.max(base), (first + rows).min(base + count));
        (lo < hi).then(|| (lo, hi - lo, level))
    })
}

/// How many bytes of page-locked host memory may still be taken: `OJAS_PINNED_GB` less what is
/// held (`held`), or by default what `MemAvailable` leaves after 8 GB for the rest of the machine.
fn pinned_budget(held: u64) -> u64 {
    if let Some(gb) = std::env::var("OJAS_PINNED_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        return ((gb.max(0.0) * (1u64 << 30) as f64) as u64).saturating_sub(held);
    }
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kb = text.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|l| l.split_whitespace().next()?.parse::<u64>().ok());
    // unknown: no limit is made up
    kb.map_or(u64::MAX, |kb| (kb * 1024).saturating_sub(8 << 30))
}

impl LtxGpu<'_> {
    /// Open the transformer's safetensors file. No block is loaded yet.
    pub fn open_minimax(&self, path: &str) -> Result<MiniMax> {
        let mut g = Gguf::open_safetensors(path, "").with_context(|| format!("opening {path}"))?;
        let config = Config::read(&g)?;
        let vector = |g: &mut Gguf, name: &str| -> Result<CuBuf> { self.f32(&g.read_f32(name)?) };
        let norms = (0..config.layers)
            .map(|i| {
                let p = format!("blocks.{i}");
                Ok(Norms {
                    norm1: vector(&mut g, &format!("{p}.norm1.weight"))?,
                    norm2: vector(&mut g, &format!("{p}.norm2.weight"))?,
                    q: vector(&mut g, &format!("{p}.attn.q_norm.weight"))?,
                    k: vector(&mut g, &format!("{p}.attn.k_norm.weight"))?,
                    adaln: Matrix::load(&mut g, &format!("{p}.adaln_proj.linear"))?,
                })
            })
            .collect::<Result<_>>()?;
        let block_bytes = parts(&host_block(&mut g, 0, &config)?).iter().map(|p| p.len() as u64).sum();
        let model = MiniMax {
            inv_freq: g.read_f32("rope.inv_freq")?,
            table: g.read_f32("adaln_t_table")?,
            video_in: self.matrix_dense(&mut g, "video_patch_proj")?,
            audio_in: if config.audio { Some(self.matrix_dense(&mut g, "audio_patch_proj")?) } else { None },
            video_out: if config.pdd_steps == 1 { Some(self.matrix_dense(&mut g, "final_layer.video_out")?) } else { None },
            stack: if config.pdd_steps == 1 {
                None
            } else {
                let m = Matrix::load(&mut g, "final_layer.video_out")?;
                let (k, n) = (m.k, m.n);
                let bias = m.bias.clone().unwrap_or_else(|| vec![0.0; n]);
                Some(Stack { weight: m.dense(), bias, grid: host::pdd_grid(&g, config.pdd_steps)?, heads: config.pdd_steps, k })
            },
            audio_out: if config.audio { Some(self.matrix_dense(&mut g, "final_layer.audio_out")?) } else { None },
            final_norm: vector(&mut g, "final_layer.norm.weight")?,
            final_adaln: Matrix::load(&mut g, "final_layer.adaln_proj.linear")?,
            norms,
            resident: Vec::new(),
            parked: (0..config.layers).map(|_| None).collect(),
            slot: None,
            block_bytes,
            budget: None,
            config,
            file: g,
        };
        self.sync()?;
        Ok(model)
    }

    /// Device bytes a step of `rows` rows uses besides the resident blocks.
    fn minimax_working(&self, m: &MiniMax, rows: usize) -> u64 {
        let c = &m.config;
        let (s, n) = (rows as u64, rows.min(CHUNK) as u64);
        let (d, i, h) = (c.dim as u64, c.inner() as u64, c.hidden as u64);
        2 * s * d * 4 + 2 * (s + 64) * i * 2 + n * (4 * (3 * i + d + 2 * h) + d + h) + m.block_bytes
    }

    /// Keep as many blocks on the device as fit beside a step of `rows` rows; park the rest.
    fn minimax_place(&self, m: &mut MiniMax, rows: usize) -> Result<()> {
        self.sync()?;
        self.gpu.release_pool_memory()?;
        let room = match m.budget {
            Some(b) => b,
            None => {
                let held = (m.resident.len() + usize::from(m.slot.is_some())) as u64 * m.block_bytes;
                (self.gpu.mem_info()?.0 as u64 + held).saturating_sub(self.minimax_working(m, rows) + MARGIN)
            }
        };
        let keep = ((room / m.block_bytes.max(1)) as usize).min(m.config.layers);
        m.resident.truncate(keep);
        // Parked blocks are page-locked host memory the machine cannot take back: more than it
        // can spare is refused here, with the sum, and not left to the out-of-memory killer.
        let parked_now = m.parked.iter().filter(|p| p.is_some()).count();
        let to_park = (keep..m.config.layers).filter(|&i| m.parked[i].is_none()).count();
        let need = to_park as u64 * m.block_bytes;
        let cap = pinned_budget(parked_now as u64 * m.block_bytes);
        ensure!(need <= cap, "MiniMax: {} blocks do not fit on the device and {:.1} GB of them cannot be parked in page-locked host memory: the machine can spare {:.1} GB (OJAS_PINNED_GB sets the limit)", m.config.layers - keep, need as f64 / 1e9, cap as f64 / 1e9);
        for i in m.resident.len()..keep {
            let block = host_block(&mut m.file, i, &m.config).with_context(|| format!("loading block {i}"))?;
            let [q, k, v, out, gate, up, down] = &block;
            m.resident.push([self.gpu_lin(q)?, self.gpu_lin(k)?, self.gpu_lin(v)?, self.gpu_lin(out)?, self.gpu_lin(gate)?, self.gpu_lin(up)?, self.gpu_lin(down)?]);
            m.parked[i] = None;
        }
        for i in keep..m.config.layers {
            if m.parked[i].is_some() && m.slot.is_some() {
                continue;
            }
            let block = host_block(&mut m.file, i, &m.config).with_context(|| format!("parking block {i}"))?;
            if m.slot.is_none() {
                let [q, k, v, out, gate, up, down] = &block;
                m.slot = Some([self.gpu_lin(q)?, self.gpu_lin(k)?, self.gpu_lin(v)?, self.gpu_lin(out)?, self.gpu_lin(gate)?, self.gpu_lin(up)?, self.gpu_lin(down)?]);
            }
            let bytes = parts(&block);
            let (starts, total) = offsets(bytes.iter().map(Vec::len));
            let mut pinned = self.gpu.alloc_host_pinned(total)?;
            for (b, at) in bytes.iter().zip(starts) {
                pinned.as_mut_slice()[at..at + b.len()].copy_from_slice(b);
            }
            m.parked[i] = Some(pinned);
        }
        if keep == m.config.layers {
            m.slot = None;
        }
        self.sync()
    }

    /// Products of the same `count` rows of `x`, from row `first` of `width`.
    fn h3_products(&self, x: &CuBuf, first: usize, width: usize, count: usize, products: &[(&GpuLin, &CuBuf)]) -> Result<()> {
        let at = (first * width * 4) as u64;
        if products.iter().all(|(l, _)| matches!(l.w.w, Repr::S8 { .. })) {
            let rows = self.rows_int8((x, at), count, width)?;
            products.iter().try_for_each(|&(l, y)| self.mm_int8(&rows, l, y, count))
        } else {
            products.iter().try_for_each(|&(l, y)| self.mm_at((x, at), l, y, count))
        }
    }

    fn h3_rms(&self, x: &CuBuf, from: usize, weight: &CuBuf, out: &CuBuf, rows: usize, width: usize) -> Result<()> {
        self.k("rmsnorm_m", &[(x, (from * width * 4) as u64), (weight, 0), (out, 0)], &[width as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])
    }

    fn half_into(&self, src: &CuBuf, dst: &CuBuf, to: usize, values: usize) -> Result<()> {
        self.k("copy_f32_half", &[(src, 0), (dst, (to * 2) as u64)], &[values as u32], [blocks(values, 256), 1, 1], [256, 1, 1])
    }

    fn h3_attend(&self, q: &CuBuf, kh: &CuBuf, vh: &CuBuf, out: &CuBuf, heads: usize, count: usize, keys: usize) -> Result<()> {
        let (grid, block) = mma_bidir_launch(heads as u32, count as u32);
        let scale = (1.0 / (HEAD as f32).sqrt()).to_bits();
        self.k(&format!("attention_m_mma_bidir_{HEAD}"), &[(q, 0), (kh, 0), (vh, 0), (out, 0)], &[HEAD as u32, (heads * HEAD) as u32, keys as u32, 1, scale, heads as u32, count as u32], grid, block)
    }

    /// `gate * silu` halves of the feed-forward over `count` rows of `x`.
    fn h3_feed_forward(&self, c: &Config, w: (&GpuLin, &GpuLin, &GpuLin), x: &CuBuf, count: usize) -> Result<CuBuf> {
        let (gate, up) = (self.alloc(count * c.hidden)?, self.alloc(count * c.hidden)?);
        self.h3_products(x, 0, c.dim, count, &[(w.0, &gate), (w.1, &up)])?;
        let total = count * c.hidden;
        self.k("dit_silu_mul", &[(&gate, 0), (&up, 0), (&gate, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let y = self.alloc(count * c.dim)?;
        self.mm(&gate, w.2, &y, count)?;
        Ok(y)
    }

    /// Scale and shift rows `[base, base + count)`, held from the start of `x`, by columns
    /// `col` (shift) and `col + 1` (scale) of the table `[mod rows][6][dim]`.
    #[allow(clippy::too_many_arguments)]
    fn h3_modulate(&self, x: &CuBuf, table: &CuBuf, j: &Joint, base: usize, count: usize, d: usize, col: usize) -> Result<()> {
        for (first, rows, level) in within(&j.levels, base, count) {
            let at = ((first - base) * d * 4) as u64;
            let shift = ((level * 6 + col) * d * 4) as u64;
            let total = rows * d;
            self.k("dit_modulate", &[(x, at), (table, shift + (d * 4) as u64), (table, shift), (x, at)], &[d as u32, rows as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    /// `x[base..] += y * gate`, `y` holding `count` rows.
    #[allow(clippy::too_many_arguments)]
    fn h3_gated(&self, x: &CuBuf, y: &CuBuf, table: &CuBuf, j: &Joint, base: usize, count: usize, d: usize, col: usize) -> Result<()> {
        for (first, rows, level) in within(&j.levels, base, count) {
            let gate = ((level * 6 + col) * d * 4) as u64;
            let total = rows * d;
            self.k("dit_addcmul", &[(x, (first * d * 4) as u64), (y, ((first - base) * d * 4) as u64), (table, gate)], &[d as u32, rows as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    /// One block, adding to `x` (`[rows][dim]`) in place.
    fn h3_block(&self, c: &Config, w: &BlockWeights, n: &Norms, x: &CuBuf, j: &Joint) -> Result<()> {
        let (rows, d, inner, heads) = (j.rows, c.dim, c.inner(), c.heads);
        let [wq, wk, wv, out, gate, up, down] = w;
        // [times * 3 modalities][6][dim]
        let table = self.f32(&n.adaln.apply(&j.basis))?;
        let chunks = || (0..rows).step_by(CHUNK).map(move |a| (a, CHUNK.min(rows - a)));
        let rope = |buf: &CuBuf, weight: &CuBuf, first: usize, count: usize| {
            let at = (first * PAIRS * 4) as u64;
            let total = count * heads;
            self.k("h3_rms_rope", &[(buf, 0), (weight, 0), (&j.cos, at), (&j.sin, at)], &[heads as u32, total as u32, EPS.to_bits()], [blocks(total, 8), 1, 1], [256, 1, 1])
        };
        {
            let h = self.alloc(rows * d)?;
            self.h3_rms(x, 0, &n.norm1, &h, rows, d)?;
            self.h3_modulate(&h, &table, j, 0, rows, d, 0)?;
            // K and V as f16, with the slack the tiled attention kernels read into
            let kh = self.gpu.alloc_bytes((rows + 64) * inner * 2)?;
            let vh = self.gpu.alloc_bytes((rows + 64) * inner * 2)?;
            for (first, count) in chunks() {
                let (k, v) = (self.alloc(count * inner)?, self.alloc(count * inner)?);
                self.h3_products(&h, first, d, count, &[(wk, &k), (wv, &v)])?;
                rope(&k, &n.k, first, count)?;
                self.half_into(&k, &kh, first * inner, count * inner)?;
                self.half_into(&v, &vh, first * inner, count * inner)?;
            }
            for (first, count) in chunks() {
                let q = self.alloc(count * inner)?;
                self.h3_products(&h, first, d, count, &[(wq, &q)])?;
                rope(&q, &n.q, first, count)?;
                let attended = self.alloc(count * inner)?;
                self.h3_attend(&q, &kh, &vh, &attended, heads, count, rows)?;
                let y = self.alloc(count * d)?;
                self.mm(&attended, out, &y, count)?;
                // the keys and values were made from `h`, so `x` may change under later chunks
                self.h3_gated(x, &y, &table, j, first, count, d, 2)?;
            }
        }
        for (first, count) in chunks() {
            let h = self.alloc(count * d)?;
            self.h3_rms(x, first, &n.norm2, &h, count, d)?;
            self.h3_modulate(&h, &table, j, first, count, d, 3)?;
            let y = self.h3_feed_forward(c, (gate, up, down), &h, count)?;
            self.h3_gated(x, &y, &table, j, first, count, d, 5)?;
        }
        Ok(())
    }

    /// The text encoder's `[tokens][text width]` through the projection and the token
    /// refiner, one refiner block on the device at a time. Once per prompt.
    pub fn minimax_text(&self, m: &mut MiniMax, states: &[f32]) -> Result<Vec<f32>> {
        let c = m.config;
        ensure!(!states.is_empty() && states.len() % c.text == 0, "the text states are not {} wide", c.text);
        let rows = states.len() / c.text;
        let (d, inner) = (c.dim, c.inner());
        // make room for a refiner block if the transformer's fill the card
        self.sync()?;
        self.gpu.release_pool_memory()?;
        let refiner = 2 * (4 * d * inner + 3 * d * c.hidden) as u64;
        while (self.gpu.mem_info()?.0 as u64) < refiner + MARGIN && m.resident.pop().is_some() {
            self.gpu.release_pool_memory()?;
        }
        let projection = self.matrix_dense(&mut m.file, "condition_proj")?;
        let x = self.dense(&self.f32(states)?, &projection, rows)?;
        drop(projection);
        let ones = self.f32(&vec![1.0; d])?;
        let add = |y: &CuBuf| -> Result<()> {
            let total = rows * d;
            self.k("dit_addcmul", &[(&x, 0), (y, 0), (&ones, 0)], &[d as u32, rows as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
        };
        for i in 0..c.refiners {
            let p = format!("token_refiner.blocks.{i}");
            let vector = |g: &mut Gguf, n: &str| -> Result<CuBuf> { self.f32(&g.read_f32(&format!("{p}.{n}.weight"))?) };
            let g = &mut m.file;
            let h = self.alloc(rows * d)?;
            self.h3_rms(&x, 0, &vector(g, "norm1")?, &h, rows, d)?;
            let qkv = format!("{p}.attn.qkv_proj");
            let (q, k, v) = (self.alloc(rows * inner)?, self.alloc(rows * inner)?, self.alloc(rows * inner)?);
            for (part, y) in [&q, &k, &v].into_iter().enumerate() {
                let w = self.matrix_lin(g, &qkv, Some(part * inner..(part + 1) * inner))?;
                self.mm(&h, &w, y, rows)?;
            }
            for (buf, name) in [(&q, "attn.q_norm"), (&k, "attn.k_norm")] {
                self.k("rmsnorm_m", &[(buf, 0), (&vector(g, name)?, 0), (buf, 0)], &[HEAD as u32, EPS.to_bits()], [(rows * c.heads) as u32, 1, 1], [256, 1, 1])?;
            }
            let kh = self.gpu.alloc_bytes((rows + 64) * inner * 2)?;
            let vh = self.gpu.alloc_bytes((rows + 64) * inner * 2)?;
            self.half_into(&k, &kh, 0, rows * inner)?;
            self.half_into(&v, &vh, 0, rows * inner)?;
            let attended = self.alloc(rows * inner)?;
            self.h3_attend(&q, &kh, &vh, &attended, c.heads, rows, rows)?;
            let y = self.alloc(rows * d)?;
            self.mm(&attended, &self.matrix_lin(g, &format!("{p}.attn.out_proj"), None)?, &y, rows)?;
            add(&y)?;
            self.h3_rms(&x, 0, &vector(g, "norm2")?, &h, rows, d)?;
            let fc1 = format!("{p}.mlp.fc1");
            let gate = self.matrix_lin(g, &fc1, Some(0..c.hidden))?;
            let up = self.matrix_lin(g, &fc1, Some(c.hidden..2 * c.hidden))?;
            let down = self.matrix_lin(g, &format!("{p}.mlp.fc2"), None)?;
            add(&self.h3_feed_forward(&c, (&gate, &up, &down), &h, rows)?)?;
            self.sync()?;
        }
        let out = self.alloc(rows * d)?;
        self.h3_rms(&x, 0, &self.f32(&m.file.read_f32("token_refiner.final_norm.weight")?)?, &out, rows, d)?;
        let out = self.download(&out, rows * d)?;
        self.gpu.release_pool_memory()?;
        Ok(out)
    }

    /// One denoising step: the velocity of the video and audio latents.
    pub fn minimax_step(&self, m: &mut MiniMax, x: &Step) -> Result<(Vec<f32>, Vec<f32>)> {
        let [t, h, w] = x.shape;
        ensure!(t * h * w > 0 && x.video.len() == host::VIDEO_CHANNELS * t * h * w, "the video latent has {} values", x.video.len());
        if h % 2 == 0 && w % 2 == 0 {
            return self.minimax_even(m, x);
        }
        let (video, shape) = host::pad(x.video, x.shape);
        let (v, a) = self.minimax_even(m, &Step { video: &video, shape, ..*x })?;
        Ok((host::crop(&v, shape, x.shape), a))
    }

    fn minimax_even(&self, m: &mut MiniMax, x: &Step) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = m.config;
        let layout: Layout = host::layout(&c, x)?;
        let (rows, d) = (layout.rows(), c.dim);
        self.minimax_place(m, rows)?;
        let levels = host::levels(&layout, x);
        let (cos, sin) = layout.rope(&m.inv_freq);
        ensure!(cos.len() == rows * PAIRS, "rope.inv_freq does not make {PAIRS} pairs");
        let basis = host::time_basis(&m.table, c.basis, &levels.times);
        let joint = Joint { rows, cos: self.f32(&cos)?, sin: self.f32(&sin)?, levels, basis };

        // the sequence, embedded in place
        let mut h = self.alloc(rows * d)?;
        self.gpu.write_bytes(&mut h, 0, &f32_bytes(x.text))?;
        let video = self.f32(&host::patchify(x.video, x.shape))?;
        let audio = if c.audio { Some(self.f32(&host::pack_audio(x.audio))?) } else { None };
        let cond_video = (!x.cond_video.is_empty()).then(|| self.f32(x.cond_video)).transpose()?;
        let cond_audio = (!x.cond_audio.is_empty()).then(|| self.f32(x.cond_audio)).transpose()?;
        let (mut vat, mut aat) = (0, 0);
        for &(first, count, kind) in &layout.segments {
            match kind {
                Kind::Text => {}
                Kind::Video => self.dense_at(&video, 0, &m.video_in, &h, first, count)?,
                Kind::Audio => self.dense_at(audio.as_ref().context("no audio stream")?, 0, m.audio_in.as_ref().context("no audio stream")?, &h, first, count)?,
                Kind::CondVideo => {
                    ensure!(m.video_in.k == VIDEO_TOKEN, "the video embedding takes {} values", m.video_in.k);
                    self.dense_at(cond_video.as_ref().context("no conditioning pictures")?, vat, &m.video_in, &h, first, count)?;
                    vat += count;
                }
                Kind::CondAudio => {
                    let audio_in = m.audio_in.as_ref().context("no audio stream")?;
                    ensure!(audio_in.k == AUDIO_CHANNELS, "the audio embedding takes {} values", audio_in.k);
                    self.dense_at(cond_audio.as_ref().context("no conditioning sounds")?, aat, audio_in, &h, first, count)?;
                    aat += count;
                }
            }
        }

        for i in 0..c.layers {
            let weights = match m.resident.get(i) {
                Some(w) => w,
                None => {
                    let slot = m.slot.as_ref().context("no slot for parked blocks")?;
                    let parked = m.parked[i].as_ref().with_context(|| format!("block {i} is nowhere"))?;
                    let into = buffers(slot);
                    let (starts, _) = offsets(into.iter().map(|b| b.1));
                    // in stream order: the block before has read the slot when this writes it
                    for ((buf, len), at) in into.into_iter().zip(starts) {
                        self.gpu.copy_h2d(buf, 0, parked, at, len)?;
                    }
                    slot
                }
            };
            self.h3_block(&c, weights, &m.norms[i], &h, &joint)?;
            // bound what is queued, so the pool can hand the same memory to the next block
            self.sync()?;
        }

        // [times][shift, scale][dim]
        let table = self.f32(&m.final_adaln.apply(&joint.basis))?;
        let head = |kind: Kind, time: usize, to: &Dense| -> Result<Vec<f32>> {
            let &(first, count, _) = layout.segments.iter().find(|s| s.2 == kind).context("a target is missing")?;
            let n = self.alloc(count * d)?;
            self.h3_rms(&h, first, &m.final_norm, &n, count, d)?;
            let shift = (time * 2 * d * 4) as u64;
            let total = count * d;
            self.k("dit_modulate", &[(&n, 0), (&table, shift + (d * 4) as u64), (&table, shift), (&n, 0)], &[d as u32, count as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            // the model predicts the direction towards the data; the velocity is its opposite
            Ok(self.download(&self.dense(&n, to, count)?, count * to.n)?.iter().map(|v| -v).collect())
        };
        let v = match (&m.video_out, &m.stack) {
            (Some(single), _) => head(Kind::Video, joint.levels.video, single)?,
            (None, Some(s)) => {
                // the head this step reads: the first plus the weighted offsets of the intervals it spans
                let span = host::pdd_span(&s.grid, x.schedule, x.sigma.max(1e-6))?;
                let (weight, bias) = host::merge_heads(&s.weight, &s.bias, s.heads, &s.grid, span);
                let n = bias.len();
                let merged = Dense { w: self.f32(&weight)?, bias: self.f32(&bias)?, n, k: s.k, lora: vec![] };
                head(Kind::Video, joint.levels.video, &merged)?
            }
            (None, None) => anyhow::bail!("no output head"),
        };
        let a = match &m.audio_out {
            Some(out) => head(Kind::Audio, joint.levels.audio, out)?,
            None => Vec::new(),
        };
        self.sync()?;
        self.gpu.release_pool_memory()?;
        Ok((host::unpatchify(&v, x.shape), host::unpack_audio(&a)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::minimax::{Keyframe, AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP};
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length");
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        (num / b.iter().map(|y| y * y).sum::<f32>()).sqrt()
    }

    /// The device pass against the reference implementation's on the tiny model (`OJAS_MINIMAX_REF`, written by
    /// `scripts/minimax_h3_reference.py`), with every block resident and with every block
    /// parked:
    /// `cargo test -p ojas-cuda --release -- --ignored minimax_step --nocapture`
    #[test]
    #[ignore]
    fn minimax_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut m = ltx.open_minimax(&format!("{dir}/weights.safetensors")).unwrap();
        let st = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in ["t2va", "fl2va"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let opt = |n: &str| st.f32(&format!("{case}.{n}")).unwrap_or_default();
            let video = get("video");
            let s = st.shape(&format!("{case}.video")).unwrap().to_vec();
            let audio = get("audio");
            let text = ltx.minimax_text(&mut m, &get("states")).unwrap();
            let refined = rel_l2(&text, &get("text"));
            let tags: Option<Vec<u8>> = st.f32(&format!("{case}.tags")).ok().map(|t| t.iter().map(|&v| v as u8).collect());
            let (cond_video, cond_audio) = (opt("cond_video"), opt("cond_audio"));
            let keyframes = if case == "fl2va" { vec![Keyframe { frame: 0, video: Some(1), audio: Some(5) }, Keyframe { frame: 16, video: Some(1), audio: None }] } else { vec![] };
            let step = Step {
                video: &video,
                shape: [s[1], s[2], s[3]],
                audio: &audio,
                audio_tokens: audio.len() / (2 * AUDIO_CHANNELS),
                sigma: get("sigma")[0],
                shift_video: 12.0,
                shift_audio: 3.0,
                text: &text,
                text_tags: tags.as_deref(),
                keyframes: &keyframes,
                references: &[],
                cond_video: &cond_video,
                cond_audio: &cond_audio,
                visual_aug: VISUAL_COND_TIMESTEP,
                audio_aug: AUDIO_COND_TIMESTEP,
                schedule: &[],
            };
            for budget in [None, Some(0)] {
                m.set_budget(budget);
                let (v, a) = ltx.minimax_step(&mut m, &step).unwrap();
                let (ev, ea) = (rel_l2(&v, &get("out_video")), rel_l2(&a, &get("out_audio")));
                eprintln!("{case}, {} blocks resident: rel-L2 text {refined:.5}, video {ev:.5}, audio {ea:.5}", m.resident());
                // int8 rows: see the CPU test for why the two sides are no closer
                assert!(refined < 1e-2 && ev < 3e-2 && ea < 3e-2, "{case}");
            }
        }
    }

    /// The image checkpoint (stacked heads, no audio) on the device against the reference implementation's (`OJAS_MINIMAX_IMAGE_REF`, written by
    /// `scripts/minimax_h3_image_reference.py`): `cargo test -p ojas-cuda --release -- --ignored minimax_image --nocapture`
    #[test]
    #[ignore]
    fn minimax_image_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_IMAGE_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut m = ltx.open_minimax(&format!("{dir}/weights.safetensors")).unwrap();
        assert!(!m.config().audio && m.config().pdd_steps == 6);
        let st = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in ["interval2", "first", "last", "coarse", "coarse_mid", "ref"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let video = get("video");
            let s = st.shape(&format!("{case}.video")).unwrap().to_vec();
            let text = ltx.minimax_text(&mut m, &get("states")).unwrap();
            let refined = rel_l2(&text, &get("text"));
            let (cond_video, schedule) = (st.f32(&format!("{case}.cond_video")).unwrap_or_default(), get("schedule"));
            let references = if case == "ref" { vec![host::Reference::Image { height: 6, width: 8 }] } else { vec![] };
            let step = Step {
                video: &video,
                shape: [s[1], s[2], s[3]],
                audio: &[],
                audio_tokens: 0,
                sigma: get("sigma")[0],
                shift_video: 1.0,
                shift_audio: 1.0,
                text: &text,
                text_tags: None,
                keyframes: &[],
                references: &references,
                cond_video: &cond_video,
                cond_audio: &[],
                visual_aug: VISUAL_COND_TIMESTEP,
                audio_aug: AUDIO_COND_TIMESTEP,
                schedule: &schedule,
            };
            for budget in [None, Some(0)] {
                m.set_budget(budget);
                let (v, a) = ltx.minimax_step(&mut m, &step).unwrap();
                let ev = rel_l2(&v, &get("out_video"));
                eprintln!("{case}, {} blocks resident: rel-L2 text {refined:.5}, video {ev:.5}", m.resident());
                assert!(a.is_empty() && refined < 1e-2 && ev < 2e-2, "{case}");
            }
        }
    }

    /// Seconds a step of the real model at 1344x768, 124 frames (`OJAS_MINIMAX_FILE`), on
    /// noise: `cargo test -p ojas-cuda --release -- --ignored minimax_speed --nocapture`
    #[test]
    #[ignore]
    fn minimax_speed() {
        let Ok(file) = std::env::var("OJAS_MINIMAX_FILE") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut m = ltx.open_minimax(&file).unwrap();
        let noise = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 12.9898).sin()).collect() };
        let t = std::time::Instant::now();
        let words = noise(200 * m.config().text);
        let text = ltx.minimax_text(&mut m, &words).unwrap();
        eprintln!("text refined in {:.1?}", t.elapsed());
        let (video, audio) = (noise(host::VIDEO_CHANNELS * 37 * 48 * 84), noise(AUDIO_CHANNELS * 2 * 207));
        let step = Step {
            video: &video,
            shape: [37, 48, 84],
            audio: &audio,
            audio_tokens: 207,
            sigma: 0.75,
            shift_video: 12.0,
            shift_audio: 3.0,
            text: &text,
            text_tags: None,
            keyframes: &[],
            references: &[],
            cond_video: &[],
            cond_audio: &[],
            visual_aug: VISUAL_COND_TIMESTEP,
            audio_aug: AUDIO_COND_TIMESTEP,
            schedule: &[],
        };
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let (v, a) = ltx.minimax_step(&mut m, &step).unwrap();
            assert!(v.iter().chain(&a).all(|v| v.is_finite()));
            eprintln!("step {:.1} s with {} of {} blocks resident", t.elapsed().as_secs_f64(), m.resident(), m.config().layers);
        }
    }
}

#[cfg(test)]
mod pinned_budget_tests {
    use super::pinned_budget;

    #[test]
    fn the_limit_is_what_is_set_less_what_is_held() {
        // one test, because the variable is the process's
        std::env::set_var("OJAS_PINNED_GB", "4");
        assert_eq!(pinned_budget(0), 4 << 30);
        assert_eq!(pinned_budget(1 << 30), 3 << 30);
        assert_eq!(pinned_budget(9 << 30), 0);
        std::env::set_var("OJAS_PINNED_GB", "0");
        assert_eq!(pinned_budget(0), 0);
        std::env::remove_var("OJAS_PINNED_GB");
        // by default: whatever the machine says is available, less 8 GB, and never more
        let avail = std::fs::read_to_string("/proc/meminfo").unwrap().lines().find_map(|l| l.strip_prefix("MemAvailable:")).map(|l| l.split_whitespace().next().unwrap().parse::<u64>().unwrap() * 1024).unwrap();
        assert!(pinned_budget(0) <= avail);
    }
}
