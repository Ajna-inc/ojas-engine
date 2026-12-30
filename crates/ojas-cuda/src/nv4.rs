//! NVFP4 weights of the dense decoder (see `kernels::nv4`), read from a compressed-tensors
//! checkpoint beside the GGUF that holds everything else.
//!
//! A projection there is `weight_packed` (E2M1, low nibble first), `weight_scale` (E4M3, one for 16
//! values), `weight_global_scale` and `input_global_scale` (f32): weight = code x scale / global.
//! The GGUF keeps the linear attention's value heads tiled (head `k + groups * rep`), the checkpoint
//! grouped (`reps * k + rep`), so its rows, or `out_proj`'s columns, are put in the GGUF's order.
use crate::qwen35::{blocks, f32_bytes, Launch};
use crate::kernels::nv4::{ring_sums, RING_BLOCKS};
use crate::{CuBuf, CudaGpu};
use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;
use std::cell::OnceCell;
use std::sync::Arc;

/// Rows up to which a matmul takes the form whose bits do not depend on the row count.
pub const FEW_ROWS: usize = 16;
/// Rows up to which a gated product is faster than one and [`Before::Swiglu`] after it; the ring gains nothing from it.
const GATED_ROWS: usize = 4;
/// The most rows that form has kernels for: [`matmul_few`] takes it up to the number it is given.
pub const MOST_ROWS: usize = 32;
/// Rows of W or tokens that lie together.
const LINES: usize = 64;
/// Rows of W, and tokens, in a prefill tile.
const TILE: usize = 128;

/// Rows of W at most.
const MAX_LINES: usize = 1 << 16;

/// An `[n, k]` weight on the device.
pub struct Nv4 {
    codes: CuBuf,
    scales: CuBuf,
    row_scale: CuBuf,
    /// The factor activations were trained to be multiplied by before their scales are rounded.
    input_scale: f32,
    /// Room for sums that blocks leave for each other, one for all weights of a decoder, which are multiplied in turn.
    sums: Arc<CuBuf>,
    pub n: usize,
    pub k: usize,
}

/// Where the weights of a decoder come from.
pub struct Checkpoint {
    index: SafeIndex,
    /// The linear attention's key groups, value heads, and a head's width.
    pub groups: usize,
    pub heads: usize,
    pub width: usize,
    /// See [`Nv4`].
    sums: OnceCell<Arc<CuBuf>>,
}

/// Lines of one weight in the kernels' order. `lines[i]` is the source row of line `i`, `pieces[j]`
/// the source position of its j-th run of `run` values.
fn relay(codes: &[u8], scales: &[u8], k: usize, lines: &[usize], pieces: &[usize], run: usize, out: &mut [u8], out_s: &mut [u8]) {
    let (steps, group) = (k / 256, k / 256 * LINES * 128);
    std::thread::scope(|sc| {
        let th = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        let per = lines.len().div_ceil(LINES).div_ceil(th).max(1);
        for ((c, s), ln) in out.chunks_mut(per * group).zip(out_s.chunks_mut(per * group / 8)).zip(lines.chunks(per * LINES)) {
            sc.spawn(move || {
                let (mut row, mut rs) = (vec![0u8; k / 2], vec![0u8; k / 16]);
                for (i, &src) in ln.iter().enumerate() {
                    for (j, &p) in pieces.iter().enumerate() {
                        row[j * run / 2..][..run / 2].copy_from_slice(&codes[(src * k + p * run) / 2..][..run / 2]);
                        rs[j * run / 16..][..run / 16].copy_from_slice(&scales[(src * k + p * run) / 16..][..run / 16]);
                    }
                    let (g, at) = (i / LINES, i % LINES * 16);
                    for st in 0..steps {
                        for sl in 0..8 {
                            c[g * group + (st * 8 + sl) * LINES * 16 + at..][..16].copy_from_slice(&row[(st * 8 + sl) * 16..][..16]);
                        }
                        s[g * group / 8 + st * LINES * 16 + at..][..16].copy_from_slice(&rs[st * 16..][..16]);
                    }
                }
            });
        }
    });
}

impl Nv4 {
    /// From rows as a checkpoint packs them: `codes` `[n, k / 2]` low nibble first, `scales` `[n, k / 16]`
    /// E4M3, and weight = code x scale x `row_scale`.
    pub fn new(gpu: &CudaGpu, codes: &[u8], scales: &[u8], row_scale: &[f32], input_scale: f32, k: usize) -> Result<Nv4> {
        let order: Vec<usize> = (0..row_scale.len()).collect();
        Nv4::relaid(gpu, codes, scales, row_scale.to_vec(), input_scale, k, &order, &[0], sums(gpu)?)
    }

    /// Row `i` from row `order[i]`; its K in `pieces.len()` runs, the j-th from place `pieces[j]`.
    #[allow(clippy::too_many_arguments)]
    fn relaid(gpu: &CudaGpu, codes: &[u8], scales: &[u8], mut row_scale: Vec<f32>, input_scale: f32, k: usize, order: &[usize], pieces: &[usize], sums: Arc<CuBuf>) -> Result<Nv4> {
        let n = row_scale.len();
        ensure!(n <= MAX_LINES, "{n} rows of weights");
        ensure!(k % 256 == 0, "NVFP4 weights are in runs of 256, K = {k}");
        ensure!(order.len() == n && codes.len() == n * k / 2 && scales.len() == n * k / 16, "{n} x {k}: {} codes, {} scales", 2 * codes.len(), scales.len());
        ensure!(scales.iter().all(|b| b & 0x80 == 0 && *b != 0x7f), "a weight scale is negative or not a number");
        let lines = n.next_multiple_of(TILE);
        row_scale.resize(lines, 0.0);
        let (mut out, mut out_s) = (vec![0u8; lines * k / 2], vec![0u8; lines * k / 16]);
        relay(codes, scales, k, order, pieces, k / pieces.len(), &mut out, &mut out_s);
        Ok(Nv4 { codes: gpu.upload_bytes(&out)?, scales: gpu.upload_bytes(&out_s)?, row_scale: gpu.upload_bytes(&f32_bytes(&row_scale))?, input_scale, sums, n, k })
    }

    pub(crate) fn buffers(&mut self) -> [&mut CuBuf; 3] { [&mut self.codes, &mut self.scales, &mut self.row_scale] }
}

impl Checkpoint {
    pub fn open(dir: &str, groups: usize, heads: usize, width: usize) -> Result<Checkpoint> {
        ensure!(groups > 0 && heads % groups == 0 && width % 16 == 0, "{heads} value heads of {width} in {groups} groups");
        Ok(Checkpoint { index: SafeIndex::open(dir).with_context(|| format!("opening the NVFP4 checkpoint {dir}"))?, groups, heads, width, sums: OnceCell::new() })
    }

    /// The checkpoint's name of a GGUF projection, without `weight_...`, and whether its rows or
    /// columns are value heads: rows from `first` in runs of `width`, or columns.
    fn name(&self, gguf: &str) -> Option<(String, Heads)> {
        let (l, part) = gguf.strip_prefix("blk.")?.strip_suffix(".weight")?.split_once('.')?;
        let (hf, h) = match part {
            "attn_qkv" => ("linear_attn.in_proj_qkv", Heads::Rows { after_keys: true, width: self.width }),
            "attn_gate" => ("linear_attn.in_proj_z", Heads::Rows { after_keys: false, width: self.width }),
            "ssm_alpha" => ("linear_attn.in_proj_a", Heads::Rows { after_keys: false, width: 1 }),
            "ssm_beta" => ("linear_attn.in_proj_b", Heads::Rows { after_keys: false, width: 1 }),
            "ssm_out" => ("linear_attn.out_proj", Heads::Columns),
            "attn_q" => ("self_attn.q_proj", Heads::None),
            "attn_k" => ("self_attn.k_proj", Heads::None),
            "attn_v" => ("self_attn.v_proj", Heads::None),
            "attn_output" => ("self_attn.o_proj", Heads::None),
            "ffn_gate" => ("mlp.gate_proj", Heads::None),
            "ffn_up" => ("mlp.up_proj", Heads::None),
            "ffn_down" => ("mlp.down_proj", Heads::None),
            _ => return None,
        };
        Some((format!("model.language_model.layers.{l}.{hf}."), h))
    }

    /// A BF16 `[rows, width]` tensor as f16.
    pub fn half_rows(&self, gpu: &CudaGpu, name: &str, rows: usize, width: usize) -> Result<CuBuf> {
        ensure!(self.index.shape(name)? == [rows, width], "{name} is {:?}, expected [{rows}, {width}]", self.index.shape(name)?);
        let v = self.index.read_f32(name)?;
        gpu.upload_bytes(&v.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect::<Vec<u8>>())
    }

    fn source_head(&self, j: usize) -> usize { j % self.groups * (self.heads / self.groups) + j / self.groups }

    /// The tensors `names` of the GGUF stacked along n; `None` if the checkpoint has no such weight.
    pub fn load(&self, gpu: &CudaGpu, names: &[String]) -> Result<Option<Nv4>> {
        let mut parts = Vec::new();
        for n in names {
            match self.name(n) {
                Some((p, h)) if self.index.contains(&format!("{p}weight_packed")) => parts.push((p, h)),
                _ => return Ok(None),
            }
        }
        let k = 2 * self.index.shape(&format!("{}weight_packed", parts[0].0))?[1];
        let shapes = parts.iter().map(|(p, _)| self.index.shape(&format!("{p}weight_packed")).map(<[usize]>::to_vec)).collect::<Result<Vec<_>>>()?;
        ensure!(shapes.iter().all(|s| 2 * s[1] == k), "{}: parts differ in K", names.join("|"));
        let n: usize = shapes.iter().map(|s| s[0]).sum();
        // rows of all parts in one list, then relaid together: parts need not end on a group of lines
        let (mut codes, mut scales) = (Vec::with_capacity(n * k / 2), Vec::with_capacity(n * k / 16));
        let (mut order, mut row_scale, mut input) = (Vec::with_capacity(n), Vec::with_capacity(n), None);
        let mut columns = false;
        for ((p, h), s) in parts.iter().zip(&shapes) {
            let raw = |x: &str| self.index.read_raw(&format!("{p}{x}"));
            let one = |x: &str| -> Result<f32> { self.index.read_f32(&format!("{p}{x}"))?.first().copied().filter(|v| *v > 0.0).with_context(|| format!("{p}{x}")) };
            let at = order.len();
            let keys = match h { Heads::Rows { after_keys: true, .. } => s[0] - self.heads * self.width, _ => 0 };
            for r in 0..s[0] {
                order.push(at + match h {
                    Heads::Rows { width, .. } if r >= keys => {
                        ensure!(s[0] - keys == self.heads * width, "{p}: {} rows are not {} heads of {width}", s[0] - keys, self.heads);
                        keys + self.source_head((r - keys) / width) * width + (r - keys) % width
                    }
                    _ => r,
                });
            }
            columns |= matches!(h, Heads::Columns);
            codes.extend(raw("weight_packed")?);
            scales.extend(raw("weight_scale")?);
            row_scale.extend(std::iter::repeat_n(1.0 / one("weight_global_scale")?, s[0]));
            // parts of a fused weight see the same activations
            let g = one("input_global_scale")?;
            ensure!(*input.get_or_insert(g) == g, "{p}: another input scale than the weight it is fused with");
        }
        let pieces: Vec<usize> = if columns {
            ensure!(k == self.heads * self.width, "{}: K = {k} is not the value heads", names[0]);
            (0..self.heads).map(|j| self.source_head(j)).collect()
        } else { vec![0] };
        if self.sums.get().is_none() { let _ = self.sums.set(sums(gpu)?); }
        let room = self.sums.get().context("set above")?.clone();
        Nv4::relaid(gpu, &codes, &scales, row_scale, input.context("no parts")?, k, &order, &pieces, room).with_context(|| names.join("|")).map(Some)
    }
}

/// The room for the ring's sums, its counts at zero.
fn sums(gpu: &CudaGpu) -> Result<Arc<CuBuf>> { Ok(Arc::new(gpu.upload_bytes(&vec![0u8; ring_sums(MAX_LINES)])?)) }

/// Launch reads of about the first `bytes` of a weight, in the order one row reads it, into the L2. The order of
/// the ring, a piece or more at the start of each block, makes 5 to 16 rows 0.35 ms a step slower. `gated`: for [`matmul_glu`].
pub fn fetch(w: &Nv4, bytes: usize, gated: bool, sink: &CuBuf, launch: &Launch) -> Result<()> {
    let rows = (bytes / (w.k * 9 / 16)).next_multiple_of(LINES).min(w.n.next_multiple_of(TILE));
    let mut bufs = vec![(&w.codes, 0u64), (&w.scales, 0)];
    bufs.resize(12, (&w.codes, 0));
    bufs.push((sink, 0));
    let mut kb = [0u32; 12];
    (kb[0], kb[1]) = ((rows * w.k / 2 / 1024) as u32, (rows * w.k / 16 / 1024) as u32);
    if gated {
        // half as many rows of gate, and the up rows that go with them
        let rows = (rows / 2).next_multiple_of(LINES);
        (kb[0], kb[1]) = ((rows * w.k / 2 / 1024) as u32, (rows * w.k / 16 / 1024) as u32);
        (kb[2], kb[3]) = (kb[0], kb[1]);
        (bufs[2], bufs[3]) = ((&w.codes, (w.n / 2 * w.k / 2) as u64), (&w.scales, (w.n / 2 * w.k / 16) as u64));
    }
    launch("replay_fetch", &bufs, &kb, [85, 1, 1], [256, 1, 1])
}

enum Heads { None, Columns, Rows { after_keys: bool, width: usize } }

/// Parts a few-row matmul sums K in: three to five steps of 256 each.
fn parts(k: usize) -> usize { match k / 256 { s if s > 40 => 17.min(s), s if s > 20 => 8, s => 4.min(s) } }

/// Where a matmul's activations are left for it: `codes` holds K / 2 bytes a row and `scales` K / 16, for
/// rows rounded up to 128, or 2 K a row as f16 for up to [`FEW_ROWS`].
pub struct Room<'a> { pub codes: &'a CuBuf, pub scales: &'a CuBuf }

/// The step before a matmul, which leaves the activations as the matmul reads them.
pub enum Before<'a> {
    /// Nothing: the room holds the activations already, f16 rows for a few of them and else codes.
    Done,
    /// The rows `x`.
    Plain((&'a CuBuf, u64)),
    /// `rmsnorm(x) * w`.
    Norm { x: &'a CuBuf, w: &'a CuBuf, eps: f32 },
    /// `silu(gate) * up` of rows `[gate | up]`, in f16 if `half` (see [`matmul`]).
    Swiglu { x: &'a CuBuf, half: bool },
    /// `x * sigmoid(gate)`, `gate` being each head's second half in the rows `qf`, `stride` apart.
    Gate { x: (&'a CuBuf, u64), qf: (&'a CuBuf, u64), stride: usize, head: usize },
    /// `rmsnorm(x) * w * silu(z)` for each head of 128; the rows of `z` are `stride` apart.
    GatedNorm { x: (&'a CuBuf, u64), w: &'a CuBuf, z: (&'a CuBuf, u64), stride: usize, eps: f32 },
}

/// The kernel for a few rows, the parts of K, how many parts a block of a ring takes, and the launch's blocks and threads.
fn deal(w: &Nv4, m: usize) -> (&'static str, usize, usize, u32, u32) {
    let s = parts(w.k);
    let units = w.n.div_ceil(TILE) * s;
    let per = units.div_ceil(RING_BLOCKS);
    let ring = units.div_ceil(per) as u32;
    match m {
        0..=4 => ("nv4_few8", s, per, blocks(w.n, 16), 32 * s as u32),
        5..=8 => ("nv4_ring8", s, per, ring, 288),
        9..=16 => ("nv4_ring16", s, per, ring, 288),
        17..=24 => ("nv4_ring24", s, per, ring, 288),
        _ => ("nv4_ring32", s, per, ring, 288),
    }
}

/// Whether [`matmul_glu`] takes `m` rows of these two.
pub fn gated(w: &Nv4, down: &Nv4, m: usize) -> bool {
    // the kernel for a few rows reads 9 MB of `down` ahead
    w.n == 2 * down.k && down.k % 256 == 0 && (m > FEW_ROWS || m <= GATED_ROWS && down.codes.len() >= 10 << 20)
}

/// Whether the rows of a wide weight that only a rounded step reads are written in f16: for more than a few of them.
pub fn half_out(m: usize) -> bool { m > FEW_ROWS && std::env::var("OJAS_NVFP4_OUT16").is_ok_and(|v| v == "1") }

/// `out[m] = before[m, :] . W`, in f16 if `half`, which needs N > K, no `accum` and more than [`FEW_ROWS`] rows.
#[allow(clippy::too_many_arguments)]
pub fn matmul(w: &Nv4, before: Before, room: &Room, y: ((&CuBuf, u64), usize), m: usize, accum: bool, half: bool, launch: &Launch) -> Result<()> {
    matmul_few(w, before, room, y, m, accum, half, FEW_ROWS, long(m), launch)
}

/// [`matmul`] with up to `most` rows in the form whose bits do not depend on the row count, and more in
/// the form for `long` chunks or the other one, whose sums differ in their last bits.
#[allow(clippy::too_many_arguments)]
pub fn matmul_few(w: &Nv4, before: Before, room: &Room, (y, ldy): ((&CuBuf, u64), usize), m: usize, accum: bool, half: bool, most: usize, long: bool, launch: &Launch) -> Result<()> {
    ensure!(most <= MOST_ROWS, "{most} rows with exact activations");
    let (k, mu, gs, few) = (w.k as u32, m as u32, w.input_scale.to_bits(), m <= most);
    let rows = m.next_multiple_of(TILE);
    ensure!(if few { m * w.k * 2 <= room.codes.len() } else { rows * w.k / 2 <= room.codes.len() && rows * w.k / 16 <= room.scales.len() },
        "{m} rows of {k} activations do not fit their buffers");
    let (to, how) = if few { ((room.codes, 0), "half") } else { ((room.codes, 0), "quant") };
    let (sc, each) = ((room.scales, 0), [blocks(m * w.k / 16, 256), 1, 1]);
    let step = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid, block| {
        launch(&format!("nv4_{name}_{how}"), &[bufs, &[to, sc]].concat(), &[consts, &[gs]].concat(), grid, [block, 1, 1])
    };
    ensure!(!half || (!few && !accum && w.n > w.k), "f16 rows of a [{}, {k}] weight, {m} of them", w.n);
    match before {
        Before::Done => {}
        Before::Plain(x) => step("plain", &[x], &[k, mu], each, 256)?,
        Before::Norm { x, w: g, eps } => {
            ensure!(w.k % 512 == 0 && w.k <= 16384, "a norm over {k} values");
            step("norm", &[(x, 0), (g, 0)], &[k, eps.to_bits()], [mu, 1, 1], k / 16)?
        }
        Before::Swiglu { x, half: false } => step("swiglu", &[(x, 0)], &[k, mu], each, 256)?,
        Before::Swiglu { x, half: true } => {
            ensure!(!few, "a few rows are in f32");
            launch("nv4_swiglu_quant_h", &[(x, 0), to, sc], &[k, mu, gs], each, [256, 1, 1])?
        }
        Before::Gate { x, qf, stride, head } => step("gate", &[x, qf], &[head as u32, k, mu, stride as u32], each, 256)?,
        Before::GatedNorm { x, w: g, z, stride, eps } => step("gated_norm", &[x, (g, 0), z], &[eps.to_bits(), k, stride as u32, mu], each, 256)?,
    }
    let weight = [(&w.codes, 0), (&w.scales, 0), (&w.row_scale, 0)];
    if few {
        let (name, s, per, grid, block) = deal(w, m);
        return launch(name, &[&weight[..], &[to, y, (&w.sums, 0)]].concat(), &[k, w.n as u32, mu, ldy as u32, accum as u32, s as u32, per as u32],
            [grid, 1, 1], [block, 1, 1]);
    }
    // tiles of 256 tokens read the weights half as often
    let (name, tokens, threads) = match (half, long) {
        (true, _) => ("nv4_gemm_wide_h", 2 * TILE, 32 * 17),
        (_, true) => ("nv4_gemm_256", 2 * TILE, 384),
        _ => ("nv4_gemm", TILE, 32 * 17),
    };
    let tiles = blocks(w.n, TILE) * blocks(m, tokens);
    if threads == 384 { return gemm_256(w, room, [y, y, y], [w.n; 2], ldy, m, accum, launch); }
    launch(name, &[&weight[..], &[to, sc, y]].concat(), &[k, w.n as u32, mu, ldy as u32, accum as u32, (1.0 / w.input_scale).to_bits()],
        [tiles.min(RING_BLOCKS as u32), 1, 1], [threads, 1, 1])
}

/// Many rows of W, from `cuts` on to the second and third of `y`.
#[allow(clippy::too_many_arguments)]
fn gemm_256(w: &Nv4, room: &Room, y: [(&CuBuf, u64); 3], cuts: [usize; 2], ldy: usize, m: usize, accum: bool, launch: &Launch) -> Result<()> {
    let bufs = [(&w.codes, 0), (&w.scales, 0), (&w.row_scale, 0), (room.codes, 0), (room.scales, 0), y[0], y[1], y[2]];
    launch("nv4_gemm_256", &bufs, &[w.k as u32, w.n as u32, m as u32, ldy as u32, accum as u32, (1.0 / w.input_scale).to_bits(), cuts[0] as u32, cuts[1] as u32],
        [(blocks(w.n, TILE) * blocks(m, 2 * TILE)).min(RING_BLOCKS as u32), 1, 1], [384, 1, 1])
}

/// Whether a chunk of `m` rows takes the products for long ones, [`matmul_cut`] among them.
pub fn long(m: usize) -> bool { m > 2 * TILE }

/// `rmsnorm(x) * norm . W` in three parts of `widths`, each with its rows next to each other: the parts of a joined weight.
pub fn matmul_cut(w: &Nv4, norm: (&CuBuf, &CuBuf, f32), room: &Room, y: [(&CuBuf, u64); 3], widths: [usize; 3], m: usize, launch: &Launch) -> Result<()> {
    ensure!(widths.iter().sum::<usize>() == w.n, "{m} rows in parts of {widths:?} of {}", w.n);
    round_norm(w, norm, room, m, launch)?;
    gemm_256(w, room, y, [widths[0], widths[0] + widths[1]], widths[0], m, false, launch)
}

/// The activations of `down` for more than [`FEW_ROWS`] rows, codes and scales in `to`: silu(gate) * up, where `x . W`
/// is `[gate | up]` and `x` is in `room` as codes and scales. The bits of a [`matmul`] and [`Before::Swiglu`] after it.
/// Up to [`GATED_ROWS`] rows are f16 in both rooms, and the bits are those of a row alone.
pub fn matmul_glu(w: &Nv4, down: &Nv4, room: &Room, to: &Room, m: usize, launch: &Launch) -> Result<()> {
    if m <= FEW_ROWS {
        ensure!(gated(w, down, m), "{m} gated rows of [{}, {}] for {}", w.n, w.k, down.k);
        ensure!(m * w.k * 2 <= room.codes.len() && m * down.k * 2 <= to.codes.len(), "{m} rows of {} and {} activations do not fit their buffers", w.k, down.k);
        let (_, s, per, grid, block) = deal(w, m);
        return launch("nv4_few8_glu", &[(&w.codes, 0), (&w.scales, 0), (&w.row_scale, 0), (room.codes, 0), (to.codes, 0), (&down.codes, 0), (&down.scales, 0)],
            &[w.k as u32, w.n as u32, m as u32, s as u32, per as u32], [grid, 1, 1], [block, 1, 1]);
    }
    let rows = m.next_multiple_of(TILE);
    ensure!(m > FEW_ROWS && w.n == 2 * down.k && down.k % 256 == 0, "{m} gated rows of [{}, {}] for {}", w.n, w.k, down.k);
    ensure!(rows * w.k / 2 <= room.codes.len() && rows * w.k / 16 <= room.scales.len() && rows * down.k / 2 <= to.codes.len() && rows * down.k / 16 <= to.scales.len(),
        "{m} rows of {} and {} activations do not fit their buffers", w.k, down.k);
    let tiles = blocks(down.k, 64) * blocks(m, 2 * TILE);
    launch("nv4_gemm_glu", &[(&w.codes, 0), (&w.scales, 0), (&w.row_scale, 0), (room.codes, 0), (room.scales, 0), (to.codes, 0), (to.scales, 0)],
        &[w.k as u32, w.n as u32, m as u32, (1.0 / w.input_scale).to_bits(), down.input_scale.to_bits()], [tiles.min(RING_BLOCKS as u32), 1, 1], [384, 1, 1])
}

/// The rows of a [`Before`] alone, as `matmul` with `w` would leave them.
pub fn round_norm(w: &Nv4, (x, norm, eps): (&CuBuf, &CuBuf, f32), room: &Room, m: usize, launch: &Launch) -> Result<()> {
    let rows = m.next_multiple_of(TILE);
    ensure!(w.k % 512 == 0 && w.k <= 16384, "a norm over {k} values, {m} rows", k = w.k);
    if m <= FEW_ROWS {
        ensure!(m * w.k * 2 <= room.codes.len(), "{m} rows of {} activations do not fit their buffer", w.k);
        return launch("nv4_norm_half", &[(x, 0), (norm, 0), (room.codes, 0), (room.scales, 0)], &[w.k as u32, eps.to_bits(), w.input_scale.to_bits()], [m as u32, 1, 1], [w.k as u32 / 16, 1, 1]);
    }
    ensure!(rows * w.k / 2 <= room.codes.len() && rows * w.k / 16 <= room.scales.len(), "{m} rows of {} activations do not fit their buffers", w.k);
    launch("nv4_norm_quant", &[(x, 0), (norm, 0), (room.codes, 0), (room.scales, 0)], &[w.k as u32, eps.to_bits(), w.input_scale.to_bits()], [m as u32, 1, 1], [w.k as u32 / 16, 1, 1])
}
