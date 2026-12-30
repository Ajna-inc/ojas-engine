//! GPU graph executor (fp16), for any backend implementing [`GpuDev`] (CUDA,
//! Vulkan). Mirrors `exec_cpu.rs`: walks the optimized IR
//! in order, but plans once — layouts, buffers, conv weight packing, launch
//! parameters — and then replays a flat list of kernel launches on one stream
//! with a single sync per forward.
//!
//! Storage: 4-D activations between convolutions live as padded NHWC images
//! (`ojas_cuda::conv::Storage`, a 1-pixel zero border plus one spare column),
//! which the tensor-core conv reads in place; channel concat/split and
//! same-shape adds work on those buffers directly (the border stays zero).
//! Everything else (attention internals, the detection head) is contiguous
//! row-major. Conversions between the two are inserted where a tensor crosses
//! and cached per tensor.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{bail, ensure, Context, Result};
use ojas_core::conv::{ConvGeom, Storage};
use ojas_core::overlap::{conflict, Lanes, Region, Span};

use crate::gpu::{GpuConv, GpuDev};
use crate::tune;

use crate::ir::{broadcast_strides, strides_of, BinaryOp, ReduceOp, Graph, Node, Op, TensorId, UnaryOp};

/// Border and spare columns of every spatial activation.
const PAD: usize = 1;
const SPARE: usize = 1;

#[derive(Clone, Copy, Debug)]
enum Layout {
    Spatial(Storage),
    Flat,
}

/// One planned tensor: a buffer, the channel offset of its first channel
/// (spatial channel slices of a wider buffer), and its layout.
#[derive(Clone, Copy, Debug)]
struct Placed {
    buf: usize,
    off: usize,
    layout: Layout,
}

impl Placed {
    fn at(&self) -> (usize, u64) {
        (self.buf, self.off as u64 * 2)
    }
}

mod attention;
mod deform;
mod fuse;
mod instnorm;

enum Step<G: GpuDev> {
    /// `slices`: for x and y, (stored, used) channels per pixel where the conv reads or
    /// writes only some channels of an interleaved image; `None`: the whole buffer.
    Conv { plan: G::Conv, x: (usize, u64), y: (usize, u64), n: usize, slices: [Option<(usize, usize)>; 2] },
    Launch { name: &'static str, bufs: Vec<(usize, u64)>, consts: Vec<u32>, grid: [u32; 3] },
    /// A chain of steps joined into one generated kernel; the last buffer is written.
    Joined { kernel: G::Kernel, bufs: Vec<(usize, u64)>, grid: [u32; 3] },
}

/// A dense conv whose patch is at least this long, over at most this many output pixels,
/// runs on `cnn_conv_deep_f16`.
const DEEP_CONV_TERMS: usize = 4096;
const DEEP_CONV_PIXELS: usize = 512;
/// the tensor-core variant keeps its partial sums per tap, so it can serve more pixels
const DEEP_MMA_PIXELS: usize = 4096;

/// The steps with every chain `fuse` can join replaced by its generated kernel.
fn join_steps<G: GpuDev>(g: &G, steps: Vec<Step<G>>, origin: Vec<String>, sizes: &[usize], keep: &[bool]) -> Result<(Vec<Step<G>>, Vec<String>)> {
    let Some(prelude) = G::generated_prelude() else { return Ok((steps, origin)) };
    // the two are walked together below: a step without a name would be left out
    ensure!(steps.len() == origin.len(), "{} steps and {} names", steps.len(), origin.len());
    let actions = {
        let calls: Vec<Option<fuse::Call>> = steps
            .iter()
            .map(|s| match s {
                Step::Launch { name, bufs, consts, .. } => Some(fuse::Call { name, bufs, consts }),
                _ => None,
            })
            .collect();
        // a launch of unknown modes is taken to read and write all it names, so nothing it
        // names is joined across it
        let touch: Vec<fuse::Touch> = steps
            .iter()
            .map(|s| match (touched(s), s) {
                (Some(t), _) => Some(t.into_iter().map(|(b, _, w)| (b, w)).collect()),
                (None, Step::Launch { bufs, .. }) => Some(bufs.iter().flat_map(|&(b, _)| [(b, false), (b, true)]).collect()),
                (None, _) => None,
            })
            .collect();
        fuse::plan(&calls, &touch, sizes, keep, &prelude)
    };
    let (mut out, mut names) = (Vec::new(), Vec::new());
    for ((step, name), action) in steps.into_iter().zip(origin).zip(actions) {
        match action {
            fuse::Action::Keep => out.push(step),
            fuse::Action::Drop => continue,
            fuse::Action::Replace(j) => {
                let kernel = g.generate(&j.source, j.entry).with_context(|| format!("joined kernel:\n{}", j.source))?;
                out.push(Step::Joined { kernel, bufs: j.bufs, grid: grid1(j.n) });
            }
        }
        names.push(name);
    }
    Ok((out, names))
}

/// A product of an image and one value per (image, channel), either way round: (image, values).
fn ost_c(g: &Graph, y: TensorId) -> usize {
    g.shape(y)[1]
}

fn channel_gate(g: &Graph, code: usize, a: TensorId, b: TensorId, ys: &[usize]) -> Option<(TensorId, TensorId)> {
    if code != 2 || ys.len() != 4 || ys[2] * ys[3] == 1 {
        return None;
    }
    let gate = [ys[0], ys[1], 1, 1];
    [(a, b), (b, a)].into_iter().find(|&(x, s)| !g.is_weight(x) && g.shape(x) == ys && g.shape(s) == gate)
}

/// An activation, a same-shape addition, a max pool or a nearest upsample left as a step of
/// its own, over eight elements a thread where the count and the buffers' offsets allow.
/// `OJAS_WIDE_STEPS=0` leaves it.
fn widen<G: GpuDev>(step: &mut Step<G>) {
    let Step::Launch { name, bufs, consts, grid } = step else { return };
    if bufs.iter().any(|&(_, off)| off % 16 != 0) || consts.is_empty() || consts[0] % 8 != 0 {
        return;
    }
    let n8 = consts[0] / 8;
    match *name {
        "cnn_act_f16" => (*name, *consts) = ("cnn_act8_f16", vec![n8, consts[1]]),
        // [n, d1, d2, d3, a's strides, b's strides, op]: both walking every element in order
        "cnn_binary_bcast_f16" => {
            let c = consts.as_slice();
            let natural = [c[1] * c[2] * c[3], c[2] * c[3], c[3], 1];
            let dims = [c[0] / natural[0].max(1), c[1], c[2], c[3]];
            let walks = |s: &[u32]| (0..4).all(|i| dims[i] == 1 || s[i] == natural[i]);
            if c[12] != 0 || !walks(&c[4..8]) || !walks(&c[8..12]) {
                // not a plain add: still eight neighbours of one row, each operand walking
                // the row or holding one value across it
                let row = |s: &[u32]| s[3] <= 1 && (s[3] == 0 || s[..3].iter().all(|v| v % 8 == 0));
                if c[3] % 8 != 0 || !row(&c[4..8]) || !row(&c[8..12]) {
                    return;
                }
                let mut v = c.to_vec();
                v[0] = n8;
                (*name, *consts) = ("cnn_binary_bcast8_f16", v);
            } else {
                (*name, *consts) = ("cnn_add8_f16", vec![n8]);
            }
        }
        // [n, channels, ..., image strides at 6 and 11, ..., channel strides last]
        "cnn_maxpool_nhwc_f16" | "cnn_upsample_nhwc_f16" => {
            let c = consts.as_slice();
            if [c[1], c[6], c[11], c[c.len() - 2], c[c.len() - 1]].iter().any(|v| v % 8 != 0) {
                return;
            }
            *name = if *name == "cnn_maxpool_nhwc_f16" { "cnn_maxpool8_nhwc_f16" } else { "cnn_upsample8_nhwc_f16" };
            consts[0] = n8;
        }
        _ => return,
    }
    *grid = grid1(n8 as usize);
}

/// Which buffers of a kernel the executor launches are written; the others are only read.
/// `None`: a kernel not listed, of which nothing is known.
fn written(name: &str) -> Option<&'static [bool]> {
    Some(match name {
        "cnn_nchw_to_nhwc_f16" | "cnn_nhwc_to_nchw_f16" | "cnn_axis_copy_f16" | "cnn_axis_strided_f16" | "cnn_maxpool_nhwc_f16" | "cnn_avgpool_nhwc_f16" | "cnn_gpool_nhwc_f16"
        | "cnn_upsample_nhwc_f16" | "cnn_maxpool8_nhwc_f16" | "cnn_upsample8_nhwc_f16" | "cnn_act_nhwc_f16" | "cnn_act_f16" | "cnn_permute_f16" | "cnn_softmax_rows_f16" | "cnn_softmax_f16"
        | "cnn_gpool_split_f16" | "cnn_gpool_fin_f16" | "cnn_act8_f16" | "cnn_reduce_last_f16" | "cnn_reduce_long_f16" | "cnn_scale_shift_nhwc_f16" | "cnn_scale_shift_f16" | "cnn_pad4_f16" | "cnn_topk_last_f16" => &[false, true],
        "cnn_matmul_f16" | "cnn_matmul8_f16" | "cnn_add8_f16" | "cnn_binary_bcast8_f16" | "cnn_add_nhwc_f16" | "cnn_add_act_nhwc_f16" | "cnn_binary_bcast_f16" | "cnn_grid_sample_f16"
        | "cnn_topk_gather_f16" | "cnn_topk_gather16_f16" | "cnn_scale_ch_nhwc_f16" | "cnn_conv_deepmma_f16" | "cnn_conv_deepmma_fin_f16" => &[false, false, true],
        "cnn_topk_gather2_f16" => &[false, false, true, false, true],
        "cnn_deform_attn_f16" | "cnn_layernorm_warp_f16" | "cnn_matmul_act_f16" | "cnn_conv_deep_f16" | "cnn_conv_deep8_f16" | "attention_m_mma_batch_64" | "attention_m_mma_batch_32" | "cnn_instnorm_fold_f16" | "cnn_gate_add_nhwc_f16" => &[false, false, false, true],
        "cnn_pwdw_f16" => &[false, false, false, false, true, true],
        "cnn_deform_conv_f16" => &[false, false, false, false, false, true],
        "cnn_instnorm_sums_f16" => &[false, true],
        "cnn_instnorm_apply_f16" => &[false, false, true],
        // in place
        "cnn_bias_act_f16" | "cnn_bias_act_nhwc_f16" => &[true, false],
        "cnn_dwconv_nhwc_f16" => &[false, false, true],
        "cnn_dwconv2_nhwc_f16" | "cnn_dwconv8_nhwc_f16" => &[false, false, true, false],
        _ => return None,
    })
}

/// The bytes of a conv's channel slice at byte offset `off`: `used` of the `stored` channels
/// of every pixel.
fn lanes(off: u64, slice: Option<(usize, usize)>) -> Option<Lanes> {
    let (stored, used) = slice?;
    let (stride, hi) = (stored as u64 * 2, off + used as u64 * 2);
    (used < stored && hi <= stride).then_some(Lanes { stride, lo: off, hi })
}

/// What a step reads and writes of the buffers it names: (buffer, channel slice, written).
/// `None`: not known.
fn touched<G: GpuDev>(s: &Step<G>) -> Option<Vec<(usize, Option<Lanes>, bool)>> {
    // OJAS_BRANCH_FENCE=conv,joined,<kernel name>,...: those steps count as touching everything (debugging
    // a dependency the table misses: the run's bytes stop depending on the branches' timing when the
    // fence holds the culprit)
    static FENCE: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let fence = FENCE.get_or_init(|| std::env::var("OJAS_BRANCH_FENCE").map(|v| v.split(',').map(str::to_string).collect()).unwrap_or_default());
    if !fence.is_empty() {
        let kind = match s {
            Step::Conv { .. } => "conv",
            Step::Joined { .. } => "joined",
            Step::Launch { name, .. } => name,
        };
        if fence.iter().any(|f| f == kind) {
            return None;
        }
    }
    Some(match s {
        Step::Conv { x, y, slices, .. } => vec![(x.0, lanes(x.1, slices[0]), false), (y.0, lanes(y.1, slices[1]), true)],
        Step::Launch { name, bufs, .. } => {
            let modes = written(name).filter(|m| m.len() == bufs.len())?;
            bufs.iter().zip(modes).map(|(&(b, _), &write)| (b, None, write)).collect()
        }
        Step::Joined { bufs, .. } => bufs.iter().enumerate().map(|(i, &(b, _))| (b, None, i + 1 == bufs.len())).collect(),
    })
}

/// Per step, the earlier steps it has to wait for, directly or through others, as a set of
/// bits: what the order of the steps means for their buffers, before any buffer is shared.
fn ancestors<G: GpuDev>(steps: &[Step<G>], sizes: &[usize]) -> Vec<Vec<u64>> {
    // every buffer at an address of its own
    let regions: Vec<Option<Vec<Region>>> = steps
        .iter()
        .map(|s| {
            touched(s).map(|t| {
                t.into_iter()
                    .map(|(b, lanes, write)| {
                        let start = (b as u64) << 40;
                        Region { start, end: start + sizes[b] as u64 * 2, lanes, write }
                    })
                    .collect()
            })
        })
        .collect();
    let words = steps.len().div_ceil(64);
    let mut out: Vec<Vec<u64>> = Vec::with_capacity(steps.len());
    for i in 0..steps.len() {
        let mut set = vec![0u64; words];
        for j in (0..i).rev() {
            let waits = match (&regions[i], &regions[j]) {
                (Some(a), Some(b)) => conflict(a, b),
                _ => true,
            };
            if waits && set[j / 64] >> (j % 64) & 1 == 0 {
                set[j / 64] |= 1 << (j % 64);
                set.iter_mut().zip(&out[j]).for_each(|(s, a)| *s |= a);
            }
        }
        out.push(set);
    }
    out
}

/// Device memory shared by executors that never run at the same time — the
/// stages and batch buckets of one pipeline, where every call syncs before
/// the next. Sized to its largest member and allocated on first use, so all
/// members must be planned before any of them runs. Members re-zero the pad
/// cells of their spatial buffers when another member ran in between.
pub struct ArenaOf<G: GpuDev> {
    need: AtomicUsize,
    buf: OnceLock<G::Buf>,
    owner: AtomicU64,
}

#[cfg(feature = "cuda")]
pub type Arena = ArenaOf<ojas_cuda::CudaGpu>;

impl<G: GpuDev> ArenaOf<G> {
    pub fn new() -> Arc<Self> {
        Arc::new(ArenaOf { need: AtomicUsize::new(0), buf: OnceLock::new(), owner: AtomicU64::new(0) })
    }

    /// Bytes the arena holds (or will, once allocated).
    pub fn bytes(&self) -> usize {
        self.buf.get().map_or(self.need.load(Ordering::Relaxed), |b| G::buf_len(b))
    }

    fn reserve(&self, bytes: usize) -> Result<()> {
        let prev = self.need.fetch_max(bytes, Ordering::Relaxed);
        if let Some(b) = self.buf.get() {
            ensure!(G::buf_len(b) >= bytes.max(prev), "arena already allocated ({} B); plan every member before running any",
                    G::buf_len(b));
        }
        Ok(())
    }

    fn get(&self, g: &G) -> Result<&G::Buf> {
        if self.buf.get().is_none() {
            let b = g.alloc_bytes(self.need.load(Ordering::Relaxed))?;
            let _ = self.buf.set(b);
        }
        Ok(self.buf.get().unwrap())
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub struct GpuExecutor<G: GpuDev> {
    gpu: G,
    bufs: Vec<G::Buf>,
    /// per buffer: byte offset into the arena (None: its own allocation in `bufs`)
    arena_off: Vec<Option<u64>>,
    arena: Option<Arc<ArenaOf<G>>>,
    /// arena buffers whose pad cells must be re-zeroed after another member ran
    /// pad-zeroing table for the arena buffers: (table, buffers, blocks per
    /// buffer: one warp per contiguous border run)
    pad_tab: Option<(G::Buf, u32, u32)>,
    arena_need: usize,
    /// per buffer: its length in f16 elements
    sizes: Vec<usize>,
    id: u64,
    tuned: bool,
    /// Convs still to be specialised, because no tuning run will do it: before the first
    /// forward that follows.
    specialize_due: bool,
    steps: Vec<Step<G>>,
    /// flat f16 staging buffer for the (single) graph input, NCHW
    input_stage: usize,
    input_numel: usize,
    /// the padded-NHWC input the graph actually reads (step 0 fills it from
    /// the staging buffer; device-side preprocessing writes it directly)
    input_buf: usize,
    input_storage: Storage,
    batch: usize,
    outputs: Vec<(usize, usize)>, // (buffer, numel)
    output_shapes: Vec<Vec<usize>>,
    /// concat inputs that still needed a copy (placement conflicts)
    pub concat_copies: usize,
    /// when true, `forward` syncs after every step and records per-kind time
    pub profile: bool,
    pub op_times: HashMap<&'static str, (f64, usize)>,
    /// per step: the IR op kind it came from
    origin: Vec<String>,
    /// the forward recorded once (CUDA Graphs), per first step, replayed with
    /// one launch; `OJAS_CUDA_GRAPHS=0` turns it off
    graphs: HashMap<usize, G::Graph>,
}

/// The cnn_act_f code of a unary op.
fn unary_code(u: UnaryOp) -> Result<usize> {
    Ok(match u {
        UnaryOp::Silu => 1,
        UnaryOp::Sigmoid => 2,
        UnaryOp::Relu => 3,
        UnaryOp::Tanh => 4,
        UnaryOp::Sqrt => 5,
        UnaryOp::Erf => 6,
        UnaryOp::GeluErf => 7,
        UnaryOp::HardSigmoid => 8,
        UnaryOp::HardSwish => 9,
        UnaryOp::Neg => 10,
        UnaryOp::Exp => 11,
        UnaryOp::Log => 12,
        UnaryOp::GeluTanh => 14,
    })
}

fn grid1(n: usize) -> [u32; 3] {
    [(n as u32).div_ceil(256), 1, 1]
}

/// Zero-copy concat placement. Walks the graph backwards (outer concats
/// first) and assigns each channel-concat input the slot it will occupy in
/// the concat's buffer, so its producer writes there directly. A split whose
/// parts appear in the concat consecutively and in order is placed as a
/// whole; its parts then land in their slots as views. Returns
/// tensor -> (root tensor that owns the buffer, channel offset).
fn plan_placement(g: &Graph) -> HashMap<TensorId, (TensorId, usize)> {
    let mut producer: HashMap<TensorId, usize> = HashMap::new();
    for (i, n) in g.nodes.iter().enumerate() {
        for &o in &n.outputs {
            producer.insert(o, i);
        }
    }
    let spatial_4d = |t: TensorId| g.shape(t).len() == 4 && !g.is_weight(t) && !g.inputs.contains(&t);
    let writes_storage = |t: TensorId| -> bool {
        match producer.get(&t).map(|&i| &g.nodes[i].op) {
            // a scale and shift of a convolution's output either rides in the conv's epilogue (which
            // then writes the shifted tensor) or runs on spatial storage with the slot's strides
            Some(Op::Conv { .. } | Op::MaxPool { .. } | Op::AvgPool { .. } | Op::ResizeNearest { .. } | Op::ScaleShift { .. }) => true,
            Some(Op::Concat { axis }) => *axis == 1,
            Some(Op::Binary(BinaryOp::Add)) => {
                let n = &g.nodes[producer[&t]];
                n.inputs.iter().all(|&i| g.shape(i) == g.shape(t) && !g.is_weight(i))
            }
            _ => false,
        }
    };
    let mut place: HashMap<TensorId, (TensorId, usize)> = HashMap::new();
    for node in g.nodes.iter().rev() {
        let Op::Concat { axis: 1 } = node.op else { continue };
        let y = node.outputs[0];
        if !spatial_4d(y) {
            continue;
        }
        let (root, base) = place.get(&y).copied().unwrap_or((y, 0));
        let mut run = 0;
        let mut k = 0;
        while k < node.inputs.len() {
            let x = node.inputs[k];
            let c = g.shape(x)[1];
            // a split feeding its parts in order: place the split input whole
            if let Some(&pi) = producer.get(&x) {
                if let Op::Split { axis: 1, parts } = &g.nodes[pi].op {
                    let s = g.nodes[pi].inputs[0];
                    let outs = &g.nodes[pi].outputs;
                    let first = outs.iter().position(|&o| o == x).unwrap();
                    let fits = first == 0
                        && outs.len() <= node.inputs.len() - k
                        && outs.iter().enumerate().all(|(j, &o)| node.inputs[k + j] == o);
                    if fits && spatial_4d(s) && !place.contains_key(&s) && writes_storage(s) {
                        place.insert(s, (root, base + run));
                        run += parts.iter().sum::<usize>();
                        k += outs.len();
                        continue;
                    }
                }
            }
            if spatial_4d(x) && !place.contains_key(&x) && writes_storage(x) {
                place.insert(x, (root, base + run));
            }
            run += c;
            k += 1;
        }
    }
    place
}

/// What a planned buffer holds, for liveness-based reuse: spatial buffers
/// are shared only between identical storage geometries (their zero borders
/// are never written, so they stay valid), flat ones by size.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    Persistent,
    Flat,
    Spatial { hp: usize, wp: usize, cs: usize, n: usize, pad: usize, h: usize, w: usize, c: usize },
}

struct Planner<'a, G: GpuDev> {
    g: &'a Graph,
    gpu: &'a G,
    sizes: Vec<usize>, // buffer element counts (f16)
    kinds: Vec<Kind>,
    steps: Vec<Step<G>>,
    placed: HashMap<TensorId, Placed>,
    place: HashMap<TensorId, (TensorId, usize)>,
    /// root tensor -> its buffer (allocated on first use)
    roots: HashMap<TensorId, usize>,
    /// cached layout conversions: (tensor, want_flat) -> placement
    converted: HashMap<(TensorId, bool), Placed>,
    weights: HashMap<TensorId, usize>,
    uploads: Vec<(usize, Vec<f32>)>, // buffer, contents (f16 on upload)
    concat_copies: usize,
    /// nodes already done inside an earlier step (a conv's fused epilogue)
    fused: std::collections::HashSet<usize>,
    /// fused attentions, by the node (the last cut) whose step runs them
    attention: HashMap<usize, attention::Attention>,
    deforms: HashMap<usize, deform::Deform>,
    /// first gather node -> second one that ranks the same scores
    gather_pairs: HashMap<usize, usize>,
    /// fused instance normalisations, likewise by their last node
    norms: HashMap<usize, instnorm::InstanceNorm>,
    /// zero border of every spatial buffer: the largest conv pad in the graph (≥ 1),
    /// so a 7×7 head reads the same padded layout as the 3×3 stem
    pad: usize,
    /// convolutions on int8 (`OJAS_INT8`), if asked for
    int8: Option<Int8>,
    /// per buffer, its int8 copy (what int8 convs read; same layout, a byte a value)
    shadows: HashMap<usize, std::sync::Arc<G::Buf>>,
    /// The scale the shared int8 copy of a buffer is quantised by; a reader with another scale gets its own copy
    shadow_scale: HashMap<usize, f32>,
    /// per buffer, the conv steps that write it and can also write its int8 copy: (step, channel offset, channels)
    q8_writers: HashMap<usize, Vec<(usize, usize, usize)>>,
    /// (node, tensor) pairs where an int8 conv reads the tensor from int8 copies alone
    q8_fed: std::collections::HashSet<(usize, TensorId)>,
    /// the int8 convs' steps and the tensors they write
    q8_written: Vec<(usize, TensorId)>,
}

/// Which convolutions run on int8 values, and by what scales: chosen at run time, never forced.
/// `OJAS_INT8=1` turns it on; `OJAS_INT8_SCALES=file` has lines `tensor-name scale` (the value one
/// int8 step stands for; calibrated by `tools/calibrate_int8.py`); a conv whose input has no scale
/// stays on f16. `OJAS_INT8_ONLY=file` / `OJAS_INT8_SKIP=file` list conv output tensor names to
/// allow / to leave out, and `OJAS_INT8_MAX=n` takes the first n allowed convs (for bisecting).
struct Int8 {
    scales: HashMap<String, f32>,
    only: Option<std::collections::HashSet<String>>,
    skip: std::collections::HashSet<String>,
    max: usize,
    taken: usize,
}

impl Int8 {
    fn from_env() -> Result<Option<Self>> {
        if std::env::var("OJAS_INT8").map_or(true, |v| v != "1") {
            return Ok(None);
        }
        let lines = |var: &str| -> Result<Option<Vec<String>>> {
            match std::env::var_os(var).filter(|p| !p.is_empty()) {
                None => Ok(None),
                Some(p) => Ok(Some(std::fs::read_to_string(&p).with_context(|| format!("{var}: {p:?}"))?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect())),
            }
        };
        let mut scales = HashMap::new();
        for l in lines("OJAS_INT8_SCALES")?.context("OJAS_INT8=1 needs OJAS_INT8_SCALES=file")? {
            if let Some((name, v)) = l.rsplit_once(' ') {
                if let Ok(v) = v.parse::<f32>() {
                    scales.insert(name.trim().to_string(), v);
                }
            }
        }
        Ok(Some(Int8 {
            scales,
            only: lines("OJAS_INT8_ONLY")?.map(|v| v.into_iter().collect()),
            skip: lines("OJAS_INT8_SKIP")?.unwrap_or_default().into_iter().collect(),
            max: std::env::var("OJAS_INT8_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            taken: 0,
        }))
    }
}

impl<'a, G: GpuDev> Planner<'a, G> {
    /// The tensor whose scale `t` is quantised by: the concat output it is a slice of, else itself
    /// (the parts of a concat share its range, so one conv's output copy serves every reader).
    fn q8_root(&self, t: TensorId) -> TensorId {
        self.place.get(&t).map_or(t, |p| p.0)
    }

    /// Turn the conv just planned (`plan`, reading `x` placed at `xp` / `st`, writing `y`) into an
    /// int8 conv if asked for and possible. True: it runs on int8; the caller records it as a writer.
    fn try_q8(&mut self, node_at: usize, plan: &mut G::Conv, x: TensorId, y: TensorId, xp: &Placed, st: &Storage, wt: &[f32], bias: Option<&[f32]>) -> Result<bool> {
        let Some(cfg) = &self.int8 else { return Ok(false) };
        let (xname, yname) = (&self.g.tensors[self.q8_root(x)].name, &self.g.tensors[y].name);
        if std::env::var_os("OJAS_INT8_LIST").is_some() {
            // the convs the engine would run on int8 (a model's fake-quantisation sites), whatever scales exist
            if plan.enable_q8(&self.gpu, wt, bias, 1.0)? {
                eprintln!("int8-eligible {yname} <- input {xname}");
            }
            return Ok(false);
        }
        let Some(&sx) = cfg.scales.get(xname) else { return Ok(false) };
        if cfg.skip.contains(yname) || cfg.only.as_ref().is_some_and(|o| !o.contains(yname)) || cfg.taken >= cfg.max {
            return Ok(false);
        }
        // narrow convs run faster on the f16 kernels (an int8 tile of 128 outputs wastes most of its work)
        let min_c: usize = std::env::var("OJAS_INT8_MIN_C").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        if st.c < min_c || self.g.shape(y)[1] < min_c {
            return Ok(false);
        }
        // 16-byte copies of whole chunks: the channel slice starts on one
        if xp.off % 16 != 0 || !sx.is_finite() || sx <= 0.0 {
            return Ok(false);
        }
        if !plan.enable_q8(&self.gpu, wt, bias, sx)? {
            return Ok(false);
        }
        // one int8 copy per buffer holds one scale: a reader with a different scale (a concat part read on its
        // own and as a part of the concat) quantises into a copy of its own, nothing chains into it
        let shared = match self.shadow_scale.get(&xp.buf) {
            Some(&s0) => (s0 - sx).abs() <= 1e-6 * s0.abs(),
            None => {
                self.shadow_scale.insert(xp.buf, sx);
                true
            }
        };
        if !shared {
            let Some(private) = self.gpu.shadow(self.sizes[xp.buf])? else { return Ok(false) };
            plan.q8_input(private, true, xp.off as u64);
            if std::env::var_os("OJAS_INT8_LOG").is_some() {
                eprintln!("int8-conv {} (own input copy, scale {})", self.g.tensors[y].name, sx);
            }
            if let Some(c) = &mut self.int8 {
                c.taken += 1;
            }
            return Ok(true);
        }
        let Some(shadow) = (match self.shadows.get(&xp.buf) {
            Some(s) => Some(s.clone()),
            None => {
                let s = self.gpu.shadow(self.sizes[xp.buf])?;
                if let Some(s) = &s {
                    self.shadows.insert(xp.buf, s.clone());
                }
                s
            }
        }) else { return Ok(false) };
        // the writers of this buffer that overlap the channels read: if together they cover them,
        // they fill the copy and this conv need not
        let (lo, hi) = (xp.off, xp.off + st.c);
        let mut over: Vec<(usize, usize, usize)> = self.q8_writers.get(&xp.buf).map(|w| w.iter().copied().filter(|&(_, o, c)| o < hi && o + c > lo).collect()).unwrap_or_default();
        over.sort_by_key(|w| w.1);
        let mut reach = lo;
        for &(_, o, c) in &over {
            if o <= reach {
                reach = reach.max(o + c);
            }
        }
        let covered = reach >= hi && std::env::var_os("OJAS_INT8_NOCHAIN").is_none();
        plan.q8_input(shadow.clone(), !covered, xp.off as u64);
        if covered {
            self.q8_fed.insert((node_at, x));
            let scale = sx;
            for (i, o, c) in over {
                if std::env::var_os("OJAS_INT8_LOG").is_some() {
                    eprintln!("  chain: reader {} <- writer step {} at channel {} ({} ch) scale {}", self.g.tensors[y].name, i, o, c, scale);
                }
                if std::env::var("OJAS_INT8_NOCHAIN_STEP").ok().and_then(|v| v.parse::<usize>().ok()) == Some(i) {
                    continue;
                }
                if let Step::Conv { plan, .. } = &mut self.steps[i] {
                    plan.q8_output(shadow.clone(), scale, o as u64);
                }
            }
        }
        if std::env::var_os("OJAS_INT8_LOG").is_some() {
            eprintln!("int8-conv {}", self.g.tensors[y].name);
        }
        if let Some(c) = &mut self.int8 {
            c.taken += 1;
        }
        Ok(true)
    }

    fn alloc(&mut self, numel: usize) -> usize {
        self.alloc_kind(numel, Kind::Flat)
    }

    fn alloc_kind(&mut self, numel: usize, kind: Kind) -> usize {
        self.sizes.push(numel.max(1));
        self.kinds.push(kind);
        self.sizes.len() - 1
    }

    fn alloc_spatial(&mut self, st: &Storage, n: usize) -> usize {
        self.alloc_kind(n * st.img(), Kind::Spatial { hp: st.hp(), wp: st.wp(), cs: st.cs, n, pad: st.pad, h: st.h, w: st.w, c: st.c })
    }

    fn launch(&mut self, name: &'static str, bufs: Vec<(usize, u64)>, consts: Vec<usize>, n: usize) {
        self.steps.push(Step::Launch { name, bufs, consts: consts.into_iter().map(|c| c as u32).collect(), grid: grid1(n) });
    }

    fn batch(&self, t: TensorId) -> usize {
        self.g.shape(t)[0]
    }

    fn dense_storage(&self, t: TensorId) -> Storage {
        let s = self.g.shape(t);
        Storage { c: s[1], cs: s[1], h: s[2], w: s[3], pad: self.pad, spare: SPARE }
    }

    /// Weight tensor as a flat f16 buffer (uploaded once).
    fn weight(&mut self, t: TensorId) -> usize {
        if let Some(&b) = self.weights.get(&t) {
            return b;
        }
        let data = self.g.weight(t).expect("weight").to_vec();
        let b = self.alloc_kind(data.len(), Kind::Persistent);
        self.uploads.push((b, data));
        self.weights.insert(t, b);
        b
    }

    fn get(&self, t: TensorId) -> Result<Placed> {
        self.placed.get(&t).copied().with_context(|| format!("tensor {} not produced", self.g.tensors[t].name))
    }

    /// `t` contiguous (row-major, logical shape): (buffer, byte offset 0).
    fn flat(&mut self, t: TensorId) -> Result<(usize, u64)> {
        if self.g.is_weight(t) {
            return Ok((self.weight(t), 0));
        }
        let p = self.get(t)?;
        match p.layout {
            Layout::Flat => Ok(p.at()),
            Layout::Spatial(st) => {
                if let Some(c) = self.converted.get(&(t, true)) {
                    return Ok(c.at());
                }
                let numel = self.batch(t) * st.c * st.h * st.w;
                let b = self.alloc(numel);
                self.launch("cnn_nhwc_to_nchw_f16", vec![p.at(), (b, 0)],
                            vec![numel, st.c, st.h, st.w, st.pad, st.wp(), st.img(), st.cs], numel);
                let c = Placed { buf: b, off: 0, layout: Layout::Flat };
                self.converted.insert((t, true), c);
                Ok(c.at())
            }
        }
    }

    /// `t` as a padded NHWC image (converting a contiguous 4-D tensor if needed).
    fn spatial(&mut self, t: TensorId) -> Result<(Placed, Storage)> {
        let p = self.get(t)?;
        match p.layout {
            Layout::Spatial(st) => Ok((p, st)),
            Layout::Flat => {
                ensure!(self.g.shape(t).len() == 4, "tensor {} is not 4-D", self.g.tensors[t].name);
                if let Some(c) = self.converted.get(&(t, false)).copied() {
                    let Layout::Spatial(st) = c.layout else { unreachable!() };
                    return Ok((c, st));
                }
                let st = self.dense_storage(t);
                let b = self.alloc_spatial(&st, self.batch(t));
                let numel = self.batch(t) * st.c * st.h * st.w;
                self.launch("cnn_nchw_to_nhwc_f16", vec![p.at(), (b, 0)],
                            vec![numel, st.c, st.h, st.w, st.pad, st.wp(), st.img(), st.cs], numel);
                let c = Placed { buf: b, off: 0, layout: Layout::Spatial(st) };
                self.converted.insert((t, false), c);
                Ok((c, st))
            }
        }
    }

    /// Spatial `t` with its channels packed per pixel (copies a channel slice
    /// into its own buffer when the consumer cannot read strided channels).
    fn spatial_dense(&mut self, t: TensorId) -> Result<(Placed, Storage)> {
        let (p, st) = self.spatial(t)?;
        if st.cs == st.c {
            return Ok((p, st));
        }
        let d = self.dense_storage(t);
        let b = self.alloc_spatial(&d, self.batch(t));
        let n = self.batch(t) * st.hp() * st.wp() * st.c;
        self.launch("cnn_axis_copy_f16", vec![(p.buf, 0), (b, 0)], vec![n, st.c, 1, st.cs, p.off, st.c, 0], n);
        Ok((Placed { buf: b, off: 0, layout: Layout::Spatial(d) }, d))
    }

    fn is_spatial(&self, t: TensorId) -> bool {
        matches!(self.placed.get(&t), Some(Placed { layout: Layout::Spatial(_), .. }))
    }

    fn root_buf(&mut self, root: TensorId) -> usize {
        if let Some(&b) = self.roots.get(&root) {
            return b;
        }
        let st = self.dense_storage(root);
        let b = self.alloc_spatial(&st, self.batch(root));
        self.roots.insert(root, b);
        b
    }

    /// Output storage for spatial `t`: its concat slot if placed, else its own.
    fn new_spatial(&mut self, t: TensorId) -> (Placed, Storage) {
        let (root, off) = self.place.get(&t).copied().unwrap_or((t, 0));
        let buf = self.root_buf(root);
        let mut st = self.dense_storage(t);
        st.cs = self.g.shape(root)[1];
        let p = Placed { buf, off, layout: Layout::Spatial(st) };
        self.placed.insert(t, p);
        (p, st)
    }

    fn new_flat(&mut self, t: TensorId) -> (usize, u64) {
        let b = self.alloc(self.g.tensors[t].numel());
        self.placed.insert(t, Placed { buf: b, off: 0, layout: Layout::Flat });
        (b, 0)
    }

    /// The one node that reads `y` (not a graph output), for fusing it into
    /// the step that writes `y`.
    fn sole_reader(&self, step: usize, y: TensorId) -> Option<(usize, &'a Node)> {
        let g = self.g;
        if g.outputs.contains(&y) {
            return None;
        }
        let mut users = g.nodes.iter().enumerate().skip(step + 1).filter(|(_, n)| n.inputs.contains(&y));
        let first = users.next()?;
        users.next().is_none().then_some(first)
    }

    /// The positive-scale ScaleShift that is the only reader of `y` (HGNetv2's
    /// LearnableAffineBlock after Conv+ReLU): (node, scale, shift, its output).
    fn affine_after(&self, step: usize, y: TensorId) -> Option<(usize, f32, f32, TensorId)> {
        match self.sole_reader(step, y)? {
            (i, Node { op: Op::ScaleShift { scale, shift }, outputs, .. }) if *scale > 0.0 => Some((i, *scale, *shift, outputs[0])),
            _ => None,
        }
    }

    /// A padding of zeros below and to the right that only a max pool reads (HGNetv2's stem)
    /// is already there: spatial storage keeps a border of zeros. The pool runs on the
    /// unpadded image with its window reaching into the border, in place of leaving the
    /// spatial layout, padding, and coming back. `OJAS_FUSE_PADPOOL=0` turns it off.
    fn pool_over_border(&mut self, step: usize, pads: &[usize], value: f32) -> Result<bool> {
        let g = self.g;
        let (x, y) = (g.nodes[step].inputs[0], g.nodes[step].outputs[0]);
        if value != 0.0 || pads.len() != 4 || pads[0] != 0 || pads[1] != 0 || g.shape(x).len() != 4 || !self.is_spatial(x)
            || std::env::var("OJAS_FUSE_PADPOOL").is_ok_and(|v| v == "0")
        {
            return Ok(false);
        }
        let Some((i, Node { op: Op::MaxPool { kernel, strides, pads: own, .. }, outputs, .. })) = self.sole_reader(step, y) else { return Ok(false) };
        let (xp, st) = self.spatial(x)?;
        if pads[2] > st.pad || pads[3] > st.pad || own.iter().any(|&p| p != 0) {
            return Ok(false);
        }
        let (kernel, strides, out) = (*kernel, *strides, outputs[0]);
        let (yp, ost) = self.new_spatial(out);
        let total = self.batch(out) * ost.c * ost.h * ost.w;
        let consts = vec![total, st.c, st.h + pads[2], st.w + pads[3], st.pad, st.wp(), st.img(), ost.h, ost.w, ost.pad, ost.wp(), ost.img(),
                          kernel[0], kernel[1], strides[0], strides[1], 0, 0, st.cs, ost.cs];
        self.launch("cnn_maxpool_nhwc_f16", vec![xp.at(), yp.at()], consts, total);
        self.fused.insert(i);
        Ok(true)
    }

    fn fused_norm(&mut self, a: instnorm::InstanceNorm) -> Result<()> {
        let (xp, st) = self.spatial(a.x)?;
        let (scale, bias) = (self.weight(a.scale), self.weight(a.bias));
        let (yp, ost) = self.new_spatial(a.out);
        let (n, c, pixels) = (self.batch(a.out), st.c, st.h * st.w);
        ensure!(c % 16 == 0 && st.cs % 8 == 0 && ost.cs % 8 == 0 && xp.off % 8 == 0 && yp.off % 8 == 0, "instance norm: channels or offsets not 16-byte aligned ({st:?})");
        let (groups, tiles) = (c / 16, pixels.div_ceil(256));
        // sizes are in half-precision elements: a (sum, squares) pair is 4, a fold entry 8
        let sums = self.alloc(n * groups * tiles * 16 * 4);
        let fold = self.alloc(n * groups * 16 * 8);
        let u = |v: &[usize]| v.iter().map(|&v| v as u32).collect::<Vec<_>>();
        self.steps.push(Step::Launch { name: "cnn_instnorm_sums_f16", bufs: vec![xp.at(), (sums, 0)], consts: u(&[st.h, st.w, st.pad, st.wp(), st.img(), st.cs, groups]), grid: [tiles as u32, (n * groups) as u32, 1] });
        let count = n * groups * 16;
        let mut consts = u(&[count, tiles, groups, c, pixels]);
        consts.push(a.eps.to_bits());
        self.steps.push(Step::Launch { name: "cnn_instnorm_fold_f16", bufs: vec![(sums, 0), (scale, 0), (bias, 0), (fold, 0)], consts, grid: grid1(count) });
        let n8 = n * pixels * c / 8;
        self.launch("cnn_instnorm_apply_f16", vec![xp.at(), (fold, 0), yp.at()], u(&[n8, st.h, st.w, st.pad, st.wp(), st.img(), st.cs, ost.pad, ost.wp(), ost.img(), ost.cs, c, groups]).into_iter().map(|v| v as usize).collect(), n8);
        Ok(())
    }

    fn fused_deform(&mut self, d: deform::Deform) -> Result<()> {
        let (v, grid, w) = (self.flat(d.value)?, self.flat(d.grid)?, self.flat(d.weights)?);
        let out = self.new_flat(d.out);
        let n = d.batch * d.heads * d.queries * d.dim;
        let mut consts: Vec<u32> = [n, d.heads, d.dim, d.queries, d.tokens].iter().map(|&v| v as u32).collect();
        for l in 0..deform::MAX_LEVELS {
            consts.extend(d.levels.get(l).copied().unwrap_or([0; 3]).map(|v| v as u32));
        }
        self.steps.push(Step::Launch { name: deform::KERNEL, bufs: vec![v, grid, w, out], consts, grid: grid1(n) });
        Ok(())
    }

    /// Two gathers of the rows picked by the same scores in one launch (falls back to two).
    fn shared_gather(&mut self, first: usize, second: usize) -> Result<()> {
        let g = self.g;
        let (a, b) = (&g.nodes[first], &g.nodes[second]);
        let Op::TopKGather { k } = a.op else { unreachable!() };
        let (scores, d, d2) = (a.inputs[0], a.inputs[1], b.inputs[1]);
        let (ds, ds2) = (g.shape(d).to_vec(), g.shape(d2).to_vec());
        let (sb, db, db2) = (self.flat(scores)?, self.flat(d)?, self.flat(d2)?);
        let ok = k <= ds[1] && sb.1 % 2 == 0 && db.1 % 16 == 0 && db2.1 % 16 == 0 && k <= 512;
        if !ok {
            self.node(first)?;
            return self.node(second);
        }
        let y = self.new_flat(a.outputs[0]);
        let y2 = self.new_flat(b.outputs[0]);
        self.launch("cnn_topk_gather2_f16", vec![sb, db, y, db2, y2], vec![ds[1], ds[2], k, ds2[2]], ds[0] * 256);
        Ok(())
    }

    fn fused_attention(&mut self, a: attention::Attention) -> Result<()> {
        let (q, k, v) = (self.flat(a.q)?, self.flat(a.k)?, self.flat(a.v)?);
        let out = self.new_flat(a.out);
        ensure!([q.1, k.1, v.1].iter().all(|o| o % 16 == 0), "attention: operands not 16-byte aligned");
        self.steps.push(Step::Launch {
            name: a.kernel,
            bufs: vec![q, k, v, out],
            consts: vec![a.seq as u32, a.rows as u32, a.heads as u32, a.scale.to_bits()],
            grid: [a.rows.div_ceil(128) as u32, a.heads as u32, a.batch as u32],
        });
        Ok(())
    }

    fn node(&mut self, step: usize) -> Result<()> {
        let g = self.g;
        let node = &g.nodes[step];
        match &node.op {
            Op::Conv { group, strides, pads, dilations, act } => {
                let (x, w, y) = (node.inputs[0], node.inputs[1], node.outputs[0]);
                let (xs, ws) = (g.shape(x).to_vec(), g.shape(w).to_vec());
                ensure!(dilations == &[1, 1], "conv: dilation unsupported");
                let act_code: u32 = match act {
                    None => 0,
                    Some(UnaryOp::Silu) => 1,
                    Some(UnaryOp::Sigmoid) => 2,
                    Some(UnaryOp::Relu) => 3,
                    Some(UnaryOp::HardSigmoid) => 8,
                    Some(UnaryOp::HardSwish) => 9,
                    Some(u) => bail!("conv: fused activation {u:?} not on CUDA yet"),
                };
                let bias = node.inputs.get(2).map(|&b| g.weight(b).expect("bias weight").to_vec());
                let n = xs[0];
                let (kh, kw) = (ws[2], ws[3]);
                let (sh, sw) = (strides[0], strides[1]);
                let depthwise = *group == xs[1] && ws[0] == xs[1] && ws[1] == 1 && *group > 1;
                if !depthwise {
                    ensure!(pads.iter().all(|&p| p <= self.pad), "conv: pads {pads:?} exceed the storage border {}", self.pad);
                }
                if !depthwise && *group == 1 && kh == 1 && kw == 1 && xs[2] == 1 && xs[3] == 1 && xs[1] % 16 != 0 {
                    // a 1×1 conv on a 1×1 map is one GEMV per image (a channel gate's FC); the
                    // tensor-core tiles need kw·cin % 16 == 0, so it runs on the plain matmul
                    // kernel instead: y[n, cout] = x[n, cin] · Wᵀ, then bias and activation
                    let (cin, cout) = (xs[1], ws[0]);
                    let wt = g.weight(w).unwrap();
                    let mut wtr = vec![0.0f32; cin * cout];
                    for oc in 0..cout {
                        for ic in 0..cin {
                            wtr[ic * cout + oc] = wt[oc * cin + ic];
                        }
                    }
                    let wb = self.alloc_kind(wtr.len(), Kind::Persistent);
                    self.uploads.push((wb, wtr));
                    // a 1x1 image another conv wrote is read where it lies (rows an image apart), no layout pass
                    let (xb, astride) = if self.is_spatial(x) && (bias.is_some() || act_code != 0) && self.gpu.has_kernel("cnn_matmul_act_f16") && std::env::var("OJAS_GATE_FUSE").map_or(true, |v| v != "0") {
                        let (sp, sst) = self.spatial(x)?;
                        let (b0, o0) = sp.at();
                        ((b0, o0 + 2 * ((sst.pad * sst.wp() + sst.pad) * sst.cs) as u64), sst.img())
                    } else {
                        (self.flat(x)?, cin)
                    };
                    let yb = self.new_flat(y);
                    let total = n * cout;
                    let bb = (bias.is_some() || act_code != 0).then(|| {
                        let b = bias.clone().unwrap_or_else(|| vec![0.0; cout]);
                        let bb = self.alloc_kind(b.len(), Kind::Persistent);
                        self.uploads.push((bb, b));
                        bb
                    });
                    match bb {
                        Some(bb) if std::env::var("OJAS_GATE_FUSE").map_or(true, |v| v != "0") && self.gpu.has_kernel("cnn_matmul_act_f16") => {
                            self.launch("cnn_matmul_act_f16", vec![xb, (wb, 0), (bb, 0), yb], vec![total, cin, cout, act_code as usize, astride], total);
                        }
                        _ => {
                            self.launch("cnn_matmul_f16", vec![xb, (wb, 0), yb], vec![total, n, cin, cout, 0], total);
                            if let Some(bb) = bb {
                                self.launch("cnn_bias_act_f16", vec![yb, (bb, 0)], vec![total, 1, cout, act_code as usize], total);
                            }
                        }
                    }
                    return Ok(());
                }
                if *group == 1 {
                    let cin = xs[1];
                    let (mut xp, mut st) = if cin % 16 == 0 { self.spatial(x)? } else { self.spatial_dense(x)? };
                    // a 1x1 conv and the 3x3 depthwise conv that alone reads it (OSNet's lite 3x3), 64 or 96
                    // channels, in one kernel with the intermediate in shared memory (`OJAS_PWDW=0` off)
                    if kh == 1 && kw == 1 && (sh, sw) == (1, 1) && act_code == 0 && node.inputs.len() == 2 && (cin == 64 || cin == 96)
                        && ws[0] == cin && st.c == cin && st.cs % 8 == 0 && xp.off % 8 == 0
                        && std::env::var("OJAS_PWDW").map_or(true, |v| v != "0") && self.gpu.has_kernel("cnn_pwdw_f16")
                    {
                        if let Some((di, Node { op: Op::Conv { group: dg, strides: ds, pads: dp, dilations: dd, act: dact }, inputs: dins, outputs: douts, .. })) = self.sole_reader(step, y) {
                            let dws = g.shape(dins[1]).to_vec();
                            let dact_code: Option<u32> = match dact { None => Some(0), Some(UnaryOp::Silu) => Some(1), Some(UnaryOp::Sigmoid) => Some(2), Some(UnaryOp::Relu) => Some(3), Some(UnaryOp::HardSigmoid) => Some(8), Some(UnaryOp::HardSwish) => Some(9), _ => None };
                            if dins[0] == y && *dg == cin && dws == [cin, 1, 3, 3] && ds == &[1, 1] && dp == &[1, 1, 1, 1] && dd == &[1, 1] && dact_code.is_some() {
                                let (yp, ost) = self.new_spatial(douts[0]);
                                if ost.cs % 8 == 0 && yp.off % 8 == 0 && st.img() % 8 == 0 && st.pad >= 1 && st.h == xs[2] && st.w == xs[3] {
                                    let wpw = g.weight(w).unwrap().to_vec();
                                    let wdw = g.weight(dins[1]).unwrap().to_vec();
                                    let dbias = dins.get(2).map(|&b| g.weight(b).expect("bias weight").to_vec());
                                    let wb1 = self.alloc_kind(wpw.len(), Kind::Persistent);
                                    self.uploads.push((wb1, wpw));
                                    let wb2 = self.alloc_kind(wdw.len(), Kind::Persistent);
                                    self.uploads.push((wb2, wdw));
                                    let has_b = dbias.is_some();
                                    let bb = match dbias {
                                        Some(b) => { let bb = self.alloc_kind(b.len(), Kind::Persistent); self.uploads.push((bb, b)); bb }
                                        None => wb2,
                                    };
                                    let (oh, ow) = (ost.h, ost.w);
                                    self.fused.insert(di);
                                    // a global average pool of the output, the only other kind of reader besides the gate
                                    // products: each block writes its partial channel sums, a small kernel adds them
                                    let gp = if std::env::var("OJAS_PWDW_POOL").map_or(true, |v| v != "0") && self.gpu.has_kernel("cnn_gpool_fin_f16") {
                                        g.nodes.iter().enumerate().skip(di + 1).find_map(|(j, nd)| match &nd.op {
                                            Op::AvgPool { kernel, pads, .. } if nd.inputs[0] == douts[0] && (kernel[0], kernel[1]) == (oh, ow)
                                                && pads.iter().all(|&p| p == 0) && g.shape(nd.outputs[0])[2..] == [1, 1] => Some((j, nd.outputs[0])),
                                            _ => None,
                                        })
                                    } else { None };
                                    let tiles = ow.div_ceil(8) * oh.div_ceil(8);
                                    let part = match gp { Some(_) => self.alloc(tiles * n * cin * 2), None => wb2 };
                                    self.steps.push(Step::Launch {
                                        name: "cnn_pwdw_f16",
                                        bufs: vec![xp.at(), (wb1, 0), (wb2, 0), (bb, 0), yp.at(), (part, 0)],
                                        consts: [cin, st.h, st.w, st.pad, st.wp(), st.img(), st.cs, oh, ow, ost.pad, ost.wp(), ost.img(), ost.cs, dact_code.unwrap() as usize, has_b as usize, gp.is_some() as usize]
                                            .map(|v| v as u32).to_vec(),
                                        grid: [tiles as u32, n as u32, 1],
                                    });
                                    if let Some((j, gout)) = gp {
                                        let (gyp, gost) = self.new_spatial(gout);
                                        self.fused.insert(j);
                                        self.steps.push(Step::Launch {
                                            name: "cnn_gpool_fin_f16",
                                            bufs: vec![(part, 0), gyp.at()],
                                            consts: [cin, oh * ow, n, tiles, gost.pad, gost.wp(), gost.img(), gost.cs].map(|v| v as u32).to_vec(),
                                            grid: grid1(n * cin),
                                        });
                                    }
                                    return Ok(());
                                }
                            }
                        }
                    }
                    // an inner tensor whose channel count is not a multiple of 4 (RGB after a
                    // normalisation, say) feeding a conv: the conv's vector loads need 4-aligned
                    // channel storage (a 16x16 patch-embed over 3 channels reached kw*cin % 16 == 0
                    // yet read misaligned), and a small kernel may not reach 16 at all. Copy it into
                    // storage widened to the next width that works, the extra channels zero and met
                    // by zero weights (the graph input's RGB -> 4 treatment).
                    if st.c == cin && cin % 4 != 0 {
                        // the copy below is pixel for pixel, so the new storage keeps the row pitch: its spare columns are the old ones,
                        // and the width must reach kw*c % 16 == 0 within them (a 14x14 patch over 3 channels would need 2)
                        let ok = |c: usize| c % 4 == 0 && ConvGeom { cin: c, h: xs[2], w: xs[3], cout: ws[0], kh, kw, sh, sw, pads: *pads }.spare_cols() <= st.spare
                            && ConvGeom { cin: c, h: xs[2], w: xs[3], cout: ws[0], kh, kw, sh, sw, pads: *pads }.kw_eff().is_some();
                        let cw = (cin + 1..=cin + 16).find(|&c| ok(c)).with_context(|| format!("conv: no channel width >= {cin} reaches kw*cin % 16 == 0"))?;
                        let spare = ConvGeom { cin: cw, h: xs[2], w: xs[3], cout: ws[0], kh, kw, sh, sw, pads: *pads }.spare_cols().max(st.spare);
                        let d = Storage { c: cw, cs: cw, spare, ..st };
                        let b = self.alloc_spatial(&d, n);
                        let pixels = n * st.hp() * st.wp();
                        self.launch("cnn_axis_copy_f16", vec![(xp.buf, 0), (b, 0)], vec![pixels * cin, cin, 1, st.cs, xp.off as usize, cw, 0], pixels * cin);
                        xp = Placed { buf: b, off: 0, layout: Layout::Spatial(d) };
                        st = d;
                    }
                    let mut wt = g.weight(w).unwrap().to_vec();
                    // Conv+ReLU then s·x+t (s > 0) in one conv: s·relu(z)+t = max(s·z + t, t),
                    // s folded into the weights and bias, t after the bias as the floor
                    let (mut y, mut act_code, mut bias) = (y, act_code, bias);
                    if act_code == 3 && G::CONV_FLOOR {
                        if let Some((i, sc, t, z)) = self.affine_after(step, y) {
                            let cout = ws[0];
                            wt.iter_mut().for_each(|v| *v *= sc);
                            let mut b: Vec<f32> = bias.unwrap_or_else(|| vec![0.0; cout]).iter().map(|v| v * sc + t).collect();
                            b.extend(std::iter::repeat_n(t, cout));
                            (y, act_code, bias) = (z, 13, Some(b));
                            self.fused.insert(i);
                        }
                    }
                    let (yp, ost) = self.new_spatial(y);
                    // a long patch on few output pixels: split the patch among a block's threads
                    let terms = kh * kw * cin;
                    if st.c == cin && kh * kw > 1 && terms >= DEEP_CONV_TERMS && act_code < 13
                        && (n * ost.h * ost.w <= DEEP_CONV_PIXELS
                            || (n * ost.h * ost.w <= DEEP_MMA_PIXELS && cin % 16 == 0 && st.cs % 2 == 0 && ws[0] <= 32
                                && std::env::var("OJAS_DEEP_MMA").map_or(true, |v| v != "0")))
                        && xp.off % 2 == 0 && std::env::var("OJAS_DEEP_CONV").map_or(true, |v| v != "0")
                        && self.gpu.has_kernel("cnn_conv_deep_f16")
                    {
                        let cout = ws[0];
                        let mut wr = vec![0.0f32; terms * cout];
                        for oc in 0..cout {
                            for ic in 0..cin {
                                for tap in 0..kh * kw {
                                    wr[(tap * cin + ic) * cout + oc] = wt[(oc * cin + ic) * kh * kw + tap];
                                }
                            }
                        }
                        let wb = self.alloc_kind(wr.len(), Kind::Persistent);
                        self.uploads.push((wb, wr));
                        let has_bias = bias.is_some();
                        let bb = match bias {
                            Some(b) => {
                                let bb = self.alloc_kind(b.len(), Kind::Persistent);
                                self.uploads.push((bb, b));
                                bb
                            }
                            None => wb,
                        };
                        let npix = n * ost.h * ost.w;
                        // on the tensor cores, one warp to a tap (`OJAS_DEEP_MMA=0`: the scalar kernels)
                        if cin % 16 == 0 && st.cs % 2 == 0 && cout <= 32 && std::env::var("OJAS_DEEP_MMA").map_or(true, |v| v != "0")
                            && self.gpu.has_kernel("cnn_conv_deepmma_f16") && self.gpu.has_kernel("cnn_conv_deepmma_fin_f16")
                        {
                            let taps = kh * kw;
                            let pb = self.alloc(taps * npix * 32 * 2);
                            let c1: Vec<u32> = [cin, st.h, st.w, st.pad, st.wp(), st.img(), st.cs, cout, ost.h, ost.w, kh, kw, sh, sw, pads[0], pads[1], npix]
                                .map(|v| v as u32).to_vec();
                            self.steps.push(Step::Launch {
                                name: "cnn_conv_deepmma_f16",
                                bufs: vec![xp.at(), (wb, 0), (pb, 0)],
                                consts: c1,
                                grid: [npix.div_ceil(16) as u32, taps.div_ceil(8) as u32, 1],
                            });
                            let total = npix * cout;
                            let c2: Vec<u32> = [total, cout, taps, npix, ost.h, ost.w, ost.pad, ost.wp(), ost.img(), ost.cs, act_code as usize, has_bias as usize]
                                .map(|v| v as u32).to_vec();
                            self.steps.push(Step::Launch {
                                name: "cnn_conv_deepmma_fin_f16",
                                bufs: vec![(pb, 0), (bb, 0), yp.at()],
                                consts: c2,
                                grid: grid1(total),
                            });
                            return Ok(());
                        }
                        let mut consts: Vec<u32> = [cin, st.h, st.w, st.pad, st.wp(), st.img(), st.cs, cout, ost.h, ost.w, ost.pad, ost.wp(), ost.img(),
                                                    ost.cs, kh, kw, sh, sw, pads[0], pads[1], act_code as usize, has_bias as usize]
                            .map(|v| v as u32)
                            .to_vec();
                        // eight pixels a block share each read of the weights (`OJAS_DEEP8=0`: one)
                        // (only where the blocks still fill the card: 8 pixels a block leave 72 of them at batch 1)
                        let eight = npix.div_ceil(8) * cout.div_ceil(8) >= 192
                            && std::env::var("OJAS_DEEP8").map_or(true, |v| v != "0") && self.gpu.has_kernel("cnn_conv_deep8_f16");
                        if eight {
                            consts.push(npix as u32);
                        }
                        self.steps.push(Step::Launch {
                            name: if eight { "cnn_conv_deep8_f16" } else { "cnn_conv_deep_f16" },
                            bufs: vec![xp.at(), (wb, 0), (bb, 0), yp.at()],
                            consts,
                            grid: [if eight { npix.div_ceil(8) } else { npix } as u32, cout.div_ceil(8) as u32, 1],
                        });
                        return Ok(());
                    }
                    // channel storage may exceed the logical channels (RGB input)
                    if st.c != cin {
                        let cout = ws[0];
                        let kk = kh * kw;
                        let mut wp = vec![0.0f32; cout * st.c * kk];
                        for oc in 0..cout {
                            for ic in 0..cin {
                                let (d, sidx) = ((oc * st.c + ic) * kk, (oc * cin + ic) * kk);
                                wp[d..d + kk].copy_from_slice(&wt[sidx..sidx + kk]);
                            }
                        }
                        wt = wp;
                    }
                    let geom = ConvGeom { cin: st.c, h: xs[2], w: xs[3], cout: ws[0], kh, kw, sh, sw, pads: *pads };
                    let mut plan = self.gpu.conv_plan(geom, &wt, bias.as_deref(), act_code, st, ost)?;
                    let q8 = self.try_q8(step, &mut plan, x, y, &xp, &st, &wt, bias.as_deref())?;
                    // geom.cin is the input's stored width where that exceeds the logical one
                    self.steps.push(Step::Conv { plan, x: xp.at(), y: yp.at(), n, slices: [Some((st.cs, st.c)), Some((ost.cs, ws[0]))] });
                    if q8 {
                        self.q8_writers.entry(yp.buf).or_default().push((self.steps.len() - 1, yp.off, ws[0]));
                        self.q8_written.push((self.steps.len() - 1, y));
                    }
                } else if !depthwise {
                    // general grouped conv: one conv per group on channel slices
                    let (cin_g, cout_g) = (xs[1] / group, ws[0] / group);
                    let (xp, st) = self.spatial(x)?;
                    let (yp, ost) = self.new_spatial(y);
                    let wt = g.weight(w).unwrap();
                    let per = cout_g * cin_g * kh * kw;
                    for gi in 0..*group {
                        let mut ist = st;
                        ist.c = cin_g;
                        let mut xg = Placed { buf: xp.buf, off: xp.off + gi * cin_g, layout: Layout::Spatial(ist) };
                        if cin_g % 16 != 0 {
                            // pack the slice so phantom columns can read contiguous rows
                            let d = Storage { c: cin_g, cs: cin_g, ..st };
                            let b = self.alloc_spatial(&d, n);
                            let cnt = n * st.hp() * st.wp() * cin_g;
                            self.launch("cnn_axis_copy_f16", vec![(xp.buf, 0), (b, 0)], vec![cnt, cin_g, 1, st.cs, xg.off, cin_g, 0], cnt);
                            xg = Placed { buf: b, off: 0, layout: Layout::Spatial(d) };
                            ist = d;
                        }
                        let mut og = ost;
                        og.c = cout_g;
                        let geom = ConvGeom { cin: cin_g, h: xs[2], w: xs[3], cout: cout_g, kh, kw, sh, sw, pads: *pads };
                        let bg = bias.as_ref().map(|b| b[gi * cout_g..(gi + 1) * cout_g].to_vec());
                        let plan = self.gpu.conv_plan(geom, &wt[gi * per..(gi + 1) * per], bg.as_deref(), act_code, ist, og)?;
                        let slices = [Some((ist.cs, cin_g)), Some((og.cs, cout_g))];
                        self.steps.push(Step::Conv { plan, x: xg.at(), y: (yp.buf, (yp.off + gi * cout_g) as u64 * 2), n, slices });
                    }
                } else {
                    ensure!(kh == kw && kh * kh <= 25, "depthwise: square kernels up to 5x5");
                    let (xp, st) = self.spatial(x)?;
                    let (yp, ost) = self.new_spatial(y);
                    let wb = self.weight(w);
                    let (oh, ow) = (ost.h, ost.w);
                    let c = xs[1];
                    let dw2 = (kh == 3 || kh == 5) && c % 2 == 0 && st.cs % 2 == 0 && ost.cs % 2 == 0
                        && xp.off % 2 == 0 && yp.off % 2 == 0 && std::env::var("OJAS_DW2").map_or(true, |v| v != "0")
                        && self.gpu.has_kernel("cnn_dwconv2_nhwc_f16");
                    if dw2 {
                        let bb = match node.inputs.get(2) {
                            Some(&b) => (self.weight(b), 0),
                            None => (wb, 0),
                        };
                        // eight channels a thread and a sliding window over four columns, where the
                        // strides and offsets allow (`OJAS_DW8=1`; measured no faster than the two-channel kernel on the 5070 Ti, same bytes, so off)
                        if sw == 1 && c % 8 == 0 && c / 8 <= 256 && st.cs % 8 == 0 && ost.cs % 8 == 0 && xp.off % 8 == 0 && yp.off % 8 == 0
                            && st.img() % 8 == 0 && ost.img() % 8 == 0 && std::env::var("OJAS_DW8").is_ok_and(|v| v == "1")
                            && self.gpu.has_kernel("cnn_dwconv8_nhwc_f16")
                        {
                            // weights tap-major, [kh*kw][c]: eight channels in one 16-byte read
                            let taps = kh * kw;
                            let wsrc = g.weight(w).unwrap();
                            let mut wt8 = vec![0.0f32; taps * c];
                            for ch in 0..c {
                                for t in 0..taps {
                                    wt8[t * c + ch] = wsrc[ch * taps + t];
                                }
                            }
                            let w8 = self.alloc_kind(wt8.len(), Kind::Persistent);
                            self.uploads.push((w8, wt8));
                            let cg = c / 8;
                            let ng = ow.div_ceil(4);
                            let per = (256 / cg).min(ng);
                            let rows = (256 / (cg * per)).max(1);
                            self.steps.push(Step::Launch {
                                name: "cnn_dwconv8_nhwc_f16",
                                bufs: vec![xp.at(), (w8, 0), yp.at(), bb],
                                consts: [c, st.h, st.w, st.pad, st.wp(), st.img(), oh, ow, kh, sh, sw, pads[0], pads[1],
                                         ost.pad, ost.wp(), ost.img(), st.cs, ost.cs, act_code as usize, bias.is_some() as usize]
                                    .map(|v| v as u32)
                                    .to_vec(),
                                grid: [(n * oh.div_ceil(rows)) as u32, ng.div_ceil(per) as u32, 1],
                            });
                            return Ok(());
                        }
                        self.steps.push(Step::Launch {
                            name: "cnn_dwconv2_nhwc_f16",
                            bufs: vec![xp.at(), (wb, 0), yp.at(), bb],
                            consts: [c, st.h, st.w, st.pad, st.wp(), st.img(), oh, ow, kh, sh, sw, pads[0], pads[1],
                                     ost.pad, ost.wp(), ost.img(), st.cs, ost.cs, act_code as usize, bias.is_some() as usize]
                                .map(|v| v as u32)
                                .to_vec(),
                            grid: [(n * oh) as u32, c.div_ceil(64) as u32, 1],
                        });
                        return Ok(());
                    }
                    self.steps.push(Step::Launch {
                        name: "cnn_dwconv_nhwc_f16",
                        bufs: vec![xp.at(), (wb, 0), yp.at()],
                        consts: [n, c, st.h, st.w, st.pad, st.wp(), st.img(), oh, ow, kh, sh, sw, pads[0], pads[1],
                                 ost.pad, ost.wp(), ost.img(), st.cs, ost.cs]
                            .map(|v| v as u32)
                            .to_vec(),
                        grid: [(n * oh) as u32, (ow * c).div_ceil(256) as u32, 1],
                    });
                    if bias.is_some() || act_code != 0 {
                        let bb = match node.inputs.get(2) {
                            Some(&b) => (self.weight(b), 0),
                            None => yp.at(),
                        };
                        let total = n * oh * ow * c;
                        self.launch("cnn_bias_act_nhwc_f16", vec![yp.at(), bb],
                                    vec![total, oh, ow, ost.pad, ost.wp(), c, ost.img(), act_code as usize,
                                         bias.is_some() as usize, ost.cs], total);
                    }
                }
            }
            Op::MaxPool { kernel, strides, pads, .. } | Op::AvgPool { kernel, strides, pads, .. } => {
                // ceil mode only changes the output extent (already in the IR
                // shape); windows are bounds-checked against the logical image
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let (xp, st) = self.spatial(x)?;
                let (yp, ost) = self.new_spatial(y);
                // a global average runs on the kernel whose threads share the pixels
                if matches!(node.op, Op::AvgPool { .. })
                    && (ost.h, ost.w) == (1, 1)
                    && (kernel[0], kernel[1]) == (st.h, st.w)
                    && pads.iter().all(|&p| p == 0)
                    && std::env::var("OJAS_GPOOL").map_or(true, |v| v != "0")
                    && self.gpu.has_kernel("cnn_gpool_nhwc_f16")
                {
                    // thousands of pixels over few channels: slices of 256 pixels on a grid of their own, then a sum
                    if st.h * st.w >= 1024 && st.c % 8 == 0 && st.cs % 8 == 0 && xp.at().1 % 16 == 0
                        && std::env::var("OJAS_GPOOL_SPLIT").map_or(true, |v| v != "0")
                        && self.gpu.has_kernel("cnn_gpool_split_f16") && self.gpu.has_kernel("cnn_gpool_fin_f16")
                    {
                        let images = self.batch(y);
                        let slices = (st.h * st.w).div_ceil(256);
                        let pb = self.alloc(slices * images * st.c * 2);
                        self.steps.push(Step::Launch {
                            name: "cnn_gpool_split_f16",
                            bufs: vec![xp.at(), (pb, 0)],
                            consts: [st.c, st.h, st.w, st.pad, st.wp(), st.img(), st.cs, images, slices].map(|v| v as u32).to_vec(),
                            grid: [(images * st.c.div_ceil(64)) as u32, slices as u32, 1],
                        });
                        self.steps.push(Step::Launch {
                            name: "cnn_gpool_fin_f16",
                            bufs: vec![(pb, 0), yp.at()],
                            consts: [st.c, st.h * st.w, images, slices, ost.pad, ost.wp(), ost.img(), ost.cs].map(|v| v as u32).to_vec(),
                            grid: grid1(images * st.c),
                        });
                        return Ok(());
                    }
                    self.steps.push(Step::Launch {
                        name: "cnn_gpool_nhwc_f16",
                        bufs: vec![xp.at(), yp.at()],
                        consts: [st.c, st.h, st.w, st.pad, st.wp(), st.img(), ost.pad, ost.wp(), ost.img(), st.cs, ost.cs]
                            .map(|v| v as u32)
                            .to_vec(),
                        grid: [(self.batch(y) * st.c.div_ceil(16)) as u32, 1, 1],
                    });
                    return Ok(());
                }
                let total = self.batch(y) * ost.c * ost.h * ost.w;
                let mut consts = vec![total, st.c, st.h, st.w, st.pad, st.wp(), st.img(), ost.h, ost.w, ost.pad, ost.wp(), ost.img(),
                                      kernel[0], kernel[1], strides[0], strides[1], pads[0], pads[1], st.cs, ost.cs];
                let name = match &node.op {
                    Op::AvgPool { count_include_pad, .. } => {
                        consts.push(*count_include_pad as usize);
                        "cnn_avgpool_nhwc_f16"
                    }
                    _ => "cnn_maxpool_nhwc_f16",
                };
                self.launch(name, vec![xp.at(), yp.at()], consts, total);
            }
            Op::ResizeNearest { scale_h, scale_w } => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let (xp, st) = self.spatial(x)?;
                let (yp, ost) = self.new_spatial(y);
                let total = self.batch(y) * ost.c * ost.h * ost.w;
                self.launch("cnn_upsample_nhwc_f16", vec![xp.at(), yp.at()],
                            vec![total, st.c, st.h, st.w, st.pad, st.wp(), st.img(), ost.h, ost.w, ost.pad, ost.wp(), ost.img(),
                                 *scale_h, *scale_w, st.cs, ost.cs], total);
            }
            Op::Concat { axis } => {
                let y = node.outputs[0];
                let ys = g.shape(y).to_vec();
                if *axis == 1 && ys.len() == 4 {
                    let (yp, ost) = self.new_spatial(y);
                    let pixels = self.batch(y) * ost.hp() * ost.wp();
                    let mut run = 0;
                    for &i in &node.inputs {
                        let (ip, ist) = self.spatial(i)?;
                        ensure!(ist.hp() == ost.hp() && ist.wp() == ost.wp(), "concat: storage mismatch");
                        if !(ip.buf == yp.buf && ip.off == yp.off + run) {
                            let n = pixels * ist.c;
                            self.launch("cnn_axis_copy_f16", vec![(ip.buf, 0), (yp.buf, 0)],
                                        vec![n, ist.c, 1, ist.cs, ip.off, ost.cs, yp.off + run], n);
                            self.concat_copies += 1;
                        }
                        run += ist.c;
                    }
                } else {
                    let yb = self.new_flat(y);
                    let outer: usize = ys[..*axis].iter().product();
                    let inner: usize = ys[axis + 1..].iter().product();
                    let mut off = 0;
                    for &i in &node.inputs {
                        let ib = self.flat(i)?;
                        let len = g.shape(i)[*axis];
                        let n = outer * len * inner;
                        self.launch("cnn_axis_copy_f16", vec![ib, yb], vec![n, len, inner, len, 0, ys[*axis], off], n);
                        off += len;
                    }
                }
            }
            Op::Split { axis, parts } => {
                let x = node.inputs[0];
                let xs = g.shape(x).to_vec();
                if *axis == 1 && xs.len() == 4 && self.is_spatial(x) {
                    // channel slices of the input: views, no copy
                    let (xp, st) = self.spatial(x)?;
                    let mut off = 0;
                    for (&o, &len) in node.outputs.iter().zip(parts) {
                        let mut ost = st;
                        ost.c = len;
                        self.placed.insert(o, Placed { buf: xp.buf, off: xp.off + off, layout: Layout::Spatial(ost) });
                        off += len;
                    }
                } else {
                    let xb = self.flat(x)?;
                    let outer: usize = xs[..*axis].iter().product();
                    let inner: usize = xs[axis + 1..].iter().product();
                    let mut off = 0;
                    for (&o, &len) in node.outputs.iter().zip(parts) {
                        let ob = self.new_flat(o);
                        let n = outer * len * inner;
                        self.launch("cnn_axis_copy_f16", vec![xb, ob], vec![n, len, inner, xs[*axis], off, len, 0], n);
                        off += len;
                    }
                }
            }
            Op::Binary(op) => {
                let (a, b, y) = (node.inputs[0], node.inputs[1], node.outputs[0]);
                // x·x → ReduceSum (trailing axes) → Sqrt is an L2 norm; the sum of squares
                // overflows f16 long before the norm does, so it runs as one kernel that
                // accumulates in f32 and stores only the root.
                if *op == BinaryOp::Mul && a == b {
                    let consumers = |t: TensorId| -> Vec<usize> { g.nodes.iter().enumerate().filter(|(_, m)| m.inputs.contains(&t)).map(|(i, _)| i).collect() };
                    if let &[r] = consumers(y).as_slice() {
                        if let Op::Reduce { kind: ReduceOp::Sum, axes, .. } = &g.nodes[r].op {
                            let xs = g.shape(a).to_vec();
                            let trailing = axes.iter().enumerate().all(|(i, &ax)| ax == xs.len() - axes.len() + i);
                            if let (&[q], true) = (consumers(g.nodes[r].outputs[0]).as_slice(), trailing) {
                                if matches!(g.nodes[q].op, Op::Unary(UnaryOp::Sqrt)) {
                                    let len: usize = axes.iter().map(|&ax| xs[ax]).product();
                                    let rows = g.tensors[a].numel() / len;
                                    let xb = self.flat(a)?;
                                    let yb = self.new_flat(g.nodes[q].outputs[0]);
                                    self.launch("cnn_reduce_last_f16", vec![xb, yb], vec![rows, len, 3], rows);
                                    self.fused.insert(r);
                                    self.fused.insert(q);
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
                let code = match op {
                    BinaryOp::Add => 0,
                    BinaryOp::Sub => 1,
                    BinaryOp::Mul => 2,
                    BinaryOp::Div => 3,
                    BinaryOp::Pow => 4,
                    BinaryOp::Max => 5,
                    BinaryOp::Min => 6,
                };
                let ys = g.shape(y).to_vec();
                let same = g.shape(a) == ys.as_slice() && g.shape(b) == ys.as_slice();
                let spatial = same && ys.len() == 4 && code == 0 && !g.is_weight(a) && !g.is_weight(b)
                    && (self.is_spatial(a) || self.is_spatial(b));
                if spatial {
                    let (ap, ast) = self.spatial(a)?;
                    let (bp, bst) = self.spatial(b)?;
                    // the activation that alone reads the sum (ResNet's Add → ReLU) goes in the same pass
                    let act = match self.sole_reader(step, y) {
                        Some((i, Node { op: Op::Unary(u), outputs, .. })) if self.gpu.has_kernel("cnn_add_act_nhwc_f16") => {
                            unary_code(*u).ok().map(|c| (i, c, outputs[0]))
                        }
                        _ => None,
                    };
                    let y = act.map_or(y, |a| a.2);
                    let (yp, ost) = self.new_spatial(y);
                    let n = self.batch(y) * ost.c * ost.h * ost.w;
                    let mut consts = vec![n, ost.c, ost.h, ost.w, ost.pad, ost.wp(), ast.cs, ast.img(), bst.cs, bst.img(), ost.cs, ost.img()];
                    if let Some((i, code, _)) = act {
                        consts.push(code);
                        self.fused.insert(i);
                        self.launch("cnn_add_act_nhwc_f16", vec![ap.at(), bp.at(), yp.at()], consts, n);
                    } else {
                        self.launch("cnn_add_nhwc_f16", vec![ap.at(), bp.at(), yp.at()], consts, n);
                    }
                } else if let Some((x, s)) = channel_gate(g, code, a, b, &ys)
                    .filter(|&(x, _)| self.is_spatial(x) && std::env::var("OJAS_GATE_FUSE").map_or(true, |v| v != "0") && self.gpu.has_kernel("cnn_scale_ch_nhwc_f16"))
                {
                    let (xp, xst) = self.spatial(x)?;
                    // the gate is a 1x1 image the squeeze convolution wrote: read it in place, no layout pass
                    let (sb, simg) = if self.is_spatial(s) {
                        let (sp, sst) = self.spatial(s)?;
                        let (b0, o0) = sp.at();
                        ((b0, o0 + 2 * ((sst.pad * sst.wp() + sst.pad) * sst.cs) as u64), sst.img())
                    } else {
                        (self.flat(s)?, ost_c(g, y))
                    };
                    // the sum this product joins (acc + gate(x)·x) goes in the same pass, when the
                    // other addend is already there
                    let joined = match self.sole_reader(step, y) {
                        Some((i, Node { op: Op::Binary(BinaryOp::Add), inputs, outputs, .. }))
                            if self.gpu.has_kernel("cnn_gate_add_nhwc_f16") && std::env::var("OJAS_GATE_ADD").map_or(true, |v| v != "0") =>
                        {
                            let o = if inputs[0] == y { inputs[1] } else { inputs[0] };
                            (o != y && !g.is_weight(o) && g.shape(o) == ys.as_slice() && self.is_spatial(o)).then_some((i, o, outputs[0]))
                        }
                        _ => None,
                    };
                    if let Some((i, o, z)) = joined {
                        let (op, ost_o) = self.spatial(o)?;
                        let (zp, zst) = self.new_spatial(z);
                        let n = self.batch(z) * zst.c * zst.h * zst.w;
                        self.fused.insert(i);
                        self.launch("cnn_gate_add_nhwc_f16", vec![xp.at(), sb, op.at(), zp.at()],
                                    vec![n, zst.c, zst.h, zst.w, zst.pad, zst.wp(), xst.cs, xst.img(), ost_o.cs, ost_o.img(), zst.cs, zst.img(), simg], n);
                        return Ok(());
                    }
                    let (yp, ost) = self.new_spatial(y);
                    let n = self.batch(y) * ost.c * ost.h * ost.w;
                    self.launch("cnn_scale_ch_nhwc_f16", vec![xp.at(), sb, yp.at()],
                                vec![n, ost.c, ost.h, ost.w, ost.pad, ost.wp(), xst.cs, xst.img(), ost.cs, ost.img(), simg], n);
                } else {
                    let (ab, bb) = (self.flat(a)?, self.flat(b)?);
                    let yb = self.new_flat(y);
                    // size-1 output axes carry no index: drop them; adjacent axes both
                    // operands walk contiguously (or both broadcast) are one axis — a
                    // batched 5-D deformable-attention product folds its batch into the
                    // query axis; then pad to rank 4
                    let (fa, fb) = (broadcast_strides(g.shape(a), &ys), broadcast_strides(g.shape(b), &ys));
                    let mut axes: Vec<(usize, usize, usize)> = (0..ys.len()).filter(|&d| ys[d] != 1).map(|d| (ys[d], fa[d], fb[d])).collect();
                    let mut i = 0;
                    while i + 1 < axes.len() {
                        let ((d0, a0, b0), (d1, a1, b1)) = (axes[i], axes[i + 1]);
                        if a0 == a1 * d1 && b0 == b1 * d1 {
                            axes[i] = (d0 * d1, a1, b1);
                            axes.remove(i + 1);
                        } else {
                            i += 1;
                        }
                    }
                    ensure!(axes.len() <= 4, "binary: {} non-unit axes > 4 ({:?} · {:?})", axes.len(), g.shape(a), g.shape(b));
                    let pad4 = |v: Vec<usize>, fill: usize| -> Vec<usize> { let mut o = vec![fill; 4 - v.len()]; o.extend(v); o };
                    let dims = pad4(axes.iter().map(|x| x.0).collect(), 1);
                    let sa = pad4(axes.iter().map(|x| x.1).collect(), 0);
                    let sb = pad4(axes.iter().map(|x| x.2).collect(), 0);
                    let n: usize = ys.iter().product();
                    self.launch("cnn_binary_bcast_f16", vec![ab, bb, yb],
                                vec![n, dims[1], dims[2], dims[3], sa[0], sa[1], sa[2], sa[3], sb[0], sb[1], sb[2], sb[3], code], n);
                }
            }
            Op::Unary(u) => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let code = unary_code(*u)?;
                if self.is_spatial(x) && g.shape(y).len() == 4 && self.gpu.has_kernel("cnn_act_nhwc_f16") {
                    // stay in NHWC (e.g. a ReLU between convs)
                    let (xp, xst) = self.spatial(x)?;
                    let (yp, ost) = self.new_spatial(y);
                    let n = self.batch(y) * ost.c * ost.h * ost.w;
                    self.launch("cnn_act_nhwc_f16", vec![xp.at(), yp.at()],
                                vec![n, ost.c, ost.h, ost.w, ost.pad, ost.wp(), xst.cs, xst.img(), ost.cs, ost.img(), code], n);
                    return Ok(());
                }
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                let n = g.tensors[y].numel();
                self.launch("cnn_act_f16", vec![xb, yb], vec![n, code], n);
            }
            Op::View => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let (xb, xo) = self.flat(x)?;
                self.placed.insert(y, Placed { buf: xb, off: (xo / 2) as usize, layout: Layout::Flat });
            }
            Op::Transpose { perm } => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let xs = g.shape(x).to_vec();
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                let st = strides_of(&xs);
                let ys = g.shape(y).to_vec();
                // size-1 output axes carry no index: drop them, pad to rank 6
                let keep: Vec<usize> = (0..ys.len()).filter(|&d| ys[d] != 1).collect();
                ensure!(keep.len() <= 6, "transpose: {} non-unit axes > 6", keep.len());
                let lead = 6 - keep.len();
                let mut dims = vec![1; lead];
                dims.extend(keep.iter().map(|&d| ys[d]));
                let mut s6 = vec![0; lead];
                s6.extend(keep.iter().map(|&d| st[perm[d]]));
                let n: usize = ys.iter().product();
                self.launch("cnn_permute_f16", vec![xb, yb],
                            vec![n, dims[1], dims[2], dims[3], dims[4], dims[5], s6[0], s6[1], s6[2], s6[3], s6[4], s6[5]], n);
            }
            Op::LayerNorm { eps } => {
                let (x, w, y) = (node.inputs[0], node.inputs[1], node.outputs[0]);
                let d = *g.shape(x).last().unwrap();
                let rows = g.tensors[x].numel() / d;
                let xb = self.flat(x)?;
                let wb = (self.weight(w), 0);
                let bb = match node.inputs.get(2) {
                    Some(&b) => (self.weight(b), 0),
                    None => wb,
                };
                let yb = self.new_flat(y);
                self.launch("cnn_layernorm_warp_f16", vec![xb, wb, bb, yb],
                            vec![rows * 32, d, eps.to_bits() as usize, (node.inputs.len() > 2) as usize], rows * 32);
            }
            Op::MatMul => {
                let (a, b, y) = (node.inputs[0], node.inputs[1], node.outputs[0]);
                let (sa, sb) = (g.shape(a).to_vec(), g.shape(b).to_vec());
                let (m, k) = (sa[sa.len() - 2], sa[sa.len() - 1]);
                let nn = sb[sb.len() - 1];
                let a_batch: usize = sa[..sa.len() - 2].iter().product::<usize>().max(1);
                let b_batch: usize = sb[..sb.len() - 2].iter().product::<usize>().max(1);
                ensure!(b_batch == a_batch || b_batch == 1, "matmul: batch broadcast {sa:?} x {sb:?}");
                let (ab, bb) = (self.flat(a)?, self.flat(b)?);
                let yb = self.new_flat(y);
                let total = a_batch * m * nn;
                // 8 neighbouring outputs a thread where b's rows and y's load 16 bytes at a time
                if nn % 8 == 0 && bb.1 % 16 == 0 && yb.1 % 16 == 0 && std::env::var("OJAS_MATMUL8").map_or(true, |v| v != "0")
                    && self.gpu.has_kernel("cnn_matmul8_f16")
                {
                    self.launch("cnn_matmul8_f16", vec![ab, bb, yb], vec![total / 8, m, k, nn, (b_batch > 1) as usize], total / 8);
                } else {
                    self.launch("cnn_matmul_f16", vec![ab, bb, yb], vec![total, m, k, nn, (b_batch > 1) as usize], total);
                }
            }
            Op::Softmax { axis } => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let xs = g.shape(x).to_vec();
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                let dim = xs[*axis];
                let inner: usize = xs[axis + 1..].iter().product();
                let slices = g.tensors[x].numel() / dim;
                if inner == 1 {
                    // the last axis (attention rows): a warp per row, coalesced
                    self.launch("cnn_softmax_rows_f16", vec![xb, yb], vec![slices * 32, dim], slices * 32);
                } else {
                    self.launch("cnn_softmax_f16", vec![xb, yb], vec![slices, dim, inner], slices);
                }
            }
            Op::Slice { starts, ends, steps } => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let xs = g.shape(x).to_vec();
                let cut: Vec<usize> = (0..xs.len()).filter(|&d| starts[d] != 0 || ends[d] != xs[d] || steps[d] != 1).collect();
                ensure!(cut.len() <= 1 && steps.iter().all(|&s| s >= 1), "slice: only one axis, forward steps");
                if let Some(&ax) = cut.first().filter(|&&a| steps[a] != 1) {
                    // a strided cut (Swin's patch merging takes every second row and column)
                    let xb = self.flat(x)?;
                    let yb = self.new_flat(y);
                    let len = (ends[ax] - starts[ax]).div_ceil(steps[ax]);
                    let outer: usize = xs[..ax].iter().product();
                    let inner: usize = xs[ax + 1..].iter().product();
                    let n = outer * len * inner;
                    self.launch("cnn_axis_strided_f16", vec![xb, yb], vec![n, len, inner, xs[ax], starts[ax], steps[ax]], n);
                    return Ok(());
                }
                if cut == [1] && xs.len() == 4 && self.is_spatial(x) {
                    // channel slice of a spatial tensor: a view, like split
                    let (xp, st) = self.spatial(x)?;
                    let mut ost = st;
                    ost.c = ends[1] - starts[1];
                    self.placed.insert(y, Placed { buf: xp.buf, off: xp.off + starts[1], layout: Layout::Spatial(ost) });
                    return Ok(());
                }
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                let ax = cut.first().copied().unwrap_or(0);
                let len = ends[ax] - starts[ax];
                let outer: usize = xs[..ax].iter().product();
                let inner: usize = xs[ax + 1..].iter().product();
                let n = outer * len * inner;
                self.launch("cnn_axis_copy_f16", vec![xb, yb], vec![n, len, inner, xs[ax], starts[ax], len, 0], n);
            }
            Op::Gemm { trans_b, act } => {
                // y[M,N] = x[M,K]·Wᵀ + b as a 1×1 conv over a 1×M "image" of K channels:
                // the flat rows are exactly that NHWC storage, so the tensor-core igemm
                // reads and writes them in place (lower_for_gpu keeps only such Gemms)
                ensure!(crate::passes::gemm_on_tensor_cores(g, &node.inputs, *act), "gemm: not a tensor-core shape (lower it)");
                let (x, w, y) = (node.inputs[0], node.inputs[1], node.outputs[0]);
                let (xs, ws) = (g.shape(x).to_vec(), g.shape(w).to_vec());
                let (m, k) = (xs[0], xs[1]);
                let data = g.weight(w).unwrap();
                let (nn, wt) = if *trans_b {
                    (ws[0], data.to_vec())
                } else {
                    let nn = ws[1];
                    let mut t = vec![0.0f32; nn * k];
                    for r in 0..k {
                        for c in 0..nn {
                            t[c * k + r] = data[r * nn + c];
                        }
                    }
                    (nn, t)
                };
                let bias = node.inputs.get(2).map(|&b| g.weight(b).expect("gemm bias weight").to_vec());
                let act_code = match act {
                    None => 0,
                    Some(UnaryOp::Silu) => 1,
                    Some(UnaryOp::Sigmoid) => 2,
                    Some(UnaryOp::Relu) => 3,
                    Some(UnaryOp::HardSigmoid) => 8,
                    Some(UnaryOp::HardSwish) => 9,
                    Some(u) => bail!("gemm: fused activation {u:?} not on CUDA yet"),
                };
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                ensure!(xb.1 % 16 == 0 && yb.1 % 16 == 0, "gemm: rows not 16-byte aligned");
                let geom = ConvGeom { cin: k, h: 1, w: m, cout: nn, kh: 1, kw: 1, sh: 1, sw: 1, pads: [0; 4] };
                let st_in = Storage { c: k, cs: k, h: 1, w: m, pad: 0, spare: 0 };
                let st_out = Storage { c: nn, cs: nn, h: 1, w: m, pad: 0, spare: 0 };
                let plan = self.gpu.conv_plan(geom, &wt, bias.as_deref(), act_code, st_in, st_out)?;
                self.steps.push(Step::Conv { plan, x: xb, y: yb, n: 1, slices: [None; 2] });
            }
            Op::ReduceMean { axes, .. } | Op::Reduce { axes, .. } => {
                let kind = match &node.op {
                    Op::Reduce { kind, .. } => *kind,
                    _ => ReduceOp::Mean,
                };
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let xs = g.shape(x).to_vec();
                ensure!(axes.iter().enumerate().all(|(i, &a)| a == xs.len() - axes.len() + i), "reduce: only trailing axes on the GPU ({axes:?} of {xs:?})");
                let len: usize = axes.iter().map(|&a| xs[a]).product();
                let rows = g.tensors[x].numel() / len;
                let code = match kind {
                    ReduceOp::Sum => 0,
                    ReduceOp::Max => 1,
                    ReduceOp::Mean => 2,
                };
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                // long sums and means share each row among a block's threads
                if code != 1 && len >= 1024 && std::env::var("OJAS_GPOOL").map_or(true, |v| v != "0") && self.gpu.has_kernel("cnn_reduce_long_f16") {
                    self.steps.push(Step::Launch {
                        name: "cnn_reduce_long_f16",
                        bufs: vec![xb, yb],
                        consts: vec![len as u32, code as u32],
                        grid: [rows as u32, 1, 1],
                    });
                } else {
                    self.launch("cnn_reduce_last_f16", vec![xb, yb], vec![rows, len, code], rows);
                }
            }
            Op::GridSample => {
                let (x, grid, y) = (node.inputs[0], node.inputs[1], node.outputs[0]);
                let (xs, gs) = (g.shape(x).to_vec(), g.shape(grid).to_vec());
                let (xb, gb) = (self.flat(x)?, self.flat(grid)?);
                let yb = self.new_flat(y);
                let n = xs[0] * gs[1] * gs[2];
                self.launch("cnn_grid_sample_f16", vec![xb, gb, yb], vec![n, xs[1], xs[2], xs[3], gs[1], gs[2]], n);
            }
            Op::DeformConv { strides, pads, dilations, offset_group, .. } => {
                let (x, w, off, bias, y) = (node.inputs[0], node.inputs[1], node.inputs[2], node.inputs[3], node.outputs[0]);
                let (xs, ws, ys) = (g.shape(x).to_vec(), g.shape(w).to_vec(), g.shape(y).to_vec());
                let (xb, wb, ob, bb) = (self.flat(x)?, self.flat(w)?, self.flat(off)?, self.flat(bias)?);
                let mb = match node.inputs.get(4) {
                    Some(&m) => self.flat(m)?,
                    None => ob,
                };
                let yb = self.new_flat(y);
                let n = g.tensors[y].numel();
                self.launch("cnn_deform_conv_f16", vec![xb, ob, mb, wb, bb, yb],
                            vec![n, xs[1], xs[2], xs[3], ws[0], ws[2], ws[3], ys[2], ys[3], strides[0], strides[1], pads[0], pads[1], dilations[0], dilations[1], *offset_group, node.inputs.len().saturating_sub(4)], n);
            }
            Op::ScaleShift { scale, shift } => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let (s, t) = (scale.to_bits() as usize, shift.to_bits() as usize);
                if self.is_spatial(x) {
                    // stay in NHWC: no layout round trip around the conv that produced it
                    let (xp, xst) = self.spatial(x)?;
                    let (yp, ost) = self.new_spatial(y);
                    let n = self.batch(y) * ost.c * ost.h * ost.w;
                    self.launch("cnn_scale_shift_nhwc_f16", vec![xp.at(), yp.at()],
                                vec![n, ost.c, ost.h, ost.w, ost.pad, ost.wp(), xst.cs, xst.img(), ost.cs, ost.img(), s, t], n);
                } else {
                    let xb = self.flat(x)?;
                    let yb = self.new_flat(y);
                    let n = g.tensors[y].numel();
                    self.launch("cnn_scale_shift_f16", vec![xb, yb], vec![n, s, t], n);
                }
            }
            Op::Pad { pads, value } => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                if self.pool_over_border(step, pads, *value)? {
                    return Ok(());
                }
                let (xs, ys) = (g.shape(x).to_vec(), g.shape(y).to_vec());
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                let n = g.tensors[y].numel();
                self.launch("cnn_pad4_f16", vec![xb, yb], vec![n, xs[2], xs[3], ys[2], ys[3], pads[0], pads[1], value.to_bits() as usize], n);
            }
            Op::TopK { k } | Op::TopKGather { k } if *k > 512 => bail!("TopK k = {k}: the CUDA kernels hold at most 512 (CNN_TOPK_MAXK)"),
            Op::TopK { k } => {
                let (x, y) = (node.inputs[0], node.outputs[0]);
                let len = *g.shape(x).last().unwrap();
                let n = g.tensors[x].numel();
                let xb = self.flat(x)?;
                let yb = self.new_flat(y);
                let rows = n / len;
                if len <= 64 && G::BACKEND == "cuda" && std::env::var("OJAS_TOPK_SMALL").map_or(true, |v| v != "0") {
                    self.launch("cnn_topk_small_f16", vec![xb, yb], vec![len, *k, rows], rows);
                } else {
                    // a 256-thread block per row (radix select in shared memory)
                    self.launch("cnn_topk_last_f16", vec![xb, yb], vec![len, *k], rows * 256);
                }
            }
            Op::TopKGather { k } => {
                let (scores, d, y) = (node.inputs[0], node.inputs[1], node.outputs[0]);
                let ds = g.shape(d).to_vec();
                let (sb, db) = (self.flat(scores)?, self.flat(d)?);
                let yb = self.new_flat(y);
                // rows are copied 16 bytes at a time where the buffers allow it
                let quick = sb.1 % 2 == 0 && db.1 % 16 == 0 && *k <= ds[1] && std::env::var("OJAS_TOPK16").map_or(true, |v| v != "0")
                    && self.gpu.has_kernel("cnn_topk_gather16_f16");
                let name = if quick { "cnn_topk_gather16_f16" } else { "cnn_topk_gather_f16" };
                self.launch(name, vec![sb, db, yb], vec![ds[1], ds[2], *k], ds[0] * 256);
            }
            other => bail!("op {other:?} not on CUDA yet"),
        }
        Ok(())
    }
}

/// Liveness-based buffer sharing: logical buffers whose step intervals do not
/// overlap share one physical buffer (same `Kind` key; flat ones grow to the
/// largest). Returns logical -> physical and the physical sizes.
///
/// With `apart`, for passes whose independent steps may run together: a buffer is taken over
/// only by one whose every step already waits for every step that used it, so sharing adds no
/// waiting. That costs memory and is not what makes overlapping safe: the launches declare the
/// shared bytes, whatever was chosen here.
fn reuse_buffers<G: GpuDev>(steps: &[Step<G>], sizes: &[usize], kinds: &[Kind], apart: bool) -> (Vec<usize>, Vec<usize>) {
    let n = sizes.len();
    let (mut first, mut last) = (vec![usize::MAX; n], vec![0usize; n]);
    for (i, s) in steps.iter().enumerate() {
        let used: Vec<usize> = match s {
            Step::Conv { x, y, .. } => vec![x.0, y.0],
            Step::Launch { bufs, .. } | Step::Joined { bufs, .. } => bufs.iter().map(|b| b.0).collect(),
        };
        for b in used {
            first[b] = first[b].min(i);
            last[b] = last[b].max(i);
        }
    }
    let mut map = vec![usize::MAX; n];
    let mut phys: Vec<usize> = vec![];
    let mut free: HashMap<Kind, Vec<usize>> = HashMap::new();
    // per logical buffer the steps that use it, and per physical one the steps that have
    let mut users: Vec<Vec<usize>> = vec![vec![]; n];
    let mut used_by: HashMap<usize, Vec<usize>> = HashMap::new();
    let before = if apart { ancestors(steps, sizes) } else { Vec::new() };
    if apart {
        for (i, s) in steps.iter().enumerate() {
            match s {
                Step::Conv { x, y, .. } => [x.0, y.0].iter().for_each(|&b| users[b].push(i)),
                Step::Launch { bufs, .. } | Step::Joined { bufs, .. } => bufs.iter().for_each(|b| users[b.0].push(i)),
            }
        }
    }
    // persistent and never-used buffers keep their own storage
    for b in 0..n {
        if kinds[b] == Kind::Persistent || first[b] == usize::MAX {
            map[b] = phys.len();
            phys.push(sizes[b]);
        }
    }
    let mut starts: Vec<Vec<usize>> = vec![vec![]; steps.len()];
    let mut ends: Vec<Vec<usize>> = vec![vec![]; steps.len()];
    for b in 0..n {
        if map[b] == usize::MAX {
            starts[first[b]].push(b);
            ends[last[b]].push(b);
        }
    }
    for i in 0..steps.len() {
        for &b in &starts[i] {
            let key = match kinds[b] {
                Kind::Flat => Kind::Flat,
                k => k,
            };
            let pool = free.entry(key).or_default();
            let adds_no_wait = |p: usize| {
                !apart || used_by.get(&p).is_none_or(|old| users[b].iter().all(|&j| old.iter().all(|&k| before[j][k / 64] >> (k % 64) & 1 == 1)))
            };
            let fit: Vec<usize> = (0..pool.len()).filter(|&j| adds_no_wait(pool[j])).collect();
            // best fit: the smallest free buffer that holds it, else the largest (grown)
            let pick = fit
                .iter()
                .copied()
                .filter(|&j| phys[pool[j]] >= sizes[b])
                .min_by_key(|&j| phys[pool[j]])
                .or_else(|| fit.iter().copied().max_by_key(|&j| phys[pool[j]]));
            match pick {
                Some(j) => {
                    let p = pool.swap_remove(j);
                    phys[p] = phys[p].max(sizes[b]);
                    map[b] = p;
                }
                None => {
                    map[b] = phys.len();
                    phys.push(sizes[b]);
                }
            }
            if apart {
                used_by.entry(map[b]).or_default().extend(&users[b]);
            }
        }
        for &b in &ends[i] {
            free.entry(kinds[b]).or_default().push(map[b]);
        }
    }
    (map, phys)
}

/// Per-conv variant choice by measurement on the real buffers (the vendor convolution library
/// "benchmark" style): each candidate is timed `REPS` times and the medians
/// compared. Buffers hold zeros at plan time, which is fine for timing.
///
/// Where the backend has GPU timestamps (CUDA, either driver), the time is the
/// GPU's own between two events of one submission, the candidates take turns
/// so that drift falls on all alike, and near ties go by a fixed preference
/// (`GpuConv::rank`, `OJAS_TUNE_MARGIN`). Otherwise, and with
/// `OJAS_TUNE_CLOCK=host`, it is the wall clock around a submit and the plain
/// fastest. Either way the launches are timed one after another, not beside
/// others as an overlapped replay may run them.
///
/// `OJAS_TUNE_PICKS=<file>` records the picks into a new file, or takes them
/// from an existing one without timing. Variants round fp16 differently, so
/// outputs differ slightly between different picks.
fn autotune<'a, G: GpuDev>(g: &G, buf: &dyn Fn(usize) -> (&'a G::Buf, u64), steps: &mut [Step<G>]) -> Result<()> {
    // bring the GPU to its working clock first: short bursts at idle clocks
    // time 2x slower and in random order (replayed picks too, so that a run
    // that records and one that reads start out alike)
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_millis() < 300 {
        let enc = g.begin();
        for s in steps.iter() {
            if let Step::Conv { plan, x, y, n, .. } = s {
                let (xb, yb) = (buf(x.0), buf(y.0));
                plan.dispatch_at(g, &enc, (xb.0, xb.1 + x.1), (yb.0, yb.1 + y.1), *n)?;
            }
        }
        g.submit(enc)?;
    }
    match std::env::var_os("OJAS_TUNE_PICKS").filter(|p| !p.is_empty()) {
        None => time_variants(g, buf, steps)?,
        Some(path) => {
            let path = std::path::PathBuf::from(path);
            // what each conv is, apart from where this run put its buffers
            let convs: Vec<String> = steps
                .iter()
                .filter_map(|s| match s {
                    Step::Conv { plan, x, y, n, .. } => Some(format!("n{n} x+{} y+{} {:?} of {:?}", x.1, y.1, plan.geom(), plan.variants())),
                    Step::Launch { .. } | Step::Joined { .. } => None,
                })
                .collect();
            let picks = match tune::recorded(&path, &convs)? {
                Some(picks) => picks,
                None => {
                    time_variants(g, buf, steps)?;
                    let variants = steps.iter().filter_map(|s| match s {
                        Step::Conv { plan, .. } => Some(format!("{:?}", plan.variant())),
                        Step::Launch { .. } | Step::Joined { .. } => None,
                    });
                    tune::record(&path, convs.into_iter().zip(variants).map(|(conv, variant)| tune::Pick { conv, variant }).collect())?
                }
            };
            let plans = steps.iter_mut().filter_map(|s| match s {
                Step::Conv { plan, .. } => Some(plan),
                Step::Launch { .. } | Step::Joined { .. } => None,
            });
            for (plan, pick) in plans.zip(picks) {
                let v = plan.variants().into_iter().find(|v| format!("{v:?}") == pick);
                match v {
                    Some(v) => plan.set_variant(v),
                    None => ensure!(format!("{:?}", plan.variant()) == pick, "recorded variant {pick} is not one of this conv's"),
                }
            }
        }
    }
    if conv_spec_asked() {
        specialize(g, steps, true)?;
    }
    Ok(())
}

/// Whether `OJAS_CONV_SPEC=1` asks for kernels with each conv's geometry compiled in.
fn conv_spec_asked() -> bool {
    std::env::var("OJAS_CONV_SPEC").is_ok_and(|v| v == "1")
}

/// Time every conv's variants and select one for each.
fn time_variants<'a, G: GpuDev>(g: &G, buf: &dyn Fn(usize) -> (&'a G::Buf, u64), steps: &mut [Step<G>]) -> Result<()> {
    const REPS: usize = 5;
    /// dispatches per timed sample: with the host clock, one submit per
    /// dispatch made the timings mostly submit latency
    const BURST: usize = 4;
    let log = std::env::var("OJAS_TUNE_LOG").is_ok();
    let events = tune::gpu_clock(std::env::var("OJAS_TUNE_CLOCK").ok().as_deref())? && G::GPU_TIMED;
    let margin = if events { tune::margin(std::env::var("OJAS_TUNE_MARGIN").ok().as_deref())? } else { 0.0 };
    for s in steps.iter_mut() {
        let Step::Conv { plan, x, y, n, .. } = s else { continue };
        let (xb, yb) = (buf(x.0), buf(y.0));
        let (xb, yb, n) = ((xb.0, xb.1 + x.1), (yb.0, yb.1 + y.1), *n);
        let mut cands = plan.variants();
        if events {
            cands.retain(|&v| plan.runs_as(v, xb.1, yb.1) == v);
        }
        if cands.len() < 2 {
            continue;
        }
        let mut samples = vec![Vec::with_capacity(REPS + 1); cands.len()];
        if events {
            // round 0 is dropped; the untimed dispatch ahead of each sample
            // takes whatever the variant before it left behind
            for _ in 0..REPS + 1 {
                for (&v, ts) in cands.iter().zip(&mut samples) {
                    plan.set_variant(v);
                    let t = g.gpu_seconds(1, BURST, &mut |enc| plan.dispatch_at(g, enc, xb, yb, n))?;
                    ensure!(t > 0.0, "GPU timestamps gave {t} s for a convolution; OJAS_TUNE_CLOCK=host times without them");
                    ts.push(t / BURST as f64);
                }
            }
        } else {
            for (&v, ts) in cands.iter().zip(&mut samples) {
                plan.set_variant(v);
                for _ in 0..REPS + 1 {
                    let enc = g.begin();
                    let t = std::time::Instant::now();
                    for _ in 0..BURST {
                        plan.dispatch_at(g, &enc, xb, yb, n)?;
                    }
                    g.submit(enc)?;
                    ts.push(t.elapsed().as_secs_f64() / BURST as f64);
                }
            }
        }
        let timed: Vec<(f64, u32)> = cands.iter().zip(&mut samples).map(|(&v, ts)| {
            (tune::median(&mut ts[1..]), if events { G::Conv::rank(v) } else { 0 })
        }).collect();
        let pick = cands[tune::choose(&timed, margin)];
        plan.set_variant(pick);
        if log {
            let gm = plan.geom();
            let seen: Vec<String> = cands.iter().zip(&timed).map(|(v, t)| format!("{v:?} {:.1}", t.0 * 1e6)).collect();
            eprintln!("tune n{} {}x{}x{} -> {} k{}x{} s{} | {} | pick {:?} ({} clock)", n, gm.cin, gm.h, gm.w, gm.cout, gm.kh, gm.kw,
                      gm.sh, seen.join(", "), pick, if events { "gpu" } else { "host" });
        }
    }
    Ok(())
}

/// Switch every conv to kernels with its geometry compiled in (for the variant it has), or
/// back; returns how many are specialised.
fn specialize<G: GpuDev>(g: &G, steps: &mut [Step<G>], on: bool) -> Result<usize> {
    let mut n = 0;
    for s in steps.iter_mut() {
        if let Step::Conv { plan, .. } = s {
            n += usize::from(plan.specialize(g, on)?);
        }
    }
    Ok(n)
}

#[cfg(feature = "cuda")]
pub type CudaExecutor = GpuExecutor<ojas_cuda::CudaGpu>;
#[cfg(feature = "vulkan")]
pub type VkExecutor = GpuExecutor<ojas_vulkan::VkGpu>;

impl<G: GpuDev> GpuExecutor<G> {
    /// Plan `g` for device `ordinal`. The graph's batch is baked into its shapes.
    pub fn new(g: &Graph, ordinal: usize) -> Result<Self> {
        Self::new_in(g, ordinal, None)
    }

    /// `new` with the activation buffers placed in a shared `arena` (weights,
    /// the input and the outputs keep their own memory). Autotuning then runs
    /// on the first forward, once the arena exists.
    pub fn new_in(g: &Graph, ordinal: usize, arena: Option<&Arc<ArenaOf<G>>>) -> Result<Self> {
        let mut gpu = G::open(ordinal)?;
        gpu.ensure_family("cnn")?;
        // a backend without the attention family (or the switch off) keeps the plain steps
        let fuse_attention = std::env::var("OJAS_VIT_ATTN_FUSE").map_or(true, |v| v != "0")
            && !attention::find(g).is_empty() && gpu.ensure_family("attn_bidir").is_ok() && attention::KERNELS.iter().all(|k| gpu.has_kernel(k.1));
        ensure!(g.inputs.len() == 1, "GPU executor: one graph input");
        let input = g.inputs[0];
        let xs = g.shape(input).to_vec();
        ensure!(xs.len() == 4, "GPU executor: 4-D image input");
        let pad = g.nodes.iter().filter_map(|n| match &n.op { Op::Conv { pads, .. } => pads.iter().max().copied(), _ => None }).max().unwrap_or(0).max(PAD);
        let mut p = Planner {
            g,
            gpu: &gpu,
            sizes: vec![],
            kinds: vec![],
            steps: vec![],
            placed: HashMap::new(),
            place: plan_placement(g),
            roots: HashMap::new(),
            converted: HashMap::new(),
            weights: HashMap::new(),
            uploads: vec![],
            concat_copies: 0,
            fused: Default::default(),
            attention: Default::default(),
            deforms: Default::default(),
            gather_pairs: Default::default(),
            norms: Default::default(),
            pad,
            int8: Int8::from_env()?,
            shadows: Default::default(),
            shadow_scale: Default::default(),
            q8_writers: Default::default(),
            q8_fed: Default::default(),
            q8_written: Default::default(),
        };
        // input: flat NCHW staging -> padded NHWC with channel storage rounded
        // up to a multiple of 4 (RGB -> 4 so the stem conv's kw*C reaches 16)
        let input_numel = g.tensors[input].numel();
        let stage = p.alloc_kind(input_numel, Kind::Persistent);
        let cs = xs[1].div_ceil(4) * 4;
        let st = Storage { c: cs, cs, h: xs[2], w: xs[3], pad, spare: SPARE };
        let ib = p.alloc_kind(xs[0] * st.img(), Kind::Persistent);
        let n = input_numel;
        p.launch("cnn_nchw_to_nhwc_f16", vec![(stage, 0), (ib, 0)], vec![n, xs[1], xs[2], xs[3], st.pad, st.wp(), st.img(), st.cs], n);
        p.placed.insert(input, Placed { buf: ib, off: 0, layout: Layout::Spatial(st) });
        // attention written as plain steps (cut, scale, product, softmax, product, cut)
        // runs as one tensor-core kernel; `OJAS_VIT_ATTN_FUSE=0` leaves the steps
        let found = if fuse_attention { attention::find(g) } else { Vec::new() };
        if fuse_attention && !found.is_empty() {
            for a in found {
                p.fused.extend(a.covers.iter().copied());
                p.attention.insert(a.at, a);
            }
        }
        // deformable attention written out as plain steps runs as one kernel;
        // `OJAS_DEFORM_FUSE=0` leaves the steps
        if std::env::var("OJAS_DEFORM_FUSE").map_or(true, |v| v != "0") && G::BACKEND == "cuda" && gpu.has_kernel(deform::KERNEL) {
            for d in deform::find(g) {
                p.fused.extend(d.covers.iter().copied());
                p.deforms.insert(d.at, d);
            }
        }
        // two TopKGathers of the same scores (the boxes and the features of the queries picked)
        // find the k largest once; `OJAS_TOPK_SHARE=0` leaves them apart
        if std::env::var("OJAS_TOPK_SHARE").map_or(true, |v| v != "0") && G::BACKEND == "cuda" && gpu.has_kernel("cnn_topk_gather2_f16") {
            let mut made: HashMap<usize, usize> = HashMap::new();
            for (i, n) in g.nodes.iter().enumerate() {
                if let Op::TopKGather { .. } = n.op {
                    for &o in &n.outputs {
                        made.insert(o, i);
                    }
                }
            }
            let producer: HashMap<usize, usize> = g.nodes.iter().enumerate().flat_map(|(i, n)| n.outputs.iter().map(move |&o| (o, i))).collect();
            for (i, n) in g.nodes.iter().enumerate() {
                let Op::TopKGather { k } = n.op else { continue };
                if p.fused.contains(&i) || p.gather_pairs.contains_key(&i) {
                    continue;
                }
                let found = (i + 1..g.nodes.len()).find(|&j| {
                    let m = &g.nodes[j];
                    matches!(m.op, Op::TopKGather { k: k2 } if k2 == k)
                        && m.inputs[0] == n.inputs[0]
                        && !p.fused.contains(&j)
                        && g.shape(m.inputs[1])[..2] == g.shape(n.inputs[1])[..2]
                        && producer.get(&m.inputs[1]).map_or(true, |&q| q < i)
                });
                if let Some(j) = found {
                    p.fused.insert(j);
                    p.gather_pairs.insert(i, j);
                }
            }
        }
        // instance normalisation written out as nine steps runs as one where the map lies;
        // `OJAS_INSTNORM_FUSE=0` leaves the steps
        if std::env::var("OJAS_INSTNORM_FUSE").map_or(true, |v| v != "0") && G::BACKEND == "cuda" && gpu.has_kernel("cnn_instnorm_apply_f16") {
            for n in instnorm::find(g) {
                p.fused.extend(n.covers.iter().copied());
                p.norms.insert(n.at, n);
            }
        }
        // per step: the IR op it came from (the profile's OJAS_PROFILE_NODE rows)
        let mut origin: Vec<String> = vec!["input".into(); p.steps.len()];
        for step in 0..g.nodes.len() {
            if p.fused.contains(&step) {
                continue;
            }
            if let Some(a) = p.norms.remove(&step) {
                p.fused_norm(a)?;
                origin.resize(p.steps.len(), "InstanceNorm".to_string());
                continue;
            }
            if let Some(second) = p.gather_pairs.remove(&step) {
                p.shared_gather(step, second)?;
                origin.resize(p.steps.len(), "TopKGather2".to_string());
                continue;
            }
            if let Some(d) = p.deforms.remove(&step) {
                p.fused_deform(d)?;
                origin.resize(p.steps.len(), "DeformAttention".to_string());
                continue;
            }
            if let Some(a) = p.attention.remove(&step) {
                p.fused_attention(a)?;
                let short = "Attention".to_string();
                origin.resize(p.steps.len(), short);
                continue;
            }
            p.node(step).with_context(|| format!("node {} ({:?})", g.nodes[step].name, g.nodes[step].op))?;
            let op = format!("{:?}", g.nodes[step].op);
            let short = op.split([' ', '(', '{']).next().unwrap_or("");
            origin.resize(p.steps.len(), format!("{short} {}", g.nodes[step].name));
        }
        let mut outputs = vec![];
        for &o in &g.outputs {
            let (b, off) = p.flat(o)?;
            ensure!(off == 0, "graph output is a view at an offset");
            outputs.push((b, g.tensors[o].numel()));
        }
        // taking an output out of the layout it was computed in is a step of its own
        origin.resize(p.steps.len(), "output".into());
        // an int8 conv whose every reader takes its output from the int8 copy need not write it as f16
        if p.int8.is_some() && std::env::var("OJAS_INT8_KEEP_F16").is_err() {
            let g = p.g;
            for (i, y) in std::mem::take(&mut p.q8_written) {
                let root = p.q8_root(y);
                if g.outputs.contains(&y) || g.outputs.contains(&root) {
                    continue;
                }
                // readers of the tensor (or of the concat it is placed in) must all be int8 convs fed
                // from the copy; the concat that places it does no work of its own
                let ok = g.nodes.iter().enumerate().all(|(j, n)| {
                    let places = root != y && n.outputs.contains(&root);
                    places || (if root == y { !n.inputs.contains(&y) || p.q8_fed.contains(&(j, y)) } else { !n.inputs.contains(&y) && (!n.inputs.contains(&root) || p.q8_fed.contains(&(j, root))) })
                });
                let (readers_ok, direct) = (ok, true);
                if readers_ok && direct {
                    if let Step::Conv { plan, .. } = &mut p.steps[i] {
                        plan.q8_skip_f16();
                    }
                }
            }
        }
        if let Some(c) = &p.int8 {
            let (fed, own) = p.steps.iter().fold((0, 0), |(f, o), s| match s { Step::Conv { plan, .. } if plan.q8_on() => (f + 1, o), _ => (f, o) });
            let _ = own;
            eprintln!("int8: {fed} convolutions on int8 ({} scales read, {} shadow images)", c.scales.len(), p.shadows.len());
        }
        let Planner { sizes, mut kinds, mut steps, uploads, concat_copies, .. } = p;
        let input_storage = st;
        for &(b, _) in &outputs {
            kinds[b] = Kind::Persistent;
        }
        if std::env::var("OJAS_FUSE").map_or(true, |v| v != "0") {
            // the input buffer is filled by the first step; weights and outputs are persistent
            let mut keep: Vec<bool> = kinds.iter().map(|&k| k == Kind::Persistent).collect();
            (keep[stage], keep[ib]) = (true, true);
            uploads.iter().for_each(|&(b, _)| keep[b] = true);
            (steps, origin) = join_steps(&gpu, steps, origin, &sizes, &keep)?;
        }
        if std::env::var("OJAS_WIDE_STEPS").map_or(true, |v| v != "0") && gpu.has_kernel("cnn_add8_f16") {
            steps.iter_mut().for_each(widen);
        }
        let (map, sizes) = if std::env::var("OJAS_REUSE").map_or(true, |v| v != "0") {
            reuse_buffers(&steps, &sizes, &kinds, gpu.declares())
        } else {
            ((0..sizes.len()).collect(), sizes)
        };
        let mut steps = steps;
        for s in steps.iter_mut() {
            match s {
                Step::Conv { x, y, .. } => {
                    x.0 = map[x.0];
                    y.0 = map[y.0];
                }
                Step::Launch { bufs, .. } | Step::Joined { bufs, .. } => {
                    for b in bufs.iter_mut() {
                        b.0 = map[b.0];
                    }
                }
            }
        }
        let outputs: Vec<(usize, usize)> = outputs.into_iter().map(|(b, n)| (map[b], n)).collect();
        let uploads: Vec<(usize, Vec<f32>)> = uploads.into_iter().map(|(b, d)| (map[b], d)).collect();
        let (stage, ib) = (map[stage], map[ib]);
        // physical buffers that may live in the arena: used by a step, not
        // persistent (input stage, input, outputs, weights), not uploaded
        let mut phys_kind: Vec<Option<Kind>> = vec![None; sizes.len()];
        for (b, &k) in kinds.iter().enumerate() {
            let slot = &mut phys_kind[map[b]];
            if k == Kind::Persistent || slot.is_some_and(|s| s == Kind::Persistent) {
                *slot = Some(Kind::Persistent);
            } else {
                *slot = Some(k);
            }
        }
        let mut used = vec![false; sizes.len()];
        for s in &steps {
            match s {
                Step::Conv { x, y, .. } => {
                    used[x.0] = true;
                    used[y.0] = true;
                }
                Step::Launch { bufs, .. } | Step::Joined { bufs, .. } => bufs.iter().for_each(|b| used[b.0] = true),
            }
        }
        for (b, _) in &uploads {
            phys_kind[*b] = Some(Kind::Persistent);
        }
        let mut arena_off = vec![None; sizes.len()];
        let mut pads = vec![];
        let mut total = 0usize;
        if let Some(ar) = arena {
            for b in 0..sizes.len() {
                let Some(k) = phys_kind[b] else { continue };
                if k == Kind::Persistent || !used[b] {
                    continue;
                }
                total = total.div_ceil(256) * 256;
                arena_off[b] = Some(total as u64);
                total += sizes[b] * 2;
                if let Kind::Spatial { .. } = k {
                    pads.push((b, k));
                }
            }
            ar.reserve(total)?;
        }
        // one row per spatial arena buffer: offset (halves), n, hp, wp, cs, pad, h, w, c
        let mut rows: Vec<u32> = vec![];
        let mut most = 0usize;
        for &(b, k) in &pads {
            let Kind::Spatial { hp, wp, cs, n, pad, h, w, c } = k else { continue };
            ensure!(arena_off[b].unwrap() / 2 < u32::MAX as u64, "arena offset past 32 bits");
            rows.extend([(arena_off[b].unwrap() / 2) as usize, n, hp, wp, cs, pad, h, w, c].map(|v| v as u32));
            most = most.max(n * (h + 1 + if c < cs { h * w } else { 0 }));
        }
        let pad_tab = (!rows.is_empty()).then(|| {
            let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.upload_bytes(&bytes).map(|t| (t, (rows.len() / 9) as u32, (most.div_ceil(8) as u32).min(1024)))
        }).transpose()?;
        let mut bufs: Vec<G::Buf> = sizes
            .iter()
            .zip(&arena_off)
            .map(|(&n, off)| gpu.upload_f16(&vec![0.0; if off.is_some() { 1 } else { n }]))
            .collect();
        for (b, data) in uploads {
            bufs[b] = gpu.upload_f16(&data);
        }
        let tune = std::env::var("OJAS_AUTOTUNE").map_or(true, |v| v != "0");
        if tune && arena.is_none() {
            autotune(&gpu, &|i| (&bufs[i], 0), &mut steps)?;
        }
        Ok(GpuExecutor {
            gpu,
            bufs,
            arena_off,
            arena: arena.cloned(),
            pad_tab,
            arena_need: total,
            sizes,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            tuned: !tune || arena.is_none(),
            specialize_due: !tune && conv_spec_asked(),
            steps,
            input_stage: stage,
            input_numel,
            input_buf: ib,
            input_storage,
            batch: xs[0],
            output_shapes: g.outputs.iter().map(|&o| g.shape(o).to_vec()).collect(),
            outputs,
            concat_copies,
            profile: false,
            origin,
            graphs: HashMap::new(),
            op_times: HashMap::new(),
        })
    }

    /// Bytes of device memory held by activation + weight buffers and conv
    /// plans (arena members count the arena bytes they use, not the arena).
    pub fn device_bytes(&self) -> usize {
        let own: usize = self.bufs.iter().zip(&self.arena_off).filter(|(_, o)| o.is_none()).map(|(b, _)| G::buf_len(b)).sum();
        own + self.arena_bytes() + self.plan_bytes()
    }

    /// Bytes of the shared arena this executor uses (0 without one).
    pub fn arena_bytes(&self) -> usize {
        self.arena_need
    }

    /// Bytes held by conv plans (packed weights, GEMM weights, offset tables).
    pub fn plan_bytes(&self) -> usize {
        self.steps.iter().map(|s| if let Step::Conv { plan, .. } = s { GpuConv::device_bytes(plan) } else { 0 }).sum()
    }

    /// Upload `input` (NCHW f32, the graph's shape), run, return outputs (f32).
    pub fn run(&mut self, input: &[f32]) -> Result<Vec<Vec<f32>>> {
        ensure!(input.len() == self.input_numel, "input: {} elements, want {}", input.len(), self.input_numel);
        // in place: the recorded steps (and a captured graph) address this buffer
        let bytes: Vec<u8> = input.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
        self.gpu.write_bytes(&mut self.bufs[self.input_stage], 0, &bytes)?;
        self.forward()?;
        let mut outs = vec![];
        for &(b, n) in &self.outputs {
            let mut v = vec![0.0f32; n];
            self.gpu.read(&self.bufs[b], &mut v);
            outs.push(v);
        }
        Ok(outs)
    }

    pub fn gpu(&self) -> &G {
        &self.gpu
    }

    /// The padded-NHWC input buffer and its layout (one image per `img()`
    /// elements); fill it on the device and call `forward_device`.
    pub fn input(&self) -> (&G::Buf, Storage) {
        (&self.bufs[self.input_buf], self.input_storage)
    }

    /// Shape of graph output `i` (batch included).
    pub fn output_shapes(&self) -> &[Vec<usize>] {
        &self.output_shapes
    }

    pub fn output_shape(&self, i: usize) -> &[usize] {
        &self.output_shapes[i]
    }

    /// Batch the graph was planned for.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Forward from the padded input buffer (skips the host staging step).
    pub fn forward_device(&mut self) -> Result<()> {
        self.run_steps(1)
    }

    /// Device buffer of graph output `i` (contiguous, logical shape).
    pub fn output(&self, i: usize) -> &G::Buf {
        &self.bufs[self.outputs[i].0]
    }

    /// First `images` images of graph output `i`, as f32.
    pub fn read_output(&self, i: usize, images: usize) -> Result<Vec<f32>> {
        let (b, numel) = self.outputs[i];
        let per = numel / self.batch();
        let n = per * images.min(self.batch());
        let mut raw = vec![0u8; n * 2];
        self.gpu.read_bytes(&self.bufs[b], 0, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect())
    }

    /// Enqueue every step and sync once (the input stage already uploaded).
    pub fn forward(&mut self) -> Result<()> {
        self.run_steps(0)
    }

    /// Buffer `i` as (allocation, byte offset).
    fn buf(&self, i: usize) -> (&G::Buf, u64) {
        match (self.arena_off[i], &self.arena) {
            (Some(o), Some(a)) => (a.buf.get().expect("arena allocated before use"), o),
            _ => (&self.bufs[i], 0),
        }
    }

    /// Arena members: allocate the arena and autotune on first use. Returns
    /// whether the pad cells need re-zeroing (another member ran in between).
    fn claim(&mut self) -> Result<bool> {
        let Some(ar) = self.arena.clone() else { return Ok(false) };
        ar.get(&self.gpu)?;
        let rezero = ar.owner.swap(self.id, Ordering::Relaxed) != self.id;
        if !self.tuned {
            if rezero {
                let enc = self.gpu.begin();
                self.zero_pads(&enc)?;
                self.gpu.submit(enc)?;
            }
            let mut steps = std::mem::take(&mut self.steps);
            let r = autotune(&self.gpu, &|i| self.buf(i), &mut steps);
            self.steps = steps;
            r?;
            self.tuned = true;
            return Ok(false);
        }
        Ok(rezero)
    }

    /// Per-conv compiled geometry on or off (`OJAS_CONV_SPEC=1` turns it on after tuning).
    /// The tuned variants stay, so the two settings compute the same values. Call after a
    /// first forward; compiling takes a while the first time.
    pub fn set_specialized(&mut self, on: bool) -> Result<usize> {
        let n = specialize(&self.gpu, &mut self.steps, on)?;
        self.specialize_due = false;
        self.graphs.clear();
        Ok(n)
    }

    /// The variant of every conv, in step order, as [`Self::set_conv_variants`] takes them.
    /// Tuned once the first forward has run.
    pub fn conv_variants(&self) -> Vec<String> {
        self.steps.iter().filter_map(|s| if let Step::Conv { plan, .. } = s { Some(format!("{:?}", plan.variant())) } else { None }).collect()
    }

    /// Use these variants, one per conv in step order, and do not tune: for running one set of
    /// picks again, so that two runs compute with the same kernels. With `OJAS_CONV_SPEC=1`
    /// they are specialised before the next forward.
    pub fn set_conv_variants(&mut self, picks: &[String]) -> Result<()> {
        let convs = self.steps.iter().filter(|s| matches!(s, Step::Conv { .. })).count();
        ensure!(picks.len() == convs, "{} variants for {convs} convs", picks.len());
        // all found before any is set
        let mut found = Vec::with_capacity(convs);
        for s in &self.steps {
            if let Step::Conv { plan, .. } = s {
                let pick = &picks[found.len()];
                let v = plan.variants().into_iter().find(|v| format!("{v:?}") == *pick);
                found.push(v.with_context(|| format!("conv {}: no variant {pick}", found.len()))?);
            }
        }
        let mut found = found.into_iter();
        for s in self.steps.iter_mut() {
            if let Step::Conv { plan, .. } = s {
                plan.set_variant(found.next().expect("one per conv"));
            }
        }
        self.tuned = true;
        self.specialize_due = conv_spec_asked();
        self.graphs.clear();
        Ok(())
    }

    /// Enqueue one step; returns its kind for the profile.
    fn dispatch_step(&self, enc: &G::Enc, i: usize) -> Result<&'static str> {
        let s = &self.steps[i];
        let g = &self.gpu;
        Ok(match s {
            Step::Conv { plan, x, y, n, .. } => {
                let (xb, yb) = (self.buf(x.0), self.buf(y.0));
                plan.dispatch_at(g, enc, (xb.0, xb.1 + x.1), (yb.0, yb.1 + y.1), *n)?;
                if self.profile && std::env::var("OJAS_PROFILE_CONV").is_ok() {
                    // one row per geometry and variant (profiling only; the labels are few)
                    let c = plan.geom();
                    let mut label = format!("conv {}x{}x{}->{} k{}x{} s{} {:?}", c.h, c.w, c.cin, c.cout, c.kh, c.kw, c.sh, plan.variant());
                    if let Some(o) = std::env::var_os("OJAS_PROFILE_NODE").and(self.origin.get(i)) {
                        label = format!("{label} <- {o}");
                    }
                    return Ok(Box::leak(label.into_boxed_str()));
                }
                "conv"
            }
            Step::Joined { kernel, bufs, grid } => {
                let b: Vec<(&G::Buf, u64)> = bufs.iter().map(|&(i, o)| { let (b, base) = self.buf(i); (b, base + o) }).collect();
                g.launch_generated(kernel, &b, *grid)?;
                if let Some(o) = self.profile.then(|| std::env::var_os("OJAS_PROFILE_NODE")).flatten().and(self.origin.get(i)) {
                    return Ok(Box::leak(format!("joined <- {o}").into_boxed_str()));
                }
                "joined"
            }
            Step::Launch { name, bufs, consts, grid } => {
                let b: Vec<(&G::Buf, u64)> = bufs.iter().map(|&(i, o)| { let (b, base) = self.buf(i); (b, base + o) }).collect();
                g.dispatch(enc, name, &b, consts, *grid, [256, 1, 1])?;
                if let Some(o) = self.profile.then(|| std::env::var("OJAS_PROFILE_NODE").ok()).flatten().and(self.origin.get(i)) {
                    return Ok(Box::leak(format!("{name} <- {o}").into_boxed_str()));
                }
                name
            }
        })
    }

    /// Buffer `i` whole (or the channel slice at `off`), as a span of what a launch touches.
    fn span(&self, i: usize, lanes: Option<Lanes>, write: bool) -> Span<'_, G::Buf> {
        let (buf, start) = self.buf(i);
        Span { buf, start, len: self.sizes[i] as u64 * 2, lanes, write }
    }

    /// What the launches of step `i` read and write; `None`: not known. Buffers are taken as
    /// they are after reuse, so a buffer given to a second tensor shows up as the same bytes.
    fn access(&self, i: usize) -> Option<Vec<Span<'_, G::Buf>>> {
        let step = &self.steps[i];
        let mut spans: Vec<_> = touched(step)?.into_iter().map(|(b, lanes, write)| self.span(b, lanes, write)).collect();
        if let Step::Conv { plan, .. } = step {
            let tables = plan.tables();
            if tables.is_empty() {
                return None;
            }
            spans.extend(tables.into_iter().map(|buf| Span { buf, start: 0, len: G::buf_len(buf) as u64, lanes: None, write: false }));
        }
        Some(spans)
    }

    fn zero_pads(&self, enc: &G::Enc) -> Result<()> {
        if let Some((tab, rows, blocks)) = &self.pad_tab {
            let ar = self.arena.as_ref().unwrap().buf.get().expect("arena allocated before use");
            self.gpu.dispatch(enc, "cnn_zero_pad_f16", &[(ar, 0), (tab, 0)], &[], [*blocks, *rows, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    fn run_steps(&mut self, first: usize) -> Result<()> {
        let rezero = self.claim()?;
        if self.specialize_due {
            self.set_specialized(true)?;
        }
        let graphs = !self.profile && std::env::var("OJAS_CUDA_GRAPHS").map_or(true, |v| v != "0");
        if graphs {
            if rezero {
                let enc = self.gpu.begin();
                self.zero_pads(&enc)?;
                self.gpu.submit(enc)?;
            }
            if !self.graphs.contains_key(&first) {
                // record the steps once (the conv variants are tuned by now)
                let mut run = |enc: &G::Enc| -> Result<()> {
                    let declares = self.gpu.declares();
                    for i in first..self.steps.len() {
                        if declares {
                            self.gpu.declare(self.access(i).as_deref())?;
                        }
                        self.dispatch_step(enc, i)?;
                    }
                    if declares {
                        self.gpu.declare(None)?;
                    }
                    Ok(())
                };
                if let Some(gr) = self.gpu.capture(&mut run)? {
                    self.graphs.insert(first, gr);
                }
            }
            if let Some(gr) = self.graphs.get(&first) {
                return self.gpu.replay(gr);
            }
        }
        let g = &self.gpu;
        let mut enc = g.begin();
        if rezero && !graphs {
            self.zero_pads(&enc)?;
        }
        for i in first..self.steps.len() {
            let t0 = self.profile.then(std::time::Instant::now);
            let kind = self.dispatch_step(&enc, i)?;
            if let Some(t0) = t0 {
                g.submit(enc)?;
                enc = g.begin();
                let e = self.op_times.entry(kind).or_insert((0.0, 0));
                e.0 += t0.elapsed().as_secs_f64();
                e.1 += 1;
            }
        }
        g.submit(enc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table of what each kernel writes, against the CUDA source: exactly the pointers that
    /// are not `const`.
    #[cfg(feature = "cuda")]
    #[test]
    fn written_matches_the_kernel_signatures() {
        let source = ojas_cuda::kernels::family_source("cnn").unwrap();
        let mut listed = 0;
        for name in ojas_cuda::kernels::cnn::NAMES.iter().filter(|n| written(n).is_some()) {
            let at = source.find(&format!(" {name}(")).unwrap_or_else(|| panic!("no {name} in the source"));
            let rest = &source[at..];
            let params = &rest[rest.find('(').unwrap() + 1..rest.find(')').unwrap()];
            let writes: Vec<bool> = params.split(',').map(str::trim).filter(|p| p.contains('*')).map(|p| !p.starts_with("const ")).collect();
            assert_eq!(writes, written(name).unwrap(), "{name}({params})");
            listed += 1;
        }
        assert_eq!(listed, 52);
    }

    /// Two branches off one input, run interleaved, as a detector's heads are. Planned for
    /// overlapping, sharing buffers adds no waiting; planned tight, it does. Either way no
    /// two tensors alive at once share a buffer.
    #[cfg(feature = "cuda")]
    #[test]
    fn reuse_planned_for_overlap_adds_no_waiting() {
        type S = Step<ojas_cuda::CudaGpu>;
        let act = |x: usize, y: usize| -> S { Step::Launch { name: "cnn_act_f16", bufs: vec![(x, 0), (y, 0)], consts: vec![], grid: [1, 1, 1] } };
        // 0 -> 1 -> 2 -> 3 -> 4 and 0 -> 5 -> 6 -> 7 -> 8, then both ends are read
        let mut steps = vec![act(0, 1), act(0, 5)];
        for k in 1..4 {
            steps.push(act(k, k + 1));
            steps.push(act(k + 4, k + 5));
        }
        steps.push(Step::Launch { name: "cnn_matmul_f16", bufs: vec![(4, 0), (8, 0), (9, 0)], consts: vec![], grid: [1, 1, 1] });
        let sizes = vec![64; 10];
        let mut kinds = vec![Kind::Flat; 10];
        (kinds[0], kinds[9]) = (Kind::Persistent, Kind::Persistent);
        let stages = |map: &[usize], phys: &[usize]| {
            let regions: Vec<Vec<Region>> = steps
                .iter()
                .map(|s| touched(s).unwrap().into_iter().map(|(b, _, write)| {
                    let start = (map[b] as u64) << 40;
                    Region { start, end: start + phys[map[b]] as u64 * 2, lanes: None, write }
                }).collect())
                .collect();
            ojas_core::overlap::schedule(&regions.iter().map(|r| Some(r.as_slice())).collect::<Vec<_>>(), 8).len()
        };
        let (tight_map, tight) = reuse_buffers(&steps, &sizes, &kinds, false);
        let (map, apart) = reuse_buffers(&steps, &sizes, &kinds, true);
        let alone: Vec<usize> = (0..10).collect();
        assert_eq!(stages(&alone, &sizes), 5);
        assert_eq!(stages(&map, &apart), 5);
        assert!(stages(&tight_map, &tight) > 5);
        assert!(tight.len() <= apart.len() && apart.len() < sizes.len(), "{} {} buffers", tight.len(), apart.len());
        for (map, phys) in [(&tight_map, &tight), (&map, &apart)] {
            let alive = |b: usize| {
                let at: Vec<usize> = steps.iter().enumerate().filter(|(_, s)| touched(s).unwrap().iter().any(|t| t.0 == b)).map(|(i, _)| i).collect();
                (at[0], at[at.len() - 1])
            };
            for a in 0..10 {
                assert!(phys[map[a]] >= sizes[a]);
                for b in (0..a).filter(|&b| map[a] == map[b]) {
                    assert!(alive(a).0 > alive(b).1 || alive(b).0 > alive(a).1, "{a} and {b} share a buffer while both live");
                }
            }
        }
    }

    /// A kernel not in the table is waited for by all, and waits for all.
    #[cfg(feature = "cuda")]
    #[test]
    fn an_unlisted_kernel_is_a_barrier() {
        type S = Step<ojas_cuda::CudaGpu>;
        let launch = |name, x: usize, y: usize| -> S { Step::Launch { name, bufs: vec![(x, 0), (y, 0)], consts: vec![], grid: [1, 1, 1] } };
        let steps = [launch("cnn_act_f16", 0, 1), launch("cnn_new_f16", 2, 3), launch("cnn_act_f16", 4, 5)];
        assert!(touched(&steps[1]).is_none());
        assert_eq!(ancestors(&steps, &[8; 6]), [vec![0], vec![1], vec![3]]);
        // so is a listed one launched with another number of buffers
        assert!(touched(&S::Launch { name: "cnn_matmul_f16", bufs: vec![(0, 0), (1, 0)], consts: vec![], grid: [1, 1, 1] }).is_none());
    }

    #[test]
    fn channel_slices_of_a_conv() {
        assert_eq!(lanes(0, None), None);
        assert_eq!(lanes(0, Some((16, 16))), None);
        assert_eq!(lanes(32, Some((64, 16))), Some(Lanes { stride: 128, lo: 32, hi: 64 }));
        // a slice that does not lie within a pixel: the whole buffer
        assert_eq!(lanes(112, Some((64, 16))), None);
    }
}

#[cfg(test)]
mod placement {
    /// `OJAS_ATTN_MODEL=<file.onnx> cargo test -p ojas-vision placement -- --nocapture`: the
    /// concat inputs the planner places in their slot, and those a copy has to move.
    #[test]
    fn concat_inputs_placed_in_a_model() {
        let Ok(path) = std::env::var("OJAS_ATTN_MODEL") else { return };
        let m = ojas_formats::onnx::load(&path).unwrap();
        let binds = std::collections::HashMap::from([("batch".to_string(), 4usize)]);
        let mut g = crate::import(&m, &binds).unwrap();
        let stats = crate::passes::optimize(&mut g);
        println!("{} activations folded into their producer, {} nodes", stats.act_fusions, g.nodes.len());
        crate::passes::lower_for_gpu(&mut g);
        if let Ok(filter) = std::env::var("OJAS_DUMP_NODES") {
            for (i, n) in g.nodes.iter().enumerate().filter(|(_, n)| n.name.contains(&filter)) {
                let shapes = |v: &[usize]| v.iter().map(|&t| format!("{}{:?}", g.tensors[t].name.rsplit('/').next().unwrap_or(""), g.shape(t))).collect::<Vec<_>>().join(", ");
                println!("{i:4} {:?} [{}] -> [{}]  ({})", n.op, shapes(&n.inputs), shapes(&n.outputs), n.name.rsplit('/').next().unwrap_or(""));
            }
        }
        let place = super::plan_placement(&g);
        let (mut inputs, mut placed) = (0, 0);
        for n in g.nodes.iter().filter(|n| matches!(n.op, crate::ir::Op::Concat { axis: 1 }) && g.shape(n.outputs[0]).len() == 4) {
            for i in &n.inputs {
                inputs += 1;
                placed += place.contains_key(i) as usize;
            }
        }
        println!("{placed} of {} spatial concat inputs placed", inputs);
        if std::env::var("OJAS_EXPECT_PLACED").is_ok_and(|v| v.parse() == Ok(placed)) {
            return;
        }
    }
}
