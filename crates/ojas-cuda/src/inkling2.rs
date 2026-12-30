//! CUDA decoder for the `inkling2_loop` architecture (Inkling 2 Mini): `CudaInkling` implements
//! `ojas_core::Model`.
//!
//! ## The model
//!
//! 24 physical layers, the core `[loop.start, loop.end)` run `loop.count` times, so a token
//! visits 48 layers; every visit keeps its own KV cache and short-convolution state. Layers are
//! sliding-window (window `attention.sliding_window`) or full attention, told apart by their
//! tensors: a sliding layer has one `attn_norm`, a full one separate Q, K and V input norms and
//! input-dependent convolution taps.
//!
//! A layer visit:
//!
//! 1. The attention inputs: the current state mixed over the block outputs so far (attention
//!    over depth, one query on sliding layers, one each for Q, K and V on full ones). On the
//!    second and later passes of the core, each input is also blended with a message from the
//!    previous pass by its loop controller. Then the input norms.
//! 2. Q, K, V, the output gate, the relative query and the sink logit from those inputs. K and
//!    V pass through short convolutions; Q, K and the relative query are L2-clipped, V is
//!    RMS-normed; full layers scale Q and the relative query by the log-scaled position.
//! 3. Attention without RoPE: positions enter as a learned bias over the query-key distance,
//!    with a per-query sink logit and a zero logit in the softmax.
//! 4. The output gate, the output projection, its short convolution, and the residual, except
//!    at the first layer of a block, whose input starts the next block instead.
//! 5. The FFN input mixed over depth (and controlled on later passes), normed, and routed to 8
//!    of 128 experts (sigmoid router with a selection bias); the SITU activation; the weighted
//!    sum, its short convolution and the residual.
//!
//! The output mixes the final state over every block, norms it, applies the LM head, soft-caps
//! the logits and drops the padded vocabulary.
//!
//! ## Execution
//!
//! Every matrix is read in its file format by the native matvecs (`gemv_nat_*`, and
//! `ink_moe_*` for the experts, which index the selected expert on the device). The one-token
//! step is recorded once as a CUDA graph and replayed with the position and token in a small
//! control buffer, so a decode step is one graph launch.

use crate::kernels::inkling2 as kern;
use crate::kv_store::{KvOptions, KvSpill, KvType, SpillStore};
use crate::{CuBuf, CudaGpu};
use anyhow::{ensure, Context, Result};
use ojas_core::cancel::STREAM_CANCEL;
use ojas_core::quant_src::FORMATS;
use ojas_core::{KernelRuntime, Model};
use ojas_formats::gguf::Gguf;
use std::cell::{Cell, RefCell};
use std::sync::atomic::Ordering;

const HD: usize = 128;
const CONV: usize = 4;
const NREL: usize = 16;

/// A matrix in its file format, `n` rows of `k`.
struct QMat {
    buf: CuBuf,
    ty: u32,
    n: usize,
    k: usize,
}

/// One expert tensor: `ne` experts of `n` rows of `k`, `ebytes` apart.
struct Experts {
    buf: CuBuf,
    ty: u32,
    n: usize,
    k: usize,
    ebytes: usize,
}

/// The loop controller weights of a core layer, the four controllers (Q, K, V, FFN) stacked.
struct LoopCtl {
    /// `[4][n_embd]` message queries.
    msg_query: CuBuf,
    /// `[4][rank][2 n_embd]`.
    down: CuBuf,
    /// `[4][n_embd][rank]`.
    gain: CuBuf,
    /// `[4][n_embd][rank]`.
    forget: CuBuf,
    /// The three matrices again in f16, for the tensor-core GEMMs of prompt chunks.
    down16: CuBuf,
    gain16: CuBuf,
    forget16: CuBuf,
}

enum InNorm {
    /// Sliding-window layer: one norm for Q, K and V.
    Swa(CuBuf),
    /// Full-attention layer: Q, K and V norms.
    Full([CuBuf; 3]),
}

struct Layer {
    norm: InNorm,
    /// `[q | gate | rel | sink]` rows over the Q input.
    wqc: QMat,
    /// `[k | k taps]` (full layers carry the taps).
    wk: QMat,
    /// `[v | v taps]`, or `v` alone when the taps are another format.
    wv: QMat,
    vtaps: Option<QMat>,
    wo: QMat,
    kconv: CuBuf,
    vconv: CuBuf,
    attn_post_conv: CuBuf,
    ffn_post_conv: CuBuf,
    q_clip: CuBuf,
    rel_clip: CuBuf,
    rel_bias: CuBuf,
    /// `[Q][n_embd]` depth-mix queries of the attention input (Q = 1 or 3); none on layer 0.
    attn_res: Option<(CuBuf, usize)>,
    ffn_res: CuBuf,
    ffn_norm: CuBuf,
    router: CuBuf,
    router_bias: CuBuf,
    gate_up: Experts,
    down: Experts,
    lp: Option<LoopCtl>,
}

impl Layer {
    fn full(&self) -> bool { matches!(self.norm, InNorm::Full(_)) }
}

/// Device scratch, caches and the control row.
struct State {
    /// `[pos, token]`, read by the kernels so the recorded graph serves every step.
    ctl: CuBuf,
    cur: CuBuf,
    prelude: CuBuf,
    /// Normalized block outputs, `[6][n_embd]`.
    blocks: CuBuf,
    /// The previous pass's bank: its normalized later block, and its raw output.
    bank_block: CuBuf,
    bank_out: CuBuf,
    /// Depth-mixed rows, `[4][n_embd]`.
    mixed: CuBuf,
    /// Loop messages, `[4][n_embd]`.
    msgs: CuBuf,
    /// Attention inputs after control and norm, `[4][n_embd]`.
    inputs: CuBuf,
    ctl_gate: CuBuf,
    qc: CuBuf,
    kr: CuBuf,
    vr: CuBuf,
    qout: CuBuf,
    rout: CuBuf,
    att: CuBuf,
    tmp: CuBuf,
    router: CuBuf,
    ids: CuBuf,
    wts: CuBuf,
    gu: CuBuf,
    act: CuBuf,
    ey: CuBuf,
    logits: CuBuf,
    amax: CuBuf,
    /// Per visit: `[k 3 | v 3 | attn out 3 | ffn out 3]` past inputs per channel.
    conv: CuBuf,
    /// Every visit's device cache rows, one after another, in the K and V formats.
    kc: CuBuf,
    vc: CuBuf,
    kv: Vec<KvSlot>,
    /// Rows of positions past the device's share: those written this step or chunk (before
    /// they go to the spill store), and a staged range of those spilled earlier.
    wk: CuBuf,
    wv: CuBuf,
    rk: CuBuf,
    rv: CuBuf,
    /// Partial softmax of split decode attention: `[heads][parts]` maxima and sums, and their
    /// weighted values.
    parts: usize,
    pm: CuBuf,
    pl: CuBuf,
    po: CuBuf,
    /// Key summaries of the full-attention caches, `[cache][block][kv head][min, max][128]`
    /// f16; the block bounds and lists of decode (`[kv head]`) and of a prompt chunk
    /// (`[head][query block]`).
    summ: CuBuf,
    sc_dec: CuBuf,
    bl_dec: CuBuf,
    sc_pf: CuBuf,
    bl_pf: CuBuf,
}

/// Where one visit's cache lives.
#[derive(Clone, Copy, Debug)]
struct KvSlot {
    /// Device rows: positions `0..rows` of a full-attention cache, or a ring on a
    /// sliding-window one.
    rows: usize,
    k_off: u64,
    v_off: u64,
    full: bool,
    /// Byte offsets of the K and V rows of the spilled positions in the spill store.
    spill_k: usize,
    spill_v: usize,
    /// Index among the full-attention caches (their key summaries).
    gi: usize,
    /// Where kernels address the spilled K and V rows of a host store (0 without one).
    far_k: u64,
    far_v: u64,
}

pub struct CudaInkling {
    gpu: CudaGpu,
    d: usize,
    n_head: usize,
    n_kv: usize,
    n_expert: usize,
    n_used: usize,
    ff: usize,
    rank: usize,
    vocab: usize,
    vocab_padded: usize,
    eps: f32,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip: f32,
    alpha: f32,
    floor: u32,
    situ_beta: f32,
    situ_lbeta: f32,
    w_scale: f32,
    logit_cap: f32,
    block: usize,
    loop_start: usize,
    loop_end: usize,
    passes: usize,
    context: usize,
    embd: CuBuf,
    embd_norm: CuBuf,
    out_res: CuBuf,
    out_norm: CuBuf,
    head: QMat,
    layers: Vec<Layer>,
    st: RefCell<State>,
    /// Prompt-chunk scratch, allocated on the first chunk.
    batch: RefCell<Option<Batch>>,
    /// Partial sums of the chunk GEMMs: f16 (`OJAS_INKLING_GEMM` unset) or f32 (`exact`).
    hacc: bool,
    graph: RefCell<Option<crate::Recorded>>,
    profile: crate::KernelProfile,
    /// With `OJAS_LAUNCH_LOG=<file>`, every launch written there (and synced) before it runs.
    launch_log: Option<RefCell<std::fs::File>>,
    kv_opts: KvOptions,
    /// Positions of each full-attention cache held on the device; the rest are in `spill`.
    device_rows: usize,
    /// Positions per staged range of spilled rows (0 without a spill store).
    piece: usize,
    spill: Option<SpillStore>,
    /// Position of the step being recorded or run.
    host_pos: Cell<usize>,
    sparse: SparseOptions,
    /// Where kernels address a host spill store (0 without one): decoding reads and writes its
    /// rows in place.
    far_base: u64,
    /// Whether the key summaries are kept (block-sparse attention on, no disk spill store).
    summarized: bool,
    /// Summary blocks of a full-attention cache, and the entries of one block list.
    nblk: usize,
    lstride_dec: usize,
    lstride_pf: usize,
}

fn groups(n: usize, b: usize) -> u32 { n.div_ceil(b).max(1) as u32 }

/// Tokens per prompt chunk.
const CHUNK: usize = 512;

/// Device memory left free when the context is fitted: the CUDA graph, module loads, the
/// driver's own allocations, and the desktop when the device also drives a display (the driver
/// cannot recover from a hang when the display has no memory left).
const HEADROOM: usize = 2 << 30;

/// Most key splits of one head's decode attention.
const MAX_SPLITS: usize = 64;

/// Key splits of decode attention on sliding-window layers (a window of 1024 keys).
const SWA_SPLITS: usize = 4;

/// Target bytes of K and V rows per staged range of spilled positions.
const PIECE_BYTES: usize = 256 << 20;

/// Positions per block of the key summaries block-sparse attention selects by.
const SB: usize = 64;

/// Block-sparse attention on the full-attention visits: each query reads the first block, the
/// most recent `local` positions, and the blocks whose key summaries bound its score highest, up
/// to `decode_tokens` (one decoded token) or `prefill_tokens` (a block of 64 prompt queries)
/// positions of them. Up to that depth attention reads every key, as without it.
///
/// | variable                     | meaning                                       | default |
/// |------------------------------|-----------------------------------------------|---------|
/// | `OJAS_SPARSE_DECODE_TOKENS`  | chosen positions per decoded token, 0 off      | 8192    |
/// | `OJAS_SPARSE_PREFILL_TOKENS` | chosen positions per 64 prompt queries, 0 off  | 8192    |
/// | `OJAS_SPARSE_LOCAL`          | recent positions always read                  | 2048    |
///
/// The defaults retrieve a single fact from anywhere in a 125K-token prompt, with most of the
/// cache in host memory.
#[derive(Clone, Copy, Debug)]
pub struct SparseOptions {
    pub decode_tokens: usize,
    pub prefill_tokens: usize,
    pub local: usize,
}

/// The block size of `ink_rmsnorm4` and `ink_mix4`, a thread to four elements, when rows of `d`
/// floats at these byte offsets suit their 16-byte loads.
fn wide_rows(d: usize, offsets: &[u64]) -> Option<u32> {
    (d % 4 == 0 && offsets.iter().all(|o| o % 16 == 0)).then(|| (d / 4).next_multiple_of(32).clamp(32, 1024) as u32)
}

/// `ink_moe_q4k` loads its activations 16 bytes at a time: a view `offset` bytes into a buffer,
/// with experts `stride` floats apart, must keep every one of those loads aligned.
fn ensure_expert_x(offset: u64, stride: usize) -> Result<()> {
    ensure!(offset % 16 == 0 && stride % 4 == 0, "expert activations at byte {offset}, stride {stride}: not 16-byte aligned");
    Ok(())
}

impl SparseOptions {
    pub fn from_env() -> Result<SparseOptions> {
        let var = |k: &str, d: usize| -> Result<usize> {
            match std::env::var(k).ok().filter(|v| !v.is_empty()) {
                Some(v) => v.parse().with_context(|| format!("{k}={v}")),
                None => Ok(d),
            }
        };
        Ok(SparseOptions {
            decode_tokens: var("OJAS_SPARSE_DECODE_TOKENS", 8192)?,
            prefill_tokens: var("OJAS_SPARSE_PREFILL_TOKENS", 8192)?,
            local: var("OJAS_SPARSE_LOCAL", 2048)?,
        })
    }

    fn on(&self) -> bool { self.decode_tokens > 0 || self.prefill_tokens > 0 }
}

/// Scratch for one prompt chunk of up to [`CHUNK`] tokens. A buffer of several row sets holds
/// `CHUNK` rows per set (`[sets][CHUNK][width]`).
struct Batch {
    ids: CuBuf,
    cur: CuBuf,
    prelude: CuBuf,
    /// Normalized block outputs, `[8][CHUNK][n_embd]`.
    blocks: CuBuf,
    bank_block: CuBuf,
    bank_out: CuBuf,
    mixed: CuBuf,
    msgs: CuBuf,
    inputs: CuBuf,
    /// Controller inputs `[3][CHUNK][2 n_embd]`, their gates `[3][CHUNK][rank]`, and the gain and
    /// forget projections `[3][CHUNK][n_embd]`.
    xcat: CuBuf,
    gate: CuBuf,
    gain: CuBuf,
    forget: CuBuf,
    qc: CuBuf,
    kr: CuBuf,
    vr: CuBuf,
    vt: CuBuf,
    kconv: CuBuf,
    vconv: CuBuf,
    qout: CuBuf,
    rout: CuBuf,
    att: CuBuf,
    tmp: CuBuf,
    router: CuBuf,
    /// Chosen experts and weights, `[CHUNK][n_used]`.
    eids: CuBuf,
    wts: CuBuf,
    counts: CuBuf,
    offs: CuBuf,
    cursor: CuBuf,
    /// Row of each (token, choice) in the expert-grouped buffers below.
    slot: CuBuf,
    xg: CuBuf,
    gu: CuBuf,
    act: CuBuf,
    ey: CuBuf,
    /// Running softmax of chunk attention between key ranges, `[CHUNK][heads][132]`.
    run: CuBuf,
}

impl Batch {
    fn new(m: &CudaInkling) -> Result<Batch> {
        let f = |n: usize| m.gpu.alloc_bytes(n * 4);
        let (c, d, nh, kvw) = (CHUNK, m.d, m.n_head, m.n_kv * HD);
        let qcw = 2 * nh * HD + nh * NREL + nh;
        let sel = c * m.n_used;
        Ok(Batch {
            ids: f(c)?,
            cur: f(c * d)?,
            prelude: f(c * d)?,
            blocks: f(8 * c * d)?,
            bank_block: f(c * d)?,
            bank_out: f(c * d)?,
            mixed: f(4 * c * d)?,
            msgs: f(4 * c * d)?,
            inputs: f(4 * c * d)?,
            xcat: f(3 * c * 2 * d)?,
            gate: f(3 * c * m.rank)?,
            gain: f(3 * c * d)?,
            forget: f(3 * c * d)?,
            qc: f(c * qcw)?,
            kr: f(c * (kvw + 4 * m.n_kv))?,
            vr: f(c * (kvw + 4 * m.n_kv))?,
            vt: f(c * 4 * m.n_kv)?,
            kconv: f(c * kvw)?,
            vconv: f(c * kvw)?,
            qout: f(c * nh * HD)?,
            rout: f(c * nh * NREL)?,
            att: f(c * nh * HD)?,
            tmp: f(c * d)?,
            router: f(c * m.n_expert)?,
            eids: f(sel)?,
            wts: f(sel)?,
            counts: f(m.n_expert)?,
            offs: f(m.n_expert + 1)?,
            cursor: f(m.n_expert)?,
            slot: f(sel)?,
            xg: f(sel * d)?,
            gu: f(sel * 2 * m.ff)?,
            act: f(sel * m.ff)?,
            ey: f(sel * d)?,
            run: f(c * nh * 132)?,
        })
    }
}

impl CudaInkling {
    /// `y[m][N] = x[m][K] Â· Wáµ€` on the tensor cores, W read in its file format.
    fn gemm(&self, x: (&CuBuf, u64), w: &QMat, y: (&CuBuf, u64), m: usize) -> Result<()> {
        let name = match (w.ty, self.hacc) {
            (12, false) => "gemm_mm_q4k",
            (12, true) => "gemm_mm_q4k_h",
            (14, false) => "gemm_mm_q6k",
            (14, true) => "gemm_mm_q6k_h",
            (6, false) => "gemm_mm_q5_0",
            (6, true) => "gemm_mm_q5_0_h",
            (8, false) => "gemm_mm_q8_0",
            (8, true) => "gemm_mm_q8_0_h",
            (t, _) => anyhow::bail!("no chunk GEMM for tensor type {t}"),
        };
        self.k(name, &[x, (&w.buf, 0), y], &[w.k as u32, w.n as u32, 0, m as u32],
               [groups(w.n, 128), groups(m, 64), 1], [256, 1, 1])
    }

    /// `y[m][n] = x[m][k] Â· Wáµ€` for an f16 `W[n][k]`.
    fn gemm_f16(&self, x: (&CuBuf, u64), w: (&CuBuf, u64), y: (&CuBuf, u64), k: usize, n: usize, m: usize) -> Result<()> {
        self.k("gemm_mm_f16w", &[x, w, y], &[k as u32, n as u32, 0, m as u32], [groups(n, 128), groups(m, 64), 1], [256, 1, 1])
    }

    /// Every expert over the rows grouped to it (`offs`), at most `m` rows each.
    fn gemm_experts(&self, x: &CuBuf, e: &Experts, y: &CuBuf, offs: &CuBuf, m: usize) -> Result<()> {
        let name = match (e.ty, self.hacc) {
            (12, false) => "gemm_moe_q4k",
            (12, true) => "gemm_moe_q4k_h",
            (14, false) => "gemm_moe_q6k",
            (14, true) => "gemm_moe_q6k_h",
            (6, false) => "gemm_moe_q5_0",
            (6, true) => "gemm_moe_q5_0_h",
            (8, false) => "gemm_moe_q8_0",
            (8, true) => "gemm_moe_q8_0_h",
            (t, _) => anyhow::bail!("no expert GEMM for tensor type {t}"),
        };
        self.k(name, &[(x, 0), (&e.buf, 0), (y, 0), (offs, 0)], &[e.k as u32, e.n as u32, e.ebytes as u32],
               [groups(e.n, 128), groups(m, 64), self.n_expert as u32], [256, 1, 1])
    }

    fn copy_n(&self, a: (&CuBuf, u64), b: (&CuBuf, u64), n: usize) -> Result<()> {
        self.k("ink_copy", &[a, b], &[n as u32], [groups(n, 256), 1, 1], [256, 1, 1])
    }

    /// A chunk's short convolution of `x` (`xstride` apart per token) with its state at
    /// `state`, written or added (`accumulate`) to `out`, then the state advanced.
    #[allow(clippy::too_many_arguments)]
    fn conv_m(&self, x: (&CuBuf, u64), xstride: usize, taps: Option<((&CuBuf, u64), usize)>, w: &CuBuf,
              state: (&CuBuf, u64), out: (&CuBuf, u64), c: usize, m: usize, scale: f32, accumulate: bool) -> Result<()> {
        let (tp, ts) = taps.unwrap_or((x, 0));
        self.k("ink_conv_m", &[x, tp, (w, 0), state, out],
               &[c as u32, m as u32, xstride as u32, ts as u32, taps.is_some() as u32, scale.to_bits(), accumulate as u32],
               [groups(c, 128), m as u32, 1], [128, 1, 1])?;
        self.k("ink_conv_state", &[x, state], &[c as u32, m as u32, xstride as u32], [groups(c, 128), 1, 1], [128, 1, 1])
    }

    /// The loop controllers over a chunk: `out[j] = control(src + j src_stride, msg[c0 + j])`.
    #[allow(clippy::too_many_arguments)]
    fn control_b(&self, lp: &LoopCtl, b: &Batch, src: (&CuBuf, u64), src_stride: usize, c0: usize, n: usize,
                 out: &CuBuf, m: usize) -> Result<()> {
        let (d, r, c) = (self.d, self.rank, CHUNK);
        self.k("ink_ctrl_cat", &[src, (&b.msgs, 0), (&b.xcat, 0)], &[d as u32, c as u32, src_stride as u32, c0 as u32],
               [m as u32, n as u32, 1], [256, 1, 1])?;
        for j in 0..n {
            let ctl = c0 + j;
            let gate = (&b.gate, (j * c * r * 4) as u64);
            self.gemm_f16((&b.xcat, (j * c * 2 * d * 4) as u64), (&lp.down16, (ctl * r * 2 * d * 2) as u64), gate, 2 * d, r, m)?;
            self.gemm_f16(gate, (&lp.gain16, (ctl * d * r * 2) as u64), (&b.gain, (j * c * d * 4) as u64), r, d, m)?;
            self.gemm_f16(gate, (&lp.forget16, (ctl * d * r * 2) as u64), (&b.forget, (j * c * d * 4) as u64), r, d, m)?;
        }
        self.k("ink_ctrl_mix", &[src, (&b.msgs, 0), (&b.gain, 0), (&b.forget, 0), (out, 0)],
               &[d as u32, c as u32, src_stride as u32, c0 as u32], [groups(d, 256), m as u32, n as u32], [256, 1, 1])
    }

    /// One layer visit over a chunk of `m` tokens at positions `base..`.
    fn visit_b(&self, st: &State, b: &Batch, v: &Visit, blocks: &mut Vec<usize>, m: usize, base: usize) -> Result<()> {
        let l = &self.layers[v.layer];
        let (d, c) = (self.d, CHUNK);
        let set = |j: usize| (j * c * d * 4) as u64;
        let full = l.full();
        let eps = self.eps.to_bits();

        // attention inputs: row sets of b.inputs for Q, K and V
        let (mut src, mut src_stride): ((&CuBuf, u64), usize) = ((&b.cur, 0), 0);
        if let Some((q, nq)) = &l.attn_res {
            self.mix_m((&b.blocks, 0), blocks, (&b.cur, 0), q, *nq, (&b.mixed, 0), m, c)?;
            src = (&b.mixed, 0);
            src_stride = if full { c * d } else { 0 };
        }
        let (iq, ik, iv);
        if v.controlled {
            let lp = l.lp.as_ref().context("controlled visit without loop weights")?;
            self.mix_m((&b.bank_block, 0), &[0], (&b.bank_out, 0), &lp.msg_query, 4, (&b.msgs, 0), m, c)?;
            self.control_b(lp, b, src, src_stride, 0, 3, &b.inputs, m)?;
            let (w0, w1, w2) = match &l.norm { InNorm::Swa(w) => (w, w, w), InNorm::Full([a, bb, cc]) => (a, bb, cc) };
            self.k("ink_rmsnorm3", &[(&b.inputs, 0), (w0, 0), (w1, 0), (w2, 0), (&b.inputs, 0)],
                   &[d as u32, eps, (c * d) as u32, c as u32], [3, m as u32, 1], [256, 1, 1])?;
            (iq, ik, iv) = (set(0), set(1), set(2));
        } else {
            match &l.norm {
                InNorm::Swa(w) => {
                    self.rmsnorm(src, Some(w), (&b.inputs, 0), m, self.eps)?;
                    (iq, ik, iv) = (set(0), set(0), set(0));
                }
                InNorm::Full([a, bb, cc]) => {
                    self.k("ink_rmsnorm3", &[src, (a, 0), (bb, 0), (cc, 0), (&b.inputs, 0)],
                           &[d as u32, eps, src_stride as u32, c as u32], [3, m as u32, 1], [256, 1, 1])?;
                    (iq, ik, iv) = (set(0), set(1), set(2));
                }
            }
        }

        // projections, convolutions, the cache write and attention
        let kvw = self.n_kv * HD;
        self.gemm((&b.inputs, iq), &l.wqc, (&b.qc, 0), m)?;
        self.gemm((&b.inputs, ik), &l.wk, (&b.kr, 0), m)?;
        self.gemm((&b.inputs, iv), &l.wv, (&b.vr, 0), m)?;
        if let Some(vt) = &l.vtaps {
            self.gemm((&b.inputs, iv), vt, (&b.vt, 0), m)?;
        }
        let conv_off = (v.slot * self.conv_per_slot() * 4) as u64;
        let s = st.kv[v.slot];
        let (kt, vt) = self.kv_codes();
        // a chunk past the device's share is written to the staging rows, then spilled
        let spilled = s.full && self.spilled(base);
        let (kw, vw, wrows, wbase) = if spilled {
            ((&st.wk, 0), (&st.wv, 0), CHUNK, base)
        } else {
            ((&st.kc, s.k_off), (&st.vc, s.v_off), s.rows, 0)
        };
        let scale = if full { 1.0f32 / 3.0 } else { 1.0 / 5f32.sqrt() };
        let ktaps = full.then_some(((&b.kr, (kvw * 4) as u64), l.wk.n));
        self.conv_m((&b.kr, 0), l.wk.n, ktaps, &l.kconv, (&st.conv, conv_off), (&b.kconv, 0), kvw, m, scale, false)?;
        let vtaps = full.then(|| match &l.vtaps {
            Some(vt) => ((&b.vt, 0u64), vt.n),
            None => ((&b.vr, (kvw * 4) as u64), l.wv.n),
        });
        self.conv_m((&b.vr, 0), l.wv.n, vtaps, &l.vconv, (&st.conv, conv_off + (kvw * 3 * 4) as u64), (&b.vconv, 0),
                    kvw, m, scale, false)?;
        let qcw = l.wqc.n;
        self.k("ink_kv_fin",
               &[(&b.kconv, 0), (&b.vconv, 0), (&b.qc, 0), (&l.q_clip, 0), (&l.rel_clip, 0), kw, vw,
                 (&b.qout, 0), (&b.rout, 0)],
               &[self.n_kv as u32, self.n_head as u32, qcw as u32, base as u32, full as u32, eps,
                 self.qk_clip.to_bits(), self.rel_clip.to_bits(), self.alpha.to_bits(), self.floor, wrows as u32,
                 wbase as u32, kt, vt, self.kv_rot()],
               [(2 * self.n_kv + self.n_head) as u32, m as u32, 1], [HD as u32, 1, 1])?;
        // a chunk past the device's share reads the host store's rows in place when sparse
        let list = full && self.summarized && self.sparse.prefill_tokens > 0 && (!spilled || self.far_base != 0);
        if full && self.summarized {
            self.summarize(st, &s, kw, wrows, wbase, base, m, false, false)?;
        }
        if list {
            self.k("ink_sel_pf", &[(&b.qout, 0), (&st.summ, (s.gi * self.nblk * self.n_kv * 512) as u64), (&st.sc_pf, 0),
                                   (&st.bl_pf, 0)],
                   &[self.n_head as u32, self.n_kv as u32, base as u32, m as u32,
                     self.sparse.prefill_tokens.div_ceil(SB) as u32, self.sparse.local as u32, self.lstride_pf as u32,
                     self.nblk as u32],
                   [self.n_head as u32, groups(m, 64), 1], [256, 1, 1])?;
        }
        let window = if full { 0 } else { self.window as u32 };
        let extent = if full { self.extent } else { self.window } as u32;
        // (keys, ring rows, ring base, first and end position) of every launch; the running
        // softmax carries from one to the next and the last finishes it
        type Part<'a> = (((&'a CuBuf, u64), (&'a CuBuf, u64)), usize, usize, usize, usize);
        let dev = ((&st.kc, s.k_off), (&st.vc, s.v_off));
        let mut parts: Vec<Part> = Vec::new();
        if !spilled {
            parts.push((dev, s.rows, 0, 0, u32::MAX as usize));
        } else if list {
            parts.push((((&st.wk, 0), (&st.wv, 0)), CHUNK, base, 0, u32::MAX as usize));
        } else {
            parts.push((dev, s.rows, 0, 0, self.device_rows));
            let mut p0 = self.device_rows;
            while p0 < base {
                let n = self.piece.min(base - p0);
                parts.push((((&st.rk, 0), (&st.rv, 0)), self.piece, p0, p0, p0 + n));
                p0 += n;
            }
            parts.push((((&st.wk, 0), (&st.wv, 0)), CHUNK, base, base, base + m));
        }
        let last = parts.len() - 1;
        let far = if spilled && list { self.far_consts(&s) } else { [0, 0, 0, 0, 0] };
        for (i, ((kc, vc), rows, kbase, jlo, jhi)) in parts.into_iter().enumerate() {
            if kc.0 as *const CuBuf == &st.rk as *const CuBuf {
                self.stage(st, &s, jlo, jhi - jlo)?;
            }
            self.k("ink_attn_tc",
                   &[(&b.qout, 0), (&b.rout, 0), (&b.qc, 0), kc, vc, (&l.rel_bias, 0), (&b.att, 0), (&b.run, 0),
                     (&st.bl_pf, 0), dev.0, dev.1],
                   &[self.n_head as u32, self.n_kv as u32, window, extent, base as u32, m as u32, qcw as u32,
                     rows as u32, kbase as u32, jlo as u32, jhi.min(u32::MAX as usize) as u32, (i > 0) as u32,
                     (i == last) as u32, kt, vt, if list { self.lstride_pf as u32 } else { 0 }, self.kv_rot() >> 1,
                     far[0], far[1], far[2], far[3], far[4]],
                   [self.n_head as u32, groups(m, 64), 1], [128, 1, 1])?;
        }
        if self.kv_rot() & 2 != 0 {
            self.k("ink_unrot", &[(&b.att, 0), (&b.qc, 0)], &[self.n_head as u32, qcw as u32],
                   [self.n_head as u32, m as u32, 1], [HD as u32, 1, 1])?;
        }
        if spilled {
            self.spill_rows(st, &s, base, m)?;
        }
        self.gemm((&b.att, 0), &l.wo, (&b.tmp, 0), m)?;

        // the attention output's convolution, and the residual or a new block
        let attn_conv = conv_off + (2 * kvw * (CONV - 1) * 4) as u64;
        let boundary = v.ip % self.block == 0;
        if boundary {
            let idx = blocks.len();
            self.rmsnorm((&b.cur, 0), None, (&b.blocks, set(idx)), m, 1e-6)?;
            blocks.push(idx);
        }
        self.conv_m((&b.tmp, 0), d, None, &l.attn_post_conv, (&st.conv, attn_conv), (&b.cur, 0), d, m, 1.0 / 5f32.sqrt(), !boundary)?;

        // FFN input
        self.mix_m((&b.blocks, 0), blocks, (&b.cur, 0), &l.ffn_res, 1, (&b.mixed, 0), m, c)?;
        let mut fin = (&b.mixed, 0u64);
        if v.controlled {
            let lp = l.lp.as_ref().unwrap();
            self.control_b(lp, b, (&b.mixed, 0), 0, 3, 1, &b.inputs, m)?;
            fin = (&b.inputs, 0);
        }
        let xin = (&b.inputs, set(3));
        self.rmsnorm(fin, Some(&l.ffn_norm), xin, m, self.eps)?;

        // routing, the experts over their grouped rows, and the weighted sum
        let (ne, k) = (self.n_expert, self.n_used);
        self.k("ink_gemm_f32", &[xin, (&l.router, 0), (&b.router, 0)], &[d as u32, ne as u32, m as u32],
               [groups(ne, 64), groups(m, 64), 1], [16, 16, 1])?;
        self.k("ink_topk", &[(&b.router, 0), (&l.router_bias, 0), (&b.eids, 0), (&b.wts, 0)],
               &[ne as u32, k as u32, self.w_scale.to_bits()], [m as u32, 1, 1], [32, 1, 1])?;
        let total = m * k;
        self.gpu.zero_bytes(&b.counts, 0, ne * 4)?;
        self.k("ink_moe_count", &[(&b.eids, 0), (&b.counts, 0)], &[total as u32], [groups(total, 256), 1, 1], [256, 1, 1])?;
        self.k("ink_moe_scan", &[(&b.counts, 0), (&b.offs, 0), (&b.cursor, 0)], &[ne as u32], [1, 1, 1], [32, 1, 1])?;
        self.k("ink_moe_assign", &[(&b.eids, 0), (&b.cursor, 0), (&b.slot, 0)], &[total as u32], [groups(total, 256), 1, 1], [256, 1, 1])?;
        self.k("ink_moe_gather", &[xin, (&b.slot, 0), (&b.xg, 0)], &[d as u32, k as u32], [total as u32, 1, 1], [256, 1, 1])?;
        self.gemm_experts(&b.xg, &l.gate_up, &b.gu, &b.offs, m)?;
        self.k("ink_situ", &[(&b.gu, 0), (&b.act, 0)],
               &[self.ff as u32, (total * self.ff) as u32, self.situ_beta.to_bits(), self.situ_lbeta.to_bits()],
               [groups(total * self.ff, 256), 1, 1], [256, 1, 1])?;
        self.gemm_experts(&b.act, &l.down, &b.ey, &b.offs, m)?;
        self.k("ink_moe_combine", &[(&b.ey, 0), (&b.wts, 0), (&b.slot, 0), (&b.tmp, 0)], &[d as u32, k as u32],
               [groups(d, 256), m as u32, 1], [256, 1, 1])?;
        let ffn_conv = conv_off + ((2 * kvw + d) * (CONV - 1) * 4) as u64;
        self.conv_m((&b.tmp, 0), d, None, &l.ffn_post_conv, (&st.conv, ffn_conv), (&b.cur, 0), d, m, 1.0 / 5f32.sqrt(), true)
    }

    /// A chunk of `m` tokens (`b.ids`) at `base..`: their caches and convolution states. No logits:
    /// the caller decodes from the token after the chunk.
    fn chunk_body(&self, st: &State, b: &Batch, m: usize, base: usize) -> Result<()> {
        let d = self.d;
        let rows = m * d;
        self.k("ink_embed_q4k", &[(&self.embd, 0), (&b.ids, 0), (&self.embd_norm, 0), (&b.cur, 0)],
               &[d as u32, self.eps.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
        let mut blocks: Vec<usize> = Vec::new();
        let mut prelude_blocks = 0;
        let core = self.loop_end - self.loop_start;
        for (i, v) in self.visits().iter().enumerate() {
            let in_core = v.layer >= self.loop_start && v.layer < self.loop_end;
            if in_core && v.ip == self.loop_start {
                let pass = (i - self.loop_start) / core;
                if pass == 0 {
                    self.copy_n((&b.cur, 0), (&b.prelude, 0), rows)?;
                    prelude_blocks = blocks.len();
                } else {
                    let bank: Vec<usize> = blocks[prelude_blocks + 1..].to_vec();
                    ensure!(bank.len() == 1, "the loop bank holds {} blocks; one is supported", bank.len());
                    self.copy_n((&b.blocks, (bank[0] * CHUNK * d * 4) as u64), (&b.bank_block, 0), rows)?;
                    self.copy_n((&b.cur, 0), (&b.bank_out, 0), rows)?;
                    self.copy_n((&b.prelude, 0), (&b.cur, 0), rows)?;
                    blocks.truncate(prelude_blocks);
                }
            }
            self.visit_b(st, b, v, &mut blocks, m, base)?;
        }
        Ok(())
    }

    /// Prompt tokens at `base..` through the chunked path, [`CHUNK`] at a time.
    pub fn prefill_chunks(&self, tokens: &[u32], base: usize) -> Result<()> {
        ensure!(base + tokens.len() <= self.context, "prompt ends past the context of {}", self.context);
        if self.batch.borrow().is_none() {
            *self.batch.borrow_mut() = Some(Batch::new(self)?);
        }
        // a chunk lies wholly on one side of the device's share
        let mut done = 0;
        while done < tokens.len() {
            let p = base + done;
            let mut n = CHUNK.min(tokens.len() - done);
            if p < self.device_rows { n = n.min(self.device_rows - p); }
            let chunk = &tokens[done..done + n];
            {
                let mut bm = self.batch.borrow_mut();
                let b = bm.as_mut().unwrap();
                let bytes: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
                self.gpu.write_bytes(&mut b.ids, 0, &bytes)?;
            }
            let st = self.st.borrow();
            let bm = self.batch.borrow();
            self.chunk_body(&st, bm.as_ref().unwrap(), n, p)?;
            done += n;
        }
        self.gpu.sync()
    }

    /// Prompt tokens at `base..` one decode step each: the reference the chunked path is
    /// checked against.
    pub fn prefill_sequential(&self, tokens: &[u32], base: usize) -> Result<()> {
        for (i, &t) in tokens.iter().enumerate() {
            self.step(t, base + i)?;
        }
        Ok(())
    }
}


/// One visit of a physical layer.
struct Visit {
    layer: usize,
    /// Index within the logical stack, for the block boundary rule.
    ip: usize,
    /// KV cache and convolution state slot.
    slot: usize,
    /// Whether the loop controllers run (passes after the first).
    controlled: bool,
}

impl CudaInkling {
    /// Load the model with a cache for `context` positions, or with `context == 0` the most
    /// that fits in the device memory left after the weights and scratch, up to the trained
    /// context. The cache options come from the `OJAS_KV_*` variables ([`KvOptions::from_env`]).
    pub fn load(g: &mut Gguf, context: usize) -> Result<CudaInkling> {
        Self::load_with(g, context, KvOptions::from_env()?)
    }

    /// [`Self::load`] with the cache formats and spill store given.
    pub fn load_with(g: &mut Gguf, context: usize, kv: KvOptions) -> Result<CudaInkling> {
        let arch = g.arch();
        ensure!(arch == "inkling2_loop", "CudaInkling runs inkling2_loop; got {arch}");
        let mut gpu = CudaGpu::new(0)?;
        for fam in ["gemv", "gemm_q", "inkling2"] {
            gpu.ensure_family(fam).with_context(|| format!("compiling CUDA family {fam}"))?;
        }
        let a = |k: &str| format!("inkling2_loop.{k}");
        let mu = |g: &Gguf, k: &str| -> Result<usize> { g.meta_u32(&a(k)).map(|v| v as usize).with_context(|| format!("missing {}", a(k))) };
        let mf = |g: &Gguf, k: &str| -> Result<f32> { g.meta_f32(&a(k)).with_context(|| format!("missing {}", a(k))) };
        let d = mu(g, "embedding_length")?;
        let n_layers = mu(g, "block_count")?;
        let n_head = g.int_arr(&a("attention.head_count")).and_then(|v| v.first().copied()).map(|v| v as usize)
            .or_else(|| g.meta_u32(&a("attention.head_count")).map(|v| v as usize)).context("head count")?;
        let n_kv = g.int_arr(&a("attention.head_count_kv")).and_then(|v| v.first().copied()).map(|v| v as usize)
            .or_else(|| g.meta_u32(&a("attention.head_count_kv")).map(|v| v as usize)).context("kv head count")?;
        ensure!(mu(g, "attention.key_length")? == HD && n_head * HD <= 4096 && n_head % n_kv == 0 && n_head / n_kv <= 4,
                "unsupported attention shape");
        ensure!(mu(g, "shortconv.l_cache")? == CONV && mu(g, "attention.relative_length")? == NREL, "unsupported convolution or relative width");
        ensure!(g.meta_bool(&a("loop.varying")) != Some(true), "a varying loop count is not supported");
        let me = Self {
            d,
            n_head,
            n_kv,
            n_expert: mu(g, "expert_count")?,
            n_used: mu(g, "expert_used_count")?,
            ff: mu(g, "expert_feed_forward_length")?,
            rank: mu(g, "loop.gate_rank")?,
            vocab: mu(g, "vocab_size_unpadded")?,
            vocab_padded: mu(g, "vocab_size")?,
            eps: mf(g, "attention.layer_norm_rms_epsilon")?,
            window: mu(g, "attention.sliding_window")?,
            extent: mu(g, "attention.relative_extent")?,
            qk_clip: mf(g, "attention.qk_clip")?,
            rel_clip: mf(g, "attention.relative_clip")?,
            alpha: mf(g, "attention.log_scale_alpha")?,
            floor: mu(g, "attention.log_scale_floor")? as u32,
            situ_beta: mf(g, "activation.situ_beta")?,
            situ_lbeta: mf(g, "activation.situ_linear_beta")?,
            w_scale: mf(g, "expert_weights_scale").unwrap_or(1.0),
            logit_cap: mf(g, "final_logit_softcapping").unwrap_or(0.0),
            block: mu(g, "attn_res.block_size")?,
            loop_start: mu(g, "loop.start")?,
            loop_end: mu(g, "loop.end")?,
            passes: mu(g, "loop.count")?,
            context,
            embd: gpu.alloc_bytes(1)?,
            embd_norm: gpu.alloc_bytes(1)?,
            out_res: gpu.alloc_bytes(1)?,
            out_norm: gpu.alloc_bytes(1)?,
            head: QMat { buf: gpu.alloc_bytes(1)?, ty: 0, n: 0, k: 0 },
            layers: Vec::new(),
            st: RefCell::new(State::empty(&gpu)?),
            batch: RefCell::new(None),
            hacc: std::env::var("OJAS_INKLING_GEMM").map(|v| v != "exact").unwrap_or(true),
            graph: RefCell::new(None),
            profile: crate::KernelProfile::from_env(),
            launch_log: match std::env::var_os("OJAS_LAUNCH_LOG") {
                Some(p) => Some(RefCell::new(std::fs::File::create(p)?)),
                None => None,
            },
            kv_opts: kv,
            device_rows: 0,
            piece: 0,
            spill: None,
            host_pos: Cell::new(0),
            sparse: SparseOptions::from_env()?,
            far_base: 0,
            summarized: false,
            nblk: 0,
            lstride_dec: 0,
            lstride_pf: 0,
            gpu,
        };
        ensure!(me.n_used <= 16 && me.n_expert <= 256, "router limits: at most 16 of 256 experts");
        ensure!(me.loop_start % me.block == 0 && me.loop_end % me.block == 0 && me.loop_end <= n_layers, "loop core must align with the blocks");
        me.finish_load(g, n_layers)
    }

    fn finish_load(mut self, g: &mut Gguf, n_layers: usize) -> Result<Self> {
        let (embd, embd_norm, out_res, out_norm, head, layers) = self.read_weights(g, n_layers)?;
        (self.embd, self.embd_norm, self.out_res, self.out_norm, self.head, self.layers) = (embd, embd_norm, out_res, out_norm, head, layers);
        let trained = g.meta_u32("inkling2_loop.context_length").map(|v| v as usize).unwrap_or(usize::MAX);
        *self.batch.borrow_mut() = Some(Batch::new(&self)?);
        self.size_cache(trained)?;
        *self.st.borrow_mut() = State::new(&self)?;
        Ok(self)
    }

    #[allow(clippy::type_complexity)]
    fn read_weights(&self, g: &mut Gguf, n_layers: usize) -> Result<(CuBuf, CuBuf, CuBuf, CuBuf, QMat, Vec<Layer>)> {
        let gpu = &self.gpu;
        let (d, nh) = (self.d, self.n_head);
        let f32buf = |g: &mut Gguf, name: &str| -> Result<CuBuf> {
            let (_, ty, b) = g.read_tensor_raw(name).with_context(|| format!("reading {name}"))?;
            ensure!(ty == 0, "{name}: expected F32, found type {ty}");
            gpu.upload_bytes(&b)
        };
        let raw = |g: &mut Gguf, name: &str| -> Result<(u32, Vec<u64>, Vec<u8>)> {
            let (dims, ty, b) = g.read_tensor_raw(name).with_context(|| format!("reading {name}"))?;
            Ok((ty, dims, b))
        };
        // rows of several same-format tensors over one input, stacked into one matrix
        let qmat = |g: &mut Gguf, names: &[String]| -> Result<QMat> {
            let (mut bytes, mut n, mut k0, mut ty0) = (Vec::new(), 0usize, None, None);
            for name in names {
                let (ty, dims, b) = raw(g, name)?;
                let k = dims[0] as usize;
                ensure!(k0.is_none_or(|v| v == k) && ty0.is_none_or(|v| v == ty), "{name}: shape or format differs from its group");
                ensure!(FORMATS.iter().any(|f| f.ty == ty), "{name}: no native matvec for type {ty}");
                n += dims.get(1).copied().unwrap_or(1) as usize;
                bytes.extend_from_slice(&b);
                k0 = Some(k);
                ty0 = Some(ty);
            }
            Ok(QMat { buf: gpu.upload_bytes(&bytes)?, ty: ty0.unwrap(), n, k: k0.unwrap() })
        };
        let experts = |g: &mut Gguf, name: &str| -> Result<Experts> {
            let (ty, dims, b) = raw(g, name)?;
            ensure!(kern::moe_entry(ty).is_some(), "{name}: no expert matvec for type {ty}");
            let (k, n, ne) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
            ensure!(b.len() % ne == 0, "{name}: {} bytes over {ne} experts", b.len());
            Ok(Experts { ebytes: b.len() / ne, buf: gpu.upload_bytes(&b)?, ty, n, k })
        };
        let t = |il: usize, s: &str| format!("blk.{il}.{s}.weight");

        let (_, emb_dims, emb) = raw(g, "token_embd.weight")?;
        ensure!(g.tensors["token_embd.weight"].ggml_type == 12 && emb_dims[0] as usize == d && d % 256 == 0 && d <= 4096,
                "token_embd must be Q4_K over a 256-aligned width");
        let embd = gpu.upload_bytes(&emb)?;
        drop(emb);
        let embd_norm = f32buf(g, "token_embd_norm.weight")?;
        let out_res = f32buf(g, "output_res_query.weight")?;
        let out_norm = f32buf(g, "output_norm.weight")?;
        let head = qmat(g, &["output.weight".to_string()])?;
        let mut layers = Vec::with_capacity(n_layers);
        ensure!(head.n == self.vocab_padded && self.vocab <= self.vocab_padded, "LM head rows differ from the vocabulary");

        for il in 0..n_layers {
            let present: std::collections::HashSet<&str> = ["attn_q_inp_norm", "attn_res_query", "loop_msg_query"]
                .into_iter().filter(|s| g.tensors.contains_key(&t(il, s))).collect();
            let has = |s: &str| present.contains(s);
            let full = has("attn_q_inp_norm");
            let norm = if full {
                InNorm::Full([f32buf(g, &t(il, "attn_q_inp_norm"))?, f32buf(g, &t(il, "attn_k_inp_norm"))?, f32buf(g, &t(il, "attn_v_inp_norm"))?])
            } else {
                InNorm::Swa(f32buf(g, &t(il, "attn_norm"))?)
            };
            let wqc = qmat(g, &[t(il, "attn_q"), t(il, "attn_gate"), t(il, "attn_rel"), t(il, "attn_sink_proj")])?;
            ensure!(wqc.n == 2 * nh * HD + nh * NREL + nh, "blk.{il}: Q projections have {} rows", wqc.n);
            let wk = if full { qmat(g, &[t(il, "attn_k"), t(il, "attn_k_conv_proj")])? } else { qmat(g, &[t(il, "attn_k")])? };
            let (wv, vtaps) = if !full {
                (qmat(g, &[t(il, "attn_v")])?, None)
            } else if g.tensors[&t(il, "attn_v")].ggml_type == g.tensors[&t(il, "attn_v_conv_proj")].ggml_type {
                (qmat(g, &[t(il, "attn_v"), t(il, "attn_v_conv_proj")])?, None)
            } else {
                (qmat(g, &[t(il, "attn_v")])?, Some(qmat(g, &[t(il, "attn_v_conv_proj")])?))
            };
            let attn_res = if has("attn_res_query") {
                let q = g.tensors[&t(il, "attn_res_query")].dims.get(1).copied().unwrap_or(1) as usize;
                Some((f32buf(g, &t(il, "attn_res_query"))?, q))
            } else { None };
            let lp = if has("loop_msg_query") {
                let cat = |g: &mut Gguf, s: &str| -> Result<(CuBuf, CuBuf)> {
                    let mut all = Vec::new();
                    for c in ["q", "k", "v", "ffn"] {
                        let (ty, _, b) = raw(g, &t(il, &format!("loop_{c}_ctrl_{s}")))?;
                        ensure!(ty == 0, "blk.{il}: loop controller {c} {s} is not F32");
                        all.extend_from_slice(&b);
                    }
                    let half: Vec<u8> = all.chunks_exact(4)
                        .flat_map(|c| half::f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits().to_le_bytes())
                        .collect();
                    Ok((gpu.upload_bytes(&all)?, gpu.upload_bytes(&half)?))
                };
                let ((down, down16), (gain, gain16), (forget, forget16)) = (cat(g, "down")?, cat(g, "gain")?, cat(g, "forget")?);
                Some(LoopCtl { msg_query: f32buf(g, &t(il, "loop_msg_query"))?, down, gain, forget, down16, gain16, forget16 })
            } else { None };
            let layer = Layer {
                norm,
                wqc,
                wk,
                wv,
                vtaps,
                wo: qmat(g, &[t(il, "attn_output")])?,
                kconv: f32buf(g, &t(il, "attn_k_conv"))?,
                vconv: f32buf(g, &t(il, "attn_v_conv"))?,
                attn_post_conv: f32buf(g, &t(il, "attn_post_conv"))?,
                ffn_post_conv: f32buf(g, &t(il, "ffn_post_conv"))?,
                q_clip: f32buf(g, &t(il, "attn_q_clip"))?,
                rel_clip: f32buf(g, &t(il, "attn_rel_clip"))?,
                rel_bias: f32buf(g, &t(il, "attn_rel_bias"))?,
                attn_res,
                ffn_res: f32buf(g, &t(il, "ffn_res_query"))?,
                ffn_norm: f32buf(g, &t(il, "ffn_norm"))?,
                router: f32buf(g, &t(il, "ffn_gate_inp"))?,
                router_bias: f32buf(g, &format!("blk.{il}.exp_probs_b.bias"))?,
                gate_up: experts(g, &t(il, "ffn_gate_up_exps"))?,
                down: experts(g, &t(il, "ffn_down_exps"))?,
                lp,
            };
            ensure!(layer.gate_up.n == 2 * self.ff && layer.gate_up.k == d && layer.down.k == self.ff && layer.down.n == d,
                    "blk.{il}: expert shapes");
            ensure!((il >= self.loop_start && il < self.loop_end) == layer.lp.is_some(), "blk.{il}: loop controllers do not match the loop core");
            layers.push(layer);
        }
        Ok((embd, embd_norm, out_res, out_norm, head, layers))
    }

    /// The layer visits of one token, in order.
    fn visits(&self) -> Vec<Visit> {
        let (s, e, n) = (self.loop_start, self.loop_end, self.layers.len());
        let mut v = Vec::new();
        let mut slot = 0;
        let mut push = |layer, ip, controlled| { v.push(Visit { layer, ip, slot, controlled }); slot += 1; };
        for il in 0..s { push(il, il, false); }
        for pass in 0..self.passes {
            for ip in s..e { push(ip, ip, pass > 0); }
        }
        for il in e..n { push(il, il, false); }
        v
    }

    fn slots(&self) -> usize { self.layers.len() + (self.passes - 1) * (self.loop_end - self.loop_start) }

    fn conv_per_slot(&self) -> usize { (2 * self.n_kv * HD + 2 * self.d) * (CONV - 1) }

    /// The cache of every visit. Full-attention visits hold positions `0..device_rows` on the
    /// device (the rest, when spilling, in the spill store); sliding-window visits a ring of the
    /// window plus one prompt chunk, so a chunk's writes never reach a row its own queries still
    /// read.
    fn kv_layout(&self) -> Vec<KvSlot> {
        let (krow, vrow) = self.kv_row_bytes();
        let spilled = self.context - self.device_rows;
        let (mut k_off, mut v_off, mut gi) = (0u64, 0u64, 0usize);
        let mut out = vec![KvSlot { rows: 0, k_off: 0, v_off: 0, full: false, spill_k: 0, spill_v: 0, gi: 0, far_k: 0, far_v: 0 };
                           self.slots()];
        for v in self.visits() {
            let full = self.layers[v.layer].full();
            let rows = if full { self.device_rows } else { self.window + CHUNK };
            let spill_k = gi * spilled * (krow + vrow);
            let spill_v = spill_k + spilled * krow;
            let (far_k, far_v) = if full && self.far_base != 0 {
                (self.far_base + spill_k as u64, self.far_base + spill_v as u64)
            } else {
                (0, 0)
            };
            out[v.slot] = KvSlot { rows, k_off, v_off, full, spill_k, spill_v, gi, far_k, far_v };
            k_off += (rows * krow) as u64;
            v_off += (rows * vrow) as u64;
            if full { gi += 1; }
        }
        out
    }

    /// Bytes of one position's K row and V row.
    fn kv_row_bytes(&self) -> (usize, usize) { (self.kv_opts.k.row_bytes(self.n_kv), self.kv_opts.v.row_bytes(self.n_kv)) }

    fn kv_codes(&self) -> (u32, u32) { (self.kv_opts.k.code(), self.kv_opts.v.code()) }

    fn full_visits(&self) -> usize { self.visits().iter().filter(|v| self.layers[v.layer].full()).count() }

    /// Size the cache: the context, the positions each full-attention cache keeps on the
    /// device, and the spill store for the rest. Without spilling, context 0 takes every
    /// position the free device memory (less [`HEADROOM`]) holds; with it, the context is
    /// required and the device keeps `device_tokens` positions, or all that fit.
    fn size_cache(&mut self, trained: usize) -> Result<()> {
        let (krow, vrow) = self.kv_row_bytes();
        let spilling = self.kv_opts.spill != KvSpill::None;
        self.summarized = self.sparse.on() && !matches!(self.kv_opts.spill, KvSpill::Disk(_));
        let n_full = self.full_visits();
        // per position of every full-attention cache: its rows, and its share of the summaries
        // and of the block bounds
        let summ = if self.summarized { self.n_kv * 512 / SB + (self.n_head * (CHUNK / 64) + self.n_kv) * 4 / SB / n_full } else { 0 };
        let row = krow + vrow + summ;
        let swa = (self.slots() - n_full) * (self.window + CHUNK) * (krow + vrow);
        self.piece = if spilling { (PIECE_BYTES / row / 4096 * 4096).max(4096) } else { 0 };
        let staging = (CHUNK + self.piece) * row;
        let (free, _) = self.gpu.mem_info()?;
        let avail = free.saturating_sub(HEADROOM + swa + staging + (64 << 20));
        let fit = avail / (n_full * row) / CHUNK * CHUNK;
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        if !spilling {
            if self.context == 0 { self.context = fit.min(trained); }
            ensure!(self.context >= CHUNK && self.context <= fit,
                    "a context of {} needs {:.2} GiB of cache; {:.2} GiB is free on the device: choose a smaller \
                     context, a smaller KV type (OJAS_KV_TYPE_K / _V), or a spill store (OJAS_KV_SPILL)",
                    self.context, gib(self.context * n_full * row + swa), gib(avail + swa));
            self.device_rows = self.context;
        } else {
            ensure!(self.context > 0, "a spilled KV cache needs an explicit context");
            let want = self.kv_opts.device_tokens.unwrap_or(fit);
            ensure!(want <= fit, "{want} device positions need {:.2} GiB; {:.2} GiB is free", gib(want * n_full * row), gib(avail));
            self.device_rows = (want.min(self.context) / CHUNK * CHUNK).max(CHUNK.min(self.context));
            if self.device_rows < self.context {
                let len = n_full * (self.context - self.device_rows) * row;
                let store = SpillStore::new(&self.gpu, &self.kv_opts.spill, len)?;
                self.far_base = store.device_ptr(&self.gpu)?.unwrap_or(0);
                self.spill = Some(store);
            }
        }
        ensure!(self.context <= trained, "context {} is past the trained context of {trained}", self.context);
        self.nblk = self.context.div_ceil(SB);
        let recent = self.sparse.local.div_ceil(SB) + 2;
        self.lstride_dec = 2 + self.sparse.decode_tokens.div_ceil(SB) + recent;
        self.lstride_pf = 2 + self.sparse.prefill_tokens.div_ceil(SB) + recent + 1;
        Ok(())
    }

    /// Splits of list decode attention: about 256 keys each.
    fn list_splits(&self) -> usize { ((self.lstride_dec - 1) * SB).div_ceil(256).clamp(1, MAX_SPLITS) }

    /// Fold positions `p0..p0 + n` of a full-attention cache, whose K rows are in a ring of
    /// `rows` rows from position `kbase`, into its key summaries.
    /// With `far`, positions past the device's share are read from the host store.
    #[allow(clippy::too_many_arguments)]
    fn summarize(&self, st: &State, s: &KvSlot, k: (&CuBuf, u64), rows: usize, kbase: usize, p0: usize, n: usize,
                 from_ctl: bool, far: bool) -> Result<()> {
        let blocks = if from_ctl { 1 } else { (p0 + n - 1) / SB - p0 / SB + 1 };
        let off = (s.gi * self.nblk * self.n_kv * 512) as u64;
        let (drows, fk) = if far { (self.device_rows as u32, s.far_k) } else { (u32::MAX, 0) };
        self.k("ink_summ", &[k, (&st.ctl, 0), (&st.summ, off)],
               &[self.n_kv as u32, self.kv_codes().0, rows as u32, kbase as u32, p0 as u32, n as u32, from_ctl as u32,
                 drows, fk as u32, (fk >> 32) as u32],
               [self.n_kv as u32, blocks as u32, 1], [128, 1, 1])
    }

    /// Which cache rows are stored transformed (ink_fwht): bit 0 the keys (and so the queries),
    /// bit 1 the values; only quantized formats, and only with the option on.
    fn kv_rot(&self) -> u32 {
        let o = &self.kv_opts;
        if !o.rotate { return 0; }
        (o.k != KvType::F16) as u32 | ((o.v != KvType::F16) as u32) << 1
    }

    /// The far-row constants of a decode launch on cache `s`: `[drows, K lo, K hi, V lo, V hi]`.
    fn far_consts(&self, s: &KvSlot) -> [u32; 5] {
        if s.full && self.far_base != 0 {
            [self.device_rows as u32, s.far_k as u32, (s.far_k >> 32) as u32, s.far_v as u32, (s.far_v >> 32) as u32]
        } else {
            [u32::MAX, 0, 0, 0, 0]
        }
    }

    /// Partial softmax slots of one head's decode attention: the device part's splits, every
    /// staged piece's, and the current position's.
    fn decode_parts(&self) -> usize {
        let pieces = if self.piece > 0 { (self.context - self.device_rows).div_ceil(self.piece) } else { 0 };
        let list = if self.sparse.decode_tokens > 0 { self.list_splits() } else { 0 };
        let dense = Self::splits(if self.far_base != 0 { self.context } else { self.device_rows });
        dense.max(SWA_SPLITS).max(list) + pieces * Self::splits(self.piece) + 1
    }

    /// The cache's shape: formats, positions on the device and spilled, and their bytes.
    pub fn kv_report(&self) -> String {
        let (krow, vrow) = self.kv_row_bytes();
        let n_full = self.full_visits();
        let dev = n_full * self.device_rows * (krow + vrow) + (self.slots() - n_full) * (self.window + CHUNK) * (krow + vrow);
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let mut s = format!("context {} positions; K {} V {}; device {} positions, {:.2} GiB",
                            self.context, self.kv_opts.k.name(), self.kv_opts.v.name(), self.device_rows, gib(dev));
        if self.summarized {
            s += &format!("; sparse attention: decode {} prefill {} recent {} positions",
                          self.sparse.decode_tokens, self.sparse.prefill_tokens, self.sparse.local);
        } else if self.sparse.on() {
            s += "; sparse attention off with a disk spill store";
        }
        if let Some(store) = &self.spill {
            s += &format!("; spilled {} positions, {:.2} GiB in {}", self.context - self.device_rows, gib(store.len()), store.describe());
        }
        s
    }

    /// Key splits of decode attention over `rows` keys: one per 4096, at most [`MAX_SPLITS`].
    /// Fixed per visit, so the recorded graph serves every position; splits past the current
    /// position return at once.
    fn splits(rows: usize) -> usize { rows.div_ceil(4096).clamp(1, MAX_SPLITS) }

    /// Spilled positions `p0..p0 + n` of a cache into the read staging buffers.
    fn stage(&self, st: &State, s: &KvSlot, p0: usize, n: usize) -> Result<()> {
        let store = self.spill.as_ref().context("no spill store")?;
        let (krow, vrow) = self.kv_row_bytes();
        let r = p0 - self.device_rows;
        store.to_device(&self.gpu, s.spill_k + r * krow, &st.rk, 0, n * krow)?;
        store.to_device(&self.gpu, s.spill_v + r * vrow, &st.rv, 0, n * vrow)
    }

    /// The write staging rows `0..n`, positions `p0..`, out to the spill store.
    fn spill_rows(&self, st: &State, s: &KvSlot, p0: usize, n: usize) -> Result<()> {
        let store = self.spill.as_ref().context("no spill store")?;
        let (krow, vrow) = self.kv_row_bytes();
        let r = p0 - self.device_rows;
        store.from_device(&self.gpu, &st.wk, 0, s.spill_k + r * krow, n * krow)?;
        store.from_device(&self.gpu, &st.wv, 0, s.spill_v + r * vrow, n * vrow)
    }

    /// Whether position `pos` of a full-attention cache is past the device's share.
    fn spilled(&self, pos: usize) -> bool { self.spill.is_some() && pos >= self.device_rows }

    /// Cache bytes on the device and in the spill store for `context` positions in the chosen
    /// formats: the full-attention caches grow with it, the sliding-window rings do not.
    pub fn kv_bytes(&self, context: usize) -> usize {
        let (krow, vrow) = self.kv_row_bytes();
        let n_full = self.full_visits();
        (n_full * context + (self.slots() - n_full) * (self.window + CHUNK)) * (krow + vrow)
    }

    // ------------------------------------------------------------------ dispatch

    fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        if let Some(log) = &self.launch_log {
            // each launch is on disk before it runs, so a launch that never returns is the
            // last line
            use std::io::Write;
            let mut f = log.borrow_mut();
            writeln!(f, "{name} grid {grid:?} block {block:?} consts {consts:?}")?;
            f.sync_data()?;
        }
        self.gpu.dispatch_profiled(&self.profile, name, bufs, consts, grid, block).with_context(|| format!("launching {name}"))
    }

    /// `y = W x` for a matrix in its file format.
    fn gemv(&self, x: (&CuBuf, u64), w: &QMat, y: (&CuBuf, u64)) -> Result<()> {
        let f = FORMATS.iter().find(|f| f.ty == w.ty).expect("format checked at load");
        let nr = f.nr0 as usize;
        // the Q8_0 body splits K across the block's warps; the others give each warp its rows
        let rows_per_block = if f.fast_body == Some("NAT_GEMV_Q80") { nr } else { 4 * nr };
        // Inkling's own Q4_K body, when the activations suit its 16-byte loads
        let name = if w.ty == 12 && x.1 % 16 == 0 { "ink_gemv_q4k".to_string() } else { format!("gemv_nat_{}", f.tag) };
        self.k(&name, &[x, (&w.buf, 0), y], &[w.k as u32, w.n as u32],
               [groups(w.n, rows_per_block), 1, 1], [128, 1, 1])
    }

    fn experts(&self, x: &CuBuf, xstride: usize, e: &Experts, y: &CuBuf, ids: &CuBuf) -> Result<()> {
        let f = FORMATS.iter().find(|f| f.ty == e.ty).expect("format checked at load");
        let nr = f.nr0 as usize;
        let rows_per_block = if f.fast_body == Some("NAT_GEMV_Q80") { nr } else { 4 * nr };
        ensure_expert_x(0, xstride)?;
        self.k(kern::moe_entry(e.ty).unwrap(), &[(x, 0), (&e.buf, 0), (y, 0), (ids, 0)],
               &[e.k as u32, e.n as u32, e.ebytes as u32, xstride as u32],
               [groups(e.n, rows_per_block), self.n_used as u32, 1], [128, 1, 1])
    }

    fn rmsnorm(&self, x: (&CuBuf, u64), w: Option<&CuBuf>, y: (&CuBuf, u64), rows: usize, eps: f32) -> Result<()> {
        let use_w = w.is_some() as u32;
        let w = w.unwrap_or(x.0);
        let (name, threads) = wide_rows(self.d, &[x.1, y.1]).map_or(("ink_rmsnorm", 256), |t| ("ink_rmsnorm4", t));
        self.k(name, &[x, (w, 0), y], &[self.d as u32, eps.to_bits(), use_w], [rows as u32, 1, 1], [threads, 1, 1])
    }

    fn copy(&self, a: &CuBuf, b: &CuBuf) -> Result<()> {
        self.k("ink_copy", &[(a, 0), (b, 0)], &[self.d as u32], [groups(self.d, 256), 1, 1], [256, 1, 1])
    }

    /// `out[0..q) = mix(stack rows, cur, query)` for one token.
    fn mix(&self, stack: &CuBuf, rows: &[usize], cur: &CuBuf, query: &CuBuf, q: usize, out: &CuBuf) -> Result<()> {
        self.mix_m((stack, 0), rows, (cur, 0), query, q, (out, 0), 1, 1)
    }

    /// [`Self::mix`] for `tokens` rows of buffers holding `mstride` rows per block row.
    #[allow(clippy::too_many_arguments)]
    fn mix_m(&self, stack: (&CuBuf, u64), rows: &[usize], cur: (&CuBuf, u64), query: &CuBuf, q: usize,
             out: (&CuBuf, u64), tokens: usize, mstride: usize) -> Result<()> {
        ensure!(rows.len() <= 4 && rows.iter().all(|&r| r < 16), "depth mix over more than 4 blocks");
        let packed = rows.iter().enumerate().fold(0u32, |p, (i, &r)| p | ((r as u32) << (4 * i)));
        let scale = 1.0f32 / (self.d as f32).sqrt();
        let (name, threads) = wide_rows(self.d, &[stack.1, cur.1, out.1]).map_or(("ink_mix", 256), |t| ("ink_mix4", t));
        self.k(name, &[stack, cur, (query, 0), out],
               &[self.d as u32, packed, rows.len() as u32, scale.to_bits(), mstride as u32],
               [q as u32, tokens as u32, 1], [threads, 1, 1])
    }

    /// `out[j] = control(cur + j cur_stride, msg[c0 + j])` for `n` controllers.
    fn control(&self, lp: &LoopCtl, st: &State, cur: &CuBuf, cur_stride: usize, c0: usize, n: usize, out: &CuBuf) -> Result<()> {
        let (d, r) = (self.d as u32, self.rank as u32);
        self.k("ink_ctrl_down", &[(cur, 0), (&st.msgs, 0), (&lp.down, 0), (&st.ctl_gate, 0)],
               &[d, r, cur_stride as u32, c0 as u32], [r, n as u32, 1], [256, 1, 1])?;
        self.k("ink_ctrl_up", &[(cur, 0), (&st.msgs, 0), (&st.ctl_gate, 0), (&lp.gain, 0), (&lp.forget, 0), (out, 0)],
               &[d, r, cur_stride as u32, c0 as u32], [groups(self.d, 8), n as u32, 1], [32, 8, 1])
    }

    // ---------------------------------------------------------------- forward

    /// One layer visit; `blocks` holds the rows of `st.blocks` pushed so far.
    fn visit(&self, st: &State, v: &Visit, blocks: &mut Vec<usize>) -> Result<()> {
        let pos = self.host_pos.get();
        let l = &self.layers[v.layer];
        let d = self.d;
        let row = |i: usize| (i * d * 4) as u64;
        let full = l.full();

        // attention inputs: rows of st.inputs for Q, K and V
        let (mut src, mut src_stride): (&CuBuf, usize) = (&st.cur, 0);
        if let Some((q, nq)) = &l.attn_res {
            self.mix(&st.blocks, blocks, &st.cur, q, *nq, &st.mixed)?;
            src = &st.mixed;
            src_stride = if full { d } else { 0 };
        }
        let (iq, ik, iv);
        if v.controlled {
            let lp = l.lp.as_ref().context("controlled visit without loop weights")?;
            self.mix(&st.bank_block, &[0], &st.bank_out, &lp.msg_query, 4, &st.msgs)?;
            self.control(lp, st, src, src_stride, 0, 3, &st.inputs)?;
            match &l.norm {
                InNorm::Swa(w) => self.rmsnorm((&st.inputs, 0), Some(w), (&st.inputs, 0), 3, self.eps)?,
                InNorm::Full([a, b, c]) => self.k("ink_rmsnorm3", &[(&st.inputs, 0), (a, 0), (b, 0), (c, 0), (&st.inputs, 0)],
                                                  &[d as u32, self.eps.to_bits(), d as u32, 1], [3, 1, 1], [256, 1, 1])?,
            }
            (iq, ik, iv) = (row(0), row(1), row(2));
        } else {
            match &l.norm {
                InNorm::Swa(w) => {
                    self.rmsnorm((src, 0), Some(w), (&st.inputs, 0), 1, self.eps)?;
                    (iq, ik, iv) = (row(0), row(0), row(0));
                }
                InNorm::Full([a, b, c]) => {
                    self.k("ink_rmsnorm3", &[(src, 0), (a, 0), (b, 0), (c, 0), (&st.inputs, 0)],
                           &[d as u32, self.eps.to_bits(), src_stride as u32, 1], [3, 1, 1], [256, 1, 1])?;
                    (iq, ik, iv) = (row(0), row(1), row(2));
                }
            }
        }

        // projections
        self.gemv((&st.inputs, iq), &l.wqc, (&st.qc, 0))?;
        self.gemv((&st.inputs, ik), &l.wk, (&st.kr, 0))?;
        self.gemv((&st.inputs, iv), &l.wv, (&st.vr, 0))?;
        if let Some(vt) = &l.vtaps {
            self.gemv((&st.inputs, iv), vt, (&st.vr, (self.n_kv * HD * 4) as u64))?;
        }

        // convolutions, clips, norms and the cache write
        let kvw = self.n_kv * HD;
        let conv_off = (v.slot * self.conv_per_slot() * 4) as u64;
        let s = st.kv[v.slot];
        let (kt, vt) = self.kv_codes();
        // a position past the device's share goes to a host store in place, or to the staging row
        // and then a disk store
        let far = self.far_consts(&s);
        let spilled = s.full && self.spilled(pos) && self.far_base == 0;
        let (kw, vw, wrows, wbase) = if spilled {
            ((&st.wk, 0), (&st.wv, 0), CHUNK, pos)
        } else {
            ((&st.kc, s.k_off), (&st.vc, s.v_off), s.rows, 0)
        };
        self.k("ink_prep",
               &[(&st.qc, 0), (&st.kr, 0), (&st.vr, 0), (&l.kconv, 0), (&l.vconv, 0), (&st.conv, conv_off),
                 (&l.q_clip, 0), (&l.rel_clip, 0), (&st.ctl, 0), kw, vw, (&st.qout, 0), (&st.rout, 0)],
               &[self.n_kv as u32, self.n_head as u32, full as u32, self.eps.to_bits(), self.qk_clip.to_bits(),
                 self.rel_clip.to_bits(), self.alpha.to_bits(), self.floor, wrows as u32, wbase as u32, kt, vt,
                 far[0], far[1], far[2], far[3], far[4], self.kv_rot()],
               [(2 * self.n_kv + self.n_head) as u32, 1, 1], [HD as u32, 1, 1])?;
        let list = full && self.summarized && self.sparse.decode_tokens > 0;
        if full && self.summarized {
            self.summarize(st, &s, (&st.kc, s.k_off), s.rows, 0, 0, 1, true, self.far_base != 0)?;
        }
        if list {
            // blocks per bound launch: a warp each, about 64 per thread block at the full context
            let ys = self.nblk.div_ceil(64).clamp(1, 64) as u32;
            self.k("ink_bound_dec", &[(&st.qout, 0), (&st.summ, (s.gi * self.nblk * self.n_kv * 512) as u64), (&st.ctl, 0),
                                      (&st.sc_dec, 0)],
                   &[self.n_head as u32, self.n_kv as u32, self.sparse.local as u32, self.nblk as u32],
                   [self.n_kv as u32, ys, 1], [256, 1, 1])?;
            self.k("ink_sel_dec", &[(&st.sc_dec, 0), (&st.ctl, 0), (&st.bl_dec, 0)],
                   &[self.sparse.decode_tokens.div_ceil(SB) as u32, self.sparse.local as u32, self.lstride_dec as u32,
                     self.nblk as u32],
                   [self.n_kv as u32, 1, 1], [256, 1, 1])?;
        }
        let window = if full { 0 } else { self.window as u32 };
        let extent = if full { self.extent } else { self.window } as u32;
        // (keys, ring rows, ring base, first and end position, splits) of every launch
        type Part<'a> = (((&'a CuBuf, u64), (&'a CuBuf, u64)), usize, usize, usize, usize, usize);
        let mut parts: Vec<Part> = Vec::new();
        let dev = ((&st.kc, s.k_off), (&st.vc, s.v_off));
        if !spilled {
            let reach = if far[0] != u32::MAX { self.context } else { s.rows };
            let splits = if list { self.list_splits() } else if full { Self::splits(reach) } else { SWA_SPLITS };
            parts.push((dev, s.rows, 0, 0, u32::MAX as usize, splits));
        } else {
            parts.push((dev, s.rows, 0, 0, self.device_rows, Self::splits(self.device_rows)));
            let mut p0 = self.device_rows;
            while p0 < pos {
                let n = self.piece.min(pos - p0);
                parts.push((((&st.rk, 0), (&st.rv, 0)), self.piece, p0, p0, p0 + n, Self::splits(n)));
                p0 += n;
            }
            parts.push((((&st.wk, 0), (&st.wv, 0)), CHUNK, pos, pos, pos + 1, 1));
        }
        let ptotal: usize = parts.iter().map(|p| p.5).sum();
        ensure!(ptotal <= st.parts, "decode attention needs {ptotal} partials; {} are allocated", st.parts);
        let mut split0 = 0;
        for ((kc, vc), rows, kbase, jlo, jhi, splits) in parts {
            if kc.0 as *const CuBuf == &st.rk as *const CuBuf {
                self.stage(st, &s, jlo, jhi - jlo)?;
            }
            self.k("ink_attn",
                   &[(&st.qout, 0), (&st.rout, 0), (&st.qc, 0), kc, vc, (&l.rel_bias, 0),
                     (&st.ctl, 0), (&st.att, 0), (&st.po, 0), (&st.pm, 0), (&st.pl, 0), (&st.bl_dec, 0)],
                   &[self.n_head as u32, self.n_kv as u32, window, extent, rows as u32, kbase as u32, jlo as u32,
                     jhi.min(u32::MAX as usize) as u32, split0 as u32, ptotal as u32, kt, vt,
                     if list { self.lstride_dec as u32 } else { 0 },
                     if spilled { u32::MAX } else { far[0] }, far[1], far[2], far[3], far[4], self.kv_rot() >> 1],
                   [self.n_kv as u32, splits as u32, 1], [128, 1, 1])?;
            split0 += splits;
        }
        if ptotal > 1 {
            self.k("ink_attn_merge", &[(&st.po, 0), (&st.pm, 0), (&st.pl, 0), (&st.qc, 0), (&st.att, 0)],
                   &[self.n_head as u32, ptotal as u32, self.kv_rot() >> 1], [self.n_head as u32, 1, 1], [HD as u32, 1, 1])?;
        }
        if self.kv_rot() & 2 != 0 {
            self.k("ink_unrot", &[(&st.att, 0), (&st.qc, 0)], &[self.n_head as u32, 0],
                   [self.n_head as u32, 1, 1], [HD as u32, 1, 1])?;
        }
        if spilled {
            self.spill_rows(st, &s, pos, 1)?;
        }
        self.gemv((&st.att, 0), &l.wo, (&st.tmp, 0))?;

        // the attention output's convolution, and the residual or a new block
        let attn_conv = conv_off + (2 * kvw * (CONV - 1) * 4) as u64;
        let boundary = v.ip % self.block == 0;
        if boundary {
            let idx = blocks.len();
            self.rmsnorm((&st.cur, 0), None, (&st.blocks, row(idx)), 1, 1e-6)?;
            blocks.push(idx);
        }
        self.k("ink_conv_res", &[(&st.tmp, 0), (&st.conv, attn_conv), (&l.attn_post_conv, 0), (&st.cur, 0)],
               &[d as u32, (!boundary) as u32], [groups(d, 256), 1, 1], [256, 1, 1])?;

        // FFN input
        self.mix(&st.blocks, blocks, &st.cur, &l.ffn_res, 1, &st.mixed)?;
        let mut fin = &st.mixed;
        if v.controlled {
            let lp = l.lp.as_ref().unwrap();
            self.control(lp, st, &st.mixed, 0, 3, 1, &st.inputs)?;
            fin = &st.inputs;
        }
        self.rmsnorm((fin, 0), Some(&l.ffn_norm), (&st.inputs, row(3)), 1, self.eps)?;

        // router and experts
        let xin = (&st.inputs, row(3));
        self.k("ink_gemv_f32", &[xin, (&l.router, 0), (&st.router, 0)], &[d as u32, self.n_expert as u32],
               [groups(self.n_expert, 4), 1, 1], [128, 1, 1])?;
        self.k("ink_topk", &[(&st.router, 0), (&l.router_bias, 0), (&st.ids, 0), (&st.wts, 0)],
               &[self.n_expert as u32, self.n_used as u32, self.w_scale.to_bits()], [1, 1, 1], [32, 1, 1])?;
        // the expert input is row 3 of st.inputs: pass it through a view at that offset
        ensure_expert_x(xin.1, 0)?;
        self.k(kern::moe_entry(l.gate_up.ty).unwrap(), &[xin, (&l.gate_up.buf, 0), (&st.gu, 0), (&st.ids, 0)],
               &[l.gate_up.k as u32, l.gate_up.n as u32, l.gate_up.ebytes as u32, 0],
               [groups(l.gate_up.n, self.rows_per_block(l.gate_up.ty)), self.n_used as u32, 1], [128, 1, 1])?;
        let total = self.n_used * self.ff;
        self.k("ink_situ", &[(&st.gu, 0), (&st.act, 0)], &[self.ff as u32, total as u32, self.situ_beta.to_bits(), self.situ_lbeta.to_bits()],
               [groups(total, 256), 1, 1], [256, 1, 1])?;
        self.experts(&st.act, self.ff, &l.down, &st.ey, &st.ids)?;
        let ffn_conv = conv_off + ((2 * kvw + d) * (CONV - 1) * 4) as u64;
        self.k("ink_ffn_out", &[(&st.ey, 0), (&st.wts, 0), (&st.conv, ffn_conv), (&l.ffn_post_conv, 0), (&st.cur, 0)],
               &[d as u32, self.n_used as u32], [groups(d, 256), 1, 1], [256, 1, 1])
    }

    fn rows_per_block(&self, ty: u32) -> usize {
        let f = FORMATS.iter().find(|f| f.ty == ty).expect("format checked at load");
        if f.fast_body == Some("NAT_GEMV_Q80") { f.nr0 as usize } else { 4 * f.nr0 as usize }
    }

    /// The launches of one token: embedding, every layer visit, output mix and norm, LM head,
    /// soft-cap and argmax over the real vocabulary.
    fn step_body(&self, st: &State) -> Result<()> {
        let d = self.d;
        self.k("ink_embed_q4k", &[(&self.embd, 0), (&st.ctl, 4), (&self.embd_norm, 0), (&st.cur, 0)],
               &[d as u32, self.eps.to_bits()], [1, 1, 1], [256, 1, 1])?;
        let mut blocks: Vec<usize> = Vec::new();
        let mut prelude_blocks = 0;
        let visits = self.visits();
        let core = self.loop_end - self.loop_start;
        for (i, v) in visits.iter().enumerate() {
            let in_core = v.layer >= self.loop_start && v.layer < self.loop_end;
            if in_core && v.ip == self.loop_start {
                let pass = (i - self.loop_start) / core;
                if pass == 0 {
                    self.copy(&st.cur, &st.prelude)?;
                    prelude_blocks = blocks.len();
                } else {
                    // the previous pass's bank: its blocks after the first core block, and its output
                    let bank: Vec<usize> = blocks[prelude_blocks + 1..].to_vec();
                    ensure!(bank.len() == 1, "the loop bank holds {} blocks; one is supported", bank.len());
                    self.k("ink_copy", &[(&st.blocks, (bank[0] * d * 4) as u64), (&st.bank_block, 0)], &[d as u32],
                           [groups(d, 256), 1, 1], [256, 1, 1])?;
                    self.copy(&st.cur, &st.bank_out)?;
                    self.copy(&st.prelude, &st.cur)?;
                    blocks.truncate(prelude_blocks);
                }
            }
            self.visit(st, v, &mut blocks)?;
        }
        self.mix(&st.blocks, &blocks, &st.cur, &self.out_res, 1, &st.mixed)?;
        self.rmsnorm((&st.mixed, 0), Some(&self.out_norm), (&st.inputs, 0), 1, self.eps)?;
        self.gemv((&st.inputs, 0), &self.head, (&st.logits, 0))?;
        if self.logit_cap > 0.0 {
            self.k("ink_softcap", &[(&st.logits, 0)], &[self.vocab as u32, self.logit_cap.to_bits()],
                   [groups(self.vocab, 256), 1, 1], [256, 1, 1])?;
        }
        self.k("ink_argmax", &[(&st.logits, 0), (&st.amax, 0)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])
    }

    /// Run one token at `pos` through the recorded step.
    fn step(&self, token: u32, pos: usize) -> Result<()> {
        ensure!(pos < self.context, "position {pos} is past the context of {}", self.context);
        {
            let st = &mut *self.st.borrow_mut();
            self.gpu.write_bytes(&mut st.ctl, 0, &[pos as u32, token].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        self.host_pos.set(pos);
        // the recorded graph serves every position on the device or in a host store; a position
        // past the device's share with a disk store stages its range of the store, so it runs
        // directly
        if self.profile_on() || (self.spilled(pos) && self.far_base == 0) {
            let st = self.st.borrow();
            self.step_body(&st)?;
            return self.gpu.sync();
        }
        let mut g = self.graph.borrow_mut();
        if g.is_none() {
            let st = self.st.borrow();
            *g = Some(self.gpu.capture(&mut |_| self.step_body(&st))?.context("CUDA graph capture produced no graph")?);
        }
        self.gpu.replay(g.as_ref().unwrap())
    }

    fn profile_on(&self) -> bool { std::env::var("OJAS_CUDA_PROFILE").is_ok() }

    /// Print the per-kernel GPU time since the last report (`OJAS_CUDA_PROFILE=1`).
    pub fn profile_report(&self, what: &str) { self.profile.report(&self.gpu, what); }

    /// Greedy next token after `token` at `pos`.
    pub fn decode_id(&self, token: u32, pos: usize) -> Result<u32> {
        self.step(token, pos)?;
        let st = self.st.borrow();
        let mut b = [0u8; 4];
        self.gpu.read_bytes(&st.amax, 0, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// Soft-capped logits over the unpadded vocabulary after `token` at `pos`.
    pub fn step_logits(&self, token: u32, pos: usize) -> Result<Vec<f32>> {
        self.step(token, pos)?;
        let st = self.st.borrow();
        let mut b = vec![0u8; self.vocab * 4];
        self.gpu.read_bytes(&st.logits, 0, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Zero every convolution state (a fresh sequence). Cache rows need no clearing: attention
    /// reads only rows written in this sequence.
    pub fn reset(&self) {
        let st = &mut *self.st.borrow_mut();
        let len = st.conv.len();
        self.gpu.zero_bytes(&st.conv, 0, len).expect("cuda memset");
    }
}


impl State {
    fn empty(gpu: &CudaGpu) -> Result<State> {
        let b = || gpu.alloc_bytes(4);
        Ok(State {
            ctl: b()?, cur: b()?, prelude: b()?, blocks: b()?, bank_block: b()?, bank_out: b()?, mixed: b()?, msgs: b()?,
            inputs: b()?, ctl_gate: b()?, qc: b()?, kr: b()?, vr: b()?, qout: b()?, rout: b()?, att: b()?, tmp: b()?,
            router: b()?, ids: b()?, wts: b()?, gu: b()?, act: b()?, ey: b()?, logits: b()?, amax: b()?, conv: b()?,
            kc: b()?, vc: b()?, kv: Vec::new(), wk: b()?, wv: b()?, rk: b()?, rv: b()?, parts: 0, pm: b()?,
            pl: b()?, po: b()?, summ: b()?, sc_dec: b()?, bl_dec: b()?, sc_pf: b()?, bl_pf: b()?,
        })
    }

    fn new(m: &CudaInkling) -> Result<State> {
        let gpu = &m.gpu;
        let f = |n: usize| gpu.alloc_bytes(n * 4);
        let (d, nh, kvw) = (m.d, m.n_head, m.n_kv * HD);
        let slots = m.slots();
        let kv = m.kv_layout();
        let cache_rows: usize = kv.iter().map(|s| s.rows).sum();
        let (krow, vrow) = m.kv_row_bytes();
        let parts = m.decode_parts();
        Ok(State {
            ctl: f(4)?,
            cur: f(d)?,
            prelude: f(d)?,
            blocks: f(8 * d)?,
            bank_block: f(d)?,
            bank_out: f(d)?,
            mixed: f(4 * d)?,
            msgs: f(4 * d)?,
            inputs: f(4 * d)?,
            ctl_gate: f(4 * m.rank)?,
            qc: f(2 * nh * HD + nh * NREL + nh)?,
            kr: f(kvw + 4 * m.n_kv)?,
            vr: f(kvw + 4 * m.n_kv)?,
            qout: f(nh * HD)?,
            rout: f(nh * NREL)?,
            att: f(nh * HD)?,
            tmp: f(d)?,
            router: f(m.n_expert)?,
            ids: f(m.n_used)?,
            wts: f(m.n_used)?,
            gu: f(m.n_used * 2 * m.ff)?,
            act: f(m.n_used * m.ff)?,
            ey: f(m.n_used * d)?,
            logits: f(m.vocab_padded)?,
            amax: f(1)?,
            conv: f(slots * m.conv_per_slot())?,
            kc: gpu.alloc_bytes(cache_rows * krow)?,
            vc: gpu.alloc_bytes(cache_rows * vrow)?,
            kv,
            wk: gpu.alloc_bytes(CHUNK * krow)?,
            wv: gpu.alloc_bytes(CHUNK * vrow)?,
            rk: gpu.alloc_bytes(m.piece.max(1) * krow)?,
            rv: gpu.alloc_bytes(m.piece.max(1) * vrow)?,
            parts,
            pm: f(nh * parts)?,
            pl: f(nh * parts)?,
            po: f(nh * parts * HD)?,
            summ: if m.summarized { gpu.alloc_bytes(m.full_visits() * m.nblk * m.n_kv * 512)? } else { f(1)? },
            sc_dec: f(if m.summarized { m.n_kv * m.nblk } else { 1 })?,
            bl_dec: f(if m.summarized { m.n_kv * m.lstride_dec } else { 1 })?,
            sc_pf: f(if m.summarized { nh * (CHUNK / 64) * m.nblk } else { 1 })?,
            bl_pf: f(if m.summarized { nh * (CHUNK / 64) * m.lstride_pf } else { 1 })?,
        })
    }
}

impl Model for CudaInkling {
    fn context_capacity(&self) -> usize { self.context }
    fn n_layers(&self) -> usize { self.slots() }
    fn hidden_dim(&self) -> usize { self.d }

    fn prefill(&self, tokens: &[u32], base_pos: usize) {
        if base_pos == 0 { self.reset(); }
        self.prefill_chunks(tokens, base_pos).expect("CUDA inkling2 prefill");
    }

    fn reset_session(&self) { self.reset(); }

    fn forward_id(&self, token: u32, pos: usize) -> u32 {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return u32::MAX; }
        self.decode_id(token, pos).expect("CUDA inkling2 decode")
    }

    fn forward_logits(&self, token: u32, pos: usize) -> Option<Vec<f32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return None; }
        Some(self.step_logits(token, pos).expect("CUDA inkling2 decode"))
    }
}

/// First bytes of a saved sequence state.
const STATE_MAGIC: &[u8; 8] = b"OJASINK2";

/// Largest host staging copy of a state save or restore.
const STATE_PIECE: usize = 64 << 20;

/// A run of saved state bytes: device cache rows (value cache, byte offset, length), spill
/// store bytes (offset, length), or the convolution histories (length).
#[derive(Clone, Copy)]
enum Section {
    Device(bool, usize, usize),
    Spill(usize, usize),
    Conv(usize),
}

impl Section {
    fn len(&self) -> usize {
        match *self { Section::Device(_, _, n) | Section::Spill(_, n) | Section::Conv(n) => n }
    }
}

impl CudaInkling {
    /// The model shape a saved state is tied to: it restores only into a model that agrees on
    /// every field.
    fn state_shape(&self, st: &State) -> [u64; 10] {
        let ring = self.visits().iter().find(|v| !self.layers[v.layer].full()).map_or(0, |v| st.kv[v.slot].rows);
        let (kt, vt) = self.kv_codes();
        [self.d as u64, self.n_head as u64, self.n_kv as u64, self.slots() as u64, ring as u64,
         self.conv_per_slot() as u64, self.vocab_padded as u64, self.layers.len() as u64, kt as u64,
         vt as u64 | (self.kv_rot() as u64) << 8]
    }

    /// The cache bytes that hold a sequence of `n` tokens, in file order: every visit's K then
    /// V rows, positions `0..n` on full-attention visits (on the device, then in the spill
    /// store) and the whole ring on sliding-window ones. The file does not depend on where the
    /// rows are kept, so a state restores under any device share.
    fn state_sections(&self, st: &State, n: usize) -> Vec<Section> {
        let (krow, vrow) = self.kv_row_bytes();
        let mut out = Vec::new();
        for s in &st.kv {
            let dev = if s.full { n.min(s.rows) } else { s.rows };
            let spilled = if s.full { n - dev } else { 0 };
            out.push(Section::Device(false, s.k_off as usize, dev * krow));
            if spilled > 0 { out.push(Section::Spill(s.spill_k, spilled * krow)); }
            out.push(Section::Device(true, s.v_off as usize, dev * vrow));
            if spilled > 0 { out.push(Section::Spill(s.spill_v, spilled * vrow)); }
        }
        out.push(Section::Conv(st.conv.len()));
        out
    }

    /// Write the state after `tokens` (the tokens the cache holds, from position 0) to `path`:
    /// the cache rows they occupy and the convolution histories, so a later process resumes at
    /// `tokens.len()` without recomputing them. Written to a temporary file and renamed into
    /// place, so `path` holds either a whole state or none.
    pub fn save_state(&self, path: &std::path::Path, tokens: &[u32]) -> Result<()> {
        use std::io::Write;
        ensure!(tokens.len() <= self.context, "{} tokens are past the context of {}", tokens.len(), self.context);
        self.gpu.sync()?;
        let st = self.st.borrow();
        let tmp = path.with_extension("partial");
        let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)
            .with_context(|| format!("creating {}", tmp.display()))?);
        f.write_all(STATE_MAGIC)?;
        for x in self.state_shape(&st) { f.write_all(&x.to_le_bytes())?; }
        f.write_all(&(tokens.len() as u64).to_le_bytes())?;
        for t in tokens { f.write_all(&t.to_le_bytes())?; }
        let mut host = vec![0u8; STATE_PIECE];
        for sec in self.state_sections(&st, tokens.len()) {
            let len = sec.len();
            let mut done = 0;
            while done < len {
                let n = STATE_PIECE.min(len - done);
                match sec {
                    Section::Device(is_v, off, _) => self.gpu.read_bytes(if is_v { &st.vc } else { &st.kc }, off + done, &mut host[..n])?,
                    Section::Spill(off, _) => self.spill.as_ref().context("no spill store")?.read_host(&self.gpu, off + done, &mut host[..n])?,
                    Section::Conv(_) => self.gpu.read_bytes(&st.conv, done, &mut host[..n])?,
                }
                f.write_all(&host[..n])?;
                done += n;
            }
        }
        f.into_inner().map_err(|e| anyhow::anyhow!("writing {}: {e}", tmp.display()))?.sync_all()?;
        std::fs::rename(&tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))
    }

    /// Restore a state written by [`Self::save_state`] and return the tokens it holds; the
    /// sequence continues at position `tokens.len()`.
    pub fn load_state(&self, path: &std::path::Path) -> Result<Vec<u32>> {
        use std::io::Read;
        let mut f = std::io::BufReader::with_capacity(8 << 20, std::fs::File::open(path)
            .with_context(|| format!("opening {}", path.display()))?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        ensure!(&magic == STATE_MAGIC, "{} is not a saved Inkling state", path.display());
        let u64s = |k: usize, f: &mut std::io::BufReader<std::fs::File>| -> Result<Vec<u64>> {
            let mut b = vec![0u8; 8 * k];
            f.read_exact(&mut b)?;
            Ok(b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let mut st = self.st.borrow_mut();
        let shape = u64s(10, &mut f)?;
        ensure!(shape == self.state_shape(&st), "{} was saved by a model of another shape or KV cache type", path.display());
        let n = u64s(1, &mut f)?[0] as usize;
        ensure!(n <= self.context, "{} holds {n} tokens; the context is {}", path.display(), self.context);
        let mut tb = vec![0u8; 4 * n];
        f.read_exact(&mut tb)?;
        let tokens: Vec<u32> = tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut host = vec![0u8; STATE_PIECE];
        for sec in self.state_sections(&st, n) {
            let len = sec.len();
            let mut done = 0;
            while done < len {
                let k = STATE_PIECE.min(len - done);
                f.read_exact(&mut host[..k]).with_context(|| format!("{} ends early", path.display()))?;
                let st = &mut *st;
                match sec {
                    Section::Device(is_v, off, _) => self.gpu.write_bytes(if is_v { &mut st.vc } else { &mut st.kc }, off + done, &host[..k])?,
                    Section::Spill(off, _) => self.spill.as_ref().context("no spill store")?.write_host(&self.gpu, off + done, &host[..k])?,
                    Section::Conv(_) => self.gpu.write_bytes(&mut st.conv, done, &host[..k])?,
                }
                done += k;
            }
        }
        ensure!(f.read(&mut [0u8; 1])? == 0, "{} has bytes past the state", path.display());
        if self.summarized && n > 0 {
            for s in st.kv.iter().filter(|s| s.full) {
                self.summarize(&st, s, (&st.kc, s.k_off), s.rows, 0, 0, n, false, self.far_base != 0)?;
            }
            self.gpu.sync()?;
        }
        Ok(tokens)
    }
}
