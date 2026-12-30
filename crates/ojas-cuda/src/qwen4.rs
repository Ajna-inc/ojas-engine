//! The layers of the Qwen4 family (`qwen4exp`) that are neither experts (`crate::experts`) nor attention:
//! the hyper-connection mixers (`kernels::qwen4`) and the gated delta-net mixer.
//!
//! A row is four streams of `d` values (`[row][stream][d]`). Two reads a layer take the streams, add what the
//! block before made, and give the row the block takes (`mixed`, f32, and in the integer form of the
//! products of `crate::pq` where those follow); the last read of the model is the same with no injection.
use crate::experts::planes;
use crate::pq::{PqAct, PqFmt, PqGroup};
use crate::{CuBuf, CudaGpu};
use anyhow::{ensure, Context, Result};
use ojas_core::KernelRuntime;
use ojas_formats::gguf::Gguf;

pub use crate::experts::Launch;
#[path = "qwen4_prompt.rs"]
pub mod prompt;
#[path = "qwen4_exact.rs"]
pub mod exact;

/// Width of a stream, streams, and the low rank of the mixers of this family.
pub const HC_D: usize = 2048;
pub const HC_STREAMS: usize = 4;
pub const HC_RANK: usize = 256;
/// Room for a row's sums of the down matrix' rows.
const PZ_ROWS: usize = 264;
const EPS: f32 = 9.999999974752427e-07;

/// Bytes of the weights of the next launch that a read asks the L2 for (`OJAS_Q4_AHEAD`, in KB; 0: none). The card's L2 is 6 MB.
pub fn ahead_bytes() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("OJAS_Q4_AHEAD").ok().and_then(|v| v.parse::<usize>().ok()).map_or(3 << 20, |kb| kb << 10))
}

/// Where a weight's first rows are, and the bytes from there to the end of its quants: for [`HcMix::read_ahead`].
pub fn first_rows(g: &PqGroup) -> ((&CuBuf, u64), usize) {
    let p = planes(g)[0];
    (p, p.0.len().saturating_sub(p.1 as usize))
}

/// One mixer: its norm gains, the down matrix (the low rank's rows, then the injection's) and the up matrix.
pub struct HcMix {
    down: PqGroup,
    up: PqGroup,
    gamma: CuBuf,
    /// rows of the down matrix: [`HC_RANK`] and the streams' injections, if there are any
    n: usize,
    /// for matrices in another format than `Q8_0`
    any: Option<crate::qwen4_run::mtp::AnyRead>,
}

/// What reads work in, for up to `rows` rows.
pub struct HcScratch {
    rows: usize,
    inv: CuBuf,
    /// the four streams' sums of each row of the down matrix
    pz: CuBuf,
}

impl HcScratch {
    /// For tests: the norms' factors and the down products' sums.
    #[doc(hidden)]
    pub fn debug(&self) -> (&CuBuf, &CuBuf) { (&self.inv, &self.pz) }

    pub fn alloc(gpu: &CudaGpu, rows: usize) -> Result<HcScratch> {
        Ok(HcScratch { rows, inv: gpu.alloc_bytes(4 * rows * HC_STREAMS)?,
                       pz: gpu.alloc_bytes(4 * rows * PZ_ROWS * HC_STREAMS)? })
    }
}

fn floats(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    let (_, ty, raw) = g.read_tensor_raw(name).with_context(|| format!("reading {name}"))?;
    ensure!(ty == 0, "{name} is of type {ty}, not f32");
    Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

impl HcMix {
    pub(crate) fn load_named(gpu: &CudaGpu, g: &mut Gguf, down: &str, up: &str, norm: &str) -> Result<HcMix> {
        let one = |g: &mut Gguf, n: &str| -> Result<PqGroup> {
            let mut v = PqGroup::load(gpu, g, &[n.to_string()])?.with_context(|| format!("{n}: no planar form"))?;
            ensure!(v.len() == 1, "{n}: several groups");
            Ok(v.remove(0))
        };
        let (down, up) = (one(g, down)?, one(g, up)?);
        let any = if down.fmt == PqFmt::Q80 && up.fmt == PqFmt::Q80 { None } else { Some(crate::qwen4_run::mtp::AnyRead::alloc(gpu)?) };
        ensure!(down.k == HC_STREAMS * HC_D && (down.n == HC_RANK || down.n == HC_RANK + HC_STREAMS), "down: {} rows of {}", down.n, down.k);
        ensure!(up.k == HC_RANK && up.n == HC_STREAMS * HC_D, "up: {} rows of {}", up.n, up.k);
        let gamma = floats(g, norm)?;
        ensure!(gamma.len() == HC_STREAMS * HC_D, "{} gains", gamma.len());
        let n = down.n;
        Ok(HcMix { down, up, gamma: gpu.upload_bytes(&gamma.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?, n, any })
    }

    /// The mixer before the mixer (`ffn` false) or the feed-forward (`ffn` true) of layer `l`.
    pub fn load_layer(gpu: &CudaGpu, g: &mut Gguf, l: usize, ffn: bool) -> Result<HcMix> {
        let s = format!("blk.{l}.hc_{}", if ffn { "ffn" } else { "attn" });
        Self::load_named(gpu, g, &format!("{s}_down_inject.weight"), &format!("{s}_up.weight"), &format!("{s}_norm.weight"))
    }

    /// The mixer after the last layer: no injection.
    pub fn load_output(gpu: &CudaGpu, g: &mut Gguf) -> Result<HcMix> {
        Self::load_named(gpu, g, "output_hc_down.weight", "output_hc_up.weight", "output_hc_norm.weight")
    }

    pub fn bytes(&self) -> usize { self.down.buf.len() + self.up.buf.len() + self.gamma.len() }

    /// Whether a read makes the injection of the next write.
    pub fn injects(&self) -> bool { self.n > HC_RANK }

    /// One read of `m` rows. `res`: the streams as the last read left them; `prev`: what the block after that
    /// made (`[row][d]`) and the injection that read gave (`[row][stream]`), which are added to them
    /// first. `res_out` gets the sum (it may not be `res`); `mixed` the row for the block, and `act` the same
    /// quantised, where its products follow; `inject` the injection of this read for the next (not the
    /// buffer of `prev`, which is read while it is written). All offsets are multiples of 16 bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn read(&self, s: &HcScratch, res: (&CuBuf, u64), prev: Option<((&CuBuf, u64), (&CuBuf, u64))>, res_out: (&CuBuf, u64),
                mixed: (&CuBuf, u64), inject: (&CuBuf, u64), act: Option<&PqAct>, m: usize, launch: &Launch) -> Result<()> {
        self.read_ahead(s, res, prev, res_out, mixed, inject, act, m, None, launch)
    }

    /// [`Self::read`], and `ahead`: the start of the weights (a place and the bytes of it) that the launch after the read reads first, which the read asks
    /// the L2 for while its own, small, work leaves the memory idle (up to [`AHEAD_BYTES`]). No value of the read changes.
    #[allow(clippy::too_many_arguments)]
    pub fn read_ahead(&self, s: &HcScratch, res: (&CuBuf, u64), prev: Option<((&CuBuf, u64), (&CuBuf, u64))>, res_out: (&CuBuf, u64),
                      mixed: (&CuBuf, u64), inject: (&CuBuf, u64), act: Option<&PqAct>, m: usize, ahead: Option<((&CuBuf, u64), usize)>, launch: &Launch) -> Result<()> {
        ensure!((1..=s.rows).contains(&m), "{m} rows in room for {}", s.rows);
        if let Some(a) = act { ensure!(m * HC_D <= a.hi.len(), "{m} rows of activations in room for {}", a.hi.len()); }
        if let Some(a) = &self.any { return a.read((&self.down, &self.up, &self.gamma), res, prev, res_out, mixed, inject, act, m, launch); }
        let d = planes(&self.down);
        let (blk, jp) = prev.unwrap_or((res, res));
        // rows to a block: the weights are read once for them, the work of each is the same
        let rr = if m == 1 || (HC_ROW_FROM..=HC_ROW_TO).contains(&m) { 1 } else if m == 2 { 2 } else { 4 };
        launch(&format!("q4_hc_down_{rr}"), &[res, blk, jp, res_out, (&self.gamma, 0), d[0], d[2], (&s.inv, 0), (&s.pz, 0)],
               &[self.n as u32, prev.is_some() as u32, EPS.to_bits(), m as u32], [self.n.div_ceil(8) as u32, HC_STREAMS as u32, m.div_ceil(rr) as u32], [256, 1, 1])?;
        let u = planes(&self.up);
        let (hi, lo, meta) = act.map_or((&s.pz, &s.pz, &s.pz), |a| (&a.hi, &a.lo, &a.meta));
        launch(&format!("q4_hc_up_{rr}"), &[res_out, (&self.gamma, 0), (&s.pz, 0), (&s.inv, 0), u[0], u[2], mixed, (hi, 0), (lo, 0), (meta, 0), inject, ahead.map_or((&s.pz, 0), |a| a.0)],
               &[self.n as u32, act.is_some() as u32, m as u32, ahead.map_or(0, |a| (a.1.min(ahead_bytes()) / 128) as u32)], [(HC_D / 32) as u32, m.div_ceil(rr) as u32, 1], [512, 1, 1])
    }
}

/// Windows of these rows read a block row to a row (the weights come from the L2 again for each), which takes less than rows in fours.
const HC_ROW_FROM: usize = 5;
const HC_ROW_TO: usize = 16;

/// `res[m]` as four copies of `emb[m]`.
pub fn hc_init(emb: (&CuBuf, u64), res: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
    launch("q4_hc_init", &[emb, res], &[m as u32], [(m * HC_D / 4 * HC_STREAMS).div_ceil(256) as u32, 1, 1], [256, 1, 1])
}

/// Run `launch` as single dispatches on `g`, for tests and tools.
pub fn eager(g: &CudaGpu) -> impl Fn(&str, &[(&CuBuf, u64)], &[u32], [u32; 3], [u32; 3]) -> Result<()> + '_ {
    move |name, b, v, gr, bl| { let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc) }
}

// ---- the gated delta-net mixer -------------------------------------------------------------------------

/// Key heads, value heads, their width, and the convolution's channels (q, k and v) and taps.
pub const GDN_HK: usize = 16;
pub const GDN_HV: usize = 32;
pub const GDN_S: usize = 128;
pub const GDN_CH: usize = (2 * GDN_HK + GDN_HV) * GDN_S;
pub const GDN_Z: usize = GDN_HV * GDN_S;
const GDN_TAPS: usize = 3;
/// Width of the input projection's output: q, k, v, the gate, and the two rows of gates per value head.
const GDN_PROJ: usize = GDN_CH + GDN_Z + 2 * GDN_HV;
/// Rows a step takes at most (`kernels::step::KEPT_ROWS`).
pub const GDN_ROWS: usize = crate::kernels::step::KEPT_ROWS;

/// The mixer of a recurrent layer: the projection of a row into `[q k v | z | beta alpha]`, the convolution, the
/// gates, the delta rule, the gated norm, and the output projection.
pub struct GdnLayer {
    win: PqGroup,
    wout: PqGroup,
    conv_w: CuBuf,
    dt: CuBuf,
    a: CuBuf,
    norm: CuBuf,
    /// The file's `ssm_beta_alpha` holds beta's rows first (else alpha's).
    pub beta_first: bool,
    eps: f32,
}

/// What a layer keeps between steps: the state of its heads and the taps of its convolution, for `slots`
/// sequences, and what a step that may be taken back keeps beside them.
pub struct GdnState {
    pub ssm: CuBuf,
    pub conv: CuBuf,
    kept: CuBuf,
    ctl: CuBuf,
    cnt: CuBuf,
}

impl GdnState {
    /// The control words of a step of `m` rows (before it is launched or recorded): see [`Keep`]. A recorded step
    /// replays with the words it was last fed.
    pub fn feed(&mut self, gpu: &CudaGpu, m: usize, keep: Option<Keep>) -> Result<()> {
        let k = keep.unwrap_or(Keep { count: 0, write: false, fresh: true });
        let ctl = [0u32, m as u32, 0, 0, k.count, k.write as u32, k.fresh as u32, 0];
        gpu.write_bytes(&mut self.ctl, 0, &ctl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// The control words, for steps that write those of many layers at once.
    pub(crate) fn ctl(&self) -> &CuBuf { &self.ctl }

    pub fn alloc(gpu: &CudaGpu, slots: usize) -> Result<GdnState> {
        let zero = |n: usize| -> Result<CuBuf> { let b = gpu.alloc_bytes(n)?; gpu.zero_bytes(&b, 0, n)?; Ok(b) };
        Ok(GdnState { ssm: zero(4 * slots * GDN_HV * GDN_S * GDN_S)?, conv: zero(4 * slots * GDN_TAPS * GDN_CH)?,
                      kept: zero(4 * GDN_HV * crate::kernels::step::KEPT)?, ctl: zero(32)?, cnt: zero(4 * GDN_HK)? })
    }
}

/// What the steps of a layer work in, for up to `rows` rows.
pub struct GdnScratch {
    rows: usize,
    y: CuBuf,
    /// The output projection's input, as the products take it.
    pub mid: PqAct,
}

impl GdnScratch {
    pub fn alloc(gpu: &CudaGpu, rows: usize) -> Result<GdnScratch> {
        ensure!(rows <= GDN_ROWS, "{rows} rows, at most {GDN_ROWS}");
        let mid = PqAct::alloc(gpu, rows * GDN_Z)?;
        mid.wide.set(true);
        Ok(GdnScratch { rows, y: gpu.alloc_bytes(4 * rows * GDN_PROJ)?, mid })
    }
}

/// How a step that may be taken back (`gdn_step_keep`) stands to the rows kept by those before it.
#[derive(Clone, Copy, Debug)]
pub struct Keep {
    /// Rows already kept that count: the state is brought up to date by them.
    pub count: u32,
    /// They are written into the state now (and the new rows are the only ones kept).
    pub write: bool,
    /// Nothing is kept yet: the taps of the convolution are still in the state.
    pub fresh: bool,
}

impl GdnLayer {
    /// Layer `l` of a Qwen4 file.
    pub fn load(gpu: &CudaGpu, g: &mut Gguf, l: usize) -> Result<GdnLayer> {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mut win = PqGroup::load(gpu, g, &[p("attn_qkv_gate.weight"), p("ssm_beta_alpha.weight")])?.context("the input projection has no planar form")?;
        ensure!(win.len() == 1, "the input projection is of two formats");
        let win = win.remove(0);
        let mut wout = PqGroup::load(gpu, g, &[p("ssm_out.weight")])?.context("the output projection has no planar form")?;
        let wout = wout.remove(0);
        ensure!(win.k == HC_D && win.n == GDN_PROJ, "input projection: {} rows of {}", win.n, win.k);
        ensure!(wout.k == GDN_Z && wout.n == HC_D, "output projection: {} rows of {}", wout.n, wout.k);
        let up = |g: &mut Gguf, n: &str, len: usize| -> Result<CuBuf> {
            let v = floats(g, n)?;
            ensure!(v.len() == len, "{n}: {} values, not {len}", v.len());
            gpu.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
        };
        Ok(GdnLayer { conv_w: up(g, &p("ssm_conv1d.weight"), 4 * GDN_CH)?, dt: up(g, &p("ssm_dt.bias"), GDN_HV)?, a: up(g, &p("ssm_a"), GDN_HV)?,
                      norm: up(g, &p("ssm_norm.weight"), GDN_S)?, win, wout, beta_first: true, eps: EPS })
    }

    pub fn bytes(&self) -> usize { self.win.buf.len() + self.wout.buf.len() }

    /// The start of what the layer's first launch reads.
    pub fn ahead(&self) -> ((&CuBuf, u64), usize) { first_rows(&self.win) }

    /// `m` rows (at most [`GDN_ROWS`]) of one sequence, in `act` as a read leaves them, through the layer: `out` gets
    /// their `[row][d]` block outputs. Without `keep` the state is updated in place, row by row; with it the rows are
    /// kept beside the state, to be written or taken back by [`Self::settle`]. The state has been fed the same
    /// `m` and `keep` ([`GdnState::feed`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, sc: &GdnScratch, st: &GdnState, act: &PqAct, out: (&CuBuf, u64), m: usize, keep: Option<Keep>, launch: &Launch) -> Result<()> {
        ensure!((1..=sc.rows).contains(&m), "{m} rows in room for {}", sc.rows);
        act.wide.set(true);
        crate::pq::matmul_act(std::slice::from_ref(&self.win), act, (&sc.y, 0), m, GDN_PROJ, false, crate::pq::PqPrec::Int16, launch)?;
        let (conv, ssm) = ((GDN_TAPS * GDN_CH) as u32, (GDN_HV * GDN_S * GDN_S) as u32);
        let common = [(&sc.y, 0u64), (&st.ssm, 0), (&st.conv, 0), (&self.conv_w, 0), (&self.dt, 0), (&self.a, 0), (&self.norm, 0),
                      (&sc.mid.hi, 0), (&sc.mid.lo, 0), (&sc.mid.meta, 0), (&st.ctl, 0)];
        let mut bufs = common.to_vec();
        bufs.push(if keep.is_some() { (&st.kept, 0) } else { (&st.cnt, 0) });
        let mode = 1 | if self.beta_first { 2 } else { 0 };
        launch(if keep.is_some() { "gdn_step_keep_q4" } else { "gdn_step_q4" }, &bufs,
               &[GDN_HK as u32, GDN_HV as u32, conv, ssm, self.eps.to_bits(), mode], [GDN_HV as u32, 1, 1], [1024, 1, 1])?;
        crate::pq::matmul_act(std::slice::from_ref(&self.wout), &sc.mid, out, m, HC_D, false, crate::pq::PqPrec::Int16, launch)
    }

    /// Of the rows kept by steps with `keep`, the first `count` are the ones that count: write them into the state
    /// and the taps and drop the rest.
    pub fn settle(gpu: &CudaGpu, st: &mut GdnState, count: u32, launch: &Launch) -> Result<()> {
        gpu.write_bytes(&mut st.ctl, 0, &[0u32, 0, 0, 0, count, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        launch("gdn_step_settle", &[(&st.ssm, 0), (&st.conv, 0), (&st.kept, 0), (&st.ctl, 0)], &[GDN_HK as u32, GDN_HV as u32], [GDN_HV as u32, 1, 1], [1024, 1, 1])
    }
}

// ---- the sparse attention mixer ------------------------------------------------------------------------

/// Query heads, key/value heads, their width; the indexer's heads, their width, the cells of a pooled key, and the
/// blocks a row takes.
pub const QSA_HQ: usize = 16;
pub const QSA_HKV: usize = 2;
pub const QSA_D: usize = 256;
pub const QSA_IH: usize = 4;
pub const QSA_ID: usize = 128;
pub const QSA_POOL: usize = 4;
pub const QSA_BLOCKS: usize = 512;
/// Width of the first projection's rows: per head q and its gate, then k, then v.
pub const QSA_YW: usize = 2 * QSA_HQ * QSA_D + 2 * QSA_HKV * QSA_D;
/// Width of the indexer's rows: its q heads, then its k.
const QSA_IW: usize = QSA_IH * QSA_ID + QSA_ID;
/// Cells of a span of the attention, and spans at most (the 2,048 cells and the open tail).
const QSA_SPAN: usize = 32;
const QSA_NSPAN: usize = (QSA_BLOCKS * QSA_POOL + QSA_POOL - 1).div_ceil(QSA_SPAN);
/// Cells a block of `q4a_attn_w` takes (the many-row form), and how many of those a row can have.
const QSA_SUP: usize = 128;
const QSA_NSUP: usize = (QSA_BLOCKS * QSA_POOL + QSA_POOL - 1).div_ceil(QSA_SUP);
/// Rows a step takes at most.
pub const QSA_ROWS: usize = 16;

/// The mixer of an attention layer: the projections of q (with its gate), k and v, the indexer's, the norms, and the
/// output projection.
pub struct QsaLayer {
    qkv: PqGroup,
    wo: PqGroup,
    /// the indexer's q rows (512), then its k rows (128), bf16
    idx: CuBuf,
    qn: CuBuf,
    kn: CuBuf,
    iqn: CuBuf,
    ikn: CuBuf,
}

/// What a layer keeps: its keys and values (f16, `[kv head][cap][256]`), the indexer's raw keys and the pooled ones
/// (f32), for one sequence of up to `cap` cells; and the control words of a step.
pub struct QsaState {
    pub cap: usize,
    pub kc: CuBuf,
    pub vc: CuBuf,
    pub rawk: CuBuf,
    pub pool: CuBuf,
    ctl: CuBuf,
}

impl QsaState {
    pub fn alloc(gpu: &CudaGpu, cap: usize) -> Result<QsaState> {
        ensure!(cap % 64 == 0 && cap >= 64, "{cap} cells, in multiples of 64");
        ensure!(cap <= 36864, "{cap} cells: the select takes at most 9,216 blocks");
        let zero = |n: usize| -> Result<CuBuf> { let b = gpu.alloc_bytes(n)?; gpu.zero_bytes(&b, 0, n)?; Ok(b) };
        Ok(QsaState { cap, kc: zero(2 * QSA_HKV * cap * QSA_D)?, vc: zero(2 * QSA_HKV * cap * QSA_D)?, rawk: zero(4 * cap * QSA_ID)?,
                      pool: zero(4 * (cap / QSA_POOL) * QSA_ID)?, ctl: zero(32)? })
    }

    /// The control words of a step of `m` rows at the positions `pos0 ..` (before it is launched or recorded; a
    /// recorded step replays with the words it was last fed).
    pub fn feed(&mut self, gpu: &CudaGpu, pos0: usize, m: usize) -> Result<()> {
        ensure!(pos0 + m <= self.cap, "{} cells in room for {}", pos0 + m, self.cap);
        gpu.write_bytes(&mut self.ctl, 0, &[pos0 as u32, m as u32, 0, 0, 0, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// The control words, for tests of single kernels.
    #[doc(hidden)]
    pub fn ctl(&self) -> &CuBuf { &self.ctl }

    pub fn bytes(&self) -> usize { self.kc.len() + self.vc.len() + self.rawk.len() + self.pool.len() }
}

/// What the steps of a layer work in, for up to `rows` rows of a sequence of up to `cap` cells.
pub struct QsaScratch {
    rows: usize,
    cap: usize,
    y: CuBuf,
    iy: CuBuf,
    qh: CuBuf,
    iqs: CuBuf,
    /// the blocks' scores, `[row][cap / 4]`
    pub score: CuBuf,
    /// the blocks each row takes, ascending, `[row][512]`, and how many
    pub sel: CuBuf,
    pub cnt: CuBuf,
    po: CuBuf,
    pml: CuBuf,
    /// The output projection's input, as the products take it.
    pub mid: PqAct,
}

impl QsaScratch {
    pub fn alloc(gpu: &CudaGpu, rows: usize, cap: usize) -> Result<QsaScratch> {
        ensure!(rows <= QSA_ROWS, "{rows} rows, at most {QSA_ROWS}");
        Self::alloc_many(gpu, rows, cap)
    }

    /// Room for up to `rows` rows (any number) of the many-row kernels of a prompt.
    pub fn alloc_many(gpu: &CudaGpu, rows: usize, cap: usize) -> Result<QsaScratch> {
        let mid = PqAct::alloc(gpu, rows * QSA_HQ * QSA_D)?;
        mid.wide.set(true);
        // rows of partial sums: all of them (`OJAS_Q4_QSA_SUB`, for measuring: the attention a launch takes that many rows, so room for as many)
        let sub: usize = std::env::var("OJAS_Q4_QSA_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(rows);
        let po_rows = (sub.clamp(1, rows.max(1)) * QSA_NSUP).max(rows.min(QSA_ROWS) * QSA_NSPAN);
        Ok(QsaScratch { rows, cap, y: gpu.alloc_bytes(4 * rows * QSA_YW)?, iy: gpu.alloc_bytes(4 * rows * QSA_IW)?,
                        qh: gpu.alloc_bytes(2 * rows * QSA_HQ * QSA_D)?, iqs: gpu.alloc_bytes(4 * rows * QSA_IH * QSA_ID)?,
                        score: gpu.alloc_bytes(4 * rows * (cap / QSA_POOL))?, sel: gpu.alloc_bytes(4 * rows * QSA_BLOCKS)?, cnt: gpu.alloc_bytes(4 * rows)?,
                        po: gpu.alloc_bytes(4 * po_rows * QSA_HKV * 8 * QSA_D)?, pml: gpu.alloc_bytes(8 * po_rows * QSA_HKV * 8)?, mid })
    }
}

impl QsaLayer {
    /// Layer `l` of a Qwen4 file.
    pub fn load(gpu: &CudaGpu, g: &mut Gguf, l: usize) -> Result<QsaLayer> {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mut qkv = PqGroup::load(gpu, g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")])?.context("q, k and v have no planar form")?;
        ensure!(qkv.len() == 1, "q, k and v are of several formats");
        let qkv = qkv.remove(0);
        let mut wo = PqGroup::load(gpu, g, &[p("attn_output.weight")])?.context("the output projection has no planar form")?;
        let wo = wo.remove(0);
        ensure!(qkv.k == HC_D && qkv.n == QSA_YW, "q, k and v: {} rows of {}", qkv.n, qkv.k);
        ensure!(wo.k == QSA_HQ * QSA_D && wo.n == HC_D, "output projection: {} rows of {}", wo.n, wo.k);
        let mut idx = Vec::new();
        for (n, rows) in [("indexer.q_proj.weight", QSA_IH * QSA_ID), ("indexer.k_proj.weight", QSA_ID)] {
            let (dims, ty, raw) = g.read_tensor_raw(&p(n))?;
            ensure!(ty == 30 && dims[0] as usize == HC_D && raw.len() == 2 * rows * HC_D, "{n}: type {ty}, dims {dims:?}");
            idx.extend(raw);
        }
        let up = |g: &mut Gguf, n: &str, len: usize| -> Result<CuBuf> {
            let v = floats(g, &p(n))?;
            ensure!(v.len() == len, "{n}: {} values, not {len}", v.len());
            gpu.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
        };
        Ok(QsaLayer { qn: up(g, "attn_q_norm.weight", QSA_D)?, kn: up(g, "attn_k_norm.weight", QSA_D)?, iqn: up(g, "indexer.q_norm.weight", QSA_ID)?,
                      ikn: up(g, "indexer.k_norm.weight", QSA_ID)?, idx: gpu.upload_bytes(&idx)?, qkv, wo })
    }

    pub fn bytes(&self) -> usize { self.qkv.buf.len() + self.wo.buf.len() + self.idx.len() }

    /// The start of what the layer's first launch reads.
    pub fn ahead(&self) -> ((&CuBuf, u64), usize) { first_rows(&self.qkv) }

    /// From the projections `y` (and the indexer's, in the scratch) of the rows the state was fed to the output projection's input
    /// `mid`: the norms and the caches, the blocks' scores and the choice of them, the attention.
    #[allow(clippy::type_complexity)]
    fn look(&self, sc: &QsaScratch, st: &QsaState, y: (&CuBuf, u64), iy: (&CuBuf, u64), mid: [(&CuBuf, u64); 3], (cap, eps, m32): (u32, u32, u32), wide: bool, launch: &Launch) -> Result<()> {
        launch("q4a_prep", &[y, iy, (&self.qn, 0), (&self.kn, 0), (&self.iqn, 0), (&sc.qh, 0), (&st.kc, 0), (&st.vc, 0), (&sc.iqs, 0), (&st.rawk, 0), (&st.ctl, 0)],
               &[cap, eps], [4, m32, 1], [256, 1, 1])?;
        launch("q4a_score", &[(&sc.iqs, 0), (&st.rawk, 0), (&self.ikn, 0), (&st.pool, 0), (&sc.score, 0), (&st.ctl, 0)], &[m32, cap / QSA_POOL as u32, eps], [cap / 32, m32.div_ceil(16), 1], [256, 1, 1])?;
        launch("q4a_select", &[(&sc.score, 0), (&sc.sel, 0), (&sc.cnt, 0), (&st.ctl, 0)], &[cap / QSA_POOL as u32], [m32, 1, 1], [1024, 1, 1])?;
        launch(if wide { if std::env::var("OJAS_Q4_ATTN_W1").is_ok_and(|v| v == "0") { "q4a_attn_w" } else { "q4a_attn_w1" } } else { "q4a_attn" }, &[(&sc.qh, 0), (&st.kc, 0), (&st.vc, 0), (&sc.sel, 0), (&sc.cnt, 0), (&sc.po, 0), (&sc.pml, 0), (&st.ctl, 0)], &[cap],
               [if wide { QSA_NSUP } else { QSA_NSPAN } as u32, QSA_HKV as u32, m32], [128, 1, 1])?;
        launch(if wide { "q4a_merge_w" } else { "q4a_merge" }, &[(&sc.po, 0), (&sc.pml, 0), y, (&sc.sel, 0), (&sc.cnt, 0), mid[0], mid[1], mid[2], (&st.ctl, 0)],
               &[], [(QSA_HQ * 8) as u32, m32, 1], [256, 1, 1])
    }

    /// [`Self::look`] with the many-row kernels for `k` rows at the positions from `pos`: the norms, scores and choices of all of them together, the attention and its
    /// merge in launches of `OJAS_Q4_QSA_SUB` rows (all of them unless set: sixteen at a time keeps the partial sums in the card's cache and measured slower). The same bits, a row's sums being what they are whoever is with it.
    #[allow(clippy::too_many_arguments)]
    fn look_many(&self, gpu: &CudaGpu, sc: &QsaScratch, st: &mut QsaState, pos: usize, y: (&CuBuf, u64), iy: (&CuBuf, u64), mid: [(&CuBuf, u64); 3], k: usize, launch: &Launch) -> Result<()> {
        let (cap, eps, m32) = (st.cap as u32, EPS.to_bits(), k as u32);
        st.feed(gpu, pos, k)?;
        launch("q4a_prep", &[y, iy, (&self.qn, 0), (&self.kn, 0), (&self.iqn, 0), (&sc.qh, 0), (&st.kc, 0), (&st.vc, 0), (&sc.iqs, 0), (&st.rawk, 0), (&st.ctl, 0)],
               &[cap, eps], [4, m32, 1], [256, 1, 1])?;
        launch("q4a_score", &[(&sc.iqs, 0), (&st.rawk, 0), (&self.ikn, 0), (&st.pool, 0), (&sc.score, 0), (&st.ctl, 0)], &[m32, cap / QSA_POOL as u32, eps], [cap / 32, m32.div_ceil(16), 1], [256, 1, 1])?;
        launch("q4a_select", &[(&sc.score, 0), (&sc.sel, 0), (&sc.cnt, 0), (&st.ctl, 0)], &[cap / QSA_POOL as u32], [m32, 1, 1], [1024, 1, 1])?;
        let attn = if std::env::var("OJAS_Q4_ATTN_W1").is_ok_and(|v| v == "0") { "q4a_attn_w" } else { "q4a_attn_w1" };
        let sub = std::env::var("OJAS_Q4_QSA_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(k).clamp(1, k.max(1));
        for j in (0..k).step_by(sub) {
            let n = sub.min(k - j);
            // bytes of a row: of `qh` (16 heads of 256 halves), of `sel`, of `cnt`, of `y`, of the output projection's input (two planes of 4,096 and the factors)
            let (qh, sel, cnt, yr, hi, fac) = ((j * QSA_HQ * QSA_D * 2) as u64, (j * 4 * QSA_BLOCKS) as u64, (4 * j) as u64, (4 * j * QSA_YW) as u64, (j * QSA_HQ * QSA_D) as u64, (j * QSA_HQ * QSA_D / 4) as u64);
            st.feed(gpu, pos + j, n)?;
            launch(attn, &[(&sc.qh, qh), (&st.kc, 0), (&st.vc, 0), (&sc.sel, sel), (&sc.cnt, cnt), (&sc.po, 0), (&sc.pml, 0), (&st.ctl, 0)], &[cap],
                   [QSA_NSUP as u32, QSA_HKV as u32, n as u32], [128, 1, 1])?;
            launch("q4a_merge_w", &[(&sc.po, 0), (&sc.pml, 0), (y.0, y.1 + yr), (&sc.sel, sel), (&sc.cnt, cnt), (mid[0].0, mid[0].1 + hi), (mid[1].0, mid[1].1 + hi), (mid[2].0, mid[2].1 + fac), (&st.ctl, 0)],
                   &[], [(QSA_HQ * 8) as u32, n as u32, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    /// `m` rows (at most [`QSA_ROWS`]) of one sequence at the positions the state was fed, `x` as f32 (for the
    /// indexer) and `act` quantised (as a read leaves them), through the layer: `out` gets their `[row][d]` block outputs.
    /// The rows' keys and values join the caches; the state has been fed the same `m` ([`QsaState::feed`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, sc: &QsaScratch, st: &QsaState, act: &PqAct, x: (&CuBuf, u64), out: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
        ensure!((1..=sc.rows.min(QSA_ROWS)).contains(&m), "{m} rows in room for {}", sc.rows.min(QSA_ROWS));
        ensure!(sc.cap == st.cap, "scratch for {} cells, state of {}", sc.cap, st.cap);
        act.wide.set(true);
        let (cap, eps, m32) = (st.cap as u32, EPS.to_bits(), m as u32);
        crate::pq::matmul_act(std::slice::from_ref(&self.qkv), act, (&sc.y, 0), m, QSA_YW, false, crate::pq::PqPrec::Int16, launch)?;
        launch("q4a_idx", &[x, (&self.idx, 0), (&sc.iy, 0)], &[m32], [(QSA_IW / 4) as u32, 1, 1], [128, 1, 1])?;
        self.look(sc, st, (&sc.y, 0), (&sc.iy, 0), [(&sc.mid.hi, 0), (&sc.mid.lo, 0), (&sc.mid.meta, 0)], (cap, eps, m32), false, launch)?;
        crate::pq::matmul_act(std::slice::from_ref(&self.wo), &sc.mid, out, m, HC_D, false, crate::pq::PqPrec::Int16, launch)
    }
}
