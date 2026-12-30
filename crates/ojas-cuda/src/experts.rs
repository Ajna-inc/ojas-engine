//! The routed-expert feed-forward layer, for every model family that has one: a router scores the
//! experts for each row, the best few are taken, and their SwiGLU products are added up by weight,
//! with an optional shared expert that every row takes.
//!
//! The experts stay on the card, whole tensors in the planar form of their own block formats
//! ([`PqGroup`]: the file's values and byte count). A layer is three launches for one row and four
//! for more (`kernels::experts`); nothing comes back to the host between them, so a layer can be
//! recorded and replayed.
//!
//! A row's result has the same bits alone and beside any number of others.
//!
//! A projection of the row before the router's experts and after their sum (a latent space) would go
//! around [`ExpertLayer::forward`]: the layer itself only sees rows of `d` values.
use crate::device::{CuBuf, CudaGpu};
use crate::pq::{PqFmt, PqGroup};
use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::{self, Gguf};

#[path = "experts_cache.rs"]
pub mod cache;

/// How a launch is made: kernel, buffers with byte offsets, scalars, blocks, threads a block.
pub type Launch<'a> = dyn Fn(&str, &[(&CuBuf, u64)], &[u32], [u32; 3], [u32; 3]) -> Result<()> + 'a;

/// How the scores become weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Router { Softmax, Sigmoid }

#[derive(Clone, Debug)]
pub struct ExpertCfg {
    /// Width of a row.
    pub d: usize,
    pub experts: usize,
    /// Experts a row takes.
    pub used: usize,
    /// Hidden width of an expert.
    pub ffn: usize,
    /// Hidden width of the shared expert, 0 without one.
    pub ffn_shared: usize,
    pub router: Router,
    /// The chosen experts' weights are divided by their sum.
    pub norm: bool,
    /// Factor on the chosen experts' weights.
    pub scale: f32,
}

pub const MAX_EXPERTS: usize = 512;
pub const MAX_USED: usize = 16;
/// Rows from which a block takes sixteen of an expert's rows instead of eight.
const WIDE_FROM: usize = 64;
/// Rows from which it takes thirty-two, and the router its larger tiles.
const PROMPT_FROM: usize = 1024;
/// Rows up to which each is routed on its own, sooner done than the tiles.
const FEW_ROUTED: usize = 16;

impl ExpertCfg {
    fn check(&self) -> Result<()> {
        ensure!(self.d % 256 == 0 && self.ffn % 256 == 0 && self.ffn_shared % 256 == 0,
            "widths {} / {} / {} are not multiples of 256", self.d, self.ffn, self.ffn_shared);
        ensure!((1..=MAX_EXPERTS).contains(&self.experts), "{} experts (at most {MAX_EXPERTS})", self.experts);
        ensure!((1..=MAX_USED.min(self.experts)).contains(&self.used), "{} experts a row (at most {MAX_USED})", self.used);
        ensure!(self.ffn > 0 && self.ffn.max(self.ffn_shared) <= 8192, "an expert {} wide", self.ffn.max(self.ffn_shared));
        Ok(())
    }

    /// Work items that `m` rows can make at most, `r` pairs to an item.
    fn items(&self, m: usize, r: usize) -> usize {
        let pairs = m * self.used;
        (pairs + self.experts.min(pairs) * (r - 1)) / r
    }

    fn rows_per_block(m: usize) -> usize { if m < WIDE_FROM { 8 } else if m < PROMPT_FROM { 16 } else { 32 } }
}

/// The projections of one or of all experts.
pub struct Glu { pub gate: PqGroup, pub up: PqGroup, pub down: PqGroup }

pub struct ExpertLayer {
    pub cfg: ExpertCfg,
    /// f32 rows of `d`: the experts', then the shared expert's gate
    router: CuBuf,
    /// f32, added to the scores for the choice only
    bias: Option<CuBuf>,
    routed: Glu,
    shared: Option<Glu>,
    shared_gate: bool,
    /// Set where the routed experts are not all on the card: they are in a cache of slots filled from the file ([`cache`]).
    cached: Option<cache::LayerCache>,
}

/// What the layers of a model work in, one after another.
pub struct ExpertScratch {
    rows: usize,
    logit: CuBuf,
    /// The chosen experts, `used` a row, best first.
    pub ids: CuBuf,
    /// Their weights and the shared expert's, `used + 1` a row.
    pub weights: CuBuf,
    hi: CuBuf,
    meta: CuBuf,
    ctl: CuBuf,
    list: CuBuf,
    item: CuBuf,
    /// the gated activations in 16 bits
    ahi: CuBuf,
    ameta: CuBuf,
    parts: CuBuf,
    /// Room for the exact path at `rows` rows, or for the prompt path only.
    exact: bool,
}

impl ExpertScratch {
    /// Room for up to `rows` rows at a time of a layer like `cfg`.
    pub fn alloc(gpu: &CudaGpu, cfg: &ExpertCfg, rows: usize) -> Result<ExpertScratch> { Self::with(gpu, cfg, rows, true) }

    /// The same for [`ExpertLayer::forward_prompt`] alone, which needs little more than half of it.
    pub fn alloc_prompt(gpu: &CudaGpu, cfg: &ExpertCfg, rows: usize) -> Result<ExpertScratch> { Self::with(gpu, cfg, rows, false) }

    fn with(gpu: &CudaGpu, cfg: &ExpertCfg, rows: usize, exact: bool) -> Result<ExpertScratch> {
        cfg.check()?;
        let (pairs, k, wide) = (rows * cfg.used, cfg.used, cfg.used * cfg.ffn + cfg.ffn_shared);
        let ctl = gpu.alloc_bytes(4 * (2 + rows.div_ceil(16).max(FEW_ROUTED)))?;
        gpu.zero_bytes(&ctl, 0, ctl.len())?;
        Ok(ExpertScratch {
            rows,
            logit: gpu.alloc_bytes(4 * rows * (cfg.experts + 1))?,
            ids: gpu.alloc_bytes(4 * pairs)?,
            weights: gpu.alloc_bytes(4 * rows * (k + 1))?,
            // one buffer of two planes, or of f16
            hi: gpu.alloc_bytes(2 * rows * cfg.d)?,
            meta: gpu.alloc_bytes(rows * cfg.d / 4)?,
            ctl,
            list: gpu.alloc_bytes(4 * pairs)?,
            item: gpu.alloc_bytes(16 * cfg.items(rows, 8))?,
            ahi: gpu.alloc_bytes(2 * rows * wide)?,
            ameta: gpu.alloc_bytes(rows * wide / 4)?,
            parts: gpu.alloc_bytes(if rows > 1 { (if exact { 4 } else { 2 }) * rows * (k + (cfg.ffn_shared > 0) as usize) * cfg.d } else { 4 })?,
            exact,
        })
    }
}

/// Tensor names of a layer, after its prefix.
const ROUTED: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
const SHARED: [&str; 3] = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"];

fn floats(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    let (dims, ty, raw) = g.read_tensor_raw(name).with_context(|| format!("reading {name}"))?;
    if ty == 0 { return Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()); }
    let n = dims.iter().product::<u64>() as usize;
    Ok(gguf::dequant_to_f16(&raw, ty, n).chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
}

impl ExpertLayer {
    /// The router's rows: what the layer's first launch reads, for [`crate::qwen4::HcMix::read_ahead`].
    pub fn ahead(&self) -> ((&CuBuf, u64), usize) { ((&self.router, 0), self.router.len()) }

    /// `router`: `experts` rows of `d`; `shared_gate`: `d` values whose product with a row, through a
    /// sigmoid, scales the shared expert (without it its factor is one).
    pub fn new(gpu: &CudaGpu, cfg: ExpertCfg, router: &[f32], bias: Option<&[f32]>, routed: Glu, shared: Option<Glu>,
               shared_gate: Option<&[f32]>) -> Result<ExpertLayer> {
        cfg.check()?;
        ensure!(router.len() == cfg.d * cfg.experts, "a router of {} values", router.len());
        ensure!(bias.is_none_or(|b| b.len() == cfg.experts), "a router bias of another length");
        ensure!(shared_gate.is_none_or(|g| g.len() == cfg.d && shared.is_some()), "a gate without its shared expert");
        ensure!(shared.is_some() == (cfg.ffn_shared > 0), "the shared expert's width and weights disagree");
        let fits = |g: &Glu, n: usize, ffn: usize| -> Result<()> {
            for (p, k, rows, what) in [(&g.gate, cfg.d, ffn, "gate"), (&g.up, cfg.d, ffn, "up"), (&g.down, ffn, cfg.d, "down")] {
                ensure!(p.k == k && p.n == n * rows, "{what}: {} rows of {}, not {} of {k}", p.n, p.k, n * rows);
            }
            ensure!(g.gate.fmt == g.up.fmt, "gate in {:?} and up in {:?}", g.gate.fmt, g.up.fmt);
            Ok(())
        };
        fits(&routed, cfg.experts, cfg.ffn)?;
        if let Some(s) = &shared { fits(s, 1, cfg.ffn_shared)?; }
        let mut rows = router.to_vec();
        rows.extend_from_slice(shared_gate.unwrap_or(&[]));
        let up = |v: &[f32]| gpu.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        Ok(ExpertLayer { router: up(&rows)?, bias: bias.map(up).transpose()?, routed, shared, shared_gate: shared_gate.is_some(), cfg, cached: None })
    }

    /// The layer whose tensors start with `prefix` ("blk.3."). A shared expert is taken where `cfg`
    /// has one, its gate and the router's bias where the file has them.
    pub fn load(gpu: &CudaGpu, g: &mut Gguf, prefix: &str, cfg: ExpertCfg) -> Result<ExpertLayer> {
        let name = |s: &str| format!("{prefix}{s}");
        let mut glu = |names: [&str; 3]| -> Result<Glu> {
            let mut one = |s: &str| -> Result<PqGroup> {
                let n = name(s);
                let mut v = PqGroup::load(gpu, g, std::slice::from_ref(&n))?.with_context(|| format!("{n}: a format without a planar form"))?;
                Ok(v.remove(0))
            };
            Ok(Glu { gate: one(names[0])?, up: one(names[1])?, down: one(names[2])? })
        };
        let routed = glu(ROUTED)?;
        let shared = if cfg.ffn_shared > 0 { Some(glu(SHARED)?) } else { None };
        let router = floats(g, &name("ffn_gate_inp.weight"))?;
        let mut maybe = |s: &str| if g.tensors.contains_key(&name(s)) { floats(g, &name(s)).map(Some) } else { Ok(None) };
        let gate = if shared.is_some() { maybe("ffn_gate_inp_shexp.weight")? } else { None };
        let bias = maybe("exp_probs_b.bias")?;
        Self::new(gpu, cfg, &router, bias.as_deref(), routed, shared, gate.as_deref())
    }

    /// Bytes on the card.
    pub fn bytes(&self) -> usize {
        let glu = |g: &Glu| g.gate.buf.len() + g.up.buf.len() + g.down.buf.len();
        self.router.len() + glu(&self.routed) + self.shared.as_ref().map_or(0, glu)
    }

    /// [`forward`](Self::forward), or for a layer with a pool of experts [`forward_cached`](Self::forward_cached).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, gpu: &CudaGpu, s: &ExpertScratch, x: (&CuBuf, u64), out: (&CuBuf, u64), m: usize, accum: bool, launch: &Launch) -> Result<()> {
        if self.cached.is_some() { self.forward_cached(gpu, s, x, out, m, accum, launch) } else { self.forward(s, x, out, m, accum, launch) }
    }

    /// `out[m] (+)= layer(x[m])` for `m` rows of `d` f32 each, `x` and `out` with byte offsets that
    /// are multiples of 16. The kernels are those of the family `experts`.
    pub fn forward(&self, s: &ExpertScratch, x: (&CuBuf, u64), out: (&CuBuf, u64), m: usize, accum: bool, launch: &Launch) -> Result<()> {
        let c = &self.cfg;
        ensure!(self.cached.is_none(), "a layer with a pool of experts runs through `run`");
        ensure!((1..=s.rows).contains(&m), "{m} rows in room for {}", s.rows);
        ensure!(s.exact, "room for the prompt path only");
        // the kernels move the base of the activation factors by `values / 32` blocks for the shared expert's rows (`exp_from`, values =
        // rows * used * ffn); the factors lie in groups of eight blocks (`pq_factors`), so that must be whole groups: ffn a multiple of 256
        ensure!(c.ffn % 256 == 0, "the expert width {} is no multiple of 256: the shared expert's activations would not start at a group of factors", c.ffn);
        let (lo, alo) = ((s.rows * c.d) as u64, (s.rows * (c.used * c.ffn + c.ffn_shared)) as u64);
        let (d, e, k, n, ns) = (c.d as u32, c.experts as u32, c.used as u32, c.ffn as u32, c.ffn_shared as u32);
        let flags = self.flags();
        let sh = self.shared.as_ref().unwrap_or(&self.routed);
        let f = |g: &PqGroup| g.fmt as u32;
        let scores = c.experts + self.shared_gate as usize;
        let bias = self.bias.as_ref().unwrap_or(&self.router);
        let mut route = vec![x, (&self.router, 0), (bias, 0), (&s.logit, 0), (&s.ids, 0), (&s.weights, 0), (&s.hi, 0), (&s.hi, lo), (&s.meta, 0), (&s.ctl, 0)];
        let mut rc = vec![d, e, k, flags, c.scale.to_bits()];
        let r = ExpertCfg::rows_per_block(m);
        route.extend([(&s.list, 0), (&s.item, 0)]);
        rc.extend([m as u32, r as u32]);
        if m <= FEW_ROUTED {
            launch("exp_route_few", &route, &rc, [scores.div_ceil(2) as u32 + 1, m as u32, 1], [64, 1, 1])?;
        } else if m >= PROMPT_FROM {
            launch("exp_route_wide", &route, &rc, [scores.div_ceil(32) as u32 + 1, m.div_ceil(32) as u32, 1], [512, 1, 1])?;
        } else {
            launch("exp_route", &route, &rc, [scores.div_ceil(16) as u32 + 1, m.div_ceil(16) as u32, 1], [256, 1, 1])?;
        }
        if m == 1 {
            let bufs = glu(vec![(&s.hi, 0), (&s.hi, lo), (&s.meta, 0), (&s.ids, 0), (&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0)], &[&self.routed.gate, &self.routed.up, &sh.gate, &sh.up]);
            launch("exp_gu1", &bufs, &[d, n, k, f(&self.routed.gate), ns, f(&sh.gate)], [(k * n + ns) / 32, 1, 1], [256, 1, 1])?;
            let bufs = glu(vec![(&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0), (&s.ids, 0), (&s.weights, 0), out], &[&self.routed.down, &sh.down]);
            return launch("exp_down1", &bufs, &[n, d, k, f(&self.routed.down), ns, f(&sh.down), accum as u32], [d.div_ceil(DOWN1_WARPS), 1, 1], [32 * DOWN1_WARPS, 1, 1]);
        }
        if few_rows_in_line(m) {
            // two to four rows: the structure of one row, the weights of an expert read once for its rows (`rr` rows to a block at most)
            let rr = if m == 2 { 2 } else { 4 };
            let blocks = |out: usize, outs: usize, tile: usize| (outs.div_ceil(tile) * m.div_ceil(rr) + out.div_ceil(tile) * c.items(m, r)) as u32;
            let bufs = glu(vec![(&s.hi, 0), (&s.hi, lo), (&s.meta, 0), (&s.ctl, 0), (&s.item, 0), (&s.list, 0), (&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0)], &[&self.routed.gate, &self.routed.up, &sh.gate, &sh.up]);
            launch(&format!("exp_gu_f{rr}"), &bufs, &[d, n, k, f(&self.routed.gate), ns, f(&sh.gate), m as u32], [blocks(c.ffn, c.ffn_shared, 32), 1, 1], [128, 1, 1])?;
            let bufs = glu(vec![(&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0), (&s.ctl, 0), (&s.item, 0), (&s.list, 0), (&s.parts, 0)], &[&self.routed.down, &sh.down]);
            launch(&format!("exp_down_f{rr}"), &bufs, &[n, d, k, f(&self.routed.down), ns, f(&sh.down), m as u32],
                   [blocks(c.d, if ns > 0 { c.d } else { 0 }, 64), 1, 1], [128, 1, 1])?;
            return launch("exp_combine", &[(&s.parts, 0), (&s.weights, 0), out], &[d, k, (ns > 0) as u32, m as u32, accum as u32], [(m * c.d / 4).div_ceil(256) as u32, 1, 1], [256, 1, 1]);
        }
        // the blocks of the items there can be; those past the items there are return at once
        let blocks = |out: usize, outs: usize, tile: usize| (outs.div_ceil(tile) * m.div_ceil(r) + out.div_ceil(tile) * c.items(m, r)) as u32;
        let bufs = glu(vec![(&s.hi, 0), (&s.hi, lo), (&s.meta, 0), (&s.ctl, 0), (&s.item, 0), (&s.list, 0), (&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0)], &[&self.routed.gate, &self.routed.up, &sh.gate, &sh.up]);
        launch(&format!("exp_gu_{}", r / 8), &bufs, &[d, n, k, f(&self.routed.gate), ns, f(&sh.gate), m as u32],
               [blocks(c.ffn, c.ffn_shared, 32), 1, 1], [16 * r as u32, 1, 1])?;
        let bufs = glu(vec![(&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0), (&s.ctl, 0), (&s.item, 0), (&s.list, 0), (&s.parts, 0)], &[&self.routed.down, &sh.down]);
        launch(&format!("exp_down_{}", r / 8), &bufs, &[n, d, k, f(&self.routed.down), ns, f(&sh.down), m as u32],
               [blocks(c.d, if ns > 0 { c.d } else { 0 }, 64), 1, 1], [16 * r as u32, 1, 1])?;
        launch("exp_combine", &[(&s.parts, 0), (&s.weights, 0), out], &[d, k, (ns > 0) as u32, m as u32, accum as u32], [(m * c.d / 4).div_ceil(256) as u32, 1, 1], [256, 1, 1])
    }
}

/// Rows from which [`ExpertLayer::forward_prompt`] is the faster one: at 512 the two are level, as
/// reading the weights is most of the work, at 1,024 it takes two thirds of the time, at 4,096 half.
pub const PROMPT_ROWS: usize = 1024;
/// Tokens of an expert that one of its blocks takes.
const PROMPT_TILE: usize = 128;

/// How [`ExpertLayer::forward_prompt`] rounds activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptActs {
    F16,
    /// To 4-bit floats with an 8-bit scale for sixteen values: the arithmetic of the 4-bit tensor
    /// cores, here on the f16 ones and so no faster, to measure what it costs in quality.
    Fp4,
}

/// Rows from which [`PromptActs::from_env`] rounds to four bits.
pub const FP4_ROWS: usize = 1024;

impl PromptActs {
    /// `Fp4` for [`FP4_ROWS`] rows and more where `OJAS_Q4_EXPERT_A4=1`, else `F16`.
    pub fn from_env(m: usize) -> PromptActs {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if m >= FP4_ROWS && *ON.get_or_init(|| std::env::var("OJAS_Q4_EXPERT_A4").is_ok_and(|v| v == "1")) { PromptActs::Fp4 } else { PromptActs::F16 }
    }
}

impl ExpertLayer {
    /// [`forward`](Self::forward) for many rows of a prompt, on the f16 tensor cores: the same experts
    /// with the same weights, the products rounded to f16 on their way. For rows that later steps must
    /// repeat bit for bit take `forward`. The kernels are those of the family `experts_prompt`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prompt(&self, s: &ExpertScratch, x: (&CuBuf, u64), out: (&CuBuf, u64), m: usize, accum: bool, acts: PromptActs, launch: &Launch) -> Result<()> {
        let c = &self.cfg;
        ensure!(self.cached.is_none(), "a layer with a pool of experts has no prompt path");
        ensure!((2..=s.rows).contains(&m), "{m} rows in room for {}", s.rows);
        let (d, e, k, n, ns) = (c.d as u32, c.experts as u32, c.used as u32, c.ffn as u32, c.ffn_shared as u32);
        let sh = self.shared.as_ref().unwrap_or(&self.routed);
        let scores = c.experts + self.shared_gate as usize;
        let f = |g: &PqGroup| g.fmt as u32;
        // sums of the products in f32 all through (`OJAS_Q4_EXPERT_ACC32=1`) rather than f16 for 64 values of K at a time; the tensor cores take twice as long
        let acc32 = std::env::var("OJAS_Q4_EXPERT_ACC32").is_ok_and(|v| v == "1");
        launch("expp_route",
               &[x, (&self.router, 0), (self.bias.as_ref().unwrap_or(&self.router), 0), (&s.logit, 0), (&s.ids, 0), (&s.weights, 0),
                 (&s.hi, 0), (&s.hi, 0), (&s.meta, 0), (&s.ctl, 0), (&s.list, 0), (&s.item, 0)],
               &[d, e, k, self.flags(), c.scale.to_bits(), m as u32, PROMPT_TILE as u32],
               [scores.div_ceil(32) as u32 + 1, m.div_ceil(32) as u32, 1], [512, 1, 1])?;
        // rows of f16, `at` values in; `exps`: with an exponent for every 64 of them
        let round = |b: &CuBuf, at: usize, width: usize, rows: usize, exps: bool| launch("expp_round4", &[(b, 2 * at as u64), (&s.ameta, at as u64 / 64)],
            &[width as u32, rows as u32, exps as u32], [rows as u32, 1, 1], [256, 1, 1]);
        if acts == PromptActs::Fp4 { round(&s.hi, 0, c.d, m, false)?; }
        let blocks = |out: usize, outs: usize, tile: usize| (outs.div_ceil(tile) * m.div_ceil(PROMPT_TILE) + out.div_ceil(tile) * c.items(m, PROMPT_TILE)) as u32;
        // exponents go to `ameta`; the scores have been used, so the factors of `parts` to `logit`
        ensure!(self.routed.gate.fmt != PqFmt::Q6K && sh.gate.fmt != PqFmt::Q6K, "Q6_K gates have no prompt path");
        let bufs = glu(vec![(&s.hi, 0), (&s.meta, 0), (&s.ctl, 0), (&s.item, 0), (&s.list, 0), (&s.ahi, 0), (&s.ameta, 0)], &[&self.routed.gate, &self.routed.up, &sh.gate, &sh.up]);
        launch(if acc32 { "expp_gu32" } else { "expp_gu" }, &bufs, &[d, n, k, f(&self.routed.gate), ns, f(&sh.gate), m as u32], [blocks(c.ffn, c.ffn_shared, 128), 1, 1], [512, 1, 1])?;
        if acts == PromptActs::Fp4 {
            round(&s.ahi, 0, c.ffn, m * c.used, true)?;
            if ns > 0 { round(&s.ahi, m * c.used * c.ffn, c.ffn_shared, m, true)?; }
        }
        let bufs = glu(vec![(&s.ahi, 0), (&s.ameta, 0), (&s.ctl, 0), (&s.item, 0), (&s.list, 0), (&s.parts, 0), (&s.logit, 0)], &[&self.routed.down, &sh.down]);
        launch(if acc32 { "expp_down32" } else { "expp_down" }, &bufs, &[n, d, k, f(&self.routed.down), ns, f(&sh.down), m as u32], [blocks(c.d, if ns > 0 { c.d } else { 0 }, 256), 1, 1], [512, 1, 1])?;
        launch("expp_combine", &[(&s.parts, 0), (&s.logit, 0), (&s.weights, 0), out], &[d, k, (ns > 0) as u32, m as u32, accum as u32], [(m * c.d / 4).div_ceil(256) as u32, 1, 1], [256, 1, 1])
    }

    /// For tests: the routing of `m` rows alone, as the exact path (`prompt` false) or the prompt path makes it, on the card's own kernels;
    /// returns each row's chosen experts (best first) and its `experts` scores as the choice sees them (sigmoid and bias applied).
    #[doc(hidden)]
    pub fn route_probe(&self, gpu: &CudaGpu, s: &ExpertScratch, x: (&CuBuf, u64), m: usize, prompt: bool, launch: &Launch) -> Result<(Vec<i32>, Vec<f32>)> {
        let c = &self.cfg;
        let (d, e, k) = (c.d as u32, c.experts as u32, c.used as u32);
        let lo = (s.rows * c.d) as u64;
        let scores = c.experts + self.shared_gate as usize;
        let bias = self.bias.as_ref().unwrap_or(&self.router);
        if prompt {
            launch("expp_route", &[x, (&self.router, 0), (bias, 0), (&s.logit, 0), (&s.ids, 0), (&s.weights, 0), (&s.hi, 0), (&s.hi, 0), (&s.meta, 0), (&s.ctl, 0), (&s.list, 0), (&s.item, 0)],
                   &[d, e, k, self.flags(), c.scale.to_bits(), m as u32, PROMPT_TILE as u32], [scores.div_ceil(32) as u32 + 1, m.div_ceil(32) as u32, 1], [512, 1, 1])?;
        } else {
            let route = vec![x, (&self.router, 0), (bias, 0), (&s.logit, 0), (&s.ids, 0), (&s.weights, 0), (&s.hi, 0), (&s.hi, lo), (&s.meta, 0), (&s.ctl, 0), (&s.list, 0), (&s.item, 0)];
            let rc = [d, e, k, self.flags(), c.scale.to_bits(), m as u32, ExpertCfg::rows_per_block(m) as u32];
            if m <= FEW_ROUTED { launch("exp_route_few", &route, &rc, [scores.div_ceil(2) as u32 + 1, m as u32, 1], [64, 1, 1])?; }
            else if m >= PROMPT_FROM { launch("exp_route_wide", &route, &rc, [scores.div_ceil(32) as u32 + 1, m.div_ceil(32) as u32, 1], [512, 1, 1])?; }
            else { launch("exp_route", &route, &rc, [scores.div_ceil(16) as u32 + 1, m.div_ceil(16) as u32, 1], [256, 1, 1])?; }
        }
        gpu.sync()?;
        let mut ib = vec![0u8; 4 * m * c.used];
        gpu.read_bytes(&s.ids, 0, &mut ib)?;
        let mut lb = vec![0u8; 4 * m * (c.experts + 1)];
        gpu.read_bytes(&s.logit, 0, &mut lb)?;
        let f = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect() };
        let bias = match &self.bias { Some(b) => { let mut bb = vec![0u8; 4 * c.experts]; gpu.read_bytes(b, 0, &mut bb)?; Some(f(&bb)) } None => None };
        let sig = c.router == Router::Sigmoid;
        let logits = f(&lb);
        let mut keys = Vec::with_capacity(m * c.experts);
        for r in 0..m {
            for j in 0..c.experts {
                let l = logits[r * (c.experts + 1) + j];
                let v = if sig { 1.0 / (1.0 + (-l).exp()) } else { l };
                keys.push(v + bias.as_ref().map_or(0.0, |b| b[j]));
            }
        }
        Ok((ib.chunks_exact(4).map(|v| i32::from_le_bytes(v.try_into().unwrap())).collect(), keys))
    }

    fn flags(&self) -> u32 {
        let c = &self.cfg;
        (c.router == Router::Sigmoid) as u32 | (c.norm as u32) << 1 | (self.bias.is_some() as u32) << 2 | (self.shared_gate as u32) << 3
    }
}

/// The buffers `v`, then the planes of the weights `parts`.
fn glu<'a>(mut v: Vec<(&'a CuBuf, u64)>, parts: &[&'a PqGroup]) -> Vec<(&'a CuBuf, u64)> {
    v.extend(parts.iter().flat_map(|p| planes(p)));
    v
}

/// Whether two to four rows take the forms in the structure of one row (`exp_gu_f<R>`, `exp_down_f<R>`) and not the tile forms:
/// `OJAS_EXP_FEW=0` or [`set_few_rows_in_line`] says no. The bits of a row are the same in both.
pub fn few_rows_in_line(m: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !(2..=4).contains(&m) { return false; }
    match FEW_IN_LINE.load(Relaxed) {
        0 => false,
        1 => true,
        _ => { static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ENV.get_or_init(|| std::env::var("OJAS_EXP_FEW").map_or(true, |v| v != "0")) }
    }
}

/// Takes the choice of [`few_rows_in_line`] from the caller (`Some`) or the environment (`None`); for tests and timings.
pub fn set_few_rows_in_line(on: Option<bool>) {
    FEW_IN_LINE.store(match on { Some(false) => 0, Some(true) => 1, None => 2 }, std::sync::atomic::Ordering::Relaxed);
}
static FEW_IN_LINE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Warps a block of `exp_down1`.
const DOWN1_WARPS: u32 = 2;

/// Where a weight's four planes start: whole planes one after another, each from a multiple of 256
/// bytes on, as [`PqGroup`] lays them out.
pub fn planes(g: &PqGroup) -> [(&CuBuf, u64); 4] {
    let per = match g.fmt {
        PqFmt::Q4K => [128, 0, 16, 0],
        PqFmt::Q5K => [128, 32, 16, 0],
        PqFmt::Q6K => [128, 64, 16, 2],
        PqFmt::Iq4Xs => [128, 0, 8, 0],
        PqFmt::Iq4Nl => [128, 0, 16, 0],
        PqFmt::Q80 => [256, 0, 16, 0],
    };
    let (mut at, supers) = (0usize, g.n * g.k / 256);
    per.map(|p| {
        let o = at;
        at = (at + p * supers).next_multiple_of(256);
        (&g.buf, o as u64)
    })
}
