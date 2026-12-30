//! The DFlash 2 draft model on the qwen35 decoder: a block of masked rows drafted in one pass over
//! what five of the target's layers left behind. `docs/plans/WP24-dflash2-drafter.md` has the
//! algorithm, `ojas_cpu::cpu_dflash` the plain form of it.
//!
//! What a step does: the rows committed by the last verify become keys and values of the draft
//! layers (`context`), the block runs (`block`), the selector's path and its confidences come back
//! to the host, which picks how many rows to verify, and the verify is the decoder's own
//! (`verify_launch`), so the text is plain greedy decoding's whatever was drafted.
//!
//! State: `ring` keeps the tapped residual rows by position, `kc`/`vc` the draft layers' context
//! rows by position. Positions below `synced` are in `kc`/`vc`; a position fed again lowers it.

use super::*;
use crate::pq::{PqAct, PqGroup, PqPrec, GEMV_ROWS, WIDE_ROWS};
use ojas_cpu::cpu_dflash::DflashCfg;
#[path = "qwen35_dflash_slots.rs"]
mod joint;

/// Most rows of a block and of its verify (`OJAS_DFLASH_ROWS`, 2 to 16). The model was trained on
/// blocks of 8, but its guesses carry on well past them.
pub(super) fn max_rows() -> usize {
    std::env::var("OJAS_DFLASH_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(WIDE_ROWS).clamp(2, WIDE_ROWS)
}

/// Rows brought into the context at a time after a prompt.
const SYNC_ROWS: usize = 128;
/// Tokens the head of a block's draft covers while the text keeps to them: of 65536, this and all
/// 248320 the fastest over five prompts.
const HEAD_TOKENS: usize = 131072;
/// And the last ones of the vocabulary, which hold the marks that end a turn or a thought: every
/// answer has some.
const HEAD_LAST: usize = 512;
/// A token outside the short head cuts a draft, which costs more than that head saves in this many
/// tokens of text, and a rare word likely comes again: so long after one the head covers all.
const HEAD_AGAIN: usize = 256;
/// Most sums a short product of a block is made of ([`crate::pq::parts_for`]).
const PARTS: usize = crate::pq::MOST_PARTS;

struct DraftLayer {
    attn_norm: CuBuf, ffn_norm: CuBuf, q_norm: CuBuf, k_norm: CuBuf,
    qkv: Lin, wo: Lin, gate_up: Lin, down: Lin,
    attn_base: CuBuf, attn_proj: Lin, ffn_base: CuBuf, ffn_proj: Lin,
}

pub(in super::super) struct Dflash {
    cfg: DflashCfg,
    fc: Vec<PqGroup>,
    ctx_norm: CuBuf,
    /// every layer's key and value rows in one weight, for the context rows
    kv: Lin,
    /// first output column of each layer's keys and values in `kv`
    kv_cols: Vec<(usize, usize)>,
    layers: Vec<DraftLayer>,
    out_norm: CuBuf,
    sel_hidden: Lin,
    sel_prev: CuBuf,
    sel_next: CuBuf,
    kc: Vec<CuBuf>,
    vc: Vec<CuBuf>,
    ring: RefCell<CuBuf>,
    ring_rows: std::cell::Cell<usize>,
    e: CuBuf,
    y: CuBuf,
    top: [(CuBuf, CuBuf); 2],
    z: CuBuf,
    score: CuBuf,
    tab: RefCell<CuBuf>,
    /// first tokens the short draft head covers, beside the last [`HEAD_LAST`]; all: there is none
    short: usize,
    synced: std::cell::Cell<usize>,
    depth: std::cell::Cell<Option<usize>>,
    /// rows of a block, the current token's included; `None` lets the plan choose
    block: std::cell::Cell<Option<usize>>,
    plan: RefCell<Plan>,
    /// steps with drafts looked up in the text, those drafts, and the right ones among them
    looked: std::cell::Cell<[u64; 3]>,
    /// the text fed so far, for n-gram drafts
    toks: RefCell<Vec<u32>>,
    stats: RefCell<MtpStats>,
    /// what following several slots takes, where the target steps them together
    joint: Option<joint::Joint>,
}

/// Words of the device table: the block's ids (the drafts land behind the current token), the
/// confidences, the verify's answers and the `[position, cache row]` / `[base, total]` pairs.
mod at {
    pub const IDS: usize = 0;
    pub const PROB: usize = 32;
    pub const OUT: usize = 64;
    pub const POS: usize = 96;
    pub const ATTN: usize = 100;
    pub const CTX: usize = 104;
    pub const WORDS: usize = 108;
}

/// A block's outcome.
#[derive(Clone, Debug, Default)]
pub struct BlockDraft {
    pub tokens: Vec<u32>,
    /// share of the softmax over the candidates that each choice has
    pub prob: Vec<f32>,
}

impl Dflash {
    /// The keys and values of the context, by layer.
    pub(in super::super) fn caches(&self) -> impl Iterator<Item = &CuBuf> { self.kc.iter().chain(&self.vc) }

    /// Its matrices that go through [`CudaSsm::mm`].
    fn weights(&self) -> Vec<&Lin> {
        self.layers.iter().flat_map(|l| [&l.attn_proj, &l.qkv, &l.wo, &l.ffn_proj, &l.gate_up, &l.down]).chain([&self.kv, &self.sel_hidden]).collect()
    }

    pub(super) fn load(gpu: &CudaGpu, g: &mut Gguf, m: &CudaSsm) -> Result<Dflash> {
        let c = DflashCfg::from_gguf(g)?;
        let trunk = m.layers.len();
        ensure!(c.d == m.d, "the draft model is {} wide, the target {}", c.d, m.d);
        ensure!(c.taps.iter().all(|&l| l < trunk), "the draft model reads target layers {:?} of {trunk}", c.taps);
        ensure!(c.head_dim == 128 && c.heads / c.kv_heads == 4 && c.rank == 256 && c.top_k <= 16 && (2..=16).contains(&c.block),
            "the draft kernels are built for heads of 128, four to a key head, and a selector of rank 256: {c:?}");
        let (d, w, chunk) = (c.d, c.kv_heads * c.head_dim, m.opts.chunk);
        ensure!((m.opts.slots == 1 || m.multi.is_some()) && m.opts.gemm != GemmMode::Exact, "a draft model needs a decoder of one sequence, or one that steps several together");
        ensure!(chunk >= SYNC_ROWS && c.taps.len() * d * SYNC_ROWS <= m.st.borrow().act.hi.len(), "prefill chunks of {chunk} rows leave no room for the draft context");
        // `comb` holds a layer's projections, the context rows' of all layers at once, in front of `q`
        let room = m.st.borrow().at.q as usize / 4;
        ensure!(SYNC_ROWS * 2 * c.layers * w <= room && 16 * (c.heads * c.head_dim + 2 * w).max(3 * c.ffn) <= room, "the draft model's projections are wider than the target's scratch");
        ensure!(c.heads <= m.n_head * 2 && c.heads * c.head_dim <= m.n_head * m.hd, "the draft model's attention is wider than the target's scratch");
        let f32buf = |g: &mut Gguf, n: &str| -> Result<CuBuf> { gpu.upload_bytes(f32_bytes(&g.read_f32(n).with_context(|| format!("reading {n}"))?)) };
        let lin = |g: &mut Gguf, n: &[String]| Lin::load_planar(gpu, g, n, None);
        let mut layers = Vec::new();
        for l in 0..c.layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            layers.push(DraftLayer {
                attn_norm: f32buf(g, &p("attn_norm.weight"))?, ffn_norm: f32buf(g, &p("ffn_norm.weight"))?,
                q_norm: f32buf(g, &p("attn_q_norm.weight"))?, k_norm: f32buf(g, &p("attn_k_norm.weight"))?,
                qkv: lin(g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")])?,
                wo: lin(g, &[p("attn_output.weight")])?,
                gate_up: lin(g, &[p("ffn_gate.weight"), p("ffn_up.weight")])?,
                down: lin(g, &[p("ffn_down.weight")])?,
                attn_base: f32buf(g, &p("attn_conv_base"))?, attn_proj: lin(g, &[p("attn_conv_proj.weight")])?,
                ffn_base: f32buf(g, &p("ffn_conv_base"))?, ffn_proj: lin(g, &[p("ffn_conv_proj.weight")])?,
            });
        }
        // the context rows go through all key and value weights at once, same formats side by side
        let mut names: Vec<(u32, usize, bool)> = Vec::new();
        for l in 0..c.layers {
            for v in [false, true] {
                let n = format!("blk.{l}.attn_{}.weight", if v { "v" } else { "k" });
                names.push((g.tensors.get(&n).with_context(|| format!("missing tensor {n}"))?.ggml_type, l, v));
            }
        }
        names.sort();
        let mut kv_cols = vec![(0, 0); c.layers];
        for (i, &(_, l, v)) in names.iter().enumerate() { if v { kv_cols[l].1 = i * w } else { kv_cols[l].0 = i * w } }
        let names: Vec<String> = names.iter().map(|&(_, l, v)| format!("blk.{l}.attn_{}.weight", if v { "v" } else { "k" })).collect();
        let kv = lin(g, &names)?;
        let fc = PqGroup::load(gpu, g, &["fc.weight".into()])?.context("the draft model's weights have to be Q4_K_M, Q8_0 or another block format")?;
        let alloc = |n: usize| gpu.alloc_bytes(4 * n);
        let kvs = |_| super::super::pages::key_buffer(gpu, m.opts.slots * m.opts.context * m.draft_row(w), m.opts.slots);
        // a chunk, and what waits before it is taken in
        let ring_rows = 512usize.max(chunk + 256);
        let table = |g: &mut Gguf, n: &str| -> Result<CuBuf> {
            let t = Lin::load_f16(gpu, g, n)?;
            ensure!(t.k == c.rank && t.n == m.vocab, "{n} is [{}, {}], expected [{}, {}]", t.n, t.k, m.vocab, c.rank);
            t.w.f16_buf().context("load_f16 holds f16")
        };
        Ok(Dflash {
            fc, ctx_norm: f32buf(g, "enc.output_norm.weight")?, kv, kv_cols, layers,
            out_norm: f32buf(g, "output_norm.weight")?, sel_hidden: lin(g, &["selector_hidden.weight".into()])?,
            sel_prev: table(g, "selector_predecessor.weight")?, sel_next: table(g, "selector_successor.weight")?,
            kc: (0..c.layers).map(kvs).collect::<Result<_>>()?, vc: (0..c.layers).map(kvs).collect::<Result<_>>()?,
            ring: RefCell::new(alloc(ring_rows * c.taps.len() * d)?), ring_rows: std::cell::Cell::new(ring_rows),
            e: alloc(PARTS * 16 * 4 * d / c.group)?, y: alloc(PARTS * 16 * d)?,
            top: [(alloc(16 * 16 * m.vocab.div_ceil(2048))?, alloc(16 * 16 * m.vocab.div_ceil(2048))?), (alloc(16 * 16)?, alloc(16 * 16)?)],
            z: alloc(16 * c.rank)?, score: alloc(16 * 16)?, tab: RefCell::new(alloc(at::WORDS)?),
            short: Some(head_tokens().unwrap_or(HEAD_TOKENS)).filter(|n| n.saturating_add(HEAD_LAST) < m.vocab).unwrap_or(m.vocab), synced: Default::default(),
            depth: std::cell::Cell::new(None), block: Default::default(), plan: RefCell::new(Plan::default()), looked: Default::default(), toks: RefCell::new(vec![0; m.opts.context]),
            stats: Default::default(),
            joint: if m.multi.is_some() { Some(joint::Joint::new(m, c.taps.len())?) } else { None },
            cfg: c,
        })
    }
}

impl Dflash {
    /// Whether the short head has no column for token `t` of a vocabulary of `vocab`.
    fn outside(&self, t: u32, vocab: usize) -> bool { (self.short..vocab.saturating_sub(HEAD_LAST)).contains(&(t as usize)) }

    /// Whether the short head will do for what follows `text`.
    fn short_does(&self, text: &[u32], vocab: usize) -> bool {
        self.short < vocab && !text[text.len().saturating_sub(HEAD_AGAIN)..].iter().any(|&t| self.outside(t, vocab))
    }
}

impl CudaSsm {
    /// Draft with the DFlash model in `g` from here on, in place of the file's own draft block.
    pub fn attach_dflash(&mut self, g: &mut Gguf) -> Result<()> {
        self.gpu.ensure_family("dflash")?;
        self.mtp = None;
        let df = Dflash::load(&self.gpu, g, self)?;
        self.make_room_for(&df.weights())?;
        self.gpu.sync()?;
        self.dflash = Some(df);
        self.keys_changed();
        self.allow_wide_rows()?;
        // the steps recorded so far do not keep the tapped rows
        self.forget_steps();
        Ok(())
    }

    /// Verifies of up to sixteen rows from here on, as a draft model's blocks need.
    pub fn allow_wide_rows(&mut self) -> Result<()> {
        self.gpu.ensure_family("pq_wide")?;
        {
            let st = self.st.borrow();
            st.act.wide.set(true);
            st.act_ffn.wide.set(true);
        }
        self.wide.set(true);
        // room for the rows of the longest verify
        *self.snap.borrow_mut() = None;
        self.forget_steps();
        self.ensure_snaps()
    }

    /// What a block's draft and verify stay under, in plain steps: 1.4 of them for a verify of
    /// eight rows, 1.95 for sixteen.
    pub(crate) fn dflash_step_cost(&self) -> Option<f64> {
        self.dflash.as_ref().map(|df| if df.plan.borrow().block() > GEMV_ROWS { 2.0 } else { 1.5 })
    }

    pub fn has_dflash(&self) -> bool { self.dflash.is_some() }

    /// Rows `0..m` of `st.x`, left by layer `l`, are kept when the draft model reads that layer.
    pub(in super::super) fn dflash_tap(&self, st: &State, l: usize, m: usize, ctl: (&CuBuf, u64)) -> Result<()> {
        let Some(df) = &self.dflash else { return Ok(()) };
        let Some(tap) = df.cfg.taps.iter().position(|&t| t == l) else { return Ok(()) };
        self.k("dflash_tap", &[(&st.x, 0), (&df.ring.borrow(), 0), ctl], &[self.d as u32, m as u32, tap as u32, df.cfg.taps.len() as u32, df.ring_rows.get() as u32],
               [blocks(m * self.d, 256).min(2048), 1, 1], [256, 1, 1])
    }

    /// Rows `base..base + m` are being fed (again).
    pub(in super::super) fn dflash_note(&self, base: usize, m: usize, ids: Option<&[u32]>) {
        let Some(df) = &self.dflash else { return };
        df.synced.set(df.synced.get().min(base));
        let toks = &mut df.toks.borrow_mut()[base..base + m];
        match ids { Some(ids) => { toks.copy_from_slice(ids); self.note_text(0, base, ids); } None => toks.fill(u32::MAX) }
    }

    /// Bring the draft context up to `upto` when more rows wait than a step takes along. The ring
    /// holds only so many, so this runs behind every prefill chunk and now and then in plain
    /// decoding (`most`).
    pub(in super::super) fn dflash_catch_up(&self, st: &State, upto: usize, most: usize) -> Result<()> {
        let Some(df) = &self.dflash else { return Ok(()) };
        if upto.saturating_sub(df.synced.get()) <= most { return Ok(()); }
        while df.synced.get() < upto {
            let first = df.synced.get();
            let m = (upto - first).min(SYNC_ROWS);
            self.gpu.write_bytes(&mut *df.tab.borrow_mut(), 4 * at::CTX, &u32s_bytes(&[first as u32, first as u32]))?;
            self.dflash_context(df, st, 0, first, m, false)?;
            df.synced.set(first + m);
            df.stats.borrow_mut().sync_rows += m as u64;
        }
        Ok(())
    }

    /// Keys and values of `slot`'s context rows `first..first + m`, from their tapped rows. Their
    /// position is in the table already, and `recorded` launches take it from there alone.
    fn dflash_context(&self, df: &Dflash, st: &State, slot: usize, first: usize, m: usize, recorded: bool) -> Result<()> {
        let c = &df.cfg;
        let (d, wide) = (self.d, c.taps.len() * self.d);
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        let mut done = 0;
        if recorded {
            self.k("pq_quant2_ring", &[(&df.ring.borrow(), 0), (&df.tab.borrow(), 4 * at::CTX as u64), (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)],
                   &[wide as u32, df.ring_rows.get() as u32, m as u32], [blocks(m * wide / 32, 256), 1, 1], [256, 1, 1])?;
            crate::pq::matmul_act(&df.fc, &st.act, (&st.h, 0), m, d, false, PqPrec::Int16, &launch)?;
            done = m;
        }
        // the ring wraps at most once
        while done < m {
            let row = (first + done) % df.ring_rows.get();
            let n = (m - done).min(df.ring_rows.get() - row);
            crate::pq::matmul(&df.fc, (&df.ring.borrow(), (row * wide * 4) as u64), &st.act, (&st.h, (done * d * 4) as u64), n, d, false, PqPrec::Int16, &launch)?;
            done += n;
        }
        self.k("rmsnorm_m", &[(&st.h, 0), (&df.ctx_norm, 0), (&st.tmp, 0)], &[d as u32, c.eps.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
        self.mm(st, (&st.tmp, 0), &df.kv, &st.comb, m, false)?;
        let tab = df.tab.borrow();
        let own = (slot * self.opts.context * self.draft_row(c.kv_heads * c.head_dim)) as u64;
        for (l, ly) in df.layers.iter().enumerate() {
            let (k, v) = df.kv_cols[l];
            self.dflash_heads(st, df, &ly.k_norm, (&tab, 4 * at::CTX as u64), (&df.kc[l], own), m, df.kv.n, k, c.kv_heads, 3)?;
            self.dflash_heads(st, df, &ly.k_norm, (&tab, 4 * at::CTX as u64), (&df.vc[l], own), m, df.kv.n, v, c.kv_heads, 2)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_heads(&self, st: &State, df: &Dflash, w: &CuBuf, ctl: (&CuBuf, u64), cache: (&CuBuf, u64), m: usize, width: usize, col: usize, heads: usize, flags: u32) -> Result<()> {
        let c = &df.cfg;
        self.k(if self.opts.keys8 { "dflash_heads_k8" } else { "dflash_heads" }, &[(&st.comb, 0), (w, 0), ctl, (&st.comb, st.at.q), cache],
               &[m as u32, width as u32, col as u32, heads as u32, c.head_dim as u32, c.theta.to_bits(), c.eps.to_bits(), flags],
               [blocks(m * heads, 4), 1, 1], [128, 1, 1])
    }

    /// The draft layers over the block of `m` rows whose ids are in the table, at `pos`: their
    /// output, normed, in `st.h`. `recorded`: at any position that sees the text from its start.
    fn dflash_block(&self, df: &Dflash, st: &State, pos: usize, m: usize, recorded: bool) -> Result<()> {
        let c = &df.cfg;
        let (mu, w) = (m as u32, c.kv_heads * c.head_dim);
        let tab = df.tab.borrow();
        let word = |i: usize| (&*tab, 4 * i as u64);
        // keys further back than the window are left out by moving the caches' start
        let low = (pos + 1).saturating_sub(c.window);
        let total = pos + m - low;
        self.dflash_layers(df, st, word(at::IDS), m, m, m > GEMV_ROWS, &|l, ly| {
            let all = c.heads + 2 * c.kv_heads;
            self.k(if self.opts.keys8 { "dflash_qkv_k8" } else { "dflash_qkv" }, &[(&st.comb, 0), (&ly.q_norm, 0), (&ly.k_norm, 0), word(at::POS), (&st.comb, st.at.q), (&df.kc[l], 0), (&df.vc[l], 0)],
                   &[mu, ly.qkv.n as u32, c.heads as u32, c.kv_heads as u32, c.head_dim as u32, c.theta.to_bits(), c.eps.to_bits()], [blocks(m * all, 4), 1, 1], [128, 1, 1])?;
            let keys = keys_per_split(total, self.max_split);
            let (nsplit, off) = (total.div_ceil(keys), (low * self.draft_row(w)) as u64);
            // the card works out the same split from the table
            let (nsplit, keys) = if recorded { (self.max_split, 0) } else { (nsplit, keys) };
            let group = (c.heads / c.kv_heads) as u32;
            let (name, grid, block) = kernels::qwen35::few_rows_launch(c.head_dim, group, m, c.kv_heads as u32, nsplit as u32).context("no attention kernel for the draft model's heads")?;
            let name = if self.opts.keys8 { "q35_attn_128_w8_k8" } else { name };
            self.k(name, &[(&st.comb, st.at.q), (&df.kc[l], off), (&df.vc[l], off), (&st.comb, st.at.att), (&st.po, 0), (&st.pml, 0), word(at::ATTN)],
                   &[w as u32, mu, group, c.heads as u32, keys as u32, 0, (1.0f32 / (c.head_dim as f32).sqrt()).to_bits()],
                   grid, block)?;
            Ok(nsplit)
        })
    }

    /// The draft layers over the `m` rows of blocks of `run` rows with these ids: their output,
    /// normed, in `st.h`. `short`: products over few columns are taken as sums over parts of K,
    /// which fill the card and give other low bits. `attend` launches a layer's attention from the
    /// projections in `st.comb` and says in how many splits its answer is, one leaving it at `st.at.att`.
    fn dflash_layers(&self, df: &Dflash, st: &State, ids: (&CuBuf, u64), m: usize, run: usize, short: bool, attend: &dyn Fn(usize, &DraftLayer) -> Result<usize>) -> Result<()> {
        let c = &df.cfg;
        let (d, mu, run) = (self.d, m as u32, run as u32);
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        let act = [(&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)];
        // a product of the activations in `st.act`
        let product = |w: &Lin, y: &CuBuf| -> Result<usize> {
            let Repr::Pq(g) = &w.w else { bail!("the draft model's weights have to be block-quantised") };
            let parts = if let ([g], true) = (&g[..], short) { crate::pq::parts_for(g, &st.act) } else { 1 };
            if parts > 1 { crate::pq::matmul_parts(&g[0], &st.act, (y, 0), m, parts, &launch)?; } else { self.mm_act(st, g, w, y, m, false)?; }
            Ok(parts)
        };
        // what the last product adds to `st.x` through its two taps, then the norm; `e` still holds the taps
        let add_norm = |last: Option<(&CuBuf, usize, usize)>, w: &CuBuf, quant: bool| {
            let (base, yp, ep) = last.unwrap_or((&df.out_norm, 0, 1));
            self.k("dflash_norm", &[(&st.x, 0), (&df.y, 0), (&df.e, 0), (base, 0), (w, 0), (&st.h, 0), act[0], act[1], act[2]],
                   &[d as u32, c.group as u32, mu, yp as u32, ep as u32, c.eps.to_bits(), quant as u32, run], [mu, 1, 1], [blocks(d, 256) * 32, 1, 1])
        };
        let conv = |base: &CuBuf, ep: usize| {
            self.k("dflash_conv_quant", &[(&st.h, 0), (&df.e, 0), (base, 0), act[0], act[1], act[2]], &[d as u32, c.group as u32, mu, ep as u32, run], [blocks(m * d / 4, 256), 1, 1], [256, 1, 1])
        };
        self.embed_ids(st, ids, m)?;
        let mut last = None;
        for (l, ly) in df.layers.iter().enumerate() {
            add_norm(last, &ly.attn_norm, true)?;
            let ep = product(&ly.attn_proj, &df.e)?;
            conv(&ly.attn_base, ep)?;
            self.mm_act(st, ly.qkv.pq()?, &ly.qkv, &st.comb, m, false)?;
            let nsplit = attend(l, ly)?;
            if nsplit > 1 {
                self.k("dflash_merge_quant", &[(&st.po, 0), (&st.pml, 0), act[0], act[1], act[2]], &[c.heads as u32, mu, nsplit as u32], [blocks(m * c.heads, 8), 1, 1], [256, 1, 1])?;
            } else {
                let q = c.heads * c.head_dim;
                self.k("pq_quant2", &[(&st.comb, st.at.att), act[0], act[1], act[2]], &[(m * q) as u32], [blocks(m * q / 32, 256), 1, 1], [256, 1, 1])?;
            }
            let yp = product(&ly.wo, &df.y)?;
            add_norm(Some((&ly.attn_base, yp, ep)), &ly.ffn_norm, true)?;
            let ep = product(&ly.ffn_proj, &df.e)?;
            conv(&ly.ffn_base, ep)?;
            self.mm_act(st, ly.gate_up.pq()?, &ly.gate_up, &st.comb, m, false)?;
            self.k("pq_swiglu_quant2", &[(&st.comb, 0), act[0], act[1], act[2]], &[c.ffn as u32, mu], [blocks(m * c.ffn / 32, 32), 1, 1], [128, 1, 1])?;
            let yp = product(&ly.down, &df.y)?;
            last = Some((&ly.ffn_base, yp, ep));
        }
        add_norm(last, &df.out_norm, false)
    }

    /// Columns of a draft's logits.
    fn head_cols(&self, df: &Dflash, short: bool) -> usize { if short { df.short + HEAD_LAST } else { self.vocab } }

    /// The head over the `m` quantised rows of `st.act`, all of it or the short one.
    fn dflash_head(&self, df: &Dflash, st: &State, y: (&CuBuf, u64), m: usize, short: bool) -> Result<()> {
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        let head = match &self.head { Some(Lin { w: Repr::Pq(g), .. }) if g.len() == 1 => &g[0], _ => bail!("the draft model needs a block-quantised LM head") };
        let cols = self.head_cols(df, short);
        if !short { return crate::pq::matmul_few_some_rows(head, &st.act, y, m, 0..cols, cols, &launch); }
        crate::pq::matmul_few_some_rows(head, &st.act, y, m, 0..df.short, cols, &launch)?;
        crate::pq::matmul_few_some_rows(head, &st.act, (y.0, y.1 + 4 * df.short as u64), m, self.vocab - HEAD_LAST..self.vocab, cols, &launch)
    }

    /// The candidates of `n` rows of such logits, to `top[1]`.
    fn dflash_candidates(&self, df: &Dflash, logits: &CuBuf, n: usize, short: bool) -> Result<()> {
        let (cols, k, nu) = (self.head_cols(df, short), df.cfg.top_k, n as u32);
        let (pieces, near) = (cols.div_ceil(2048), if short { df.short } else { cols });
        let left = (pieces * k) as u32;
        ensure!(left <= 2048, "a vocabulary of {cols} is too large for the candidate search");
        let [a, b] = &df.top;
        self.k("dflash_top", &[(logits, 0), (&a.1, 0), (&a.0, 0), (&a.1, 0)], &[cols as u32, cols as u32, k as u32, 0, near as u32, (self.vocab - cols) as u32], [pieces as u32, nu, 1], [256, 1, 1])?;
        self.k("dflash_top", &[(&a.0, 0), (&a.1, 0), (&b.0, 0), (&b.1, 0)], &[left, left, k as u32, 1, 0, 0], [1, nu, 1], [256, 1, 1])
    }

    /// Candidates and the path through them for rows `1..m` of `st.h`: the drafts go behind the
    /// current token in the table, their confidences to `PROB`.
    fn dflash_pick(&self, df: &Dflash, st: &State, m: usize, common: bool) -> Result<()> {
        let (c, d, n) = (&df.cfg, self.d, m - 1);
        let snap = self.snap.borrow();
        let logits = &snap.as_ref().context("no verify buffers")?.logits;
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        let quant = |act: &PqAct, r0: usize, rows: usize| self.k("pq_quant2", &[(&st.h, (r0 * d * 4) as u64), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[(rows * d) as u32], [blocks(rows * d / 32, 256), 1, 1], [256, 1, 1]);
        let (mut done, cols) = (0, self.head_cols(df, common));
        while done < n {
            let rows = (n - done).min(WIDE_ROWS);
            quant(&st.act, 1 + done, rows)?;
            if done == 0 && n <= WIDE_ROWS {
                // the same rows, already quantised
                if let Repr::Pq(g) = &df.sel_hidden.w { crate::pq::matmul_act(g, &st.act, (&df.z, 0), rows, c.rank, false, PqPrec::Int16, &launch)?; }
            }
            self.dflash_head(df, st, (logits, (done * cols * 4) as u64), rows, common)?;
            done += rows;
        }
        if n > WIDE_ROWS || !matches!(df.sel_hidden.w, Repr::Pq(_)) {
            self.k("spec_copy_f32", &[(&df.y, 0), (&st.h, (d * 4) as u64)], &[(n * d) as u32], [blocks(n * d, 256), 1, 1], [256, 1, 1])?;
            self.mm(st, (&df.y, 0), &df.sel_hidden, &df.z, n, false)?;
        }
        self.dflash_candidates(df, logits, n, common)?;
        let (nu, k, b) = (n as u32, c.top_k as u32, &df.top[1]);
        let tab = df.tab.borrow();
        self.k("dflash_select", &[(&b.0, 0), (&b.1, 0), (&df.z, 0), (&df.sel_prev, 0), (&df.sel_next, 0), (&tab, 4 * at::IDS as u64), (&tab, 4 * at::PROB as u64), (&df.score, 0)],
               &[nu, k], [1, 1, 1], [256, 1, 1])
    }

    /// Launch a draft of a block of `m` rows after `cur` at `pos`; reading the table gives it.
    fn dflash_launch(&self, df: &Dflash, st: &State, cur: u32, pos: usize, m: usize) -> Result<()> {
        self.dflash_catch_up(st, pos, WIDE_ROWS)?;
        let first = df.synced.get().min(pos);
        let mut tab = vec![0u32; at::WORDS];
        tab[at::IDS..at::IDS + m].fill(df.cfg.mask);
        tab[at::IDS] = cur;
        let low = (pos + 1).saturating_sub(df.cfg.window);
        for (w, v) in [(at::POS, [pos, pos]), (at::ATTN, [pos - low, pos + m - low]), (at::CTX, [first, first])] {
            tab[w..w + 2].copy_from_slice(&v.map(|v| v as u32));
        }
        self.gpu.write_bytes(&mut *df.tab.borrow_mut(), 0, &u32s_bytes(&tab))?;
        if pos > first {
            let rows = pos - first;
            self.step(Step::Context { rows }, &|rec| self.dflash_context(df, st, 0, first, rows, rec))?;
        }
        df.synced.set(pos);
        let common = !df.outside(cur, self.vocab) && df.short_does(&df.toks.borrow()[..pos], self.vocab);
        let launch = |rec| self.dflash_block(df, st, pos, m, rec).and_then(|_| self.dflash_pick(df, st, m, common));
        // past the window the caches' start moves with the position, which a recording cannot follow
        if low > 0 { launch(false) } else { self.step(Step::Block { rows: m, short: common }, &launch) }
    }

    fn dflash_read(&self, df: &Dflash, m: usize) -> Result<BlockDraft> {
        let mut b = vec![0u8; 4 * (at::PROB + m)];
        self.gpu.read_bytes(&df.tab.borrow(), 0, &mut b)?;
        let w = bytes_u32(&b);
        Ok(BlockDraft { tokens: w[at::IDS + 1..at::IDS + m].to_vec(), prob: w[at::PROB..at::PROB + m - 1].iter().map(|&v| f32::from_bits(v)).collect() })
    }

    /// A draft alone, with its lattice: `rows - 1` positions after `cur` at `pos`, the candidates
    /// and scores of each. For tests and traces; the text is not advanced.
    pub fn dflash_draft(&self, cur: u32, pos: usize, rows: usize) -> Result<(BlockDraft, Vec<Vec<(u32, f32, f32)>>)> {
        let df = self.dflash.as_ref().context("no draft model attached")?;
        ensure!((2..=16).contains(&rows) && pos + rows <= self.opts.context, "a block of {rows} rows at {pos}");
        self.one_pass.set(true);
        let r = self.dflash_launch(df, &self.st.borrow(), cur, pos, rows);
        self.one_pass.set(false);
        r?;
        let got = self.dflash_read(df, rows)?;
        let (n, k) = (rows - 1, df.cfg.top_k);
        let read = |b: &CuBuf| -> Result<Vec<u8>> { let mut v = vec![0u8; 4 * n * k]; self.gpu.read_bytes(b, 0, &mut v)?; Ok(v) };
        let (u, i, s) = (bytes_f32(&read(&df.top[1].0)?), bytes_u32(&read(&df.top[1].1)?), bytes_f32(&read(&df.score)?));
        Ok((got, (0..n).map(|j| (j * k..(j + 1) * k).map(|x| (i[x], u[x], s[x])).collect()).collect()))
    }

    /// The tapped rows of positions `rows`, `[row][tap][d]`, while the ring has them.
    pub fn dflash_taps(&self, rows: std::ops::Range<usize>) -> Result<Vec<f32>> {
        let df = self.dflash.as_ref().context("no draft model attached")?;
        let wide = df.cfg.taps.len() * self.d * 4;
        let mut out = Vec::new();
        for p in rows {
            let mut b = vec![0u8; wide];
            self.gpu.read_bytes(&df.ring.borrow(), p % df.ring_rows.get() * wide, &mut b)?;
            out.extend(bytes_f32(&b));
        }
        Ok(out)
    }

    /// The normed output rows of the last draft, `[rows][d]`.
    pub fn dflash_hidden(&self, rows: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; rows * self.d * 4];
        self.gpu.read_bytes(&self.st.borrow().h, 0, &mut b)?;
        Ok(bytes_f32(&b))
    }

    /// Steps with drafts looked up in the text, those drafts, and the right ones among them.
    pub fn dflash_looked(&self) -> [u64; 3] { self.dflash.as_ref().map_or([0; 3], |d| d.looked.get()) }

    /// The long ring gives its place to `ring` of `rows` rows, or takes it back: `ring` and its rows are the other's then.
    pub(in super::super) fn swap_ring(&self, ring: &mut CuBuf, rows: &mut usize) {
        let Some(df) = &self.dflash else { return };
        std::mem::swap(ring, &mut df.ring.borrow_mut());
        *rows = df.ring_rows.replace(*rows);
    }

    /// Values that a row of the long ring has.
    pub(in super::super) fn ring_width(&self) -> usize { self.dflash.as_ref().map_or(0, |df| df.cfg.taps.len() * self.d) }

    pub(super) fn dflash_stats(&self) -> Option<MtpStats> { self.dflash.as_ref().map(|d| *d.stats.borrow()) }

    /// Rows of a drafted block from here on; 0 = chosen by what lands.
    pub fn set_dflash_block(&self, rows: usize) {
        if let Some(df) = &self.dflash { df.block.set((rows > 0).then(|| rows.clamp(2, max_rows()))); }
    }

    pub(super) fn set_dflash_depth(&self, n: usize) {
        if let Some(df) = &self.dflash { df.depth.set((n > 0).then(|| n.min(max_rows() - 1))); }
    }

    /// One drafted step from `cur` at `pos`; what [`CudaSsm::mtp_step`] does with a draft model.
    pub(super) fn dflash_step(&self, df: &Dflash, cur: u32, pos: usize) -> Result<Vec<u32>> {
        self.finish_paused()?;
        self.follow_alone(pos)?;
        self.grow(0, pos + 1)?;
        let t0 = std::time::Instant::now();
        let room = self.opts.context - pos;
        let block = df.block.get().unwrap_or_else(|| df.plan.borrow().block()).min(max_rows()).min(room);
        let fresh = pos.saturating_sub(df.synced.get()) > WIDE_ROWS;
        df.toks.borrow_mut()[pos] = cur;
        let drafted = {
            let st = &*self.st.borrow();
            self.dflash_launch(df, st, cur, pos, block)?;
            self.dflash_read(df, block)?
        };
        let draft_s = t0.elapsed().as_secs_f64();
        let most = block - 1;
        let (drafts, from) = match df.depth.get() {
            Some(n) => (drafted.tokens[..n.min(most)].to_vec(), drafted.prob[..n.min(most)].iter().map(|&p| Source::Block(p as f64)).collect()),
            None => df.plan.borrow().choose(&drafted, &df.toks.borrow()[..=pos], max_rows().min(room) - 1),
        };
        let mut rows = vec![cur];
        rows.extend(&drafts);
        let mut ids = self.verify_rows(&rows, pos)?;
        let verify_s = t0.elapsed().as_secs_f64() - draft_s;
        let right = drafts.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        self.follow_tip(pos + right + 1);
        let mut s = df.stats.borrow_mut();
        if s.steps > 0 && !fresh { df.plan.borrow_mut().note(block, &from, right, draft_s, verify_s); }
        s.steps += 1;
        let looked = |n: usize| from[..n].iter().filter(|s| matches!(s, Source::Lookup(_))).count() as u64;
        let mut l = df.looked.get();
        l = [l[0] + (looked(from.len()) > 0) as u64, l[1] + looked(from.len()), l[2] + looked(right)];
        df.looked.set(l);
        s.accepted += right as u64;
        s.draft_seconds += draft_s;
        for j in 0..drafts.len().min(right + 1) {
            s.reached[j] += 1;
            s.right[j] += (j < right) as u64;
        }
        ids.truncate(right + 1);
        Ok(ids)
    }
}

/// Which tokens to verify, from a block's drafts and the text behind them, and how long to make the
/// next block.
struct Plan {
    /// decayed drafts reached and right by the bin of their confidence
    seen: [[f64; 2]; Plan::EDGES.len() + 1],
    /// the record of looked-up tokens
    pace: Pace,
    /// decayed count and seconds of verifies by their rows, and of all against the assumed ones
    verify: [[f64; 2]; WIDE_ROWS + 1],
    scale: [f64; 2],
    /// decayed count and seconds of drafts, of blocks up to `GEMV_ROWS` rows and of longer ones
    draft: [[f64; 2]; 2],
    /// how often of late a step's drafts were all right, and enough of them to want more
    full: f64,
    /// decayed drafts that were right past the first seven, and the steps whose first seven were
    more: [f64; 2],
    /// decayed tokens and seconds of steps
    made: [f64; 2],
    /// right drafts of the last step
    kept: usize,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan { seen: Default::default(), pace: Pace::default(), verify: Default::default(), scale: [2.0, 2.0], draft: [[1.0, 0.0030], [1.0, 0.0040]], full: 0.4, more: [8.0, 2.0], made: [4.0, 0.031], kept: 0 }
    }
}

impl Plan {
    /// Bins of a draft's share of the softmax over its candidates, and how often drafts of each are
    /// right once those before them are, measured on five prompts: the model is sure a bit too
    /// easily. A bin's own record soon outweighs it.
    const EDGES: [f64; 8] = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99];
    const RIGHT: [f64; 9] = [0.2, 0.25, 0.35, 0.5, 0.62, 0.77, 0.84, 0.93, 0.992];
    const PRIOR: f64 = 12.0;

    fn bin(p: f64) -> usize { Self::EDGES.iter().filter(|&&e| p >= e).count() }

    fn chance(&self, s: Source) -> f64 {
        match s {
            Source::Block(p) => {
                let b = Self::bin(p);
                (self.seen[b][1] + Self::PRIOR * Self::RIGHT[b]) / (self.seen[b][0] + Self::PRIOR)
            }
            s => self.pace.chance(s),
        }
    }

    /// Assumed milliseconds of a verify: a line up to `GEMV_ROWS` rows, a step and a line after it.
    fn assumed(rows: usize) -> f64 {
        if rows <= GEMV_ROWS { 23.4 + 0.45 * (rows as f64 - 2.0) } else { 35.5 + 0.5 * (rows - GEMV_ROWS - 1) as f64 }
    }

    /// Seconds a verify of `rows` rows takes: the assumed ones scaled to what this card shows, then
    /// that width's own record.
    fn verify_s(&self, rows: usize) -> f64 {
        let [n, t] = self.verify[rows];
        (t + 2.0 * 1e-3 * Self::assumed(rows) * self.scale[1] / self.scale[0]) / (n + 2.0)
    }

    /// Rows of the next block: a long one costs more to draft and to verify, by how much depends on
    /// the card. It is for text whose short ones land whole so often that the tokens it adds are
    /// more than the run makes in that time, or whose last step kept nearly a short block: such
    /// text comes in runs, and a record of many steps would miss their start.
    fn block(&self) -> usize {
        let draft = |i: usize| self.draft[i][1] / self.draft[i][0];
        let longer = self.verify_s(WIDE_ROWS) + draft(1) - self.verify_s(GEMV_ROWS) - draft(0);
        let adds = self.full * self.more[0] / self.more[1];
        if self.kept >= GEMV_ROWS - 2 || adds > longer * self.made[0] / self.made[1] { WIDE_ROWS } else { GEMV_ROWS }
    }

    /// The tokens that promise the most text per second, up to `reach`, with what each is judged
    /// by. Either the block's drafts, as many as pay for their rows and past the block's end what
    /// followed the last place in the text that reads the same, or such a run from the start, when
    /// the text's own record says that goes clearly further.
    fn choose(&self, d: &BlockDraft, text: &[u32], reach: usize) -> (Vec<u32>, Vec<Source>) {
        let [n, t] = self.draft[(d.tokens.len() >= GEMV_ROWS) as usize];
        let before = t / n;
        // tokens per second of the best cut of a run of drafts
        let worth = |from: &[Source]| {
            let (mut all, mut made, mut best) = (1.0, 1.0, (0.0, 1));
            for (j, &s) in from.iter().enumerate().take(reach) {
                all *= self.chance(s);
                made += all;
                let rate = made / (before + self.verify_s(j + 2));
                if rate > best.0 { best = (rate, j + 1); }
            }
            best
        };
        // `run` and on with what followed its end before
        let follow = |mut run: Vec<u32>, mut from: Vec<Source>| {
            let mut seen = [text, &run].concat();
            while run.len() < reach {
                let Some((t, len)) = look_up(&seen).filter(|f| f.0 != u32::MAX) else { break };
                run.push(t);
                from.push(Source::Lookup(len));
                seen.push(t);
            }
            (run, from)
        };
        let block: Vec<Source> = d.prob.iter().map(|&p| Source::Block(p as f64)).collect();
        let (mut run, mut from) = follow(d.tokens.clone(), block.clone());
        let (rate, n) = worth(&from);
        let (other, mut by) = follow(Vec::new(), Vec::new());
        // where the block says the same, the likelier of the two judges it
        for j in 0..other.len().min(block.len()) {
            if other[j] != d.tokens[j] { break; }
            if self.chance(block[j]) > self.chance(by[j]) { by[j] = block[j]; }
        }
        let (repeat, k) = worth(&by);
        let n = if !other.is_empty() && repeat > 1.05 * rate { (run, from) = (other, by); k } else { n };
        run.truncate(n);
        from.truncate(n);
        (run, from)
    }

    /// A step: the rows of its block, what its drafts were judged by, how many were right, and its times.
    fn note(&mut self, block: usize, from: &[Source], right: usize, draft_s: f64, verify_s: f64) {
        let rows = from.len() + 1;
        self.kept = right;
        for (j, &s) in from.iter().enumerate().take(right + 1) {
            if let Source::Block(p) = s {
                let b = &mut self.seen[Self::bin(p)];
                *b = [0.99 * b[0] + 1.0, 0.99 * b[1] + (j < right) as u32 as f64];
            }
        }
        self.pace.note(from, right, (0, 0.0), verify_s, draft_s + verify_s);
        let put = |a: &mut [f64; 2], v: [f64; 2]| *a = [0.95 * a[0] + v[0], 0.95 * a[1] + v[1]];
        put(&mut self.made, [right as f64 + 1.0, draft_s + verify_s]);
        put(&mut self.verify[rows], [1.0, verify_s]);
        put(&mut self.scale, [1.0, 1e3 * verify_s / Self::assumed(rows)]);
        put(&mut self.draft[(block > GEMV_ROWS) as usize], [1.0, draft_s]);
        let short = GEMV_ROWS - 1;
        if from.len() > short && right >= short { self.more = [0.9 * self.more[0] + (right - short) as f64, 0.9 * self.more[1] + 1.0]; }
        self.full = 0.7 * self.full + 0.3 * (right >= from.len().min(GEMV_ROWS - 1) && right >= 5) as u32 as f64;
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    fn draft(p: f32) -> BlockDraft { BlockDraft { tokens: (100..107).collect(), prob: vec![p; 7] } }

    #[test]
    fn sure_blocks_go_whole_and_unsure_ones_short() {
        let plan = Plan::default();
        let text: Vec<u32> = (0..50).collect();
        assert_eq!(plan.choose(&draft(0.99), &text, 7).0, (100..107).collect::<Vec<_>>());
        assert_eq!(plan.choose(&draft(0.99), &text, 3).0.len(), 3);
        let n = plan.choose(&draft(0.2), &text, 7).0.len();
        assert!((1..=3).contains(&n), "{n} drafts at one in five");
    }

    #[test]
    fn a_step_that_lands_makes_the_next_block_long() {
        let mut plan = Plan::default();
        let step = |plan: &mut Plan, right| { plan.note(GEMV_ROWS, &[Source::Block(0.9); 7], right, 0.002, 0.014); plan.block() };
        for _ in 0..20 { assert_eq!(step(&mut plan, 1), GEMV_ROWS); }
        assert_eq!(step(&mut plan, 6), WIDE_ROWS);
        assert_eq!(step(&mut plan, 2), GEMV_ROWS);
    }

    #[test]
    fn a_long_repeat_beats_an_unsure_block() {
        let plan = Plan::default();
        let text: Vec<u32> = (0..40).chain(0..20).collect();
        let (t, from) = plan.choose(&draft(0.3), &text, 7);
        assert_eq!(t, (20..27).collect::<Vec<_>>());
        assert!(matches!(from[0], Source::Lookup(16)));
        // tokens whose ids are not known are never drafted
        let gap: Vec<u32> = (0..20).chain([u32::MAX; 8]).chain(0..20).collect();
        assert_eq!(plan.choose(&draft(0.3), &gap, 7).0[0], 100);
    }

    #[test]
    fn a_repeat_goes_on_where_the_block_ends() {
        let plan = Plan::default();
        // the block's seven drafts are what came after 19 before, and so is what follows them
        let text: Vec<u32> = (0..60).chain(0..20).collect();
        let d = BlockDraft { tokens: (20..27).collect(), prob: vec![0.995; 7] };
        let (t, from) = plan.choose(&d, &text, 15);
        assert_eq!(t, (20..35).collect::<Vec<_>>());
        assert!(matches!((from[0], from[14]), (Source::Block(_), Source::Lookup(16))));
    }

    #[test]
    fn blocks_are_long_while_they_land() {
        let mut plan = Plan::default();
        assert_eq!(plan.block(), 8);
        let from = vec![Source::Block(0.995); 7];
        for _ in 0..4 { plan.note(16, &from, 2, 0.004, 0.026); }
        assert_eq!(plan.block(), 8);
        for _ in 0..4 { plan.note(8, &from, 7, 0.003, 0.026); }
        assert_eq!(plan.block(), 16);
    }

    /// A card whose long verifies cost little more takes long blocks where another would not.
    #[test]
    fn the_card_decides_what_a_long_block_is_worth() {
        let block = |long_ms: f64| {
            let mut plan = Plan::default();
            let from = vec![Source::Block(0.995); 7];
            for _ in 0..20 {
                plan.note(16, &vec![Source::Block(0.995); 15], 10, 0.002, long_ms * 1e-3);
                for right in [7, 7, 3] { plan.note(8, &from, right, 0.0017, 0.015); }
            }
            plan.block()
        };
        assert_eq!((block(16.0), block(40.0)), (16, 8));
    }

    #[test]
    fn a_width_that_costs_more_than_assumed_is_left_alone() {
        let mut plan = Plan::default();
        let d = BlockDraft { tokens: (0..15).collect(), prob: vec![0.995; 15] };
        let text = [500, 501];
        assert_eq!(plan.choose(&d, &text, 15).0.len(), 15);
        for _ in 0..30 {
            plan.note(8, &[Source::Block(0.995); 7], 7, 0.003, 0.025);
            for m in 9..=16 { plan.note(16, &vec![Source::Block(0.995); m - 1], m - 1, 0.004, 0.080); }
        }
        assert_eq!(plan.choose(&d, &text, 15).0.len(), 7);
    }
}
