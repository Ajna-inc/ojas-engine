//! Greedy decoding of the Qwen4 runner with drafts from the file's own draft block (its last block).
//!
//! The block takes, for the token at position p, the token's embedding and the four streams the target left at p - 1 (before the
//! output mixer): both normed, joined, projected (one row for each stream) to the block's own four streams. Then come a sparse
//! attention layer with experts like the target's, and an output mixer of its own; the head is the target's. Its answer is
//! the token at p + 1. The next draft takes that token and the block's own streams in place of the target's.
//!
//! A round ([`Qwen4Run::generate_drafted`]):
//! 1. The block runs on the tokens the last round accepted and the token that followed, all with the target's own streams. The
//!    cells it wrote from its own streams while drafting are written over so. The last row gives the first draft.
//! 2. One pass of one row for every further draft, as long as the drafts so far are likely enough to be right ([`Sure`]).
//! 3. The target takes the last token and the drafts as one window (at most [`ROWS`] rows, each with the bits it has alone).
//!    The drafts that are the target's own choices count, and the target's choice after them is the next token.
//! 4. The rows that do not count are taken back: the recurrent layers keep the window's rows beside their state and write those
//!    that count at the start of the next window; the caches are written over by position; the n-gram layer's history is put
//!    together again.
//!
//! Every feed of a sequence goes through the same few calls, which `generate_drafted` and the engine's [`CudaQwen4`] share:
//! [`Qwen4Run::begin`], [`Qwen4Run::read`] (a prompt), [`Qwen4Run::step`] (one token, no drafts), [`Qwen4Run::round`]. Plain steps and
//! rounds may follow each other in any order: the streams of rows the block has not read are set aside for it ([`HELD`]).
//!
//! With resident layers these are recorded steps: tokens, positions and control words are on the card, so what a step launches follows
//! from its rows alone. The host waits for every draft, whose likeliness says whether another is made, and for the window.
//!
//! So the text is that of plain greedy decoding, whatever the drafts are.
use super::*;
use crate::qwen4::Keep;

/// What a read works in when its matrices are not `Q8_0` (the format of the fused kernels), as those of the draft block are: the
/// planar products of any format, with small kernels between them. Up to [`ROWS`] rows.
pub(crate) struct AnyRead {
    xn: CuBuf,
    xact: PqAct,
    z: CuBuf,
    low: CuBuf,
    lact: PqAct,
    gate: CuBuf,
}

impl AnyRead {
    pub(crate) fn alloc(gpu: &CudaGpu) -> Result<AnyRead> {
        let w = HC_STREAMS * HC_D;
        let (xact, lact) = (PqAct::alloc(gpu, ROWS * w)?, PqAct::alloc(gpu, ROWS * 256)?);
        xact.wide.set(true);
        lact.wide.set(true);
        Ok(AnyRead { xn: gpu.alloc_bytes(4 * ROWS * w)?, xact, z: gpu.alloc_bytes(4 * ROWS * (256 + HC_STREAMS))?, low: gpu.alloc_bytes(4 * ROWS * 256)?, lact, gate: gpu.alloc_bytes(4 * ROWS * w)? })
    }

    /// [`HcMix::read`] with the matrices `down` and `up`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read(&self, (down, up, gain): (&PqGroup, &PqGroup, &CuBuf), res: (&CuBuf, u64), prev: Option<((&CuBuf, u64), (&CuBuf, u64))>, res_out: (&CuBuf, u64),
                       mixed: (&CuBuf, u64), inject: (&CuBuf, u64), act: Option<&PqAct>, m: usize, launch: &crate::experts::Launch) -> Result<()> {
        ensure!((1..=ROWS).contains(&m), "{m} rows in room for {ROWS}");
        let one = std::slice::from_ref;
        let (blk, jp) = prev.unwrap_or((res, res));
        launch("q4m_norm", &[res, blk, jp, (gain, 0), res_out, (&self.xn, 0)], &[prev.is_some() as u32, EPS.to_bits()], [m as u32, HC_STREAMS as u32, 1], [256, 1, 1])?;
        crate::pq::matmul(one(down), (&self.xn, 0), &self.xact, (&self.z, 0), m, down.n, false, PqPrec::Int16, launch)?;
        launch("q4m_low", &[(&self.z, 0), (&self.low, 0), inject], &[down.n as u32], [m as u32, 1, 1], [256, 1, 1])?;
        crate::pq::matmul(one(up), (&self.low, 0), &self.lact, (&self.gate, 0), m, up.n, false, PqPrec::Int16, launch)?;
        launch("q4m_mix", &[(&self.xn, 0), (&self.gate, 0), mixed], &[], [m as u32, 1, 1], [256, 1, 1])?;
        if let Some(a) = act {
            let n = m * HC_D;
            launch("pq_quant2", &[mixed, (&a.hi, 0), (&a.lo, 0), (&a.meta, 0)], &[n as u32], [(n / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }
}

/// Target rows a call of the first projection takes: four rows of it each.
const EH_ROWS: usize = ROWS / HC_STREAMS;

/// Tokens the short head of a draft covers unless told otherwise: merge-ordered vocabularies put the common ones first.
const HEAD_TOKENS: usize = 65536;
/// And the last ones of the vocabulary: the marks that end a turn or a thought.
const HEAD_LAST: usize = 512;
/// After a token outside the short head the whole one serves for this many tokens of text: a rare word likely comes again.
const HEAD_AGAIN: usize = 256;

/// When drafting stops, where the number of drafts follows the text. The chance that all drafts so far are right is taken as the product
/// of the shares their logits give them.
#[derive(Clone, Copy, Debug)]
pub struct Sure {
    /// Another draft is made while the chance is at least this. The block is surer than it is right, so this is far above the time of
    /// a pass and a row against the time of a token (about 0.45); found by trying 0.3 to 0.9 on five texts.
    pub go_on: f32,
    /// A draft goes into the window if the chance with it is at least this.
    pub keep: f32,
    pub most: usize,
    /// Decide by the time a draft costs and the chance it is right, learned from the text ([`Pace`]), not by the two limits above.
    pub pace: bool,
}

impl Default for Sure {
    fn default() -> Self { Sure { go_on: 0.85, keep: 0.6, most: ROWS - 1, pace: std::env::var("OJAS_Q4_PACE").is_ok_and(|v| v != "0") } }
}

/// Bins of a draft's share of the softmax: one for each halving of what is missing from one.
const BINS: usize = 8;
/// Positions of a draft that have a table of their own: the first, the second, the rest.
const POSES: usize = 3;
/// Milliseconds of a window of 1, 2, ... rows before any was timed here (3090 Ti, whole model resident).
const WINDOW_MS: [f32; 9] = [0.0, 5.05, 7.0, 8.0, 8.6, 9.8, 10.4, 10.9, 11.4];

/// When drafting stops, from what the text has shown. A draft is made for the time of a pass and a row of the window, and pays by the
/// chance that it and those before it are right, which is the time of a token that it saves. How likely a share is to be right is taken
/// from the drafts of this text, starting from a table that was made from five.
#[derive(Clone, Debug)]
pub struct Pace {
    /// (right, drafts) by position and bin, the older ones counting less
    cal: [[(f32, f32); BINS]; POSES],
    /// milliseconds: a token of the text as the rounds make them, a draft pass, the window of so many rows
    token_ms: f32,
    pass_ms: f32,
    window_ms: [f32; ROWS + 1],
}

/// How sure a draft with this share is when nothing about the text is known.
const PRIOR: [[f32; BINS]; POSES] = [[0.12, 0.43, 0.62, 0.7, 0.8, 0.9, 0.94, 0.98]; POSES];

impl Pace {
    fn new() -> Pace {
        let mut cal = [[(0f32, 0f32); BINS]; POSES];
        for (c, p) in cal.iter_mut().zip(PRIOR) { for (b, q) in c.iter_mut().zip(p) { *b = (4.0 * q, 4.0); } }
        let mut window_ms = [0f32; ROWS + 1];
        for (r, w) in window_ms.iter_mut().enumerate().skip(1) { *w = if r < WINDOW_MS.len() { WINDOW_MS[r] } else { WINDOW_MS[WINDOW_MS.len() - 1] + 0.55 * (r + 1 - WINDOW_MS.len()) as f32 }; }
        Pace { cal, token_ms: 3.5, pass_ms: 0.7, window_ms }
    }

    fn bin(share: f32) -> usize { (-(1.0 - share.clamp(0.0, 0.999)).log2()).floor().clamp(0.0, (BINS - 1) as f32) as usize }

    /// The chance that draft number `i` (from 0) with this share is right if those before it are.
    fn chance(&self, i: usize, share: f32) -> f32 {
        let (r, n) = self.cal[i.min(POSES - 1)][Self::bin(share)];
        r / n
    }

    /// What the window costs for one more draft after `drafts`, in milliseconds.
    fn row_ms(&self, drafts: usize) -> f32 { (self.window_ms[(drafts + 2).min(ROWS)] - self.window_ms[(drafts + 1).min(ROWS)]).max(0.2) }

    /// Whether draft number `i`, with the chance `all` that it and those before it are right, is worth a row of the window.
    fn keep(&self, i: usize, all: f32) -> bool { all * self.token_ms >= self.row_ms(i) }

    /// Whether to draft on after draft `i` (counting this one), whose own chance is `own`.
    fn go_on(&self, i: usize, all: f32, own: f32) -> bool { all * own * 0.97 * self.token_ms >= self.pass_ms + self.row_ms(i + 1) }

    /// A round made drafts of these `shares`, `right` of which were right, in `round_ms`, and `window_ms` of that the window of `rows`; the
    /// draft passes took `pass_ms` each.
    fn learn(&mut self, shares: &[f32], drafted: usize, right: usize, round_ms: f32, rows: usize, window_ms: f32, pass_ms: f32) {
        for (i, &s) in shares.iter().enumerate().take((right + 1).min(drafted)) {
            let c = &mut self.cal[i.min(POSES - 1)][Self::bin(s)];
            *c = (c.0 * 0.97 + (i < right) as u8 as f32, c.1 * 0.97 + 1.0);
        }
        let mix = |old: &mut f32, new: f32, a: f32| *old += a * (new - *old);
        mix(&mut self.token_ms, round_ms / (right + 1) as f32, 0.15);
        if rows <= ROWS { mix(&mut self.window_ms[rows], window_ms, 0.2); }
        if pass_ms > 0.0 { mix(&mut self.pass_ms, pass_ms, 0.1); }
    }
}

/// Whether the short head, of the first `short` tokens and the last [`HEAD_LAST`] of `vocab`, will do for what follows `text`.
fn short_does(short: usize, vocab: usize, text: &[u32]) -> bool {
    short + HEAD_LAST < vocab && !text[text.len().saturating_sub(HEAD_AGAIN)..].iter().any(|&t| (short..vocab - HEAD_LAST).contains(&(t as usize)))
}

/// A step that can be recorded: what its launches are follows from this.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Step {
    /// The block on `rows` tokens after the window's first streams (in its buffer `streams`), and the first draft.
    First { rows: usize, streams: usize, short: usize },
    /// One more draft, from the one before.
    Next { short: usize },
    /// The target on `rows` tokens, with the n-gram history in buffer `hist`; `head`: with every row's choice.
    Window { rows: usize, hist: usize, head: bool },
}

/// The recorded steps, each with the buffer its chunk's streams end in; and the buffers of the sequence they were made with.
#[derive(Default)]
struct Steps {
    made: std::collections::HashMap<Step, (crate::device::Recorded, usize)>,
    with: Vec<u64>,
}

impl Steps {
    /// Run what `f` launches (it returns where the streams end), recorded once and replayed where `record`; waits for it.
    fn run(&mut self, (gpu, prof): (&CudaGpu, &crate::device::KernelProfile), key: Step, record: bool, f: &mut dyn FnMut(&crate::experts::Launch) -> Result<usize>) -> Result<usize> {
        let launch = queued(gpu, prof);
        if !record || prof.on() {
            let end = f(&launch)?;
            gpu.sync()?;
            return Ok(end);
        }
        if !self.made.contains_key(&key) {
            let mut end = 0;
            let rec = gpu.capture(&mut |_| { end = f(&launch)?; Ok(()) })?.context("the recording made no graph")?;
            self.made.insert(key, (rec, end));
        }
        let (rec, end) = &self.made[&key];
        gpu.replay(rec)?;
        Ok(*end)
    }
}

/// Launches that are not waited for: [`eager`] waits after each. Timed one by one where `prof` is on.
pub(super) fn queued<'a>(gpu: &'a CudaGpu, prof: &'a crate::device::KernelProfile) -> impl Fn(&str, &[(&CuBuf, u64)], &[u32], [u32; 3], [u32; 3]) -> Result<()> + 'a {
    move |name, b, v, gr, bl| gpu.dispatch_profiled(prof, name, b, v, gr, bl)
}

pub(super) fn words(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// The draft block's weights and cache, and what its passes work in.
struct Block {
    layer: LayerW,
    eh: PqGroup,
    enorm: CuBuf,
    hnorm: CuBuf,
    out_hc: HcMix,
    st: LayerState,
    /// the joined rows, `[row][stream][4096]`
    x: CuBuf,
    xact: PqAct,
    logits: CuBuf,
    /// the tokens a pass starts from; the last draft, with its share of the softmax beside it
    ids: CuBuf,
    last: CuBuf,
}

/// Rows of streams that plain steps and prompts set aside for the draft block before it reads them together.
const HELD: usize = 4 * ROWS;

/// The recorded steps of a sequence, and the draft block with its cache where there is one.
///
/// Stream row `i` of a sequence is what the target left at position `i - 1` (row 0: zeros), so token `i` goes with row `i`. The block
/// has read the tokens before `read`; the rows from there on are the ones held, then the window's, whose first is row `win_at`.
pub struct Qwen4Draft {
    b: Option<Block>,
    /// the embedding table, as the file holds it
    table: CuBuf,
    /// Rows of the last window that count and are not in the recurrent layers' state yet.
    kept: Option<usize>,
    read: usize,
    win_at: usize,
    held: CuBuf,
    /// The sequence is drafted for: the block reads what the target reads.
    drafting: bool,
    /// When a round stops drafting where that follows the text.
    pub sure: Sure,
    /// What the rounds of the sequence did.
    pub stats: DraftStats,
    pace: Pace,
    c: Chunk,
    /// the target's window: its streams are what the next round's first pass starts from
    win: Chunk,
    wids: CuBuf,
    /// the window's control words: the recurrent layers', then the attention layers'
    ctl: CuBuf,
    steps: Steps,
    /// First tokens of the vocabulary that the short head covers, beside the last 512. All of them: there is no short head.
    pub head_tokens: usize,
    /// Record the steps, where the layers are resident.
    pub record: bool,
    /// For timing: the short head whatever the text is.
    #[doc(hidden)]
    pub always_short: bool,
    /// For tests: gets the place in the text and the draft made for it, gives the draft to use.
    #[doc(hidden)]
    pub swap: Option<Box<dyn FnMut(usize, u32) -> u32>>,
}

/// What a drafted generation did.
#[derive(Clone, Debug, Default)]
pub struct DraftStats {
    pub rounds: usize,
    /// drafts made, and those that were the target's own choice
    pub drafted: usize,
    pub accepted: usize,
    /// rounds whose drafts came from the short head
    pub short: usize,
    /// seconds of the draft passes, of the windows, and of reading the n-gram rows for them (not in the windows' time)
    pub draft_s: f64,
    pub verify_s: f64,
    pub gather_s: f64,
}

/// Bytes of the streams of a row.
const ROW: usize = 4 * HC_D * HC_STREAMS;

/// `n` rows of streams from one place to another (buffer, row).
fn copy_rows(run: &Qwen4Run, from: (&CuBuf, usize), to: (&CuBuf, usize), n: usize) -> Result<()> {
    let v = (n * HC_D * HC_STREAMS) as u32;
    queued(&run.gpu, &run.prof)("q4r_copy", &[(from.0, (from.1 * ROW) as u64), (to.0, (to.1 * ROW) as u64)], &[v], [(v / 4).div_ceil(256), 1, 1], [256, 1, 1])
}

fn read_on(b: &mut Block, run: &Qwen4Run, table: &CuBuf, c: &mut Chunk, h: (&CuBuf, u64), tokens: &[u32], pos0: usize) -> Result<()> {
    b.feed(&run.gpu, tokens, pos0)?;
    b.rows(run, table, c, Some(h), &b.ids, tokens.len(), &queued(&run.gpu, &run.prof))
}

fn chunk(gpu: &CudaGpu, m: usize, pos0: usize) -> Result<Chunk> {
    let c = Chunk { m, pos0, res: [gpu.alloc_bytes(4 * m * HC_D * HC_STREAMS)?, gpu.alloc_bytes(4 * m * HC_D * HC_STREAMS)?], cur: 0,
        blk: gpu.alloc_bytes(4 * m * HC_D)?, ffn: gpu.alloc_bytes(4 * m * HC_D)?, inj_a: gpu.alloc_bytes(4 * m * HC_STREAMS)?, inj_b: gpu.alloc_bytes(4 * m * HC_STREAMS)?,
        mixed: gpu.alloc_bytes(4 * m * HC_D)?, act: PqAct::alloc(gpu, ROWS * HC_D)?, ple_emb: None, pending: false };
    c.act.wide.set(true);
    Ok(c)
}

/// The embeddings of the `m` tokens in `ids`.
pub(super) fn embed(table: &CuBuf, ids: &CuBuf, out: &CuBuf, m: usize, launch: &crate::experts::Launch) -> Result<()> {
    launch("q4m_embed", &[(table, 0), (ids, 0), (out, 0)], &[], [m as u32, (HC_D / 256) as u32, 1], [256, 1, 1])
}

/// One layer on one chunk, launches only: `run_layer` with the states fed before. With `keep` a recurrent layer keeps the rows
/// beside its state (as it was fed).
#[allow(clippy::too_many_arguments)]
fn layer_on(lw: &LayerW, st: &LayerState, hs: &HcScratch, gs: &GdnScratch, qs: &QsaScratch, es: &ExpertScratch, c: &mut Chunk, keep: Option<Keep>, launch: &crate::experts::Launch) -> Result<()> {
    let m = c.m;
    let prev = c.pending.then_some(((&c.ffn, 0u64), (&c.inj_b, 0u64)));
    // each read asks the L2 for the start of the weights that the launch after it reads first
    let first = match &lw.mixer { Mixer::Gdn(l) => l.ahead(), Mixer::Qsa(l) => l.ahead() };
    lw.hc_a.read_ahead(hs, (&c.res[c.cur], 0), prev, (&c.res[1 - c.cur], 0), (&c.mixed, 0), (&c.inj_a, 0), Some(&c.act), m, Some(first), launch)?;
    match (&lw.mixer, st) {
        (Mixer::Gdn(l), LayerState::Gdn(s)) => l.forward(gs, s, &c.act, (&c.blk, 0), m, keep, launch)?,
        (Mixer::Qsa(l), LayerState::Qsa(s)) => l.forward(qs, s, &c.act, (&c.mixed, 0), (&c.blk, 0), m, launch)?,
        _ => bail!("a layer and its state are of different kinds"),
    }
    // the streams went over and come back: `cur` stays
    lw.hc_f.read_ahead(hs, (&c.res[1 - c.cur], 0), Some(((&c.blk, 0), (&c.inj_a, 0))), (&c.res[c.cur], 0), (&c.mixed, 0), (&c.inj_b, 0), Some(&c.act), m, Some(lw.ffn.ahead()), launch)?;
    lw.ffn.forward(es, (&c.mixed, 0), (&c.ffn, 0), m, false, launch)?;
    c.pending = true;
    Ok(())
}

/// `run_ple` with the rows of the table in `p.emb` and the streams written; the caller turns the history over after the step.
fn ple_on(p: &Ple, c: &mut Chunk, launch: &crate::experts::Launch) -> Result<()> {
    let (m, w) = (c.m as u32, HC_D * HC_STREAMS);
    launch("q4r_gemv_bf16", &[(&p.emb, 0), (&p.key, 0), (&p.kproj, 0)], &[HC_D as u32, w as u32, m], [(w / 8) as u32, 1, 1], [256, 1, 1])?;
    launch("q4r_gemv_bf16", &[(&p.emb, 0), (&p.value, 0), (&p.vproj, 0)], &[HC_D as u32, HC_D as u32, m], [(HC_D / 8) as u32, 1, 1], [256, 1, 1])?;
    launch("q4r_ple_gate", &[(&c.res[c.cur], 0), (&p.kproj, 0), (&p.vproj, 0), (&p.norm_key, 0), (&p.norm_query, 0), (&p.norm_conv, 0), (&p.gated, 0), (&p.normed, 0)],
           &[EPS.to_bits()], [m, 1, 1], [1024, 1, 1])?;
    launch("q4r_ple_conv", &[(&c.res[c.cur], 0), (&p.gated, 0), (&p.normed, 0), (&p.hist[p.cur], 0), (&p.conv, 0), (&c.res[1 - c.cur], 0), (&p.hist[1 - p.cur], 0)], &[m],
           [m, (w / 256) as u32, 1], [256, 1, 1])?;
    c.cur = 1 - c.cur;
    Ok(())
}

/// The largest column of each of `m` rows of `n` logits, to `out`; `share`: of one row, how much of the softmax it has.
fn pick(logits: &CuBuf, parts: &CuBuf, out: (&CuBuf, u64), share: Option<(&CuBuf, u64)>, n: usize, m: usize, launch: &crate::experts::Launch) -> Result<()> {
    launch("q4m_top", &[(logits, 0), (parts, 0)], &[n as u32], [PARTS as u32, m as u32, 1], [256, 1, 1])?;
    launch("q4m_pick", &[(parts, 0), out, share.unwrap_or(out)], &[share.is_some() as u32], [m as u32, 1, 1], [32, 1, 1])
}

/// The last layer's output into the streams.
fn combine(c: &mut Chunk, launch: &crate::experts::Launch) -> Result<()> {
    if !c.pending { return Ok(()); }
    launch("q4r_combine", &[(&c.res[c.cur], 0), (&c.ffn, 0), (&c.inj_b, 0), (&c.res[1 - c.cur], 0)], &[c.m as u32],
           [(c.m * HC_D * HC_STREAMS / 4).div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
    c.cur = 1 - c.cur;
    c.pending = false;
    Ok(())
}

impl Block {
    /// The block on the `m` tokens in `ids`, `h` being the streams (`[row][4][2048]`) left at the position before each; `None`: those of the
    /// last pass' last row. The cache was fed.
    #[allow(clippy::too_many_arguments)]
    fn rows(&self, run: &Qwen4Run, table: &CuBuf, c: &mut Chunk, h: Option<(&CuBuf, u64)>, ids: &CuBuf, m: usize, launch: &crate::experts::Launch) -> Result<()> {
        embed(table, ids, &c.mixed, m, launch)?;
        launch("q4m_in", &[(&c.mixed, 0), h.unwrap_or((&c.res[c.cur], 0)), (&self.enorm, 0), (&self.hnorm, 0), (&self.x, 0)], &[EPS.to_bits()], [m as u32, HC_STREAMS as u32, 1], [256, 1, 1])?;
        (c.m, c.cur, c.pending) = (m, 0, false);
        for r in (0..m).step_by(EH_ROWS) {
            let n = EH_ROWS.min(m - r) * HC_STREAMS;
            crate::pq::matmul(std::slice::from_ref(&self.eh), (&self.x, (4 * r * HC_STREAMS * 2 * HC_D) as u64), &self.xact, (&c.res[0], (4 * r * HC_STREAMS * HC_D) as u64),
                              n, HC_D, false, PqPrec::Int16, launch)?;
        }
        layer_on(&self.layer, &self.st, &run.hs, &run.gs, &run.qs, &run.es, c, None, launch)
    }

    /// The last row's draft; its streams go to row 0, where the next pass takes them, and the cache is fed for that.
    fn answer(&self, run: &Qwen4Run, c: &mut Chunk, short: Option<usize>, launch: &crate::experts::Launch) -> Result<()> {
        let at = |per: usize| (4 * (c.m - 1) * per) as u64;
        self.out_hc.read(&run.hs, (&c.res[c.cur], at(HC_D * HC_STREAMS)), Some(((&c.ffn, at(HC_D)), (&c.inj_b, at(HC_STREAMS)))), (&c.res[1 - c.cur], 0),
                         (&c.mixed, 0), (&c.inj_a, 0), Some(&c.act), 1, launch)?;
        c.cur = 1 - c.cur;
        c.pending = false;
        let vocab = run.cfg.vocab;
        let near = short.unwrap_or(vocab);
        crate::pq::matmul_first_rows(&run.head, &c.act, (&self.logits, 0), near, launch)?;
        if short.is_some() { crate::pq::matmul_few_some_rows(&run.head, &c.act, (&self.logits, 4 * near as u64), 1, vocab - HEAD_LAST..vocab, HEAD_LAST, launch)?; }
        let cols = if short.is_some() { near + HEAD_LAST } else { vocab };
        pick(&self.logits, &run.parts, (&run.amax, 0), Some((&run.amax, 4)), cols, 1, launch)?;
        let LayerState::Qsa(st) = &self.st else { bail!("the draft block's cache") };
        launch("q4m_next", &[(&run.amax, 0), (&self.last, 0), (st.ctl(), 0)], &[near as u32, (vocab - cols) as u32], [1, 1, 1], [32, 1, 1])
    }

    fn feed(&mut self, gpu: &CudaGpu, tokens: &[u32], pos0: usize) -> Result<()> {
        ensure!((1..=ROWS).contains(&tokens.len()), "{} rows of drafting", tokens.len());
        gpu.write_bytes(&mut self.ids, 0, &words(tokens))?;
        let LayerState::Qsa(st) = &mut self.st else { bail!("the draft block's cache") };
        st.feed(gpu, pos0, tokens.len())
    }
}

impl Qwen4Draft {
    /// Whether the sequence in place began with the draft block reading it.
    pub(super) fn began_drafting(&self) -> bool { self.drafting }

    /// The recorded steps, with the draft block of the runner's file.
    pub fn load(run: &mut Qwen4Run) -> Result<Qwen4Draft> { Self::with(run, true) }

    /// The recorded steps alone: no drafts.
    pub fn steps_only(run: &mut Qwen4Run) -> Result<Qwen4Draft> { Self::with(run, false) }

    /// Whether the file has a draft block.
    pub fn in_file(run: &Qwen4Run) -> bool { run.g.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", run.cfg.n_layer)) }

    pub fn has_block(&self) -> bool { self.b.is_some() }

    /// The embedding table on the card.
    pub(super) fn table(&self) -> &CuBuf { &self.table }

    /// Whether the sequence is drafted for.
    pub fn drafts(&self) -> bool { self.drafting }

    fn with(run: &mut Qwen4Run, block: bool) -> Result<Qwen4Draft> {
        run.gpu.ensure_family("qwen4mtp")?;
        let (gpu, g, cfg) = (&run.gpu, &mut run.g, &run.cfg);
        let table = {
            let (dims, ty, b) = g.read_tensor_raw("token_embd.weight")?;
            ensure!(ty == 13 && dims[0] as usize == HC_D && dims[1] as usize >= cfg.vocab, "the embedding table: type {ty} (only Q5_K is built), dims {dims:?}");
            gpu.upload_bytes(&b)?
        };
        let ids = || gpu.alloc_bytes(4 * ROWS);
        let b = if !block { None } else {
            let l = cfg.n_layer;
            let p = |s: &str| format!("blk.{l}.nextn.{s}.weight");
            ensure!(g.tensors.contains_key(&p("eh_proj")), "the file has no draft block");
            let floats = |g: &mut Gguf, n: &str, len: usize| -> Result<CuBuf> {
                let (_, ty, b) = g.read_tensor_raw(n)?;
                ensure!(ty == 0 && b.len() == 4 * len, "{n}: type {ty}, {} bytes", b.len());
                gpu.upload_bytes(&b)
            };
            let mut eh = PqGroup::load(gpu, g, &[p("eh_proj")])?.context("the first projection has no planar form")?;
            let eh = eh.remove(0);
            ensure!(eh.k == 2 * HC_D && eh.n == HC_D, "the first projection: {} rows of {}", eh.n, eh.k);
            let layer = LayerW { hc_a: HcMix::load_layer(gpu, g, l, false)?, mixer: Mixer::Qsa(QsaLayer::load(gpu, g, l)?), hc_f: HcMix::load_layer(gpu, g, l, true)?,
                                 ffn: ExpertLayer::load(gpu, g, &format!("blk.{l}."), cfg.experts.clone())? };
            let xact = PqAct::alloc(gpu, EH_ROWS * HC_STREAMS * 2 * HC_D)?;
            xact.wide.set(true);
            Some(Block { layer, eh, enorm: floats(g, &p("enorm"), HC_D)?, hnorm: floats(g, &p("hnorm"), HC_STREAMS * HC_D)?,
                out_hc: HcMix::load_named(gpu, g, &p("hc_head_down"), &p("hc_head_up"), &p("hc_head_norm"))?, st: LayerState::Qsa(QsaState::alloc(gpu, run.opts.context)?),
                x: gpu.alloc_bytes(4 * ROWS * HC_STREAMS * 2 * HC_D)?, xact, logits: gpu.alloc_bytes(4 * cfg.vocab)?, ids: ids()?, last: ids()? })
        };
        let held = gpu.alloc_bytes(if block { 4 * HELD * HC_D * HC_STREAMS } else { 4 })?;
        Ok(Qwen4Draft { b, table, kept: None, read: 0, win_at: 0, held, drafting: false, sure: Sure::default(), stats: DraftStats::default(), pace: Pace::new(), c: chunk(gpu, if block { ROWS } else { 1 }, 0)?, win: chunk(gpu, ROWS, 0)?, wids: ids()?, ctl: gpu.alloc_bytes(64)?, steps: Steps::default(),
            head_tokens: std::env::var("OJAS_Q4_HEAD_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(HEAD_TOKENS), record: std::env::var("OJAS_STEP_GRAPHS").map_or(true, |v| v != "0"), always_short: std::env::var("OJAS_Q4_HEAD_ALWAYS").is_ok_and(|v| v == "1"), swap: None })
    }

    /// Bytes on the card: the block, and the embedding table.
    pub fn bytes(&self) -> (usize, usize) { (self.b.as_ref().map_or(0, |b| b.layer.bytes() + b.eh.buf.len() + b.out_hc.bytes()), self.table.len()) }

    /// The block reads tokens it makes no draft after.
    fn read(&mut self, run: &Qwen4Run, h: (&CuBuf, u64), tokens: &[u32], pos0: usize) -> Result<()> {
        read_on(self.b.as_mut().context("no draft block")?, run, &self.table, &mut self.c, h, tokens, pos0)
    }

    /// The block reads the rows held, all of them.
    fn read_held(&mut self, run: &Qwen4Run) -> Result<()> {
        let (first, n) = (self.read, self.win_at.saturating_sub(self.read));
        for r in (0..n).step_by(ROWS) {
            let m = ROWS.min(n - r);
            read_on(self.b.as_mut().context("no draft block")?, run, &self.table, &mut self.c, (&self.held, (r * ROW) as u64), &run.tokens[first + r..first + r + m], first + r)?;
        }
        self.read = first + n;
        Ok(())
    }

    /// The rows of the window that the block has not read: where they begin in it, and how many. `len`: tokens in the sequence.
    fn unread(&self, len: usize) -> (usize, usize) {
        let first = self.read.max(self.win_at);
        (first - self.win_at, (len + 1).saturating_sub(first))
    }

    /// The block reads all rows there are; `next` is the token that follows the sequence.
    fn catch_up(&mut self, run: &Qwen4Run, next: u32) -> Result<()> {
        self.read_held(run)?;
        let (from, n) = self.unread(run.tokens.len());
        if n == 0 { return Ok(()); }
        let first = self.win_at + from;
        let mut t = run.tokens[first..].to_vec();
        t.push(next);
        read_on(self.b.as_mut().context("no draft block")?, run, &self.table, &mut self.c, (&self.win.res[self.win.cur], (from * ROW) as u64), &t, first)?;
        self.read = first + n;
        Ok(())
    }

    /// Before the window is written over by `next` and what follows: its rows that the block has not read are set aside.
    fn hold(&mut self, run: &Qwen4Run, next: u32) -> Result<()> {
        if !self.drafting { return Ok(()); }
        let (from, n) = self.unread(run.tokens.len());
        if n == 0 { return Ok(()); }
        let held = self.win_at.saturating_sub(self.read);
        if held + n > HELD { return self.catch_up(run, next); }
        copy_rows(run, (&self.win.res[self.win.cur], from), (&self.held, held), n)
    }

    /// Drafts after `tokens` (at the positions `pos0 ..`), which follow the rows of the window from `from` on: `n` of them, or with
    /// `sure` at most that many.
    #[allow(clippy::too_many_arguments)]
    fn draft(&mut self, run: &Qwen4Run, from: usize, tokens: &[u32], pos0: usize, n: usize, sure: Option<Sure>, short: usize, record: bool) -> Result<(Vec<u32>, Vec<f32>, f32)> {
        let gpu = &run.gpu;
        let fed = self.b.as_mut().context("no draft block")?;
        fed.feed(gpu, tokens, pos0)?;
        let (b, table, c, win, rows, pace) = (&*fed, &self.table, &mut self.c, &self.win, tokens.len(), &self.pace);
        let head = (short > 0).then_some(short);
        let (mut out, mut shares, mut chance) = (Vec::new(), Vec::new(), 1f32);
        let t0 = std::time::Instant::now();
        let mut passes = 0;
        while out.len() < n {
            // a prompt's last row is anywhere in its chunk: that first pass is not worth a recording
            let (key, record) = if out.is_empty() { (Step::First { rows, streams: win.cur, short }, record && from == 0) } else { (Step::Next { short }, record) };
            let trun = std::time::Instant::now();
            c.cur = self.steps.run((gpu, &run.prof), key, record, &mut |launch| {
                match key {
                    Step::First { .. } => b.rows(run, table, c, Some((&win.res[win.cur], (from * ROW) as u64)), &b.ids, rows, launch)?,
                    _ => b.rows(run, table, c, None, &b.last, 1, launch)?,
                }
                b.answer(run, c, head, launch)?;
                Ok(c.cur)
            })?;
            passes += 1;
            let tp = std::time::Instant::now();
            let mut v = [0u8; 8];
            gpu.read_bytes(&b.last, 0, &mut v)?;
            if std::env::var_os("OJAS_Q4_PASSLOG").is_some() { eprintln!("PASS {} rows {} short {} run {:.0}us sync {:.0}us since_start {:.0}us", passes, rows, short, (tp - trun).as_secs_f64() * 1e6, tp.elapsed().as_secs_f64() * 1e6, t0.elapsed().as_secs_f64() * 1e6); }
            let word = |i: usize| u32::from_le_bytes(v[i..i + 4].try_into().unwrap());
            let share = f32::from_bits(word(4));
            shares.push(share);
            match sure {
                Some(s) if s.pace => {
                    let own = pace.chance(out.len(), share);
                    chance *= own;
                    if !pace.keep(out.len(), chance) { break; }
                    out.push(word(0));
                    if !pace.go_on(out.len(), chance, own) { break; }
                }
                _ => {
                    chance *= share;
                    if sure.is_some_and(|s| chance < s.keep) { break; }
                    out.push(word(0));
                    if sure.is_some_and(|s| chance < s.go_on) { break; }
                }
            }
        }
        // the first pass reads the rows of the last window as well: it is not a pass of one row
        Ok((out, shares, t0.elapsed().as_secs_f32() * 1e3 / passes.max(1) as f32))
    }

    /// For tests: the block on up to [`ROWS`] rows with the streams `h`: the block's own streams after it of every row, and
    /// the logits (of the first `head_tokens` tokens and the last 512) and choice of the last one.
    #[doc(hidden)]
    pub fn test_pass(&mut self, run: &mut Qwen4Run, h: &[f32], tokens: &[u32], pos0: usize) -> Result<(Vec<f32>, Vec<f32>, u32)> {
        let m = tokens.len();
        ensure!(h.len() == m * HC_D * HC_STREAMS, "{} values of streams for {m} rows", h.len());
        self.win.cur = 0;
        run.gpu.write_bytes(&mut self.win.res[0], 0, &f32_bytes(h))?;
        let hb = run.gpu.upload_bytes(&f32_bytes(h))?;
        self.read(run, (&hb, 0), tokens, pos0)?;
        combine(&mut self.c, &queued(&run.gpu, &run.prof))?;
        let all = read_f32(&run.gpu, &self.c.res[self.c.cur], h.len())?;
        // the same rows again, over their own cells
        let t = self.draft(run, 0, tokens, pos0, 1, None, self.head_tokens, false)?.0[0];
        let last = read_f32(&run.gpu, &self.c.res[self.c.cur], HC_D * HC_STREAMS)?;
        ensure!(last.iter().zip(&all[(m - 1) * HC_D * HC_STREAMS..]).all(|(a, b)| a.to_bits() == b.to_bits()), "the last row's streams differ between two runs");
        Ok((all, read_f32(&run.gpu, &self.b.as_ref().unwrap().logits, self.head_tokens + HEAD_LAST)?, t))
    }

    /// For tests: the rows of the embedding table as the card reads them.
    #[doc(hidden)]
    pub fn test_embed(&mut self, run: &Qwen4Run, tokens: &[u32]) -> Result<Vec<f32>> {
        run.gpu.write_bytes(&mut self.wids, 0, &words(tokens))?;
        embed(&self.table, &self.wids, &self.c.mixed, tokens.len(), &queued(&run.gpu, &run.prof))?;
        read_f32(&run.gpu, &self.c.mixed, tokens.len() * HC_D)
    }
}

fn read_f32(gpu: &CudaGpu, b: &CuBuf, n: usize) -> Result<Vec<f32>> {
    gpu.sync()?;
    let mut v = vec![0u8; 4 * n];
    gpu.read_bytes(b, 0, &mut v)?;
    Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

impl Qwen4Run {
    fn room_for(&self, tokens: &[u32]) -> Result<()> {
        ensure!(self.tokens.len() + tokens.len() <= self.opts.context, "{} cells of context, {} wanted", self.opts.context, self.tokens.len() + tokens.len());
        ensure!(tokens.iter().all(|&t| (t as usize) < self.cfg.vocab), "a token outside the vocabulary");
        Ok(())
    }

    /// The end of a step: the output mixer and the head on all rows of `c`, their choices to `ids`.
    fn answers(&self, c: &mut Chunk, ids: &CuBuf, launch: &crate::experts::Launch) -> Result<()> {
        let m = c.m;
        self.out_hc.read(&self.hs, (&c.res[c.cur], 0), c.pending.then_some(((&c.ffn, 0), (&c.inj_b, 0))), (&c.res[1 - c.cur], 0),
                         (&c.mixed, 0), (&c.inj_a, 0), Some(&c.act), m, launch)?;
        c.cur = 1 - c.cur;
        c.pending = false;
        matmul_act(std::slice::from_ref(&self.head), &c.act, (&self.logits, 0), m, self.cfg.vocab, false, PqPrec::Int16, launch)?;
        pick(&self.logits, &self.parts, (ids, 0), None, self.cfg.vocab, m, launch)
    }

    fn read_answers(&mut self, ids: &CuBuf, m: usize) -> Result<Vec<u32>> {
        let mut b = vec![0u8; 4 * m];
        self.gpu.read_bytes(ids, 0, &mut b)?;
        self.last_rows = m;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// All layers on the window `tokens` in `d.win`, which holds its streams after it: every row's choice, or none without `head`. The
    /// recurrent layers keep the rows beside their state. `grams`: the rows' values of the n-gram table, when they were read before.
    /// Also the seconds it took to read those here.
    fn window(&mut self, d: &mut Qwen4Draft, tokens: &[u32], grams: Option<&[f32]>, head: bool) -> Result<(Vec<u32>, f64)> {
        self.room_for(tokens)?;
        let (m, pos0) = (tokens.len(), self.tokens.len());
        ensure!((1..=ROWS).contains(&m), "a window of {m} rows");
        d.hold(self, tokens[0])?;
        let keep = d.kept.map_or(Keep { count: 0, write: false, fresh: true }, |c| Keep { count: c as u32, write: true, fresh: false });
        self.tokens.extend_from_slice(tokens);
        d.win_at = pos0 + 1;
        let t0 = std::time::Instant::now();
        if let Some(p) = &mut self.ple {
            let e = match grams { Some(e) => e.to_vec(), None => p.gather(&self.g, tokens, pos0, &self.tokens)? };
            self.gpu.write_bytes(&mut p.emb, 0, &f32_bytes(&e))?;
        }
        let gather = t0.elapsed().as_secs_f64();
        self.gpu.write_bytes(&mut d.wids, 0, &words(tokens))?;
        self.gpu.write_bytes(&mut d.ctl, 0, &words(&[0, m as u32, 0, 0, keep.count, keep.write as u32, keep.fresh as u32, 0, pos0 as u32, m as u32, 0, 0, 0, 0, 0, 0]))?;
        let resident = self.resident.iter().all(|w| w.is_some());
        let Qwen4Draft { win, wids, ctl, steps, table, record, kept, .. } = d;
        win.m = m;
        let open = |run: &Qwen4Run, c: &mut Chunk, launch: &crate::experts::Launch| -> Result<()> {
            for (kind, at) in [(true, 0u64), (false, 32)] {
                let to: Vec<&CuBuf> = run.states.iter().filter_map(|s| match s { LayerState::Gdn(s) if kind => Some(s.ctl()), LayerState::Qsa(s) if !kind => Some(s.ctl()), _ => None }).collect();
                for t in to.chunks(16) {
                    let bufs: Vec<(&CuBuf, u64)> = std::iter::once((&*ctl, at)).chain((0..16).map(|i| (t[i.min(t.len() - 1)], 0))).collect();
                    launch("q4m_ctl", &bufs, &[], [1, 1, 1], [32, 1, 1])?;
                }
            }
            (c.cur, c.pending) = (0, false);
            embed(table, wids, &c.mixed, m, launch)?;
            hc_init((&c.mixed, 0), (&c.res[0], 0), m, launch)
        };
        let layer = |run: &Qwen4Run, i: usize, lw: &LayerW, c: &mut Chunk, launch: &crate::experts::Launch| -> Result<()> {
            if let (Some(p), true) = (&run.ple, run.cfg.ple.as_ref().is_some_and(|p| p.layer == run.ids[i])) {
                combine(c, launch)?;
                ple_on(p, c, launch)?;
            }
            layer_on(lw, &run.states[i], &run.hs, &run.gs, &run.qs, &run.es, c, Some(keep), launch)
        };
        if resident {
            let run = &*self;
            let key = Step::Window { rows: m, hist: run.ple.as_ref().map_or(0, |p| p.cur), head };
            // the odd rows at a prompt's end are not worth a recording of their own
            let record = *record && (head || m == ROWS || steps.made.contains_key(&key));
            win.cur = steps.run((&run.gpu, &run.prof), key, record, &mut |launch| {
                open(run, win, launch)?;
                for (i, lw) in run.resident.iter().enumerate() { layer(run, i, lw.as_ref().unwrap(), win, launch)?; }
                if head { run.answers(win, wids, launch)?; } else { combine(win, launch)?; }
                Ok(win.cur)
            })?;
        } else {
            open(self, win, &queued(&self.gpu, &self.prof))?;
            for i in 0..self.ids.len() {
                let l = self.ids[i];
                let lw = LayerW::load(&self.gpu, &mut self.g, &self.cfg, l)?;
                layer(self, i, &lw, win, &queued(&self.gpu, &self.prof))?;
                // before its weights go
                self.gpu.sync()?;
            }
            if head { self.answers(win, wids, &queued(&self.gpu, &self.prof))?; } else { combine(win, &queued(&self.gpu, &self.prof))?; }
        }
        win.pending = false;
        *kept = Some(m);
        if let Some(p) = &mut self.ple { p.cur = 1 - p.cur; }
        if !head { return Ok((Vec::new(), gather)); }
        Ok((self.read_answers(wids, m)?, gather))
    }

    /// Takes the last `drop` rows of the last window out of the sequence, which a round committed beyond what its reader kept (a stop,
    /// or the length asked for, inside a window). The rows the last window counted are the ones that can go, all but the first: false
    /// where `drop` is more, or where the sequence ends in no window. What is left is what a window of that many rows would have left.
    pub fn trim_window(&mut self, d: &mut Qwen4Draft, drop: usize) -> Result<bool> {
        let Some(c) = d.kept else { return Ok(false) };
        if drop == 0 || drop >= c || self.last_rows != c { return Ok(drop == 0); }
        self.keep_rows(c, c - drop)?;
        d.kept = Some(c - drop);
        Ok(true)
    }

    /// Of the last window's `m` rows the first `count` stay in the sequence. (The recurrent layers have it from the next window's
    /// [`Keep`], or from [`Self::settle`].)
    fn keep_rows(&mut self, m: usize, count: usize) -> Result<()> {
        ensure!((1..=m).contains(&count), "{count} of {m} rows");
        if count == m { return Ok(()); }
        self.tokens.truncate(self.tokens.len() - (m - count));
        self.last_rows = count;
        if let Some(p) = &self.ple {
            queued(&self.gpu, &self.prof)("q4m_hist", &[(&p.hist[1 - p.cur], 0), (&p.normed, 0), (&p.hist[p.cur], 0)], &[count as u32],
                              [(HIST_ROWS * HC_D * HC_STREAMS / 256) as u32, 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    /// The `count` rows that the recurrent layers keep beside their state go into it.
    fn settle(&mut self, count: usize) -> Result<()> {
        for s in &mut self.states {
            if let LayerState::Gdn(s) = s { GdnLayer::settle(&self.gpu, s, count as u32, &queued(&self.gpu, &self.prof))?; }
        }
        self.gpu.sync()
    }

    /// A new sequence in the buffers of the last one, which recorded steps are bound to (`reset` makes new ones).
    fn restart(&mut self) -> Result<()> {
        self.tokens.clear();
        self.last_rows = 0;
        for s in &self.states {
            // the caches are written by position before they are read
            if let LayerState::Gdn(s) = s { for b in [&s.ssm, &s.conv] { self.gpu.zero_bytes(b, 0, b.len())?; } }
        }
        if let Some(p) = &mut self.ple { p.reset(&self.gpu)?; }
        Ok(())
    }

    /// A new sequence for the steps of `d`; `drafting`: rounds will draft for it, so the block reads along.
    pub fn begin(&mut self, d: &mut Qwen4Draft, drafting: bool) -> Result<()> {
        ensure!(!drafting || d.b.is_some(), "no draft block");
        self.restart()?;
        let with: Vec<u64> = self.states.iter().map(|s| self.gpu.device_ptr(match s { LayerState::Gdn(s) => &s.ssm, LayerState::Qsa(s) => &s.kc }))
            .chain(self.states.iter().map(|s| self.gpu.device_ptr(match s { LayerState::Gdn(s) => s.ctl(), LayerState::Qsa(s) => s.ctl() }))).collect();
        if d.steps.with != with { d.steps = Steps { with, ..Default::default() }; }
        (d.kept, d.read, d.win_at, d.drafting, d.stats, d.pace) = (None, 0, 0, drafting, DraftStats::default(), Pace::new());
        // before the first token there are no streams, zeros stand for them
        self.gpu.zero_bytes(&d.win.res[0], 0, ROW)?;
        (d.win.cur, d.win.pending) = (0, false);
        Ok(())
    }

    /// Makes the recordings of the steps of every size, on a text of no meaning, so that no request waits for one. The next sequence has to begin.
    pub fn rehearse(&mut self, d: &mut Qwen4Draft) -> Result<()> {
        if !d.record || self.prof.on() || self.resident.iter().any(|w| w.is_none()) || self.opts.context < 4 * ROWS { return Ok(()); }
        let block = d.b.is_some();
        self.begin(d, block)?;
        // the n-gram history is in one of two buffers in turn: two of each
        self.read(d, &[0; 2 * ROWS], None)?;
        for k in 0..if block { ROWS } else { 1 } {
            self.begin(d, block)?;
            for _ in 0..2 { if k == 0 { self.step(d, 0)?; } else { self.round(d, 0, Some(k), usize::MAX, &[], 0)?; } }
        }
        // A kernel loads when it is first launched, which a request would wait for: so the many-row prompt kernels in the sizes that pick
        // different forms (the tiles of 16 and of 32 rows to an expert), and the drafts' wider heads, are launched here.
        if super::many_rows() {
            for n in [super::MANY_ROW_PROMPT + 6, crate::experts::PROMPT_ROWS + 6] {
                if self.opts.context < n + 2 * ROWS { continue; }
                self.begin(d, block)?;
                self.read(d, &vec![0u32; n], Some(prompt::PromptOpts::default()))?;
                if block { self.round(d, 0, Some(3), usize::MAX, &[], 0)?; } else { self.step(d, 0)?; }
            }
        }
        if block {
            for t in [d.head_tokens + 10, 2 * d.head_tokens + 10] {
                if t + HEAD_LAST >= self.cfg.vocab { continue; }
                self.begin(d, true)?;
                self.read(d, &[t as u32; 2 * ROWS], None)?;
                for k in [1usize, 3] { self.round(d, t as u32, Some(k), usize::MAX, &[], 0)?; }
            }
        }
        self.gpu.sync()
    }

    /// `tokens` go on the sequence, with no choice made after them: a prompt, all but its last token. `many`: by the many-row kernels
    /// ([`Qwen4Run::forward_prompt`]), which do not leave the bits of the sixteen-row steps.
    pub fn read(&mut self, d: &mut Qwen4Draft, tokens: &[u32], many: Option<prompt::PromptOpts>) -> Result<()> {
        if tokens.is_empty() { return Ok(()); }
        self.room_for(tokens)?;
        if let Some(o) = many {
            // these kernels write the recurrent state in place
            if let Some(c) = d.kept.take() { self.settle(c)?; }
            for t in tokens.chunks(self.many_rows_now()?) {
                if d.drafting { d.catch_up(self, t[0])?; }
                self.read_many(t, o, Some(d), false)?;
            }
            return Ok(());
        }
        let grams = match &self.ple {
            Some(p) => {
                let (at, mut seq) = (self.tokens.len(), self.tokens.clone());
                seq.extend_from_slice(tokens);
                Some(p.gather_par(&self.g, tokens, at, &seq)?)
            }
            None => None,
        };
        for (i, t) in tokens.chunks(ROWS).enumerate() {
            let at = i * ROWS * HC_D;
            self.window(d, t, grams.as_ref().map(|g| &g[at..at + t.len() * HC_D]), false)?;
        }
        Ok(())
    }

    /// After a many-row reading of tokens `pos0 ..` whose rows are at `res`: the block reads them, the last row waits for its token.
    pub(super) fn hand_over(&self, d: &mut Qwen4Draft, res: &CuBuf, pos0: usize, m: usize, last: bool) -> Result<()> {
        if !d.drafting { return Ok(()); }
        let n = if last { m - 1 } else { m };
        for r in (0..n).step_by(ROWS) {
            let k = ROWS.min(n - r);
            d.read(self, (res, (r * ROW) as u64), &self.tokens[pos0 + 1 + r..pos0 + 1 + r + k], pos0 + 1 + r)?;
        }
        if last {
            copy_rows(self, (res, m - 1), (&d.win.res[0], 0), 1)?;
            (d.win.cur, d.win_at, d.read) = (0, pos0 + m, pos0 + m);
        }
        Ok(())
    }

    /// The token `cur` goes on the sequence: the choice after it. The logits are those of [`Self::last_logits`].
    pub fn step(&mut self, d: &mut Qwen4Draft, cur: u32) -> Result<u32> { Ok(self.window(d, &[cur], None, true)?.0[0]) }

    /// The token `cur` goes on the sequence with `k` drafts after it (`None`: as many as the text allows), at most `room` of them: the
    /// drafts that were right, and the target's choice after them, which is not in the sequence yet. A draft in `stop` is the last one.
    /// `place`: what [`Qwen4Draft::swap`] is told of the first draft's place.
    pub fn round(&mut self, d: &mut Qwen4Draft, cur: u32, k: Option<usize>, room: usize, stop: &[u32], place: usize) -> Result<Vec<u32>> {
        ensure!(k.is_none_or(|k| k < ROWS), "{k:?} drafts a round, at most {}", ROWS - 1);
        let len = self.tokens.len();
        let want = k.unwrap_or(d.sure.most).min(ROWS - 1).min(room).min(self.opts.context.saturating_sub(len + 1));
        let t0 = std::time::Instant::now();
        let mut window = vec![cur];
        let (mut d_shares, mut d_pass) = (Vec::new(), 0f32);
        if want > 0 {
            ensure!(d.drafting, "the sequence was begun without drafts");
            // the smallest head that covers the text lately (the draft is only a guess, whatever head makes it): two sizes, else all
            let does = |n: usize| short_does(n, self.cfg.vocab, &self.tokens) && short_does(n, self.cfg.vocab, &[cur]);
            let short = if d.always_short || does(d.head_tokens) { d.head_tokens } else if does(2 * d.head_tokens) { 2 * d.head_tokens } else { 0 };
            d.stats.short += (short > 0) as usize;
            d.read_held(self)?;
            let (from, n) = d.unread(len);
            // the last window's rows are read once: a round follows a feed
            ensure!(n > 0, "the draft block has read token {len} before");
            let mut t = self.tokens[len + 1 - n..].to_vec();
            t.push(cur);
            let record = d.record;
            let sure = if k.is_none() { Some(d.sure) } else { None };
            let (drafts, shares, pass_ms) = d.draft(self, from, &t, len + 1 - n, want, sure, short, record)?;
            window.extend(drafts);
            (d_shares, d_pass) = (shares, pass_ms);
            d.read = len + 1;
            if let Some(f) = &mut d.swap { for (i, t) in window[1..].iter_mut().enumerate() { *t = f(place + i, *t); } }
        }
        let t1 = std::time::Instant::now();
        let (says, gather) = self.window(d, &window, None, true)?;
        let mut right = window[1..].iter().zip(&says).take_while(|(d, s)| d == s).count();
        d.stats.rounds += 1;
        d.stats.drafted += window.len() - 1;
        d.stats.accepted += right;
        d.stats.draft_s += (t1 - t0).as_secs_f64();
        d.stats.verify_s += t1.elapsed().as_secs_f64() - gather;
        if !d_shares.is_empty() {
            let (round_ms, window_ms) = (t0.elapsed().as_secs_f32() * 1e3, (t1.elapsed().as_secs_f64() - gather) as f32 * 1e3);
            if std::env::var_os("OJAS_Q4_DRAFTLOG").is_some() {
                let l: Vec<String> = d_shares.iter().enumerate().take((right + 1).min(window.len() - 1)).map(|(i, s)| format!("{i}:{s:.4}:{}", (i < right) as u8)).collect();
                eprintln!("DRAFT {} {:.2} {:.2} {}", window.len(), window_ms, round_ms, l.join(" "));
            }
            d.pace.learn(&d_shares, window.len() - 1, right, round_ms, window.len(), window_ms, d_pass);
        }
        d.stats.gather_s += gather;
        // a stop token among the drafts ends the text there
        if let Some(e) = window[1..=right].iter().position(|t| stop.contains(t)) { right = e; }
        self.keep_rows(window.len(), right + 1)?;
        d.kept = Some(right + 1);
        window.drain(..1);
        window.truncate(right);
        window.push(says[right]);
        Ok(window)
    }

    /// [`Self::generate`] with drafts from the draft block, `k` a round (at most 15), or as many as the text allows (`None`): the
    /// same tokens. No drafts (0) is plain decoding by the same recorded steps. `prompt.len() + n` cells of context are needed. The
    /// sequence is left with all tokens but the last one of the result in it.
    pub fn generate_drafted(&mut self, d: &mut Qwen4Draft, prompt: &[u32], n: usize, stop: &[u32], k: Option<usize>) -> Result<(Vec<u32>, DraftStats)> {
        ensure!(k.is_none_or(|k| k < ROWS), "{k:?} drafts a round, at most {}", ROWS - 1);
        ensure!(!prompt.is_empty() && prompt.len() + n <= self.opts.context, "{} cells of context for a prompt of {} and {n} tokens", self.opts.context, prompt.len());
        self.begin(d, k != Some(0))?;
        let mut out = Vec::new();
        if n == 0 { return Ok((out, d.stats.clone())); }
        let (last, before) = prompt.split_last().unwrap();
        self.read(d, before, None)?;
        let mut cur = *last;
        while out.len() < n {
            out.extend(self.round(d, cur, k, n - out.len() - 1, stop, out.len())?);
            cur = out[out.len() - 1];
            if stop.contains(&cur) { break; }
        }
        if let Some(c) = d.kept.take() { self.settle(c)?; }
        Ok((out, d.stats.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rare_token_brings_the_whole_head_for_a_while() {
        let (short, vocab) = (1000, 5000);
        assert!(short_does(short, vocab, &[1, 999, 4488, 4999]));
        assert!(!short_does(short, vocab, &[1000]) && !short_does(short, vocab, &[4487]));
        let mut text = vec![1u32; 300];
        text[43] = 2000;
        assert!(short_does(short, vocab, &text));
        text[44] = 2000;
        assert!(!short_does(short, vocab, &text));
        assert!(!short_does(4488, vocab, &[1]), "a short head that is the whole one");
    }
}
