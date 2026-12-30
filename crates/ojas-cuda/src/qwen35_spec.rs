//! Drafted-and-verified decoding on the qwen35 decoder: the batched verify step, the
//! per-row recurrent-state snapshots it leaves behind, and the lazy rollback that puts the
//! state after the accepted prefix back before the next step.
//!
//! The engine hands `forward_batch_ids(tokens, base)` the rows `[cur, drafts..]` and then
//! commits however many of them matched; it never tells the model how many. The next call
//! carries the position it resumes at, which is the count: `pos == base + accepted + 1`. So the
//! model keeps the last verify as `pending` and settles it at the top of every entry point
//! ([`CudaSsm::settle`]). Attention keys and values are addressed by position, so rows past the
//! accepted ones are simply overwritten; only the recurrent layers (conv taps and the DeltaNet
//! state) need a copy-back, from the snapshot of the last accepted row.
//!
//! Where `gdn_step_keep` covers the recurrent layers (`CudaSsm::keeps`) there is nothing to copy
//! back: the state stays as it was a few rows ago, the rows since are kept beside it, and a
//! step says how many of them count ([`CudaSsm::feed`]). Plain steps do the same. Anything else
//! that reads the state has the rows written into it first, by `settle` too.

use super::*;
#[path = "qwen35_dflash.rs"]
mod dflash;
pub(super) use dflash::Dflash;
pub use dflash::BlockDraft;

/// What a verify step leaves per recurrent layer of slot 0, to take its state back to any row.
pub(super) struct SnapBufs {
    /// the conv taps after input row `t`, for `t < rows - 1` (the last row's are the live ones)
    pub conv: Vec<Option<CuBuf>>,
    /// the DeltaNet state before the first row, a few MB a layer: one copy, not one a row
    pub ssm: Vec<Option<CuBuf>>,
    /// the rows' inputs to the recurrence: q, k, v after the conv, then alpha, then beta
    pub rows: Vec<Option<CuBuf>>,
    /// the LM head's output for every verify row, `rows * vocab` f32
    logits: CuBuf,
}

/// Counters of the verify path, for the benchmark.
#[derive(Clone, Copy, Debug, Default)]
pub struct VerifyStats {
    pub steps: u64,
    pub rows: u64,
    pub restores: u64,
    pub seconds: f64,
}

/// Whether the engine may use prompt-lookup speculation on this decoder (`OJAS_SPEC_CUDA=1`).
/// Off by default: the engine tries it before the NextN chain, which gains on every kind of text
/// while lookup only does on text that repeats itself.
pub(super) fn lookup_wanted() -> bool {
    std::env::var("OJAS_SPEC_CUDA").map_or(false, |v| v != "0")
}

/// Most rows of one verify step (`OJAS_SPEC_ROWS`, default and most 8: past that the matmuls take
/// the prefill GEMM, whose rows are not those of one-row steps to the bit).
pub(super) fn max_rows() -> usize {
    std::env::var("OJAS_SPEC_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::pq::GEMV_ROWS).clamp(2, crate::pq::GEMV_ROWS)
}

/// A step that is recorded once and replayed at every position.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Step {
    /// `m` rows; `tab`: their ids and answers are in the drafter's table
    Verify { m: usize, tab: bool },
    /// pass `j` of a chain, with the head over the common tokens or over all
    Draft { rows: usize, j: usize, short: bool },
    /// a draft model's keys and values of `rows` rows of the text
    Context { rows: usize },
    /// a draft model's block of `rows`, with the head over the common tokens or over all
    Block { rows: usize, short: bool },
    /// blocks of `run` rows for `users` sequences, their keys in so many splits of `split`
    Blocks { users: usize, run: usize, splits: usize, split: usize, short: bool },
}

/// Which small kernels run before a matmul, and so how much of its weight can be read meanwhile.
#[derive(Clone, Copy)]
pub(super) enum Gap { One, Recurrence, Attention, Head }

impl Gap {
    /// What fits beside those kernels: more keeps the matmul waiting (measured on a 512-bit GDDR7 card).
    fn bytes(self) -> usize {
        match self { Gap::One => 6_000_000, Gap::Recurrence => 8_000_000, Gap::Attention | Gap::Head => 16_000_000 }
    }
}

/// The recorded steps, and what their reads ahead need.
pub(super) struct Steps {
    made: RefCell<std::collections::HashMap<Step, crate::Recorded>>,
    sink: CuBuf,
}

impl Steps {
    pub fn new(gpu: &mut CudaGpu) -> Result<Steps> {
        gpu.ensure_family("replay").context("compiling CUDA family replay")?;
        Ok(Steps { made: RefCell::default(), sink: gpu.alloc_bytes(256)? })
    }

    pub fn forget(&self) { self.made.borrow_mut().clear(); }
}

impl CudaSsm {
    /// Whether verify and draft steps are recorded.
    fn recording(&self) -> bool {
        self.steps.is_some() && self.tracer.borrow().is_none() && std::env::var("OJAS_CUDA_GRAPH").map_or(true, |v| v != "0")
    }

    /// Run a step: `launch(true)` once under a recording that serves every later call, or
    /// `launch(false)` where steps are not recorded. What `launch` binds must follow from `key`.
    fn step(&self, key: Step, launch: &dyn Fn(bool) -> Result<()>) -> Result<()> {
        let Some(steps) = self.steps.as_ref().filter(|_| self.recording()) else { return launch(false) };
        let mut made = steps.made.borrow_mut();
        if !made.contains_key(&key) {
            let rec = self.gpu.capture(&mut |_| launch(true))?.context("CUDA graph capture produced no graph")?;
            made.insert(key, rec);
        }
        // not waited for: the reads and launches that follow are behind it on the stream, and the host is on its way to launching them
        // (`OJAS_STEP_WAIT=1` waits for each, to compare)
        static WAIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *WAIT.get_or_init(|| std::env::var("OJAS_STEP_WAIT").is_ok_and(|v| v == "1")) { self.gpu.replay(&made[&key]) } else { self.gpu.replay_nowait(&made[&key]) }
    }

    /// A verify of `m` rows from `base` on. A recorded one splits the keys of all rows alike, so
    /// where the splits double between two of them it is launched instead: a row's bits are its own.
    fn verify_step(&self, m: usize, base: usize, tab: bool, launch: &dyn Fn(bool) -> Result<()>) -> Result<()> {
        if self.ksplit.is_none() && alike(base, 0, m, self.max_split) < m { return launch(false); }
        self.step(Step::Verify { m, tab }, launch)
    }

    /// In a recording: read the first MBs of the weight that is next into the L2 beside the small
    /// kernels launched before its matmul. Block-quantised weights gain from it in one-row steps
    /// only, NVFP4 ones in verifies as well.
    pub(super) fn read_ahead(&self, w: &Lin, gap: Gap, m: usize) -> Result<()> { self.read_ahead_as(w, gap, m, false) }

    /// [`read_ahead`](Self::read_ahead) for the output projection of layer `ly`. The kernels before it take longer than the
    /// reads of NVFP4 weights do, so the start of the feed-forward's first weight is read after them.
    pub(super) fn read_ahead_out(&self, ly: &Layer, w: &Lin, gap: Gap, m: usize) -> Result<()> {
        let (Some(steps), Repr::Nv4(out), Repr::Nv4(next)) = (&self.steps, &w.w, &ly.gate_up.w) else { return self.read_ahead(w, gap, m) };
        // measured on a 512-bit GDDR7 card, 8 and 16 rows
        let start = if matches!(gap, Gap::Attention) { 12_000_000 } else { 20_000_000 };
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        self.gpu.beside(&mut || {
            crate::nv4::fetch(out, 24_000_000, false, &steps.sink, &launch)?;
            crate::nv4::fetch(next, start, self.gated(ly, m), &steps.sink, &launch)
        })?;
        Ok(())
    }

    /// `gated`: the weight goes into a gated product.
    pub(super) fn read_ahead_as(&self, w: &Lin, gap: Gap, m: usize, gated: bool) -> Result<()> {
        let Some(steps) = &self.steps else { return Ok(()) };
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        match &w.w {
            Repr::Pq(g) if m == 1 => self.gpu.beside(&mut || crate::pq::fetch(g, gap.bytes(), &steps.sink, &launch))?,
            Repr::Nv4(w) => {
                let bytes = if matches!(gap, Gap::One) { gap.bytes() } else { 24_000_000 };
                self.gpu.beside(&mut || crate::nv4::fetch(w, bytes, gated, &steps.sink, &launch))?
            }
            _ => false,
        };
        Ok(())
    }

    /// Most rows of one verify step: twice as many with a draft model, whose blocks can be long.
    pub(super) fn most_rows(&self) -> usize { if self.wide.get() { dflash::max_rows() } else { max_rows() } }

    fn ensure_snaps(&self) -> Result<()> {
        if self.snap.borrow().is_some() {
            return Ok(());
        }
        let rows = self.most_rows();
        let (cb, sb, _) = self.slot_bytes();
        let st = self.st.borrow();
        let mut conv = Vec::new();
        let mut ssm = Vec::new();
        let mut inputs = Vec::new();
        for l in 0..self.layers.len() {
            if st.conv[l].is_some() && !self.keeps(rows) {
                conv.push(Some(self.gpu.alloc_bytes((rows - 1) * cb)?));
                ssm.push(Some(self.gpu.alloc_bytes(sb)?));
                inputs.push(Some(self.gpu.alloc_bytes(sn_at(rows, self.conv_ch + 2 * self.h_v) as usize)?));
            } else {
                conv.push(None);
                ssm.push(None);
                inputs.push(None);
            }
        }
        *self.snap.borrow_mut() = Some(SnapBufs { conv, ssm, rows: inputs, logits: self.gpu.alloc_bytes(rows * self.vocab * 4)? });
        Ok(())
    }

    /// Put the recurrent state back to what it was after the last accepted row of the previous
    /// verify step, given that the next token to feed sits at `pos`. No-op without a pending
    /// verify, when every row was accepted, or when `pos` rewinds to the verify's own start
    /// (a new sequence: the state is reset by the caller).
    pub(super) fn settle(&self, pos: usize) -> Result<()> {
        let st = &mut self.st.borrow_mut();
        self.settle_slot(st, 0, pos)?;
        self.settle_in(st, pos)
    }

    /// Whether it is known which of the rows fed so far count.
    pub(super) fn settled(&self) -> bool { !self.slot_open(0) && self.pending.get().is_none() && !self.kept.get().is_some_and(|k| k.open) }

    /// Every kept row counts: write them into the state.
    pub(super) fn settle_all(&self, st: &mut State) -> Result<()> {
        self.settle_slot(st, 0, usize::MAX)?;
        let Some(k) = self.kept.get() else { return Ok(()) };
        self.settle_in(st, k.base + k.rows)
    }

    /// The control words of a step of `m` rows from `pos` in slot 0: the rows, the slot, and for
    /// `gdn_step_keep` how many of the kept rows count, whether they go into the state, and
    /// whether the taps are still in the state's place. `verify`: some of the rows may be taken back.
    pub(super) fn feed(&self, st: &mut State, pos: usize, m: usize, verify: bool) -> Result<[u32; 8]> {
        self.settle_slot(st, 0, pos)?;
        self.grow_in(st, 0, pos + m)?;
        let mut ctl = [pos as u32, (pos + m) as u32, 0, 0, 0, 0, 1, 0];
        if !self.keeps(m) {
            self.settle_in(st, pos)?;
            return Ok(ctl);
        }
        self.lone_rows(st)?;
        let had = self.kept.get();
        let (base, count) = had.map_or((pos, 0), |k| (k.base, pos.saturating_sub(k.base).min(k.rows)));
        // eight kept rows cost a step less to take in than a write of the state does, many more do not
        let write = count >= 8 || count + m > kernels::step::KEPT_ROWS;
        if had.is_some_and(|k| k.open && count < k.rows) { self.vstats.borrow_mut().restores += 1; }
        ctl[4..7].copy_from_slice(&[count as u32, write as u32, had.is_none() as u32]);
        self.kept.set(Some(if write { Kept { base: pos, rows: m, open: verify } } else { Kept { base, rows: count + m, open: verify } }));
        Ok(ctl)
    }

    pub(super) fn settle_in(&self, st: &mut State, pos: usize) -> Result<()> {
        if let Some(k) = self.kept.take() {
            let count = pos.saturating_sub(k.base).min(k.rows);
            self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&[0, 0, 0, 0, count as u32, 0, 0, 0]))?;
            for l in 0..self.layers.len() {
                let (Some(s), Some(c), Some(kept)) = (&st.ssm[l], &st.conv[l], &st.kept[l]) else { continue };
                self.k("gdn_step_settle", &[(s, 0), (c, 0), (kept, 0), (&st.ctl, 0)], &[self.h_k as u32, self.h_v as u32], [self.h_v as u32, 1, 1], [1024, 1, 1])?;
            }
            return Ok(());
        }
        let Some((base, rows)) = self.pending.take() else { return Ok(()) };
        if pos <= base || pos >= base + rows {
            return Ok(());
        }
        let a = pos - base - 1;
        let snap = self.snap.borrow();
        let sn = snap.as_ref().context("a verify is pending but no snapshots exist")?;
        let (cb, _, _) = self.slot_bytes();
        // the taps are copied back, the state is run again over the accepted rows
        let mut tab: Vec<u64> = Vec::new();
        for (c, sc) in st.conv.iter().zip(&sn.conv) {
            if let (Some(c), Some(sc)) = (c, sc) {
                tab.extend([self.gpu.device_ptr(c), self.gpu.device_ptr(sc) + (a * cb) as u64, (cb / 4) as u64]);
            }
        }
        if tab.is_empty() {
            return Ok(());
        }
        let bytes: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.gpu.write_bytes(&mut st.copytab, 0, &bytes)?;
        self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&[0, a as u32 + 1, 0, 0]))?;
        self.k("copy_regions", &[(&st.copytab, 0)], &[], [blocks(cb / 4, 256).min(256), (tab.len() / 3) as u32, 1], [256, 1, 1])?;
        for l in 0..self.layers.len() {
            let (Some(s), Some(before), Some(b)) = (&st.ssm[l], &sn.ssm[l], &sn.rows[l]) else { continue };
            self.k("deltanet_fused_redo", &[(s, 0), (b, 0), (b, sn_at(rows, self.conv_ch)), (b, sn_at(rows, self.conv_ch + self.h_v)), (&st.ctl, 0), (before, 0)],
                   &[self.s_st as u32, self.h_k as u32, self.h_v as u32, self.conv_ch as u32, self.eps.to_bits()],
                   [(self.s_st / 16) as u32, self.h_v as u32, 1], [128, 1, 1])?;
        }
        let mut vs = self.vstats.borrow_mut();
        vs.restores += 1;
        Ok(())
    }

    pub fn verify_stats(&self) -> VerifyStats { *self.vstats.borrow() }

    /// The argmax after every input row: `tokens[i]` is fed at `base + i`, and the answer `i` is
    /// the greedy token that follows it. The recurrent state is left after the last row, and a
    /// snapshot of the earlier ones lets [`settle`](Self::settle) rewind it when only a prefix
    /// of the rows is committed (the next call's position says how many).
    pub fn verify_ids(&self, tokens: &[u32], base: usize) -> Result<Vec<u32>> {
        self.one_pass.set(true);
        let r = self.verify_rows(tokens, base);
        self.one_pass.set(false);
        r
    }

    /// The logits of the last verify's first `rows` rows, as bytes.
    pub fn verify_logits(&self, rows: usize) -> Result<Vec<u8>> {
        let snap = self.snap.borrow();
        let mut b = vec![0u8; 4 * rows * self.vocab];
        self.gpu.read_bytes(&snap.as_ref().context("no verify was run")?.logits, 0, &mut b)?;
        Ok(b)
    }

    fn verify_rows(&self, tokens: &[u32], base: usize) -> Result<Vec<u32>> {
        let m = tokens.len();
        ensure!(m >= 1, "verify_ids: no rows");
        if m == 1 {
            return Ok(vec![self.decode_id(tokens[0], base)?]);
        }
        ensure!(m <= self.most_rows() && m <= self.opts.chunk, "verify_ids: {m} rows, at most {}", self.most_rows());
        ensure!(base + m <= self.opts.context, "verify rows {base}..{} exceed the CUDA context of {}", base + m, self.opts.context);
        ensure!(tokens.iter().all(|&t| (t as usize) < self.vocab), "verify_ids: a token id is outside the vocabulary");
        self.finish_paused()?;
        self.follow_alone(base)?;
        self.follow_tip(base);
        self.ensure_snaps()?;
        let t0 = std::time::Instant::now();
        let out = {
            let st = &mut *self.st.borrow_mut();
            let p4: Vec<u32> = (0..m).flat_map(|i| { let p = (base + i) as u32; [p, p, p, 0] }).collect();
            self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&p4))?;
            let ctl = self.feed(st, base, m, true)?;
            self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&ctl))?;
            self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(tokens))?;
            self.verify_step(m, base, false, &|rec| self.verify_launch(st, (&st.ids, 0), m, base, (&st.ids, 0), rec))?;
            self.mtp_note_rows(base, m, Some(tokens));
            let mut b = vec![0u8; 4 * m];
            self.gpu.read_bytes(&st.ids, 0, &mut b)?;
            bytes_u32(&b)
        };
        self.note_verify(base, m, t0.elapsed().as_secs_f64());
        Ok(out)
    }

    /// The verify in `base..base + m` is the one to settle next.
    fn note_verify(&self, base: usize, m: usize, seconds: f64) {
        if !self.keeps(m) { self.pending.set(Some((base, m))); }
        let mut vs = self.vstats.borrow_mut();
        vs.steps += 1;
        vs.rows += m as u64;
        vs.seconds += seconds;
    }

    /// The launches of a verify of the `m` tokens at `ids`: the layers with their snapshots, the
    /// head and its argmax per row into `out`. Positions are in `st.mpos` and `st.ctl` already.
    fn verify_launch(&self, st: &State, ids: (&CuBuf, u64), m: usize, base: usize, out: (&CuBuf, u64), recorded: bool) -> Result<()> {
        let d = self.d;
        self.embed_ids(st, ids, m)?;
        let one = [Seg { rows: 0..m, slot: 0, base, ctl: (&st.ctl, 0) }];
        self.snap_on.set(true);
        self.keep_on.set(self.keeps(m));
        let r = self.run_layers(st, m, 0, recorded, &one, &mut |_| Ok(()));
        self.snap_on.set(false);
        self.keep_on.set(false);
        r?;
        if !recorded { self.mtp_store_hidden(st, base, m)?; }
        // the head reads its weights once for all rows
        let snap = self.snap.borrow();
        let logits = &snap.as_ref().context("no verify buffers")?.logits;
        self.rmsnorm(&st.x, 0, &self.output_norm, &st.h, 0, m)?;
        if let (true, Some(mt)) = (recorded, &self.mtp) {
            self.k("replay_store_rows", &[(&st.h, 0), (&mt.hist, 0), (&st.mpos, 0)], &[d as u32, m as u32], [blocks(m * d, 256), 1, 1], [256, 1, 1])?;
        }
        match (&self.head, &self.embd) {
            (Some(h), _) => self.mm(st, (&st.h, 0), h, logits, m, false)?,
            (None, Embd::F16(w)) => {
                for r0 in (0..m).step_by(8) {
                    let n = (m - r0).min(8);
                    self.k("gemv_m_f16", &[(&st.h, (r0 * d * 4) as u64), (w, 0), (logits, (r0 * self.vocab * 4) as u64)],
                           &[d as u32, self.vocab as u32, n as u32], [blocks(self.vocab, 8), 1, 1], [256, 1, 1])?;
                }
            }
            (None, Embd::Q4K(_)) => bail!("a tied LM head over a Q4_K token table is not implemented"),
        }
        self.k("spec_argmax_rows", &[(logits, 0), out], &[self.vocab as u32, self.vocab as u32], [m as u32, 1, 1], [1024, 1, 1])
    }
}

// ======================================================================== NextN draft block
//
// The checkpoint's `blk.{n}.nextn.*` block is one more gated-attention layer with a dense FFN,
// fed `eh_proj([rmsnorm(embed(token)) * enorm | rmsnorm(h_prev) * hnorm])`, where `token` is the
// token being fed at position `p` and `h_prev` the target's hidden of position `p - 1` after its
// output norm; along a chain, the block's own hidden after the head norm stands in for it.
// Its head (shared head norm, then the trunk's LM head) predicts the token the target will pick
// after `token`, which is what a verify row `[cur, draft]` checks.
//
// The block keeps its own KV cache, and the hidden of every fed position is kept in `hist`
// (row `p + 1` holds position `p`, row 0 is zeros), so the draft cache is brought up to date
// lazily (`mtp_sync`): positions below `synced` hold valid draft keys and values. A position
// that is re-fed (a rejected row) rewrites its `hist` row and token before anything reads it.

pub(super) struct Mtp {
    attn_norm: CuBuf,
    post_norm: CuBuf,
    q_norm: CuBuf,
    k_norm: CuBuf,
    wqkv: Lin,
    wo: Lin,
    gate_up: Lin,
    down: Lin,
    eh: Lin,
    enorm: CuBuf,
    hnorm: CuBuf,
    head_norm: CuBuf,
    kc: CuBuf,
    vc: CuBuf,
    pub hist: CuBuf,
    tab: RefCell<CuBuf>,
    /// `OJAS_MTP_TRACE=1`: the four best tokens of every draft pass of a step, printed with the
    /// target's answers when the step ends
    trace: Option<RefCell<Vec<Vec<(usize, f32)>>>>,
    /// tokens the draft head covers, and the decayed share of the text beyond them
    short: usize,
    wide: std::cell::Cell<f64>,
    pub(super) synced: std::cell::Cell<usize>,
    toks: RefCell<Vec<u32>>,
    /// false once a row without a known token id was fed (embedding prompts)
    ok: std::cell::Cell<bool>,
    stats: RefCell<MtpStats>,
    /// fixed number of drafts per step; None = `pace` picks it before every step
    depth: std::cell::Cell<Option<usize>>,
    pace: RefCell<Pace>,
}

/// Draft counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct MtpStats {
    pub steps: u64,
    pub accepted: u64,
    pub draft_seconds: f64,
    pub sync_seconds: f64,
    pub sync_rows: u64,
    /// per draft position: how often it was reached with every earlier draft accepted, and how
    /// often it was then right
    pub reached: [u64; 16],
    pub right: [u64; 16],
}

/// Whether a decoder whose file carries a NextN block drafts with it when `OJAS_MTP` is not set.
const MTP_DEFAULT: bool = true;

/// Device memory that has to stay free for the block to be loaded without being asked for.
pub(super) const MTP_LEAVE_FREE: usize = 1536 << 20;

/// A fixed number of drafts per step (`OJAS_MTP_DRAFT=n`); unset or 0 lets [`Pace`] choose.
fn mtp_depth() -> Option<usize> {
    std::env::var("OJAS_MTP_DRAFT").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).map(|n| n.min(max_rows() - 1))
}

/// Decides, draft by draft, how far a chain goes: a further token is worth its time when the
/// chance that the whole chain up to it is right, per second it costs, beats the tokens per
/// second the run makes. The chances are the drafter's own, corrected by how often drafts of
/// about that confidence were right; the costs are measured. The choice changes speed only,
/// never what is committed.
#[derive(Clone, Debug, Default)]
struct Pace {
    /// decayed drafts reached and right, per source: the drafter by tenths of its confidence
    /// (from 0.99 up apart), lookups by the length of the match
    seen: [[f64; Self::BINS]; 2],
    right: [[f64; Self::BINS]; 2],
    /// decayed count and sum of the drafter's corrected chances
    typical: [f64; 2],
    /// decayed sums of the verify samples: weight, rows, rows^2, seconds, rows * seconds
    fit: [f64; 5],
    /// decayed further drafts and seconds spent on them
    drafts: [f64; 2],
    /// decayed tokens committed and seconds of whole steps
    made: [f64; 2],
}

/// Where a drafted token comes from, with what its chance is judged by.
#[derive(Clone, Copy, Debug)]
enum Source { Block(f64), Lookup(usize) }

impl Pace {
    const KEEP: f64 = 0.97;
    const BINS: usize = 11;
    /// A bin's own record counts against this many samples of what is assumed of it.
    const PRIOR: f64 = 6.0;

    fn bin(s: Source) -> (usize, usize, f64) {
        match s {
            // a draft block is right about as often as it says only when it is all but certain;
            // below that it claims about a quarter too much
            Source::Block(p) if p >= 0.99 => (0, Self::BINS - 1, 0.99),
            Source::Block(p) => (0, (p * 10.0) as usize, 0.8 * p),
            Source::Lookup(len) => (1, len.min(Self::BINS - 1), 1.0 - 1.5 / len.max(2) as f64),
        }
    }

    /// The chance that a draft is right once all before it are.
    fn chance(&self, s: Source) -> f64 {
        let (k, b, assumed) = Self::bin(s);
        (self.right[k][b] + Self::PRIOR * assumed) / (self.seen[k][b] + Self::PRIOR)
    }

    /// A step: its drafts, how many were right, the drafting passes after the first and their
    /// seconds, the seconds of the verify and of the whole step.
    fn note(&mut self, drafts: &[Source], right: usize, further: (usize, f64), verify_s: f64, step_s: f64) {
        for v in self.typical.iter_mut().chain(&mut self.fit).chain(&mut self.drafts).chain(&mut self.made) { *v *= Self::KEEP; }
        for (j, &d) in drafts.iter().enumerate().take(right + 1) {
            let (k, b, _) = Self::bin(d);
            for v in [&mut self.seen[k][b], &mut self.right[k][b]] { *v *= 0.99; }
            self.seen[k][b] += 1.0;
            self.right[k][b] += (j < right) as u32 as f64;
            if k == 0 { self.typical[0] += 1.0; self.typical[1] += (j < right) as u32 as f64; }
        }
        self.drafts[0] += further.0 as f64;
        self.drafts[1] += further.1;
        self.made[0] += (right + 1) as f64;
        self.made[1] += step_s;
        let m = (drafts.len() + 1) as f64;
        for (s, v) in self.fit.iter_mut().zip([1.0, m, m * m, verify_s, m * verify_s]) { *s += v; }
    }

    /// `(fixed, per row)` seconds of a verify.
    fn verify_line(&self) -> (f64, f64) {
        let [w, m, mm, t, mt] = self.fit;
        let (mean_m, mean_t) = (m / w, t / w);
        let var = mm / w - mean_m * mean_m;
        // samples of one width only say nothing about the slope: assume a small one
        let b = if var > 0.05 { ((mt / w - mean_m * mean_t) / var).max(0.0) } else { 0.03 * mean_t };
        ((mean_t - b * mean_m).max(0.0), b)
    }

    /// The tokens a further draft pass and a further verify row have to bring to pay for
    /// themselves.
    fn prices(&self) -> (f64, f64) {
        if self.fit[0] < 2.0 { return (0.07, 0.07); }
        let rate = self.made[0] / self.made[1];
        let draft = if self.drafts[0] > 0.5 { self.drafts[1] / self.drafts[0] } else { 0.03 * self.verify_line().0 };
        (rate * draft, rate * self.verify_line().1)
    }

    /// What the drafter's next guess is likely to be worth before it is made.
    fn typical(&self) -> f64 { (self.typical[1] + 0.8 * Self::PRIOR) / (self.typical[0] + Self::PRIOR) }
}

/// The token that followed the longest earlier occurrence of the last tokens of `text`, the
/// latest among equals, and the length of the match (3 to 16 tokens). A match that went on in
/// different ways, like the number of a list's next line, counts as one of 3.
fn look_up(text: &[u32]) -> Option<(u32, usize)> {
    let (n, last) = (text.len(), *text.last()?);
    let (mut best, mut split) = ((0, 2), false);
    for i in (0..n - 1).rev().filter(|&i| text[i] == last) {
        let len = (1..=i.min(15)).take_while(|&k| text[i - k] == text[n - 1 - k]).count() + 1;
        if len > best.1 { (best, split) = ((i + 1, len), false); } else if len == best.1 && len > 2 { split |= text[i + 1] != text[best.0]; }
    }
    (best.1 > 2).then(|| (text[best.0], if split { 3 } else { best.1 }))
}

#[cfg(test)]
mod pace_tests {
    use super::{look_up, Pace, Source};

    /// The drafts a chain gets when every guess has confidence `p`.
    fn length(pace: &Pace, p: f64) -> usize {
        let (mut all, mut n) = (1.0, 0);
        let (draft, row) = pace.prices();
        while n < 7 && all * pace.typical() > draft + row {
            all *= pace.chance(Source::Block(p));
            if all < row { break; }
            n += 1;
        }
        n
    }

    /// A verify that hardly grows with its rows is worth a long chain when drafts are right,
    /// and a short one when they are not.
    #[test]
    fn chain_length_follows_the_acceptance_rate() {
        let run = |right: usize, p: f64| {
            let mut pace = Pace::default();
            for i in 0..60 {
                let n = if i % 2 == 0 { 3 } else { 5 };
                let (d, v) = (0.0025 * n as f64, 0.068 + 0.002 * (n + 1) as f64);
                pace.note(&vec![Source::Block(p); n], right.min(n), (n, d), v, d + v);
            }
            length(&pace, p)
        };
        assert_eq!(run(7, 0.995), 7);
        assert_eq!(run(7, 0.8), 7);
        assert!(run(0, 0.5) <= 1);
        assert!(run(1, 0.5) <= 3);
    }

    /// When every row costs a full step, a half-right chain is kept to one draft.
    #[test]
    fn costly_rows_shorten_the_chain() {
        let mut pace = Pace::default();
        for i in 0..60 {
            let n = 1 + i % 3;
            let (d, v) = (0.0025 * n as f64, 0.030 * (n + 1) as f64);
            pace.note(&vec![Source::Block(0.5); n], if i % 2 == 0 { n } else { 0 }, (n, d), v, d + v);
        }
        assert!(length(&pace, 0.5) <= 1);
    }

    #[test]
    fn the_verify_line_is_recovered() {
        let mut pace = Pace::default();
        for n in [1usize, 3, 7, 5] {
            let v = 0.05 + 0.004 * (n + 1) as f64;
            pace.note(&vec![Source::Block(0.8); n], 1, (n, 0.001), v, v + 0.001);
        }
        let (a, b) = pace.verify_line();
        assert!((a - 0.05).abs() < 1e-6 && (b - 0.004).abs() < 1e-6, "{a} {b}");
    }

    /// An overconfident drafter is believed less after its misses.
    #[test]
    fn confidence_is_corrected_by_the_record() {
        let mut pace = Pace::default();
        for _ in 0..40 { pace.note(&[Source::Block(0.95)], 0, (0, 0.0), 0.03, 0.03); }
        assert!(pace.chance(Source::Block(0.95)) < 0.3);
        assert!(pace.chance(Source::Block(0.55)) > 0.4);
    }

    #[test]
    fn a_lookup_takes_the_longest_and_latest_match() {
        assert_eq!(look_up(&[1, 2, 3, 9, 5, 1, 2, 3]), Some((9, 3)));
        assert_eq!(look_up(&[7, 1, 2, 3, 4, 1, 2, 3, 5, 7, 1, 2, 3]), Some((4, 4)));
        assert_eq!(look_up(&[1, 2, 3, 4, 6, 1, 2, 3, 5, 1, 2, 3]), Some((5, 3)));
        assert_eq!(look_up(&[2, 3, 9, 2, 3]), None);
        assert_eq!(look_up(&[4]), None);
        // the lines of a list: their text is sure, their numbers are not
        let list: Vec<u32> = (0..4).flat_map(|i| [50 + i].into_iter().chain(1..=20)).collect();
        assert_eq!(look_up(&list), Some((53, 3)));
        assert_eq!(look_up(&list[..70]), Some((7, 6)));
    }
}

/// The draft head covers only the first tokens of the vocabulary while the share of the text
/// beyond them (decayed) is below this: a token outside costs the rest of its chain.
const WIDE_MOST: f64 = 0.04;

/// Tokens the draft head covers (`OJAS_MTP_HEAD`, 0 = all). Merge-ordered vocabularies put the
/// common tokens first.
fn mtp_short(vocab: usize) -> usize {
    head_tokens().unwrap_or(65536).min(vocab)
}

/// Tokens a draft's head covers by `OJAS_MTP_HEAD` (0: all), if set.
fn head_tokens() -> Option<usize> {
    std::env::var("OJAS_MTP_HEAD").ok().and_then(|v| v.parse().ok()).map(|n| if n == 0 { usize::MAX } else { n })
}

/// What a drafted step did: its drafts and their sources, the target's token after every row, and
/// the seconds of the draft passes after the first (with their number), the verify and the whole.
struct Drafted { drafts: Vec<u32>, from: Vec<Source>, answers: Vec<u32>, further: (usize, f64), verify_s: f64, step_s: f64 }

/// Where the rows of a draft pass have their token ids, positions (four words a row) and
/// `[base, total]` on the device.
struct RowsAt<'a> { ids: (&'a CuBuf, u64), mpos: (&'a CuBuf, u64), ctl: (&'a CuBuf, u64) }

/// The words of a drafted step on the device: the tokens committed since the last draft, the
/// current one and the drafts as they are made; the target's answers; `[base, total]` and
/// positions of every draft pass.
mod tab {
    use super::CATCH_UP;
    /// the token the chain starts from: the rows it takes along lie before it, its drafts after
    pub const CUR: usize = CATCH_UP - 1;
    pub const OUT: usize = CATCH_UP + 16;
    /// the drafter's confidence in each draft, f32
    pub const CONF: usize = OUT + 16;
    pub const CTL: usize = CONF + 16;
    const POS: usize = CTL + 4 * 16;
    pub const WORDS: usize = POS + 4 * (CATCH_UP + 16);
    /// Pass 0 has up to `CATCH_UP` rows, the others one.
    pub fn pos_of(pass: usize) -> usize { if pass == 0 { POS } else { POS + 4 * (CATCH_UP + pass) } }
}

fn bytes_u32(b: &[u8]) -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// Rows the draft pass takes along with the token it drafts from; a longer backlog (a prompt) is
/// brought in by [`CudaSsm::mtp_sync`] first.
const CATCH_UP: usize = 32;

impl Mtp {
    /// Its matrices.
    pub(super) fn weights(&self) -> [&Lin; 5] { [&self.wqkv, &self.wo, &self.gate_up, &self.down, &self.eh] }

    /// The block `blk.{n_layers}.*` when the file carries it (`nextn_predict_layers >= 1`).
    pub(super) fn load(gpu: &CudaGpu, g: &mut Gguf, n_layers: usize, context: usize, d: usize, vocab: usize,
                       key_row: usize) -> Result<Option<Mtp>> {
        let p = |s: &str| format!("blk.{n_layers}.{s}");
        if !g.tensors.contains_key(&p("nextn.eh_proj.weight")) {
            return Ok(None);
        }
        let f32buf = |g: &mut Gguf, n: &str| -> Result<CuBuf> { gpu.upload_bytes(&f32_bytes(&read_f32_tensor(g, n)?)) };
        let kvb = context * key_row;
        let hist = gpu.alloc_bytes((context + 1) * d * 4)?;
        gpu.zero_bytes(&hist, 0, (context + 1) * d * 4)?;
        Ok(Some(Mtp {
            attn_norm: f32buf(g, &p("attn_norm.weight"))?,
            post_norm: f32buf(g, &p("post_attention_norm.weight"))?,
            q_norm: f32buf(g, &p("attn_q_norm.weight"))?,
            k_norm: f32buf(g, &p("attn_k_norm.weight"))?,
            wqkv: Lin::load_planar(gpu, g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")], None)?,
            wo: Lin::load_planar(gpu, g, &[p("attn_output.weight")], None)?,
            gate_up: Lin::load_planar(gpu, g, &[p("ffn_gate.weight"), p("ffn_up.weight")], None)?,
            down: Lin::load_planar(gpu, g, &[p("ffn_down.weight")], None)?,
            eh: Lin::load_planar(gpu, g, &[p("nextn.eh_proj.weight")], None)?,
            enorm: f32buf(g, &p("nextn.enorm.weight"))?,
            hnorm: f32buf(g, &p("nextn.hnorm.weight"))?,
            head_norm: f32buf(g, &p("nextn.shared_head_norm.weight"))?,
            kc: gpu.alloc_bytes(kvb)?,
            vc: gpu.alloc_bytes(kvb)?,
            hist,
            tab: RefCell::new(gpu.alloc_bytes(4 * tab::WORDS)?),
            trace: std::env::var("OJAS_MTP_TRACE").is_ok_and(|v| v != "0").then(RefCell::default),
            short: mtp_short(vocab),
            wide: std::cell::Cell::new(0.0),
            synced: std::cell::Cell::new(0),
            toks: RefCell::new(vec![0; context]),
            ok: std::cell::Cell::new(true),
            stats: RefCell::new(MtpStats::default()),
            depth: std::cell::Cell::new(mtp_depth()),
            pace: RefCell::new(Pace::default()),
        }))
    }
}

impl CudaSsm {
    /// The file's NextN block: `OJAS_MTP=1` insists on it, `0` leaves it out. Otherwise, where it
    /// is on by default, a single-sequence decoder takes it if the card has the room.
    pub(super) fn load_mtp(&self, g: &mut Gguf, n_layers: usize) -> Result<Option<Mtp>> {
        if !self.opts.draft_block { return Ok(None); }
        let asked = std::env::var("OJAS_MTP").ok().map(|v| v != "0");
        if !asked.unwrap_or(MTP_DEFAULT && self.opts.slots == 1 && self.opts.gemm != GemmMode::Exact) { return Ok(None); }
        let o = &self.opts;
        let block = Mtp::load(&self.gpu, g, n_layers, o.context, self.d, self.vocab, self.key_row())
            .and_then(|b| { if b.is_some() { self.ensure_snaps()?; } self.gpu.sync()?; Ok(b) });
        if asked == Some(true) { return block; }
        let why = match block {
            Ok(None) => return Ok(None),
            Ok(Some(b)) => match self.gpu.mem_info() {
                Ok((free, _)) if free >= MTP_LEAVE_FREE => return Ok(Some(b)),
                Ok((free, _)) => format!("{} MiB would stay free", free >> 20),
                Err(e) => format!("{e:#}"),
            },
            Err(e) => format!("{e:#}"),
        };
        *self.snap.borrow_mut() = None;
        tracing::info!(target: "cuda:qwen35", "no draft block: {why} (OJAS_MTP=1 loads it regardless)");
        Ok(None)
    }

    pub fn mtp_stats(&self) -> MtpStats { if let Some(s) = self.dflash_stats() { return s; } self.mtp.as_ref().map(|m| *m.stats.borrow()).unwrap_or_default() }

    /// Record what the trunk just fed: the tokens at `base..` (None = rows without ids) and, from
    /// `st.x`, their hidden rows after the output norm. Call right after the layers ran.
    pub(super) fn mtp_capture(&self, st: &State, base: usize, m: usize, ids: Option<&[u32]>) -> Result<()> {
        self.mtp_note_rows(base, m, ids);
        self.follow_tip(base + m);
        self.dflash_catch_up(st, base + m, crate::pq::GEMV_ROWS)?;
        self.mtp_store_hidden(st, base, m)
    }

    fn mtp_note_rows(&self, base: usize, m: usize, ids: Option<&[u32]>) {
        self.dflash_note(base, m, ids);
        let Some(mt) = &self.mtp else { return };
        if base == 0 {
            mt.synced.set(0);
            mt.ok.set(true);
        }
        // rows fed again invalidate the draft keys computed from them
        mt.synced.set(mt.synced.get().min(base));
        match ids {
            Some(ids) => mt.toks.borrow_mut()[base..base + m].copy_from_slice(ids),
            None => mt.ok.set(false),
        }
    }

    fn mtp_store_hidden(&self, st: &State, base: usize, m: usize) -> Result<()> {
        let Some(mt) = &self.mtp else { return Ok(()) };
        self.rmsnorm(&st.x, 0, &self.output_norm, &mt.hist, ((base + 1) * self.d * 4) as u64, m)
    }

    /// The draft block over `m` rows at positions `base..`, their tokens and positions at `at`,
    /// the previous hiddens in `hist` rows `base..base + m`. Leaves the block's output in `st.x`;
    /// with `out`, the argmax of its head over the last row and its probability land there.
    ///
    /// `recorded`: the number of the chain's pass, for replay at any position; the passes after the
    /// first then take the hidden before theirs from `st.h`, where the last pass left it.
    #[allow(clippy::too_many_arguments)]
    fn mtp_block(&self, mt: &Mtp, st: &State, m: usize, base: usize, at: &RowsAt, out: Option<[(&CuBuf, u64); 2]>, recorded: Option<usize>) -> Result<()> {
        let (d, mu) = (self.d, m as u32);
        self.read_ahead(&mt.eh, Gap::Head, m)?;
        self.embed_ids(st, at.ids, m)?;
        // the two halves and the rows of both lie in `comb`, which nothing holds between layers
        let (en, hn) = ((2 * m * d * 4) as u64, (3 * m * d * 4) as u64);
        ensure!(4 * m * d * 4 <= st.comb.len(), "{m} rows of the draft block's input in room for {}", st.comb.len() / (16 * d));
        self.rmsnorm(&st.x, 0, &mt.enorm, &st.comb, en, m)?;
        match recorded {
            None => self.rmsnorm(&mt.hist, (base * d * 4) as u64, &mt.hnorm, &st.comb, hn, m)?,
            Some(0) => {
                self.k("replay_load_rows", &[(&mt.hist, 0), (&st.x, 0), at.mpos], &[d as u32, mu], [blocks(m * d, 256), 1, 1], [256, 1, 1])?;
                self.rmsnorm(&st.x, 0, &mt.hnorm, &st.comb, hn, m)?;
            }
            Some(_) => self.rmsnorm(&st.h, 0, &mt.hnorm, &st.comb, hn, m)?,
        }
        self.k("spec_cat2", &[(&st.comb, en), (&st.comb, hn), (&st.comb, 0)], &[d as u32, mu], [blocks(m * 2 * d, 256).min(4096), 1, 1], [256, 1, 1])?;
        match &mt.eh.w {
            // twice the width `act` has for a chunk
            Repr::Pq(g) => crate::pq::matmul(g, (&st.comb, 0), &st.act_ffn, (&st.x, 0), m, mt.eh.n, false, self.prec(g, m),
                &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block))?,
            _ => self.mm(st, (&st.comb, 0), &mt.eh, &st.x, m, false)?,
        }
        // the gated-attention layer
        let qdim = self.n_head * self.hd;
        let kvdim = self.n_kv * self.hd;
        self.norm_mm(st, &mt.attn_norm, &mt.wqkv, &st.comb, m)?;
        self.read_ahead(&mt.wo, Gap::Attention, m)?;
        let (qf, kin, vin) = if m == 1 {
            ((&st.comb, 0u64), (&st.comb, 4 * (2 * qdim) as u64), (&st.comb, 4 * (2 * qdim + kvdim) as u64))
        } else {
            let tot = m * mt.wqkv.n;
            self.k("q35_unpack4", &[(&st.comb, 0), (&st.comb, st.at.qfull), (&st.comb, st.at.kb), (&st.comb, st.at.vb), (&st.comb, st.at.vb)],
                   &[(2 * qdim) as u32, kvdim as u32, kvdim as u32, 0, mu], [blocks(tot, 256), 1, 1], [256, 1, 1])?;
            ((&st.comb, st.at.qfull), (&st.comb, st.at.kb), (&st.comb, st.at.vb))
        };
        let [s0, s1, s2, s3] = self.mrope_sections;
        let warps = m * (self.n_head + 2 * self.n_kv);
        self.k(self.prep_kernel(),
               &[qf, kin, vin, (&mt.q_norm, 0), (&mt.k_norm, 0), at.mpos,
                 (&st.comb, st.at.q), (&mt.kc, 0), (&mt.vc, 0), at.ctl],
               &[self.hd as u32, self.n_head as u32, self.n_kv as u32, self.n_rot as u32, m as u32,
                 s0, s1, s2, s3, 0, self.rope_base.to_bits(), self.eps.to_bits()],
               [blocks(warps, 4), 1, 1], [128, 1, 1])?;
        let seg = Seg { rows: 0..m, slot: 0, base, ctl: at.ctl };
        self.attention(st, &mt.kc, &mt.vc, &seg, recorded.is_some())?;
        self.gate_mm(st, qf, &mt.wo, m)?;
        // the dense FFN
        self.norm_mm(st, &mt.post_norm, &mt.gate_up, &st.comb, m)?;
        self.swiglu_mm(st, &mt.down, m)?;
        if let Some([id, conf]) = out {
            if let Some(h) = &self.head { self.read_ahead(h, Gap::Head, 1)?; }
            self.rmsnorm(&st.x, ((m - 1) * d * 4) as u64, &mt.head_norm, &st.h, 0, 1)?;
            let n = self.draft_logits(mt, st)?;
            self.k("spec_argmax_p", &[(&st.logits, 0), id, conf], &[n as u32], [1, 1, 1], [1024, 1, 1])?;
        }
        Ok(())
    }

    /// The head over `st.h` for a draft, and how many tokens it covers: the first
    /// [`Mtp::short`] of the vocabulary while the text stays inside them.
    fn draft_logits(&self, mt: &Mtp, st: &State) -> Result<usize> {
        if let (true, Some(Lin { w: Repr::Pq(g), .. })) = (mt.wide.get() < WIDE_MOST, &self.head) {
            if g.len() == 1 && mt.short < self.vocab {
                let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
                self.k("pq_quant2", &[(&st.h, 0), (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)], &[self.d as u32], [blocks(self.d / 32, 256), 1, 1], [256, 1, 1])?;
                crate::pq::matmul_first_rows(&g[0], &st.act, (&st.logits, 0), mt.short, &launch)?;
                return Ok(mt.short);
            }
        }
        self.head_logits(st)?;
        Ok(self.vocab)
    }

    /// Bring the draft cache up to date for every position below `upto`.
    fn mtp_sync(&self, mt: &Mtp, upto: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut done = 0u64;
        while mt.synced.get() < upto {
            let s = mt.synced.get();
            let m = (upto - s).min(self.opts.chunk);
            {
                let st = &mut *self.st.borrow_mut();
                let ids = mt.toks.borrow()[s..s + m].to_vec();
                let p4: Vec<u32> = (s..s + m).flat_map(|p| [p as u32, p as u32, p as u32, 0]).collect();
                self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(&ids))?;
                self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&p4))?;
                self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&[s as u32, (s + m) as u32, 0, 0]))?;
                self.mtp_block(mt, st, m, s, &RowsAt { ids: (&st.ids, 0), mpos: (&st.mpos, 0), ctl: (&st.ctl, 0) }, None, None)?;
            }
            mt.synced.set(s + m);
            done += m as u64;
        }
        if done > 0 {
            self.gpu.sync()?;
            let mut s = mt.stats.borrow_mut();
            s.sync_seconds += t0.elapsed().as_secs_f64();
            s.sync_rows += done;
        }
        Ok(())
    }

    /// A chain of drafts after `cur` at `pos` and the verify of `[cur, drafts..]`. A pass takes
    /// its token from where the one before it left it on the device; the host reads each one's
    /// token and confidence to decide on the next. With `fixed` the chain has exactly that many;
    /// otherwise [`Pace`] ends it, at most at `most`, and tokens looked up in the text so far may
    /// follow the block's.
    ///
    /// The first pass also takes the rows committed since the last draft, so its keys and
    /// hiddens are the target's; each further one feeds the block its own output.
    fn draft_and_verify(&self, mt: &Mtp, cur: u32, pos: usize, fixed: Option<usize>, most: usize) -> Result<Drafted> {
        if pos + 1 - mt.synced.get().min(pos) > CATCH_UP.min(self.opts.chunk) { self.mtp_sync(mt, pos)?; }
        let t0 = std::time::Instant::now();
        mt.toks.borrow_mut()[pos] = cur;
        let most = fixed.map_or(most, |n| n.min(most));
        let first = mt.synced.get().min(pos);
        let cur_at = pos - first;
        let pass = |j: usize| if j == 0 { (first, cur_at + 1) } else { (pos + j, 1) };
        let mut tab = vec![0u32; tab::WORDS];
        tab[tab::CUR - cur_at..=tab::CUR].copy_from_slice(&mt.toks.borrow()[first..=pos]);
        for j in 0..most {
            let (base, rows) = pass(j);
            tab[tab::CTL + 4 * j..][..2].copy_from_slice(&[base as u32, (base + rows) as u32]);
            for i in 0..rows {
                let p = (base + i) as u32;
                tab[tab::pos_of(j) + 4 * i..][..3].copy_from_slice(&[p, p, p]);
            }
        }
        let st = &mut *self.st.borrow_mut();
        self.gpu.write_bytes(&mut mt.tab.borrow_mut(), 0, &u32s_bytes(&tab))?;
        let p4: Vec<u32> = (pos..=pos + most).flat_map(|p| [p as u32, p as u32, p as u32, 0]).collect();
        self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&p4))?;
        let (mut drafts, mut from, passes, first_s) = self.draft_chain(mt, st, pos, cur_at, &pass, fixed, most)?;
        let draft_s = t0.elapsed().as_secs_f64();
        if fixed.is_none() { self.follow_text(mt, pos, most, &mut drafts, &mut from); }
        let m = drafts.len() + 1;
        self.gpu.write_bytes(&mut mt.tab.borrow_mut(), 4 * (tab::CUR + 1), &u32s_bytes(&drafts))?;
        let ctl = self.feed(st, pos, m, true)?;
        self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&ctl))?;
        let dev = mt.tab.borrow();
        self.verify_step(m, pos, true, &|rec| self.verify_launch(st, (&dev, 4 * tab::CUR as u64), m, pos, (&dev, 4 * tab::OUT as u64), rec))?;
        let mut b = vec![0u8; 4 * m];
        self.gpu.read_bytes(&dev, 4 * tab::OUT, &mut b)?;
        let step_s = t0.elapsed().as_secs_f64();
        mt.stats.borrow_mut().draft_seconds += draft_s;
        let mut rows = vec![cur];
        rows.extend(&drafts);
        self.mtp_note_rows(pos, m, Some(&rows));
        self.note_verify(pos, m, step_s - draft_s);
        Ok(Drafted { drafts, from, answers: bytes_u32(&b), further: (passes - 1, draft_s - first_s), verify_s: step_s - draft_s, step_s })
    }

    /// The draft passes of a step: the tokens, where each is from, how many passes ran (the last
    /// one's token may be left out) and the seconds of the first.
    #[allow(clippy::too_many_arguments)]
    fn draft_chain(&self, mt: &Mtp, st: &State, pos: usize, cur_at: usize, pass: &dyn Fn(usize) -> (usize, usize),
                   fixed: Option<usize>, most: usize) -> Result<(Vec<u32>, Vec<Source>, usize, f64)> {
        let (t0, d) = (std::time::Instant::now(), self.d);
        let dev = mt.tab.borrow();
        let word = |w: usize| (&*dev, 4 * w as u64);
        let (draft_price, row_price) = mt.pace.borrow().prices();
        let (mut drafts, mut from, mut all, mut passes, mut first_s) = (Vec::new(), Vec::new(), 1.0, 0, 0.0);
        for j in 0..most {
            let (base, rows) = pass(j);
            if j > 0 && !self.recording() {
                // the block's hidden, which its head left in `h`, stands in for the target's of
                // this position; the verify overwrites it with the real one
                self.k("spec_copy_f32", &[(&mt.hist, ((pos + j) * d * 4) as u64), (&st.h, 0)], &[d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
            }
            let at = RowsAt { ids: word(if j == 0 { tab::CUR - cur_at } else { tab::CUR + j }), mpos: word(tab::pos_of(j)), ctl: word(tab::CTL + 4 * j) };
            let out = [word(tab::CUR + 1 + j), word(tab::CONF)];
            let short = mt.wide.get() < WIDE_MOST;
            self.step(Step::Draft { rows, j, short }, &|rec| self.mtp_block(mt, st, rows, base, &at, Some(out), rec.then_some(j)))?;
            // the token and its confidence, in one read of the words between them
            let mut b = vec![0u8; 4 * (tab::CONF - tab::CUR - j)];
            self.gpu.read_bytes(&dev, 4 * (tab::CUR + 1 + j), &mut b)?;
            let words = bytes_u32(&b);
            let (token, conf) = (words[0], f32::from_bits(words[words.len() - 1]) as f64);
            if let Some(t) = &mt.trace { t.borrow_mut().push(self.top_drafts(mt, st)?); }
            passes = j + 1;
            if j == 0 { first_s = t0.elapsed().as_secs_f64(); }
            let source = Source::Block(conf);
            let pace = mt.pace.borrow();
            all *= pace.chance(source);
            // one draft always goes along; a further one only when it pays for its row
            if fixed.is_none() && j > 0 && all < row_price { break; }
            drafts.push(token);
            from.push(source);
            if fixed.is_none() && all * pace.typical() < draft_price + row_price { break; }
        }
        Ok((drafts, from, passes, first_s))
    }

    /// The drafter's four best tokens with their probabilities, from the logits of its last pass.
    fn top_drafts(&self, mt: &Mtp, st: &State) -> Result<Vec<(usize, f32)>> {
        let mut b = vec![0u8; 4 * mt.short];
        self.gpu.read_bytes(&st.logits, 0, &mut b)?;
        let l = bytes_f32(&b);
        let mx = l.iter().fold(f32::MIN, |a, &v| a.max(v));
        let sum: f32 = l.iter().map(|v| (v - mx).exp()).sum();
        let mut by: Vec<usize> = (0..l.len()).collect();
        by.select_nth_unstable_by(4, |&a, &b| l[b].total_cmp(&l[a]));
        by.truncate(4);
        by.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        Ok(by.into_iter().map(|i| (i, (l[i] - mx).exp() / sum)).collect())
    }

    /// Extend a chain with what followed the same tokens earlier in the text, as far as the
    /// verify rows pay for themselves.
    fn follow_text(&self, mt: &Mtp, pos: usize, most: usize, drafts: &mut Vec<u32>, from: &mut Vec<Source>) {
        let pace = mt.pace.borrow();
        let row_price = pace.prices().1;
        let mut all: f64 = from.iter().map(|&s| pace.chance(s)).product();
        let mut text = mt.toks.borrow()[..=pos].to_vec();
        text.extend(&*drafts);
        while drafts.len() < most {
            let Some((t, len)) = look_up(&text) else { return };
            all *= pace.chance(Source::Lookup(len));
            if all < row_price { return; }
            drafts.push(t);
            from.push(Source::Lookup(len));
            text.push(t);
        }
    }

    pub fn has_mtp_block(&self) -> bool { self.has_dflash() || self.mtp.as_ref().is_some_and(|m| m.ok.get()) }

    /// Drafts per step from here on, at most the verify width less one; 0 = chosen by measurement.
    pub fn set_mtp_depth(&self, n: usize) {
        self.set_dflash_depth(n);
        if let Some(mt) = &self.mtp { mt.depth.set((n > 0).then(|| n.min(max_rows() - 1))); }
    }

    /// One self-speculative step from `cur` at `pos`: draft a chain with the NextN block, verify
    /// `[cur, drafts..]` in one pass, commit the longest right prefix and the target's own token
    /// after it.
    pub fn mtp_step(&self, cur: u32, pos: usize) -> Result<Vec<u32>> {
        ensure!(pos + 2 <= self.opts.context, "mtp_step: position {pos} leaves no room for two rows");
        ensure!((cur as usize) < self.vocab, "mtp_step: token outside the vocabulary");
        if let Some(df) = &self.dflash {
            self.one_pass.set(true);
            let r = self.dflash_step(df, cur, pos);
            self.one_pass.set(false);
            return r;
        }
        let mt = self.mtp.as_ref().context("no NextN block loaded")?;
        let most = (max_rows() - 1).min(self.opts.context - pos - 1).min(self.opts.chunk - 1).max(1);
        let caught_up = pos + 1 - mt.synced.get().min(pos) <= CATCH_UP;
        self.one_pass.set(true);
        let r = self.draft_and_verify(mt, cur, pos, mt.depth.get(), most);
        self.one_pass.set(false);
        let r = r?;
        if let Some(t) = &mt.trace { eprintln!("[mtp-trace] pos {pos} cur {cur} drafts {:?} answers {:?} top {:?}", r.drafts, r.answers, t.take()); }
        let mut ids = r.answers;
        // the draft pass saw the target's hidden and token of every row up to `pos`
        mt.synced.set(pos + 1);
        let (n, right) = (r.drafts.len(), r.drafts.iter().zip(&ids).take_while(|(a, b)| a == b).count());
        let mut s = mt.stats.borrow_mut();
        // the first step warms up, and a step that took in a whole prompt says nothing about drafts
        if s.steps > 0 && caught_up { mt.pace.borrow_mut().note(&r.from, right, r.further, r.verify_s, r.step_s); }
        s.steps += 1;
        s.accepted += right as u64;
        for j in 0..n.min(right + 1) {
            s.reached[j] += 1;
            s.right[j] += (j < right) as u64;
        }
        ids.truncate(right + 1);
        for &t in &ids { mt.wide.set(0.98 * mt.wide.get() + 0.02 * (t as usize >= mt.short) as u32 as f64); }
        Ok(ids)
    }
}

impl CudaSsm {
    /// The token fed at `pos` by a plain decode step (its hidden is stored by the recorded graph).
    pub(super) fn mtp_note_token(&self, pos: usize, token: u32) {
        self.dflash_note(pos, 1, Some(&[token]));
        if let Some(mt) = &self.mtp {
            if pos == 0 { mt.ok.set(true); }
            mt.synced.set(mt.synced.get().min(pos));
            mt.toks.borrow_mut()[pos] = token;
        }
    }
}

impl CudaSsm {
    /// Print the per-kernel GPU time since the last report (`OJAS_CUDA_PROFILE=1`).
    pub fn profile_report(&self, what: &str) { self.profile.report(&self.gpu, what); }
}
