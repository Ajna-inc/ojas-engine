//! The draft model beside several sequences: every slot has its own context rows, and blocks of
//! several slots are drafted in one pass that reads the weights once.
//!
//! What the target leaves for the draft model is kept in two places. A prompt's chunk, and the steps
//! of slot 0 alone, leave it in the long ring, which one sequence uses at a time: its rows are taken
//! into the context before another's come. A step of several sequences leaves each slot's rows in a
//! short ring of the slot's own.

use super::*;

/// Rows of a slot's short ring.
const RING: usize = 64;
/// Rows taken into the contexts at a time, of all slots together.
const TAKE: usize = SYNC_ROWS;
/// Words of a row's line, and keys of a split.
const LINE: usize = 8;
const KEYS: usize = 256;

pub(super) struct Joint {
    /// `[slot][RING][tap][d]`
    ring: CuBuf,
    /// waiting rows of several slots, one after the other, and which they are
    rows: CuBuf,
    which: RefCell<CuBuf>,
    /// a line a row, of the context rows and of the blocks' (`kernels::dflash`)
    lines: RefCell<CuBuf>,
    /// the blocks' ids, and behind them the confidences
    ids: RefCell<CuBuf>,
    /// where each slot's text has tokens outside the short head
    outside: RefCell<Vec<Vec<usize>>>,
    /// context rows of each slot; slot 0's are `Dflash::synced`
    synced: RefCell<Vec<usize>>,
    /// zeros: the rows of a pass of several prompts are kept in its order, not by position
    first: CuBuf,
    /// whether slot 0's waiting rows are in its short ring, and where it goes on
    short: std::cell::Cell<bool>,
    tip: std::cell::Cell<usize>,
}

impl Joint {
    pub fn new(m: &CudaSsm, taps: usize) -> Result<Joint> {
        let words = |n: usize| m.gpu.alloc_bytes(4 * n);
        Ok(Joint {
            ring: words(m.opts.slots * RING * taps * m.d)?, rows: words(TAKE * taps * m.d)?, which: RefCell::new(words(TAKE)?),
            lines: RefCell::new(words(TAKE.max(WIDE_ROWS) * LINE)?), ids: RefCell::new(words(2 * WIDE_ROWS)?),
            outside: RefCell::new(vec![Vec::new(); m.opts.slots]), synced: RefCell::new(vec![0; m.opts.slots]), first: m.gpu.upload_bytes(&[0u8; 8])?, short: Default::default(), tip: Default::default(),
        })
    }
}

impl CudaSsm {
    fn joint(&self) -> Option<(&Dflash, &Joint)> { self.dflash.as_ref().and_then(|df| df.joint.as_ref().map(|j| (df, j))) }

    fn synced(df: &Dflash, j: &Joint, slot: usize) -> usize { if slot == 0 { df.synced.get() } else { j.synced.borrow()[slot] } }

    fn set_synced(df: &Dflash, j: &Joint, slot: usize, to: usize) { if slot == 0 { df.synced.set(to) } else { j.synced.borrow_mut()[slot] = to } }

    /// Slot 0 goes on at `pos` in steps of its own: they expect what waits in the long ring.
    pub(in super::super::super) fn follow_alone(&self, pos: usize) -> Result<()> {
        let Some((_, j)) = self.joint() else { return Ok(()) };
        if j.short.get() { self.take_rows(&[(0, pos)])?; }
        j.short.set(false);
        Ok(())
    }

    /// What waits of slot 0's rows is in the long ring, where a chunk of its prompt has left it.
    pub(in super::super::super) fn follow_long(&self) { if let Some((_, j)) = self.joint() { j.short.set(false); } }

    /// Slot 0's sequence stands before `pos`.
    pub(in super::super::super) fn follow_tip(&self, pos: usize) { if let Some((_, j)) = self.joint() { j.tip.set(pos); } }

    /// `ids` are fed to `slot` from `base` on; what it had there is no longer its text.
    pub(in super::super::super) fn note_text(&self, slot: usize, base: usize, ids: &[u32]) {
        let Some((df, j)) = self.joint() else { return };
        let at = &mut j.outside.borrow_mut()[slot];
        at.retain(|&i| i < base);
        at.extend((base..).zip(ids).filter(|(_, &t)| df.outside(t, self.vocab)).map(|(i, _)| i));
    }

    /// Another sequence is about to use the long ring.
    pub(in super::super::super) fn follow_release(&self) -> Result<()> {
        let Some((_, j)) = self.joint() else { return Ok(()) };
        if !j.short.replace(true) { self.dflash_catch_up(&self.st.borrow(), j.tip.get(), 0)?; }
        Ok(())
    }

    /// The rows `base..base + m` of a prompt in `slot`, not slot 0, have left what they do in the long ring.
    pub(in super::super::super) fn follow_chunk(&self, st: &State, slot: usize, base: usize, m: usize) -> Result<()> {
        let Some((df, j)) = self.joint() else { return Ok(()) };
        for at in (0..m).step_by(SYNC_ROWS) {
            let (first, n) = (base + at, (m - at).min(SYNC_ROWS));
            self.gpu.write_bytes(&mut *df.tab.borrow_mut(), 4 * at::CTX, &u32s_bytes(&[first as u32, first as u32]))?;
            self.dflash_context(df, st, slot, first, n, false)?;
        }
        Self::set_synced(df, j, slot, base + m);
        Ok(())
    }

    /// The rows of a pass of several prompts, left by layer `l`, go to the long ring in their order.
    pub(in super::super::super) fn tap_parts(&self, st: &State, l: usize, m: usize) -> Result<()> {
        match self.joint() { Some((_, j)) => self.dflash_tap(st, l, m, (&j.first, 0)), None => Ok(()) }
    }

    /// The rows of such a pass, `(rows, slot, position)`, are taken into their slots' contexts.
    pub(in super::super::super) fn follow_parts(&self, st: &State, parts: &[(std::ops::Range<usize>, usize, usize)]) -> Result<()> {
        let Some((df, j)) = self.joint() else { return Ok(()) };
        let wide = (df.cfg.taps.len() * self.d * 4) as u64;
        let all: Vec<(usize, usize)> = parts.iter().flat_map(|(rows, slot, base)| (0..rows.len()).map(move |i| (*slot, base + i))).collect();
        for (i, part) in all.chunks(TAKE).enumerate() { self.take(df, j, st, (&df.ring.borrow(), (i * TAKE) as u64 * wide), part)?; }
        for (rows, slot, base) in parts {
            Self::set_synced(df, j, *slot, base + rows.len());
            if *slot == 0 { j.tip.set(base + rows.len()); }
        }
        Ok(())
    }

    /// Runs `(slot, position, rows)` are fed next in one step. What waits is taken in where the
    /// short rings have no room for more.
    pub(in super::super::super) fn follow_runs(&self, runs: &[(usize, usize, usize)]) -> Result<()> {
        let Some((df, j)) = self.joint() else { return Ok(()) };
        if let Some(&(_, pos, _)) = runs.iter().find(|r| r.0 == 0) {
            if !j.short.replace(true) { self.dflash_catch_up(&self.st.borrow(), pos, 0)?; }
        }
        let full: Vec<(usize, usize)> = runs.iter().filter(|r| r.1 + r.2 > Self::synced(df, j, r.0) + RING).map(|r| (r.0, r.1)).collect();
        if !full.is_empty() { self.take_rows(&full)?; }
        for &(slot, pos, _) in runs { Self::set_synced(df, j, slot, Self::synced(df, j, slot).min(pos)); }
        Ok(())
    }

    /// The step's rows of `st.x`, left by layer `l`, are kept when the draft model reads that layer.
    pub(in super::super::super) fn tap_slots(&self, st: &State, l: usize, m: usize, tab: (&CuBuf, u64)) -> Result<()> {
        let Some((df, j)) = self.joint() else { return Ok(()) };
        let Some(tap) = df.cfg.taps.iter().position(|&t| t == l) else { return Ok(()) };
        self.k("dflash_tap_slots", &[(&st.x, 0), (&j.ring, 0), tab], &[self.d as u32, m as u32, tap as u32, df.cfg.taps.len() as u32, RING as u32],
               [blocks(m * self.d, 256), 1, 1], [256, 1, 1])
    }

    /// Take what waits in the short rings of each `(slot, position)` before that position into its context.
    fn take_rows(&self, seqs: &[(usize, usize)]) -> Result<()> {
        let Some((df, j)) = self.joint() else { return Ok(()) };
        let (c, st) = (&df.cfg, &*self.st.borrow());
        let wide = c.taps.len() * self.d;
        let waiting: Vec<(usize, usize)> = seqs.iter().flat_map(|&(slot, pos)| (Self::synced(df, j, slot).max(pos.saturating_sub(RING))..pos).map(move |p| (slot, p))).collect();
        for part in waiting.chunks(TAKE) {
            let m = part.len();
            let which: Vec<u32> = part.iter().map(|&(slot, p)| (slot * RING + p % RING) as u32).collect();
            self.gpu.write_bytes(&mut *j.which.borrow_mut(), 0, &u32s_bytes(&which))?;
            self.k("dflash_gather", &[(&j.ring, 0), (&j.which.borrow(), 0), (&j.rows, 0)], &[wide as u32, m as u32], [blocks(m * wide, 256).min(2048), 1, 1], [256, 1, 1])?;
            self.take(df, j, st, (&j.rows, 0), part)?;
        }
        for &(slot, pos) in seqs { Self::set_synced(df, j, slot, pos); }
        df.stats.borrow_mut().sync_rows += waiting.len() as u64;
        Ok(())
    }

    /// Keys and values of the context rows `(slot, position)`, from their tapped rows at `from`.
    fn take(&self, df: &Dflash, j: &Joint, st: &State, from: (&CuBuf, u64), rows: &[(usize, usize)]) -> Result<()> {
        let (c, d, m) = (&df.cfg, self.d, rows.len());
        let lines: Vec<u32> = rows.iter().flat_map(|&(slot, p)| [p as u32, p as u32, slot as u32, 0, 0, 0, 0, 0]).collect();
        self.gpu.write_bytes(&mut *j.lines.borrow_mut(), 0, &u32s_bytes(&lines))?;
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        crate::pq::matmul(&df.fc, from, &st.act, (&st.h, 0), m, d, false, PqPrec::Int16, &launch)?;
        self.k("rmsnorm_m", &[(&st.h, 0), (&df.ctx_norm, 0), (&st.tmp, 0)], &[d as u32, c.eps.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
        self.mm(st, (&st.tmp, 0), &df.kv, &st.comb, m, false)?;
        for (l, ly) in df.layers.iter().enumerate() {
            let (k, v) = df.kv_cols[l];
            self.heads_slots(st, df, j, &ly.k_norm, &df.kc[l], m, df.kv.n, k, c.kv_heads, 3)?;
            self.heads_slots(st, df, j, &ly.k_norm, &df.vc[l], m, df.kv.n, v, c.kv_heads, 2)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn heads_slots(&self, st: &State, df: &Dflash, j: &Joint, w: &CuBuf, cache: &CuBuf, m: usize, width: usize, col: usize, heads: usize, flags: u32) -> Result<()> {
        let c = &df.cfg;
        self.k(if self.opts.keys8 { "dflash_heads_slots_k8" } else { "dflash_heads_slots" }, &[(&st.comb, 0), (w, 0), (&j.lines.borrow(), 0), (&st.comb, st.at.q), (cache, 0)],
               &[m as u32, width as u32, col as u32, heads as u32, c.head_dim as u32, c.theta.to_bits(), c.eps.to_bits(), flags, self.opts.context as u32],
               [blocks(m * heads, 4), 1, 1], [128, 1, 1])
    }

    /// Up to `most` drafts, with their confidences, of what follows each `(slot, token, position)`.
    pub fn draft_together(&self, seqs: &[(usize, u32, usize)], most: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let (df, j) = self.joint().context("no draft model beside several slots")?;
        ensure!(most >= 1 && seqs.iter().all(|s| s.0 < self.opts.slots && s.2 + 2 <= self.opts.context && (s.1 as usize) < self.vocab), "drafts for {seqs:?} are out of range");
        ensure!((0..seqs.len()).all(|i| seqs[..i].iter().all(|s| s.0 != seqs[i].0)), "a slot twice in {seqs:?}");
        let run = seqs.iter().map(|s| self.opts.context - s.2).min().unwrap_or(2).min(most + 1).min(WIDE_ROWS);
        // the rows a step of several sequences may have, and so the wide products, are the draft's too
        let mu = self.multi.as_ref().context("no slots to draft for")?;
        for s in seqs { self.grow(s.0, s.2 + 1)?; }
        self.follow_runs(&seqs.iter().map(|s| (s.0, s.2, 0)).collect::<Vec<_>>())?;
        // a prompt that waits between two layers keeps its rows
        mu.lend(&mut self.st.borrow_mut());
        self.one_pass.set(true);
        let r = (|| {
            self.take_rows(&seqs.iter().map(|s| (s.0, s.2)).collect::<Vec<_>>())?;
            let mut out = Vec::new();
            for part in seqs.chunks(WIDE_ROWS / run) { out.extend(self.draft_blocks(df, j, part, run)?); }
            Ok(out)
        })();
        self.one_pass.set(false);
        mu.lend(&mut self.st.borrow_mut());
        r
    }

    /// A block of `run` rows for each of `seqs`, in one pass.
    fn draft_blocks(&self, df: &Dflash, j: &Joint, seqs: &[(usize, u32, usize)], run: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let (c, st) = (&df.cfg, &*self.st.borrow());
        let (users, m) = (seqs.len(), seqs.len() * run);
        let mut ids = vec![c.mask; m];
        let mut lines = vec![0u32; m * LINE];
        let mut keys = 0;
        for (u, &(slot, token, pos)) in seqs.iter().enumerate() {
            ids[u * run] = token;
            // keys further back than the window are left out
            let low = (pos + 1).saturating_sub(c.window);
            keys = keys.max(pos + run - low);
            for i in 0..run { lines[(u * run + i) * LINE..][..5].copy_from_slice(&[pos + i, pos + i, slot, low, pos + run].map(|v| v as u32)); }
        }
        self.gpu.write_bytes(&mut *j.ids.borrow_mut(), 0, &u32s_bytes(&ids))?;
        self.gpu.write_bytes(&mut *j.lines.borrow_mut(), 0, &u32s_bytes(&lines))?;
        // at least two: an answer in one split would still have to be merged, and an empty one counts nothing
        let split = KEYS.max(keys_per_split(keys, self.max_split));
        let outside = j.outside.borrow();
        let short = df.short < self.vocab && seqs.iter().all(|&(slot, token, pos)| !df.outside(token, self.vocab) && outside[slot].iter().all(|&i| i >= pos || i + HEAD_AGAIN < pos));
        let splits = keys.div_ceil(split).max(2);
        self.step(Step::Blocks { users, run, splits, split, short }, &|_| self.blocks_body(df, j, st, (users, run), (splits, split), short))?;
        let ids = j.ids.borrow();
        let mut out = vec![0u8; 8 * WIDE_ROWS];
        self.gpu.read_bytes(&ids, 0, &mut out)?;
        let v = bytes_u32(&out);
        Ok((0..users).map(|u| (0..run - 1).map(|i| (v[u * run + 1 + i], f32::from_bits(v[WIDE_ROWS + u * run + i]))).collect()).collect())
    }

    /// The launches of [`CudaSsm::draft_blocks`]: what differs from one call to the next is in the
    /// lines and ids. No product's bits depend on how many blocks there are.
    fn blocks_body(&self, df: &Dflash, j: &Joint, st: &State, (users, run): (usize, usize), (splits, split): (usize, usize), short: bool) -> Result<()> {
        let (c, d, m) = (&df.cfg, self.d, users * run);
        let (mu, w) = (m as u32, c.kv_heads * c.head_dim);
        let (ids, lines) = (j.ids.borrow(), j.lines.borrow());
        self.dflash_layers(df, st, (&ids, 0), m, run, true, &|l, ly| {
            self.k(if self.opts.keys8 { "dflash_qkv_slots_k8" } else { "dflash_qkv_slots" }, &[(&st.comb, 0), (&ly.q_norm, 0), (&ly.k_norm, 0), (&lines, 0), (&st.comb, st.at.q), (&df.kc[l], 0), (&df.vc[l], 0)],
                   &[mu, ly.qkv.n as u32, c.heads as u32, c.kv_heads as u32, c.head_dim as u32, c.theta.to_bits(), c.eps.to_bits(), self.opts.context as u32],
                   [blocks(m * (c.heads + 2 * c.kv_heads), 4), 1, 1], [128, 1, 1])?;
            self.k(if self.opts.keys8 { "dflash_attn_slots_k8" } else { "dflash_attn_slots" }, &[(&st.comb, st.at.q), (&df.kc[l], 0), (&df.vc[l], 0), (&st.po, 0), (&st.pml, 0), (&lines, 0)],
                   &[c.heads as u32, (c.heads / c.kv_heads) as u32, w as u32, self.opts.context as u32, split as u32, (1.0f32 / (c.head_dim as f32).sqrt()).to_bits()],
                   [mu, c.heads as u32, splits as u32], [256, 1, 1])?;
            Ok(splits)
        })?;

        // candidates of every row, the blocks' first ones among them, and each block's path through its own
        let snap = self.snap.borrow();
        let logits = &snap.as_ref().context("no verify buffers")?.logits;
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        self.k("pq_quant2", &[(&st.h, 0), (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)], &[(m * d) as u32], [blocks(m * d / 32, 256), 1, 1], [256, 1, 1])?;
        let Repr::Pq(sel) = &df.sel_hidden.w else { bail!("the draft model's weights have to be block-quantised") };
        crate::pq::matmul_act(sel, &st.act, (&df.z, 0), m, c.rank, false, PqPrec::Int16, &launch)?;
        self.dflash_head(df, st, (logits, 0), m, short)?;
        self.dflash_candidates(df, logits, m, short)?;
        let (k, b) = (c.top_k as u32, &df.top[1]);
        self.k("dflash_select_slots", &[(&b.0, 0), (&b.1, 0), (&df.z, 0), (&df.sel_prev, 0), (&df.sel_next, 0), (&ids, 0), (&ids, 4 * WIDE_ROWS as u64), (&df.score, 0)],
               &[run as u32, k], [users as u32, 1, 1], [256, 1, 1])
    }
}
