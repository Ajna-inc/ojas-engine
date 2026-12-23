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
const TAKE: usize = 64;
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
    /// context rows of each slot; slot 0's are `Dflash::synced`
    synced: RefCell<Vec<usize>>,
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
            synced: RefCell::new(vec![0; m.opts.slots]), short: Default::default(), tip: Default::default(),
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

    /// Slot 0's sequence stands before `pos`.
    pub(in super::super::super) fn follow_tip(&self, pos: usize) { if let Some((_, j)) = self.joint() { j.tip.set(pos); } }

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
            self.dflash_context(df, st, slot, first, n)?;
        }
        Self::set_synced(df, j, slot, base + m);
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
        let (c, d, st) = (&df.cfg, self.d, &*self.st.borrow());
        let wide = c.taps.len() * d;
        let waiting: Vec<(usize, usize)> = seqs.iter().flat_map(|&(slot, pos)| (Self::synced(df, j, slot).max(pos.saturating_sub(RING))..pos).map(move |p| (slot, p))).collect();
        for part in waiting.chunks(TAKE) {
            let m = part.len();
            let which: Vec<u32> = part.iter().map(|&(slot, p)| (slot * RING + p % RING) as u32).collect();
            let lines: Vec<u32> = part.iter().flat_map(|&(slot, p)| [p as u32, p as u32, slot as u32, 0, 0, 0, 0, 0]).collect();
            self.gpu.write_bytes(&mut *j.which.borrow_mut(), 0, &u32s_bytes(&which))?;
            self.gpu.write_bytes(&mut *j.lines.borrow_mut(), 0, &u32s_bytes(&lines))?;
            self.k("dflash_gather", &[(&j.ring, 0), (&j.which.borrow(), 0), (&j.rows, 0)], &[wide as u32, m as u32], [blocks(m * wide, 256).min(2048), 1, 1], [256, 1, 1])?;
            let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
            crate::pq::matmul(&df.fc, (&j.rows, 0), &st.act, (&st.h, 0), m, d, false, PqPrec::Int16, &launch)?;
            self.k("rmsnorm_m", &[(&st.h, 0), (&df.ctx_norm, 0), (&st.tmp, 0)], &[d as u32, c.eps.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
            self.mm(st, (&st.tmp, 0), &df.kv, &st.comb, m, false)?;
            for (l, ly) in df.layers.iter().enumerate() {
                let (k, v) = df.kv_cols[l];
                self.heads_slots(st, df, j, &ly.k_norm, &df.kc[l], m, df.kv.n, k, c.kv_heads, 3)?;
                self.heads_slots(st, df, j, &ly.k_norm, &df.vc[l], m, df.kv.n, v, c.kv_heads, 2)?;
            }
        }
        for &(slot, pos) in seqs { Self::set_synced(df, j, slot, pos); }
        df.stats.borrow_mut().sync_rows += waiting.len() as u64;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn heads_slots(&self, st: &State, df: &Dflash, j: &Joint, w: &CuBuf, cache: &CuBuf, m: usize, width: usize, col: usize, heads: usize, flags: u32) -> Result<()> {
        let c = &df.cfg;
        self.k("dflash_heads_slots", &[(&st.comb, 0), (w, 0), (&j.lines.borrow(), 0), (&st.comb, st.at.q), (cache, 0)],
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
        let (c, d, st) = (&df.cfg, self.d, &*self.st.borrow());
        let (users, m, w) = (seqs.len(), seqs.len() * run, c.kv_heads * c.head_dim);
        let mu = m as u32;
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
        let ids = j.ids.borrow();
        let split = KEYS.max(keys_per_split(keys, self.max_split));
        let splits = keys.div_ceil(split) as u32;
        let norm = |w: &CuBuf, out: &CuBuf| self.k("rmsnorm_m", &[(&st.x, 0), (w, 0), (out, 0)], &[d as u32, c.eps.to_bits()], [mu, 1, 1], [256, 1, 1]);
        let conv = |x: &CuBuf, base: &CuBuf, y: &CuBuf, side: u32| {
            self.k("dflash_conv_slots", &[(x, 0), (&df.e, 0), (base, 0), (y, 0)], &[d as u32, c.group as u32, mu, side, side, run as u32], [blocks(m * d, 256), 1, 1], [256, 1, 1])
        };
        self.embed_ids(st, (&ids, 0), m)?;
        for (l, ly) in df.layers.iter().enumerate() {
            norm(&ly.attn_norm, &st.h)?;
            self.mm(st, (&st.h, 0), &ly.attn_proj, &df.e, m, false)?;
            conv(&st.h, &ly.attn_base, &df.y, 0)?;
            self.mm(st, (&df.y, 0), &ly.qkv, &st.comb, m, false)?;
            let q = c.heads * c.head_dim;
            self.heads_slots(st, df, j, &ly.q_norm, &df.kc[l], m, ly.qkv.n, 0, c.heads, 1)?;
            self.heads_slots(st, df, j, &ly.k_norm, &df.kc[l], m, ly.qkv.n, q, c.kv_heads, 3)?;
            self.heads_slots(st, df, j, &ly.k_norm, &df.vc[l], m, ly.qkv.n, q + w, c.kv_heads, 2)?;
            self.k("dflash_attn_slots", &[(&st.comb, st.at.q), (&df.kc[l], 0), (&df.vc[l], 0), (&st.po, 0), (&st.pml, 0), (&j.lines.borrow(), 0)],
                   &[c.heads as u32, (c.heads / c.kv_heads) as u32, w as u32, self.opts.context as u32, split as u32, (1.0f32 / (c.head_dim as f32).sqrt()).to_bits()],
                   [mu, c.heads as u32, splits], [256, 1, 1])?;
            self.k("q35_attn_merge", &[(&st.po, 0), (&st.pml, 0), (&st.comb, st.at.att)], &[c.head_dim as u32, c.heads as u32, mu, splits], [(m * c.heads) as u32, 1, 1], [128, 1, 1])?;
            self.mm(st, (&st.comb, st.at.att), &ly.wo, &df.y, m, false)?;
            conv(&df.y, &ly.attn_base, &st.x, 1)?;
            norm(&ly.ffn_norm, &st.h)?;
            self.mm(st, (&st.h, 0), &ly.ffn_proj, &df.e, m, false)?;
            conv(&st.h, &ly.ffn_base, &df.y, 0)?;
            self.mm(st, (&df.y, 0), &ly.gate_up, &st.comb, m, false)?;
            if let Some((g, name)) = self.fused(&ly.down, m, "swiglu") {
                self.k(&name, &[(&st.comb, 0), (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)], &[c.ffn as u32, mu], [blocks(m * c.ffn / 32, 256), 1, 1], [256, 1, 1])?;
                self.mm_act(st, g, &ly.down, &df.y, m, false)?;
            } else {
                self.k("q35_swiglu_rows", &[(&st.comb, 0), (&st.comb, st.at.g)], &[c.ffn as u32, mu], [blocks(m * c.ffn, 256), 1, 1], [256, 1, 1])?;
                self.mm(st, (&st.comb, st.at.g), &ly.down, &df.y, m, false)?;
            }
            conv(&df.y, &ly.ffn_base, &st.x, 1)?;
        }
        norm(&df.out_norm, &st.h)?;

        // candidates of every row, the blocks' first ones among them, and each block's path through its own
        let snap = self.snap.borrow();
        let logits = &snap.as_ref().context("no verify buffers")?.logits;
        let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(name, bufs, consts, grid, block);
        let head = match &self.head { Some(Lin { w: Repr::Pq(g), .. }) if g.len() == 1 => &g[0], _ => bail!("the draft model needs a block-quantised LM head") };
        self.mm(st, (&st.h, 0), &df.sel_hidden, &df.z, m, false)?;
        self.k("pq_quant2", &[(&st.h, 0), (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)], &[(m * d) as u32], [blocks(m * d / 32, 256), 1, 1], [256, 1, 1])?;
        let short = if df.wide.get() < WIDE_MOST { df.short } else { self.vocab };
        let cols = crate::pq::matmul_few_first_rows(head, &st.act, (logits, 0), m, short, &launch)?;
        let (k, pieces) = (c.top_k as u32, cols.div_ceil(2048));
        let left = (pieces * c.top_k) as u32;
        ensure!(left <= 2048, "a vocabulary of {cols} is too large for the candidate search");
        let [a, b] = &df.top;
        self.k("dflash_top", &[(logits, 0), (&a.1, 0), (&a.0, 0), (&a.1, 0)], &[cols as u32, cols as u32, k, 0], [pieces as u32, mu, 1], [256, 1, 1])?;
        self.k("dflash_top", &[(&a.0, 0), (&a.1, 0), (&b.0, 0), (&b.1, 0)], &[left, left, k, 1], [1, mu, 1], [256, 1, 1])?;
        self.k("dflash_select_slots", &[(&b.0, 0), (&b.1, 0), (&df.z, 0), (&df.sel_prev, 0), (&df.sel_next, 0), (&ids, 0), (&ids, 4 * WIDE_ROWS as u64), (&df.score, 0)],
               &[run as u32, k], [users as u32, 1, 1], [256, 1, 1])?;
        let mut out = vec![0u8; 8 * WIDE_ROWS];
        self.gpu.read_bytes(&ids, 0, &mut out)?;
        let v = bytes_u32(&out);
        Ok((0..users).map(|u| (0..run - 1).map(|i| (v[u * run + 1 + i], f32::from_bits(v[WIDE_ROWS + u * run + i]))).collect()).collect())
    }
}
