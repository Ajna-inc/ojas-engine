//! Steps of several sequences at once: a run of rows a sequence, the weights read once for all of
//! them, each run at its own slot's keys, positions and recurrent state. A run of one row is a decode
//! step, a longer one a verify: its token and drafts of what follows. The matmuls, norms and gates
//! of a few rows give a row the same bits in any company; the two kernels that carry state are those
//! of `kernels::slots`, which read a line of a table a row. So a sequence gets the same logits alone,
//! beside others and through the one-sequence step ([`CudaSsm::decode_id`]).
//!
//! A run whose rows may be taken back keeps them beside the slot's state, as a verify does; the
//! position the slot goes on at tells how many of them count. Any other run writes its state in place.
//!
//! A step is recorded once per number of rows and replayed for any runs, slots and positions. It has
//! its own residual, ids and positions: the rows of a prompt that waits between two layers stay as they are.

use super::*;
use kernels::slots::LINE;

/// Rows that every kind of weight takes in a step.
pub(super) const MOST: usize = crate::pq::GEMV_ROWS;
/// Room for the rows of a step. Block-quantised weights take up to [`MOST`], or 16 where wide ones are
/// allowed ([`CudaSsm::allow_wide_rows`]); 4-bit ones take [`four_bit_rows`].
const ROWS: usize = STEP_ROWS;

/// Slots of a model at most.
pub const MOST_SLOTS: usize = 32;

/// Rows of a step with drafts for `users` sequences on 4-bit weights. Wider steps have not paid for eight: on
/// one RTX 5090 with eight busy sequences, 16 rows gave 12.7 tokens in 16.9 ms of draft and verify, 24
/// gave 14.7 in 20.4 and 32 gave 15.7 in 21.8, for the likeliest drafts are in the first sixteen and
/// the others take a second pass of the draft model. Twelve sequences made 746 tokens a second with 16
/// rows and 833 with 24, sixteen made 773, 837 and 893 with 16, 24 and 32. `OJAS_SLOT_ROWS` sets it for a measurement.
fn four_bit_rows(users: usize) -> usize {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let set = N.get_or_init(|| std::env::var("OJAS_SLOT_ROWS").ok().and_then(|v| v.parse().ok()));
    set.unwrap_or(match users { 0..=8 => 16, 9..=12 => 24, _ => 32 }).clamp(MOST, ROWS)
}

/// Consecutive tokens of the sequence in `slot`, the first at `pos`.
pub struct Run<'a> { pub slot: usize, pub pos: usize, pub tokens: &'a [u32] }

/// What a step of several sequences has of its own.
pub(super) struct Multi {
    /// Stands in for the buffers of the same names in [`State`] while a step runs.
    own: RefCell<Own>,
    /// A line a row (`kernels::slots`).
    tab: RefCell<CuBuf>,
    /// Blocks done, a row's apart; zero between launches.
    cnt: CuBuf,
    /// The head's output, a row a sequence.
    logits: CuBuf,
    picks: CuBuf,
    /// Recorded steps, by rows.
    pub(super) graphs: RefCell<Vec<(usize, crate::Recorded)>>,
    /// A slot's rows that are kept beside its state, and a layer's pool for those of all slots with its
    /// floats a value head, made for the first run of more than a row (one word until then).
    pub(super) kept: RefCell<Vec<Option<kept::Rows>>>,
    pub(super) room: RefCell<Vec<Option<CuBuf>>>,
    pub(super) pool: std::cell::Cell<kept::Size>,
    /// Steps since slot 0 went on by itself.
    pub(super) since_lone: std::cell::Cell<usize>,
    on: std::cell::Cell<bool>,
    /// The first row that each entry of the last step had, and how many rows it was.
    rows: RefCell<Vec<usize>>,
    all: std::cell::Cell<usize>,
    /// Room for the largest logits of each row (`spec_top_rows`), and those of the last step once asked for.
    top: CuBuf,
    tops: RefCell<Option<Vec<u32>>>,
    /// Seconds of the last step, and of a layer of a prompt chunk for a row.
    step_s: std::cell::Cell<f64>,
    layer_s: std::cell::Cell<f64>,
    /// Layers a waiting chunk goes through at a time, whatever was measured.
    turn: std::cell::Cell<Option<usize>>,
    /// How a prompt's parts are kept to a time, and the pass beside the one that waits.
    pub(super) parts: parts::Parts,
}

/// A chunk of one prompt or several that waits before layer `next`. Its rows are in `st.x`, their
/// positions in `st.mpos`, `st.ctl` and `st.ctls`: a step of several sequences uses none of them.
pub(super) struct Paused { pub parts: Vec<Part>, pub m: usize, pub mode: u32, pub next: usize, pub ids: Option<Vec<u32>> }

/// The rows of a chunk that are `slot`'s, from cache row `base` on.
pub(super) struct Part { pub rows: std::ops::Range<usize>, pub slot: usize, pub base: usize }

/// Most logits of a row that a sampler is given, and how many it is given at least where they are as few:
/// the 256 it chooses among by default and the 64 that a repetition penalty may push down.
const TOP: usize = 1024;
const TOP_WANT: usize = 320;

/// Time of a waiting prompt's part, in steps of the sequences that decode: a user who waits for a first
/// word gains more than those reading lose, whose words still come faster than they are read.
const PROMPT_SHARE: f64 = 3.0;

/// Layers a chunk goes through at a time before anything is measured.
const FIRST_LAYERS: usize = 4;

pub(super) struct Own { pub x: CuBuf, pub ids: CuBuf, pub mpos: CuBuf, pub ctl: CuBuf }

impl Own {
    pub(super) fn swap(&mut self, st: &mut State) {
        std::mem::swap(&mut self.x, &mut st.x);
        std::mem::swap(&mut self.ids, &mut st.ids);
        std::mem::swap(&mut self.mpos, &mut st.mpos);
        std::mem::swap(&mut self.ctl, &mut st.ctl);
    }
}

impl Multi {
    /// Swap the residual, ids and positions of [`State`] for this step's own, or back.
    pub(super) fn lend(&self, st: &mut State) { self.own.borrow_mut().swap(st); }
}

impl CudaSsm {
    /// What steps of several sequences need, if this model has slots for them and every layer has
    /// the kernels of a few rows.
    pub(super) fn load_multi(&mut self) -> Result<Option<Multi>> {
        let planar = |w: &Lin| w.planar();
        // `gdn_step_slots` moves the base of a row'"'"'s factors by `r * Hv * 4` blocks, which must be whole groups of eight (`pq_factors`): an even Hv
        let fits = self.h_v % 2 == 0 && (2..=MOST_SLOTS).contains(&self.opts.slots) && self.ksplit.is_none() && self.hd == 256 && self.kv_elem() == 2 && self.n_rot == 64
            && self.n_head / self.n_kv <= 6 && self.head.as_ref().is_some_and(|h| matches!(h.w, Repr::Pq(_))) && self.keeps(MOST)
            && self.layers.iter().all(|ly| planar(&ly.gate_up) && planar(&ly.down) && match &ly.mixer {
                Mixer::Ssm { win, wout, .. } => planar(win) && planar(wout),
                Mixer::Attn { wqkv, wo, .. } => planar(wqkv) && planar(wo),
            });
        if !fits { return Ok(None); }
        self.gpu.ensure_family("slots")?;
        let words = |n: usize| self.gpu.alloc_bytes(4 * n);
        Ok(Some(Multi {
            own: RefCell::new(Own { x: words(ROWS * self.d)?, ids: words(ROWS)?, mpos: words(4 * ROWS)?, ctl: words(8)? }),
            tab: RefCell::new(words(ROWS * LINE)?),
            cnt: self.gpu.upload_bytes(&vec![0u8; 4 * ROWS * self.h_k.max(self.n_head)])?,
            logits: words(ROWS * self.vocab)?,
            picks: words(ROWS)?,
            graphs: Default::default(),
            kept: RefCell::new(vec![None; self.opts.slots]),
            room: RefCell::new(self.layers.iter().map(|ly| Ok(if let Mixer::Ssm { .. } = ly.mixer { Some(words(1)?) } else { None })).collect::<Result<_>>()?),
            pool: Default::default(),
            since_lone: Default::default(),
            on: Default::default(),
            rows: Default::default(),
            all: Default::default(),
            top: words(ROWS * (1 + 2 * TOP))?,
            tops: Default::default(),
            step_s: Default::default(),
            layer_s: Default::default(),
            turn: Default::default(),
            parts: Default::default(),
        }))
    }

    /// Whether it is not known yet how many rows of `slot`'s last run count.
    pub(super) fn slot_open(&self, slot: usize) -> bool {
        self.multi.as_ref().is_some_and(|mu| mu.kept.borrow()[slot].is_some_and(|k| k.open))
    }

    /// The kept rows of `slot`, or of all, are gone with its state.
    pub(super) fn forget_kept(&self, slot: Option<usize>) {
        let Some(mu) = &self.multi else { return };
        for (s, k) in mu.kept.borrow_mut().iter_mut().enumerate() { if slot.is_none_or(|t| t == s) { *k = None; } }
    }

    /// Write the kept rows of `slot` before `pos` into its state: what comes next reads it there.
    pub(super) fn settle_slot(&self, st: &mut State, slot: usize, pos: usize) -> Result<()> {
        let Some(mu) = &self.multi else { return Ok(()) };
        let Some(k) = mu.kept.borrow_mut()[slot].take() else { return Ok(()) };
        // a table of its own: `st.ctl` may hold what a waiting prompt needs
        self.gpu.write_bytes(&mut mu.tab.borrow_mut(), 0, &u32s_bytes(&k.settle(pos, mu.pool.get())))?;
        let (cb, sb, _) = self.slot_bytes();
        for (l, room) in mu.room.borrow().iter().enumerate() {
            let (Some(s), Some(c), Some(room)) = (&st.ssm[l], &st.conv[l], room) else { continue };
            self.k("gdn_slots_settle", &[(s, (slot * sb) as u64), (c, (slot * cb) as u64), (room, 0), (&mu.tab.borrow(), 0)],
                   &[self.h_k as u32, self.h_v as u32, mu.pool.get().floats() as u32], [self.h_v as u32, 1, 1], [1024, 1, 1])?;
        }
        Ok(())
    }

    /// Whether the launches being issued are those of a step of several sequences.
    pub(super) fn stepping_slots(&self) -> bool { self.multi.as_ref().is_some_and(|m| m.on.get()) }

    /// Whether chunks of these many rows, of a sequence each, together go through the kernels of a step of several
    /// sequences: those that each takes alone. [`CudaSsm::shares_pass`] is the same for longer chunks.
    pub(super) fn joins_steps(&self, chunks: &[usize]) -> bool {
        let few = if self.wide.get() { crate::pq::WIDE_ROWS } else { MOST };
        self.multi.is_some() && chunks.iter().sum::<usize>() <= self.plain_rows() && chunks.iter().all(|&c| c <= few.min(kernels::step::KEPT_ROWS))
    }

    /// The layers over such chunks, `(rows, slot, first cache row)` each, whose embedded rows and positions are in `st`.
    /// They write the recurrent states in place.
    pub(super) fn run_joined(&self, st: &State, m: usize, mode: u32, segs: &[(std::ops::Range<usize>, usize, usize)]) -> Result<()> {
        let mu = self.multi.as_ref().context("no slots to step")?;
        let tab: Vec<u32> = segs.iter().flat_map(|(rows, slot, base)| Self::plain_lines(&Run { slot: *slot, pos: *base, tokens: &vec![0; rows.len()] })).collect();
        self.gpu.write_bytes(&mut mu.tab.borrow_mut(), 0, &u32s_bytes(&tab))?;
        self.run_lines(mu, st, m, mode)
    }

    /// The layers over the `m` rows whose lines are in the table, which has their slots and positions.
    fn run_lines(&self, mu: &Multi, st: &State, m: usize, mode: u32) -> Result<()> {
        let tab = mu.tab.borrow();
        let segs: Vec<Seg> = (0..m).map(|r| Seg { rows: r..r + 1, slot: r, base: 0, ctl: (&tab, (4 * LINE * r) as u64) }).collect();
        mu.on.set(true);
        let r = self.run_layers(st, m, mode, true, &segs, &mut |_| Ok(()));
        mu.on.set(false);
        r
    }

    /// An unrelated sequence begins in the current slot.
    pub(super) fn begin_sequence(&self) {
        if self.multi.is_some() { CudaSsm::reset_slot(self, self.cur_slot.get()) } else { self.reset() }
    }

    /// Take a chunk through some more layers, about as many as take the time of a step, or through
    /// all that are left when chunks may not stop. How it is cut does not show in its results.
    pub(super) fn run_paused(&self, st: &State, mut p: Paused) -> Result<()> {
        let mu = self.multi.as_ref().context("a chunk waits in a model without slots")?;
        if self.pause.get() && mu.turn.get().is_none() && mu.parts.timed() { return self.run_within(mu, st, p); }
        let t0 = std::time::Instant::now();
        let (all, cost) = (self.layers.len(), mu.layer_s.get() * p.m as f64);
        let n = if !self.pause.get() { all } else if let Some(n) = mu.turn.get() { n.max(1) } else if cost > 0.0 { ((PROMPT_SHARE * mu.step_s.get() / cost) as usize).max(1) } else { FIRST_LAYERS };
        let to = (p.next + n).min(all);
        let before = self.cur_slot.replace(p.parts[0].slot);
        self.span.set(Some((p.next, to)));
        let r = self.run_layers(st, p.m, p.mode, false, &Self::segs(st, &p.parts), &mut |_| Ok(()));
        self.cur_slot.set(before);
        r?;
        if to == all {
            self.chunk_read(st, &p.parts, p.m, p.ids.as_deref())?;
        }
        self.gpu.sync()?;
        let s = t0.elapsed().as_secs_f64();
        let each = s / ((to - p.next) * p.m) as f64;
        mu.layer_s.set(if cost > 0.0 { 0.5 * (mu.layer_s.get() + each) } else { each });
        self.timing.borrow_mut().prefill_s += s;
        p.next = to;
        if to < all { *self.paused.borrow_mut() = Some(p); }
        Ok(())
    }

    /// The segments of a chunk's parts. A chunk of one prompt has its control words in `st.ctl`.
    pub(super) fn segs<'a>(st: &'a State, parts: &[Part]) -> Vec<Seg<'a>> {
        parts.iter().enumerate().map(|(i, p)| Seg { rows: p.rows.clone(), slot: p.slot, base: p.base, ctl: if parts.len() == 1 { (&st.ctl, 0) } else { (&st.ctls, 16 * i as u64) } }).collect()
    }

    /// A chunk has been through every layer: the draft model takes what it left.
    pub(super) fn chunk_read(&self, st: &State, parts: &[Part], m: usize, ids: Option<&[u32]>) -> Result<()> {
        if let Some(ids) = ids { for p in parts.iter().filter(|p| p.slot > 0) { self.note_text(p.slot, p.base, &ids[p.rows.clone()]); } }
        match parts {
            [p] if p.slot == 0 => self.chunk_read_first(st, p.base, m, ids),
            [p] => self.follow_chunk(st, p.slot, p.base, m),
            _ => {
                if let Some(p) = parts.iter().find(|p| p.slot == 0) { self.dflash_note(p.base, p.rows.len(), ids.map(|ids| &ids[p.rows.clone()])); }
                self.follow_parts(st, &parts.iter().map(|p| (p.rows.clone(), p.slot, p.base)).collect::<Vec<_>>())
            }
        }
    }

    /// Whether chunks of these many rows, of a prompt each, get the bits in one pass that each gets
    /// alone: whether every product adds its parts in the same order for all rows together as for
    /// each chunk's. Chunks of up to [`GDN_ROWS`] or [`crate::pq::WIDE_ROWS`] have other kernels altogether.
    pub(super) fn shares_pass(&self, chunks: &[usize]) -> bool {
        let m: usize = chunks.iter().sum();
        self.multi.is_some() && self.fast && m <= self.opts.chunk && chunks.len() <= self.opts.slots && chunks.iter().all(|&c| c > GDN_ROWS.max(crate::pq::WIDE_ROWS))
            && self.layers.iter().all(|ly| {
                let mixer = match &ly.mixer { Mixer::Ssm { win, wout, .. } => [win, wout], Mixer::Attn { wqkv, wo, .. } => [wqkv, wo] };
                mixer.into_iter().chain([&ly.gate_up, &ly.down]).all(|w| match &w.w {
                    Repr::Pq(g) => { let all = crate::pq::orders(g, m); chunks.iter().all(|&c| crate::pq::orders(g, c) == all) }
                    // one form for long chunks and one for the others: the pass takes that of its chunks
                    Repr::Nv4(_) => chunks.iter().all(|&c| crate::nv4::long(c) == crate::nv4::long(chunks[0])),
                    _ => false,
                })
            })
    }

    /// Read a chunk of each `(slot, tokens, position)` in one pass, which may pause as a chunk of one does.
    pub(super) fn read_together(&self, jobs: &[(usize, &[u32], usize)]) -> Result<()> {
        let m: usize = jobs.iter().map(|j| j.1.len()).sum();
        let sizes: Vec<usize> = jobs.iter().map(|j| j.1.len()).collect();
        ensure!(self.shares_pass(&sizes), "chunks of {sizes:?} rows do not share a pass");
        for (i, j) in jobs.iter().enumerate() {
            ensure!(j.0 < self.opts.slots && j.2 + j.1.len() <= self.opts.context && j.1.iter().all(|&t| (t as usize) < self.vocab), "slot {}, {} rows at {} are out of range", j.0, j.1.len(), j.2);
            ensure!(jobs[..i].iter().all(|k| k.0 != j.0), "slot {} twice in a pass", j.0);
        }
        self.finish_paused()?;
        let t0 = std::time::Instant::now();
        for &(slot, _, base) in jobs {
            if slot == 0 {
                self.settle(base)?;
                self.follow_tip(base);
            } else {
                self.settle_slot(&mut self.st.borrow_mut(), slot, base)?;
            }
        }
        self.follow_release()?;
        for &(slot, t, base) in jobs { self.grow(slot, base + t.len())?; }
        let (mut parts, mut at) = (Vec::new(), 0);
        for &(slot, t, base) in jobs { parts.push(Part { rows: at..at + t.len(), slot, base }); at += t.len(); }
        let ids: Vec<u32> = jobs.iter().flat_map(|j| j.1.iter().copied()).collect();
        {
            let st = &mut *self.st.borrow_mut();
            let pos: Vec<u32> = parts.iter().flat_map(|p| (p.base..p.base + p.rows.len()).flat_map(|p| [p as u32, p as u32, p as u32, 0])).collect();
            let ctls: Vec<u32> = parts.iter().flat_map(|p| [p.base as u32, (p.base + p.rows.len()) as u32, p.slot as u32, p.rows.start as u32]).collect();
            self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&pos))?;
            self.gpu.write_bytes(&mut st.ctls, 0, &u32s_bytes(&ctls))?;
            if parts.len() == 1 { self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&ctls))?; }
            self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(&ids))?;
            self.embed(st, m)?;
        }
        let st = &*self.st.borrow();
        if self.pause.get() { return self.run_paused(st, Paused { parts, m, mode: 0, next: 0, ids: Some(ids) }); }
        self.run_layers(st, m, 0, false, &Self::segs(st, &parts), &mut |_| Ok(()))?;
        self.chunk_read(st, &parts, m, Some(&ids))?;
        self.gpu.sync()?;
        let mut tm = self.timing.borrow_mut();
        tm.prefill_s += t0.elapsed().as_secs_f64();
        tm.prefill_rows += m;
        Ok(())
    }

    /// Chunks that may stop do so after every `layers` layers, or again where the time of a step says.
    pub fn stop_after(&self, layers: Option<usize>) {
        if let Some(mu) = &self.multi { mu.turn.set(layers); }
    }

    pub(super) fn resume_paused(&self) -> Result<()> {
        let Some(p) = self.paused.borrow_mut().take() else { return Ok(()) };
        self.run_paused(&self.st.borrow(), p)
    }

    /// The chunk that waits is brought to its end: what comes next needs its buffers.
    pub(super) fn finish_paused(&self) -> Result<()> {
        self.finish_aside()?;
        if self.paused.borrow().is_none() { return Ok(()); }
        let on = self.pause.replace(false);
        let r = self.resume_paused();
        self.pause.set(on);
        r
    }

    /// The sequence in `slot` is gone, and with it the chunk of it that waits.
    pub(super) fn drop_paused(&self, slot: usize) {
        let mine = |p: &Paused| p.parts.iter().any(|q| q.slot == slot);
        if self.paused.borrow().as_ref().is_some_and(|p| p.parts.len() > 1 && mine(p)) {
            // the others' rows go on: to the end, since this slot's are used by nothing after
            self.finish_paused().expect("CUDA qwen35 prefill");
        }
        self.paused.borrow_mut().take_if(|p| mine(p));
        self.drop_aside(slot);
    }

    /// Feed `(slot, token, position)` of each sequence and return the token its logits put first.
    pub(super) fn step_slots(&self, steps: &[(usize, u32, usize)]) -> Result<Vec<u32>> {
        let runs: Vec<Run> = steps.iter().map(|s| Run { slot: s.0, pos: s.2, tokens: std::slice::from_ref(&s.1) }).collect();
        Ok(self.step_runs(&runs)?.into_iter().map(|p| p[0]).collect())
    }

    /// The rows a step with drafts for a few sequences has.
    pub fn run_rows(&self) -> usize { self.run_rows_for(1) }

    /// The rows a step with drafts for `users` sequences should have.
    pub(super) fn run_rows_for(&self, users: usize) -> usize {
        if self.multi.is_none() { return 0; }
        if self.four_bit { four_bit_rows(users) } else if self.wide.get() { crate::pq::WIDE_ROWS } else { MOST }
    }

    /// The sequences that one step without drafts may have.
    pub(super) fn plain_rows(&self) -> usize { if self.four_bit { ROWS } else { self.run_rows() } }

    /// Feed each run's tokens and return, for every row, the token its logits put first. Rows of a
    /// run after its first may turn out wrong: the sequence then goes on at the first wrong one's position.
    pub fn step_runs(&self, runs: &[Run]) -> Result<Vec<Vec<u32>>> {
        let mu = self.multi.as_ref().context("no slots to step")?;
        let m: usize = runs.iter().map(|r| r.tokens.len()).sum();
        ensure!(!runs.is_empty() && m <= self.plain_rows(), "{m} rows in a step, room for {}", self.plain_rows());
        for (i, r) in runs.iter().enumerate() {
            ensure!(r.slot < self.opts.slots && (1..=kernels::step::KEPT_ROWS).contains(&r.tokens.len()) && r.tokens.iter().all(|&t| (t as usize) < self.vocab) && r.pos + r.tokens.len() <= self.opts.context,
                "slot {}, {:?} at {} is out of range", r.slot, r.tokens, r.pos);
            ensure!(runs[..i].iter().all(|s| s.slot != r.slot), "slot {} twice in a step", r.slot);
        }
        let t0 = std::time::Instant::now();
        let mut order: Vec<usize> = (0..runs.len()).collect();
        order.sort_by_key(|&i| runs[i].slot);
        let fed: Vec<&Run> = order.iter().map(|&i| &runs[i]).collect();
        for r in &fed { self.grow(r.slot, r.pos + r.tokens.len())?; }
        for r in &fed { self.note_text(r.slot, r.pos, r.tokens); }
        self.follow_runs(&fed.iter().map(|r| (r.slot, r.pos, r.tokens.len())).collect::<Vec<_>>())?;
        mu.own.borrow_mut().swap(&mut self.st.borrow_mut());
        let done = self.step_rows(mu, &fed, m);
        mu.own.borrow_mut().swap(&mut self.st.borrow_mut());
        done?;
        let mut b = vec![0u8; 4 * m];
        self.gpu.read_bytes(&mu.picks, 0, &mut b)?;
        let picks: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (mut rows, mut row) = (vec![0; runs.len()], 0);
        for &i in &order { rows[i] = row; row += runs[i].tokens.len(); }
        let out = runs.iter().zip(&rows).map(|(r, &at)| picks[at..at + r.tokens.len()].to_vec()).collect();
        *mu.rows.borrow_mut() = rows;
        mu.all.set(m);
        *mu.tops.borrow_mut() = None;
        let mut tm = self.timing.borrow_mut();
        mu.step_s.set(t0.elapsed().as_secs_f64());
        tm.decode_s += mu.step_s.get();
        tm.decode_tokens += runs.len();
        Ok(out)
    }

    /// The table's lines of a run whose rows go into the state, as `kept_lines` makes them for a slot that keeps nothing.
    fn plain_lines(r: &Run) -> Vec<u32> {
        let (pos, m) = (r.pos, r.tokens.len());
        let run = [pos as u32, (pos + m) as u32, r.slot as u32, 0, 0, 0, 1, 0];
        (0..m).flat_map(|j| run.into_iter().chain([pos as u32, (pos + j + 1) as u32, r.slot as u32, j as u32, 0, 0, 0, 0])).collect()
    }

    fn step_rows(&self, mu: &Multi, fed: &[&Run], m: usize) -> Result<()> {
        {
            let st = &mut *self.st.borrow_mut();
            if fed[0].slot == 0 {
                // rows that one-sequence steps kept beside the state go into it
                self.settle_in(st, fed[0].pos)?;
                for (j, &t) in fed[0].tokens.iter().enumerate() { self.mtp_note_token(fed[0].pos + j, t); }
            }
            self.lone_rows_idle(mu, st)?;
            let words = |f: &dyn Fn(&Run) -> Vec<u32>| u32s_bytes(&fed.iter().flat_map(|r| f(r)).collect::<Vec<u32>>());
            self.gpu.write_bytes(&mut st.ids, 0, &words(&|r| r.tokens.to_vec()))?;
            self.gpu.write_bytes(&mut st.mpos, 0, &words(&|r| (r.pos..r.pos + r.tokens.len()).flat_map(|p| [p as u32, p as u32, p as u32, 0]).collect()))?;
            let tab = self.kept_lines(mu, &fed.iter().map(|r| (r.slot, r.pos, r.tokens.len())).collect::<Vec<_>>())?;
            self.gpu.write_bytes(&mut mu.tab.borrow_mut(), 0, &u32s_bytes(&tab))?;
        }
        let st = self.st.borrow();
        if !std::env::var("OJAS_CUDA_GRAPH").map_or(true, |v| v != "0") { return self.slots_body(mu, &st, m); }
        let mut graphs = mu.graphs.borrow_mut();
        let at = match graphs.iter().position(|g| g.0 == m) {
            Some(at) => at,
            None => {
                let g = self.gpu.capture(&mut |_| self.slots_body(mu, &st, m))?.context("no graph of a step of several sequences")?;
                graphs.push((m, g));
                graphs.len() - 1
            }
        };
        // the reads of the step's answers wait for it
        self.gpu.replay_nowait(&graphs[at].1)
    }

    /// The launches of a step of `m` rows.
    fn slots_body(&self, mu: &Multi, st: &State, m: usize) -> Result<()> {
        self.embed(st, m)?;
        self.run_lines(mu, st, m, 0)?;
        self.rmsnorm(&st.x, 0, &self.output_norm, &st.h, 0, m)?;
        let Some(Lin { w: Repr::Pq(head), .. }) = &self.head else { bail!("no block-quantised head") };
        // the head has a form of few rows of its own, whose bits do not depend on their number either
        for at in (0..m).step_by(st.act.few_rows()) {
            let n = (m - at).min(st.act.few_rows());
            crate::pq::matmul(head, (&st.h, (4 * at * self.d) as u64), &st.act, (&mu.logits, (4 * at * self.vocab) as u64), n, self.vocab, false, crate::pq::PqPrec::Int16,
                &|name, bufs, consts, grid, block| self.k(name, bufs, consts, grid, block))?;
        }
        self.k("spec_argmax_rows", &[(&mu.logits, 0), (&mu.picks, 0)], &[self.vocab as u32, self.vocab as u32], [m as u32, 1, 1], [1024, 1, 1])
    }

    /// The recurrence of layer `l` over a run of rows a sequence, its output quantised in `st.act`.
    pub(super) fn gdn_slots(&self, st: &State, l: usize, (dt, a, conv_w, norm): (&CuBuf, &CuBuf, &CuBuf, &CuBuf), four_bit: bool, m: usize) -> Result<()> {
        let mu = self.multi.as_ref().context("no slots to step")?;
        let (conv_bytes, ssm_bytes, _) = self.slot_bytes();
        self.k(if four_bit { "nv4_gdn_step_slots" } else { "gdn_step_slots" }, &[(&st.comb, 0), (st.ssm[l].as_ref().unwrap(), 0), (st.conv[l].as_ref().unwrap(), 0), (conv_w, 0), (dt, 0), (a, 0), (norm, 0),
                                   (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0), (&mu.tab.borrow(), 0), (&mu.cnt, 0), (mu.room.borrow()[l].as_ref().unwrap(), 0)],
               &[self.h_k as u32, self.h_v as u32, (conv_bytes / 4) as u32, (ssm_bytes / 4) as u32, self.eps.to_bits(), mu.pool.get().floats() as u32],
               [self.h_v as u32, m as u32, 1], [1024, 1, 1])
    }

    /// The attention of a run of rows a sequence, its gated output quantised in `st.act`. The card works out
    /// how each row's keys are split.
    pub(super) fn attn_slots(&self, st: &State, (q_norm, k_norm): (&CuBuf, &CuBuf), (kc, vc): (&CuBuf, &CuBuf), four_bit: bool, m: usize) -> Result<()> {
        let mu = self.multi.as_ref().context("no slots to step")?;
        if four_bit {
            let (keys, splits) = self.nv4_splits();
            return self.k("nv4_attn_slots", &[(&st.comb, 0), (q_norm, 0), (k_norm, 0), (&st.rot, 0), (kc, 0), (vc, 0), (&st.po, 0), (&st.pml, 0), (&mu.tab.borrow(), 0), (&mu.cnt, 0), (&st.act.hi, 0)],
                          &[self.n_head as u32, self.n_kv as u32, (self.slot_bytes().2 / self.kv_elem()) as u32, keys, self.eps.to_bits(), (1.0f32 / (self.hd as f32).sqrt()).to_bits()],
                          [self.n_head as u32, splits, m as u32], [256, 1, 1]);
        }
        let (name, slot) = if self.opts.keys8 { ("q35_attn_slots_k8", self.slot_bytes().2) } else { ("q35_attn_slots_h", self.slot_bytes().2 / self.kv_elem()) };
        self.k(name, &[(&st.comb, 0), (q_norm, 0), (k_norm, 0), (&st.rot, 0), (kc, 0), (vc, 0), (&st.po, 0), (&st.pml, 0), (&mu.tab.borrow(), 0), (&mu.cnt, 0),
                                     (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)],
               &[self.n_head as u32, self.n_kv as u32, slot as u32, 0, self.eps.to_bits(), (1.0f32 / (self.hd as f32).sqrt()).to_bits()],
               [m as u32, self.n_kv as u32, self.max_split as u32], [(32 * self.n_head / self.n_kv) as u32, 1, 1])
    }

    /// The largest logits of row `j` of entry `i` of the last step of several sequences, with their
    /// tokens in order; all others are smaller. The rows of a step are searched together.
    pub(super) fn row_top(&self, i: usize, j: usize) -> Result<Option<Vec<(u32, f32)>>> {
        let Some(mu) = &self.multi else { return Ok(None) };
        let Some(row) = mu.rows.borrow().get(i).map(|r| r + j).filter(|&r| r < mu.all.get()) else { return Ok(None) };
        let (m, wide) = (mu.all.get(), 1 + 2 * TOP);
        let mut tops = mu.tops.borrow_mut();
        if tops.is_none() {
            self.k("spec_top_rows", &[(&mu.logits, 0), (&mu.picks, 0), (&mu.top, 0)], &[self.vocab as u32, self.vocab as u32, TOP_WANT as u32, TOP as u32], [m as u32, 1, 1], [1024, 1, 1])?;
            let mut b = vec![0u8; 4 * m * wide];
            self.gpu.read_bytes(&mu.top, 0, &mut b)?;
            *tops = Some(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        }
        let w = &tops.as_ref().unwrap()[row * wide..][..wide];
        let n = w[0] as usize;
        if n == 0 || n > TOP { return Ok(None); }
        let mut out: Vec<(u32, f32)> = (0..n).map(|i| (w[1 + i], f32::from_bits(w[1 + TOP + i]))).collect();
        out.sort_unstable_by_key(|v| v.0);
        Ok(Some(out))
    }

    /// The logits of row `j` of entry `i` of the last step of several sequences.
    pub(super) fn row_logits(&self, i: usize, j: usize) -> Result<Option<Vec<f32>>> {
        let Some(mu) = &self.multi else { return Ok(None) };
        let Some(&row) = mu.rows.borrow().get(i).filter(|&&r| r + j < ROWS) else { return Ok(None) };
        // a megabyte for each sampled token: read where it is used, without a copy
        let mut v = vec![0f32; self.vocab];
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), 4 * v.len()) };
        self.gpu.read_bytes(&mu.logits, (row + j) * self.vocab * 4, bytes)?;
        Ok(Some(v))
    }
}
