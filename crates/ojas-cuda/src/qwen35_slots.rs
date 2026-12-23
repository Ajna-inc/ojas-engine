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

/// Most sequences of a step.
pub(super) const MOST: usize = crate::pq::GEMV_ROWS;
/// Most rows of a step where wide ones are allowed ([`CudaSsm::allow_wide_rows`]), else [`MOST`].
const ROWS: usize = crate::pq::WIDE_ROWS;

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
    /// A slot's rows that are kept beside its state, and a layer's room for those of all slots,
    /// made for the first run of more than a row (one word until then).
    kept: RefCell<Vec<Option<Kept>>>,
    room: RefCell<Vec<Option<CuBuf>>>,
    on: std::cell::Cell<bool>,
    /// The first row that each entry of the last step had.
    rows: RefCell<Vec<usize>>,
    /// Seconds of the last step, and of a layer of a prompt chunk for a row.
    step_s: std::cell::Cell<f64>,
    layer_s: std::cell::Cell<f64>,
}

/// A prompt chunk that waits before layer `next`. Its rows are in `st.x`, their positions in
/// `st.mpos` and `st.ctl`: a step of several sequences uses none of them.
pub(super) struct Paused { pub slot: usize, pub base: usize, pub m: usize, pub mode: u32, pub next: usize, pub ids: Option<Vec<u32>> }

/// Layers a chunk goes through at a time before anything is measured.
const FIRST_LAYERS: usize = 4;

struct Own { x: CuBuf, ids: CuBuf, mpos: CuBuf, ctl: CuBuf }

impl Own {
    fn swap(&mut self, st: &mut State) {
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
        let planar = |w: &Lin| matches!(w.w, Repr::Pq(_));
        let fits = (2..=MOST).contains(&self.opts.slots) && self.ksplit.is_none() && self.hd == 256 && self.kv_elem() == 2 && self.n_rot == 64
            && self.n_head / self.n_kv <= 6 && self.head.as_ref().is_some_and(planar) && self.keeps(MOST)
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
            cnt: self.gpu.upload_bytes(&vec![0u8; 4 * ROWS * self.h_k.max(self.n_kv)])?,
            logits: words(ROWS * self.vocab)?,
            picks: words(ROWS)?,
            graphs: Default::default(),
            kept: RefCell::new(vec![None; self.opts.slots]),
            room: RefCell::new(self.kept_room(0)?),
            on: Default::default(),
            rows: Default::default(),
            step_s: Default::default(),
            layer_s: Default::default(),
        }))
    }

    /// Each recurrent layer's room for the kept rows of `slots` slots.
    fn kept_room(&self, slots: usize) -> Result<Vec<Option<CuBuf>>> {
        self.layers.iter().map(|ly| Ok(match ly.mixer {
            Mixer::Ssm { .. } => Some(self.gpu.alloc_bytes(4 * (slots * self.h_v * kernels::step::KEPT).max(1))?),
            Mixer::Attn { .. } => None,
        })).collect()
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
        self.gpu.write_bytes(&mut mu.tab.borrow_mut(), 0, &u32s_bytes(&[0, 0, 0, 0, pos.saturating_sub(k.base).min(k.rows) as u32, 0, 0, 0]))?;
        let (cb, sb, _) = self.slot_bytes();
        for (l, room) in mu.room.borrow().iter().enumerate() {
            let (Some(s), Some(c), Some(room)) = (&st.ssm[l], &st.conv[l], room) else { continue };
            self.k("gdn_step_settle", &[(s, (slot * sb) as u64), (c, (slot * cb) as u64), (room, (4 * slot * self.h_v * kernels::step::KEPT) as u64), (&mu.tab.borrow(), 0)],
                   &[self.h_k as u32, self.h_v as u32], [self.h_v as u32, 1, 1], [1024, 1, 1])?;
        }
        Ok(())
    }

    /// Whether the launches being issued are those of a step of several sequences.
    pub(super) fn stepping_slots(&self) -> bool { self.multi.as_ref().is_some_and(|m| m.on.get()) }

    /// An unrelated sequence begins in the current slot.
    pub(super) fn begin_sequence(&self) {
        if self.multi.is_some() { CudaSsm::reset_slot(self, self.cur_slot.get()) } else { self.reset() }
    }

    /// Take a chunk through some more layers, about as many as take the time of a step, or through
    /// all that are left when chunks may not stop. How it is cut does not show in its results.
    pub(super) fn run_paused(&self, st: &State, mut p: Paused) -> Result<()> {
        let mu = self.multi.as_ref().context("a chunk waits in a model without slots")?;
        let t0 = std::time::Instant::now();
        let (all, cost) = (self.layers.len(), mu.layer_s.get() * p.m as f64);
        let n = if !self.pause.get() { all } else if cost > 0.0 { ((mu.step_s.get() / cost) as usize).max(1) } else { FIRST_LAYERS };
        let to = (p.next + n).min(all);
        let before = self.cur_slot.replace(p.slot);
        self.span.set(Some((p.next, to)));
        let one = [Seg { rows: 0..p.m, slot: p.slot, base: p.base, ctl: (&st.ctl, 0) }];
        let r = self.run_layers(st, p.m, p.mode, false, &one, &mut |_| Ok(()));
        self.cur_slot.set(before);
        r?;
        if to == all {
            if p.slot == 0 { self.mtp_capture(st, p.base, p.m, p.ids.as_deref())?; } else { self.follow_chunk(st, p.slot, p.base, p.m)?; }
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

    pub(super) fn resume_paused(&self) -> Result<()> {
        let Some(p) = self.paused.borrow_mut().take() else { return Ok(()) };
        self.run_paused(&self.st.borrow(), p)
    }

    /// The chunk that waits is brought to its end: what comes next needs its buffers.
    pub(super) fn finish_paused(&self) -> Result<()> {
        if self.paused.borrow().is_none() { return Ok(()); }
        let on = self.pause.replace(false);
        let r = self.resume_paused();
        self.pause.set(on);
        r
    }

    /// The sequence in `slot` is gone, and with it the chunk of it that waits.
    pub(super) fn drop_paused(&self, slot: usize) {
        self.paused.borrow_mut().take_if(|p| p.slot == slot);
    }

    /// Feed `(slot, token, position)` of each sequence and return the token its logits put first.
    pub(super) fn step_slots(&self, steps: &[(usize, u32, usize)]) -> Result<Vec<u32>> {
        let runs: Vec<Run> = steps.iter().map(|s| Run { slot: s.0, pos: s.2, tokens: std::slice::from_ref(&s.1) }).collect();
        Ok(self.step_runs(&runs)?.into_iter().map(|p| p[0]).collect())
    }

    /// The rows a step of several sequences may have.
    pub fn run_rows(&self) -> usize { if self.multi.is_some() { self.few_rows().min(ROWS) } else { 0 } }

    /// Feed each run's tokens and return, for every row, the token its logits put first. Rows of a
    /// run after its first may turn out wrong: the sequence then goes on at the first wrong one's position.
    pub fn step_runs(&self, runs: &[Run]) -> Result<Vec<Vec<u32>>> {
        let mu = self.multi.as_ref().context("no slots to step")?;
        let m: usize = runs.iter().map(|r| r.tokens.len()).sum();
        ensure!(!runs.is_empty() && m <= self.run_rows(), "{m} rows in a step, room for {}", self.run_rows());
        for (i, r) in runs.iter().enumerate() {
            ensure!(r.slot < self.opts.slots && !r.tokens.is_empty() && r.tokens.iter().all(|&t| (t as usize) < self.vocab) && r.pos + r.tokens.len() <= self.opts.context,
                "slot {}, {:?} at {} is out of range", r.slot, r.tokens, r.pos);
            ensure!(runs[..i].iter().all(|s| s.slot != r.slot), "slot {} twice in a step", r.slot);
        }
        let t0 = std::time::Instant::now();
        let mut order: Vec<usize> = (0..runs.len()).collect();
        order.sort_by_key(|&i| runs[i].slot);
        let fed: Vec<&Run> = order.iter().map(|&i| &runs[i]).collect();
        self.follow_runs(&fed.iter().map(|r| (r.slot, r.pos, r.tokens.len())).collect::<Vec<_>>())?;
        if fed.iter().any(|r| r.tokens.len() > 1) && mu.room.borrow().iter().flatten().any(|b| b.len() <= 4) {
            let room = self.kept_room(self.opts.slots)?;
            mu.graphs.borrow_mut().clear(); // recorded with the old one
            *mu.room.borrow_mut() = room;
        }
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
        let mut tm = self.timing.borrow_mut();
        mu.step_s.set(t0.elapsed().as_secs_f64());
        tm.decode_s += mu.step_s.get();
        tm.decode_tokens += runs.len();
        Ok(out)
    }

    /// The table's lines of a run, and what is kept of its slot from here on.
    fn lines(r: &Run, kept: &mut Option<Kept>) -> Vec<u32> {
        let (pos, m) = (r.pos, r.tokens.len());
        let mut run = [pos as u32, (pos + m) as u32, r.slot as u32, 0, 0, 0, 1, 0];
        let had = *kept;
        if m > 1 || had.is_some() {
            // as in `CudaSsm::feed`
            let (base, count) = had.map_or((pos, 0), |k| (k.base, pos.saturating_sub(k.base).min(k.rows)));
            let write = count >= 8 || count + m > kernels::step::KEPT_ROWS;
            run[3..7].copy_from_slice(&[1, count as u32, write as u32, had.is_none() as u32]);
            *kept = Some(if write { Kept { base: pos, rows: m, open: m > 1 } } else { Kept { base, rows: count + m, open: m > 1 } });
        }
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
            let words = |f: &dyn Fn(&Run) -> Vec<u32>| u32s_bytes(&fed.iter().flat_map(|r| f(r)).collect::<Vec<u32>>());
            self.gpu.write_bytes(&mut st.ids, 0, &words(&|r| r.tokens.to_vec()))?;
            self.gpu.write_bytes(&mut st.mpos, 0, &words(&|r| (r.pos..r.pos + r.tokens.len()).flat_map(|p| [p as u32, p as u32, p as u32, 0]).collect()))?;
            let mut kept = mu.kept.borrow_mut();
            let tab: Vec<u32> = fed.iter().flat_map(|r| Self::lines(r, &mut kept[r.slot])).collect();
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
        self.gpu.replay(&graphs[at].1)
    }

    /// The launches of a step of `m` rows.
    fn slots_body(&self, mu: &Multi, st: &State, m: usize) -> Result<()> {
        let tab = mu.tab.borrow();
        // slots and positions come from the table
        let segs: Vec<Seg> = (0..m).map(|r| Seg { rows: r..r + 1, slot: r, base: 0, ctl: (&tab, (4 * LINE * r) as u64) }).collect();
        self.embed(st, m)?;
        mu.on.set(true);
        let r = self.run_layers(st, m, 0, true, &segs, &mut |_| Ok(()));
        mu.on.set(false);
        r?;
        self.rmsnorm(&st.x, 0, &self.output_norm, &st.h, 0, m)?;
        self.mm(st, (&st.h, 0), self.head.as_ref().context("no head")?, &mu.logits, m, false)?;
        self.k("spec_argmax_rows", &[(&mu.logits, 0), (&mu.picks, 0)], &[self.vocab as u32, self.vocab as u32], [m as u32, 1, 1], [1024, 1, 1])
    }

    /// The recurrence of layer `l` over a run of rows a sequence, its output quantised in `st.act`.
    pub(super) fn gdn_slots(&self, st: &State, l: usize, (dt, a, conv_w, norm): (&CuBuf, &CuBuf, &CuBuf, &CuBuf), m: usize) -> Result<()> {
        let mu = self.multi.as_ref().context("no slots to step")?;
        let (conv_bytes, ssm_bytes, _) = self.slot_bytes();
        self.k("gdn_step_slots", &[(&st.comb, 0), (st.ssm[l].as_ref().unwrap(), 0), (st.conv[l].as_ref().unwrap(), 0), (conv_w, 0), (dt, 0), (a, 0), (norm, 0),
                                   (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0), (&mu.tab.borrow(), 0), (&mu.cnt, 0), (mu.room.borrow()[l].as_ref().unwrap(), 0)],
               &[self.h_k as u32, self.h_v as u32, (conv_bytes / 4) as u32, (ssm_bytes / 4) as u32, self.eps.to_bits()],
               [self.h_v as u32, m as u32, 1], [1024, 1, 1])
    }

    /// The attention of a run of rows a sequence, its gated output quantised in `st.act`. The card works out
    /// how each row's keys are split.
    pub(super) fn attn_slots(&self, st: &State, (q_norm, k_norm): (&CuBuf, &CuBuf), (kc, vc): (&CuBuf, &CuBuf), m: usize) -> Result<()> {
        let mu = self.multi.as_ref().context("no slots to step")?;
        self.k("q35_attn_slots_h", &[(&st.comb, 0), (q_norm, 0), (k_norm, 0), (&st.rot, 0), (kc, 0), (vc, 0), (&st.po, 0), (&st.pml, 0), (&mu.tab.borrow(), 0), (&mu.cnt, 0),
                                     (&st.act.hi, 0), (&st.act.lo, 0), (&st.act.meta, 0)],
               &[self.n_head as u32, self.n_kv as u32, (self.slot_bytes().2 / self.kv_elem()) as u32, 0, self.eps.to_bits(), (1.0f32 / (self.hd as f32).sqrt()).to_bits()],
               [m as u32, self.n_kv as u32, self.max_split as u32], [(32 * self.n_head / self.n_kv) as u32, 1, 1])
    }

    /// The logits of the first row of entry `i` of the last step of several sequences.
    pub(super) fn row_logits(&self, i: usize) -> Result<Option<Vec<f32>>> {
        let Some(mu) = &self.multi else { return Ok(None) };
        let Some(&row) = mu.rows.borrow().get(i) else { return Ok(None) };
        let mut b = vec![0u8; self.vocab * 4];
        self.gpu.read_bytes(&mu.logits, row * self.vocab * 4, &mut b)?;
        Ok(Some(bytes_f32(&b)))
    }
}
