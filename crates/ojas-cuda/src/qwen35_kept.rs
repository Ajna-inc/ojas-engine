//! Where the rows that a step may take back lie until it is known which of them count: one pool a
//! recurrent layer for all slots. A step has rows for a few drafts a sequence, so a slot has room for its own
//! last run and some rows before it, not for the longest run there can be. What a slot keeps is
//!
//! * a line of [`KEY`] floats for every row since its state was last written: the update the row makes;
//! * a line of [`TAP`] floats for the three rows before the last run and each row of it: the inputs of
//!   the convolution, of which the next run reads the three before it.
//!
//! Either kind has an end of the pool of its own, so that all lines of inputs lie a whole number of them apart: a
//! run may then write its new ones over its old ones, since a thread has read its column before it writes it.
//!
//! Where there is little room a state is written more often, which changes no bits. Where there is none
//! the pool grows.

use super::slots::Multi;
use super::*;
use kernels::slots::{KEY, TAP};
use kernels::step::KEPT_ROWS;

/// Rows of updates that a state is spared for a while, beside those of the run.
const LATER: usize = 6;

/// Lines of one kind that belong to a slot, from the `at`-th on.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Part { at: usize, len: usize }

impl Part { fn meets(&self, o: &Part) -> bool { self.at < o.at + o.len && o.at < self.at + self.len } }

/// Rows of a slot that are kept beside its state, which is that before position `base`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rows {
    base: usize,
    rows: usize,
    /// The last run: its position, and how many of the rows are its.
    last: usize,
    run: usize,
    /// Which rows of the last run count is not known yet.
    pub open: bool,
    keys: Part,
    taps: Part,
}

impl Rows {
    /// How many rows count if the sequence goes on at `pos`, and how many of the last run.
    fn count(&self, pos: usize) -> (usize, usize) { (pos.saturating_sub(self.base).min(self.rows), pos.saturating_sub(self.last).min(self.run)) }

    /// The words of `gdn_slots_settle`.
    pub fn settle(&self, pos: usize, size: Size) -> [u32; 4] {
        let (rows, last) = self.count(pos);
        [size.key_at(self.keys), size.tap_at(self.taps), rows as u32, last as u32]
    }
}

/// What there was no room for.
#[derive(Clone, Copy, Debug)]
pub(super) enum Kind { Keys, Taps }

/// The lines of either kind in a value head's pool.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub(super) struct Size { keys: usize, taps: usize }

impl Size {
    /// What a pool begins with for `slots` slots: what most steps take, and it grows for the others. More than
    /// sixteen sequences share the rows of a step that sixteen have, and so have shorter runs.
    fn first(slots: usize) -> Size {
        let (n, more) = (slots.min(16), slots.saturating_sub(16));
        Size { keys: 5 * n + 3 * more + 8, taps: 6 * n + 4 * more + 8 }
    }
    /// What it may well grow to, by the steps of a server in the test below.
    fn likely(slots: usize) -> Size {
        let (n, more) = (slots.min(16), slots.saturating_sub(16));
        Size { keys: 11 * n + 8 * more + 8, taps: 14 * n + 6 * more + 8 }
    }
    fn more(self, of: Kind) -> Size { match of { Kind::Keys => Size { keys: self.keys * 5 / 4, ..self }, Kind::Taps => Size { taps: self.taps * 5 / 4, ..self } } }
    pub fn floats(self) -> usize { self.keys * KEY + self.taps * TAP }
    fn key_at(self, p: Part) -> u32 { (p.at * KEY) as u32 }
    fn tap_at(self, p: Part) -> u32 { (self.keys * KEY + p.at * TAP) as u32 }
}

/// The first `len` free lines of `size` with these parts taken.
fn find(taken: &[Part], size: usize, len: usize) -> Option<Part> {
    let mut at = 0;
    while at + len <= size {
        let p = Part { at, len };
        match taken.iter().filter(|t| t.meets(&p)).map(|t| t.at + t.len).max() { Some(end) => at = end, None => return Some(p) }
    }
    None
}

/// The table's lines for runs `(slot, position, rows)` of a step, and what is kept after it, in a pool
/// of `size`. The kind that does not fit if one does not.
pub(super) fn plan(runs: &[(usize, usize, usize)], kept: &[Option<Rows>], size: Size) -> std::result::Result<(Vec<u32>, Vec<Option<Rows>>), Kind> {
    let mut now = kept.to_vec();
    // all runs are read and written at once: what one leaves is not free for another before the next step
    let mut left: Vec<Rows> = Vec::new();
    let mut tab = Vec::new();
    for &(slot, pos, m) in runs {
        let mut run = [pos as u32, (pos + m) as u32, slot as u32, 0, 0, 0, 1, 0];
        let mut own = [0u32; 4];
        let had = now[slot];
        if m > 1 || had.is_some() {
            let others = || now.iter().enumerate().filter(|(s, _)| *s != slot).filter_map(|(_, r)| r.as_ref()).chain(&left);
            let (keys_of, taps_of): (Vec<Part>, Vec<Part>) = others().map(|r| (r.keys, r.taps)).unzip();
            let (count, last) = had.map_or((0, 0), |h| h.count(pos));
            let write = had.is_some_and(|h| count >= 8 || count + m > h.keys.len);
            // a run has read what it kept before it writes new rows, which may lie on the old ones
            let place = |taken: &[Part], size: usize, own: Option<Part>, many: usize, few: usize| match own {
                Some(p) if p.len >= many && p.len <= many + 4 => Some(p),
                _ => find(taken, size, many).or(own.filter(|p| p.len >= few)).or_else(|| find(taken, size, few)),
            };
            let keys = match had {
                Some(h) if !write => h.keys,
                _ => place(&keys_of, size.keys, had.map(|h| h.keys), (m + LATER).min(KEPT_ROWS), m).ok_or(Kind::Keys)?,
            };
            let taps = place(&taps_of, size.taps, had.map(|h| h.taps), (m + 3).max(6), m + 3).ok_or(Kind::Taps)?;
            run[3..7].copy_from_slice(&[1, count as u32, write as u32, had.is_none() as u32]);
            run[7] = size.key_at(had.map_or(keys, |h| h.keys));
            own = [size.key_at(keys), size.tap_at(had.map_or(taps, |h| h.taps)), size.tap_at(taps), last as u32];
            left.extend(had);
            let (base, rows) = match had { Some(h) if !write => (h.base, count + m), _ => (pos, m) };
            now[slot] = Some(Rows { base, rows, last: pos, run: m, open: m > 1, keys, taps });
        }
        for j in 0..m {
            tab.extend(run);
            tab.extend([pos as u32, (pos + j + 1) as u32, slot as u32, j as u32]);
            tab.extend(own);
        }
    }
    Ok((tab, now))
}

/// Steps of several sequences after which slot 0 is taken not to go on by itself soon.
const LONE_GONE: usize = 64;

/// What `gdn_step_keep` keeps the rows of slot 0 in when it is stepped by itself, a recurrent layer.
pub(super) fn lone(gpu: &CudaGpu, layers: &[Layer], h_v: usize) -> Result<Vec<Option<CuBuf>>> {
    layers.iter().map(|ly| Ok(match ly.mixer { Mixer::Ssm { .. } => Some(gpu.alloc_bytes(4 * h_v * kernels::step::KEPT)?), _ => None })).collect()
}

impl CudaSsm {
    /// Slot 0 is about to go on by itself: the memory for its rows, if it is gone.
    pub(super) fn lone_rows(&self, st: &mut State) -> Result<()> {
        if let Some(mu) = &self.multi { mu.since_lone.set(0); }
        if !st.kept.is_empty() { return Ok(()); }
        st.kept = match lone(&self.gpu, &self.layers, self.h_v) {
            Ok(b) => b,
            // the pages of sequences that have ended
            Err(_) => { self.give_back(st)?; lone(&self.gpu, &self.layers, self.h_v)? }
        };
        Ok(())
    }

    /// A step of several sequences: once there were many of them, and nothing is in it, that memory is free
    /// for others.
    pub(super) fn lone_rows_idle(&self, mu: &Multi, st: &mut State) -> Result<()> {
        mu.since_lone.set(mu.since_lone.get() + 1);
        if mu.since_lone.get() < LONE_GONE || st.kept.is_empty() || self.kept.get().is_some() { return Ok(()); }
        self.gpu.sync()?;
        // recorded with it
        *self.graph.borrow_mut() = None;
        if let Some(s) = &self.steps { s.forget(); }
        st.kept.clear();
        Ok(())
    }

    /// Bytes of the pools of kept rows, in all layers.
    pub fn kept_memory(&self) -> usize { self.multi.as_ref().map_or(0, |mu| self.pool_bytes(mu.pool.get())) }

    fn pool_bytes(&self, size: Size) -> usize { 4 * size.floats() * self.h_v * self.layers.iter().filter(|ly| matches!(ly.mixer, Mixer::Ssm { .. })).count() }

    /// Bytes that the pools may still take.
    pub(super) fn kept_to_come(&self) -> usize {
        match &self.multi { Some(mu) if self.has_dflash() => self.pool_bytes(Size::likely(self.opts.slots)).saturating_sub(self.pool_bytes(mu.pool.get())), _ => 0 }
    }

    /// Pools of `size`, with what the old ones hold.
    fn kept_pool(&self, mu: &Multi, size: Size) -> Result<()> {
        let (old, live) = (mu.pool.get(), mu.kept.borrow().iter().any(Option::is_some));
        for b in mu.room.borrow_mut().iter_mut().flatten() {
            let new = self.gpu.alloc_bytes(4 * size.floats() * self.h_v)?;
            if live {
                let (to, from) = (self.gpu.device_ptr(&new), self.gpu.device_ptr(b));
                let at = |p: u64, s: Size, h: usize, first: usize| p + 4 * (h * s.floats() + first) as u64;
                let tab: Vec<u64> = (0..self.h_v).flat_map(|h| [
                    at(to, size, h, 0), at(from, old, h, 0), (old.keys * KEY) as u64,
                    at(to, size, h, size.keys * KEY), at(from, old, h, old.keys * KEY), (old.taps * TAP) as u64,
                ]).collect();
                let tab = self.gpu.upload_bytes(&tab.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<u8>>())?;
                self.k("copy_regions", &[(&tab, 0)], &[], [blocks(old.floats(), 256).min(256), 2 * self.h_v as u32, 1], [256, 1, 1])?;
                self.gpu.sync()?;
            }
            *b = new;
        }
        mu.pool.set(size);
        mu.graphs.borrow_mut().clear(); // recorded with the old ones
        Ok(())
    }

    /// The table of a step of `runs`, after which the slots keep what they do. Pools grow if they have to.
    pub(super) fn kept_lines(&self, mu: &Multi, runs: &[(usize, usize, usize)]) -> Result<Vec<u32>> {
        for &(slot, pos, _) in runs {
            // the inputs before earlier rows are gone. A position before all kept rows is no way back to one of
            // them: whoever feeds it wants the state as it stands
            if let Some(k) = &mu.kept.borrow()[slot] { ensure!(pos < k.base || pos >= k.last, "slot {slot} goes on at {pos}, before its last run at {}", k.last); }
        }
        if mu.pool.get() == Size::default() && runs.iter().any(|r| r.2 > 1) { self.kept_pool(mu, Size::first(self.opts.slots))?; }
        loop {
            let made = plan(runs, &mu.kept.borrow(), mu.pool.get());
            match made {
                Ok((tab, now)) => {
                    *mu.kept.borrow_mut() = now;
                    return Ok(tab);
                }
                Err(kind) => self.kept_pool(mu, mu.pool.get().more(kind))?,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_rows_never_lie_on_each_other() {
        let mut x = 7u64;
        let mut of = |n: usize| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as usize % n };
        let (mut writes, mut spared, mut full) = (0, 0, 0);
        for slots in [2usize, 8, 16, 32] {
            let mut size = Size::first(slots);
            let mut kept: Vec<Option<Rows>> = vec![None; slots];
            let mut pos = vec![0usize; slots];
            for step in 0..3000 {
                let mut room = [16, 32][of(2)];
                let mut runs = Vec::new();
                for s in 0..slots {
                    if of(9) == 0 { kept[s] = None; pos[s] = of(50); }
                    if room == 0 || of(8) == 0 { continue; }
                    let m = 1 + of(if step % 50 == 0 { 16 } else { 5 }).min(room - 1);
                    // the first row counts, and some of the others
                    if let Some(k) = &kept[s] { pos[s] = k.last + 1 + of(k.run); }
                    runs.push((s, pos[s], m));
                    room -= m;
                }
                let (tab, now) = loop { match plan(&runs, &kept, size) { Ok(p) => break p, Err(kind) => { size = size.more(kind); full += 1; } } };
                for (all, end) in [(now.iter().flatten().map(|k| k.keys).collect::<Vec<_>>(), size.keys), (now.iter().flatten().map(|k| k.taps).collect(), size.taps)] {
                    for (i, p) in all.iter().enumerate() { assert!(p.at + p.len <= end && all[..i].iter().all(|q| !q.meets(p)), "{p:?} of {all:?}"); }
                }
                let mut at = 0;
                for &(s, p, m) in &runs {
                    let line = &tab[16 * at..][..16];
                    at += m;
                    let (Some(k), had) = (&now[s], &kept[s]) else { assert!(m == 1 && line[3] == 0); continue };
                    assert!(k.rows <= k.keys.len && m + 3 <= k.taps.len && k.last == p && k.run == m);
                    if let Some(h) = had {
                        let (rows, last) = h.count(p);
                        assert_eq!((line[4], line[5] == 1, line[6], line[7], line[13], line[15]), (rows as u32, k.base == p, 0, size.key_at(h.keys), size.tap_at(h.taps), last as u32));
                        // other runs of the step write nowhere that this one reads
                        for &(o, ..) in runs.iter().filter(|r| r.0 != s) { for w in &now[o] { assert!(!w.keys.meets(&h.keys) && !w.taps.meets(&h.taps)); } }
                        if line[5] == 1 { writes += 1 } else { assert!(k.keys == h.keys && k.base == h.base); spared += 1 }
                    }
                }
                kept = now;
            }
        }
        assert!(writes > 1000 && spared > 1000 && full < 40, "{writes} {spared} {full}");
    }

    /// Steps as a server makes them: every slot has a row, and the likeliest drafts the others.
    #[test]
    fn a_server_takes_less_than_the_longest_run_a_slot() {
        let mut x = 11u64;
        let mut of = |n: usize| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as usize % n };
        for (slots, rows) in [(2usize, 16usize), (4, 16), (8, 16), (12, 24), (16, 32), (24, 32), (32, 32)] {
            let mut size = Size::first(slots);
            let (mut kept, mut pos): (Vec<Option<Rows>>, Vec<usize>) = (vec![None; slots], vec![100; slots]);
            let (mut writes, mut runs_made) = (0, 0);
            for _ in 0..4000 {
                // some texts are easy to follow and take long drafts
                let mut m = vec![1usize; slots];
                for _ in slots..rows { let s = if of(3) == 0 { of(slots) } else { of(slots.div_ceil(3)) }; if m[s] < 8 { m[s] += 1; } }
                let runs: Vec<_> = (0..slots).map(|s| {
                    if let Some(k) = &kept[s] { pos[s] = k.last + 1 + (0..k.run - 1).take_while(|_| of(4) > 0).count(); }
                    (s, pos[s], m[s])
                }).collect();
                let (tab, now) = loop { match plan(&runs, &kept, size) { Ok(p) => break p, Err(kind) => size = size.more(kind) } };
                let mut at = 0;
                for r in &runs { writes += tab[16 * at + 5]; runs_made += 1; at += r.2; }
                kept = now;
            }
            println!("{slots} slots: {:?} -> {size:?}, {:.1} MB a slot, a state written every {:.1} steps", Size::first(slots), size.floats() as f64 * 48.0 * 48.0 * 4.0 / slots as f64 / 1e6, runs_made as f64 / writes as f64);
            let likely = Size::likely(slots);
            assert!(size.keys <= likely.keys && size.taps <= likely.taps, "{slots} slots: {size:?} of {likely:?}");
            let whole = slots * (KEPT_ROWS * KEY + (KEPT_ROWS + 3) * TAP);
            assert!(size.floats() < whole * if slots < 8 { 100 } else { 75 } / 100, "{slots} slots: {} of {whole}", size.floats());
        }
    }
}
