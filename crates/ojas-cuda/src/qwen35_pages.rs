//! Memory for the keys and values of a model with slots, by pages: a slot has those its sequence
//! has reached, and its recurrent state if it ever had one. A sequence is admitted only if the card has room for all it may still reach, beside
//! what the others may ([`CudaSsm::hold`]), so none stops for want of memory in the middle of an answer.
//!
//! An ended sequence leaves its pages where they are, for the next one in its slot. They go to
//! another slot when the card has no more.

use super::*;
use crate::paged::{Page, Reserved, PAGE};

/// Bytes of the card that no sequence is promised, for what is allocated while the model runs: half of them for
/// recorded steps and the like, and at least half for pools of kept rows that grow. Promised
/// pages may come from them: by then that has been allocated.
const SPARE: usize = 512 << 20;
/// Rows past those fed for which a slot has room: a block of drafts is written there.
const AHEAD: usize = 64;

/// What a slot has of its keys.
#[derive(Clone, Copy, Default)]
struct Held {
    /// Rows that have pages.
    rows: usize,
    /// Rows its sequence may reach, as far as they were asked for.
    most: usize,
    /// Whether a sequence is in it.
    live: bool,
    /// Whether its recurrent state has pages.
    state: bool,
}

pub(super) struct KeyPages {
    slots: Vec<Held>,
    spare: Vec<Page>,
    /// Pages taken from the card, and how many may be.
    made: usize,
    limit: usize,
}

impl Drop for KeyPages {
    fn drop(&mut self) { for p in self.spare.drain(..) { crate::paged::release(p); } }
}

impl KeyPages {
    pub(super) fn new(slots: usize) -> KeyPages { KeyPages { slots: vec![Held::default(); slots], spare: Vec::new(), made: 0, limit: usize::MAX } }
}

/// The parts of a buffer of `len` bytes that hold the first `rows` of `context` rows of `slot`.
fn parts(len: usize, slots: usize, context: usize, slot: usize, rows: usize) -> std::ops::Range<usize> {
    let slot_bytes = len / slots;
    let bytes = slot_bytes / context * rows.min(context);
    if bytes == 0 { return 0..0; }
    slot * slot_bytes / PAGE..(slot * slot_bytes + bytes).div_ceil(PAGE)
}

/// Addresses for a cache of `len` bytes with pages to come, or the whole of it where that does not work.
pub(super) fn key_buffer(gpu: &CudaGpu, len: usize, slots: usize) -> Result<CuBuf> {
    let whole = slots < 2 || std::env::var("OJAS_KEYS_WHOLE").is_ok_and(|v| v == "1");
    match if whole { None } else { gpu.reserve(len) } { Some(b) => Ok(b), None => gpu.alloc_bytes(len) }
}

impl CudaSsm {
    /// Every buffer that has pages, with its bytes and the rows they are for: a state is whole from the first row on.
    fn each_cache(&self, st: &State, f: &mut dyn FnMut(&Reserved, usize, usize) -> Result<()>) -> Result<()> {
        for b in st.ssm.iter().flatten() { if let Some(r) = b.reserve_of() { f(r, b.len(), 1)?; } }
        let own = st.kc.iter().chain(&st.vc).flatten();
        let drafts = self.dflash.iter().flat_map(|d| d.caches());
        for b in own.chain(drafts) { if let Some(r) = b.reserve_of() { f(r, b.len(), self.opts.context)?; } }
        Ok(())
    }

    /// Rows with pages for a sequence that has reached `rows`.
    fn with_room(&self, rows: usize) -> usize { (rows + AHEAD).next_multiple_of(256).min(self.opts.context) }

    /// Pages the card may still give, with `kept` bytes of it for something else.
    fn pages_left(&self, keys: &KeyPages, kept: usize) -> Result<usize> {
        Ok((self.gpu.mem_info()?.0.saturating_sub(kept) / PAGE).min(keys.limit.saturating_sub(keys.made)))
    }

    /// Let keys and values take at most `bytes` of the card, where they come by pages.
    pub fn limit_key_memory(&self, bytes: usize) { if let Some(k) = &self.keys { k.borrow_mut().limit = bytes / PAGE; } }

    /// The draft model's caches are new and empty.
    pub(super) fn keys_changed(&self) { if let Some(k) = &self.keys { for h in &mut k.borrow_mut().slots { h.rows = 0; } } }

    /// Pages for the first `rows` rows of `slot`, which are about to be written.
    pub(super) fn grow(&self, slot: usize, rows: usize) -> Result<()> { if self.keys.is_some() { self.grow_in(&self.st.borrow(), slot, rows) } else { Ok(()) } }

    pub(super) fn grow_in(&self, st: &State, slot: usize, rows: usize) -> Result<()> {
        let Some(keys) = &self.keys else { return Ok(()) };
        let mut keys = keys.borrow_mut();
        keys.slots[slot].live = true;
        let want = self.with_room(rows);
        if keys.slots[slot].rows >= want && keys.slots[slot].state { return Ok(()); }
        let slots = self.opts.slots;
        let mut short = 0;
        self.each_cache(st, &mut |r, len, context| { short += parts(len, slots, context, slot, want).filter(|&i| !r.has(i)).count(); Ok(()) })?;
        // pages of the card first, while it has some to spare; then those of slots without a sequence
        let mut fresh = Vec::new();
        if short > keys.spare.len() {
            let free = self.pages_left(&keys, 0)?;
            while fresh.len() < free.min(short - keys.spare.len()) { match self.gpu.new_page() { Some(p) => { keys.made += 1; fresh.push(p) } None => break } }
        }
        if short > keys.spare.len() + fresh.len() { self.reclaim(st, &mut keys, slot, want)?; }
        let have = keys.spare.len() + fresh.len();
        if short > have {
            for p in fresh { keys.made -= 1; crate::paged::release(p); }
            bail!("no memory for {rows} rows of slot {slot}: {short} pages of 2 MB needed, {have} left");
        }
        let r = self.each_cache(st, &mut |r, len, context| {
            for i in parts(len, slots, context, slot, want) {
                if r.has(i) { continue; }
                let (page, new) = match keys.spare.pop() { Some(p) => (p, false), None => (fresh.pop().context("fewer pages than counted")?, true) };
                if let Err(e) = r.map(i, page, new) { if new { fresh.push(page) } else { keys.spare.push(page) } return Err(e); }
            }
            Ok(())
        });
        for p in fresh { keys.made -= 1; crate::paged::release(p); }
        r?;
        keys.slots[slot].rows = want;
        // what lies in the pages is another's
        if !std::mem::replace(&mut keys.slots[slot].state, true) { self.zero_state(st, slot)?; }
        Ok(())
    }

    /// Take the pages of the slots without a sequence, but those that `slot` needs for `want` rows.
    fn reclaim(&self, st: &State, keys: &mut KeyPages, slot: usize, want: usize) -> Result<()> {
        self.gpu.sync()?;
        let slots = self.opts.slots;
        let KeyPages { slots: held, spare, .. } = keys;
        self.each_cache(st, &mut |r, len, context| {
            // slots share a page where their rows do not end with one
            let used: Vec<_> = (0..slots).filter(|&s| held[s].live).map(|s| parts(len, slots, context, s, if s == slot { want } else { held[s].rows })).collect();
            for i in 0..len.div_ceil(PAGE) { if !used.iter().any(|u| u.contains(&i)) { spare.extend(r.unmap(i)?); } }
            Ok(())
        })?;
        for h in held.iter_mut().filter(|h| !h.live) { (h.rows, h.state) = (0, false); }
        Ok(())
    }

    /// Let the card have the pages of all slots without a sequence.
    pub(super) fn give_back(&self, st: &State) -> Result<()> {
        let Some(keys) = &self.keys else { return Ok(()) };
        let mut keys = keys.borrow_mut();
        let rows = keys.slots[0].rows.max(1);
        self.reclaim(st, &mut keys, 0, rows)?;
        for p in std::mem::take(&mut keys.spare) { keys.made -= 1; crate::paged::release(p); }
        Ok(())
    }

    fn zero_state(&self, st: &State, slot: usize) -> Result<()> {
        let n = self.slot_bytes().1;
        for r in st.ssm.iter().flatten().filter_map(CuBuf::reserve_of) { r.clear(slot * n..(slot + 1) * n)?; }
        Ok(())
    }

    /// Zero a slot's recurrent state. Without pages it is zeroed when it gets them.
    pub(super) fn clear_state(&self, st: &mut State, slot: usize) -> Result<()> {
        if self.keys.as_ref().is_some_and(|k| k.borrow().slots[slot].state) { self.zero_state(st, slot)?; }
        let n = self.slot_bytes().1;
        for b in st.ssm.iter_mut().flatten().filter(|b| b.reserve_of().is_none()) { self.gpu.clear(b, slot * n..(slot + 1) * n)?; }
        Ok(())
    }

    /// Whether the card has room for a sequence of up to `rows` rows in `slot`, beside all that the
    /// others may reach. If so it is kept for it, until [`Self::let_go`].
    pub(super) fn hold(&self, slot: usize, rows: usize) -> Result<bool> {
        let Some(keys) = &self.keys else { return Ok(true) };
        let st = self.st.borrow();
        let mut keys = keys.borrow_mut();
        let slots = self.opts.slots;
        let most: Vec<usize> = keys.slots.iter().enumerate().map(|(s, h)| if s == slot { self.with_room(rows) } else if h.live { h.most.max(h.rows) } else { 0 }).collect();
        let (mut need, mut idle) = (0, 0);
        self.each_cache(&st, &mut |r, len, context| {
            let wanted: Vec<_> = (0..slots).map(|s| parts(len, slots, context, s, most[s])).collect();
            for i in 0..len.div_ceil(PAGE) {
                match (wanted.iter().any(|w| w.contains(&i)), r.has(i)) { (true, false) => need += 1, (false, true) => idle += 1, _ => {} }
            }
            Ok(())
        })?;
        let have = keys.spare.len() + idle;
        if need > have && need - have > self.pages_left(&keys, SPARE.max(SPARE / 2 + self.kept_to_come()))? { return Ok(false); }
        // pages that a longer sequence before it left were counted as free, and so they are for others
        let h = &mut keys.slots[slot];
        *h = Held { rows: h.rows.min(most[slot]), most: most[slot], live: true, state: h.state };
        Ok(true)
    }

    /// The sequence in `slot` has ended.
    pub(super) fn let_go(&self, slot: usize) {
        let Some(keys) = &self.keys else { return };
        if self.waits(slot) { return; }
        // rows of it that wait for the draft model are not taken in any more, nor any that may be taken back
        if slot == 0 { self.follow_tip(0); self.pending.set(None); self.kept.set(None); }
        self.forget_kept(Some(slot));
        let h = &mut keys.borrow_mut().slots[slot];
        (h.live, h.most) = (false, 0);
    }

    /// Bytes of memory behind the keys, values and recurrent states, and those that all slots would take.
    pub fn key_memory(&self) -> (usize, usize) {
        let st = self.st.borrow();
        let drafts = self.dflash.iter().flat_map(|d| d.caches());
        st.kc.iter().chain(&st.vc).chain(&st.ssm).flatten().chain(drafts).fold((0, 0), |(a, all), b| match b.reserve_of() {
            Some(r) => (a + PAGE * (0..b.len().div_ceil(PAGE)).filter(|&i| r.has(i)).count(), all + b.len()),
            None => (a + b.len(), all + b.len()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{parts, PAGE};

    #[test]
    fn slots_take_the_pages_their_rows_are_in() {
        // four slots of 1,500 rows of 2 KB: a slot begins in the middle of a page
        let len = 4 * 1500 * 2048;
        assert_eq!(parts(len, 4, 1500, 0, 0), 0..0);
        assert_eq!(parts(len, 4, 1500, 0, 1024), 0..1);
        assert_eq!(parts(len, 4, 1500, 0, 1025), 0..2);
        assert_eq!(parts(len, 4, 1500, 1, 1), 1..2);
        assert_eq!(parts(len, 4, 1500, 1, 9999), 1..3);
        assert_eq!(parts(len, 4, 1500, 3, 1500).end, len.div_ceil(PAGE));
    }
}
