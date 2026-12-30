//! Parts of a prompt's chunk that keep to a time, and a second pass for a short prompt that comes while
//! the chunk of another waits between two layers.
//!
//! A chunk stops after any layer (`CudaSsm::run_paused`), and where it does shows nowhere in its results, so
//! a part is made shorter by its layers and never by its rows: other rows would be other sums. What each layer
//! takes is remembered by the size of its chunk. What follows the last layer, the draft model's keys, counts as
//! one more layer.
//!
//! The second pass has a residual, ids, positions and tapped rows of its own, which change places with those of
//! the first while [`CudaSsm::set_aside`] is on. All other buffers of a chunk are used up within a layer.

use super::slots::{Multi, Own, Paused};
use super::*;
use std::cell::Cell;
use std::time::{Duration, Instant};

/// Rows of the second pass.
const ROWS: usize = 512;

#[derive(Default)]
pub(super) struct Parts {
    /// Seconds a part may take; 0 = as the steps' times say.
    within: Cell<f64>,
    /// Whether a part has a layer though it takes longer.
    some: Cell<bool>,
    /// Seconds of a layer by its number and the chunk's size, a power of two.
    took: RefCell<Vec<[f64; 16]>>,
    second: RefCell<Option<Second>>,
    /// What of the pass that is not in the first's place waits.
    other: RefCell<Option<Paused>>,
    on: Cell<bool>,
}

struct Second { own: Own, ring: CuBuf, rows: usize }

impl Parts {
    pub fn timed(&self) -> bool { self.within.get() > 0.0 }
    /// Whether the second pass has the first's place.
    pub fn aside(&self) -> bool { self.on.get() }

    /// Seconds that layer `l` of a chunk of this size takes: what it took, or else the most any did.
    fn guess(&self, l: usize, size: usize) -> Option<f64> {
        let took = self.took.borrow();
        let own = took.get(l).map_or(0.0, |t| t[size]);
        Some(if own > 0.0 { own } else { took.iter().map(|t| t[size]).fold(0.0, f64::max) }).filter(|&s| s > 0.0)
    }

    /// The layers `at` took `s` seconds together.
    fn note(&self, at: std::ops::Range<usize>, size: usize, s: f64) {
        let guessed: Vec<f64> = at.clone().map(|l| self.guess(l, size).unwrap_or(1.0)).collect();
        let all: f64 = guessed.iter().sum();
        let mut took = self.took.borrow_mut();
        if took.len() < at.end { took.resize(at.end, [0.0; 16]); }
        for (l, g) in at.zip(guessed) {
            let (t, new) = (&mut took[l][size], s * g / all);
            *t = if *t > 0.0 { 0.5 * (*t + new) } else { new };
        }
    }

    /// How many layers from `next` on, of `end`, are begun with `left` seconds to go: the `first` in any
    /// case, then as many as take well under what is left, whose time is measured before the next.
    fn layers(&self, next: usize, end: usize, size: usize, left: f64, first: bool) -> usize {
        let Some(one) = self.guess(next, size) else { return first as usize };
        if !first && one > left { return 0; }
        let (mut n, mut all) = (1, one);
        while next + n < end {
            let Some(g) = self.guess(next + n, size) else { break };
            all += g;
            if all > 0.75 * left { break; }
            n += 1;
        }
        n
    }
}

impl CudaSsm {
    pub(super) fn parts_within(&self, time: Duration, some: bool) -> bool {
        let Some(mu) = &self.multi else { return false };
        mu.parts.within.set(time.as_secs_f64());
        mu.parts.some.set(some);
        true
    }

    /// Take a chunk through as many more layers as the time for a part lets it.
    pub(super) fn run_within(&self, mu: &Multi, st: &State, mut p: Paused) -> Result<()> {
        let (t0, within) = (Instant::now(), mu.parts.within.get());
        let (all, size) = (self.layers.len(), p.m.next_power_of_two().ilog2().min(15) as usize);
        // what was launched to begin the chunk is not the first layer's
        self.gpu.sync()?;
        let before = self.cur_slot.replace(p.parts[0].slot);
        let r: Result<bool> = (|| {
            let mut first = mu.parts.some.get();
            while p.next <= all {
                let n = mu.parts.layers(p.next, if p.next < all { all } else { all + 1 }, size, within - t0.elapsed().as_secs_f64(), first);
                if n == 0 { break; }
                let t = Instant::now();
                if p.next < all {
                    self.span.set(Some((p.next, p.next + n)));
                    self.run_layers(st, p.m, p.mode, false, &Self::segs(st, &p.parts), &mut |_| Ok(()))?;
                } else {
                    self.chunk_read(st, &p.parts, p.m, p.ids.as_deref())?;
                }
                self.gpu.sync()?;
                mu.parts.note(p.next..p.next + n, size, t.elapsed().as_secs_f64());
                p.next += n;
                first = false;
            }
            Ok(p.next > all)
        })();
        self.cur_slot.set(before);
        self.timing.borrow_mut().prefill_s += t0.elapsed().as_secs_f64();
        if !r? { *self.paused.borrow_mut() = Some(p); }
        Ok(())
    }

    /// The draft model takes what a chunk of slot 0 left.
    pub(super) fn chunk_read_first(&self, st: &State, base: usize, m: usize, ids: Option<&[u32]>) -> Result<()> {
        self.mtp_capture(st, base, m, ids)?;
        if self.multi.as_ref().is_some_and(|mu| mu.parts.aside()) { self.dflash_catch_up(st, base + m, 0)?; }
        self.follow_long();
        Ok(())
    }

    /// Rows of a prompt that the second pass takes.
    pub(super) fn aside_rows(&self) -> usize { if self.multi.is_some() && self.mtp.is_none() { ROWS.min(self.opts.chunk) } else { 0 } }

    /// The second pass takes the first's place, or gives it back. False when there is no memory for it.
    pub(super) fn set_aside(&self, on: bool) -> Result<bool> {
        let Some(mu) = &self.multi else { return Ok(false) };
        if on == mu.parts.on.get() { return Ok(true); }
        // the rows of slot 0 that wait for the draft model are in the first's ring
        if on { self.follow_release()?; }
        let mut second = mu.parts.second.borrow_mut();
        if second.is_none() {
            let words = |n: usize| self.gpu.alloc_bytes(4 * n.max(1));
            let made = (|| Ok::<_, anyhow::Error>(Second { own: Own { x: words(ROWS * self.d)?, ids: words(ROWS)?, mpos: words(4 * ROWS)?, ctl: words(8)? }, ring: words(ROWS * self.ring_width())?, rows: ROWS }))();
            let Ok(made) = made else { return Ok(false) };
            *second = Some(made);
        }
        let s = second.as_mut().unwrap();
        s.own.swap(&mut self.st.borrow_mut());
        self.swap_ring(&mut s.ring, &mut s.rows);
        std::mem::swap(&mut *self.paused.borrow_mut(), &mut *mu.parts.other.borrow_mut());
        mu.parts.on.set(on);
        Ok(true)
    }

    /// The second pass is brought to its end, when it is not in the first's place itself.
    pub(super) fn finish_aside(&self) -> Result<()> {
        let Some(mu) = &self.multi else { return Ok(()) };
        if mu.parts.aside() || mu.parts.other.borrow().is_none() { return Ok(()); }
        self.set_aside(true)?;
        let on = self.pause.replace(false);
        let r = self.resume_paused();
        self.pause.set(on);
        self.set_aside(false)?;
        r
    }

    /// The sequence in `slot` is gone, and with it the chunk of it that waits in the other pass.
    pub(super) fn drop_aside(&self, slot: usize) {
        // the pass of several prompts is the first, whose others' rows are read when it is back in its place
        let Some(mu) = &self.multi else { return };
        mu.parts.other.borrow_mut().take_if(|p| p.parts.len() == 1 && p.parts[0].slot == slot);
    }

    pub(super) fn forget_paused(&self) {
        *self.paused.borrow_mut() = None;
        if let Some(mu) = &self.multi { *mu.parts.other.borrow_mut() = None; }
    }

    /// Whether a chunk of `slot`'s waits in either pass.
    pub(super) fn waits(&self, slot: usize) -> bool {
        let has = |p: &Option<Paused>| p.as_ref().is_some_and(|p| p.parts.iter().any(|q| q.slot == slot));
        has(&self.paused.borrow()) || self.multi.as_ref().is_some_and(|mu| has(&mu.parts.other.borrow()))
    }
}

#[cfg(test)]
mod tests {
    use super::Parts;

    #[test]
    fn a_part_has_the_layers_that_fit_its_time() {
        let p = Parts::default();
        assert_eq!((p.layers(0, 64, 10, 0.05, true), p.layers(0, 64, 10, 0.05, false)), (1, 0), "nothing is known");
        p.note(0..1, 10, 0.004);
        // the others are taken to be like the first: 0.75 of 50 ms holds nine
        assert_eq!(p.layers(1, 64, 10, 0.05, false), 9);
        assert_eq!((p.layers(1, 64, 10, 0.003, false), p.layers(1, 64, 10, 0.003, true)), (0, 1));
        // and measured together they share the time
        p.note(1..10, 10, 0.072);
        assert!((p.guess(5, 10).unwrap() - 0.008).abs() < 1e-9 && p.guess(5, 9).is_none());
        assert_eq!(p.layers(8, 10, 10, 1.0, false), 2);
    }
}
