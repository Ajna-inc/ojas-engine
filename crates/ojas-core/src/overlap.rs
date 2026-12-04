//! Which launches of a recorded pass may run at the same time.
//!
//! Whoever records the pass says what each launch reads and writes ([`Span`]s of its buffers).
//! [`schedule`] groups the launches into stages: those of a stage may run together, in any
//! order, and a stage starts when the one before it has finished. Two launches that touch a
//! common byte, at least one of them writing it, are never in one stage and keep their recorded
//! order; so each read sees what it would have seen one launch at a time, and memory ends up
//! the same. That covers memory reused for another tensor (write after read, write after
//! write), as long as the spans are of the memory actually used. A launch of which nothing is
//! known stands alone: everything before it is done first, and nothing after it starts before
//! it is done.

/// The bytes of a repeating slice: of every `stride` bytes from the span's start, those from
/// `lo` up to `hi`. A channel slice of an interleaved image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lanes {
    pub stride: u64,
    pub lo: u64,
    pub hi: u64,
}

/// What a launch may touch of a buffer.
#[derive(Debug)]
pub struct Span<'a, B> {
    pub buf: &'a B,
    /// Byte offset of the span in `buf`, and its length.
    pub start: u64,
    pub len: u64,
    /// Only these bytes of the span; `None`: all of it.
    pub lanes: Option<Lanes>,
    pub write: bool,
}

/// A span at its GPU address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    pub lanes: Option<Lanes>,
    pub write: bool,
}

impl Region {
    /// The lanes as (stride, first address modulo the stride, length), if they are sound.
    fn phase(&self) -> Option<(u64, u64, u64)> {
        let l = self.lanes?;
        (l.stride > 0 && l.lo < l.hi && l.hi <= l.stride).then(|| (l.stride, (self.start % l.stride + l.lo) % l.stride, l.hi - l.lo))
    }

    /// Whether the two may have a byte in common. Errs towards yes: lanes are told apart only
    /// between regions of one stride.
    pub fn overlaps(&self, other: &Region) -> bool {
        if self.start >= other.end || other.start >= self.end {
            return false;
        }
        match (self.phase(), other.phase()) {
            // two arcs of a circle of `s` meet if either starts within the other
            (Some((s, a, n)), Some((t, b, m))) if s == t => (b + s - a) % s < n || (a + s - b) % s < m,
            _ => true,
        }
    }

    pub fn contains(&self, address: u64) -> bool { self.start <= address && address < self.end }
}

/// Whether two launches must keep their order.
pub fn conflict(a: &[Region], b: &[Region]) -> bool { a.iter().any(|x| b.iter().any(|y| (x.write || y.write) && x.overlaps(y))) }

/// The regions of a launch that takes the addresses `args`, if `declared` can be what it
/// touches: every address must lie in a declared region, and something must be written.
/// `None`: nothing is known about the launch.
pub fn covering(declared: &[Region], args: impl IntoIterator<Item = u64>) -> Option<&[Region]> {
    let covered = args.into_iter().all(|a| declared.iter().any(|r| r.contains(a)));
    (covered && declared.iter().any(|r| r.write)).then_some(declared)
}

/// Stages of at most `width` launches (indices into `launches`, in recorded order within a
/// stage), each launch as early as its conflicts and the room allow. `None` is a launch of
/// which nothing is known.
pub fn schedule(launches: &[Option<&[Region]>], width: usize) -> Vec<Vec<usize>> {
    let width = width.max(1);
    let mut stages: Vec<Vec<usize>> = Vec::new();
    let mut level = vec![0; launches.len()];
    // no launch may be placed before this stage: the one after the last unknown launch
    let mut floor = 0;
    for (i, launch) in launches.iter().enumerate() {
        let at = match launch {
            None => {
                floor = stages.len() + 1;
                stages.len()
            }
            Some(a) => {
                let mut at = floor;
                for j in 0..i {
                    if level[j] >= at && launches[j].is_some_and(|b| conflict(a, b)) {
                        at = level[j] + 1;
                    }
                }
                while stages.get(at).is_some_and(|s| s.len() >= width) {
                    at += 1;
                }
                at
            }
        };
        if at == stages.len() {
            stages.push(Vec::new());
        }
        stages[at].push(i);
        level[i] = at;
    }
    stages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(start: u64, end: u64) -> Region { Region { start, end, lanes: None, write: false } }
    fn w(start: u64, end: u64) -> Region { Region { write: true, ..r(start, end) } }
    fn lanes(mut x: Region, stride: u64, lo: u64, hi: u64) -> Region {
        x.lanes = Some(Lanes { stride, lo, hi });
        x
    }
    fn run(l: &[Vec<Region>], width: usize) -> Vec<Vec<usize>> {
        schedule(&l.iter().map(|v| Some(v.as_slice())).collect::<Vec<_>>(), width)
    }

    #[test]
    fn hazards_keep_their_order() {
        // read after write, write after read, write after write
        assert_eq!(run(&[vec![w(0, 8)], vec![r(0, 8), w(8, 16)]], 8), [[0], [1]]);
        assert_eq!(run(&[vec![r(0, 8), w(8, 16)], vec![w(0, 8)]], 8), [[0], [1]]);
        assert_eq!(run(&[vec![w(0, 8)], vec![w(0, 8)]], 8), [[0], [1]]);
        // readers of one buffer do not wait for each other
        assert_eq!(run(&[vec![r(0, 8), w(8, 16)], vec![r(0, 8), w(16, 24)]], 8), [vec![0, 1]]);
        // ranges that touch have no byte in common; ranges that share one do
        assert_eq!(run(&[vec![w(0, 8)], vec![w(8, 16)]], 8), [vec![0, 1]]);
        assert_eq!(run(&[vec![w(0, 9)], vec![w(8, 16)]], 8), [[0], [1]]);
    }

    /// Reused memory: a tensor dies, another takes its place while a reader of the first, held
    /// back by a long chain, has yet to run.
    #[test]
    fn memory_taken_over_waits_for_late_readers() {
        let (x, a, b, c, d) = (0, 100, 200, 300, 400);
        let rw = |from: u64, to: u64| vec![r(from, from + 8), w(to, to + 8)];
        let l = [
            rw(x, a),                         // 0 makes A
            rw(x, b),                         // 1
            rw(b, c),                         // 2
            vec![r(a, a + 8), r(c, c + 8), w(d, d + 8)], // 3 the last reader of A, late
            rw(x, a),                         // 4 reuses A
            rw(a, b),                         // 5 reuses B, read by 2
        ];
        assert_eq!(run(&l, 8), [vec![0, 1], vec![2], vec![3], vec![4], vec![5]]);
    }

    #[test]
    fn unknown_launches_are_barriers() {
        let a = vec![w(0, 8)];
        let b = vec![w(8, 16)];
        let c = vec![w(16, 24)];
        let l = [Some(a.as_slice()), None, Some(b.as_slice()), Some(c.as_slice()), None, None, Some(a.as_slice())];
        assert_eq!(schedule(&l, 8), [vec![0], vec![1], vec![2, 3], vec![4], vec![5], vec![6]]);
        // room left in an early stage is not taken across a barrier
        let l = [Some(a.as_slice()), Some(a.as_slice()), None, Some(b.as_slice())];
        assert_eq!(schedule(&l, 8), [[0], [1], [2], [3]]);
        assert!(schedule(&[], 8).is_empty());
    }

    #[test]
    fn width_is_kept() {
        let l: Vec<_> = (0..10).map(|i| vec![w(i * 8, i * 8 + 8)]).collect();
        assert_eq!(run(&l, 4), [vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9]]);
        assert_eq!(run(&l, 1).len(), 10);
        assert_eq!(run(&l, 0).len(), 10);
    }

    #[test]
    fn channel_slices() {
        let a = lanes(w(0, 640), 64, 0, 32);
        let b = lanes(w(0, 640), 64, 32, 64);
        assert!(!a.overlaps(&b));
        assert!(a.overlaps(&lanes(w(0, 640), 64, 31, 33)));
        // against the whole, or lanes of another stride: assumed to meet
        assert!(a.overlaps(&r(0, 640)));
        assert!(a.overlaps(&lanes(w(0, 640), 128, 32, 64)));
        // spans that start elsewhere: the lanes are compared by address
        assert!(!a.overlaps(&lanes(w(32, 640), 64, 0, 32)));
        assert!(a.overlaps(&lanes(w(32, 640), 64, 32, 64)));
        // nonsense lanes are the whole span
        for (lo, hi) in [(8, 8), (40, 72)] {
            assert!(a.overlaps(&lanes(w(0, 640), 64, lo, hi)));
        }
        // lanes that wrap around the stride, as in a buffer at an address the stride does not divide
        assert!(lanes(w(48, 640), 64, 0, 32).overlaps(&lanes(w(0, 640), 64, 8, 12)));
        assert!(!lanes(w(48, 640), 64, 0, 32).overlaps(&lanes(w(48, 640), 64, 32, 64)));
    }

    #[test]
    fn a_launch_must_be_covered() {
        let d = [r(0, 8), w(16, 24)];
        assert!(covering(&d, [0, 16]).is_some());
        assert!(covering(&d, [7, 23]).is_some());
        assert!(covering(&d, [0, 8]).is_none());
        assert!(covering(&d, [0, 99]).is_none());
        assert!(covering(&d[..1], [0]).is_none(), "nothing written");
        assert!(covering(&[], []).is_none());
    }

    fn random(state: &mut u64, below: u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state % below
    }

    fn random_region(s: &mut u64) -> Region {
        let start = random(s, 12) * 4;
        let end = start + 1 + random(s, 24);
        let mut x = Region { start, end, lanes: None, write: random(s, 3) == 0 };
        if random(s, 2) == 0 {
            let stride = [4, 8, 12][random(s, 3) as usize];
            let lo = random(s, stride);
            x.lanes = Some(Lanes { stride, lo, hi: lo + random(s, stride - lo + 2) });
        }
        x
    }

    /// The bytes a region means, spelled out; nonsense lanes mean all of the span.
    fn bytes(x: &Region) -> Vec<u64> {
        let sound = x.lanes.filter(|l| l.lo < l.hi && l.hi <= l.stride);
        (x.start..x.end).filter(|a| sound.is_none_or(|l| (l.lo..l.hi).contains(&((a - x.start) % l.stride)))).collect()
    }

    #[test]
    fn overlap_is_never_missed() {
        let mut s = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..200_000 {
            let (a, b) = (random_region(&mut s), random_region(&mut s));
            let b_bytes = bytes(&b);
            if bytes(&a).iter().any(|x| b_bytes.contains(x)) {
                assert!(a.overlaps(&b) && b.overlaps(&a), "{a:?} {b:?}");
            }
        }
    }

    /// Random passes over a small memory: each launch writes bytes computed from all it reads.
    /// Run by stages, with each stage in reverse, memory must end as one launch at a time
    /// leaves it, and what each launch read must be the same.
    #[test]
    fn staged_runs_compute_what_serial_runs_do() {
        let mut s = 1;
        let mut together = 0;
        for _ in 0..3000 {
            let launches: Vec<Option<Vec<Region>>> = (0..2 + random(&mut s, 24))
                .map(|_| (random(&mut s, 12) != 0).then(|| (0..1 + random(&mut s, 3)).map(|_| random_region(&mut s)).collect()))
                .collect();
            // an unknown launch reads and writes everything
            let all = [Region { start: 0, end: 128, lanes: None, write: true }];
            let execute = |order: &[usize]| {
                let mut memory: Vec<u64> = (0..128).collect();
                let mut seen = vec![0u64; launches.len()];
                for &i in order {
                    let regions = launches[i].as_deref().unwrap_or(&all);
                    let mut h = i as u64 + 1;
                    for x in regions {
                        for a in bytes(x) {
                            h = h.wrapping_mul(0x100_0000_01b3) ^ memory[a as usize];
                        }
                    }
                    seen[i] = h;
                    for x in regions.iter().filter(|x| x.write) {
                        for a in bytes(x) {
                            memory[a as usize] = h.wrapping_add(a);
                        }
                    }
                }
                (memory, seen)
            };
            let width = 1 + random(&mut s, 8) as usize;
            let stages = schedule(&launches.iter().map(|l| l.as_deref()).collect::<Vec<_>>(), width);
            assert!(stages.iter().all(|st| !st.is_empty() && st.len() <= width));
            let order: Vec<usize> = stages.iter().flat_map(|st| st.iter().rev().copied()).collect();
            let serial: Vec<usize> = (0..launches.len()).collect();
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, serial);
            // a launch that writes what it also reads still sees the state before it
            assert_eq!(execute(&order), execute(&serial), "{launches:?} {stages:?}");
            together += stages.iter().filter(|st| st.len() > 1).count();
        }
        assert!(together > 1000, "the cases never overlapped anything: {together}");
    }
}
