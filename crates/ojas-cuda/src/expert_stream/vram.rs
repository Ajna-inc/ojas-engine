//! Byte-sized arena index for the VRAM tier: a coalescing free-list allocator, leases that keep the
//! current top-k from being evicted, a frequency-pinned hot set, and compaction.
//!
//! The index is device-agnostic: bytes are moved through [`ArenaMem`], which a test backs with a
//! `Vec<u8>` and the engine backs with a device buffer ([`GpuMem`]). Offsets are `u64`, which is
//! what the `*_slots` gather kernels take, so an arena can pass 4 GiB.
use anyhow::{anyhow, bail, ensure, Result};
use std::collections::{BTreeMap, HashMap};

/// Free-list allocator over `[0, total)`; first fit, neighbours coalesce on release.
/// Ported from the Metal `Ranges`, widened to u64 and given granularity and queries.
#[derive(Debug, Clone)]
pub struct Ranges { free: BTreeMap<u64, u64>, total: u64 }

impl Ranges {
    pub fn new(total: u64) -> Self { Self { free: if total > 0 { [(0, total)].into() } else { BTreeMap::new() }, total } }
    pub fn total(&self) -> u64 { self.total }
    pub fn free_bytes(&self) -> u64 { self.free.values().sum() }
    pub fn largest_hole(&self) -> u64 { self.free.values().copied().max().unwrap_or(0) }
    pub fn take(&mut self, bytes: u64) -> Option<u64> {
        assert!(bytes > 0);
        let (&off, &len) = self.free.iter().find(|(_, l)| **l >= bytes)?;
        self.free.remove(&off);
        if len > bytes { self.free.insert(off + bytes, len - bytes); }
        Some(off)
    }
    /// Claim a specific range (it must be free); used when rebuilding around pinned entries.
    pub fn take_at(&mut self, off: u64, bytes: u64) {
        let (&hole, &len) = self.free.range(..=off).next_back().expect("take_at outside free space");
        assert!(hole + len >= off + bytes, "take_at of a range that is not free");
        self.free.remove(&hole);
        if off > hole { self.free.insert(hole, off - hole); }
        if hole + len > off + bytes { self.free.insert(off + bytes, hole + len - off - bytes); }
    }
    pub fn release(&mut self, mut off: u64, mut bytes: u64) {
        if let Some((&l, &ln)) = self.free.range(..off).next_back() {
            assert!(l + ln <= off, "overlapping free range");
            if l + ln == off { self.free.remove(&l); off = l; bytes += ln; }
        }
        if let Some((&r, &rn)) = self.free.range(off..).next() {
            assert!(off + bytes <= r, "overlapping free range");
            if off + bytes == r { self.free.remove(&r); bytes += rn; }
        }
        assert!(self.free.insert(off, bytes).is_none());
    }
}

/// Where bytes of the arena live.
pub trait ArenaMem {
    fn write(&mut self, off: u64, data: &[u8]) -> Result<()>;
    fn read(&mut self, off: u64, out: &mut [u8]) -> Result<()>;
    /// Move `len` bytes inside the arena; the ranges may overlap (memmove semantics).
    fn copy_within(&mut self, from: u64, to: u64, len: u64) -> Result<()>;
}

impl ArenaMem for Vec<u8> {
    fn write(&mut self, off: u64, data: &[u8]) -> Result<()> { self[off as usize..off as usize + data.len()].copy_from_slice(data); Ok(()) }
    fn read(&mut self, off: u64, out: &mut [u8]) -> Result<()> { out.copy_from_slice(&self[off as usize..off as usize + out.len()]); Ok(()) }
    fn copy_within(&mut self, from: u64, to: u64, len: u64) -> Result<()> { <[u8]>::copy_within(self, from as usize..(from + len) as usize, to as usize); Ok(()) }
}

/// A device buffer as arena memory. Moves bounce through the host (compaction is rare and runs
/// between tokens), which also sidesteps overlapping device-to-device copies being undefined.
pub struct GpuMem<'a> { pub gpu: &'a crate::CudaGpu, pub buf: &'a mut crate::CuBuf }

/// Nanoseconds spent in host-to-card writes of the arena (a profile counter).
pub static WRITE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl ArenaMem for GpuMem<'_> {
    fn write(&mut self, off: u64, data: &[u8]) -> Result<()> {
        let t = std::time::Instant::now();
        let r = self.gpu.write_bytes(self.buf, off as usize, data);
        WRITE_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }
    fn read(&mut self, off: u64, out: &mut [u8]) -> Result<()> { self.gpu.read_bytes(self.buf, off as usize, out) }
    fn copy_within(&mut self, from: u64, to: u64, len: u64) -> Result<()> {
        let mut tmp = vec![0u8; len as usize];
        self.gpu.read_bytes(self.buf, from as usize, &mut tmp)?;
        self.gpu.write_bytes(self.buf, to as usize, &tmp)
    }
}

pub type Key = u32;

#[derive(Debug, Clone)]
struct Slot { off: u64, len: u64, alloc: u64, refs: u32, pinned: bool, freq: u64, last: u64 }

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArenaStats { pub hits: u64, pub misses: u64, pub evictions: u64, pub bytes_loaded: u64, pub compactions: u64, pub bytes_moved: u64 }

/// Leased blobs: offsets in the order asked for. Release exactly once, after the kernels that read
/// them have finished (an event on the device), not when the launch call returns.
#[derive(Debug)]
pub struct Lease { pub keys: Vec<Key>, pub offsets: Vec<u64> }

pub struct ArenaIndex {
    ranges: Ranges,
    gran: u64,
    slots: HashMap<Key, Slot>,
    tick: u64,
    age_every: u64,
    pub stats: ArenaStats,
}

impl ArenaIndex {
    /// `gran` is the allocation granularity (64 KiB in the engine); `total` is rounded down to it.
    pub fn new(total: u64, gran: u64) -> Self {
        assert!(gran > 0);
        Self { ranges: Ranges::new(total / gran * gran), gran, slots: HashMap::new(), tick: 0, age_every: 4096, stats: ArenaStats::default() }
    }
    pub fn total(&self) -> u64 { self.ranges.total() }
    pub fn free_bytes(&self) -> u64 { self.ranges.free_bytes() }
    pub fn largest_hole(&self) -> u64 { self.ranges.largest_hole() }
    pub fn resident(&self, k: Key) -> Option<u64> { self.slots.get(&k).map(|s| s.off) }
    pub fn len(&self) -> usize { self.slots.len() }
    pub fn is_empty(&self) -> bool { self.slots.is_empty() }
    pub fn leased(&self) -> usize { self.slots.values().filter(|s| s.refs > 0).count() }
    pub fn pinned_bytes(&self) -> u64 { self.slots.values().filter(|s| s.pinned).map(|s| s.alloc).sum() }
    fn round(&self, n: u64) -> u64 { n.div_ceil(self.gran) * self.gran }

    /// Every (key, offset, len), for invariants checks.
    pub fn entries(&self) -> Vec<(Key, u64, u64)> { self.slots.iter().map(|(k, s)| (*k, s.off, s.len)).collect() }

    /// Mark a resident blob as pinned: it is never evicted or moved by compaction.
    pub fn pin(&mut self, k: Key) -> Result<()> {
        self.slots.get_mut(&k).ok_or_else(|| anyhow!("pin: key {k} is not resident"))?.pinned = true;
        Ok(())
    }

    fn age(&mut self) {
        if self.tick % self.age_every == 0 { for s in self.slots.values_mut() { s.freq = (s.freq / 2).max(1); } }
    }

    fn victim(&self) -> Option<Key> {
        self.slots.iter().filter(|(_, s)| s.refs == 0 && !s.pinned).min_by_key(|(k, s)| (s.freq, s.last, **k)).map(|(k, _)| *k)
    }

    fn evict(&mut self, k: Key) {
        let s = self.slots.remove(&k).expect("evict of a missing key");
        self.ranges.release(s.off, s.alloc);
        self.stats.evictions += 1;
    }

    /// Make `keys` resident and leased. `len_of` gives a blob's byte length and `load` fills it
    /// (called for misses only; the bytes are written to `mem` here). Hits are leased first so a
    /// miss can never evict a blob this same call needs. On error every lease taken here is undone.
    pub fn acquire(
        &mut self, keys: &[Key], len_of: &dyn Fn(Key) -> u64, mem: &mut dyn ArenaMem,
        load: &mut dyn FnMut(Key, &mut [u8]) -> Result<()>,
    ) -> Result<Lease> {
        self.acquire_direct(keys, len_of, mem, &mut |k, off, len, mem| {
            let mut buf = vec![0u8; len];
            load(k, &mut buf)?;
            mem.write(off, &buf)
        })
    }

    /// As [`Self::acquire`], but `fill(key, offset, len, mem)` writes the blob into the arena itself
    /// (so a caller that holds the bytes elsewhere need not copy them first).
    pub fn acquire_direct(
        &mut self, keys: &[Key], len_of: &dyn Fn(Key) -> u64, mem: &mut dyn ArenaMem,
        fill: &mut dyn FnMut(Key, u64, usize, &mut dyn ArenaMem) -> Result<()>,
    ) -> Result<Lease> {
        let mut taken: Vec<Key> = Vec::new();
        let r = self.acquire_inner(keys, len_of, mem, fill, &mut taken);
        if r.is_err() { for k in taken { self.slots.get_mut(&k).unwrap().refs -= 1; } }
        r
    }

    fn acquire_inner(
        &mut self, keys: &[Key], len_of: &dyn Fn(Key) -> u64, mem: &mut dyn ArenaMem,
        fill: &mut dyn FnMut(Key, u64, usize, &mut dyn ArenaMem) -> Result<()>, taken: &mut Vec<Key>,
    ) -> Result<Lease> {
        let mut distinct: Vec<Key> = keys.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let want: u64 = distinct.iter().map(|k| self.round(len_of(*k))).sum();
        ensure!(want <= self.total(), "the {} blobs of one acquire need {want} bytes but the arena holds {}", distinct.len(), self.total());
        for &k in &distinct {
            if let Some(s) = self.slots.get_mut(&k) {
                s.refs += 1;
                taken.push(k);
                self.tick += 1;
                s.freq += 1;
                s.last = self.tick;
                self.stats.hits += 1;
            }
        }
        for &k in &distinct {
            if self.slots.contains_key(&k) { continue; }
            let len = len_of(k);
            ensure!(len > 0, "blob {k} has zero length");
            let alloc = self.round(len);
            let mut packed = false; // pack at most once between evictions, or a bad prediction would loop
            let off = loop {
                if let Some(o) = self.ranges.take(alloc) { break o; }
                let free = self.ranges.free_bytes();
                // Evict first: dropping the coldest blob is cheap and usually opens a hole of the
                // right size. Packing moves every blob above the first hole through the host (seconds
                // for a full arena), so it is only the last resort when nothing is left to evict.
                match self.victim() {
                    Some(v) => self.evict(v),
                    None if !packed && free >= alloc && self.packed_hole(taken) >= alloc => {
                        self.compact_with(mem, taken)?;
                        packed = true;
                    }
                    None => bail!("arena full: need {alloc} bytes, {free} free and every other blob is leased or pinned"),
                }
            };
            if let Err(e) = fill(k, off, len as usize, mem) {
                self.ranges.release(off, alloc);
                return Err(e);
            }
            self.tick += 1;
            self.age();
            self.slots.insert(k, Slot { off, len, alloc, refs: 1, pinned: false, freq: 1, last: self.tick });
            taken.push(k);
            self.stats.misses += 1;
            self.stats.bytes_loaded += len;
        }
        let offsets = keys.iter().map(|k| self.slots[k].off).collect();
        Ok(Lease { keys: keys.to_vec(), offsets })
    }

    /// Drop the lease. Releasing the same lease twice is a bug and panics.
    pub fn release(&mut self, lease: Lease) {
        let mut distinct = lease.keys;
        distinct.sort_unstable();
        distinct.dedup();
        for k in distinct {
            let s = self.slots.get_mut(&k).expect("release of a key that is gone");
            assert!(s.refs > 0, "double release of blob {k}");
            s.refs -= 1;
        }
    }

    fn fixed(&self, own: &[Key]) -> impl Iterator<Item = &Slot> + '_ {
        let own: Vec<Key> = own.to_vec();
        self.slots.iter().filter(move |(k, s)| s.pinned || (s.refs > 0 && !(own.contains(k) && s.refs == 1))).map(|(_, s)| s)
    }

    /// Largest hole that packing would produce with pinned and foreign-leased blobs left in place.
    fn packed_hole(&self, own: &[Key]) -> u64 {
        let mut fixed: Vec<(u64, u64)> = self.fixed(own).map(|s| (s.off, s.alloc)).collect();
        fixed.sort_unstable();
        let (mut best, mut at) = (0, 0);
        for (o, l) in fixed { best = best.max(o - at); at = o + l; }
        best.max(self.ranges.total() - at)
    }

    /// Pack unpinned, unleased blobs toward offset 0 around the pinned and leased ones (which never
    /// move: a running kernel may be reading them). Call between tokens for the cheapest result.
    pub fn compact(&mut self, mem: &mut dyn ArenaMem) -> Result<u64> { self.compact_with(mem, &[]) }

    /// Compaction that may also move the blobs `own` (leased once, by the call in progress).
    /// Moves only ever go to a lower offset, so a blob never lands on one that has yet to move.
    fn compact_with(&mut self, mem: &mut dyn ArenaMem, own: &[Key]) -> Result<u64> {
        let mut ranges = Ranges::new(self.ranges.total());
        for s in self.fixed(own) { ranges.take_at(s.off, s.alloc); }
        let mut movable: Vec<Key> = self.slots.iter()
            .filter(|(k, s)| !s.pinned && !(s.refs > 0 && !(own.contains(k) && s.refs == 1))).map(|(k, _)| *k).collect();
        movable.sort_by_key(|k| self.slots[k].off);
        let mut moved = 0;
        for k in movable {
            let (old, alloc, len) = { let s = &self.slots[&k]; (s.off, s.alloc, s.len) };
            let new = ranges.take(alloc).ok_or_else(|| anyhow!("compaction ran out of room"))?;
            debug_assert!(new <= old);
            if new != old { mem.copy_within(old, new, len)?; moved += len; self.slots.get_mut(&k).unwrap().off = new; }
        }
        self.ranges = ranges;
        self.stats.compactions += 1;
        self.stats.bytes_moved += moved;
        Ok(moved)
    }

    /// Drop an unpinned, unleased blob from the arena (for example when its source changed).
    pub fn invalidate(&mut self, k: Key) -> bool {
        match self.slots.get(&k) {
            Some(s) if s.refs == 0 && !s.pinned => { let s = self.slots.remove(&k).unwrap(); self.ranges.release(s.off, s.alloc); true }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(k: Key, len: u64) -> Vec<u8> { (0..len).map(|i| (k as u64 * 31 + i * 7 + (i >> 8)) as u8).collect() }
    fn loader() -> impl FnMut(Key, &mut [u8]) -> Result<()> { |k, out| { let n = out.len(); out.copy_from_slice(&fill(k, n as u64)); Ok(()) } }

    fn check_no_overlap_and_content(ix: &ArenaIndex, mem: &Vec<u8>) {
        let mut e = ix.entries();
        e.sort_by_key(|x| x.1);
        for w in e.windows(2) { assert!(w[0].1 + w[0].2 <= w[1].1, "blobs {} and {} overlap", w[0].0, w[1].0); }
        for (k, off, len) in e { assert_eq!(&mem[off as usize..(off + len) as usize], &fill(k, len)[..], "blob {k} bytes damaged"); }
        let used: u64 = ix.entries().iter().map(|e| e.2.div_ceil(64) * 64).sum();
        assert_eq!(used + ix.free_bytes(), ix.total());
    }

    #[test]
    fn ranges_coalesce_and_take_at() {
        let mut r = Ranges::new(1000);
        let (a, b, c) = (r.take(100).unwrap(), r.take(200).unwrap(), r.take(300).unwrap());
        assert_eq!((a, b, c), (0, 100, 300));
        r.release(b, 200);
        r.release(a, 100);
        assert_eq!(r.largest_hole(), 400); // [0,300) and [600,1000)
        r.release(c, 300);
        assert_eq!((r.largest_hole(), r.free_bytes()), (1000, 1000));
        r.take_at(400, 100);
        assert_eq!((r.largest_hole(), r.free_bytes()), (500, 900));
    }

    #[test]
    fn random_alloc_free_never_overlaps_and_keeps_bytes() {
        let total = 64 * 200;
        let mut mem = vec![0u8; total as usize];
        let mut ix = ArenaIndex::new(total, 64);
        let mut s = 12345u64;
        let mut rnd = move |n: u64| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s % n };
        let len = |k: Key| 64 * (1 + (k as u64 * 7) % 9) - (k as u64 % 5);
        let mut leases: Vec<Lease> = Vec::new();
        for step in 0..3000 {
            if leases.len() > 3 || (rnd(3) == 0 && !leases.is_empty()) {
                let i = rnd(leases.len() as u64) as usize;
                ix.release(leases.swap_remove(i));
            }
            let n = 1 + rnd(3) as usize;
            let keys: Vec<Key> = (0..n).map(|_| rnd(90) as Key).collect();
            match ix.acquire(&keys, &len, &mut mem, &mut loader()) {
                Ok(l) => {
                    for (k, o) in l.keys.iter().zip(&l.offsets) {
                        assert_eq!(&mem[*o as usize..(*o + len(*k)) as usize], &fill(*k, len(*k))[..], "step {step}: leased blob {k} damaged");
                    }
                    leases.push(l);
                }
                Err(e) if e.to_string().contains("arena full") => {
                    // too many leases at once: release them all and pack, as between tokens
                    for l in leases.drain(..) { ix.release(l); }
                    ix.compact(&mut mem).unwrap();
                }
                Err(e) => panic!("step {step}: {e}"),
            }
            check_no_overlap_and_content(&ix, &mem);
        }
        assert!(ix.stats.evictions > 0 && ix.stats.hits > 0 && ix.stats.misses > 0);
    }

    #[test]
    fn leased_blobs_are_never_evicted_even_under_pressure() {
        let mut mem = vec![0u8; 64 * 6];
        let mut ix = ArenaIndex::new(64 * 6, 64);
        let l1 = ix.acquire(&[1, 2, 3], &|_| 64, &mut mem, &mut loader()).unwrap();
        // three free slots; asking for four more cannot succeed without touching the lease
        let e = ix.acquire(&[10, 11, 12, 13], &|_| 64, &mut mem, &mut loader()).unwrap_err();
        assert!(e.to_string().contains("arena full"), "{e}");
        assert_eq!(ix.leased(), 3, "a failed acquire must not leak leases");
        for k in [1, 2, 3] { assert!(ix.resident(k).is_some()); }
        ix.release(l1);
        assert!(ix.acquire(&[10, 11, 12, 13], &|_| 64, &mut mem, &mut loader()).is_ok());
    }

    #[test]
    fn fragmentation_is_packed_around_pinned_blobs_instead_of_evicting() {
        let mut mem = vec![0u8; 64 * 8];
        let mut ix = ArenaIndex::new(64 * 8, 64);
        let l = ix.acquire(&(0..8).collect::<Vec<_>>(), &|_| 64, &mut mem, &mut loader()).unwrap();
        ix.release(l);
        ix.pin(3).unwrap();
        for k in [0, 2, 4, 6] { assert!(ix.invalidate(k)); }
        assert!(!ix.invalidate(3), "pinned blobs cannot be invalidated");
        let pinned_at = ix.resident(3).unwrap();
        assert_eq!((ix.free_bytes(), ix.largest_hole()), (256, 64), "four separate holes");
        // the request itself holds blobs 1, 5 and 7, so nothing is left to evict: only packing makes the room
        let l = ix.acquire(&[1, 5, 7, 100], &|k| if k == 100 { 256 } else { 64 }, &mut mem, &mut loader()).unwrap();
        assert_eq!(ix.stats.evictions, 0, "packing, not eviction, must make the room");
        assert_eq!(ix.stats.compactions, 1);
        assert!(ix.stats.bytes_moved > 0);
        assert_eq!(ix.resident(3), Some(pinned_at), "pinned blob did not move");
        for k in [1, 5, 7] { assert!(ix.resident(k).is_some(), "blob {k} survived the packing"); }
        ix.release(l);
        check_no_overlap_and_content(&ix, &mem);
    }

    #[test]
    fn pinned_blobs_that_split_the_arena_give_arena_full_not_a_false_compaction_hint() {
        let mut mem = vec![0u8; 64 * 6];
        let mut ix = ArenaIndex::new(64 * 6, 64);
        let l = ix.acquire(&(0..6).collect::<Vec<_>>(), &|_| 64, &mut mem, &mut loader()).unwrap();
        ix.release(l);
        for k in [1, 3, 5] { ix.pin(k).unwrap(); }
        let e = ix.acquire(&[50], &|_| 128, &mut mem, &mut loader()).unwrap_err();
        assert!(e.to_string().contains("arena full"), "{e}");
        assert_eq!(ix.leased(), 0);
        check_no_overlap_and_content(&ix, &mem);
    }

    #[test]
    fn packing_never_moves_a_leased_blob() {
        let mut mem = vec![0u8; 64 * 8];
        let mut ix = ArenaIndex::new(64 * 8, 64);
        let l = ix.acquire(&(0..8).collect::<Vec<_>>(), &|_| 64, &mut mem, &mut loader()).unwrap();
        ix.release(l);
        let held = ix.acquire(&[5], &|_| 64, &mut mem, &mut loader()).unwrap();
        for k in [0, 1, 2, 3, 6] { ix.invalidate(k); } // free: granules 0-3 and 6; leased 5; resident 4, 7
        let before = held.offsets[0];
        // 5 free granules but the largest hole is 4: needs 4 and 7 packed, around the leased 5
        let l = ix.acquire(&[9], &|_| 5 * 64, &mut mem, &mut loader());
        // the lease splits the arena into [0,5) and [6,8): five granules fit only in the first
        let l = l.unwrap();
        assert_eq!(ix.resident(5), Some(before), "the leased blob stayed where kernels read it");
        ix.release(l);
        ix.release(held);
        check_no_overlap_and_content(&ix, &mem);
        // a request no packing can satisfy while the lease holds is reported, with nothing leaked
        let held = ix.acquire(&[5], &|_| 64, &mut mem, &mut loader()).unwrap();
        let e = ix.acquire(&[11], &|_| 7 * 64, &mut mem, &mut loader()).unwrap_err();
        assert!(e.to_string().contains("arena full"), "{e}");
        assert_eq!(ix.leased(), 1);
        ix.release(held);
    }

    #[test]
    fn hits_return_the_same_offset_and_stats_count() {
        let mut mem = vec![0u8; 64 * 4];
        let mut ix = ArenaIndex::new(64 * 4, 64);
        let a = ix.acquire(&[5, 6], &|_| 100, &mut mem, &mut loader()).unwrap();
        let b = ix.acquire(&[6, 5], &|_| 100, &mut mem, &mut |_, _| panic!("a hit must not load")).unwrap();
        assert_eq!(a.offsets[0], b.offsets[1]);
        assert_eq!(a.offsets[1], b.offsets[0]);
        assert_eq!((ix.stats.hits, ix.stats.misses, ix.stats.bytes_loaded), (2, 2, 200));
    }
}
