//! Pinned-RAM tier and the RAM-headroom guard.
//!
//! `O_DIRECT` keeps expert reads out of the page cache, so this tier is our own memory, and pinned
//! memory cannot be reclaimed by the kernel. The rule (plan 4.7): leave `H = max(8 GiB, 25 % of
//! MemTotal)` untouched, never drive `MemAvailable` under 4 GiB, allocate in 256 MiB chunks so the
//! tier can shrink, never `mlock` model data.
use anyhow::{anyhow, bail, ensure, Result};
use std::collections::HashMap;

pub const GIB: u64 = 1 << 30;
pub const CHUNK_BYTES: usize = 256 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemInfo { pub total: u64, pub available: u64 }

/// Parse `/proc/meminfo` text (kB values) into bytes.
pub fn parse_meminfo(text: &str) -> Result<MemInfo> {
    let field = |name: &str| -> Result<u64> {
        let line = text.lines().find(|l| l.starts_with(name)).ok_or_else(|| anyhow!("meminfo has no {name}"))?;
        let kb: u64 = line.split_whitespace().nth(1).ok_or_else(|| anyhow!("bad {name} line"))?.parse()?;
        Ok(kb * 1024)
    };
    Ok(MemInfo { total: field("MemTotal:")?, available: field("MemAvailable:")? })
}

pub fn read_meminfo() -> Result<MemInfo> { parse_meminfo(&std::fs::read_to_string("/proc/meminfo")?) }

#[derive(Clone, Debug)]
pub struct PlanConfig {
    pub engram_cache: u64,
    pub demand_staging: u64,
    pub host_misc: u64,
    /// Default size of the pinned expert tier before the hard cap.
    pub pinned_default: u64,
    pub pinned_hard_cap: u64,
}
impl Default for PlanConfig {
    fn default() -> Self { Self { engram_cache: 2 * GIB, demand_staging: 128 << 20, host_misc: 2 * GIB, pinned_default: 10 * GIB, pinned_hard_cap: 12 * GIB } }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamPlan { pub headroom: u64, pub engine_budget: u64, pub fixed: u64, pub pinned_tier: u64 }

impl RamPlan {
    pub fn describe(&self) -> String {
        let g = |b: u64| b as f64 / GIB as f64;
        format!("ram plan: headroom {:.1} GiB untouched, engine budget {:.1} GiB = fixed {:.1} GiB + pinned expert tier {:.1} GiB",
            g(self.headroom), g(self.engine_budget), g(self.fixed), g(self.pinned_tier))
    }
}

/// Split the machine's RAM. Refuses (error) when the engine budget is under 4 GiB.
pub fn plan(mi: MemInfo, cfg: &PlanConfig) -> Result<RamPlan> {
    let headroom = (8 * GIB).max(mi.total / 4);
    let engine_budget = mi.available.saturating_sub(headroom);
    ensure!(engine_budget >= 4 * GIB, "only {:.1} GiB of RAM is free for the engine after keeping {:.1} GiB of headroom (need 4 GiB)",
        engine_budget as f64 / GIB as f64, headroom as f64 / GIB as f64);
    let fixed = cfg.demand_staging + cfg.engram_cache + cfg.host_misc;
    let rest = engine_budget.saturating_sub(fixed);
    let pinned_tier = rest.min(cfg.pinned_default).min(cfg.pinned_hard_cap) / CHUNK_BYTES as u64 * CHUNK_BYTES as u64;
    Ok(RamPlan { headroom, engine_budget, fixed, pinned_tier })
}

/// Memory behind a chunk: pinned host memory in the engine, a plain buffer in tests.
pub trait ChunkMem { fn bytes(&self) -> &[u8]; fn bytes_mut(&mut self) -> &mut [u8]; }
impl ChunkMem for Vec<u8> { fn bytes(&self) -> &[u8] { self } fn bytes_mut(&mut self) -> &mut [u8] { self } }
impl ChunkMem for crate::PinnedBuf { fn bytes(&self) -> &[u8] { self.as_slice() } fn bytes_mut(&mut self) -> &mut [u8] { self.as_mut_slice() } }

struct Chunk<M> { mem: M, used: usize, hot: bool, born: u64 }

/// Blobs packed into fixed-size chunks; hot blobs live in their own chunks so cold chunks can be freed.
pub struct RamTier<M: ChunkMem> {
    chunk_bytes: usize,
    max_chunks: usize,
    chunks: Vec<Option<Chunk<M>>>,
    index: HashMap<u32, (usize, usize, usize)>,
    alloc: Box<dyn FnMut(usize) -> Result<M> + Send>,
    tick: u64,
    pub evicted_chunks: u64,
}

impl<M: ChunkMem> RamTier<M> {
    pub fn new(chunk_bytes: usize, max_chunks: usize, alloc: Box<dyn FnMut(usize) -> Result<M> + Send>) -> Self {
        Self { chunk_bytes, max_chunks, chunks: Vec::new(), index: HashMap::new(), alloc, tick: 0, evicted_chunks: 0 }
    }
    pub fn chunks_in_use(&self) -> usize { self.chunks.iter().flatten().count() }
    pub fn bytes_in_use(&self) -> usize { self.chunks_in_use() * self.chunk_bytes }
    pub fn len(&self) -> usize { self.index.len() }
    pub fn is_empty(&self) -> bool { self.index.is_empty() }
    pub fn contains(&self, k: u32) -> bool { self.index.contains_key(&k) }

    pub fn get(&self, k: u32) -> Option<&[u8]> {
        let &(c, off, len) = self.index.get(&k)?;
        Some(&self.chunks[c].as_ref()?.mem.bytes()[off..off + len])
    }

    fn drop_chunk(&mut self, c: usize) {
        self.chunks[c] = None;
        self.index.retain(|_, (ch, _, _)| *ch != c);
    }

    /// Store a blob (replacing an older copy). `hot` blobs are never freed by pressure or reuse.
    pub fn insert(&mut self, k: u32, data: &[u8], hot: bool) -> Result<()> {
        ensure!(data.len() <= self.chunk_bytes, "blob of {} bytes does not fit a {}-byte chunk", data.len(), self.chunk_bytes);
        self.index.remove(&k); // an older copy's space is reclaimed with its chunk
        let fits = |c: &Option<Chunk<M>>, cb: usize| c.as_ref().is_some_and(|c| c.hot == hot && c.used + data.len().div_ceil(4096) * 4096 <= cb);
        let slot = match (0..self.chunks.len()).rev().find(|&i| fits(&self.chunks[i], self.chunk_bytes)) {
            Some(i) => i,
            None => {
                self.tick += 1;
                let new = if self.chunks_in_use() < self.max_chunks {
                    Some((self.alloc)(self.chunk_bytes)?)
                } else { None };
                let mem = match new {
                    Some(m) => m,
                    None => {
                        // reuse the oldest cold chunk; hot chunks are only ever added to while under the cap
                        let victim = self.chunks.iter().enumerate().filter_map(|(i, c)| c.as_ref().filter(|c| !c.hot).map(|c| (c.born, i))).min();
                        let Some((_, v)) = victim else { bail!("pinned tier is full of hot blobs") };
                        let old = self.chunks[v].take().unwrap();
                        self.index.retain(|_, (ch, _, _)| *ch != v);
                        self.evicted_chunks += 1;
                        let mut mem = old.mem;
                        mem.bytes_mut().fill(0);
                        mem
                    }
                };
                let c = Chunk { mem, used: 0, hot, born: self.tick };
                match self.chunks.iter().position(|x| x.is_none()) { Some(i) => { self.chunks[i] = Some(c); i } None => { self.chunks.push(Some(c)); self.chunks.len() - 1 } }
            }
        };
        let ch = self.chunks[slot].as_mut().unwrap();
        let off = ch.used;
        ch.mem.bytes_mut()[off..off + data.len()].copy_from_slice(data);
        ch.used += data.len().div_ceil(4096) * 4096; // blobs start 4 KiB aligned inside a chunk
        self.index.insert(k, (slot, off, data.len()));
        Ok(())
    }

    /// Free cold chunks (oldest first) until at most `keep` chunks remain or only hot ones are left.
    /// Returns the number freed.
    pub fn shrink_cold(&mut self, keep: usize) -> usize {
        let mut freed = 0;
        while self.chunks_in_use() > keep {
            let victim = self.chunks.iter().enumerate().filter_map(|(i, c)| c.as_ref().filter(|c| !c.hot).map(|c| (c.born, i))).min();
            let Some((_, v)) = victim else { break };
            self.drop_chunk(v);
            freed += 1;
        }
        freed
    }

    /// Free every cold chunk.
    pub fn drop_cold(&mut self) -> usize { self.shrink_cold(0) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardAction { Fine, FreedChunk, DroppedColdTier, LowButNothingToFree }

/// Pressure state machine for the monitor thread. Each call is one sample (about once a second).
#[derive(Default, Debug)]
pub struct Guard { pub low_samples: u32 }

pub const FLOOR: u64 = 4 * GIB;

impl Guard {
    /// `MemAvailable < 4 GiB`: free one cold chunk per sample; after 5 consecutive low samples drop the
    /// whole cold tier. Hot chunks are never touched here.
    pub fn step<M: ChunkMem>(&mut self, mi: MemInfo, tier: &mut RamTier<M>) -> GuardAction {
        if mi.available >= FLOOR { self.low_samples = 0; return GuardAction::Fine; }
        self.low_samples += 1;
        if self.low_samples >= 5 {
            return if tier.drop_cold() > 0 { GuardAction::DroppedColdTier } else { GuardAction::LowButNothingToFree };
        }
        let keep = tier.chunks_in_use().saturating_sub(1);
        if tier.shrink_cold(keep) > 0 { GuardAction::FreedChunk } else { GuardAction::LowButNothingToFree }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the 30 GB box of the plan: free -g shows 4 used, 19 cache, 25 available
    const BOX: &str = "MemTotal:       31457280 kB\nMemFree:         3145728 kB\nMemAvailable:   26214400 kB\nBuffers: 1 kB\n";

    #[test]
    fn meminfo_parses_and_plan_matches_the_rule_on_the_30gb_box() {
        let mi = parse_meminfo(BOX).unwrap();
        assert_eq!((mi.total, mi.available), (30 * GIB, 25 * GIB));
        let p = plan(mi, &PlanConfig::default()).unwrap();
        assert_eq!(p.headroom, 8 * GIB); // max(8 GiB, 7.5 GiB)
        assert_eq!(p.engine_budget, 17 * GIB);
        assert_eq!(p.fixed, (128 << 20) + 4 * GIB);
        assert_eq!(p.pinned_tier, 10 * GIB); // 12.875 GiB left, default cap 10
        assert!(p.describe().contains("pinned expert tier 10.0 GiB"));
        assert!(parse_meminfo("MemTotal: 5 kB\n").is_err());
    }

    #[test]
    fn plan_refuses_below_four_gib_and_scales_with_pressure() {
        let tight = MemInfo { total: 30 * GIB, available: 11 * GIB }; // 3 GiB over headroom
        assert!(plan(tight, &PlanConfig::default()).unwrap_err().to_string().contains("need 4 GiB"));
        let mid = MemInfo { total: 30 * GIB, available: 16 * GIB }; // budget 8: fixed 4.125 -> 3.875 rest
        let p = plan(mid, &PlanConfig::default()).unwrap();
        assert!(p.pinned_tier <= 4 * GIB && p.pinned_tier % CHUNK_BYTES as u64 == 0, "{}", p.pinned_tier);
        let big = MemInfo { total: 128 * GIB, available: 120 * GIB };
        assert_eq!(plan(big, &PlanConfig { pinned_default: 64 * GIB, ..Default::default() }).unwrap().pinned_tier, 12 * GIB, "hard cap");
        assert_eq!(plan(big, &PlanConfig::default()).unwrap().headroom, 32 * GIB);
    }

    fn tier(chunk: usize, max: usize) -> RamTier<Vec<u8>> { RamTier::new(chunk, max, Box::new(|n| Ok(vec![0u8; n]))) }
    fn data(k: u32, n: usize) -> Vec<u8> { (0..n).map(|i| (k as usize * 13 + i) as u8).collect() }

    #[test]
    fn tier_stores_exact_bytes_and_packs_chunks() {
        let mut t = tier(16384, 4);
        for k in 0..6 { t.insert(k, &data(k, 5000 + k as usize), false).unwrap(); }
        for k in 0..6 { assert_eq!(t.get(k).unwrap(), &data(k, 5000 + k as usize)[..]); }
        assert_eq!(t.chunks_in_use(), 3); // each blob takes 8192 aligned bytes, two per 16 KiB chunk
        assert!(t.insert(99, &vec![0u8; 20000], false).is_err(), "bigger than a chunk");
    }

    #[test]
    fn full_tier_recycles_oldest_cold_chunk_and_never_a_hot_one() {
        let mut t = tier(8192, 3);
        t.insert(1, &data(1, 8000), true).unwrap();  // hot chunk
        t.insert(2, &data(2, 8000), false).unwrap();
        t.insert(3, &data(3, 8000), false).unwrap();
        t.insert(4, &data(4, 8000), false).unwrap(); // recycles chunk of 2
        assert!(!t.contains(2) && t.contains(3) && t.contains(4) && t.contains(1));
        assert_eq!(t.get(1).unwrap(), &data(1, 8000)[..]);
        assert_eq!(t.get(4).unwrap(), &data(4, 8000)[..], "recycled memory holds the new bytes only");
        assert_eq!(t.evicted_chunks, 1);
        let mut all_hot = tier(8192, 1);
        all_hot.insert(1, &data(1, 100), true).unwrap();
        assert!(all_hot.insert(2, &data(2, 100), false).is_err());
    }

    #[test]
    fn guard_frees_cold_chunks_under_pressure_then_drops_the_tier_and_spares_hot() {
        let mut t = tier(8192, 8);
        t.insert(100, &data(100, 4000), true).unwrap();
        for k in 0..7 { t.insert(k, &data(k, 8000), false).unwrap(); }
        assert_eq!(t.chunks_in_use(), 8);
        let mut g = Guard::default();
        let ok = MemInfo { total: 30 * GIB, available: 10 * GIB };
        let low = MemInfo { total: 30 * GIB, available: 3 * GIB };
        assert_eq!(g.step(ok, &mut t), GuardAction::Fine);
        assert_eq!(g.step(low, &mut t), GuardAction::FreedChunk);
        assert_eq!(t.chunks_in_use(), 7);
        assert_eq!(g.step(ok, &mut t), GuardAction::Fine, "recovery resets the streak");
        for _ in 0..4 { assert_eq!(g.step(low, &mut t), GuardAction::FreedChunk); }
        assert_eq!(g.step(low, &mut t), GuardAction::DroppedColdTier);
        assert_eq!(t.chunks_in_use(), 1);
        assert_eq!(t.get(100).unwrap(), &data(100, 4000)[..], "the hot set survives");
        assert_eq!(g.step(low, &mut t), GuardAction::LowButNothingToFree);
    }
}
