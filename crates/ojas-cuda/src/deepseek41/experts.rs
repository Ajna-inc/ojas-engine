//! Routed experts of `deepseek41` through the tier stack: card arena -> host tier -> disk.
//!
//! One blob per (layer, expert) holds the gate, up and down slices in the layout of
//! `expert_stream::blob::LayerSpec` (parts 256-byte aligned), so the `*_slots` kernels address
//! them through byte offsets. Blobs are read straight from the stacked tensors of the shards
//! (no repack needed); a repacked file can replace `read_disk` later without touching callers.
//!
//! * card arena: `expert_stream::vram::ArenaIndex` (byte-sized, LFU with ageing, leases).
//! * host tier: `expert_stream::ram::RamTier`, filled by misses and read-ahead, and in the
//!   background in popularity order (counts file) or layer order. It never takes the last 6 GiB
//!   of available memory.
//! * disk: O_DIRECT row-aligned reads on NVMe, page-cache reads on a hard disk (the cache is the
//!   second host tier there), chosen by device kind, `OJAS_DS_DIRECT=0|1` overrides.
//! * `OJAS_DS_RESIDENCY`: `low` (small host tier, for a 30 GB box), `big` (host tier sized to the
//!   whole expert set, filled in the background), `auto` (default: big when available memory
//!   leaves the whole expert set plus 12 GiB free, else low).

use anyhow::{bail, ensure, Result};
use std::collections::HashSet;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::JoinHandle;

use super::load::Ds41Layout;
use crate::expert_stream::blob::LayerSpec;
use crate::expert_stream::io::{detect_device, DeviceKind, DirectFile};
use crate::expert_stream::ram::{read_meminfo, RamTier, CHUNK_BYTES};
use crate::expert_stream::vram::{ArenaIndex, GpuMem, Key, Lease};
use crate::{CuBuf, CudaGpu};

const GIB: u64 = 1 << 30;
/// Memory the host tier always leaves free.
/// Nanoseconds spent reading the missing blobs ahead of an acquire (a profile counter).
pub static PREWARM_NS: AtomicU64 = AtomicU64::new(0);

pub static MISS_ACQ: AtomicU64 = AtomicU64::new(0);
pub static HPUT_NS: AtomicU64 = AtomicU64::new(0);

/// Largest single read request of an expert slice.
/// Largest single read request, in bytes (`OJAS_DS_PIECE_KB`, default 1024).
fn piece() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("OJAS_DS_PIECE_KB").ok().and_then(|v| v.parse::<usize>().ok()).map(|k| (k.max(64) * 1024) / 4096 * 4096).unwrap_or(1 << 20))
}

static BLOBS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

pub const HEADROOM: u64 = 6 * GIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    Low,
    Big,
    Auto,
}

impl Residency {
    pub fn from_env() -> Self {
        match std::env::var("OJAS_DS_RESIDENCY").ok().as_deref() {
            Some("low") => Self::Low,
            Some("big") => Self::Big,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PoolConfig {
    pub residency: Residency,
    /// Card arena bytes.
    pub arena_bytes: u64,
    /// Host tier bytes (0 = no tier).
    pub host_bytes: u64,
    /// Layers ahead to prefetch into the host tier (0 = off).
    pub ahead: usize,
    pub threads: usize,
    pub counts_load: Option<std::path::PathBuf>,
    pub counts_save: Option<std::path::PathBuf>,
    /// Fill the host tier in the background.
    pub fill: bool,
    /// Pin this many of the most counted blobs in the arena at load (reads them).
    pub pin_top: usize,
}

impl PoolConfig {
    /// Defaults from the environment and the machine. `total_expert_bytes` is what the stack serves.
    pub fn from_env(arena_bytes: u64, total_expert_bytes: u64) -> Self {
        let avail = read_meminfo().map(|m| m.available).unwrap_or(0);
        let mut residency = Residency::from_env();
        if residency == Residency::Auto {
            residency = if avail > total_expert_bytes + HEADROOM + 6 * GIB { Residency::Big } else { Residency::Low };
        }
        let room = avail.saturating_sub(HEADROOM);
        let host_bytes = match std::env::var("OJAS_DS_HOST_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
            Some(g) => ((g * GIB as f64) as u64).min(room),
            None => match residency {
                Residency::Big => total_expert_bytes.min(room),
                _ => (4 * GIB).min(room / 2),
            },
        };
        let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        PoolConfig {
            residency,
            arena_bytes,
            host_bytes,
            ahead: env_n("OJAS_DS_AHEAD", 2),
            threads: env_n("OJAS_DS_THREADS", 6),
            counts_load: std::env::var_os("OJAS_DS_COUNTS").map(Into::into),
            counts_save: std::env::var_os("OJAS_DS_COUNTS_SAVE").map(Into::into),
            fill: residency == Residency::Big || std::env::var("OJAS_DS_FILL").is_ok_and(|v| v == "1"),
            pin_top: env_n("OJAS_DS_PIN", 0),
        }
    }
}

enum Reader {
    Direct(DirectFile),
    Cached(File),
}

impl Reader {
    fn read_into(&self, off: u64, out: &mut [u8]) -> Result<()> {
        match self {
            Reader::Direct(d) => d.read_range_into(off, out),
            Reader::Cached(f) => Ok(f.read_exact_at(out, off)?),
        }
    }
}

#[derive(Default)]
struct Counters {
    host_hits: AtomicU64,
    host_hits_prefetched: AtomicU64,
    disk_blobs: AtomicU64,
    disk_bytes: AtomicU64,
    waited: AtomicU64,
    prefetch_issued: AtomicU64,
    prefetch_read: AtomicU64,
    pred_hit: AtomicU64,
    pred_total: AtomicU64,
    host_inserts: AtomicU64,
    host_refused: AtomicU64,
}

struct Dropper(std::time::Instant);
impl Drop for Dropper {
    fn drop(&mut self) { HPUT_NS.fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed); }
}

/// Memory behind one host-tier chunk.
enum HostMem {
    Plain(Vec<u8>),
    Pinned(crate::PinnedBuf),
}
impl crate::expert_stream::ram::ChunkMem for HostMem {
    fn bytes(&self) -> &[u8] { match self { HostMem::Plain(v) => v, HostMem::Pinned(p) => p.as_slice() } }
    fn bytes_mut(&mut self) -> &mut [u8] { match self { HostMem::Plain(v) => v, HostMem::Pinned(p) => p.as_mut_slice() } }
}

struct Shared {
    readers: Vec<Reader>,
    /// per layer: `(shard, absolute offset, bytes)` of one expert's gate, up, down slice for expert 0
    parts: Vec<[(usize, u64, u64); 3]>,
    specs: Vec<LayerSpec>,
    n_exp: usize,
    host: Mutex<Option<RamTier<HostMem>>>,
    inflight: Mutex<HashSet<Key>>,
    cv: Condvar,
    prefetched: Mutex<HashSet<Key>>,
    c: Counters,
    mem_check: Mutex<(std::time::Instant, u64)>,
    stop: AtomicBool,
}

impl Shared {
    fn span(&self, k: Key) -> usize {
        self.specs[k as usize / self.n_exp].span() as usize
    }

    /// Whether another blob may enter the host tier without eating the headroom.
    fn room(&self, bytes: usize) -> bool {
        let mut m = self.mem_check.lock().unwrap();
        if m.0.elapsed().as_millis() > 200 {
            m.1 = read_meminfo().map(|i| i.available).unwrap_or(0);
            m.0 = std::time::Instant::now();
        }
        if m.1 < HEADROOM + bytes as u64 {
            return false;
        }
        m.1 -= bytes as u64;
        true
    }

    fn read_disk(&self, k: Key) -> Result<Vec<u8>> {
        let (l, e) = (k as usize / self.n_exp, k as usize % self.n_exp);
        let spec = &self.specs[l];
        let (off, _) = spec.layout();
        // a buffer from the free list is already faulted in (a fresh one costs a page fault per 4 KiB)
        let mut blob = BLOBS.lock().unwrap().pop().filter(|b| b.len() == spec.span() as usize).unwrap_or_else(|| vec![0u8; spec.span() as usize]);
        // the three slices are read at once, each straight into its place in the blob
        let mut parts: Vec<(usize, &mut [u8])> = Vec::with_capacity(3);
        {
            let mut rest: &mut [u8] = &mut blob;
            let mut at = 0usize;
            let mut order: Vec<usize> = (0..3).collect();
            order.sort_by_key(|p| off[*p]);
            for p in order {
                let o = off[p] as usize;
                let per = self.parts[l][p].2 as usize;
                let (_, tail) = rest.split_at_mut(o - at);
                let (mine, tail2) = tail.split_at_mut(per);
                parts.push((p, mine));
                rest = tail2;
                at = o + per;
            }
        }
        // each slice is cut into pieces of at most `PIECE` bytes and every piece of the blob is queued
        // together, so the drive sees many requests at once instead of three
        let mut by_shard: Vec<(usize, Vec<(u64, &mut [u8])>)> = Vec::new();
        for (p, out) in parts {
            let (shard, base, per) = self.parts[l][p];
            let mut pos = 0usize;
            let mut rest: &mut [u8] = out;
            while !rest.is_empty() {
                let n = rest.len().min(piece());
                let (a, b) = rest.split_at_mut(n);
                let off_f = base + e as u64 * per + pos as u64;
                match by_shard.iter_mut().find(|s| s.0 == shard) {
                    Some(s) => s.1.push((off_f, a)),
                    None => by_shard.push((shard, vec![(off_f, a)])),
                }
                pos += n;
                rest = b;
            }
        }
        let mut res: Vec<Result<()>> = Vec::new();
        for (shard, jobs) in by_shard {
            res.push(match &self.readers[shard] {
                Reader::Direct(d) => crate::expert_stream::io::read_many(d, jobs),
                Reader::Cached(f) => jobs.into_iter().try_for_each(|(o, out)| f.read_exact_at(out, o).map_err(Into::into)),
            });
        }
        for r in res { r?; }
        self.c.disk_blobs.fetch_add(1, Ordering::Relaxed);
        self.c.disk_bytes.fetch_add(blob.len() as u64, Ordering::Relaxed);
        Ok(blob)
    }

    fn host_get(&self, k: Key) -> Option<Vec<u8>> {
        let g = self.host.lock().unwrap();
        g.as_ref()?.get(k).map(|b| b.to_vec())
    }

    /// Write the host copy of `k` to the arena at `off` without copying it first. False if absent.
    fn host_write(&self, k: Key, len: usize, off: u64, mem: &mut dyn crate::expert_stream::vram::ArenaMem) -> Result<bool> {
        let g = self.host.lock().unwrap();
        match g.as_ref().and_then(|t| t.get(k)) {
            Some(b) => {
                ensure!(b.len() == len, "blob {k}: {} bytes, expected {len}", b.len());
                mem.write(off, b)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn host_put(&self, k: Key, blob: &[u8]) {
        if !self.room(blob.len()) {
            self.c.host_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let t0 = std::time::Instant::now();
        let mut g = self.host.lock().unwrap();
        let _tg = Dropper(t0);
        if let Some(t) = g.as_mut() {
            // a full tier recycles its oldest chunk; the insert only fails if it cannot hold the blob at all
            match t.insert(k, blob, false) {
                Ok(()) => { self.c.host_inserts.fetch_add(1, Ordering::Relaxed); }
                Err(_) => { self.c.host_refused.fetch_add(1, Ordering::Relaxed); }
            }
        }
    }

    /// The blob of `k`: host tier, else disk (and into the tier). A blob another thread is reading
    /// is waited for, not read twice.
    fn get(&self, k: Key, demand: bool) -> Result<Vec<u8>> {
        loop {
            if let Some(b) = self.host_get(k) {
                if demand {
                    self.c.host_hits.fetch_add(1, Ordering::Relaxed);
                    if self.prefetched.lock().unwrap().remove(&k) {
                        self.c.host_hits_prefetched.fetch_add(1, Ordering::Relaxed);
                    }
                }
                return Ok(b);
            }
            let mut inflight = self.inflight.lock().unwrap();
            if inflight.contains(&k) {
                self.c.waited.fetch_add(1, Ordering::Relaxed);
                while inflight.contains(&k) {
                    inflight = self.cv.wait(inflight).unwrap();
                }
                continue;
            }
            inflight.insert(k);
            drop(inflight);
            let r = self.read_disk(k);
            if let Ok(b) = &r {
                self.host_put(k, b);
            }
            self.inflight.lock().unwrap().remove(&k);
            self.cv.notify_all();
            return r;
        }
    }

    /// Background: make `k` host-resident if it is not.
    fn warm(&self, k: Key, prefetch: bool) {
        if self.host.lock().unwrap().as_ref().is_some_and(|t| t.get(k).is_some()) {
            return;
        }
        {
            let mut inflight = self.inflight.lock().unwrap();
            if inflight.contains(&k) {
                return;
            }
            inflight.insert(k);
        }
        if let Ok(b) = self.read_disk(k) {
            self.host_put(k, &b);
            {
                let mut f = BLOBS.lock().unwrap();
                if f.len() < 32 { f.push(b); }
            }
            if prefetch {
                self.prefetched.lock().unwrap().insert(k);
                self.c.prefetch_read.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.inflight.lock().unwrap().remove(&k);
        self.cv.notify_all();
    }
}

#[derive(Clone, Debug, Default)]
pub struct PoolStats {
    /// Distinct (layer, expert) blobs asked for.
    pub asked: u64,
    pub arena_hits: u64,
    pub host_hits: u64,
    pub host_hits_prefetched: u64,
    pub disk_blobs: u64,
    pub disk_bytes: u64,
    pub waited: u64,
    pub prefetch_issued: u64,
    pub prefetch_read: u64,
    pub arena_evictions: u64,
    pub host_inserts: u64,
    pub host_refused: u64,
    /// Look-ahead guesses for the next layer that the router then chose, and of how many.
    pub pred_hit: u64,
    pub pred_total: u64,
}

impl PoolStats {
    /// Share of asked blobs that were not read from disk on demand.
    pub fn hit_rate(&self) -> f64 {
        1.0 - (self.asked - self.arena_hits).saturating_sub(self.host_hits) as f64 / self.asked.max(1) as f64
    }
    pub fn report(&self) -> String {
        format!(
            "[prewarm {:.1}s, card writes {:.1}s, pread {:.1}s thread-time over {} reads, copy-out {:.1}s, host put {:.1}s, acquires with a miss {}] experts asked {} | arena hit {:.1}% | host hit {:.1}% (of which prefetched {}) | disk {} blobs {:.2} GB | waited {} | prefetch issued {} read {} | evictions {} | host inserts {} refused {} | look-ahead right {}/{}",
            PREWARM_NS.load(Ordering::Relaxed) as f64 / 1e9,
            crate::expert_stream::vram::WRITE_NS.load(Ordering::Relaxed) as f64 / 1e9,
            crate::expert_stream::io::PREAD_NS.load(Ordering::Relaxed) as f64 / 1e9,
            crate::expert_stream::io::PREADS.load(Ordering::Relaxed),
            crate::expert_stream::io::COPY_NS.load(Ordering::Relaxed) as f64 / 1e9,
            HPUT_NS.load(Ordering::Relaxed) as f64 / 1e9,
            MISS_ACQ.load(Ordering::Relaxed),
            self.asked,
            100.0 * self.arena_hits as f64 / self.asked.max(1) as f64,
            100.0 * self.host_hits as f64 / self.asked.max(1) as f64,
            self.host_hits_prefetched,
            self.disk_blobs,
            self.disk_bytes as f64 / 1e9,
            self.waited,
            self.prefetch_issued,
            self.prefetch_read,
            self.arena_evictions,
            self.host_inserts,
            self.host_refused,
            self.pred_hit,
            self.pred_total
        )
    }
}

pub struct ExpertPools {
    sh: Arc<Shared>,
    pub cfg: PoolConfig,
    arena: CuBuf,
    ix: ArenaIndex,
    tx: Option<Sender<Key>>,
    workers: Vec<JoinHandle<()>>,
    filler: Option<JoinHandle<()>>,
    asked: u64,
    /// per layer, the experts of the most recent token
    last_sel: Vec<Vec<u32>>,
    predicted: Option<(usize, Vec<u32>)>,
    /// per blob, times used
    pub counts: Vec<u32>,
    n_layers: usize,
}

fn tag(ty: u32) -> Result<&'static str> {
    Ok(match ty {
        16 => "iq2xxs",
        17 => "iq2xs",
        29 => "iq1m",
        t => bail!("no routed-expert kernel for tensor type {t}"),
    })
}

impl ExpertPools {
    pub fn total_expert_bytes(layout: &Ds41Layout, n_layers: usize) -> u64 {
        layout.experts.iter().take(n_layers).map(|l| l.iter().map(|t| t.loc.bytes).sum::<u64>()).sum()
    }

    /// `n_layers`: layers served (a truncated run serves fewer). The arena is allocated here.
    pub fn new(g: &CudaGpu, layout: &Ds41Layout, n_layers: usize, cfg: PoolConfig) -> Result<Self> {
        let n_exp = layout.cfg.n_expert;
        let paths = layout.shard_paths();
        let direct = match std::env::var("OJAS_DS_DIRECT").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => paths.first().map(|p| detect_device(p) == DeviceKind::Nvme).unwrap_or(false),
        };
        let readers = paths
            .iter()
            .map(|p| if direct { DirectFile::open(p).map(Reader::Direct) } else { File::open(p).map(Reader::Cached).map_err(Into::into) })
            .collect::<Result<Vec<_>>>()?;
        let mut parts = Vec::new();
        let mut specs = Vec::new();
        for il in 0..n_layers {
            let t = &layout.experts[il];
            let mut part_bytes = [0u64; 3];
            let mut pp = [(0usize, 0u64, 0u64); 3];
            for p in 0..3 {
                let per = t[p].expert_bytes();
                let (shard, off, _) = t[p].expert_range(0);
                part_bytes[p] = per;
                pp[p] = (shard, off, per);
            }
            let fmt = [t[0].loc.ggml_type, t[1].loc.ggml_type, t[2].loc.ggml_type];
            ensure!(fmt[0] == fmt[1], "layer {il}: gate type {} and up type {} differ; the fused kernel needs one type", fmt[0], fmt[1]);
            for f in fmt {
                tag(f)?;
            }
            parts.push(pp);
            specs.push(LayerSpec { src_layer: il as u32, fmt, part_bytes });
        }
        let max_span = specs.iter().map(|s| s.span()).max().unwrap_or(0);
        let max_chunks = (cfg.host_bytes / CHUNK_BYTES as u64) as usize;
        let host = (max_chunks > 0).then(|| {
            // page-locked chunks make the copy to the card run at the bus speed instead of staging
            // through the driver's bounce buffer; a device that cannot hand out pinned memory keeps
            // plain buffers
            let maker = if std::env::var("OJAS_DS_PINNED").map(|v| v != "0").unwrap_or(true) { g.host_pinned_maker() } else { None };
            RamTier::new(
                CHUNK_BYTES,
                max_chunks,
                Box::new(move |n| match &maker {
                    Some(m) => Ok(HostMem::Pinned(m(n)?)),
                    None => Ok(HostMem::Plain(vec![0u8; n])),
                }),
            )
        });
        let sh = Arc::new(Shared {
            readers,
            parts,
            specs,
            n_exp,
            host: Mutex::new(host),
            inflight: Mutex::new(HashSet::new()),
            cv: Condvar::new(),
            prefetched: Mutex::new(HashSet::new()),
            c: Counters::default(),
            mem_check: Mutex::new((std::time::Instant::now() - std::time::Duration::from_secs(5), u64::MAX)),
            stop: AtomicBool::new(false),
        });
        let gran = 64 << 10;
        let arena_bytes = (cfg.arena_bytes / gran * gran).max(max_span.div_ceil(gran) * gran * 8);
        let arena = g.alloc_bytes(arena_bytes as usize)?;
        let ix = ArenaIndex::new(arena_bytes, gran);
        let (tx, rx) = channel::<Key>();
        let rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::new();
        if cfg.ahead > 0 && sh.host.lock().unwrap().is_some() {
            for i in 0..cfg.threads.max(1) {
                let (sh2, rx2): (Arc<Shared>, Arc<Mutex<Receiver<Key>>>) = (sh.clone(), rx.clone());
                workers.push(std::thread::Builder::new().name(format!("ds41-ahead-{i}")).spawn(move || loop {
                    let k = match rx2.lock().unwrap().recv() {
                        Ok(k) => k,
                        Err(_) => break,
                    };
                    if !sh2.stop.load(Ordering::Relaxed) {
                        sh2.warm(k, true);
                    }
                })?);
            }
        }
        let mut counts = vec![0u32; n_layers * n_exp];
        if let Some(p) = &cfg.counts_load {
            match load_counts(p, n_layers, n_exp) {
                Ok(c) => counts = c,
                Err(e) => tracing::warn!(target: "ds41", "counts file {} not used: {e}", p.display()),
            }
        }
        let mut s = Self { sh, cfg, arena, ix, tx: Some(tx), workers, filler: None, asked: 0, last_sel: vec![Vec::new(); n_layers], predicted: None, counts, n_layers };
        s.start_fill();
        Ok(s)
    }

    fn start_fill(&mut self) {
        if !self.cfg.fill || self.sh.host.lock().unwrap().is_none() {
            return;
        }
        let n_exp = self.sh.n_exp;
        let mut keys: Vec<Key> = (0..(self.n_layers * n_exp) as u32).collect();
        if self.counts.iter().any(|c| *c > 0) {
            keys.sort_by_key(|k| std::cmp::Reverse(self.counts[*k as usize]));
        }
        let sh = self.sh.clone();
        let budget = self.cfg.host_bytes;
        self.filler = std::thread::Builder::new()
            .name("ds41-fill".into())
            .spawn(move || {
                let mut used = 0u64;
                for k in keys {
                    if sh.stop.load(Ordering::Relaxed) || used + sh.span(k) as u64 > budget {
                        break;
                    }
                    sh.warm(k, false);
                    used += sh.span(k) as u64;
                }
            })
            .ok();
    }

    pub fn arena_total(&self) -> u64 {
        self.ix.total()
    }

    /// Part offsets (gate, up, down) inside a blob, and the formats.
    pub fn layout(&self, layer: usize) -> ([u32; 3], [u32; 3]) {
        (self.sh.specs[layer].layout().0, self.sh.specs[layer].fmt)
    }

    pub fn kernel_tags(&self, layer: usize) -> (&'static str, &'static str) {
        let f = self.sh.specs[layer].fmt;
        (tag(f[0]).unwrap(), tag(f[2]).unwrap())
    }

    /// Most blobs one `acquire` may ask for.
    pub fn max_keys(&self) -> usize {
        let max_span = self.sh.specs.iter().map(|s| s.span()).max().unwrap_or(1).div_ceil(64 << 10) * (64 << 10);
        (self.ix.total().saturating_sub(self.ix.pinned_bytes()) / max_span) as usize
    }

    pub fn arena(&self) -> &CuBuf {
        &self.arena
    }

    /// Make `experts` of `layer` resident on the card and lease them; offsets are in the order asked.
    pub fn acquire(&mut self, g: &CudaGpu, layer: usize, experts: &[u32]) -> Result<Lease> {
        let n_exp = self.sh.n_exp as u32;
        let keys: Vec<Key> = experts.iter().map(|e| layer as u32 * n_exp + e).collect();
        let mut distinct = keys.clone();
        distinct.sort_unstable();
        distinct.dedup();
        self.asked += distinct.len() as u64;
        for k in &keys {
            self.counts[*k as usize] = self.counts[*k as usize].saturating_add(1);
        }
        let sh = self.sh.clone();
        // blobs the card does not hold are read together (host tier or disk), not one after another
        let missing: Vec<Key> = distinct.iter().copied().filter(|k| self.ix.resident(*k).is_none()).collect();
        let t_pre = std::time::Instant::now();
        if !missing.is_empty() { MISS_ACQ.fetch_add(1, Ordering::Relaxed); }
        if missing.len() > 1 && sh.host.lock().unwrap().is_some() {
            std::thread::scope(|sc| {
                for k in &missing {
                    let sh = &sh;
                    sc.spawn(move || { sh.warm(*k, false); });
                }
            });
        }
        PREWARM_NS.fetch_add(t_pre.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut mem = GpuMem { gpu: g, buf: &mut self.arena };
        self.ix.acquire_direct(&keys, &|k| sh.span(k) as u64, &mut mem, &mut |k, off, len, mem| {
            // from the host tier straight to the card, with no copy in between
            if sh.host_write(k, len, off, mem)? {
                sh.c.host_hits.fetch_add(1, Ordering::Relaxed);
                if sh.prefetched.lock().unwrap().remove(&k) {
                    sh.c.host_hits_prefetched.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(());
            }
            let b = sh.get(k, true)?;
            ensure!(b.len() == len, "blob {k}: {} bytes, expected {len}", b.len());
            mem.write(off, &b)
        })
    }

    pub fn release(&mut self, lease: Lease) {
        self.ix.release(lease);
    }

    /// Remember the token's experts at `layer` and ask the host tier for what the next layers
    /// are likely to use: the experts the previous token used there, then the most counted.
    pub fn note_and_prefetch(&mut self, layer: usize, experts: &[u32]) {
        self.last_sel[layer] = experts.to_vec();
        let Some(tx) = &self.tx else { return };
        if self.workers.is_empty() {
            return;
        }
        let n_exp = self.sh.n_exp;
        for d in 1..=self.cfg.ahead {
            let l = layer + d;
            if l >= self.n_layers {
                break;
            }
            let mut want: Vec<u32> = self.last_sel[l].clone();
            if want.is_empty() {
                let mut idx: Vec<u32> = (0..n_exp as u32).collect();
                idx.sort_by_key(|e| std::cmp::Reverse(self.counts[l * n_exp + *e as usize]));
                want = idx.into_iter().take(6).filter(|e| self.counts[l * n_exp + *e as usize] > 0).collect();
            }
            for e in want {
                let k = (l * n_exp) as u32 + e;
                if self.ix.resident(k).is_none() {
                    self.sh.c.prefetch_issued.fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(k);
                }
            }
        }
    }

    /// Ask the host tier for the experts a look-ahead router named for `layer`.
    pub fn prefetch_predicted(&mut self, layer: usize, experts: &[u32]) {
        let Some(tx) = &self.tx else { return };
        if self.workers.is_empty() {
            return;
        }
        let n_exp = self.sh.n_exp;
        for e in experts {
            let k = (layer * n_exp) as u32 + e;
            if self.ix.resident(k).is_none() {
                self.sh.c.prefetch_issued.fetch_add(1, Ordering::Relaxed);
                let _ = tx.send(k);
            }
        }
    }

    /// Remember what was predicted for `layer` (the nearest layer), to score it when it is known.
    pub fn note_prediction(&mut self, layer: usize, experts: &[u32]) {
        self.predicted = Some((layer, experts.to_vec()));
    }

    /// Score the prediction made for `layer` against what the router chose.
    pub fn check_prediction(&mut self, layer: usize, chosen: &[u32]) {
        if let Some((l, p)) = &self.predicted {
            if *l == layer {
                let hit = chosen.iter().filter(|e| p.contains(e)).count() as u64;
                self.sh.c.pred_hit.fetch_add(hit, Ordering::Relaxed);
                self.sh.c.pred_total.fetch_add(chosen.len() as u64, Ordering::Relaxed);
            }
        }
    }

    pub fn stats(&self) -> PoolStats {
        let c = &self.sh.c;
        let a = self.ix.stats;
        PoolStats {
            asked: self.asked,
            arena_hits: a.hits,
            host_hits: c.host_hits.load(Ordering::Relaxed),
            host_hits_prefetched: c.host_hits_prefetched.load(Ordering::Relaxed),
            disk_blobs: c.disk_blobs.load(Ordering::Relaxed),
            disk_bytes: c.disk_bytes.load(Ordering::Relaxed),
            waited: c.waited.load(Ordering::Relaxed),
            prefetch_issued: c.prefetch_issued.load(Ordering::Relaxed),
            prefetch_read: c.prefetch_read.load(Ordering::Relaxed),
            arena_evictions: a.evictions,
            host_inserts: c.host_inserts.load(Ordering::Relaxed),
            host_refused: c.host_refused.load(Ordering::Relaxed),
            pred_hit: c.pred_hit.load(Ordering::Relaxed),
            pred_total: c.pred_total.load(Ordering::Relaxed),
        }
    }

    /// Load the blobs of the `n` most counted experts into the arena and pin them.
    pub fn pin_top(&mut self, g: &CudaGpu, n: usize) -> Result<usize> {
        let n_exp = self.sh.n_exp;
        let mut idx: Vec<usize> = (0..self.counts.len()).filter(|i| self.counts[*i] > 0).collect();
        idx.sort_by_key(|i| std::cmp::Reverse(self.counts[*i]));
        let budget = self.ix.total() / 4;
        let (mut used, mut done) = (0u64, 0usize);
        for i in idx.into_iter().take(n) {
            let sp = self.sh.span(i as u32) as u64;
            if used + sp > budget {
                break;
            }
            let (l, e) = (i / n_exp, (i % n_exp) as u32);
            let lease = self.acquire(g, l, &[e])?;
            self.ix.pin(i as u32)?;
            self.ix.release(lease);
            used += sp;
            done += 1;
        }
        Ok(done)
    }

    pub fn save_counts(&self) -> Result<()> {
        if let Some(p) = &self.cfg.counts_save {
            save_counts(p, self.n_layers, self.sh.n_exp, &self.counts)?;
        }
        Ok(())
    }
}

impl Drop for ExpertPools {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::Relaxed);
        self.tx.take();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        if let Some(f) = self.filler.take() {
            let _ = f.join();
        }
        let _ = self.save_counts();
    }
}

const COUNTS_MAGIC: &[u8; 4] = b"DSC1";

pub fn save_counts(path: &std::path::Path, n_layers: usize, n_exp: usize, counts: &[u32]) -> Result<()> {
    let mut v = Vec::with_capacity(12 + counts.len() * 4);
    v.extend_from_slice(COUNTS_MAGIC);
    v.extend_from_slice(&(n_layers as u32).to_le_bytes());
    v.extend_from_slice(&(n_exp as u32).to_le_bytes());
    for c in counts {
        v.extend_from_slice(&c.to_le_bytes());
    }
    std::fs::write(path, v)?;
    Ok(())
}

/// Counts of at least `n_layers` layers; a file with more layers is cut, one with fewer is refused.
pub fn load_counts(path: &std::path::Path, n_layers: usize, n_exp: usize) -> Result<Vec<u32>> {
    let b = std::fs::read(path)?;
    ensure!(b.len() >= 12 && &b[..4] == COUNTS_MAGIC, "not a counts file");
    let fl = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let fe = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    ensure!(fe == n_exp, "counts file has {fe} experts per layer, the model {n_exp}");
    ensure!(fl >= n_layers, "counts file covers {fl} layers, need {n_layers}");
    ensure!(b.len() == 12 + fl * fe * 4, "counts file is truncated");
    Ok(b[12..].chunks_exact(4).take(n_layers * n_exp).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_round_trip_and_refuse_wrong_shapes() {
        let d = std::env::temp_dir().join(format!("ds41-counts-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("c.bin");
        let c: Vec<u32> = (0..3 * 8).collect();
        save_counts(&p, 3, 8, &c).unwrap();
        assert_eq!(load_counts(&p, 3, 8).unwrap(), c);
        assert_eq!(load_counts(&p, 2, 8).unwrap(), c[..16].to_vec());
        assert!(load_counts(&p, 4, 8).is_err());
        assert!(load_counts(&p, 3, 9).is_err());
        std::fs::remove_dir_all(&d).ok();
    }
}
