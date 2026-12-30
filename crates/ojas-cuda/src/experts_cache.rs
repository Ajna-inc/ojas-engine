//! Routed experts that are not all on the card: a pool of slots per layer, filled from the file as the router asks.
//!
//! A layer's pool holds `slots` experts (gate, up and down of each, in the planar form of `pq`) in groups of `slots * ffn`
//! rows. Kernels address an expert by its row range, so a slot index stands for the expert in it: after the router has
//! chosen, the chosen ids are looked up here, missing experts are read from the file into free or evictable slots, and the
//! kernels run with slot indices in place of expert ids. One row at a time: the result of a row is the same as with every
//! expert on the card (the same weights go through the same kernels), only the order of the launches changes.
//!
//! Tiers: card slots (the pool), host memory (planar rows kept after a read, up to a byte budget, shared by all layers),
//! the file (positioned reads, optionally with `O_DIRECT` so the page cache is not what holds the experts). Nothing is
//! ever written back. Eviction on the card is by use count with the least recent first among equals (or plain recency,
//! `OJAS_Q4_CACHE_POLICY=lru`). A use count is kept for every expert, also while it is out, and can be saved and loaded
//! (`OJAS_Q4_FREQ_SAVE` / `OJAS_Q4_FREQ_LOAD`): a pool then starts with the experts of the saved run that were used most.
use super::*;
use crate::pq::{PqFmt, Staged};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};

/// What the caches of all layers did. Counts are of (row, layer, expert) lookups.
#[derive(Default)]
pub struct CacheStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    /// misses served from the host tier
    pub host_hits: AtomicU64,
    pub evictions: AtomicU64,
    /// bytes read from the file, and nanoseconds spent reading and re-laying them out
    pub file_bytes: AtomicU64,
    pub read_ns: AtomicU64,
    /// bytes put on the card and nanoseconds spent on that
    pub up_bytes: AtomicU64,
    pub up_ns: AtomicU64,
    /// nanoseconds the rows waited in `route -> read the ids` (the card draining) and in total in the cached path
    pub route_ns: AtomicU64,
    pub total_ns: AtomicU64,
    /// experts fetched ahead of the row that needs them: asked for, used by a lookup that missed, and nanoseconds a row waited for one still being read
    pub ahead_issued: AtomicU64,
    pub ahead_used: AtomicU64,
    pub ahead_wait_ns: AtomicU64,
    /// misses of the host tier that were read straight from the file by the row itself
    pub demand_reads: AtomicU64,
    /// guesses by distance (1..=8 layers ahead) and source (0 router on the row's input, 1 the last row's choice here): experts guessed, of them chosen, and the experts chosen
    pub guess: [[[AtomicU64; 3]; 2]; 9],
}

/// A copy of the counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub host_hits: u64,
    pub evictions: u64,
    pub file_bytes: u64,
    pub read_ms: f64,
    pub up_bytes: u64,
    pub up_ms: f64,
    pub route_ms: f64,
    pub total_ms: f64,
    pub ahead_issued: u64,
    pub ahead_used: u64,
    pub ahead_wait_ms: f64,
    pub demand_reads: u64,
    /// per distance 1..=8: [router guessed, router right, last guessed, last right, chosen]
    pub guess: [[u64; 5]; 8],
}

impl CacheStats {
    pub fn snapshot(&self) -> CacheSnapshot {
        let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e6;
        CacheSnapshot { hits: self.hits.load(Relaxed), misses: self.misses.load(Relaxed), host_hits: self.host_hits.load(Relaxed),
            evictions: self.evictions.load(Relaxed), file_bytes: self.file_bytes.load(Relaxed), read_ms: ms(&self.read_ns),
            up_bytes: self.up_bytes.load(Relaxed), up_ms: ms(&self.up_ns), route_ms: ms(&self.route_ns), total_ms: ms(&self.total_ns),
            ahead_issued: self.ahead_issued.load(Relaxed), ahead_used: self.ahead_used.load(Relaxed), ahead_wait_ms: ms(&self.ahead_wait_ns), demand_reads: self.demand_reads.load(Relaxed),
            guess: std::array::from_fn(|d| { let g = &self.guess[d + 1]; [g[0][0].load(Relaxed), g[0][1].load(Relaxed), g[1][0].load(Relaxed), g[1][1].load(Relaxed), g[0][2].load(Relaxed)] }) }
    }
}

impl CacheSnapshot {
    pub fn hit_rate(&self) -> f64 { self.hits as f64 / (self.hits + self.misses).max(1) as f64 }
}

/// How experts are chosen to leave a pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy { Lfu, Lru }

/// What all the layers of a model share: the file, the host tier, the counters and the options.
pub struct Shared {
    pub file: Gguf,
    pub stats: CacheStats,
    pub policy: Policy,
    /// reads that skip the page cache
    pub direct: bool,
    direct_files: Mutex<Vec<Option<Arc<std::fs::File>>>>,
    host: Mutex<Host>,
    /// bytes of host memory the host tier may hold
    pub host_budget: usize,
    /// threads reading and laying out the misses of a row
    pub threads: usize,
    /// layers ahead whose experts are guessed and read while the card computes (0: off)
    pub depth: usize,
    /// guesses are scored but nothing is read ahead (OJAS_Q4_AHEAD_DRY=1); the last row's choice is read ahead too (OJAS_Q4_GUESS_LAST=1; off: it adds reads and no hits)
    dry: bool,
    use_last: bool,
    /// every layer's files, router and what is in its pool, by layer number
    layers: Mutex<HashMap<usize, Arc<Info>>>,
    /// experts being read or read ahead of need, waiting for the lookup that asked
    ahead: Mutex<Ahead>,
    ready: Condvar,
    tx: OnceLock<Mutex<mpsc::Sender<Job>>>,
}

/// Experts read ahead: pending (a worker has them to read) or ready (read, not yet used), with the order they were asked in.
#[derive(Default)]
struct Ahead { map: HashMap<(usize, u32), (Option<Arc<[Staged; 3]>>, u64)>, seq: u64, bytes: usize }

/// What a layer is, for the threads that guess and read ahead of the row.
struct Info {
    t: [Tensor; 3],
    cfg: ExpertCfg,
    /// router rows (`experts * d`) and bias, as the card has them
    router: Vec<f32>,
    bias: Option<Vec<f32>>,
    /// per expert: in the pool now
    present: Vec<AtomicBool>,
    /// the experts the last row chose here
    last: Mutex<Vec<u32>>,
    /// use counts loaded for a warm start
    uses: Option<Vec<u32>>,
    /// the latest guess made for this layer from the layers before it, by distance: (router's, last row's)
    guessed: Mutex<[Option<(Vec<u32>, Vec<u32>)>; 9]>,
}

enum Job { Fetch(usize, u32), Guess { layer: usize, dl: usize, x: Vec<f32> } }

/// Bytes the experts read ahead may hold before the oldest unused go.
const AHEAD_BYTES: usize = 1536 << 20;

/// Bytes of memory the machine says it can give without swapping.
fn avail_bytes() -> usize {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| t.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok())).map_or(usize::MAX, |kb| kb << 10)
}

#[derive(Default)]
struct Host {
    rows: HashMap<(usize, u32), (Arc<[Staged; 3]>, u64)>,
    bytes: usize,
    tick: u64,
}

impl Shared {
    pub fn new(file: Gguf, host_budget: usize, direct: bool, policy: Policy) -> Shared {
        let parts = file.shard_paths().len().max(1);
        let threads = std::env::var("OJAS_Q4_CACHE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).clamp(1, 32);
        let depth = std::env::var("OJAS_Q4_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(2usize).min(8);
        Shared { file, stats: CacheStats::default(), policy, direct, direct_files: Mutex::new(vec![None; parts]), host: Mutex::default(), host_budget, threads, depth,
                 dry: std::env::var("OJAS_Q4_AHEAD_DRY").is_ok_and(|v| v == "1"), use_last: std::env::var("OJAS_Q4_GUESS_LAST").map_or(false, |v| v == "1"),
                 layers: Mutex::default(), ahead: Mutex::default(), ready: Condvar::new(), tx: OnceLock::new() }
    }

    /// Start the threads that read ahead (once). They hold the tier only while they work, and end when it is dropped.
    pub fn arm(self: &Arc<Self>) {
        if self.tx.get().is_some() { return; }
        let (tx, rx) = mpsc::channel::<Job>();
        if self.tx.set(Mutex::new(tx)).is_err() { return; }
        let rx = Arc::new(Mutex::new(rx));
        let n = std::env::var("OJAS_Q4_AHEAD_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).clamp(1, 32);
        for _ in 0..n {
            let (weak, rx) = (Arc::downgrade(self), rx.clone());
            std::thread::spawn(move || loop {
                let job = { let g = rx.lock().unwrap(); g.recv() };
                let Ok(job) = job else { break };
                let Some(me) = weak.upgrade() else { break };
                me.work(job);
            });
        }
    }

    fn send(&self, j: Job) { if let Some(tx) = self.tx.get() { let _ = tx.lock().unwrap().send(j); } }

    fn info(&self, layer: usize) -> Option<Arc<Info>> { self.layers.lock().unwrap().get(&layer).cloned() }

    fn work(self: &Arc<Self>, job: Job) {
        match job {
            Job::Fetch(layer, e) => {
                let Some(info) = self.info(layer) else { return };
                let src = Src { shared: self.clone(), layer, t: info.t.clone() };
                let r = src.read_planar(e);
                let mut a = self.ahead.lock().unwrap();
                match r {
                    Ok(rows) => {
                        self.host_put((layer, e), rows.clone());
                        a.seq += 1;
                        let sq = a.seq;
                        a.bytes += rows.iter().map(|s| s.len()).sum::<usize>();
                        a.map.insert((layer, e), (Some(rows), sq));
                        // the oldest unused go when too much is waiting
                        while a.bytes > AHEAD_BYTES {
                            let Some((&k, _)) = a.map.iter().filter(|(_, v)| v.0.is_some()).min_by_key(|(_, v)| v.1) else { break };
                            let (old, _) = a.map.remove(&k).unwrap();
                            a.bytes -= old.unwrap().iter().map(|s| s.len()).sum::<usize>();
                        }
                    }
                    Err(_) => { a.map.remove(&(layer, e)); }
                }
                drop(a);
                self.ready.notify_all();
            }
            Job::Guess { layer, dl, x } => {
                let Some(info) = self.info(layer) else { return };
                let d = info.cfg.d;
                if x.len() != d { return; }
                let mut sc: Vec<(f32, u32)> = (0..info.cfg.experts).map(|e| {
                    let w = &info.router[e * d..(e + 1) * d];
                    let mut l = [0f32; 4];
                    for (wc, xc) in w.chunks_exact(4).zip(x.chunks_exact(4)) { for i in 0..4 { l[i] += wc[i] * xc[i]; } }
                    let mut v = l.iter().sum::<f32>();
                    if info.cfg.router == Router::Sigmoid { v = 1.0 / (1.0 + (-v).exp()); }
                    if let Some(b) = &info.bias { v += b[e]; }
                    (v, e as u32)
                }).collect();
                sc.sort_by(|a, b| b.0.total_cmp(&a.0));
                let by_router: Vec<u32> = sc.iter().take(info.cfg.used).map(|v| v.1).collect();
                let by_last: Vec<u32> = info.last.lock().unwrap().clone();
                info.guessed.lock().unwrap()[dl] = Some((by_router.clone(), by_last.clone()));
                if self.dry { return; }
                let mut want = by_router;
                if self.use_last { for e in by_last { if !want.contains(&e) { want.push(e); } } }
                for e in want { self.want(layer, &info, e); }
            }
        }
    }

    /// Have expert `e` of `layer` read ahead of need, unless it is on the card, in the host tier or already asked for.
    fn want(&self, layer: usize, info: &Info, e: u32) {
        if info.present[e as usize].load(Relaxed) || self.host_has((layer, e)) { return; }
        {
            let mut a = self.ahead.lock().unwrap();
            if a.map.contains_key(&(layer, e)) { return; }
            a.map.insert((layer, e), (None, 0));
        }
        self.stats.ahead_issued.fetch_add(1, Relaxed);
        self.send(Job::Fetch(layer, e));
    }

    /// An expert read ahead, waiting for it if a thread is reading it now.
    fn ahead_take(&self, key: (usize, u32)) -> Option<Arc<[Staged; 3]>> {
        let mut a = self.ahead.lock().unwrap();
        let t0 = std::time::Instant::now();
        let mut waited = false;
        loop {
            match a.map.get(&key) {
                None => break None,
                Some((Some(_), _)) => {
                    let (r, _) = a.map.remove(&key).unwrap();
                    let r = r.unwrap();
                    a.bytes -= r.iter().map(|s| s.len()).sum::<usize>();
                    if waited { self.stats.ahead_wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed); }
                    self.stats.ahead_used.fetch_add(1, Relaxed);
                    break Some(r);
                }
                Some((None, _)) => { waited = true; a = self.ready.wait(a).unwrap(); }
            }
        }
    }

    fn host_has(&self, key: (usize, u32)) -> bool { self.host_budget > 0 && self.host.lock().unwrap().rows.contains_key(&key) }

    /// Fill the host tier in the background with the experts most used in the loaded counts (layer by layer without counts), up to its
    /// budget and while the machine keeps `keep_free` bytes available.
    pub fn start_host_fill(self: &Arc<Self>, keep_free: usize) {
        if self.host_budget == 0 { return; }
        let me = self.clone();
        std::thread::spawn(move || {
            let mut order: Vec<(usize, u32, u32)> = Vec::new();
            let layers: Vec<(usize, Arc<Info>)> = { let mut v: Vec<_> = me.layers.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())).collect(); v.sort_by_key(|x| x.0); v };
            for (l, i) in &layers { for e in 0..i.cfg.experts { order.push((*l, e as u32, i.uses.as_ref().map_or(0, |u| u[e]))); } }
            if layers.iter().any(|(_, i)| i.uses.is_some()) { order.sort_by_key(|o| std::cmp::Reverse(o.2)); }
            for (l, e, _) in order {
                if me.host_bytes() + 4_000_000 > me.host_budget || avail_bytes() < keep_free { break; }
                if me.host_has((l, e)) { continue; }
                let Some(info) = me.info(l) else { continue };
                if info.present[e as usize].load(Relaxed) { continue; }
                let src = Src { shared: me.clone(), layer: l, t: info.t.clone() };
                if let Ok(rows) = src.read_planar(e) { me.host_put((l, e), rows); }
            }
        });
    }

    fn direct_file(&self, part: usize) -> Result<Arc<std::fs::File>> {
        use std::os::unix::fs::OpenOptionsExt;
        let mut v = self.direct_files.lock().unwrap();
        if v[part].is_none() {
            let path = self.file.shard_paths().get(part).cloned().context("a part of the file without a path")?;
            v[part] = Some(Arc::new(std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&path).with_context(|| format!("opening {} for direct reads", path.display()))?));
        }
        Ok(v[part].clone().unwrap())
    }

    /// Bytes `off..off + len` of part `part` of the file, calling `then` on them (aligned reads when `direct`).
    fn read<R>(&self, part: usize, off: u64, len: usize, then: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        if !self.direct {
            let mut b = vec![0u8; len];
            self.file.read_at(part, off, &mut b)?;
            return then(&b);
        }
        use std::os::unix::fs::FileExt;
        const A: usize = 4096;
        let f = self.direct_file(part)?;
        let (start, skew) = (off & !(A as u64 - 1), (off % A as u64) as usize);
        let total = (skew + len).next_multiple_of(A);
        // an aligned allocation: a Vec of u8 may start anywhere
        let layout = std::alloc::Layout::from_size_align(total, A)?;
        // SAFETY: the layout has a size above zero; the block is freed below with the same layout and nothing else points at it.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        ensure!(!p.is_null(), "out of memory for a read of {total} bytes");
        struct Free(*mut u8, std::alloc::Layout);
        impl Drop for Free { fn drop(&mut self) { unsafe { std::alloc::dealloc(self.0, self.1) } } }
        let _free = Free(p, layout);
        // SAFETY: `p` is valid for `total` bytes, written only through this slice while it lives.
        let buf = unsafe { std::slice::from_raw_parts_mut(p, total) };
        let mut done = 0;
        while done < total {
            // a read past the end of the file comes back short: the rest stays zero
            let n = f.read_at(&mut buf[done..], start + done as u64)?;
            if n == 0 { break; }
            done += n;
        }
        ensure!(done >= skew + len, "a short direct read: {done} of {} bytes at {start}", skew + len);
        then(&buf[skew..skew + len])
    }

    fn host_get(&self, key: (usize, u32)) -> Option<Arc<[Staged; 3]>> {
        if self.host_budget == 0 { return None; }
        let mut h = self.host.lock().unwrap();
        h.tick += 1;
        let t = h.tick;
        h.rows.get_mut(&key).map(|e| { e.1 = t; e.0.clone() })
    }

    fn host_put(&self, key: (usize, u32), rows: Arc<[Staged; 3]>) {
        if self.host_budget == 0 { return; }
        let size: usize = rows.iter().map(|s| s.len()).sum();
        let mut h = self.host.lock().unwrap();
        h.tick += 1;
        let t = h.tick;
        while h.bytes + size > self.host_budget {
            // the least recently used leaves
            let Some((&k, _)) = h.rows.iter().min_by_key(|(_, e)| e.1) else { return };
            let (old, _) = h.rows.remove(&k).unwrap();
            h.bytes -= old.iter().map(|s| s.len()).sum::<usize>();
        }
        if h.rows.insert(key, (rows, t)).is_none() { h.bytes += size; }
    }

    /// Host bytes the tier holds now.
    pub fn host_bytes(&self) -> usize { self.host.lock().unwrap().bytes }
}

/// Card bytes of one expert of layer `layer`, for sizing pools.
pub fn expert_bytes(shared: &Shared, layer: usize, cfg: &ExpertCfg) -> Result<usize> { Src::expert_bytes_of(shared, layer, cfg) }

/// Where one projection of the experts is in the file.
#[derive(Clone)]
struct Tensor { part: usize, off: u64, ty: u32, fmt: PqFmt, k: usize, /** rows of one expert */ rows: usize, /** file bytes of one expert */ slab: usize }

/// Which expert is in which slot of a pool, and who leaves first: no card, no file, so it can be tested alone.
struct Book {
    /// the expert in each slot, and the slot of each expert
    owner: Vec<Option<u32>>,
    slot_of: Vec<Option<u32>>,
    /// uses of each expert so far (kept while it is out), and when each slot was last used
    uses: Vec<u32>,
    last: Vec<u64>,
    tick: u64,
    policy: Policy,
}

impl Book {
    fn new(slots: usize, experts: usize, policy: Policy, uses: Option<Vec<u32>>) -> Book {
        Book { owner: vec![None; slots], slot_of: vec![None; experts], uses: uses.unwrap_or_else(|| vec![0; experts]), last: vec![0; slots], tick: 0, policy }
    }

    /// A row asks for `chosen`: counts the uses, marks the slots of those present as used now, and returns the absent ones (each once)
    /// with how many of the lookups were served.
    fn ask(&mut self, chosen: &[u32]) -> (Vec<u32>, u64) {
        self.tick += 1;
        let mut miss = Vec::new();
        for &e in chosen {
            self.uses[e as usize] += 1;
            if let Some(s) = self.slot_of[e as usize] { self.last[s as usize] = self.tick; } else if !miss.contains(&e) { miss.push(e); }
        }
        (miss.clone(), chosen.len() as u64 - miss.len() as u64)
    }

    /// The slot a new expert goes to: a free one, else the one whose expert is used least (or longest ago); never one asked for by the
    /// row (`last` is this tick) or one of the experts still to be placed.
    fn victim(&self, to_place: &[u32]) -> Option<usize> {
        if let Some(i) = self.owner.iter().position(|o| o.is_none()) { return Some(i); }
        (0..self.owner.len()).filter(|&i| self.owner[i].is_some_and(|e| !to_place.contains(&e) && self.last[i] != self.tick))
            .min_by_key(|&i| match self.policy {
                Policy::Lfu => (self.uses[self.owner[i].unwrap() as usize], self.last[i]),
                Policy::Lru => (0, self.last[i]),
            })
    }

    /// Put `e` into `slot`, which loses its expert: that one, if any.
    fn put(&mut self, e: u32, slot: usize) -> Option<u32> {
        let old = self.owner[slot].take();
        if let Some(o) = old { self.slot_of[o as usize] = None; }
        self.owner[slot] = Some(e);
        self.slot_of[e as usize] = Some(slot as u32);
        self.last[slot] = self.tick;
        old
    }
}

struct Slots {
    book: Book,
    pool: Glu,
    /// the ids the kernels take: slots in place of experts
    ids: CuBuf,
}

/// Where a layer's experts come from: shared between the threads that read them.
struct Src {
    shared: Arc<Shared>,
    layer: usize,
    t: [Tensor; 3],
}

/// The cache of one layer.
pub struct LayerCache {
    src: Src,
    shared: Arc<Shared>,
    t: [Tensor; 3],
    slots: usize,
    st: RefCell<Slots>,
    info: Arc<Info>,
}

impl Src {
    fn tensors(shared: &Shared, layer: usize, cfg: &ExpertCfg) -> Result<[Tensor; 3]> {
        let mk = |name: &str, k: usize, rows: usize| -> Result<Tensor> {
            let n = format!("blk.{layer}.{name}");
            let (part, off, bytes, ty) = shared.file.tensor_meta(&n).with_context(|| format!("no tensor {n}"))?;
            let fmt = PqFmt::of(ty).with_context(|| format!("{n}: a format without a planar form"))?;
            ensure!(bytes as usize % cfg.experts == 0, "{n}: {bytes} bytes for {} experts", cfg.experts);
            let slab = bytes as usize / cfg.experts;
            let sb = crate::pq::file_row_bytes(ty, k).context("a planar source type")?;
            ensure!(slab == sb * rows, "{n}: an expert is {slab} bytes, not {rows} rows of {sb}");
            Ok(Tensor { part, off, ty, fmt, k, rows, slab })
        };
        Ok([mk(ROUTED[0], cfg.d, cfg.ffn)?, mk(ROUTED[1], cfg.d, cfg.ffn)?, mk(ROUTED[2], cfg.ffn, cfg.d)?])
    }

    /// Card bytes of one expert of layer `layer`, for sizing pools.
    pub(crate) fn expert_bytes_of(shared: &Shared, layer: usize, cfg: &ExpertCfg) -> Result<usize> {
        Ok(Self::tensors(shared, layer, cfg)?.iter().map(|t| t.rows * t.k / 256 * t.fmt.plane_sum()).sum())
    }

    /// The expert `e` of this layer in planar form: from the host tier, else read from the file and laid out. Whether it came from the host.
    fn fetch(&self, e: u32) -> Result<(Arc<[Staged; 3]>, bool)> {
        let sh = &self.shared;
        if let Some(r) = sh.ahead_take((self.layer, e)) { return Ok((r, true)); }
        if let Some(r) = sh.host_get((self.layer, e)) { return Ok((r, true)); }
        sh.stats.demand_reads.fetch_add(1, Relaxed);
        let r = self.read_planar(e)?;
        sh.host_put((self.layer, e), r.clone());
        Ok((r, false))
    }

    /// Read expert `e` of this layer from the file and lay it out (no tier is asked).
    fn read_planar(&self, e: u32) -> Result<Arc<[Staged; 3]>> {
        let sh = &self.shared;
        let t0 = std::time::Instant::now();
        let mk = |t: &Tensor| -> Result<Staged> {
            sh.read(t.part, t.off + (e as usize * t.slab) as u64, t.slab, |raw| PqGroup::stage(t.fmt, t.ty, raw, t.k))
        };
        let r = Arc::new([mk(&self.t[0])?, mk(&self.t[1])?, mk(&self.t[2])?]);
        sh.stats.read_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        sh.stats.file_bytes.fetch_add(self.t.iter().map(|t| t.slab as u64).sum(), Relaxed);
        Ok(r)
    }
}

impl LayerCache {
    pub fn slots(&self) -> usize { self.slots }
    /// Card bytes of one expert (the three projections) in this layer.
    pub fn expert_bytes(&self) -> usize { self.t.iter().map(|t| t.rows * t.k / 256 * t.fmt.plane_sum()).sum() }
}

impl ExpertLayer {
    /// The layer whose tensors start with `prefix` ("blk.3."), its routed experts in a pool of `slots` slots read from `shared.file`
    /// as the router asks. The router, the shared expert and the rest are on the card as in [`ExpertLayer::load`].
    pub fn load_cached(gpu: &CudaGpu, g: &mut Gguf, prefix: &str, cfg: ExpertCfg, shared: Arc<Shared>, layer: usize, slots: usize) -> Result<ExpertLayer> {
        ensure!(cfg.used <= slots, "{slots} slots for {} experts a row", cfg.used);
        let slots = slots.min(cfg.experts);
        let t = Src::tensors(&shared, layer, &cfg)?;
        ensure!(t[0].fmt == t[1].fmt, "gate in {:?} and up in {:?}", t[0].fmt, t[1].fmt);
        let pool = Glu {
            gate: PqGroup::empty(gpu, t[0].fmt, slots * cfg.ffn, cfg.d)?,
            up: PqGroup::empty(gpu, t[1].fmt, slots * cfg.ffn, cfg.d)?,
            down: PqGroup::empty(gpu, t[2].fmt, slots * cfg.d, cfg.ffn)?,
        };
        // the rest of the layer as `load` makes it, with a one-expert stand-in for the routed ones
        let name = |s: &str| format!("{prefix}{s}");
        let shared_w = if cfg.ffn_shared > 0 {
            let mut one = |s: &str| -> Result<PqGroup> {
                let n = name(s);
                Ok(PqGroup::load(gpu, g, std::slice::from_ref(&n))?.with_context(|| format!("{n}: a format without a planar form"))?.remove(0))
            };
            Some(Glu { gate: one(SHARED[0])?, up: one(SHARED[1])?, down: one(SHARED[2])? })
        } else { None };
        let router = floats(g, &name("ffn_gate_inp.weight"))?;
        let mut maybe = |s: &str| if g.tensors.contains_key(&name(s)) { floats(g, &name(s)).map(Some) } else { Ok(None) };
        let gate = if shared_w.is_some() { maybe("ffn_gate_inp_shexp.weight")? } else { None };
        let bias = maybe("exp_probs_b.bias")?;
        let standin = Glu {
            gate: PqGroup::empty(gpu, t[0].fmt, cfg.ffn, cfg.d)?,
            up: PqGroup::empty(gpu, t[1].fmt, cfg.ffn, cfg.d)?,
            down: PqGroup::empty(gpu, t[2].fmt, cfg.d, cfg.ffn)?,
        };
        let mut l = ExpertLayer::new(gpu, ExpertCfg { experts: 1, used: 1, ..cfg.clone() }, &router[..cfg.d], bias.as_deref().map(|b| &b[..1]), standin, shared_w, gate.as_deref())?;
        // the real router and bias
        let mut rows = router.clone();
        rows.extend_from_slice(gate.as_deref().unwrap_or(&[]));
        let up = |v: &[f32]| gpu.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        l.router = up(&rows)?;
        l.bias = bias.as_deref().map(up).transpose()?;
        l.cfg = cfg.clone();
        let ids = gpu.alloc_bytes(4 * cfg.used.max(MAX_USED))?;
        let st = Slots { book: Book::new(slots, cfg.experts, shared.policy, freq_load(layer, cfg.experts)), pool, ids };
        let uses = st.book.uses.iter().any(|&u| u > 0).then(|| st.book.uses.clone());
        let info = Arc::new(Info { t: t.clone(), cfg: cfg.clone(), router: router.clone(), bias: bias.clone(), present: (0..cfg.experts).map(|_| AtomicBool::new(false)).collect(), last: Mutex::new(Vec::new()), uses, guessed: Mutex::new(Default::default()) });
        shared.layers.lock().unwrap().insert(layer, info.clone());
        if shared.depth > 0 { shared.arm(); }
        let lc = LayerCache { src: Src { shared: shared.clone(), layer, t: t.clone() }, shared, t, slots, st: RefCell::new(st), info };
        lc.warm(gpu)?;
        l.cached = Some(lc);
        Ok(l)
    }

    /// Whether the routed experts are in a cache.
    pub fn is_cached(&self) -> bool { self.cached.is_some() }

    /// Card bytes a layer of this kind would hold with its experts in a pool of `slots`: for sizing.
    pub fn cached(&self) -> Option<&LayerCache> { self.cached.as_ref() }

    /// [`ExpertLayer::forward`] for a layer with a pool: row by row, each with the experts it chose made present first.
    pub fn forward_cached(&self, gpu: &CudaGpu, s: &ExpertScratch, x: (&CuBuf, u64), out: (&CuBuf, u64), m: usize, accum: bool, launch: &Launch) -> Result<()> {
        let c = self.cached.as_ref().context("no pool")?;
        let w = (4 * self.cfg.d) as u64;
        if m > 1 && c.shared.depth > 0 {
            // the experts of all the rows are asked for before the first row waits for its own: many reads at once
            for r in 0..m as u64 {
                let chosen = self.route_row(gpu, s, (x.0, x.1 + r * w), launch)?;
                for e in chosen { c.shared.want(c.src.layer, &c.info, e); }
            }
        }
        for r in 0..m as u64 {
            self.one_row_cached(gpu, c, s, (x.0, x.1 + r * w), (out.0, out.1 + r * w), accum, launch)?;
        }
        Ok(())
    }

    /// The router on row `x`: the experts it chose, read back from the card.
    fn route_row(&self, gpu: &CudaGpu, s: &ExpertScratch, x: (&CuBuf, u64), launch: &Launch) -> Result<Vec<u32>> {
        let cfg = &self.cfg;
        let lo = (s.rows * cfg.d) as u64;
        let (d, e, k) = (cfg.d as u32, cfg.experts as u32, cfg.used as u32);
        let scores = cfg.experts + self.shared_gate as usize;
        let bias = self.bias.as_ref().unwrap_or(&self.router);
        let route = [x, (&self.router, 0), (bias, 0), (&s.logit, 0), (&s.ids, 0), (&s.weights, 0), (&s.hi, 0), (&s.hi, lo), (&s.meta, 0), (&s.ctl, 0), (&s.list, 0), (&s.item, 0)];
        launch("exp_route_few", &route, &[d, e, k, self.flags(), cfg.scale.to_bits(), 1, 8], [scores.div_ceil(2) as u32 + 1, 1, 1], [64, 1, 1])?;
        let mut b = vec![0u8; 4 * cfg.used];
        gpu.read_bytes(&s.ids, 0, &mut b)?;
        let chosen: Vec<u32> = b.chunks_exact(4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
        ensure!(chosen.iter().all(|&i| (i as usize) < cfg.experts), "the router chose an expert outside the file's {}: {chosen:?}", cfg.experts);
        Ok(chosen)
    }

    fn one_row_cached(&self, gpu: &CudaGpu, c: &LayerCache, s: &ExpertScratch, x: (&CuBuf, u64), out: (&CuBuf, u64), accum: bool, launch: &Launch) -> Result<()> {
        let cfg = &self.cfg;
        ensure!(s.exact, "room for the prompt path only");
        let t_all = std::time::Instant::now();
        let (lo, alo) = ((s.rows * cfg.d) as u64, (s.rows * (cfg.used * cfg.ffn + cfg.ffn_shared)) as u64);
        let (d, k, n, ns) = (cfg.d as u32, cfg.used as u32, cfg.ffn as u32, cfg.ffn_shared as u32);
        // the card says which experts it chose
        let chosen = self.route_row(gpu, s, x, launch)?;
        c.shared.stats.route_ns.fetch_add(t_all.elapsed().as_nanos() as u64, Relaxed);
        if c.shared.depth > 0 {
            // the same input through the routers of the layers after this one: a guess of what they will ask for, read while this layer computes
            let mut xb = vec![0u8; 4 * cfg.d];
            gpu.read_bytes(x.0, x.1 as usize, &mut xb)?;
            let xf: Vec<f32> = xb.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
            // score what was guessed for this layer
            let mut gs = c.info.guessed.lock().unwrap();
            for dl in 1..=c.shared.depth {
                if let Some((r, l)) = gs[dl].take() {
                    let g = &c.shared.stats.guess[dl];
                    g[0][0].fetch_add(r.len() as u64, Relaxed); g[0][1].fetch_add(r.iter().filter(|e| chosen.contains(e)).count() as u64, Relaxed); g[0][2].fetch_add(chosen.len() as u64, Relaxed);
                    g[1][0].fetch_add(l.len() as u64, Relaxed); g[1][1].fetch_add(l.iter().filter(|e| chosen.contains(e)).count() as u64, Relaxed);
                }
            }
            drop(gs);
            for dl in 1..=c.shared.depth { c.shared.send(Job::Guess { layer: c.src.layer + dl, dl, x: xf.clone() }); }
            *c.info.last.lock().unwrap() = chosen.clone();
        }
        let mut st = c.st.borrow_mut();
        let slot_ids = c.place(gpu, &mut st, &chosen)?;
        gpu.write_bytes(&mut st.ids, 0, &slot_ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let pool = &st.pool;
        let sh = self.shared.as_ref().unwrap_or(pool);
        let f = |g: &PqGroup| g.fmt as u32;
        let bufs = glu(vec![(&s.hi, 0), (&s.hi, lo), (&s.meta, 0), (&st.ids, 0), (&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0)], &[&pool.gate, &pool.up, &sh.gate, &sh.up]);
        launch("exp_gu1", &bufs, &[d, n, k, f(&pool.gate), ns, f(&sh.gate)], [(k * n + ns) / 32, 1, 1], [256, 1, 1])?;
        let bufs = glu(vec![(&s.ahi, 0), (&s.ahi, alo), (&s.ameta, 0), (&st.ids, 0), (&s.weights, 0), out], &[&pool.down, &sh.down]);
        launch("exp_down1", &bufs, &[n, d, k, f(&pool.down), ns, f(&sh.down), accum as u32], [d.div_ceil(DOWN1_WARPS), 1, 1], [32 * DOWN1_WARPS, 1, 1])?;
        c.shared.stats.total_ns.fetch_add(t_all.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }
}

impl LayerCache {
    /// Make the experts `chosen` present and give their slots, in the order asked for.
    fn place(&self, gpu: &CudaGpu, st: &mut Slots, chosen: &[u32]) -> Result<Vec<u32>> {
        let sh = &self.shared;
        let (miss, served) = st.book.ask(chosen);
        sh.stats.hits.fetch_add(served, Relaxed);
        sh.stats.misses.fetch_add(miss.len() as u64, Relaxed);
        if !miss.is_empty() {
            // read and lay out all the misses at once
            let fetched: Vec<Result<(Arc<[Staged; 3]>, bool)>> = if miss.len() == 1 || sh.threads == 1 {
                miss.iter().map(|&e| self.src.fetch(e)).collect()
            } else {
                let src = &self.src;
                let next = std::sync::atomic::AtomicUsize::new(0);
                let out: Mutex<Vec<Option<Result<(Arc<[Staged; 3]>, bool)>>>> = Mutex::new((0..miss.len()).map(|_| None).collect());
                std::thread::scope(|sc| {
                    for _ in 0..sh.threads.min(miss.len()) {
                        sc.spawn(|| loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i >= miss.len() { break; }
                            let r = src.fetch(miss[i]);
                            out.lock().unwrap()[i] = Some(r);
                        });
                    }
                });
                out.into_inner().unwrap().into_iter().map(|r| r.unwrap()).collect()
            };
            let t0 = std::time::Instant::now();
            let mut up = 0u64;
            for (&e, r) in miss.iter().zip(fetched) {
                let (rows, from_host) = r?;
                if from_host { sh.stats.host_hits.fetch_add(1, Relaxed); }
                let slot = st.book.victim(&miss).context("every slot is in use by this row: a pool needs more slots than experts a row takes")?;
                if let Some(old) = st.book.put(e, slot) { sh.stats.evictions.fetch_add(1, Relaxed); self.info.present[old as usize].store(false, Relaxed); }
                self.info.present[e as usize].store(true, Relaxed);
                let (ffn, d) = (self.t[0].rows, self.t[2].rows);
                st.pool.gate.write_rows(gpu, slot * ffn, &rows[0])?;
                st.pool.up.write_rows(gpu, slot * ffn, &rows[1])?;
                st.pool.down.write_rows(gpu, slot * d, &rows[2])?;
                up += rows.iter().map(|s| s.len() as u64).sum::<u64>();
            }
            sh.stats.up_bytes.fetch_add(up, Relaxed);
            sh.stats.up_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        }
        Ok(chosen.iter().map(|&e| st.book.slot_of[e as usize].unwrap()).collect())
    }

    /// Start with the experts most used in a saved run, if one is loaded.
    fn warm(&self, gpu: &CudaGpu) -> Result<()> {
        let mut st = self.st.borrow_mut();
        if st.book.uses.iter().all(|&u| u == 0) { return Ok(()); }
        let mut order: Vec<u32> = (0..st.book.uses.len() as u32).collect();
        order.sort_by_key(|&e| std::cmp::Reverse(st.book.uses[e as usize]));
        let take: Vec<u32> = order.into_iter().take(self.slots).filter(|&e| st.book.uses[e as usize] > 0).collect();
        let before = st.book.uses.clone();
        for chunk in take.chunks(self.slots) {
            // `place` counts a use for each; the saved counts stay as they were
            self.place(gpu, &mut st, chunk)?;
        }
        st.book.uses = before;
        // the warm-up is not a run's own lookups
        self.shared.stats.misses.fetch_sub(take.len() as u64, Relaxed);
        Ok(())
    }

    /// The use counts, for saving.
    pub fn uses(&self) -> Vec<u32> { self.st.borrow().book.uses.clone() }
}

/// Use counts of a saved run (`OJAS_Q4_FREQ_LOAD=file`: `layers * experts` u32, little endian).
fn freq_load(layer: usize, experts: usize) -> Option<Vec<u32>> {
    let p = std::env::var("OJAS_Q4_FREQ_LOAD").ok()?;
    let b = std::fs::read(p).ok()?;
    let at = layer * experts * 4;
    (b.len() >= at + experts * 4).then(|| b[at..at + experts * 4].chunks_exact(4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run rows of asks through a book the way `place` does (without a card), returning the hits.
    fn run(b: &mut Book, rows: &[&[u32]]) -> u64 {
        let mut hits = 0;
        for r in rows {
            let (miss, served) = b.ask(r);
            hits += served;
            for &e in &miss {
                let s = b.victim(&miss).expect("a victim");
                b.put(e, s);
            }
        }
        hits
    }

    #[test]
    fn a_row_never_loses_what_it_asked_for() {
        // two slots, a row of two: the second miss must not evict the first
        let mut b = Book::new(2, 8, Policy::Lfu, None);
        run(&mut b, &[&[0, 1], &[2, 3]]);
        let mut present: Vec<_> = b.owner.iter().flatten().copied().collect();
        present.sort();
        assert_eq!(present, vec![2, 3]);
        assert_eq!(b.slot_of[2].is_some() && b.slot_of[3].is_some(), true);
    }

    #[test]
    fn a_hit_in_the_row_is_not_evicted_by_its_misses() {
        let mut b = Book::new(3, 8, Policy::Lru, None);
        run(&mut b, &[&[0, 1, 2]]);
        // 0 is present and asked for again; 5 and 6 are new and take the places of 1 and 2 (the others), never 0
        let (miss, _) = b.ask(&[0, 5, 6]);
        assert_eq!(miss, vec![5, 6]);
        for &e in &miss { let s = b.victim(&miss).unwrap(); assert_ne!(b.owner[s], Some(0)); b.put(e, s); }
        assert!(b.slot_of[0].is_some());
    }

    #[test]
    fn lfu_keeps_the_often_used_and_lru_the_recent() {
        // expert 0 is used many times early; then 1..=3 stream through a pool of 3
        let mut lfu = Book::new(3, 16, Policy::Lfu, None);
        let mut lru = Book::new(3, 16, Policy::Lru, None);
        let rows: Vec<Vec<u32>> = (0..10).map(|_| vec![0]).chain((1..8).map(|e| vec![e])).collect();
        let rows: Vec<&[u32]> = rows.iter().map(|v| v.as_slice()).collect();
        run(&mut lfu, &rows);
        run(&mut lru, &rows);
        assert!(lfu.slot_of[0].is_some(), "the hot expert stays under LFU");
        assert!(lru.slot_of[0].is_none(), "and goes under LRU");
    }

    #[test]
    fn hit_counts_add_up_with_repeats_in_a_row() {
        let mut b = Book::new(4, 8, Policy::Lfu, None);
        let (miss, served) = b.ask(&[3, 3, 1]);
        assert_eq!((miss.len(), served), (2, 1));
    }

    #[test]
    fn a_saved_count_orders_a_warm_start_and_survives_eviction() {
        let mut b = Book::new(2, 4, Policy::Lfu, Some(vec![0, 5, 9, 1]));
        assert_eq!(b.uses[2], 9);
        let (miss, _) = b.ask(&[2]);
        let s = b.victim(&miss).unwrap();
        b.put(2, s);
        b.ask(&[0]);
        assert_eq!(b.uses[2], 10, "counts keep growing while an expert is in");
        assert_eq!(b.uses[3], 1, "counts of experts out stay");
    }
}
