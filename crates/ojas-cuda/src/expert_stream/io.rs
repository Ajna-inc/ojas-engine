//! Disk reads for the streaming engine: `O_DIRECT` files with aligned buffers, a worker pool with
//! three priority classes, cancellation, and device-type defaults (HDD vs NVMe).
//!
//! Plain `libc::pread` from worker threads, as the Metal path does with `F_NOCACHE`. When the
//! filesystem refuses `O_DIRECT` (tmpfs, some FUSE mounts) the file is read buffered and its pages
//! are dropped with `posix_fadvise(DONTNEED)`; `DirectFile::is_direct` says which one you got.
use anyhow::{anyhow, bail, ensure, Result};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const IO_ALIGN: usize = 4096;

/// Heap memory aligned to 4096, as `O_DIRECT` requires. Zero-filled on allocation.
#[derive(Debug)]
pub struct AlignedBuf { ptr: *mut u8, len: usize }
// SAFETY: the buffer is plain owned memory with no interior sharing.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> Self {
        let size = len.max(1).div_ceil(IO_ALIGN) * IO_ALIGN;
        let layout = Layout::from_size_align(size, IO_ALIGN).expect("layout");
        // SAFETY: non-zero size, valid layout.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "out of memory allocating {size} bytes");
        Self { ptr, len }
    }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn as_slice(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    pub fn as_mut_slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) } }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let size = self.len.max(1).div_ceil(IO_ALIGN) * IO_ALIGN;
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.ptr, Layout::from_size_align(size, IO_ALIGN).unwrap()) }
    }
}

/// Profile counters of `read_range_into`: time in the read call, time copying out, read count.
pub static PREAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static COPY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PREADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct PoolJob { file: *const DirectFile, off: u64, out: *mut u8, len: usize, done: std::sync::Arc<(std::sync::Mutex<(usize, Option<String>)>, std::sync::Condvar)> }
// SAFETY: `read_many` blocks until every job it queued has finished, so the pointers stay valid.
unsafe impl Send for PoolJob {}

struct ReadPool { q: std::sync::Mutex<std::collections::VecDeque<PoolJob>>, cv: std::sync::Condvar }

/// Deepest queue the shared reader keeps in flight (`OJAS_READ_DEPTH`, default 24).
fn read_pool() -> &'static ReadPool {
    static POOL: std::sync::OnceLock<&'static ReadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let pool: &'static ReadPool = Box::leak(Box::new(ReadPool { q: Default::default(), cv: Default::default() }));
        let depth = std::env::var("OJAS_READ_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(24usize).clamp(1, 128);
        for i in 0..depth {
            std::thread::Builder::new().name(format!("ojas-read-{i}")).spawn(move || loop {
                let job = {
                    let mut q = pool.q.lock().unwrap();
                    loop {
                        if let Some(j) = q.pop_front() { break j; }
                        q = pool.cv.wait(q).unwrap();
                    }
                };
                // SAFETY: see `PoolJob`.
                let (file, out) = unsafe { (&*job.file, std::slice::from_raw_parts_mut(job.out, job.len)) };
                let r = file.read_range_into(job.off, out);
                let (m, cv) = &*job.done;
                let mut g = m.lock().unwrap();
                g.0 -= 1;
                if let Err(e) = r { g.1.get_or_insert(format!("{e:#}")); }
                cv.notify_all();
            }).expect("reader thread");
        }
        pool
    })
}

/// Reads in flight right now and the most there have been at once (profile counters).
pub static IN_FLIGHT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Read every `(file offset, destination)` of `jobs` from `file` on the shared reader threads, with
/// all of them queued at once; returns when they are all done.
pub fn read_many(file: &DirectFile, jobs: Vec<(u64, &mut [u8])>) -> Result<()> {
    if jobs.is_empty() { return Ok(()); }
    let done = std::sync::Arc::new((std::sync::Mutex::new((jobs.len(), None)), std::sync::Condvar::new()));
    let pool = read_pool();
    {
        let mut q = pool.q.lock().unwrap();
        for (off, out) in jobs {
            q.push_back(PoolJob { file: file as *const _, off, out: out.as_mut_ptr(), len: out.len(), done: done.clone() });
        }
    }
    pool.cv.notify_all();
    let (m, cv) = &*done;
    let mut g = m.lock().unwrap();
    while g.0 > 0 { g = cv.wait(g).unwrap(); }
    match g.1.take() { Some(e) => Err(anyhow!("{e}")), None => Ok(()) }
}

/// A file opened for streaming reads.
pub struct DirectFile { file: File, direct: bool, pub size: u64 }

impl DirectFile {
    /// Open read-only with `O_DIRECT`; fall back to a buffered open (logged) when refused.
    pub fn open(path: &Path) -> Result<Self> {
        let size = std::fs::metadata(path)?.len();
        match std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
            Ok(file) => {
                // some filesystems accept the flag at open and fail on the first read: probe once
                let df = Self { file, direct: true, size };
                let mut probe = AlignedBuf::new(IO_ALIGN);
                match df.pread(0, probe.as_mut_slice()) {
                    Ok(_) => Ok(df),
                    Err(_) => {
                        tracing::warn!(target: "expert_stream", "O_DIRECT read refused on {}; using buffered reads", path.display());
                        Ok(Self { file: File::open(path)?, direct: false, size })
                    }
                }
            }
            Err(e) => {
                tracing::warn!(target: "expert_stream", "O_DIRECT open of {} failed ({e}); using buffered reads", path.display());
                Ok(Self { file: File::open(path)?, direct: false, size })
            }
        }
    }
    /// Buffered open (the fallback path), for filesystems without `O_DIRECT` and for tests.
    pub fn open_buffered(path: &Path) -> Result<Self> {
        Ok(Self { file: File::open(path)?, direct: false, size: std::fs::metadata(path)?.len() })
    }
    pub fn is_direct(&self) -> bool { self.direct }

    /// Read up to `buf.len()` bytes at `off`, looping over short reads. Returns bytes read (short only at EOF).
    /// For a direct file `off`, the buffer address and its length must be multiples of 4096.
    pub fn pread(&self, off: u64, buf: &mut [u8]) -> Result<usize> {
        if self.direct {
            ensure!(off % IO_ALIGN as u64 == 0 && buf.len() % IO_ALIGN == 0 && buf.as_ptr() as usize % IO_ALIGN == 0,
                "O_DIRECT read needs 4096-aligned offset, length and address (off {off}, len {})", buf.len());
        }
        let mut done = 0usize;
        while done < buf.len() {
            // SAFETY: the pointer and length describe the unread tail of `buf`.
            let n = unsafe { libc::pread(self.file.as_raw_fd(), buf[done..].as_mut_ptr() as *mut _, buf.len() - done, (off + done as u64) as libc::off_t) };
            if n < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted { continue; }
                return Err(anyhow!("pread at {}: {e}", off + done as u64));
            }
            if n == 0 { break; }
            done += n as usize;
        }
        if !self.direct && done > 0 {
            // keep the page cache out of the picture, the point of O_DIRECT
            unsafe { libc::posix_fadvise(self.file.as_raw_fd(), off as libc::off_t, done as libc::off_t, libc::POSIX_FADV_DONTNEED) };
        }
        Ok(done)
    }

    /// Read exactly `out.len()` bytes at `off` into `out`, for any alignment, through a per-thread
    /// aligned buffer that is reused (a fresh zeroed buffer per read costs page faults and a copy).
    pub fn read_range_into(&self, off: u64, out: &mut [u8]) -> Result<()> {
        thread_local! { static SCRATCH: std::cell::RefCell<Option<AlignedBuf>> = const { std::cell::RefCell::new(None) }; }
        let len = out.len();
        ensure!(off + len as u64 <= self.size, "read of [{off}, {}) past the end of the file ({})", off + len as u64, self.size);
        let start = off / IO_ALIGN as u64 * IO_ALIGN as u64;
        let end = (off + len as u64).div_ceil(IO_ALIGN as u64) * IO_ALIGN as u64;
        let need = (end - start) as usize;
        SCRATCH.with(|c| {
            let mut c = c.borrow_mut();
            if c.as_ref().is_none_or(|b| b.len() < need) { *c = Some(AlignedBuf::new(need.max(8 << 20))); }
            let buf = c.as_mut().unwrap();
            let t = std::time::Instant::now();
            let got = self.pread(start, &mut buf.as_mut_slice()[..need])?;
            PREAD_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            PREADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ensure!(got as u64 >= off + len as u64 - start, "short read: {got} bytes");
            let a = (off - start) as usize;
            let t = std::time::Instant::now();
            out.copy_from_slice(&buf.as_slice()[a..a + len]);
            COPY_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        })
    }

    /// Read exactly `[off, off+len)` for any alignment: reads the covering aligned span and slices out.
    pub fn read_range(&self, off: u64, len: usize) -> Result<Vec<u8>> {
        ensure!(off + len as u64 <= self.size, "read of [{off}, {}) past the end of the file ({})", off + len as u64, self.size);
        let start = off / IO_ALIGN as u64 * IO_ALIGN as u64;
        let end = (off + len as u64).div_ceil(IO_ALIGN as u64) * IO_ALIGN as u64;
        let mut buf = AlignedBuf::new((end - start) as usize);
        let got = self.pread(start, buf.as_mut_slice())?;
        ensure!(got as u64 >= off + len as u64 - start, "short read: {got} bytes");
        let a = (off - start) as usize;
        Ok(buf.as_slice()[a..a + len].to_vec())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind { Hdd, Nvme, Unknown }

/// Rotational flag of the device holding `path`, from `/sys/dev/block/<maj:min>/queue/rotational`
/// (or the parent disk of a partition). `Unknown` when sysfs does not say (overlay, tmpfs, network).
pub fn detect_device(path: &Path) -> DeviceKind {
    let Ok(meta) = std::fs::metadata(path) else { return DeviceKind::Unknown };
    let dev = meta.dev();
    let (maj, min) = (libc::major(dev), libc::minor(dev));
    let base = format!("/sys/dev/block/{maj}:{min}");
    for rel in ["queue/rotational", "../queue/rotational"] {
        if let Ok(s) = std::fs::read_to_string(format!("{base}/{rel}")) {
            // non-rotational is treated as NVMe-class (SATA SSDs get its deeper queue, which they like too)
            return match s.trim() { "1" => DeviceKind::Hdd, "0" => DeviceKind::Nvme, _ => DeviceKind::Unknown };
        }
    }
    DeviceKind::Unknown
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolConfig {
    /// Worker threads == reads in flight (queue depth).
    pub workers: usize,
    /// Serve queued requests of one class in ascending file offset (elevator), else in arrival order.
    pub elevator: bool,
    /// Split reads larger than this into pieces read in parallel (0 = never split).
    pub split_bytes: usize,
}

impl PoolConfig {
    /// Defaults by device (plan table 4.2), overridable by `OJAS_STREAM_WORKERS`,
    /// `OJAS_STREAM_ELEVATOR` (0/1) and `OJAS_STREAM_SPLIT`.
    pub fn for_device(kind: DeviceKind) -> Self {
        let mut c = match kind {
            DeviceKind::Hdd | DeviceKind::Unknown => Self { workers: 2, elevator: true, split_bytes: 0 },
            DeviceKind::Nvme => Self { workers: 4, elevator: false, split_bytes: 2 << 20 },
        };
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        if let Some(w) = env("OJAS_STREAM_WORKERS") { c.workers = w.max(1); }
        if let Some(e) = env("OJAS_STREAM_ELEVATOR") { c.elevator = e != 0; }
        if let Some(s) = env("OJAS_STREAM_SPLIT") { c.split_bytes = s; }
        c
    }
}

/// Priority class; lower is served first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class { Demand = 0, Prefetch = 1, Warm = 2 }

struct Job { class: Class, key: u64, seq: u64, off: u64, len: usize, cancel: Arc<AtomicBool>, tx: Sender<Result<AlignedBuf>> }
impl PartialEq for Job { fn eq(&self, o: &Self) -> bool { (self.class, self.key, self.seq) == (o.class, o.key, o.seq) } }
impl Eq for Job {}
impl PartialOrd for Job { fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl Ord for Job { fn cmp(&self, o: &Self) -> std::cmp::Ordering { (self.class, self.key, self.seq).cmp(&(o.class, o.key, o.seq)) } }

struct Shared { q: Mutex<(BinaryHeap<Reverse<Job>>, bool, bool)>, cv: Condvar, done_order: Mutex<Vec<(u64, Class)>>, reads: AtomicU64, bytes: AtomicU64, cancelled: AtomicU64 }

/// Handle to one queued read.
pub struct Ticket { rx: Receiver<Result<AlignedBuf>>, cancel: Arc<AtomicBool> }
impl Ticket {
    /// Ask the pool not to read this (no effect once the read has started). `wait` then errors.
    pub fn cancel(&self) { self.cancel.store(true, Ordering::SeqCst); }
    pub fn wait(self) -> Result<AlignedBuf> { self.rx.recv().map_err(|_| anyhow!("io pool shut down"))? }
}

pub struct IoPool { shared: Arc<Shared>, workers: Vec<JoinHandle<()>>, file: Arc<DirectFile>, cfg: PoolConfig, seq: AtomicU64 }

impl IoPool {
    /// `paused` starts the workers idle until [`IoPool::resume`], so a caller (or a test) can queue
    /// a batch and have it ordered by class rather than by arrival.
    pub fn new(file: Arc<DirectFile>, cfg: PoolConfig, paused: bool) -> Self {
        let shared = Arc::new(Shared { q: Mutex::new((BinaryHeap::new(), paused, false)), cv: Condvar::new(), done_order: Mutex::new(Vec::new()),
            reads: AtomicU64::new(0), bytes: AtomicU64::new(0), cancelled: AtomicU64::new(0) });
        let workers = (0..cfg.workers.max(1)).map(|_| {
            let (sh, f) = (shared.clone(), file.clone());
            std::thread::spawn(move || worker(sh, f))
        }).collect();
        Self { shared, workers, file, cfg, seq: AtomicU64::new(0) }
    }

    pub fn file(&self) -> &Arc<DirectFile> { &self.file }
    pub fn resume(&self) { self.shared.q.lock().unwrap().1 = false; self.shared.cv.notify_all(); }

    /// Queue a read of `[off, off+len)`; `off` and `len` must be 4096 multiples for a direct file.
    pub fn submit(&self, off: u64, len: usize, class: Class) -> Result<Ticket> {
        if self.file.is_direct() { ensure!(off % IO_ALIGN as u64 == 0 && len % IO_ALIGN == 0, "unaligned request ({off}, {len})"); }
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let seq = self.seq.fetch_add(1, Ordering::SeqCst);
        let key = if self.cfg.elevator { off } else { seq };
        let mut q = self.shared.q.lock().unwrap();
        if q.2 { bail!("io pool shut down"); }
        q.0.push(Reverse(Job { class, key, seq, off, len, cancel: cancel.clone(), tx }));
        drop(q);
        self.shared.cv.notify_one();
        Ok(Ticket { rx, cancel })
    }

    /// `(offset, class)` of every read in the order they finished starting (for tests and tuning).
    pub fn completion_order(&self) -> Vec<(u64, Class)> { self.shared.done_order.lock().unwrap().clone() }
    pub fn reads(&self) -> u64 { self.shared.reads.load(Ordering::SeqCst) }
    pub fn bytes(&self) -> u64 { self.shared.bytes.load(Ordering::SeqCst) }
    pub fn cancelled(&self) -> u64 { self.shared.cancelled.load(Ordering::SeqCst) }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        { let mut q = self.shared.q.lock().unwrap(); q.2 = true; q.1 = false; }
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) { let _ = w.join(); }
    }
}

fn worker(sh: Arc<Shared>, file: Arc<DirectFile>) {
    loop {
        let job = {
            let mut q = sh.q.lock().unwrap();
            loop {
                if q.2 && q.0.is_empty() { return; }
                if !q.1 { if let Some(Reverse(j)) = q.0.pop() { break j; } }
                if q.2 { return; }
                q = sh.cv.wait(q).unwrap();
            }
        };
        if job.cancel.load(Ordering::SeqCst) {
            sh.cancelled.fetch_add(1, Ordering::SeqCst);
            let _ = job.tx.send(Err(anyhow!("cancelled")));
            continue;
        }
        sh.done_order.lock().unwrap().push((job.off, job.class));
        let mut buf = AlignedBuf::new(job.len);
        let r = file.pread(job.off, buf.as_mut_slice()).and_then(|n| {
            if n == job.len { Ok(()) } else { Err(anyhow!("short read at {}: {n} of {}", job.off, job.len)) }
        });
        sh.reads.fetch_add(1, Ordering::SeqCst);
        sh.bytes.fetch_add(job.len as u64, Ordering::SeqCst);
        let _ = job.tx.send(r.map(|_| buf));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_stream::blob::test_util::{dir, pattern};

    fn make(tag: &str, len: usize) -> (std::path::PathBuf, Vec<u8>) {
        let d = dir(tag);
        let data = pattern(len, 5);
        let p = d.join("data.bin");
        std::fs::write(&p, &data).unwrap();
        (p, data)
    }

    #[test]
    fn reads_are_byte_exact_aligned_and_unaligned() {
        let (p, data) = make("io1", 1 << 20);
        let f = DirectFile::open(&p).unwrap();
        eprintln!("direct = {}", f.is_direct());
        for (off, len) in [(0u64, 4096usize), (8192, 65536), (123, 5000), (4095, 2), (1000000, 48576)] {
            assert_eq!(f.read_range(off, len).unwrap(), data[off as usize..off as usize + len], "({off}, {len})");
        }
        assert!(f.read_range(1 << 20, 1).is_err(), "reading past the end must fail");
        let mut b = AlignedBuf::new(4096);
        assert!(f.is_direct().then(|| f.pread(1, b.as_mut_slice()).is_err()).unwrap_or(true), "unaligned direct read must be refused");
        std::fs::remove_dir_all(p.parent().unwrap()).ok();
    }

    #[test]
    fn buffered_fallback_serves_the_same_bytes() {
        let (p, data) = make("io0", 1 << 19);
        let f = DirectFile::open_buffered(&p).unwrap();
        assert!(!f.is_direct());
        assert_eq!(f.read_range(777, 100000).unwrap(), data[777..100777]);
        let pool = IoPool::new(Arc::new(f), PoolConfig { workers: 2, elevator: true, split_bytes: 0 }, false);
        assert_eq!(pool.submit(8192, 8192, Class::Demand).unwrap().wait().unwrap().as_slice(), &data[8192..16384]);
        assert_eq!(pool.submit(1, 100, Class::Demand).unwrap().wait().unwrap().as_slice(), &data[1..101], "buffered reads need no alignment");
        std::fs::remove_dir_all(p.parent().unwrap()).ok();
    }

    #[test]
    fn pool_returns_exact_bytes_for_many_concurrent_reads() {
        let (p, data) = make("io2", 4 << 20);
        let pool = IoPool::new(Arc::new(DirectFile::open(&p).unwrap()), PoolConfig { workers: 4, elevator: false, split_bytes: 0 }, false);
        let tickets: Vec<_> = (0..64u64).map(|i| (i, pool.submit(((i * 7) % 60) * 65536, 65536, Class::Demand).unwrap())).collect();
        for (i, t) in tickets {
            let off = ((i * 7) % 60) as usize * 65536;
            assert_eq!(t.wait().unwrap().as_slice(), &data[off..off + 65536]);
        }
        assert_eq!(pool.reads(), 64);
        assert_eq!(pool.bytes(), 64 * 65536);
        std::fs::remove_dir_all(p.parent().unwrap()).ok();
    }

    #[test]
    fn demand_goes_before_prefetch_before_warm_and_elevator_sorts_within_a_class() {
        let (p, _) = make("io3", 1 << 20);
        let pool = IoPool::new(Arc::new(DirectFile::open(&p).unwrap()), PoolConfig { workers: 1, elevator: true, split_bytes: 0 }, true);
        let mut t = Vec::new();
        for (off, c) in [(0x30000u64, Class::Warm), (0x20000, Class::Prefetch), (0x80000, Class::Demand), (0x10000, Class::Demand), (0x50000, Class::Demand), (0x00000, Class::Warm)] {
            t.push(pool.submit(off, 4096, c).unwrap());
        }
        pool.resume();
        for x in t { x.wait().unwrap(); }
        let got: Vec<u64> = pool.completion_order().iter().map(|x| x.0).collect();
        assert_eq!(got, vec![0x10000, 0x50000, 0x80000, 0x20000, 0x00000, 0x30000]);
        std::fs::remove_dir_all(p.parent().unwrap()).ok();
    }

    #[test]
    fn cancelled_prefetch_is_not_read() {
        let (p, _) = make("io4", 1 << 20);
        let pool = IoPool::new(Arc::new(DirectFile::open(&p).unwrap()), PoolConfig { workers: 1, elevator: false, split_bytes: 0 }, true);
        let keep = pool.submit(0, 4096, Class::Demand).unwrap();
        let drop_me = pool.submit(4096, 4096, Class::Prefetch).unwrap();
        drop_me.cancel();
        pool.resume();
        keep.wait().unwrap();
        assert!(drop_me.wait().unwrap_err().to_string().contains("cancelled"));
        assert_eq!((pool.reads(), pool.cancelled()), (1, 1));
        std::fs::remove_dir_all(p.parent().unwrap()).ok();
    }

    #[test]
    fn bad_requests_error_instead_of_returning_garbage() {
        let (p, _) = make("io5", 8192);
        let pool = IoPool::new(Arc::new(DirectFile::open(&p).unwrap()), PoolConfig::for_device(DeviceKind::Hdd), false);
        // reading past EOF: a short read must surface as an error
        assert!(pool.submit(4096, 8192, Class::Demand).unwrap().wait().is_err());
        std::fs::remove_dir_all(p.parent().unwrap()).ok();
    }

    #[test]
    fn device_defaults_follow_the_plan_table() {
        let h = PoolConfig::for_device(DeviceKind::Hdd);
        let n = PoolConfig::for_device(DeviceKind::Nvme);
        if std::env::var_os("OJAS_STREAM_WORKERS").is_none() { assert_eq!((h.workers, n.workers), (2, 4)); }
        assert!(h.elevator || std::env::var_os("OJAS_STREAM_ELEVATOR").is_some());
        let _ = detect_device(Path::new("/"));
    }
}
