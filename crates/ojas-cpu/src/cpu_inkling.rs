//! Inkling 2 (`inkling2_loop`) on the CPU: the same computation as the CUDA runner
//! (`ojas_cuda::CudaInkling`), operation for operation, so the GPU path can be checked against it
//! and changes to the chunked path can be tried without a GPU.
//!
//! The weights stay in the file: it is mapped into memory and every matrix is read in its file
//! format (Q4_K, Q6_K, Q5_0, Q8_0, F32). One code path serves a prompt chunk of any length and a
//! single decode step (a chunk of one): each matrix is read once per chunk for all its tokens,
//! each expert once for the tokens routed to it, while the short convolutions and the cache
//! writes advance in position order. The caches hold f16 rows, as on the GPU: every position on
//! the full-attention visits, a ring of the window plus one chunk on the sliding ones.

use crate::cpu_qdot::{dots, has_avx2, quant_32, quant_k, quantized, wants_k, QAct, TOKENS};
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use ojas_formats::gguf::Gguf;
use std::sync::atomic::{AtomicUsize, Ordering};

const HD: usize = 128;
const NREL: usize = 16;
const CONV: usize = 3;

// ---------------------------------------------------------------- the mapped file

/// The model file mapped read-only.
struct Mapped {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    handle: *mut std::ffi::c_void,
    #[cfg(not(windows))]
    _owned: Vec<u8>,
}

// SAFETY: the mapping is read-only and lives as long as the model.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x04;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(file: *mut c_void, attrs: *mut c_void, protect: u32, size_hi: u32, size_lo: u32,
                                  name: *const u16) -> *mut c_void;
        pub fn MapViewOfFile(map: *mut c_void, access: u32, off_hi: u32, off_lo: u32, bytes: usize) -> *mut c_void;
        pub fn UnmapViewOfFile(base: *const c_void) -> i32;
        pub fn CloseHandle(h: *mut c_void) -> i32;
    }
}

impl Mapped {
    #[cfg(windows)]
    fn open(path: &str) -> Result<Mapped> {
        use std::os::windows::io::AsRawHandle;
        let f = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
        let len = f.metadata()?.len() as usize;
        // SAFETY: plain Win32 calls on an open file; the view is checked before use and
        // released in Drop.
        unsafe {
            let h = win::CreateFileMappingW(f.as_raw_handle() as *mut _, std::ptr::null_mut(), win::PAGE_READONLY, 0, 0,
                                            std::ptr::null());
            ensure!(!h.is_null(), "CreateFileMapping failed for {path}");
            let p = win::MapViewOfFile(h, win::FILE_MAP_READ, 0, 0, 0);
            if p.is_null() {
                win::CloseHandle(h);
                bail!("MapViewOfFile failed for {path}");
            }
            Ok(Mapped { ptr: p as *const u8, len, handle: h })
        }
    }

    #[cfg(not(windows))]
    fn open(path: &str) -> Result<Mapped> {
        let owned = std::fs::read(path).with_context(|| format!("reading {path}"))?;
        Ok(Mapped { ptr: owned.as_ptr(), len: owned.len(), _owned: owned })
    }

    fn bytes(&self, off: usize, len: usize) -> &[u8] {
        assert!(off + len <= self.len, "tensor past the end of the file");
        // SAFETY: in bounds of the live read-only mapping.
        unsafe { std::slice::from_raw_parts(self.ptr.add(off), len) }
    }
}

#[cfg(windows)]
impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: the view and handle came from open.
        unsafe {
            win::UnmapViewOfFile(self.ptr as *const _);
            win::CloseHandle(self.handle);
        }
    }
}

// ---------------------------------------------------------------- matrices

fn row_bytes(ty: u32, k: usize) -> Result<usize> {
    Ok(match ty {
        0 => k * 4,
        6 => k / 32 * 22,
        8 => k / 32 * 34,
        12 => k / 256 * 144,
        14 => k / 256 * 210,
        t => bail!("no CPU dot for tensor type {t}"),
    })
}

/// `n` rows of `k` weights in a file format, at byte `off` of the mapping.
#[derive(Clone, Copy)]
struct Mat {
    off: usize,
    ty: u32,
    n: usize,
    k: usize,
    rb: usize,
}

fn dot_f32(row: &[u8], x: &[f32]) -> f32 {
    row.chunks_exact(4).zip(x).map(|(b, v)| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * v).sum()
}

/// The dot of two equal-length vectors, eight partial sums (so it vectorizes).
fn dotf(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 { acc[i] += x[i] * y[i]; }
    }
    acc.iter().sum::<f32>() + tail
}

// ---------------------------------------------------------------- the worker pool
//
// Decoding a token runs a few hundred short parallel steps, so the workers spin for a while
// after each one before they sleep: a step then starts in a few microseconds instead of a wake-up
// of every thread. A step started on a worker (a nested one) or while another thread holds the
// pool runs on the calling thread.

mod pool {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};

    /// How long an idle worker spins before it sleeps (`OJAS_CPU_SPIN_US`, default 500).
    fn spin() -> std::time::Duration {
        static SPIN: OnceLock<std::time::Duration> = OnceLock::new();
        *SPIN.get_or_init(|| std::time::Duration::from_micros(
            std::env::var("OJAS_CPU_SPIN_US").ok().and_then(|v| v.parse().ok()).unwrap_or(500)))
    }

    struct Shared {
        gen: AtomicU64,
        data: AtomicUsize,
        call: AtomicUsize,
        pending: AtomicUsize,
        sleeping: AtomicUsize,
        lock: Mutex<()>,
        wake: Condvar,
    }

    pub struct Pool {
        shared: &'static Shared,
        workers: usize,
        busy: Mutex<()>,
    }

    thread_local! {
        static INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    unsafe fn trampoline<F: Fn(usize, usize) + Sync>(data: usize, id: usize, n: usize) {
        // SAFETY: `data` is the `&F` published by `run`, alive until every worker is done.
        unsafe { (*(data as *const F))(id, n) }
    }

    fn worker(shared: &'static Shared, id: usize, n: usize) {
        INSIDE.with(|c| c.set(true));
        let mut seen = 0u64;
        loop {
            let start = std::time::Instant::now();
            let mut spins = 0u32;
            loop {
                let g = shared.gen.load(Ordering::Acquire);
                if g != seen {
                    seen = g;
                    break;
                }
                spins = spins.wrapping_add(1);
                if spins % 256 != 0 || start.elapsed() < spin() {
                    std::hint::spin_loop();
                    continue;
                }
                let mut guard = shared.lock.lock().unwrap();
                shared.sleeping.fetch_add(1, Ordering::SeqCst);
                while shared.gen.load(Ordering::SeqCst) == seen {
                    guard = shared.wake.wait(guard).unwrap();
                }
                shared.sleeping.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
            }
            let (data, call) = (shared.data.load(Ordering::Acquire), shared.call.load(Ordering::Acquire));
            // SAFETY: `call` is a `trampoline::<F>` for the `F` at `data`.
            unsafe {
                let f: unsafe fn(usize, usize, usize) = std::mem::transmute(call);
                f(data, id, n);
            }
            shared.pending.fetch_sub(1, Ordering::Release);
        }
    }

    impl Pool {
        fn new(threads: usize) -> Pool {
            let shared: &'static Shared = Box::leak(Box::new(Shared {
                gen: AtomicU64::new(0),
                data: AtomicUsize::new(0),
                call: AtomicUsize::new(0),
                pending: AtomicUsize::new(0),
                sleeping: AtomicUsize::new(0),
                lock: Mutex::new(()),
                wake: Condvar::new(),
            }));
            let workers = threads.saturating_sub(1);
            for id in 0..workers {
                std::thread::Builder::new().name(format!("inkling-{id}"))
                    .spawn(move || worker(shared, id, workers + 1)).expect("spawning a worker");
            }
            Pool { shared, workers, busy: Mutex::new(()) }
        }

        /// `f(id, n)` on every worker and the calling thread, returning when all are done.
        pub fn run<F: Fn(usize, usize) + Sync>(&self, f: &F) {
            let nested = INSIDE.with(|c| c.get());
            let guard = if nested { None } else { self.busy.try_lock().ok() };
            if guard.is_none() || self.workers == 0 {
                f(0, 1);
                return;
            }
            let sh = self.shared;
            sh.data.store(f as *const F as usize, Ordering::Release);
            sh.call.store(trampoline::<F> as unsafe fn(usize, usize, usize) as usize, Ordering::Release);
            sh.pending.store(self.workers, Ordering::Release);
            sh.gen.fetch_add(1, Ordering::SeqCst);
            if sh.sleeping.load(Ordering::SeqCst) > 0 {
                let _l = sh.lock.lock().unwrap();
                sh.wake.notify_all();
            }
            INSIDE.with(|c| c.set(true));
            f(self.workers, self.workers + 1);
            INSIDE.with(|c| c.set(false));
            while sh.pending.load(Ordering::Acquire) != 0 {
                std::hint::spin_loop();
            }
        }
    }

    static POOL: OnceLock<Pool> = OnceLock::new();

    /// The process's pool, sized by its first caller.
    pub fn get(threads: usize) -> &'static Pool { POOL.get_or_init(|| Pool::new(threads.max(1))) }
}

/// `f(worker, workers)` on every thread of the pool, or on the caller alone when `threads <= 1`.
fn parallel<F: Fn(usize, usize) + Sync>(threads: usize, f: &F) {
    if threads <= 1 { f(0, 1); } else { pool::get(threads).run(f); }
}

/// One product of [`CpuInkling::grouped`].
struct Product<'a> {
    w: Mat,
    set: usize,
    toks: Option<&'a [usize]>,
}

/// The short convolution of every channel of `x` (`[tokens][channels]`) in token order, on the
/// pool by blocks of channels: `cur[t] = conv` when `replace`, else `cur[t] += conv`.
fn conv_tokens(threads: usize, state: &mut [f32], w: &[f32], x: &[Vec<f32>], cur: &mut [Vec<f32>], scale: f32, replace: bool) {
    let n = state.len() / CONV;
    let sp = Out(state.as_mut_ptr());
    let cp: Vec<Out> = cur.iter_mut().map(|c| Out(c.as_mut_ptr())).collect();
    let next = AtomicUsize::new(0);
    let threads = if x.len() * n < 1 << 15 { 1 } else { threads };
    parallel(threads, &|_, _| {
        let (sp, cp) = (sp, &cp);
        loop {
            let c0 = next.fetch_add(64, Ordering::Relaxed);
            if c0 >= n { break; }
            for i in c0..(c0 + 64).min(n) {
                // SAFETY: channel i's state and outputs are touched by this block alone.
                let s = unsafe { std::slice::from_raw_parts_mut(sp.0.add(i * CONV), CONV) };
                for (t, xt) in x.iter().enumerate() {
                    let o = conv(s, &w[i * 4..i * 4 + 4], None, xt[i], scale);
                    unsafe {
                        let c = cp[t].0.add(i);
                        *c = if replace { o } else { *c + o };
                    }
                }
            }
        }
    });
}

fn has_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    { has_avx2() && std::is_x86_feature_detected!("f16c") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// `a . b` for an f16 `b` of a length divisible by 16.
fn dot_h(a: &[f32], b: &[f16], f16c: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if f16c {
        // SAFETY: F16C, AVX2 and FMA were detected at run time.
        return unsafe { dot_h_x86(a, b) };
    }
    let _ = f16c;
    a.iter().zip(b).map(|(x, y)| x * y.to_f32()).sum()
}

/// `acc += p * b` for an f16 `b` of a length divisible by 16.
fn axpy_h(acc: &mut [f32], p: f32, b: &[f16], f16c: bool) {
    #[cfg(target_arch = "x86_64")]
    if f16c {
        // SAFETY: as above.
        unsafe { axpy_h_x86(acc, p, b) };
        return;
    }
    let _ = f16c;
    for (a, y) in acc.iter_mut().zip(b) { *a += p * y.to_f32(); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_h_x86(a: &[f32], b: &[f16]) -> f32 {
    use std::arch::x86_64::*;
    let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (ap, bp) = (a.as_ptr(), b.as_ptr() as *const u16);
    for i in (0..b.len()).step_by(16) {
        let b0 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i));
        let b1 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i + 8) as *const __m128i));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), b0, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), b1, s1);
    }
    let v = _mm256_add_ps(s0, s1);
    let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_h_x86(acc: &mut [f32], p: f32, b: &[f16]) {
    use std::arch::x86_64::*;
    let pv = _mm256_set1_ps(p);
    let (ap, bp) = (acc.as_mut_ptr(), b.as_ptr() as *const u16);
    for i in (0..b.len()).step_by(8) {
        let bv = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i));
        _mm256_storeu_ps(ap.add(i), _mm256_fmadd_ps(pv, bv, _mm256_loadu_ps(ap.add(i))));
    }
}

/// `f(i)` for `i` in `0..n` on the shared pool, in order.
fn par_map<T: Send + Sync, F: Fn(usize) -> T + Sync>(threads: usize, n: usize, f: F) -> Vec<T> {
    if n <= 1 {
        return (0..n).map(f).collect();
    }
    let cells: Vec<std::sync::OnceLock<T>> = (0..n).map(|_| std::sync::OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    parallel(threads.min(n.max(1)), &|_, _| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n { break; }
        let _ = cells[i].set(f(i));
    });
    cells.into_iter().map(|c| c.into_inner().expect("every item computed")).collect()
}

/// Raw output pointer shared by the workers; every element is written by one of them.
#[derive(Clone, Copy)]
struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

// ---------------------------------------------------------------- the model

enum InNorm {
    Swa(Vec<f32>),
    Full([Vec<f32>; 3]),
}

struct LoopCtl {
    msg_query: Vec<f32>,
    /// `[4][rank][2 n_embd]`, `[4][n_embd][rank]`, `[4][n_embd][rank]`.
    down: Vec<f32>,
    gain: Vec<f32>,
    forget: Vec<f32>,
}

struct Layer {
    norm: InNorm,
    /// `[q | gate | rel | sink]`.
    wqc: Vec<Mat>,
    /// `[k | taps]`, `[v | taps]` (taps on full layers).
    wk: Vec<Mat>,
    wv: Vec<Mat>,
    wo: Mat,
    kconv: Vec<f32>,
    vconv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    rel_bias: Vec<f32>,
    attn_res: Option<(Vec<f32>, usize)>,
    ffn_res: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    router_bias: Vec<f32>,
    /// Experts: matrix of expert 0, and the bytes between experts.
    gate_up: (Mat, usize),
    down: (Mat, usize),
    lp: Option<LoopCtl>,
}

impl Layer {
    fn full(&self) -> bool { matches!(self.norm, InNorm::Full(_)) }
}

#[derive(Clone, Copy)]
struct Visit {
    layer: usize,
    ip: usize,
    slot: usize,
    controlled: bool,
}

/// One visit's cache: f16 K and V rows of `rows` positions (all of them, or a ring).
struct Slot {
    rows: usize,
    k: Vec<f16>,
    v: Vec<f16>,
    /// `[k 3 | v 3 | attn out 3 | ffn out 3]` past inputs per channel.
    conv: Vec<f32>,
}

pub struct CpuInkling {
    map: Mapped,
    d: usize,
    nh: usize,
    nkv: usize,
    n_expert: usize,
    n_used: usize,
    ff: usize,
    rank: usize,
    vocab: usize,
    eps: f32,
    window: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip: f32,
    alpha: f32,
    floor: f32,
    situ_beta: f32,
    situ_lbeta: f32,
    w_scale: f32,
    logit_cap: f32,
    block: usize,
    loop_start: usize,
    loop_end: usize,
    passes: usize,
    context: usize,
    max_chunk: usize,
    threads: usize,
    embd: Mat,
    embd_norm: Vec<f32>,
    out_res: Vec<f32>,
    out_norm: Vec<f32>,
    head: Mat,
    layers: Vec<Layer>,
    slots: Vec<Slot>,
    /// Seconds spent per phase of the layer visits since the last [`CpuInkling::take_times`].
    times: [f64; PHASES.len()],
    gemm_ns: std::sync::atomic::AtomicU64,
    gemm_macs: std::sync::atomic::AtomicU64,
    gemm_all_ns: std::sync::atomic::AtomicU64,
}

/// Add the time since `t` to `acc` and restart `t`.
fn lap(acc: &mut f64, t: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    *acc += (now - *t).as_secs_f64();
    *t = now;
}

/// The phases of a layer visit timed by [`CpuInkling::take_times`].
pub const PHASES: [&str; 7] = ["inputs", "projections", "cache rows", "attention", "output", "router", "experts"];

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

fn rms(x: &[f32], eps: f32) -> f32 { (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt().recip() }

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// The short convolution of one channel: `s` its last three inputs (oldest first), `w` its
/// four taps, `dyn` the input-dependent taps; returns (x + conv) * scale and advances `s`.
fn conv(s: &mut [f32], w: &[f32], dynw: Option<&[f32]>, x: f32, scale: f32) -> f32 {
    let (s0, s1, s2) = (s[0], s[1], s[2]);
    let mut y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    if let Some(t) = dynw { y += x * t[0] + s2 * t[1] + s1 * t[2] + s0 * t[3]; }
    s[0] = s1;
    s[1] = s2;
    s[2] = x;
    (x + y) * scale
}

impl CpuInkling {
    /// Load the model at `path` with caches for `context` positions and prompt chunks of up to
    /// `max_chunk` tokens, running on `threads` threads.
    pub fn load(path: &str, context: usize, max_chunk: usize, threads: usize) -> Result<CpuInkling> {
        let g = Gguf::open(path)?;
        ensure!(g.arch() == "inkling2_loop", "CpuInkling runs inkling2_loop; got {}", g.arch());
        ensure!(g.shard_paths().len() == 1, "a single-file model is expected");
        let map = Mapped::open(path)?;
        let a = |k: &str| format!("inkling2_loop.{k}");
        let mu = |k: &str| -> Result<usize> { g.meta_u32(&a(k)).map(|v| v as usize).with_context(|| format!("missing {}", a(k))) };
        let mf = |k: &str| -> Result<f32> { g.meta_f32(&a(k)).with_context(|| format!("missing {}", a(k))) };
        let first = |k: &str| -> Result<usize> {
            g.int_arr(&a(k)).and_then(|v| v.first().copied()).map(|v| v as usize)
                .or_else(|| g.meta_u32(&a(k)).map(|v| v as usize)).with_context(|| format!("missing {}", a(k)))
        };
        let (d, nh, nkv) = (mu("embedding_length")?, first("attention.head_count")?, first("attention.head_count_kv")?);
        ensure!(mu("attention.key_length")? == HD && nh % nkv == 0 && nh / nkv <= 4, "unsupported attention shape");
        ensure!(mu("shortconv.l_cache")? == CONV + 1 && mu("attention.relative_length")? == NREL, "unsupported convolution or relative width");

        let tensor = |name: &str| -> Result<(usize, u32, Vec<u64>)> {
            let (_, off, _, ty) = g.tensor_meta(name).with_context(|| format!("no tensor {name}"))?;
            Ok((off as usize, ty, g.tensors[name].dims.clone()))
        };
        let mat = |name: &str| -> Result<Mat> {
            let (off, ty, dims) = tensor(name)?;
            let k = dims[0] as usize;
            Ok(Mat { off, ty, n: dims.get(1).copied().unwrap_or(1) as usize, k, rb: row_bytes(ty, k)? })
        };
        let vecf = |name: &str| -> Result<Vec<f32>> {
            let (off, ty, dims) = tensor(name)?;
            ensure!(ty == 0, "{name}: expected F32");
            let n: u64 = dims.iter().product();
            Ok(f32s(map.bytes(off, n as usize * 4)))
        };
        let experts = |name: &str| -> Result<(Mat, usize)> {
            let (off, ty, dims) = tensor(name)?;
            let (k, n, ne) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
            let rb = row_bytes(ty, k)?;
            let _ = ne;
            Ok((Mat { off, ty, n, k, rb }, n * rb))
        };
        let t = |il: usize, s: &str| format!("blk.{il}.{s}.weight");

        let n_layers = mu("block_count")?;
        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let has = |s: &str| g.tensors.contains_key(&t(il, s));
            let full = has("attn_q_inp_norm");
            let norm = if full {
                InNorm::Full([vecf(&t(il, "attn_q_inp_norm"))?, vecf(&t(il, "attn_k_inp_norm"))?, vecf(&t(il, "attn_v_inp_norm"))?])
            } else {
                InNorm::Swa(vecf(&t(il, "attn_norm"))?)
            };
            let wqc = vec![mat(&t(il, "attn_q"))?, mat(&t(il, "attn_gate"))?, mat(&t(il, "attn_rel"))?, mat(&t(il, "attn_sink_proj"))?];
            let (wk, wv) = if full {
                (vec![mat(&t(il, "attn_k"))?, mat(&t(il, "attn_k_conv_proj"))?],
                 vec![mat(&t(il, "attn_v"))?, mat(&t(il, "attn_v_conv_proj"))?])
            } else {
                (vec![mat(&t(il, "attn_k"))?], vec![mat(&t(il, "attn_v"))?])
            };
            let attn_res = if has("attn_res_query") {
                let q = g.tensors[&t(il, "attn_res_query")].dims.get(1).copied().unwrap_or(1) as usize;
                Some((vecf(&t(il, "attn_res_query"))?, q))
            } else { None };
            let lp = if has("loop_msg_query") {
                let cat = |s: &str| -> Result<Vec<f32>> {
                    let mut all = Vec::new();
                    for c in ["q", "k", "v", "ffn"] { all.extend(vecf(&t(il, &format!("loop_{c}_ctrl_{s}")))?); }
                    Ok(all)
                };
                Some(LoopCtl { msg_query: vecf(&t(il, "loop_msg_query"))?, down: cat("down")?, gain: cat("gain")?, forget: cat("forget")? })
            } else { None };
            layers.push(Layer {
                norm, wqc, wk, wv,
                wo: mat(&t(il, "attn_output"))?,
                kconv: vecf(&t(il, "attn_k_conv"))?,
                vconv: vecf(&t(il, "attn_v_conv"))?,
                attn_post_conv: vecf(&t(il, "attn_post_conv"))?,
                ffn_post_conv: vecf(&t(il, "ffn_post_conv"))?,
                q_clip: vecf(&t(il, "attn_q_clip"))?,
                rel_clip: vecf(&t(il, "attn_rel_clip"))?,
                rel_bias: vecf(&t(il, "attn_rel_bias"))?,
                attn_res,
                ffn_res: vecf(&t(il, "ffn_res_query"))?,
                ffn_norm: vecf(&t(il, "ffn_norm"))?,
                router: vecf(&t(il, "ffn_gate_inp"))?,
                router_bias: vecf(&format!("blk.{il}.exp_probs_b.bias"))?,
                gate_up: experts(&t(il, "ffn_gate_up_exps"))?,
                down: experts(&t(il, "ffn_down_exps"))?,
                lp,
            });
        }
        let embd = mat("token_embd.weight")?;
        ensure!(embd.ty == 12, "token_embd must be Q4_K");
        let mut m = CpuInkling {
            d, nh, nkv,
            n_expert: mu("expert_count")?,
            n_used: mu("expert_used_count")?,
            ff: mu("expert_feed_forward_length")?,
            rank: mu("loop.gate_rank")?,
            vocab: mu("vocab_size_unpadded")?,
            eps: mf("attention.layer_norm_rms_epsilon")?,
            window: mu("attention.sliding_window")?,
            extent: mu("attention.relative_extent")?,
            qk_clip: mf("attention.qk_clip")?,
            rel_clip: mf("attention.relative_clip")?,
            alpha: mf("attention.log_scale_alpha")?,
            floor: mu("attention.log_scale_floor")? as f32,
            situ_beta: mf("activation.situ_beta")?,
            situ_lbeta: mf("activation.situ_linear_beta")?,
            w_scale: mf("expert_weights_scale").unwrap_or(1.0),
            logit_cap: mf("final_logit_softcapping").unwrap_or(0.0),
            block: mu("attn_res.block_size")?,
            loop_start: mu("loop.start")?,
            loop_end: mu("loop.end")?,
            passes: mu("loop.count")?,
            context,
            max_chunk,
            threads: threads.max(1),
            embd,
            embd_norm: vecf("token_embd_norm.weight")?,
            out_res: vecf("output_res_query.weight")?,
            out_norm: vecf("output_norm.weight")?,
            head: mat("output.weight")?,
            layers,
            slots: Vec::new(),
            times: [0.0; PHASES.len()],
            gemm_ns: Default::default(),
            gemm_macs: Default::default(),
            gemm_all_ns: Default::default(),
            map,
        };
        let kvw = m.nkv * HD;
        let visits = m.visits();
        m.slots = visits.iter().map(|v| {
            let rows = if m.layers[v.layer].full() { context } else { (m.window + max_chunk).min(context) };
            Slot { rows, k: vec![f16::ZERO; rows * kvw], v: vec![f16::ZERO; rows * kvw],
                   conv: vec![0.0; (2 * kvw + 2 * d) * CONV] }
        }).collect();
        Ok(m)
    }

    pub fn vocab(&self) -> usize { self.vocab }

    /// The seconds spent per phase ([`PHASES`]) since the last call.
    pub fn take_times(&mut self) -> [f64; PHASES.len()] { std::mem::take(&mut self.times) }

    /// Seconds in the quantized products and their multiply-adds since the last call.
    pub fn take_gemm(&mut self) -> (f64, u64, f64) {
        (self.gemm_ns.swap(0, Ordering::Relaxed) as f64 * 1e-9, self.gemm_macs.swap(0, Ordering::Relaxed),
         self.gemm_all_ns.swap(0, Ordering::Relaxed) as f64 * 1e-9)
    }



    /// Bring every page of the weights into this process (in parallel), so the first pass over
    /// them does not take a page fault per page. Returns the bytes touched.
    pub fn touch(&self) -> usize {
        const PAGE: usize = 4096;
        let pages = self.map.len.div_ceil(PAGE);
        let sums = par_map(self.threads, pages.div_ceil(1024), |c| {
            let mut acc = 0u8;
            for pg in c * 1024..((c + 1) * 1024).min(pages) {
                // SAFETY: inside the mapping; a volatile read so the touch is kept.
                acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(self.map.ptr.add(pg * PAGE)) });
            }
            acc
        });
        std::hint::black_box(sums);
        self.map.len
    }

    /// Forget the sequence: zero every cache and convolution state.
    pub fn reset(&mut self) {
        for s in &mut self.slots {
            s.k.fill(f16::ZERO);
            s.v.fill(f16::ZERO);
            s.conv.fill(0.0);
        }
    }

    fn visits(&self) -> Vec<Visit> {
        let (s, e, n) = (self.loop_start, self.loop_end, self.layers.len());
        let mut v = Vec::new();
        let mut slot = 0;
        let mut push = |layer, ip, controlled| { v.push(Visit { layer, ip, slot, controlled }); slot += 1; };
        for il in 0..s { push(il, il, false); }
        for pass in 0..self.passes {
            for ip in s..e { push(ip, ip, pass > 0); }
        }
        for il in e..n { push(il, il, false); }
        v
    }

    // ------------------------------------------------------------ kernels

    /// `y[t] = W x[t]` for every token, each row of every part read once; the parts' outputs
    /// are concatenated.
    fn matmul(&self, parts: &[Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
        let groups: Vec<Product> = parts.iter().map(|p| Product { w: *p, set: 0, toks: None }).collect();
        let outs = self.grouped(&[xs], &groups);
        let n: usize = parts.iter().map(|p| p.n).sum();
        (0..xs.len()).map(|t| {
            let mut row = Vec::with_capacity(n);
            for (p, o) in parts.iter().zip(&outs) { row.extend_from_slice(&o[t * p.n..(t + 1) * p.n]); }
            row
        }).collect()
    }

    /// Several products in one parallel run. Product `g` multiplies its matrix by the tokens
    /// `toks` (all when `None`) of activation set `set`, giving `[tokens][rows]` flat. Each set is
    /// quantized once, in the forms its matrices read; the workers take blocks of rows from any
    /// product and run every token block over them.
    fn grouped(&self, sets: &[&[&[f32]]], groups: &[Product]) -> Vec<Vec<f32>> {
        const ROWS: usize = 16;
        let entry = std::time::Instant::now();
        let avx2 = has_avx2();
        let (mut need_k, mut need_32) = (vec![false; sets.len()], vec![false; sets.len()]);
        for g in groups {
            if quantized(g.w.ty) {
                if wants_k(g.w.ty) { need_k[g.set] = true; } else { need_32[g.set] = true; }
            }
        }
        let items: Vec<(usize, usize)> = (0..sets.len())
            .filter(|&si| need_k[si] || need_32[si])
            .flat_map(|si| (0..sets[si].len()).map(move |t| (si, t))).collect();
        let quant = par_map(if items.len() < 4 { 1 } else { self.threads }, items.len(), |i| {
            let (si, t) = items[i];
            let x = sets[si][t];
            QAct { k: need_k[si].then(|| quant_k(x)), b32: need_32[si].then(|| quant_32(x)) }
        });
        let mut qa: Vec<Vec<Option<&QAct>>> = sets.iter().map(|x| vec![None; x.len()]).collect();
        for (&(si, t), a) in items.iter().zip(&quant) { qa[si][t] = Some(a); }
        let toks: Vec<Vec<usize>> = groups.iter().map(|g| match g.toks {
            Some(t) => t.to_vec(),
            None => (0..sets[g.set].len()).collect(),
        }).collect();
        let mut outs: Vec<Vec<f32>> = groups.iter().zip(&toks).map(|(g, t)| vec![0f32; t.len() * g.w.n]).collect();
        let ptrs: Vec<Out> = outs.iter_mut().map(|o| Out(o.as_mut_ptr())).collect();
        let mut jobs = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            if toks[gi].is_empty() { continue; }
            for r0 in (0..g.w.n).step_by(ROWS) { jobs.push((gi, r0)); }
        }
        let next = AtomicUsize::new(0);
        let clock = std::time::Instant::now();
        let macs: u64 = groups.iter().zip(&toks).map(|(g, t)| (g.w.n * g.w.k * t.len()) as u64).sum();
        parallel(self.threads, &|_, _| {
            let ptrs = &ptrs;
            let mut res = [0f32; TOKENS];
            loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= jobs.len() { break; }
                let (gi, r0) = jobs[j];
                let g = &groups[gi];
                let w = g.w;
                let raw = self.map.bytes(w.off, w.n * w.rb);
                let o = ptrs[gi];
                let tk = &toks[gi];
                let r1 = (r0 + ROWS).min(w.n);
                for t0 in (0..tk.len()).step_by(TOKENS) {
                    let tn = (tk.len() - t0).min(TOKENS);
                    for r in r0..r1 {
                        let row = &raw[r * w.rb..(r + 1) * w.rb];
                        if quantized(w.ty) {
                            let refs: [&QAct; TOKENS] = std::array::from_fn(|i| qa[g.set][tk[t0 + i.min(tn - 1)]].expect("quantized"));
                            dots(w.ty, row, &refs[..tn], &mut res[..tn], avx2);
                        } else {
                            for i in 0..tn { res[i] = dot_f32(row, sets[g.set][tk[t0 + i]]); }
                        }
                        for (i, v) in res[..tn].iter().enumerate() {
                            // SAFETY: element (token t0 + i, row r) of product gi is written by this job alone.
                            unsafe { *o.0.add((t0 + i) * w.n + r) = *v; }
                        }
                    }
                }
            }
        });
        self.gemm_ns.fetch_add(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.gemm_macs.fetch_add(macs, Ordering::Relaxed);
        self.gemm_all_ns.fetch_add(entry.elapsed().as_nanos() as u64, Ordering::Relaxed);
        outs
    }

    /// `y = W x` for an f32 matrix `[n][k]`.
    fn matvec_f32(w: &[f32], x: &[f32], n: usize) -> Vec<f32> {
        let k = x.len();
        (0..n).map(|r| dotf(&w[r * k..(r + 1) * k], x)).collect()
    }

    /// Depth mix of one token: `nq` outputs over the normalized block rows and the current state.
    fn mix(&self, stack: &[&[f32]], cur: &[f32], query: &[f32], nq: usize) -> Vec<Vec<f32>> {
        let n = self.d;
        let scale = 1.0 / (n as f32).sqrt();
        let ss: f32 = cur.iter().map(|v| v * v).sum();
        let sc = (ss / n as f32 + 1e-6).sqrt().recip();
        (0..nq).map(|q| {
            let qv = &query[q * n..(q + 1) * n];
            let mut logits: Vec<f32> = stack.iter().map(|r| scale * dotf(r, qv)).collect();
            let dc = dotf(cur, qv);
            logits.push(scale * (sc * dc));
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
            let inv = 1.0 / e.iter().sum::<f32>();
            let pc = e[stack.len()] * inv * sc;
            let mut out: Vec<f32> = cur.iter().map(|c| pc * c).collect();
            for (r, p) in stack.iter().zip(&e) {
                let w = p * inv;
                for (o, v) in out.iter_mut().zip(r.iter()) { *o += w * v; }
            }
            out
        }).collect()
    }

    /// Loop controller `c` over one input: `cur - tanh(forget . gate) cur + tanh(gain . gate) msg`.
    fn control(&self, lp: &LoopCtl, cur: &[f32], msg: &[f32], c: usize) -> Vec<f32> {
        let (n, r) = (self.d, self.rank);
        let (rc, rm) = (rms(cur, 1e-6), rms(msg, 1e-6));
        let gate: Vec<f32> = par_map(self.threads, r, |j| {
            let w = &lp.down[(c * r + j) * 2 * n..(c * r + j + 1) * 2 * n];
            rc * dotf(&w[..n], cur) + rm * dotf(&w[n..], msg)
        });
        let parts: Vec<Vec<f32>> = par_map(self.threads, n.div_ceil(128), |b| {
            (b * 128..((b + 1) * 128).min(n)).map(|i| {
                let wg = &lp.gain[(c * n + i) * r..(c * n + i + 1) * r];
                let wf = &lp.forget[(c * n + i) * r..(c * n + i + 1) * r];
                let (g, f) = (dotf(wg, &gate), dotf(wf, &gate));
                (cur[i] - f.tanh() * cur[i]) + g.tanh() * msg[i]
            }).collect()
        });
        parts.concat()
    }

    fn embed(&self, token: u32) -> Vec<f32> {
        let d = self.d;
        let row = self.map.bytes(self.embd.off + token as usize * self.embd.rb, self.embd.rb);
        let deq = ojas_formats::gguf::dequant_to_f16(row, 12, d);
        let x: Vec<f32> = deq.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
        let r = rms(&x, self.eps);
        x.iter().zip(&self.embd_norm).map(|(v, g)| v * r * g).collect()
    }

    // ------------------------------------------------------------ forward

    /// Tokens `tokens` at positions `base..`, at most `max_chunk` at a time; with `logits` the
    /// next-token logits after the last one.
    pub fn forward(&mut self, tokens: &[u32], base: usize, logits: bool) -> Result<Option<Vec<f32>>> {
        ensure!(base + tokens.len() <= self.context, "past the context of {}", self.context);
        let mut out = None;
        let mut done = 0;
        while done < tokens.len() {
            let n = self.max_chunk.min(tokens.len() - done);
            let last = done + n == tokens.len();
            out = self.chunk(&tokens[done..done + n], base + done, logits && last)?;
            done += n;
        }
        Ok(out)
    }

    fn chunk(&mut self, tokens: &[u32], base: usize, logits: bool) -> Result<Option<Vec<f32>>> {
        let m = tokens.len();
        let mut cur: Vec<Vec<f32>> = tokens.iter().map(|&t| self.embed(t)).collect();
        // normalized block outputs, by block index then token
        let mut blocks: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut nblocks = 0usize;
        let (mut prelude, mut prelude_blocks) = (Vec::new(), 0usize);
        let (mut bank_block, mut bank_out): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (Vec::new(), Vec::new());
        let visits = self.visits();
        let core = self.loop_end - self.loop_start;
        for (i, v) in visits.iter().enumerate() {
            let in_core = v.layer >= self.loop_start && v.layer < self.loop_end;
            if in_core && v.ip == self.loop_start {
                if (i - self.loop_start) / core == 0 {
                    prelude = cur.clone();
                    prelude_blocks = nblocks;
                } else {
                    ensure!(nblocks == prelude_blocks + 2, "the loop bank holds {} blocks; one is supported",
                            nblocks.saturating_sub(prelude_blocks + 1));
                    bank_block = blocks[prelude_blocks + 1].clone();
                    bank_out = std::mem::replace(&mut cur, prelude.clone());
                    nblocks = prelude_blocks;
                }
            }
            self.visit(v, base, m, &mut cur, &mut blocks, &mut nblocks, &bank_block, &bank_out)?;
        }
        if !logits { return Ok(None); }
        let t = m - 1;
        let stack: Vec<&[f32]> = blocks[..nblocks].iter().map(|b| b[t].as_slice()).collect();
        let mixed = self.mix(&stack, &cur[t], &self.out_res, 1).remove(0);
        let r = rms(&mixed, self.eps);
        let x: Vec<f32> = mixed.iter().zip(&self.out_norm).map(|(a, g)| a * r * g).collect();
        let mut l = self.matmul(&[self.head], &[&x]).remove(0);
        l.truncate(self.vocab);
        if self.logit_cap > 0.0 {
            for v in &mut l { *v = self.logit_cap * (*v / self.logit_cap).tanh(); }
        }
        Ok(Some(l))
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(&mut self, v: &Visit, base: usize, m: usize, cur: &mut [Vec<f32>], blocks: &mut Vec<Vec<Vec<f32>>>,
             nblocks: &mut usize, bank_block: &[Vec<f32>], bank_out: &[Vec<f32>]) -> Result<()> {
        let l = &self.layers[v.layer];
        let (d, nh, nkv) = (self.d, self.nh, self.nkv);
        let kvw = nkv * HD;
        let full = l.full();
        let eps = self.eps;

        let mut clock = std::time::Instant::now();
        // attention inputs per token: [q, k, v], and on controlled visits the four messages
        let this = &*self;
        let blocks_ro: &Vec<Vec<Vec<f32>>> = blocks;
        let cur_ro: &[Vec<f32>] = cur;
        let nb = *nblocks;
        let per_token: Vec<([Vec<f32>; 3], Vec<Vec<f32>>)> = par_map(self.threads, m, |t| {
            let src: Vec<Vec<f32>> = match &l.attn_res {
                Some((q, nq)) => {
                    let sr: Vec<&[f32]> = blocks_ro[..nb].iter().map(|b| b[t].as_slice()).collect();
                    this.mix(&sr, &cur_ro[t], q, *nq)
                }
                None => vec![cur_ro[t].clone()],
            };
            let pick = |j: usize| -> &Vec<f32> { if full && src.len() == 3 { &src[j] } else { &src[0] } };
            let (mut x, msg): ([Vec<f32>; 3], Vec<Vec<f32>>) = if v.controlled {
                let lp = l.lp.as_ref().unwrap();
                let msg = this.mix(&[bank_block[t].as_slice()], &bank_out[t], &lp.msg_query, 4);
                ([this.control(lp, pick(0), &msg[0], 0), this.control(lp, pick(1), &msg[1], 1), this.control(lp, pick(2), &msg[2], 2)], msg)
            } else {
                ([pick(0).clone(), pick(1).clone(), pick(2).clone()], Vec::new())
            };
            for (j, xj) in x.iter_mut().enumerate() {
                let w = match &l.norm { InNorm::Swa(w) => w, InNorm::Full(ws) => &ws[j] };
                let r = rms(xj, eps);
                for (a, g) in xj.iter_mut().zip(w) { *a *= r * g; }
            }
            (x, msg)
        });
        let (inputs, msgs): (Vec<[Vec<f32>; 3]>, Vec<Vec<Vec<f32>>>) = per_token.into_iter().unzip();

        lap(&mut self.times[0], &mut clock);
        // projections
        let xq: Vec<&[f32]> = inputs.iter().map(|x| x[0].as_slice()).collect();
        let xk: Vec<&[f32]> = inputs.iter().map(|x| x[1].as_slice()).collect();
        let xv: Vec<&[f32]> = inputs.iter().map(|x| x[2].as_slice()).collect();
        let (qc, kr, vr) = {
            let sets: [&[&[f32]]; 3] = [&xq, &xk, &xv];
            let mut groups = Vec::new();
            for (si, parts) in [&l.wqc, &l.wk, &l.wv].iter().enumerate() {
                for p in parts.iter() { groups.push(Product { w: *p, set: si, toks: None }); }
            }
            let outs = self.grouped(&sets, &groups);
            let mut it = outs.iter();
            let mut join = |parts: &[Mat]| -> Vec<Vec<f32>> {
                let os: Vec<&Vec<f32>> = parts.iter().map(|_| it.next().unwrap()).collect();
                (0..m).map(|t| {
                    let mut row = Vec::new();
                    for (p, o) in parts.iter().zip(&os) { row.extend_from_slice(&o[t * p.n..(t + 1) * p.n]); }
                    row
                }).collect()
            };
            (join(&l.wqc), join(&l.wk), join(&l.wv))
        };

        lap(&mut self.times[1], &mut clock);
        // convolutions, clips, norms and the cache rows, in position order
        let th = self.qk_clip;
        let tau_of = |pos: usize| if full { 1.0 + self.alpha * (((pos + 1) as f32 / self.floor).max(1.0)).ln() } else { 1.0 };
        let per_token: Vec<(Vec<f32>, Vec<f32>)> = par_map(if m < 4 { 1 } else { self.threads }, m, |t| {
            let tau = tau_of(base + t);
            let (mut qo, mut ro) = (vec![0f32; nh * HD], vec![0f32; nh * NREL]);
            for h in 0..nh {
                let q: Vec<f32> = (0..HD).map(|i| qc[t][h * HD + i] * l.q_clip[h * HD + i]).collect();
                let n = dotf(&q, &q).sqrt();
                let f = th / n.max(th) * tau;
                for i in 0..HD { qo[h * HD + i] = q[i] * f; }
                let r: Vec<f32> = (0..NREL).map(|i| qc[t][2 * nh * HD + h * NREL + i] * l.rel_clip[h * NREL + i]).collect();
                let rn = dotf(&r, &r).sqrt();
                let rf = self.rel_clip / rn.max(self.rel_clip) * tau;
                for i in 0..NREL { ro[h * NREL + i] = r[i] * rf; }
            }
            (qo, ro)
        });
        let (qout, rout): (Vec<Vec<f32>>, Vec<Vec<f32>>) = per_token.into_iter().unzip();
        {
            let slot = &mut self.slots[v.slot];
            let rows = slot.rows;
            let scale = if full { 1.0 / 3.0 } else { 1.0 / 5f32.sqrt() };
            let (kp, vp, cp) = (Out(slot.k.as_mut_ptr() as *mut f32), Out(slot.v.as_mut_ptr() as *mut f32), Out(slot.conv.as_mut_ptr()));
            let next = AtomicUsize::new(0);
            let (kr, vr) = (&kr, &vr);
            parallel(if m < 4 { 1 } else { self.threads }, &|_, _| {
                let (kp, vp, cp) = (kp, vp, cp);
                loop {
                    let job = next.fetch_add(1, Ordering::Relaxed);
                    if job >= 2 * nkv { break; }
                    let (is_v, h) = (job >= nkv, job % nkv);
                    let (raws, w) = if is_v { (vr, &l.vconv) } else { (kr, &l.kconv) };
                    let dst = (if is_v { vp.0 } else { kp.0 }) as *mut f16;
                    for t in 0..m {
                        let raw = &raws[t];
                        let dynw = full.then(|| &raw[kvw + h * 4..kvw + h * 4 + 4]);
                        let mut o = [0f32; HD];
                        for i in 0..HD {
                            let c = h * HD + i;
                            // SAFETY: the state of channel c of K or V belongs to this job alone.
                            let st = unsafe { std::slice::from_raw_parts_mut(cp.0.add((if is_v { kvw * CONV } else { 0 }) + c * CONV), CONV) };
                            o[i] = conv(st, &w[c * 4..c * 4 + 4], dynw, raw[c], scale);
                        }
                        let ss = dotf(&o, &o);
                        let f = if is_v { (ss / HD as f32 + eps).sqrt().recip() } else { th / ss.sqrt().max(th) };
                        let row = ((base + t) % rows) * kvw + h * HD;
                        for i in 0..HD {
                            // SAFETY: head h's part of this row of K or V belongs to this job alone.
                            unsafe { *dst.add(row + i) = f16::from_f32(o[i] * f); }
                        }
                    }
                }
            });
        }

        lap(&mut self.times[2], &mut clock);
        // attention, per token and head
        let window = if full { 0 } else { self.window };
        let extent = if full { self.extent } else { self.window };
        let mut att = vec![0f32; m * nh * HD];
        {
            let slot = &self.slots[v.slot];
            let f16c = has_f16c();
            let row = |j: usize, v: bool| -> &[f16] {
                let r = (j % slot.rows) * kvw;
                if v { &slot.v[r..r + kvw] } else { &slot.k[r..r + kvw] }
            };
            let o = Out(att.as_mut_ptr());
            let next = AtomicUsize::new(0);
            let g = nh / nkv;
            parallel(self.threads, &|_, _| {
                let o = o;
                loop {
                    let job = next.fetch_add(1, Ordering::Relaxed);
                    if job >= m * nh { break; }
                    let (t, h) = (job / nh, job % nh);
                    let pos = base + t;
                    let hk = h / g;
                    let lo = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
                    let q = &qout[t][h * HD..(h + 1) * HD];
                    let r = &rout[t][h * NREL..(h + 1) * NREL];
                    let sink = qc[t][2 * nh * HD + nh * NREL + h];
                    let sc = 1.0 / (HD as f32).sqrt();
                    let mut s: Vec<f32> = (lo..=pos).map(|j| {
                        let mut v = sc * dot_h(q, &row(j, false)[hk * HD..(hk + 1) * HD], f16c);
                        let dd = pos - j;
                        if dd < extent { v += r.iter().zip(&l.rel_bias[dd * NREL..(dd + 1) * NREL]).map(|(a, b)| a * b).sum::<f32>(); }
                        v - sink
                    }).collect();
                    let mx = s.iter().cloned().fold(0.0f32, f32::max);
                    let mut den = (-mx).exp();
                    for x in &mut s { *x = (*x - mx).exp(); den += *x; }
                    let mut acc = [0f32; HD];
                    for (idx, j) in (lo..=pos).enumerate() {
                        axpy_h(&mut acc, s[idx], &row(j, true)[hk * HD..(hk + 1) * HD], f16c);
                    }
                    for i in 0..HD {
                        let gate = sigmoid(qc[t][nh * HD + h * HD + i]);
                        // SAFETY: element (t, h, i) is written by this job alone.
                        unsafe { *o.0.add((t * nh + h) * HD + i) = acc[i] / den * gate; }
                    }
                }
            });
        }

        lap(&mut self.times[3], &mut clock);
        // output projection, its convolution, the residual or a new block
        let xa: Vec<&[f32]> = att.chunks_exact(nh * HD).collect();
        let tmp = self.matmul(&[l.wo], &xa);
        let boundary = v.ip % self.block == 0;
        if boundary {
            let idx = *nblocks;
            let rows: Vec<Vec<f32>> = cur.iter().map(|c| { let r = rms(c, 1e-6); c.iter().map(|x| x * r).collect() }).collect();
            if blocks.len() <= idx { blocks.push(rows); } else { blocks[idx] = rows; }
            *nblocks += 1;
        }
        {
            let slot = &mut self.slots[v.slot];
            let off = 2 * kvw * CONV;
            conv_tokens(self.threads, &mut slot.conv[off..off + d * CONV], &l.attn_post_conv, &tmp, cur, 1.0 / 5f32.sqrt(), boundary);
        }

        lap(&mut self.times[4], &mut clock);
        // FFN input, router and experts
        let (ne, k) = (self.n_expert, self.n_used);
        let this = &*self;
        let blocks_ro: &Vec<Vec<Vec<f32>>> = blocks;
        let cur_ro: &[Vec<f32>] = cur;
        let nb = *nblocks;
        let per_token: Vec<(Vec<f32>, Vec<(usize, f32)>)> = par_map(self.threads, m, |t| {
            let sr: Vec<&[f32]> = blocks_ro[..nb].iter().map(|b| b[t].as_slice()).collect();
            let mut f = this.mix(&sr, &cur_ro[t], &l.ffn_res, 1).remove(0);
            if v.controlled {
                f = this.control(l.lp.as_ref().unwrap(), &f, &msgs[t][3], 3);
            }
            let r = rms(&f, eps);
            let x: Vec<f32> = f.iter().zip(&l.ffn_norm).map(|(a, g)| a * r * g).collect();
            let p: Vec<f32> = Self::matvec_f32(&l.router, &x, ne).iter().map(|&z| sigmoid(z)).collect();
            let mut sel: Vec<f32> = p.iter().zip(&l.router_bias).map(|(a, b)| a + b).collect();
            let mut pick = Vec::with_capacity(k);
            for _ in 0..k {
                let mut bi = 0;
                for e in 1..ne { if sel[e] > sel[bi] { bi = e; } }
                pick.push((bi, p[bi]));
                sel[bi] = f32::NEG_INFINITY;
            }
            let inv = this.w_scale / (pick.iter().map(|x| x.1).sum::<f32>() + 1e-20);
            (x, pick.into_iter().map(|(e, w)| (e, w * inv)).collect())
        });
        let (xin, chosen): (Vec<Vec<f32>>, Vec<Vec<(usize, f32)>>) = per_token.into_iter().unzip();
        lap(&mut self.times[5], &mut clock);
        // every expert once over the tokens routed to it
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for (t, c) in chosen.iter().enumerate() {
            for &(e, w) in c { by_expert[e].push((t, w)); }
        }
        let (gu, gstride) = l.gate_up;
        let (dn, dstride) = l.down;
        let ff = self.ff;
        let (beta, lbeta) = (self.situ_beta, self.situ_lbeta);
        let used: Vec<usize> = (0..ne).filter(|&e| !by_expert[e].is_empty()).collect();
        let tok_lists: Vec<Vec<usize>> = used.iter().map(|&e| by_expert[e].iter().map(|&(t, _)| t).collect()).collect();
        let xr: Vec<&[f32]> = xin.iter().map(|x| x.as_slice()).collect();
        let groups: Vec<Product> = used.iter().zip(&tok_lists)
            .map(|(&e, tl)| Product { w: Mat { off: gu.off + e * gstride, ..gu }, set: 0, toks: Some(tl.as_slice()) }).collect();
        let h = self.grouped(&[&xr], &groups);
        let act: Vec<Vec<f32>> = par_map(self.threads, h.len(), |gi| {
            let (hg, n) = (&h[gi], tok_lists[gi].len());
            let mut a = vec![0f32; n * ff];
            for t in 0..n {
                let g = &hg[t * 2 * ff..(t + 1) * 2 * ff];
                for j in 0..ff {
                    let (gv, u) = (g[j], g[ff + j]);
                    a[t * ff + j] = (beta * (gv / beta).tanh()) * sigmoid(gv) * (lbeta * (u / lbeta).tanh());
                }
            }
            a
        });
        let ar: Vec<Vec<&[f32]>> = act.iter().map(|a| a.chunks_exact(ff).collect()).collect();
        let sets: Vec<&[&[f32]]> = ar.iter().map(|x| x.as_slice()).collect();
        let groups: Vec<Product> = used.iter().enumerate()
            .map(|(gi, &e)| Product { w: Mat { off: dn.off + e * dstride, ..dn }, set: gi, toks: None }).collect();
        let y = self.grouped(&sets, &groups);
        // each token's experts, in expert order
        let mut parts: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); m];
        for (gi, &e) in used.iter().enumerate() {
            for (i, &(t, w)) in by_expert[e].iter().enumerate() { parts[t].push((gi, i, w)); }
        }
        let ffn: Vec<Vec<f32>> = par_map(self.threads, m, |t| {
            let mut f = vec![0f32; d];
            for &(gi, i, w) in &parts[t] {
                for (a, b) in f.iter_mut().zip(&y[gi][i * d..(i + 1) * d]) { *a += w * b; }
            }
            f
        });
        lap(&mut self.times[6], &mut clock);
        let slot = &mut self.slots[v.slot];
        let off = (2 * kvw + d) * CONV;
        conv_tokens(self.threads, &mut slot.conv[off..off + d * CONV], &l.ffn_post_conv, &ffn, cur, 1.0 / 5f32.sqrt(), false);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed >> 8
    }

/// One row decoded: `w` the 8-bit weights, `ls` the scale of every 4-weight lane (the scale of
    /// its 16), `mins` the minimum per 16 (Q4_K).
    struct Row8 {
        w: Vec<i8>,
        ls: Vec<f32>,
        mins: Vec<f32>,
    }
    
    impl Row8 {
        fn new(k: usize) -> Row8 { Row8 { w: vec![0; k], ls: vec![0.0; k / 4], mins: vec![0.0; k / 16] } }
    
        fn set16(&mut self, g: usize, scale: f32) { self.ls[g * 4..g * 4 + 4].fill(scale); }
    
        fn decode_scalar(&mut self, ty: u32, row: &[u8]) -> bool {
            match ty {
                12 => {
                    for (sb, blk) in row.chunks_exact(144).enumerate() {
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                        let sc = &blk[4..16];
                        for j in 0..8 {
                            let (s, m) = if j < 4 {
                                ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
                            } else {
                                (((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)) as f32, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32)
                            };
                            let q = &blk[16 + (j / 2) * 32..16 + (j / 2) * 32 + 32];
                            let base = sb * 256 + j * 32;
                            for l in 0..32 {
                                self.w[base + l] = (if j % 2 == 0 { q[l] & 0xF } else { q[l] >> 4 }) as i8;
                            }
                            let g = base / 16;
                            self.set16(g, d * s);
                            self.set16(g + 1, d * s);
                            self.mins[g] = dmin * m;
                            self.mins[g + 1] = dmin * m;
                        }
                    }
                    true
                }
                14 => {
                    for (sb, blk) in row.chunks_exact(210).enumerate() {
                        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                        for n in 0..2 {
                            let ql = &blk[n * 64..n * 64 + 64];
                            let qh = &blk[128 + n * 32..128 + n * 32 + 32];
                            let sc = &blk[192 + n * 8..192 + n * 8 + 8];
                            let base = sb * 256 + n * 128;
                            for l in 0..32 {
                                self.w[base + l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                                self.w[base + l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                                self.w[base + l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                                self.w[base + l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                            }
                            for gi in 0..8 { self.set16(base / 16 + gi, d * (sc[gi] as i8) as f32); }
                        }
                    }
                    false
                }
                8 => {
                    for (b, blk) in row.chunks_exact(34).enumerate() {
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        for l in 0..32 { self.w[b * 32 + l] = blk[2 + l] as i8; }
                        self.set16(2 * b, d);
                        self.set16(2 * b + 1, d);
                    }
                    false
                }
                6 => {
                    for (b, blk) in row.chunks_exact(22).enumerate() {
                        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                        for j in 0..16 {
                            self.w[b * 32 + j] = (((blk[6 + j] & 0xF) as u32 | ((qh >> j) & 1) << 4) as i32 - 16) as i8;
                            self.w[b * 32 + j + 16] = (((blk[6 + j] >> 4) as u32 | ((qh >> (j + 16)) & 1) << 4) as i32 - 16) as i8;
                        }
                        self.set16(2 * b, d);
                        self.set16(2 * b + 1, d);
                    }
                    false
                }
                t => unreachable!("no int8 decode for type {t}"),
            }
        }
    }

    /// The quantized kernels against the dequantized weights and the unquantized activations.
    #[test]
    fn kernels_match_dequantized() {
        let k = 2304;
        let mut seed = 7u32;
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..k).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let acts: Vec<QAct> = xs.iter().map(|x| QAct { k: Some(quant_k(x)), b32: Some(quant_32(x)) }).collect();
        for (ty, bpb, per) in [(12u32, 144usize, 256usize), (14, 210, 256), (8, 34, 32), (6, 22, 32)] {
            let mut row = vec![0u8; k / per * bpb];
            for b in row.iter_mut() { *b = lcg(&mut seed) as u8; }
            let dd = f16::from_f32(0.01).to_le_bytes();
            for blk in row.chunks_exact_mut(bpb) {
                match ty {
                    12 => { blk[0..2].copy_from_slice(&dd); blk[2..4].copy_from_slice(&dd); }
                    14 => blk[208..210].copy_from_slice(&dd),
                    _ => blk[0..2].copy_from_slice(&dd),
                }
            }
            let mut r = Row8::new(k);
            let mins = r.decode_scalar(ty, &row);
            let refs: Vec<&QAct> = acts.iter().collect();
            let mut out = vec![0f32; refs.len()];
            dots(ty, &row, &refs, &mut out, has_avx2());
            for (t, x) in xs.iter().enumerate() {
                let (mut want, mut mag) = (0f64, 0f64);
                for i in 0..k {
                    let w = r.ls[i / 4] as f64 * r.w[i] as f64 - if mins { r.mins[i / 16] as f64 } else { 0.0 };
                    want += w * x[i] as f64;
                    mag += (w * x[i] as f64).abs();
                }
                assert!((out[t] as f64 - want).abs() < 0.01 * mag, "type {ty} token {t}: {} vs {want} (scale {mag})", out[t]);
            }
        }
    }
}
