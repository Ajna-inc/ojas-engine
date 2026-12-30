//! `deepseek41` attention on real tensors: layers 0..=3 of the split GGUF (window, window,
//! Full, Reuse) through `Ds41AttnLayer` (f32 weights) against the f32 oracle
//! `ojas_cpu::cpu_ds41_attn`.
//!
//! Stage 1 reads only the attention tensors of those layers with O_DIRECT into a scratch dir
//! (about 0.4 GB; the file lives on a slow disk) under /tmp/ojas-hdd.lock; stage 2 dequantises
//! them to f32, runs the oracle on the host (no GPU lock held), then takes /tmp/ojas-gpu.lock for
//! the device part. Both stages are one test:
//!
//! ```text
//! OJAS_DS41_GGUF=".../...-00001-of-00006.gguf" DS41_SCRATCH=/tmp/ds41_real \
//!   CUDA_PATH=/usr/local/cuda-12.8 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   cargo test --release -p ojas-cuda --test ds41_real -- --ignored --nocapture
//! ```
//! `DS41_OPTS=f16,q8` runs the device with f16 weights and/or int8 key/value rows.
//! `DS41_STAGE_ONLY=1` stops after stage 1; `DS41_T` sets the token count (default 300);
//! `DS41_KEEP=1` keeps the scratch files (they are deleted by default).
use ojas_cpu::cpu_ds41_attn as o;
use ojas_cpu::cpu_ds41_attn::{CompWeights, Dims, IndexWeights, Inputs, LayerMode, LayerSpec, LayerWeights, RopeParams};
use ojas_cuda::deepseek41::attn::{self as a, Ds41AttnLayer, Source};
use ojas_cuda::deepseek41::Ds41Layout;
use ojas_core::Device;
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::{dequant_to_f16, Gguf};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

const LAYERS: usize = 4;

fn lock(path: &str) -> std::fs::File {
    let f = std::fs::OpenOptions::new().create(true).write(true).open(path).unwrap();
    unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
    f
}

/// Read `[offset, offset + len)` of `path` with O_DIRECT through an aligned buffer.
fn read_direct(path: &Path, offset: u64, len: u64) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    const AL: u64 = 4096;
    const CH: usize = 8 << 20;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDONLY | libc::O_DIRECT) };
    assert!(fd >= 0, "open {path:?} with O_DIRECT failed");
    let start = offset / AL * AL;
    let end = (offset + len).div_ceil(AL) * AL;
    let mut buf: *mut libc::c_void = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_memalign(&mut buf, AL as usize, CH) }, 0);
    let mut out = Vec::with_capacity(len as usize);
    let mut pos = start;
    while pos < end {
        let want = ((end - pos) as usize).min(CH);
        let got = unsafe { libc::pread(fd, buf, want, pos as libc::off_t) };
        assert!(got > 0, "pread failed at {pos}");
        let chunk = unsafe { std::slice::from_raw_parts(buf as *const u8, got as usize) };
        // trim to the wanted range
        let lo = offset.saturating_sub(pos) as usize;
        let hi = (((offset + len).min(pos + got as u64)) - pos) as usize;
        if lo < hi {
            out.extend_from_slice(&chunk[lo..hi]);
        }
        pos += got as u64;
        if (got as usize) < want {
            break;
        }
    }
    unsafe { libc::free(buf); libc::close(fd) };
    assert_eq!(out.len() as u64, len, "short read of {path:?}");
    out
}

fn tensor_names(l: &Ds41Layout, il: usize) -> Vec<String> {
    const KEEP: &[&str] = &[
        "attn_sinks", "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv", "attn_kv_a_norm", "attn_output_a",
        "attn_output_b", "attn_compressor_kv", "attn_compressor_norm", "attn_compressor_gate", "indexer.attn_k",
        "indexer.k_norm", "indexer.attn_q_b", "indexer.proj",
    ];
    KEEP.iter().map(|s| format!("blk.{il}.{s}.weight")).filter(|n| l.tensors.contains_key(n)).collect()
}

fn scratch_file(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.bin"))
}

fn stage(path: &str, layout: &Ds41Layout, dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let shards = Gguf::open(path).unwrap().shard_paths();
    let _hdd = lock("/tmp/ojas-hdd.lock");
    let mut total = 0u64;
    for il in 0..LAYERS {
        for n in tensor_names(layout, il) {
            let f = scratch_file(dir, &n);
            let loc = layout.loc(&n).unwrap();
            total += loc.bytes;
            if f.exists() && f.metadata().unwrap().len() == loc.bytes {
                continue;
            }
            let t = std::time::Instant::now();
            let b = read_direct(&shards[loc.part], loc.offset, loc.bytes);
            std::fs::write(&f, &b).unwrap();
            eprintln!("staged {n} type {} {} MB in {:.1}s", loc.ggml_type, loc.bytes >> 20, t.elapsed().as_secs_f32());
        }
    }
    assert!(total < 1_500_000_000, "staged {total} bytes");
    eprintln!("staged {} MB in total", total >> 20);
}

fn load_f32(l: &Ds41Layout, dir: &Path, name: &str) -> Vec<f32> {
    let loc = l.loc(name).unwrap();
    let b = std::fs::read(scratch_file(dir, name)).unwrap();
    let n: usize = loc.dims.iter().product::<u64>() as usize;
    let v: Vec<f32> = if loc.ggml_type == 0 {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    } else {
        // Q8_0, Q5_K, BF16, F16 and the rest of the K-quants are covered by this decoder
        let h = dequant_to_f16(&b, loc.ggml_type, n);
        assert_eq!(h.len(), n * 2, "{name}: type {} not decoded", loc.ggml_type);
        h.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
    };
    assert_eq!(v.len(), n);
    assert!(v.iter().all(|x| x.is_finite()), "{name}: non-finite after decode (type {})", loc.ggml_type);
    v
}

fn weights(l: &Ds41Layout, dir: &Path, il: usize) -> LayerWeights {
    let ld = |s: &str| load_f32(l, dir, &format!("blk.{il}.{s}.weight"));
    let has = |s: &str| l.tensors.contains_key(&format!("blk.{il}.{s}.weight"));
    LayerWeights {
        wq_a: ld("attn_q_a"), q_norm: ld("attn_q_a_norm"), wq_b: ld("attn_q_b"), wkv: ld("attn_kv"),
        kv_norm: ld("attn_kv_a_norm"), sinks: ld("attn_sinks"), wo_a: ld("attn_output_a"), wo_b: ld("attn_output_b"),
        comp: has("attn_compressor_kv").then(|| CompWeights {
            wkv: ld("attn_compressor_kv"),
            wgate: has("attn_compressor_gate").then(|| ld("attn_compressor_gate")),
            norm: ld("attn_compressor_norm"),
            ik_w: ld("indexer.attn_k"),
            ik_norm: ld("indexer.k_norm"),
        }),
        index: has("indexer.attn_q_b").then(|| IndexWeights { wq_b: ld("indexer.attn_q_b"), proj: ld("indexer.proj") }),
    }
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

/// (cosine, rel-L2, max |x - y| / max |y|)
fn metrics(x: &[f32], y: &[f32]) -> (f64, f64, f64) {
    assert_eq!(x.len(), y.len());
    let (mut xy, mut xx, mut yy, mut dd, mut md, mut my) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for (a, b) in x.iter().zip(y) {
        let (a, b) = (*a as f64, *b as f64);
        xy += a * b; xx += a * a; yy += b * b; dd += (a - b) * (a - b);
        md = md.max((a - b).abs()); my = my.max(b.abs());
    }
    (xy / (xx.sqrt() * yy.sqrt()).max(1e-30), (dd / yy.max(1e-30)).sqrt(), md / my.max(1e-30))
}

#[test]
#[ignore = "needs the real deepseek41 GGUF shards (slow disk) and a CUDA GPU"]
fn real_layers_0_to_3_match_oracle() {
    let path = std::env::var("OJAS_DS41_GGUF").expect("set OJAS_DS41_GGUF to the first shard");
    let dir = PathBuf::from(std::env::var("DS41_SCRATCH").unwrap_or("/tmp/ds41_real".into()));
    let layout = Ds41Layout::open(&path).unwrap();
    let cfg = layout.cfg.clone();
    stage(&path, &layout, &dir);
    if std::env::var("DS41_STAGE_ONLY").is_ok() {
        return;
    }
    let n: usize = std::env::var("DS41_T").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    let dims = Dims {
        d: cfg.n_embd, n_head: cfg.n_head, hd: cfg.head_dim, rope_dim: cfg.rope_dim, q_rank: cfg.q_lora_rank,
        o_groups: cfg.o_groups, o_rank: cfg.o_lora_rank, window: cfg.sliding_window, idx_heads: cfg.indexer_n_head,
        idx_dim: cfg.indexer_head_dim, top_k: cfg.indexer_top_k, rms_eps: cfg.rms_eps,
    };
    let spec_of = |il: usize| {
        let ratio = cfg.compress_ratios[il];
        let rope = match (&cfg.yarn, ratio) {
            (Some(y), r) if r != 0 => RopeParams::yarn(cfg.compress_rope_base, y.factor, y.original_context, y.beta_fast, y.beta_slow),
            _ => RopeParams::plain(cfg.rope_base),
        };
        LayerSpec { mode: cfg.mode(il), ratio, rope, make_candidates: None }
    };
    let specs: Vec<LayerSpec> = (0..LAYERS).map(spec_of).collect();
    eprintln!("modes {:?} ratios {:?}", specs.iter().map(|s| s.mode).collect::<Vec<_>>(), specs.iter().map(|s| s.ratio).collect::<Vec<_>>());
    assert_eq!(specs[3].mode, LayerMode::Reuse);
    assert_eq!(specs[2].mode, LayerMode::Full);

    let ws: Vec<LayerWeights> = (0..LAYERS).map(|il| weights(&layout, &dir, il)).collect();
    if std::env::var("DS41_KEEP").is_err() {
        std::fs::remove_dir_all(&dir).ok();
        eprintln!("scratch dir removed");
    }
    // unit-rms inputs (what the pre-attention norm hands over)
    let mut r = Rng(2026);
    let s3 = 3f32.sqrt();
    let a_host: Vec<Vec<f32>> = (0..n).map(|_| (0..dims.d).map(|_| r.f() * s3).collect()).collect();

    // oracle: layers 0, 1, 2 are independent, layer 3 reads layer 2's rows and selection
    let t0 = std::time::Instant::now();
    let (o0, o1, o2) = std::thread::scope(|s| {
        let h0 = s.spawn(|| o::forward(&dims, &specs[0], &ws[0], &a_host, Inputs::default()));
        let h1 = s.spawn(|| o::forward(&dims, &specs[1], &ws[1], &a_host, Inputs::default()));
        let h2 = s.spawn(|| o::forward(&dims, &specs[2], &ws[2], &a_host, Inputs::default()));
        (h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap())
    });
    let o3 = o::forward(&dims, &specs[3], &ws[3], &a_host, Inputs { kv: o2.rows.as_ref(), topk: o2.topk.as_deref(), cand: None });
    eprintln!("oracle done in {:.0}s", t0.elapsed().as_secs_f32());
    let want = [&o0, &o1, &o2, &o3];

    let c1 = (n * 2 / 3).max(1);
    let sizes = [c1, n - c1];
    let _gpu_lock = lock("/tmp/ojas-gpu.lock");
    let mut g = CudaGpu::new(0).expect("CUDA device");
    ojas_core::KernelRuntime::ensure_family(&mut g, a::FAMILY).unwrap();
    ojas_core::KernelRuntime::ensure_family(&mut g, a::FAMILY_GEMM).unwrap();
    let flags = std::env::var("DS41_OPTS").unwrap_or_default();
    let opts = a::Ds41Opts { f16_weights: flags.contains("f16"), kv_q8: flags.contains("q8") };
    eprintln!("options: {opts:?}");
    let mut layers: Vec<Ds41AttnLayer> =
        (0..LAYERS).map(|il| Ds41AttnLayer::with_opts(&g, &dims, &specs[il], &ws[il], c1.max(n - c1), n + 4, opts).unwrap()).collect();
    let mut got_attn: Vec<Vec<f32>> = vec![vec![]; LAYERS];
    let mut got_y: Vec<Vec<f32>> = vec![vec![]; LAYERS];
    let mut got_topk: Vec<i32> = vec![];
    let mut p0 = 0;
    for &s in &sizes {
        let buf = g.upload(&flat(&a_host[p0..p0 + s]));
        for il in 0..3 {
            let out = layers[il].run_chunk(&g, &buf, p0, s, None).unwrap();
            got_attn[il].extend(a::read_f32(&g, &out.attn, s * dims.n_head * dims.hd).unwrap());
            got_y[il].extend(a::read_f32(&g, &out.y, s * dims.d).unwrap());
            if il == 2 {
                got_topk.extend(a::read_i32(&g, out.topk.as_ref().unwrap(), s * dims.top_k).unwrap());
                let (head, tail) = layers.split_at_mut(3);
                let (c, i) = head[2].stores().unwrap();
                let src = Source { comp: c, ik: i, topk: out.topk.as_ref(), cand: None };
                let o3 = tail[0].run_chunk(&g, &buf, p0, s, Some(&src)).unwrap();
                got_attn[3].extend(a::read_f32(&g, &o3.attn, s * dims.n_head * dims.hd).unwrap());
                got_y[3].extend(a::read_f32(&g, &o3.y, s * dims.d).unwrap());
            }
        }
        p0 += s;
    }
    drop(_gpu_lock);

    let mut worst_cos = 1f64;
    for il in 0..LAYERS {
        let (ca, ra, ma) = metrics(&got_attn[il], &flat(&want[il].attn));
        let (cy, ry, my) = metrics(&got_y[il], &flat(&want[il].y));
        eprintln!(
            "layer {il} {:?}: attn cos {ca:.8} relL2 {ra:.2e} maxrel {ma:.2e} | y cos {cy:.8} relL2 {ry:.2e} maxrel {my:.2e}",
            specs[il].mode
        );
        worst_cos = worst_cos.min(ca).min(cy);
    }
    let wt = o2.topk.as_ref().unwrap();
    let (mut common, mut total) = (0, 0);
    for t in 0..n {
        let g: Vec<usize> = got_topk[t * dims.top_k..(t + 1) * dims.top_k].iter().filter(|&&x| x >= 0).map(|&x| x as usize).collect();
        common += g.iter().filter(|x| wt[t].contains(x)).count();
        total += wt[t].len();
    }
    eprintln!("layer 2 top-k overlap {common}/{total} (rows visible at most {}, top_k {})", n / 2, dims.top_k);
    assert!(common as f64 >= 0.97 * total as f64);
    assert!(worst_cos >= if opts.kv_q8 { 0.999 } else { 0.9999 }, "worst cosine {worst_cos}");
}
