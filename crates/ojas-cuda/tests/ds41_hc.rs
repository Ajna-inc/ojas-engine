//! `deepseek41` hyper-connection kernels (kernels/deepseek41.rs) against the f64 CPU oracle
//! in `ojas_arch::deepseek41_ref`.
//!
//! The model's own mixing weights of layer 0 are used as well as random ones, when the real
//! file is present (header and two 2 MB tensors are read; no other weight data).
//!
//! ```text
//! LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   flock /tmp/ojas-gpu.lock cargo test -p ojas-cuda --test ds41_hc -- --ignored --nocapture
//! ```
//!
//! NVRTC needs the toolkit headers (`cuda_fp16.h`). They are found by themselves under
//! `/usr/local/cuda` or the newest `/usr/local/cuda-<version>`; on a toolkit installed
//! elsewhere set `CUDA_HOME` or `CUDA_PATH` (or `OJAS_CUDA_INCLUDE`, ':'-separated).
use ojas_arch::deepseek41_ref as r;
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::{CuBuf, CudaGpu};

const HC: usize = 4;
const RMS_EPS: f32 = 1e-20;
const HC_EPS: f32 = 1e-6;
const ITERS: u32 = 20;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("requires a CUDA box: cargo test -- --ignored");
    g.ensure_family("deepseek41").expect("deepseek41 family compiles");
    g
}

fn tvec(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 9) as f32 / (1 << 23) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn rd(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<f32> {
    let mut o = vec![0f32; n];
    g.read(b, &mut o);
    o
}

/// max |a - b| / max(max |b|, tiny)
fn rel(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let den = b.iter().fold(1e-12f64, |m, v| m.max(v.abs()));
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max) / den
}

struct Mix {
    pre: CuBuf,
    post: CuBuf,
    comb: CuBuf,
}

fn run_mix(g: &CudaGpu, x: &[f32], fnw: &[f32], scale: &[f32], base: &[f32], dim: usize, nt: usize) -> Mix {
    let (xd, fd, sd, bd) = (g.upload(x), g.upload(fnw), g.upload(scale), g.upload(base));
    let pre = g.alloc_bytes(nt * 4 * 4).unwrap();
    let post = g.alloc_bytes(nt * 4 * 4).unwrap();
    let comb = g.alloc_bytes(nt * 16 * 4).unwrap();
    let enc = g.begin();
    g.dispatch(
        &enc,
        "ds41_hc_mix",
        &[(&xd, 0), (&fd, 0), (&sd, 0), (&bd, 0), (&pre, 0), (&post, 0), (&comb, 0)],
        &[dim as u32, RMS_EPS.to_bits(), HC_EPS.to_bits()],
        [nt as u32, 1, 1],
        [256, 1, 1],
    )
    .unwrap();
    g.dispatch(
        &enc,
        "ds41_sinkhorn",
        &[(&comb, 0)],
        &[nt as u32, ITERS, HC_EPS.to_bits()],
        [(nt as u32).div_ceil(4), 1, 1],
        [128, 1, 1],
    )
    .unwrap();
    g.submit(enc).unwrap();
    Mix { pre, post, comb }
}

fn check_mix(g: &CudaGpu, x: &[f32], fnw: &[f32], scale: &[f32], base: &[f32], d: usize, nt: usize, tag: &str, converged: bool) {
    let dim = HC * d;
    let m = run_mix(g, x, fnw, scale, base, dim, nt);
    let (pre, post, comb) = (rd(g, &m.pre, nt * 4), rd(g, &m.post, nt * 4), rd(g, &m.comb, nt * 16));
    let (mut e_pre, mut e_post, mut e_comb) = (0f64, 0f64, 0f64);
    for t in 0..nt {
        let w = r::hc_mixes(&x[t * dim..(t + 1) * dim], fnw, scale, base, HC, RMS_EPS as f64, HC_EPS as f64, ITERS);
        e_pre = e_pre.max(rel(&pre[t * 4..t * 4 + 4], &w.pre));
        e_post = e_post.max(rel(&post[t * 4..t * 4 + 4], &w.post));
        e_comb = e_comb.max(rel(&comb[t * 16..t * 16 + 16], &w.comb));
        // Sinkhorn invariants on the device result: only where 20 iterations converge (random
        // raw values do; the real layer's do not to 1e-5, and the oracle shows the same)
        if !converged {
            continue;
        }
        for dst in 0..4 {
            let s: f32 = (0..4).map(|src| comb[t * 16 + dst + 4 * src]).sum();
            assert!((s - 1.0).abs() < 1e-5, "{tag}: token {t} sum over src for dst {dst} = {s}");
        }
        for src in 0..4 {
            let s: f32 = (0..4).map(|dst| comb[t * 16 + dst + 4 * src]).sum();
            assert!((s - 1.0).abs() < 1e-5, "{tag}: token {t} sum over dst for src {src} = {s}");
        }
    }
    eprintln!("{tag}: rel err pre {e_pre:.2e} post {e_post:.2e} comb {e_comb:.2e}");
    assert!(e_pre <= 1e-5 && e_post <= 1e-5 && e_comb <= 1e-5, "{tag}: pre {e_pre} post {e_post} comb {e_comb}");
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn mix_matches_cpu_random() {
    let g = gpu();
    let (d, nt) = (512usize, 7usize);
    let dim = HC * d;
    let x = tvec(nt * dim, 1, 3.0);
    let fnw = tvec(24 * dim, 2, 0.05);
    let base = tvec(24, 3, 1.0);
    check_mix(&g, &x, &fnw, &[0.7, 1.3, 0.9], &base, d, nt, "random d=512", true);
    // the model's width, a ragged token count
    let (d, nt) = (5120usize, 5usize);
    let dim = HC * d;
    let x = tvec(nt * dim, 4, 2.0);
    let fnw = tvec(24 * dim, 5, 0.02);
    check_mix(&g, &x, &fnw, &[0.1, 0.2, 0.3], &base, d, nt, "random d=5120", true);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn mix_matches_cpu_real_layer0_weights() {
    let path = std::env::var("OJAS_DS41_GGUF").unwrap_or_else(|_| {
        "/path/to/models/deepseek-v41-flash/IQ2_XXS/\
         DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf"
            .into()
    });
    let mut l = match ojas_cuda::deepseek41::Ds41Layout::open(&path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("real file not available ({e}); skipped");
            return;
        }
    };
    let f32s = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let fnw = f32s(l.read_raw("blk.0.hc_attn_fn.weight").unwrap());
    let scale = f32s(l.read_raw("blk.0.hc_attn_scale.weight").unwrap());
    let base = f32s(l.read_raw("blk.0.hc_attn_base.weight").unwrap());
    let g = gpu();
    let (d, nt) = (5120usize, 6usize);
    let x = tvec(nt * HC * d, 9, 1.5);
    check_mix(&g, &x, &fnw, &scale, &base, d, nt, "real layer 0 hc_attn", false);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn sinkhorn_identity_and_uniform() {
    let g = gpu();
    // token 0: strongly diagonal raw values -> identity; token 1: all equal -> uniform
    let mut raw = vec![0f32; 32];
    for i in 0..4 {
        raw[i + 4 * i] = 40.0;
    }
    for v in &mut raw[16..] {
        *v = 0.3;
    }
    let comb = g.upload(&raw);
    let enc = g.begin();
    g.dispatch(&enc, "ds41_sinkhorn", &[(&comb, 0)], &[2, ITERS, HC_EPS.to_bits()], [2, 1, 1], [32, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let o = rd(&g, &comb, 32);
    for dst in 0..4 {
        for src in 0..4 {
            let want = if dst == src { 1.0 } else { 0.0 };
            assert!((o[dst + 4 * src] - want).abs() < 1e-5, "identity ({dst},{src}) = {}", o[dst + 4 * src]);
            assert!((o[16 + dst + 4 * src] - 0.25).abs() < 1e-5, "uniform ({dst},{src})");
        }
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn collapse_and_post_match_cpu() {
    let g = gpu();
    let (d, nt) = (1000usize, 3usize);
    let x = tvec(nt * HC * d, 11, 2.0);
    let y = tvec(nt * d, 12, 1.0);
    let pre = tvec(nt * 4, 13, 1.0);
    let post = tvec(nt * 4, 14, 1.0);
    let comb = tvec(nt * 16, 15, 1.0);
    let (xd, yd, pd, qd, cd) = (g.upload(&x), g.upload(&y), g.upload(&pre), g.upload(&post), g.upload(&comb));
    let col = g.alloc_bytes(nt * d * 4).unwrap();
    let out = g.alloc_bytes(nt * 4 * d * 4).unwrap();
    let enc = g.begin();
    g.dispatch(&enc, "ds41_collapse", &[(&xd, 0), (&pd, 0), (&col, 0)], &[d as u32, nt as u32],
               [((nt * d) as u32).div_ceil(256), 1, 1], [256, 1, 1]).unwrap();
    g.dispatch(&enc, "ds41_post", &[(&yd, 0), (&xd, 0), (&qd, 0), (&cd, 0), (&out, 0)], &[d as u32, nt as u32],
               [((nt * 4 * d) as u32).div_ceil(256), 1, 1], [256, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let (gc, go) = (rd(&g, &col, nt * d), rd(&g, &out, nt * 4 * d));
    let f64s = |v: &[f32]| v.iter().map(|&a| a as f64).collect::<Vec<_>>();
    for t in 0..nt {
        let xt = &x[t * HC * d..(t + 1) * HC * d];
        let wc = r::hc_collapse(xt, &f64s(&pre[t * 4..t * 4 + 4]), d);
        assert!(rel(&gc[t * d..(t + 1) * d], &wc) <= 1e-5, "collapse token {t}");
        let wp = r::hc_post(&y[t * d..(t + 1) * d], xt, &f64s(&post[t * 4..t * 4 + 4]), &f64s(&comb[t * 16..t * 16 + 16]), d);
        assert!(rel(&go[t * 4 * d..(t + 1) * 4 * d], &wp) <= 1e-5, "post token {t}");
    }
}
