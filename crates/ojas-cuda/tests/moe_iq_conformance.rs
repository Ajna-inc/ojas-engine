//! Stacked-expert gather kernels for the seven codebook formats (`moe_gu_<fmt>`,
//! `moe_down_<fmt>` and their `_slots` twins) against the CPU dequantiser in `ojas-formats`.
//!
//! GPU-only: run under the card lock, one process at a time:
//! `flock /tmp/ojas-gpu.lock cargo test -p ojas-cuda --test moe_iq_conformance -- --ignored --nocapture --test-threads=1`
//!
//! NVRTC needs the toolkit headers (`cuda_fp16.h`). They are found by themselves under
//! `/usr/local/cuda` or the newest `/usr/local/cuda-<version>`; on a toolkit installed
//! elsewhere set `CUDA_HOME` or `CUDA_PATH` (or `OJAS_CUDA_INCLUDE`, ':'-separated).
use half::f16;
use ojas_arch::deepseek41_ref::{swiglu, SwigluClamp};
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;
use ojas_formats::{gguf, synth};

/// (tag in the entry names, GGUF type id)
const FORMATS: &[(&str, u32)] = &[
    ("iq1s", 19), ("iq1m", 29), ("iq2xxs", 16), ("iq2xs", 17), ("iq2s", 22),
    ("iq3xxs", 18), ("iq3s_g", 21),
];

fn tvec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 }).collect()
}

fn deq(raw: &[u8], ty: u32, n: usize) -> Vec<f32> {
    gguf::dequant_to_f16(raw, ty, n).chunks_exact(2)
        .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
}

fn u32s(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn u64s(v: &[u64]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let num: f64 = got.iter().zip(want).map(|(a, b)| ((*a - *b) as f64).powi(2)).sum();
    let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn dot(w: &[f32], x: &[f32]) -> f64 { w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum() }

/// Router ids that are not in slot order and repeat across tokens.
fn route(m: usize, ksel: usize, experts: usize) -> Vec<u32> {
    (0..m * ksel).map(|s| ((s * 3 + 1 + s / ksel * 2) % experts) as u32).collect()
}

struct Case { m: usize, k: usize, n: usize, experts: usize, ksel: usize }

const CASES: &[Case] = &[
    Case { m: 1, k: 256, n: 7, experts: 4, ksel: 2 },     // single block, N not a multiple of the row tile
    Case { m: 3, k: 2304, n: 13, experts: 5, ksel: 3 },   // 9 blocks: fewer sub-blocks than lanes x 8
    Case { m: 2, k: 5120, n: 9, experts: 6, ksel: 4 },    // 20 blocks
];

/// Clamp setting of a gate-up run: `None` is plain SwiGLU; `Some((variant, shexp))` clamps at a
/// limit derived from the data (about half the up values exceed it), `shexp` standing for the
/// shared expert's run (`KSEL = 1`, one slot per token, its own limit).
type Clamp = Option<(SwigluClamp, bool)>;

fn gate_up(name: &str, ty: u32) { gate_up_with(name, ty, None) }

fn gate_up_with(name: &str, ty: u32, clamp: Clamp) {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("moe_iqg").unwrap();
    for c in CASES {
        let Case { m, k, n, experts, ksel } = *c;
        let nb = k / 256;
        let (bb, _) = synth::block_shape(ty).unwrap();
        let ebytes = n * nb * bb;
        let gb = synth::blocks(ty, experts * n * nb);
        // the up matrix is the same stream shifted by five blocks: different bytes, valid scales
        let ub = synth::blocks(ty, experts * n * nb + 5)[bb * 5..].to_vec();
        let (gw, uw) = (deq(&gb, ty, experts * n * k), deq(&ub, ty, experts * n * k));
        let x = tvec(m * k, (k + m) as u32);
        let ids = route(m, ksel, experts);

        let ksel = if matches!(clamp, Some((_, true))) { 1 } else { ksel };
        let ids = route(m, ksel, experts);
        // gate and up pre-activations of every (slot, row)
        let mut pre = vec![(0f64, 0f64); m * ksel * n];
        for s in 0..m * ksel {
            let (t, e) = (s / ksel, ids[s] as usize);
            for r in 0..n {
                let base = (e * n + r) * k;
                pre[s * n + r] = (dot(&gw[base..base + k], &x[t * k..(t + 1) * k]),
                                  dot(&uw[base..base + k], &x[t * k..(t + 1) * k]));
            }
        }
        let lim = match clamp {
            Some(_) => pre.iter().map(|p| p.1.abs()).sum::<f64>() / pre.len() as f64,
            None => 0.0,
        };
        let variant = clamp.map_or(SwigluClamp::GateFirst, |c| c.0);
        let want: Vec<f32> = pre.iter().map(|&(gt, up)| swiglu(gt, up, lim, variant) as f32).collect();
        if clamp.is_some() {
            let plain: Vec<f32> = pre.iter().map(|&(gt, up)| swiglu(gt, up, 0.0, variant) as f32).collect();
            assert!(rel_l2(&plain, &want) > 1e-2, "{name}: the limit {lim} clamps almost nothing");
        }
        assert!(want.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() > 1e-6, "{name}: zero oracle");

        let (xd, gd, ud) = (g.upload(&x), g.upload_bytes(&gb).unwrap(), g.upload_bytes(&ub).unwrap());
        let idd = g.upload_bytes(&u32s(&ids)).unwrap();
        let grid = [(n as u32).div_ceil(8), (m * ksel) as u32, 1];

        let run = |g: &mut CudaGpu, entry: String, bufs: &[(&ojas_cuda::CuBuf, u64)]| {
            let act = g.alloc(m * ksel * n);
            let mut all: Vec<(&ojas_cuda::CuBuf, u64)> = bufs.to_vec();
            all.insert(3, (&act, 0));
            let enc = g.begin();
            let mode = matches!(clamp, Some((SwigluClamp::ActFirst, _))) as u32;
            g.dispatch(&enc, &entry, &all, &[k as u32, n as u32, ksel as u32, (lim as f32).to_bits(), mode], grid, [128, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            let mut got = vec![0f32; m * ksel * n];
            g.read(&act, &mut got);
            got
        };
        let got = run(&mut g, format!("moe_gu_{name}"), &[(&xd, 0), (&gd, 0), (&ud, 0), (&idd, 0)]);
        let err = rel_l2(&got, &want);
        println!("moe_gu_{name} M={m} K={k} N={n}: rel-L2 {err:.2e}");
        assert!(err < 2e-3, "moe_gu_{name} M={m} K={k} N={n}: {err}");

        // by byte offset, as a streamed arena addresses an expert
        let off: Vec<u64> = ids.iter().map(|e| *e as u64 * ebytes as u64).collect();
        let od = g.upload_bytes(&u64s(&off)).unwrap();
        let got2 = run(&mut g, format!("moe_gu_{name}_slots"), &[(&xd, 0), (&gd, 0), (&ud, 0), (&od, 0), (&od, 0)]);
        assert_eq!(got2.len(), got.len());
        assert!(rel_l2(&got2, &want) < 2e-3, "moe_gu_{name}_slots M={m} K={k}");

        // corrupted blocks in a routed expert must change the answer
        let mut gb2 = gb.clone();
        let e0 = ids[0] as usize;
        // (every block of the expert's gate matrix, not one: a row whose gate is far negative has
        // silu(gate) * up == 0 before and after, which would hide a kernel that ignored the data)
        for blk in 0..n * nb {
            let at = e0 * ebytes + blk * bb;
            for b in &mut gb2[at + 2..at + bb.min(40)] { *b = !*b; }
        }
        let gd2 = g.upload_bytes(&gb2).unwrap();
        let got3 = run(&mut g, format!("moe_gu_{name}"), &[(&xd, 0), (&gd2, 0), (&ud, 0), (&idd, 0)]);
        let ch = rel_l2(&got3, &got);
        println!("{name}: corrupting an expert moves the output by {ch:.2e}");
        assert!(ch > 1e-6, "{name}: corrupted block did not change the output");
    }
}

#[test] #[ignore = "requires NVIDIA GPU"]
fn clamped_swiglu_matches_both_variants_and_the_shared_expert() {
    for variant in [SwigluClamp::GateFirst, SwigluClamp::ActFirst] {
        for shexp in [false, true] {
            gate_up_with("iq2xxs", 16, Some((variant, shexp)));
        }
    }
}

fn down(name: &str, ty: u32) {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("moe_iqg").unwrap();
    for c in CASES {
        let Case { m, k, n, experts, ksel } = *c;
        let nb = k / 256;
        let (bb, _) = synth::block_shape(ty).unwrap();
        let ebytes = n * nb * bb;
        let db = synth::blocks(ty, experts * n * nb);
        let dw = deq(&db, ty, experts * n * k);
        let act = tvec(m * ksel * k, (k * 7 + n) as u32);
        let wgt: Vec<f32> = tvec(m * ksel, 5).iter().map(|v| v.abs() + 0.1).collect();
        let x0 = tvec(m * n, 9);
        let ids = route(m, ksel, experts);

        let mut want = x0.clone();
        for s in 0..m * ksel {
            let (t, e) = (s / ksel, ids[s] as usize);
            for r in 0..n {
                let base = (e * n + r) * k;
                want[t * n + r] += (wgt[s] as f64 * dot(&dw[base..base + k], &act[s * k..(s + 1) * k])) as f32;
            }
        }

        let (ad, dd, wd) = (g.upload(&act), g.upload_bytes(&db).unwrap(), g.upload(&wgt));
        let idd = g.upload_bytes(&u32s(&ids)).unwrap();
        let off: Vec<u64> = ids.iter().map(|e| *e as u64 * ebytes as u64).collect();
        let od = g.upload_bytes(&u64s(&off)).unwrap();
        let grid = [(n as u32).div_ceil(8), m as u32, 1];
        for slots in [false, true] {
            let xd = g.upload(&x0);
            let enc = g.begin();
            let (entry, sel) = if slots { (format!("moe_down_{name}_slots"), &od) } else { (format!("moe_down_{name}"), &idd) };
            g.dispatch(&enc, &entry, &[(&ad, 0), (&dd, 0), (&xd, 0), (sel, 0), (&wd, 0)],
                       &[k as u32, n as u32, ksel as u32], grid, [128, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            let mut got = vec![0f32; m * n];
            g.read(&xd, &mut got);
            // compare the accumulated delta, not x itself, so the residual does not hide an error
            let dg: Vec<f32> = got.iter().zip(&x0).map(|(a, b)| a - b).collect();
            let dwant: Vec<f32> = want.iter().zip(&x0).map(|(a, b)| a - b).collect();
            let err = rel_l2(&dg, &dwant);
            println!("moe_down_{name}{} M={m} K={k} N={n}: rel-L2 {err:.2e}", if slots { "_slots" } else { "" });
            assert!(dwant.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() > 1e-9, "zero oracle");
            assert!(err < 1e-3, "moe_down_{name} slots={slots} M={m} K={k} N={n}: {err}");
        }
    }
}

macro_rules! per_format {
    ($($t:ident $name:literal $ty:literal),*) => { $(
        mod $t {
            use super::*;
            #[test] #[ignore = "requires NVIDIA GPU"] fn gate_up_matches_reference() { gate_up($name, $ty) }
            #[test] #[ignore = "requires NVIDIA GPU"] fn down_matches_reference() { down($name, $ty) }
        }
    )* };
}
per_format!(iq1s "iq1s" 19, iq1m "iq1m" 29, iq2xxs "iq2xxs" 16, iq2xs "iq2xs" 17, iq2s "iq2s" 22,
            iq3xxs "iq3xxs" 18, iq3s "iq3s_g" 21);

/// Streamed arenas past 4 GiB: the byte offset of an expert does not fit in 32 bits. Allocates
/// about 4.3 GiB, so it is opt-in (`OJAS_BIG_ARENA=1`).
#[test] #[ignore = "requires NVIDIA GPU and ~4.3 GiB free"]
fn slots_address_past_4_gib() {
    if std::env::var_os("OJAS_BIG_ARENA").is_none() { eprintln!("skipped: set OJAS_BIG_ARENA=1"); return; }
    let (name, ty) = ("iq2xxs", 16u32);
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("moe_iqg").unwrap();
    let (k, n, ksel) = (512usize, 8usize, 2usize);
    let (bb, _) = synth::block_shape(ty).unwrap();
    let ebytes = n * (k / 256) * bb;
    let gb = synth::blocks(ty, 2 * n * (k / 256));
    let ub = synth::blocks(ty, 2 * n * (k / 256) + 3)[bb * 3..].to_vec();
    let base: u64 = (4u64 << 30) + (1 << 20); // experts live beyond 4 GiB
    let arena_len = base as usize + 2 * ebytes;
    let ag = g.alloc_bytes(arena_len).unwrap();
    let au = g.alloc_bytes(arena_len).unwrap();
    // write the two experts at `base` through a device-side copy of a small buffer
    for (arena, src) in [(&ag, &gb), (&au, &ub)] {
        let mut pin = g.alloc_host_pinned(src.len()).unwrap();
        pin.as_mut_slice().copy_from_slice(src);
        g.copy_h2d(arena, base as usize, &pin, 0, src.len()).unwrap();
        g.sync().unwrap();
    }
    let x = tvec(k, 3);
    let xd = g.upload(&x);
    let off: Vec<u64> = vec![base + ebytes as u64, base];
    let od = g.upload_bytes(&u64s(&off)).unwrap();
    let act = g.alloc(ksel * n);
    let enc = g.begin();
    g.dispatch(&enc, &format!("moe_gu_{name}_slots"), &[(&xd, 0), (&ag, 0), (&au, 0), (&act, 0), (&od, 0), (&od, 0)],
               &[k as u32, n as u32, ksel as u32], [1, ksel as u32, 1], [128, 1, 1]).unwrap();
    g.submit(enc).unwrap();
    let mut got = vec![0f32; ksel * n];
    g.read(&act, &mut got);
    let (gw, uw) = (deq(&gb, ty, 2 * n * k), deq(&ub, ty, 2 * n * k));
    let mut want = vec![0f32; ksel * n];
    for (j, e) in [1usize, 0].into_iter().enumerate() {
        for r in 0..n {
            let b = (e * n + r) * k;
            let (gt, up) = (dot(&gw[b..b + k], &x), dot(&uw[b..b + k], &x));
            want[j * n + r] = (gt / (1.0 + (-gt).exp()) * up) as f32;
        }
    }
    assert!(rel_l2(&got, &want) < 2e-3, "{}", rel_l2(&got, &want));
}
