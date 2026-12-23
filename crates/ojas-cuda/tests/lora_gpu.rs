//! The adapter side path on a GPU against the CPU reference in `ojas_diffusion::lora`.
//!
//! GPU-only, so every test is `#[ignore]`:
//!
//! ```text
//! LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   cargo test -p ojas-cuda --test lora_gpu -- --ignored --nocapture
//! ```
//!
//! NVRTC needs the toolkit headers (`cuda_fp16.h`). They are found by themselves under
//! `/usr/local/cuda` or the newest `/usr/local/cuda-<version>`; on a toolkit installed
//! elsewhere set `CUDA_HOME` or `CUDA_PATH` (or `OJAS_CUDA_INCLUDE`, ':'-separated).
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::lora::LoraSlot;
use ojas_cuda::CudaGpu;
use ojas_diffusion::lora::{effect_error, Factors};

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("these tests require a CUDA box: cargo test -- --ignored");
    LoraSlot::prepare(&mut g).expect("lora kernels compile");
    g
}

fn rnd(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 9) as f32 / (1 << 23) as f32) - 1.0
        })
        .collect()
}

fn f16s(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&a| half::f16::from_f32(a).to_f32()).collect()
}

/// Factors whose values are on the f16 grid, so the reference sees what the device holds.
fn factors(n: usize, k: usize, r: usize, seed: u32) -> Factors {
    let sc = 1.0 / (k as f32).sqrt();
    Factors {
        n,
        k,
        rank: r,
        up: f16s(&rnd(n * r, seed).iter().map(|v| v * 0.3).collect::<Vec<_>>()),
        down: f16s(&rnd(r * k, seed + 1).iter().map(|v| v * sc).collect::<Vec<_>>()),
        scale: (0..r).map(|j| 0.25 + 0.05 * j as f32).collect(),
    }
}

fn run(g: &CudaGpu, slot: &LoraSlot, x: &[f32], y0: &[f32], rows: usize) -> Vec<f32> {
    let (xd, yd) = (g.upload(x), g.upload(y0));
    let h = g.alloc(slot.scratch_len(rows).max(1));
    let enc = g.begin();
    slot.add(g, &enc, &xd, &h, &yd, rows).unwrap();
    g.submit(enc).unwrap();
    let mut out = vec![0f32; y0.len()];
    g.read(&yd, &mut out);
    out
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (num / den.max(1e-30)).sqrt() as f32
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn side_path_matches_cpu_reference() {
    let g = gpu();
    for (rows, k, n, r) in [(1, 96, 130, 8), (37, 96, 130, 5), (300, 200, 72, 16), (130, 3072 / 4, 768, 64), (64, 64, 64, 128)] {
        let f = factors(n, k, r, (rows + k + n + r) as u32);
        let slot = LoraSlot::new(&g, &f).unwrap();
        let x = rnd(rows * k, 7);
        let y0 = rnd(rows * n, 8);
        let mut want = y0.clone();
        f.side_path(&x, rows, &mut want);
        let got = run(&g, &slot, &x, &y0, rows);
        // the update alone, so the f32 base does not hide an error
        let upd_got: Vec<f32> = got.iter().zip(&y0).map(|(a, b)| a - b).collect();
        let upd_want: Vec<f32> = want.iter().zip(&y0).map(|(a, b)| a - b).collect();
        let e = rel(&upd_got, &upd_want);
        let ee = effect_error(&got, &y0, &want, &y0);
        println!("rows {rows:4} k {k:5} n {n:4} rank {r:3}: update rel-L2 {e:.2e}, effect-error {ee:.2e}");
        assert!(e <= 1e-3, "rel-L2 {e}");
    }
}

/// The path of the picture and video models, half activations in, for ranks of every remainder.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn half_side_path_matches_cpu_reference() {
    let g = gpu();
    for (rows, k, n, r) in [(300, 256, 136, 1), (300, 256, 136, 5), (37, 96, 136, 6), (130, 768, 768, 7), (257, 256, 64, 8), (64, 3072, 128, 101)] {
        let f = factors(n, k, r, (rows + k + n + r) as u32);
        let slot = LoraSlot::new(&g, &f).unwrap();
        let x = f16s(&rnd(rows * k, 7));
        let mut want = vec![0f32; rows * n];
        f.side_path(&x, rows, &mut want);
        let (xd, yd) = (g.upload_f16(&x), g.upload(&vec![0f32; rows * n]));
        // what an earlier step left in the scratch must not matter
        let h = g.upload(&vec![7.0f32; slot.scratch_len(rows)]);
        let enc = g.begin();
        slot.add_half(&g, &enc, &xd, &h, &yd, rows).unwrap();
        g.submit(enc).unwrap();
        let mut got = vec![0f32; rows * n];
        g.read(&yd, &mut got);
        let e = rel(&got, &want);
        println!("rows {rows:4} k {k:5} n {n:4} rank {r:3}: rel-L2 {e:.2e}");
        assert!(e <= 5e-3, "rank {r}: rel-L2 {e}");
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn zero_scale_is_bit_exact_and_scale_updates() {
    let g = gpu();
    let (rows, k, n, r) = (20, 64, 48, 8);
    let f = factors(n, k, r, 3);
    let mut slot = LoraSlot::new(&g, &f).unwrap();
    let x = rnd(rows * k, 1);
    let y0 = rnd(rows * n, 2);
    slot.set_scale(&g, &vec![0.0; r]).unwrap();
    assert_eq!(run(&g, &slot, &x, &y0, rows), y0, "strength 0 must leave the output untouched");
    // half the scales == a factor set with half the scales
    let half: Vec<f32> = f.scale.iter().map(|s| s * 0.5).collect();
    slot.set_scale(&g, &half).unwrap();
    let mut want = y0.clone();
    Factors { scale: half, ..f.clone() }.side_path(&x, rows, &mut want);
    let got = run(&g, &slot, &x, &y0, rows);
    let upd = |a: &[f32]| a.iter().zip(&y0).map(|(a, b)| a - b).collect::<Vec<_>>();
    assert!(rel(&upd(&got), &upd(&want)) <= 1e-3);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn stacked_adapters_equal_one_slot_of_summed_rank() {
    let g = gpu();
    let (rows, k, n) = (33, 80, 56);
    let (a, b) = (factors(n, k, 4, 11), factors(n, k, 6, 21));
    let both = Factors::concat(&[(&a, 0.5), (&b, 1.5)]).unwrap();
    let slot = LoraSlot::new(&g, &both).unwrap();
    let x = rnd(rows * k, 5);
    let y0 = vec![0f32; rows * n];
    let mut want = y0.clone();
    let mut ya = vec![0f32; rows * n];
    let mut yb = vec![0f32; rows * n];
    a.side_path(&x, rows, &mut ya);
    b.side_path(&x, rows, &mut yb);
    for i in 0..want.len() {
        want[i] = 0.5 * ya[i] + 1.5 * yb[i];
    }
    let got = run(&g, &slot, &x, &y0, rows);
    assert!(rel(&got, &want) <= 1e-3);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn rank_over_the_limit_is_refused() {
    let g = gpu();
    assert!(LoraSlot::new(&g, &factors(8, 8, 129, 1)).is_err());
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn merged_weight_equals_side_path_and_reverses() {
    use ojas_cuda::lora::{Merge, MAX_MERGE_CYCLES};
    let g = gpu();
    let (rows, k, n, r) = (48, 192, 160, 16);
    let f = factors(n, k, r, 9);
    let w0 = f16s(&rnd(n * k, 4).iter().map(|v| v / (k as f32).sqrt()).collect::<Vec<_>>());
    let x = rnd(rows * k, 6);
    let strength = 0.8f32;

    let base_y = |g: &CudaGpu, w: &[f32]| -> Vec<f32> {
        let (xd, wd, yd) = (g.upload(&x), g.upload_f16(w), g.upload(&vec![0f32; rows * n]));
        let enc = g.begin();
        g.dispatch(&enc, "gemm_mm_f16", &[(&xd, 0), (&wd, 0), (&yd, 0)], &[k as u32, n as u32, 0, rows as u32], [n.div_ceil(128) as u32, rows.div_ceil(128) as u32, 1], [256, 1, 1]).unwrap();
        g.submit(enc).unwrap();
        let mut out = vec![0f32; rows * n];
        g.read(&yd, &mut out);
        out
    };
    let read_w = |g: &CudaGpu, wd: &<CudaGpu as Device>::Buf| -> Vec<f32> {
        let mut raw = vec![0u8; n * k * 2];
        g.read_bytes(wd, 0, &mut raw).unwrap();
        raw.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
    };

    let wd = g.upload_f16(&w0);
    let tmp = g.alloc(n * k);
    let mut m = Merge::new(&g, &f).unwrap();
    let enc = g.begin();
    m.set_strength(&g, &enc, &wd, &tmp, strength).unwrap();
    g.submit(enc).unwrap();
    let merged = read_w(&g, &wd);

    // side path on the unmerged weights
    let slot = {
        let mut s = LoraSlot::new(&g, &f).unwrap();
        let sc: Vec<f32> = f.scale.iter().map(|v| v * strength).collect();
        s.set_scale(&g, &sc).unwrap();
        s
    };
    let y_side = run(&g, &slot, &x, &base_y(&g, &w0), rows);
    let y_merged = base_y(&g, &merged);
    let e = rel(&y_merged, &y_side);
    println!("merged vs side path output rel-L2 {e:.2e}");
    assert!(e <= 2e-3, "{e}");

    // Each strength change rounds the f16 weight once at the magnitude of the merged value, so
    // after going back to 0 the base weight is off by up to about one f16 step of the merged
    // values, not of the original ones.
    let step = merged.iter().fold(0f32, |m, v| m.max(v.abs())) * 2f32.powi(-11);
    let mut worst = 0f32;
    for cycle in 0..MAX_MERGE_CYCLES {
        let enc = g.begin();
        m.set_strength(&g, &enc, &wd, &tmp, if cycle % 2 == 0 { 0.0 } else { strength }).unwrap();
        g.submit(enc).unwrap();
        if cycle % 2 == 0 {
            let w = read_w(&g, &wd);
            worst = worst.max(w.iter().zip(&w0).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
        }
    }
    println!("worst |W - W0| after reverse {worst:.3e} (f16 step at the largest merged value {step:.3e}); cycles {}", m.cycles());
    assert!(worst <= 2.0 * step);
    assert_eq!(m.cycles(), MAX_MERGE_CYCLES);
    assert!(m.needs_reload());
}

/// A scale so large that the scaled intermediate passes the f16 range must give a finite
/// output (the intermediate is held at the f16 maximum), not infinity or NaN, and a scale that
/// is not finite is refused outright. The result is also checked against a bound: the output
/// stays below what the saturated intermediate can produce.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn a_huge_scale_saturates_instead_of_overflowing() {
    let g = gpu();
    let (rows, k, n, r) = (8, 64, 32, 4);
    let f = factors(n, k, r, 3);
    let x = rnd(rows * k, 5);
    let y0 = vec![0f32; rows * n];
    let mut slot = LoraSlot::new(&g, &f).unwrap();
    slot.set_scale(&g, &vec![1.0e9; r]).unwrap();
    let y = run(&g, &slot, &x, &y0, rows);
    assert!(y.iter().all(|v| v.is_finite()), "overflowed to a non-finite value");
    assert!(y.iter().any(|v| *v != 0.0), "all zero");
    // up entries are at most 0.3 in magnitude; r terms each of at most F16_MAX
    let ceiling = 0.3 * r as f32 * ojas_cuda::lora::F16_MAX * 1.01;
    assert!(y.iter().all(|v| v.abs() <= ceiling), "{:?}", y.iter().fold(0f32, |m, v| m.max(v.abs())));
    // a moderate scale is untouched by the clamp
    slot.set_scale(&g, &f.scale).unwrap();
    let ok = run(&g, &slot, &x, &y0, rows);
    let mut want = y0.clone();
    f.side_path(&x, rows, &mut want);
    let upd = |a: &[f32]| -> Vec<f32> { a.iter().zip(&y0).map(|(a, b)| a - b).collect() };
    assert!(rel(&upd(&ok), &upd(&want)) <= 1e-3);
    assert!(slot.set_scale(&g, &vec![f32::INFINITY; r]).is_err());
    assert!(slot.set_scale(&g, &vec![f32::NAN; r]).is_err());
}

/// Merging a weight whose sum leaves the f16 range holds it at the maximum; a scale that makes
/// the f16 `diag(scale) down` operand infinite is refused before anything is uploaded.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn merge_saturates_and_refuses_an_unrepresentable_scale() {
    use ojas_cuda::lora::Merge;
    let g = gpu();
    let (n, k, r) = (16, 32, 2);
    let mut f = factors(n, k, r, 11);
    f.scale = vec![1.0e9; r];
    assert!(Merge::new(&g, &f).is_err(), "an infinite f16 operand was accepted");

    // a weight near the top of the range, an update that pushes some entries past it
    f.scale = vec![1.0e5; r];
    let w0 = vec![65000f32; n * k];
    let wd = g.upload_f16(&w0);
    let tmp = g.alloc(n * k);
    let mut m = Merge::new(&g, &f).unwrap();
    let enc = g.begin();
    m.set_strength(&g, &enc, &wd, &tmp, 3.0).unwrap();
    g.submit(enc).unwrap();
    let mut raw = vec![0u8; n * k * 2];
    g.read_bytes(&wd, 0, &mut raw).unwrap();
    let w: Vec<f32> = raw.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
    assert!(w.iter().all(|v| v.is_finite() && v.abs() <= ojas_cuda::lora::F16_MAX), "left the f16 range");
    assert!(w.iter().any(|v| *v == ojas_cuda::lora::F16_MAX || *v == -ojas_cuda::lora::F16_MAX), "nothing saturated; the case does not reach the limit");
    assert!(m.set_strength(&g, &g.begin(), &wd, &tmp, f32::NAN).is_err());
}
