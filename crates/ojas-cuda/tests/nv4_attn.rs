//! The attention of a step on NVFP4 weights: a sequence's rows get the same bits alone (`nv4_attn_step`), beside
//! others (`nv4_attn_slots`) and one at a time, near those of an f64 sum. The kernels need no FP4 instruction.
//! `cargo test --release -p ojas-cuda --test nv4_attn -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::{CuBuf, CudaGpu};

const HD: usize = 256;
const NH: usize = 12;
const NKV: usize = 2;
const LINE: usize = 16;

fn noise(seed: u32) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    move || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 22) as f32) - 1.0 }
}
fn bits(v: &[u32]) -> Vec<f32> { v.iter().map(|x| f32::from_bits(*x)).collect() }
fn read(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<u32> { let mut v = vec![0f32; n]; g.read(b, &mut v); v.iter().map(|x| x.to_bits()).collect() }
fn f16(h: u32) -> f64 {
    let (s, e, m) = (if h & 0x8000 != 0 { -1.0 } else { 1.0 }, (h >> 10 & 31) as i32, (h & 1023) as f64);
    s * if e == 0 { m * 2f64.powi(-24) } else { (1.0 + m / 1024.0) * 2f64.powi(e - 15) }
}
fn halves(v: &[u32]) -> Vec<f64> { v.iter().flat_map(|w| [f16(w & 0xffff), f16(w >> 16)]).collect() }
fn normed(v: &[f32]) -> Vec<f64> {
    let r = (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64 + 1e-6).sqrt();
    v.iter().map(|x| *x as f64 / r).collect()
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn a_sequence_gets_the_same_attention_in_any_company() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("nv4_step").unwrap();
    let (width, qdim, kvdim) = (2 * (NH + NKV) * HD, NH * HD, NKV * HD);
    let u = |v: usize| v as u32;
    // (keys a split, context, runs of (first cache row, rows)); the slots are dealt backwards
    let cases: [(usize, usize, Vec<(usize, usize)>); 5] = [
        (256, 1024, vec![(0, 1), (700, 1)]),
        (256, 2048, vec![(250, 12), (0, 7), (1023, 5), (2032, 16), (511, 1)]),
        (256, 2048, (0..32).map(|i| (i * 63, 1)).collect()),
        (512, 2048, vec![(505, 16), (1535, 2), (3, 14)]),
        (256, 1024, vec![(300, 7), (520, 5)]),
    ];
    for (case, (keys, context, runs)) in cases.iter().enumerate() {
        let (keys, context) = (*keys, *context);
        let m: usize = runs.iter().map(|r| r.1).sum();
        let (slots, splits) = (runs.len(), context.div_ceil(keys));
        let mut r = noise(case as u32 + 3);
        let src: Vec<f32> = (0..m * width).map(|_| 2.0 * r()).collect();
        let norm = vec![1f32; HD];
        let rot: Vec<f32> = (0..m * 32).flat_map(|_| { let a = 3.0 * r(); [a.cos(), a.sin()] }).collect();
        // f16 pairs of either sign between 1/8 and 2
        let cache = |seed: u32| -> Vec<f32> { let mut r = noise(seed); let mut h = || { let v = (r().to_bits() >> 3) & 0x8fff; v | 0x3000 }; (0..slots * context * kvdim / 2).map(|_| f32::from_bits(h() | h() << 16)).collect() };
        let (keys0, values0) = (cache(71), cache(72));
        let (dsrc, dnorm, drot) = (g.upload(&src), g.upload(&norm), g.upload(&rot));
        let part = || (g.upload(&vec![0f32; m * splits * qdim]), g.upload(&vec![0f32; m * splits * NH * 2]));
        let consts = |rows: usize| [u(NH), u(NKV), u(rows), u(keys), 1e-6f32.to_bits(), (1.0f32 / 16.0).to_bits()];
        let run = |n: &str, b: &[(&CuBuf, u64)], c: &[u32], grid: [u32; 3]| {
            let f = g.pipeline(ojas_cuda::kernels::family_source("nv4_step").unwrap(), n).unwrap();
            g.dispatch_pipeline(&f, b, c, grid, [256, 1, 1], 0).unwrap();
        };
        let slot_bytes = context * kvdim * 2;
        // each run at once, then a row at a time
        let alone = |rows_at_once: bool| {
            let (kc, vc, act, cnt) = (g.upload(&keys0), g.upload(&values0), g.upload(&vec![0f32; m * qdim / 2]), g.upload(&vec![0f32; NH]));
            let (po, pml) = part();
            let mut r0 = 0;
            for (i, &(base, n)) in runs.iter().enumerate() {
                let slot = slots - 1 - i;
                for (at, rows) in if rows_at_once { vec![(0, n)] } else { (0..n).map(|j| (j, 1)).collect() } {
                    let ctl = g.upload(&bits(&[u(base + at), u(base + at + rows), 0, 0]));
                    let row = (r0 + at) as u64;
                    run("nv4_attn_step", &[(&dsrc, row * 4 * width as u64), (&dnorm, 0), (&dnorm, 0), (&drot, row * 256), (&kc, (slot * slot_bytes) as u64), (&vc, (slot * slot_bytes) as u64),
                        (&po, 0), (&pml, 0), (&ctl, 0), (&cnt, 0), (&act, row * 2 * qdim as u64)], &consts(rows), [u(NH), u(splits), 1]);
                }
                r0 += n;
            }
            assert!(read(&g, &cnt, NH).iter().all(|&c| c == 0));
            (read(&g, &act, m * qdim / 2), read(&g, &kc, keys0.len()), read(&g, &vc, keys0.len()))
        };
        let (kc, vc, act, cnt) = (g.upload(&keys0), g.upload(&values0), g.upload(&vec![0f32; m * qdim / 2]), g.upload(&vec![0f32; m * NH]));
        let (po, pml) = part();
        let tab: Vec<u32> = runs.iter().enumerate().flat_map(|(i, &(base, n))| (0..n).flat_map(move |j| {
            let slot = u(slots - 1 - i);
            [u(base), u(base + n), slot, 0, 0, 0, 1, 0, u(base), u(base + j + 1), slot, u(j), 0, 0, 0, 0]
        })).collect();
        assert_eq!(tab.len(), m * LINE);
        let dtab = g.upload(&bits(&tab));
        run("nv4_attn_slots", &[(&dsrc, 0), (&dnorm, 0), (&dnorm, 0), (&drot, 0), (&kc, 0), (&vc, 0), (&po, 0), (&pml, 0), (&dtab, 0), (&cnt, 0), (&act, 0)], &consts(context * kvdim), [u(NH), u(splits), u(m)]);
        assert!(read(&g, &cnt, m * NH).iter().all(|&c| c == 0), "case {case}: counts left");
        let joined = (read(&g, &act, m * qdim / 2), read(&g, &kc, keys0.len()), read(&g, &vc, keys0.len()));
        let (once, single) = (alone(true), alone(false));
        let differ = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        println!("case {case}, {m} rows of {slots} sequences: {} words unlike each run alone, {} unlike single rows", differ(&joined.0, &once.0), differ(&joined.0, &single.0));
        assert!(joined == once, "case {case}: beside others");
        assert!(joined == single, "case {case}: one row at a time");

        // the last row of the last run in f64, its rotated q and k from the caches and the definition
        let (i, &(base, n)) = (runs.len() - 1, runs.last().unwrap());
        let (row, total, slot) = (m - 1, base + n, slots - 1 - i);
        let (ck, cv, got) = (halves(&joined.1[slot * slot_bytes / 4..][..slot_bytes / 4]), halves(&joined.2[slot * slot_bytes / 4..][..slot_bytes / 4]), halves(&joined.0));
        let (mut worst, mut all) = (0f64, 0f64);
        for h in 0..NH {
            let s = &src[row * width + h * 2 * HD..][..2 * HD];
            let mut q = normed(&s[..HD]);
            for p in 0..32 {
                let (c, sn) = (rot[(row * 32 + p) * 2] as f64, rot[(row * 32 + p) * 2 + 1] as f64);
                let (a, b) = (q[p], q[p + 32]);
                (q[p], q[p + 32]) = (a * c - b * sn, b * c + a * sn);
            }
            let kv = h / (NH / NKV);
            let score: Vec<f64> = (0..total).map(|t| ck[t * kvdim + kv * HD..][..HD].iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / 16.0).collect();
            let top = score.iter().cloned().fold(f64::MIN, f64::max);
            let den: f64 = score.iter().map(|s| (s - top).exp()).sum();
            for c in 0..HD {
                let v: f64 = score.iter().enumerate().map(|(t, s)| (s - top).exp() * cv[t * kvdim + kv * HD + c]).sum::<f64>() / den;
                let want = v / (1.0 + (-(s[HD + c] as f64)).exp());
                worst = worst.max((want - got[row * qdim + h * HD + c]).abs());
                all = all.max(want.abs());
            }
        }
        println!("  against f64: {worst:.5} of {all:.3}");
        assert!(worst < 0.02 * all, "case {case}: {worst} of {all}");
    }
}
