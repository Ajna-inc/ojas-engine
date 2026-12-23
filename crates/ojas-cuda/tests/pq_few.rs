//! The few-row matmuls (`pq_few`, `pq_line`, `ojas_cuda::pq`): a row has the same bits alone and
//! among up to eight, over every planar format, for shapes that do and do not fill the tiles. Their
//! accuracy against f64 is in `pq_kernels.rs`.
//! GPU-only: `cargo test --release -p ojas-cuda --test pq_few -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::{matmul, PqAct, PqFmt, PqGroup, PqPrec};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::synth;

const TYPES: [(u32, usize); 8] = [(12, 256), (13, 256), (14, 256), (23, 256), (20, 32), (8, 32), (11, 256), (21, 256)];

/// Activations whose blocks differ in size by up to 1e3.
fn acts(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 };
    let mut out = Vec::with_capacity(n);
    while out.len() < n { let g = 10f32.powf(1.5 * r()); for _ in 0..32 { out.push(g * r()); } }
    out.truncate(n);
    out
}

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["pq", "pq_few"] { g.ensure_family(f).unwrap(); }
    g
}

fn go(g: &CudaGpu, grp: &[PqGroup], x: &CuBuf, act: &PqAct, y: &CuBuf, m: usize, ldy: usize, accum: bool) {
    matmul(grp, (x, 0), act, (y, 0), m, ldy, accum, PqPrec::Int16, &|name, b, v, gr, bl| {
        let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc) }).unwrap();
}

#[test]
#[ignore]
fn a_row_has_the_same_bits_alone_and_in_a_batch() {
    let g = gpu();
    for (ty, be) in TYPES {
        for (n, k) in [(48usize, 512usize), (203, 1280), (31, 768), (1, 256), (2048, 5120)] {
            let raw = synth::blocks(ty, n * k / be);
            let grp = vec![PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, raw)], k, 0).unwrap()];
            let x = acts(8 * k, 9);
            let act = PqAct::alloc(&g, 8 * k).unwrap();
            act.as_batched.set(true);
            for accum in [false, true] {
                let run = |rows: std::ops::Range<usize>| {
                    let (m, ldy) = (rows.len(), n + 3);
                    let (xd, yd) = (g.upload(&x[rows.start * k..rows.end * k]), g.upload(&vec![0.25f32; m * ldy]));
                    go(&g, &grp, &xd, &act, &yd, m, ldy, accum);
                    let mut o = vec![0f32; m * ldy];
                    g.read(&yd, &mut o);
                    for r in 0..m { assert!(o[r * ldy + n..(r + 1) * ldy].iter().all(|v| *v == 0.25), "wrote past its columns"); }
                    (0..m).map(|r| o[r * ldy..][..n].iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>()
                };
                let alone: Vec<_> = (0..8).map(|r| run(r..r + 1).remove(0)).collect();
                assert!(alone[0].iter().any(|v| *v != 0.25f32.to_bits() && *v != 0), "type {ty}: nothing written");
                for m in 2..=8 { assert!(run(0..m)[..] == alone[..m], "type {ty} N={n} K={k} M={m} accum={accum}"); }
            }
        }
    }
}

/// The groups of a mixed weight in one launch have the bits each has in a launch of its own.
#[test]
#[ignore]
fn groups_together_equal_the_groups_alone() {
    let g = gpu();
    let k = 1280usize;
    for tys in [&[(12u32, 256usize, 70usize), (8, 32, 48)][..], &[(13, 256, 200), (14, 256, 33)], &[(23, 256, 90), (20, 32, 64), (13, 256, 130)],
                &[(8, 32, 16), (12, 256, 1), (14, 256, 40), (23, 256, 77)]] {
        let (mut groups, mut at) = (Vec::new(), 0);
        for &(ty, be, n) in tys {
            groups.push(PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, synth::blocks(ty, n * k / be))], k, at).unwrap());
            at += n;
        }
        let (x, act, ldy) = (g.upload(&acts(8 * k, 4)), PqAct::alloc(&g, 8 * k).unwrap(), at + 5);
        act.as_batched.set(true);
        for accum in [false, true] {
            for m in [1usize, 2, 5, 8] {
                let run = |parts: &[&[PqGroup]]| {
                    let yd = g.upload(&vec![0.25f32; m * ldy]);
                    for p in parts { go(&g, p, &x, &act, &yd, m, ldy, accum); }
                    let mut o = vec![0f32; m * ldy];
                    g.read(&yd, &mut o);
                    o.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                };
                let alone: Vec<&[PqGroup]> = groups.chunks(1).collect();
                assert!(run(&[&groups]) == run(&alone), "{tys:?} M={m} accum={accum}");
            }
        }
    }
}

/// What a narrow group costs beside a wide one: together and one after the other.
#[test]
#[ignore]
fn groups_speed() {
    let g = gpu();
    let k = 5120usize;
    for (a, b) in [((13u32, 256usize, 14848usize), (8u32, 32usize, 64usize)), ((23, 256, 14848), (8, 32, 64)), ((12, 256, 17408), (13, 256, 17408)), ((23, 256, 17408), (13, 256, 17408))] {
        let mk = |(ty, be, n): (u32, usize, usize), at| PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, synth::blocks(ty, n * k / be))], k, at).unwrap();
        let grp = [mk(a, 0), mk(b, a.2)];
        let ldy = a.2 + b.2;
        let (xd, yd, act) = (g.upload(&acts(8 * k, 3)), g.upload(&vec![0f32; 8 * ldy]), PqAct::alloc(&g, 8 * k).unwrap());
        act.as_batched.set(true);
        let time = |parts: &[&[PqGroup]], m: usize| {
            let once = || for p in parts { go(&g, p, &xd, &act, &yd, m, ldy, false); };
            once();
            let ev: Vec<_> = (0..60).map(|_| { let e = g.record_event().unwrap(); once(); (e, g.record_event().unwrap()) }).collect();
            g.sync().unwrap();
            ev.iter().map(|(a, b)| g.elapsed_ms(a, b).unwrap()).fold(f64::MAX, f64::min)
        };
        for m in [1, 2, 4, 8] { println!("{a:?} + {b:?}, {m} rows: together {:.4} ms, in turn {:.4} ms", time(&[&grp], m), time(&[&grp[..1], &grp[1..]], m)); }
    }
}

/// Launch times over the row counts, on the shapes of a 5120-wide model.
#[test]
#[ignore]
fn speed() {
    let g = gpu();
    for (ty, be) in &TYPES[..6] {
        for (n, k) in [(34816usize, 5120usize), (14848, 5120), (6144, 5120), (5120, 17408), (5120, 6144)] {
            let raw = synth::blocks(*ty, n * k / be);
            let bytes = raw.len() as f64;
            let grp = vec![PqGroup::from_blocks(&g, PqFmt::of(*ty).unwrap(), &[(*ty, raw)], k, 0).unwrap()];
            let (xd, yd, act) = (g.upload(&acts(8 * k, 3)), g.upload(&vec![0f32; 8 * n]), PqAct::alloc(&g, 8 * k).unwrap());
            let time = |m: usize, as_batched: bool| {
                act.as_batched.set(as_batched);
                go(&g, &grp, &xd, &act, &yd, m, n, false);
                g.sync().unwrap();
                let ev: Vec<_> = (0..60).map(|_| { let a = g.record_event().unwrap(); go(&g, &grp, &xd, &act, &yd, m, n, false); (a, g.record_event().unwrap()) }).collect();
                g.sync().unwrap();
                ev.iter().map(|(a, b)| g.elapsed_ms(a, b).unwrap()).fold(f64::MAX, f64::min)
            };
            let t: Vec<String> = [1usize, 2, 3, 4, 6, 8].iter().map(|&m| format!("{:.3}", time(m, true))).collect();
            let one = time(1, false);
            println!("type {ty:>2} [{n}x{k}]: one row {one:.3} ms = {:.0} GB/s | as batched, 1/2/3/4/6/8 rows {} ms", bytes / one / 1e6, t.join(" "));
        }
    }
}
