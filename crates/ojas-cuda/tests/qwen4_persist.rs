//! The one-row products of a Qwen4 step on made-up weights of the shapes and formats of the real file: a hash of the bits of each result (the same line
//! before and after a change of a kernel says the bits are the same) and the time of a step's worth of launches in a recording, weights not in the cache.
//! GPU-only: `cargo test --release -p ojas-cuda --test qwen4_persist -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::{matmul, matmul_act, PqAct, PqFmt, PqGroup, PqPrec};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::synth;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["pq", "pq_few", "pq_wide"] { g.ensure_family(f).unwrap(); }
    g
}

fn acts(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 };
    let mut out = Vec::with_capacity(n);
    while out.len() < n { let g = 10f32.powf(1.5 * r()); for _ in 0..32 { out.push(g * r()); } }
    out.truncate(n);
    out
}

fn fnv(v: &[u8]) -> u64 { v.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3)) }

/// The projections of a recurrent layer (12,352 and 2,048 rows), of an attention layer (9,216 and 2,048), and the head's slice, in Q8_0.
const SHAPES: [(usize, usize); 5] = [(12352, 2048), (2048, 4096), (9216, 2048), (2048, 4096), (16384, 2048)];

#[test]
#[ignore]
fn line_bits_and_speed() {
    let g = gpu();
    let x = acts(4096, 5);
    let (xd, act) = (g.upload(&x), PqAct::alloc(&g, 4096).unwrap());
    for (n, k) in SHAPES {
        const COPIES: usize = 6;
        let grps: Vec<Vec<PqGroup>> = (0..COPIES).map(|_| vec![PqGroup::from_blocks(&g, PqFmt::of(8).unwrap(), &[(8, synth::blocks(8, n * k / 32))], k, 0).unwrap()]).collect();
        let yd = g.upload(&vec![0f32; n]);
        matmul(&grps[0], (&xd, 0), &act, (&yd, 0), 1, n, false, PqPrec::Int16, &|nm, b, v, gr, bl| { let e = g.begin(); g.dispatch(&e, nm, b, v, gr, bl)?; g.submit(e) }).unwrap();
        let mut y = vec![0f32; n];
        g.read(&yd, &mut y);
        let h = fnv(&y.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>());
        let rec = g.capture(&mut |enc| {
            for i in 0..24 { matmul_act(&grps[i % COPIES], &act, (&yd, 0), 1, n, false, PqPrec::Int16, &|nm, b, v, gr, bl| g.dispatch(enc, nm, b, v, gr, bl))?; }
            Ok(())
        }).unwrap().expect("a recording");
        let mut t: Vec<f64> = (0..100).map(|_| { let t = std::time::Instant::now(); g.replay(&rec).unwrap(); g.sync().unwrap(); t.elapsed().as_secs_f64() * 1e6 / 24. }).collect();
        t.sort_by(f64::total_cmp);
        let mb = (n * k) as f64 * 34. / 32. / 1e6;
        println!("BITS [{n}x{k}] {h:016x}   {:.1} us a product (best {:.1}), {mb:.1} MB = {:.0} GB/s", t[t.len() / 2], t[0], mb * 1e3 / t[t.len() / 2]);
    }
}

/// The source of the families of the kernels, to a directory (`OJAS_DUMP_DIR`), to look at what the compiler makes of them.
#[test]
#[ignore]
fn dump_sources() {
    let dir = std::env::var("OJAS_DUMP_DIR").expect("OJAS_DUMP_DIR");
    for f in ["experts", "qwen4"] { std::fs::write(format!("{dir}/{f}.cu"), ojas_cuda::kernels::family_source(f).unwrap()).unwrap(); }
}


/// What prefetching the first rows of the next product into the L2 from the read before it gains: reads (down, up) and a product of 12,352 rows by 2,048
/// as a recurrent layer makes them, a different set of weights each time (the product's 27 MB are not in the L2). `OJAS_PF_KB` kilobytes of
/// the weights' first rows are asked for by the up launch.
#[test]
#[ignore]
fn prefetch_gain() {
    use ojas_cuda::experts::planes;
    let mut g = gpu();
    g.ensure_family("qwen4").unwrap();
    let (n, k) = (12352usize, 2048usize);
    const COPIES: usize = 6;
    let grp = |rows: usize, cols: usize, seed: u32| -> PqGroup {
        let mut b = synth::blocks(8, rows * cols / 32);
        for (i, v) in b.iter_mut().enumerate() { if i % 34 >= 2 { *v = (i as u32).wrapping_mul(seed).rotate_left(5) as u8 & 0x3f; } else if i % 34 == 1 { *v = 0x2c; } else { *v = 0x00; } }
        PqGroup::from_blocks(&g, PqFmt::Q80, &[(8, b)], cols, 0).unwrap()
    };
    let projs: Vec<PqGroup> = (0..COPIES).map(|i| grp(n, k, 2 * i as u32 + 3)).collect();
    let downs: Vec<PqGroup> = (0..COPIES).map(|i| grp(260, 8192, 2 * i as u32 + 5)).collect();
    let ups: Vec<PqGroup> = (0..COPIES).map(|i| grp(8192, 256, 2 * i as u32 + 7)).collect();
    let gamma = g.upload(&vec![1.0f32; 8192]);
    let res = g.upload(&acts(8192, 3));
    let blk = g.upload(&acts(2048, 4));
    let (res2, jp, inv, pz) = (g.alloc_bytes(4 * 8192).unwrap(), g.upload(&[0.1f32; 4]), g.alloc_bytes(16).unwrap(), g.alloc_bytes(4 * 264 * 4).unwrap());
    let (mixed, inj) = (g.alloc_bytes(4 * 2048).unwrap(), g.alloc_bytes(16).unwrap());
    let act = PqAct::alloc(&g, 4096).unwrap();
    let y = g.alloc_bytes(4 * n).unwrap();
    let pf_kb: Vec<u32> = std::env::var("OJAS_PF_KB").unwrap_or("0,1024,2048,3072,4096".into()).split(',').map(|v| v.parse().unwrap()).collect();
    for kb in pf_kb {
        let rec = g.capture(&mut |enc| {
            for i in 0..24 {
                let (d, u, p) = (planes(&downs[i % COPIES]), planes(&ups[i % COPIES]), planes(&projs[i % COPIES]));
                g.dispatch(enc, "q4_hc_down_1", &[(&res, 0), (&blk, 0), (&jp, 0), (&res2, 0), (&gamma, 0), d[0], d[2], (&inv, 0), (&pz, 0)], &[260, 1, 9.999999974752427e-07f32.to_bits(), 1], [33, 4, 1], [256, 1, 1])?;
                // the quantised row goes to `act`; its prefetch is the first `kb` KB of the product's quants
                g.dispatch(enc, "q4_hc_up_1", &[(&res2, 0), (&gamma, 0), (&pz, 0), (&inv, 0), u[0], u[2], (&mixed, 0), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0), (&inj, 0), p[0]],
                           &[260, 1, 1, kb * 8], [64, 1, 1], [512, 1, 1])?;
                matmul_act(std::slice::from_ref(&projs[i % COPIES]), &act, (&y, 0), 1, n, false, PqPrec::Int16, &|nm, b, v, gr, bl| g.dispatch(enc, nm, b, v, gr, bl))?;
            }
            Ok(())
        }).unwrap().expect("a recording");
        let mut t: Vec<f64> = (0..100).map(|_| { let t = std::time::Instant::now(); g.replay(&rec).unwrap(); g.sync().unwrap(); t.elapsed().as_secs_f64() * 1e6 / 24. }).collect();
        t.sort_by(f64::total_cmp);
        println!("PF {kb:5} KB: {:.2} us a read + product (best {:.2})", t[t.len() / 2], t[0]);
    }
}
