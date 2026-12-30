//! The many-row reads and products with the bits of a step's, on real tensors of a file (`ojas_cuda::qwen4::exact`).
//! GPU-only, `OJAS_Q4_GGUF` the file's first part, `OJAS_Q4_LAYERS` ("0,1") the layers:
//! `cargo test --release -p ojas-cuda --test qwen4_exact -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::PqAct;
use ojas_cuda::qwen4::exact::{HcExactRoom, FAMILIES as EXACT};
use ojas_cuda::qwen4::prompt::FAMILIES;
use ojas_cuda::qwen4::{eager, HcMix, HcScratch, HC_D, HC_STREAMS};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::gguf::Gguf;

const K: usize = HC_STREAMS * HC_D;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in FAMILIES.iter().chain(EXACT) { g.ensure_family(f).unwrap(); }
    g
}
fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }
}
fn bytes(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<u8> { let mut v = vec![0u8; n]; g.read_bytes(b, 0, &mut v).unwrap(); v }
fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }
fn layers() -> Vec<usize> { std::env::var("OJAS_Q4_LAYERS").unwrap_or("0,1".into()).split(',').map(|v| v.parse().unwrap()).collect() }

fn cmp(what: &str, a: &[u8], b: &[u8], w: usize) -> bool {
    if a == b { println!("  {what}: equal"); return true; }
    let bad: Vec<usize> = (0..a.len() / w).filter(|i| a[i * w..(i + 1) * w] != b[i * w..(i + 1) * w]).collect();
    let i = bad[0];
    let f = |x: &[u8]| -> String { if w == 4 { f32::from_le_bytes(x[i * 4..i * 4 + 4].try_into().unwrap()).to_string() } else { format!("{:?}", &x[i * w..(i + 1) * w.min(8)]) } };
    println!("  {what}: {} of {} differ, first {i}: step {} exact {}", bad.len(), a.len() / w, f(a), f(b));
    false
}

/// A mixer's read by the step kernels and by the exact many-row ones on the same rows.
#[test]
#[ignore]
fn exact_reads_equal_the_steps() {
    let (g, mut f, m) = (gpu(), open(), 700usize);
    let (mut a, mut b, mut c) = (rng(3), rng(4), rng(8));
    let res: Vec<f32> = (0..m * K).map(|i| (1. + (i / HC_D % HC_STREAMS) as f32 * 0.7) * a()).collect();
    let blk: Vec<f32> = (0..m * HC_D).map(|_| 0.3 * b()).collect();
    let jp: Vec<f32> = (0..m * HC_STREAMS).map(|_| 3. * c()).collect();
    let mut ok = true;
    for l in layers() {
        for ffn in [false, true] {
            let mx = HcMix::load_layer(&g, &mut f, l, ffn).unwrap();
            for prev in [true, false] {
                println!("layer {l} ffn {ffn} prev {prev}");
                let (r, bl, j) = (g.upload(&res), g.upload(&blk), g.upload(&jp));
                let run = |exact: bool| {
                    let (r_out, mixed, inj) = (g.alloc_bytes(4 * m * K).unwrap(), g.alloc_bytes(4 * m * HC_D).unwrap(), g.upload(&vec![0f32; m * HC_STREAMS]));
                    let act = PqAct::alloc(&g, m * HC_D).unwrap();
                    let p = prev.then_some(((&bl, 0u64), (&j, 0u64)));
                    let dbg;
                    if exact {
                        let s = HcExactRoom::alloc(&g, m).unwrap();
                        mx.read_exact_many(&s, (&r, 0), p, (&r_out, 0), (&mixed, 0), (&inj, 0), Some(&act), m, &eager(&g)).unwrap();
                        g.sync().unwrap();
                        let (i, z, _) = s.debug();
                        dbg = (bytes(&g, i, 4 * m * HC_STREAMS), bytes(&g, z, 4 * m * 264 * HC_STREAMS));
                    } else {
                        let s = HcScratch::alloc(&g, m).unwrap();
                        mx.read(&s, (&r, 0), p, (&r_out, 0), (&mixed, 0), (&inj, 0), Some(&act), m, &eager(&g)).unwrap();
                        g.sync().unwrap();
                        let (i, z) = s.debug();
                        dbg = (bytes(&g, i, 4 * m * HC_STREAMS), bytes(&g, z, 4 * m * 264 * HC_STREAMS));
                    }
                    (bytes(&g, &r_out, 4 * m * K), dbg.0, dbg.1, bytes(&g, &mixed, 4 * m * HC_D), bytes(&g, &inj, 4 * m * HC_STREAMS),
                     bytes(&g, &act.hi, m * HC_D), bytes(&g, &act.lo, m * HC_D), bytes(&g, &act.meta, m * HC_D / 4))
                };
                let (s, e) = (run(false), run(true));
                ok &= cmp("streams", &s.0, &e.0, 4);
                ok &= cmp("norm factors", &s.1, &e.1, 4);
                // the sums of the rows 0..260 of each row of pz
                let pz = |v: &Vec<u8>| -> Vec<u8> { (0..m).flat_map(|r| v[(r * 264 * 4) * 4..(r * 264 * 4 + 260 * 4) * 4].to_vec()).collect() };
                ok &= cmp("down sums", &pz(&s.2), &pz(&e.2), 4);
                ok &= cmp("injection", &s.4, &e.4, 4);
                ok &= cmp("mixed", &s.3, &e.3, 4);
                ok &= cmp("hi", &s.5, &e.5, 1);
                ok &= cmp("lo", &s.6, &e.6, 1);
                ok &= cmp("meta", &s.7, &e.7, 8);
            }
        }
    }
    assert!(ok, "the exact reads part from the steps' bits");
}

/// The dense products of real layers (delta-net projections, attention's qkv and output) of 16 to 4,096 rows: sixteen-row launches and the
/// many-row launch (`pq_widey_*`) give the same bytes. Activations are arbitrary planes with positive factors (the sums do not care).
#[test]
#[ignore]
fn many_row_products_equal_the_steps() {
    use ojas_cuda::qwen4::prompt::product_steps_16;
    use ojas_cuda::pq::matmul_rows_many;
    let mut g = gpu();
    for fam in ["pq", "pq_few", "pq_wide"] { g.ensure_family(fam).unwrap(); }
    let mut f = open();
    let mut ok = true;
    let mut r = rng(11);
    for l in layers() {
        let (gl, ql) = (ojas_cuda::qwen4::GdnLayer::load(&g, &mut f, l).ok(), ojas_cuda::qwen4::QsaLayer::load(&g, &mut f, l).ok());
        let groups: Vec<_> = gl.iter().flat_map(|x| x.products()).chain(ql.iter().flat_map(|x| x.products())).collect();
        for w in groups {
            let rows: Vec<usize> = std::env::var("OJAS_Q4_PROD_ROWS").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![16, 17, 33, 100, 1000, 2354, 4096]);
            for m in rows {
                let n = m * w.k;
                let hi: Vec<u8> = (0..n).map(|_| (r() * 127.) as i8 as u8).collect();
                let lo: Vec<u8> = (0..n).map(|_| (r() * 127.) as i8 as u8).collect();
                let meta: Vec<f32> = (0..n / 4).map(|_| 0.001 + 0.01 * r().abs()).collect();
                let (h, lw, mt) = (g.upload_bytes(&hi).unwrap(), g.upload_bytes(&lo).unwrap(), g.upload(&meta));
                let (a, b) = (g.alloc_bytes(4 * m * w.n).unwrap(), g.alloc_bytes(4 * m * w.n).unwrap());
                let act = [(&h, 0u64), (&lw, 0), (&mt, 0)];
                product_steps_16(&g, w, act, (&a, 0), m, &eager(&g)).unwrap();
                let want = bytes(&g, &a, 4 * m * w.n);
                for mx in std::env::var("OJAS_Q4_Y_LIST").unwrap_or("16,32".into()).split(',') {
                    std::env::set_var("OJAS_Q4_Y_ROWS", mx);
                    matmul_rows_many(w, act, (&b, 0), m, w.n, &eager(&g)).unwrap();
                    g.sync().unwrap();
                    ok &= cmp(&format!("layer {l} {:?} n {} k {} rows {m} tile {mx}", w.fmt, w.n, w.k), &want, &bytes(&g, &b, 4 * m * w.n), 4);
                    if m == 2354 {
                        let t0 = std::time::Instant::now();
                        for _ in 0..10 { matmul_rows_many(w, act, (&b, 0), m, w.n, &eager(&g)).unwrap(); }
                        g.sync().unwrap();
                        println!("    time {:.3} ms", t0.elapsed().as_secs_f64() * 100.);
                        for dbg in std::env::var("OJAS_Q4_DBG_LIST").unwrap_or_default().split(',').filter(|v| !v.is_empty()) {
                            std::env::set_var("OJAS_Q4_DBG", dbg);
                            let t0 = std::time::Instant::now();
                            for _ in 0..10 { matmul_rows_many(w, act, (&b, 0), m, w.n, &eager(&g)).unwrap(); }
                            g.sync().unwrap();
                            println!("    debug {dbg}: {:.3} ms", t0.elapsed().as_secs_f64() * 100.);
                        }
                        std::env::remove_var("OJAS_Q4_DBG");
                    }
                }
            }
        }
    }
    assert!(ok, "the many-row products part from the steps' bits");
}
