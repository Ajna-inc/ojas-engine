//! The NVFP4 matmuls against sums on the CPU. Needs a card of compute capability 12.0:
//! `cargo test --release -p ojas-cuda --test nv4 -- --ignored --nocapture`
use ojas_cuda::nv4::{matmul, matmul_glu, Before, Nv4, Room};
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::CudaGpu;

const CODES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
fn code(c: u8) -> f32 { let v = CODES[(c & 7) as usize]; if c & 8 != 0 { -v } else { v } }
fn e4m3(b: u8) -> f32 {
    let (e, m) = ((b >> 3) as i32, (b & 7) as f32);
    if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}
/// The nearest E4M3 value, ties to the even byte.
fn to_e4m3(v: f32) -> u8 {
    let mut best = 0u8;
    for b in 1..0x7f { let (d, o) = ((e4m3(b) - v).abs(), (e4m3(best) - v).abs()); if d < o || (d == o && b % 2 == 0) { best = b } }
    best
}
fn to_code(v: f32) -> f32 {
    let (mut best, a) = (0usize, v.abs());
    for i in 1..8 { let (d, o) = ((CODES[i] - a).abs(), (CODES[best] - a).abs()); if d < o || (d == o && i % 2 == 0) { best = i } }
    CODES[best].copysign(v)
}
/// False, with a printed reason, on a card without the FP4 and FP8 conversion instructions.
fn fp4_card(gpu: &CudaGpu) -> bool {
    let cc = gpu.properties().unwrap().compute_capability;
    if cc < (12, 0) { println!("skipped: compute capability {}.{} lacks the FP4 and FP8 conversion instructions (needs 12.0)", cc.0, cc.1); }
    cc >= (12, 0)
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (self.0 >> 33) as u32 }
    fn unit(&mut self) -> f32 { self.next() as f32 / 2f32.powi(31) * 2.0 - 1.0 }
}

#[test]
#[ignore = "needs a card of compute capability 12.0"]
fn sums_match_the_cpu() {
    let mut gpu = CudaGpu::new(0).unwrap();
    if !fp4_card(&gpu) { return; }
    gpu.ensure_family("nv4").unwrap();
    let enc = gpu.begin();
    let launch = |n: &str, b: &[(&ojas_cuda::CuBuf, u64)], c: &[u32], g: [u32; 3], t: [u32; 3]| gpu.dispatch(&enc, n, b, c, g, t);
    let mut r = Rng(1);
    for (n, k, input) in [(700usize, 512usize, 30.0f32), (96, 5120, 53.5), (130, 6144, 3.0), (64, 17408, 124.3)] {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (r.next() % 0x7f) as u8).collect();
        let rows: Vec<f32> = (0..n).map(|_| 1e-3 * (1.5 + r.unit())).collect();
        let w: Vec<f32> = (0..n * k).map(|i| code(codes[i / 2] >> (4 * (i % 2))) * e4m3(scales[i / 16]) * rows[i / k]).collect();
        let nv = Nv4::new(&gpu, &codes, &scales, &rows, input, k).unwrap();
        let most = 600usize;
        let x: Vec<f32> = (0..most * k).map(|i| r.unit().powi(3) * 10.0 * if i / 16 % 7 == 0 { 0.01 } else { 1.0 }).collect();
        let rounded: Vec<f32> = x.chunks(16).flat_map(|c| {
            let mx = c.iter().fold(0f32, |a, v| a.max(v.abs()));
            let s = e4m3(to_e4m3(mx * input / 6.0).max(1)) / input;
            c.iter().map(move |v| to_code(v / s) * s).collect::<Vec<_>>()
        }).collect();
        let half: Vec<f32> = x.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let xb = gpu.upload_bytes(&bytes(&x)).unwrap();
        let (hi, meta) = (gpu.alloc_bytes(512 * k).unwrap(), gpu.alloc_bytes(512 * k / 4).unwrap());
        let room = Room { codes: &hi, scales: &meta };
        let ldy = n + 8;
        let mut first: Vec<u8> = Vec::new();
        for m in [1usize, 2, 7, 8, 9, 16, 17, 64, 128, 129, 150, 300, 600] {
            for accum in [false, true] {
                let y = gpu.upload_bytes(&bytes(&vec![0.25f32; most * ldy])).unwrap();
                matmul(&nv, Before::Plain((&xb, 0)), &room, ((&y, 0), ldy), m, accum, false, &launch).unwrap();
                let mut out = vec![0u8; most * ldy * 4];
                gpu.read_bytes(&y, 0, &mut out).unwrap();
                let got: Vec<f32> = out.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                let src = if m <= 16 { &half } else { &rounded };
                let mut worst = 0f64;
                for t in 0..most { for i in 0..ldy {
                    let g = got[t * ldy + i] as f64;
                    if t >= m || i >= n { assert_eq!(g, 0.25, "{n}x{k} m {m}: wrote outside at token {t} row {i}"); continue; }
                    let (mut s, mut a) = (0f64, 0f64);
                    for j in 0..k { let v = src[t * k + j] as f64 * w[i * k + j] as f64; s += v; a += v.abs(); }
                    let off = if accum { 0.25 } else { 0.0 };
                    worst = worst.max((g - s - off).abs() / (a + off));
                } }
                if m <= 16 && !accum {
                    if m == 1 { first = out[..n * 4].to_vec() } else { assert!(first == out[..n * 4], "{n}x{k}: row 0 depends on m = {m}") }
                }
                if n > k && m > 16 && !accum {
                    // f16 rows are the f32 ones, rounded
                    let y = gpu.upload_bytes(&vec![0x55u8; most * ldy * 2]).unwrap();
                    matmul(&nv, Before::Plain((&xb, 0)), &room, ((&y, 0), ldy), m, false, true, &launch).unwrap();
                    let mut short = vec![0u8; most * ldy * 2];
                    gpu.read_bytes(&y, 0, &mut short).unwrap();
                    for (at, b) in short.chunks(2).enumerate() {
                        let bits = u16::from_le_bytes(b.try_into().unwrap());
                        let want = if at / ldy < m && at % ldy < n { half::f16::from_f32(got[at]).to_bits() } else { 0x5555 };
                        assert_eq!(bits, want, "{n}x{k} m {m}: f16 token {} row {}", at / ldy, at % ldy);
                    }
                }
                println!("{n}x{k} m {m} accum {accum}: worst error {worst:.2e} of the summed magnitudes");
                assert!(worst < 2e-6, "{n}x{k} m {m}");
            }
        }
    }
}

/// The product that leaves the next one's activations, against a product to f32 and the step after it: the same bits.
#[test]
#[ignore = "needs a card of compute capability 12.0"]
fn gated_products_match_two_steps() {
    let mut gpu = CudaGpu::new(0).unwrap();
    if !fp4_card(&gpu) { return; }
    gpu.ensure_family("nv4").unwrap();
    let enc = gpu.begin();
    let launch = |n: &str, b: &[(&ojas_cuda::CuBuf, u64)], c: &[u32], g: [u32; 3], t: [u32; 3]| gpu.dispatch(&enc, n, b, c, g, t);
    let mut r = Rng(5);
    let (k, ffn, most) = (5120usize, 17408usize, 1100usize);
    let weight = |r: &mut Rng, n: usize, k: usize, input: f32| {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (r.next() % 0x5f) as u8).collect();
        let rows: Vec<f32> = (0..n).map(|_| 1e-3 * (1.5 + r.unit())).collect();
        Nv4::new(&gpu, &codes, &scales, &rows, input, k).unwrap()
    };
    let (wide, down) = (weight(&mut r, 2 * ffn, k, 30.0), weight(&mut r, 1280, ffn, 3.0));
    let x: Vec<u8> = (0..most * k).flat_map(|_| (r.unit().powi(3) * 10.0).to_le_bytes()).collect();
    let xb = gpu.upload_bytes(&x).unwrap();
    let rows = most.next_multiple_of(128);
    let bufs: Vec<_> = [k, k, ffn, ffn].iter().map(|k| (gpu.alloc_bytes(rows * k / 2).unwrap(), gpu.alloc_bytes(rows * k / 16).unwrap())).collect();
    let room = |i: usize| Room { codes: &bufs[i].0, scales: &bufs[i].1 };
    let (y, z) = (gpu.alloc_bytes(most * 2 * ffn * 4).unwrap(), [0, 1].map(|_| gpu.alloc_bytes(most * 1280 * 4).unwrap()));
    for m in [1usize, 3, 4, 17, 128, 200, 257, 1100] {
        matmul(&wide, Before::Plain((&xb, 0)), &room(0), ((&y, 0), 2 * ffn), m, false, false, &launch).unwrap();
        matmul(&down, Before::Swiglu { x: &y, half: false }, &room(2), ((&z[0], 0), 1280), m, false, false, &launch).unwrap();
        // the activations of `wide` are in the room of the first product
        matmul_glu(&wide, &down, &room(0), &room(3), m, &launch).unwrap();
        matmul(&down, Before::Done, &room(3), ((&z[1], 0), 1280), m, false, false, &launch).unwrap();
        let read = |b: &ojas_cuda::CuBuf| { let mut o = vec![0u8; m * 1280 * 4]; gpu.read_bytes(b, 0, &mut o).unwrap(); o };
        let (a, b) = (read(&z[0]), read(&z[1]));
        assert!(a.iter().any(|v| *v != 0));
        assert!(a == b, "{m} rows");
    }
}

/// A product gives the same bits every time, at the sizes of a real model's and for every kernel.
#[test]
#[ignore = "needs a card of compute capability 12.0"]
fn sums_repeat_to_the_bit() {
    let mut gpu = CudaGpu::new(0).unwrap();
    if !fp4_card(&gpu) { return; }
    gpu.ensure_family("nv4").unwrap();
    let enc = gpu.begin();
    let launch = |n: &str, b: &[(&ojas_cuda::CuBuf, u64)], c: &[u32], g: [u32; 3], t: [u32; 3]| gpu.dispatch(&enc, n, b, c, g, t);
    let mut r = Rng(5);
    let mut bad = 0;
    for (n, k) in [(34816usize, 5120usize), (5120, 17408), (14424, 5120), (5120, 6144)] {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (r.next() % 0x7f) as u8).collect();
        let nv = Nv4::new(&gpu, &codes, &scales, &vec![1e-3f32; n], 30.0, k).unwrap();
        for m in [3usize, 7, 13, 21, 30, 40, 129, 520, 826] {
            let x: Vec<u8> = (0..m * k).flat_map(|_| (r.unit().powi(3) * 10.0).to_le_bytes()).collect();
            let xb = gpu.upload_bytes(&x).unwrap();
            let (hi, meta) = (gpu.alloc_bytes(1024 * k).unwrap(), gpu.alloc_bytes(1024 * k / 4).unwrap());
            let room = Room { codes: &hi, scales: &meta };
            let y = gpu.alloc_bytes(m * n * 4).unwrap();
            let mut first = vec![0u8; m * n * 4];
            let mut out = first.clone();
            let (mut wrong, mut at) = (0, Vec::new());
            for round in 0..400 {
                for _ in 0..if m > 32 { 1 } else { 8 } { matmul(&nv, Before::Plain((&xb, 0)), &room, ((&y, 0), n), m, false, false, &launch).unwrap(); }
                gpu.read_bytes(&y, 0, if round == 0 { &mut first } else { &mut out }).unwrap();
                if round > 0 && first != out {
                    wrong += 1;
                    let all: Vec<(usize, usize)> = (0..m * n).filter(|i| first[4 * i..4 * i + 4] != out[4 * i..4 * i + 4]).map(|i| (i / n, i % n)).collect();
                    let v = |b: &[u8], (t, i): (usize, usize)| f32::from_le_bytes(b[4 * (t * n + i)..][..4].try_into().unwrap());
                    if at.len() < 3 { at.push(format!("{} values, tokens {}..={}, rows {}..={}, {:?} was {} now {}", all.len(), all[0].0, all[all.len() - 1].0, all.iter().map(|a| a.1).min().unwrap(), all.iter().map(|a| a.1).max().unwrap(), &all[..all.len().min(6)], v(&first, all[0]), v(&out, all[0]))); }
                }
            }
            bad += wrong;
            println!("{n}x{k} m {m}: {wrong} of 399 differ {at:#?}");
        }
    }
    assert_eq!(bad, 0);
}

/// The same at the lengths of long prompts, adding to what is there too, and for the product that ends in activations.
#[test]
#[ignore = "needs a card of compute capability 12.0"]
fn long_prompts_repeat_to_the_bit() {
    const M: usize = 4095;
    let mut gpu = CudaGpu::new(0).unwrap();
    if !fp4_card(&gpu) { return; }
    gpu.ensure_family("nv4").unwrap();
    let enc = gpu.begin();
    let launch = |n: &str, b: &[(&ojas_cuda::CuBuf, u64)], c: &[u32], g: [u32; 3], t: [u32; 3]| gpu.dispatch(&enc, n, b, c, g, t);
    let mut r = Rng(9);
    let mut weight = |n: usize, k: usize| {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (r.next() % 0x7f) as u8).collect();
        Nv4::new(&gpu, &codes, &scales, &vec![1e-3f32; n], 30.0, k).unwrap()
    };
    let all = [weight(5120, 17408), weight(16384, 5120), weight(5120, 6144), weight(34816, 5120)];
    // of one token's values, moved on by one from token to token
    let x: Vec<u8> = { let one: Vec<f32> = (0..17408 + M).map(|_| r.unit().powi(3) * 10.0).collect(); (0..M).flat_map(|t| one[t..t + 17408].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).collect() };
    let xb = gpu.upload_bytes(&x).unwrap();
    let room = |k: usize| (gpu.alloc_bytes(4096 * k / 2).unwrap(), gpu.alloc_bytes(4096 * k / 16).unwrap());
    let (from, to) = (room(17408), room(17408));
    let y = gpu.alloc_bytes(M * 16384 * 4).unwrap();
    let mut bad = 0;
    for (i, w) in all.iter().enumerate() {
        for m in [M, 1024, 300] {
            let room = Room { codes: &from.0, scales: &from.1 };
            // the last is given the codes another product left: any will do
            let n = [5120, 16384, 5120, 0][i];
            let len = if i == 3 { m.next_multiple_of(128) * 17408 / 2 } else { m * n * 4 };
            let (mut first, mut out, mut wrong) = (vec![0u8; len], vec![0u8; len], 0);
            for round in 0..=300 {
                if i == 3 {
                    matmul_glu(w, &all[0], &room, &Room { codes: &to.0, scales: &to.1 }, m, &launch).unwrap();
                    gpu.read_bytes(&to.0, 0, if round == 0 { &mut first } else { &mut out }).unwrap();
                } else {
                    for accum in [false, true] { matmul(w, Before::Plain((&xb, 0)), &room, ((&y, 0), n), m, accum, false, &launch).unwrap(); }
                    gpu.read_bytes(&y, 0, if round == 0 { &mut first } else { &mut out }).unwrap();
                }
                wrong += (round > 0 && first != out) as usize;
            }
            println!("weight {i}, {m} rows: {wrong} of 300 differ");
            bad += wrong;
        }
    }
    assert_eq!(bad, 0);
}
