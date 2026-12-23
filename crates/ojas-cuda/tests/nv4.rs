//! The NVFP4 matmuls against sums on the CPU. Needs a card of compute capability 12.0:
//! `cargo test --release -p ojas-cuda --test nv4 -- --ignored --nocapture`
use ojas_cuda::nv4::{matmul, Before, Nv4, Room};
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
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (self.0 >> 33) as u32 }
    fn unit(&mut self) -> f32 { self.next() as f32 / 2f32.powi(31) * 2.0 - 1.0 }
}

#[test]
#[ignore = "needs a card of compute capability 12.0"]
fn sums_match_the_cpu() {
    let mut gpu = CudaGpu::new(0).unwrap();
    gpu.ensure_family("nv4").unwrap();
    let enc = gpu.begin();
    let launch = |n: &str, b: &[(&ojas_cuda::CuBuf, u64)], c: &[u32], g: [u32; 3], t: [u32; 3]| gpu.dispatch(&enc, n, b, c, g, t);
    let mut r = Rng(1);
    for (n, k, input) in [(200usize, 512usize, 30.0f32), (96, 5120, 53.5), (130, 6144, 3.0), (64, 17408, 124.3)] {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (r.next() % 0x7f) as u8).collect();
        let rows: Vec<f32> = (0..n).map(|_| 1e-3 * (1.5 + r.unit())).collect();
        let w: Vec<f32> = (0..n * k).map(|i| code(codes[i / 2] >> (4 * (i % 2))) * e4m3(scales[i / 16]) * rows[i / k]).collect();
        let nv = Nv4::new(&gpu, &codes, &scales, &rows, input, k).unwrap();
        let most = 150usize;
        let x: Vec<f32> = (0..most * k).map(|i| r.unit().powi(3) * 10.0 * if i / 16 % 7 == 0 { 0.01 } else { 1.0 }).collect();
        let rounded: Vec<f32> = x.chunks(16).flat_map(|c| {
            let mx = c.iter().fold(0f32, |a, v| a.max(v.abs()));
            let s = e4m3(to_e4m3(mx * input / 6.0).max(1)) / input;
            c.iter().map(move |v| to_code(v / s) * s).collect::<Vec<_>>()
        }).collect();
        let half: Vec<f32> = x.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let xb = gpu.upload_bytes(&bytes(&x)).unwrap();
        let (hi, meta) = (gpu.alloc_bytes(256 * k).unwrap(), gpu.alloc_bytes(256 * k / 4).unwrap());
        let room = Room { codes: &hi, scales: &meta };
        let ldy = n + 8;
        let mut first: Vec<u8> = Vec::new();
        for m in [1usize, 2, 7, 8, 9, 16, 17, 64, 128, 129, 150] {
            for accum in [false, true] {
                let y = gpu.upload_bytes(&bytes(&vec![0.25f32; most * ldy])).unwrap();
                matmul(&nv, Before::Plain((&xb, 0)), &room, ((&y, 0), ldy), m, accum, &launch).unwrap();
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
                println!("{n}x{k} m {m} accum {accum}: worst error {worst:.2e} of the summed magnitudes");
                assert!(worst < 2e-6, "{n}x{k} m {m}");
            }
        }
    }
}
