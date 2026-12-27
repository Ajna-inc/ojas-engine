//! Times the integer products on this machine: `igemm_bench [threads]`.
use ojas_cpu::igemm::*;
use std::time::Instant;

fn main() {
    let rnd = |n: usize, s: u64| -> Vec<f32> {
        let mut x = s;
        (0..n).map(|_| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((x >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0 }).collect()
    };
    println!("isa {:?}, {} threads", isa(), threads());
    for (name, bits, m, n, k) in [
        ("enc fc1 8-bit", Bits::B8, 1500, 5120, 1280), ("enc qkv 8-bit", Bits::B8, 1500, 1280, 1280), ("enc fc2 8-bit", Bits::B8, 1500, 1280, 5120),
        ("llm down 4-bit m=1", Bits::B4, 1, 3072, 8192), ("llm gate 4-bit m=1", Bits::B4, 1, 8192, 3072), ("llm gate 8-bit m=1", Bits::B8, 1, 8192, 3072),
        ("llm gate 4-bit m=64", Bits::B4, 64, 8192, 3072), ("llm head 8-bit m=1", Bits::B8, 1, 29000, 3072),
    ] {
        let w = rnd(n * k, 1);
        let qm = match bits { Bits::B8 => QMat::q8_from_f32(&w, n, k, 0), Bits::B4 => QMat::q4_from_f32(&w, n, k) };
        let x = rnd(m * k, 2);
        let mut act = QAct::new();
        let mut out = vec![0f32; m * n];
        let mut times = vec![];
        for _ in 0..21 {
            let t = Instant::now();
            act.quantise(&x, m, k, k);
            gemm(&qm, &act, &mut out, n, Epilogue::default());
            times.push(t.elapsed().as_secs_f64());
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let t = times[times.len() / 2];
        println!("{name:22} {m}x{n}x{k}: {:.3} ms, {:.0} GOPS, {:.1} GB/s of weights", t * 1e3, 2.0 * (m * n * k) as f64 / t / 1e9, qm.bytes() as f64 / t / 1e9);
    }
}
