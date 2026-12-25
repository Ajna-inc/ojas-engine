//! `q35_attn_mma_256`, a chunk's attention on the tensor cores, against an f64 reference and
//! beside the f32 kernel it replaces for long chunks.
//! GPU-only: `cargo test --release -p ojas-cuda --test qwen35_attn -- --ignored --nocapture`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::{CuBuf, CudaGpu};

const HD: usize = 256;

#[test]
#[ignore = "needs a CUDA device"]
fn chunk_attention_matches_f64() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("qwen35").unwrap();
    let mut s = 12345u32;
    let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 22) as f32) - 1.0 };
    for (m, base, nh, nkv) in [(32usize, 0usize, 6usize, 2usize), (40, 0, 2, 2), (77, 53, 6, 2), (33, 300, 3, 1)] {
        let (total, kvd, qd, scale) = (base + m, nkv * HD, nh * HD, 1.0 / (HD as f32).sqrt());
        let q: Vec<f32> = (0..m * qd).map(|_| 6.0 * r()).collect();
        let mut half = |n: usize, a: f32| -> Vec<half::f16> { (0..n).map(|_| half::f16::from_f32(a * r())).collect() };
        let (k, v) = (half((total + 3) * kvd, 3.0), half((total + 3) * kvd, 2.0));
        let bytes = |x: &[half::f16]| x.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect::<Vec<u8>>();
        let (dq, dk, dv) = (g.upload(&q), g.upload_bytes(&bytes(&k)).unwrap(), g.upload_bytes(&bytes(&v)).unwrap());
        let ctl = g.upload(&[base as u32, total as u32, 0, 0].map(f32::from_bits));
        let (a, b, none) = (g.upload(&vec![0f32; m * qd]), g.upload(&vec![0f32; m * qd]), g.upload(&[0f32; 4]));
        let run = |n: &str, bufs: &[(&CuBuf, u64)], c: &[u32], gr: [u32; 3], bl: u32| {
            let enc = g.begin(); g.dispatch(&enc, n, bufs, c, gr, [bl, 1, 1]).unwrap(); g.submit(enc).unwrap();
        };
        let (mu, grp) = (m as u32, (nh / nkv) as u32);
        run("q35_attn_mma_256", &[(&dq, 0), (&dk, 0), (&dv, 0), (&a, 0), (&ctl, 0)], &[kvd as u32, mu, grp, nh as u32, scale.to_bits()],
            [mu.div_ceil(32), nh as u32, 1], 64);
        run("q35_attn_256_h", &[(&dq, 0), (&dk, 0), (&dv, 0), (&b, 0), (&none, 0), (&none, 0), (&ctl, 0)],
            &[kvd as u32, mu, grp, nh as u32, total as u32, 1, scale.to_bits()], [mu.div_ceil(32 / grp), nkv as u32, 1], 128);
        let (mut oa, mut ob) = (vec![0f32; m * qd], vec![0f32; m * qd]);
        g.read(&a, &mut oa); g.read(&b, &mut ob);
        let (mut ea, mut ef, mut eb) = (0f64, 0f64, 0f64);
        for i in 0..m {
            for h in 0..nh {
                let kv = h / (nh / nkv) * HD;
                let qr: Vec<f64> = q[i * qd + h * HD..][..HD].iter().map(|x| *x as f64).collect();
                let qh: Vec<f64> = q[i * qd + h * HD..][..HD].iter().map(|x| half::f16::from_f32(*x).to_f64()).collect();
                let attend = |q: &[f64]| -> Vec<f64> {
                    let sc: Vec<f64> = (0..base + i + 1).map(|t| k[t * kvd + kv..][..HD].iter().zip(q).map(|(k, q)| k.to_f64() * q).sum::<f64>() * scale as f64).collect();
                    let mx = sc.iter().fold(f64::MIN, |a, b| a.max(*b));
                    let z: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
                    (0..HD).map(|c| sc.iter().enumerate().map(|(t, x)| (x - mx).exp() * v[t * kvd + kv + c].to_f64()).sum::<f64>() / z).collect()
                };
                let (exact, rounded) = (attend(&qr), attend(&qh));
                for c in 0..HD {
                    let (o, p) = (oa[i * qd + h * HD + c] as f64, ob[i * qd + h * HD + c] as f64);
                    ea = ea.max((o - rounded[c]).abs());
                    ef = ef.max((o - exact[c]).abs());
                    eb = eb.max((p - exact[c]).abs());
                }
            }
        }
        println!("{m} rows after {base}, {nh}/{nkv} heads, values up to 2: largest error {ea:.1e} on the tensor cores against queries rounded to f16, {ef:.1e} against exact ones; {eb:.1e} in f32");
        // what is left once the queries are rounded: half a unit of f16, 2^-11, in probabilities
        // that sum to one, times values up to 2
        assert!(ea < 1e-3, "error {ea}");
    }
}
