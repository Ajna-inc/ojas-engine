//! Overlapped launches give the bits of ordinary ones: a recorded chain in which every launch reads
//! all the one before it wrote, some blocks have no work and some finish late, run many times.
//! `cargo test --release -p ojas-cuda --test overlap -- --ignored --nocapture`

use ojas_core::Device;
use ojas_cuda::CudaGpu;

const N: usize = 1 << 20;
const LINKS: usize = 64;

// y[i] = f(x[i], x[a word far away], w[i]); w is constant and read before the wait. The blocks
// past the end have no work; every eighth block is slow, so the next launch is there early.
const SOURCE: &str = r#"
extern "C" __global__ void link(const unsigned* x_, const unsigned* w, unsigned* y, unsigned n, unsigned k) {
    LET_NEXT_START();
    const unsigned* x = x_;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned c = i < n ? __ldg(w + i) : 0u;
    WAIT_FOR_LAST();
    AFTER_WAIT(x);
    if (i >= n) return;
    unsigned v = __ldg(x + i) * 2654435761u + __ldg(x + ((i * 40503u + k * 7919u) & (n - 1)));
    const int turns = (blockIdx.x & 7) == (k & 7) ? 400 : 4;
    for (int t = 0; t < turns; t++) v = (v ^ (v >> 13)) * 1540483477u + c;
    y[i] = v;
}"#;

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn a_chain_of_overlapped_launches_gives_the_same_bits() {
    let g = CudaGpu::new(0).unwrap();
    let f = g.pipeline(&format!("{}{SOURCE}", ojas_cuda::kernels::OVERLAP), "link").unwrap();
    let w = g.upload(&(0..N as u32).map(|i| f32::from_bits(i.wrapping_mul(0x9e37_79b9) >> 4)).collect::<Vec<f32>>());
    let bufs = [g.alloc_bytes(4 * N).unwrap(), g.alloc_bytes(4 * N).unwrap()];
    let blocks = (N / 256 + 300) as u32;
    let record = |overlapped: bool| {
        let mut made = 0;
        let rec = g.capture(&mut |_| {
            for k in 0..LINKS {
                if overlapped && g.overlap_next()? { made += 1; }
                g.dispatch_pipeline(&f, &[(&bufs[k & 1], 0), (&w, 0), (&bufs[1 - (k & 1)], 0)], &[N as u32, k as u32], [blocks, 1, 1], [256, 1, 1], 0)?;
            }
            Ok(())
        }).unwrap().expect("a graph");
        (rec, made)
    };
    let run = |rec: &ojas_cuda::Recorded| {
        g.zero_bytes(&bufs[0], 0, 4 * N).unwrap();
        g.zero_bytes(&bufs[1], 0, 4 * N).unwrap();
        g.replay(rec).unwrap();
        let mut out = vec![0u8; 8 * N];
        let (a, b) = out.split_at_mut(4 * N);
        g.read_bytes(&bufs[0], 0, a).unwrap();
        g.read_bytes(&bufs[1], 0, b).unwrap();
        out
    };
    let ((plain, _), (over, made)) = (record(false), record(true));
    println!("{made} of {LINKS} launches overlap");
    let want = run(&plain);
    assert!(want.iter().any(|&b| b != 0), "the chain wrote nothing");
    for turn in 0..200 {
        assert!(run(&over) == want, "run {turn} differs");
    }
}
