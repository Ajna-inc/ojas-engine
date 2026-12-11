//! Large writes read back as they were written, on whichever driver is chosen.
use ojas_cuda::CudaGpu;

#[test]
#[ignore = "needs a GPU"]
fn large_writes_read_back() {
    let g = CudaGpu::new(0).unwrap();
    let total = 70 << 20;
    let mut buf = g.alloc_bytes(total).unwrap();
    let mut seed = 1u64;
    for round in 0..8 {
        for (off, len) in [(0, 1 << 20), (4096, (1 << 20) + 5), (8, 5_900_000), (1 << 20, 40 << 20), (0, total)] {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 56) as u8
                })
                .collect();
            g.write_bytes(&mut buf, off, &data).unwrap();
            let mut back = vec![0u8; len];
            g.read_bytes(&buf, off, &mut back).unwrap();
            let bad = data.iter().zip(&back).filter(|(a, b)| a != b).count();
            assert_eq!(bad, 0, "round {round}, {len} bytes at {off}");
        }
    }
}
