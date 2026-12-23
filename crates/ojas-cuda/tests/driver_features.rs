//! Small GPU checks of what both drivers must do beyond plain launches: events, dynamic shared
//! memory and pinned staging. The kernels are those of the own driver's loader tests.

use ojas_core::Device;
use ojas_cuda::{CuBuf, CudaGpu};

const SOURCE: &str = include_str!("../../ojas-gpu-rm/kernels/dyn.cu");
/// The most shared memory a block of sm_86 gives a kernel.
const MAX_SHARED: usize = 99 << 10;
const BLOCK: usize = 256;
const BLOCKS: usize = 16;

fn words(g: &CudaGpu, buf: &CuBuf) -> Vec<u32> {
    let mut raw = vec![0u8; BLOCKS * BLOCK * 4];
    g.read_bytes(buf, 0, &mut raw).unwrap();
    raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn events_time_a_launch() {
    let g = CudaGpu::new(0).unwrap();
    let f = g.pipeline(SOURCE, "dyn_only").unwrap();
    let out = g.alloc_bytes(BLOCKS * BLOCK * 4).unwrap();
    let (mut a, mut b, mut c) = (g.new_event().unwrap(), g.new_event().unwrap(), g.new_event().unwrap());
    g.record(&mut a).unwrap();
    g.dispatch_pipeline(&f, &[(&out, 0)], &[0], [BLOCKS as u32, 1, 1], [BLOCK as u32, 1, 1], 4096).unwrap();
    g.record(&mut b).unwrap();
    g.record(&mut c).unwrap();
    let (launch, nothing) = (g.elapsed_ms(&a, &b).unwrap(), g.elapsed_ms(&b, &c).unwrap());
    println!("launch {launch:.4} ms, nothing {nothing:.4} ms");
    assert!(launch > 0.0 && launch < 100.0, "launch {launch} ms");
    assert!((0.0..100.0).contains(&nothing), "nothing {nothing} ms");
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn dynamic_shared_memory() {
    let g = CudaGpu::new(0).unwrap();
    let alone = g.pipeline(SOURCE, "dyn_only").unwrap();
    let behind = g.pipeline(SOURCE, "dyn_static").unwrap();
    // 25 static words, rounded up to 16 bytes
    for bytes in [4096, 40960, MAX_SHARED - 112] {
        // the kernel's window of 256 words ends at the last word asked for
        let n = (bytes / 4 - BLOCK) as u32;
        let launch = |f, consts: &[u32]| {
            let out = g.alloc_bytes(BLOCKS * BLOCK * 4).unwrap();
            g.dispatch_pipeline(f, &[(&out, 0)], consts, [BLOCKS as u32, 1, 1], [BLOCK as u32, 1, 1], bytes as u32).unwrap();
            words(&g, &out)
        };
        let want = |i: usize| ((i + 1) % BLOCK * 3 + i / BLOCK) as u32;
        for (i, &v) in launch(&alone, &[n]).iter().enumerate() {
            assert_eq!(v, want(i), "{bytes} bytes, alone, word {i}");
        }
        let k = 7u32;
        for (i, &v) in launch(&behind, &[n, k]).iter().enumerate() {
            // the static word holds `t + k` of one of the threads t with t % 25 == k % 25
            let t = v.wrapping_sub(want(i)).wrapping_sub(k);
            assert!((t as usize) < BLOCK && t % 25 == k % 25, "{bytes} bytes, behind a static array, word {i}: {v}");
        }
        println!("{bytes} bytes of dynamic shared memory: ok");
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn pinned_staging() {
    let g = CudaGpu::new(0).unwrap();
    let mut staging = g.alloc_pinned(4096).unwrap();
    for (i, b) in staging.as_mut_slice().unwrap().iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let mut dst = g.alloc_bytes(3 * 4096).unwrap();
    g.upload_pinned_at(&staging, &mut dst, 4096).unwrap();
    g.upload_pinned_async(&staging, &mut dst).unwrap();
    g.sync().unwrap();
    let mut out = vec![0u8; 3 * 4096];
    g.read_bytes(&dst, 0, &mut out).unwrap();
    for (i, &b) in out.iter().enumerate() {
        assert_eq!(b, if i < 2 * 4096 { (i % 4096 % 251) as u8 } else { 0 }, "byte {i}");
    }
}

/// Two sources of one length at one address, as when a source is made, compiled and dropped for
/// each of several shapes: each is its own kernel.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn a_source_is_known_by_its_content() {
    let g = CudaGpu::new(0).unwrap();
    let mut source = String::new();
    let mut address = None;
    for value in [3u32, 5] {
        source.clear();
        source.push_str("extern \"C\" __global__ void fill(unsigned* out) { out[blockIdx.x * blockDim.x + threadIdx.x] = @u; }\n".replace('@', &value.to_string()).as_str());
        assert_eq!(*address.get_or_insert(source.as_ptr()), source.as_ptr(), "the buffer moved, so the test shows nothing");
        let f = g.generated_pipeline(&source, "fill").unwrap();
        let out = g.alloc_bytes(BLOCKS * BLOCK * 4).unwrap();
        g.dispatch_pipeline(&f, &[(&out, 0)], &[], [BLOCKS as u32, 1, 1], [BLOCK as u32, 1, 1], 0).unwrap();
        assert!(words(&g, &out).iter().all(|&v| v == value), "the kernel of another source ran");
    }
}
