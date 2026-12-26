//! A kernel pack is used without a compiler: a small kernel is packed for the card's architecture,
//! the compiler is then forbidden (`OJAS_NVRTC=0`), and the kernel still runs and gives the right
//! words. Run it once on each driver: `OJAS_CUDA_DRIVER=own` and without it.
//!
//! `OJAS_TEST_PACK` names a pack made earlier by this test (`OJAS_TEST_KEEP=1` keeps it): the test
//! then makes none, so a run can happen where no compiler is installed.
//! `OJAS_TEST_ARCH` names the card's architecture (default sm_86).

use ojas_cuda::{kernel_pack, CudaGpu};

/// The own driver's zeroing kernel, which it loads before any other: it must be in the pack too.
fn zeroing() -> String {
    let driver = include_str!("../src/own.rs");
    let from = driver.split_once("const FILL: &str = r#\"").unwrap().1;
    from.split_once("\"#;").unwrap().0.to_string()
}

const BLOCKS: usize = 4;
const BLOCK: usize = 64;

#[test]
#[ignore = "requires NVIDIA GPU"]
fn a_packed_kernel_runs_without_the_compiler() {
    let arch = std::env::var("OJAS_TEST_ARCH").unwrap_or_else(|_| "sm_86".into());
    let source = "extern \"C\" __global__ void packed_fill(unsigned* out) { out[blockIdx.x * blockDim.x + threadIdx.x] = 0x5eed1234u ^ (blockIdx.x * blockDim.x + threadIdx.x); }\n".to_string();
    let made = std::env::var_os("OJAS_TEST_PACK").map(std::path::PathBuf::from);
    let dir = made.clone().unwrap_or_else(|| std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pack-{}", std::process::id())));
    let sources = [("packed_fill".to_string(), source.clone()), ("zeroing".to_string(), zeroing())];
    if made.is_none() {
        kernel_pack::write(&dir, &sources, &arch).unwrap();
    }
    assert!(kernel_pack::missing(&dir, &sources, &arch).is_empty());
    // SAFETY: set before any other thread of this test process reads them.
    unsafe {
        std::env::set_var("OJAS_KERNEL_PACK", &dir);
        std::env::set_var("OJAS_NVRTC", "0");
        std::env::set_var("OJAS_KERNEL_CACHE", "0");
    }
    let g = CudaGpu::new(0).unwrap();
    let f = g.generated_pipeline(&source, "packed_fill").unwrap();
    let out = g.alloc_bytes(BLOCKS * BLOCK * 4).unwrap();
    g.dispatch_pipeline(&f, &[(&out, 0)], &[], [BLOCKS as u32, 1, 1], [BLOCK as u32, 1, 1], 0).unwrap();
    let mut bytes = vec![0u8; BLOCKS * BLOCK * 4];
    g.read_bytes(&out, 0, &mut bytes).unwrap();
    for (i, w) in bytes.chunks_exact(4).enumerate() {
        assert_eq!(u32::from_le_bytes(w.try_into().unwrap()), 0x5eed1234 ^ i as u32, "word {i}");
    }
    if made.is_none() && std::env::var_os("OJAS_TEST_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}
