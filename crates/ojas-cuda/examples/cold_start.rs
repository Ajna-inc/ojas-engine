//! Seconds to get the picture models' kernels with a kernel cache that is empty.
//!
//! ```sh
//! OJAS_CACHE_DIR=$(mktemp -d) cold_start serial|parallel
//! ```

use std::time::Instant;

use anyhow::{bail, Result};
use ojas_core::KernelRuntime;
use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::CudaGpu;

fn main() -> Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let mut gpu = CudaGpu::new(0)?;
    let t = Instant::now();
    match mode.as_str() {
        "serial" => {
            for f in LtxGpu::FAMILIES {
                let one = Instant::now();
                gpu.ensure_family(f)?;
                println!("  {f}: {:.2?}", one.elapsed());
            }
        }
        "parallel" => gpu.ensure_families(&LtxGpu::FAMILIES)?,
        _ => bail!("cold_start serial|parallel"),
    }
    println!("{mode}: {} families in {:.2?}", LtxGpu::FAMILIES.len(), t.elapsed());
    Ok(())
}
