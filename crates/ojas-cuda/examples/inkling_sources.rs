//! Writes the CUDA C source of the kernel families Inkling uses, one file each, so that they
//! can be compiled ahead of time for a driver without NVRTC.
//!
//! usage: inkling_sources <out dir>

use anyhow::{Context, Result};

fn main() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).context("usage: inkling_sources <out dir>")?);
    std::fs::create_dir_all(&dir)?;
    for family in ["gemv", "gemm_q", "inkling2"] {
        let source = ojas_cuda::kernels::family_source(family).with_context(|| format!("no family {family}"))?;
        std::fs::write(dir.join(format!("{family}.cu")), source)?;
    }
    Ok(())
}
