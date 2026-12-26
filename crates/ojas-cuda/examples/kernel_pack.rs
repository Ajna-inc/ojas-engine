//! Fills a kernel pack: the kernels Ojas's own driver needs for the language, picture and video models,
//! compiled for one architecture, to ship beside the library so that a run needs no CUDA toolkit
//! (`OJAS_KERNEL_PACK`). `ojas_cuda::kernel_pack` says what is in it and what is not.
//!
//! ```sh
//! CUDA_PATH=/usr/local/cuda-12.8 LD_LIBRARY_PATH=$CUDA_PATH/lib64 \
//!   cargo run --release -p ojas-cuda --example kernel_pack -- <dir> [--arch sm_86,sm_89] [--check]
//! ```
//!
//! Kernels that need a newer card than `arch` (the NVFP4 ones, sm_120) are left out of its part of the pack.
//! `--arch` takes one architecture or several, separated by commas; the pack holds a kernel for each,
//! and a run uses the one that matches its card.
//!
//! Needs NVRTC for kernels not in the cache, and no card. `--check` compiles nothing: it fails if the pack lacks a kernel
//! of this build. A kernel whose source has changed since is not found in an older pack.

use anyhow::{bail, ensure, Context, Result};
use ojas_cuda::kernel_pack;

/// The driver's zeroing kernel, which is private to it.
fn zeroing() -> Result<String> {
    let driver = include_str!("../src/own.rs");
    let from = driver.split_once("const FILL: &str = r#\"").context("own.rs has no FILL")?.1;
    Ok(from.split_once("\"#;").context("the end of FILL")?.0.to_string())
}

fn main() -> Result<()> {
    let (mut dir, mut arches, mut check) = (None, "sm_86".to_string(), false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--arch" => arches = args.next().context("--arch sm_86")?,
            "--check" => check = true,
            _ if dir.is_none() && !arg.starts_with('-') => dir = Some(std::path::PathBuf::from(arg)),
            _ => bail!("kernel_pack <dir> [--arch sm_86,sm_89] [--check]"),
        }
    }
    let dir = dir.context("kernel_pack <dir> [--arch sm_86,sm_89] [--check]")?;
    let mut sources = kernel_pack::sources();
    sources.push(("the driver's zeroing kernel".into(), zeroing()?));
    for arch in arches.split(',').filter(|a| !a.is_empty()) {
        let wanted: Vec<_> = sources.iter().filter(|(name, _)| kernel_pack::suits(name, arch)).cloned().collect();
        if !check {
            kernel_pack::write(&dir, &wanted, arch)?;
        }
        let missing = kernel_pack::missing(&dir, &wanted, arch);
        ensure!(missing.is_empty(), "{} lacks {} of {} kernels for {arch}: {}", dir.display(), missing.len(), wanted.len(), missing.join(", "));
    }
    let bytes: u64 = std::fs::read_dir(&dir)?.filter_map(|e| Some(e.ok()?.metadata().ok()?.len())).sum();
    println!("{}: {} sources for {arches}, {:.1} MB", dir.display(), sources.len(), bytes as f64 / 1e6);
    Ok(())
}
