//! Validates that the gemm_fat family MSL compiles and every pipeline builds on
//! this GPU — catches MSL breakage without needing a model. Run: cargo run -p
//! ojas-metal --example compile_gemm_fat
//!
//! Needs a Metal device; where the device half is not compiled it reports that and exits.

#[cfg(not(any(target_os = "macos", feature = "device")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("compile_gemm_fat compiles pipelines on a Metal device and runs only on macOS")
}

#[cfg(any(target_os = "macos", feature = "device"))]
fn main() -> anyhow::Result<()> {
    let gpu = ojas_metal::MetalGpu::new()?;
    let src = ojas_metal::kernels::gemm_fat::GEMM_FAT_KERNELS;
    let pipes = gpu.compile_all(src, |_| true)?;
    println!("gemm_fat: {} pipelines compiled + built OK", pipes.len());
    for (name, _) in &pipes { println!("  {name}"); }
    Ok(())
}
