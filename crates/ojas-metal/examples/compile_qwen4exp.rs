//! Validates that the qwen4exp hyper-connection kernel family compiles and every
//! pipeline builds on this GPU. Run: cargo run -p ojas-metal --example compile_qwen4exp

#[cfg(not(any(target_os = "macos", feature = "device")))]
fn main() {
    eprintln!("compile_qwen4exp needs a Metal device and runs only on macOS");
    std::process::exit(2);
}

#[cfg(any(target_os = "macos", feature = "device"))]
fn main() -> anyhow::Result<()> {
    let gpu = ojas_metal::MetalGpu::new()?;
    let src = ojas_metal::kernels::family_source("qwen4exp").expect("qwen4exp family exists");
    let pipes = gpu.compile_all(src, |_| true)?;
    println!("qwen4exp: {} pipelines compiled + built OK", pipes.len());
    for (name, _) in &pipes { println!("  {name}"); }
    Ok(())
}
