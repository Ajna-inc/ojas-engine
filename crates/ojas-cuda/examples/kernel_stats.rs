//! Compiles one CUDA kernel family offline and keeps the binary: `kernel_stats FAMILY OUT.cubin
//! [arch [NAME=VALUE;..]]`, the
//! last being defines put before the source. `cuobjdump -sass` and `cuobjdump -elf` then give the instructions and registers.
//! NVRTC only: no GPU is opened.
fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    let a: Vec<String> = std::env::args().collect();
    let src = ojas_cuda::kernels::family_source(a.get(1).context("a family")?).context("no such family")?;
    let defs: String = a.get(4).map_or("", |s| s).split(';').filter_map(|d| d.split_once('=')).map(|(k, v)| format!("#define {k} {v}\n")).collect();
    let src = &format!("{defs}{src}");
    let inc = vec![format!("{}/include", std::env::var("CUDA_PATH").context("CUDA_PATH")?)];
    let b = ojas_cuda::compile_cubin(src, a.get(3).map_or("sm_86", |s| s), &inc)?;
    std::fs::write(a.get(2).context("an output path")?, b)?;
    Ok(())
}
