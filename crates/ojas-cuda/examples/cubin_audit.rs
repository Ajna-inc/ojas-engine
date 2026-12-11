//! Compiles every CUDA kernel family, and a convolution of each specialised form, with NVRTC to
//! binaries for one architecture and reads them with the own driver's loader. NVRTC only: no GPU
//! is opened. `sm_86`, which is run on hardware, is compiled beside it, and what must not
//! depend on the architecture is compared: the kernels, their arguments, static shared memory.
//!
//! usage: cubin_audit [arch, default sm_120] [directory to keep the binaries in]

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use ojas_core::conv::{ConvGeom, Storage};
    use ojas_cuda::conv::{specialized_source, ConvVariant};
    use ojas_gpu_rm::cubin::Cubin;

    let arch = std::env::args().nth(1).unwrap_or_else(|| "sm_120".into());
    let keep = std::env::args().nth(2).map(std::path::PathBuf::from);
    let include = vec![format!("{}/include", std::env::var("CUDA_PATH").context("CUDA_PATH")?)];
    if let Some(dir) = &keep {
        std::fs::create_dir_all(dir)?;
    }

    let mut sources: Vec<(String, String)> = ojas_cuda::kernels::families().map(|(f, s)| (f.to_string(), s.to_string())).collect();
    sources.sort();
    let geom = ConvGeom::square(32, 40, 40, 64, 3, 1, 1);
    let input = Storage { c: 32, cs: 32, h: 40, w: 40, pad: 1, spare: geom.spare_cols().max(1) };
    let output = Storage { c: 64, cs: 64, h: 40, w: 40, pad: 1, spare: 1 };
    for (tag, variant) in [("conv_direct", ConvVariant::DirectFused), ("conv_igemm128", ConvVariant::GemmFused(128)), ("conv_igemm64", ConvVariant::GemmFused(64))] {
        sources.push((tag.to_string(), specialized_source(&geom, &input, &output, variant, 1, true).0));
    }

    let (mut loaded, mut failed, mut kernels) = (0, Vec::new(), 0);
    for (name, source) in &sources {
        let read = |arch: &str| -> anyhow::Result<(Vec<u8>, Cubin)> {
            let binary = ojas_cuda::compile_cubin(source, arch, &include).context("compiling")?;
            let cubin = Cubin::parse(&binary).context("loading")?;
            Ok((binary, cubin))
        };
        match read(&arch) {
            Err(e) => {
                let text = format!("{e:#}");
                println!("FAIL {name:14} {}", text.lines().take(8).collect::<Vec<_>>().join(" | "));
                failed.push(name.clone());
            }
            Ok((binary, cubin)) => {
                if let Some(dir) = &keep {
                    std::fs::write(dir.join(format!("{name}.cubin")), &binary)?;
                }
                loaded += 1;
                kernels += cubin.kernels.len();
                let most = |f: fn(&ojas_gpu_rm::cubin::Kernel) -> usize| cubin.kernels.values().map(f).max().unwrap_or(0);
                println!("ok   {name:14} {:4} kernels, registers {:3}, shared {:6}, stack {:5}, {} pointers",
                         cubin.kernels.len(), most(|k| k.registers as usize), most(|k| k.shared), most(|k| k.stack as usize), cubin.pointers.len());
                let (_, base) = read("sm_86").with_context(|| format!("{name} for sm_86"))?;
                if cubin.kernels.keys().ne(base.kernels.keys()) {
                    println!("     differs from sm_86: not the same kernels");
                }
                for (k, new) in &cubin.kernels {
                    let Some(old) = base.kernels.get(k) else { continue };
                    let sizes = |k: &ojas_gpu_rm::cubin::Kernel| k.params.iter().map(|p| (p.offset, p.size)).collect::<Vec<_>>();
                    if sizes(new) != sizes(old) || new.shared != old.shared {
                        println!("     {k} differs from sm_86: arguments {:?} / {:?}, shared {} / {}", sizes(new), sizes(old), new.shared, old.shared);
                    }
                    // 64 Ki registers an SM, handed out 256 at a time per warp, warps four at a time
                    let threads = |regs: u32| (65536 / (regs.max(1) * 32).next_multiple_of(256) / 4 * 4 * 32).min(1024);
                    if threads(new.registers) < threads(old.registers) {
                        println!("     {k}: {} registers ({} on sm_86), so a block holds at most {} threads (was {})", new.registers, old.registers, threads(new.registers), threads(old.registers));
                    }
                    let largest = if arch == "sm_86" || arch == "sm_120" { ojas_gpu_rm::compute::MAX_SHARED } else { usize::MAX };
                    if new.shared > largest || new.registers > 255 {
                        println!("     {k}: {} bytes of shared memory, {} registers: beyond a block's limits", new.shared, new.registers);
                    }
                }
            }
        }
    }
    println!("{arch}: {loaded} of {} sources load, {kernels} kernels; failed: {failed:?}", sources.len());
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("the own driver's loader is built on Linux only");
}
