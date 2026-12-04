//! Prints what each NVIDIA GPU is, read through the kernel module's Resource Manager without
//! CUDA. Read-only: no GPU memory, no channel, nothing runs on the GPU.

fn main() -> anyhow::Result<()> {
    for g in ojas_gpu_rm::probe()? {
        println!("{} ({})", g.name, g.arch());
        println!("  driver            {}", g.driver);
        println!("  uuid              {}", g.uuid);
        println!("  pci               {}  /dev/nvidia{}", g.pci, g.minor);
        println!("  warps per SM      {}", g.max_warps_per_sm);
        println!("  SMs per TPC       {}", g.sm_per_tpc);
        println!("  TPC count (raw)   {}", g.shader_pipe_sub_count);
        println!("  VRAM              {} MiB, {} MiB free", g.vram_kb / 1024, g.vram_free_kb / 1024);
        println!("  L2                {} KiB", g.l2_bytes / 1024);
        println!("  SM version        {:#x}", g.sm_version);
        match ojas_gpu_rm::arch::Classes::select(&g.classes, None) {
            Ok(c) => println!("  driven as         {:?}: GPFIFO {:#x}, doorbell {:#x}, compute {:#x}, copy {:#x}, video {}{}", c.generation, c.gpfifo, c.usermode, c.compute, c.copy,
                              c.video.map_or("none".into(), |v| format!("{v:#x}")),
                              if g.sm_version == c.generation.sm_version() { "" } else { " (BUT the SM version is not the one expected)" }),
            Err(e) => println!("  driven as         nothing: {e}"),
        }
        println!("  engine types      {}", g.engines.iter().map(|e| format!("{e:x}")).collect::<Vec<_>>().join(" "));
        for (instance, caps) in &g.decoders {
            println!("  video decoder {instance}   caps {}", caps.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" "));
        }
        println!("  {} classes: {}", g.classes.len(), g.classes.iter().map(|c| format!("{c:x}")).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}
