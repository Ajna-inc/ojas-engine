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
        let has = |c: u32| if g.classes.contains(&c) { "yes" } else { "NO" };
        for (label, class) in [("compute 0xc7c0", 0xc7c0), ("GPFIFO 0xc56f", 0xc56f), ("copy 0xc7b5", 0xc7b5), ("copy 0xc6b5", 0xc6b5), ("doorbell 0xc461", 0xc461), ("doorbell 0xc361", 0xc361), ("video dec 0xc7b0", 0xc7b0)] {
            println!("  {label:<17} {}", has(class));
        }
        println!("  engine types      {}", g.engines.iter().map(|e| format!("{e:x}")).collect::<Vec<_>>().join(" "));
        for (instance, caps) in &g.decoders {
            println!("  video decoder {instance}   caps {}", caps.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" "));
        }
        println!("  {} classes: {}", g.classes.len(), g.classes.iter().map(|c| format!("{c:x}")).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}
