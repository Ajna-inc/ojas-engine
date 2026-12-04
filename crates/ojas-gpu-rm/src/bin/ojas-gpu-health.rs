//! How many channel errors RM has recorded for the GPU since the driver loaded: what to compare
//! before and after a run where the kernel log cannot be read, as in a container. Opens a
//! client, a device and an address space; no memory, no channel, nothing runs on the GPU.
//!
//! Prints `errors <n>`, or `errors unavailable` with the reason if the driver does not answer.

fn main() -> anyhow::Result<()> {
    let gpu = ojas_gpu_rm::mem::Gpu::open(0)?;
    match gpu.error_count() {
        Ok(n) => println!("errors {n}"),
        Err(e) => println!("errors unavailable ({e:#})"),
    }
    Ok(())
}
