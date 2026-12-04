//! What a video decoder needs worked out on the CPU: the bitstream's parameter sets and slice
//! headers, which earlier pictures each picture refers to, the order pictures are shown in, and
//! the setup block NVIDIA's decoder engine reads. No GPU access.

#![forbid(unsafe_code)]

#[allow(dead_code)]
mod bits;

/// The borrowed parsers can still panic on a damaged stream; a caller gets an error instead.
/// The decoder that returned it is not to be used again.
fn guarded<T>(work: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| anyhow::bail!("the stream is damaged: parsing it failed"))
}
pub mod h264;
pub mod h265;
pub mod picture;
pub mod tiled;
