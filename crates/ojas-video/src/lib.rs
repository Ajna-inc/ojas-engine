//! What a video decoder needs worked out on the CPU: the bitstream's parameter sets and slice
//! headers, which earlier pictures each picture refers to, the order pictures are shown in, and
//! the setup block NVIDIA's decoder engine reads. No GPU access.

#![forbid(unsafe_code)]

#[allow(dead_code)]
mod bits;
pub mod h264;
pub mod tiled;
