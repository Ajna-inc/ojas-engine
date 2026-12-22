//! `deepseek41` on CUDA.
//!
//! Only the loader lives here so far: it reads the headers of the split GGUF, validates
//! every tensor against the config and records where each stacked expert tensor sits, without
//! reading or uploading any weight data. The execution side builds on [`load::Ds41Layout`].

pub mod load;

pub use load::{convert_bf16, Bf16Weights, Ds41Layout, ExpertTensor, TensorLoc};
