//! ojas-cpu — the pure-CPU inference tier and the conformance oracle for all
//! GPU backends; correctness over speed. Most models implement
//! [`ojas_core::Model`];
//! the encoders and encoder-decoders ([`CpuWhisper`], [`CpuSeq2Seq`], [`CpuVit`]) are plain structs with inherent methods.

pub mod cpu_cnn;
pub mod cpu_ds41_attn;
pub mod cpu_deepseek;
pub mod cpu_dflash;
pub mod cpu_glm;
pub mod cpu_inkling;
mod cpu_qdot;
pub mod cpu_math;
pub mod cpu_moe;
pub mod cpu_qwen;
pub mod cpu_seq2seq;
pub mod cpu_encoder;
pub mod cpu_ssm;
pub mod cpu_tts;
pub mod mimi;
pub mod miocodec;
pub mod snac;
pub mod cpu_vit;
pub mod cpu_whisper;
pub mod fastops;
pub mod igemm;
pub mod seq2seq_beam;
pub mod tts_g2p;
pub mod tts_lm;
pub mod tts_simd;
pub mod vit_preprocess;
pub mod whisper_decode;

pub use cpu_deepseek::CpuDeepseek;
pub use cpu_dflash::CpuDflash;
pub use cpu_glm::CpuGlm;
pub use cpu_inkling::CpuInkling;
pub use cpu_qwen::CpuQwen;
pub use cpu_seq2seq::CpuSeq2Seq;
pub use cpu_ssm::{CpuSsm, CpuSsmOpts};
pub use cpu_vit::CpuVit;
pub use cpu_whisper::CpuWhisper;
pub use vit_preprocess::VitPreproc;
