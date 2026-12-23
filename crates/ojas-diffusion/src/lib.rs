//! Flow-matching generation models (video with synchronised audio).
//!
//! `ltx` holds the first model family. Every operator has a CPU reference here, written from
//! the published reference formulas, that a device kernel is checked against node by node.
#![forbid(unsafe_code)]

pub mod avi;
pub mod convrot;
pub mod flux2;
pub mod krea2;
pub mod lora;
pub mod ltx;
pub mod minimax;
pub mod mmdit;
pub mod placing;
pub mod qwen_image;
pub mod textenc;
pub mod update;
pub mod vae;
pub mod wan;
pub mod zimage;
