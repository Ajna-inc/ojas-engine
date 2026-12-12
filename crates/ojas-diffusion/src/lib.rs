//! Flow-matching generation models (video with synchronised audio).
//!
//! `ltx` holds the first model family. Every operator has a CPU reference here, written from
//! the published reference formulas, that a device kernel is checked against node by node.
#![forbid(unsafe_code)]

pub mod avi;
pub mod ltx;
pub mod textenc;
pub mod zimage;
pub mod vae;
