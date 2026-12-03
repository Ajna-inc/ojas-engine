//! ojas-models — model architectures on the Metal device.
//!
//! Runs on macOS and type-checks on other Unix targets (see `Cargo.toml`). On Windows the
//! crate is empty: the `metal` crate it is written against does not compile there.
#![cfg(unix)]
#![allow(unexpected_cfgs)] // objc msg_send! expands cfg(cargo-clippy)
pub mod bench;
pub mod decoder;
pub mod decision_backend;
pub mod session;
pub mod weights;
