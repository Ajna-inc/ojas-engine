//! A native server for the ComfyUI HTTP and WebSocket protocol that runs workflows on the Ojas
//! engine. The unmodified ComfyUI frontend (a separate, GPL-3.0 bundle) is served as static files.
//! No ComfyUI code is used here: the protocol and node semantics come from its public
//! documentation and observed behaviour.

/// The product name. A placeholder until the app is named; everything the user sees reads it from here.
pub const APP_NAME: &str = "Ojas Studio";

pub mod engine;
pub mod exec;
pub mod families;
pub mod guidance;
pub mod nodes;
pub mod nodes_ext;
pub mod nodes_av;
pub mod nodes_extra;
pub mod nodes_glue;
pub mod nodes_image;
pub mod nodes_logic;
pub mod nodes_model;
pub mod nodes_video;
pub mod preview;
pub mod qwenvl;
pub mod resample;
pub mod rng;
pub mod sampler;
pub mod sampling;
pub mod sched;
pub mod server;
pub mod testing;
pub mod value;
pub mod video;

use std::sync::atomic::{AtomicU64, Ordering};

pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// A unique id shaped like a version-4 UUID (unique, not secret).
pub fn new_id() -> String {
    use sha2::{Digest, Sha256};
    use std::hash::{BuildHasher, Hasher};
    static N: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(now_ms());
    h.write_u64(N.fetch_add(1, Ordering::Relaxed));
    h.write_u32(std::process::id());
    let d = Sha256::digest(h.finish().to_le_bytes());
    let x: String = d.iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-4{}-a{}-{}", &x[0..8], &x[8..12], &x[13..16], &x[17..20], &x[20..32])
}
