//! Streaming expert engine pieces: repacked blobs, simulator, VRAM arena index, I/O pool, pinned
//! RAM tier with headroom guard, Engram row cache and the routing-trace format.
//! The older fixed-slot `expert_cache` stays as the simple reference.
pub mod blob;
pub mod calib;
pub mod engram;
pub mod io;
pub mod ram;
pub mod sim;
pub mod vram;
