//! Opens a channel to the video decoder and has it release its semaphore, `rounds` times,
//! decoding nothing: the smallest proof that work reaches the engine.
//!
//! usage: ojas-gpu-video <rounds>

use anyhow::{ensure, Context, Result};
use ojas_gpu_rm::{channel::VideoChannel, mem::Gpu};

fn main() -> Result<()> {
    let rounds: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).context("usage: ojas-gpu-video <rounds>")?;
    ensure!((1..=100_000).contains(&rounds), "1 to 100000 rounds");
    let gpu = Gpu::open(0)?;
    let t = std::time::Instant::now();
    let mut video = VideoChannel::new(&gpu)?;
    println!("video channel up in {:.1} ms: the decoder class is bound and its semaphore came back", t.elapsed().as_secs_f64() * 1e3);
    let mut times = Vec::with_capacity(rounds);
    for round in 0..rounds {
        let t = std::time::Instant::now();
        video.ping().with_context(|| format!("round {round}"))?;
        times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    if let Some(e) = video.error() {
        anyhow::bail!("the channel reported: {e}");
    }
    println!("{rounds} semaphore releases, median {:.2} us", times[rounds / 2]);
    Ok(())
}
