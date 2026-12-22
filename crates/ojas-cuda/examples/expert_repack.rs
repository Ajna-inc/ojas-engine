//! Repack stacked expert tensors of a GGUF into an OJEX blob file.
//!
//! `expert_repack <first shard .gguf> <out.ojex> --layers 3,9 [--experts N] [--verify]`
//! `--experts N` repacks only the first N experts of each layer (a slice, for a quick check).
//! Reads one layer at a time. Never reads other tensors (so never the big embedding table).
use anyhow::{anyhow, Result};
use ojas_cuda::expert_stream::blob::{repack, ExpertSource, OjexFile};
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 4 || a[2] != "--layers" { eprintln!("usage: expert_repack <shard1.gguf> <out.ojex> --layers 3,9 [--experts N] [--verify]"); std::process::exit(2); }
    let layers: Vec<u32> = a[3].split(',').map(|x| x.parse().map_err(|e| anyhow!("layer list: {e}"))).collect::<Result<_>>()?;
    let g = ojas_formats::gguf::Gguf::open(&a[0])?;
    let limit = a.iter().position(|x| x == "--experts").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok());
    let src = ExpertSource::from_gguf(&g, &layers, limit)?;
    let t = std::time::Instant::now();
    let h = repack(&src, Path::new(&a[1]))?;
    let bytes: u64 = h.entries.iter().map(|e| e.used).sum();
    println!("repacked {} layers x {} experts, {:.1} MB of weights in {:.1}s", h.layers.len(), h.n_experts, bytes as f64 / 1e6, t.elapsed().as_secs_f64());
    for (i, l) in h.layers.iter().enumerate() {
        println!("  layer {}: fmt {:?} part_bytes {:?} blob_len {}", l.src_layer, l.fmt, l.part_bytes, h.layer_blob_len(i));
    }
    if a.iter().any(|x| x == "--verify") {
        let f = OjexFile::open(Path::new(&a[1]))?;
        println!("crc ok on {} blobs", f.verify_all()?);
        println!("byte-for-byte equal to the source on {} blobs", f.verify_against(&src)?);
    }
    Ok(())
}
