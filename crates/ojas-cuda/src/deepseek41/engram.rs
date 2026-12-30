//! The Engram table on the host: hashed n-gram rows read by row from the file, never resident.
//!
//! Rows are 144-byte IQ4_NL blocks of 256 values. The hash is `ojas_arch::deepseek41::engram_rows`;
//! reads go through `expert_stream::engram::EngramReader` (O_DIRECT row reads merged per page,
//! sampled-LFU row cache on the host). The n-grams of the next positions are known from the
//! prompt or the draft tokens, so their rows are requested in the background ahead of use
//! (`prefetch`); a prefetch only warms the cache, it never changes what a lookup returns.

use anyhow::{anyhow, ensure, Result};
use ojas_arch::deepseek41::{engram_rows, EngramConfig};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use super::load::Ds41Layout;
use crate::expert_stream::engram::{EngramReader, EngramStats, RowCache};
use crate::expert_stream::io::DirectFile;

/// Bytes of one table row (IQ4_NL, 256 values).
pub const ROW_BYTES: usize = 144;
/// Values per row.
pub const ROW_VALS: usize = 256;
const T_IQ4_NL: u32 = 20;

pub struct EngramHost {
    pub cfg: EngramConfig,
    pub token_map: Vec<i64>,
    reader: Arc<Mutex<EngramReader>>,
    tx: Option<Sender<Vec<u64>>>,
    worker: Option<JoinHandle<()>>,
}

impl EngramHost {
    /// `cache_bytes`: host row cache (default 1 GiB in the runner).
    pub fn open(layout: &Ds41Layout, cache_bytes: usize) -> Result<Self> {
        let cfg = layout.cfg.engram.clone().ok_or_else(|| anyhow!("the model has no Engram layers"))?;
        let loc = layout.engram_table.as_ref().ok_or_else(|| anyhow!("no Engram table tensor"))?;
        let token_map = layout.token_map().ok_or_else(|| anyhow!("engram.token_map is missing"))?;
        ensure!(token_map.len() == cfg.token_map_len, "token map has {} entries, config says {}", token_map.len(), cfg.token_map_len);
        let path = layout.shard_paths().get(loc.part).cloned().ok_or_else(|| anyhow!("shard {} of the Engram table is not present", loc.part))?;
        let n_rows = *loc.dims.last().ok_or_else(|| anyhow!("Engram table has no dims"))?;
        let direct = match std::env::var("OJAS_DS_ENGRAM_DIRECT").ok().as_deref() {
            Some("0") => false,
            _ => true,
        };
        let file = if direct { DirectFile::open(&path)? } else { DirectFile::open_buffered(&path)? };
        let reader = Arc::new(Mutex::new(EngramReader::new(file, loc.offset, n_rows, RowCache::with_bytes(cache_bytes))?));
        let (tx, rx) = channel::<Vec<u64>>();
        let r2 = reader.clone();
        let worker = std::thread::Builder::new().name("ds41-engram-ahead".into()).spawn(move || {
            while let Ok(ids) = rx.recv() {
                // a failed read-ahead is not an error: the lookup that needs the row reads it again
                let _ = r2.lock().unwrap().fetch(&ids);
            }
        })?;
        Ok(Self { cfg, token_map, reader, tx: Some(tx), worker: Some(worker) })
    }

    /// Row ids of Engram layer number `ei` for the token at `pos` of `toks`.
    pub fn rows(&self, ei: usize, toks: &[u32], pos: usize) -> Vec<u64> {
        engram_rows(&self.cfg, ei, &self.token_map, toks, pos)
    }

    /// Dequantised rows of `n` tokens at `pos0 ..`, concatenated per token: `[n][cols * 256]` f32.
    pub fn vectors(&self, ei: usize, toks: &[u32], pos0: usize, n: usize) -> Result<Vec<f32>> {
        let cols = self.cfg.n_heads();
        let mut ids = Vec::with_capacity(n * cols);
        for t in 0..n {
            ids.extend(self.rows(ei, toks, pos0 + t));
        }
        let raw = self.reader.lock().unwrap().fetch(&ids)?;
        let f16s = ojas_formats::gguf::dequant_to_f16(&raw, T_IQ4_NL, ids.len() * ROW_VALS);
        Ok(f16s.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
    }

    /// Ask for the rows of positions `from .. to` (all Engram layers) in the background.
    pub fn prefetch(&self, toks: &[u32], from: usize, to: usize) {
        let Some(tx) = &self.tx else { return };
        let to = to.min(toks.len());
        // one request per Engram layer, earliest first: the first layer's rows are waited for at
        // once, the later layer's are read while the layers in between compute
        for ei in 0..self.cfg.layers.len() {
            let mut ids = Vec::new();
            for pos in from..to {
                ids.extend(self.rows(ei, toks, pos));
            }
            if !ids.is_empty() {
                let _ = tx.send(ids);
            }
        }
    }

    pub fn stats(&self) -> (EngramStats, f64) {
        let r = self.reader.lock().unwrap();
        (r.stats, r.cache.hit_rate())
    }

    /// Persist the hottest rows (a warm start for the next run).
    pub fn save_cache(&self, path: &std::path::Path, top: usize) -> Result<usize> {
        self.reader.lock().unwrap().cache.save(path, top)
    }

    pub fn load_cache(&self, path: &std::path::Path) -> Result<usize> {
        self.reader.lock().unwrap().cache.load(path)
    }
}

impl Drop for EngramHost {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
