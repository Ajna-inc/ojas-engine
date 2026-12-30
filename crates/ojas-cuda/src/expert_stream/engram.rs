//! Row cache and elevator reader for a huge table of fixed-size rows read at random (the Engram
//! table: 144-byte IQ4_NL rows, 110 GB, a few dozen reads per token).
//!
//! Rows are validated against the table size before any read (as `PleTable::copy_rows` does), a
//! batch is deduplicated and read in ascending file order with 4 KiB-aligned reads, and rows
//! already cached are not read at all. The cache evicts by sampled least-frequently-used (like
//! Redis): 8 random resident rows, the lowest `(freq, last)` goes. It persists its hottest rows.
use super::io::{DirectFile, IO_ALIGN};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

pub const ROW_BYTES: usize = 144;

pub struct RowCache {
    cap: usize,
    map: HashMap<u64, usize>,
    rows: Vec<u64>,
    freq: Vec<u32>,
    last: Vec<u64>,
    store: Vec<u8>,
    tick: u64,
    rng: u64,
    pub hits: u64,
    pub misses: u64,
}

impl RowCache {
    pub fn new(cap_rows: usize) -> Self {
        Self { cap: cap_rows, map: HashMap::new(), rows: Vec::new(), freq: Vec::new(), last: Vec::new(), store: Vec::new(), tick: 0, rng: 0x9E37_79B9_7F4A_7C15, hits: 0, misses: 0 }
    }
    /// Capacity for a byte budget (2 GiB gives about 14.9 M rows; the map overhead is on top).
    pub fn with_bytes(bytes: usize) -> Self { Self::new(bytes / ROW_BYTES) }
    pub fn len(&self) -> usize { self.rows.len() }
    pub fn is_empty(&self) -> bool { self.rows.is_empty() }
    pub fn capacity(&self) -> usize { self.cap }
    pub fn hit_rate(&self) -> f64 { self.hits as f64 / (self.hits + self.misses).max(1) as f64 }

    fn rnd(&mut self) -> u64 { self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17; self.rng }

    pub fn get(&mut self, row: u64) -> Option<&[u8]> {
        match self.map.get(&row).copied() {
            Some(s) => {
                self.tick += 1;
                self.hits += 1;
                self.freq[s] = self.freq[s].saturating_add(1);
                self.last[s] = self.tick;
                Some(&self.store[s * ROW_BYTES..(s + 1) * ROW_BYTES])
            }
            None => { self.misses += 1; None }
        }
    }

    pub fn insert(&mut self, row: u64, bytes: &[u8]) {
        assert_eq!(bytes.len(), ROW_BYTES);
        if self.cap == 0 { return; }
        self.tick += 1;
        if let Some(&s) = self.map.get(&row) { self.store[s * ROW_BYTES..(s + 1) * ROW_BYTES].copy_from_slice(bytes); return; }
        let slot = if self.rows.len() < self.cap {
            self.rows.push(row);
            self.freq.push(1);
            self.last.push(self.tick);
            self.store.extend_from_slice(bytes);
            self.rows.len() - 1
        } else {
            let mut best = (u32::MAX, u64::MAX, 0usize);
            for _ in 0..8 {
                let c = (self.rnd() % self.cap as u64) as usize;
                let key = (self.freq[c], self.last[c], c);
                if key < best { best = key; }
            }
            let v = best.2;
            self.map.remove(&self.rows[v]);
            self.rows[v] = row;
            self.freq[v] = 1;
            self.last[v] = self.tick;
            self.store[v * ROW_BYTES..(v + 1) * ROW_BYTES].copy_from_slice(bytes);
            v
        };
        self.map.insert(row, slot);
        // aging: every cap insertions halve all counts so old hot rows can be displaced
        if self.tick % (self.cap as u64 * 4).max(1) == 0 { for f in &mut self.freq { *f = (*f / 2).max(1); } }
    }

    /// Write the `top` most frequent rows: magic, count, then `(row u64, 144 bytes)`.
    pub fn save(&self, path: &Path, top: usize) -> Result<usize> {
        let mut idx: Vec<usize> = (0..self.rows.len()).collect();
        idx.sort_by(|a, b| self.freq[*b].cmp(&self.freq[*a]).then(self.rows[*a].cmp(&self.rows[*b])));
        idx.truncate(top);
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(b"OJENGR01")?;
        f.write_all(&(idx.len() as u64).to_le_bytes())?;
        for &i in &idx { f.write_all(&self.rows[i].to_le_bytes())?; f.write_all(&self.store[i * ROW_BYTES..(i + 1) * ROW_BYTES])?; }
        f.flush()?;
        Ok(idx.len())
    }

    /// Load saved rows (up to the capacity) and give them a head start in frequency.
    pub fn load(&mut self, path: &Path) -> Result<usize> {
        let b = std::fs::read(path)?;
        ensure!(b.len() >= 16 && &b[..8] == b"OJENGR01", "not an engram cache file");
        let n = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        ensure!(b.len() == 16 + n * (8 + ROW_BYTES), "engram cache file is truncated");
        let mut loaded = 0;
        for i in 0..n.min(self.cap) {
            let at = 16 + i * (8 + ROW_BYTES);
            let row = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
            self.insert(row, &b[at + 8..at + 8 + ROW_BYTES]);
            if let Some(&s) = self.map.get(&row) { self.freq[s] = 4; }
            loaded += 1;
        }
        Ok(loaded)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramStats { pub rows_asked: u64, pub rows_from_cache: u64, pub rows_read: u64, pub disk_reads: u64, pub disk_bytes: u64 }

/// Requests in flight per batch of misses (`OJAS_ENGRAM_QD`, default 32).
fn read_depth() -> usize {
    static QD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *QD.get_or_init(|| std::env::var("OJAS_ENGRAM_QD").ok().and_then(|v| v.parse().ok()).filter(|v| *v >= 1).unwrap_or(32))
}

/// Reads rows of `table_off + row * 144` from a file through the cache.
pub struct EngramReader { file: DirectFile, table_off: u64, n_rows: u64, pub cache: RowCache, pub stats: EngramStats }

impl EngramReader {
    pub fn new(file: DirectFile, table_off: u64, n_rows: u64, cache: RowCache) -> Result<Self> {
        ensure!(table_off.checked_add(n_rows.checked_mul(ROW_BYTES as u64).unwrap_or(u64::MAX)).is_some_and(|e| e <= file.size),
            "engram table [{table_off}, +{n_rows} rows) extends past the file ({} bytes)", file.size);
        Ok(Self { file, table_off, n_rows, cache, stats: EngramStats::default() })
    }

    /// Rows in request order, 144 bytes each. Every id is checked before anything is read.
    pub fn fetch(&mut self, ids: &[u64]) -> Result<Vec<u8>> {
        if let Some(bad) = ids.iter().find(|r| **r >= self.n_rows) { bail!("engram row {bad} is out of range (table has {} rows)", self.n_rows); }
        self.stats.rows_asked += ids.len() as u64;
        let mut out = vec![0u8; ids.len() * ROW_BYTES];
        let mut missing: Vec<u64> = Vec::new();
        for (i, &r) in ids.iter().enumerate() {
            match self.cache.get(r) {
                Some(b) => { out[i * ROW_BYTES..(i + 1) * ROW_BYTES].copy_from_slice(b); self.stats.rows_from_cache += 1; }
                None => missing.push(r),
            }
        }
        missing.sort_unstable();
        missing.dedup();
        // merge the 4 KiB spans of neighbouring rows so one read serves several
        let page = IO_ALIGN as u64;
        let mut spans: Vec<(u64, u64, Vec<u64>)> = Vec::new(); // (start page byte, end page byte, rows)
        for &r in &missing {
            let a = (self.table_off + r * ROW_BYTES as u64) / page * page;
            let b = (self.table_off + (r + 1) * ROW_BYTES as u64).div_ceil(page) * page;
            match spans.last_mut() {
                Some(s) if a <= s.1 => { s.1 = s.1.max(b); s.2.push(r); }
                _ => spans.push((a, b, vec![r])),
            }
        }
        let mut found: HashMap<u64, [u8; ROW_BYTES]> = HashMap::new();
        // several requests in flight: a spinning disk reorders them, a flash drive serves them at once
        let size = self.file.size;
        let file = &self.file;
        let bufs: Vec<Result<Vec<u8>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = spans.chunks(spans.len().div_ceil(read_depth()).max(1)).map(|part| {
                sc.spawn(move || part.iter().map(|(a, b, _)| file.read_range(*a, (b.min(&size) - a) as usize)).collect::<Vec<_>>())
            }).collect();
            hs.into_iter().flat_map(|h| h.join().expect("engram read thread")).collect()
        });
        for ((a, b, rows), buf) in spans.into_iter().zip(bufs) {
            let buf = buf?;
            self.stats.disk_reads += 1;
            self.stats.disk_bytes += b - a;
            for r in rows {
                let at = (self.table_off + r * ROW_BYTES as u64 - a) as usize;
                let mut row = [0u8; ROW_BYTES];
                row.copy_from_slice(&buf[at..at + ROW_BYTES]);
                self.cache.insert(r, &row);
                found.insert(r, row);
                self.stats.rows_read += 1;
            }
        }
        for (i, &r) in ids.iter().enumerate() {
            if let Some(row) = found.get(&r) { out[i * ROW_BYTES..(i + 1) * ROW_BYTES].copy_from_slice(row); }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_stream::blob::test_util::{dir, pattern};

    fn row(r: u64) -> Vec<u8> { pattern(ROW_BYTES, r as u32 + 1000) }

    #[test]
    fn cache_returns_inserted_bytes_and_evicts_the_cold_rows() {
        let mut c = RowCache::new(16);
        for r in 0..16 { c.insert(r, &row(r)); }
        for _ in 0..20 { for r in 0..4 { assert_eq!(c.get(r).unwrap(), &row(r)[..]); } } // make 0..4 hot
        for r in 100..140 { c.insert(r, &row(r)); }
        assert_eq!(c.len(), 16);
        let hot_kept = (0..4).filter(|r| c.map.contains_key(r)).count();
        assert!(hot_kept >= 3, "sampled LFU should keep most hot rows, kept {hot_kept}");
        for r in 100..140 { if let Some(b) = c.get(r) { assert_eq!(b, &row(r)[..]); } }
        assert_eq!(RowCache::with_bytes(2 << 30).capacity(), (2usize << 30) / 144);
    }

    #[test]
    fn reader_returns_exact_rows_dedups_and_reads_in_sorted_merged_spans() {
        let d = dir("engram");
        let n_rows = 5000u64;
        let table_off = 1000u64; // unaligned start, like a tensor inside a shard
        let mut file = vec![0xEEu8; table_off as usize];
        for r in 0..n_rows { file.extend(row(r)); }
        file.extend(vec![0xEE; 777]);
        let p = d.join("shard.bin");
        std::fs::write(&p, &file).unwrap();
        let mut rd = EngramReader::new(DirectFile::open(&p).unwrap(), table_off, n_rows, RowCache::new(64)).unwrap();
        let ids = [4999u64, 0, 17, 18, 17, 2500, 4999, 3];
        let got = rd.fetch(&ids).unwrap();
        for (i, r) in ids.iter().enumerate() { assert_eq!(&got[i * ROW_BYTES..(i + 1) * ROW_BYTES], &row(*r)[..], "row {r}"); }
        // distinct rows 0,3,17,18 sit in one or two pages; 2500 and 4999 are elsewhere
        assert!(rd.stats.disk_reads <= 4 && rd.stats.disk_reads >= 3, "{:?}", rd.stats);
        assert_eq!(rd.stats.rows_read, 6);
        let before = rd.stats;
        let again = rd.fetch(&ids).unwrap();
        assert_eq!(again, got);
        assert_eq!(rd.stats.disk_reads, before.disk_reads, "second fetch is all cache hits");
        assert_eq!(rd.stats.rows_from_cache, before.rows_from_cache + ids.len() as u64);
        // bounds validated before any read
        let reads = rd.stats.disk_reads;
        assert!(rd.fetch(&[1, n_rows]).unwrap_err().to_string().contains("out of range"));
        assert_eq!(rd.stats.disk_reads, reads);
        // persistence
        let cp = d.join("cache.bin");
        let saved = rd.cache.save(&cp, 100).unwrap();
        let mut c2 = RowCache::new(64);
        assert_eq!(c2.load(&cp).unwrap(), saved);
        assert_eq!(c2.get(2500).unwrap(), &row(2500)[..]);
        // a table that does not fit the file is refused up front
        assert!(EngramReader::new(DirectFile::open(&p).unwrap(), table_off, n_rows + 100, RowCache::new(1)).is_err());
        std::fs::remove_dir_all(&d).ok();
    }
}
