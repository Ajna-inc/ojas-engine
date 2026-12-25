//! A cache of what a text encoder gave for a prompt, on disk, keyed by everything that decides it: the
//! encoder's file, the target, the token ids and the content of every picture spliced in. A repeat of a
//! prompt then costs a file read, not a pass over the encoder's weights (27 GB for MiniMax-H3).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"OJASPE01";

/// What is cached: `rows` rows of `width` values, and one tag per row (empty when the target has none).
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub rows: usize,
    pub width: usize,
    pub values: Vec<f32>,
    pub tags: Vec<u8>,
}

/// Everything a key is made of; add what the result depends on, in a fixed order.
pub struct Key(Sha256);

impl Key {
    pub fn new(domain: &str) -> Key {
        let mut h = Sha256::new();
        h.update(domain.as_bytes());
        Key(h)
    }

    fn part(&mut self, tag: u8, bytes: &[u8]) {
        self.0.update([tag]);
        self.0.update((bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
    }

    pub fn text(mut self, s: &str) -> Key {
        self.part(b't', s.as_bytes());
        self
    }

    pub fn ids(mut self, ids: &[u32]) -> Key {
        let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        self.part(b'i', &bytes);
        self
    }

    pub fn floats(mut self, v: &[f32]) -> Key {
        let bytes: Vec<u8> = v.iter().flat_map(|i| i.to_le_bytes()).collect();
        self.part(b'f', &bytes);
        self
    }

    /// A file by its name, size and modification time: not its content (27 GB).
    pub fn file(self, path: &str) -> Result<Key> {
        let m = fs::metadata(path).with_context(|| format!("looking at {path}"))?;
        let mtime = m.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_secs();
        Ok(self.text(path).text(&format!("{}:{mtime}", m.len())))
    }

    pub fn hex(self) -> String {
        self.0.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }
}

pub struct PromptCache {
    dir: PathBuf,
}

impl PromptCache {
    pub fn new(dir: impl Into<PathBuf>) -> PromptCache {
        PromptCache { dir: dir.into() }
    }

    /// `OJAS_PROMPT_CACHE`, else `~/.cache/ojas/prompt_embeddings`.
    pub fn standard() -> Result<PromptCache> {
        if let Ok(d) = std::env::var("OJAS_PROMPT_CACHE") {
            return Ok(PromptCache::new(d));
        }
        let home = std::env::var("HOME").context("no HOME for the prompt cache")?;
        Ok(PromptCache::new(Path::new(&home).join(".cache/ojas/prompt_embeddings")))
    }

    fn path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.pe"))
    }

    pub fn get(&self, key: &str) -> Result<Option<Entry>> {
        let bytes = match fs::read(self.path(key)) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        ensure!(bytes.len() >= 32 && &bytes[..8] == MAGIC, "{key}: not a cache entry");
        let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes")) as usize;
        let (rows, width, ntags) = (word(8), word(16), word(24));
        ensure!(bytes.len() == 32 + ntags + rows * width * 4, "{key}: a cache entry of the wrong length");
        let tags = bytes[32..32 + ntags].to_vec();
        let values = bytes[32 + ntags..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("four bytes"))).collect();
        Ok(Some(Entry { rows, width, values, tags }))
    }

    /// Written whole to a temporary file and moved into place: a reader never sees half an entry.
    pub fn put(&self, key: &str, e: &Entry) -> Result<()> {
        ensure!(e.values.len() == e.rows * e.width && (e.tags.is_empty() || e.tags.len() == e.rows), "an entry that does not fit its shape");
        fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join(format!("{key}.tmp{}", std::process::id()));
        let mut f = fs::File::create(&tmp)?;
        f.write_all(MAGIC)?;
        for v in [e.rows, e.width, e.tags.len()] {
            f.write_all(&(v as u64).to_le_bytes())?;
        }
        f.write_all(&e.tags)?;
        for v in &e.values {
            f.write_all(&v.to_le_bytes())?;
        }
        f.sync_all()?;
        fs::rename(&tmp, self.path(key))?;
        Ok(())
    }

    /// The entry of `key`, made by `make` when it is not there yet; the second value says it was cached.
    pub fn get_or_make(&self, key: &str, make: impl FnOnce() -> Result<Entry>) -> Result<(Entry, bool)> {
        if let Some(e) = self.get(key)? {
            return Ok((e, true));
        }
        let e = make()?;
        self.put(key, &e)?;
        Ok((e, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ojas-pe-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_prompt_is_made_once() {
        let cache = PromptCache::new(dir("once"));
        let key = Key::new("minimax-h3").text("a dog runs").ids(&[1, 2, 3]).floats(&[0.5]).hex();
        let entry = Entry { rows: 2, width: 3, values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5], tags: vec![0, 1] };
        let mut made = 0;
        for want_cached in [false, true, true] {
            let (got, cached) = cache.get_or_make(&key, || {
                made += 1;
                Ok(entry.clone())
            })
            .unwrap();
            assert_eq!((got, cached), (entry.clone(), want_cached));
        }
        assert_eq!(made, 1);
        let _ = fs::remove_dir_all(&cache.dir);
    }

    #[test]
    fn what_decides_the_result_decides_the_key() {
        let k = |text: &str, ids: &[u32], pic: f32| Key::new("t").text(text).ids(ids).floats(&[pic]).hex();
        let base = k("a", &[1, 2], 0.1);
        assert_eq!(base, k("a", &[1, 2], 0.1));
        assert_ne!(base, k("b", &[1, 2], 0.1));
        assert_ne!(base, k("a", &[1, 3], 0.1));
        assert_ne!(base, k("a", &[1, 2], 0.2));
        // parts do not run together
        assert_ne!(Key::new("t").text("ab").text("c").hex(), Key::new("t").text("a").text("bc").hex());
    }

    #[test]
    fn a_broken_entry_is_an_error_not_a_result() {
        let cache = PromptCache::new(dir("broken"));
        fs::create_dir_all(&cache.dir).unwrap();
        fs::write(cache.path("x"), b"OJASPE01 too short").unwrap();
        assert!(cache.get("x").is_err());
        assert_eq!(cache.get("absent").unwrap(), None);
        let _ = fs::remove_dir_all(&cache.dir);
    }
}
