//! A flat tensor file: what a model's weights become once they have been read, folded and
//! quantised, so that opening it is a map and a few copies.
//!
//! Layout: a 16-byte magic, the tensors (each starting on a 4096-byte boundary, raw little-endian),
//! a JSON table (`meta` strings and, per tensor, dtype, shape, offset and length) and a trailer of
//! the table's offset and length and an end mark. The table is at the end so a writer can stream
//! tensors one at a time. A file with a bad end mark or a table that points outside it is refused,
//! so a copy that was cut short is never read.
//!
//! Where a model's pack is looked for: `OJAS_PACK_DIR` (a directory of `<name>.ojpk`), then beside
//! the model ([`locate`]); `OJAS_PACK=0` ignores packs.

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 16] = b"OJASFLAT1\n\0\0\0\0\0\0";
const END: &[u8; 8] = b"OJASEND1";
const ALIGN: u64 = 4096;

/// Where tensor data is kept: its element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype { F32, F16, Bf16, I8, U8 }

impl Dtype {
    fn name(self) -> &'static str {
        match self { Dtype::F32 => "f32", Dtype::F16 => "f16", Dtype::Bf16 => "bf16", Dtype::I8 => "i8", Dtype::U8 => "u8" }
    }
    fn parse(s: &str) -> Result<Dtype> {
        Ok(match s { "f32" => Dtype::F32, "f16" => Dtype::F16, "bf16" => Dtype::Bf16, "i8" => Dtype::I8, "u8" => Dtype::U8, o => bail!("unknown dtype {o}") })
    }
    pub fn size(self) -> usize { match self { Dtype::F32 => 4, Dtype::F16 | Dtype::Bf16 => 2, Dtype::I8 | Dtype::U8 => 1 } }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    offset: usize,
    bytes: usize,
}

/// Writes a flat file, one tensor at a time.
pub struct FlatWriter {
    out: BufWriter<File>,
    pos: u64,
    tensors: Vec<(String, Dtype, Vec<usize>, u64, u64)>,
    meta: Vec<(String, String)>,
}

impl FlatWriter {
    pub fn create(path: &Path) -> Result<FlatWriter> {
        let mut out = BufWriter::with_capacity(8 << 20, File::create(path).with_context(|| format!("creating {}", path.display()))?);
        out.write_all(MAGIC)?;
        Ok(FlatWriter { out, pos: MAGIC.len() as u64, tensors: Vec::new(), meta: Vec::new() })
    }

    pub fn meta(&mut self, key: &str, value: &str) { self.meta.push((key.to_string(), value.to_string())); }

    pub fn tensor(&mut self, name: &str, dtype: Dtype, shape: &[usize], bytes: &[u8]) -> Result<()> {
        ensure!(shape.iter().product::<usize>() * dtype.size() == bytes.len(), "{name}: {} bytes for shape {shape:?} of {}", bytes.len(), dtype.name());
        ensure!(!self.tensors.iter().any(|t| t.0 == name), "{name} written twice");
        let at = self.pos.div_ceil(ALIGN) * ALIGN;
        self.out.write_all(&vec![0u8; (at - self.pos) as usize])?;
        self.out.write_all(bytes)?;
        self.tensors.push((name.to_string(), dtype, shape.to_vec(), at, bytes.len() as u64));
        self.pos = at + bytes.len() as u64;
        Ok(())
    }

    pub fn f32(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<()> {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensor(name, Dtype::F32, shape, &bytes)
    }

    pub fn finish(mut self) -> Result<()> {
        let table = json!({
            "meta": self.meta.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect::<serde_json::Map<_, _>>(),
            "tensors": self.tensors.iter().map(|(n, d, s, o, l)| (n.clone(), json!({"dtype": d.name(), "shape": s, "offset": o, "bytes": l}))).collect::<serde_json::Map<_, _>>(),
        });
        let text = serde_json::to_vec(&table)?;
        let at = self.pos;
        self.out.write_all(&text)?;
        self.out.write_all(&at.to_le_bytes())?;
        self.out.write_all(&(text.len() as u64).to_le_bytes())?;
        self.out.write_all(END)?;
        self.out.flush()?;
        self.out.get_ref().sync_all()?;
        let _ = self.out.stream_position();
        Ok(())
    }
}

/// A flat file, mapped.
pub struct Flat {
    map: memmap2::Mmap,
    entries: HashMap<String, Entry>,
    meta: HashMap<String, String>,
    path: PathBuf,
}

impl Flat {
    pub fn open(path: &Path) -> Result<Flat> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the map is read only; a file changed under it is the caller's to avoid, as for any mapped model
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let n = map.len();
        ensure!(n >= MAGIC.len() + 24 && &map[..MAGIC.len()] == MAGIC, "{} is not a flat tensor file", path.display());
        ensure!(&map[n - 8..] == END, "{} is cut short (no end mark)", path.display());
        let u = |a: usize| u64::from_le_bytes(map[a..a + 8].try_into().unwrap()) as usize;
        let (at, len) = (u(n - 24), u(n - 16));
        ensure!(at >= MAGIC.len() && at.checked_add(len).is_some_and(|e| e + 24 == n), "{}: the table is outside the file", path.display());
        let table: Value = serde_json::from_slice(&map[at..at + len]).with_context(|| format!("{}: table", path.display()))?;
        let mut entries = HashMap::new();
        for (name, t) in table["tensors"].as_object().context("tensors")? {
            let shape: Vec<usize> = t["shape"].as_array().context("shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            let (offset, bytes) = (t["offset"].as_u64().context("offset")? as usize, t["bytes"].as_u64().context("bytes")? as usize);
            ensure!(offset.checked_add(bytes).is_some_and(|e| e <= at), "{name} lies outside {}", path.display());
            entries.insert(name.clone(), Entry { dtype: Dtype::parse(t["dtype"].as_str().context("dtype")?)?, shape, offset, bytes });
        }
        let meta = table["meta"].as_object().map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect()).unwrap_or_default();
        Ok(Flat { map, entries, meta, path: path.to_path_buf() })
    }

    pub fn path(&self) -> &Path { &self.path }
    pub fn meta(&self, key: &str) -> Option<&str> { self.meta.get(key).map(String::as_str) }
    pub fn contains(&self, name: &str) -> bool { self.entries.contains_key(name) }
    pub fn entry(&self, name: &str) -> Result<&Entry> { self.entries.get(name).with_context(|| format!("{} has no tensor {name}", self.path.display())) }
    pub fn names(&self) -> impl Iterator<Item = &String> { self.entries.keys() }

    /// A tensor's bytes, in the file.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.map[e.offset..e.offset + e.bytes])
    }

    /// `len` bytes of a tensor from byte `from`.
    pub fn slice(&self, name: &str, from: usize, len: usize) -> Result<&[u8]> {
        let b = self.bytes(name)?;
        ensure!(from.checked_add(len).is_some_and(|e| e <= b.len()), "{name}: bytes {from}+{len} of {}", b.len());
        Ok(&b[from..from + len])
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        ensure!(self.entry(name)?.dtype == Dtype::F32, "{name} is not f32");
        Ok(self.bytes(name)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Asks the kernel to read the whole file ahead, so that a cold disk streams while the first
    /// tensors are used. Advice only: it changes nothing a reader sees.
    pub fn read_ahead(&self) {
        #[cfg(unix)]
        {
            // SAFETY: the pointer and length are those of the live mapping
            unsafe {
                libc::madvise(self.map.as_ptr() as *mut libc::c_void, self.map.len(), libc::MADV_WILLNEED);
            }
        }
    }
}

/// Asks the kernel to start reading `path` into memory (advice only), for a file about to be read from front to back.
pub fn read_ahead_file(path: &Path) {
    #[cfg(unix)]
    if let Ok(f) = File::open(path) {
        use std::os::fd::AsRawFd;
        // SAFETY: a valid descriptor; whole-file range
        unsafe {
            libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_WILLNEED);
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// The pack of a model called `name`: in `OJAS_PACK_DIR`, else beside the model (`near`, a directory or a
/// file in it).
pub fn locate(near: &Path, name: &str) -> Option<PathBuf> {
    if std::env::var("OJAS_PACK").is_ok_and(|v| v == "0") {
        return None;
    }
    let file = format!("{name}.ojpk");
    let dirs = std::env::var_os("OJAS_PACK_DIR").map(PathBuf::from).into_iter().chain(if near.is_dir() { Some(near.to_path_buf()) } else { near.parent().map(Path::to_path_buf) });
    dirs.map(|d| d.join(&file)).find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_written_file_reads_back_and_a_cut_one_is_refused() {
        let dir = std::env::temp_dir().join(format!("ojas-flat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.ojpk");
        let mut w = FlatWriter::create(&path).unwrap();
        w.meta("kind", "test");
        w.f32("a", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.5]).unwrap();
        w.tensor("b", Dtype::I8, &[3], &[1, 2, 255]).unwrap();
        w.finish().unwrap();
        let f = Flat::open(&path).unwrap();
        assert_eq!(f.meta("kind"), Some("test"));
        assert_eq!(f.f32("a").unwrap(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.5]);
        assert_eq!(f.entry("a").unwrap().shape, [2, 3]);
        assert_eq!(f.bytes("b").unwrap(), [1, 2, 255]);
        assert_eq!(f.slice("b", 1, 2).unwrap(), [2, 255]);
        assert!(f.slice("b", 2, 2).is_err() && f.bytes("c").is_err());
        let all = std::fs::read(&path).unwrap();
        std::fs::write(dir.join("cut.ojpk"), &all[..all.len() - 3]).unwrap();
        assert!(Flat::open(&dir.join("cut.ojpk")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
