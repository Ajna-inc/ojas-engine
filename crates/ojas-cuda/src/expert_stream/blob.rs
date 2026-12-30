//! OJEX: expert blobs repacked so each (layer, expert) is one contiguous, 4 KiB-aligned read.
//!
//! In a GGUF an expert is three slices (gate, up, down) taken from three stacked tensors that are
//! far apart and not 4 KiB aligned. The repack writes `[gate | up | down]` per expert, every blob
//! starting on a 4096-byte boundary and every part inside it on a 256-byte boundary, so a blob is
//! one `O_DIRECT` read and a kernel gets constant per-layer part offsets.
//!
//! Layout (all integers little endian):
//! ```text
//! header (padded to 4096): magic "OJEX0001", n_layers u32, n_experts u32, align u32,
//!   per layer:   src_layer u32, fmt[3] u32, part_bytes[3] u64, part_off[3] u32, blob_len u64
//!   per layer, per expert: offset u64, used u64, crc32c u32 (padding to 24 B)
//! body: layer-major, expert-major, every blob padded to a multiple of 4096
//! ```
use anyhow::{anyhow, ensure, Result};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"OJEX0001";
pub const BLOB_ALIGN: u64 = 4096;
pub const PART_ALIGN: u64 = 256;
const ENTRY_BYTES: usize = 24;
const LAYER_BYTES: usize = 4 + 12 + 24 + 12 + 8;

pub fn align_up(x: u64, a: u64) -> u64 { x.div_ceil(a) * a }

/// CRC-32C (Castagnoli), bitwise with a 256-entry table; not on any hot path.
pub fn crc32c(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 }; }
            *e = c;
        }
        t
    });
    let mut c = !0u32;
    for &b in data { c = t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8); }
    !c
}

/// Per-layer shape of a blob: the tensor type and per-expert byte count of gate, up and down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerSpec {
    pub src_layer: u32,
    pub fmt: [u32; 3],
    pub part_bytes: [u64; 3],
}

impl LayerSpec {
    /// Offset of each part inside the blob (256-byte aligned) and the padded blob length.
    pub fn layout(&self) -> ([u32; 3], u64) {
        let mut off = [0u32; 3];
        let mut at = 0u64;
        for i in 0..3 {
            off[i] = at as u32;
            at = align_up(at + self.part_bytes[i], PART_ALIGN);
        }
        (off, align_up(at, BLOB_ALIGN))
    }
    /// Bytes from the blob start to the end of the down part: what the arena needs to hold.
    pub fn span(&self) -> u64 { let (off, _) = self.layout(); off[2] as u64 + self.part_bytes[2] }
    pub fn used_bytes(&self) -> u64 { self.part_bytes.iter().sum() }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobEntry { pub offset: u64, pub used: u64, pub crc: u32 }

#[derive(Clone, Debug)]
pub struct OjexHeader {
    pub n_experts: u32,
    pub layers: Vec<LayerSpec>,
    pub entries: Vec<BlobEntry>, // layer-major
    pub header_len: u64,
}

fn header_len(n_layers: usize, n_experts: usize) -> u64 {
    align_up((8 + 12 + n_layers * LAYER_BYTES + n_layers * n_experts * ENTRY_BYTES) as u64, BLOB_ALIGN)
}

impl OjexHeader {
    pub fn layer_blob_len(&self, l: usize) -> u64 { self.layers[l].layout().1 }
    /// Where blob (l, e) lives, computed from the layout alone (identical for every expert of a layer).
    pub fn blob_offset(&self, l: usize, e: usize) -> u64 {
        let before: u64 = (0..l).map(|i| self.layer_blob_len(i) * self.n_experts as u64).sum();
        self.header_len + before + e as u64 * self.layer_blob_len(l)
    }
    pub fn entry(&self, l: usize, e: usize) -> BlobEntry { self.entries[l * self.n_experts as usize + e] }

    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.header_len as usize);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        b.extend_from_slice(&self.n_experts.to_le_bytes());
        b.extend_from_slice(&(BLOB_ALIGN as u32).to_le_bytes());
        for l in &self.layers {
            let (off, len) = l.layout();
            b.extend_from_slice(&l.src_layer.to_le_bytes());
            for f in l.fmt { b.extend_from_slice(&f.to_le_bytes()); }
            for p in l.part_bytes { b.extend_from_slice(&p.to_le_bytes()); }
            for o in off { b.extend_from_slice(&o.to_le_bytes()); }
            b.extend_from_slice(&len.to_le_bytes());
        }
        for e in &self.entries {
            b.extend_from_slice(&e.offset.to_le_bytes());
            b.extend_from_slice(&e.used.to_le_bytes());
            b.extend_from_slice(&e.crc.to_le_bytes());
            b.extend_from_slice(&[0u8; 4]);
        }
        b.resize(self.header_len as usize, 0);
        b
    }

    fn decode(file: &File) -> Result<Self> {
        let mut head = [0u8; 20];
        file.read_exact_at(&mut head, 0)?;
        ensure!(&head[..8] == MAGIC, "not an OJEX file (bad magic)");
        let u32at = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let u64at = |b: &[u8], i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let (nl, ne, al) = (u32at(&head, 8) as usize, u32at(&head, 12) as usize, u32at(&head, 16) as u64);
        ensure!(al == BLOB_ALIGN, "unsupported blob alignment {al}");
        ensure!(nl <= 4096 && ne <= 65536, "implausible OJEX header ({nl} layers, {ne} experts)");
        let hl = header_len(nl, ne);
        let mut b = vec![0u8; hl as usize];
        file.read_exact_at(&mut b, 0)?;
        let mut at = 20;
        let mut layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            let src_layer = u32at(&b, at);
            let fmt = [u32at(&b, at + 4), u32at(&b, at + 8), u32at(&b, at + 12)];
            let part_bytes = [u64at(&b, at + 16), u64at(&b, at + 24), u64at(&b, at + 32)];
            let spec = LayerSpec { src_layer, fmt, part_bytes };
            let (off, len) = spec.layout();
            ensure!([u32at(&b, at + 40), u32at(&b, at + 44), u32at(&b, at + 48)] == off && u64at(&b, at + 52) == len,
                "OJEX layer table disagrees with its own layout rule");
            layers.push(spec);
            at += LAYER_BYTES;
        }
        let mut entries = Vec::with_capacity(nl * ne);
        for _ in 0..nl * ne {
            entries.push(BlobEntry { offset: u64at(&b, at), used: u64at(&b, at + 8), crc: u32at(&b, at + 16) });
            at += ENTRY_BYTES;
        }
        Ok(Self { n_experts: ne as u32, layers, entries, header_len: hl })
    }
}

/// Where the experts of one layer live in a source: three stacked tensors `[E, rows, cols]`
/// stored contiguously, so expert `e` of part `p` is bytes `[e*per, (e+1)*per)` of the tensor.
#[derive(Clone, Debug)]
pub struct StackedTensor { pub path: PathBuf, pub offset: u64, pub total_bytes: u64, pub ggml_type: u32 }

#[derive(Clone, Debug)]
pub struct SourceLayer { pub src_layer: u32, pub parts: [StackedTensor; 3] }

/// Source of stacked expert tensors (GGUF shards or, in tests, plain files).
pub struct ExpertSource {
    /// Experts taken from each stacked tensor (the first `n_experts`), for repacking a slice of a layer.
    pub n_experts: usize,
    /// Experts the stacked tensors hold; equals `n_experts` unless only a slice is wanted.
    pub total_experts: usize,
    pub layers: Vec<SourceLayer>,
}

impl ExpertSource {
    pub fn spec(&self, i: usize) -> Result<LayerSpec> {
        let l = &self.layers[i];
        let mut part_bytes = [0u64; 3];
        for (p, t) in l.parts.iter().enumerate() {
            ensure!(self.n_experts <= self.total_experts, "asked for more experts than the tensors hold");
            ensure!(t.total_bytes % self.total_experts as u64 == 0, "layer {} part {p}: {} bytes do not split into {} experts", l.src_layer, t.total_bytes, self.total_experts);
            part_bytes[p] = t.total_bytes / self.total_experts as u64;
        }
        Ok(LayerSpec { src_layer: l.src_layer, fmt: [l.parts[0].ggml_type, l.parts[1].ggml_type, l.parts[2].ggml_type], part_bytes })
    }

    /// Slice of expert `e`, part `p`, of source layer index `i`.
    pub fn read_part(&self, i: usize, p: usize, e: usize, out: &mut [u8]) -> Result<()> {
        let t = &self.layers[i].parts[p];
        let per = t.total_bytes / self.total_experts as u64;
        ensure!(e < self.n_experts, "expert {e} out of range");
        ensure!(out.len() as u64 == per, "part buffer {} != {per}", out.len());
        File::open(&t.path)?.read_exact_at(out, t.offset + e as u64 * per)?;
        Ok(())
    }

    /// Build a source from GGUF tensor names `blk.{L}.ffn_{gate,up,down}_exps.weight`.
    pub fn from_gguf(g: &ojas_formats::gguf::Gguf, layers: &[u32], limit: Option<usize>) -> Result<Self> {
        let paths = g.shard_paths();
        let mut n_experts = 0usize;
        let mut out = Vec::new();
        for &l in layers {
            let mut parts = Vec::new();
            for kind in ["gate", "up", "down"] {
                let name = format!("blk.{l}.ffn_{kind}_exps.weight");
                let (part, offset, bytes, ty) = g.tensor_meta(&name).ok_or_else(|| anyhow!("tensor {name} not found"))?;
                let info = g.tensors.get(&name).ok_or_else(|| anyhow!("tensor {name} not found"))?;
                let e = *info.dims.last().ok_or_else(|| anyhow!("{name}: no dims"))? as usize;
                ensure!(n_experts == 0 || n_experts == e, "{name}: expert count {e} differs from {n_experts}");
                n_experts = e;
                parts.push(StackedTensor { path: paths[part].clone(), offset, total_bytes: bytes, ggml_type: ty });
            }
            let [a, b, c]: [StackedTensor; 3] = parts.try_into().map_err(|_| anyhow!("parts"))?;
            out.push(SourceLayer { src_layer: l, parts: [a, b, c] });
        }
        let used = limit.map_or(n_experts, |l| l.min(n_experts));
        Ok(Self { n_experts: used, total_experts: n_experts, layers: out })
    }
}

/// Write an OJEX file for every layer in `src`, one layer in memory at a time. Returns the header.
pub fn repack(src: &ExpertSource, out_path: &Path) -> Result<OjexHeader> {
    let layers: Vec<LayerSpec> = (0..src.layers.len()).map(|i| src.spec(i)).collect::<Result<_>>()?;
    let ne = src.n_experts;
    let mut hdr = OjexHeader { n_experts: ne as u32, layers, entries: Vec::new(), header_len: header_len(src.layers.len(), ne) };
    let f = OpenOptions::new().write(true).create(true).truncate(true).open(out_path)?;
    let mut blob = Vec::new();
    for l in 0..hdr.layers.len() {
        let spec = hdr.layers[l].clone();
        let (off, len) = spec.layout();
        blob.resize(len as usize, 0);
        for e in 0..ne {
            blob.fill(0);
            for p in 0..3 {
                let a = off[p] as usize;
                src.read_part(l, p, e, &mut blob[a..a + spec.part_bytes[p] as usize])?;
            }
            let used = spec.used_bytes();
            let at = hdr.blob_offset(l, e);
            f.write_all_at(&blob, at)?;
            // the crc covers the three parts only (not the padding), in part order
            let mut parts = Vec::with_capacity(used as usize);
            for p in 0..3 { parts.extend_from_slice(&blob[off[p] as usize..off[p] as usize + spec.part_bytes[p] as usize]); }
            hdr.entries.push(BlobEntry { offset: at, used, crc: crc32c(&parts) });
        }
    }
    f.write_all_at(&hdr.encode(), 0)?;
    f.sync_all()?;
    Ok(hdr)
}

/// Reader over a finished OJEX file (buffered reads; the streaming path uses `io::DirectFile`).
pub struct OjexFile { pub header: OjexHeader, file: File, pub path: PathBuf }

impl OjexFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let header = OjexHeader::decode(&file)?;
        let len = file.metadata()?.len();
        for (i, e) in header.entries.iter().enumerate() {
            ensure!(e.offset % BLOB_ALIGN == 0 && e.offset + header.layers[i / header.n_experts as usize].layout().1 <= len,
                "blob entry {i} lies outside the file");
        }
        Ok(Self { header, file, path: path.to_path_buf() })
    }

    /// The padded blob of (layer index, expert) into `out` (length `layer_blob_len`).
    pub fn read_blob(&self, l: usize, e: usize, out: &mut [u8]) -> Result<()> {
        ensure!(out.len() as u64 == self.header.layer_blob_len(l), "blob buffer has the wrong length");
        self.file.read_exact_at(out, self.header.entry(l, e).offset)?;
        Ok(())
    }

    /// Check the stored CRC of a blob already in memory (padded layout).
    pub fn check_blob(&self, l: usize, e: usize, blob: &[u8]) -> Result<()> {
        let spec = &self.header.layers[l];
        let (off, _) = spec.layout();
        let mut parts = Vec::new();
        for p in 0..3 { parts.extend_from_slice(&blob[off[p] as usize..off[p] as usize + spec.part_bytes[p] as usize]); }
        let want = self.header.entry(l, e).crc;
        ensure!(crc32c(&parts) == want, "blob (layer {l}, expert {e}) fails its CRC");
        Ok(())
    }

    /// Re-read every blob and check its CRC; the `--verify` of the repack tool.
    pub fn verify_all(&self) -> Result<usize> {
        let mut n = 0;
        for l in 0..self.header.layers.len() {
            let mut buf = vec![0u8; self.header.layer_blob_len(l) as usize];
            for e in 0..self.header.n_experts as usize {
                self.read_blob(l, e, &mut buf)?;
                self.check_blob(l, e, &buf)?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// Byte-for-byte comparison of every blob against the source slices.
    pub fn verify_against(&self, src: &ExpertSource) -> Result<usize> {
        let mut n = 0;
        for l in 0..self.header.layers.len() {
            let spec = &self.header.layers[l];
            let (off, len) = spec.layout();
            let mut buf = vec![0u8; len as usize];
            for e in 0..self.header.n_experts as usize {
                self.read_blob(l, e, &mut buf)?;
                for p in 0..3 {
                    let mut want = vec![0u8; spec.part_bytes[p] as usize];
                    src.read_part(l, p, e, &mut want)?;
                    let a = off[p] as usize;
                    ensure!(buf[a..a + want.len()] == want[..], "layer {l} expert {e} part {p} differs from the source");
                }
                n += 1;
            }
        }
        Ok(n)
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use std::path::PathBuf;
    /// Scratch directory; point `OJAS_TEST_DIR` at a real disk to exercise O_DIRECT (tmpfs refuses it).
    pub fn dir(tag: &str) -> PathBuf {
        let base = std::env::var_os("OJAS_TEST_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let d = base.join(format!("ojas-es-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    pub fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(7);
        (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 24) as u8 }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::test_util::*;

    /// 4 layers x 8 experts; part sizes deliberately not multiples of 256 and different per layer.
    fn synth(dir: &Path) -> ExpertSource {
        let ne = 8usize;
        let mut layers = Vec::new();
        let f = dir.join("stacked.bin");
        let mut all = vec![0u8; 77]; // the tensors start at an unaligned offset, as in a GGUF
        for l in 0..4u32 {
            let per = [(1000 + 130 * l) as u64, (1000 + 130 * l) as u64, (700 + 71 * l) as u64];
            let mut parts = Vec::new();
            for p in 0..3 {
                let total = per[p] * ne as u64;
                let offset = all.len() as u64;
                all.extend(pattern(total as usize, l * 3 + p as u32));
                all.extend(pattern(13, 99)); // unaligned gap
                parts.push(StackedTensor { path: f.clone(), offset, total_bytes: total, ggml_type: 16 + p as u32 });
            }
            let [a, b, c]: [StackedTensor; 3] = parts.try_into().unwrap();
            layers.push(SourceLayer { src_layer: 10 + l, parts: [a, b, c] });
        }
        std::fs::write(&f, &all).unwrap();
        ExpertSource { n_experts: ne, total_experts: ne, layers }
    }

    #[test]
    fn crc32c_known_vector() { assert_eq!(crc32c(b"123456789"), 0xE306_9283); }

    #[test]
    fn repack_equals_source_slices_and_is_aligned() {
        let d = dir("blob");
        let src = synth(&d);
        let out = d.join("m.ojex");
        let h = repack(&src, &out).unwrap();
        assert_eq!(h.entries.len(), 32);
        let f = OjexFile::open(&out).unwrap();
        assert_eq!(f.verify_against(&src).unwrap(), 32);
        assert_eq!(f.verify_all().unwrap(), 32);
        for e in &f.header.entries { assert_eq!(e.offset % 4096, 0); }
        for (l, s) in f.header.layers.iter().enumerate() {
            let (off, len) = s.layout();
            assert_eq!(len % 4096, 0);
            for o in off { assert_eq!(o % 256, 0); }
            assert_eq!(s.src_layer, 10 + l as u32);
            assert_eq!(s.fmt, [16, 17, 18]);
        }
        // the header can be re-decoded and matches what the writer computed
        assert_eq!(f.header.entries, h.entries);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn a_slice_of_the_experts_repacks_the_same_bytes() {
        let d = dir("blobslice");
        let mut src = synth(&d);
        src.n_experts = 3; // first 3 of 8
        let out = d.join("m.ojex");
        repack(&src, &out).unwrap();
        let f = OjexFile::open(&out).unwrap();
        assert_eq!((f.header.n_experts, f.header.entries.len()), (3, 12));
        assert_eq!(f.verify_against(&src).unwrap(), 12);
        // part sizes still come from the full stacked tensors
        assert_eq!(f.header.layers[0].part_bytes, [1000, 1000, 700]);
        src.n_experts = 9;
        assert!(repack(&src, &d.join("x.ojex")).is_err());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn corruption_is_detected_by_crc_and_by_compare() {
        let d = dir("blobcorrupt");
        let src = synth(&d);
        let out = d.join("m.ojex");
        repack(&src, &out).unwrap();
        let f = OjexFile::open(&out).unwrap();
        let at = f.header.entry(2, 5).offset + 10;
        let w = OpenOptions::new().read(true).write(true).open(&out).unwrap();
        let mut b = [0u8; 1];
        w.read_exact_at(&mut b, at).unwrap();
        w.write_all_at(&[!b[0]], at).unwrap();
        let err = f.verify_all().unwrap_err().to_string();
        assert!(err.contains("layer 2, expert 5"), "{err}");
        assert!(f.verify_against(&src).is_err());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn bad_magic_and_truncated_file_are_refused() {
        let d = dir("blobbad");
        std::fs::write(d.join("x"), vec![0u8; 8192]).unwrap();
        assert!(OjexFile::open(&d.join("x")).is_err());
        let src = synth(&d);
        let out = d.join("m.ojex");
        repack(&src, &out).unwrap();
        let len = std::fs::metadata(&out).unwrap().len();
        OpenOptions::new().write(true).open(&out).unwrap().set_len(len - 4096).unwrap();
        assert!(OjexFile::open(&out).is_err());
        std::fs::remove_dir_all(&d).ok();
    }
}
