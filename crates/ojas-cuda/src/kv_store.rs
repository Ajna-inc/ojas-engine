//! KV cache options for the CUDA runners: the row format of the keys and of the values, and
//! where positions past the device's share of the cache are kept.
//!
//! The formats trade cache size for precision, per head of 128 elements: `f16` 256 bytes,
//! `q8_0` 136 (int8 with one f16 scale per 32) and `q4_0` 72 (4-bit with one f16 scale per 32).
//! Keys and values take their formats independently.
//!
//! The device holds the first `device_tokens` positions of every growing (full-attention)
//! cache. With a spill store the positions after them live in pinned host memory or in a file,
//! so the context can exceed the device memory at the cost of the transfers. Prompt chunks
//! stream them through a device staging buffer. Decoding reads a host store in place, over the
//! bus, and a disk store through the staging buffer. Sliding-window caches stay on the device.
//!
//! Settings come from [`KvOptions::from_env`]:
//!
//! | variable                | values                       | default          |
//! |-------------------------|------------------------------|------------------|
//! | `OJAS_KV_TYPE_K`        | `f16`, `q8_0`, `q4_0`        | `f16`            |
//! | `OJAS_KV_TYPE_V`        | `f16`, `q8_0`, `q4_0`        | `f16`            |
//! | `OJAS_KV_SPILL`         | `none`, `host`, `disk`       | `none`           |
//! | `OJAS_KV_SPILL_DIR`     | directory of the spill file  | the temp dir     |
//! | `OJAS_KV_DEVICE_TOKENS` | positions kept on the device | all that fit     |
//! | `OJAS_KV_ROTATE`        | `on`, `off`                  | `on`             |
//!
//! With `OJAS_KV_ROTATE` on, quantized keys and values are stored under an orthonormal
//! Hadamard transform of each head; f16 rows are stored as they are.

use crate::{CuBuf, CudaGpu, PinnedBuf};
use anyhow::{bail, ensure, Context, Result};
use std::path::PathBuf;

/// The format of one cache row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvType {
    F16,
    Q8_0,
    Q4_0,
}

impl KvType {
    pub fn parse(s: &str) -> Result<KvType> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "f16" => KvType::F16,
            "q8_0" | "q8" => KvType::Q8_0,
            "q4_0" | "q4" => KvType::Q4_0,
            _ => bail!("KV cache type {s:?}: expected f16, q8_0 or q4_0"),
        })
    }

    pub fn name(self) -> &'static str {
        match self { KvType::F16 => "f16", KvType::Q8_0 => "q8_0", KvType::Q4_0 => "q4_0" }
    }

    /// The kernels' code for the format.
    pub fn code(self) -> u32 {
        match self { KvType::F16 => 0, KvType::Q8_0 => 1, KvType::Q4_0 => 2 }
    }

    /// Bytes of one position's row over `heads` heads of 128.
    pub fn row_bytes(self, heads: usize) -> usize {
        heads * match self { KvType::F16 => 256, KvType::Q8_0 => 136, KvType::Q4_0 => 72 }
    }
}

/// Where positions past the device's share go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvSpill {
    /// Nowhere: the context is what the device holds.
    None,
    /// Pinned host memory.
    Host,
    /// A file in this directory, removed when the model is dropped.
    Disk(PathBuf),
}

#[derive(Clone, Debug)]
pub struct KvOptions {
    pub k: KvType,
    pub v: KvType,
    pub spill: KvSpill,
    /// Positions of each growing cache kept on the device; `None` keeps all that fit.
    pub device_tokens: Option<usize>,
    /// Whether quantized rows are stored under an orthonormal Hadamard transform of each head,
    /// which spreads outlying channels before quantization.
    pub rotate: bool,
}

impl Default for KvOptions {
    fn default() -> Self {
        KvOptions { k: KvType::F16, v: KvType::F16, spill: KvSpill::None, device_tokens: None, rotate: true }
    }
}

impl KvOptions {
    /// The options named by the `OJAS_KV_*` variables (see the module documentation).
    pub fn from_env() -> Result<KvOptions> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let mut o = KvOptions::default();
        if let Some(t) = var("OJAS_KV_TYPE_K") { o.k = KvType::parse(&t)?; }
        if let Some(t) = var("OJAS_KV_TYPE_V") { o.v = KvType::parse(&t)?; }
        o.spill = match var("OJAS_KV_SPILL").as_deref() {
            None | Some("none") => KvSpill::None,
            Some("host") => KvSpill::Host,
            Some("disk") => KvSpill::Disk(var("OJAS_KV_SPILL_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir)),
            Some(s) => bail!("OJAS_KV_SPILL={s}: expected none, host or disk"),
        };
        if let Some(n) = var("OJAS_KV_DEVICE_TOKENS") {
            o.device_tokens = Some(n.parse().with_context(|| format!("OJAS_KV_DEVICE_TOKENS={n}"))?);
        }
        o.rotate = match var("OJAS_KV_ROTATE").as_deref() {
            None | Some("1") | Some("on") => true,
            Some("0") | Some("off") => false,
            Some(s) => bail!("OJAS_KV_ROTATE={s}: expected on or off"),
        };
        Ok(o)
    }
}

/// Bytes of the disk store's pinned bounce buffer.
const BOUNCE: usize = 64 << 20;

/// The spilled cache rows: `len` bytes in pinned host memory or in a file.
pub struct SpillStore {
    kind: StoreKind,
    len: usize,
}

enum StoreKind {
    Host(std::cell::RefCell<PinnedBuf>),
    /// The file, its path (removed on drop) and the pinned buffer every transfer goes through.
    Disk(std::fs::File, PathBuf, std::cell::RefCell<PinnedBuf>),
}

impl SpillStore {
    pub fn new(gpu: &CudaGpu, spill: &KvSpill, len: usize) -> Result<SpillStore> {
        let kind = match spill {
            KvSpill::None => bail!("no spill store was asked for"),
            KvSpill::Host => StoreKind::Host(std::cell::RefCell::new(gpu.alloc_host_pinned(len).with_context(|| {
                format!("pinning {:.1} GiB of host memory for the spilled KV cache", len as f64 / (1u64 << 30) as f64)
            })?)),
            KvSpill::Disk(dir) => {
                std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
                let path = dir.join(format!("ojas-kv-{}-{:x}.spill", std::process::id(),
                                            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
                let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path)
                    .with_context(|| format!("creating {}", path.display()))?;
                file.set_len(len as u64).with_context(|| format!("sizing {} to {len} bytes", path.display()))?;
                StoreKind::Disk(file, path, std::cell::RefCell::new(gpu.alloc_host_pinned(BOUNCE)?))
            }
        };
        Ok(SpillStore { kind, len })
    }

    pub fn len(&self) -> usize { self.len }

    /// The address kernels read and write a host store at; `None` for a disk store.
    pub fn device_ptr(&self, gpu: &CudaGpu) -> Result<Option<u64>> {
        match &self.kind {
            StoreKind::Host(p) => Ok(Some(gpu.host_device_ptr(&p.borrow())?)),
            StoreKind::Disk(..) => Ok(None),
        }
    }

    pub fn is_empty(&self) -> bool { self.len == 0 }

    pub fn describe(&self) -> String {
        match &self.kind {
            StoreKind::Host(_) => "pinned host memory".into(),
            StoreKind::Disk(_, p, _) => format!("{}", p.display()),
        }
    }

    /// Copy `len` bytes at `off` into device `dst` at `dst_off`, in stream order.
    pub fn to_device(&self, gpu: &CudaGpu, off: usize, dst: &CuBuf, dst_off: usize, len: usize) -> Result<()> {
        ensure!(off + len <= self.len, "spill read past the store");
        match &self.kind {
            StoreKind::Host(p) => gpu.copy_h2d(dst, dst_off, &p.borrow(), off, len),
            StoreKind::Disk(f, _, bounce) => {
                let mut bounce = bounce.borrow_mut();
                let mut done = 0;
                while done < len {
                    let n = BOUNCE.min(len - done);
                    // the previous piece's copy out of the bounce buffer has finished
                    gpu.sync()?;
                    read_at(f, &mut bounce.as_mut_slice()[..n], (off + done) as u64)?;
                    gpu.copy_h2d(dst, dst_off + done, &bounce, 0, n)?;
                    done += n;
                }
                Ok(())
            }
        }
    }

    /// Copy `len` bytes of device `src` at `src_off` into the store at `off`. The host store
    /// receives them in stream order; the disk store has them written when this returns.
    pub fn from_device(&self, gpu: &CudaGpu, src: &CuBuf, src_off: usize, off: usize, len: usize) -> Result<()> {
        ensure!(off + len <= self.len, "spill write past the store");
        match &self.kind {
            StoreKind::Host(p) => gpu.copy_d2h(&mut p.borrow_mut(), off, src, src_off, len),
            StoreKind::Disk(f, _, bounce) => {
                let mut bounce = bounce.borrow_mut();
                let mut done = 0;
                while done < len {
                    let n = BOUNCE.min(len - done);
                    gpu.sync()?;
                    gpu.copy_d2h(&mut bounce, 0, src, src_off + done, n)?;
                    gpu.sync()?;
                    write_at(f, &bounce.as_slice()[..n], (off + done) as u64)?;
                    done += n;
                }
                Ok(())
            }
        }
    }

    /// Host copies, for saving and restoring a sequence (the stream is synchronized first).
    pub fn read_host(&self, gpu: &CudaGpu, off: usize, out: &mut [u8]) -> Result<()> {
        ensure!(off + out.len() <= self.len, "spill read past the store");
        gpu.sync()?;
        match &self.kind {
            StoreKind::Host(p) => { out.copy_from_slice(&p.borrow().as_slice()[off..off + out.len()]); Ok(()) }
            StoreKind::Disk(f, _, _) => read_at(f, out, off as u64),
        }
    }

    pub fn write_host(&self, gpu: &CudaGpu, off: usize, data: &[u8]) -> Result<()> {
        ensure!(off + data.len() <= self.len, "spill write past the store");
        gpu.sync()?;
        match &self.kind {
            StoreKind::Host(p) => { p.borrow_mut().as_mut_slice()[off..off + data.len()].copy_from_slice(data); Ok(()) }
            StoreKind::Disk(f, _, _) => write_at(f, data, off as u64),
        }
    }
}

impl Drop for SpillStore {
    fn drop(&mut self) {
        if let StoreKind::Disk(_, path, _) = &self.kind {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(unix)]
fn read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off).context("reading the KV spill file")
}

#[cfg(unix)]
fn write_at(f: &std::fs::File, buf: &[u8], off: u64) -> Result<()> {
    use std::os::unix::fs::FileExt;
    f.write_all_at(buf, off).context("writing the KV spill file")
}

#[cfg(windows)]
fn read_at(f: &std::fs::File, mut buf: &mut [u8], mut off: u64) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_read(buf, off).context("reading the KV spill file")?;
        ensure!(n > 0, "the KV spill file ends early");
        buf = &mut buf[n..];
        off += n as u64;
    }
    Ok(())
}

#[cfg(windows)]
fn write_at(f: &std::fs::File, mut buf: &[u8], mut off: u64) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_write(buf, off).context("writing the KV spill file")?;
        buf = &buf[n..];
        off += n as u64;
    }
    Ok(())
}
