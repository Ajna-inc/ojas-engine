//! Compiled kernels kept on disk between processes, for sources that are many and slow to
//! compile (the per-shape convolutions, `ConvPlan::specialize`).
//!
//! An entry is named by a SHA-256 of everything that decides what NVRTC returns: the kind of
//! output, the compiler's own description of itself, the options (which carry the
//! architecture) and the source. It holds its length and a digest of name and payload, so an
//! entry cut short, emptied by a crash or altered by accident is compiled again. It is written
//! to a file of its own and renamed into place: readers see a whole entry or none, and
//! processes that compile the same kernel at once each leave a good one.
//!
//! The directory is `nvrtc` under [`ojas_core::config::cache_dir`] (`$OJAS_CACHE_DIR`, else
//! `$XDG_CACHE_HOME/ojas`, else `~/.cache/ojas`). `OJAS_KERNEL_CACHE=0` turns it off. A cache
//! that cannot be read or written never fails a compile. Nothing is ever evicted; the
//! directory may be deleted at any time.

use anyhow::{anyhow, ensure, Result};
use cudarc::nvrtc::{compile_ptx, compile_ptx_with_opts, CompileOptions, Ptx};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// First bytes of an entry; the digit is the version of this format and of what a name covers.
const MAGIC: &[u8; 8] = b"OJASKC1\n";
/// Magic, payload length, digest.
const HEADER: usize = 8 + 8 + 32;

pub(crate) struct KernelCache {
    dir: PathBuf,
}

/// Everything a compiled kernel depends on.
pub(crate) struct Key<'a> {
    /// "ptx" or "cubin"; also the entry's extension.
    pub kind: &'a str,
    pub compiler: &'a str,
    pub options: &'a [String],
    pub source: &'a str,
}

impl Key<'_> {
    fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        // each part behind its length, so that no two keys spell the same bytes
        let mut part = |p: &[u8]| {
            h.update((p.len() as u64).to_le_bytes());
            h.update(p);
        };
        part(self.kind.as_bytes());
        part(self.compiler.as_bytes());
        part(&(self.options.len() as u64).to_le_bytes());
        self.options.iter().for_each(|o| part(o.as_bytes()));
        part(self.source.as_bytes());
        h.finalize().into()
    }
}

fn payload_digest(name: &[u8; 32], payload: &[u8]) -> [u8; 32] {
    Sha256::new().chain_update(name).chain_update(payload).finalize().into()
}

/// The payload of the entry `bytes`, if it is a whole entry of `name`.
fn open_entry(name: &[u8; 32], bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < HEADER || &bytes[..8] != MAGIC {
        return None;
    }
    let payload = &bytes[HEADER..];
    let len = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    (len == payload.len() as u64 && bytes[16..HEADER] == payload_digest(name, payload)).then(|| payload.to_vec())
}

impl KernelCache {
    /// The process's cache, unless turned off or without a directory.
    pub(crate) fn from_env() -> Option<KernelCache> {
        if std::env::var("OJAS_KERNEL_CACHE").is_ok_and(|v| v == "0") {
            return None;
        }
        Some(KernelCache { dir: ojas_core::config::cache_file("nvrtc")? })
    }

    #[cfg(test)]
    pub(crate) fn at(dir: PathBuf) -> KernelCache { KernelCache { dir } }

    /// The entry for `key`, compiled and stored if there is no good one.
    pub(crate) fn get_or_compile(&self, key: &Key, compile: impl FnOnce() -> Result<Vec<u8>>) -> Result<Vec<u8>> {
        let name = key.digest();
        let hex: String = name.iter().map(|b| format!("{b:02x}")).collect();
        let path = self.dir.join(format!("{hex}.{}", key.kind));
        if let Some(found) = std::fs::read(&path).ok().and_then(|b| open_entry(&name, &b)) {
            return Ok(found);
        }
        let payload = compile()?;
        if let Err(e) = self.store(&path, &name, &payload) {
            tracing::warn!("kernel cache: {} not written: {e}", path.display());
        }
        Ok(payload)
    }

    /// What the compiler calls itself: `asked`, noted beside the entries, or what was last
    /// noted if it cannot be asked, so that a machine without the toolkit can still run what
    /// is here. Entries are still found only by the same options, include paths among them.
    fn compiler(&self, asked: Result<String>) -> Result<String> {
        let path = self.dir.join("cubin.compiler");
        let kept = std::fs::read(&path).ok();
        let key = [0; 32];
        match asked {
            Ok(now) => {
                if kept.and_then(|b| open_entry(&key, &b)).is_none_or(|k| k != now.as_bytes()) {
                    if let Err(e) = self.store(&path, &key, now.as_bytes()) {
                        tracing::warn!("kernel cache: {} not written: {e}", path.display());
                    }
                }
                Ok(now)
            }
            Err(e) => kept.and_then(|b| open_entry(&key, &b)).and_then(|k| String::from_utf8(k).ok()).ok_or(e),
        }
    }

    fn store(&self, path: &Path, name: &[u8; 32], payload: &[u8]) -> std::io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let mut dir = std::fs::DirBuilder::new();
        dir.recursive(true);
        let mut file = std::fs::OpenOptions::new();
        file.write(true).create_new(true);
        // what is read back here runs on the GPU: nobody else's to write
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
            dir.mode(0o700);
            file.mode(0o600);
        }
        dir.create(&self.dir)?;
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let temp = self.dir.join(format!(".{}-{}-{nanos}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let written = file.open(&temp).and_then(|mut f| {
            f.write_all(MAGIC)?;
            f.write_all(&(payload.len() as u64).to_le_bytes())?;
            f.write_all(&payload_digest(name, payload))?;
            f.write_all(payload)?;
            f.sync_all()
        });
        let placed = written.and_then(|()| std::fs::rename(&temp, path));
        if placed.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        placed
    }
}

/// NVRTC's binary of `source` for `arch`; with `keep`, through the cache.
pub(crate) fn cubin(keep: bool, source: &str, arch: &str, include_paths: &[String]) -> Result<Vec<u8>> {
    cubin_in(keep.then(KernelCache::from_env).flatten(), source, arch, include_paths)
}

fn cubin_in(cache: Option<KernelCache>, source: &str, arch: &str, include_paths: &[String]) -> Result<Vec<u8>> {
    let compile = || crate::nvrtc_cubin::cubin(source, arch, include_paths);
    let identity = || match &cache {
        Some(c) => c.compiler(crate::nvrtc_cubin::identity()),
        None => crate::nvrtc_cubin::identity(),
    };
    let named = named(cache.as_ref(), identity);
    let Some((cache, compiler)) = named else { return compile() };
    let options = crate::nvrtc_cubin::options(arch, include_paths);
    cache.get_or_compile(&Key { kind: "cubin", compiler: &compiler, options: &options, source }, compile)
}

/// NVRTC's PTX of `source`, as cudarc compiles it; with `keep`, through the cache.
pub(crate) fn ptx(keep: bool, source: &str, options: CompileOptions) -> Result<Ptx> {
    ptx_in(keep.then(KernelCache::from_env).flatten(), source, options)
}

fn ptx_in(cache: Option<KernelCache>, source: &str, options: CompileOptions) -> Result<Ptx> {
    let failed = |e| anyhow!("NVRTC compile failed: {e:?}");
    let Some((cache, compiler)) = named(cache.as_ref(), ptx_identity) else { return compile_ptx_with_opts(source, options).map_err(failed) };
    let spelled = [format!("{options:?}")];
    let bytes = cache.get_or_compile(&Key { kind: "ptx", compiler: &compiler, options: &spelled, source }, || {
        Ok(compile_ptx_with_opts(source, options).map_err(failed)?.to_src().into_bytes())
    })?;
    Ok(Ptx::from_src(String::from_utf8(bytes)?))
}

/// [`crate::nvrtc_cubin::identity`] as the compiler cudarc loads gives it, for its PTX.
fn ptx_identity() -> Result<String> {
    static IDENTITY: OnceLock<String> = OnceLock::new();
    if let Some(i) = IDENTITY.get() {
        return Ok(i.clone());
    }
    let empty = compile_ptx("").map_err(|e| anyhow!("NVRTC compile failed: {e:?}"))?.to_src();
    let head: Vec<_> = empty.lines().take_while(|l| !l.starts_with(".address_size")).collect();
    ensure!(head.iter().any(|l| l.contains("compilation tools")), "NVRTC does not say which it is");
    Ok(IDENTITY.get_or_init(|| head.join("\n")).clone())
}

/// The cache with the compiler's name, if there is a cache and the compiler can say which it
/// is.
fn named<'a>(cache: Option<&'a KernelCache>, identity: impl FnOnce() -> Result<String>) -> Option<(&'a KernelCache, String)> {
    let cache = cache?;
    match identity() {
        Ok(compiler) => Some((cache, compiler)),
        Err(e) => {
            tracing::warn!("kernel cache not used: {e:#}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A directory of the test's own, removed when it ends.
    pub(crate) struct Scratch(pub PathBuf);

    impl Scratch {
        pub(crate) fn new(what: &str) -> Scratch {
            let dir = std::env::temp_dir().join(format!("ojas-kernel-cache-test-{what}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            Scratch(dir)
        }
        fn files(&self) -> Vec<PathBuf> {
            std::fs::read_dir(&self.0).map(|d| d.map(|e| e.unwrap().path()).collect()).unwrap_or_default()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn key<'a>(options: &'a [String], source: &'a str) -> Key<'a> {
        Key { kind: "cubin", compiler: "V1", options, source }
    }

    #[test]
    fn compiles_once_per_key() {
        let scratch = Scratch::new("once");
        let cache = KernelCache::at(scratch.0.join("nvrtc"));
        let options = vec!["--gpu-architecture=sm_86".to_string()];
        let other = vec!["--gpu-architecture=sm_89".to_string()];
        let runs = AtomicUsize::new(0);
        let get = |k: &Key| cache.get_or_compile(k, || Ok(vec![runs.fetch_add(1, Ordering::Relaxed) as u8; 100])).unwrap();
        let first = get(&key(&options, "a"));
        assert_eq!(get(&key(&options, "a")), first);
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // another source, other options, another compiler, another kind: other entries
        get(&key(&options, "b"));
        get(&key(&other, "a"));
        get(&Key { compiler: "V2", ..key(&options, "a") });
        get(&Key { kind: "ptx", ..key(&options, "a") });
        assert_eq!(runs.load(Ordering::Relaxed), 5);
        assert_eq!(get(&key(&options, "a")), first);
        assert_eq!(runs.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn parts_of_a_key_do_not_run_together() {
        let ab = vec!["ab".to_string()];
        let a_b = vec!["a".to_string(), "b".to_string()];
        assert_ne!(key(&ab, "c").digest(), key(&a_b, "c").digest());
        assert_ne!(key(&ab, "c").digest(), key(&["a".to_string()], "bc").digest());
    }

    #[test]
    fn a_bad_entry_is_compiled_again() {
        let scratch = Scratch::new("bad");
        let cache = KernelCache::at(scratch.0.clone());
        let k = key(&[], "source");
        let good = vec![7u8; 1000];
        cache.get_or_compile(&k, || Ok(good.clone())).unwrap();
        let [path] = &scratch.files()[..] else { panic!("one entry: {:?}", scratch.files()) };
        let whole = std::fs::read(path).unwrap();
        let mut flipped = whole.clone();
        *flipped.last_mut().unwrap() ^= 1;
        let mut longer = whole.clone();
        longer.push(0);
        for bad in [Vec::new(), whole[..7].to_vec(), whole[..HEADER].to_vec(), whole[..whole.len() - 1].to_vec(), vec![0; whole.len()], flipped, longer] {
            std::fs::write(path, bad).unwrap();
            let mut compiled = false;
            assert_eq!(cache.get_or_compile(&k, || { compiled = true; Ok(good.clone()) }).unwrap(), good);
            assert!(compiled);
            assert_eq!(std::fs::read(path).unwrap(), whole);
        }
        // an entry under another key's name is not that key's
        let other = key(&[], "other");
        let hex: String = other.digest().iter().map(|b| format!("{b:02x}")).collect();
        std::fs::write(scratch.0.join(format!("{hex}.cubin")), &whole).unwrap();
        assert_eq!(cache.get_or_compile(&other, || Ok(vec![1])).unwrap(), [1]);
    }

    #[test]
    fn many_writers_leave_one_whole_entry() {
        let scratch = Scratch::new("race");
        let payload: Vec<u8> = (0..1 << 16).map(|i| (i % 251) as u8).collect();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let cache = KernelCache::at(scratch.0.clone());
                    for _ in 0..20 {
                        assert_eq!(cache.get_or_compile(&key(&[], "s"), || Ok(payload.clone())).unwrap(), payload);
                    }
                });
            }
        });
        assert_eq!(scratch.files().len(), 1, "no temporary files left");
    }

    #[test]
    fn the_compilers_name_outlives_the_compiler() {
        let scratch = Scratch::new("compiler");
        let cache = KernelCache::at(scratch.0.clone());
        assert!(cache.compiler(Err(anyhow::anyhow!("no toolkit"))).is_err());
        assert_eq!(cache.compiler(Ok("V1".into())).unwrap(), "V1");
        assert_eq!(cache.compiler(Err(anyhow::anyhow!("no toolkit"))).unwrap(), "V1");
        assert_eq!(cache.compiler(Ok("V2".into())).unwrap(), "V2");
        assert_eq!(cache.compiler(Err(anyhow::anyhow!("no toolkit"))).unwrap(), "V2");
    }

    #[test]
    fn failures_are_not_stored_and_a_broken_cache_does_not_fail() {
        let scratch = Scratch::new("broken");
        let cache = KernelCache::at(scratch.0.clone());
        assert!(cache.get_or_compile(&key(&[], "s"), || anyhow::bail!("no")).is_err());
        assert!(scratch.files().is_empty());
        // a file where the directory should be
        std::fs::write(&scratch.0, b"x").unwrap();
        assert_eq!(cache.get_or_compile(&key(&[], "s"), || Ok(vec![3])).unwrap(), [3]);
        std::fs::remove_file(&scratch.0).unwrap();
    }

    /// Through NVRTC itself, which needs the toolkit but no GPU: a specialised convolution in
    /// both forms, as the binary the own driver loads and as the PTX libcuda gets, compiled
    /// once and then read back.
    #[test]
    #[ignore = "needs libnvrtc (CUDA_PATH, LD_LIBRARY_PATH); opens no GPU"]
    fn nvrtc_output_is_stored_and_read_back() {
        use crate::conv::{specialized_source, ConvGeom, ConvVariant, Storage};
        let include = vec![format!("{}/include", std::env::var("CUDA_PATH").expect("CUDA_PATH"))];
        let geom = ConvGeom::square(16, 40, 40, 32, 3, 2, 1);
        let input = Storage { c: 16, cs: 16, h: 40, w: 40, pad: 1, spare: geom.spare_cols() };
        let output = Storage { c: 32, cs: 32, h: 20, w: 20, pad: 1, spare: 1 };
        let scratch = Scratch::new("nvrtc");
        let cache = || Some(KernelCache::at(scratch.0.clone()));
        println!("{}", crate::nvrtc_cubin::identity().unwrap());
        let mut entries = 0;
        for variant in [ConvVariant::DirectFused, ConvVariant::GemmFused(64)] {
            let (source, _) = specialized_source(&geom, &input, &output, variant, 1, true);
            let options = || CompileOptions { arch: Some("sm_86"), include_paths: include.clone(), ..Default::default() };
            for kind in ["cubin", "ptx"] {
                let get = |cache| match kind {
                    "cubin" => cubin_in(cache, &source, "sm_86", &include).unwrap(),
                    _ => ptx_in(cache, &source, options()).unwrap().to_src().into_bytes(),
                };
                let t = std::time::Instant::now();
                let fresh = get(cache());
                let cold = t.elapsed();
                assert_eq!(scratch.files().len(), entries + 1);
                entries += 1;
                let t = std::time::Instant::now();
                let kept = get(cache());
                println!("{variant:?} {kind}: {} bytes, compiled in {cold:?}, read back in {:?}", kept.len(), t.elapsed());
                assert_eq!(kept, fresh);
                assert_eq!(scratch.files().len(), entries);
            }
        }
    }
}
