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
//!
//! Cubins, which Ojas's own driver loads, are looked for before NVRTC is: first in the kernel
//! packs (`OJAS_KERNEL_PACK`, directories separated by ':'), then here under the compiler's
//! noted name. A process that finds all its kernels never loads the compiler; one that misses
//! a kernel does, and says so in the log. `OJAS_NVRTC=0` forbids it: a missing kernel is then
//! an error that names it. A pack is a set of cubins to ship with the library. Its entries are
//! named by architecture and source alone, so neither a toolkit nor `CUDA_PATH` matters to
//! them; `OJAS_KERNEL_PACK_WRITE` names a directory to which every cubin used is written as
//! such an entry (`examples/kernel_pack.rs` fills one).
//!
//! Because the noted name is tried first, entries of an earlier toolkit are used until a kernel
//! is missing. To compare toolkits use `OJAS_KERNEL_CACHE=0`.

use anyhow::{anyhow, ensure, Context, Result};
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
/// Notes beside the entries: what the compiler calls itself, and the include directories (a
/// line each) it was last given for a cubin.
const COMPILER: &str = "cubin.compiler";
const INCLUDES: &str = "cubin.includes";

fn hex(name: &[u8; 32]) -> String { name.iter().map(|b| format!("{b:02x}")).collect() }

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
        let path = self.dir.join(format!("{}.{}", hex(&name), key.kind));
        if let Some(found) = self.get(key) {
            return Ok(found);
        }
        let payload = compile()?;
        if let Err(e) = self.store(&path, &name, &payload) {
            tracing::warn!("kernel cache: {} not written: {e}", path.display());
        }
        Ok(payload)
    }

    /// The entry for `key`, if there is a good one.
    fn get(&self, key: &Key) -> Option<Vec<u8>> {
        let name = key.digest();
        std::fs::read(self.dir.join(format!("{}.{}", hex(&name), key.kind))).ok().and_then(|b| open_entry(&name, &b))
    }

    /// Keep a word about the entries beside them: with the compiler's name noted, a machine
    /// without the toolkit can still run what is here.
    fn note(&self, file: &str, value: &str) {
        if self.noted(file).as_deref() != Some(value) {
            let path = self.dir.join(file);
            if let Err(e) = self.store(&path, &[0; 32], value.as_bytes()) {
                tracing::warn!("kernel cache: {} not written: {e}", path.display());
            }
        }
    }

    fn noted(&self, file: &str) -> Option<String> {
        String::from_utf8(open_entry(&[0; 32], &std::fs::read(self.dir.join(file)).ok()?)?).ok()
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

/// Where cubins are looked for, and whether they may be compiled.
struct Sources {
    packs: Vec<PathBuf>,
    /// a pack to write every cubin used to
    write: Option<PathBuf>,
    cache: Option<KernelCache>,
    compile: bool,
}

/// The binary of `source` for `arch`: from a kernel pack, else, with `keep`, from the cache,
/// else from NVRTC unless `OJAS_NVRTC=0` forbids it.
pub(crate) fn cubin(keep: bool, source: &str, arch: &str, include_paths: &[String]) -> Result<Vec<u8>> {
    let from = Sources {
        packs: pack_dirs(),
        write: env_dirs("OJAS_KERNEL_PACK_WRITE").pop(),
        cache: keep.then(KernelCache::from_env).flatten(),
        compile: !std::env::var("OJAS_NVRTC").is_ok_and(|v| v == "0"),
    };
    cubin_in(&from, source, arch, include_paths)
}

/// The directories a variable lists, separated as `PATH` is.
fn env_dirs(name: &str) -> Vec<PathBuf> {
    std::env::var_os(name).map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect()).unwrap_or_default()
}

/// Where kernel packs are looked for: `OJAS_KERNEL_PACK`, then the folders an unpacked release
/// has beside the program (`kernels`, and `../share/ojas/kernels`) that exist.
pub(crate) fn pack_dirs() -> Vec<PathBuf> {
    let mut dirs = env_dirs("OJAS_KERNEL_PACK");
    if let Some(bin) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        dirs.extend([bin.join("kernels"), bin.join("../share/ojas/kernels")].into_iter().filter(|d| d.is_dir()));
    }
    dirs
}

/// The binary of `source` for `arch` if a kernel pack has it, without ever loading a compiler.
pub(crate) fn from_pack(source: &str, arch: &str) -> Option<Vec<u8>> {
    let options = crate::nvrtc_cubin::options(arch, &[]);
    let key = packed(&options, source);
    pack_dirs().into_iter().find_map(|dir| KernelCache { dir }.get(&key))
}

/// What a kernel is called in a pack: by architecture and source, with no include directories and
/// no compiler.
fn packed<'a>(options: &'a [String], source: &'a str) -> Key<'a> {
    Key { kind: "cubin", compiler: "pack", options, source }
}

/// Whether the pack in `dir` has a kernel.
pub(crate) fn in_pack(dir: &Path, source: &str, arch: &str) -> bool {
    KernelCache { dir: dir.to_path_buf() }.get(&packed(&crate::nvrtc_cubin::options(arch, &[]), source)).is_some()
}

/// Puts a kernel into the pack in `dir`, from the cache or compiled.
pub(crate) fn write_pack(dir: &Path, source: &str, arch: &str, include_paths: &[String]) -> Result<()> {
    let from = Sources { packs: vec![dir.to_path_buf()], write: Some(dir.to_path_buf()), cache: KernelCache::from_env(), compile: true };
    cubin_in(&from, source, arch, include_paths).map(|_| ())
}

fn cubin_in(from: &Sources, source: &str, arch: &str, include_paths: &[String]) -> Result<Vec<u8>> {
    let options = crate::nvrtc_cubin::options(arch, &[]);
    let packed = packed(&options, source);
    let found = from.packs.iter().find_map(|dir| KernelCache { dir: dir.clone() }.get(&packed));
    let binary = match found {
        Some(b) => b,
        None => cached_or_compiled(from, source, arch, include_paths)?,
    };
    if let Some(dir) = &from.write {
        let (pack, name) = (KernelCache { dir: dir.clone() }, packed.digest());
        if pack.get(&packed).is_none() {
            pack.store(&dir.join(format!("{}.cubin", hex(&name))), &name, &binary).with_context(|| format!("writing the kernel pack {}", dir.display()))?;
        }
    }
    Ok(binary)
}

fn cached_or_compiled(from: &Sources, source: &str, arch: &str, include_paths: &[String]) -> Result<Vec<u8>> {
    let options = crate::nvrtc_cubin::options(arch, include_paths);
    let noted = |options: &[String]| {
        let cache = from.cache.as_ref()?;
        cache.get(&Key { kind: "cubin", compiler: &cache.noted(COMPILER)?, options, source })
    };
    if let Some(found) = noted(&options) {
        return Ok(found);
    }
    // the compiler is needed: the first thing here that may load it
    let asked = if from.compile { crate::nvrtc_cubin::identity() } else { Err(anyhow!("OJAS_NVRTC=0 forbids loading it")) };
    let compiler = match asked {
        Ok(c) => c,
        Err(e) => {
            // the toolkit may have gone, and CUDA_PATH with it, since the cache was filled
            let includes = from.cache.as_ref().and_then(|c| c.noted(INCLUDES));
            let before: Option<Vec<String>> = includes.map(|i| i.lines().map(String::from).collect());
            if let Some(found) = before.and_then(|i| noted(&crate::nvrtc_cubin::options(arch, &i))) {
                return Ok(found);
            }
            return Err(missing(from, source, arch, &e));
        }
    };
    tracing::warn!("{} for {arch}: not in a kernel pack or the kernel cache, compiling with NVRTC", describe(source));
    let compile = || crate::nvrtc_cubin::cubin(source, arch, include_paths);
    let Some(cache) = &from.cache else { return compile() };
    cache.note(COMPILER, &compiler);
    cache.note(INCLUDES, &include_paths.join("\n"));
    cache.get_or_compile(&Key { kind: "cubin", compiler: &compiler, options: &options, source }, compile)
}

/// The root of the error for a kernel that is nowhere and cannot be compiled.
#[derive(Debug)]
struct Missing(String);

impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str(&self.0) }
}

impl std::error::Error for Missing {}

/// Whether an error says that a kernel is nowhere and cannot be compiled.
pub(crate) fn is_missing(e: &anyhow::Error) -> bool { e.downcast_ref::<Missing>().is_some() }

/// The error for such a kernel, with the places looked in.
fn missing(from: &Sources, source: &str, arch: &str, why: &anyhow::Error) -> anyhow::Error {
    let list = |dirs: Vec<&Path>| if dirs.is_empty() { "none".to_string() } else { dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ") };
    anyhow::Error::new(Missing(format!(
        "{} for {arch}: no compiled kernel, and NVIDIA's compiler (libnvrtc) cannot be used: {why:#}. Looked in kernel packs: {}; kernel cache: {}. \
         Use the kernel pack made for this build of the library (OJAS_KERNEL_PACK), or run once with OJAS_NVRTC=1 and a CUDA toolkit to fill the cache.",
        describe(source),
        list(from.packs.iter().map(PathBuf::as_path).collect()),
        list(from.cache.iter().map(|c| c.dir.as_path()).collect()),
    )))
}

/// The first kernels a source defines, to name it in a message.
fn describe(source: &str) -> String {
    let names: Vec<&str> = source
        .split("__global__")
        .skip(1)
        .filter_map(|rest| {
            // `void name(` or `void __launch_bounds__(256, 1) name(`
            let rest = rest.trim_start().strip_prefix("void")?.trim_start();
            let rest = match rest.strip_prefix("__launch_bounds__") {
                Some(bounds) => bounds.split_once(')')?.1,
                None => rest,
            };
            Some(rest.split('(').next()?.trim())
        })
        .filter(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .collect();
    match names[..] {
        [] => "a kernel".to_string(),
        [one] => format!("kernel {one}"),
        [first, ..] => format!("kernel {first} and {} more", names.len() - 1),
    }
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
        assert_eq!(cache.noted(COMPILER), None);
        for now in ["V1", "V1", "V2"] {
            cache.note(COMPILER, now);
            assert_eq!(cache.noted(COMPILER).unwrap(), now);
        }
        // a damaged note is none
        std::fs::write(scratch.0.join(COMPILER), b"V3").unwrap();
        assert_eq!(cache.noted(COMPILER), None);
    }

    /// With the compiler forbidden, kernels come from a pack or from what the cache noted, and a
    /// missing one is named.
    #[test]
    fn without_the_compiler() {
        let (cached, pack) = (Scratch::new("nocompiler"), Scratch::new("pack"));
        let source = "extern \"C\" __global__ void first(int* a) {}\n__global__ void second() {}";
        let include = ["/toolkit/include".to_string()];
        let from = |packs: &[&Scratch], write: Option<&Scratch>| Sources {
            packs: packs.iter().map(|p| p.0.clone()).collect(),
            write: write.map(|p| p.0.clone()),
            cache: Some(KernelCache::at(cached.0.clone())),
            compile: false,
        };
        let error = cubin_in(&from(&[&pack], None), source, "sm_86", &include).unwrap_err().to_string();
        assert_eq!(describe("__global__ void __launch_bounds__(512, 1) tiled(int a) {}"), "kernel tiled");
        let missed = cubin_in(&from(&[], None), source, "sm_86", &include).unwrap_err().context("around it");
        assert!(is_missing(&missed) && !is_missing(&anyhow!("another")));
        for part in ["first and 1 more", "sm_86", "OJAS_NVRTC=0", &pack.0.display().to_string(), &cached.0.display().to_string()] {
            assert!(error.contains(part), "{part}: {error}");
        }
        assert!(cached.files().is_empty() && pack.files().is_empty());

        let cache = KernelCache::at(cached.0.clone());
        cache.note(COMPILER, "V1");
        cache.note(INCLUDES, &include.join("\n"));
        let options = crate::nvrtc_cubin::options("sm_86", &include);
        cache.get_or_compile(&Key { kind: "cubin", compiler: "V1", options: &options, source }, || Ok(vec![5])).unwrap();
        // under the same include directories, and under others, as when CUDA_PATH is gone
        assert_eq!(cubin_in(&from(&[], None), source, "sm_86", &include).unwrap(), [5]);
        assert_eq!(cubin_in(&from(&[], Some(&pack)), source, "sm_86", &[]).unwrap(), [5]);
        assert!(cubin_in(&from(&[], None), source, "sm_120", &include).is_err());

        // the pack written on the way needs no cache
        std::fs::remove_dir_all(&cached.0).unwrap();
        assert_eq!(cubin_in(&from(&[&pack], None), source, "sm_86", &[]).unwrap(), [5]);
        assert!(cubin_in(&from(&[&pack], None), "another", "sm_86", &[]).is_err());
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
                    "cubin" => cubin_in(&Sources { packs: Vec::new(), write: None, cache, compile: true }, &source, "sm_86", &include).unwrap(),
                    _ => ptx_in(cache, &source, options()).unwrap().to_src().into_bytes(),
                };
                let t = std::time::Instant::now();
                let fresh = get(cache());
                let cold = t.elapsed();
                // the first cubin also notes the compiler and the include directories
                let notes = if entries == 0 { 2 } else { 0 };
                assert_eq!(scratch.files().len(), entries + 1 + notes);
                entries += 1 + notes;
                let t = std::time::Instant::now();
                let kept = get(cache());
                println!("{variant:?} {kind}: {} bytes, compiled in {cold:?}, read back in {:?}", kept.len(), t.elapsed());
                assert_eq!(kept, fresh);
                assert_eq!(scratch.files().len(), entries);
            }
        }
    }
}
