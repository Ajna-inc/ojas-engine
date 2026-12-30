//! CudaGpu — the CUDA implementation of ojas_core::{Device, KernelRuntime}.
//!
//! It runs on one of two drivers, chosen once per process by `OJAS_CUDA_DRIVER`: `cuda` (the
//! default) is libcuda; `own` (Linux; sm_86, sm_120 untried) is Ojas's own driver ([`crate::own`]), under which
//! libcuda is never loaded and what that driver cannot do yet is an error.
//!
//! The libcuda driver is built on cudarc with the "dynamic-loading" feature: the crate compiles on any
//! host (including macOS with no CUDA toolkit); `CudaGpu::new` dlopens the driver
//! at runtime and returns a clear error when no CUDA is present. Kernels are
//! NVRTC-compiled per family from `crate::kernels` at first use.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, ensure, Context, Result};
use ojas_core::overlap::{conflict, Region, Span};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
#[cfg(target_os = "linux")]
use crate::own::{OwnBuf, OwnEvent, OwnGpu, OwnHost, OwnPipeline, OwnRecorded};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::CompileOptions;
use ojas_core::{Caps, Device, KernelRuntime, Tier};

/// The driver a process uses.
#[derive(Clone, Copy)]
enum Driver {
    Cuda,
    #[cfg(target_os = "linux")]
    Own,
}

/// `OJAS_CUDA_DRIVER`, read once: buffers of the two drivers never meet.
fn driver() -> Result<Driver> {
    static D: std::sync::OnceLock<std::result::Result<Driver, String>> = std::sync::OnceLock::new();
    D.get_or_init(|| match std::env::var("OJAS_CUDA_DRIVER").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("") | Ok("cuda") => Ok(Driver::Cuda),
        #[cfg(target_os = "linux")]
        Ok("own") => Ok(Driver::Own),
        other => Err(format!("OJAS_CUDA_DRIVER={}: cuda, or own on Linux", other.map(str::to_string).unwrap_or_else(|e| e.to_string()))),
    })
    .clone()
    .map_err(|e| anyhow!(e))
}

/// The error for what only libcuda does.
#[cfg(target_os = "linux")]
fn not_own(what: &str) -> anyhow::Error {
    anyhow!("{what}: not supported on Ojas's own driver yet (OJAS_CUDA_DRIVER=own); unset it to use libcuda")
}

/// A buffer, recording or the like of one driver given to a `CudaGpu` of the other.
#[cfg(target_os = "linux")]
fn mixed() -> anyhow::Error { anyhow!("an object of the other CUDA driver") }

/// Untyped device buffer (byte-backed, like Metal's MBuf). `f16` records the
/// element width so `read` can widen back to f32.
pub struct CuBuf {
    mem: Mem,
    pub f16: bool,
}

enum Mem {
    /// Nothing: the place of weights that are off the device.
    Gone,
    Cuda(CudaSlice<u8>),
    /// Addresses with memory behind some of them (`paged`).
    Pages(crate::paged::Reserved),
    #[cfg(target_os = "linux")]
    Own(OwnBuf),
}

impl CuBuf {
    fn libcuda(bytes: CudaSlice<u8>, f16: bool) -> CuBuf { CuBuf { mem: Mem::Cuda(bytes), f16 } }

    #[cfg(target_os = "linux")]
    fn own_driver(buf: OwnBuf, f16: bool) -> CuBuf { CuBuf { mem: Mem::Own(buf), f16 } }

    /// A buffer that holds no memory, for weights that have left the device. It takes no
    /// allocation: under the driver's memory pool even a few bytes would keep a whole
    /// block of freed memory from being given back.
    pub(crate) fn gone() -> CuBuf { CuBuf { mem: Mem::Gone, f16: false } }

    pub(crate) fn reserved(r: crate::paged::Reserved) -> CuBuf { CuBuf { mem: Mem::Pages(r), f16: false } }

    /// The pages of a buffer that has them one by one.
    pub(crate) fn reserve_of(&self) -> Option<&crate::paged::Reserved> { if let Mem::Pages(r) = &self.mem { Some(r) } else { None } }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        match &self.mem {
            Mem::Gone => 0,
            Mem::Cuda(b) => b.len(),
            Mem::Pages(r) => r.slice().len(),
            #[cfg(target_os = "linux")]
            Mem::Own(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    fn cuda(&self) -> Result<&CudaSlice<u8>> {
        match &self.mem {
            Mem::Gone => Err(anyhow!("a kernel was given weights that are off the device")),
            Mem::Cuda(b) => Ok(b),
            Mem::Pages(r) => Ok(r.slice()),
            #[cfg(target_os = "linux")]
            Mem::Own(_) => Err(mixed()),
        }
    }

    fn cuda_mut(&mut self) -> Result<&mut CudaSlice<u8>> {
        match &mut self.mem {
            Mem::Gone => Err(anyhow!("a kernel was given weights that are off the device")),
            Mem::Cuda(b) => Ok(b),
            Mem::Pages(r) => Ok(r.slice_mut()),
            #[cfg(target_os = "linux")]
            Mem::Own(_) => Err(mixed()),
        }
    }

    #[cfg(target_os = "linux")]
    fn own(&self) -> Result<&OwnBuf> {
        match &self.mem {
            Mem::Gone => Err(anyhow!("a kernel was given weights that are off the device")),
            Mem::Own(b) => Ok(b),
            Mem::Cuda(_) | Mem::Pages(_) => Err(mixed()),
        }
    }
}

#[cfg(target_os = "linux")]
fn own_args<'a>(bufs: &[(&'a CuBuf, u64)]) -> Result<Vec<(&'a OwnBuf, u64)>> {
    bufs.iter().map(|&(b, off)| Ok((b.own()?, off))).collect()
}

/// Launches recorded from this device's stream (a CUDA Graph under libcuda): a whole
/// forward pass replayed with one launch instead of hundreds.
pub struct Recorded(Graph);

enum Graph {
    Cuda(cudarc::driver::CudaGraph),
    #[cfg(target_os = "linux")]
    Own(OwnRecorded),
}

// Used by one executor at a time (through &mut); the graph is never shared.
unsafe impl Send for Recorded {}

/// What `KernelRuntime::begin` hands out. Under libcuda it is the device's stream; the own
/// driver has one queue per device, so it carries nothing.
#[derive(Clone)]
pub struct CuEnc(Option<Arc<CudaStream>>);

impl CuEnc {
    /// The libcuda stream, for callers that work on it directly. Timing does not need it:
    /// see [`CudaGpu::record`].
    pub fn stream(&self) -> Result<&Arc<CudaStream>> {
        self.0.as_ref().context("a CUDA stream: there is none on Ojas's own driver (OJAS_CUDA_DRIVER=own)")
    }
}

/// A kernel compiled from a source given to `Device::pipeline`.
#[derive(Clone)]
pub struct CuPipeline(Pipe);

#[derive(Clone)]
enum Pipe {
    Cuda(CudaFunction),
    #[cfg(target_os = "linux")]
    Own(OwnPipeline),
}

pub struct CudaGpu {
    imp: Imp,
    caps: Caps,
}

enum Imp {
    Cuda(Libcuda),
    #[cfg(target_os = "linux")]
    Own(OwnGpu),
}

/// The libcuda driver's state.
struct Libcuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// family key -> loaded module
    modules: Mutex<HashMap<String, Arc<CudaModule>>>,
    /// canonical entry name -> function (from ensure_family'd modules)
    funcs: Mutex<HashMap<String, CudaFunction>>,
    arch: &'static str,
    ordinal: usize,
    /// NVRTC include dirs (the PRELUDE needs `cuda_fp16.h`).
    include_paths: Vec<String>,
    /// `OJAS_GRAPH_BRANCHES=n` (2 to 8; 4 when unset, 0 or 1 turn it off; the bytes do not depend on it once the
    /// conv variants are fixed, `OJAS_TUNE_PICKS`): a recording runs independent launches on up to `n`
    /// streams, so the graph has parallel branches. 0: one stream.
    width: usize,
    /// the extra streams, made once
    side: Mutex<Vec<Arc<CudaStream>>>,
    /// the stream launches go to now: 0 the device's, `k` the `k`th extra one
    active: AtomicUsize,
    /// while recording with branches
    branch: Mutex<Option<BranchRec>>,
}

/// A node of the graph being recorded.
#[derive(Clone, Copy)]
struct Node(cudarc::driver::sys::CUgraphNode);
// SAFETY: a handle; the recording that holds it is used by one thread at a time.
unsafe impl Send for Node {}

/// What the next launch on a stream being recorded would follow.
fn follows(main: &CudaStream) -> Result<Vec<Node>> {
    use cudarc::driver::sys::*;
    let (mut status, mut id, mut graph) = (CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE, 0, std::ptr::null_mut());
    let (mut deps, mut n) = (std::ptr::null(), 0usize);
    // SAFETY: the stream lives; the list belongs to its recording and is copied before use.
    let rc = unsafe { cuStreamGetCaptureInfo_v2(main.cu_stream(), &mut status, &mut id, &mut graph, &mut deps, &mut n) };
    ensure!(rc == CUresult::CUDA_SUCCESS, "cuStreamGetCaptureInfo: {rc:?}");
    Ok(if n == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(deps, n) }.iter().map(|&n| Node(n)).collect() })
}

/// The next launch on `side`, a stream being recorded, follows `nodes` and nothing else.
fn follow(side: &CudaStream, nodes: &[Node]) -> Result<()> {
    use cudarc::driver::sys::*;
    let mut deps: Vec<CUgraphNode> = nodes.iter().map(|n| n.0).collect();
    const SET: u32 = 1;
    // SAFETY: the nodes are of the recording `side` takes part in.
    let rc = unsafe { cuStreamUpdateCaptureDependencies(side.cu_stream(), deps.as_mut_ptr(), deps.len(), SET) };
    ensure!(rc == CUresult::CUDA_SUCCESS, "cuStreamUpdateCaptureDependencies: {rc:?}");
    Ok(())
}

/// The next launch on `s`, a stream being recorded, may start once every block of the launch before
/// it has let it (`LET_NEXT_START`) or ended. False, with nothing changed, unless the stream
/// follows one launch and nothing else.
fn overlap(s: &CudaStream) -> Result<bool> {
    use cudarc::driver::sys::*;
    let nodes = follows(s)?;
    let [Node(last)] = nodes[..] else { return Ok(false) };
    let mut kind = CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
    // SAFETY: a node of the recording `s` takes part in.
    let rc = unsafe { cuGraphNodeGetType(last, &mut kind) };
    ensure!(rc == CUresult::CUDA_SUCCESS, "cuGraphNodeGetType: {rc:?}");
    if kind != CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL { return Ok(false); }
    let edge = CUgraphEdgeData {
        from_port: 1, // CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
        to_port: 0,
        type_: CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u8,
        reserved: [0; 5],
    };
    const SET: u32 = 1;
    // SAFETY: as above; both arrays hold one element and are copied.
    let rc = unsafe { cuStreamUpdateCaptureDependencies_v2(s.cu_stream(), &mut { last }, &edge, 1, SET) };
    ensure!(rc == CUresult::CUDA_SUCCESS, "cuStreamUpdateCaptureDependencies_v2: {rc:?}");
    Ok(true)
}

/// What a recording with branches knows: for each launch its regions, stream and the event
/// that follows it, so a later launch that touches the same bytes waits for it.
struct BranchRec {
    main: Arc<CudaStream>,
    side: Vec<Arc<CudaStream>>,
    /// extra streams that have joined the recording (waited for `fork`)
    joined: Vec<bool>,
    fork: cudarc::driver::CudaEvent,
    steps: Vec<BranchStep>,
    /// per stream (0 the device's): the newest launch on it
    last_on: Vec<Option<usize>>,
    /// the launch whose event is not recorded yet
    open: Option<usize>,
    /// the newest launch of which nothing was declared: everything after waits for it
    barrier: Option<usize>,
}

struct BranchStep {
    regions: Option<Vec<Region>>,
    stream: usize,
    event: Option<cudarc::driver::CudaEvent>,
}

impl BranchRec {
    fn stream(&self, k: usize) -> &Arc<CudaStream> {
        if k == 0 { &self.main } else { &self.side[k - 1] }
    }

    /// Record the event that follows the launch last placed.
    fn close(&mut self) -> Result<()> {
        if let Some(i) = self.open.take() {
            let ev = self.stream(self.steps[i].stream).record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(|e| anyhow!("cuda event record: {e:?}"))?;
            self.steps[i].event = Some(ev);
        }
        Ok(())
    }
}

/// NVRTC has no default search path. OJAS_CUDA_INCLUDE (':'-separated)
/// wins; then the toolkit's include dir from CUDA_HOME / CUDA_PATH; then the toolkit found
/// under `/usr/local` (`cuda`, else the newest `cuda-<version>`) that holds `cuda_fp16.h`.
pub(crate) fn include_paths() -> Vec<String> {
    match std::env::var("OJAS_CUDA_INCLUDE") {
        Ok(p) => p.split(':').filter(|s| !s.is_empty()).map(String::from).collect(),
        Err(_) => ["CUDA_HOME", "CUDA_PATH"]
            .iter()
            .find_map(|k| std::env::var(k).ok())
            .map(|root| vec![format!("{root}/include")])
            .or_else(|| discover_toolkit(std::path::Path::new("/usr/local")).map(|d| vec![d]))
            .unwrap_or_default(),
    }
}

/// The include directory of the toolkit under `parent`: `cuda/include` when it holds
/// `cuda_fp16.h`, else the highest-versioned `cuda-<major>.<minor>/include` that does.
fn discover_toolkit(parent: &std::path::Path) -> Option<String> {
    let has_header = |dir: &std::path::Path| dir.join("include/cuda_fp16.h").is_file();
    let version = |name: &str| -> Option<Vec<u32>> {
        name.strip_prefix("cuda-")?.split('.').map(|p| p.parse().ok()).collect()
    };
    let mut candidates: Vec<(Vec<u32>, std::path::PathBuf)> = std::fs::read_dir(parent).ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| Some((version(e.file_name().to_str()?)?, e.path())))
        .collect();
    candidates.sort();
    let default = parent.join("cuda");
    std::iter::once(default).chain(candidates.into_iter().rev().map(|(_, p)| p))
        .find(|dir| has_header(dir))
        .map(|dir| format!("{}/include", dir.display()))
}

/// Static properties of a device (`CudaGpu::properties`).
#[derive(Debug, Clone)]
pub struct DeviceProps {
    pub name: String,
    pub memory_bytes: usize,
    pub multiprocessors: usize,
    pub compute_capability: (u32, u32),
}

impl CudaGpu {
    /// Number of CUDA devices (0 when the driver is absent).
    pub fn device_count() -> Result<usize> {
        match driver()? {
            Driver::Cuda => Ok(CudaContext::device_count().map_err(|e| anyhow!("CUDA unavailable: {e:?}"))? as usize),
            #[cfg(target_os = "linux")]
            Driver::Own => crate::own::device_count(),
        }
    }

    /// Whether this process runs on Ojas's own driver (`OJAS_CUDA_DRIVER=own`), under which
    /// libcuda and libraries that need it must not be used.
    pub fn uses_own_driver() -> bool {
        match driver() {
            Ok(Driver::Cuda) | Err(_) => false,
            #[cfg(target_os = "linux")]
            Ok(Driver::Own) => true,
        }
    }

    /// The libcuda driver, for what only it does.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    fn libcuda(&self, what: &str) -> Result<&Libcuda> {
        match &self.imp {
            Imp::Cuda(c) => Ok(c),
            #[cfg(target_os = "linux")]
            Imp::Own(_) => Err(not_own(what)),
        }
    }

    /// Name, memory, SM count and compute capability of this device.
    pub fn properties(&self) -> Result<DeviceProps> {
        match &self.imp {
            Imp::Cuda(c) => c.properties(),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.properties(),
        }
    }

    /// Open device `ordinal`. Errors with a clear message when the CUDA driver library is
    /// absent (a macOS host, for instance); the crate itself always builds.
    pub fn new(ordinal: usize) -> Result<Self> {
        let imp = match driver()? {
            Driver::Cuda => Imp::Cuda(Libcuda::new(ordinal)?),
            #[cfg(target_os = "linux")]
            Driver::Own => Imp::Own(OwnGpu::new(ordinal, include_paths())?),
        };
        let caps = Caps {
            tier: Tier::A,
            f16_compute: true,
            simd_width: 32,
            unified_memory: false,
            max_buffer: usize::MAX,
            features: vec!["cuda_graphs", "kv_context_shift"],
        };
        Ok(CudaGpu { imp, caps })
    }
}

impl Libcuda {
    fn properties(&self) -> Result<DeviceProps> {
        use cudarc::driver::sys::CUdevice_attribute::*;
        let at = |a| self.ctx.attribute(a).map_err(|e| anyhow!("cuda attribute: {e:?}"));
        let memory_bytes = unsafe { cudarc::driver::result::device::total_mem(self.ctx.cu_device()) }.map_err(|e| anyhow!("cuda total_mem: {e:?}"))?;
        Ok(DeviceProps {
            name: self.ctx.name().map_err(|e| anyhow!("cuda name: {e:?}"))?,
            memory_bytes,
            multiprocessors: at(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize,
            compute_capability: (at(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? as u32, at(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)? as u32),
        })
    }

    fn new(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal).map_err(|e| {
            anyhow!(
                "CUDA unavailable (driver dlopen/init failed: {e:?}). \
                 ojas-cuda compiles everywhere but runs only on a machine with an \
                 NVIDIA driver; on this host use ojas-metal or ojas-cpu."
            )
        })?;
        // Every submit synchronises its stream, so cudarc's per-buffer event
        // tracking only adds cross-stream waits — which also make stream
        // capture (CUDA Graphs) fail. OJAS_CUDA_EVENT_TRACKING=1 keeps it.
        if !std::env::var("OJAS_CUDA_EVENT_TRACKING").is_ok_and(|v| v == "1") {
            // SAFETY: buffers are only used on this device's own stream, which every submit waits for
            unsafe { ctx.disable_event_tracking() };
        }
        // Own stream per CudaGpu so independent executors / pipelines overlap on
        // the device (the legacy default stream serializes everything).
        let stream = if std::env::var("OJAS_CUDA_DEFAULT_STREAM").is_ok_and(|v| v == "1") {
            ctx.default_stream()
        } else {
            ctx.new_stream().map_err(|e| anyhow!("cuda new_stream: {e:?}"))?
        };
        // sm arch for NVRTC: the device's own compute capability; override
        // with OJAS_CUDA_ARCH (e.g. "sm_89").
        let arch: &'static str = match std::env::var("OJAS_CUDA_ARCH") {
            Ok(a) => Box::leak(a.into_boxed_str()),
            Err(_) => {
                use cudarc::driver::sys::CUdevice_attribute::*;
                let cc = |a| ctx.attribute(a).map_err(|e| anyhow!("cuda attribute: {e:?}"));
                let (major, minor) = (cc(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?, cc(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?);
                // Blackwell's FP4 tensor forms exist only for the exact chip
                if (major, minor) == (12, 0) { "sm_120a" } else { Box::leak(format!("sm_{major}{minor}").into_boxed_str()) }
            }
        };
        Ok(Libcuda { ctx, stream, modules: Mutex::new(HashMap::new()), funcs: Mutex::new(HashMap::new()), arch, include_paths: include_paths(), ordinal,
            width: std::env::var("OJAS_GRAPH_BRANCHES").ok().and_then(|v| v.parse::<usize>().ok()).map_or(4, |w| if (2..=8).contains(&w) { w } else { 0 }),
            side: Mutex::new(Vec::new()), active: AtomicUsize::new(0), branch: Mutex::new(None) })
    }

    /// Compile (NVRTC) and load `source`, once per process per device: every CudaGpu on the
    /// same device shares the primary context, so modules are shared too (a pipeline may plan a
    /// dozen executors on one device).
    fn compile(&self, source: &str, keep: bool) -> Result<Arc<CudaModule>> {
        // keyed by the source itself, not a hash of it: two sources can never share a kernel
        type Modules = HashMap<(usize, &'static str), HashMap<String, Arc<CudaModule>>>;
        static CACHE: std::sync::OnceLock<Mutex<Modules>> = std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        let device = (self.ordinal, self.arch);
        if let Some(m) = cache.lock().unwrap().get(&device).and_then(|m| m.get(source)) {
            return Ok(m.clone());
        }
        // compiled without the lock: it takes seconds
        let m = self.compile_uncached(source, keep)?;
        Ok(cache.lock().unwrap().entry(device).or_default().entry(source.to_string()).or_insert(m).clone())
    }

    fn compile_uncached(&self, source: &str, keep: bool) -> Result<Arc<CudaModule>> {
        let opts = CompileOptions {
            arch: Some(self.arch),
            include_paths: self.include_paths.clone(),
            ..Default::default()
        };
        // with OJAS_CUDA_WATCHDOG set, kernel loops that check it abort after about a second
        let watched;
        let source = if std::env::var_os("OJAS_CUDA_WATCHDOG").is_some() {
            watched = format!("#define OJAS_WATCHDOG 1\n{source}");
            watched.as_str()
        } else {
            source
        };
        // experiment: load NVRTC's own machine code, as the own driver does, instead of PTX
        // that the installed driver compiles with its newer ptxas
        // A kernel pack that has this kernel for this architecture is used without a compiler:
        // the same machine code the own driver loads.
        if std::env::var("OJAS_CUDA_CUBIN").is_ok_and(|v| v == "1") || crate::kernel_cache::from_pack(source, self.arch).is_some() {
            return self.load_cubin(source, keep);
        }
        let ptx = crate::kernel_cache::ptx(keep, source, opts)?;
        self.ctx.load_module(ptx).map_err(|e| anyhow!("module load failed: {e:?}"))
    }

    /// `source` compiled by NVRTC to this architecture's binary and loaded. cudarc loads
    /// binaries from files only: one of our own, in a fresh private directory.
    fn load_cubin(&self, source: &str, keep: bool) -> Result<Arc<CudaModule>> {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let binary = crate::kernel_cache::cubin(keep, source, self.arch, &self.include_paths)?;
        let dir = std::env::temp_dir().join(format!("ojas-cubin-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        // fails if the name exists, so nobody else's file is loaded
        std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let file = dir.join("module.cubin");
        let loaded = std::fs::write(&file, binary).map_err(anyhow::Error::from).and_then(|()| {
            self.ctx.load_module(cudarc::nvrtc::Ptx::from_file(&file)).map_err(|e| anyhow!("module load failed: {e:?}"))
        });
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_dir(&dir);
        loaded
    }

    fn func(&self, name: &str) -> Result<CudaFunction> {
        self.funcs
            .lock()
            .unwrap()
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("kernel '{name}' not loaded — ensure_family first"))
    }

    /// `KernelRuntime::ensure_family`.
    fn ensure_family(&self, family: &str) -> Result<()> {
        let src = crate::kernels::family_source(family)
            .ok_or_else(|| anyhow!("family '{family}' has no CUDA dialect"))?;
        // kept on disk: a process that opens a model would otherwise compile for seconds
        let module = self.compile(src, true)?;
        let mut funcs = self.funcs.lock().unwrap();
        for name in crate::kernels::all_names() {
            if crate::kernels::family_of(name) != Some(family) {
                continue;
            }
            let f = module
                .load_function(name)
                .with_context(|| format!("family '{family}' compiled but entry '{name}' missing"))?;
            funcs.insert(name.to_string(), f);
        }
        self.modules.lock().unwrap().insert(format!("family:{family}"), module);
        Ok(())
    }

    fn pipeline(&self, source: &str, entry: &str, keep: bool) -> Result<CudaFunction> {
        // found by the whole source, some microseconds: callers keep the kernel, none asks for it
        // at every launch
        let module = self.compile(source, keep)?;
        module.load_function(entry).with_context(|| format!("entry '{entry}' not in module"))
    }

    /// The stream launches go to.
    fn cur(&self) -> Arc<CudaStream> {
        match self.active.load(AtomicOrdering::Relaxed) {
            0 => self.stream.clone(),
            k => self.side.lock().unwrap()[k - 1].clone(),
        }
    }

    /// Make the extra streams (before recording starts).
    fn branches_prepare(&self) -> Result<()> {
        if self.width < 2 {
            return Ok(());
        }
        let mut side = self.side.lock().unwrap();
        while side.len() < self.width - 1 {
            side.push(self.stream.fork().map_err(|e| anyhow!("cuda fork stream: {e:?}"))?);
        }
        Ok(())
    }

    /// Recording has begun on the device's stream.
    fn branches_start(&self) -> Result<()> {
        if self.width < 2 {
            return Ok(());
        }
        let side = self.side.lock().unwrap().clone();
        let fork = self.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)).map_err(|e| anyhow!("cuda event record: {e:?}"))?;
        let n = side.len() + 1;
        *self.branch.lock().unwrap() = Some(BranchRec {
            main: self.stream.clone(), joined: vec![false; side.len()], side, fork, steps: Vec::new(), last_on: vec![None; n], open: None, barrier: None,
        });
        Ok(())
    }

    /// Recording ends: everything on the extra streams is waited for by the device's stream.
    fn branches_finish(&self) -> Result<()> {
        self.active.store(0, AtomicOrdering::Relaxed);
        let Some(mut b) = self.branch.lock().unwrap().take() else { return Ok(()) };
        b.close()?;
        for k in 1..=b.side.len() {
            if b.joined[k - 1] {
                let ev = b.side[k - 1].record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)).map_err(|e| anyhow!("cuda event record: {e:?}"))?;
                self.stream.wait(&ev).map_err(|e| anyhow!("cuda stream wait: {e:?}"))?;
            }
        }
        Ok(())
    }

    /// The next launches touch `spans` (`None`: not known): put them on a stream where they run
    /// beside the launches they do not conflict with, after those they do.
    fn branches_declare(&self, spans: Option<&[Span<'_, CuBuf>]>) -> Result<()> {
        let mut guard = self.branch.lock().unwrap();
        let Some(b) = guard.as_mut() else { return Ok(()) };
        b.close()?;
        let regions = match spans {
            None => None,
            Some(spans) => Some(spans.iter().map(|s| {
                let at = self.device_ptr(s.buf.cuda()?) + s.start;
                Ok(Region { start: at, end: at + s.len, lanes: s.lanes, write: s.write })
            }).collect::<Result<Vec<_>>>()?),
        };
        let i = b.steps.len();
        let n = b.last_on.len();
        // the newest launch each stream holds that this one must follow
        let mut dep: Vec<Option<usize>> = vec![None; n];
        let mut note = |dep: &mut Vec<Option<usize>>, steps: &[BranchStep], j: usize| {
            let s = steps[j].stream;
            dep[s] = Some(dep[s].map_or(j, |d| d.max(j)));
        };
        match &regions {
            None => {
                for s in 0..n {
                    if let Some(j) = b.last_on[s] {
                        note(&mut dep, &b.steps, j);
                    }
                }
            }
            Some(r) => {
                if let Some(f) = b.barrier {
                    note(&mut dep, &b.steps, f);
                }
                for j in b.barrier.map_or(0, |f| f + 1)..i {
                    let hit = match &b.steps[j].regions {
                        None => true,
                        Some(o) => conflict(r, o),
                    };
                    if hit {
                        note(&mut dep, &b.steps, j);
                    }
                }
            }
        }
        let s = if regions.is_none() {
            0
        } else {
            // on the stream of the newest launch it follows if that is still the newest there
            let newest = dep.iter().enumerate().filter_map(|(s, d)| d.map(|j| (j, s))).max();
            match newest {
                Some((j, s)) if b.last_on[s] == Some(j) => s,
                _ => (0..n).min_by_key(|&s| b.last_on[s].map_or(-1i64, |j| j as i64)).unwrap(),
            }
        };
        let stream = b.stream(s).clone();
        if s > 0 && !b.joined[s - 1] {
            stream.wait(&b.fork).map_err(|e| anyhow!("cuda stream wait: {e:?}"))?;
            b.joined[s - 1] = true;
        }
        for t in 0..n {
            if t != s {
                if let Some(j) = dep[t] {
                    let ev = b.steps[j].event.as_ref().expect("an earlier launch has its event");
                    stream.wait(ev).map_err(|e| anyhow!("cuda stream wait: {e:?}"))?;
                }
            }
        }
        if regions.is_none() {
            b.barrier = Some(i);
        }
        b.steps.push(BranchStep { regions, stream: s, event: None });
        b.last_on[s] = Some(i);
        b.open = Some(i);
        self.active.store(s, AtomicOrdering::Relaxed);
        Ok(())
    }

    fn device_ptr(&self, bytes: &CudaSlice<u8>) -> u64 {
        use cudarc::driver::DevicePtr;
        let (p, _sync) = bytes.device_ptr(&self.stream);
        p
    }

    fn bind_thread(&self) -> Result<()> {
        self.ctx.bind_to_thread().map_err(|e| anyhow!("cuda bind_to_thread: {e:?}"))
    }

    fn sync(&self) -> Result<()> {
        self.stream.synchronize().map_err(|e| anyhow!("cuda synchronize: {e:?}"))
    }

    fn launch(
        &self,
        f: &CudaFunction,
        bufs: &[(&CuBuf, u64)],
        consts: &[u32],
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
    ) -> Result<()> {
        let views: Vec<_> = bufs.iter().map(|(b, off)| Ok(b.cuda()?.slice(*off as usize..))).collect::<Result<_>>()?;
        let cfg = LaunchConfig {
            grid_dim: (grid[0], grid[1], grid[2]),
            block_dim: (block[0], block[1], block[2]),
            shared_mem_bytes: shared_bytes,
        };
        let stream = self.cur();
        let mut lb = stream.launch_builder(f);
        for v in &views {
            lb.arg(v);
        }
        for c in consts {
            lb.arg(c);
        }
        unsafe { lb.launch(cfg) }.map_err(|e| anyhow!("launch failed: {e:?}"))?;
        Ok(())
    }
}

impl CudaGpu {
    /// Opt-in dynamic-shared dispatch for the big-tile kernels (gemm_q4_s8_mma19
    /// family: 48896 B; attention_flash_tc3: ~77 KB). Sets the max-dynamic-shared
    /// attribute under libcuda and launches with `shared_bytes`. Same arg convention as
    /// `KernelRuntime::dispatch`.
    pub fn dispatch_dyn_shared(
        &self,
        name: &str,
        bufs: &[(&CuBuf, u64)],
        consts: &[u32],
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
    ) -> Result<()> {
        use cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        let c = match &self.imp {
            Imp::Cuda(c) => c,
            #[cfg(target_os = "linux")]
            Imp::Own(g) => return g.dispatch(name, &own_args(bufs)?, consts, grid, block, shared_bytes),
        };
        let f = c.func(name)?;
        f.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes as i32)
            .map_err(|e| anyhow!("set_attribute({name}): {e:?}"))?;
        c.launch(&f, bufs, consts, grid, block, shared_bytes)
    }

    /// Raw device address of `buf` (for descriptors that point at frames
    /// living in other buffers). Stream-ordered against this CudaGpu's stream.
    ///
    /// # Panics
    /// If `buf` is of the other driver, which one process cannot make.
    /// The stream of launches, under libcuda.
    pub(crate) fn libcuda_stream(&self) -> Option<&Arc<CudaStream>> {
        match &self.imp {
            Imp::Cuda(c) => Some(&c.stream),
            #[cfg(target_os = "linux")]
            Imp::Own(_) => None,
        }
    }

    pub fn device_ptr(&self, buf: &CuBuf) -> u64 {
        match &self.imp {
            Imp::Cuda(c) => c.device_ptr(buf.cuda().expect("a libcuda buffer")),
            #[cfg(target_os = "linux")]
            Imp::Own(_) => buf.own().expect("a buffer of the own driver").address(),
        }
    }

    /// Whether recordings of this device can run independent launches together, and so want to
    /// be told what each reads and writes ([`CudaGpu::declare`]): Ojas's own driver with
    /// `OJAS_OWN_OVERLAP` set.
    pub fn declares(&self) -> bool {
        match &self.imp {
            Imp::Cuda(c) => c.width >= 2,
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.declares(),
        }
    }

    /// While recording: say what the launches enqueued from now on read and write, until the
    /// next call; `None`: not known, so nothing may run beside them. See `ojas_core::overlap`.
    /// Every byte a launch touches must be in a span, or results may be wrong.
    pub fn declare(&self, spans: Option<&[Span<'_, CuBuf>]>) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => c.branches_declare(spans),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => {
                let own = spans.map(|spans| {
                    spans.iter().map(|s| Ok(Span { buf: s.buf.own()?, start: s.start, len: s.len, lanes: s.lanes, write: s.write })).collect::<Result<Vec<_>>>()
                }).transpose()?;
                g.declare(own.as_deref())
            }
        }
    }

    /// Whether this is a consumer Blackwell card under libcuda.
    pub(crate) fn is_blackwell(&self) -> bool {
        match &self.imp {
            Imp::Cuda(c) => c.arch.starts_with("sm_120"),
            #[cfg(target_os = "linux")]
            Imp::Own(_) => false,
        }
    }

    /// Whether steps of every width should be recorded and the next weight read ahead beside the
    /// small kernels (`OJAS_STEP_GRAPHS=0/1` decides otherwise): on Blackwell, whose single
    /// launches take whole multiples of two microseconds and whose L2 holds tens of MB.
    pub fn records_steps(&self) -> bool {
        match &self.imp {
            Imp::Cuda(c) => std::env::var("OJAS_STEP_GRAPHS").map_or(c.arch.starts_with("sm_120"), |v| v != "0"),
            #[cfg(target_os = "linux")]
            Imp::Own(_) => false,
        }
    }

    /// While recording: launch what `f` does after the launches so far and beside those that
    /// follow, which do not wait for it. Returns false, without calling `f`, where a recording has
    /// one stream or has been told what its launches touch. Only for reads whose results nobody uses.
    pub fn beside(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<bool> {
        let c = match &self.imp {
            Imp::Cuda(c) => c,
            #[cfg(target_os = "linux")]
            Imp::Own(_) => return Ok(false),
        };
        {
            let mut guard = c.branch.lock().unwrap();
            let Some(b) = guard.as_mut() else { return Ok(false) };
            if b.side.is_empty() || !b.steps.is_empty() { return Ok(false); }
            if !b.joined[0] {
                b.side[0].wait(&b.fork).map_err(|e| anyhow!("cuda stream wait: {e:?}"))?;
                b.joined[0] = true;
            }
            follow(&b.side[0], &follows(&b.main)?)?;
        }
        c.active.store(1, AtomicOrdering::Relaxed);
        let r = f();
        c.active.store(0, AtomicOrdering::Relaxed);
        // the side stream forgets the launch: neither the next one nor the end waits for it
        let guard = c.branch.lock().unwrap();
        if let Some(b) = guard.as_ref() { follow(&b.side[0], &follows(&b.main)?)?; }
        r.map(|()| true)
    }

    /// While recording: let the next launch start before the one it follows has ended. Its kernel
    /// must run `WAIT_FOR_LAST` ([`crate::kernels::OVERLAP`]) on every path before it reads what an
    /// earlier launch wrote and before it writes anything, or results are wrong; and the kernel
    /// before it should run `LET_NEXT_START`. Returns false, and the launch is an ordinary one,
    /// outside a recording, before sm_90, or where the launch follows anything but one kernel.
    pub fn overlap_next(&self) -> Result<bool> {
        let c = match &self.imp {
            Imp::Cuda(c) => c,
            #[cfg(target_os = "linux")]
            Imp::Own(_) => return Ok(false),
        };
        if c.arch.strip_prefix("sm_").and_then(|a| a.parse::<u32>().ok()).map_or(true, |a| a < 90) { return Ok(false); }
        overlap(&c.cur())
    }

    /// Zero `len` bytes of `buf` from byte offset `off`, in stream order.
    pub fn zero_bytes(&self, buf: &CuBuf, off: usize, len: usize) -> Result<()> {
        if len == 0 { return Ok(()); }
        match &self.imp {
            Imp::Cuda(c) => {
                let rc = unsafe { cudarc::driver::sys::cuMemsetD8Async(c.device_ptr(buf.cuda()?) + off as u64, 0, len, c.cur().cu_stream()) };
                ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemsetD8Async: {rc:?}");
                Ok(())
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.zero_bytes(buf.own()?, off, len),
        }
    }

    /// Zero bytes `range` of `buf` through cudarc's checked memset, in stream order.
    pub(crate) fn clear(&self, buf: &mut CuBuf, range: std::ops::Range<usize>) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => c.stream.memset_zeros(&mut buf.cuda_mut()?.slice_mut(range)).map_err(|e| anyhow!("cuda memset: {e:?}")),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.zero_bytes(buf.own()?, range.start, range.len()),
        }
    }

    /// Copy `out.len()` bytes from a raw device address (e.g. a decoder frame). libcuda only.
    pub fn read_ptr(&self, ptr: u64, out: &mut [u8]) -> Result<()> {
        let c = self.libcuda("reading a raw device address (decoder frames)")?;
        c.bind_thread()?;
        c.stream.synchronize().map_err(|e| anyhow!("cuda sync: {e:?}"))?;
        let rc = unsafe { cudarc::driver::sys::cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut _, ptr, out.len()) };
        if rc != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            anyhow::bail!("cuMemcpyDtoH: {rc:?}");
        }
        Ok(())
    }

    /// Driver context / stream handles and thread binding, for driver-level
    /// clients such as the NVDEC decoder. libcuda only.
    ///
    /// # Panics
    /// On Ojas's own driver, which has no such handles: call [`Self::bind_thread`] first,
    /// which returns an error there.
    pub fn cu_ctx(&self) -> cudarc::driver::sys::CUcontext {
        self.libcuda("a CUDA context handle").unwrap_or_else(|e| panic!("{e}")).ctx.cu_ctx()
    }
    /// See [`Self::cu_ctx`].
    pub fn cu_stream(&self) -> cudarc::driver::sys::CUstream {
        self.libcuda("a CUDA stream handle").unwrap_or_else(|e| panic!("{e}")).stream.cu_stream()
    }
    pub fn bind_thread(&self) -> Result<()> {
        self.libcuda("binding a CUDA context to the thread (NVDEC and other libcuda clients)")?.bind_thread()
    }

    /// An allocator of page-locked chunks that can be called from any thread, or `None` when this
    /// device kind cannot hand one out without `&self`. Used by caches that grow and shrink in
    /// the background.
    pub fn host_pinned_maker(&self) -> Option<Box<dyn Fn(usize) -> Result<PinnedBuf> + Send + Sync>> {
        match &self.imp {
            Imp::Cuda(c) => {
                let ctx = c.ctx.clone();
                Some(Box::new(move |len: usize| {
                    ctx.bind_to_thread().map_err(|e| anyhow!("cuda bind_to_thread: {e:?}"))?;
                    // SAFETY: a plain page-locked allocation; CudaPinned frees it.
                    let ptr = unsafe { cudarc::driver::result::malloc_host(len.max(1), cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP) }
                        .map_err(|e| anyhow!("cuda malloc_host({len}): {e:?}"))? as *mut u8;
                    Ok(PinnedBuf(Pinned::Cuda(CudaPinned { ptr, len, ctx: ctx.clone() })))
                }))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(_) => None,
        }
    }

    /// `len` bytes of page-locked host memory that copies reach at full link speed and in
    /// stream order, and kernels address directly ([`Self::host_device_ptr`]). Unlike
    /// [`Self::alloc_pinned`] it is cached, not write-combined, so the host reads it back at
    /// memory speed.
    pub fn alloc_host_pinned(&self, len: usize) -> Result<PinnedBuf> {
        match &self.imp {
            Imp::Cuda(c) => {
                c.bind_thread()?;
                // SAFETY: a plain page-locked allocation, mapped into the device's address space;
                // CudaPinned frees it.
                let ptr = unsafe { cudarc::driver::result::malloc_host(len.max(1), cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP) }
                    .map_err(|e| anyhow!("cuda malloc_host({len}): {e:?}"))? as *mut u8;
                Ok(PinnedBuf(Pinned::Cuda(CudaPinned { ptr, len, ctx: c.ctx.clone() })))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Ok(PinnedBuf(Pinned::Own(g.alloc_host(len)?))),
        }
    }

    /// The address kernels reach `buf` at.
    pub fn host_device_ptr(&self, buf: &PinnedBuf) -> Result<u64> {
        match &self.imp {
            Imp::Cuda(c) => {
                let host = buf.cuda()?;
                c.bind_thread()?;
                let mut d: cudarc::driver::sys::CUdeviceptr = 0;
                // SAFETY: host came from alloc_host_pinned with CU_MEMHOSTALLOC_DEVICEMAP.
                let rc = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, host.ptr as *mut std::ffi::c_void, 0) };
                ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer: {rc:?}");
                Ok(d)
            }
            #[cfg(target_os = "linux")]
            Imp::Own(_) => Ok(buf.own()?.device_address()),
        }
    }

    /// Copy `len` bytes of `src` at `src_off` into `dst` at `dst_off`, in stream order.
    pub fn copy_h2d(&self, dst: &CuBuf, dst_off: usize, src: &PinnedBuf, src_off: usize, len: usize) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => {
                let src = src.cuda()?;
                ensure!(src_off + len <= src.len && dst_off + len <= dst.len(), "host-to-device copy out of bounds");
                // SAFETY: both ranges are in bounds; the pinned memory outlives the copy because the
                // caller synchronizes before freeing or rewriting it.
                let rc = unsafe {
                    cudarc::driver::sys::cuMemcpyHtoDAsync_v2(c.device_ptr(dst.cuda()?) + dst_off as u64,
                        src.ptr.add(src_off) as *const std::ffi::c_void, len, c.stream.cu_stream())
                };
                ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemcpyHtoDAsync: {rc:?}");
                Ok(())
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.copy_h2d(dst.own()?, dst_off, src.own()?, src_off, len),
        }
    }

    /// Copy `len` bytes of `src` at `src_off` into `dst` at `dst_off`, in stream order.
    pub fn copy_d2h(&self, dst: &mut PinnedBuf, dst_off: usize, src: &CuBuf, src_off: usize, len: usize) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => {
                let dst = dst.cuda()?;
                ensure!(dst_off + len <= dst.len && src_off + len <= src.len(), "device-to-host copy out of bounds");
                // SAFETY: as in copy_h2d.
                let rc = unsafe {
                    cudarc::driver::sys::cuMemcpyDtoHAsync_v2(dst.ptr.add(dst_off) as *mut std::ffi::c_void,
                        c.device_ptr(src.cuda()?) + src_off as u64, len, c.stream.cu_stream())
                };
                ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoHAsync: {rc:?}");
                Ok(())
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.copy_d2h(dst.own_mut()?, dst_off, src.own()?, src_off, len),
        }
    }

    /// `(free, total)` device memory in bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        match &self.imp {
            Imp::Cuda(c) => {
                c.bind_thread()?;
                cudarc::driver::result::mem_get_info().map_err(|e| anyhow!("cuda mem_get_info: {e:?}"))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.mem_info(),
        }
    }

    /// Raw bytes to a new device buffer (u8 frames, u32 tables, packed f16).
    pub fn upload_bytes(&self, data: &[u8]) -> Result<CuBuf> {
        match &self.imp {
            Imp::Cuda(c) => {
                let bytes = c.stream.memcpy_stod(data).map_err(|e| anyhow!("cuda upload_bytes: {e:?}"))?;
                Ok(CuBuf::libcuda(bytes, false))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Ok(CuBuf::own_driver(g.upload_bytes(data)?, false)),
        }
    }

    /// A new buffer of `len` bytes that `fill(offset, out)` writes, as from a file. Ojas's own
    /// driver calls it for pieces, from several threads, straight into the memory it copies
    /// from; under libcuda it is called once, for all of it.
    pub(crate) fn upload_with(&self, len: usize, fill: &(dyn Fn(usize, &mut [u8]) -> Result<()> + Sync)) -> Result<CuBuf> {
        #[cfg(target_os = "linux")]
        if let Imp::Own(g) = &self.imp {
            return Ok(CuBuf::own_driver(g.upload_with(len, fill)?, false));
        }
        let mut data = vec![0u8; len];
        fill(0, &mut data)?;
        self.upload_bytes(&data)
    }

    /// Page-locked host staging buffer, to be filled before it is copied from. Write-combined
    /// under libcuda; the own driver's is cached.
    ///
    /// Needed by streamed experts: on Apple the weights the GPU reads are already in unified
    /// memory, but on NVIDIA every gathered expert crosses PCIe, and a pageable source forces
    /// the driver to stage through its own pinned bounce buffer, roughly halving bandwidth and
    /// preventing overlap with compute.
    pub fn alloc_pinned(&self, len: usize) -> Result<StagingBuf> {
        match &self.imp {
            // SAFETY: the contents are uninitialised until written, which is why cudarc marks
            // this unsafe; every caller here fills the slice before copying it.
            Imp::Cuda(c) => Ok(StagingBuf(Staging::Cuda(
                unsafe { c.ctx.alloc_pinned::<u8>(len.max(1)) }.map_err(|e| anyhow!("cuda alloc_pinned({len}): {e:?}"))?,
            ))),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Ok(StagingBuf(Staging::Own(g.alloc_host(len)?))),
        }
    }

    /// Copy a pinned host slice into an existing device buffer on this stream, without waiting.
    /// Pair it with [`CudaGpu::sync`] (or a dependent kernel on the same stream) before reading.
    /// The own driver waits for the copy.
    pub fn upload_pinned_async(&self, src: &StagingBuf, dst: &mut CuBuf) -> Result<()> {
        match (&self.imp, &src.0) {
            (Imp::Cuda(c), Staging::Cuda(src)) => c.stream.memcpy_htod(src, dst.cuda_mut()?).map_err(|e| anyhow!("cuda async htod: {e:?}")),
            #[cfg(target_os = "linux")]
            (Imp::Own(g), Staging::Own(src)) => g.copy_h2d(dst.own()?, 0, src, 0, src.len()),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    /// Copy pinned staging into `dst` starting at `offset` bytes — the expert-cache slot write.
    /// Stream-ordered under libcuda; the own driver waits for it.
    pub fn upload_pinned_at(&self, src: &StagingBuf, dst: &mut CuBuf, offset: usize) -> Result<()> {
        match (&self.imp, &src.0) {
            (Imp::Cuda(c), Staging::Cuda(src)) => {
                let len = src.len();
                let mut view = dst.cuda_mut()?.slice_mut(offset..offset + len);
                c.stream.memcpy_htod(src, &mut view).map_err(|e| anyhow!("cuda htod at {offset}: {e:?}"))
            }
            #[cfg(target_os = "linux")]
            (Imp::Own(g), Staging::Own(src)) => g.copy_h2d(dst.own()?, offset, src, 0, src.len()),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    /// Blocks of `block_size` threads of a compiled kernel that fit on one SM at once (what
    /// its registers and shared memory allow), for the kernel benches. libcuda answers for
    /// itself; on Ojas's own driver it is worked out from the cubin.
    pub fn blocks_per_sm(&self, name: &str, block_size: u32) -> Result<u32> {
        let c = match &self.imp {
            Imp::Cuda(c) => c,
            #[cfg(target_os = "linux")]
            Imp::Own(g) => return g.blocks_per_sm(name, block_size),
        };
        c.func(name)?.occupancy_max_active_blocks_per_multiprocessor(block_size, 0, None).map_err(|e| anyhow!("occupancy: {e:?}"))
    }

    /// An event to time spans of launches with: [`Self::record`] one before and one after,
    /// then ask for [`Self::elapsed_ms`] between them.
    pub fn new_event(&self) -> Result<GpuEvent> {
        match &self.imp {
            Imp::Cuda(c) => Ok(GpuEvent(Event::Cuda(
                c.ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| anyhow!("cuda event: {e:?}"))?,
            ))),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Ok(GpuEvent(Event::Own(g.new_event()?))),
        }
    }

    /// Record `event` here, in stream order.
    pub fn record(&self, event: &mut GpuEvent) -> Result<()> {
        match (&self.imp, &mut event.0) {
            (Imp::Cuda(c), Event::Cuda(e)) => e.record(&c.stream).map_err(|e| anyhow!("cuda event record: {e:?}")),
            #[cfg(target_os = "linux")]
            (Imp::Own(g), Event::Own(e)) => g.record(e),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    /// A new event, recorded here.
    pub fn record_event(&self) -> Result<GpuEvent> {
        let mut event = self.new_event()?;
        self.record(&mut event)?;
        Ok(event)
    }

    /// Milliseconds of GPU time between two recorded events; waits for `end`.
    pub fn elapsed_ms(&self, start: &GpuEvent, end: &GpuEvent) -> Result<f64> {
        match (&self.imp, &start.0, &end.0) {
            (Imp::Cuda(_), Event::Cuda(start), Event::Cuda(end)) => {
                end.synchronize().map_err(|e| anyhow!("cuda event sync: {e:?}"))?;
                Ok(start.elapsed_ms(end).map_err(|e| anyhow!("cuda event time: {e:?}"))? as f64)
            }
            #[cfg(target_os = "linux")]
            (Imp::Own(g), Event::Own(start), Event::Own(end)) => g.elapsed_ms(start, end),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    /// `dispatch` bracketed by timing events when `prof` is on (`OJAS_CUDA_PROFILE=1`).
    pub fn dispatch_profiled(&self, prof: &KernelProfile, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32],
                             grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        // the own driver cannot time launches that are only being recorded
        let capturing = match &self.imp {
            Imp::Cuda(_) => false,
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.capturing(),
        };
        if capturing || prof.launches.borrow().is_none() {
            return self.dispatch_named(name, bufs, consts, grid, block);
        }
        let start = self.record_event()?;
        self.dispatch_named(name, bufs, consts, grid, block)?;
        let end = self.record_event()?;
        let full = {
            let mut guard = prof.launches.borrow_mut();
            let launches = guard.as_mut().expect("on");
            launches.push((name.to_string(), start, end));
            launches.len() >= PROFILE_EVENTS
        };
        if full {
            prof.fold(self);
        }
        Ok(())
    }

    fn dispatch_named(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        let shared = crate::kernels::dynamic_shared(name);
        if shared > 0 {
            return self.dispatch_dyn_shared(name, bufs, consts, grid, block, shared);
        }
        match &self.imp {
            Imp::Cuda(c) => {
                let f = c.func(name)?;
                c.launch(&f, bufs, consts, grid, block, 0)
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.dispatch(name, &own_args(bufs)?, consts, grid, block, 0),
        }
    }
}

/// A point in a device's stream of launches, from [`CudaGpu::new_event`].
pub struct GpuEvent(Event);

enum Event {
    Cuda(cudarc::driver::CudaEvent),
    #[cfg(target_os = "linux")]
    Own(OwnEvent),
}

/// Launches whose timing events are held before they are folded into the totals. Every event
/// is a driver resource: holding one pair per launch over a long run exhausts the driver.
const PROFILE_EVENTS: usize = 4096;

/// GPU time per kernel name, from stream events around every launch; on with
/// `OJAS_CUDA_PROFILE=1`, reported and cleared by [`KernelProfile::report`].
pub struct KernelProfile {
    launches: std::cell::RefCell<Option<Vec<(String, GpuEvent, GpuEvent)>>>,
    /// Milliseconds and launches per kernel name, of the launches already folded.
    totals: std::cell::RefCell<HashMap<String, (f64, usize)>>,
}

impl KernelProfile {
    pub fn from_env() -> Self {
        KernelProfile {
            launches: std::cell::RefCell::new(std::env::var("OJAS_CUDA_PROFILE").is_ok().then(Vec::new)),
            totals: std::cell::RefCell::new(HashMap::new()),
        }
    }

    /// Whether launches are being timed.
    pub fn on(&self) -> bool { self.launches.borrow().is_some() }

    /// Start or stop timing launches, whatever the environment said.
    pub fn enable(&self, on: bool) { *self.launches.borrow_mut() = on.then(Vec::new); }

    /// Count what `f` launches under `name`, for launches that do not go through
    /// `dispatch_profiled`.
    pub(crate) fn span<T>(&self, gpu: &CudaGpu, name: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.launches.borrow().is_none() {
            return f();
        }
        let start = gpu.record_event()?;
        let out = f()?;
        let end = gpu.record_event()?;
        if let Some(launches) = self.launches.borrow_mut().as_mut() {
            launches.push((name.to_string(), start, end));
        }
        Ok(out)
    }

    /// Wait for the held launches, add their times to the totals and release their events.
    fn fold(&self, gpu: &CudaGpu) {
        let mut guard = self.launches.borrow_mut();
        let Some(launches) = guard.as_mut() else { return };
        let _ = gpu.sync();
        let mut totals = self.totals.borrow_mut();
        for (name, start, end) in launches.drain(..) {
            let e = totals.entry(name).or_insert((0.0, 0));
            e.0 += gpu.elapsed_ms(&start, &end).unwrap_or(0.0);
            e.1 += 1;
        }
    }

    /// Print the time per kernel since the last report, most first, to stderr.
    pub fn report(&self, gpu: &CudaGpu, what: &str) {
        if self.launches.borrow().is_none() { return; }
        self.fold(gpu);
        let by_name = std::mem::take(&mut *self.totals.borrow_mut());
        let mut rows: Vec<(String, (f64, usize))> = by_name.into_iter().collect();
        rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let total: f64 = rows.iter().map(|r| r.1 .0).sum();
        eprintln!("cuda profile {what}: {total:.1} ms in kernels");
        for (name, (ms, n)) in rows {
            eprintln!("  {name:<24} {ms:>8.2} ms  {n:>5} launches  {:>6.1}%", 100.0 * ms / total);
        }
    }
}

impl CudaGpu {
    /// Make the host thread sleep, not spin, while it waits on the card: no CPU burnt in a
    /// wait, a few tens of microseconds more to wake. Where the driver refuses, nothing changes.
    pub fn set_blocking_sync(&self) -> bool {
        match &self.imp {
            Imp::Cuda(c) => c.ctx.set_blocking_synchronize().is_ok(),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.set_sleepy(true).is_ok(),
        }
    }

    /// Wait for everything queued on this device's stream.
    pub fn sync(&self) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => c.sync(),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.flush(),
        }
    }

    /// Zeroed device buffer of `len` bytes.
    pub fn alloc_bytes(&self, len: usize) -> Result<CuBuf> {
        match &self.imp {
            Imp::Cuda(c) => {
                let bytes = c.stream.alloc_zeros::<u8>(len.max(1)).map_err(|e| anyhow!("cuda alloc_bytes: {e:?}"))?;
                Ok(CuBuf::libcuda(bytes, false))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Ok(CuBuf::own_driver(g.alloc_bytes(len)?, false)),
        }
    }

    /// Keep freed device memory cached in the stream-ordered pool instead of
    /// returning it to the driver at every synchronisation (the default release
    /// threshold is 0): training allocates and frees the same sizes every step.
    pub fn keep_pool_memory(&self) -> Result<()> {
        use cudarc::driver::sys;
        let c = match &self.imp {
            Imp::Cuda(c) => c,
            #[cfg(target_os = "linux")]
            Imp::Own(g) => return g.keep_pool_memory(),
        };
        unsafe {
            let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
            sys::cuDeviceGetDefaultMemPool(&mut pool, c.ctx.cu_device()).result().map_err(|e| anyhow!("default mem pool: {e:?}"))?;
            let mut threshold: u64 = u64::MAX;
            sys::cuMemPoolSetAttribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut threshold as *mut u64 as *mut std::ffi::c_void)
                .result()
                .map_err(|e| anyhow!("mem pool release threshold: {e:?}"))?;
        }
        Ok(())
    }

    /// Undo [`Self::keep_pool_memory`]: give the pool's free memory back to the driver,
    /// after waiting for queued work.
    pub fn release_pool_memory(&self) -> Result<()> {
        use cudarc::driver::sys;
        self.sync()?;
        let c = match &self.imp {
            Imp::Cuda(c) => c,
            #[cfg(target_os = "linux")]
            Imp::Own(g) => return g.release_pool_memory(),
        };
        unsafe {
            let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
            sys::cuDeviceGetDefaultMemPool(&mut pool, c.ctx.cu_device()).result().map_err(|e| anyhow!("default mem pool: {e:?}"))?;
            let mut threshold: u64 = 0;
            sys::cuMemPoolSetAttribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut threshold as *mut u64 as *mut std::ffi::c_void)
                .result()
                .map_err(|e| anyhow!("mem pool release threshold: {e:?}"))?;
            sys::cuMemPoolTrimTo(pool, 0).result().map_err(|e| anyhow!("mem pool trim: {e:?}"))?;
        }
        Ok(())
    }

    /// Device buffer of `len_f32` floats with unspecified contents — for outputs
    /// a kernel overwrites completely (skips the zero-fill memset).
    pub fn alloc_uninit(&self, len_f32: usize) -> Result<CuBuf> {
        match &self.imp {
            Imp::Cuda(c) => {
                // SAFETY: u8 has no invalid bit patterns; callers only read what a kernel wrote
                let bytes = unsafe { c.stream.alloc::<u8>(len_f32.max(1) * 4) }.map_err(|e| anyhow!("cuda alloc_uninit: {e:?}"))?;
                Ok(CuBuf::libcuda(bytes, false))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Ok(CuBuf::own_driver(g.alloc_uninit(len_f32.max(1) * 4)?, false)),
        }
    }

    /// Copy `data` into `buf` at byte offset `off` (stream-ordered: kernels
    /// enqueued afterwards see it). The host slice must stay alive until the
    /// stream reaches the copy; callers pass buffers they own for the call.
    pub fn write_bytes(&self, buf: &mut CuBuf, off: usize, data: &[u8]) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => {
                let mut dst = buf.cuda_mut()?.slice_mut(off..off + data.len());
                c.stream.memcpy_htod(data, &mut dst).map_err(|e| anyhow!("cuda write_bytes: {e:?}"))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.write_bytes(buf.own()?, off, data),
        }
    }

    /// Copy `out.len()` bytes from `buf` at byte offset `off` (synchronizes).
    pub fn read_bytes(&self, buf: &CuBuf, off: usize, out: &mut [u8]) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => {
                c.stream
                    .memcpy_dtoh(&buf.cuda()?.slice(off..off + out.len()), out)
                    .map_err(|e| anyhow!("cuda read_bytes: {e:?}"))?;
                c.stream.synchronize().map_err(|e| anyhow!("cuda sync: {e:?}"))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.read_bytes(buf.own()?, off, out),
        }
    }

    /// `Device::pipeline` through the on-disk cache of compiled kernels (`kernel_cache`).
    pub(crate) fn kept_pipeline(&self, source: &str, entry: &str) -> Result<CuPipeline> { self.pipeline_from(source, entry, true) }

    /// A kernel generated at run time (a joined chain of steps), kept on disk as the
    /// specialised convolutions are.
    pub fn generated_pipeline(&self, source: &str, entry: &str) -> Result<CuPipeline> { self.kept_pipeline(source, entry) }

    fn pipeline_from(&self, source: &str, entry: &str, keep: bool) -> Result<CuPipeline> {
        Ok(CuPipeline(match &self.imp {
            Imp::Cuda(c) => Pipe::Cuda(c.pipeline(source, entry, keep)?),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Pipe::Own(g.pipeline(source, entry, keep)?),
        }))
    }

    /// Launch a function obtained from `Device::pipeline` (ad-hoc source:
    /// probes, benches). Same argument convention as `KernelRuntime::dispatch`, with
    /// `shared_bytes` of dynamic shared memory per block.
    pub fn dispatch_pipeline(
        &self,
        f: &CuPipeline,
        bufs: &[(&CuBuf, u64)],
        consts: &[u32],
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
    ) -> Result<()> {
        match (&self.imp, &f.0) {
            (Imp::Cuda(c), Pipe::Cuda(f)) => {
                if shared_bytes > 48 * 1024 {
                    use cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
                    f.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes as i32)
                        .map_err(|e| anyhow!("set_attribute(max dynamic shared {shared_bytes}): {e:?}"))?;
                }
                c.launch(f, bufs, consts, grid, block, shared_bytes)
            }
            #[cfg(target_os = "linux")]
            (Imp::Own(g), Pipe::Own(f)) => g.dispatch_pipeline(f, &own_args(bufs)?, consts, grid, block, shared_bytes),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }
}

impl Device for CudaGpu {
    type Buf = CuBuf;
    type Pipeline = CuPipeline;
    type Enc = CuEnc;

    fn name(&self) -> String {
        match &self.imp {
            Imp::Cuda(c) => c.ctx.name().unwrap_or_else(|_| "cuda".into()),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.properties().map(|p| p.name).unwrap_or_else(|_| "cuda".into()),
        }
    }

    fn kernel_source(&self, family: &str) -> Option<&'static str> {
        crate::kernels::family_source(family)
    }

    fn pipeline(&self, source: &str, entry: &str) -> Result<Self::Pipeline> { self.pipeline_from(source, entry, false) }

    fn alloc(&self, len_f32: usize) -> Self::Buf {
        match &self.imp {
            Imp::Cuda(c) => CuBuf::libcuda(c.stream.alloc_zeros::<u8>(len_f32 * 4).expect("cuda alloc"), false),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => CuBuf::own_driver(g.alloc_bytes(len_f32 * 4).expect("own driver alloc"), false),
        }
    }

    fn upload(&self, data: &[f32]) -> Self::Buf {
        let raw: &[u8] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        match &self.imp {
            Imp::Cuda(c) => CuBuf::libcuda(c.stream.memcpy_stod(raw).expect("cuda upload"), false),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => CuBuf::own_driver(g.upload_bytes(raw).expect("own driver upload"), false),
        }
    }

    fn upload_f16(&self, data: &[f32]) -> Self::Buf {
        let h: Vec<u8> = data
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        match &self.imp {
            Imp::Cuda(c) => CuBuf::libcuda(c.stream.memcpy_stod(&h).expect("cuda upload_f16"), true),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => CuBuf::own_driver(g.upload_bytes(&h).expect("own driver upload_f16"), true),
        }
    }

    fn read(&self, buf: &Self::Buf, out: &mut [f32]) {
        let elem = if buf.f16 { 2 } else { 4 };
        let mut raw = vec![0u8; out.len() * elem];
        let n = raw.len().min(buf.len());
        match &self.imp {
            Imp::Cuda(c) => {
                c.stream
                    .memcpy_dtoh(&buf.cuda().expect("a libcuda buffer").slice(0..n), &mut raw[..n])
                    .expect("cuda read");
                c.stream.synchronize().expect("cuda sync");
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.read_bytes(buf.own().expect("a buffer of the own driver"), 0, &mut raw[..n]).expect("own driver read"),
        }
        if buf.f16 {
            for (i, o) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                *o = half::f16::from_bits(bits).to_f32();
            }
        } else {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
            }
        }
    }
}

impl KernelRuntime for CudaGpu {
    fn ensure_family(&mut self, family: &str) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) => c.ensure_family(family),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.ensure_family(family),
        }
    }

    fn has_kernel(&self, name: &str) -> bool {
        match &self.imp {
            Imp::Cuda(c) => c.funcs.lock().unwrap().contains_key(name),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.has_kernel(name),
        }
    }

    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn begin(&self) -> Self::Enc {
        match &self.imp {
            Imp::Cuda(c) => CuEnc(Some(c.stream.clone())),
            #[cfg(target_os = "linux")]
            Imp::Own(_) => CuEnc(None),
        }
    }

    fn dispatch(
        &self,
        _enc: &Self::Enc,
        name: &str,
        bufs: &[(&Self::Buf, u64)],
        consts: &[u32],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<()> {
        self.dispatch_named(name, bufs, consts, grid, block)
    }

    fn submit(&self, enc: Self::Enc) -> Result<()> {
        match &self.imp {
            Imp::Cuda(_) => enc.stream()?.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}")),
            #[cfg(target_os = "linux")]
            Imp::Own(g) => g.flush(),
        }
    }
}

impl CudaGpu {
    /// [`KernelRuntime::ensure_family`] for several families. On libcuda they are compiled at
    /// the same time, one thread each: a machine with an empty kernel cache waits for the
    /// slowest family instead of the sum (the cache is keyed by compiler and source, so threads
    /// never share an entry). The own driver loads them one by one.
    pub fn ensure_families(&mut self, families: &[&str]) -> Result<()> {
        match &self.imp {
            Imp::Cuda(c) if families.len() > 1 => {
                let results: Vec<Result<()>> = std::thread::scope(|s| {
                    let jobs: Vec<_> = families.iter().map(|f| s.spawn(move || c.ensure_family(f).with_context(|| format!("compiling CUDA family {f}")))).collect();
                    jobs.into_iter().map(|j| j.join().unwrap_or_else(|_| Err(anyhow!("a kernel compiler thread panicked")))).collect()
                });
                results.into_iter().collect()
            }
            _ => families.iter().try_for_each(|f| self.ensure_family(f).with_context(|| format!("compiling CUDA family {f}"))),
        }
    }
}

impl CudaGpu {
    /// Record what `f` enqueues on the stream into a graph (nothing runs while recording).
    pub fn capture(&self, f: &mut dyn FnMut(&CuEnc) -> Result<()>) -> Result<Option<Recorded>> {
        let t0 = std::time::Instant::now();
        let r = self.capture_inner(f);
        // `OJAS_CAPTURE_TRACE=1`: what each recording cost (the first request after a start pays for every shape it meets)
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var("OJAS_CAPTURE_TRACE").is_ok_and(|v| v == "1")) {
            eprintln!("[capture] {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        r
    }

    fn capture_inner(&self, f: &mut dyn FnMut(&CuEnc) -> Result<()>) -> Result<Option<Recorded>> {
        use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
        match &self.imp {
            Imp::Cuda(c) => {
                c.branches_prepare()?;
                c.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).map_err(|e| anyhow!("begin capture: {e:?}"))?;
                let started = c.branches_start();
                let r = match started {
                    Ok(()) => f(&CuEnc(Some(c.stream.clone()))),
                    Err(e) => Err(e),
                };
                let finished = c.branches_finish();
                let g = c.stream.end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
                r?;
                finished?;
                Ok(g.map_err(|e| anyhow!("end capture: {e:?}"))?.map(|g| Recorded(Graph::Cuda(g))))
            }
            #[cfg(target_os = "linux")]
            Imp::Own(g) => Ok(g.capture(&mut || f(&CuEnc(None)))?.map(|r| Recorded(Graph::Own(r)))),
        }
    }

    /// Queue a recorded graph on the stream and return: what is queued after it (kernels, copies back to the host, a sync) runs behind it.
    /// For a chain of graphs and reads, where the wait of each in between would only add the time to launch the next.
    pub fn replay_nowait(&self, g: &Recorded) -> Result<()> {
        match (&self.imp, &g.0) {
            (Imp::Cuda(_), Graph::Cuda(g)) => g.launch().map_err(|e| anyhow!("graph launch: {e:?}")),
            #[cfg(target_os = "linux")]
            (Imp::Own(own), Graph::Own(r)) => own.replay(r),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    /// Run a recorded graph and wait for it.
    pub fn replay(&self, g: &Recorded) -> Result<()> {
        match (&self.imp, &g.0) {
            (Imp::Cuda(c), Graph::Cuda(g)) => {
                g.launch().map_err(|e| anyhow!("graph launch: {e:?}"))?;
                c.stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))
            }
            #[cfg(target_os = "linux")]
            (Imp::Own(own), Graph::Own(r)) => own.replay(r),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }
}

/// Page-locked staging memory from [`CudaGpu::alloc_pinned`].
pub struct StagingBuf(Staging);

enum Staging {
    Cuda(cudarc::driver::PinnedHostSlice<u8>),
    #[cfg(target_os = "linux")]
    Own(OwnHost),
}

impl StagingBuf {
    pub fn len(&self) -> usize {
        match &self.0 {
            Staging::Cuda(b) => b.len(),
            #[cfg(target_os = "linux")]
            Staging::Own(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// The bytes, to fill. Not while a copy out of them may still be running.
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        match &mut self.0 {
            Staging::Cuda(b) => b.as_mut_slice().map_err(|e| anyhow!("cuda pinned memory: {e:?}")),
            #[cfg(target_os = "linux")]
            Staging::Own(b) => Ok(b.as_mut_slice()),
        }
    }
}

/// Page-locked host memory from [`CudaGpu::alloc_host_pinned`].
pub struct PinnedBuf(Pinned);

enum Pinned {
    Cuda(CudaPinned),
    #[cfg(target_os = "linux")]
    Own(OwnHost),
}

struct CudaPinned {
    ptr: *mut u8,
    len: usize,
    ctx: Arc<CudaContext>,
}

// SAFETY: the allocation is plain host memory owned by this value.
unsafe impl Send for CudaPinned {}

impl PinnedBuf {
    pub fn len(&self) -> usize {
        match &self.0 {
            Pinned::Cuda(b) => b.len,
            #[cfg(target_os = "linux")]
            Pinned::Own(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// The bytes; the caller synchronizes the stream before reading what a copy wrote.
    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            // SAFETY: ptr holds len bytes for the life of self.
            Pinned::Cuda(b) => unsafe { std::slice::from_raw_parts(b.ptr, b.len) },
            #[cfg(target_os = "linux")]
            Pinned::Own(b) => b.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.0 {
            // SAFETY: as in as_slice, and &mut self makes the access exclusive on the host.
            Pinned::Cuda(b) => unsafe { std::slice::from_raw_parts_mut(b.ptr, b.len) },
            #[cfg(target_os = "linux")]
            Pinned::Own(b) => b.as_mut_slice(),
        }
    }

    fn cuda(&self) -> Result<&CudaPinned> {
        match &self.0 {
            Pinned::Cuda(b) => Ok(b),
            #[cfg(target_os = "linux")]
            Pinned::Own(_) => Err(mixed()),
        }
    }

    #[cfg(target_os = "linux")]
    fn own(&self) -> Result<&OwnHost> {
        match &self.0 {
            Pinned::Own(b) => Ok(b),
            Pinned::Cuda(_) => Err(mixed()),
        }
    }

    #[cfg(target_os = "linux")]
    fn own_mut(&mut self) -> Result<&mut OwnHost> {
        match &mut self.0 {
            Pinned::Own(b) => Ok(b),
            Pinned::Cuda(_) => Err(mixed()),
        }
    }
}

impl Drop for CudaPinned {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        // SAFETY: ptr came from malloc_host and is freed once.
        let _ = unsafe { cudarc::driver::result::free_host(self.ptr as *mut std::ffi::c_void) };
    }
}

#[cfg(test)]
mod include_tests {
    use super::discover_toolkit;
    use std::fs;

    fn toolkit(root: &std::path::Path, name: &str) {
        fs::create_dir_all(root.join(name).join("include")).unwrap();
        fs::write(root.join(name).join("include/cuda_fp16.h"), "").unwrap();
    }

    /// With no environment variable set, the toolkit is found under the parent directory: the
    /// plain `cuda` first, else the highest version, skipping a directory without the header.
    #[test]
    fn the_toolkit_is_found_without_environment() {
        let root = std::env::temp_dir().join(format!("ojas-inc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("cuda-13.0/include")).unwrap(); // no header
        assert_eq!(discover_toolkit(&root), None);
        toolkit(&root, "cuda-12.8");
        toolkit(&root, "cuda-12.10");
        toolkit(&root, "cuda-9.2");
        let found = discover_toolkit(&root).unwrap();
        assert!(found.ends_with("cuda-12.10/include"), "{found}");
        toolkit(&root, "cuda");
        assert!(discover_toolkit(&root).unwrap().ends_with("/cuda/include"));
        fs::remove_dir_all(&root).unwrap();
    }
}

#[cfg(test)]
mod families_tests {
    use super::*;
    use ojas_core::KernelRuntime;

    /// Families compiled together load every kernel the ones compiled one by one do, and an
    /// unknown family is an error that names it.
    #[test]
    #[ignore = "needs a CUDA device, and libnvrtc or a filled cache"]
    fn families_compiled_together_hold_the_same_kernels() {
        let families = ["ops", "dit", "attn_bidir", "mmdit"];
        let mut one = CudaGpu::new(0).unwrap();
        for f in families {
            one.ensure_family(f).unwrap();
        }
        let mut many = CudaGpu::new(0).unwrap();
        many.ensure_families(&families).unwrap();
        let mut count = 0;
        for name in crate::kernels::all_names() {
            if crate::kernels::family_of(name).is_some_and(|f| families.contains(&f)) {
                assert!(many.has_kernel(name), "{name} missing after ensure_families");
                assert_eq!(one.has_kernel(name), many.has_kernel(name));
                count += 1;
            }
        }
        assert!(count > 20, "only {count} kernels");
        let e = many.ensure_families(&["ops", "no_such_family"]).unwrap_err();
        assert!(format!("{e:#}").contains("no_such_family"), "{e:#}");
    }
}
