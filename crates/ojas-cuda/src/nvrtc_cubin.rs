//! NVRTC compiled to a binary for one architecture rather than to PTX, for the driver that
//! loads machine code itself. NVRTC is only the compiler: nothing here touches libcuda.

use anyhow::{anyhow, ensure, Result};
use std::ffi::{c_char, c_int, c_void, CString};

type Program = *mut c_void;

/// The options a binary for `arch` is compiled with.
pub(crate) fn options(arch: &str, include_paths: &[String]) -> Vec<String> {
    std::iter::once(format!("--gpu-architecture={arch}"))
        .chain(include_paths.iter().map(|p| format!("--include-path={p}")))
        // experiments: more compiler options, space separated, for every module of the process
        .chain(std::env::var("OJAS_NVRTC_OPTS").iter().flat_map(|v| v.split_whitespace().map(String::from).collect::<Vec<_>>()))
        .collect()
}

/// Which compiler this is, in its own words: the version NVRTC reports and the comments (build
/// id, release) at the head of the PTX it makes of an empty source. Asked once per process.
pub(crate) fn identity() -> Result<String> {
    static IDENTITY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if let Some(i) = IDENTITY.get() {
        return Ok(i.clone());
    }
    let ptx = run("", &[], b"nvrtcGetPTXSize\0", b"nvrtcGetPTX\0")?;
    let head: Vec<_> = std::str::from_utf8(&ptx)?.lines().take_while(|l| !l.starts_with(".address_size")).collect();
    ensure!(head.iter().any(|l| l.contains("compilation tools")), "NVRTC does not say which it is");
    Ok(IDENTITY.get_or_init(|| head.join("\n")).clone())
}

/// Compile `source` for `arch` (a real one, "sm_86") with the given include directories.
pub fn cubin(source: &str, arch: &str, include_paths: &[String]) -> Result<Vec<u8>> {
    run(source, &options(arch, include_paths), b"nvrtcGetCUBINSize\0", b"nvrtcGetCUBIN\0").map_err(|e| e.context(format!("compiling for {arch}")))
}

/// Compile `source` and fetch the output that `size_symbol` and `get_symbol` name.
fn run(source: &str, options: &[String], size_symbol: &[u8], get_symbol: &[u8]) -> Result<Vec<u8>> {
    type Create = unsafe extern "C" fn(*mut Program, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
    type Compile = unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int;
    type Size = unsafe extern "C" fn(Program, *mut usize) -> c_int;
    type Get = unsafe extern "C" fn(Program, *mut c_char) -> c_int;
    type Destroy = unsafe extern "C" fn(*mut Program) -> c_int;

    // SAFETY: loading the compiler library runs its initialisers, as cudarc's loading does.
    let library = unsafe { libloading::Library::new("libnvrtc.so").or_else(|_| libloading::Library::new("libnvrtc.so.12")) }
        .map_err(|e| anyhow!("loading libnvrtc: {e}"))?;
    let source = CString::new(source)?;
    let options: Vec<CString> = options.iter().map(|o| CString::new(o.as_str())).collect::<Result<_, _>>()?;
    let pointers: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
    // SAFETY: the signatures are those of nvrtc.h; every pointer passed outlives its call, and
    // each output buffer has the size the library just reported.
    unsafe {
        let create = library.get::<Create>(b"nvrtcCreateProgram\0")?;
        let compile = library.get::<Compile>(b"nvrtcCompileProgram\0")?;
        let log_size = library.get::<Size>(b"nvrtcGetProgramLogSize\0")?;
        let log = library.get::<Get>(b"nvrtcGetProgramLog\0")?;
        let size = library.get::<Size>(size_symbol)?;
        let get = library.get::<Get>(get_symbol)?;
        let destroy = library.get::<Destroy>(b"nvrtcDestroyProgram\0")?;

        let mut program: Program = std::ptr::null_mut();
        let rc = create(&mut program, source.as_ptr(), std::ptr::null(), 0, std::ptr::null(), std::ptr::null());
        ensure!(rc == 0, "nvrtcCreateProgram: {rc}");
        let built = (|| {
            let rc = compile(program, pointers.len() as c_int, pointers.as_ptr());
            if rc != 0 {
                let mut n = 0;
                log_size(program, &mut n);
                let mut text = vec![0u8; n.max(1)];
                log(program, text.as_mut_ptr().cast());
                return Err(anyhow!("NVRTC compile failed ({rc}): {}", String::from_utf8_lossy(&text)));
            }
            let mut n = 0;
            let rc = size(program, &mut n);
            ensure!(rc == 0 && n > 0, "no output from NVRTC: {rc}, {n} bytes");
            let mut out = vec![0u8; n];
            let rc = get(program, out.as_mut_ptr().cast());
            ensure!(rc == 0, "fetching NVRTC's output: {rc}");
            Ok(out)
        })();
        destroy(&mut program);
        built
    }
}
