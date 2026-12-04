//! Inkling's device calls on Ojas's own driver (`ojas-gpu-rm`): memory from the Resource
//! Manager, copies on a copy channel, kernels from NVRTC cubins on a compute channel. libcuda
//! is not used.
//!
//! Launches are gathered and sent in batches, each starting the next on the GPU; a copy, a
//! `sync` or a full batch sends what has gathered and waits for it, and that is where a fault
//! surfaces. A captured pass is prepared once and run as one chain. With `OJAS_OWN_REPLAY=each`
//! every launch is sent and waited for on its own, to find a bad one. The caller keeps every
//! buffer a launch names alive until a `sync` or a copy: Inkling ends each pass with one.

use crate::kernels;
use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_gpu_rm::channel::CopyChannel;
use ojas_gpu_rm::compute::{Arg, Chain, ComputeChannel, Launch, Module, Order, MAX_BATCH};
use ojas_gpu_rm::cubin::Cubin;
use ojas_gpu_rm::mem::{Gpu, HostBuffer, VramBuffer};
use std::cell::RefCell;
use std::collections::HashMap;

/// Bytes moved through host memory at a time.
const STAGE: usize = 32 << 20;
const ZEROS: usize = 4 << 20;

/// Video memory, zeroed when allocated.
pub struct OwnBuf {
    memory: VramBuffer<'static>,
    len: usize,
}

impl OwnBuf {
    pub fn len(&self) -> usize { self.len }

    pub fn is_empty(&self) -> bool { self.len == 0 }

    fn at(&self, off: u64) -> Result<u64> {
        ensure!(off as usize <= self.len, "offset {off} is outside a buffer of {} bytes", self.len);
        Ok(self.memory.gpu_address() + off)
    }
}

/// Pinned host memory that kernels address directly and the copy channel reaches.
pub struct OwnHost {
    memory: HostBuffer<'static>,
    len: usize,
}

impl OwnHost {
    pub fn len(&self) -> usize { self.len }

    pub fn is_empty(&self) -> bool { self.len == 0 }

    pub fn device_address(&self) -> u64 { self.memory.gpu_address() }

    pub fn as_slice(&self) -> &[u8] { &self.memory.as_slice()[..self.len] }

    pub fn as_mut_slice(&mut self) -> &mut [u8] { &mut self.memory.as_mut_slice()[..self.len] }
}

struct Copies {
    channel: CopyChannel<'static>,
    stage: HostBuffer<'static>,
    zeros: HostBuffer<'static>,
}

/// One launch as it was asked for, to be run again.
#[derive(Clone)]
struct Held {
    name: String,
    args: Vec<ArgCopy>,
    grid: [u32; 3],
    block: [u32; 3],
}

#[derive(Clone, Copy)]
enum ArgCopy {
    Ptr(u64),
    U32(u32),
}

impl From<ArgCopy> for Arg {
    fn from(a: ArgCopy) -> Arg {
        match a {
            ArgCopy::Ptr(v) => Arg::Ptr(v),
            ArgCopy::U32(v) => Arg::U32(v),
        }
    }
}

/// How many launches one prepared chain holds.
const CHAIN: usize = 4096;

/// The launches of one captured pass, and the chains prepared from them.
pub struct OwnRecorded {
    launches: Vec<Held>,
    chains: Vec<Chain<'static, 'static>>,
}

#[derive(Default)]
struct Compute {
    /// Set up at the first launch, when every family's stack need is known. The modules live
    /// as long as the process, as the chains made from them borrow them.
    channel: Option<(ComputeChannel<'static>, &'static [Module<'static>])>,
    pending: Vec<Cubin>,
    /// Kernel name to module.
    names: HashMap<String, usize>,
    stack: u32,
    capture: Option<Vec<Held>>,
    /// Launches asked for and not yet sent.
    gathered: Vec<Held>,
}

pub struct OwnGpu {
    gpu: &'static Gpu,
    include_paths: Vec<String>,
    /// Send and wait for each launch as it comes.
    each: bool,
    copies: RefCell<Copies>,
    compute: RefCell<Compute>,
}

// SAFETY: the driver's mappings are plain memory and file descriptors owned by this value, not
// tied to a thread; the cells keep it from being shared between threads.
unsafe impl Send for OwnGpu {}
// SAFETY: as above.
unsafe impl Send for OwnBuf {}
// SAFETY: as above.
unsafe impl Send for OwnHost {}

fn describe<'a>(held: &'a [Held], args: &'a [Vec<Arg>]) -> Vec<Launch<'a>> {
    held.iter().zip(args).map(|(h, a)| Launch { name: &h.name, grid: h.grid, block: h.block, args: a }).collect()
}

/// Each launch with the module that holds its kernel.
fn across<'m, 'l>(modules: &'m [Module<'static>], names: &HashMap<String, usize>, held: &[Held], launches: &'l [Launch<'l>])
                  -> Result<Vec<(&'m Module<'static>, &'l Launch<'l>)>> {
    held.iter()
        .zip(launches)
        .map(|(h, l)| Ok((&modules[*names.get(&h.name).ok_or_else(|| anyhow!("kernel '{}' not loaded", h.name))?], l)))
        .collect()
}

impl OwnGpu {
    pub fn new(index: usize) -> Result<Self> {
        // The channels and buffers borrow the device; it lives as long as the process.
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open(index)?));
        gpu.boost().context("asking for full clocks")?;
        let include_paths = match std::env::var("OJAS_CUDA_INCLUDE") {
            Ok(p) => p.split(':').filter(|s| !s.is_empty()).map(String::from).collect(),
            Err(_) => ["CUDA_HOME", "CUDA_PATH"].iter().find_map(|k| std::env::var(k).ok()).map(|root| vec![format!("{root}/include")]).unwrap_or_default(),
        };
        let mut zeros = gpu.alloc_host(ZEROS)?;
        zeros.as_mut_slice().fill(0);
        let copies = Copies { channel: CopyChannel::new(gpu)?, stage: gpu.alloc_host(STAGE)?, zeros };
        let each = std::env::var("OJAS_OWN_REPLAY").as_deref() == Ok("each");
        Ok(OwnGpu { gpu, include_paths, each, copies: RefCell::new(copies), compute: RefCell::default() })
    }

    pub fn ensure_family(&self, family: &str) -> Result<()> {
        let source = kernels::family_source(family).ok_or_else(|| anyhow!("family '{family}' has no CUDA dialect"))?;
        let binary = crate::nvrtc_cubin::cubin(source, "sm_86", &self.include_paths).with_context(|| format!("compiling family {family}"))?;
        let cubin = Cubin::parse(&binary).with_context(|| format!("loading family {family}"))?;
        let mut c = self.compute.borrow_mut();
        ensure!(c.channel.is_none(), "family {family} asked for after the first launch");
        let index = c.pending.len();
        for name in kernels::all_names().filter(|n| kernels::family_of(n) == Some(family)) {
            let kernel = cubin.kernels.get(name).with_context(|| format!("family '{family}' compiled but entry '{name}' missing"))?;
            c.stack = c.stack.max(kernel.stack);
            c.names.insert(name.to_string(), index);
        }
        c.pending.push(cubin);
        Ok(())
    }

    pub fn alloc_bytes(&self, len: usize) -> Result<OwnBuf> {
        let len = len.max(1);
        let buf = OwnBuf { memory: self.gpu.alloc_vram(len)?, len };
        self.zero_bytes(&buf, 0, len)?;
        Ok(buf)
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<OwnBuf> {
        let len = data.len().max(1);
        let buf = OwnBuf { memory: self.gpu.alloc_vram(len)?, len };
        self.write_bytes(&buf, 0, data)?;
        Ok(buf)
    }

    /// Copies run at once, so the launches before them run first, and none may be made while
    /// launches are only being recorded.
    fn before_copy(&self) -> Result<()> {
        ensure!(self.compute.borrow().capture.is_none(), "a copy inside a captured pass");
        self.flush()
    }

    /// Send the gathered launches and wait for them.
    pub fn flush(&self) -> Result<()> {
        let c = &mut *self.compute.borrow_mut();
        if c.gathered.is_empty() {
            return Ok(());
        }
        let held = std::mem::take(&mut c.gathered);
        self.start(c)?;
        let (channel, modules) = c.channel.as_mut().expect("started");
        let args: Vec<Vec<Arg>> = held.iter().map(|h| h.args.iter().map(|&a| a.into()).collect()).collect();
        let described = describe(&held, &args);
        let across = across(modules, &c.names, &held, &described)?;
        // SAFETY: the arguments are Inkling's own, the same it hands CUDA: every pointer is into
        // a buffer still alive, and nothing else runs until the batch has finished.
        unsafe { channel.batch(&across) }
    }

    pub fn alloc_host(&self, len: usize) -> Result<OwnHost> {
        let len = len.max(1);
        Ok(OwnHost { memory: self.gpu.alloc_host(len)?, len })
    }

    pub fn copy_h2d(&self, dst: &OwnBuf, dst_off: usize, src: &OwnHost, src_off: usize, len: usize) -> Result<()> {
        ensure!(src_off + len <= src.len && dst_off + len <= dst.len, "host-to-device copy out of bounds");
        self.copy(dst.memory.gpu_address() + dst_off as u64, src.memory.gpu_address() + src_off as u64, len)
    }

    pub fn copy_d2h(&self, dst: &mut OwnHost, dst_off: usize, src: &OwnBuf, src_off: usize, len: usize) -> Result<()> {
        ensure!(dst_off + len <= dst.len && src_off + len <= src.len, "device-to-host copy out of bounds");
        self.copy(dst.memory.gpu_address() + dst_off as u64, src.memory.gpu_address() + src_off as u64, len)
    }

    /// Both ranges were checked against their buffers by the caller.
    fn copy(&self, dst: u64, src: u64, len: usize) -> Result<()> {
        self.before_copy()?;
        if len == 0 {
            return Ok(());
        }
        // SAFETY: both ranges are inside live buffers, and the copy ends before the call does.
        unsafe { self.copies.borrow_mut().channel.copy(dst, src, len) }
    }

    pub fn write_bytes(&self, buf: &OwnBuf, off: usize, data: &[u8]) -> Result<()> {
        self.before_copy()?;
        ensure!(off + data.len() <= buf.len, "write of {} bytes at {off} into {}", data.len(), buf.len);
        let c = &mut *self.copies.borrow_mut();
        for (i, piece) in data.chunks(STAGE).enumerate() {
            c.stage.as_mut_slice()[..piece.len()].copy_from_slice(piece);
            let to = buf.memory.gpu_address() + (off + i * STAGE) as u64;
            // SAFETY: both ranges are inside live buffers, and the copy ends before the call does.
            unsafe { c.channel.copy(to, c.stage.gpu_address(), piece.len())? };
        }
        Ok(())
    }

    pub fn zero_bytes(&self, buf: &OwnBuf, off: usize, len: usize) -> Result<()> {
        self.before_copy()?;
        ensure!(off + len <= buf.len, "zeroing {len} bytes at {off} of {}", buf.len);
        let c = &mut *self.copies.borrow_mut();
        let mut done = 0;
        while done < len {
            let n = (len - done).min(ZEROS);
            // SAFETY: as in `write_bytes`.
            unsafe { c.channel.copy(buf.memory.gpu_address() + (off + done) as u64, c.zeros.gpu_address(), n)? };
            done += n;
        }
        Ok(())
    }

    pub fn read_bytes(&self, buf: &OwnBuf, off: usize, out: &mut [u8]) -> Result<()> {
        self.before_copy()?;
        ensure!(off + out.len() <= buf.len, "read of {} bytes at {off} from {}", out.len(), buf.len);
        let c = &mut *self.copies.borrow_mut();
        for (i, piece) in out.chunks_mut(STAGE).enumerate() {
            let from = buf.memory.gpu_address() + (off + i * STAGE) as u64;
            // SAFETY: as in `write_bytes`.
            unsafe { c.channel.copy(c.stage.gpu_address(), from, piece.len())? };
            piece.copy_from_slice(&c.stage.as_mut_slice()[..piece.len()]);
        }
        Ok(())
    }

    /// `(free, total)` video memory in bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (total, free) = self.gpu.memory_info()?;
        Ok((free as usize, total as usize))
    }

    pub fn dispatch(&self, name: &str, bufs: &[(&OwnBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        // CUDA accepts an empty grid and does nothing
        if grid.contains(&0) {
            return Ok(());
        }
        let mut args = Vec::with_capacity(bufs.len() + consts.len());
        for &(b, off) in bufs {
            args.push(ArgCopy::Ptr(b.at(off)?));
        }
        args.extend(consts.iter().map(|&v| ArgCopy::U32(v)));
        let held = Held { name: name.to_string(), args, grid, block };
        let mut c = self.compute.borrow_mut();
        if let Some(list) = c.capture.as_mut() {
            list.push(held);
            return Ok(());
        }
        if self.each {
            return self.run(&mut c, &held);
        }
        c.gathered.push(held);
        let full = c.gathered.len() == MAX_BATCH;
        drop(c);
        if full { self.flush() } else { Ok(()) }
    }

    fn start(&self, c: &mut Compute) -> Result<()> {
        if c.channel.is_none() {
            let mut channel = ComputeChannel::new(self.gpu, c.stack)?;
            let modules = std::mem::take(&mut c.pending).into_iter().map(|cubin| channel.load(self.gpu, cubin)).collect::<Result<Vec<_>>>()?;
            c.channel = Some((channel, modules.leak()));
        }
        Ok(())
    }

    fn run(&self, c: &mut Compute, held: &Held) -> Result<()> {
        self.start(c)?;
        let index = *c.names.get(&held.name).ok_or_else(|| anyhow!("kernel '{}' not loaded", held.name))?;
        let (channel, modules) = c.channel.as_mut().expect("just made");
        let args: Vec<Arg> = held.args.iter().map(|&a| a.into()).collect();
        // SAFETY: the arguments are Inkling's own, the same it hands CUDA: every pointer is into
        // a live buffer, and nothing else runs until the launch has finished.
        unsafe { channel.launch(&modules[index], &held.name, held.grid, held.block, &args) }
    }

    /// Record the launches `f` makes instead of running them.
    pub fn capture(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<OwnRecorded> {
        self.flush()?;
        {
            let mut c = self.compute.borrow_mut();
            ensure!(c.capture.is_none(), "already capturing");
            c.capture = Some(Vec::new());
        }
        let result = f();
        let list = self.compute.borrow_mut().capture.take();
        result?;
        let launches = match list {
            Some(list) if !list.is_empty() => list,
            _ => bail!("nothing was captured"),
        };
        let chains = if self.each { Vec::new() } else { self.prepare(&launches)? };
        Ok(OwnRecorded { launches, chains })
    }

    fn prepare(&self, launches: &[Held]) -> Result<Vec<Chain<'static, 'static>>> {
        let c = &mut *self.compute.borrow_mut();
        self.start(c)?;
        let (channel, modules) = c.channel.as_mut().expect("started");
        let modules: &'static [Module<'static>] = modules;
        launches
            .chunks(CHAIN)
            .map(|piece| {
                let args: Vec<Vec<Arg>> = piece.iter().map(|h| h.args.iter().map(|&a| a.into()).collect()).collect();
                let described = describe(piece, &args);
                let across = across(modules, &c.names, piece, &described)?;
                channel.chain_across(self.gpu, &across, Order::Dependent)
            })
            .collect()
    }

    pub fn replay(&self, recorded: &OwnRecorded) -> Result<()> {
        self.flush()?;
        let c = &mut *self.compute.borrow_mut();
        if !recorded.chains.is_empty() {
            let (channel, _) = c.channel.as_mut().context("no channel")?;
            for chain in &recorded.chains {
                // SAFETY: as in `run`; the chain holds those same launches, in order.
                unsafe { channel.run(chain)? };
            }
            return Ok(());
        }
        for (i, held) in recorded.launches.iter().enumerate() {
            self.run(c, held).with_context(|| format!("replaying launch {i}, {}", held.name))?;
        }
        Ok(())
    }
}
