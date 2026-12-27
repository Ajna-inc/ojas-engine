//! `CudaGpu` on Ojas's own driver (`ojas-gpu-rm`, `OJAS_CUDA_DRIVER=own`, Linux; sm_86, and
//! sm_120 untried on hardware): memory
//! from the Resource Manager, copies on a copy channel, kernels from NVRTC cubins on a compute
//! channel. libcuda is not used.
//!
//! One device is opened per ordinal and shared by every `CudaGpu` of the process, so that they
//! see one address space, as CUDA's primary context gives them. A lock serialises them: they do
//! not run concurrently.
//!
//! Launches are gathered and sent in batches, each starting the next on the GPU. A copy into or
//! out of an existing buffer, a `sync`, a `submit` or a full batch sends what has gathered and
//! waits for it, and that is where a fault surfaces. A captured pass is prepared once and run as
//! chains, broken where the pass zeroes memory. With `OJAS_OWN_REPLAY=each` every launch is sent
//! and waited for on its own, to find a bad one.
//!
//! Inside a chain each launch starts when the one before it has finished. With
//! `OJAS_OWN_OVERLAP=1` a chain is instead run in stages of independent launches, started
//! together, with a wait for idle between stages; `OJAS_OWN_OVERLAP=chain` also keeps runs of
//! single launches as dependent chains. Independence comes from what the recorder declares each
//! launch reads and writes ([`OwnGpu::declare`], `ojas_core::overlap`); a launch without a
//! declaration covering all its addresses runs alone. `OJAS_OWN_OVERLAP_WIDTH` (1 to 8) caps a
//! stage; `OJAS_OWN_OVERLAP_LOG=1` prints each chain's stages. `OJAS_OWN_L1_MEMBAR=1` is a
//! separate experiment that changes a hardware field (`ComputeChannel::linked_l1_membar`).
//!
//! Video memory is cut from regions, and what is dropped is joined back and given to later
//! allocations, as CUDA's stream-ordered pool does; regions nothing is cut from are handed back
//! at the next synchronisation unless `keep_pool_memory` was asked. Launches run in the order
//! they were gathered, so a launch may be given memory that an earlier gathered one still
//! uses; a copy does not wait its turn among them, so what is filled by a copy gets memory no
//! gathered launch names. Zeroing is a kernel among the launches. Memory of its own dropped
//! while launches are gathered is handed back after they have run. A recording keeps alive the
//! buffers its launches take as arguments; addresses written into memory (frame descriptors,
//! region tables) are the caller's to keep alive, as with CUDA.
//! Time is taken by events: the GPU writes its clock among the gathered launches, where the
//! event was recorded. Between two events of one batch that is the time of the launches between
//! them; events of different batches also span what the host did in between.
//!
//! After a submission fails, the device refuses further work and frees nothing: the launches it
//! held may be another `CudaGpu`'s, which must not read on as if they had run.

use crate::device::DeviceProps;
use crate::kernels;
use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_core::overlap::{self, Region, Span};
use ojas_gpu_rm::channel::CopyChannel;
use ojas_gpu_rm::compute::{self, Arg, Chain, ComputeChannel, Launch, Module, Order, Stamp, MAX_BATCH, MAX_STAMPS};
use ojas_gpu_rm::cubin::Cubin;
use ojas_gpu_rm::mem::{Gpu, HostBuffer, VramBuffer};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Bytes moved through host memory at a time.
const STAGE: usize = 32 << 20;
const ZEROS: usize = 4 << 20;
/// How many launches one prepared chain holds.
const CHAIN: usize = 4096;
/// What the GPU writes for an event: a payload and its clock.
const SLOT: usize = 16;
/// Event slots allocated at a time.
const SLOTS: usize = 4096;
/// The widest stage of overlapping launches: the widest run on hardware.
const MAX_WIDTH: usize = 8;
/// The most threads that fill the staging memory at once.
const FILLERS: usize = 8;

const FILL: &str = r#"
extern "C" __global__ void ojas_zero(uint4* dst, unsigned int n) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = make_uint4(0, 0, 0, 0);
}
"#;

/// How recorded launches that are independent of one another are run, from the environment.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Overlap {
    width: usize,
    /// Keep runs of single launches as dependent chains.
    link: bool,
    log: bool,
}

impl Overlap {
    /// `mode` is `OJAS_OWN_OVERLAP`, `width` is `OJAS_OWN_OVERLAP_WIDTH`.
    fn parse(mode: Option<&str>, width: Option<&str>, log: bool) -> Result<Option<Overlap>> {
        let link = match mode {
            None | Some("" | "0") => return Ok(None),
            Some("1") => false,
            Some("chain") => true,
            Some(other) => bail!("OJAS_OWN_OVERLAP is 0, 1 or chain, not '{other}'"),
        };
        let width = match width {
            None => MAX_WIDTH,
            Some(w) => w.parse().ok().filter(|w| (1..=MAX_WIDTH).contains(w)).with_context(|| format!("OJAS_OWN_OVERLAP_WIDTH is 1 to {MAX_WIDTH}, not '{w}'"))?,
        };
        Ok(Some(Overlap { width, link, log }))
    }

    fn from_env() -> Result<Option<Overlap>> {
        let var = |name: &str| std::env::var(name).ok();
        Overlap::parse(var("OJAS_OWN_OVERLAP").as_deref(), var("OJAS_OWN_OVERLAP_WIDTH").as_deref(), var("OJAS_OWN_OVERLAP_LOG").as_deref() == Some("1"))
    }
}

fn lock<T>(m: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    m.lock().map_err(|_| anyhow!("the own driver was left in an unknown state by an earlier panic"))
}

/// Number of GPUs the Resource Manager lists. Opens none of them.
pub(crate) fn device_count() -> Result<usize> { ojas_gpu_rm::card_count() }

/// Kernels are compiled for the card's own architecture; `OJAS_CUDA_ARCH` may only repeat it.
fn check_arch(asked: Option<&str>, arch: &str) -> Result<()> {
    ensure!(asked.is_none_or(|a| a == arch), "OJAS_CUDA_ARCH={}: this card runs {arch} under Ojas's own driver", asked.unwrap_or_default());
    Ok(())
}

// ------------------------------------------------------------------ memory

enum Memory {
    Vram(Block),
    /// Held only to be freed.
    Host(#[allow(dead_code)] HostBuffer<'static>),
}

impl From<Block> for Memory {
    fn from(m: Block) -> Memory { Memory::Vram(m) }
}

impl From<HostBuffer<'static>> for Memory {
    fn from(m: HostBuffer<'static>) -> Memory { Memory::Host(m) }
}

/// Memory of a device, handed back to it on drop.
struct Allocation<M: Into<Memory>> {
    core: Arc<Core>,
    /// Present until drop.
    memory: Option<M>,
    /// The length asked for.
    len: usize,
}

// SAFETY: shared references only read the mapping's addresses and, for host memory, its bytes;
// the memory is written through `&mut` and handed back under the device's lock.
unsafe impl<M: Into<Memory>> Send for Allocation<M> {}
// SAFETY: as above.
unsafe impl<M: Into<Memory>> Sync for Allocation<M> {}

impl<M: Into<Memory>> Allocation<M> {
    fn memory(&self) -> &M { self.memory.as_ref().expect("present until drop") }
}

impl<M: Into<Memory>> Drop for Allocation<M> {
    fn drop(&mut self) {
        let Some(memory) = self.memory.take() else { return };
        let memory = memory.into();
        match self.core.state.lock() {
            Ok(mut state) => state.retire(memory),
            // nothing is known about what the GPU still uses
            Err(_) => std::mem::forget(memory),
        }
    }
}

/// Video memory.
pub struct OwnBuf {
    alloc: Arc<Allocation<Block>>,
}

impl OwnBuf {
    pub fn len(&self) -> usize { self.alloc.len }

    pub fn is_empty(&self) -> bool { self.alloc.len == 0 }

    pub(crate) fn address(&self) -> u64 { self.alloc.memory().gpu_address() }

    fn at(&self, off: u64) -> Result<u64> {
        ensure!(off as usize <= self.len(), "offset {off} is outside a buffer of {} bytes", self.len());
        Ok(self.address() + off)
    }
}

/// Pinned host memory that kernels address directly and the copy channel reaches.
pub struct OwnHost {
    alloc: Allocation<HostBuffer<'static>>,
}

impl OwnHost {
    pub fn len(&self) -> usize { self.alloc.len }

    pub fn is_empty(&self) -> bool { self.alloc.len == 0 }

    pub fn device_address(&self) -> u64 { self.alloc.memory().gpu_address() }

    pub fn as_slice(&self) -> &[u8] { &self.alloc.memory().as_slice()[..self.alloc.len] }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.alloc.len;
        &mut self.alloc.memory.as_mut().expect("present until drop").as_mut_slice()[..len]
    }
}

// ------------------------------------------------------------------ kernels

/// A kernel of a compiled module, and the sizes of its arguments.
#[derive(Clone)]
struct KernelRef {
    module: usize,
    name: Arc<str>,
    info: Arc<KernelInfo>,
}

/// What of a kernel is needed before its module is loaded.
struct KernelInfo {
    /// The sizes of its arguments.
    params: Vec<usize>,
    /// As the loader read it: registers, shared memory.
    kernel: ojas_gpu_rm::cubin::Kernel,
}

/// A compiled source.
struct Compiled {
    module: usize,
    kernels: HashMap<String, Arc<KernelInfo>>,
}

impl Compiled {
    fn kernel(&self, name: &str) -> Option<KernelRef> {
        self.kernels.get(name).map(|i| KernelRef { module: self.module, name: name.into(), info: i.clone() })
    }
}

/// One launch as it was asked for.
struct Held {
    module: usize,
    name: Arc<str>,
    args: Vec<Arg>,
    grid: [u32; 3],
    block: [u32; 3],
    dynamic_shared: u32,
    /// What it reads and writes, if it was recorded with that declared.
    access: Option<Arc<[Region]>>,
}

impl Held {
    fn describe(&self) -> Launch<'_> {
        Launch { name: &self.name, grid: self.grid, block: self.block, args: &self.args, dynamic_shared: self.dynamic_shared }
    }
}

#[derive(Default)]
struct Kernels {
    /// Made at the first launch, and made again if a later module needs more stack.
    channel: Option<ComputeChannel<'static>>,
    /// Waits spin briefly, then nap (kept across a channel made again).
    sleepy: bool,
    /// Modules in video memory. They live as long as the process, as chains borrow them.
    modules: Vec<&'static Module<'static>>,
    /// Compiled and not yet loaded; module `modules.len() + i` is `pending[i]`.
    pending: Vec<Cubin>,
    /// Source hash to compiled source.
    cache: HashMap<u64, Arc<Compiled>>,
    /// The most stack any compiled kernel needs, and what the channel was made for.
    stack: u32,
    built_for: u32,
    /// Counts the channels made: a chain runs only on the channel it was prepared on.
    generation: u64,
}

impl Kernels {
    /// Have a channel with enough stack and every compiled module loaded.
    fn start(&mut self, gpu: &'static Gpu) -> Result<()> {
        if self.channel.is_none() || self.built_for < self.stack {
            self.channel = None;
            self.channel = Some(ComputeChannel::new(gpu, self.stack).context("setting up the compute channel")?);
            self.built_for = self.stack;
            self.generation += 1;
        }
        let channel = self.channel.as_mut().expect("just made");
        channel.set_sleepy(self.sleepy);
        while !self.pending.is_empty() {
            let module = channel.load(gpu, self.pending.remove(0)).context("loading a module")?;
            self.modules.push(Box::leak(Box::new(module)));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ video memory

/// Blocks are cut in multiples of this.
const GRAIN: usize = 4 << 10;
/// What is taken from the Resource Manager at a time, to be cut into blocks; a larger block
/// gets a region of its own size.
const REGION: usize = 32 << 20;
/// A host's bytes of at least this many, a model's weights, get a buffer of exactly their
/// own: it is wholly returned when they are dropped, whatever else is alive.
const OWN_BUFFER: usize = 1 << 20;
/// Launches gathered before a part of a batch is sent to an idle GPU.
const EARLY: usize = 8;
/// Batches sent and not waited for, at most.
const IN_FLIGHT: usize = 2;

/// What of a region is free: its length, and the number of batches that must have run before
/// no launch names it.
type Holes = BTreeMap<usize, (usize, u64)>;

struct Slab<T> {
    memory: T,
    size: usize,
    /// by offset
    holes: Holes,
}

impl<T> Slab<T> {
    /// All of it free, in however many holes.
    fn empty(&self) -> bool { self.holes.values().map(|h| h.0).sum::<usize>() == self.size }
}

/// Regions cut into blocks, as CUDA's pool cuts its own: a freed block is joined to its free
/// neighbours and serves any size that fits.
struct Arena<T> {
    regions: BTreeMap<usize, Slab<T>>,
    next: usize,
}

impl<T> Default for Arena<T> {
    fn default() -> Self { Arena { regions: BTreeMap::new(), next: 0 } }
}

impl<T> Arena<T> {
    /// A new region, all of it free.
    fn add(&mut self, memory: T, size: usize) {
        self.regions.insert(self.next, Slab { memory, size, holes: Holes::from([(0, (size, 0))]) });
        self.next += 1;
    }

    /// A block of `len` bytes, as (region, offset), from the smallest hole that holds it and
    /// waits for no more than `usable` batches (`u64::MAX`: any, as for a launch).
    fn take(&mut self, len: usize, usable: u64) -> Option<(usize, usize)> {
        let (_, id, at) = self
            .regions
            .iter()
            .flat_map(|(&id, r)| r.holes.iter().map(move |(&at, &hole)| (id, at, hole)))
            .filter(|&(_, _, (size, after))| size >= len && after <= usable)
            .map(|(id, at, (size, _))| (size, id, at))
            .min()?;
        let holes = &mut self.regions.get_mut(&id)?.holes;
        let (size, after) = holes.remove(&at)?;
        if size > len {
            holes.insert(at + len, (size - len, after));
        }
        Some((id, at))
    }

    /// Give a block back, to be used by what does not mind, until `after` batches have run.
    fn put(&mut self, id: usize, at: usize, len: usize, after: u64) {
        if let Some(r) = self.regions.get_mut(&id) {
            r.holes.insert(at, (len, after));
            join(&mut r.holes);
        }
    }

    /// `ran` batches have run: what waited for them waits no longer.
    fn settle(&mut self, ran: u64) {
        for r in self.regions.values_mut() {
            let mut changed = false;
            for (_, after) in r.holes.values_mut() {
                if *after != 0 && *after <= ran {
                    *after = 0;
                    changed = true;
                }
            }
            if changed {
                join(&mut r.holes);
            }
        }
    }

    /// Make one hole of all neighbours, to wait for the latest of what they waited for.
    fn merge(&mut self) {
        for r in self.regions.values_mut() {
            let mut merged = Holes::new();
            let mut last: Option<(usize, usize, u64)> = None;
            for (&at, &(size, after)) in &r.holes {
                match &mut last {
                    Some((start, len, waits)) if *start + *len == at => (*len, *waits) = (*len + size, after.max(*waits)),
                    _ => {
                        merged.extend(last.map(|(start, len, waits)| (start, (len, waits))));
                        last = Some((at, size, after));
                    }
                }
            }
            merged.extend(last.map(|(start, len, waits)| (start, (len, waits))));
            r.holes = merged;
        }
    }

    /// Whether some region has no block cut from it, once everything gathered has run.
    fn has_empty(&self) -> bool { self.regions.values().any(Slab::empty) }

    /// Let go of the regions no block is cut from. Only with nothing gathered.
    fn trim(&mut self) {
        self.regions.retain(|_, r| !r.empty());
    }
}

/// Make one hole of neighbours that wait for the same.
fn join(holes: &mut Holes) {
    let mut joined = Holes::new();
    let mut last: Option<(usize, usize, u64)> = None;
    for (&at, &(size, after)) in holes.iter() {
        match &mut last {
            Some((start, len, waits)) if *start + *len == at && *waits == after => *len += size,
            _ => {
                if let Some((start, len, waits)) = last {
                    joined.insert(start, (len, waits));
                }
                last = Some((at, size, after));
            }
        }
    }
    if let Some((start, len, waits)) = last {
        joined.insert(start, (len, waits));
    }
    *holes = joined;
}

/// A block of video memory: cut from a region, or a buffer of its own.
enum Block {
    Cut { region: usize, at: usize, len: usize, address: u64 },
    Whole(VramBuffer<'static>),
}

impl Block {
    fn gpu_address(&self) -> u64 {
        match self {
            Block::Cut { address, .. } => *address,
            Block::Whole(m) => m.gpu_address(),
        }
    }
}

// ------------------------------------------------------------------ the shared device

struct Copies {
    channel: CopyChannel<'static>,
    stage: HostBuffer<'static>,
    zeros: HostBuffer<'static>,
}

/// A batch the GPU may still be running.
struct Flight {
    /// What to wait for.
    sequence: u32,
    /// Its place among the batches sent.
    number: u64,
    /// Memory dropped before it was sent, which it may use; dropped with this.
    _dead: Vec<Memory>,
}

struct State {
    gpu: &'static Gpu,
    copies: Copies,
    kernels: Kernels,
    /// Launches asked for and not yet sent.
    gathered: Vec<Held>,
    /// Events recorded among them, in order.
    stamps: Vec<Stamp>,
    slots: Slots,
    /// Host memory dropped while launches were gathered.
    dead: Vec<Memory>,
    /// Video memory in regions that blocks are cut from and go back to.
    arena: Arena<VramBuffer<'static>>,
    /// Batches of gathered launches sent, and how many of them are known to have run.
    sent: u64,
    ran: u64,
    /// Those sent and not yet waited for, oldest first.
    flying: VecDeque<Flight>,
    /// `keep_pool_memory`: freed memory stays over synchronisations.
    keep: bool,
    /// `CudaGpu`s of this device now alive; with none, nothing freed is kept.
    users: usize,
    /// Why the device takes no more work.
    broken: Option<String>,
}

// SAFETY: the driver's objects are plain memory, handles and file descriptors, not tied to a
// thread. `Gpu` is not `Sync`; every call into it, and into what borrows it, is made through the
// mutex that holds this state.
unsafe impl Send for State {}

impl State {
    fn healthy(&self) -> Result<()> {
        match &self.broken {
            Some(why) => bail!("the own driver takes no more work after an earlier failure: {why}"),
            None => Ok(()),
        }
    }

    /// Take back memory its owner has dropped.
    fn retire(&mut self, memory: Memory) {
        if self.broken.is_some() {
            // the GPU may still be using it
            std::mem::forget(memory);
            return;
        }
        match memory {
            Memory::Vram(Block::Cut { region, at, len, .. }) => {
                let after = match (self.gathered.is_empty(), self.ran == self.sent) {
                    (false, _) => self.sent + 1,
                    (true, false) => self.sent,
                    (true, true) => 0,
                };
                self.arena.put(region, at, len, after);
                if self.users == 0 && after == 0 {
                    self.arena.trim();
                }
            }
            whole if self.gathered.is_empty() && self.ran == self.sent => drop(whole),
            whole => self.dead.push(whole),
        }
    }

    /// Send what is gathered, and hand freed memory back unless it is to be kept.
    fn synchronise(&mut self) -> Result<()> {
        self.flush()?;
        if !self.keep {
            self.arena.trim();
        }
        Ok(())
    }

    fn start(&mut self) -> Result<()> {
        self.healthy()?;
        // a channel made again takes its local memory with it
        if self.kernels.channel.is_some() && self.kernels.built_for < self.kernels.stack {
            while !self.flying.is_empty() {
                self.land()?;
            }
        }
        let started = self.kernels.start(self.gpu);
        if let Err(e) = &started {
            self.broken = Some(format!("{e:#}"));
        }
        started
    }

    /// Note the outcome of a submission: a failure ends the device's use.
    fn check(&mut self, result: Result<()>) -> Result<()> {
        if let Err(e) = &result {
            self.broken = Some(format!("{e:#}"));
        }
        result
    }

    /// Whether anything is waiting to be sent.
    fn waiting(&self) -> bool { !self.gathered.is_empty() || !self.stamps.is_empty() }

    /// Send the gathered launches, and wait for them and all sent before.
    fn flush(&mut self) -> Result<()> {
        self.healthy()?;
        self.send()?;
        while !self.flying.is_empty() {
            self.land()?;
        }
        self.dead.clear();
        self.slots.free.append(&mut self.slots.dead);
        Ok(())
    }

    /// Wait for the oldest batch sent.
    fn land(&mut self) -> Result<()> {
        let Some(flight) = self.flying.front() else { return Ok(()) };
        let (sequence, number) = (flight.sequence, flight.number);
        let channel = self.kernels.channel.as_mut().expect("started");
        let t = std::time::Instant::now();
        let waited = channel.wait(sequence);
        times::add(4, 0, t);
        // on failure the flight, and the memory it holds, stays
        self.check(waited)?;
        self.ran = number;
        self.flying.pop_front();
        self.arena.settle(number);
        Ok(())
    }

    /// Send the gathered launches without waiting for them: the host prepares the next while
    /// the GPU runs these.
    fn send(&mut self) -> Result<()> {
        self.healthy()?;
        if self.waiting() {
            if self.flying.len() == IN_FLIGHT {
                self.land()?;
            }
            self.start()?;
            let held = std::mem::take(&mut self.gathered);
            let stamps = std::mem::take(&mut self.stamps);
            let described: Vec<Launch> = held.iter().map(Held::describe).collect();
            let across: Vec<_> = held.iter().zip(&described).map(|(h, l)| (self.kernels.modules[h.module], l)).collect();
            let channel = self.kernels.channel.as_mut().expect("started");
            // SAFETY: the arguments are what the caller of `dispatch` hands CUDA: every pointer is
            // into memory that is not freed until the batch has landed (`retire` holds it), and
            // the host touches what the batch writes only after `flush`. The stamps point into
            // the event slots, which the host reads only after that too.
            let t = std::time::Instant::now();
            let sent = unsafe { channel.batch_start(&across, &stamps) };
            times::add(4, across.len(), t);
            match sent {
                Ok(sequence) => {
                    self.sent += 1;
                    self.flying.push_back(Flight { sequence, number: self.sent, _dead: std::mem::take(&mut self.dead) });
                }
                Err(e) => return self.check(Err(e)),
            }
        }
        Ok(())
    }

    /// Send one launch alone and wait for it.
    fn run(&mut self, held: &Held) -> Result<()> {
        self.start()?;
        let module = self.kernels.modules[held.module];
        let channel = self.kernels.channel.as_mut().expect("started");
        // SAFETY: as in `flush`.
        let sent = unsafe { channel.launch_one(module, &held.describe()) };
        self.check(sent)
    }

    /// A chain for each run of launches in `steps`, in order.
    fn prepare(&mut self, launches: &[Held], steps: &[Step], overlap: Option<Overlap>) -> Result<Vec<Chain<'static, 'static>>> {
        self.start()?;
        let gpu = self.gpu;
        let Kernels { channel, modules, .. } = &mut self.kernels;
        let channel = channel.as_mut().expect("started");
        channel.linked_l1_membar = std::env::var("OJAS_OWN_L1_MEMBAR").as_deref() == Ok("1");
        steps
            .iter()
            .filter_map(|s| match s {
                Step::Run(r) => Some(&launches[r.clone()]),
                Step::Zero(..) => None,
            })
            .map(|piece| {
                let stages = overlap.map(|o| {
                    let known: Vec<_> = piece.iter().map(|h| h.access.as_deref()).collect();
                    let stages = overlap::schedule(&known, o.width);
                    if o.log {
                        eprintln!("ojas own overlap: {} launches ({} unknown) in {} stages, widest {}", piece.len(),
                                  known.iter().filter(|k| k.is_none()).count(), stages.len(), stages.iter().map(Vec::len).max().unwrap_or(0));
                    }
                    stages
                });
                let ordered: Vec<&Held> = match &stages {
                    Some(stages) => stages.iter().flatten().map(|&i| &piece[i]).collect(),
                    None => piece.iter().collect(),
                };
                let described: Vec<Launch> = ordered.iter().map(|h| h.describe()).collect();
                let across: Vec<_> = ordered.iter().zip(&described).map(|(h, l)| (modules[h.module], l)).collect();
                match (&stages, overlap) {
                    (Some(stages), Some(o)) => {
                        let sizes: Vec<usize> = stages.iter().map(Vec::len).collect();
                        channel.chain_stages(gpu, &across, &sizes, o.link)
                    }
                    _ => channel.chain_across(gpu, &across, Order::Dependent),
                }
            })
            .collect()
    }

    /// Video memory with unspecified contents. With `now`, the host is about to fill it, so no
    /// gathered launch may name it; without, only launches gathered from here on use it.
    fn vram(&mut self, len: usize, now: bool) -> Result<Block> {
        self.healthy()?;
        if now && len >= OWN_BUFFER {
            return Ok(Block::Whole(self.region(len)?));
        }
        let len = len.next_multiple_of(GRAIN);
        let usable = if now { self.ran } else { u64::MAX };
        let mut found = self.arena.take(len, usable);
        if found.is_none() && !now {
            // Neighbours freed at different times are kept apart for the host's sake; a
            // launch may use them as one.
            self.arena.merge();
            found = self.arena.take(len, usable);
        }
        if found.is_none() && len >= REGION / 4 && (self.ran != self.sent || self.arena.has_empty()) {
            // Regions cannot be joined: before a large block adds one, see what is free once
            // everything has run, and hand back the regions that hold nothing, or they stay
            // beside it unused.
            self.flush()?;
            self.arena.trim();
            found = self.arena.take(len, usable);
        }
        let (region, at) = match found {
            Some(found) => found,
            None => {
                let size = len.max(REGION);
                // on a card nearly full, a region of just this block
                let (memory, size) = match self.region(size) {
                    Ok(memory) => (memory, size),
                    Err(_) => (self.region(len)?, len),
                };
                self.arena.add(memory, size);
                self.arena.take(len, usable).context("a new region holds what it was made for")?
            }
        };
        let address = self.arena.regions[&region].memory.gpu_address() + at as u64;
        Ok(Block::Cut { region, at, len, address })
    }

    /// Video memory from the Resource Manager.
    fn region(&mut self, len: usize) -> Result<VramBuffer<'static>> {
        let gpu = self.gpu;
        match gpu.alloc_vram(len) {
            Ok(m) => Ok(m),
            Err(_) => {
                // give back what nothing is cut from, and try once more
                self.flush()?;
                self.arena.trim();
                gpu.alloc_vram(len)
            }
        }
    }

    /// Gather one launch.
    fn gather(&mut self, held: Held, each: bool) -> Result<()> {
        self.healthy()?;
        if each {
            self.flush()?;
            return self.run(&held).with_context(|| format!("launching {}", held.name));
        }
        self.gathered.push(held);
        // A full batch is sent. A part of one is sent to a GPU that has nothing left to do.
        let early = self.gathered.len() % EARLY == 0
            && self.flying.back().is_some_and(|f| self.kernels.channel.as_ref().is_some_and(|c| c.done(f.sequence)));
        if early || self.gathered.len() >= MAX_BATCH || (self.flying.is_empty() && self.gathered.len() >= EARLY) {
            self.send()?;
        }
        Ok(())
    }

    /// Copy between GPU addresses. Both ranges were checked against their buffers by the caller.
    fn copy(&mut self, dst: u64, src: u64, len: usize) -> Result<()> {
        self.healthy()?;
        if len == 0 {
            return Ok(());
        }
        // SAFETY: both ranges are inside live memory, and the copy ends before the call does.
        let done = unsafe { self.copies.channel.copy(dst, src, len) };
        if let Err(e) = &done {
            self.broken = Some(format!("{e:#}"));
        }
        done
    }

    fn write(&mut self, address: u64, data: &[u8]) -> Result<()> {
        let threads = upload_threads();
        if threads > 0 && data.len() >= 2 * PIECE {
            self.healthy()?;
            for (i, piece) in data.chunks(STAGE).enumerate() {
                let t = std::time::Instant::now();
                let to = address + (i * STAGE) as u64;
                let Copies { channel, stage, .. } = &mut self.copies;
                let from = stage.gpu_address();
                let sent = stage_and_send(stage.as_mut_slice(), piece, threads, |at, len| {
                    // SAFETY: as in `copy`; the staged range is complete and not written again.
                    unsafe { channel.copy(to + at as u64, from + at as u64, len) }
                });
                self.check(sent)?;
                times::add(1, piece.len(), t);
            }
            return Ok(());
        }
        for (i, piece) in data.chunks(STAGE).enumerate() {
            let t = std::time::Instant::now();
            self.copies.stage.as_mut_slice()[..piece.len()].copy_from_slice(piece);
            times::add(0, piece.len(), t);
            let t = std::time::Instant::now();
            let from = self.copies.stage.gpu_address();
            self.copy(address + (i * STAGE) as u64, from, piece.len())?;
            times::add(1, piece.len(), t);
        }
        Ok(())
    }

    /// As `write`, with `fill(offset, out)` writing the staging memory itself, on several
    /// threads.
    fn write_with(&mut self, address: u64, len: usize, fill: &(dyn Fn(usize, &mut [u8]) -> Result<()> + Sync)) -> Result<()> {
        self.healthy()?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(FILLERS);
        for at in (0..len).step_by(STAGE) {
            let n = (len - at).min(STAGE);
            let t = std::time::Instant::now();
            let share = n.div_ceil(threads).next_multiple_of(PIECE);
            let stage = &mut self.copies.stage.as_mut_slice()[..n];
            if share >= n {
                fill(at, stage)?;
            } else {
                std::thread::scope(|scope| {
                    let filling: Vec<_> = stage.chunks_mut(share).enumerate().map(|(i, out)| scope.spawn(move || fill(at + i * share, out))).collect();
                    filling.into_iter().try_for_each(|f| f.join().map_err(|_| anyhow!("a filling thread panicked"))?)
                })?;
            }
            times::add(0, n, t);
            let t = std::time::Instant::now();
            let from = self.copies.stage.gpu_address();
            self.copy(address + at as u64, from, n)?;
            times::add(1, n, t);
        }
        Ok(())
    }

    fn read(&mut self, address: u64, out: &mut [u8]) -> Result<()> {
        for (i, piece) in out.chunks_mut(STAGE).enumerate() {
            let to = self.copies.stage.gpu_address();
            let t = std::time::Instant::now();
            self.copy(to, address + (i * STAGE) as u64, piece.len())?;
            times::add(2, piece.len(), t);
            let t = std::time::Instant::now();
            piece.copy_from_slice(&self.copies.stage.as_slice()[..piece.len()]);
            times::add(3, piece.len(), t);
        }
        Ok(())
    }

    fn zero(&mut self, address: u64, len: usize) -> Result<()> {
        let from = self.copies.zeros.gpu_address();
        for done in (0..len).step_by(ZEROS) {
            self.copy(address + done as u64, from, (len - done).min(ZEROS))?;
        }
        Ok(())
    }
}

/// Host memory the GPU writes events into.
#[derive(Default)]
struct Slots {
    blocks: Vec<HostBuffer<'static>>,
    free: Vec<usize>,
    /// Dropped while their stamps may still be waiting to be sent.
    dead: Vec<usize>,
    /// The last payload handed out; each recording has its own, to tell it was written.
    payload: u32,
}

impl Slots {
    fn take(&mut self, gpu: &'static Gpu) -> Result<usize> {
        if self.free.is_empty() {
            let first = self.blocks.len() * SLOTS;
            self.blocks.push(gpu.alloc_host(SLOTS * SLOT).context("memory for events")?);
            self.free.extend((first..first + SLOTS).rev());
        }
        self.free.pop().context("an event slot")
    }

    fn address(&self, slot: usize) -> u64 { self.blocks[slot / SLOTS].gpu_address() + (slot % SLOTS * SLOT) as u64 }

    /// The clock the GPU wrote for the recording `payload`.
    fn time(&self, slot: usize, payload: u32) -> Result<u64> {
        stamp_time(&self.blocks[slot / SLOTS].as_slice()[slot % SLOTS * SLOT..][..SLOT], payload)
    }
}

/// The clock of a 16-byte stamp that must carry `payload`.
fn stamp_time(stamp: &[u8], payload: u32) -> Result<u64> {
    let word = |at: usize| u64::from_le_bytes(stamp[at..at + 8].try_into().expect("8 bytes"));
    ensure!(word(0) == payload as u64, "the GPU did not write the event (found {:#x}, expected {payload:#x})", word(0));
    Ok(word(8))
}

/// A point in the stream of launches, whose GPU time can be asked for.
pub struct OwnEvent {
    core: Arc<Core>,
    slot: usize,
    /// Of the last recording; none yet, or the last was made inside a captured pass.
    payload: Option<u32>,
}

impl Drop for OwnEvent {
    fn drop(&mut self) {
        let Ok(mut state) = self.core.state.lock() else { return };
        if state.broken.is_some() {
            return;
        }
        if state.stamps.is_empty() {
            state.slots.free.push(self.slot);
        } else {
            state.slots.dead.push(self.slot);
        }
    }
}

/// With `OJAS_OWN_TIMES`: what was done since the last replay ended, printed after each replay.
mod times {
    use std::sync::Mutex;
    use std::time::Instant;
    pub const NAMES: [&str; 7] = ["to-stage", "dma-up", "dma-down", "from-stage", "batch", "replay", "zero"];
    static T: Mutex<([(u32, u64, f64); 7], Option<Instant>)> = Mutex::new(([(0, 0, 0.0); 7], None));
    pub fn on() -> bool { static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ON.get_or_init(|| std::env::var_os("OJAS_OWN_TIMES").is_some()) }
    pub fn add(kind: usize, bytes: usize, since: Instant) {
        if on() {
            let mut t = T.lock().unwrap();
            t.0[kind].0 += 1;
            t.0[kind].1 += bytes as u64;
            t.0[kind].2 += since.elapsed().as_secs_f64();
        }
    }
    pub fn report() {
        if on() {
            let mut t = T.lock().unwrap();
            let wall = t.1.map_or(0.0, |w| w.elapsed().as_secs_f64());
            let parts: Vec<String> = NAMES.iter().zip(&t.0).filter(|(_, v)| v.0 > 0)
                .map(|(n, v)| format!("{n} {}x {} KB {:.0} us", v.0, v.1 / 1024, v.2 * 1e6)).collect();
            let inside: f64 = t.0.iter().map(|v| v.2).sum();
            eprintln!("own times: wall {:.0} us, other {:.0} us | {}", wall * 1e6, (wall - inside) * 1e6, parts.join(" | "));
            *t = ([(0, 0, 0.0); 7], Some(Instant::now()));
        }
    }
}

/// Bytes a staging thread copies at a time.
const PIECE: usize = 512 << 10;

/// `OJAS_OWN_UPLOAD_THREADS`: with 1 or more, a large write is staged by that many threads
/// while the copy channel sends what they have finished. 0 or unset: stage, then send.
fn upload_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("OJAS_OWN_UPLOAD_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(16))
}

/// Copy `data` into `stage` on `threads` threads, handing `send` each finished leading range
/// (offset, length) as soon as there is one. Every byte is sent once, in order.
fn stage_and_send(stage: &mut [u8], data: &[u8], threads: usize, mut send: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
    use std::sync::atomic::{fence, AtomicBool, Ordering};
    let n = data.len().div_ceil(PIECE);
    let done: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let work = Mutex::new(stage[..data.len()].chunks_mut(PIECE).zip(data.chunks(PIECE)).enumerate());
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| loop {
                    let Some((i, (to, from))) = work.lock().ok().and_then(|mut w| w.next()) else { return };
                    to.copy_from_slice(from);
                    // drains this core's write buffers before the piece is announced
                    fence(Ordering::SeqCst);
                    done[i].store(true, Ordering::Release);
                })
            })
            .collect();
        let mut sent = 0;
        while sent < n {
            let mut ready = sent;
            while ready < n && done[ready].load(Ordering::Acquire) {
                ready += 1;
            }
            if ready == sent {
                ensure!(!workers.iter().all(|w| w.is_finished()) || done[sent].load(Ordering::Acquire), "a staging thread stopped early");
                std::hint::spin_loop();
                continue;
            }
            send(sent * PIECE, (ready * PIECE).min(data.len()) - sent * PIECE)?;
            sent = ready;
        }
        Ok(())
    })
}

struct Core {
    ordinal: usize,
    /// What kernels are compiled for.
    arch: &'static str,
    state: Mutex<State>,
    props: OnceLock<DeviceProps>,
}

impl Core {
    /// The process's device `ordinal`, opened on first use and kept.
    fn get(ordinal: usize) -> Result<Arc<Core>> {
        static CORES: Mutex<Vec<Arc<Core>>> = Mutex::new(Vec::new());
        let mut cores = lock(&CORES)?;
        if let Some(core) = cores.iter().find(|c| c.ordinal == ordinal) {
            return Ok(core.clone());
        }
        // The channels and buffers borrow the device; it lives as long as the process.
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open(ordinal).context("opening the GPU with the own driver")?));
        gpu.boost_or_warn();
        let mut zeros = gpu.alloc_host(ZEROS)?;
        zeros.as_mut_slice().fill(0);
        let copies = Copies { channel: CopyChannel::new(gpu)?, stage: gpu.alloc_host(STAGE)?, zeros };
        let state = State { gpu, copies, kernels: Kernels::default(), gathered: Vec::new(), stamps: Vec::new(), slots: Slots::default(), dead: Vec::new(), arena: Arena::default(), sent: 0, ran: 0, flying: VecDeque::new(), keep: false, users: 0, broken: None };
        let arch = gpu.classes().generation.cuda_arch();
        let core = Arc::new(Core { ordinal, arch, state: Mutex::new(state), props: OnceLock::new() });
        cores.push(core.clone());
        Ok(core)
    }
}

// ------------------------------------------------------------------ one CudaGpu

/// What a recording does, in order.
enum Step {
    /// These launches, at most `CHAIN`, as one chain.
    Run(Range<usize>),
    /// Zero this many bytes at this address, on the copy channel.
    Zero(u64, usize),
}

/// The steps of `launches` launches with the zeroings made after as many of them as each says.
fn steps(launches: usize, zeros: &[(usize, u64, usize)]) -> Vec<Step> {
    fn run(out: &mut Vec<Step>, r: Range<usize>) {
        out.extend(r.clone().step_by(CHAIN).map(|at| Step::Run(at..r.end.min(at + CHAIN))));
    }
    let mut out = Vec::new();
    let mut done = 0;
    for &(after, address, len) in zeros {
        run(&mut out, done..after);
        out.push(Step::Zero(address, len));
        done = after;
    }
    run(&mut out, done..launches);
    out
}

/// The launches of one captured pass, and the chains prepared from them.
pub struct OwnRecorded {
    core: Arc<Core>,
    launches: Vec<Held>,
    steps: Vec<Step>,
    /// The channel generation the chains were prepared on, and the chains.
    chains: Mutex<(u64, Vec<Chain<'static, 'static>>)>,
    /// The buffers the steps name.
    _keep: Vec<Arc<Allocation<Block>>>,
}

// SAFETY: the chains are memory and handles of the shared device, not tied to a thread; they
// are made, run and dropped only under the device's lock.
unsafe impl Send for OwnRecorded {}

impl Drop for OwnRecorded {
    fn drop(&mut self) {
        let chains = match self.chains.get_mut() {
            Ok(c) => std::mem::take(&mut c.1),
            Err(poisoned) => std::mem::take(&mut poisoned.into_inner().1),
        };
        match self.core.state.lock() {
            Ok(state) if state.broken.is_none() => {
                drop(chains);
                drop(state);
            }
            _ => std::mem::forget(chains),
        }
    }
}

/// A kernel of a source given to `Device::pipeline`.
#[derive(Clone)]
pub struct OwnPipeline {
    core: Arc<Core>,
    kernel: KernelRef,
}

#[derive(Default)]
struct Capture {
    launches: Vec<Held>,
    /// (launches before it, address, length) of each zeroing.
    zeros: Vec<(usize, u64, usize)>,
    keep: Vec<Arc<Allocation<Block>>>,
    /// What the launches recorded from now on read and write, if that has been said.
    declared: Option<Arc<[Region]>>,
}

#[derive(Default)]
struct Instance {
    /// Kernel name to kernel, for the families this `CudaGpu` has ensured.
    names: HashMap<String, KernelRef>,
    capture: Option<Capture>,
}

pub struct OwnGpu {
    core: Arc<Core>,
    include_paths: Vec<String>,
    /// Send and wait for each launch as it comes.
    each: bool,
    /// Run independent launches of a recording together.
    overlap: Option<Overlap>,
    instance: Mutex<Instance>,
}

/// The device outlives its `CudaGpu`s, as a primary context does not: the last one to go
/// hands back what was kept for reuse.
impl Drop for OwnGpu {
    fn drop(&mut self) {
        let Ok(mut state) = self.core.state.lock() else { return };
        state.users -= 1;
        if state.users == 0 && state.broken.is_none() && state.flush().is_ok() {
            state.keep = false;
            state.arena.trim();
        }
    }
}

/// Ends a capture that its closure left by panicking.
struct Capturing<'a>(&'a OwnGpu);

impl Drop for Capturing<'_> {
    fn drop(&mut self) {
        // taken out first: its buffers must not be dropped under the instance's lock
        let left = self.0.instance.lock().ok().and_then(|mut i| i.capture.take());
        drop(left);
    }
}

impl OwnGpu {
    pub(crate) fn new(ordinal: usize, include_paths: Vec<String>) -> Result<Self> {
        let each = std::env::var("OJAS_OWN_REPLAY").as_deref() == Ok("each");
        let overlap = Overlap::from_env()?;
        let core = Core::get(ordinal)?;
        check_arch(std::env::var("OJAS_CUDA_ARCH").ok().as_deref(), core.arch)?;
        lock(&core.state)?.users += 1;
        Ok(OwnGpu { core, include_paths, each, overlap, instance: Mutex::default() })
    }

    pub(crate) fn properties(&self) -> Result<DeviceProps> {
        if let Some(p) = self.core.props.get() {
            return Ok(p.clone());
        }
        let g = ojas_gpu_rm::probe()?.into_iter().nth(self.core.ordinal).context("the GPU is not listed")?;
        let p = DeviceProps {
            name: g.name,
            memory_bytes: g.vram_kb as usize * 1024,
            // the sub-pipe count is the number of enabled TPCs (OGKM nv_gpu_ops.c)
            multiprocessors: (g.shader_pipe_sub_count * g.sm_per_tpc) as usize,
            compute_capability: ojas_gpu_rm::arch::compute_capability(g.sm_version),
        };
        Ok(self.core.props.get_or_init(|| p).clone())
    }

    /// Compile `source` with NVRTC to a cubin, once per process; with `keep`, through the
    /// on-disk cache.
    fn compile(&self, source: &str, keep: bool) -> Result<Arc<Compiled>> {
        // as the CUDA path: with OJAS_CUDA_WATCHDOG set, loops that check it abort
        let watched;
        let source = if std::env::var_os("OJAS_CUDA_WATCHDOG").is_some() {
            watched = format!("#define OJAS_WATCHDOG 1\n{source}");
            watched.as_str()
        } else {
            source
        };
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (source, &self.include_paths).hash(&mut hasher);
        let key = hasher.finish();
        if let Some(c) = lock(&self.core.state)?.kernels.cache.get(&key) {
            return Ok(c.clone());
        }
        // compiled without the lock: it takes seconds
        let binary = crate::kernel_cache::cubin(keep, source, self.core.arch, &self.include_paths)?;
        let cubin = Cubin::parse(&binary).context("the own driver's loader cannot take this cubin")?;
        let mut state = lock(&self.core.state)?;
        let kernels = &mut state.kernels;
        if let Some(c) = kernels.cache.get(&key) {
            return Ok(c.clone());
        }
        let infos = cubin.kernels.iter().map(|(name, k)| (name.clone(), Arc::new(KernelInfo { params: k.params.iter().map(|p| p.size).collect(), kernel: k.clone() }))).collect();
        let compiled = Arc::new(Compiled { module: kernels.modules.len() + kernels.pending.len(), kernels: infos });
        kernels.stack = cubin.kernels.values().map(|k| k.stack).fold(kernels.stack, u32::max);
        kernels.pending.push(cubin);
        kernels.cache.insert(key, compiled.clone());
        Ok(compiled)
    }

    pub(crate) fn ensure_family(&self, family: &str) -> Result<()> {
        let source = kernels::family_source(family).ok_or_else(|| anyhow!("family '{family}' has no CUDA dialect"))?;
        // kept on disk: the next process then has no compiling to do
        let compiled = self.compile(source, true).with_context(|| format!("compiling family {family}"))?;
        let mut instance = lock(&self.instance)?;
        for name in kernels::all_names().filter(|n| kernels::family_of(n) == Some(family)) {
            let kernel = compiled.kernel(name).with_context(|| format!("family '{family}' compiled but entry '{name}' missing"))?;
            instance.names.insert(name.to_string(), kernel);
        }
        Ok(())
    }

    pub(crate) fn has_kernel(&self, name: &str) -> bool {
        self.instance.lock().is_ok_and(|i| i.names.contains_key(name))
    }

    pub(crate) fn pipeline(&self, source: &str, entry: &str, keep: bool) -> Result<OwnPipeline> {
        let kernel = self.compile(source, keep)?.kernel(entry).with_context(|| format!("entry '{entry}' not in module"))?;
        Ok(OwnPipeline { core: self.core.clone(), kernel })
    }

    fn owns<M: Into<Memory>>(&self, memory: &Allocation<M>) -> Result<()> {
        ensure!(Arc::ptr_eq(&memory.core, &self.core), "memory of another GPU");
        Ok(())
    }

    pub(crate) fn dispatch(&self, name: &str, bufs: &[(&OwnBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3],
                           dynamic_shared: u32) -> Result<()> {
        let instance = lock(&self.instance)?;
        let kernel = instance.names.get(name).cloned().ok_or_else(|| anyhow!("kernel '{name}' not loaded — ensure_family first"))?;
        self.enqueue(instance, kernel, bufs, consts, grid, block, dynamic_shared)
    }

    /// Blocks of `threads` of a loaded kernel that one SM holds at once.
    pub(crate) fn blocks_per_sm(&self, name: &str, threads: u32) -> Result<u32> {
        let instance = lock(&self.instance)?;
        let kernel = instance.names.get(name).ok_or_else(|| anyhow!("kernel '{name}' not loaded — ensure_family first"))?;
        Ok(compute::blocks_per_sm(&kernel.info.kernel, threads))
    }

    pub(crate) fn dispatch_pipeline(&self, f: &OwnPipeline, bufs: &[(&OwnBuf, u64)], consts: &[u32], grid: [u32; 3],
                                    block: [u32; 3], dynamic_shared: u32) -> Result<()> {
        ensure!(Arc::ptr_eq(&f.core, &self.core), "a pipeline of another GPU");
        self.enqueue(lock(&self.instance)?, f.kernel.clone(), bufs, consts, grid, block, dynamic_shared)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue(&self, mut instance: MutexGuard<'_, Instance>, kernel: KernelRef, bufs: &[(&OwnBuf, u64)], consts: &[u32],
               grid: [u32; 3], block: [u32; 3], dynamic_shared: u32) -> Result<()> {
        // CUDA accepts an empty grid and does nothing
        if grid.contains(&0) {
            return Ok(());
        }
        // checked here so that a wrong call fails by itself, not the batch it would join
        let sizes = &kernel.info.params;
        ensure!(sizes.len() == bufs.len() + consts.len() && sizes.iter().enumerate().all(|(i, &s)| s == if i < bufs.len() { 8 } else { 4 }),
                "{} takes arguments of {sizes:?} bytes, given {} buffers and {} constants", kernel.name, bufs.len(), consts.len());
        compute::check_shared(&kernel.info.kernel, dynamic_shared).with_context(|| format!("launching {}", kernel.name))?;
        let mut args = Vec::with_capacity(sizes.len());
        for &(b, off) in bufs {
            self.owns(&b.alloc)?;
            args.push(Arg::Ptr(b.at(off)?));
        }
        args.extend(consts.iter().map(|&v| Arg::U32(v)));
        let mut held = Held { module: kernel.module, name: kernel.name, args, grid, block, dynamic_shared, access: None };
        if let Some(capture) = instance.capture.as_mut() {
            // a declaration that misses one of the addresses is not about this launch
            held.access = capture.declared.as_ref().filter(|d| {
                let addresses = held.args.iter().filter_map(|a| match a {
                    Arg::Ptr(p) => Some(*p),
                    Arg::U32(_) => None,
                });
                overlap::covering(d, addresses).is_some()
            }).cloned();
            capture.keep.extend(bufs.iter().map(|(b, _)| b.alloc.clone()));
            capture.launches.push(held);
            return Ok(());
        }
        lock(&self.core.state)?.gather(held, self.each)
    }

    /// Whether recordings make use of declarations.
    /// Make the waits for the card spin briefly and then nap, so a request costs next to no CPU.
    pub(crate) fn set_sleepy(&self, on: bool) -> Result<()> {
        let mut state = lock(&self.core.state)?;
        state.kernels.sleepy = on;
        if let Some(c) = state.kernels.channel.as_mut() {
            c.set_sleepy(on);
        }
        Ok(())
    }

    pub(crate) fn declares(&self) -> bool { self.overlap.is_some() }

    /// While recording: say what the launches recorded from now on read and write, until the
    /// next call; `None`: not known. A wrong declaration gives wrong results when launches
    /// overlap.
    pub(crate) fn declare(&self, spans: Option<&[Span<'_, OwnBuf>]>) -> Result<()> {
        if self.overlap.is_none() {
            return Ok(());
        }
        let regions = spans.map(|spans| {
            spans.iter().map(|s| {
                self.owns(&s.buf.alloc)?;
                ensure!(s.start.checked_add(s.len).is_some_and(|end| end <= s.buf.len() as u64), "a span of {} bytes at {} of {}", s.len, s.start, s.buf.len());
                let start = s.buf.address() + s.start;
                Ok(Region { start, end: start + s.len, lanes: s.lanes, write: s.write })
            }).collect::<Result<Arc<[Region]>>>()
        });
        // refused or not, no earlier declaration stays in force
        let mut instance = lock(&self.instance)?;
        if let Some(capture) = instance.capture.as_mut() {
            capture.declared = None;
            capture.declared = regions.transpose()?;
        }
        Ok(())
    }

    /// Whether a pass is being captured.
    pub(crate) fn capturing(&self) -> bool { self.instance.lock().is_ok_and(|i| i.capture.is_some()) }

    pub(crate) fn new_event(&self) -> Result<OwnEvent> {
        let slot = {
            let mut state = lock(&self.core.state)?;
            state.healthy()?;
            let gpu = state.gpu;
            state.slots.take(gpu)?
        };
        Ok(OwnEvent { core: self.core.clone(), slot, payload: None })
    }

    /// Have the GPU note its time here among the launches. Inside a captured pass nothing is
    /// recorded, and the event has no time.
    pub(crate) fn record(&self, event: &mut OwnEvent) -> Result<()> {
        ensure!(Arc::ptr_eq(&event.core, &self.core), "an event of another GPU");
        event.payload = None;
        if self.capturing() {
            return Ok(());
        }
        let mut state = lock(&self.core.state)?;
        state.healthy()?;
        state.slots.payload = state.slots.payload.wrapping_add(1).max(1);
        let stamp = Stamp { after: state.gathered.len(), address: state.slots.address(event.slot), payload: state.slots.payload };
        state.stamps.push(stamp);
        event.payload = Some(stamp.payload);
        if state.stamps.len() >= MAX_STAMPS {
            state.flush()?;
        }
        Ok(())
    }

    /// Milliseconds of GPU time from `start` to `end`; waits for both.
    pub(crate) fn elapsed_ms(&self, start: &OwnEvent, end: &OwnEvent) -> Result<f64> {
        let recorded = |e: &OwnEvent| {
            ensure!(Arc::ptr_eq(&e.core, &self.core), "an event of another GPU");
            e.payload.context("an event that was not recorded, or was recorded inside a captured pass")
        };
        let (a, b) = (recorded(start)?, recorded(end)?);
        let state = self.idle("reading an event")?;
        let (from, to) = (state.slots.time(start.slot, a)?, state.slots.time(end.slot, b)?);
        Ok(to.wrapping_sub(from) as i64 as f64 * 1e-6)
    }

    /// The device, with every launch made before this call done. Refused while recording.
    fn idle(&self, what: &str) -> Result<MutexGuard<'_, State>> {
        ensure!(lock(&self.instance)?.capture.is_none(), "{what} inside a captured pass");
        let mut state = lock(&self.core.state)?;
        state.flush()?;
        Ok(state)
    }

    /// Send the gathered launches and wait for them.
    pub(crate) fn flush(&self) -> Result<()> { self.idle("a synchronisation")?.synchronise() }

    /// The launch that zeroes `len` bytes at `address`, both multiples of 16.
    fn zeroing(&self, address: u64, len: usize) -> Result<Held> {
        let kernel = self.compile(FILL, true)?.kernel("ojas_zero").context("the zeroing kernel")?;
        let n = u32::try_from(len / 16).context("too much to zero at once")?;
        Ok(Held { module: kernel.module, name: kernel.name, args: vec![Arg::Ptr(address), Arg::U32(n)],
                  grid: [n.div_ceil(256), 1, 1], block: [256, 1, 1], dynamic_shared: 0, access: None })
    }

    fn wrap(&self, memory: Block, len: usize) -> OwnBuf {
        OwnBuf { alloc: Arc::new(Allocation { core: self.core.clone(), memory: Some(memory), len }) }
    }

    /// Zeroed video memory.
    pub(crate) fn alloc_bytes(&self, len: usize) -> Result<OwnBuf> {
        ensure!(lock(&self.instance)?.capture.is_none(), "a zeroed allocation inside a captured pass");
        let len = len.max(1);
        // compiled before the device's lock is taken
        let mut fill = self.zeroing(0, len.next_multiple_of(16))?;
        let memory = lock(&self.core.state)?.vram(len, false)?;
        fill.args[0] = Arg::Ptr(memory.gpu_address());
        // dropping an allocation takes the lock, so it is made outside it
        let buf = self.wrap(memory, len);
        lock(&self.core.state)?.gather(fill, self.each)?;
        Ok(buf)
    }

    /// Video memory with unspecified contents.
    pub(crate) fn alloc_uninit(&self, len: usize) -> Result<OwnBuf> {
        let len = len.max(1);
        // inside a captured pass the launches that use it are not the gathered ones
        let capturing = self.capturing();
        let memory = lock(&self.core.state)?.vram(len, capturing)?;
        Ok(self.wrap(memory, len))
    }

    pub(crate) fn upload_bytes(&self, data: &[u8]) -> Result<OwnBuf> {
        if data.is_empty() {
            return self.alloc_bytes(0);
        }
        ensure!(lock(&self.instance)?.capture.is_none(), "a copy inside a captured pass");
        let (memory, filled) = {
            let mut state = lock(&self.core.state)?;
            let memory = state.vram(data.len(), true)?;
            let filled = state.write(memory.gpu_address(), data);
            (memory, filled)
        };
        let buf = self.wrap(memory, data.len());
        filled?;
        Ok(buf)
    }

    /// A new buffer of `len` bytes that `fill(offset, out)` writes into the staging memory.
    pub(crate) fn upload_with(&self, len: usize, fill: &(dyn Fn(usize, &mut [u8]) -> Result<()> + Sync)) -> Result<OwnBuf> {
        if len == 0 {
            return self.alloc_bytes(0);
        }
        ensure!(lock(&self.instance)?.capture.is_none(), "a copy inside a captured pass");
        let (memory, filled) = {
            let mut state = lock(&self.core.state)?;
            let memory = state.vram(len, true)?;
            let filled = state.write_with(memory.gpu_address(), len, fill);
            (memory, filled)
        };
        let buf = self.wrap(memory, len);
        filled?;
        Ok(buf)
    }

    /// Keep freed video memory over synchronisations.
    pub(crate) fn keep_pool_memory(&self) -> Result<()> {
        lock(&self.core.state)?.keep = true;
        Ok(())
    }

    /// Undo [`Self::keep_pool_memory`] and hand freed video memory back.
    pub(crate) fn release_pool_memory(&self) -> Result<()> {
        let mut state = self.idle("releasing memory")?;
        state.keep = false;
        state.synchronise()
    }

    pub(crate) fn alloc_host(&self, len: usize) -> Result<OwnHost> {
        let len = len.max(1);
        let memory = {
            let state = lock(&self.core.state)?;
            state.healthy()?;
            state.gpu.alloc_host(len)?
        };
        Ok(OwnHost { alloc: Allocation { core: self.core.clone(), memory: Some(memory), len } })
    }

    pub(crate) fn copy_h2d(&self, dst: &OwnBuf, dst_off: usize, src: &OwnHost, src_off: usize, len: usize) -> Result<()> {
        ensure!(src_off + len <= src.len() && dst_off + len <= dst.len(), "host-to-device copy out of bounds");
        self.owns(&dst.alloc)?;
        self.owns(&src.alloc)?;
        self.idle("a copy")?.copy(dst.address() + dst_off as u64, src.device_address() + src_off as u64, len)
    }

    pub(crate) fn copy_d2h(&self, dst: &mut OwnHost, dst_off: usize, src: &OwnBuf, src_off: usize, len: usize) -> Result<()> {
        ensure!(dst_off + len <= dst.len() && src_off + len <= src.len(), "device-to-host copy out of bounds");
        self.owns(&src.alloc)?;
        self.owns(&dst.alloc)?;
        self.idle("a copy")?.copy(dst.device_address() + dst_off as u64, src.address() + src_off as u64, len)
    }

    pub(crate) fn write_bytes(&self, buf: &OwnBuf, off: usize, data: &[u8]) -> Result<()> {
        self.owns(&buf.alloc)?;
        ensure!(off + data.len() <= buf.len(), "write of {} bytes at {off} into {}", data.len(), buf.len());
        self.idle("a copy")?.write(buf.address() + off as u64, data)
    }

    /// Zero part of a buffer; while recording, it becomes a step of the recording, as a memset
    /// does of a CUDA graph.
    pub(crate) fn zero_bytes(&self, buf: &OwnBuf, off: usize, len: usize) -> Result<()> {
        self.owns(&buf.alloc)?;
        ensure!(off + len <= buf.len(), "zeroing {len} bytes at {off} of {}", buf.len());
        let address = buf.address() + off as u64;
        if let Some(capture) = lock(&self.instance)?.capture.as_mut() {
            capture.keep.push(buf.alloc.clone());
            capture.zeros.push((capture.launches.len(), address, len));
            return Ok(());
        }
        if len > 0 && address % 16 == 0 && len % 16 == 0 {
            let fill = self.zeroing(address, len)?;
            return lock(&self.core.state)?.gather(fill, self.each);
        }
        self.idle("a copy")?.zero(address, len)
    }

    pub(crate) fn read_bytes(&self, buf: &OwnBuf, off: usize, out: &mut [u8]) -> Result<()> {
        self.owns(&buf.alloc)?;
        ensure!(off + out.len() <= buf.len(), "read of {} bytes at {off} from {}", out.len(), buf.len());
        self.idle("a copy")?.read(buf.address() + off as u64, out)
    }

    /// `(free, total)` video memory in bytes.
    pub(crate) fn mem_info(&self) -> Result<(usize, usize)> {
        let (total, free) = lock(&self.core.state)?.gpu.memory_info()?;
        Ok((free as usize, total as usize))
    }

    /// Record the launches and zeroings `f` makes instead of running them; `None` if it makes
    /// none.
    pub(crate) fn capture(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<Option<OwnRecorded>> {
        self.flush()?;
        {
            let mut instance = lock(&self.instance)?;
            ensure!(instance.capture.is_none(), "already capturing");
            instance.capture = Some(Capture::default());
        }
        let guard = Capturing(self);
        let result = f();
        let capture = lock(&self.instance)?.capture.take();
        drop(guard);
        result?;
        let Capture { launches, zeros, keep, declared: _ } = capture.context("the capture was lost")?;
        if launches.is_empty() && zeros.is_empty() {
            return Ok(None);
        }
        let steps = steps(launches.len(), &zeros);
        let chains = {
            let mut state = lock(&self.core.state)?;
            let chains = if self.each { Vec::new() } else { state.prepare(&launches, &steps, self.overlap)? };
            (state.kernels.generation, chains)
        };
        Ok(Some(OwnRecorded { core: self.core.clone(), launches, steps, chains: Mutex::new(chains), _keep: keep }))
    }

    /// Run a recording and wait for it.
    pub(crate) fn replay(&self, recorded: &OwnRecorded) -> Result<()> {
        ensure!(Arc::ptr_eq(&recorded.core, &self.core), "a recording of another GPU");
        let mut chains = lock(&recorded.chains)?;
        let mut state = self.idle("a replay")?;
        if !self.each {
            state.start()?;
            if chains.0 != state.kernels.generation || chains.1.is_empty() {
                chains.1.clear();
                chains.1 = state.prepare(&recorded.launches, &recorded.steps, self.overlap)?;
                chains.0 = state.kernels.generation;
            }
        }
        let replayed = std::time::Instant::now();
        let mut next = chains.1.iter();
        for step in &recorded.steps {
            match step {
                Step::Zero(address, len) => state.zero(*address, *len)?,
                Step::Run(r) if self.each => {
                    for i in r.clone() {
                        let held = &recorded.launches[i];
                        state.run(held).with_context(|| format!("replaying launch {i}, {}", held.name))?;
                    }
                }
                Step::Run(_) => {
                    let chain = next.next().context("a chain for every run of launches")?;
                    let channel = state.kernels.channel.as_mut().expect("started");
                    // SAFETY: as in `State::flush`; the chain holds those launches, in order,
                    // prepared on this channel, and the recording keeps their buffers.
                    let ran = unsafe { channel.run(chain) };
                    state.check(ran)?;
                }
            }
        }
        times::add(5, recorded.launches.len(), replayed);
        times::report();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_architecture_asked_for_must_be_the_cards() {
        assert!(check_arch(None, "sm_120").is_ok() && check_arch(Some("sm_86"), "sm_86").is_ok());
        assert!(check_arch(Some("sm_86"), "sm_120").is_err());
    }

    #[test]
    fn staging_threads_send_every_byte_once_and_in_order() {
        for len in [PIECE * 2, PIECE * 7 + 13, 5_900_000] {
            for threads in [1, 3, 8] {
                let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
                let mut stage = vec![0u8; len + 100];
                let mut next = 0;
                stage_and_send(&mut stage, &data, threads, |at, n| {
                    assert_eq!(at, next);
                    next += n;
                    Ok(())
                })
                .unwrap();
                assert_eq!(next, len);
                assert_eq!(&stage[..len], &data[..]);
            }
        }
    }

    #[test]
    fn a_stamp_carries_its_payload_and_time() {
        let mut stamp = [0u8; SLOT];
        stamp[..8].copy_from_slice(&5u64.to_le_bytes());
        stamp[8..].copy_from_slice(&1_000_000_123u64.to_le_bytes());
        assert_eq!(stamp_time(&stamp, 5).unwrap(), 1_000_000_123);
        assert!(stamp_time(&stamp, 6).is_err());
    }

    #[test]
    fn overlap_settings() {
        for off in [None, Some(""), Some("0")] {
            assert_eq!(Overlap::parse(off, Some("junk"), true).unwrap(), None);
        }
        assert_eq!(Overlap::parse(Some("1"), None, false).unwrap(), Some(Overlap { width: 8, link: false, log: false }));
        assert_eq!(Overlap::parse(Some("chain"), Some("2"), true).unwrap(), Some(Overlap { width: 2, link: true, log: true }));
        for (mode, width) in [("yes", None), ("1", Some("0")), ("1", Some("9")), ("1", Some("x"))] {
            assert!(Overlap::parse(Some(mode), width, false).is_err());
        }
    }

    #[test]
    fn blocks_are_cut_joined_and_kept_from_the_host_until_due() {
        let mut a = Arena::<()>::default();
        assert_eq!(a.take(1, u64::MAX), None);
        a.add((), 100);
        let x = a.take(40, 0).unwrap();
        let y = a.take(40, 0).unwrap();
        assert_eq!((x, y), ((0, 0), (0, 40)));
        // x is freed while launches that may name it are gathered, to run as batch 1
        a.put(0, 0, 40, 1);
        assert_eq!(a.take(40, 0), None, "the host may not fill it yet, and 20 are left");
        assert_eq!(a.take(30, u64::MAX), Some((0, 0)), "a launch may");
        a.put(0, 0, 30, 1);
        a.put(0, 40, 40, 1);
        assert_eq!(a.take(90, u64::MAX), None, "the clean end stays apart");
        a.merge();
        assert_eq!(a.take(90, 0), None, "merged with what waits, it waits too");
        a.settle(1);
        assert_eq!(a.take(100, 1), Some((0, 0)), "all one hole again");
        a.put(0, 0, 100, 0);
        a.add((), 50);
        assert_eq!(a.take(10, 1), Some((1, 0)), "the smallest hole that holds it");
        a.trim();
        assert_eq!(a.regions.keys().copied().collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn steps_cut_at_zeroings() {
        let kinds = |s: Vec<Step>| s.iter().map(|s| match s {
            Step::Run(r) => format!("{}..{}", r.start, r.end),
            Step::Zero(a, _) => format!("z{a}"),
        }).collect::<Vec<_>>().join(" ");
        assert_eq!(kinds(steps(3, &[])), "0..3");
        assert_eq!(kinds(steps(3, &[(0, 1, 4), (2, 2, 4), (2, 3, 4), (3, 4, 4)])), "z1 0..2 z2 z3 2..3 z4");
        assert_eq!(kinds(steps(CHAIN + 2, &[(1, 7, 4)])), format!("0..1 z7 1..{} {}..{}", CHAIN + 1, CHAIN + 1, CHAIN + 2));
    }
}
