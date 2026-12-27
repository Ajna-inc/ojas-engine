//! Kernel launches on a compute channel of our own: the cubin's image in video memory, and for
//! each launch a queue meta data record with constant bank 0 (the launch dimensions, the shared
//! and local memory windows, then the arguments) behind it.
//!
//! A single launch waits, with a deadline, before it returns. A `Chain` of dependent launches is
//! prepared once, records and commands, and replayed with one ring entry and one doorbell.

use crate::arch::Generation;
use crate::channel::{store_fence, Channel, Commands, Engine, Mapped, PUSH_BYTES};
use crate::cubin::{Cubin, Kernel};
use crate::mem::{Gpu, HostBuffer, VramBuffer};
use crate::qmd::{self, Qmd};
use crate::sys::*;
use anyhow::{bail, ensure, Context, Result};

/// Where the shared and local memory windows sit in a kernel's address space; clear of
/// anything RM hands out.
const SHARED_WINDOW: u64 = 0x7294_0000_0000;
const LOCAL_WINDOW: u64 = 0x7293_0000_0000;
/// The initial stack pointer the driver puts in bank 0.
const STACK_TOP: u64 = 0xff_fdc0;
/// Local memory per thread beyond the stack a kernel asks for.
const LOCAL_BASE_BYTES: u32 = 0x240;
/// Shared memory the hardware keeps for itself in every block.
const SHARED_RESERVED: usize = 0x400;
/// The most shared memory a block of sm_86 can give its kernel, static and dynamic together.
pub const MAX_SHARED: usize = (100 << 10) - SHARED_RESERVED;

const LAUNCH_BYTES: usize = 4096;
const MAX_CHAIN: usize = 4096;
/// The most launches one `batch` takes.
pub const MAX_BATCH: usize = 256;

/// What of a launch record and its constant bank 0 differs between the generations.
#[derive(Debug)]
struct Abi {
    generation: Generation,
    /// Words of a record.
    record_words: usize,
    /// Where bank 0 starts, in bytes from the record.
    bank0_at: usize,
    /// The room one launch of a batch or chain takes: its record and bank 0.
    slot: usize,
    /// Where the driver's values lie in bank 0, in 32-bit words.
    block_dim: usize,
    grid_dim: usize,
    shared_window: usize,
    local_window: usize,
    stack_top: usize,
    /// Words of the stack top: Ampere takes 64 bits, Blackwell has one word before the arguments.
    stack_words: usize,
    /// The least bank 0 is, in words.
    bank0_words: usize,
    first_dependent: qmd::Dependent,
    cwd_membar: qmd::Field,
}

const AMPERE: Abi = Abi {
    generation: Generation::Ampere,
    record_words: qmd::WORDS,
    bank0_at: qmd::WORDS * 4,
    slot: 1024,
    block_dim: 0,
    grid_dim: 3,
    shared_window: 6,
    local_window: 8,
    stack_top: 10,
    stack_words: 2,
    bank0_words: 12,
    first_dependent: qmd::DEPENDENT_QMD0,
    cwd_membar: qmd::CWD_MEMBAR_TYPE,
};

/// The driver's area of bank 0 on `sm_120` is 0x380 bytes: read from the code nvcc makes
/// (`c[0x0][0x360]` the block, `0x370` the grid, `0x37c` the stack top, `0x2f0` and `0x2f8` the
/// windows), and as tinygrad fills the windows and the stack top.
const BLACKWELL: Abi = Abi {
    generation: Generation::Blackwell,
    record_words: qmd::MAX_WORDS,
    bank0_at: 512,
    slot: 2048,
    block_dim: 0x360 / 4,
    grid_dim: 0x370 / 4,
    shared_window: 0x2f0 / 4,
    local_window: 0x2f8 / 4,
    stack_top: 0x37c / 4,
    stack_words: 1,
    bank0_words: 0x380 / 4,
    first_dependent: qmd::v5::DEPENDENT_QMD0,
    cwd_membar: qmd::v5::CWD_MEMBAR_TYPE,
};

impl Abi {
    fn of(generation: Generation) -> &'static Abi {
        match generation {
            Generation::Ampere => &AMPERE,
            Generation::Blackwell => &BLACKWELL,
        }
    }
}

/// The most time stamps one `batch_stamped` takes.
pub const MAX_STAMPS: usize = 512;

/// A time stamp the GPU writes among the launches of a batch.
#[derive(Debug, Clone, Copy)]
pub struct Stamp {
    /// Written once this many of the batch's launches have finished, before the rest start.
    pub after: usize,
    /// 16 bytes, 16-byte aligned: `payload` as 64 bits, then the time in nanoseconds.
    pub address: u64,
    pub payload: u32,
}

/// The commands of a batch of `launches` records at `base`, `slot` bytes apart, each naming the next unless a
/// stamp comes between them: there the stream releases the stamp, waits for idle and starts
/// the next record itself.
fn batch_commands(base: u64, slot: usize, launches: usize, stamps: &[Stamp]) -> Commands {
    let mut commands = Commands::new(Engine::Compute);
    let mut stamps = stamps.iter().peekable();
    for i in 0..=launches {
        let mut stamped = false;
        while let Some(s) = stamps.next_if(|s| s.after <= i) {
            commands.stamp(s.address, s.payload);
            stamped = true;
        }
        if i < launches && (i == 0 || stamped) {
            if i > 0 {
                commands.method(C_WAIT_FOR_IDLE, &[0]);
            }
            commands.method(C_SEND_PCAS_A, &[((base + (i * slot) as u64) >> 8) as u32]);
            commands.method(C_SEND_SIGNALING_PCAS2_B, &[C_PCAS_PREFETCH_SCHEDULE]);
        }
    }
    commands
}

/// How one record of a chain gets started.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Start {
    /// The record before it names it.
    Linked,
    /// The command stream schedules it, beside whatever was scheduled since the last wait.
    Stream,
    /// The command stream waits for the engine to go idle, then schedules it.
    AfterIdle,
}

/// How the records of stages of these sizes get started: those of a stage together, each stage
/// after the engine is idle. With `link`, a stage of one launch following a stage of one is
/// named by that one's record instead, as in `Order::Dependent`.
fn starts(sizes: impl IntoIterator<Item = usize>, link: bool) -> Vec<Start> {
    let mut out = Vec::new();
    let mut before = 0;
    for n in sizes {
        for k in 0..n {
            out.push(match (k, before) {
                (0, 0) => Start::Stream,
                (0, 1) if link && n == 1 => Start::Linked,
                (0, _) => Start::AfterIdle,
                _ => Start::Stream,
            });
        }
        before = n;
    }
    out
}

/// The stream of a chain whose records are at `base`, `slot` bytes apart, and get started as
/// `starts` says.
fn chain_commands(base: u64, slot: usize, starts: &[Start]) -> Commands {
    let mut commands = Commands::new(Engine::Compute);
    for (i, &start) in starts.iter().enumerate() {
        if start == Start::AfterIdle {
            commands.method(C_WAIT_FOR_IDLE, &[0]);
        }
        if start != Start::Linked {
            commands.method(C_SEND_PCAS_A, &[((base + (i * slot) as u64) >> 8) as u32]);
            commands.method(C_SEND_SIGNALING_PCAS2_B, &[C_PCAS_PREFETCH_SCHEDULE]);
        }
    }
    commands
}

/// Local memory per thread, and per TPC, for kernels needing at most `stack` bytes of stack.
fn local_memory(stack: u32, sm_per_tpc: u32, warps: u32) -> (u32, u64) {
    let per_thread = (stack + LOCAL_BASE_BYTES).next_multiple_of(32);
    let per_tpc = ((per_thread as u64 * 32).next_multiple_of(0x200) * warps as u64 * sm_per_tpc as u64).next_multiple_of(0x8000);
    (per_thread, per_tpc)
}

/// What a compute channel is told once: the shared and local memory windows, and where local
/// memory is.
fn setup_commands(local: u64, per_tpc: u64) -> Commands {
    let hi_lo = |a: u64| [(a >> 32) as u32, a as u32];
    let mut setup = Commands::new(Engine::Compute);
    setup.method(C_LOCAL_MEMORY_WINDOW_A, &hi_lo(LOCAL_WINDOW));
    setup.method(C_SHARED_MEMORY_WINDOW_A, &hi_lo(SHARED_WINDOW));
    setup.method(C_LOCAL_MEMORY_A, &hi_lo(local));
    let [hi, lo] = hi_lo(per_tpc);
    setup.method(C_LOCAL_MEMORY_NON_THROTTLED_A, &[hi, lo, 0xff]);
    setup
}

/// Schedule the record at `at`.
fn launch_commands(at: u64) -> Commands {
    let mut commands = Commands::new(Engine::Compute);
    commands.method(C_SEND_PCAS_A, &[(at >> 8) as u32]);
    commands.method(C_SEND_SIGNALING_PCAS2_B, &[C_PCAS_PREFETCH_SCHEDULE]);
    commands
}

/// Constant bank 0 of one launch: the launch dimensions, the shared and local memory windows,
/// the stack top, then the arguments.
fn constant_bank0(abi: &Abi, kernel: &Kernel, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Vec<u32> {
    let mut bank0 = vec![0u32; kernel.bank0.div_ceil(4).max(abi.bank0_words).next_multiple_of(4)];
    bank0[abi.block_dim..abi.block_dim + 3].copy_from_slice(&block);
    bank0[abi.grid_dim..abi.grid_dim + 3].copy_from_slice(&grid);
    for (word, v, words) in [(abi.shared_window, SHARED_WINDOW, 2), (abi.local_window, LOCAL_WINDOW, 2), (abi.stack_top, STACK_TOP, abi.stack_words)] {
        bank0[word..word + words].copy_from_slice(&[v as u32, (v >> 32) as u32][..words]);
    }
    for (param, arg) in kernel.params.iter().zip(args) {
        let word = (kernel.param_base + param.offset) / 4;
        match *arg {
            Arg::U32(v) => bank0[word] = v,
            Arg::Ptr(v) => (bank0[word], bank0[word + 1]) = (v as u32, (v >> 32) as u32),
        }
    }
    bank0
}

/// A kernel argument: a GPU address or a 32-bit scalar.
#[derive(Debug, Clone, Copy)]
pub enum Arg {
    Ptr(u64),
    U32(u32),
}

impl Arg {
    fn size(self) -> usize {
        match self {
            Arg::Ptr(_) => 8,
            Arg::U32(_) => 4,
        }
    }
}

/// One launch of a chain.
pub struct Launch<'a> {
    pub name: &'a str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub args: &'a [Arg],
    /// Bytes of dynamic shared memory (`extern __shared__`) for every block.
    pub dynamic_shared: u32,
}

/// How each launch of a chain is held back until the one before it has finished.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Order {
    /// The command stream waits for the engine to go idle between launches.
    WaitIdle,
    /// Each record names the next, which the GPU schedules itself when the record's grid is done.
    Dependent,
    /// Launches in groups of this many: those of a group are independent of one another and are
    /// started together, and the stream waits for idle before the next group.
    Stages(usize),
}

/// One node of a graph.
pub enum Node<'a> {
    Kernel(Launch<'a>),
    /// Runs nothing; it only gathers what it waits for, so that many successors need not.
    Join,
}

/// What a record does to another when its own grid has finished.
#[derive(Debug, Clone, Copy)]
enum Action {
    /// Start it: for a record that waits for this one alone.
    Schedule(usize),
    /// Take one from its dependence counter; at zero the GPU starts it.
    Decrement(usize),
}

/// Give `node` the actions that reach all of `targets`. A record has room for two, so more
/// targets go through empty records, split in halves; `actions` grows by one entry for each.
fn fan_out(actions: &mut Vec<Vec<Action>>, waits: &[usize], node: usize, targets: &[usize]) {
    let reach = |t: usize| if waits[t] == 1 { Action::Schedule(t) } else { Action::Decrement(t) };
    if targets.len() <= 2 {
        actions[node] = targets.iter().map(|&t| reach(t)).collect();
        return;
    }
    let (left, right) = targets.split_at(targets.len() / 2);
    let mut own = Vec::with_capacity(2);
    for half in [left, right] {
        if let [t] = *half {
            own.push(reach(t));
        } else {
            let empty = actions.len();
            actions.push(Vec::new());
            fan_out(actions, waits, empty, half);
            own.push(Action::Schedule(empty));
        }
    }
    // a start goes first: the second slot is the one seen used for decrements
    own.sort_by_key(|a| matches!(a, Action::Decrement(_)));
    actions[node] = own;
}

/// Launches prepared once and replayed as a whole.
pub struct Chain<'g, 'm> {
    _records: Mapped<'g>,
    commands: HostBuffer<'g>,
    words: usize,
    _module: std::marker::PhantomData<&'m Module<'g>>,
}

/// A cubin loaded into video memory.
pub struct Module<'g> {
    cubin: Cubin,
    memory: VramBuffer<'g>,
}

pub struct ComputeChannel<'g> {
    // The channel goes first: it must not outlive the memory its work uses.
    channel: Channel<'g>,
    launch: Mapped<'g>,
    /// Records of batches: two, so that one can be written while the other runs.
    batch: [Mapped<'g>; 2],
    /// What to wait for before writing each again.
    batch_busy: [u32; 2],
    batch_next: usize,
    _local: VramBuffer<'g>,
    local_per_thread: u32,
    abi: &'static Abi,
    /// Experiment, off unless set: in chains, a record that names the next ends with an L1
    /// memory barrier only (`CWD_MEMBAR_TYPE` = L1_MEMBAR, as the records of CUDA's graphs)
    /// instead of L1 and sysmem. Not yet run on this driver.
    pub linked_l1_membar: bool,
}

impl<'g> ComputeChannel<'g> {
    /// A channel whose kernels need at most `stack` bytes of stack per thread.
    pub fn new(gpu: &'g Gpu, stack: u32) -> Result<Self> {
        let (tpcs, sm_per_tpc, warps, sm_version) = gpu.shader_layout()?;
        let generation = gpu.classes().generation;
        ensure!(sm_version == generation.sm_version(), "SM version {sm_version:#x} is not the {generation:?} one this crate drives ({:#x})", generation.sm_version());
        let abi = Abi::of(generation);
        let (local_per_thread, per_tpc) = local_memory(stack, sm_per_tpc, warps);
        let local = gpu.alloc_vram((per_tpc * tpcs as u64) as usize).context("local memory")?;
        let launch = Mapped::new(gpu, LAUNCH_BYTES)?;
        let batch = [Mapped::new(gpu, MAX_BATCH * abi.slot)?, Mapped::new(gpu, MAX_BATCH * abi.slot)?];
        let mut channel = Channel::new(gpu, Engine::Compute)?;
        let setup = setup_commands(local.gpu_address(), per_tpc);
        channel.submit(setup).context("setting up the compute engine")?;
        Ok(ComputeChannel { channel, launch, batch, batch_busy: [0; 2], batch_next: 0, _local: local, local_per_thread, abi, linked_l1_membar: false })
    }

    pub fn load(&mut self, gpu: &'g Gpu, cubin: Cubin) -> Result<Module<'g>> {
        let want = self.abi.generation.cubin_sm();
        ensure!(cubin.sm == want, "a cubin for sm_{} on a GPU that runs sm_{want}", cubin.sm);
        let mut memory = gpu.alloc_vram(cubin.image.len())?;
        let mut image = cubin.image.clone();
        for &(at, to) in &cubin.pointers {
            image[at..at + 8].copy_from_slice(&(memory.gpu_address() + to as u64).to_le_bytes());
        }
        {
            let mut view = memory.cpu_map()?;
            for (i, chunk) in image.chunks(4).enumerate() {
                let mut word = [0; 4];
                word[..chunk.len()].copy_from_slice(chunk);
                view.write(i, u32::from_le_bytes(word));
            }
            store_fence();
            let last = image.len() / 4 - 1;
            ensure!(view.read(last) == u32::from_le_bytes(image[last * 4..last * 4 + 4].try_into()?), "the image did not read back");
        }
        let mut flush = Commands::new(Engine::Compute);
        flush.method(C_INVALIDATE_SHADER_CACHES_NO_WFI, &[C_INVALIDATE_ALL]);
        self.channel.submit(flush)?;
        Ok(Module { cubin, memory })
    }

    /// The record and bank 0 of one launch, for a slot at GPU address `at`.
    fn record(&self, module: &Module<'g>, launch: &Launch, at: u64) -> Result<(Qmd, Vec<u32>)> {
        let &Launch { name, grid, block, args, dynamic_shared } = launch;
        let kernel = module.cubin.kernels.get(name).with_context(|| format!("no kernel {name}"))?;
        check_args(name, kernel, args)?;
        let threads = block.iter().map(|&b| b as u64).product::<u64>();
        ensure!(grid.iter().chain(&block).all(|&d| d > 0), "{name}: empty launch {grid:?} x {block:?}");
        ensure!(threads <= 1024 && block[0] <= 1024 && block[1] <= 1024 && block[2] <= 64, "{name}: block {block:?} is too large");
        ensure!(grid[1] <= 0xffff && grid[2] <= 0xffff && grid[0] <= i32::MAX as u32, "{name}: grid {grid:?} is too large");
        // 64 Ki registers per SM, handed out 256 at a time per warp, warps four at a time.
        let warps = 65536 / (kernel.registers.max(1) * 32).next_multiple_of(256) / 4 * 4;
        ensure!(threads <= warps as u64 * 32, "{name}: {threads} threads need more than one SM's registers");
        if kernel.stack + LOCAL_BASE_BYTES > self.local_per_thread {
            bail!("{name} needs {} bytes of stack; the channel was set up for {}", kernel.stack, self.local_per_thread - LOCAL_BASE_BYTES);
        }

        let bank0 = constant_bank0(self.abi, kernel, grid, block, args);
        // SEND_PCAS_A carries the record's address shifted into 32 bits.
        ensure!(at % 256 == 0 && at >> 40 == 0, "launch record at {at:#x}");
        let qmd = describe(self.abi, kernel, module.memory.gpu_address(), at + self.abi.bank0_at as u64, bank0.len() * 4, grid, block, dynamic_shared, self.local_per_thread)?;
        Ok((qmd, bank0))
    }

    /// Launch `name` over `grid` blocks of `block` threads, with no dynamic shared memory, and
    /// wait for it.
    ///
    /// # Safety
    /// `args` must be what the kernel expects, every address in them must cover all the kernel
    /// reads and writes through it inside live mappings of this channel's `Gpu`, and nothing
    /// else may touch what it writes until the call returns without error.
    pub unsafe fn launch(&mut self, module: &Module<'g>, name: &str, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Result<()> {
        // SAFETY: the caller's, passed on.
        unsafe { self.launch_one(module, &Launch { name, grid, block, args, dynamic_shared: 0 }) }
    }

    /// As `launch`, for a launch described in full.
    ///
    /// # Safety
    /// As `launch`.
    pub unsafe fn launch_one(&mut self, module: &Module<'g>, launch: &Launch) -> Result<()> {
        let name = launch.name;
        let at = self.launch.memory.gpu_address();
        let (qmd, bank0) = self.record(module, launch, at)?;
        ensure!(self.abi.bank0_at + bank0.len() * 4 <= LAUNCH_BYTES, "{name}: arguments do not fit");
        write_slot(self.abi, &mut self.launch, 0, &qmd, &bank0);
        // The record invalidates the data and constant caches itself; the fence before the
        // doorbell covers these writes.
        self.channel.submit(launch_commands(at)).with_context(|| format!("launching {name}"))
    }

    /// Launch up to `MAX_BATCH` kernels, each starting when the one before it has finished,
    /// and wait for the last. Nothing is allocated: the records go into one standing buffer.
    ///
    /// # Safety
    /// As `launch`, for every launch.
    pub unsafe fn batch(&mut self, launches: &[(&Module<'g>, &Launch)]) -> Result<()> {
        ensure!(!launches.is_empty(), "1 to {MAX_BATCH} launches");
        // SAFETY: the caller's, passed on.
        unsafe { self.batch_stamped(launches, &[]) }
    }

    /// As `batch`, with time stamps written between the launches; there may be stamps and no
    /// launches. `stamps` are in the order of `after`.
    ///
    /// # Safety
    /// As `launch`, for every launch; every stamp's 16 bytes must lie in a live mapping of this
    /// channel's `Gpu` that nothing else touches until the call returns without error.
    pub unsafe fn batch_stamped(&mut self, launches: &[(&Module<'g>, &Launch)], stamps: &[Stamp]) -> Result<()> {
        // SAFETY: the caller's, passed on; nothing is handed back before the wait.
        let sequence = unsafe { self.batch_start(launches, stamps) }?;
        self.wait(sequence)
    }

    /// As `batch_stamped` without waiting: returns what to [`wait`](Self::wait) for. Batches
    /// run one after another, in the order they are started; with two unfinished, a third
    /// waits for the first.
    ///
    /// # Safety
    /// As `batch_stamped`, but until the wait for the returned number returns without error
    /// rather than until this call does.
    pub unsafe fn batch_start(&mut self, launches: &[(&Module<'g>, &Launch)], stamps: &[Stamp]) -> Result<u32> {
        ensure!(launches.len() <= MAX_BATCH, "1 to {MAX_BATCH} launches");
        ensure!(!launches.is_empty() || !stamps.is_empty(), "an empty batch");
        ensure!(stamps.len() <= MAX_STAMPS, "at most {MAX_STAMPS} time stamps");
        ensure!(stamps.windows(2).all(|w| w[0].after <= w[1].after) && stamps.iter().all(|s| s.after <= launches.len() && s.address % 16 == 0),
                "time stamps out of order, past the batch or misaligned");
        let k = self.batch_next;
        if !self.channel.done(self.batch_busy[k]) {
            self.channel.wait(self.batch_busy[k])?;
        }
        let base = self.batch[k].memory.gpu_address();
        let abi = self.abi;
        for (i, &(module, launch)) in launches.iter().enumerate() {
            let at = base + (i * abi.slot) as u64;
            let (mut qmd, bank0) = self.record(module, launch, at)?;
            ensure!(abi.bank0_at + bank0.len() * 4 <= abi.slot, "{}: arguments do not fit", launch.name);
            if i + 1 < launches.len() && !stamps.iter().any(|s| s.after == i + 1) {
                schedule_next(abi, &mut qmd, at + abi.slot as u64);
            }
            write_slot(abi, &mut self.batch[k], i, &qmd, &bank0);
        }
        // the first record must not start beside what a batch before this one still runs
        let mut commands = Commands::new(Engine::Compute);
        commands.method(C_WAIT_FOR_IDLE, &[0]);
        commands.words.extend(batch_commands(base, abi.slot, launches.len(), stamps).words);
        let room = PUSH_BYTES / 2;
        let sequence = self.channel.start(None, commands, k * room, room).with_context(|| match launches.first() {
            Some((_, first)) => format!("a batch of {} launches from {}", launches.len(), first.name),
            None => "writing time stamps".into(),
        })?;
        self.batch_busy[k] = sequence;
        self.batch_next = k ^ 1;
        Ok(sequence)
    }

    /// With `on`, every wait on this channel spins briefly and then naps between looks, so a
    /// waiting thread burns next to no CPU; a wait ends up to a few tens of microseconds late.
    pub fn set_sleepy(&mut self, on: bool) { self.channel.sleepy = on; }

    /// Whether the batch that gave `sequence` has finished; a failure shows only in `wait`.
    pub fn done(&self, sequence: u32) -> bool { self.channel.done(sequence) }

    /// Wait for the batch that gave `sequence`, and so for those started before it.
    pub fn wait(&mut self, sequence: u32) -> Result<()> { self.channel.wait(sequence) }

    /// Prepare `launches`, ordered among themselves as `order` says, for replay.
    pub fn chain<'m>(&mut self, gpu: &'g Gpu, module: &'m Module<'g>, launches: &[Launch], order: Order) -> Result<Chain<'g, 'm>> {
        let launches: Vec<_> = launches.iter().map(|l| (module, l)).collect();
        self.chain_across(gpu, &launches, order)
    }

    /// As `chain`, for kernels that need not come from one module.
    pub fn chain_across<'m>(&mut self, gpu: &'g Gpu, launches: &[(&'m Module<'g>, &Launch)], order: Order) -> Result<Chain<'g, 'm>> {
        let n = launches.len();
        let starts = match order {
            Order::WaitIdle => starts(std::iter::repeat_n(1, n), false),
            Order::Dependent => starts(std::iter::repeat_n(1, n), true),
            Order::Stages(width) => {
                ensure!(width > 0, "a stage of no launches");
                starts((0..n).step_by(width).map(|at| width.min(n - at)), false)
            }
        };
        self.prepare_chain(gpu, launches, &starts)
    }

    /// Prepare `launches` for replay in stages: `sizes[k]` launches, in order, form stage `k`.
    /// Those of a stage must be independent of one another; they are started together, and
    /// the next stage after the engine is idle. With `link`, a run of stages of one launch is
    /// a dependent chain: each record names the next.
    pub fn chain_stages<'m>(&mut self, gpu: &'g Gpu, launches: &[(&'m Module<'g>, &Launch)], sizes: &[usize], link: bool) -> Result<Chain<'g, 'm>> {
        ensure!(sizes.iter().all(|&n| n > 0) && sizes.iter().sum::<usize>() == launches.len(), "stages {sizes:?} do not hold {} launches", launches.len());
        self.prepare_chain(gpu, launches, &starts(sizes.iter().copied(), link))
    }

    fn prepare_chain<'m>(&mut self, gpu: &'g Gpu, launches: &[(&'m Module<'g>, &Launch)], starts: &[Start]) -> Result<Chain<'g, 'm>> {
        ensure!((1..=MAX_CHAIN).contains(&launches.len()), "1 to {MAX_CHAIN} launches");
        let abi = self.abi;
        let mut records = Mapped::new(gpu, launches.len() * abi.slot)?;
        let base = records.memory.gpu_address();
        for (i, &(module, launch)) in launches.iter().enumerate() {
            let at = base + (i * abi.slot) as u64;
            let (mut qmd, bank0) = self.record(module, launch, at)?;
            ensure!(abi.bank0_at + bank0.len() * 4 <= abi.slot, "{}: arguments do not fit", launch.name);
            if starts.get(i + 1) == Some(&Start::Linked) {
                schedule_next(abi, &mut qmd, at + abi.slot as u64);
                if self.linked_l1_membar {
                    qmd.set(abi.cwd_membar, qmd::CWD_MEMBAR_L1_MEMBAR);
                }
            }
            write_slot(abi, &mut records, i, &qmd, &bank0);
        }
        let commands = chain_commands(base, abi.slot, starts);
        store_fence();
        let mut buffer = gpu.alloc_host(commands.words.len() * 4)?;
        for (i, &w) in commands.words.iter().enumerate() {
            buffer.write_volatile(i, w);
        }
        Ok(Chain { _records: records, commands: buffer, words: commands.words.len(), _module: std::marker::PhantomData })
    }

    /// Prepare a graph in which node `i` starts once every node of `waits_for[i]`, all earlier
    /// than `i`, has finished, with the GPU's scheduler doing the waiting: records count their
    /// predecessors down and start one another. The counts are consumed by a run, so with
    /// `reload` every run first rewrites the records from the command stream; without it the
    /// graph may be run only once.
    pub fn graph<'m>(&mut self, gpu: &'g Gpu, module: &'m Module<'g>, nodes: &[Node], waits_for: &[Vec<usize>], reload: bool) -> Result<Chain<'g, 'm>> {
        let abi = self.abi;
        ensure!(abi.generation == Generation::Ampere, "counted graphs are written for Ampere records only");
        ensure!(!nodes.is_empty() && nodes.len() == waits_for.len(), "a list of predecessors for every node");
        let mut waits: Vec<usize> = Vec::with_capacity(nodes.len());
        let mut after = vec![Vec::new(); nodes.len()];
        for (i, list) in waits_for.iter().enumerate() {
            for (k, &p) in list.iter().enumerate() {
                ensure!(p < i && !list[..k].contains(&p), "node {i}: predecessor {p} is not an earlier node named once");
                after[p].push(i);
            }
            ensure!(list.len() < 1 << 16, "node {i}: too many predecessors");
            waits.push(list.len());
        }
        let mut actions = vec![Vec::new(); nodes.len()];
        for (i, targets) in after.iter().enumerate() {
            // empty records made on the way wait for one record each
            let mut all = waits.clone();
            all.resize(actions.len() + 2 * targets.len(), 1);
            fan_out(&mut actions, &all, i, targets);
        }
        ensure!(actions.len() <= MAX_CHAIN, "{} records, at most {MAX_CHAIN}", actions.len());
        waits.resize(actions.len(), 1);

        let mut records = Mapped::new(gpu, actions.len() * abi.slot)?;
        let base = records.memory.gpu_address();
        let slot = |i: usize| base + (i * abi.slot) as u64;
        let mut commands = Commands::new(Engine::Compute);
        for (i, own) in actions.iter().enumerate() {
            let (mut qmd, bank0) = match nodes.get(i) {
                Some(Node::Kernel(launch)) => {
                    let (qmd, bank0) = self.record(module, launch, slot(i))?;
                    ensure!(abi.bank0_at + bank0.len() * 4 <= abi.slot, "{}: arguments do not fit", launch.name);
                    (qmd, bank0)
                }
                _ => {
                    ensure!(slot(i) >> 40 == 0, "launch record at {:#x}", slot(i));
                    (empty_record(self.local_per_thread, abi.generation.sm_version()), Vec::new())
                }
            };
            qmd.set(qmd::REQUIRE_SCHEDULING_PCAS, 1);
            qmd.set(qmd::SELF_COPY_ON_COMPLETION, 1);
            let counted = i < nodes.len() && waits[i] > 1;
            if counted {
                qmd.set(qmd::DEPENDENCE_COUNTER, waits[i] as u64);
            }
            ensure!(own.len() <= 2, "record {i} has {} actions", own.len());
            for (n, &action) in own.iter().enumerate() {
                let (target, code) = match action {
                    Action::Schedule(t) => (t, qmd::DEPENDENT_QMD0_ACTION_SCHEDULE),
                    Action::Decrement(t) => (t, qmd::DEPENDENT_QMD0_ACTION_DECREMENT),
                };
                let (pointer, kind, prefetch, enable) = if n == 0 {
                    (qmd::DEPENDENT_QMD0_POINTER, qmd::DEPENDENT_QMD0_ACTION, qmd::DEPENDENT_QMD0_PREFETCH, qmd::DEPENDENT_QMD0_ENABLE)
                } else {
                    (qmd::DEPENDENT_QMD1_POINTER, qmd::DEPENDENT_QMD1_ACTION, qmd::DEPENDENT_QMD1_PREFETCH, qmd::DEPENDENT_QMD1_ENABLE)
                };
                qmd.set(pointer, slot(target) >> 8);
                qmd.set(kind, code);
                qmd.set(prefetch, 1);
                qmd.set(enable, 1);
            }
            write_slot(abi, &mut records, i, &qmd, &bank0);
            if reload {
                let mut data = vec![0, (slot(i) >> 8) as u32];
                data.extend_from_slice(&qmd.0[..abi.record_words]);
                commands.method(C_SET_INLINE_QMD_ADDRESS_A, &data);
            }
        }
        for (i, list) in waits_for.iter().enumerate() {
            if list.is_empty() {
                ensure!(matches!(nodes[i], Node::Kernel(_)), "node {i}: a join must wait for something");
                commands.method(C_SEND_PCAS_A, &[(slot(i) >> 8) as u32]);
                commands.method(C_SEND_SIGNALING_PCAS2_B, &[C_PCAS_PREFETCH_SCHEDULE]);
            }
        }
        store_fence();
        let mut buffer = gpu.alloc_host(commands.words.len() * 4)?;
        for (i, &w) in commands.words.iter().enumerate() {
            buffer.write_volatile(i, w);
        }
        Ok(Chain { _records: records, commands: buffer, words: commands.words.len(), _module: std::marker::PhantomData })
    }

    /// Run a chain once and wait for its last launch.
    ///
    /// # Safety
    /// As for `launch`, for every launch of the chain, which must have been prepared on this
    /// channel.
    pub unsafe fn run(&mut self, chain: &Chain) -> Result<()> {
        self.channel.submit_after(Some((chain.commands.gpu_address(), chain.words)), Commands::new(Engine::Compute))
    }

    pub fn error(&self) -> Option<String> { self.channel.error() }
}

/// The ways an SM's memory can be split: how much of it is shared memory.
const SPLITS: [usize; 3] = [32 << 10, 64 << 10, 100 << 10];
/// A smaller split, leaving more cache: CUDA's records for a kernel of 1 KiB blocks ask for it.
/// Used with `OJAS_OWN_L1_16K=1` only.
const SMALL_SPLIT: usize = 16 << 10;

/// Blocks of `threads` an SM has warps, block slots and registers for.
fn blocks_by_warps(threads: u32, registers: u32) -> usize {
    let warps = threads.div_ceil(32).max(1) as usize;
    // 48 warps, 32 blocks and 64 Ki registers (handed out 256 at a time per warp) to an SM
    let by_registers = 65536 / (registers.max(1) as usize * 32).next_multiple_of(256);
    (by_registers.min(48) / warps).min(32)
}

/// What a block takes of an SM's shared memory when its kernel uses `bytes`.
fn block_shared(bytes: usize) -> usize { (SHARED_RESERVED + bytes).next_multiple_of(128) }

/// How many blocks of `threads` of `kernel` one SM holds at once, as its registers and shared
/// memory allow with the largest split.
pub fn blocks_per_sm(kernel: &Kernel, threads: u32) -> u32 {
    occupancy(kernel.registers, kernel.shared, threads)
}

/// Refuse a launch of `kernel` asking for more dynamic shared memory than a block can have.
pub fn check_shared(kernel: &Kernel, dynamic: u32) -> Result<()> {
    ensure!(kernel.shared + dynamic as usize <= MAX_SHARED,
            "{} bytes of static and {dynamic} of dynamic shared memory: a block has at most {MAX_SHARED}", kernel.shared);
    Ok(())
}

fn occupancy(registers: u32, shared: usize, threads: u32) -> u32 {
    (SPLITS[SPLITS.len() - 1] / block_shared(shared)).min(blocks_by_warps(threads, registers)) as u32
}

/// How an SM splits its memory between shared memory and cache for a launch: the smallest
/// split that lets as many blocks of `threads` run at once as the largest split would.
fn shared_config(shared: usize, threads: u32, registers: u32) -> Result<usize> {
    static SMALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let small = *SMALL.get_or_init(|| std::env::var("OJAS_OWN_L1_16K").is_ok_and(|v| v == "1"));
    smallest_split(small.then_some(SMALL_SPLIT).into_iter().chain(SPLITS), shared, threads, registers)
}

/// The first of `splits` (ascending) that holds as many blocks as the largest split would.
fn smallest_split(splits: impl Iterator<Item = usize>, shared: usize, threads: u32, registers: u32) -> Result<usize> {
    let most = blocks_by_warps(threads, registers).max(1);
    let fit = |split: usize| (split / shared).min(most);
    let best = fit(SPLITS[SPLITS.len() - 1]);
    let mut splits = splits;
    splits.find(|&s| best > 0 && fit(s) == best).context("too much shared memory")
}

/// Write one record and its bank 0 into slot `i` of `to`.
fn write_slot(abi: &Abi, to: &mut Mapped, i: usize, qmd: &Qmd, bank0: &[u32]) {
    let at = i * abi.slot / 4;
    for (w, &v) in qmd.0[..abi.record_words].iter().enumerate() {
        to.view.write(at + w, v);
    }
    for (w, &v) in bank0.iter().enumerate() {
        to.view.write(at + abi.bank0_at / 4 + w, v);
    }
}

/// Have the GPU start the record at `next` when this one's grid is done.
fn schedule_next(abi: &Abi, qmd: &mut Qmd, next: u64) {
    let d = abi.first_dependent;
    qmd.set(d.pointer, next >> 8);
    qmd.set(d.action, qmd::DEPENDENT_QMD0_ACTION_SCHEDULE);
    qmd.set(d.prefetch, 1);
    qmd.set(d.enable, 1);
}

/// A record with a grid of no blocks: it finishes as soon as it is scheduled.
fn empty_record(local_per_thread: u32, sm: u32) -> Qmd {
    let mut q = Qmd::default();
    for (field, value) in [
        (qmd::QMD_MAJOR_VERSION, 3),
        (qmd::QMD_GROUP_ID, 0x3f),
        (qmd::SM_GLOBAL_CACHING_ENABLE, 1),
        (qmd::INVALIDATE_TEXTURE_HEADER_CACHE, 1),
        (qmd::INVALIDATE_TEXTURE_SAMPLER_CACHE, 1),
        (qmd::INVALIDATE_TEXTURE_DATA_CACHE, 1),
        (qmd::INVALIDATE_SHADER_DATA_CACHE, 1),
        (qmd::API_VISIBLE_CALL_LIMIT, 1),
        (qmd::SAMPLER_INDEX, 1),
        (qmd::BARRIER_COUNT, 1),
        (qmd::SASS_VERSION, sass_version(sm)),
        (qmd::REGISTER_COUNT, 3),
        (qmd::MIN_SM_CONFIG_SHARED_MEM_SIZE, 1),
        (qmd::TARGET_SM_CONFIG_SHARED_MEM_SIZE, 1),
        (qmd::MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a),
        (qmd::SHADER_LOCAL_MEMORY_HIGH_SIZE, local_per_thread as u64),
        (qmd::CTA_THREAD_DIMENSION0, 1),
        (qmd::CTA_THREAD_DIMENSION1, 1),
        (qmd::CTA_THREAD_DIMENSION2, 1),
    ] {
        q.set(field, value);
    }
    q
}

fn check_args(name: &str, kernel: &Kernel, args: &[Arg]) -> Result<()> {
    let want: Vec<usize> = kernel.params.iter().map(|p| p.size).collect();
    let got: Vec<usize> = args.iter().map(|a| a.size()).collect();
    ensure!(want == got, "{name} takes arguments of {want:?} bytes, given {got:?}");
    Ok(())
}

/// The SASS version a record carries for an SM version: 0x86 from 0x806, 0xa4 from 0xa04.
fn sass_version(sm: u32) -> u64 { (((sm & 0xf00) >> 4) | (sm & 0xf)) as u64 }

/// What either version of the record says about one launch.
struct Described<'a> {
    kernel: &'a Kernel,
    program: u64,
    /// The block's share of shared memory, and the SM's split as the record writes it.
    shared: usize,
    config: usize,
    /// (bank, address, length)
    banks: Vec<(u32, u64, usize)>,
    grid: [u32; 3],
    block: [u32; 3],
    local_per_thread: u32,
    sm: u32,
}

#[allow(clippy::too_many_arguments)]
fn describe(abi: &Abi, kernel: &Kernel, image: u64, bank0: u64, bank0_len: usize, grid: [u32; 3], block: [u32; 3], dynamic_shared: u32, local_per_thread: u32) -> Result<Qmd> {
    // The compiler places dynamic shared memory right behind the static, at an offset it has
    // written into the code, so the record only has to make the block's share large enough.
    check_shared(kernel, dynamic_shared)?;
    let shared = block_shared(kernel.shared + dynamic_shared as usize);
    let banks: Vec<_> = std::iter::once((0, bank0, bank0_len)).chain(kernel.banks.iter().map(|(&i, &(at, len))| (i, image + at as u64, len))).collect();
    for &(i, address, len) in &banks {
        ensure!(i < 8 && address % 256 == 0 && len <= 0x1_0000, "constant bank {i} at {address:#x}, {len} bytes");
    }
    let launch = Described {
        kernel,
        program: image + kernel.code.0 as u64,
        shared,
        config: shared_config(shared, block.iter().product(), kernel.registers)? / 4096 + 1,
        banks,
        grid,
        block,
        local_per_thread,
        sm: abi.generation.sm_version(),
    };
    Ok(match abi.generation {
        Generation::Ampere => record_v3(&launch),
        Generation::Blackwell => record_v5(&launch),
    })
}

fn record_v3(l: &Described) -> Qmd {
    let &Described { kernel, program, shared, config, grid, block, local_per_thread, sm, .. } = l;
    let mut q = Qmd::default();
    for (field, value) in [
        (qmd::QMD_MAJOR_VERSION, 3),
        (qmd::QMD_GROUP_ID, 0x3f),
        (qmd::SM_GLOBAL_CACHING_ENABLE, 1),
        (qmd::INVALIDATE_TEXTURE_HEADER_CACHE, 1),
        (qmd::INVALIDATE_TEXTURE_SAMPLER_CACHE, 1),
        (qmd::INVALIDATE_TEXTURE_DATA_CACHE, 1),
        (qmd::INVALIDATE_SHADER_DATA_CACHE, 1),
        (qmd::API_VISIBLE_CALL_LIMIT, 1),
        (qmd::SAMPLER_INDEX, 1),
        (qmd::BARRIER_COUNT, 1),
        (qmd::CWD_MEMBAR_TYPE, qmd::CWD_MEMBAR_L1_SYSMEMBAR),
        (qmd::SASS_VERSION, sass_version(sm)),
        (qmd::REGISTER_COUNT, kernel.registers as u64),
        (qmd::SHARED_MEMORY_SIZE, shared as u64),
        (qmd::MIN_SM_CONFIG_SHARED_MEM_SIZE, config as u64),
        (qmd::TARGET_SM_CONFIG_SHARED_MEM_SIZE, config as u64),
        (qmd::MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a),
        (qmd::SHADER_LOCAL_MEMORY_HIGH_SIZE, local_per_thread as u64),
        (qmd::PROGRAM_ADDRESS_LOWER, program & 0xffff_ffff),
        (qmd::PROGRAM_ADDRESS_UPPER, program >> 32),
        (qmd::PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED, (program >> 8) & 0xffff_ffff),
        (qmd::PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, program >> 40),
        (qmd::PROGRAM_PREFETCH_SIZE, (kernel.code.1 as u64 >> 8).min(0x1ff)),
        (qmd::CTA_RASTER_WIDTH, grid[0] as u64),
        (qmd::CTA_RASTER_HEIGHT, grid[1] as u64),
        (qmd::CTA_RASTER_DEPTH, grid[2] as u64),
        (qmd::CTA_THREAD_DIMENSION0, block[0] as u64),
        (qmd::CTA_THREAD_DIMENSION1, block[1] as u64),
        (qmd::CTA_THREAD_DIMENSION2, block[2] as u64),
    ] {
        q.set(field, value);
    }
    for &(i, address, len) in &l.banks {
        q.set(qmd::constant_buffer_valid(i), 1);
        q.set(qmd::constant_buffer_addr_lower(i), address & 0xffff_ffff);
        q.set(qmd::constant_buffer_addr_upper(i), address >> 32);
        q.set(qmd::constant_buffer_size_shifted4(i), len.div_ceil(16) as u64);
        q.set(qmd::constant_buffer_invalidate(i), 1);
    }
    q
}

/// The record of a Blackwell consumer part, with the values tinygrad's NV backend sets.
fn record_v5(l: &Described) -> Qmd {
    use qmd::v5;
    let &Described { kernel, program, shared, config, grid, block, local_per_thread, sm, .. } = l;
    let mut q = Qmd::default();
    for (field, value) in [
        (v5::QMD_MAJOR_VERSION, 5),
        (v5::QMD_TYPE, v5::QMD_TYPE_GRID_CTA),
        (v5::QMD_GROUP_ID, 0x3f),
        (v5::INVALIDATE_TEXTURE_HEADER_CACHE, 1),
        (v5::INVALIDATE_TEXTURE_SAMPLER_CACHE, 1),
        (v5::INVALIDATE_TEXTURE_DATA_CACHE, 1),
        (v5::INVALIDATE_SHADER_DATA_CACHE, 1),
        (v5::API_VISIBLE_CALL_LIMIT, 1),
        (v5::SAMPLER_INDEX, 1),
        (v5::BARRIER_COUNT, 1),
        (v5::CWD_MEMBAR_TYPE, qmd::CWD_MEMBAR_L1_SYSMEMBAR),
        (v5::SASS_VERSION, sass_version(sm)),
        (v5::REGISTER_COUNT, kernel.registers as u64),
        (v5::SHARED_MEMORY_SIZE_SHIFTED7, shared as u64 >> 7),
        (v5::MIN_SM_CONFIG_SHARED_MEM_SIZE, config as u64),
        (v5::TARGET_SM_CONFIG_SHARED_MEM_SIZE, config as u64),
        (v5::MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a),
        (v5::SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4, local_per_thread as u64 >> 4),
        (v5::PROGRAM_ADDRESS_LOWER_SHIFTED4, (program >> 4) & 0xffff_ffff),
        (v5::PROGRAM_ADDRESS_UPPER_SHIFTED4, program >> 36),
        (v5::PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED, (program >> 8) & 0xffff_ffff),
        (v5::PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, program >> 40),
        (v5::PROGRAM_PREFETCH_SIZE, (kernel.code.1 as u64 >> 8).min(0x1ff)),
        (v5::GRID_WIDTH, grid[0] as u64),
        (v5::GRID_HEIGHT, grid[1] as u64),
        (v5::GRID_DEPTH, grid[2] as u64),
        (v5::CTA_THREAD_DIMENSION0, block[0] as u64),
        (v5::CTA_THREAD_DIMENSION1, block[1] as u64),
        (v5::CTA_THREAD_DIMENSION2, block[2] as u64),
    ] {
        q.set(field, value);
    }
    for &(i, address, len) in &l.banks {
        q.set(v5::constant_buffer_valid(i), 1);
        q.set(v5::constant_buffer_addr_lower_shifted6(i), (address >> 6) & 0xffff_ffff);
        q.set(v5::constant_buffer_addr_upper_shifted6(i), address >> 38);
        q.set(v5::constant_buffer_size_shifted4(i), len.div_ceil(16) as u64);
        q.set(v5::constant_buffer_invalidate(i), 1);
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_splits() {
        // one block fits anyway: the smallest split holding it
        assert_eq!(shared_config(1152, 576, 22).unwrap(), 32 << 10);
        assert_eq!(shared_config(43392, 256, 100).unwrap(), 100 << 10);
        // 28 KiB blocks of 128 threads: three fit the largest split, one the smallest
        assert_eq!(shared_config(28672, 128, 64).unwrap(), 100 << 10);
        // registers allow one block only, so no more shared memory is asked for
        assert_eq!(shared_config(28672, 1024, 64).unwrap(), 32 << 10);
        assert!(shared_config(200 << 10, 128, 64).is_err());
    }

    #[test]
    fn the_small_split() {
        let with = |shared, threads, registers| {
            smallest_split(std::iter::once(SMALL_SPLIT).chain(SPLITS), shared, threads, registers).unwrap()
        };
        // six blocks of 1 KiB fit in 16 KiB; 32 of them do not
        assert_eq!(with(1024, 256, 17), 16 << 10);
        assert_eq!(with(1024, 32, 16), 32 << 10);
        // four fused convolution blocks need the largest split either way
        assert_eq!(with(23552, 256, 64), 100 << 10);
    }

    #[test]
    fn stamps_cut_a_batch() {
        let stamp = |after, address| Stamp { after, address, payload: 7 };
        // the methods of a stream: (method, first data word)
        let methods = |c: Commands| {
            let (mut out, mut at) = (Vec::new(), 0);
            while at < c.words.len() {
                let h = c.words[at];
                out.push(((h & 0x1fff) << 2, c.words[at + 1]));
                at += 1 + ((h >> 16) & 0x1fff) as usize;
            }
            out
        };
        let base = 0x1000_0000u64;
        let pcas = |i: u64| [(C_SEND_PCAS_A, ((base + i * 1024 as u64) >> 8) as u32), (C_SEND_SIGNALING_PCAS2_B, C_PCAS_PREFETCH_SCHEDULE)];
        let at = |a: u32| (HOST_SEM_ADDR_LO, a);
        let idle = (C_WAIT_FOR_IDLE, 0);
        assert_eq!(methods(batch_commands(base, 1024, 3, &[])), pcas(0));
        let got = methods(batch_commands(base, 1024, 3, &[stamp(0, 16), stamp(2, 32), stamp(3, 48)]));
        let want: Vec<_> = [at(16)].into_iter().chain(pcas(0)).chain([at(32), idle]).chain(pcas(2)).chain([at(48)]).collect();
        assert_eq!(got, want);
        assert_eq!(methods(batch_commands(base, 1024, 0, &[stamp(0, 16), stamp(0, 32)])), [at(16), at(32)]);
        // 16 bytes with the time, after the engine is idle
        assert_eq!(batch_commands(base, 1024, 0, &[stamp(0, 16)]).words[1..], [16, 0, 7, 0, 1 | 1 << 20 | 1 << 24 | 1 << 25]);
    }

    #[test]
    fn blocks_on_an_sm() {
        // no shared memory to speak of: 48 warps, 32 blocks
        assert_eq!(occupancy(16, 0, 32), 32);
        assert_eq!(occupancy(16, 0, 256), 6);
        // 127 registers: 16 warps; 42 KiB blocks: two in 100 KiB
        assert_eq!(occupancy(127, 41728, 256), 2);
        assert_eq!(occupancy(32, 48896, 256), 2);
        assert_eq!(occupancy(32, 60000, 256), 1);
        // a block the registers cannot hold
        assert_eq!(occupancy(200, 0, 1024), 0);
    }

    /// A Blackwell launch of the fill kernel: the driver's words of bank 0 where its code reads
    /// them, and the record's fields at their version 5.0 positions.
    #[test]
    fn blackwell_records() {
        use qmd::v5;
        let cubin = Cubin::parse(include_bytes!("../kernels/fill_sm120.cubin")).unwrap();
        let k = &cubin.kernels["fill"];
        let args = [Arg::Ptr(0x12_3456_7800), Arg::Ptr(0x12_3456_7900), Arg::U32(1002)];
        let bank0 = constant_bank0(&BLACKWELL, k, [4096, 2, 3], [256, 1, 1], &args);
        assert_eq!(bank0.len(), 232);
        assert_eq!(bank0[188..192], [0, 0x7294, 0, 0x7293]);
        assert_eq!(bank0[214..216], [0, 0]);
        assert_eq!(bank0[216..224], [256, 1, 1, 0, 4096, 2, 3, 0xff_fdc0]);
        // the first argument right behind the stack top, which is one word
        assert_eq!(bank0[224..229], [0x3456_7800, 0x12, 0x3456_7900, 0x12, 1002]);
        let (per_thread, _) = local_memory(0, 2, 48);
        let (image, at) = (0x12_3456_6000, 0x2_0000_0200);
        let mut q = describe(&BLACKWELL, k, image, at, bank0.len() * 4, [4096, 2, 3], [256, 1, 1], 0, per_thread).unwrap();
        let program = image + k.code.0 as u64;
        for (field, want) in [
            (v5::QMD_MAJOR_VERSION, 5), (v5::QMD_MINOR_VERSION, 0), (v5::QMD_TYPE, 2), (v5::SASS_VERSION, 0xa4),
            (v5::REGISTER_COUNT, k.registers as u64),
            (v5::PROGRAM_ADDRESS_LOWER_SHIFTED4, (program >> 4) & 0xffff_ffff), (v5::PROGRAM_ADDRESS_UPPER_SHIFTED4, program >> 36),
            (v5::SHARED_MEMORY_SIZE_SHIFTED7, 8), (v5::MIN_SM_CONFIG_SHARED_MEM_SIZE, 9), (v5::TARGET_SM_CONFIG_SHARED_MEM_SIZE, 9), (v5::MAX_SM_CONFIG_SHARED_MEM_SIZE, 26),
            (v5::SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4, 36),
            (v5::GRID_WIDTH, 4096), (v5::GRID_HEIGHT, 2), (v5::GRID_DEPTH, 3),
            (v5::CTA_THREAD_DIMENSION0, 256), (v5::CTA_THREAD_DIMENSION1, 1), (v5::CTA_THREAD_DIMENSION2, 1),
            (v5::constant_buffer_valid(0), 1), (v5::constant_buffer_invalidate(0), 1), (v5::constant_buffer_valid(1), 0),
            (v5::constant_buffer_addr_lower_shifted6(0), (at >> 6) & 0xffff_ffff), (v5::constant_buffer_addr_upper_shifted6(0), at >> 38),
            (v5::constant_buffer_size_shifted4(0), 58), (v5::CWD_MEMBAR_TYPE, 1), (v5::DEPENDENT_QMD0_ENABLE, 0),
        ] {
            assert_eq!(q.get(field), want, "field {field:?}");
        }
        schedule_next(&BLACKWELL, &mut q, 0x2_0000_0800);
        assert_eq!([v5::DEPENDENT_QMD0_POINTER, v5::DEPENDENT_QMD0_ACTION, v5::DEPENDENT_QMD0_PREFETCH, v5::DEPENDENT_QMD0_ENABLE].map(|f| q.get(f)), [0x200_0008, 1, 1, 1]);
        // a record and its bank fit the room each has
        for abi in [&AMPERE, &BLACKWELL] {
            assert!(abi.bank0_at >= abi.record_words * 4 && abi.bank0_at % 256 == 0 && abi.slot % 256 == 0);
        }
    }

    #[test]
    fn blackwell_shared_memory_and_tables() {
        let record = |cubin: &[u8], name: &str, dynamic: u32| {
            let c = Cubin::parse(cubin).unwrap();
            let k = &c.kernels[name];
            describe(&BLACKWELL, k, 0x1_0000_0000, 0x2_0000_0200, 0x390, [4, 1, 1], [256, 1, 1], dynamic, 0x240).unwrap()
        };
        let dynamic = include_bytes!("../kernels/dyn_sm120.cubin");
        // 112 static bytes and 4 KiB dynamic over the 1 KiB reserved, rounded to 128, in 128s
        assert_eq!(record(dynamic, "dyn_static", 4096).get(qmd::v5::SHARED_MEMORY_SIZE_SHIFTED7), 5248 / 128);
        assert_eq!(record(dynamic, "dyn_only", MAX_SHARED as u32).get(qmd::v5::SHARED_MEMORY_SIZE_SHIFTED7), 800);
        let table = include_bytes!("../kernels/table_sm120.cubin");
        let q = record(table, "lookup", 0);
        assert_eq!([qmd::v5::constant_buffer_valid(4), qmd::v5::constant_buffer_size_shifted4(4)].map(|f| q.get(f)), [1, 1]);
    }

    /// The streams of the three orders, and of stages of unequal size.
    #[test]
    fn chain_streams() {
        let base = 0x1000_0000u64;
        // I: wait for idle; a number: that record is scheduled
        let show = |s: &[Start]| {
            let c = chain_commands(base, 1024, s);
            let (mut out, mut at) = (Vec::new(), 0);
            while at < c.words.len() {
                let h = c.words[at];
                match (h & 0x1fff) << 2 {
                    C_WAIT_FOR_IDLE => out.push("I".to_string()),
                    C_SEND_PCAS_A => out.push((((c.words[at + 1] as u64) << 8) - base).wrapping_div(1024 as u64).to_string()),
                    m => assert_eq!((m, c.words[at + 1]), (C_SEND_SIGNALING_PCAS2_B, C_PCAS_PREFETCH_SCHEDULE)),
                }
                at += 1 + ((h >> 16) & 0x1fff) as usize;
            }
            out.join(" ")
        };
        assert_eq!(show(&starts([1, 1, 1], false)), "0 I 1 I 2");
        assert_eq!(show(&starts([1, 1, 1], true)), "0");
        assert_eq!(show(&starts([2, 2, 1], false)), "0 1 I 2 3 I 4");
        assert_eq!(show(&starts([1, 1, 3, 1, 1, 1, 2], true)), "0 I 2 3 4 I 5 I 8 9");
        assert_eq!(show(&starts([1, 1, 3, 1, 1, 1, 2], false)), "0 I 1 I 2 3 4 I 5 I 6 I 7 I 8 9");
        // who names the next
        let linked: Vec<usize> = starts([1, 1, 3, 1, 1, 1, 2], true).iter().enumerate().filter(|(_, &s)| s == Start::Linked).map(|(i, _)| i).collect();
        assert_eq!(linked, [1, 6, 7]);
    }

    /// The shared memory fields of the records of launches with dynamic shared memory.
    #[test]
    fn records_with_dynamic_shared() {
        let cubin = Cubin::parse(include_bytes!("../kernels/dyn_sm86.cubin")).unwrap();
        let record = |name: &str, dynamic: u32| {
            let k = &cubin.kernels[name];
            describe(&AMPERE, k, 0x1_0000_0000, 0x2_0000_0100, k.bank0, [4, 1, 1], [256, 1, 1], dynamic, 0x240).map(|q| {
                [qmd::SHARED_MEMORY_SIZE, qmd::MIN_SM_CONFIG_SHARED_MEM_SIZE, qmd::TARGET_SM_CONFIG_SHARED_MEM_SIZE,
                 qmd::MAX_SM_CONFIG_SHARED_MEM_SIZE].map(|f| q.get(f))
            })
        };
        // static shared: none, and 25 words rounded up to the 16 bytes the dynamic part starts on
        assert_eq!((cubin.kernels["dyn_only"].shared, cubin.kernels["dyn_static"].shared), (0, 112));
        // 1 KiB reserved, rounded up to 128; a split of s KiB is written as s / 4 + 1
        assert_eq!(record("dyn_only", 0).unwrap(), [1024, 9, 9, 26]);
        assert_eq!(record("dyn_static", 4096).unwrap(), [5248, 9, 9, 26]);
        // the convolution's 40 KiB: only the largest split holds all the blocks that could run
        assert_eq!(record("dyn_only", 40960).unwrap(), [41984, 26, 26, 26]);
        assert_eq!(record("dyn_only", MAX_SHARED as u32).unwrap(), [100 << 10, 26, 26, 26]);
        assert!(record("dyn_only", MAX_SHARED as u32 + 1).is_err());
        assert!(record("dyn_static", MAX_SHARED as u32 - 111).is_err());
    }

    /// Every target is reached exactly once, through records of at most two actions.
    #[test]
    fn fan_out_reaches_every_target() {
        for n in 1..=16usize {
            for waits_each in [1, 3] {
                let targets: Vec<usize> = (1..=n).collect();
                let waits = vec![waits_each; 64];
                let mut actions = vec![Vec::new(); n + 1];
                fan_out(&mut actions, &waits, 0, &targets);
                assert_eq!(actions.len() - (n + 1), n.saturating_sub(2), "empty records for {n} targets");
                let mut reached = vec![0; actions.len()];
                for list in &actions {
                    assert!(list.len() <= 2);
                    for &a in list {
                        match a {
                            Action::Schedule(t) => reached[t] += 1,
                            Action::Decrement(t) => reached[t] += 1,
                        }
                    }
                }
                assert!(reached[1..].iter().all(|&r| r == 1), "{n}: {reached:?}");
            }
        }
    }
}

/// The records, constant banks and method streams of the Ampere path, pinned word for word: they
/// were recorded before a second GPU generation was added, and must not change with it.
#[cfg(test)]
mod ampere_pins {
    use super::*;

    fn nonzero(words: &[u32]) -> Vec<(usize, u32)> {
        words.iter().copied().enumerate().filter(|&(_, v)| v != 0).collect()
    }

    struct Case {
        cubin: &'static [u8],
        name: &'static str,
        grid: [u32; 3],
        block: [u32; 3],
        dynamic: u32,
        stack: u32,
        bank0_len: usize,
        bank0: &'static [(usize, u32)],
        record: &'static [(usize, u32)],
        linked: &'static [(usize, u32)],
    }

    #[test]
    fn records_and_banks() {
        let cases = [
            Case {
                cubin: include_bytes!("../kernels/fill_sm86.cubin"), name: "fill", grid: [4096, 1, 1], block: [256, 1, 1], dynamic: 0, stack: 0, bank0_len: 96,
                bank0: &[
                    (0, 0x100), (1, 0x1), (2, 0x1), (3, 0x1000), (4, 0x1), (5, 0x1), (7, 0x7294), (9, 0x7293), (10, 0xfffdc0), (88, 0x34567800),
                    (89, 0x12), (90, 0x34567900), (91, 0x12), (92, 0x3ea),
                ],
                record: &[
                    (4, 0x7f), (5, 0x3c000000), (8, 0x1234560), (11, 0x44010000), (12, 0x1000), (13, 0x1), (14, 0x1), (17, 0x34240400),
                    (18, 0x1000030), (19, 0x10001), (20, 0x121201), (23, 0x8000000), (32, 0x100), (33, 0xc40002), (48, 0x23456000), (49, 0x1),
                    (50, 0x240), (51, 0x86000400),
                ],
                linked: &[
                    (4, 0x7f), (5, 0x3c000000), (8, 0x1234560), (11, 0x44010000), (12, 0x1000), (13, 0x1), (14, 0x1), (15, 0x2000004), (16, 0x13),
                    (17, 0x34240400), (18, 0x1000030), (19, 0x10001), (20, 0x121201), (23, 0x8000000), (32, 0x100), (33, 0xc40002), (48, 0x23456000),
                    (49, 0x1), (50, 0x240), (51, 0x86000400),
                ],
            },
            Case {
                cubin: include_bytes!("../kernels/dyn_sm86.cubin"), name: "dyn_static", grid: [3, 2, 5], block: [32, 8, 2], dynamic: 40960, stack: 40, bank0_len: 92,
                bank0: &[
                    (0, 0x20), (1, 0x8), (2, 0x2), (3, 0x3), (4, 0x2), (5, 0x5), (7, 0x7294), (9, 0x7293), (10, 0xfffdc0), (88, 0x34567800),
                    (89, 0x12), (90, 0x3e9), (91, 0x3ea),
                ],
                record: &[
                    (4, 0x7f), (5, 0x3c000000), (8, 0x1234560), (11, 0x44010000), (12, 0x3), (13, 0x2), (14, 0x5), (17, 0x3468a480), (18, 0x200030),
                    (19, 0x20008), (20, 0x340e01), (23, 0x8000000), (32, 0x100), (33, 0xbc0002), (48, 0x23456000), (49, 0x1), (50, 0x280),
                    (51, 0x86000600),
                ],
                linked: &[
                    (4, 0x7f), (5, 0x3c000000), (8, 0x1234560), (11, 0x44010000), (12, 0x3), (13, 0x2), (14, 0x5), (15, 0x2000004), (16, 0x13),
                    (17, 0x3468a480), (18, 0x200030), (19, 0x20008), (20, 0x340e01), (23, 0x8000000), (32, 0x100), (33, 0xbc0002), (48, 0x23456000),
                    (49, 0x1), (50, 0x280), (51, 0x86000600),
                ],
            },
            Case {
                cubin: include_bytes!("../kernels/table_sm86.cubin"), name: "lookup", grid: [7, 1, 1], block: [64, 1, 1], dynamic: 0, stack: 0, bank0_len: 92,
                bank0: &[
                    (0, 0x40), (1, 0x1), (2, 0x1), (3, 0x7), (4, 0x1), (5, 0x1), (7, 0x7294), (9, 0x7293), (10, 0xfffdc0), (88, 0x34567800),
                    (89, 0x12), (90, 0x34567900), (91, 0x12),
                ],
                record: &[
                    (4, 0x7f), (5, 0x3c000000), (8, 0x1234562), (11, 0x44010000), (12, 0x7), (13, 0x1), (14, 0x1), (17, 0x34240400), (18, 0x400030),
                    (19, 0x10001), (20, 0x120e11), (23, 0x8000000), (32, 0x100), (33, 0xbc0002), (40, 0x23456100), (41, 0xc0001), (48, 0x23456200),
                    (49, 0x1), (50, 0x240), (51, 0x86000400),
                ],
                linked: &[
                    (4, 0x7f), (5, 0x3c000000), (8, 0x1234562), (11, 0x44010000), (12, 0x7), (13, 0x1), (14, 0x1), (15, 0x2000004), (16, 0x13),
                    (17, 0x34240400), (18, 0x400030), (19, 0x10001), (20, 0x120e11), (23, 0x8000000), (32, 0x100), (33, 0xbc0002), (40, 0x23456100),
                    (41, 0xc0001), (48, 0x23456200), (49, 0x1), (50, 0x240), (51, 0x86000400),
                ],
            },
        ];
        for k in cases {
            let cubin = Cubin::parse(k.cubin).unwrap();
            let kernel = &cubin.kernels[k.name];
            let args: Vec<Arg> = kernel.params.iter().enumerate().map(|(i, p)| if p.size == 8 { Arg::Ptr(0x12_3456_7800 + i as u64 * 0x100) } else { Arg::U32(1000 + i as u32) }).collect();
            let bank0 = constant_bank0(&AMPERE, kernel, k.grid, k.block, &args);
            assert_eq!((bank0.len(), nonzero(&bank0)), (k.bank0_len, k.bank0.to_vec()), "{}", k.name);
            let (per_thread, _) = local_memory(k.stack, 2, 48);
            let mut q = describe(&AMPERE, kernel, 0x1_2345_6000, 0x2_0000_0100, bank0.len() * 4, k.grid, k.block, k.dynamic, per_thread).unwrap();
            assert_eq!(nonzero(&q.0), k.record, "{}", k.name);
            schedule_next(&AMPERE, &mut q, 0x2_0000_0400);
            assert_eq!(nonzero(&q.0), k.linked, "{}", k.name);
        }
    }

    #[test]
    fn empty_records_and_local_memory() {
        assert_eq!(nonzero(&empty_record(0x240, 0x806).0), [
            (4, 0x7f), (5, 0x3c000000), (11, 0x44000000), (17, 0x34040000), (18, 0x10030), (19, 0x10001), (20, 0x20300), (23, 0x8000000),
            (50, 0x240), (51, 0x86000000),
        ]);
        assert_eq!((local_memory(0, 2, 48), local_memory(100, 2, 48)), ((576, 1_769_472), (704, 2_162_688)));
    }

    #[test]
    fn compute_streams() {
        assert_eq!(setup_commands(0x3_4567_8000, 0x1_0032_8000).words, [
            0x200221ec, 0x7293, 0x0, 0x200220a8, 0x7294, 0x0, 0x200221e4, 0x3, 0x45678000, 0x200320b9, 0x1, 0x328000, 0xff,
        ]);
        assert_eq!(launch_commands(0x2_0000_0300).words, [0x200120ad, 0x2000003, 0x200120b0, 0x9]);
        assert_eq!(batch_commands(0x2_0000_0000, 1024, 3, &[Stamp { after: 2, address: 0x7_0000_0010, payload: 9 }]).words, [
            0x200120ad, 0x2000000, 0x200120b0, 0x9, 0x20050017, 0x10, 0x7, 0x9, 0x0, 0x3100001, 0x20012044, 0x0, 0x200120ad, 0x2000008, 0x200120b0,
            0x9,
        ]);
        assert_eq!(chain_commands(0x2_0000_0000, 1024, &starts([2, 1], false)).words, [
            0x200120ad, 0x2000000, 0x200120b0, 0x9, 0x200120ad, 0x2000004, 0x200120b0, 0x9, 0x20012044, 0x0, 0x200120ad, 0x2000008, 0x200120b0, 0x9,
        ]);
    }
}
