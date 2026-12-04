//! Kernel launches on a compute channel of our own: the cubin's image in video memory, and for
//! each launch a queue meta data record with constant bank 0 (the launch dimensions, the shared
//! and local memory windows, then the arguments) behind it.
//!
//! A single launch waits, with a deadline, before it returns. A `Chain` of dependent launches is
//! prepared once, records and commands, and replayed with one ring entry and one doorbell.

use crate::channel::{store_fence, Channel, Commands, Engine, Mapped};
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

const QMD_BYTES: usize = qmd::WORDS * 4;
const LAUNCH_BYTES: usize = 4096;
/// The room one launch of a chain takes: its record and bank 0.
const CHAIN_SLOT: usize = 1024;
const MAX_CHAIN: usize = 4096;
/// The most launches one `batch` takes.
pub const MAX_BATCH: usize = 256;

// bank 0, in 32-bit words
const BANK0_BLOCK_DIM: usize = 0;
const BANK0_GRID_DIM: usize = 3;
const BANK0_SHARED_WINDOW: usize = 6;
const BANK0_LOCAL_WINDOW: usize = 8;
const BANK0_STACK_TOP: usize = 10;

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
    batch: Mapped<'g>,
    _local: VramBuffer<'g>,
    local_per_thread: u32,
    sm_version: u32,
}

impl<'g> ComputeChannel<'g> {
    /// A channel whose kernels need at most `stack` bytes of stack per thread.
    pub fn new(gpu: &'g Gpu, stack: u32) -> Result<Self> {
        let (tpcs, sm_per_tpc, warps, sm_version) = gpu.shader_layout()?;
        ensure!(sm_version == 0x806, "only sm_86 is supported, this GPU is {sm_version:#x}");
        let local_per_thread = (stack + LOCAL_BASE_BYTES).next_multiple_of(32);
        let per_tpc = ((local_per_thread as u64 * 32).next_multiple_of(0x200) * warps as u64 * sm_per_tpc as u64).next_multiple_of(0x8000);
        let local = gpu.alloc_vram((per_tpc * tpcs as u64) as usize).context("local memory")?;
        let launch = Mapped::new(gpu, LAUNCH_BYTES)?;
        let batch = Mapped::new(gpu, MAX_BATCH * CHAIN_SLOT)?;
        let mut channel = Channel::new(gpu, Engine::Compute)?;
        let hi_lo = |a: u64| [(a >> 32) as u32, a as u32];
        let mut setup = Commands::new(Engine::Compute);
        setup.method(C_LOCAL_MEMORY_WINDOW_A, &hi_lo(LOCAL_WINDOW));
        setup.method(C_SHARED_MEMORY_WINDOW_A, &hi_lo(SHARED_WINDOW));
        setup.method(C_LOCAL_MEMORY_A, &hi_lo(local.gpu_address()));
        let [hi, lo] = hi_lo(per_tpc);
        setup.method(C_LOCAL_MEMORY_NON_THROTTLED_A, &[hi, lo, 0xff]);
        channel.submit(setup).context("setting up the compute engine")?;
        Ok(ComputeChannel { channel, launch, batch, _local: local, local_per_thread, sm_version })
    }

    pub fn load(&mut self, gpu: &'g Gpu, cubin: Cubin) -> Result<Module<'g>> {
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
        let &Launch { name, grid, block, args } = launch;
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

        let mut bank0 = vec![0u32; kernel.bank0.div_ceil(4).next_multiple_of(4)];
        bank0[BANK0_BLOCK_DIM..BANK0_BLOCK_DIM + 3].copy_from_slice(&block);
        bank0[BANK0_GRID_DIM..BANK0_GRID_DIM + 3].copy_from_slice(&grid);
        for (word, v) in [(BANK0_SHARED_WINDOW, SHARED_WINDOW), (BANK0_LOCAL_WINDOW, LOCAL_WINDOW), (BANK0_STACK_TOP, STACK_TOP)] {
            bank0[word] = v as u32;
            bank0[word + 1] = (v >> 32) as u32;
        }
        for (param, arg) in kernel.params.iter().zip(args) {
            let word = (kernel.param_base + param.offset) / 4;
            match *arg {
                Arg::U32(v) => bank0[word] = v,
                Arg::Ptr(v) => (bank0[word], bank0[word + 1]) = (v as u32, (v >> 32) as u32),
            }
        }
        // SEND_PCAS_A carries the record's address shifted into 32 bits.
        ensure!(at % 256 == 0 && at >> 40 == 0, "launch record at {at:#x}");
        let qmd = describe(kernel, module.memory.gpu_address(), at + QMD_BYTES as u64, bank0.len() * 4, grid, block, self.local_per_thread, self.sm_version)?;
        Ok((qmd, bank0))
    }

    /// Launch `name` over `grid` blocks of `block` threads and wait for it.
    ///
    /// # Safety
    /// `args` must be what the kernel expects, every address in them must cover all the kernel
    /// reads and writes through it inside live mappings of this channel's `Gpu`, and nothing
    /// else may touch what it writes until the call returns without error.
    pub unsafe fn launch(&mut self, module: &Module<'g>, name: &str, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Result<()> {
        let at = self.launch.memory.gpu_address();
        let (qmd, bank0) = self.record(module, &Launch { name, grid, block, args }, at)?;
        ensure!(QMD_BYTES + bank0.len() * 4 <= LAUNCH_BYTES, "{name}: arguments do not fit");
        for (i, &w) in qmd.0.iter().chain(&bank0).enumerate() {
            self.launch.view.write(i, w);
        }
        // The record invalidates the data and constant caches itself; the fence before the
        // doorbell covers these writes.
        let mut commands = Commands::new(Engine::Compute);
        commands.method(C_SEND_PCAS_A, &[(at >> 8) as u32]);
        commands.method(C_SEND_SIGNALING_PCAS2_B, &[C_PCAS_PREFETCH_SCHEDULE]);
        self.channel.submit(commands).with_context(|| format!("launching {name}"))
    }

    /// Launch up to `MAX_BATCH` kernels, each starting when the one before it has finished,
    /// and wait for the last. Nothing is allocated: the records go into one standing buffer.
    ///
    /// # Safety
    /// As `launch`, for every launch.
    pub unsafe fn batch(&mut self, launches: &[(&Module<'g>, &Launch)]) -> Result<()> {
        ensure!((1..=MAX_BATCH).contains(&launches.len()), "1 to {MAX_BATCH} launches");
        let base = self.batch.memory.gpu_address();
        for (i, &(module, launch)) in launches.iter().enumerate() {
            let at = base + (i * CHAIN_SLOT) as u64;
            let (mut qmd, bank0) = self.record(module, launch, at)?;
            ensure!(QMD_BYTES + bank0.len() * 4 <= CHAIN_SLOT, "{}: arguments do not fit", launch.name);
            if i + 1 < launches.len() {
                schedule_next(&mut qmd, at + CHAIN_SLOT as u64);
            }
            for (w, &v) in qmd.0.iter().chain(&bank0).enumerate() {
                self.batch.view.write(i * CHAIN_SLOT / 4 + w, v);
            }
        }
        let mut commands = Commands::new(Engine::Compute);
        commands.method(C_SEND_PCAS_A, &[(base >> 8) as u32]);
        commands.method(C_SEND_SIGNALING_PCAS2_B, &[C_PCAS_PREFETCH_SCHEDULE]);
        self.channel.submit(commands).with_context(|| format!("a batch of {} launches from {}", launches.len(), launches[0].1.name))
    }

    /// Prepare `launches`, ordered among themselves as `order` says, for replay.
    pub fn chain<'m>(&mut self, gpu: &'g Gpu, module: &'m Module<'g>, launches: &[Launch], order: Order) -> Result<Chain<'g, 'm>> {
        let launches: Vec<_> = launches.iter().map(|l| (module, l)).collect();
        self.chain_across(gpu, &launches, order)
    }

    /// As `chain`, for kernels that need not come from one module.
    pub fn chain_across<'m>(&mut self, gpu: &'g Gpu, launches: &[(&'m Module<'g>, &Launch)], order: Order) -> Result<Chain<'g, 'm>> {
        ensure!((1..=MAX_CHAIN).contains(&launches.len()), "1 to {MAX_CHAIN} launches");
        let group = match order {
            Order::Stages(n) => n,
            _ => 1,
        };
        ensure!(group > 0, "a stage of no launches");
        let mut records = Mapped::new(gpu, launches.len() * CHAIN_SLOT)?;
        let base = records.memory.gpu_address();
        let mut commands = Commands::new(Engine::Compute);
        for (i, &(module, launch)) in launches.iter().enumerate() {
            let at = base + (i * CHAIN_SLOT) as u64;
            let (mut qmd, bank0) = self.record(module, launch, at)?;
            ensure!(QMD_BYTES + bank0.len() * 4 <= CHAIN_SLOT, "{}: arguments do not fit", launch.name);
            if order == Order::Dependent && i + 1 < launches.len() {
                schedule_next(&mut qmd, at + CHAIN_SLOT as u64);
            }
            for (w, &v) in qmd.0.iter().chain(&bank0).enumerate() {
                records.view.write(i * CHAIN_SLOT / 4 + w, v);
            }
            let streamed = order != Order::Dependent;
            if streamed && i > 0 && i % group == 0 {
                commands.method(C_WAIT_FOR_IDLE, &[0]);
            }
            if streamed || i == 0 {
                commands.method(C_SEND_PCAS_A, &[(at >> 8) as u32]);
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

    /// Prepare a graph in which node `i` starts once every node of `waits_for[i]`, all earlier
    /// than `i`, has finished, with the GPU's scheduler doing the waiting: records count their
    /// predecessors down and start one another. The counts are consumed by a run, so with
    /// `reload` every run first rewrites the records from the command stream; without it the
    /// graph may be run only once.
    pub fn graph<'m>(&mut self, gpu: &'g Gpu, module: &'m Module<'g>, nodes: &[Node], waits_for: &[Vec<usize>], reload: bool) -> Result<Chain<'g, 'm>> {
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

        let mut records = Mapped::new(gpu, actions.len() * CHAIN_SLOT)?;
        let base = records.memory.gpu_address();
        let slot = |i: usize| base + (i * CHAIN_SLOT) as u64;
        let mut commands = Commands::new(Engine::Compute);
        for (i, own) in actions.iter().enumerate() {
            let (mut qmd, bank0) = match nodes.get(i) {
                Some(Node::Kernel(launch)) => {
                    let (qmd, bank0) = self.record(module, launch, slot(i))?;
                    ensure!(QMD_BYTES + bank0.len() * 4 <= CHAIN_SLOT, "{}: arguments do not fit", launch.name);
                    (qmd, bank0)
                }
                _ => {
                    ensure!(slot(i) >> 40 == 0, "launch record at {:#x}", slot(i));
                    (empty_record(self.local_per_thread, self.sm_version), Vec::new())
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
            for (w, &v) in qmd.0.iter().chain(&bank0).enumerate() {
                records.view.write(i * CHAIN_SLOT / 4 + w, v);
            }
            if reload {
                let mut data = vec![0, (slot(i) >> 8) as u32];
                data.extend_from_slice(&qmd.0);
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

/// How an SM splits its memory between shared memory and cache for a launch: the smallest
/// split that lets as many blocks of `threads` run at once as the largest split would.
fn shared_config(shared: usize, threads: u32, registers: u32) -> Result<usize> {
    const SPLITS: [usize; 3] = [32 << 10, 64 << 10, 100 << 10];
    let warps = threads.div_ceil(32).max(1) as usize;
    // 48 warps, 32 blocks and 64 Ki registers (handed out 256 at a time per warp) to an SM
    let by_registers = 65536 / (registers.max(1) as usize * 32).next_multiple_of(256);
    let most = (by_registers.min(48) / warps).clamp(1, 32);
    let fit = |split: usize| (split / shared).min(most);
    let best = fit(SPLITS[SPLITS.len() - 1]);
    SPLITS.into_iter().find(|&s| best > 0 && fit(s) == best).context("too much shared memory")
}

/// Have the GPU start the record at `next` when this one's grid is done.
fn schedule_next(qmd: &mut Qmd, next: u64) {
    qmd.set(qmd::DEPENDENT_QMD0_POINTER, next >> 8);
    qmd.set(qmd::DEPENDENT_QMD0_ACTION, qmd::DEPENDENT_QMD0_ACTION_SCHEDULE);
    qmd.set(qmd::DEPENDENT_QMD0_PREFETCH, 1);
    qmd.set(qmd::DEPENDENT_QMD0_ENABLE, 1);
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
        (qmd::SASS_VERSION, (((sm & 0xf00) >> 4) | (sm & 0xf)) as u64),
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

#[allow(clippy::too_many_arguments)]
fn describe(kernel: &Kernel, image: u64, bank0: u64, bank0_len: usize, grid: [u32; 3], block: [u32; 3], local_per_thread: u32, sm: u32) -> Result<Qmd> {
    let program = image + kernel.code.0 as u64;
    let shared = (SHARED_RESERVED + kernel.shared).next_multiple_of(128);
    let config = shared_config(shared, block.iter().product(), kernel.registers)? / 4096 + 1;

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
        (qmd::SASS_VERSION, (((sm & 0xf00) >> 4) | (sm & 0xf)) as u64),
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
    let banks = std::iter::once((0, bank0, bank0_len)).chain(kernel.banks.iter().map(|(&i, &(at, len))| (i, image + at as u64, len)));
    for (i, address, len) in banks {
        ensure!(i < 8 && address % 256 == 0 && len <= 0x1_0000, "constant bank {i} at {address:#x}, {len} bytes");
        q.set(qmd::constant_buffer_valid(i), 1);
        q.set(qmd::constant_buffer_addr_lower(i), address & 0xffff_ffff);
        q.set(qmd::constant_buffer_addr_upper(i), address >> 32);
        q.set(qmd::constant_buffer_size_shifted4(i), len.div_ceil(16) as u64);
        q.set(qmd::constant_buffer_invalidate(i), 1);
    }
    Ok(q)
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
