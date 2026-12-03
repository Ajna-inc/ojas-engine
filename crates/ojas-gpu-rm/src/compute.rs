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
        let mut channel = Channel::new(gpu, Engine::Compute)?;
        let hi_lo = |a: u64| [(a >> 32) as u32, a as u32];
        let mut setup = Commands::new(Engine::Compute);
        setup.method(C_LOCAL_MEMORY_WINDOW_A, &hi_lo(LOCAL_WINDOW));
        setup.method(C_SHARED_MEMORY_WINDOW_A, &hi_lo(SHARED_WINDOW));
        setup.method(C_LOCAL_MEMORY_A, &hi_lo(local.gpu_address()));
        let [hi, lo] = hi_lo(per_tpc);
        setup.method(C_LOCAL_MEMORY_NON_THROTTLED_A, &[hi, lo, 0xff]);
        channel.submit(setup).context("setting up the compute engine")?;
        Ok(ComputeChannel { channel, launch, _local: local, local_per_thread, sm_version })
    }

    pub fn load(&mut self, gpu: &'g Gpu, cubin: Cubin) -> Result<Module<'g>> {
        let mut memory = gpu.alloc_vram(cubin.image.len())?;
        {
            let mut view = memory.cpu_map()?;
            for (i, chunk) in cubin.image.chunks(4).enumerate() {
                let mut word = [0; 4];
                word[..chunk.len()].copy_from_slice(chunk);
                view.write(i, u32::from_le_bytes(word));
            }
            store_fence();
            let last = cubin.image.len() / 4 - 1;
            ensure!(view.read(last) == u32::from_le_bytes(cubin.image[last * 4..last * 4 + 4].try_into()?), "the image did not read back");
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

    /// Prepare `launches`, each depending on the one before, for replay.
    pub fn chain<'m>(&mut self, gpu: &'g Gpu, module: &'m Module<'g>, launches: &[Launch], order: Order) -> Result<Chain<'g, 'm>> {
        ensure!((1..=MAX_CHAIN).contains(&launches.len()), "1 to {MAX_CHAIN} launches");
        let mut records = Mapped::new(gpu, launches.len() * CHAIN_SLOT)?;
        let base = records.memory.gpu_address();
        let mut commands = Commands::new(Engine::Compute);
        for (i, launch) in launches.iter().enumerate() {
            let at = base + (i * CHAIN_SLOT) as u64;
            let (mut qmd, bank0) = self.record(module, launch, at)?;
            ensure!(QMD_BYTES + bank0.len() * 4 <= CHAIN_SLOT, "{}: arguments do not fit", launch.name);
            if order == Order::Dependent && i + 1 < launches.len() {
                qmd.set(qmd::DEPENDENT_QMD0_POINTER, (at + CHAIN_SLOT as u64) >> 8);
                qmd.set(qmd::DEPENDENT_QMD0_ACTION, qmd::DEPENDENT_QMD0_ACTION_SCHEDULE);
                qmd.set(qmd::DEPENDENT_QMD0_PREFETCH, 1);
                qmd.set(qmd::DEPENDENT_QMD0_ENABLE, 1);
            }
            for (w, &v) in qmd.0.iter().chain(&bank0).enumerate() {
                records.view.write(i * CHAIN_SLOT / 4 + w, v);
            }
            if order == Order::WaitIdle && i > 0 {
                commands.method(C_WAIT_FOR_IDLE, &[0]);
            }
            if order == Order::WaitIdle || i == 0 {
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
    let config = [32, 64, 100].into_iter().map(|k| k * 1024).find(|&c| c >= shared).context("too much shared memory")? / 4096 + 1;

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
