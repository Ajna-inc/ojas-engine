//! A channel of our own to one engine: commands written to a pushbuffer in host memory, named
//! by an entry of the GPFIFO ring in video memory, announced by writing the channel's token to
//! the doorbell, and finished when the GPU writes a semaphore the CPU polls.
//!
//! Every submission waits, with a deadline, before it returns. After a timeout or an error the
//! channel refuses further work.

use crate::mem::{CpuView, Gpu, HostBuffer, VramBuffer};
use crate::sys::*;
use anyhow::{bail, ensure, Context, Result};
use std::time::{Duration, Instant};

const RING_ENTRIES: usize = 512;
/// USERD follows the ring in the same contiguous allocation.
const USERD_OFFSET: usize = 8192;
const RING_BYTES: usize = 64 << 10;
const PUSH_BYTES: usize = 64 << 10;
/// The most one copy command moves.
const COPY_CHUNK: usize = 1 << 30;
const SUBCHANNEL_HOST: u32 = 0;
const DEADLINE: Duration = Duration::from_secs(2);

/// An incrementing method header: `count` data words follow, for methods `method`, +4, ...
fn header(subchannel: u32, method: u32, count: usize) -> u32 {
    (2 << 28) | ((count as u32) << 16) | (subchannel << 13) | (method >> 2)
}

/// A GPFIFO entry naming `words` words of commands at GPU address `address`.
fn gp_entry(address: u64, words: usize) -> u64 {
    address | ((words as u64) << 42) | (1 << 41)
}

/// The engine a channel drives.
#[derive(Clone, Copy)]
pub(crate) enum Engine {
    Copy,
    Compute,
    Video,
}

impl Engine {
    fn class(self) -> u32 {
        match self {
            Engine::Copy => AMPERE_DMA_COPY_B,
            Engine::Compute => AMPERE_COMPUTE_B,
            Engine::Video => NVC7B0_VIDEO_DECODER,
        }
    }
    fn subchannel(self) -> u32 {
        match self {
            Engine::Copy => 4,
            Engine::Compute => 1,
            Engine::Video => 4,
        }
    }
    /// The runlist the channel goes on. The copy engine used is the one beside the graphics
    /// engine; the video decoder has its own.
    fn runlist(self) -> u32 {
        match self {
            Engine::Copy | Engine::Compute => ENGINE_TYPE_GRAPHICS,
            Engine::Video => ENGINE_TYPE_NVDEC0,
        }
    }
}

pub(crate) struct Commands {
    engine: Engine,
    pub(crate) words: Vec<u32>,
}

impl Commands {
    pub(crate) fn new(engine: Engine) -> Self { Commands { engine, words: Vec::new() } }

    /// A method of the channel's engine.
    pub(crate) fn method(&mut self, method: u32, data: &[u32]) {
        self.words.push(header(self.engine.subchannel(), method, data.len()));
        self.words.extend_from_slice(data);
    }

    fn copy(&mut self, dst: u64, src: u64, len: usize) {
        for at in (0..len).step_by(COPY_CHUNK) {
            let (s, d) = (src + at as u64, dst + at as u64);
            self.method(CE_OFFSET_IN_UPPER, &[(s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32]);
            self.method(CE_LINE_LENGTH_IN, &[(len - at).min(COPY_CHUNK) as u32]);
            self.method(CE_LAUNCH_DMA, &[CE_TRANSFER_NON_PIPELINED | CE_FLUSH | CE_SRC_PITCH | CE_DST_PITCH]);
        }
    }

    /// Write `value` at `address` once all work before this in the channel has finished.
    fn release(&mut self, address: u64, value: u32) {
        match self.engine {
            Engine::Copy => {
                self.method(CE_SET_SEMAPHORE_A, &[(address >> 32) as u32, address as u32, value]);
                self.method(CE_LAUNCH_DMA, &[CE_FLUSH | CE_SEMAPHORE_ONE_WORD]);
            }
            // The host's own semaphore, after waiting for the engine to go idle.
            Engine::Compute | Engine::Video => {
                self.words.push(header(SUBCHANNEL_HOST, HOST_SEM_ADDR_LO, 5));
                self.words.extend_from_slice(&[address as u32, (address >> 32) as u32, value, 0, HOST_SEM_RELEASE | HOST_SEM_WAIT_IDLE | HOST_SEM_64BIT]);
            }
        }
    }
}

pub(crate) fn store_fence() {
    // Writes to write-combined device memory leave the CPU in order only after `sfence`.
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of x86_64.
    unsafe { std::arch::x86_64::_mm_sfence() }
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

pub(crate) struct Mapped<'g> {
    // The view ends before the memory under it is freed.
    pub(crate) view: CpuView<'g>,
    pub(crate) memory: VramBuffer<'g>,
}

impl<'g> Mapped<'g> {
    pub(crate) fn new(gpu: &'g Gpu, len: usize) -> Result<Self> {
        let memory = gpu.alloc_vram_contiguous(len)?;
        let mut view = gpu.map_cpu(memory.memory(), memory.len())?;
        for word in 0..view.words() {
            view.write(word, 0);
        }
        Ok(Mapped { view, memory })
    }
}

pub(crate) struct Channel<'g> {
    gpu: &'g Gpu,
    /// The channel group; freeing it frees the context share, channel and engine under it.
    group: u32,
    usermode_object: u32,
    doorbell: Option<CpuView<'g>>,
    token: u32,
    ring: Mapped<'g>,
    notifier: Mapped<'g>,
    push: HostBuffer<'g>,
    semaphore: HostBuffer<'g>,
    put: usize,
    sequence: u32,
    broken: bool,
    /// Read GP_PUT back before ringing the doorbell.
    read_back: bool,
}

impl<'g> Channel<'g> {
    pub(crate) fn new(gpu: &'g Gpu, engine: Engine) -> Result<Self> {
        gpu.boost().context("boosting clocks")?;
        let ring = Mapped::new(gpu, RING_BYTES)?;
        // RM writes channel errors here; it has to live in video memory under GSP.
        let notifier = Mapped::new(gpu, 4096)?;
        let push = gpu.alloc_host(PUSH_BYTES)?;
        let semaphore = gpu.alloc_host(4096)?;
        let usermode_object = gpu.rm.alloc_bare(gpu.subdevice, TURING_USERMODE_A).context("doorbell page")?;
        let group = match gpu.rm.alloc(gpu.device, KEPLER_CHANNEL_GROUP_A, &mut ChannelGroupAlloc { va_space: gpu.vaspace, engine_type: engine.runlist(), ..Default::default() }) {
            Ok(g) => g,
            Err(e) => {
                gpu.rm.free(gpu.subdevice, usermode_object)?;
                return Err(e.context("channel group"));
            }
        };
        // From here on `Drop` frees both objects.
        let mut c = Channel { gpu, group, usermode_object, doorbell: None, token: 0, ring, notifier, push, semaphore, put: 0, sequence: 0, broken: false, read_back: matches!(engine, Engine::Video) };
        let context_share = gpu.rm.alloc(group, FERMI_CONTEXT_SHARE_A, &mut ContextShareAlloc { va_space: gpu.vaspace, ..Default::default() }).context("context share")?;
        let mut userd_memory = [0; 8];
        let mut userd_offset = [0; 8];
        userd_memory[0] = c.ring.memory.memory();
        userd_offset[0] = USERD_OFFSET as u64;
        let mut params = ChannelAlloc {
            error: c.notifier.memory.memory(), buffer: 0, gpfifo_offset: c.ring.memory.gpu_address(),
            gpfifo_entries: RING_ENTRIES as u32, flags: 0, context_share, va_space: 0,
            userd_memory, userd_offset, engine_type: if matches!(engine, Engine::Video) { engine.runlist() } else { 0 }, reserved: [0; 236],
        };
        let channel = gpu.rm.alloc(group, AMPERE_CHANNEL_GPFIFO_A, &mut params).context("channel")?;
        match engine {
            Engine::Video => {
                let mut p = BspAlloc { size: std::mem::size_of::<BspAlloc>() as u32, prohibit_multiple_instances: 0, engine_instance: 0 };
                gpu.rm.alloc(channel, engine.class(), &mut p).context("video decoder object")?;
            }
            Engine::Copy | Engine::Compute => {
                gpu.rm.alloc_bare(channel, engine.class()).context("engine object")?;
            }
        }
        let mut token = 0u32;
        gpu.rm.control(channel, CHANNEL_GET_WORK_SUBMIT_TOKEN, &mut token).context("work submit token")?;
        c.token = token;
        c.doorbell = Some(gpu.map_cpu(usermode_object, USERMODE_BYTES).context("mapping the doorbell")?);
        // { bEnable, bSkipSubmit, bSkipEnable }
        gpu.rm.control(group, CHANNEL_GROUP_SCHEDULE, &mut [1u8, 0, 0]).context("scheduling the channel group")?;
        let mut bind = Commands::new(engine);
        bind.method(SET_OBJECT, &[engine.class()]);
        c.submit(bind).context("binding the engine")?;
        Ok(c)
    }

    /// Run the commands and wait for the GPU to finish them.
    pub(crate) fn submit(&mut self, commands: Commands) -> Result<()> {
        self.submit_after(None, commands)
    }

    /// As `submit`, with a pushbuffer prepared earlier, `(GPU address, words)`, run first. It
    /// is only named by a ring entry, so replaying it costs the same whatever its length.
    pub(crate) fn submit_after(&mut self, prepared: Option<(u64, usize)>, mut commands: Commands) -> Result<()> {
        ensure!(!self.broken, "the channel failed earlier and takes no more work");
        self.sequence = self.sequence.checked_add(1).context("out of sequence numbers")?;
        commands.release(self.semaphore.gpu_address(), self.sequence);
        ensure!(commands.words.len() * 4 <= PUSH_BYTES, "{} command words do not fit the pushbuffer", commands.words.len());
        for (i, &w) in commands.words.iter().enumerate() {
            self.push.write_volatile(i, w);
        }
        let own = (self.push.gpu_address(), commands.words.len());
        for (address, words) in prepared.into_iter().chain([own]) {
            let entry = gp_entry(address, words);
            self.ring.view.write(self.put * 2, entry as u32);
            self.ring.view.write(self.put * 2 + 1, (entry >> 32) as u32);
            self.put = (self.put + 1) % RING_ENTRIES;
        }
        store_fence();
        let gp_put = (USERD_OFFSET + USERD_GP_PUT) / 4;
        self.ring.view.write(gp_put, self.put as u32);
        // The fence drains the CPU's write-combining buffers, and posted writes to one device
        // stay in order, so everything above is there before the doorbell. Reading GP_PUT back
        // to force that costs a PCIe round trip, 0.65 us a submission.
        store_fence();
        // The video decoder's channel is reported to lose submissions when the doorbell
        // overtakes the posted writes above, so there the extra round trip is paid.
        if self.read_back {
            ensure!(self.ring.view.read(gp_put) == self.put as u32, "GP_PUT did not read back");
            store_fence();
        }
        self.doorbell.as_mut().context("no doorbell")?.write(USERMODE_DOORBELL / 4, self.token);

        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if self.semaphore.read_volatile(0) == self.sequence {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if spins % 4096 == 0 {
                if let Some(e) = self.error() {
                    self.broken = true;
                    bail!("the channel reported an error: {e}");
                }
                if start.elapsed() > DEADLINE {
                    self.broken = true;
                    bail!("no completion after {DEADLINE:?} (semaphore {}, expected {})", self.semaphore.read_volatile(0), self.sequence);
                }
            }
            std::hint::spin_loop();
        }
    }

    /// What RM wrote to the error notifier (NvNotification), if anything.
    pub(crate) fn error(&self) -> Option<String> {
        let w = self.notifier.view.read(3);
        (w != 0).then(|| format!("info32 {:#x}, info16 {:#x}, status {:#x}", self.notifier.view.read(2), w & 0xffff, w >> 16))
    }
}

impl Drop for Channel<'_> {
    fn drop(&mut self) {
        // The channel goes before the memory it reads, which the fields free afterwards.
        if let Err(e) = self.gpu.rm.free(self.gpu.device, self.group) {
            eprintln!("ojas-gpu-rm: {e}");
        }
        self.doorbell = None;
        if let Err(e) = self.gpu.rm.free(self.gpu.subdevice, self.usermode_object) {
            eprintln!("ojas-gpu-rm: {e}");
        }
    }
}

/// A channel to the copy engine.
pub struct CopyChannel<'g>(Channel<'g>);

impl<'g> CopyChannel<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Self> {
        Ok(CopyChannel(Channel::new(gpu, Engine::Copy)?))
    }

    /// Copy between GPU addresses and wait for it. The caller passes ranges that are mapped:
    /// a bad address faults the channel.
    ///
    /// # Safety
    /// Both ranges must lie inside live mappings of this channel's `Gpu`, and nothing else may
    /// write the source or touch the destination until the call returns without error.
    pub unsafe fn copy(&mut self, dst: u64, src: u64, len: usize) -> Result<()> {
        ensure!(len > 0, "empty copy");
        let mut commands = Commands::new(Engine::Copy);
        commands.copy(dst, src, len);
        self.0.submit(commands)
    }

    pub fn error(&self) -> Option<String> { self.0.error() }
}

/// A channel to the first video decoder (NVDEC0), on its own runlist.
pub struct VideoChannel<'g>(Channel<'g>);

impl<'g> VideoChannel<'g> {
    /// Opening it binds the decoder class and waits for the channel's own semaphore.
    pub fn new(gpu: &'g Gpu) -> Result<Self> {
        Ok(VideoChannel(Channel::new(gpu, Engine::Video)?))
    }

    /// Run decoder methods, each with its one data word, and wait for the engine.
    ///
    /// # Safety
    /// Every address the methods name must lie inside a live mapping of this channel's `Gpu`
    /// that is large enough for what the engine does with it.
    pub unsafe fn run(&mut self, methods: &[(u32, u32)]) -> Result<()> {
        let mut commands = Commands::new(Engine::Video);
        for &(method, data) in methods {
            commands.method(method, &[data]);
        }
        self.0.submit(commands)
    }

    /// Send nothing but the completion semaphore, and wait for it.
    pub fn ping(&mut self) -> Result<()> {
        self.0.submit(Commands::new(Engine::Video))
    }

    pub fn error(&self) -> Option<String> { self.0.error() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodings() {
        // incrementing, 4 words, subchannel 4, method 0x400
        assert_eq!(header(4, 0x400, 4), 0x2004_8100);
        let e = gp_entry(0x1_2000_0000, 13);
        assert_eq!(e & 0xff_ffff_fffc, 0x1_2000_0000);
        assert_eq!((e >> 42) & 0x1f_ffff, 13);
        assert_eq!((e >> 41) & 1, 1);
    }
}
