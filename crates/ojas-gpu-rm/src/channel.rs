//! A channel of our own to one engine: commands written to a pushbuffer in host memory, named
//! by an entry of the GPFIFO ring in video memory, announced by writing the channel's token to
//! the doorbell, and finished when the GPU writes a semaphore the CPU polls.
//!
//! Every submission waits, with a deadline, before it returns. After a timeout or an error the
//! channel refuses further work.

use crate::arch::{Classes, Generation};
use crate::mem::{CpuView, Gpu, HostBuffer, VramBuffer};
use crate::sys::*;
use anyhow::{bail, ensure, Context, Result};
use std::time::{Duration, Instant};

const RING_ENTRIES: usize = 512;
/// USERD follows the ring in the same contiguous allocation.
const USERD_OFFSET: usize = 8192;
const RING_BYTES: usize = 64 << 10;
pub(crate) const PUSH_BYTES: usize = 64 << 10;
/// The most one copy command moves.
const COPY_CHUNK: usize = 1 << 30;
const SUBCHANNEL_HOST: u32 = 0;
const DEADLINE: Duration = Duration::from_secs(2);
/// How long a wait for the video decoder spins before it sleeps between looks, and for how long.
const DECODER_SPINS: u32 = 2000;
const DECODER_NAP: Duration = Duration::from_micros(60);
/// A compute wait asked to be sleepy spins this long, then naps between looks.
const SLEEPY_SPIN: Duration = Duration::from_micros(100);
const SLEEPY_NAP: Duration = Duration::from_micros(20);

/// Shorten this thread's timer slack, once, so a short nap lasts about as long as asked
/// (the default adds 50 us).
fn tight_slack() {
    thread_local!(static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    DONE.with(|d| {
        if !d.replace(true) {
            // SAFETY: PR_SET_TIMERSLACK takes a number of nanoseconds and touches nothing else.
            unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 2000 as libc::c_ulong, 0, 0, 0) };
        }
    });
}

/// `OJAS_VIDEO_SPIN=1`: wait for the decoder by spinning only, to measure what the naps cost.
fn spin_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OJAS_VIDEO_SPIN").is_ok_and(|v| v == "1"))
}
/// Submissions the video channel can hold unfinished, each with its own part of the pushbuffer.
pub const VIDEO_QUEUE: usize = 4;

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
    fn class(self, classes: &Classes) -> Result<u32> {
        Ok(match self {
            Engine::Copy => classes.copy,
            Engine::Compute => classes.compute,
            Engine::Video => classes.video.context("this GPU lists no video decoder class this crate drives")?,
        })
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

fn context_share(engine: Engine, generation: Generation, va_space: u32) -> ContextShareAlloc {
    // the decoder's runlist has no subcontexts to be asynchronous
    let flags = if matches!(engine, Engine::Video) { 0 } else { generation.context_share_flags() };
    ContextShareAlloc { va_space, flags, subcontext: 0 }
}

/// Whether submissions read GP_PUT back before the doorbell. The video decoder always does.
/// On Blackwell, whose doorbell page is of another class, every channel does until the order of
/// the writes has been seen to hold there; `OJAS_GPU_NO_READBACK=1` leaves it out.
fn read_back(engine: Engine, generation: Generation) -> bool {
    match engine {
        Engine::Video => true,
        Engine::Copy | Engine::Compute => generation == Generation::Blackwell && !std::env::var("OJAS_GPU_NO_READBACK").is_ok_and(|v| v == "1"),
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

    /// An address as the Blackwell decoder's newer paths take it: two words, the address in
    /// 256-byte pages and its bits from 40 up, both sent to the one method.
    pub(crate) fn wide_address(&mut self, method: u32, page: u32) {
        self.words.push((header(self.engine.subchannel(), method, 2) & 0x1fff_ffff) | (3 << 29));
        self.words.extend_from_slice(&[page, 0]);
    }

    fn copy(&mut self, dst: u64, src: u64, len: usize) {
        for at in (0..len).step_by(COPY_CHUNK) {
            let (s, d) = (src + at as u64, dst + at as u64);
            self.method(CE_OFFSET_IN_UPPER, &[(s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32]);
            self.method(CE_LINE_LENGTH_IN, &[(len - at).min(COPY_CHUNK) as u32]);
            self.method(CE_LAUNCH_DMA, &[CE_TRANSFER_NON_PIPELINED | CE_FLUSH | CE_SRC_PITCH | CE_DST_PITCH]);
        }
    }

    /// Once all work before this in the channel has finished, write 16 bytes at `address`:
    /// `payload` as 64 bits, then the GPU's time in nanoseconds. The host's semaphore, so not
    /// for a copy channel.
    pub(crate) fn stamp(&mut self, address: u64, payload: u32) {
        let execute = HOST_SEM_RELEASE | HOST_SEM_WAIT_IDLE | HOST_SEM_64BIT | HOST_SEM_TIMESTAMP;
        self.words.push(header(SUBCHANNEL_HOST, HOST_SEM_ADDR_LO, 5));
        self.words.extend_from_slice(&[address as u32, (address >> 32) as u32, payload, 0, execute]);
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
    /// Sleep between looks once a wait has lasted: the video decoder's channels.
    naps: bool,
    /// Spin a short while, then nap between looks, in every wait: a caller that would rather
    /// leave the core to others than shave the last tens of microseconds.
    pub(crate) sleepy: bool,
    /// Read the error notifier after every completion too, not only while waiting.
    check_each: bool,
}

impl<'g> Channel<'g> {
    pub(crate) fn new(gpu: &'g Gpu, engine: Engine) -> Result<Self> {
        let classes = gpu.classes();
        let class = engine.class(&classes)?;
        gpu.boost_or_warn();
        let ring = Mapped::new(gpu, RING_BYTES)?;
        // RM writes channel errors here; it has to live in video memory under GSP.
        let notifier = Mapped::new(gpu, 4096)?;
        let push = gpu.alloc_host(PUSH_BYTES)?;
        let semaphore = gpu.alloc_host(4096)?;
        let usermode_object = gpu.rm.alloc_bare(gpu.subdevice, classes.usermode).context("doorbell page")?;
        let group = match gpu.rm.alloc(gpu.device, KEPLER_CHANNEL_GROUP_A, &mut ChannelGroupAlloc { va_space: gpu.vaspace, engine_type: engine.runlist(), ..Default::default() }) {
            Ok(g) => g,
            Err(e) => {
                gpu.rm.free(gpu.subdevice, usermode_object)?;
                return Err(e.context("channel group"));
            }
        };
        // From here on `Drop` frees both objects.
        let mut c = Channel { gpu, group, usermode_object, doorbell: None, token: 0, ring, notifier, push, semaphore, put: 0, sequence: 0, broken: false, read_back: read_back(engine, classes.generation), naps: matches!(engine, Engine::Video), sleepy: false, check_each: classes.generation == Generation::Blackwell || std::env::var("OJAS_GPU_CHECK").is_ok_and(|v| v == "1") };
        let context_share = gpu.rm.alloc(group, FERMI_CONTEXT_SHARE_A, &mut context_share(engine, classes.generation, gpu.vaspace)).context("context share")?;
        let mut userd_memory = [0; 8];
        let mut userd_offset = [0; 8];
        userd_memory[0] = c.ring.memory.memory();
        userd_offset[0] = USERD_OFFSET as u64;
        let mut params = ChannelAlloc {
            error: c.notifier.memory.memory(), buffer: 0, gpfifo_offset: c.ring.memory.gpu_address(),
            gpfifo_entries: RING_ENTRIES as u32, flags: 0, context_share, va_space: 0,
            userd_memory, userd_offset, engine_type: if matches!(engine, Engine::Video) { engine.runlist() } else { 0 }, reserved: [0; 236],
        };
        let channel = gpu.rm.alloc(group, classes.gpfifo, &mut params).context("channel")?;
        match engine {
            Engine::Video => {
                let mut p = BspAlloc { size: std::mem::size_of::<BspAlloc>() as u32, prohibit_multiple_instances: 0, engine_instance: 0 };
                gpu.rm.alloc(channel, class, &mut p).context("video decoder object")?;
            }
            Engine::Copy | Engine::Compute => {
                gpu.rm.alloc_bare(channel, class).context("engine object")?;
            }
        }
        let mut token = 0u32;
        gpu.rm.control(channel, CHANNEL_GET_WORK_SUBMIT_TOKEN, &mut token).context("work submit token")?;
        c.token = token;
        c.doorbell = Some(gpu.map_cpu(usermode_object, USERMODE_BYTES).context("mapping the doorbell")?);
        // { bEnable, bSkipSubmit, bSkipEnable }
        gpu.rm.control(group, CHANNEL_GROUP_SCHEDULE, &mut [1u8, 0, 0]).context("scheduling the channel group")?;
        let mut bind = Commands::new(engine);
        bind.method(SET_OBJECT, &[class]);
        c.submit(bind).context("binding the engine")?;
        Ok(c)
    }

    /// Run the commands and wait for the GPU to finish them.
    pub(crate) fn submit(&mut self, commands: Commands) -> Result<()> {
        self.submit_after(None, commands)
    }

    /// As `submit`, with a pushbuffer prepared earlier, `(GPU address, words)`, run first. It
    /// is only named by a ring entry, so replaying it costs the same whatever its length.
    pub(crate) fn submit_after(&mut self, prepared: Option<(u64, usize)>, commands: Commands) -> Result<()> {
        // the pushbuffer is free only when what was handed over without waiting has finished
        if !self.done(self.sequence) {
            self.wait(self.sequence)?;
        }
        let sequence = self.start(prepared, commands, 0, PUSH_BYTES)?;
        self.wait(sequence)
    }

    /// Hand the commands to the GPU without waiting: they are written into the `room` bytes of
    /// the pushbuffer at `at`, which must not be in use by unfinished work. Returns the
    /// sequence number to [`wait`](Self::wait) for.
    pub(crate) fn start(&mut self, prepared: Option<(u64, usize)>, mut commands: Commands, at: usize, room: usize) -> Result<u32> {
        ensure!(!self.broken, "the channel failed earlier and takes no more work");
        self.sequence = self.sequence.checked_add(1).context("out of sequence numbers")?;
        commands.release(self.semaphore.gpu_address(), self.sequence);
        ensure!(commands.words.len() * 4 <= room && at + room <= PUSH_BYTES, "{} command words do not fit the pushbuffer", commands.words.len());
        for (i, &w) in commands.words.iter().enumerate() {
            self.push.write_volatile(at / 4 + i, w);
        }
        let own = (self.push.gpu_address() + at as u64, commands.words.len());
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
        Ok(self.sequence)
    }

    /// Whether the submission numbered `sequence` has finished. A failure shows in `wait`.
    pub(crate) fn done(&self, sequence: u32) -> bool { self.semaphore.read_volatile(0) >= sequence }

    /// Wait until the submission numbered `sequence`, and so all before it, has finished.
    pub(crate) fn wait(&mut self, sequence: u32) -> Result<()> {
        ensure!(!self.broken, "the channel failed earlier and takes no more work");
        let start = Instant::now();
        let mut spins = 0u32;
        let mut napping = false;
        loop {
            if self.semaphore.read_volatile(0) >= sequence {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                // work can complete on a channel RM has already given up on
                if let Some(e) = if self.check_each { self.error() } else { None } {
                    self.broken = true;
                    bail!("the channel reported an error: {e}");
                }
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
            // The decoder is one engine that many streams queue for, a millisecond or so a
            // frame: a thread that spun through that would hold a core per waiting stream.
            if self.naps && spins > DECODER_SPINS && !spin_only() {
                std::thread::sleep(DECODER_NAP);
            } else if self.sleepy && (napping || (spins % 64 == 0 && start.elapsed() > SLEEPY_SPIN)) {
                napping = true;
                tight_slack();
                std::thread::sleep(SLEEPY_NAP);
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// What RM wrote to the error notifier (NvNotification), if anything: for a channel error,
    /// info32 is the number the kernel log would give as the Xid.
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

    /// As [`run`](Self::run) without waiting: returns what to [`wait`](Self::wait) for. At most
    /// [`VIDEO_QUEUE`] may be unfinished.
    ///
    /// # Safety
    /// As `run`, and every buffer the methods name stays untouched until the wait returns.
    pub unsafe fn start(&mut self, place: usize, methods: &[(u32, u32)], wide: fn(u32) -> bool) -> Result<u32> {
        let mut commands = Commands::new(Engine::Video);
        for &(method, data) in methods {
            if wide(method) {
                commands.wide_address(method, data);
            } else {
                commands.method(method, &[data]);
            }
        }
        let room = PUSH_BYTES / VIDEO_QUEUE;
        self.0.start(None, commands, place % VIDEO_QUEUE * room, room)
    }

    pub fn wait(&mut self, sequence: u32) -> Result<()> {
        self.0.wait(sequence)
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
    fn blackwell_bind_and_subcontexts() {
        for (engine, class) in [(Engine::Copy, 0xcab5), (Engine::Compute, 0xcec0), (Engine::Video, 0xcfb0)] {
            assert_eq!(engine.class(&Classes::BLACKWELL).unwrap(), class);
        }
        assert!(Engine::Video.class(&Classes { video: None, ..Classes::BLACKWELL }).is_err());
        let flags = |e, g| context_share(e, g, 1).flags;
        assert_eq!([flags(Engine::Compute, Generation::Ampere), flags(Engine::Compute, Generation::Blackwell), flags(Engine::Video, Generation::Blackwell)], [0, 1, 0]);
        assert!(!read_back(Engine::Compute, Generation::Ampere) && read_back(Engine::Video, Generation::Ampere));
    }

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

/// The Ampere channel's method streams, pinned word for word: recorded before a second GPU
/// generation was added.
#[cfg(test)]
mod ampere_pins {
    use super::*;

    #[test]
    fn binding_release_copy_and_stamp() {
        for (engine, runlist, want) in [
            (Engine::Copy, 0x1, &[0x20018000, 0xc7b5, 0x20038090, 0x1, 0x23456780, 0x7, 0x200180c0, 0xc][..]),
            (Engine::Compute, 0x1, &[0x20012000, 0xc7c0, 0x20050017, 0x23456780, 0x1, 0x7, 0x0, 0x1100001][..]),
            (Engine::Video, 0x13, &[0x20018000, 0xc7b0, 0x20050017, 0x23456780, 0x1, 0x7, 0x0, 0x1100001][..]),
        ] {
            let mut c = Commands::new(engine);
            c.method(SET_OBJECT, &[engine.class(&Classes::AMPERE).unwrap()]);
            c.release(0x1_2345_6780, 7);
            assert_eq!((c.words.as_slice(), engine.runlist()), (want, runlist));
        }
        let mut c = Commands::new(Engine::Copy);
        c.copy(0xa_0000_0000, 0xb_0000_1000, (1 << 30) + 4096);
        c.stamp(0x1_2345_6790, 3);
        assert_eq!(c.words, [
            0x20048100, 0xb, 0x1000, 0xa, 0x0, 0x20018106, 0x40000000, 0x200180c0, 0x186, 0x20048100, 0xb, 0x40001000, 0xa, 0x40000000, 0x20018106,
            0x1000, 0x200180c0, 0x186, 0x20050017, 0x23456790, 0x1, 0x3, 0x0, 0x3100001,
        ]);
        assert_eq!(gp_entry(0x12_3456_7890, 4097), 0x40061234567890);
    }
}
