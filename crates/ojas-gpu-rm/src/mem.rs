//! GPU memory through the Resource Manager alone (no `nvidia-uvm`): an RM-owned address space,
//! video memory and pinned host pages mapped into it, and CPU views of video memory through
//! BAR1. Every buffer is unmapped and freed on drop.

use crate::arch::Classes;
use crate::rm::{ioctl, Client};
use crate::sys::*;
use anyhow::{ensure, Context, Result};
use std::cell::Cell;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::ptr::NonNull;

const SMALL_PAGE: usize = 4 << 10;
const HUGE_PAGE: usize = 2 << 20;

/// One GPU with an address space of its own.
pub struct Gpu {
    // Declared before `rm`: the device file closes while the client still lives.
    dev: File,
    minor: u32,
    pub(crate) device: u32,
    pub(crate) subdevice: u32,
    virtual_memory: u32,
    pub(crate) vaspace: u32,
    /// What this GPU's channels are made of.
    classes: Classes,
    /// Handles for the objects whose handle the caller chooses (host pages), well below the
    /// range RM picks its own from.
    next_handle: Cell<u32>,
    pub(crate) rm: Client,
}

impl Gpu {
    pub fn open(index: usize) -> Result<Self> {
        let rm = Client::new()?;
        let card = *rm.cards()?.get(index).with_context(|| format!("no GPU {index}"))?;
        let dev = rm.open_gpu(card.minor_number)?;
        let mut id = IdInfo { gpu_id: card.gpu_id, ..Default::default() };
        rm.control(rm.handle(), GPU_GET_ID_INFO_V2, &mut id)?;
        let mut da = DeviceAlloc { device_id: id.device_instance, client_share: rm.handle(), ..Default::default() };
        let device = rm.alloc(rm.handle(), NV01_DEVICE_0, &mut da)?;
        let subdevice = rm.alloc(device, NV20_SUBDEVICE_0, &mut SubdeviceAlloc { subdevice_id: id.subdevice_instance })?;
        let mut listed = ClassList { num: 0, classes: [0; 200] };
        rm.control(device, GPU_GET_CLASSLIST_V2, &mut listed)?;
        let classes = Classes::select_from_env(&listed.classes[..(listed.num as usize).min(listed.classes.len())])?;
        // RM keeps the page tables: no external owner, no replayable faults.
        let vaspace = rm.alloc(device, FERMI_VASPACE_A, &mut VaSpaceAlloc { size: 1 << 40, ..Default::default() })?;
        let virtual_memory = rm.alloc(device, NV01_MEMORY_VIRTUAL, &mut VirtualAlloc { vaspace, ..Default::default() })?;
        Ok(Gpu { dev, minor: card.minor_number, device, subdevice, virtual_memory, vaspace, classes, next_handle: Cell::new(0x1000), rm })
    }

    /// The classes this GPU's channels are made of, and so its generation.
    pub fn classes(&self) -> Classes { self.classes }

    /// (maximum TPCs, SMs per TPC, warps per SM, SM version) of the GPU.
    pub(crate) fn shader_layout(&self) -> Result<(u32, u32, u32, u32)> {
        let wanted = [GR_INFO_LITTER_NUM_GPCS, GR_INFO_LITTER_NUM_TPC_PER_GPC, GR_INFO_SM_PER_TPC, GR_INFO_MAX_WARPS_PER_SM, GR_INFO_SM_VERSION];
        let v = self.rm.gr_info(self.subdevice, &wanted)?;
        Ok((v[0] * v[1], v[2], v[3], v[4]))
    }

    /// Ask for full clocks and PCIe speed, as CUDA does; an idle card otherwise stays in its
    /// low power state. The request ends with this client.
    pub fn boost(&self) -> Result<()> {
        // NV2080_CTRL_PERF_BOOST_PARAMS { flags, duration }
        let mut params = [PERF_BOOST_TO_MAX | PERF_BOOST_CUDA | PERF_BOOST_PRIORITY_HIGH, PERF_BOOST_UNTIL_CLEARED];
        self.rm.control(self.subdevice, PERF_BOOST, &mut params)
    }

    /// As `boost`, going on at the clocks there are if the driver refuses: a container may not
    /// be allowed to ask.
    pub fn boost_or_warn(&self) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        if let Err(e) = self.boost() {
            WARNED.call_once(|| eprintln!("ojas-gpu-rm: no boost to full clocks, going on without: {e:#}"));
        }
    }

    /// How many channel errors RM has recorded for this GPU, by any client, since the driver
    /// loaded: what can be asked where the kernel log cannot be read.
    pub fn error_count(&self) -> Result<u32> {
        let mut count = 0u32;
        self.rm.control(self.subdevice, RC_GET_ERROR_COUNT, &mut count)?;
        Ok(count)
    }

    /// (total, free) video memory in bytes, as RM counts it.
    pub fn memory_info(&self) -> Result<(u64, u64)> {
        let mut fb = FbInfo { len: 2, list: [Info::default(); 0x80] };
        fb.list[0].index = FB_INFO_TOTAL_RAM_KB;
        fb.list[1].index = FB_INFO_HEAP_FREE_KB;
        self.rm.control(self.subdevice, FB_GET_INFO_V2, &mut fb)?;
        Ok((fb.list[0].data as u64 * 1024, fb.list[1].data as u64 * 1024))
    }

    /// Video memory of at least `len` bytes, mapped into the GPU's address space.
    pub fn alloc_vram(&self, len: usize) -> Result<VramBuffer<'_>> {
        self.alloc_vram_placed(len, ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS)
    }

    /// Physically contiguous video memory: what a channel's ring and USERD need.
    pub(crate) fn alloc_vram_contiguous(&self, len: usize) -> Result<VramBuffer<'_>> {
        self.alloc_vram_placed(len, ATTR_PHYSICALITY_CONTIGUOUS)
    }

    fn alloc_vram_placed(&self, len: usize, physicality: u32) -> Result<VramBuffer<'_>> {
        ensure!(len > 0, "empty allocation");
        let page = if len >= 8 << 20 { HUGE_PAGE } else { SMALL_PAGE };
        let size = len.next_multiple_of(page);
        let huge = page == HUGE_PAGE;
        let mut p = MemoryAlloc {
            owner: self.rm.handle(),
            kind: MEM_TYPE_IMAGE,
            flags: MEM_FLAGS_IGNORE_BANK_PLACEMENT | MEM_FLAGS_ALIGNMENT_FORCE | MEM_FLAGS_MAP_NOT_REQUIRED | MEM_FLAGS_PERSISTENT_VIDMEM,
            attr: physicality | if huge { ATTR_PAGE_SIZE_HUGE } else { 0 },
            attr2: ATTR2_ZBC_PREFER_NO_ZBC | ATTR2_GPU_CACHEABLE_YES | if huge { ATTR2_PAGE_SIZE_HUGE_2MB } else { 0 },
            format: MEM_FORMAT_GENERIC,
            size: size as u64,
            alignment: page as u64,
            limit: size as u64 - 1,
            ..Default::default()
        };
        let memory = self.rm.alloc(self.device, NV01_MEMORY_LOCAL_USER, &mut p).with_context(|| format!("{size} bytes of video memory"))?;
        match self.map_dma(memory, size) {
            Ok(va) => Ok(VramBuffer { gpu: self, memory, va, size }),
            Err(e) => {
                self.rm.free(self.device, memory)?;
                Err(e)
            }
        }
    }

    /// Anonymous host pages, pinned by RM and mapped into the GPU's address space.
    pub fn alloc_host(&self, len: usize) -> Result<HostBuffer<'_>> {
        ensure!(len > 0, "empty allocation");
        let size = len.next_multiple_of(SMALL_PAGE);
        let pages = mmap(size, libc::MAP_SHARED | libc::MAP_ANONYMOUS, -1)?;
        let object = self.next_handle.replace(self.next_handle.get() + 1);
        let mut a = AllocMemory {
            root: self.rm.handle(),
            parent: self.device,
            object,
            class: NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
            flags: OS02_PHYSICALITY_NONCONTIGUOUS | OS02_COHERENCY_CACHED | OS02_MAPPING_NO_MAP,
            memory: pages.as_ptr() as u64,
            limit: size as u64 - 1,
            status: 0,
            pad: 0,
            fd: -1,
        };
        let made = ioctl(&self.dev, NV_ESC_RM_ALLOC_MEMORY, &mut a)
            .and_then(|()| { ensure!(a.status == 0, "pinning {size} host bytes: RM status {:#x}", a.status); Ok(a.object) })
            .and_then(|memory| match self.map_dma(memory, size) {
                Ok(va) => Ok((memory, va)),
                Err(e) => { self.rm.free(self.device, memory)?; Err(e) }
            });
        match made {
            Ok((memory, va)) => Ok(HostBuffer { gpu: self, memory, va, pages, size }),
            Err(e) => {
                munmap(pages, size);
                Err(e)
            }
        }
    }

    /// A CPU mapping of `size` bytes of an RM object: video memory, or a register page.
    pub(crate) fn map_cpu(&self, memory: u32, size: usize) -> Result<CpuView<'_>> {
        // RM ties the mapping to a device file of its own, which `mmap` then reads.
        let file = self.rm.open_gpu(self.minor)?;
        let mut m = MapMemory {
            client: self.rm.handle(), device: self.device, memory,
            offset: 0, length: size as u64, linear: 0, status: 0, flags: 0, fd: file.as_raw_fd(),
        };
        ioctl(self.rm.ctl(), NV_ESC_RM_MAP_MEMORY, &mut m)?;
        ensure!(m.status == 0, "CPU mapping: RM status {:#x}", m.status);
        match mmap(size, libc::MAP_SHARED, file.as_raw_fd()) {
            Ok(ptr) => Ok(CpuView { gpu: self, memory, linear: m.linear, ptr, size, _file: file }),
            Err(e) => {
                unmap_memory(self, memory, m.linear);
                Err(e)
            }
        }
    }

    fn map_dma(&self, memory: u32, size: usize) -> Result<u64> {
        let mut m = MapDma {
            client: self.rm.handle(), device: self.device, dma: self.virtual_memory, memory,
            offset: 0, length: size as u64, flags: OS46_CACHE_SNOOP_ENABLE, flags2: 0, kind_override: 0, dma_offset: 0, status: 0,
        };
        ioctl(self.rm.ctl(), NV_ESC_RM_MAP_MEMORY_DMA, &mut m)?;
        ensure!(m.status == 0, "mapping into the GPU address space: RM status {:#x}", m.status);
        Ok(m.dma_offset)
    }

    fn release(&self, memory: u32, va: u64) {
        let mut u = UnmapDma {
            client: self.rm.handle(), device: self.device, dma: self.virtual_memory, memory,
            flags: 0, dma_offset: va, size: 0, status: 0,
        };
        match ioctl(self.rm.ctl(), NV_ESC_RM_UNMAP_MEMORY_DMA, &mut u) {
            Ok(()) if u.status != 0 => eprintln!("ojas-gpu-rm: unmapping {va:#x}: RM status {:#x}", u.status),
            Err(e) => eprintln!("ojas-gpu-rm: unmapping {va:#x}: {e}"),
            Ok(()) => {}
        }
        if let Err(e) = self.rm.free(self.device, memory) {
            eprintln!("ojas-gpu-rm: {e}");
        }
    }
}

fn mmap(size: usize, flags: i32, fd: i32) -> Result<NonNull<u8>> {
    // SAFETY: a fresh mapping at an address the kernel picks; failure is checked.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, flags, fd, 0) };
    ensure!(p != libc::MAP_FAILED, "mmap of {size} bytes: {}", std::io::Error::last_os_error());
    NonNull::new(p.cast()).context("mmap returned null")
}

fn munmap(p: NonNull<u8>, size: usize) {
    // SAFETY: `p` and `size` are what `mmap` returned, unmapped once by their owner.
    if unsafe { libc::munmap(p.as_ptr().cast(), size) } != 0 {
        eprintln!("ojas-gpu-rm: munmap: {}", std::io::Error::last_os_error());
    }
}

pub struct VramBuffer<'g> {
    gpu: &'g Gpu,
    memory: u32,
    va: u64,
    size: usize,
}

impl VramBuffer<'_> {
    pub fn gpu_address(&self) -> u64 { self.va }
    pub fn len(&self) -> usize { self.size }
    pub fn is_empty(&self) -> bool { self.size == 0 }

    /// Map the buffer for the CPU through BAR1. Writes are fast; reads cross PCIe uncached.
    pub fn cpu_map(&mut self) -> Result<CpuView<'_>> {
        self.gpu.map_cpu(self.memory, self.size)
    }

    pub(crate) fn memory(&self) -> u32 { self.memory }
}

impl Drop for VramBuffer<'_> {
    fn drop(&mut self) { self.gpu.release(self.memory, self.va) }
}

fn unmap_memory(gpu: &Gpu, memory: u32, linear: u64) {
    let mut u = UnmapMemory { client: gpu.rm.handle(), device: gpu.device, memory, linear, status: 0, flags: 0 };
    match ioctl(gpu.rm.ctl(), NV_ESC_RM_UNMAP_MEMORY, &mut u) {
        Ok(()) if u.status != 0 => eprintln!("ojas-gpu-rm: ending a CPU mapping: RM status {:#x}", u.status),
        Err(e) => eprintln!("ojas-gpu-rm: ending a CPU mapping: {e}"),
        Ok(()) => {}
    }
}

/// A CPU view of video memory, as 32-bit words.
pub struct CpuView<'g> {
    gpu: &'g Gpu,
    memory: u32,
    linear: u64,
    ptr: NonNull<u8>,
    size: usize,
    _file: File,
}

impl CpuView<'_> {
    pub fn words(&self) -> usize { self.size / 4 }

    pub fn write(&mut self, word: usize, value: u32) {
        assert!(word < self.words());
        // SAFETY: in bounds of the live mapping, 4-byte aligned; device memory needs volatile.
        unsafe { self.ptr.as_ptr().cast::<u32>().add(word).write_volatile(value) }
    }

    pub fn read(&self, word: usize) -> u32 {
        assert!(word < self.words());
        // SAFETY: as in `write`.
        unsafe { self.ptr.as_ptr().cast::<u32>().add(word).read_volatile() }
    }
}

impl Drop for CpuView<'_> {
    fn drop(&mut self) {
        munmap(self.ptr, self.size);
        unmap_memory(self.gpu, self.memory, self.linear);
    }
}

pub struct HostBuffer<'g> {
    gpu: &'g Gpu,
    memory: u32,
    va: u64,
    pages: NonNull<u8>,
    size: usize,
}

impl HostBuffer<'_> {
    pub fn gpu_address(&self) -> u64 { self.va }

    /// A word the GPU may write at any time.
    pub(crate) fn read_volatile(&self, word: usize) -> u32 {
        assert!(word < self.size / 4);
        // SAFETY: in bounds of the live pages, 4-byte aligned.
        unsafe { self.pages.as_ptr().cast::<u32>().add(word).read_volatile() }
    }

    pub(crate) fn write_volatile(&mut self, word: usize, value: u32) {
        assert!(word < self.size / 4);
        // SAFETY: as in `read_volatile`.
        unsafe { self.pages.as_ptr().cast::<u32>().add(word).write_volatile(value) }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: as in `as_mut_slice`; the host writes only through `&mut self`.
        unsafe { std::slice::from_raw_parts(self.pages.as_ptr(), self.size) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the pages live as long as `self`, borrowed exclusively. Every submission
        // that names them waits for the GPU before it returns.
        unsafe { std::slice::from_raw_parts_mut(self.pages.as_ptr(), self.size) }
    }
}

impl Drop for HostBuffer<'_> {
    fn drop(&mut self) {
        self.gpu.release(self.memory, self.va);
        munmap(self.pages, self.size);
    }
}
