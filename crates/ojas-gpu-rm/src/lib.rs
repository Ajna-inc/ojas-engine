//! A userspace NVIDIA compute driver that talks to the kernel module's Resource Manager
//! directly: no `libcuda`, no CUDA runtime. It reads what a GPU is, manages its memory, and
//! drives the copy and compute engines over channels of its own.

pub mod arch;
pub mod channel;
pub mod stream;
pub mod video;
pub mod compute;
pub mod cubin;
pub mod mem;
pub mod qmd;
pub mod rm;
pub mod sys;

use anyhow::{Context, Result};
use sys::*;

#[derive(Debug)]
pub struct GpuInfo {
    pub driver: String,
    pub name: String,
    pub uuid: String,
    pub pci: String,
    pub minor: u32,
    pub sm_version: u32,
    pub max_warps_per_sm: u32,
    pub sm_per_tpc: u32,
    pub shader_pipe_sub_count: u32,
    pub vram_kb: u32,
    pub vram_free_kb: u32,
    pub l2_bytes: u32,
    pub classes: Vec<u32>,
    /// `NV2080_ENGINE_TYPE_*` of every engine.
    pub engines: Vec<u32>,
    /// The capability bytes of each video decoder, by instance.
    pub decoders: Vec<(u32, [u8; 8])>,
}

impl GpuInfo {
    /// `sm_86` from SM version 0x806, `sm_120` from 0xa04.
    pub fn arch(&self) -> String {
        let (major, minor) = arch::compute_capability(self.sm_version);
        format!("sm_{major}{minor}")
    }
}

/// How many GPUs the Resource Manager lists; none of them is opened.
pub fn card_count() -> Result<usize> {
    Ok(rm::Client::new()?.cards()?.len())
}

/// Everything about each GPU, through a client that lives only for this call.
pub fn probe() -> Result<Vec<GpuInfo>> {
    let rm = rm::Client::new()?;
    let mut build = BuildVersion {
        driver_version: [0; 256],
        version: [0; 256],
        branch: [0; 256],
        title: [0; 256],
        changelist: 0,
        official_changelist: 0,
    };
    rm.control(rm.handle(), SYSTEM_GET_BUILD_VERSION_V2, &mut build)?;
    let driver = rm::c_str(&build.driver_version);

    let mut out = Vec::new();
    for card in rm.cards()? {
        // Opening the device attaches the GPU; it stays open while its objects are queried.
        let _dev = rm.open_gpu(card.minor_number)?;
        let mut attached = AttachedIds { ids: [INVALID_GPU_ID; MAX_DEVICES] };
        rm.control(rm.handle(), GPU_GET_ATTACHED_IDS, &mut attached)?;
        attached.ids.iter().find(|&&id| id == card.gpu_id).with_context(|| format!("GPU {:#x} is not attached", card.gpu_id))?;
        let mut id = IdInfo { gpu_id: card.gpu_id, ..Default::default() };
        rm.control(rm.handle(), GPU_GET_ID_INFO_V2, &mut id)?;

        let mut da = DeviceAlloc { device_id: id.device_instance, client_share: rm.handle(), ..Default::default() };
        let device = rm.alloc(rm.handle(), NV01_DEVICE_0, &mut da)?;
        let subdevice = rm.alloc(device, NV20_SUBDEVICE_0, &mut SubdeviceAlloc { subdevice_id: id.subdevice_instance })?;

        let mut classes = ClassList { num: 0, classes: [0; 200] };
        rm.control(device, GPU_GET_CLASSLIST_V2, &mut classes)?;

        let mut name = NameString { flags: 0, name: [0; 128] };
        rm.control(subdevice, GPU_GET_NAME_STRING, &mut name)?;

        let mut gid = GidInfo { index: 0, flags: GID_FLAGS_FORMAT_BINARY, length: 0, data: [0; 256] };
        rm.control(subdevice, GPU_GET_GID_INFO, &mut gid)?;

        let wanted = [GR_INFO_SM_VERSION, GR_INFO_MAX_WARPS_PER_SM, GR_INFO_SM_PER_TPC, GR_INFO_SHADER_PIPE_SUB_COUNT];
        let mut gr = GrInfo { len: wanted.len() as u32, list: [Info::default(); 0x3a], route: GrRoute::default() };
        for (slot, index) in gr.list.iter_mut().zip(wanted) { slot.index = index; }
        rm.control(subdevice, GR_GET_INFO_V2, &mut gr)?;

        let wanted = [FB_INFO_TOTAL_RAM_KB, FB_INFO_HEAP_FREE_KB, FB_INFO_L2CACHE_BYTES];
        let mut fb = FbInfo { len: wanted.len() as u32, list: [Info::default(); 0x80] };
        for (slot, index) in fb.list.iter_mut().zip(wanted) { slot.index = index; }
        rm.control(subdevice, FB_GET_INFO_V2, &mut fb)?;

        let mut engines = EngineList { count: 0, list: [0; 0x54] };
        rm.control(subdevice, GPU_GET_ENGINES_V2, &mut engines)?;
        let engines = engines.list[..(engines.count as usize).min(engines.list.len())].to_vec();
        let mut decoders = Vec::new();
        for instance in 0..engines.iter().filter(|&&e| (ENGINE_TYPE_NVDEC0..ENGINE_TYPE_NVDEC0 + 8).contains(&e)).count() as u32 {
            let mut caps = BspCaps { caps: [0; 8], instance };
            rm.control(device, BSP_GET_CAPS_V2, &mut caps).with_context(|| format!("capabilities of video decoder {instance}"))?;
            decoders.push((instance, caps.caps));
        }

        let mut list = classes.classes[..(classes.num as usize).min(classes.classes.len())].to_vec();
        list.sort_unstable();
        out.push(GpuInfo {
            driver: driver.clone(),
            name: rm::c_str(&name.name[..64]),
            uuid: uuid(&gid.data[..(gid.length as usize).min(16)]),
            pci: format!("{:04x}:{:02x}:{:02x}.{} {:04x}:{:04x}", card.pci.domain, card.pci.bus, card.pci.slot, card.pci.function, card.pci.vendor_id, card.pci.device_id),
            minor: card.minor_number,
            sm_version: gr.list[0].data,
            max_warps_per_sm: gr.list[1].data,
            sm_per_tpc: gr.list[2].data,
            shader_pipe_sub_count: gr.list[3].data,
            vram_kb: fb.list[0].data,
            vram_free_kb: fb.list[1].data,
            l2_bytes: fb.list[2].data,
            classes: list,
            engines,
            decoders,
        });
    }
    Ok(out)
}

fn uuid(b: &[u8]) -> String {
    let mut s = String::from("GPU-");
    for (i, x) in b.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) { s.push('-'); }
        s.push_str(&format!("{x:02x}"));
    }
    s
}
