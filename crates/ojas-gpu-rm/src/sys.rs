//! The driver's C layouts and numbers, mirrored from NVIDIA/open-gpu-kernel-modules at tag
//! 580.196.07 (MIT). `tools/abi_sizes.c` prints the sizes the tests below expect.
//!
//! 595.104.02 is accepted too, on second-hand evidence: nvrm's table of layouts compiled from
//! each release's public headers (MIT) gives, for every structure this crate and that table
//! both have, the same layout as 580.196.07 except `NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS`.
//! Of the structures the table lacks, tinygrad's bindings have the same sizes for 580 and 610
//! except `NV2080_CTRL_GR_GET_INFO_V2_PARAMS`, whose list grew in between; from 595 the older
//! control that takes a pointer to the list is used instead. Nothing has run on 595.

pub const DRIVER_VERSIONS: &[&str] = &["580.196.07", "595.104.02", "595.91.07"];

// ioctl numbers: nv-ioctl-numbers.h and nv_escape.h
pub const NV_IOCTL_MAGIC: u8 = b'F';
pub const NV_ESC_CARD_INFO: u8 = 200;
pub const NV_ESC_REGISTER_FD: u8 = 201;
pub const NV_ESC_CHECK_VERSION_STR: u8 = 210;
pub const NV_ESC_RM_ALLOC_MEMORY: u8 = 0x27;
pub const NV_ESC_RM_FREE: u8 = 0x29;
pub const NV_ESC_RM_CONTROL: u8 = 0x2a;
pub const NV_ESC_RM_ALLOC: u8 = 0x2b;
pub const NV_ESC_RM_MAP_MEMORY: u8 = 0x4e;
pub const NV_ESC_RM_UNMAP_MEMORY: u8 = 0x4f;
pub const NV_ESC_RM_MAP_MEMORY_DMA: u8 = 0x57;
pub const NV_ESC_RM_UNMAP_MEMORY_DMA: u8 = 0x58;

pub const NV_RM_API_VERSION_CMD_QUERY: u32 = b'2' as u32;
pub const MAX_DEVICES: usize = 32;

// classes
pub const NV01_ROOT_CLIENT: u32 = 0x41;
pub const NV01_DEVICE_0: u32 = 0x80;
pub const NV20_SUBDEVICE_0: u32 = 0x2080;
pub const NV01_MEMORY_LOCAL_USER: u32 = 0x40;
pub const NV01_MEMORY_VIRTUAL: u32 = 0x70;
pub const NV01_MEMORY_SYSTEM_OS_DESCRIPTOR: u32 = 0x71;
pub const FERMI_VASPACE_A: u32 = 0x90f1;
pub const FERMI_CONTEXT_SHARE_A: u32 = 0x9067;
pub const KEPLER_CHANNEL_GROUP_A: u32 = 0xa06c;
pub const TURING_USERMODE_A: u32 = 0xc461;
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xc56f;
pub const AMPERE_DMA_COPY_B: u32 = 0xc7b5;
pub const AMPERE_COMPUTE_B: u32 = 0xc7c0;
pub const NVC7B0_VIDEO_DECODER: u32 = 0xc7b0;
// Blackwell (GB20x): clc661.h, clc96f.h, clca6f.h, clcab5.h, clcec0.h, clcfb0.h
pub const HOPPER_USERMODE_A: u32 = 0xc661;
pub const BLACKWELL_CHANNEL_GPFIFO_A: u32 = 0xc96f;
pub const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xca6f;
pub const BLACKWELL_DMA_COPY_B: u32 = 0xcab5;
pub const BLACKWELL_COMPUTE_B: u32 = 0xcec0;
pub const NVCFB0_VIDEO_DECODER: u32 = 0xcfb0;
/// `NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC`
pub const CONTEXT_SHARE_SUBCONTEXT_ASYNC: u32 = 1;

// methods every engine has, and the host's semaphore: clc56f.h
pub const SET_OBJECT: u32 = 0x0;
pub const HOST_SEM_ADDR_LO: u32 = 0x5c;
pub const HOST_SEM_RELEASE: u32 = 1;
pub const HOST_SEM_WAIT_IDLE: u32 = 1 << 20;
pub const HOST_SEM_64BIT: u32 = 1 << 24;
/// With a release: 16 bytes are written, the payload and then the GPU's time in nanoseconds.
pub const HOST_SEM_TIMESTAMP: u32 = 1 << 25;

// compute engine: clc6c0.h
pub const C_SHARED_MEMORY_WINDOW_A: u32 = 0x2a0;
pub const C_WAIT_FOR_IDLE: u32 = 0x110;
/// `SET_INLINE_QMD_ADDRESS_A`, `_B` (the record's address >> 8) and then, in the same run of
/// methods, the record itself through `LOAD_INLINE_QMD_DATA`.
pub const C_SET_INLINE_QMD_ADDRESS_A: u32 = 0x318;
pub const C_SEND_PCAS_A: u32 = 0x2b4;
pub const C_SEND_SIGNALING_PCAS2_B: u32 = 0x2c0;
pub const C_PCAS_PREFETCH_SCHEDULE: u32 = 9;
pub const C_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x2e4;
pub const C_LOCAL_MEMORY_A: u32 = 0x790;
pub const C_LOCAL_MEMORY_WINDOW_A: u32 = 0x7b0;
pub const C_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;
/// instruction, global data and constant caches
pub const C_INVALIDATE_ALL: u32 = 1 | (1 << 4) | (1 << 12);

pub const GR_INFO_LITTER_NUM_GPCS: u32 = 0x14;
pub const GR_INFO_LITTER_NUM_TPC_PER_GPC: u32 = 0x17;

// channels: ctrla06c.h, ctrlc36f.h, clc361.h, clc56f.h
pub const CHANNEL_GROUP_SCHEDULE: u32 = 0xa06c_0101;
pub const CHANNEL_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;
pub const ENGINE_TYPE_GRAPHICS: u32 = 1;
pub const USERMODE_BYTES: usize = 0x1_0000;
pub const USERMODE_DOORBELL: usize = 0x90;
pub const USERD_GP_PUT: usize = 0x8c;
pub const ATTR_PHYSICALITY_CONTIGUOUS: u32 = 2 << 27;

// clocks: ctrl2080perf.h
pub const PERF_BOOST: u32 = 0x2080_200a;
pub const PERF_BOOST_TO_MAX: u32 = 2;
pub const PERF_BOOST_CUDA: u32 = 1 << 4;
pub const PERF_BOOST_PRIORITY_HIGH: u32 = 1 << 6;
pub const PERF_BOOST_UNTIL_CLEARED: u32 = 0xffff_ffff;

// copy engine: clc7b5.h
pub const CE_SET_SEMAPHORE_A: u32 = 0x240;
pub const CE_LAUNCH_DMA: u32 = 0x300;
pub const CE_OFFSET_IN_UPPER: u32 = 0x400;
pub const CE_LINE_LENGTH_IN: u32 = 0x418;
pub const CE_TRANSFER_NON_PIPELINED: u32 = 2;
pub const CE_FLUSH: u32 = 1 << 2;
pub const CE_SEMAPHORE_ONE_WORD: u32 = 1 << 3;
pub const CE_SRC_PITCH: u32 = 1 << 7;
pub const CE_DST_PITCH: u32 = 1 << 8;

// NV_MEMORY_ALLOCATION_PARAMS (nvos.h, NVOS32_*)
pub const MEM_TYPE_IMAGE: u32 = 0;
pub const MEM_FLAGS_IGNORE_BANK_PLACEMENT: u32 = 0x0000_0001;
pub const MEM_FLAGS_ALIGNMENT_FORCE: u32 = 0x0000_0100;
pub const MEM_FLAGS_MAP_NOT_REQUIRED: u32 = 0x0000_8000;
pub const MEM_FLAGS_PERSISTENT_VIDMEM: u32 = 0x0001_0000;
pub const ATTR_PAGE_SIZE_HUGE: u32 = 3 << 23;
pub const ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS: u32 = 3 << 27;
pub const ATTR2_ZBC_PREFER_NO_ZBC: u32 = 1;
pub const ATTR2_GPU_CACHEABLE_YES: u32 = 1 << 2;
pub const ATTR2_PAGE_SIZE_HUGE_2MB: u32 = 1 << 20;
/// The generic page kind of Turing and later.
pub const MEM_FORMAT_GENERIC: u32 = 6;

// NVOS02 (host pages) and NVOS46 (GPU mapping)
pub const OS02_PHYSICALITY_NONCONTIGUOUS: u32 = 1 << 4;
pub const OS02_COHERENCY_CACHED: u32 = 1 << 12;
pub const OS02_MAPPING_NO_MAP: u32 = 1 << 30;
pub const OS46_CACHE_SNOOP_ENABLE: u32 = 1 << 4;

// controls
pub const SYSTEM_GET_BUILD_VERSION_V2: u32 = 0x13e;
pub const GPU_GET_ATTACHED_IDS: u32 = 0x201;
pub const GPU_GET_ID_INFO_V2: u32 = 0x205;
pub const GPU_GET_CLASSLIST_V2: u32 = 0x80_0292;
pub const BSP_GET_CAPS_V2: u32 = 0x80_1c02;
pub const GPU_GET_ENGINES_V2: u32 = 0x2080_0170;
/// `NV2080_ENGINE_TYPE_BSP`: the first video decoder; the others follow it.
pub const ENGINE_TYPE_NVDEC0: u32 = 0x13;

#[repr(C)]
pub struct EngineList {
    pub count: u32,
    pub list: [u32; 0x54],
}

#[repr(C)]
pub struct BspCaps {
    pub caps: [u8; 8],
    pub instance: u32,
}

pub const GPU_GET_NAME_STRING: u32 = 0x2080_0110;
pub const GPU_GET_GID_INFO: u32 = 0x2080_014a;
pub const GR_GET_INFO_V2: u32 = 0x2080_1228;
/// As `GR_GET_INFO_V2`, with the list behind a pointer (`GrInfoList`).
pub const GR_GET_INFO: u32 = 0x2080_1201;
pub const RC_GET_ERROR_COUNT: u32 = 0x2080_2205;
pub const FB_GET_INFO_V2: u32 = 0x2080_1303;

pub const GID_FLAGS_FORMAT_BINARY: u32 = 2;
pub const INVALID_GPU_ID: u32 = 0xffff_ffff;

pub const GR_INFO_SHADER_PIPE_SUB_COUNT: u32 = 0x09;
pub const GR_INFO_SM_VERSION: u32 = 0x0c;
pub const GR_INFO_MAX_WARPS_PER_SM: u32 = 0x0d;
pub const GR_INFO_SM_PER_TPC: u32 = 0x20;

pub const FB_INFO_TOTAL_RAM_KB: u32 = 0x08;
pub const FB_INFO_HEAP_FREE_KB: u32 = 0x16;
pub const FB_INFO_L2CACHE_BYTES: u32 = 0x1b;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PciInfo {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub vendor_id: u16,
    pub device_id: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CardInfo {
    pub valid: u8,
    pub pci: PciInfo,
    pub gpu_id: u32,
    pub interrupt_line: u16,
    pub reg_address: u64,
    pub reg_size: u64,
    pub fb_address: u64,
    pub fb_size: u64,
    pub minor_number: u32,
    pub dev_name: [u8; 10],
}

#[repr(C)]
pub struct ApiVersion {
    pub cmd: u32,
    pub reply: u32,
    pub version: [u8; 64],
}

#[repr(C)]
pub struct RegisterFd {
    pub ctl_fd: i32,
}

/// NVOS00_PARAMETERS
#[repr(C)]
pub struct RmFree {
    pub root: u32,
    pub parent: u32,
    pub object: u32,
    pub status: u32,
}

/// NVOS21_PARAMETERS
#[repr(C)]
pub struct RmAlloc {
    pub root: u32,
    pub parent: u32,
    pub object: u32,
    pub class: u32,
    pub params: u64,
    pub params_size: u32,
    pub status: u32,
}

/// NVOS54_PARAMETERS
#[repr(C)]
pub struct RmControl {
    pub client: u32,
    pub object: u32,
    pub cmd: u32,
    pub flags: u32,
    pub params: u64,
    pub params_size: u32,
    pub status: u32,
}

/// NV0080_ALLOC_PARAMETERS
#[repr(C)]
#[derive(Default)]
pub struct DeviceAlloc {
    pub device_id: u32,
    pub client_share: u32,
    pub target_client: u32,
    pub target_device: u32,
    pub flags: u32,
    pub va_space_size: u64,
    pub va_start_internal: u64,
    pub va_limit_internal: u64,
    pub va_mode: u32,
}

/// NV2080_ALLOC_PARAMETERS
#[repr(C)]
#[derive(Default)]
pub struct SubdeviceAlloc {
    pub subdevice_id: u32,
}

#[repr(C)]
pub struct AttachedIds {
    pub ids: [u32; MAX_DEVICES],
}

#[repr(C)]
#[derive(Default)]
pub struct IdInfo {
    pub gpu_id: u32,
    pub flags: u32,
    pub device_instance: u32,
    pub subdevice_instance: u32,
    pub sli_status: u32,
    pub board_id: u32,
    pub gpu_instance: u32,
    pub numa_id: i32,
}

#[repr(C)]
pub struct BuildVersion {
    pub driver_version: [u8; 256],
    pub version: [u8; 256],
    pub branch: [u8; 256],
    pub title: [u8; 256],
    pub changelist: u32,
    pub official_changelist: u32,
}

#[repr(C)]
pub struct ClassList {
    pub num: u32,
    pub classes: [u32; 200],
}

/// NVXXXX_CTRL_XXX_INFO
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Info {
    pub index: u32,
    pub data: u32,
}

/// NV0080_CTRL_GR_ROUTE_INFO
#[repr(C)]
#[derive(Default)]
pub struct GrRoute {
    pub flags: u32,
    pub route: u64,
}

#[repr(C)]
pub struct GrInfo {
    pub len: u32,
    pub list: [Info; 0x3a],
    pub route: GrRoute,
}

/// NV2080_CTRL_GR_GET_INFO_PARAMS
#[repr(C)]
pub struct GrInfoList {
    pub len: u32,
    /// The CPU address of `len` entries of `Info`.
    pub list: u64,
    pub route: GrRoute,
}

#[repr(C)]
pub struct FbInfo {
    pub len: u32,
    pub list: [Info; 0x80],
}

#[repr(C)]
pub struct NameString {
    pub flags: u32,
    /// The C union of 64 ASCII bytes and 64 UTF-16 units.
    pub name: [u8; 128],
}

/// `NameString` as 595 has it: ASCII only.
#[repr(C)]
pub struct NameStringAscii {
    pub flags: u32,
    pub name: [u8; 64],
}

#[repr(C)]
pub struct GidInfo {
    pub index: u32,
    pub flags: u32,
    pub length: u32,
    pub data: [u8; 256],
}

/// NV_VASPACE_ALLOCATION_PARAMETERS
#[repr(C)]
#[derive(Default)]
pub struct VaSpaceAlloc {
    pub index: u32,
    pub flags: u32,
    pub size: u64,
    pub start_internal: u64,
    pub limit_internal: u64,
    pub big_page_size: u32,
    pub base: u64,
    pub pasid: u32,
}

/// NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS
#[repr(C)]
#[derive(Default)]
pub struct VirtualAlloc {
    pub offset: u64,
    pub limit: u64,
    pub vaspace: u32,
}

/// NV_MEMORY_ALLOCATION_PARAMS
#[repr(C)]
#[derive(Default)]
pub struct MemoryAlloc {
    pub owner: u32,
    pub kind: u32,
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: i32,
    pub attr: u32,
    pub attr2: u32,
    pub format: u32,
    pub compr_covg: u32,
    pub zcull_covg: u32,
    pub range_lo: u64,
    pub range_hi: u64,
    pub size: u64,
    pub alignment: u64,
    pub offset: u64,
    pub limit: u64,
    pub address: u64,
    pub ctag_offset: u32,
    pub va_space: u32,
    pub internal_flags: u32,
    pub tag: u32,
    pub numa_node: i32,
}

/// NVOS02_PARAMETERS with the wrapper's file descriptor.
#[repr(C)]
pub struct AllocMemory {
    pub root: u32,
    pub parent: u32,
    pub object: u32,
    pub class: u32,
    pub flags: u32,
    pub memory: u64,
    pub limit: u64,
    pub status: u32,
    /// Tail padding of NVOS02_PARAMETERS: the wrapper's `fd` follows the whole struct.
    pub pad: u32,
    pub fd: i32,
}

/// NVOS33_PARAMETERS with the wrapper's file descriptor.
#[repr(C)]
pub struct MapMemory {
    pub client: u32,
    pub device: u32,
    pub memory: u32,
    pub offset: u64,
    pub length: u64,
    pub linear: u64,
    pub status: u32,
    pub flags: u32,
    pub fd: i32,
}

/// NVOS34_PARAMETERS
#[repr(C)]
pub struct UnmapMemory {
    pub client: u32,
    pub device: u32,
    pub memory: u32,
    pub linear: u64,
    pub status: u32,
    pub flags: u32,
}

/// NVOS46_PARAMETERS
#[repr(C)]
pub struct MapDma {
    pub client: u32,
    pub device: u32,
    pub dma: u32,
    pub memory: u32,
    pub offset: u64,
    pub length: u64,
    pub flags: u32,
    pub flags2: u32,
    pub kind_override: u32,
    pub dma_offset: u64,
    pub status: u32,
}

/// NVOS47_PARAMETERS
#[repr(C)]
pub struct UnmapDma {
    pub client: u32,
    pub device: u32,
    pub dma: u32,
    pub memory: u32,
    pub flags: u32,
    pub dma_offset: u64,
    pub size: u64,
    pub status: u32,
}

/// NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS
#[repr(C)]
#[derive(Default)]
pub struct ChannelGroupAlloc {
    pub error: u32,
    pub ecc_error: u32,
    pub va_space: u32,
    pub engine_type: u32,
    pub vgpu_plugin: u32,
}

/// NV_CTXSHARE_ALLOCATION_PARAMETERS
#[repr(C)]
#[derive(Default)]
pub struct ContextShareAlloc {
    pub va_space: u32,
    pub flags: u32,
    pub subcontext: u32,
}

/// NV_BSP_ALLOCATION_PARAMETERS
#[repr(C)]
pub struct BspAlloc {
    pub size: u32,
    pub prohibit_multiple_instances: u32,
    pub engine_instance: u32,
}

/// NV_CHANNEL_ALLOC_PARAMS up to `engineType`; everything after it is RM's own and stays zero.
#[repr(C)]
pub struct ChannelAlloc {
    pub error: u32,
    pub buffer: u32,
    pub gpfifo_offset: u64,
    pub gpfifo_entries: u32,
    pub flags: u32,
    pub context_share: u32,
    pub va_space: u32,
    pub userd_memory: [u32; 8],
    pub userd_offset: [u64; 8],
    pub engine_type: u32,
    pub reserved: [u8; 236],
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts_match_the_headers() {
        assert_eq!(size_of::<CardInfo>(), 72);
        assert_eq!(offset_of!(CardInfo, gpu_id), 16);
        assert_eq!(offset_of!(CardInfo, minor_number), 56);
        assert_eq!(size_of::<ApiVersion>(), 72);
        assert_eq!(size_of::<RegisterFd>(), 4);
        assert_eq!(size_of::<RmFree>(), 16);
        assert_eq!(size_of::<RmAlloc>(), 32);
        assert_eq!(size_of::<RmControl>(), 32);
        assert_eq!(size_of::<DeviceAlloc>(), 56);
        assert_eq!(size_of::<SubdeviceAlloc>(), 4);
        assert_eq!(size_of::<AttachedIds>(), 128);
        assert_eq!(size_of::<IdInfo>(), 32);
        assert_eq!(size_of::<BuildVersion>(), 1032);
        assert_eq!(size_of::<ClassList>(), 804);
        assert_eq!(size_of::<GrInfo>(), 488);
        assert_eq!((size_of::<GrInfoList>(), offset_of!(GrInfoList, list), offset_of!(GrInfoList, route)), (32, 8, 16));
        assert_eq!(size_of::<NameStringAscii>(), 68);
        assert_eq!(size_of::<NameString>(), 132);
        assert_eq!(size_of::<GidInfo>(), 268);
        assert_eq!(size_of::<FbInfo>(), 1028);
        assert_eq!(size_of::<MemoryAlloc>(), 128);
        assert_eq!(size_of::<VaSpaceAlloc>(), 56);
        assert_eq!(size_of::<VirtualAlloc>(), 24);
        assert_eq!(size_of::<UnmapMemory>(), 32);
        assert_eq!(size_of::<MapDma>(), 64);
        assert_eq!(size_of::<UnmapDma>(), 48);
        assert_eq!(size_of::<AllocMemory>(), 56);
        assert_eq!(offset_of!(AllocMemory, fd), 48);
        assert_eq!(offset_of!(MapMemory, fd), 48);
        assert_eq!(size_of::<ChannelGroupAlloc>(), 20);
        assert_eq!(size_of::<ContextShareAlloc>(), 12);
        assert_eq!(size_of::<BspAlloc>(), 12);
        assert_eq!(size_of::<ChannelAlloc>(), 368);
        assert_eq!(offset_of!(ChannelAlloc, gpfifo_offset), 8);
        assert_eq!(offset_of!(ChannelAlloc, context_share), 24);
        assert_eq!(offset_of!(ChannelAlloc, userd_memory), 32);
        assert_eq!(offset_of!(ChannelAlloc, userd_offset), 64);
        assert_eq!(offset_of!(ChannelAlloc, engine_type), 128);
        assert_eq!(size_of::<MapMemory>(), 56);
    }
}
