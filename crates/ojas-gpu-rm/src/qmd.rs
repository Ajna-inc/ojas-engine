//! The queue meta data: the record the GPU reads to start one kernel launch. Ampere (class
//! `C6C0`) takes version 3.0, 256 bytes, whose fields are NVIDIA's `NVC6C0_QMDV03_00_*` and are
//! named here at the top level; Blackwell consumer parts (class `CEC0`) take version 5.0, 384
//! bytes, in [`v5`].

/// Words of a version 3.0 record.
pub const WORDS: usize = 64;
/// Words of the longest record, version 5.0.
pub const MAX_WORDS: usize = 96;

/// (high bit, low bit)
pub type Field = (u32, u32);

pub const QMD_MAJOR_VERSION: Field = (583, 580);
pub const QMD_GROUP_ID: Field = (133, 128);
pub const SM_GLOBAL_CACHING_ENABLE: Field = (134, 134);
pub const INVALIDATE_TEXTURE_HEADER_CACHE: Field = (186, 186);
pub const INVALIDATE_TEXTURE_SAMPLER_CACHE: Field = (187, 187);
pub const INVALIDATE_TEXTURE_DATA_CACHE: Field = (188, 188);
pub const INVALIDATE_SHADER_DATA_CACHE: Field = (189, 189);
pub const PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED: Field = (287, 256);
pub const CWD_MEMBAR_TYPE: Field = (369, 368);
pub const CWD_MEMBAR_L1_SYSMEMBAR: u64 = 1;
/// Not used unless asked for: see `ComputeChannel::linked_l1_membar`.
pub const CWD_MEMBAR_L1_MEMBAR: u64 = 3;
pub const API_VISIBLE_CALL_LIMIT: Field = (378, 378);
pub const SAMPLER_INDEX: Field = (382, 382);
/// The launch to schedule when this one finishes, its record's address shifted right by 8.
pub const DEPENDENT_QMD0_POINTER: Field = (511, 480);
pub const DEPENDENT_QMD0_ENABLE: Field = (512, 512);
pub const DEPENDENT_QMD0_ACTION: Field = (515, 513);
pub const DEPENDENT_QMD0_ACTION_SCHEDULE: u64 = 1;
pub const DEPENDENT_QMD0_PREFETCH: Field = (516, 516);
pub const REQUIRE_SCHEDULING_PCAS: Field = (140, 140);
/// Decrements still to arrive before the record is scheduled.
pub const DEPENDENCE_COUNTER: Field = (157, 142);
pub const SELF_COPY_ON_COMPLETION: Field = (158, 158);
pub const DEPENDENT_QMD0_ACTION_DECREMENT: u64 = 4;
pub const DEPENDENT_QMD1_ENABLE: Field = (517, 517);
pub const DEPENDENT_QMD1_ACTION: Field = (520, 518);
pub const DEPENDENT_QMD1_PREFETCH: Field = (521, 521);
/// Where the second dependent record is. The class header calls this word
/// `CIRCULAR_QUEUE_ADDR_LOWER`; its use here is read from records CUDA builds.
pub const DEPENDENT_QMD1_POINTER: Field = (319, 288);
pub const CTA_RASTER_WIDTH: Field = (415, 384);
pub const CTA_RASTER_HEIGHT: Field = (431, 416);
pub const CTA_RASTER_DEPTH: Field = (463, 448);
pub const SHARED_MEMORY_SIZE: Field = (561, 544);
pub const MIN_SM_CONFIG_SHARED_MEM_SIZE: Field = (567, 562);
pub const MAX_SM_CONFIG_SHARED_MEM_SIZE: Field = (574, 569);
pub const CTA_THREAD_DIMENSION0: Field = (607, 592);
pub const CTA_THREAD_DIMENSION1: Field = (623, 608);
pub const CTA_THREAD_DIMENSION2: Field = (639, 624);
pub const REGISTER_COUNT: Field = (656, 648);
pub const TARGET_SM_CONFIG_SHARED_MEM_SIZE: Field = (662, 657);
pub const BARRIER_COUNT: Field = (767, 763);
pub const PROGRAM_ADDRESS_LOWER: Field = (1567, 1536);
pub const PROGRAM_ADDRESS_UPPER: Field = (1584, 1568);
pub const SHADER_LOCAL_MEMORY_HIGH_SIZE: Field = (1623, 1600);
pub const PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED: Field = (1640, 1632);
pub const PROGRAM_PREFETCH_SIZE: Field = (1649, 1641);
pub const SASS_VERSION: Field = (1663, 1656);

pub fn constant_buffer_valid(i: u32) -> Field { (640 + i, 640 + i) }
pub fn constant_buffer_addr_lower(i: u32) -> Field { (1055 + 64 * i, 1024 + 64 * i) }
pub fn constant_buffer_addr_upper(i: u32) -> Field { (1072 + 64 * i, 1056 + 64 * i) }
pub fn constant_buffer_invalidate(i: u32) -> Field { (1074 + 64 * i, 1074 + 64 * i) }
pub fn constant_buffer_size_shifted4(i: u32) -> Field { (1087 + 64 * i, 1075 + 64 * i) }

/// The fields by which a record names another to be started or counted down when its own grid
/// has finished.
#[derive(Debug, Clone, Copy)]
pub struct Dependent {
    pub pointer: Field,
    pub action: Field,
    pub prefetch: Field,
    pub enable: Field,
}

pub const DEPENDENT_QMD0: Dependent = Dependent { pointer: DEPENDENT_QMD0_POINTER, action: DEPENDENT_QMD0_ACTION, prefetch: DEPENDENT_QMD0_PREFETCH, enable: DEPENDENT_QMD0_ENABLE };

/// Version 5.0 (`NVCEC0_QMDV05_00_*`, from NVIDIA's MIT `clcec0qmd.h` as tinygrad carries it).
/// Addresses are stored shifted, and fields moved: nothing here shares a position with 3.0 by
/// design.
pub mod v5 {
    use super::{Dependent, Field};

    pub const DEPENDENCE_COUNTER: Field = (143, 128);
    pub const QMD_GROUP_ID: Field = (149, 144);
    pub const QMD_TYPE: Field = (153, 151);
    pub const QMD_TYPE_GRID_CTA: u64 = 2;
    pub const REQUIRE_SCHEDULING_PCAS: Field = (158, 158);
    pub const DEPENDENT_QMD0_ENABLE: Field = (336, 336);
    pub const DEPENDENT_QMD0_ACTION: Field = (339, 337);
    pub const DEPENDENT_QMD0_PREFETCH: Field = (340, 340);
    pub const SELF_COPY_ON_COMPLETION: Field = (341, 341);
    pub const DEPENDENT_QMD0_POINTER: Field = (415, 384);
    pub const DEPENDENT_QMD1_POINTER: Field = (447, 416);
    pub const SASS_VERSION: Field = (455, 448);
    pub const API_VISIBLE_CALL_LIMIT: Field = (456, 456);
    pub const SAMPLER_INDEX: Field = (457, 457);
    pub const QMD_MINOR_VERSION: Field = (467, 464);
    pub const QMD_MAJOR_VERSION: Field = (471, 468);
    pub const INVALIDATE_TEXTURE_HEADER_CACHE: Field = (472, 472);
    pub const INVALIDATE_TEXTURE_SAMPLER_CACHE: Field = (473, 473);
    pub const INVALIDATE_TEXTURE_DATA_CACHE: Field = (474, 474);
    pub const INVALIDATE_SHADER_DATA_CACHE: Field = (475, 475);
    pub const CWD_MEMBAR_TYPE: Field = (625, 624);
    pub const PROGRAM_ADDRESS_LOWER_SHIFTED4: Field = (1055, 1024);
    pub const PROGRAM_ADDRESS_UPPER_SHIFTED4: Field = (1076, 1056);
    pub const PROGRAM_PREFETCH_SIZE: Field = (1085, 1077);
    pub const CTA_THREAD_DIMENSION0: Field = (1103, 1088);
    pub const CTA_THREAD_DIMENSION1: Field = (1119, 1104);
    pub const CTA_THREAD_DIMENSION2: Field = (1127, 1120);
    pub const REGISTER_COUNT: Field = (1136, 1128);
    pub const BARRIER_COUNT: Field = (1141, 1137);
    pub const SHARED_MEMORY_SIZE_SHIFTED7: Field = (1162, 1152);
    pub const MIN_SM_CONFIG_SHARED_MEM_SIZE: Field = (1168, 1163);
    pub const MAX_SM_CONFIG_SHARED_MEM_SIZE: Field = (1174, 1169);
    pub const TARGET_SM_CONFIG_SHARED_MEM_SIZE: Field = (1180, 1175);
    pub const SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4: Field = (1215, 1200);
    pub const GRID_WIDTH: Field = (1279, 1248);
    pub const GRID_HEIGHT: Field = (1295, 1280);
    pub const GRID_DEPTH: Field = (1327, 1312);
    pub const PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED: Field = (1919, 1888);
    pub const PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED: Field = (1936, 1920);

    pub fn constant_buffer_addr_lower_shifted6(i: u32) -> Field { (1375 + 64 * i, 1344 + 64 * i) }
    pub fn constant_buffer_addr_upper_shifted6(i: u32) -> Field { (1394 + 64 * i, 1376 + 64 * i) }
    pub fn constant_buffer_size_shifted4(i: u32) -> Field { (1407 + 64 * i, 1395 + 64 * i) }
    pub fn constant_buffer_valid(i: u32) -> Field { (1856 + 4 * i, 1856 + 4 * i) }
    pub fn constant_buffer_invalidate(i: u32) -> Field { (1859 + 4 * i, 1859 + 4 * i) }

    pub const DEPENDENT_QMD0: Dependent = Dependent { pointer: DEPENDENT_QMD0_POINTER, action: DEPENDENT_QMD0_ACTION, prefetch: DEPENDENT_QMD0_PREFETCH, enable: DEPENDENT_QMD0_ENABLE };
}

/// A record of either version; version 3.0 uses the first `WORDS` words.
pub struct Qmd(pub [u32; MAX_WORDS]);

impl Default for Qmd {
    fn default() -> Self { Qmd([0; MAX_WORDS]) }
}

impl Qmd {
    /// What a field holds.
    pub fn get(&self, (high, low): Field) -> u64 {
        (low..=high).rev().fold(0, |v, bit| v << 1 | (self.0[bit as usize / 32] >> (bit % 32) & 1) as u64)
    }

    /// Write `value` into the field; panics if it does not fit, which is a bug in the caller.
    pub fn set(&mut self, (high, low): Field, value: u64) {
        let width = high - low + 1;
        assert!(width >= 64 || value >> width == 0, "{value:#x} does not fit bits {high}:{low}");
        for bit in 0..width {
            let at = (low + bit) as usize;
            let (word, mask) = (at / 32, 1u32 << (at % 32));
            if value >> bit & 1 == 1 { self.0[word] |= mask } else { self.0[word] &= !mask }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Version 5.0 fields at the words and bits their numbers in the header give.
    #[test]
    fn version_5_fields_land_on_their_bits() {
        let mut q = Qmd::default();
        q.set(v5::QMD_MAJOR_VERSION, 5);
        q.set(v5::SASS_VERSION, 0xa4);
        assert_eq!(q.0[14], 0xa4 | 5 << 20);
        q.set(v5::QMD_GROUP_ID, 0x3f);
        q.set(v5::QMD_TYPE, v5::QMD_TYPE_GRID_CTA);
        assert_eq!(q.0[4], 0x3f << 16 | 2 << 23);
        q.set(v5::PROGRAM_ADDRESS_LOWER_SHIFTED4, 0xdead_beef);
        q.set(v5::PROGRAM_ADDRESS_UPPER_SHIFTED4, 0x1f_ffff);
        assert_eq!((q.0[32], q.0[33]), (0xdead_beef, 0x1f_ffff));
        q.set(v5::CTA_THREAD_DIMENSION0, 0x400);
        q.set(v5::CTA_THREAD_DIMENSION1, 0x123);
        q.set(v5::CTA_THREAD_DIMENSION2, 0x40);
        q.set(v5::REGISTER_COUNT, 0xff);
        assert_eq!((q.0[34], q.0[35]), (0x400 | 0x123 << 16, 0x40 | 0xff << 8));
        q.set(v5::GRID_WIDTH, 7);
        q.set(v5::GRID_HEIGHT, 8);
        q.set(v5::GRID_DEPTH, 9);
        assert_eq!((q.0[39], q.0[40], q.0[41]), (7, 8, 9));
        // bank 1 starts 64 bits behind bank 0; its valid bit 4 behind
        q.set(v5::constant_buffer_addr_lower_shifted6(1), 0x1111);
        q.set(v5::constant_buffer_size_shifted4(1), 0x1000);
        q.set(v5::constant_buffer_valid(1), 1);
        q.set(v5::constant_buffer_invalidate(1), 1);
        assert_eq!((q.0[44], q.0[45], q.0[58]), (0x1111, 0x1000 << 19, 0x90));
        // the last bank's fields end inside the record
        assert!(v5::constant_buffer_invalidate(7).0 < 1888 && v5::PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED.0 < 32 * MAX_WORDS as u32);
    }

    #[test]
    fn fields_land_on_their_bits() {
        let mut q = Qmd::default();
        q.set(CTA_THREAD_DIMENSION0, 0x100);
        q.set(QMD_MAJOR_VERSION, 3);
        q.set(PROGRAM_ADDRESS_UPPER, 0x1);
        // word 18 holds bits 576..608: the version at 580..584, the block width at 592..608
        assert_eq!(q.0[18], (0x100 << 16) | (3 << 4));
        // bits 1568..1585 start word 49
        assert_eq!(q.0[49], 1);
        q.set(CTA_THREAD_DIMENSION0, 32);
        assert_eq!(q.0[18], (32 << 16) | (3 << 4));
    }
}
