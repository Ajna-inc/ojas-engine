//! The queue meta data of Ampere (class `C6C0`, version 3.0): the 256-byte record the GPU reads
//! to start one kernel launch. Bit positions are NVIDIA's `NVC6C0_QMDV03_00_*`.

pub const WORDS: usize = 64;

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

pub struct Qmd(pub [u32; WORDS]);

impl Default for Qmd {
    fn default() -> Self { Qmd([0; WORDS]) }
}

impl Qmd {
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
