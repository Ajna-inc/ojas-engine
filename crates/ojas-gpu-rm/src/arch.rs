//! The two GPU generations this crate drives, told apart by the classes the Resource Manager
//! lists, and what differs between them above the method level.
//!
//! Ampere (`sm_86`) is run on hardware. Blackwell for consumer cards (`sm_120`, GB20x) is
//! written from NVIDIA's MIT class headers and tinygrad's NV backend and has not been run.

use crate::sys::*;
use anyhow::{bail, ensure, Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Generation {
    Ampere,
    Blackwell,
}

impl Generation {
    /// The SM version RM reports for the chips this crate knows.
    pub fn sm_version(self) -> u32 {
        match self {
            Generation::Ampere => 0x806,
            Generation::Blackwell => 0xa04,
        }
    }

    /// The architecture kernels are compiled for.
    pub fn cuda_arch(self) -> &'static str {
        match self {
            Generation::Ampere => "sm_86",
            Generation::Blackwell => "sm_120",
        }
    }

    /// Of a pair made for Ampere and for Blackwell, the one for this generation.
    pub fn pick<T: Copy>(self, [ampere, blackwell]: [T; 2]) -> T {
        match self {
            Generation::Ampere => ampere,
            Generation::Blackwell => blackwell,
        }
    }

    /// The architecture number a cubin for it carries.
    pub fn cubin_sm(self) -> u32 {
        match self {
            Generation::Ampere => 86,
            Generation::Blackwell => 120,
        }
    }

    /// Flags of the context share of a channel on the graphics runlist: Ampere runs with the
    /// synchronous subcontext, the Blackwell reference drivers with an asynchronous one.
    pub(crate) fn context_share_flags(self) -> u32 {
        match self {
            Generation::Ampere => 0,
            Generation::Blackwell => CONTEXT_SHARE_SUBCONTEXT_ASYNC,
        }
    }
}

/// CUDA's compute capability for an SM version as RM reports it: the Blackwell consumer parts
/// report 0xa04 and are capability 12.0.
pub fn compute_capability(sm_version: u32) -> (u32, u32) {
    match sm_version {
        0xa04 => (12, 0),
        v => (v >> 8, v & 0xff),
    }
}

/// The classes a GPU's channels are made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Classes {
    pub generation: Generation,
    pub gpfifo: u32,
    /// The page the doorbell is in.
    pub usermode: u32,
    pub compute: u32,
    pub copy: u32,
    /// The video decoder, if the GPU has one.
    pub video: Option<u32>,
}

impl Classes {
    pub const AMPERE: Classes = Classes {
        generation: Generation::Ampere,
        gpfifo: AMPERE_CHANNEL_GPFIFO_A,
        usermode: TURING_USERMODE_A,
        compute: AMPERE_COMPUTE_B,
        copy: AMPERE_DMA_COPY_B,
        video: Some(NVC7B0_VIDEO_DECODER),
    };

    pub const BLACKWELL: Classes = Classes {
        generation: Generation::Blackwell,
        gpfifo: BLACKWELL_CHANNEL_GPFIFO_A,
        usermode: HOPPER_USERMODE_A,
        compute: BLACKWELL_COMPUTE_B,
        copy: BLACKWELL_DMA_COPY_B,
        video: Some(NVCFB0_VIDEO_DECODER),
    };

    /// The classes to use of those a device lists. `gpfifo` asks for another channel class
    /// than the usual one, which must be listed too.
    pub fn select(listed: &[u32], gpfifo: Option<u32>) -> Result<Classes> {
        let has = |c: u32| listed.contains(&c);
        let (mut classes, gpfifos): (Classes, &[u32]) = if has(BLACKWELL_COMPUTE_B) {
            (Classes::BLACKWELL, &[BLACKWELL_CHANNEL_GPFIFO_A, BLACKWELL_CHANNEL_GPFIFO_B])
        } else if has(AMPERE_COMPUTE_B) {
            (Classes::AMPERE, &[AMPERE_CHANNEL_GPFIFO_A])
        } else {
            bail!("neither the Ampere (0xc7c0) nor the Blackwell (0xcec0) compute class is listed");
        };
        classes.gpfifo = match gpfifo {
            Some(c) => {
                ensure!(has(c) && (gpfifos.contains(&c) || classes.generation == Generation::Blackwell && c == AMPERE_CHANNEL_GPFIFO_A), "channel class {c:#x} cannot be used on this GPU");
                c
            }
            None => gpfifos.iter().copied().find(|&c| has(c)).context("no usable channel class is listed")?,
        };
        for (what, class) in [("doorbell", classes.usermode), ("copy engine", classes.copy)] {
            ensure!(has(class), "the {what} class {class:#x} is not listed");
        }
        classes.video = classes.video.filter(|&c| has(c));
        Ok(classes)
    }

    /// As `select`, with `OJAS_GPU_GPFIFO` (a class number in hex) naming the channel class.
    pub(crate) fn select_from_env(listed: &[u32]) -> Result<Classes> {
        let gpfifo = match std::env::var("OJAS_GPU_GPFIFO") {
            Ok(v) => Some(u32::from_str_radix(v.trim_start_matches("0x"), 16).with_context(|| format!("OJAS_GPU_GPFIFO is a class number in hex, not '{v}'"))?),
            Err(_) => None,
        };
        Classes::select(listed, gpfifo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The classes of NVIDIA's lists for the two chips (`g_gpu_class_list.c` of the open
    /// kernel modules), as far as they matter here.
    const GA102: &[u32] = &[0xa06c, 0xc361, 0xc461, 0xc561, 0xc36f, 0xc46f, 0xc56f, 0xc6b5, 0xc7b5, 0xc6c0, 0xc7c0, 0xc7b0, 0xc797];
    const GB203: &[u32] = &[0xa06c, 0xc361, 0xc461, 0xc561, 0xc661, 0xc761, 0xc36f, 0xc46f, 0xc56f, 0xc86f, 0xc96f, 0xca6f, 0xcab5, 0xcec0, 0xcfb0, 0xce97];

    #[test]
    fn classes_by_generation() {
        assert_eq!(Classes::select(GA102, None).unwrap(), Classes::AMPERE);
        assert_eq!(Classes::select(GB203, None).unwrap(), Classes::BLACKWELL);
        assert_eq!(Classes::select(GB203, Some(0xca6f)).unwrap().gpfifo, 0xca6f);
        assert_eq!(Classes::select(GB203, Some(0xc56f)).unwrap().gpfifo, 0xc56f);
        assert!(Classes::select(GA102, Some(0xc96f)).is_err());
        assert!(Classes::select(&[0xc461, 0xc56f, 0xc7b5], None).is_err());
        let without = |c: u32| GB203.iter().copied().filter(|&x| x != c).collect::<Vec<_>>();
        assert_eq!(Classes::select(&without(0xcfb0), None).unwrap().video, None);
        assert_eq!(Classes::select(&without(0xc96f), None).unwrap().gpfifo, 0xca6f);
        assert!(Classes::select(&without(0xc661), None).is_err());
    }

    #[test]
    fn capabilities() {
        assert_eq!((compute_capability(0x806), compute_capability(0xa04)), ((8, 6), (12, 0)));
    }
}
