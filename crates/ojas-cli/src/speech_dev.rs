//! The devices the speech models run on. The language models, the SNAC, Mimi and MioCodec decoders each come in a
//! card form (built with the `cuda` feature) and a host form; the runners in `tts_llm`, `tts_mio` and `tts_rumik`
//! hold them as the traits below, so one program path serves both.

use crate::flags::RunOpts;
use anyhow::{bail, Result};
use ojas_cpu::miocodec::{GnMode, Norm};
use ojas_cpu::tts_lm::{AudioLm, Quant};
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dev {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
}

impl Dev {
    /// The device `--tts-device` names; unnamed, the card when the program has the card path and a card answers.
    pub(crate) fn of(opts: &RunOpts) -> Result<Dev> {
        let named = opts.tts_device.as_deref().or(match opts.device {
            crate::backend::Device::Cpu => Some("cpu"),
            crate::backend::Device::Cuda => Some("cuda"),
            _ => None,
        });
        match named {
            Some("cpu") => Ok(Dev::Cpu),
            #[cfg(feature = "cuda")]
            Some("cuda") => Ok(Dev::Cuda),
            #[cfg(not(feature = "cuda"))]
            Some("cuda") => bail!("--tts-device cuda: this build has no card path"),
            Some(other) => bail!("--tts-device {other}: cpu or cuda"),
            None => {
                #[cfg(feature = "cuda")]
                if ojas_cuda::CudaGpu::new(0).is_ok() {
                    return Ok(Dev::Cuda);
                }
                Ok(Dev::Cpu)
            }
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Dev::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            Dev::Cuda => "cuda",
        }
    }
}

/// The SNAC decoder: three code levels to samples; `first_frame` keys the seeded noise so pieces of one utterance agree.
pub(crate) trait SnacDev {
    fn decode(&self, codes: &[Vec<i32>], seed: u64, first_frame: usize) -> Result<Vec<f32>>;
}

/// The Mimi decoder: a stream keeps the decoder's state between pieces.
pub(crate) trait MimiDev {
    fn stream(&self) -> Result<Box<dyn MimiStream + '_>>;
}

pub(crate) trait MimiStream {
    fn decode_chunk(&mut self, codes: &[Vec<i32>]) -> Result<Vec<f32>>;
}

/// The MioCodec decoder with a voice vector.
pub(crate) trait MioDev {
    fn set_voice(&mut self, voice: &[f32]) -> Result<()>;
    /// Forget the running statistics: the next piece decoded with `GnMode::Running` starts a new utterance.
    fn reset_running(&mut self) -> Result<()>;
    fn decode_with(&self, codes: &[u32], mode: GnMode) -> Result<Vec<f32>>;
}

impl SnacDev for ojas_cpu::snac::Snac {
    fn decode(&self, codes: &[Vec<i32>], seed: u64, first_frame: usize) -> Result<Vec<f32>> {
        ojas_cpu::snac::Snac::decode(self, codes, ojas_cpu::snac::Noise::Keyed(seed as u32, first_frame))
    }
}

impl MimiDev for ojas_cpu::mimi::Mimi {
    fn stream(&self) -> Result<Box<dyn MimiStream + '_>> {
        Ok(Box::new(HostMimiStream { mimi: self, state: self.new_state() }))
    }
}

struct HostMimiStream<'a> {
    mimi: &'a ojas_cpu::mimi::Mimi,
    state: ojas_cpu::mimi::MimiState,
}

impl MimiStream for HostMimiStream<'_> {
    fn decode_chunk(&mut self, codes: &[Vec<i32>]) -> Result<Vec<f32>> {
        self.mimi.decode_chunk(&mut self.state, codes)
    }
}

/// The host MioCodec with the voice it was given.
pub(crate) struct HostMio {
    pub(crate) codec: ojas_cpu::miocodec::MioCodec,
    pub(crate) voice: std::cell::RefCell<Vec<f32>>,
}

impl MioDev for HostMio {
    fn set_voice(&mut self, voice: &[f32]) -> Result<()> {
        *self.voice.borrow_mut() = voice.to_vec();
        Ok(())
    }
    fn reset_running(&mut self) -> Result<()> {
        Ok(())
    }
    /// The host has no running statistics: a piece of a stream takes the fixed ones, a whole utterance its own.
    fn decode_with(&self, codes: &[u32], mode: GnMode) -> Result<Vec<f32>> {
        let norm = if mode == GnMode::Own { Norm::Own } else { Norm::Fixed };
        Ok(self.codec.decode_stages(codes, &self.voice.borrow(), norm)?.0)
    }
}

#[cfg(feature = "cuda")]
impl SnacDev for ojas_cuda::snac::CudaSnac {
    fn decode(&self, codes: &[Vec<i32>], seed: u64, first_frame: usize) -> Result<Vec<f32>> {
        ojas_cuda::snac::CudaSnac::decode(self, codes, &ojas_cpu::snac::Noise::Seed(seed), first_frame)
    }
}

#[cfg(feature = "cuda")]
impl MimiDev for ojas_cuda::mimi::CudaMimi {
    fn stream(&self) -> Result<Box<dyn MimiStream + '_>> {
        Ok(Box::new(CudaMimiStream { mimi: self, state: self.new_state()? }))
    }
}

#[cfg(feature = "cuda")]
struct CudaMimiStream<'a> {
    mimi: &'a ojas_cuda::mimi::CudaMimi,
    state: ojas_cuda::mimi::CudaMimiState,
}

#[cfg(feature = "cuda")]
impl MimiStream for CudaMimiStream<'_> {
    fn decode_chunk(&mut self, codes: &[Vec<i32>]) -> Result<Vec<f32>> {
        self.mimi.decode_chunk(&mut self.state, codes)
    }
}

#[cfg(feature = "cuda")]
impl MioDev for ojas_cuda::miocodec::CudaMio {
    fn set_voice(&mut self, voice: &[f32]) -> Result<()> {
        ojas_cuda::miocodec::CudaMio::set_voice(self, voice)
    }
    fn reset_running(&mut self) -> Result<()> {
        ojas_cuda::miocodec::CudaMio::reset_running(self)
    }
    fn decode_with(&self, codes: &[u32], mode: GnMode) -> Result<Vec<f32>> {
        ojas_cuda::miocodec::CudaMio::decode_with(self, codes, mode)
    }
}

/// The quantisation `--tts-quant` names, or `default`.
pub(crate) fn quant_named(opts: &RunOpts, default: Quant) -> Result<Quant> {
    Ok(match opts.tts_quant.as_deref() {
        None => default,
        Some("bf16") => Quant::Bf16,
        Some("int8") => Quant::Int8,
        Some("int4") => Quant::Int4,
        Some("int4e") => Quant::Int4Edges,
        Some(q) => bail!("--tts-quant {q}: bf16, int8, int4 or int4e"),
    })
}

/// The language model on `dev`: `lo .. lo + rows` are the head's token ids. On the host a 16-bit request becomes the
/// 8-bit weights, which the host holds.
pub(crate) fn load_lm(dev: Dev, dir: &Path, quant: Quant, lo: usize, rows: usize, maxlen: usize, calibrated: Option<&Path>) -> Result<Box<dyn AudioLm>> {
    match dev {
        Dev::Cpu => {
            if calibrated.is_some() {
                bail!("--tts-weights holds weights for the card's four-bit layout");
            }
            Ok(Box::new(ojas_cpu::tts_lm::CpuTtsLm::new(dir, quant, lo, rows, maxlen)?))
        }
        #[cfg(feature = "cuda")]
        Dev::Cuda => Ok(Box::new(ojas_cuda::tts_llm::TtsLlm::new_with(dir, quant, lo, rows, maxlen, calibrated)?)),
    }
}
