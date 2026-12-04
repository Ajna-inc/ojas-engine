//! The device Inkling runs on: libcuda, or with `OJAS_CUDA_DRIVER=own` Ojas's own driver
//! (Linux, sm_86). Only what Inkling uses.

use crate::{CuBuf, CudaGpu, KernelProfile, PinnedBuf};
use anyhow::{anyhow, bail, Context, Result};
use ojas_core::KernelRuntime;

pub enum InkGpu {
    Cuda(CudaGpu),
    #[cfg(target_os = "linux")]
    Own(crate::own::OwnGpu),
}

pub enum InkBuf {
    Cuda(CuBuf),
    #[cfg(target_os = "linux")]
    Own(crate::own::OwnBuf),
}

pub enum InkRecorded {
    Cuda(crate::Recorded),
    #[cfg(target_os = "linux")]
    Own(crate::own::OwnRecorded),
}

/// Pinned host memory of either driver.
pub enum InkHost {
    Cuda(PinnedBuf),
    #[cfg(target_os = "linux")]
    Own(crate::own::OwnHost),
}

impl InkHost {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            InkHost::Cuda(b) => b.as_slice(),
            #[cfg(target_os = "linux")]
            InkHost::Own(b) => b.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            InkHost::Cuda(b) => b.as_mut_slice(),
            #[cfg(target_os = "linux")]
            InkHost::Own(b) => b.as_mut_slice(),
        }
    }
}

/// A buffer of the other driver than the one asked.
fn mixed() -> anyhow::Error { anyhow!("a buffer of another driver") }

impl InkBuf {
    pub fn len(&self) -> usize {
        match self {
            InkBuf::Cuda(b) => b.bytes.len(),
            #[cfg(target_os = "linux")]
            InkBuf::Own(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn cuda(&self) -> Result<&CuBuf> {
        match self {
            InkBuf::Cuda(b) => Ok(b),
            #[cfg(target_os = "linux")]
            InkBuf::Own(_) => Err(mixed()),
        }
    }

    #[cfg(target_os = "linux")]
    fn own(&self) -> Result<&crate::own::OwnBuf> {
        match self {
            InkBuf::Own(b) => Ok(b),
            InkBuf::Cuda(_) => Err(mixed()),
        }
    }
}

impl InkGpu {
    pub fn from_env(index: usize) -> Result<InkGpu> {
        match std::env::var("OJAS_CUDA_DRIVER").as_deref() {
            Err(_) | Ok("cuda") => Ok(InkGpu::Cuda(CudaGpu::new(index)?)),
            #[cfg(target_os = "linux")]
            Ok("own") => Ok(InkGpu::Own(crate::own::OwnGpu::new(index)?)),
            Ok(other) => bail!("OJAS_CUDA_DRIVER={other}: cuda, or own on Linux"),
        }
    }

    /// The libcuda device, for what the own driver does not do yet.
    pub fn cuda(&self) -> Result<&CudaGpu> {
        match self {
            InkGpu::Cuda(g) => Ok(g),
            #[cfg(target_os = "linux")]
            InkGpu::Own(_) => bail!("this needs libcuda; the own driver does not do it yet"),
        }
    }

    pub fn ensure_family(&mut self, family: &str) -> Result<()> {
        match self {
            InkGpu::Cuda(g) => g.ensure_family(family),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => g.ensure_family(family),
        }
    }

    pub fn alloc_bytes(&self, len: usize) -> Result<InkBuf> {
        Ok(match self {
            InkGpu::Cuda(g) => InkBuf::Cuda(g.alloc_bytes(len)?),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => InkBuf::Own(g.alloc_bytes(len)?),
        })
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<InkBuf> {
        Ok(match self {
            InkGpu::Cuda(g) => InkBuf::Cuda(g.upload_bytes(data)?),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => InkBuf::Own(g.upload_bytes(data)?),
        })
    }

    pub fn write_bytes(&self, buf: &mut InkBuf, off: usize, data: &[u8]) -> Result<()> {
        match self {
            InkGpu::Cuda(g) => match buf {
                InkBuf::Cuda(b) => g.write_bytes(b, off, data),
                #[cfg(target_os = "linux")]
                InkBuf::Own(_) => Err(mixed()),
            },
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => g.write_bytes(buf.own()?, off, data),
        }
    }

    pub fn zero_bytes(&self, buf: &InkBuf, off: usize, len: usize) -> Result<()> {
        match self {
            InkGpu::Cuda(g) => g.zero_bytes(buf.cuda()?, off, len),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => g.zero_bytes(buf.own()?, off, len),
        }
    }

    pub fn read_bytes(&self, buf: &InkBuf, off: usize, out: &mut [u8]) -> Result<()> {
        match self {
            InkGpu::Cuda(g) => g.read_bytes(buf.cuda()?, off, out),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => g.read_bytes(buf.own()?, off, out),
        }
    }

    pub fn alloc_host_pinned(&self, len: usize) -> Result<InkHost> {
        Ok(match self {
            InkGpu::Cuda(g) => InkHost::Cuda(g.alloc_host_pinned(len)?),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => InkHost::Own(g.alloc_host(len)?),
        })
    }

    /// The address kernels reach `buf` at.
    pub fn host_device_ptr(&self, buf: &InkHost) -> Result<u64> {
        match (self, buf) {
            (InkGpu::Cuda(g), InkHost::Cuda(b)) => g.host_device_ptr(b),
            #[cfg(target_os = "linux")]
            (InkGpu::Own(_), InkHost::Own(b)) => Ok(b.device_address()),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    pub fn copy_h2d(&self, dst: &InkBuf, dst_off: usize, src: &InkHost, src_off: usize, len: usize) -> Result<()> {
        match (self, src) {
            (InkGpu::Cuda(g), InkHost::Cuda(s)) => g.copy_h2d(dst.cuda()?, dst_off, s, src_off, len),
            #[cfg(target_os = "linux")]
            (InkGpu::Own(g), InkHost::Own(s)) => g.copy_h2d(dst.own()?, dst_off, s, src_off, len),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    pub fn copy_d2h(&self, dst: &mut InkHost, dst_off: usize, src: &InkBuf, src_off: usize, len: usize) -> Result<()> {
        match (self, dst) {
            (InkGpu::Cuda(g), InkHost::Cuda(d)) => g.copy_d2h(d, dst_off, src.cuda()?, src_off, len),
            #[cfg(target_os = "linux")]
            (InkGpu::Own(g), InkHost::Own(d)) => g.copy_d2h(d, dst_off, src.own()?, src_off, len),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }

    pub fn sync(&self) -> Result<()> {
        match self {
            InkGpu::Cuda(g) => g.sync(),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => g.flush(),
        }
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        match self {
            InkGpu::Cuda(g) => g.mem_info(),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => g.mem_info(),
        }
    }

    pub fn dispatch_profiled(&self, profile: &KernelProfile, name: &str, bufs: &[(&InkBuf, u64)], consts: &[u32],
                             grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        match self {
            InkGpu::Cuda(g) => {
                let bufs = bufs.iter().map(|&(b, off)| Ok((b.cuda()?, off))).collect::<Result<Vec<_>>>()?;
                g.dispatch_profiled(profile, name, &bufs, consts, grid, block)
            }
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => {
                let bufs = bufs.iter().map(|&(b, off)| Ok((b.own()?, off))).collect::<Result<Vec<_>>>()?;
                g.dispatch(name, &bufs, consts, grid, block)
            }
        }
    }

    pub fn report(&self, profile: &KernelProfile, what: &str) {
        // the own driver does not time launches yet
        if let InkGpu::Cuda(g) = self {
            profile.report(g, what);
        }
    }

    /// Record the launches `f` makes, to run them as a whole.
    pub fn capture(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<InkRecorded> {
        match self {
            InkGpu::Cuda(g) => Ok(InkRecorded::Cuda(g.capture(&mut |_| f())?.context("CUDA graph capture produced no graph")?)),
            #[cfg(target_os = "linux")]
            InkGpu::Own(g) => Ok(InkRecorded::Own(g.capture(f)?)),
        }
    }

    pub fn replay(&self, recorded: &InkRecorded) -> Result<()> {
        match (self, recorded) {
            (InkGpu::Cuda(g), InkRecorded::Cuda(r)) => g.replay(r),
            #[cfg(target_os = "linux")]
            (InkGpu::Own(g), InkRecorded::Own(r)) => g.replay(r),
            #[cfg(target_os = "linux")]
            _ => Err(mixed()),
        }
    }
}
