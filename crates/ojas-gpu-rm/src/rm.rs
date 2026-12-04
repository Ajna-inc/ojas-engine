//! The Resource Manager client: ioctls on `/dev/nvidiactl` and `/dev/nvidia<minor>`. Every
//! object hangs off one root client, which is freed on drop (and by the kernel when the file
//! closes, should the process die first).

use crate::sys::*;
use anyhow::{bail, ensure, Context, Result};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;

/// `_IOWR('F', nr, size)`.
fn request(nr: u8, size: usize) -> u64 {
    (3u64 << 30) | ((size as u64) << 16) | ((NV_IOCTL_MAGIC as u64) << 8) | nr as u64
}

pub(crate) fn ioctl<T>(file: &File, nr: u8, arg: &mut T) -> Result<()> {
    let size = std::mem::size_of::<T>();
    ensure!(size < 1 << 14, "ioctl {nr:#x}: {size} bytes do not fit the request code");
    // SAFETY: `arg` is a live, exclusively borrowed C layout of exactly the encoded size.
    let r = unsafe { libc::ioctl(file.as_raw_fd(), request(nr, size) as _, arg as *mut T) };
    if r != 0 {
        bail!("ioctl {nr:#x}: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

pub fn open(path: &str) -> Result<File> {
    OpenOptions::new().read(true).write(true).open(path).with_context(|| format!("open {path}"))
}

pub fn c_str(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

pub struct Client {
    ctl: File,
    handle: u32,
}

impl Client {
    /// Open the control device, refuse a driver this crate has no layouts for, and allocate
    /// the root client.
    pub fn new() -> Result<Self> {
        let ctl = open("/dev/nvidiactl")?;
        let mut v = ApiVersion { cmd: NV_RM_API_VERSION_CMD_QUERY, reply: 0, version: [0; 64] };
        ioctl(&ctl, NV_ESC_CHECK_VERSION_STR, &mut v)?;
        let version = c_str(&v.version);
        // `OJAS_GPU_RM_DRIVER=<version>` accepts one other version on the caller's word: the
        // ioctl layouts are not checked against it.
        let accepted = std::env::var("OJAS_GPU_RM_DRIVER").is_ok_and(|v| v == version);
        ensure!(
            accepted || DRIVER_VERSIONS.contains(&version.as_str()),
            "driver {version} is not supported (layouts are for {DRIVER_VERSIONS:?})"
        );
        let mut a = RmAlloc { root: 0, parent: 0, object: 0, class: NV01_ROOT_CLIENT, params: 0, params_size: 0, status: 0 };
        ioctl(&ctl, NV_ESC_RM_ALLOC, &mut a)?;
        ensure!(a.status == 0, "root client: RM status {:#x}", a.status);
        Ok(Client { ctl, handle: a.object })
    }

    pub fn handle(&self) -> u32 { self.handle }

    pub(crate) fn ctl(&self) -> &File { &self.ctl }

    pub fn cards(&self) -> Result<Vec<CardInfo>> {
        let mut cards = [CardInfo::default(); MAX_DEVICES];
        ioctl(&self.ctl, NV_ESC_CARD_INFO, &mut cards)?;
        Ok(cards.into_iter().filter(|c| c.valid != 0).collect())
    }

    /// Open a GPU's device file and tie it to this client's control file.
    pub fn open_gpu(&self, minor: u32) -> Result<File> {
        let dev = open(&format!("/dev/nvidia{minor}"))?;
        let mut r = RegisterFd { ctl_fd: self.ctl.as_raw_fd() };
        ioctl(&dev, NV_ESC_REGISTER_FD, &mut r)?;
        Ok(dev)
    }

    /// Allocate an object of `class` under `parent`; the handle RM chose.
    pub fn alloc<T>(&self, parent: u32, class: u32, params: &mut T) -> Result<u32> {
        let mut a = RmAlloc {
            root: self.handle,
            parent,
            object: 0,
            class,
            params: params as *mut T as u64,
            params_size: std::mem::size_of::<T>() as u32,
            status: 0,
        };
        ioctl(&self.ctl, NV_ESC_RM_ALLOC, &mut a)?;
        ensure!(a.status == 0, "alloc class {class:#x}: RM status {:#x}", a.status);
        Ok(a.object)
    }

    /// Allocate an object of a class that takes no parameters.
    pub fn alloc_bare(&self, parent: u32, class: u32) -> Result<u32> {
        let mut a = RmAlloc { root: self.handle, parent, object: 0, class, params: 0, params_size: 0, status: 0 };
        ioctl(&self.ctl, NV_ESC_RM_ALLOC, &mut a)?;
        ensure!(a.status == 0, "alloc class {class:#x}: RM status {:#x}", a.status);
        Ok(a.object)
    }

    /// Free an object and everything under it.
    pub fn free(&self, parent: u32, object: u32) -> Result<()> {
        let mut f = RmFree { root: self.handle, parent, object, status: 0 };
        ioctl(&self.ctl, NV_ESC_RM_FREE, &mut f)?;
        ensure!(f.status == 0, "free object {object:#x}: RM status {:#x}", f.status);
        Ok(())
    }

    pub fn control<T>(&self, object: u32, cmd: u32, params: &mut T) -> Result<()> {
        let mut c = RmControl {
            client: self.handle,
            object,
            cmd,
            flags: 0,
            params: params as *mut T as u64,
            params_size: std::mem::size_of::<T>() as u32,
            status: 0,
        };
        ioctl(&self.ctl, NV_ESC_RM_CONTROL, &mut c)?;
        ensure!(c.status == 0, "control {cmd:#x}: RM status {:#x}", c.status);
        Ok(())
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let mut f = RmFree { root: self.handle, parent: 0, object: self.handle, status: 0 };
        if let Err(e) = ioctl(&self.ctl, NV_ESC_RM_FREE, &mut f) {
            eprintln!("ojas-gpu-rm: freeing the client: {e}");
        } else if f.status != 0 {
            eprintln!("ojas-gpu-rm: freeing the client: RM status {:#x}", f.status);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn request_codes() {
        // NV_ESC_RM_ALLOC with NVOS21_PARAMETERS
        assert_eq!(super::request(0x2b, 32), 0xc020_462b);
    }
}
