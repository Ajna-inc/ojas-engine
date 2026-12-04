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
    layouts: Layouts,
}

/// What differs between the driver releases this crate talks to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layouts {
    /// The GPU's name as 132 bytes (580) or as 68 (595).
    pub(crate) long_name: bool,
    /// Graphics facts asked through the fixed list (580) or through a pointer to one.
    pub(crate) gr_info_v2: bool,
}

/// The layouts of release `version`: `None` for one this crate does not know. `accepted` is a
/// release the caller vouches for, taken to be laid out as its branch suggests.
fn layouts(version: &str, accepted: Option<&str>) -> Option<Layouts> {
    if !DRIVER_VERSIONS.contains(&version) && accepted != Some(version) {
        return None;
    }
    let newer = version.split('.').next().and_then(|m| m.parse::<u32>().ok()).is_some_and(|m| m >= 595);
    Some(Layouts { long_name: !newer, gr_info_v2: !newer })
}

/// One graphics card's place on the bus, written as `nvidia-smi --query-gpu=pci.bus_id` writes
/// it: `00000000:3B:00.0`.
fn pci_bus_id(text: &str) -> Option<(u32, u8, u8)> {
    let mut parts = text.trim().split(':');
    let (domain, bus, rest) = (parts.next()?, parts.next()?, parts.next()?);
    let slot = rest.split('.').next()?;
    if parts.next().is_some() {
        return None;
    }
    Some((u32::from_str_radix(domain, 16).ok()?, u8::from_str_radix(bus, 16).ok()?, u8::from_str_radix(slot, 16).ok()?))
}

/// Of the cards RM lists, those this process may use. `OJAS_GPU_PCI` names one by its bus id.
/// Without it every card is taken, except in a container that shows several: some of those may
/// be other people's, so none is opened until one is named.
fn allowed_cards(cards: Vec<CardInfo>, wanted: Option<&str>, container: bool) -> Result<Vec<CardInfo>> {
    let places = || cards.iter().map(|c| { let (domain, bus, slot) = (c.pci.domain, c.pci.bus, c.pci.slot); format!("{domain:08x}:{bus:02x}:{slot:02x}.0") }).collect::<Vec<_>>().join(", ");
    match wanted {
        Some(text) => {
            let want = pci_bus_id(text).with_context(|| format!("OJAS_GPU_PCI is a bus id such as 00000000:3B:00.0, not '{text}'"))?;
            let found: Vec<CardInfo> = cards.iter().copied().filter(|c| (c.pci.domain, c.pci.bus, c.pci.slot) == want).collect();
            ensure!(found.len() == 1, "no card at {text}; RM lists {}", places());
            Ok(found)
        }
        None => {
            ensure!(!container || cards.len() <= 1, "RM lists several cards in a container ({}); name yours with OJAS_GPU_PCI", places());
            Ok(cards)
        }
    }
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
        let accepted = std::env::var("OJAS_GPU_RM_DRIVER").ok();
        let layouts = layouts(&version, accepted.as_deref()).with_context(|| format!("driver {version} is not supported (layouts are for {DRIVER_VERSIONS:?})"))?;
        let mut a = RmAlloc { root: 0, parent: 0, object: 0, class: NV01_ROOT_CLIENT, params: 0, params_size: 0, status: 0 };
        ioctl(&ctl, NV_ESC_RM_ALLOC, &mut a)?;
        ensure!(a.status == 0, "root client: RM status {:#x}", a.status);
        Ok(Client { ctl, handle: a.object, layouts })
    }

    pub fn handle(&self) -> u32 { self.handle }

    pub(crate) fn ctl(&self) -> &File { &self.ctl }

    /// The cards this process may use (see `OJAS_GPU_PCI`); asking opens none of them.
    pub fn cards(&self) -> Result<Vec<CardInfo>> {
        let mut cards = [CardInfo::default(); MAX_DEVICES];
        ioctl(&self.ctl, NV_ESC_CARD_INFO, &mut cards)?;
        let listed = cards.into_iter().filter(|c| c.valid != 0).collect();
        let container = ["/.dockerenv", "/run/.containerenv"].iter().any(|p| std::path::Path::new(p).exists());
        allowed_cards(listed, std::env::var("OJAS_GPU_PCI").ok().as_deref(), container)
    }

    /// The values of the graphics engine's facts `indices` (`GR_INFO_*`) on a subdevice.
    pub(crate) fn gr_info(&self, subdevice: u32, indices: &[u32]) -> Result<Vec<u32>> {
        let mut gr = GrInfo { len: indices.len() as u32, list: [Info::default(); 0x3a], route: GrRoute::default() };
        ensure!(indices.len() <= gr.list.len(), "too many facts asked at once");
        for (slot, &index) in gr.list.iter_mut().zip(indices) { slot.index = index; }
        if self.layouts.gr_info_v2 {
            self.control(subdevice, GR_GET_INFO_V2, &mut gr)?;
        } else {
            let mut by_pointer = GrInfoList { len: gr.len, list: gr.list.as_mut_ptr() as u64, route: GrRoute::default() };
            self.control(subdevice, GR_GET_INFO, &mut by_pointer)?;
        }
        // read through a volatile so that what RM wrote behind the pointer is seen
        // SAFETY: a live, initialised array.
        let list = unsafe { std::ptr::read_volatile(&gr.list) };
        Ok(list[..indices.len()].iter().map(|i| i.data).collect())
    }

    /// The GPU's name.
    pub(crate) fn gpu_name(&self, subdevice: u32) -> Result<String> {
        if self.layouts.long_name {
            let mut name = NameString { flags: 0, name: [0; 128] };
            self.control(subdevice, GPU_GET_NAME_STRING, &mut name)?;
            Ok(c_str(&name.name[..64]))
        } else {
            let mut name = NameStringAscii { flags: 0, name: [0; 64] };
            self.control(subdevice, GPU_GET_NAME_STRING, &mut name)?;
            Ok(c_str(&name.name))
        }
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
    use super::*;

    #[test]
    fn releases() {
        let old = Layouts { long_name: true, gr_info_v2: true };
        let new = Layouts { long_name: false, gr_info_v2: false };
        assert_eq!((layouts("580.196.07", None), layouts("595.104.02", None)), (Some(old), Some(new)));
        assert_eq!((layouts("595.80", None), layouts("595.80", Some("595.80"))), (None, Some(new)));
        assert_eq!(layouts("580.95.05", Some("580.95.05")), Some(old));
    }

    #[test]
    fn choosing_a_card() {
        assert_eq!(pci_bus_id("00000000:3B:00.0\n"), Some((0, 0x3b, 0)));
        assert_eq!((pci_bus_id("3b:00.0"), pci_bus_id("x")), (None, None));
        let card = |bus| CardInfo { valid: 1, pci: PciInfo { bus, ..Default::default() }, ..Default::default() };
        let two = vec![card(1), card(0x3b)];
        let buses = |c: Result<Vec<CardInfo>>| c.map(|c| c.iter().map(|c| c.pci.bus).collect::<Vec<_>>()).ok();
        assert_eq!(buses(allowed_cards(two.clone(), None, false)), Some(vec![1, 0x3b]));
        assert_eq!(buses(allowed_cards(two.clone(), None, true)), None);
        assert_eq!(buses(allowed_cards(two.clone(), Some("00000000:3B:00.0"), true)), Some(vec![0x3b]));
        assert_eq!(buses(allowed_cards(two, Some("00000000:3C:00.0"), true)), None);
        assert_eq!(buses(allowed_cards(vec![card(7)], None, true)), Some(vec![7]));
    }

    #[test]
    fn request_codes() {
        // NV_ESC_RM_ALLOC with NVOS21_PARAMETERS
        assert_eq!(super::request(0x2b, 32), 0xc020_462b);
    }
}
