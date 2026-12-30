//! Device memory whose addresses are there from the start and whose pages come when they are
//! needed: the keys of a sequence grow, and a buffer for the longest one each slot may hold is
//! mostly empty. A kernel sees an ordinary buffer. It must not touch a page that is not mapped.
//!
//! Only libcuda has this here. [`CudaGpu::reserve`] answers `None` where it does not work, and the
//! caller allocates the buffer whole.

use crate::device::{CuBuf, CudaGpu};
use anyhow::{anyhow, Result};
use cudarc::driver::{sys, CudaSlice, CudaStream};
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

/// Bytes of a page.
pub(crate) const PAGE: usize = 2 << 20;

/// A page of device memory, mapped or not. Its owner releases it.
pub(crate) type Page = sys::CUmemGenericAllocationHandle;

/// A range of addresses, and the page behind each part of it that has one.
pub(crate) struct Reserved {
    slice: ManuallyDrop<CudaSlice<u8>>,
    base: u64,
    pages: Mutex<Vec<Option<Page>>>,
    stream: Arc<CudaStream>,
    device: i32,
}

fn ok(r: sys::CUresult, what: &str) -> Result<()> { r.result().map_err(|e| anyhow!("{what}: {e:?}")) }

fn place(device: i32) -> sys::CUmemLocation { sys::CUmemLocation { type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, id: device } }

/// A page of `device`'s memory, cleared by whoever maps it first.
fn create(device: i32) -> Result<Page> {
    let mut page: Page = 0;
    unsafe {
        let mut prop: sys::CUmemAllocationProp = std::mem::zeroed();
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = place(device);
        let mut least = 0usize;
        ok(sys::cuMemGetAllocationGranularity(&mut least, &prop, sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM), "page size")?;
        if least == 0 || PAGE % least != 0 { return Err(anyhow!("pages of {least} bytes")); }
        ok(sys::cuMemCreate(&mut page, PAGE, &prop, 0), "a page of memory")?;
    }
    Ok(page)
}

impl Reserved {
    pub(crate) fn slice(&self) -> &CudaSlice<u8> { &self.slice }
    pub(crate) fn slice_mut(&mut self) -> &mut CudaSlice<u8> { &mut self.slice }
    pub(crate) fn has(&self, i: usize) -> bool { self.pages.lock().unwrap()[i].is_some() }

    /// Put `page` behind part `i`, zeroed if it is `new`.
    pub(crate) fn map(&self, i: usize, page: Page, new: bool) -> Result<()> {
        let mut pages = self.pages.lock().unwrap();
        assert!(pages[i].is_none(), "part {i} has a page");
        let at = self.base + (i * PAGE) as u64;
        unsafe {
            ok(sys::cuMemMap(at, PAGE, 0, page, 0), "mapping a page")?;
            let all = sys::CUmemAccessDesc { location: place(self.device), flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
            let done = ok(sys::cuMemSetAccess(at, PAGE, &all, 1), "access to a page")
                .and_then(|_| if new { ok(sys::cuMemsetD8Async(at, 0, PAGE, self.stream.cu_stream()), "clearing a page") } else { Ok(()) });
            if let Err(e) = done { let _ = sys::cuMemUnmap(at, PAGE); return Err(e); }
        }
        pages[i] = Some(page);
        Ok(())
    }

    /// Zero the bytes of `range`, all of which have pages.
    pub(crate) fn clear(&self, range: std::ops::Range<usize>) -> Result<()> {
        unsafe { ok(sys::cuMemsetD8Async(self.base + range.start as u64, 0, range.len(), self.stream.cu_stream()), "clearing pages") }
    }

    /// Take the page from part `i`. No launch that touches it may still run.
    pub(crate) fn unmap(&self, i: usize) -> Result<Option<Page>> {
        let mut pages = self.pages.lock().unwrap();
        let Some(page) = pages[i] else { return Ok(None) };
        unsafe { ok(sys::cuMemUnmap(self.base + (i * PAGE) as u64, PAGE), "unmapping a page")?; }
        pages[i] = None;
        Ok(Some(page))
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        let _ = self.stream.context().bind_to_thread();
        let _ = self.stream.synchronize();
        let n = self.pages.lock().map(|p| p.len()).unwrap_or(0);
        for i in 0..n { if let Ok(Some(page)) = self.unmap(i) { release(page); } }
        // the slice must not free addresses that no allocation made
        let base = unsafe { ManuallyDrop::take(&mut self.slice) }.leak();
        unsafe { let _ = sys::cuMemAddressFree(base, n * PAGE); }
    }
}

/// Give an unmapped page back to the card.
pub(crate) fn release(page: Page) { unsafe { let _ = sys::cuMemRelease(page); } }

impl CudaGpu {
    /// Addresses for `len` bytes and no memory, or `None` where pages cannot be mapped.
    pub(crate) fn reserve(&self, len: usize) -> Option<CuBuf> {
        let stream = self.libcuda_stream()?.clone();
        stream.context().bind_to_thread().ok()?;
        let (device, parts) = (stream.context().cu_device(), len.div_ceil(PAGE));
        let mut base = 0u64;
        unsafe {
            ok(sys::cuMemAddressReserve(&mut base, parts * PAGE, PAGE, 0, 0), "addresses").ok()?;
            let slice = ManuallyDrop::new(stream.upgrade_device_ptr::<u8>(base, len));
            let r = Reserved { slice, base, pages: Mutex::new(vec![None; parts]), stream, device };
            // whether it works is known once it has: `r` gives everything back if not
            let page = create(device).ok()?;
            let worked = r.map(0, page, true).is_ok() && r.stream.synchronize().is_ok() && matches!(r.unmap(0), Ok(Some(_)));
            if !r.has(0) { release(page); }
            worked.then(|| CuBuf::reserved(r))
        }
    }

    /// A page of the card's memory, if it has one left.
    pub(crate) fn new_page(&self) -> Option<Page> {
        let stream = self.libcuda_stream()?;
        stream.context().bind_to_thread().ok()?;
        create(stream.context().cu_device()).ok()
    }
}
