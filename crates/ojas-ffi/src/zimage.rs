//! The Z-Image transformer through the C interface: one thread per open model owns its device
//! state, weights and all, until the handle is closed.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, ensure, Result};
use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::zimage::ZImage;
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;

use super::{copy, guard};

type Job = Box<dyn FnOnce(&LtxGpu, &ZImage) + Send>;

pub struct OjasZImage {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
}

impl OjasZImage {
    fn open(path: String, device: usize) -> Result<OjasZImage> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas-zimage".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            {
                let loaded = LtxGpu::new(&mut gpu).and_then(|g| {
                    let mut file = Gguf::open_safetensors(&path, "")?;
                    g.load_zimage(&mut file).map(|model| (g, model))
                });
                match loaded {
                    Ok((g, model)) => {
                        let _ = ready.send(Ok(()));
                        for job in inbox {
                            job(&g, &model);
                        }
                    }
                    Err(e) => drop(ready.send(Err(e))),
                }
            }
            // the model is gone: give its memory back; there is nothing to report to
            let _ = gpu.release_pool_memory();
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasZImage { jobs: Some(jobs), worker: Some(worker) })
    }

    fn call(&self, f: impl FnOnce(&LtxGpu, &ZImage) -> Result<Vec<f32>> + Send + 'static) -> Result<Vec<f32>> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |g, m| {
            let out = catch_unwind(AssertUnwindSafe(|| f(g, m))).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
            let _ = answer.send(out);
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
    }
}

impl Drop for OjasZImage {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_zimage_open(path: *const c_char, device: c_int) -> *mut OjasZImage {
    guard(std::ptr::null_mut(), || {
        ensure!(!path.is_null() && device >= 0, "open needs a path and a device");
        let path = CStr::from_ptr(path).to_str()?.to_string();
        Ok(Box::into_raw(Box::new(OjasZImage::open(path, device as usize)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_zimage_close(p: *mut OjasZImage) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// The velocity of a latent `[16][height][width]` at noise level `sigma`, written to `out`.
///
/// # Safety
/// `p` is an open handle, `latent` and `out` hold `16 * height * width` values and `context`
/// holds `context_len`.
#[no_mangle]
pub unsafe extern "C" fn ojas_zimage_step(p: *mut OjasZImage, latent: *const f32, height: usize, width: usize, sigma: f32, context: *const f32, context_len: usize, out: *mut f32) -> c_int {
    guard(-1, || {
        let h = p.as_ref().ok_or_else(|| anyhow!("no model"))?;
        ensure!(!out.is_null(), "a null output");
        let len = height.checked_mul(width).and_then(|n| n.checked_mul(16)).ok_or_else(|| anyhow!("a latent of that size"))?;
        let (latent, context) = (copy(latent, len)?, copy(context, context_len)?);
        let v = h.call(move |g, m| g.zimage_step(m, &latent, height, width, sigma, &context))?;
        ensure!(v.len() == len, "the step returned another shape");
        std::slice::from_raw_parts_mut(out, len).copy_from_slice(&v);
        Ok(0)
    })
}
