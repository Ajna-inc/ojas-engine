//! The autoencoders through the C interface: one thread per open file owns its device state.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, ensure, Result};
use ojas_cuda::vae::CudaVae;
use ojas_cuda::CudaGpu;
use ojas_diffusion::vae::{Planar, Shape, Vae};

use super::{copy, guard};

type Loaded<'a> = Vae<CudaVae<'a>>;
type Job = Box<dyn for<'a> FnOnce(&CudaVae<'a>, &Loaded<'a>) + Send>;

/// Latent channels, pixels per latent pixel, frames per latent frame, colour channels.
#[derive(Clone, Copy)]
struct Info {
    z: usize,
    scale: usize,
    time_scale: usize,
    colours: usize,
}

pub struct OjasVae {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    info: Info,
}

impl OjasVae {
    fn open(path: String, device: usize, encoder: bool) -> Result<OjasVae> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<Info>>();
        let worker = std::thread::Builder::new().name("ojas-vae".into()).spawn(move || {
            let clock = std::time::Instant::now();
            let timed = std::env::var_os("OJAS_TIMINGS").is_some();
            let mut gpu = match CudaGpu::new(device) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            let context = clock.elapsed();
            let opened = CudaVae::new(&mut gpu).and_then(|mut b| {
                let kernels = clock.elapsed();
                Vae::load(&b, &path, true, encoder).map(|v| {
                    // a video autoencoder's clips are many frames of convolutions: half the time
                    if v.time_scale > 1 && !encoder {
                        b.prefer_half_sums();
                    }
                    if timed {
                        eprintln!("ojas vae open: card context {context:.2?}, kernels {:.2?}, weights {:.2?}", kernels - context, clock.elapsed() - kernels);
                    }
                    (b, v)
                })
            });
            match opened {
                Ok((b, v)) => {
                    let _ = ready.send(Ok(Info { z: v.z, scale: v.scale, time_scale: v.time_scale, colours: v.colours }));
                    for job in inbox {
                        job(&b, &v);
                    }
                    drop(v);
                    // nothing to report to: the handle is being closed
                    let _ = b.gpu().release_pool_memory();
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        })?;
        let info = opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasVae { jobs: Some(jobs), worker: Some(worker), info })
    }

    fn call(&self, f: impl for<'a> FnOnce(&CudaVae<'a>, &Loaded<'a>) -> Result<Vec<f32>> + Send + 'static) -> Result<Vec<f32>> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |b, v| {
            // kept between the chunks of one run, given back after it: the caller's other
            // models need the memory
            let run = || b.gpu().keep_pool_memory().and_then(|()| f(b, v));
            let out = catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
            let out = out.and_then(|x| b.gpu().release_pool_memory().map(|()| x));
            let _ = answer.send(out);
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
    }
}

impl Drop for OjasVae {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// # Safety
/// `p` is null or came from [`ojas_vae_open`] and was not closed.
unsafe fn handle<'a>(p: *mut OjasVae) -> Result<&'a OjasVae> {
    p.as_ref().ok_or_else(|| anyhow!("no autoencoder"))
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_vae_open(path: *const c_char, device: c_int, encoder: c_int) -> *mut OjasVae {
    guard(std::ptr::null_mut(), || {
        ensure!(!path.is_null() && device >= 0, "open needs a path and a device");
        let path = CStr::from_ptr(path).to_str()?.to_string();
        Ok(Box::into_raw(Box::new(OjasVae::open(path, device as usize, encoder != 0)?)))
    })
}

/// Also frees the device memory the autoencoder's runs have kept.
///
/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_vae_close(p: *mut OjasVae) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// # Safety
/// `p` is an open handle and the outputs are writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_vae_info(p: *mut OjasVae, channels: *mut usize, scale: *mut usize, time_scale: *mut usize, colours: *mut usize) -> c_int {
    guard(-1, || {
        let i = handle(p)?.info;
        ensure!(!channels.is_null() && !scale.is_null() && !time_scale.is_null() && !colours.is_null(), "a null output");
        (*channels, *scale, *time_scale, *colours) = (i.z, i.scale, i.time_scale, i.colours);
        Ok(0)
    })
}

/// A latent `[channels][frames][height][width]`, already in the autoencoder's terms (after the
/// model's latent format), to pixels `[colours][1 + time_scale (frames - 1)][height scale]
/// [width scale]`, -1..1 and not clamped.
///
/// # Safety
/// `p` is an open handle, `latent` holds what the shape says and `out` holds `out_len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_vae_decode(p: *mut OjasVae, latent: *const f32, frames: usize, height: usize, width: usize, out: *mut f32, out_len: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        let i = h.info;
        ensure!(frames > 0 && height > 0 && width > 0 && !out.is_null(), "an empty latent or no output");
        let want = i.colours * (1 + i.time_scale * (frames - 1)) * height * i.scale * width * i.scale;
        ensure!(out_len == want, "the pixels are {want} values, the output {out_len}");
        let clock = std::time::Instant::now();
        let shape = Shape::new(frames, height, width, i.z);
        let z = Planar::new(copy(latent, shape.len())?, shape)?;
        let px = h.call(move |b, v| Ok(v.decode(b, &z)?.data))?;
        let made = clock.elapsed();
        ensure!(px.len() == out_len, "decoded {} values", px.len());
        std::slice::from_raw_parts_mut(out, out_len).copy_from_slice(&px);
        if std::env::var_os("OJAS_TIMINGS").is_some() {
            eprintln!("ojas vae decode: call {made:.2?}, with the copy out {:.2?}", clock.elapsed());
        }
        Ok(0)
    })
}

/// Pixels `[colours][frames][height][width]` in -1..1 to a latent `[channels][1 + (frames - 1)
/// / time_scale][height / scale][width / scale]` in the autoencoder's terms. `noise` samples
/// the distribution of `ae` and FLUX.2 (as many values as the encoder's mean has, which for
/// FLUX.2 is the latent before folding: the same count as `out`); null takes the mean.
///
/// # Safety
/// `p` is a handle opened with its encoder, the arrays hold what their lengths say.
#[no_mangle]
pub unsafe extern "C" fn ojas_vae_encode(p: *mut OjasVae, pixels: *const f32, frames: usize, height: usize, width: usize, noise: *const f32, out: *mut f32, out_len: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        let i = h.info;
        ensure!(frames > 0 && height >= i.scale && width >= i.scale && !out.is_null(), "an empty picture or no output");
        let want = i.z * (1 + (frames - 1) / i.time_scale) * (height / i.scale) * (width / i.scale);
        ensure!(out_len == want, "the latent is {want} values, the output {out_len}");
        let shape = Shape::new(frames, height, width, i.colours);
        let x = Planar::new(copy(pixels, shape.len())?, shape)?;
        let noise = if noise.is_null() { None } else { Some(copy(noise, out_len)?) };
        let z = h.call(move |b, v| {
            let moments = v.encode(b, &x)?;
            Ok(v.latent_of(&moments, noise.as_deref())?.data)
        })?;
        ensure!(z.len() == out_len, "encoded {} values", z.len());
        std::slice::from_raw_parts_mut(out, out_len).copy_from_slice(&z);
        Ok(0)
    })
}
