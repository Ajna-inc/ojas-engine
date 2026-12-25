//! The RRDB upscalers (ESRGAN, Real-ESRGAN, UltraSharp ...) through the C interface: one thread per
//! open file owns its device state; a picture is cut into overlapping tiles so that device memory
//! stays bounded whatever the picture's size. A device of -1 runs the host reference.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, ensure, Result};
use ojas_cuda::esrgan::CudaEsr;
use ojas_cuda::CudaGpu;
use ojas_diffusion::esrgan::{crop, prepare, tiled, Config, Net};

use super::guard;

type Job = Box<dyn for<'a> FnOnce(&CudaEsr<'a>) + Send>;

enum Runner {
    Host(Net),
    Device { jobs: Option<mpsc::Sender<Job>>, worker: Option<JoinHandle<()>> },
}

pub struct OjasUpscaler {
    runner: Runner,
    cfg: Config,
    weight_bytes: u64,
}

/// One tile through the network, whatever its size: reflected to the unshuffle's multiple, run,
/// cropped.
fn one_tile(cfg: Config, h: usize, w: usize, px: &[f32], net: &mut dyn FnMut(&[f32], usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    let (x, ph, pw) = prepare(px, h, w, cfg.unshuffle)?;
    let (ih, iw) = (ph / cfg.unshuffle, pw / cfg.unshuffle);
    let y = net(&x.data, ih, iw)?;
    Ok(crop(&y, iw << cfg.ups, h * cfg.scale(), w * cfg.scale()))
}

impl OjasUpscaler {
    fn open(path: String, device: i64) -> Result<OjasUpscaler> {
        let net = Net::load(&path)?;
        let (cfg, weight_bytes) = (net.cfg, net.parameters() as u64 * 2);
        if device < 0 {
            return Ok(OjasUpscaler { runner: Runner::Host(net), cfg, weight_bytes });
        }
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas-upscale".into()).spawn(move || {
            let mut gpu = match CudaGpu::new(device as usize) {
                Ok(g) => g,
                Err(e) => return drop(ready.send(Err(e))),
            };
            match CudaEsr::new(&mut gpu, &net) {
                Ok(e) => {
                    drop(net);
                    let _ = ready.send(Ok(()));
                    for job in inbox {
                        job(&e);
                    }
                    let _ = e.gpu().release_pool_memory();
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasUpscaler { runner: Runner::Device { jobs: Some(jobs), worker: Some(worker) }, cfg, weight_bytes })
    }

    fn run(&self, pixels: Vec<f32>, h: usize, w: usize, tile: usize, overlap: usize) -> Result<Vec<f32>> {
        let cfg = self.cfg;
        match &self.runner {
            Runner::Host(net) => tiled(&pixels, h, w, cfg.scale(), tile, overlap, |px, th, tw| {
                one_tile(cfg, th, tw, px, &mut |x, ih, iw| {
                    // the host reference runs the whole network on a tile it is handed already folded
                    let t = ojas_diffusion::vae::cpu::Tensor { data: x.to_vec(), shape: ojas_diffusion::vae::Shape::new(1, ih, iw, cfg.in_channels) };
                    Ok(net.forward_folded(&t)?.data)
                })
            }),
            Runner::Device { jobs, .. } => {
                let (answer, answered) = mpsc::channel();
                let job: Job = Box::new(move |e| {
                    let run = || {
                        e.gpu().keep_pool_memory()?;
                        let out = tiled(&pixels, h, w, cfg.scale(), tile, overlap, |px, th, tw| one_tile(cfg, th, tw, px, &mut |x, ih, iw| e.run(x, ih, iw)));
                        e.gpu().release_pool_memory()?;
                        out
                    };
                    let out = catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|_| Err(anyhow!("ojas panicked")));
                    let _ = answer.send(out);
                });
                jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
                answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
            }
        }
    }
}

impl Drop for OjasUpscaler {
    fn drop(&mut self) {
        if let Runner::Device { jobs, worker } = &mut self.runner {
            jobs.take();
            if let Some(w) = worker.take() {
                let _ = w.join();
            }
        }
    }
}

/// # Safety
/// `p` is null or came from [`ojas_upscaler_open`] and was not closed.
unsafe fn handle<'a>(p: *mut OjasUpscaler) -> Result<&'a OjasUpscaler> {
    p.as_ref().ok_or_else(|| anyhow!("no upscaler"))
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_upscaler_open(path: *const c_char, device: c_int) -> *mut OjasUpscaler {
    guard(std::ptr::null_mut(), || {
        ensure!(!path.is_null(), "open needs a path");
        let path = CStr::from_ptr(path).to_str()?.to_string();
        Ok(Box::into_raw(Box::new(OjasUpscaler::open(path, i64::from(device))?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_upscaler_close(p: *mut OjasUpscaler) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// The picture's growth per side, the channels the file's first layer reads, the unshuffle in
/// front of it, the residual blocks, the feature channels and the bytes of weights.
///
/// # Safety
/// `p` is an open handle and the outputs are writable.
#[no_mangle]
pub unsafe extern "C" fn ojas_upscaler_info(p: *mut OjasUpscaler, scale: *mut usize, in_channels: *mut usize, unshuffle: *mut usize, blocks: *mut usize, features: *mut usize, weight_bytes: *mut u64) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(![scale, in_channels, unshuffle, blocks, features].iter().any(|p| p.is_null()) && !weight_bytes.is_null(), "a null output");
        let c = h.cfg;
        (*scale, *in_channels, *unshuffle, *blocks, *features, *weight_bytes) = (c.scale(), c.in_channels, c.unshuffle, c.blocks, c.nf, h.weight_bytes);
        Ok(0)
    })
}

/// A picture `[height][width][3]`, 0..1, to `[height * scale][width * scale][3]`, not clamped.
/// The picture is cut into tiles of `tile` pixels (0: 512) overlapping by `overlap` (blended
/// with ramps as the reference implementation's tiled upscale does) so that device memory does not grow with the
/// picture.
///
/// # Safety
/// `p` is an open handle, `pixels` holds what the shape says and `out` holds `out_len` values.
#[no_mangle]
pub unsafe extern "C" fn ojas_upscaler_run(p: *mut OjasUpscaler, pixels: *const f32, height: usize, width: usize, tile: usize, overlap: usize, out: *mut f32, out_len: usize) -> c_int {
    guard(-1, || {
        let h = handle(p)?;
        ensure!(height > 0 && width > 0 && !out.is_null() && !pixels.is_null(), "an empty picture or no output");
        let want = height * h.cfg.scale() * width * h.cfg.scale() * 3;
        ensure!(out_len == want, "the result is {want} values, the output {out_len}");
        let (tile, overlap) = (if tile == 0 { 512 } else { tile }, overlap);
        let y = h.run(std::slice::from_raw_parts(pixels, height * width * 3).to_vec(), height, width, tile, overlap)?;
        ensure!(y.len() == out_len, "got {} values", y.len());
        std::slice::from_raw_parts_mut(out, out_len).copy_from_slice(&y);
        Ok(0)
    })
}
