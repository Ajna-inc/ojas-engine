//! Object detectors (Ultralytics YOLOv8/v9/11 exports, YOLOX, DETR-family) through the C interface,
//! for the face / hand / person detail workflows: boxes in picture pixels. One thread per open file
//! owns the device state; a device of -1 runs on the host.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, ensure, Result};
use ojas_vision::{Detector, DetectorCfg, Device, Frame, Runtime, RuntimeCfg};

use super::guard;

type Job = Box<dyn FnOnce(&mut Detector) + Send>;

pub struct OjasDetector {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
}

impl OjasDetector {
    fn open(path: String, device: i64, cfg: DetectorCfg) -> Result<OjasDetector> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("ojas-detect".into()).spawn(move || {
            let device = if device < 0 { Device::Cpu } else { Device::Cuda(device as usize) };
            let opened = Runtime::new(RuntimeCfg { threads: None, device }).and_then(|rt| rt.detector(&path, cfg));
            match opened {
                Ok(mut det) => {
                    let _ = ready.send(Ok(()));
                    for job in inbox {
                        job(&mut det);
                    }
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        })?;
        opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasDetector { jobs: Some(jobs), worker: Some(worker) })
    }

    fn run(&self, rgb: Vec<u8>, w: usize, h: usize) -> Result<Vec<f32>> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |det| {
            let run = || -> Result<Vec<f32>> {
                let out = det.run(&[Frame::Rgb8 { w, h, data: &rgb }])?;
                Ok(out.into_iter().next().unwrap_or_default().iter().flat_map(|d| [d.x0, d.y0, d.x1, d.y1, d.score, f32::from(d.class)]).collect())
            };
            let _ = answer.send(catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|_| Err(anyhow!("ojas panicked"))));
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
    }
}

impl Drop for OjasDetector {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ojas_detector_open(path: *const c_char, device: c_int, confidence: f32, iou: f32, max_detections: usize) -> *mut OjasDetector {
    guard(std::ptr::null_mut(), || {
        ensure!(!path.is_null() && confidence >= 0.0 && iou >= 0.0, "open needs a path and thresholds");
        let path = CStr::from_ptr(path).to_str()?.to_string();
        let cfg = DetectorCfg { conf: confidence, iou, max_det: if max_detections == 0 { 300 } else { max_detections }, ..DetectorCfg::default() };
        Ok(Box::into_raw(Box::new(OjasDetector::open(path, i64::from(device), cfg)?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_detector_close(p: *mut OjasDetector) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// Detections in a picture of `rgb` bytes `[height][width][3]`: rows of six floats, `x0 y0 x1 y1`
/// in picture pixels, the score, the class number, best first. Returns the number of rows (which
/// may exceed `capacity`: only `capacity` are written), or -1.
///
/// # Safety
/// `p` is an open handle, `rgb` holds the picture and `out` holds `capacity` rows.
#[no_mangle]
pub unsafe extern "C" fn ojas_detector_run(p: *mut OjasDetector, rgb: *const u8, height: usize, width: usize, out: *mut f32, capacity: usize) -> i64 {
    guard(-1, || {
        let d = p.as_ref().ok_or_else(|| anyhow!("no detector"))?;
        ensure!(!rgb.is_null() && height > 0 && width > 0, "an empty picture");
        let rows = d.run(std::slice::from_raw_parts(rgb, height * width * 3).to_vec(), width, height)?;
        let n = rows.len() / 6;
        if !out.is_null() {
            let take = n.min(capacity);
            std::slice::from_raw_parts_mut(out, take * 6).copy_from_slice(&rows[..take * 6]);
        }
        Ok(n as i64)
    })
}
