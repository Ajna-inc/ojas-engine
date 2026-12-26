//! ONNX graphs as tensor functions through the C interface (`ojas_graph_*`): one f32 input, any number of
//! f32 outputs. SAM's image encoder and mask decoder, MoGe and BiRefNet exports run through this.

use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{anyhow, ensure, Result};
use ojas_vision::{Device, GraphModel, Runtime, RuntimeCfg};

use super::guard;

type Job = Box<dyn FnOnce(&mut GraphModel) + Send>;

pub struct OjasGraph {
    jobs: Option<mpsc::Sender<Job>>,
    worker: Option<JoinHandle<()>>,
    input: Vec<usize>,
    outputs: Vec<Vec<usize>>,
    last: std::sync::Mutex<Vec<Vec<f32>>>,
}

impl OjasGraph {
    fn open(path: String, device: i64) -> Result<OjasGraph> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready, opened) = mpsc::channel::<Result<(Vec<usize>, Vec<Vec<usize>>)>>();
        let worker = std::thread::Builder::new().name("ojas-graph".into()).spawn(move || {
            let device = if device < 0 { Device::Cpu } else { Device::Cuda(device as usize) };
            match Runtime::new(RuntimeCfg { threads: None, device }).and_then(|rt| rt.graph(&path)) {
                Ok(mut g) => {
                    let _ = ready.send(Ok((g.input_shape(), g.output_shapes())));
                    for job in inbox {
                        job(&mut g);
                    }
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        })?;
        let (input, outputs) = opened.recv().map_err(|_| anyhow!("the ojas thread ended while opening"))??;
        Ok(OjasGraph { jobs: Some(jobs), worker: Some(worker), input, outputs, last: Default::default() })
    }

    fn run(&self, input: Vec<f32>) -> Result<Vec<Vec<f32>>> {
        let (answer, answered) = mpsc::channel();
        let job: Job = Box::new(move |g| {
            let _ = answer.send(catch_unwind(AssertUnwindSafe(|| g.run(&input))).unwrap_or_else(|_| Err(anyhow!("ojas panicked"))));
        });
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| anyhow!("the ojas thread has ended"))?;
        answered.recv().map_err(|_| anyhow!("the ojas thread has ended"))?
    }
}

impl Drop for OjasGraph {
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
pub unsafe extern "C" fn ojas_graph_open(path: *const c_char, device: c_int) -> *mut OjasGraph {
    guard(std::ptr::null_mut(), || {
        ensure!(!path.is_null(), "open needs a path");
        let path = CStr::from_ptr(path).to_str()?.to_string();
        Ok(Box::into_raw(Box::new(OjasGraph::open(path, i64::from(device))?)))
    })
}

/// # Safety
/// `p` is null or a handle not yet closed.
#[no_mangle]
pub unsafe extern "C" fn ojas_graph_close(p: *mut OjasGraph) {
    if !p.is_null() {
        guard((), || {
            drop(Box::from_raw(p));
            Ok(())
        });
    }
}

/// Shapes: `which` -1 is the input, 0.. the outputs. Writes up to `capacity` dimensions to `dims`
/// and returns the rank, or -1 (no such tensor).
///
/// # Safety
/// `p` is an open handle and `dims` holds `capacity` values (or is null).
#[no_mangle]
pub unsafe extern "C" fn ojas_graph_shape(p: *mut OjasGraph, which: i64, dims: *mut u64, capacity: usize) -> i64 {
    guard(-1, || {
        let g = p.as_ref().ok_or_else(|| anyhow!("no graph"))?;
        let shape = if which < 0 { &g.input } else { g.outputs.get(which as usize).ok_or_else(|| anyhow!("no output {which}"))? };
        if !dims.is_null() {
            for (i, &d) in shape.iter().take(capacity).enumerate() {
                *dims.add(i) = d as u64;
            }
        }
        Ok(shape.len() as i64)
    })
}

/// Runs the graph on `input` (the input shape's element count); the outputs stay in the handle for
/// `ojas_graph_output`. Returns the number of outputs, or -1.
///
/// # Safety
/// `p` is an open handle and `input` holds `input_len` floats.
#[no_mangle]
pub unsafe extern "C" fn ojas_graph_run(p: *mut OjasGraph, input: *const f32, input_len: usize) -> i64 {
    guard(-1, || {
        let g = p.as_ref().ok_or_else(|| anyhow!("no graph"))?;
        ensure!(!input.is_null() && input_len == g.input.iter().product::<usize>(), "input: {input_len} values, the graph takes {:?}", g.input);
        let outs = g.run(std::slice::from_raw_parts(input, input_len).to_vec())?;
        let n = outs.len();
        *g.last.lock().map_err(|_| anyhow!("poisoned"))? = outs;
        Ok(n as i64)
    })
}

/// Copies output `which` of the last run to `out` (`capacity` floats). Returns its element count, or -1
/// (also when the buffer is too small, nothing is written then).
///
/// # Safety
/// `p` is an open handle and `out` holds `capacity` floats (or is null to ask the size).
#[no_mangle]
pub unsafe extern "C" fn ojas_graph_output(p: *mut OjasGraph, which: usize, out: *mut f32, capacity: usize) -> i64 {
    guard(-1, || {
        let g = p.as_ref().ok_or_else(|| anyhow!("no graph"))?;
        let last = g.last.lock().map_err(|_| anyhow!("poisoned"))?;
        let o = last.get(which).ok_or_else(|| anyhow!("no output {which} (run the graph first)"))?;
        if !out.is_null() {
            ensure!(capacity >= o.len(), "output {which} holds {} values, the buffer {capacity}", o.len());
            std::slice::from_raw_parts_mut(out, o.len()).copy_from_slice(o);
        }
        Ok(o.len() as i64)
    })
}
