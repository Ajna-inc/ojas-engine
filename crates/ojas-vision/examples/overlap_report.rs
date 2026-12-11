//! How far the launches of a model's recorded forward pass can overlap, worked out on the CPU:
//! the GPU executor plans the model on a backend that only notes each launch and what the
//! executor declares of it, and the notes are scheduled as Ojas's own driver schedules them
//! (`ojas_core::overlap`). No GPU is opened.
//!
//! `overlap_report <model.onnx> [batch] [width]`
//!
//! `OJAS_OVERLAP_PLAIN_REUSE=1` plans the buffers as without overlapping.
//!
//! Every convolution is taken as one launch, or with `split` as a convolution and its
//! bias/activation pass (the planned variant is only known on the card). With
//! `OJAS_OVERLAP_DUMP=1` the stages are listed.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use anyhow::Result;
use ojas_core::conv::{ConvGeom, Storage};
use ojas_core::overlap::{self, Region, Span};
use ojas_core::{Caps, Device, KernelRuntime, Tier};
use ojas_vision::exec_gpu::{ArenaOf, GpuExecutor};
use ojas_vision::gpu::{GpuConv, GpuDev};

struct Buf {
    address: u64,
    len: usize,
}

/// Addresses never handed out twice, 256-byte aligned.
fn buf(len: usize) -> Buf {
    static NEXT: AtomicU64 = AtomicU64::new(1 << 20);
    Buf { address: NEXT.fetch_add((len as u64 + 512) & !255, Ordering::Relaxed), len }
}

struct Noted {
    name: String,
    access: Option<Vec<Region>>,
}

#[derive(Default)]
struct State {
    declared: Option<Vec<Region>>,
    launches: Vec<Noted>,
}

static STATE: Mutex<State> = Mutex::new(State { declared: None, launches: Vec::new() });
static SPLIT: AtomicU64 = AtomicU64::new(0);
/// Set once planning is over.
static DECLARES: AtomicU64 = AtomicU64::new(0);

fn note(name: String, addresses: &[u64]) {
    let mut s = STATE.lock().unwrap();
    let access = s.declared.as_deref().and_then(|d| overlap::covering(d, addresses.iter().copied())).map(<[Region]>::to_vec);
    s.launches.push(Noted { name, access });
}

struct Mock(Caps);

struct Conv {
    geom: ConvGeom,
    weights: Buf,
    bias: Buf,
    epilogue: bool,
}

impl GpuConv<Mock> for Conv {
    type Variant = ();
    fn geom(&self) -> &ConvGeom { &self.geom }
    fn variants(&self) -> Vec<()> { vec![()] }
    fn variant(&self) {}
    fn set_variant(&mut self, _: ()) {}
    fn dispatch_at(&self, _: &Mock, _: &(), x: (&Buf, u64), y: (&Buf, u64), _: usize) -> Result<()> {
        let g = &self.geom;
        let (x, y) = (x.0.address + x.1, y.0.address + y.1);
        note(format!("conv {}x{}x{}->{} k{}", g.h, g.w, g.cin, g.cout, g.kh), &[x, y, self.weights.address, self.bias.address]);
        if self.epilogue && SPLIT.load(Ordering::Relaxed) != 0 {
            note("cnn_bias_act_nhwc_f16".into(), &[y, self.bias.address]);
        }
        Ok(())
    }
    fn device_bytes(&self) -> usize { 0 }
    fn tables(&self) -> Vec<&Buf> { vec![&self.weights, &self.bias] }
}

impl Device for Mock {
    type Buf = Buf;
    type Pipeline = ();
    type Enc = ();
    fn name(&self) -> String { "no GPU".into() }
    fn kernel_source(&self, _: &str) -> Option<&'static str> { None }
    fn pipeline(&self, _: &str, _: &str) -> Result<()> { Ok(()) }
    fn alloc(&self, n: usize) -> Buf { buf(n * 4) }
    fn upload(&self, d: &[f32]) -> Buf { buf(d.len() * 4) }
    fn upload_f16(&self, d: &[f32]) -> Buf { buf(d.len() * 2) }
    fn read(&self, _: &Buf, _: &mut [f32]) {}
}

impl KernelRuntime for Mock {
    fn ensure_family(&mut self, _: &str) -> Result<()> { Ok(()) }
    fn has_kernel(&self, _: &str) -> bool { true }
    fn caps(&self) -> &Caps { &self.0 }
    fn begin(&self) {}
    fn dispatch(&self, _: &(), name: &str, bufs: &[(&Buf, u64)], _: &[u32], _: [u32; 3], _: [u32; 3]) -> Result<()> {
        note(name.into(), &bufs.iter().map(|(b, o)| b.address + o).collect::<Vec<_>>());
        Ok(())
    }
    fn submit(&self, _: ()) -> Result<()> { Ok(()) }
}

impl GpuDev for Mock {
    type Kernel = ();
    type Conv = Conv;
    const BACKEND: &'static str = "mock";
    // as ojas-cuda
    const CONV_FLOOR: bool = true;
    fn open(_: usize) -> Result<Self> {
        Ok(Mock(Caps { tier: Tier::A, f16_compute: true, simd_width: 32, unified_memory: false, max_buffer: 1 << 34, features: vec![] }))
    }
    fn conv_plan(&self, geom: ConvGeom, _: &[f32], bias: Option<&[f32]>, act: u32, _: Storage, _: Storage) -> Result<Conv> {
        Ok(Conv { geom, weights: buf(64), bias: buf(64), epilogue: bias.is_some() || act != 0 })
    }
    fn alloc_bytes(&self, len: usize) -> Result<Buf> { Ok(buf(len)) }
    fn upload_bytes(&self, d: &[u8]) -> Result<Buf> { Ok(buf(d.len())) }
    fn write_bytes(&self, _: &mut Buf, _: usize, _: &[u8]) -> Result<()> { Ok(()) }
    fn read_bytes(&self, _: &Buf, _: usize, _: &mut [u8]) -> Result<()> { Ok(()) }
    fn buf_len(b: &Buf) -> usize { b.len }
    fn device_ptr(&self, b: &Buf) -> u64 { b.address }
    type Graph = ();
    fn capture(&self, f: &mut dyn FnMut(&()) -> Result<()>) -> Result<Option<()>> {
        STATE.lock().unwrap().launches.clear();
        f(&())?;
        Ok(Some(()))
    }
    fn replay(&self, _: &()) -> Result<()> { Ok(()) }
    fn declares(&self) -> bool { std::env::var_os("OJAS_OVERLAP_PLAIN_REUSE").is_none() || DECLARES.load(Ordering::Relaxed) != 0 }
    fn declare(&self, spans: Option<&[Span<'_, Buf>]>) -> Result<()> {
        let regions = spans.map(|s| {
            s.iter().map(|s| {
                anyhow::ensure!(s.start + s.len <= s.buf.len as u64, "a span of {} bytes at {} of {}", s.len, s.start, s.buf.len);
                let start = s.buf.address + s.start;
                Ok(Region { start, end: start + s.len, lanes: s.lanes, write: s.write })
            }).collect::<Result<Vec<_>>>()
        });
        STATE.lock().unwrap().declared = regions.transpose()?;
        Ok(())
    }
}

fn report(label: &str, launches: &[Noted], lanes: bool) {
    let access: Vec<Option<Vec<Region>>> = launches
        .iter()
        .map(|l| l.access.as_ref().map(|a| a.iter().map(|r| Region { lanes: r.lanes.filter(|_| lanes), ..*r }).collect()))
        .collect();
    let known: Vec<Option<&[Region]>> = access.iter().map(Option::as_deref).collect();
    let unknown = known.iter().filter(|k| k.is_none()).count();
    let deepest = overlap::schedule(&known, usize::MAX);
    println!("{label}: {} launches, {unknown} unknown; longest chain of dependences {}", launches.len(), deepest.len());
    for width in [2, 4, 8, usize::MAX] {
        let stages = overlap::schedule(&known, width);
        let mut of = std::collections::BTreeMap::new();
        for s in &stages {
            *of.entry(s.len()).or_insert(0) += 1;
        }
        let together: usize = stages.iter().filter(|s| s.len() > 1).map(Vec::len).sum();
        let w = if width == usize::MAX { "any".into() } else { width.to_string() };
        println!("  width {w:>3}: {:4} stages, {together:4} launches in stages of two or more; stages by size {of:?}", stages.len());
    }
    if std::env::var_os("OJAS_OVERLAP_DUMP").is_some() && lanes {
        for (k, s) in overlap::schedule(&known, 8).iter().enumerate().filter(|(_, s)| s.len() > 1) {
            println!("    stage {k}: {}", s.iter().map(|&i| format!("{i} {}", launches[i].name)).collect::<Vec<_>>().join(" | "));
        }
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 2, "overlap_report <model.onnx> [batch] [width]");
    let model = ojas_formats::onnx::load(&a[1])?;
    let batch: usize = a.get(2).map(|b| b.parse()).transpose()?.unwrap_or(1);
    let mut binds = HashMap::from([("batch".to_string(), batch)]);
    if let Some(w) = a.get(3) {
        for vi in &model.graph.inputs {
            if let Some(ojas_formats::onnx::OnnxDim::Param(p)) = vi.dims.get(3) {
                binds.insert(p.clone(), w.parse()?);
            }
        }
    }
    let mut g = ojas_vision::import(&model, &binds)?;
    ojas_vision::passes::optimize(&mut g);
    ojas_vision::passes::lower_for_gpu(&mut g);
    println!("{} batch {batch}", a[1].rsplit('/').next().unwrap_or(&a[1]));
    for (split, label) in [(0, "convolutions in one launch"), (1, "convolutions split from their epilogue")] {
        SPLIT.store(split, Ordering::Relaxed);
        // as the pipelines plan it: activations in a shared arena
        let arena = ArenaOf::<Mock>::new();
        let mut ex = GpuExecutor::<Mock>::new_in(&g, 0, Some(&arena))?;
        DECLARES.store(1, Ordering::Relaxed);
        ex.forward_device()?;
        DECLARES.store(0, Ordering::Relaxed);
        let launches = std::mem::take(&mut STATE.lock().unwrap().launches);
        println!("activation memory {:.1} MB", ex.arena_bytes() as f64 / 1e6);
        report(label, &launches, true);
        if split == 0 {
            report("  (channel slices taken as whole buffers)", &launches, false);
        }
    }
    Ok(())
}
