//! One pipeline from a frame resident on the GPU to per-object results: a detector, then
//!
//! - **person lanes** on a box: appearance embedding, 2-D pose, image–text embedding
//!   ([`crate::person`]);
//! - **vehicle lanes** on a box: a plate finder on the padded vehicle crop, the best box of
//!   each vehicle, then a plate reader on that box padded inside the vehicle crop
//!   ([`crate::pipeline`]).
//!
//! Every model input is cut on the device straight from the frames ([`crate::gpu_pre`]), each
//! lane runs batched across all objects of a call, and all models share one activation arena
//! (they run one after the other on the calling thread). Only detection heads, probabilities,
//! embeddings and keypoint logits come back to the host.
//!
//! A tracker in front chooses: [`JoinedPipelineOf::detect`], then [`JoinedPipelineOf::lanes`]
//! with a [`Want`] per object. [`JoinedPipelineOf::run`] gives every object the lanes of its
//! class.
//!
//! Two-row plates: a squat plate crop ([`crate::geom::SQUAT_ASPECT`]) is read once, whole,
//! and marked [`Plate::squat`]. Re-reading it as its two halves side by side needs the pixels
//! on the host and is left to the caller ([`Plate::read_roi`] says which).

use std::time::Instant;

use anyhow::{ensure, Context, Result};

use crate::exec_gpu::ArenaOf;
use crate::geom::{is_squat, pad_roi, Roi};
use crate::gpu::GpuDev;
use crate::gpu_models::GpuHead;
use crate::gpu_pre::DevFrame;
use crate::person::{plan_execs, Lanes, PersonBatches, PersonCfg, PersonModels, PersonOut, PersonPipelineOf, PersonPlans, PersonReq};
use crate::pipeline::{upload_rgb, BucketsOf, HostRgb, OcrReq, PipelineCfg, PlatePipelineOf, PlateReq, RgbFrame};
use crate::plate_ocr::{Dictionary, PlateRead};
use crate::yolo::{DecodeCfg, Detection};
use crate::{DetectorCfg, OcrCfg};

/// The plate models: both or neither.
#[derive(Debug, Clone, Copy)]
pub struct PlateModels<'a> {
    /// YOLO-head plate finder, letterboxed onto the vehicle crop
    pub finder: &'a str,
    /// CTC reader and its dictionary
    pub reader: &'a str,
    pub dict: &'a str,
}

/// The model files; a lane whose model is `None` yields nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct JoinedModels<'a> {
    /// DETR or dense YOLO head over whole frames; `None`: the caller brings boxes
    pub detector: Option<&'a str>,
    pub plates: Option<PlateModels<'a>>,
    pub reid: Option<&'a str>,
    pub pose: Option<&'a str>,
    pub clip: Option<&'a str>,
}

/// Batch sizes planned per model (a static-batch export gets 1 only). Each size is a plan
/// with its own weights; a call runs the cheapest cover of its crops.
#[derive(Debug, Clone)]
pub struct JoinedBatches {
    pub detector: Vec<usize>,
    pub finder: Vec<usize>,
    pub reader: Vec<usize>,
    pub reid: Vec<usize>,
    pub pose: Vec<usize>,
    pub clip: Vec<usize>,
}

impl Default for JoinedBatches {
    fn default() -> Self {
        let p = PersonBatches::default();
        JoinedBatches { detector: vec![1, 4, 8], finder: vec![1, 4, 16], reader: vec![1, 4, 16, 32], reid: p.reid, pose: p.pose, clip: p.clip }
    }
}

#[derive(Debug, Clone)]
pub struct JoinedCfg {
    /// the detector's score floor, NMS (dense heads), class filter and cap
    pub detector: DetectorCfg,
    /// detector classes that get the person lanes by default
    pub person_classes: Vec<u16>,
    /// detector classes that get the plate lanes by default
    pub vehicle_classes: Vec<u16>,
    /// plate lanes: `plate_conf`, `iou`, `vehicle_pad`, `plate_pad`, the smallest vehicle
    /// crop searched (`min_vehicle`) and plate crop read (`min_plate_w` / `min_plate_h`), and
    /// the reader's normalisation and channel order. The vehicle detector fields are unused.
    pub plate: PipelineCfg,
    /// the reader's input size; norm and channel order come from `plate`
    pub reader_height: usize,
    pub reader_width: usize,
    /// person lanes: the smallest box height each runs on (`min_reid_h`, `min_pose_h`,
    /// `min_clip_h`). The person detector fields are unused.
    pub person: PersonCfg,
}

impl Default for JoinedCfg {
    /// COCO class ids; the shipped plate-lane rules.
    fn default() -> Self {
        let ocr = OcrCfg::default();
        JoinedCfg {
            detector: DetectorCfg { conf: 0.4, ..Default::default() },
            person_classes: vec![0],
            vehicle_classes: vec![2, 3, 5, 7],
            plate: PipelineCfg::default(),
            reader_height: ocr.height,
            reader_width: ocr.width,
            person: PersonCfg::default(),
        }
    }
}

/// How far down the plate lanes an object goes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PlateWant {
    #[default]
    Off,
    /// find the plate box only (score the crop before spending a read on it)
    Find,
    /// find and read
    Read,
}

/// The lanes one object asks for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Want {
    pub person: Lanes,
    pub plate: PlateWant,
}

impl Want {
    pub const NONE: Want = Want { person: Lanes { reid: false, pose: false, clip: false }, plate: PlateWant::Off };
    pub const PERSON: Want = Want { person: Lanes::ALL, plate: PlateWant::Off };
    pub const VEHICLE: Want = Want { person: Lanes { reid: false, pose: false, clip: false }, plate: PlateWant::Read };
}

/// One object to run lanes on: which frame of the call, the box (frame pixels), the lanes.
#[derive(Debug, Clone, Copy)]
pub struct ObjectReq {
    pub frame: usize,
    pub bbox: Detection,
    pub want: Want,
}

/// The best plate found on a vehicle.
#[derive(Debug, Clone)]
pub struct Plate {
    /// the plate box in frame pixels; `det.score` is the finder's confidence
    pub det: Detection,
    /// the padded vehicle crop the finder saw
    pub vehicle_roi: Roi,
    /// the plate box relative to `vehicle_roi`
    pub rel: Detection,
    /// the pixels a read takes (the box padded inside `vehicle_roi`); `None`: below the
    /// smallest size read
    pub read_roi: Option<Roi>,
    /// `read_roi` is squat and may hold two rows (see the module notes)
    pub squat: bool,
    /// text and per-character confidences; `None`: not asked for or too small
    pub read: Option<PlateRead>,
}

#[derive(Debug, Clone, Default)]
pub struct ObjectOut {
    /// embeddings and keypoints (frame pixels)
    pub person: PersonOut,
    pub plate: Option<Plate>,
}

/// A detection with the lanes it was given and what they returned.
#[derive(Debug, Clone)]
pub struct Object {
    pub det: Detection,
    pub want: Want,
    pub out: ObjectOut,
}

/// Wall time per stage (ms) and the crops each ran, of the last calls.
#[derive(Debug, Clone, Default)]
pub struct JoinedTimes {
    /// [`JoinedPipelineOf::upload`] only
    pub upload: f64,
    pub detect: f64,
    pub find: f64,
    pub read: f64,
    pub reid: f64,
    pub pose: f64,
    pub clip: f64,
    pub detections: usize,
    pub find_crops: usize,
    pub read_crops: usize,
    pub reid_crops: usize,
    pub pose_crops: usize,
    pub clip_crops: usize,
}

pub struct JoinedPipelineOf<G: GpuDev> {
    detector: Option<GpuHead<G>>,
    plates: Option<PlatePipelineOf<G>>,
    persons: Option<PersonPipelineOf<G>>,
    arena: std::sync::Arc<ArenaOf<G>>,
    frames: Option<G::Buf>,
    pub cfg: JoinedCfg,
    pub times: JoinedTimes,
}

#[cfg(feature = "cuda")]
pub type JoinedPipeline = JoinedPipelineOf<ojas_cuda::CudaGpu>;

impl<G: GpuDev> JoinedPipelineOf<G> {
    /// Load every model once on device `ordinal`, all into one activation arena.
    pub fn load(models: JoinedModels, batches: &JoinedBatches, cfg: JoinedCfg, ordinal: usize) -> Result<Self> {
        let person_lanes = models.reid.is_some() || models.pose.is_some() || models.clip.is_some();
        ensure!(models.detector.is_some() || models.plates.is_some() || person_lanes, "joined pipeline: no models");
        let arena = ArenaOf::<G>::new();
        // plan every member before any runs: the first forward allocates the arena
        let detector = match models.detector {
            Some(path) => {
                let model = ojas_formats::onnx::load(path)?;
                let plans = plan_execs::<G>(path, &batches.detector, None, ordinal, &arena).with_context(|| format!("planning {path}"))?;
                Some((model, plans))
            }
            None => None,
        };
        let plates = match models.plates {
            Some(m) => {
                let dict = Dictionary::load(m.dict)?;
                let finder = plan_execs::<G>(m.finder, &batches.finder, None, ordinal, &arena).with_context(|| format!("planning {}", m.finder))?;
                let size = Some((cfg.reader_width, cfg.reader_height));
                let reader = plan_execs::<G>(m.reader, &batches.reader, size, ordinal, &arena).with_context(|| format!("planning {}", m.reader))?;
                let st = reader[0].input().1;
                ensure!(st.h == cfg.reader_height && st.w == cfg.reader_width, "{}: input {}x{} vs cfg {}x{}", m.reader, st.h, st.w, cfg.reader_height, cfg.reader_width);
                ensure!(finder[0].output_shapes().len() == 1, "{}: the plate finder must have a dense YOLO head", m.finder);
                Some((finder, reader, dict))
            }
            None => None,
        };
        let persons = person_lanes
            .then(|| {
                let m = PersonModels { detector: None, reid: models.reid, pose: models.pose, clip: models.clip };
                let b = PersonBatches { detector: vec![], reid: batches.reid.clone(), pose: batches.pose.clone(), clip: batches.clip.clone() };
                PersonPlans::<G>::new(m, &b, ordinal, &arena)
            })
            .transpose()?;

        let detector = detector.map(|(model, plans)| GpuHead::of(&model, BucketsOf::new(plans)?)).transpose()?;
        let plates = plates.map(|(finder, reader, dict)| PlatePipelineOf::plates_only(BucketsOf::new(finder)?, BucketsOf::new(reader)?, dict, cfg.plate.clone())).transpose()?;
        let persons = persons.map(|p| p.build(cfg.person.clone())).transpose()?;
        Ok(JoinedPipelineOf { detector, plates, persons, arena, frames: None, cfg, times: JoinedTimes::default() })
    }

    /// Bytes of the shared activation arena.
    pub fn arena_bytes(&self) -> usize {
        self.arena.bytes()
    }

    /// Copy host frames to the device, for callers whose frames are not there already. The
    /// returned frames stay valid until the next `upload`.
    pub fn upload(&mut self, frames: &[RgbFrame]) -> Result<Vec<DevFrame>> {
        let t = Instant::now();
        for f in frames {
            ensure!(f.w > 0 && f.h > 0 && f.data.len() == f.w * f.h * 3, "frame {}x{}: {} bytes", f.w, f.h, f.data.len());
        }
        let hs: Vec<HostRgb> = frames.iter().map(|f| HostRgb { w: f.w, h: f.h, stride: f.w * 3, data: f.data }).collect();
        let mut buf = self.frames.take();
        let dev = upload_rgb(self.gpu()?, &mut buf, &hs);
        self.frames = buf;
        self.times.upload = t.elapsed().as_secs_f64() * 1e3;
        dev
    }

    fn gpu(&self) -> Result<&G> {
        if let Some(d) = &self.detector {
            return Ok(d.gpu());
        }
        if let Some(p) = &self.plates {
            return Ok(p.gpu());
        }
        self.persons.as_ref().context("joined pipeline: no models")?.gpu()
    }

    /// The detector on each whole frame (boxes in frame pixels). The frames must be on the
    /// pipeline's device and stay valid until this returns.
    pub fn detect(&mut self, dev: &[DevFrame]) -> Result<Vec<Vec<Detection>>> {
        let t = Instant::now();
        let c = &self.cfg.detector;
        let decode = DecodeCfg { conf: c.conf, iou: c.iou, max_det: c.max_det, classes: c.classes.clone(), class_agnostic_nms: c.class_agnostic_nms };
        let out = self.detector.as_mut().context("joined pipeline: no detector")?.detect_frames(dev, &decode)?;
        self.times.detect = t.elapsed().as_secs_f64() * 1e3;
        self.times.detections = out.iter().map(Vec::len).sum();
        Ok(out)
    }

    /// The lanes a detection of this class gets unless the caller chooses otherwise.
    pub fn default_want(&self, det: &Detection) -> Want {
        if self.cfg.person_classes.contains(&det.class) {
            Want::PERSON
        } else if self.cfg.vehicle_classes.contains(&det.class) {
            Want::VEHICLE
        } else {
            Want::NONE
        }
    }

    /// The lanes each request asks for, batched per lane across all requests: one result per
    /// request, in order. A lane that is not loaded, or whose box is below the lane's minimum
    /// size, leaves its result `None`.
    pub fn lanes(&mut self, dev: &[DevFrame], reqs: &[ObjectReq]) -> Result<Vec<ObjectOut>> {
        for r in reqs {
            ensure!(r.frame < dev.len(), "request for frame {} of {}", r.frame, dev.len());
        }
        let mut out = vec![ObjectOut::default(); reqs.len()];
        let t = &mut self.times;
        (t.find, t.read, t.reid, t.pose, t.clip) = (0.0, 0.0, 0.0, 0.0, 0.0);
        (t.find_crops, t.read_crops, t.reid_crops, t.pose_crops, t.clip_crops) = (0, 0, 0, 0, 0);

        if let Some(p) = self.plates.as_mut() {
            let (owner, vreqs): (Vec<usize>, Vec<PlateReq>) = reqs
                .iter()
                .enumerate()
                .filter(|(_, r)| r.want.plate != PlateWant::Off)
                .map(|(i, r)| (i, PlateReq { frame: r.frame, vehicle: r.bbox }))
                .unzip();
            if !vreqs.is_empty() {
                let found = p.find_plates(dev, &vreqs)?;
                self.times.find = p.times.plate;
                self.times.find_crops = p.times.plate_crops;
                let mut oreqs = vec![];
                let mut reading = vec![];
                for (&i, plates) in owner.iter().zip(found) {
                    // best first, as non-maximum suppression leaves them
                    let Some(best) = plates.into_iter().next() else { continue };
                    let [x0, y0, w, h] = best.within;
                    let frame = reqs[i].frame;
                    let crop = pad_roi(&best.rel, p.cfg.plate_pad, frame, x0, y0, w, h);
                    let read_roi = (crop.w >= p.cfg.min_plate_w && crop.h >= p.cfg.min_plate_h).then_some(crop);
                    if read_roi.is_some() && reqs[i].want.plate == PlateWant::Read {
                        oreqs.push(OcrReq { frame, within: best.within, rel: best.rel });
                        reading.push(i);
                    }
                    out[i].plate = Some(Plate {
                        det: best.det,
                        vehicle_roi: Roi { frame, x0, y0, w, h },
                        rel: best.rel,
                        read_roi,
                        squat: read_roi.is_some_and(|r| is_squat(r.w, r.h)),
                        read: None,
                    });
                }
                if !oreqs.is_empty() {
                    for (i, read) in reading.into_iter().zip(p.ocr_plates(dev, &oreqs)?) {
                        if let Some(plate) = out[i].plate.as_mut() {
                            plate.read = read;
                        }
                    }
                    self.times.read = p.times.ocr;
                    self.times.read_crops = p.times.ocr_crops;
                }
            }
        }

        if let Some(p) = self.persons.as_mut() {
            let (owner, preqs): (Vec<usize>, Vec<PersonReq>) = reqs
                .iter()
                .enumerate()
                .filter(|(_, r)| r.want.person != Lanes::default())
                .map(|(i, r)| (i, PersonReq { frame: r.frame, bbox: r.bbox, lanes: r.want.person }))
                .unzip();
            if !preqs.is_empty() {
                for (i, o) in owner.into_iter().zip(p.lanes_device(dev, &preqs)?) {
                    out[i].person = o;
                }
                let (t, pt) = (&mut self.times, &p.times);
                (t.reid, t.pose, t.clip) = (pt.reid, pt.pose, pt.clip);
                (t.reid_crops, t.pose_crops, t.clip_crops) = (pt.reid_crops, pt.pose_crops, pt.clip_crops);
            }
        }
        Ok(out)
    }

    /// Detect, then give every detection the lanes `choose` returns for it (it is handed the
    /// frame index, the detection and the class's default). Objects per frame.
    pub fn run_with(&mut self, dev: &[DevFrame], mut choose: impl FnMut(usize, &Detection, Want) -> Want) -> Result<Vec<Vec<Object>>> {
        let dets = self.detect(dev)?;
        let reqs: Vec<ObjectReq> = dets
            .iter()
            .enumerate()
            .flat_map(|(frame, ds)| ds.iter().map(move |d| (frame, *d)))
            .map(|(frame, bbox)| ObjectReq { frame, bbox, want: choose(frame, &bbox, self.default_want(&bbox)) })
            .collect();
        let outs = self.lanes(dev, &reqs)?;
        let mut all: Vec<Vec<Object>> = dev.iter().map(|_| vec![]).collect();
        for (r, out) in reqs.iter().zip(outs) {
            all[r.frame].push(Object { det: r.bbox, want: r.want, out });
        }
        Ok(all)
    }

    /// Detect, then every detection gets the lanes of its class.
    pub fn run(&mut self, dev: &[DevFrame]) -> Result<Vec<Vec<Object>>> {
        self.run_with(dev, |_, _, w| w)
    }
}
