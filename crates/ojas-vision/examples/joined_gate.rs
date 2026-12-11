//! The joined device pipeline (`ojas_vision::joined`) against a reference made of the
//! separate host-path APIs: `Detector`, `PlateOcr` and the tensor `Model`, each fed crops cut
//! on the host with the pipeline's own boxes. Prints per-lane differences and the time of both
//! per stage; exits 1 on a difference above the tolerances below, 2 on an error.
//!
//! ```text
//! joined_gate [options] <image>...
//!   --detector F --plate-finder F --plate-reader F --dict F --reid F --pose F --clip F
//!                      the model files; a lane without its model is left out
//!   --backend B        cuda | vulkan (default: cuda when built)
//!   --device N         device index (0)
//!   --reference R      gpu (the host APIs on the same device, the default) | cpu
//!   --batch N          frames per call (4)
//!   --max-batch N      plan no batch above N (small or software devices)
//!   --conf F           detector score floor (0.4)
//!   --cpu-boxes        the boxes come from the processor's detector and the pipeline only
//!                      runs lanes on them (as behind a tracker); the detector is not compared
//!   --person-classes L --vehicle-classes L
//!                      comma-separated ids; default from <detector>.classes.json ("person" is
//!                      the person class, the others vehicles), else COCO's
//! ```
//!
//! Tolerances. Both paths cut byte-identical model inputs and run the same kernels, but plan
//! their own batch sizes and tune their own convolution variants, so fp16 results may differ
//! in the last bits (`OJAS_AUTOTUNE=0` removes the variant choice). With `--reference cpu`
//! (f32 on the processor) the bounds are wider.
//!
//! | what | gpu reference | cpu reference |
//! |---|---|---|
//! | detector box edge | max(3 px, 0.2 % of the frame) | 2x |
//! | detector, finder, character score | 0.03, 0.03, 0.05 | 2x |
//! | plate box edge | 0.5 px + 1 input pixel of the finder | 2x |
//! | box present on one side only | allowed within the score bound of the floor | 2x |
//! | plate text | equal where both mean confidences ≥ 0.5 | same |
//! | embedding: max abs difference, cosine | ≤ 0.01, ≥ 0.999 | ≤ 0.03, ≥ 0.995 |
//! | keypoint with score ≥ 0.3 on both sides | ≤ 1 input pixel | ≤ 2, 0.5 % may exceed |
//! | keypoint score | ≤ 0.05 | ≤ 0.10, same 0.5 % |

#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
fn main() {
    eprintln!("joined_gate needs a build with --features cuda or vulkan");
    std::process::exit(2);
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
fn main() {
    match gate::main() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("joined_gate: {e:#}");
            std::process::exit(2);
        }
    }
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
mod gate {
    use std::time::Instant;

    use anyhow::{bail, ensure, Context, Result};
    use ojas_vision::geom::{cut_rgb8, offset_box, pad_roi, person_roi, Roi};
    use ojas_vision::gpu::GpuDev;
    use ojas_vision::joined::{JoinedBatches, JoinedCfg, JoinedModels, JoinedPipelineOf, JoinedTimes, Object, ObjectReq, PlateModels, PlateWant};
    use ojas_vision::model::{ModelKind, Output, TensorSpec};
    use ojas_vision::person::{osnet_spec, rtmpose_spec, siglip_spec};
    use ojas_vision::pipeline::RgbFrame;
    use ojas_vision::pre::{letterbox_geom, window_geom};
    use ojas_vision::{Detection, Detector, DetectorCfg, Device, Frame, Model, OcrCfg, PlateOcr, Runtime, RuntimeCfg};

    #[derive(Default)]
    struct Args {
        detector: Option<String>,
        finder: Option<String>,
        reader: Option<String>,
        dict: Option<String>,
        reid: Option<String>,
        pose: Option<String>,
        clip: Option<String>,
        backend: Option<String>,
        device: usize,
        cpu_reference: bool,
        batch: usize,
        max_batch: Option<usize>,
        conf: Option<f32>,
        cpu_boxes: bool,
        person_classes: Option<Vec<u16>>,
        vehicle_classes: Option<Vec<u16>>,
        images: Vec<String>,
    }

    fn parse() -> Result<Args> {
        let mut a = Args { batch: 4, ..Default::default() };
        let mut it = std::env::args().skip(1);
        let ids = |s: String| -> Result<Vec<u16>> { s.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse().context("class id")).collect() };
        while let Some(k) = it.next() {
            if !k.starts_with("--") {
                a.images.push(k);
                continue;
            }
            if k == "--cpu-boxes" {
                a.cpu_boxes = true;
                continue;
            }
            let v = it.next().with_context(|| format!("{k} needs a value"))?;
            match k.as_str() {
                "--detector" => a.detector = Some(v),
                "--plate-finder" => a.finder = Some(v),
                "--plate-reader" => a.reader = Some(v),
                "--dict" => a.dict = Some(v),
                "--reid" => a.reid = Some(v),
                "--pose" => a.pose = Some(v),
                "--clip" => a.clip = Some(v),
                "--backend" => a.backend = Some(v),
                "--device" => a.device = v.parse()?,
                "--reference" => a.cpu_reference = match v.as_str() {
                    "cpu" => true,
                    "gpu" => false,
                    _ => bail!("--reference gpu|cpu"),
                },
                "--batch" => a.batch = v.parse::<usize>()?.max(1),
                "--max-batch" => a.max_batch = Some(v.parse::<usize>()?.max(1)),
                "--conf" => a.conf = Some(v.parse()?),
                "--person-classes" => a.person_classes = Some(ids(v)?),
                "--vehicle-classes" => a.vehicle_classes = Some(ids(v)?),
                _ => bail!("unknown option {k}"),
            }
        }
        ensure!(a.detector.is_some(), "--detector is required");
        ensure!(!a.images.is_empty(), "no images");
        let plate = [&a.finder, &a.reader, &a.dict].iter().filter(|x| x.is_some()).count();
        ensure!(plate == 0 || plate == 3, "--plate-finder, --plate-reader and --dict go together");
        Ok(a)
    }

    struct Img {
        w: usize,
        h: usize,
        rgb: Vec<u8>,
    }

    pub fn main() -> Result<bool> {
        let a = parse()?;
        let backend = a.backend.clone().unwrap_or_else(|| if cfg!(feature = "cuda") { "cuda".into() } else { "vulkan".into() });
        match backend.as_str() {
            #[cfg(feature = "cuda")]
            "cuda" => run::<ojas_cuda::CudaGpu>(&a, Device::Cuda(a.device)),
            #[cfg(feature = "vulkan")]
            "vulkan" => run::<ojas_vulkan::VkGpu>(&a, Device::Vulkan(a.device)),
            b => bail!("backend {b} is not built"),
        }
    }

    fn config(a: &Args) -> Result<JoinedCfg> {
        let mut cfg = JoinedCfg::default();
        if let Some(c) = a.conf {
            cfg.detector.conf = c;
        }
        let det = a.detector.as_deref().unwrap();
        let names: Option<Vec<String>> = det
            .strip_suffix("-dyn.onnx")
            .into_iter()
            .chain(det.strip_suffix(".onnx"))
            .map(|stem| format!("{stem}.classes.json"))
            .find_map(|p| std::fs::read_to_string(p).ok())
            .map(|t| serde_json::from_str(&t))
            .transpose()?;
        if let Some(names) = names {
            let is_person = |n: &str| n.eq_ignore_ascii_case("person");
            cfg.person_classes = (0..names.len()).filter(|&i| is_person(&names[i])).map(|i| i as u16).collect();
            cfg.vehicle_classes = (0..names.len()).filter(|&i| !is_person(&names[i])).map(|i| i as u16).collect();
        }
        if let Some(c) = &a.person_classes {
            cfg.person_classes = c.clone();
        }
        if let Some(c) = &a.vehicle_classes {
            cfg.vehicle_classes = c.clone();
        }
        Ok(cfg)
    }

    fn batches(max: Option<usize>) -> JoinedBatches {
        let mut b = JoinedBatches::default();
        if let Some(m) = max {
            for v in [&mut b.detector, &mut b.finder, &mut b.reader, &mut b.reid, &mut b.pose, &mut b.clip] {
                v.retain(|&x| x <= m);
                if v.is_empty() {
                    v.push(1);
                }
            }
        }
        b
    }

    fn add(sum: &mut JoinedTimes, t: &JoinedTimes) {
        sum.upload += t.upload;
        sum.detect += t.detect;
        sum.find += t.find;
        sum.read += t.read;
        sum.reid += t.reid;
        sum.pose += t.pose;
        sum.clip += t.clip;
        sum.detections += t.detections;
        sum.find_crops += t.find_crops;
        sum.read_crops += t.read_crops;
        sum.reid_crops += t.reid_crops;
        sum.pose_crops += t.pose_crops;
        sum.clip_crops += t.clip_crops;
    }

    /// The reference's wall time per stage (ms).
    #[derive(Default)]
    struct RefTimes {
        detect: f64,
        crop: f64,
        find: f64,
        read: f64,
        reid: f64,
        pose: f64,
        clip: f64,
    }

    struct Reference {
        detector: Detector,
        plates: Option<(Detector, PlateOcr)>,
        reid: Option<Model>,
        pose: Option<Model>,
        clip: Option<Model>,
    }

    /// One lane's comparison.
    #[derive(Default)]
    struct Lane {
        compared: usize,
        failures: usize,
        /// differences reported and within the rules (a box at the score floor, a weak read)
        allowed: usize,
        max_abs: f32,
        max_score: f32,
        min_cos: Option<f32>,
        /// keypoints compared and above a bound
        points: usize,
        far: usize,
        notes: Vec<String>,
    }

    impl Lane {
        fn fail(&mut self, note: String) {
            self.failures += 1;
            if self.notes.len() < 20 {
                self.notes.push(format!("FAIL {note}"));
            }
        }
        fn allow(&mut self, note: String) {
            self.allowed += 1;
            if self.notes.len() < 20 {
                self.notes.push(format!("allowed: {note}"));
            }
        }
        fn print(&self, name: &str, unit: &str) {
            let cos = self.min_cos.map_or(String::new(), |c| format!(", worst cosine {c:.6}"));
            let points = if self.points > 0 { format!(", {} of {} confident keypoints over a bound", self.far, self.points) } else { String::new() };
            println!("  {name:<10} {:>5} compared: max abs diff {:.5} {unit}, max score diff {:.4}{cos}{points}; {} failed, {} allowed", self.compared, self.max_abs, self.max_score, self.failures, self.allowed);
            for n in &self.notes {
                println!("      {n}");
            }
        }
    }

    fn edge(a: &Detection, b: &Detection) -> f32 {
        (a.x0 - b.x0).abs().max((a.y0 - b.y0).abs()).max((a.x1 - b.x1).abs()).max((a.y1 - b.y1).abs())
    }

    fn show(d: &Detection) -> String {
        format!("class {} {:.3} [{:.1} {:.1} {:.1} {:.1}]", d.class, d.score, d.x0, d.y0, d.x1, d.y1)
    }

    /// Match two box lists of one frame by class and overlap.
    fn compare_boxes(lane: &mut Lane, at: &str, ours: &[Detection], theirs: &[Detection], floor: f32, edge_tol: f32, score_tol: f32) {
        let mut used = vec![false; theirs.len()];
        for d in ours {
            let best = theirs.iter().enumerate().filter(|(j, t)| !used[*j] && t.class == d.class).map(|(j, t)| (j, d.iou(t))).max_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((j, iou)) if iou > 0.5 => {
                    used[j] = true;
                    let (e, s) = (edge(d, &theirs[j]), (d.score - theirs[j].score).abs());
                    lane.compared += 1;
                    lane.max_abs = lane.max_abs.max(e);
                    lane.max_score = lane.max_score.max(s);
                    if e > edge_tol || s > score_tol {
                        lane.fail(format!("{at}: {} vs {}", show(d), show(&theirs[j])));
                    }
                }
                _ if d.score <= floor + score_tol => lane.allow(format!("{at}: only the pipeline has {}", show(d))),
                _ => lane.fail(format!("{at}: only the pipeline has {}", show(d))),
            }
        }
        for (t, _) in theirs.iter().zip(&used).filter(|(_, u)| !**u) {
            if t.score <= floor + score_tol {
                lane.allow(format!("{at}: only the reference has {}", show(t)));
            } else {
                lane.fail(format!("{at}: only the reference has {}", show(t)));
            }
        }
    }

    fn compare_vector(lane: &mut Lane, at: &str, ours: Option<&Vec<f32>>, theirs: Option<&Vec<f32>>, cpu: bool) {
        let (abs_tol, cos_tol) = if cpu { (0.03, 0.995) } else { (0.01, 0.999) };
        match (ours, theirs) {
            (None, None) => {}
            (Some(a), Some(b)) if a.len() == b.len() => {
                let m = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                let cos: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                lane.compared += 1;
                lane.max_abs = lane.max_abs.max(m);
                lane.min_cos = Some(lane.min_cos.map_or(cos, |c| c.min(cos)));
                // written so that a NaN fails
                if !(m <= abs_tol && cos >= cos_tol) || a.iter().chain(b).any(|v| !v.is_finite()) {
                    lane.fail(format!("{at}: max abs diff {m:.5}, cosine {cos:.6}"));
                }
            }
            (a, b) => lane.fail(format!("{at}: pipeline {:?} values, reference {:?}", a.map(Vec::len), b.map(Vec::len))),
        }
    }

    /// Keypoints in frame pixels; `scale` = frame pixels per input pixel (x, y).
    fn compare_pose(lane: &mut Lane, at: &str, ours: Option<&Vec<[f32; 3]>>, theirs: Option<&Vec<[f32; 3]>>, scale: (f32, f32), cpu: bool) {
        let (px_tol, score_tol) = if cpu { (2.0, 0.10) } else { (1.0, 0.05) };
        match (ours, theirs) {
            (None, None) => {}
            (Some(a), Some(b)) if a.len() == b.len() => {
                lane.compared += 1;
                for (k, (p, q)) in a.iter().zip(b).enumerate() {
                    let s = (p[2] - q[2]).abs();
                    lane.max_score = lane.max_score.max(s);
                    let confident = p[2] >= 0.3 && q[2] >= 0.3;
                    let d = (p[0] - q[0]).abs().max((p[1] - q[1]).abs());
                    let input = ((p[0] - q[0]).abs() / scale.0).max((p[1] - q[1]).abs() / scale.1);
                    if confident {
                        lane.points += 1;
                        lane.max_abs = lane.max_abs.max(d);
                    }
                    // written so that a NaN counts
                    if !(s <= score_tol) || (confident && !(input <= px_tol + 1e-3)) {
                        lane.far += 1;
                        let note = format!("{at} keypoint {k}: {p:?} vs {q:?}");
                        if cpu {
                            lane.allow(note);
                        } else {
                            lane.fail(note);
                        }
                    }
                }
            }
            (a, b) => lane.fail(format!("{at}: pipeline {:?} keypoints, reference {:?}", a.map(Vec::len), b.map(Vec::len))),
        }
    }

    /// Run a tensor model on the boxes `(crop, w, h, box within it)`.
    fn tensor(m: &mut Model, items: &[(Vec<u8>, usize, usize, [usize; 4])]) -> Result<Vec<Output>> {
        let Model::Tensor(t) = m else { bail!("not a tensor model") };
        let frames: Vec<(Frame, [usize; 4])> = items.iter().map(|(d, w, h, b)| (Frame::Rgb8 { w: *w, h: *h, data: d }, *b)).collect();
        t.run_boxes(&frames)
    }

    #[derive(Default)]
    struct Lanes {
        detect: Lane,
        find: Lane,
        read: Lane,
        reid: Lane,
        pose: Lane,
        clip: Lane,
    }

    /// The reference on one call's frames with the pipeline's boxes, compared as it goes.
    #[allow(clippy::too_many_arguments)]
    fn reference(r: &mut Reference, cfg: &JoinedCfg, imgs: &[Img], first: usize, ours: &[Vec<Object>], cpu: bool, detect: bool, t: &mut RefTimes, lanes: &mut Lanes) -> Result<()> {
        let loose = if cpu { 2.0 } else { 1.0 };
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

        // detector on the whole frames
        let frames: Vec<Frame> = imgs.iter().map(|i| Frame::Rgb8 { w: i.w, h: i.h, data: &i.rgb }).collect();
        let at = Instant::now();
        let dets = if detect { r.detector.run(&frames)? } else { vec![] };
        t.detect += ms(at);
        for (k, ((img, objs), theirs)) in imgs.iter().zip(ours).zip(&dets).enumerate() {
            let boxes: Vec<Detection> = objs.iter().map(|o| o.det).collect();
            let tol = (0.002 * img.w.max(img.h) as f32).max(3.0) * loose;
            compare_boxes(&mut lanes.detect, &format!("frame {}", first + k), &boxes, theirs, cfg.detector.conf, tol, 0.03 * loose);
        }

        let all: Vec<(usize, usize, &Object)> = ours.iter().enumerate().flat_map(|(f, o)| o.iter().enumerate().map(move |(i, o)| (f, i, o))).collect();
        let name = |f: usize, i: usize| format!("frame {} object {i}", first + f);

        // plate finder on host-cut vehicle crops
        if let Some((finder, reader)) = r.plates.as_mut() {
            let p = &cfg.plate;
            let at = Instant::now();
            let vehicles: Vec<(usize, usize, &Object, Roi, Vec<u8>)> = all
                .iter()
                .filter(|(_, _, o)| o.want.plate != PlateWant::Off)
                .filter_map(|&(f, i, o)| {
                    let roi = pad_roi(&o.det, p.vehicle_pad, f, 0, 0, imgs[f].w, imgs[f].h);
                    (roi.w >= p.min_vehicle && roi.h >= p.min_vehicle).then(|| (f, i, o, roi, cut_rgb8(&imgs[f].rgb, imgs[f].w, &roi)))
                })
                .collect();
            t.crop += ms(at);
            let crops: Vec<Frame> = vehicles.iter().map(|v| Frame::Rgb8 { w: v.3.w, h: v.3.h, data: &v.4 }).collect();
            let at = Instant::now();
            let found = if crops.is_empty() { vec![] } else { finder.run(&crops)? };
            t.find += ms(at);
            let score_tol = 0.03 * loose;
            for ((f, i, o, roi, _), boxes) in vehicles.iter().zip(&found) {
                let at = name(*f, *i);
                match (&o.out.plate, boxes.first()) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        ensure!(a.vehicle_roi == *roi, "{at}: vehicle crop {:?} vs {roi:?}", a.vehicle_roi);
                        // the pipeline's best against the reference's best, or one that ties it
                        let top = b.score;
                        let near = boxes.iter().filter(|c| top - c.score <= score_tol).map(|c| offset_box(c, roi.x0, roi.y0)).min_by(|x, y| edge(x, &a.det).total_cmp(&edge(y, &a.det))).unwrap();
                        let (lb, _, _) = letterbox_geom(roi.w, roi.h, finder.input_size());
                        let (e, s) = (edge(&a.det, &near), (a.det.score - near.score).abs());
                        lanes.find.compared += 1;
                        lanes.find.max_abs = lanes.find.max_abs.max(e);
                        lanes.find.max_score = lanes.find.max_score.max(s);
                        if e > (0.5 + 1.0 / lb.scale) * loose || s > score_tol {
                            lanes.find.fail(format!("{at}: {} vs {}", show(&a.det), show(&near)));
                        }
                    }
                    (a, b) => {
                        let score = a.as_ref().map(|p| p.det.score).or(b.map(|d| d.score)).unwrap_or(0.0);
                        let note = format!("{at}: a plate of score {score:.3} only in the {}", if a.is_some() { "pipeline" } else { "reference" });
                        if score <= p.plate_conf + score_tol {
                            lanes.find.allow(note);
                        } else {
                            lanes.find.fail(note);
                        }
                    }
                }
            }
            // an object outside the finder's size rule must have no plate
            for &(f, i, o) in &all {
                if o.out.plate.is_some() && !vehicles.iter().any(|v| v.0 == f && v.1 == i) {
                    lanes.find.fail(format!("{}: a plate on a crop below the minimum size", name(f, i)));
                }
            }

            // reader on host-cut plate crops: the pipeline's box, cut out of the host vehicle crop
            let at = Instant::now();
            let plates: Vec<(usize, usize, &Object, usize, usize, Vec<u8>)> = vehicles
                .iter()
                .filter(|v| v.2.want.plate == PlateWant::Read)
                .filter_map(|(f, i, o, roi, vcrop)| {
                    let plate = o.out.plate.as_ref()?;
                    let r = pad_roi(&plate.rel, p.plate_pad, 0, 0, 0, roi.w, roi.h);
                    (r.w >= p.min_plate_w && r.h >= p.min_plate_h).then(|| (*f, *i, *o, r.w, r.h, cut_rgb8(vcrop, roi.w, &r)))
                })
                .collect();
            t.crop += ms(at);
            let crops: Vec<Frame> = plates.iter().map(|v| Frame::Rgb8 { w: v.3, h: v.4, data: &v.5 }).collect();
            let at = Instant::now();
            let reads = if crops.is_empty() { vec![] } else { reader.run(&crops)? };
            t.read += ms(at);
            for ((f, i, o, w, h, _), b) in plates.iter().zip(&reads) {
                let at = name(*f, *i);
                let plate = o.out.plate.as_ref().unwrap();
                let Some(a) = &plate.read else {
                    lanes.read.fail(format!("{at}: no read in the pipeline for a {w}x{h} crop"));
                    continue;
                };
                ensure!(plate.read_roi.map(|r| (r.w, r.h)) == Some((*w, *h)), "{at}: read crop {:?} vs {w}x{h}", plate.read_roi);
                lanes.read.compared += 1;
                if a.text != b.text {
                    let note = format!("{at}: \"{}\" ({:.3}) vs \"{}\" ({:.3}), {w}x{h}", a.text, a.mean_conf, b.text, b.mean_conf);
                    if a.mean_conf >= 0.5 && b.mean_conf >= 0.5 {
                        lanes.read.fail(note);
                    } else {
                        lanes.read.allow(note);
                    }
                    continue;
                }
                let s = a.char_conf.iter().zip(&b.char_conf).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                lanes.read.max_score = lanes.read.max_score.max(s);
                if !(s <= 0.05 * loose) {
                    lanes.read.fail(format!("{at}: \"{}\" confidences differ by {s:.4}", a.text));
                }
            }
            for &(f, i, o) in &all {
                if o.out.plate.as_ref().is_some_and(|p| p.read.is_some()) && !plates.iter().any(|v| v.0 == f && v.1 == i) {
                    lanes.read.fail(format!("{}: a read the rules do not ask for", name(f, i)));
                }
            }
        }

        // embeddings on host-cut box crops
        let p = &cfg.person;
        for (model, is_reid) in [(&mut r.reid, true), (&mut r.clip, false)] {
            let Some(model) = model.as_mut() else { continue };
            let (min_h, lane) = if is_reid { (p.min_reid_h, &mut lanes.reid) } else { (p.min_clip_h, &mut lanes.clip) };
            let at = Instant::now();
            let mut who = vec![];
            let mut items = vec![];
            for &(f, i, o) in &all {
                let want = if is_reid { o.want.person.reid } else { o.want.person.clip };
                let roi = person_roi(&o.det, f, imgs[f].w, imgs[f].h).filter(|_| want && o.det.y1 - o.det.y0 >= min_h);
                let theirs = if is_reid { &o.out.person.reid } else { &o.out.person.clip };
                match roi {
                    Some(roi) => {
                        who.push((f, i, theirs));
                        items.push((cut_rgb8(&imgs[f].rgb, imgs[f].w, &roi), roi.w, roi.h, [0, 0, roi.w, roi.h]));
                    }
                    None if theirs.is_some() => lane.fail(format!("{}: a vector the rules do not ask for", name(f, i))),
                    None => {}
                }
            }
            t.crop += ms(at);
            let at = Instant::now();
            let outs = if items.is_empty() { vec![] } else { tensor(model, &items)? };
            *(if is_reid { &mut t.reid } else { &mut t.clip }) += ms(at);
            for ((f, i, ours), out) in who.into_iter().zip(outs) {
                let Output::Vector(v) = out else { bail!("the reference returned no vector") };
                compare_vector(lane, &name(f, i), ours.as_ref(), Some(&v), cpu);
            }
        }

        // pose: the host cuts the pixels the 1.25x window reads; the box keeps its place in it
        if let Some(model) = r.pose.as_mut() {
            let spec = rtmpose_spec();
            let at = Instant::now();
            let mut who = vec![];
            let mut items = vec![];
            for &(f, i, o) in &all {
                let roi = person_roi(&o.det, f, imgs[f].w, imgs[f].h).filter(|_| o.want.person.pose && o.det.y1 - o.det.y0 >= p.min_pose_h);
                let Some(roi) = roi else {
                    if o.out.person.pose.is_some() {
                        lanes.pose.fail(format!("{}: keypoints the rules do not ask for", name(f, i)));
                    }
                    continue;
                };
                let g = window_geom([roi.x0 as f32, roi.y0 as f32, roi.w as f32, roi.h as f32], imgs[f].w, imgs[f].h, spec.width, spec.height, spec.window);
                let cut = Roi { frame: f, x0: g.x0, y0: g.y0, w: g.w, h: g.h };
                let local = [roi.x0 - cut.x0, roi.y0 - cut.y0, roi.w, roi.h];
                let lg = window_geom(local.map(|v| v as f32), cut.w, cut.h, spec.width, spec.height, spec.window);
                who.push((f, i, &o.out.person.pose, cut, lg));
                items.push((cut_rgb8(&imgs[f].rgb, imgs[f].w, &cut), cut.w, cut.h, local));
            }
            t.crop += ms(at);
            let at = Instant::now();
            let outs = if items.is_empty() { vec![] } else { tensor(model, &items)? };
            t.pose += ms(at);
            for ((f, i, ours, cut, g), out) in who.into_iter().zip(outs) {
                let Output::Keypoints(k) = out else { bail!("the reference returned no keypoints") };
                let k: Vec<[f32; 3]> = k.iter().map(|k| { let (x, y) = g.to_frame(k[0], k[1]); [x + cut.x0 as f32, y + cut.y0 as f32, k[2]] }).collect();
                compare_pose(&mut lanes.pose, &name(f, i), ours.as_ref(), Some(&k), (1.0 / g.sx, 1.0 / g.sy), cpu);
            }
        }
        Ok(())
    }

    fn run<G: GpuDev>(a: &Args, device: Device) -> Result<bool> {
        let cfg = config(a)?;
        let imgs: Vec<Img> = a.images.iter().map(|p| ojas_cpu::vit_preprocess::decode_rgb8_path(p).map(|(w, h, rgb)| Img { w, h, rgb }).with_context(|| p.clone())).collect::<Result<_>>()?;
        let models = JoinedModels {
            detector: a.detector.as_deref().filter(|_| !a.cpu_boxes),
            plates: a.finder.as_deref().map(|finder| PlateModels { finder, reader: a.reader.as_deref().unwrap(), dict: a.dict.as_deref().unwrap() }),
            reid: a.reid.as_deref(),
            pose: a.pose.as_deref(),
            clip: a.clip.as_deref(),
        };
        println!("{} images, {} per call; person classes {:?}, vehicle classes {:?}", imgs.len(), a.batch, cfg.person_classes, cfg.vehicle_classes);

        let mut boxes = a.cpu_boxes.then(|| Runtime::new(RuntimeCfg { threads: None, device: Device::Cpu })?.detector(a.detector.as_deref().unwrap(), cfg.detector.clone())).transpose()?;

        let t = Instant::now();
        let mut joined = JoinedPipelineOf::<G>::load(models, &batches(a.max_batch), cfg.clone(), a.device)?;
        println!("joined: loaded in {:.1} s on {}", t.elapsed().as_secs_f64(), G::BACKEND);

        // one pass to warm up (tuning, graph recording), one measured
        let mut results: Vec<Vec<Vec<Object>>> = vec![];
        let mut jt = JoinedTimes::default();
        let mut wall = 0.0;
        for measured in [false, true] {
            for chunk in imgs.chunks(a.batch) {
                let frames: Vec<RgbFrame> = chunk.iter().map(|i| RgbFrame { w: i.w, h: i.h, data: &i.rgb }).collect();
                let given = match boxes.as_mut() {
                    Some(d) => Some(d.run(&chunk.iter().map(|i| Frame::Rgb8 { w: i.w, h: i.h, data: &i.rgb }).collect::<Vec<_>>())?),
                    None => None,
                };
                let dev = joined.upload(&frames)?;
                let t = Instant::now();
                let out = match &given {
                    None => joined.run(&dev)?,
                    Some(dets) => {
                        let reqs: Vec<ObjectReq> = dets.iter().enumerate().flat_map(|(frame, d)| d.iter().map(move |d| (frame, *d))).map(|(frame, bbox)| ObjectReq { frame, bbox, want: joined.default_want(&bbox) }).collect();
                        joined.times.detections = reqs.len();
                        let mut all: Vec<Vec<Object>> = dets.iter().map(|_| vec![]).collect();
                        for (r, out) in reqs.iter().zip(joined.lanes(&dev, &reqs)?) {
                            all[r.frame].push(Object { det: r.bbox, want: r.want, out });
                        }
                        all
                    }
                };
                if measured {
                    wall += t.elapsed().as_secs_f64() * 1e3;
                    add(&mut jt, &joined.times);
                    results.push(out);
                }
            }
        }
        println!("joined: arena {:.0} MiB", joined.arena_bytes() as f64 / (1 << 20) as f64);

        let rt = Runtime::new(RuntimeCfg { threads: None, device: if a.cpu_reference { Device::Cpu } else { device } })?;
        let t = Instant::now();
        let tensor_model = |path: &Option<String>, spec: TensorSpec| path.as_deref().map(|p| rt.model(p, ModelKind::Tensor(spec))).transpose();
        let reference_detector = match boxes.take() {
            Some(d) => d,
            None => rt.detector(a.detector.as_deref().unwrap(), cfg.detector.clone())?,
        };
        let mut reference_models = Reference {
            detector: reference_detector,
            plates: match &a.finder {
                Some(f) => Some((
                    rt.detector(f, DetectorCfg { conf: cfg.plate.plate_conf, iou: cfg.plate.iou, ..Default::default() })?,
                    rt.plate_ocr(a.reader.as_deref().unwrap(), a.dict.as_deref().unwrap(), OcrCfg { height: cfg.reader_height, width: cfg.reader_width, norm: cfg.plate.ocr_norm, bgr: cfg.plate.ocr_bgr, top_k: 0 })?,
                )),
                None => None,
            },
            reid: tensor_model(&a.reid, osnet_spec())?,
            pose: tensor_model(&a.pose, rtmpose_spec())?,
            clip: tensor_model(&a.clip, siglip_spec())?,
        };
        println!("reference: loaded in {:.1} s on {}", t.elapsed().as_secs_f64(), reference_models.detector.backend());
        ensure!(a.cpu_reference || a.cpu_boxes || reference_models.detector.backend() == G::BACKEND, "the reference detector did not load on {}", G::BACKEND);

        let mut lanes = Lanes::default();
        let mut rtimes = RefTimes::default();
        for measured in [false, true] {
            // the warm-up pass costs a processor reference a long time and buys it nothing
            if !measured && a.cpu_reference {
                continue;
            }
            let mut scratch = (RefTimes::default(), Lanes::default());
            for (c, (chunk, ours)) in imgs.chunks(a.batch).zip(&results).enumerate() {
                let (t, l) = if measured { (&mut rtimes, &mut lanes) } else { (&mut scratch.0, &mut scratch.1) };
                reference(&mut reference_models, &cfg, chunk, c * a.batch, ours, a.cpu_reference, !a.cpu_boxes, t, l)?;
            }
        }

        // plates as read
        let mut squat = 0;
        for (f, objs) in results.iter().flatten().enumerate() {
            for (i, o) in objs.iter().enumerate() {
                if let Some(p) = &o.out.plate {
                    squat += p.squat as usize;
                    let text = p.read.as_ref().map_or("(not read)".into(), |r| format!("\"{}\" {:.3}", r.text, r.mean_conf));
                    println!("plate: frame {f} object {i}: score {:.3} {text}{}", p.det.score, if p.squat { " squat" } else { "" });
                }
            }
        }

        println!("differences (pipeline vs {} reference):", if a.cpu_reference { "cpu" } else { G::BACKEND });
        if !a.cpu_boxes {
            lanes.detect.print("detector", "px");
        }
        let rows: [(&str, &str, &Lane, bool); 5] = [
            ("finder", "px", &lanes.find, a.finder.is_some()),
            ("reader", "", &lanes.read, a.reader.is_some()),
            ("reid", "", &lanes.reid, a.reid.is_some()),
            ("pose", "px", &lanes.pose, a.pose.is_some()),
            ("clip", "", &lanes.clip, a.clip.is_some()),
        ];
        for (name, unit, lane, loaded) in rows {
            if loaded {
                lane.print(name, unit);
                if lane.compared == 0 {
                    println!("      note: nothing to compare on these images");
                }
            }
        }
        println!("squat plates left to the caller's two-row retry: {squat}");

        println!("ms over all {} images (second pass):", imgs.len());
        println!("  stage       crops      joined   reference");
        let r = &rtimes;
        let rows = [
            ("upload", imgs.len(), jt.upload, None),
            ("detect", imgs.len(), jt.detect, Some(r.detect)),
            ("host crops", 0, 0.0, Some(r.crop)),
            ("finder", jt.find_crops, jt.find, Some(r.find)),
            ("reader", jt.read_crops, jt.read, Some(r.read)),
            ("reid", jt.reid_crops, jt.reid, Some(r.reid)),
            ("pose", jt.pose_crops, jt.pose, Some(r.pose)),
            ("clip", jt.clip_crops, jt.clip, Some(r.clip)),
        ];
        for (name, n, j, rf) in rows {
            println!("  {name:<11} {n:>5} {j:>11.2} {:>11}", rf.map_or("in stages".into(), |v| format!("{v:.2}")));
        }
        let total = r.detect + r.crop + r.find + r.read + r.reid + r.pose + r.clip;
        println!("  total after upload {:>11.2} {total:>11.2}   ({} detections)", wall, jt.detections);

        let all = [&lanes.detect, &lanes.find, &lanes.read, &lanes.reid, &lanes.pose, &lanes.clip];
        let mut failures: usize = all.iter().map(|l| l.failures).sum();
        // the processor reference tolerates a few far keypoints
        if a.cpu_reference && lanes.pose.far * 200 > lanes.pose.points.max(1) {
            println!("pose: {} of {} keypoints over a bound, more than 0.5 %", lanes.pose.far, lanes.pose.points);
            failures += 1;
        }
        if jt.detections == 0 {
            println!("no detections: nothing was checked");
            failures += 1;
        }
        println!("joined_gate: {}", if failures == 0 { "PASS".into() } else { format!("FAIL ({failures})") });
        Ok(failures == 0)
    }
}
