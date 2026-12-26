//! Instance segmentation with Ultralytics `-seg` exports (YOLOv8 / 9 / 11): two outputs,
//! `[1, 4 + nc + nm, A]` (box, class scores, `nm` mask coefficients per anchor) and the
//! prototype masks `[1, nm, mh, mw]`. A detection's mask is `sigmoid(coef . proto)`,
//! cut to its box, stretched over the letterboxed picture and read back at frame
//! pixels; the same rules as Ultralytics' `process_mask` + `scale_masks`, except that
//! the two bilinear stretches are one (prototype grid straight to frame pixels).

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::onnx::OnnxModel;

use crate::pre::Letterbox;
use crate::yolo::{DecodeCfg, Detection};
use crate::{exec_cpu, import, passes, pre, Device, Frame};

/// One instance: its box and class (frame pixels) and its mask inside the integer box
/// `[x0, x0 + w) x [y0, y0 + h)`, row-major, 1 = inside the object.
#[derive(Debug, Clone)]
pub struct SegInstance {
    pub det: Detection,
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
    pub mask: Vec<u8>,
}

/// Decode a `-seg` head. `pred` is `[4 + nc + nm, anchors]` (as exported), `proto` is `[nm, mh, mw]`.
#[allow(clippy::too_many_arguments)]
pub fn decode_seg(pred: &[f32], nc: usize, nm: usize, anchors: usize, proto: &[f32], mh: usize, mw: usize, cfg: &DecodeCfg, lb: &Letterbox) -> Vec<SegInstance> {
    debug_assert_eq!(pred.len(), (4 + nc + nm) * anchors);
    debug_assert_eq!(proto.len(), nm * mh * mw);
    let class_ok = |c: usize| cfg.classes.as_ref().is_none_or(|cs| cs.contains(&(c as u16)));
    let mut cand: Vec<(Detection, usize)> = Vec::new();
    for a in 0..anchors {
        let (mut best, mut best_s) = (0usize, -1.0f32);
        for c in 0..nc {
            let s = pred[(4 + c) * anchors + a];
            if s > best_s && class_ok(c) {
                best_s = s;
                best = c;
            }
        }
        if best_s < cfg.conf {
            continue;
        }
        let (cx, cy, w, h) = (pred[a], pred[anchors + a], pred[2 * anchors + a], pred[3 * anchors + a]);
        cand.push((Detection { class: best as u16, score: best_s, x0: cx - w / 2.0, y0: cy - h / 2.0, x1: cx + w / 2.0, y1: cy + h / 2.0, keypoints: None }, a));
    }
    // greedy NMS, as `yolo::nms` (score descending, then anchor order)
    let mut order: Vec<usize> = (0..cand.len()).collect();
    order.sort_by(|&a, &b| cand[b].0.score.partial_cmp(&cand[a].0.score).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut keep: Vec<usize> = Vec::new();
    'next: for &i in &order {
        if keep.len() >= cfg.max_det {
            break;
        }
        for &k in &keep {
            if (cfg.class_agnostic_nms || cand[k].0.class == cand[i].0.class) && cand[k].0.iou(&cand[i].0) > cfg.iou {
                continue 'next;
            }
        }
        keep.push(i);
    }
    keep.iter().map(|&i| instance(pred, nc, nm, anchors, proto, mh, mw, cand[i].1, cand[i].0, lb)).collect()
}

/// The instance of anchor `a` whose box (letterboxed model pixels) is `det_m`.
#[allow(clippy::too_many_arguments)]
pub fn instance(pred: &[f32], nc: usize, nm: usize, anchors: usize, proto: &[f32], mh: usize, mw: usize, a: usize, det_m: Detection, lb: &Letterbox) -> SegInstance {
    let ratio_w = mw as f32 / lb.target as f32;
    let ratio_h = mh as f32 / lb.target as f32;
    let coef: Vec<f32> = (0..nm).map(|k| pred[(4 + nc + k) * anchors + a]).collect();
    // box on the prototype grid (crop rule: cells whose index is inside [x0, x1) x [y0, y1))
    let (bx0, bx1) = (det_m.x0 * ratio_w, det_m.x1 * ratio_w);
    let (by0, by1) = (det_m.y0 * ratio_h, det_m.y1 * ratio_h);
    let mut det = det_m;
    let (fx0, fy0) = lb.to_frame(det.x0, det.y0);
    let (fx1, fy1) = lb.to_frame(det.x1, det.y1);
    det.x0 = fx0.clamp(0.0, lb.frame_w as f32);
    det.y0 = fy0.clamp(0.0, lb.frame_h as f32);
    det.x1 = fx1.clamp(0.0, lb.frame_w as f32);
    det.y1 = fy1.clamp(0.0, lb.frame_h as f32);
    let (ix0, iy0) = (det.x0.floor() as usize, det.y0.floor() as usize);
    let (ix1, iy1) = ((det.x1.ceil() as usize).min(lb.frame_w), (det.y1.ceil() as usize).min(lb.frame_h));
    let (w, h) = (ix1.saturating_sub(ix0), iy1.saturating_sub(iy0));
    if w == 0 || h == 0 {
        return SegInstance { det, x0: ix0, y0: iy0, w: 0, h: 0, mask: vec![] };
    }
    // logits of the prototype cells a bilinear read of this box can touch
    let gx = |fx: f32| ((fx + 0.5) * lb.scale + lb.pad_x as f32) * ratio_w - 0.5;
    let gy = |fy: f32| ((fy + 0.5) * lb.scale + lb.pad_y as f32) * ratio_h - 0.5;
    let cx0 = (gx(ix0 as f32).floor().max(0.0) as usize).min(mw - 1);
    let cx1 = ((gx(ix1 as f32).ceil().max(0.0) as usize) + 1).min(mw);
    let cy0 = (gy(iy0 as f32).floor().max(0.0) as usize).min(mh - 1);
    let cy1 = ((gy(iy1 as f32).ceil().max(0.0) as usize) + 1).min(mh);
    let (gw, gh) = (cx1 - cx0, cy1 - cy0);
    let mut grid = vec![0.0f32; gw * gh];
    for k in 0..nm {
        let c = coef[k];
        let pk = &proto[k * mh * mw..(k + 1) * mh * mw];
        for y in 0..gh {
            let row = &pk[(cy0 + y) * mw + cx0..(cy0 + y) * mw + cx0 + gw];
            for (g, &p) in grid[y * gw..(y + 1) * gw].iter_mut().zip(row) {
                *g += c * p;
            }
        }
    }
    for y in 0..gh {
        for x in 0..gw {
            let (px, py) = ((cx0 + x) as f32, (cy0 + y) as f32);
            if !(px >= bx0 && px < bx1 && py >= by0 && py < by1) {
                grid[y * gw + x] = 0.0;
            }
        }
    }
    let at = |x: isize, y: isize| -> f32 {
        let xi = x.clamp(0, mw as isize - 1) as usize;
        let yi = y.clamp(0, mh as isize - 1) as usize;
        if xi < cx0 || xi >= cx1 || yi < cy0 || yi >= cy1 {
            0.0
        } else {
            grid[(yi - cy0) * gw + (xi - cx0)]
        }
    };
    let mut mask = vec![0u8; w * h];
    for y in 0..h {
        let sy = gy((iy0 + y) as f32);
        let (y0, ty) = (sy.floor(), sy - sy.floor());
        for x in 0..w {
            let sx = gx((ix0 + x) as f32);
            let (x0, tx) = (sx.floor(), sx - sx.floor());
            let (xi, yi) = (x0 as isize, y0 as isize);
            let v = (at(xi, yi) * (1.0 - tx) + at(xi + 1, yi) * tx) * (1.0 - ty) + (at(xi, yi + 1) * (1.0 - tx) + at(xi + 1, yi + 1) * tx) * ty;
            mask[y * w + x] = u8::from(v > 0.0);
        }
    }
    SegInstance { det, x0: ix0, y0: iy0, w, h, mask }
}

/// A `-seg` model: boxes and masks on the CPU or a CUDA card.
pub struct Segmenter {
    graph: crate::ir::Graph,
    exec: exec_cpu::CpuExecutor,
    cfg: crate::DetectorCfg,
    target: usize,
    nc: usize,
    nm: usize,
    anchors: usize,
    mh: usize,
    mw: usize,
    /// graph output indices of (pred, proto)
    outs: (usize, usize),
    input_buf: Vec<f32>,
    scratch: Vec<u8>,
    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    gpu: Option<crate::gpu_models::AnyGpuSeg>,
}

impl Segmenter {
    pub(crate) fn load(path: &str, cfg: crate::DetectorCfg, threads: usize, device: Device) -> Result<Segmenter> {
        let model: OnnxModel = ojas_formats::onnx::load(path)?;
        let binds = crate::bind_input_dims(&model, 1, None, None)?;
        let mut graph = import(&model, &binds).with_context(|| format!("importing {path}"))?;
        passes::optimize(&mut graph);
        ensure!(graph.inputs.len() == 1 && graph.outputs.len() == 2, "segmenter: expected one input and two outputs (head + prototypes)");
        let ishape = graph.shape(graph.inputs[0]).to_vec();
        ensure!(ishape.len() == 4 && ishape[0] == 1 && ishape[1] == 3 && ishape[2] == ishape[3], "segmenter: unsupported input shape {ishape:?}");
        let (s0, s1) = (graph.shape(graph.outputs[0]).to_vec(), graph.shape(graph.outputs[1]).to_vec());
        let (pi, qi) = if s0.len() == 3 && s1.len() == 4 { (0, 1) } else if s1.len() == 3 && s0.len() == 4 { (1, 0) } else { bail!("segmenter: outputs {s0:?} {s1:?} are not a head [1,4+nc+nm,A] and prototypes [1,nm,H,W]") };
        let (ps, qs) = (graph.shape(graph.outputs[pi]).to_vec(), graph.shape(graph.outputs[qi]).to_vec());
        let nm = qs[1];
        ensure!(ps[0] == 1 && qs[0] == 1 && ps[1] > 4 + nm, "segmenter: head {ps:?} vs prototypes {qs:?}");
        let exec = exec_cpu::CpuExecutor::new(&graph, threads);
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        let gpu = crate::gpu_models::AnyGpuSeg::load(&model, device, (pi, qi))?;
        #[cfg(not(any(feature = "cuda", feature = "vulkan")))]
        let _ = device;
        Ok(Segmenter {
            graph,
            exec,
            cfg,
            target: ishape[3],
            nc: ps[1] - 4 - nm,
            nm,
            anchors: ps[2],
            mh: qs[2],
            mw: qs[3],
            outs: (pi, qi),
            input_buf: vec![0.0; 3 * ishape[3] * ishape[3]],
            scratch: Vec::new(),
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            gpu,
        })
    }

    pub fn backend(&self) -> &'static str {
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        if let Some(g) = &self.gpu {
            return g.backend();
        }
        "cpu"
    }

    pub fn classes(&self) -> usize {
        self.nc
    }

    pub fn input_size(&self) -> usize {
        self.target
    }

    /// The raw outputs `(head [4+nc+nm, A], prototypes [nm, mh, mw])` of one picture and its letterbox.
    pub fn forward(&mut self, frame: &Frame) -> Result<(Vec<f32>, Vec<f32>, Letterbox)> {
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        if let Some(g) = self.gpu.as_mut() {
            return g.run(frame);
        }
        let (w, h) = frame.dims();
        let mut scratch = std::mem::take(&mut self.scratch);
        let rgb = frame.packed(&mut scratch)?;
        let lb = pre::letterbox_rgb8_into(rgb, w, h, self.target, &mut self.input_buf);
        let input = std::mem::take(&mut self.input_buf);
        let outs = self.exec.run(&self.graph, &[&input]);
        self.input_buf = input;
        self.scratch = scratch;
        let mut outs = outs?;
        let proto = std::mem::take(&mut outs[self.outs.1]);
        let pred = std::mem::take(&mut outs[self.outs.0]);
        Ok((pred, proto, lb))
    }

    /// Instances of each picture: boxes, classes, scores and masks in frame pixels.
    pub fn run(&mut self, frames: &[Frame]) -> Result<Vec<Vec<SegInstance>>> {
        let dc = DecodeCfg { conf: self.cfg.conf, iou: self.cfg.iou, max_det: self.cfg.max_det, classes: self.cfg.classes.clone(), class_agnostic_nms: self.cfg.class_agnostic_nms };
        let mut all = Vec::with_capacity(frames.len());
        for f in frames {
            let (pred, proto, lb) = self.forward(f)?;
            all.push(decode_seg(&pred, self.nc, self.nm, self.anchors, &proto, self.mh, self.mw, &dc, &lb));
        }
        Ok(all)
    }
}
