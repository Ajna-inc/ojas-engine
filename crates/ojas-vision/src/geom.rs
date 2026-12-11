//! Box and crop geometry shared by the device pipelines and their host-side references: which
//! pixels each lane cuts for a box, and how results found inside a crop map back to the frame.
//! Pure arithmetic, built without any GPU backend.

use crate::yolo::Detection;

/// A rectangle of one frame (pixels, clipped by the caller).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Roi {
    pub frame: usize,
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

impl Roi {
    /// The whole of a `w` x `h` frame.
    pub fn whole(frame: usize, w: usize, h: usize) -> Roi {
        Roi { frame, x0: 0, y0: 0, w, h }
    }
}

/// Pad box `d` by `pad` of its size on every side, truncate the low corner, ceil the high one
/// and clip to a `w` x `h` region whose origin in the frame is `(ox, oy)`; `d` is relative to
/// that origin, the result is in frame pixels. A box wholly outside gives an empty ROI.
pub fn pad_roi(d: &Detection, pad: f32, frame: usize, ox: usize, oy: usize, w: usize, h: usize) -> Roi {
    let pw = (d.x1 - d.x0) * pad;
    let ph = (d.y1 - d.y0) * pad;
    let x0 = ((d.x0 - pw).max(0.0) as usize).min(w);
    let y0 = ((d.y0 - ph).max(0.0) as usize).min(h);
    let x1 = ((d.x1 + pw).ceil().max(0.0) as usize).min(w);
    let y1 = ((d.y1 + ph).ceil().max(0.0) as usize).min(h);
    Roi { frame, x0: ox + x0, y0: oy + y0, w: x1.saturating_sub(x0), h: y1.saturating_sub(y0) }
}

/// The crop the person lanes cut for a box in a `fw` x `fh` frame: the box on whole pixels,
/// clipped to the frame, at least one pixel each way. None for a frame under 2 pixels.
pub fn person_roi(b: &Detection, frame: usize, fw: usize, fh: usize) -> Option<Roi> {
    if fw < 2 || fh < 2 {
        return None;
    }
    let x0 = b.x0.max(0.0).min(fw as f32 - 2.0);
    let y0 = b.y0.max(0.0).min(fh as f32 - 2.0);
    let x1 = b.x1.min(fw as f32).max(x0 + 1.0);
    let y1 = b.y1.min(fh as f32).max(y0 + 1.0);
    let (x0, y0) = (x0 as usize, y0 as usize);
    let (w, h) = ((x1.ceil() as usize).min(fw) - x0, (y1.ceil() as usize).min(fh) - y0);
    (w > 0 && h > 0).then_some(Roi { frame, x0, y0, w, h })
}

/// A box relative to the origin `(ox, oy)` of a crop, in frame pixels.
pub fn offset_box(d: &Detection, ox: usize, oy: usize) -> Detection {
    let mut o = *d;
    let (ox, oy) = (ox as f32, oy as f32);
    o.x0 += ox;
    o.x1 += ox;
    o.y0 += oy;
    o.y1 += oy;
    if let Some(k) = &mut o.keypoints {
        for p in k.iter_mut() {
            p[0] += ox;
            p[1] += oy;
        }
    }
    o
}

/// A plate crop narrower than this (width / height) may hold two rows of characters.
pub const SQUAT_ASPECT: f32 = 2.6;

/// Whether a `w` x `h` plate crop is squat (see [`SQUAT_ASPECT`]).
pub fn is_squat(w: usize, h: usize) -> bool {
    h > 0 && (w as f32 / h as f32) < SQUAT_ASPECT
}

/// Copy the pixels of `r` out of a packed RGB8 frame `w` pixels wide (host references of the
/// device crops).
pub fn cut_rgb8(rgb: &[u8], w: usize, r: &Roi) -> Vec<u8> {
    let mut out = Vec::with_capacity(r.w * r.h * 3);
    for y in r.y0..r.y0 + r.h {
        out.extend_from_slice(&rgb[(y * w + r.x0) * 3..(y * w + r.x0 + r.w) * 3]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pre::{letterbox_geom, window_geom, window_into, ChanNorm, OcrNorm, Window};
    use crate::yolo;

    fn bx(x0: f32, y0: f32, x1: f32, y1: f32) -> Detection {
        Detection { class: 0, score: 1.0, x0, y0, x1, y1, keypoints: None }
    }

    #[test]
    fn pad_roi_pads_truncates_and_ceils() {
        // 100x50 box padded 10 %: 10 and 5 pixels each side
        let r = pad_roi(&bx(200.5, 100.5, 300.5, 150.5), 0.10, 3, 0, 0, 1000, 1000);
        assert_eq!(r, Roi { frame: 3, x0: 190, y0: 95, w: 121, h: 61 });
    }

    #[test]
    fn pad_roi_clips_to_the_region_not_the_frame() {
        // a plate at the right edge of a 120x80 vehicle crop whose origin is (500, 300)
        let r = pad_roi(&bx(100.0, 70.0, 120.0, 80.0), 0.10, 0, 500, 300, 120, 80);
        assert_eq!(r, Roi { frame: 0, x0: 598, y0: 369, w: 22, h: 11 });
        assert!(r.x0 + r.w <= 620 && r.y0 + r.h <= 380);
        // and at the top-left corner
        let r = pad_roi(&bx(0.0, 0.0, 30.0, 10.0), 0.10, 0, 500, 300, 120, 80);
        assert_eq!(r, Roi { frame: 0, x0: 500, y0: 300, w: 33, h: 11 });
    }

    #[test]
    fn pad_roi_outside_the_region_is_empty_and_inside_it() {
        let r = pad_roi(&bx(200.0, 200.0, 210.0, 210.0), 0.1, 0, 7, 9, 50, 40);
        assert_eq!((r.w, r.h), (0, 0));
        assert!(r.x0 <= 57 && r.y0 <= 49);
        let r = pad_roi(&bx(-30.0, -30.0, -20.0, -20.0), 0.1, 0, 7, 9, 50, 40);
        assert_eq!((r.w, r.h), (0, 0));
    }

    #[test]
    fn person_roi_is_always_inside_the_frame() {
        assert_eq!(person_roi(&bx(10.5, 20.5, 30.2, 80.9), 1, 100, 100), Some(Roi { frame: 1, x0: 10, y0: 20, w: 21, h: 61 }));
        assert_eq!(person_roi(&bx(-5.0, -5.0, 500.0, 500.0), 0, 100, 60), Some(Roi { frame: 0, x0: 0, y0: 0, w: 100, h: 60 }));
        // degenerate and outside boxes still give a legal crop
        for b in [bx(200.0, 200.0, 210.0, 210.0), bx(50.0, 50.0, 40.0, 40.0), bx(-20.0, -20.0, -10.0, -10.0)] {
            let r = person_roi(&b, 0, 100, 60).unwrap();
            assert!(r.w >= 1 && r.h >= 1 && r.x0 + r.w <= 100 && r.y0 + r.h <= 60, "{r:?}");
        }
        assert_eq!(person_roi(&bx(0.0, 0.0, 1.0, 1.0), 0, 1, 1), None);
    }

    #[test]
    fn plate_box_maps_back_to_frame_pixels() {
        let vehicle = bx(400.0, 200.0, 700.0, 440.0);
        let v = pad_roi(&vehicle, 0.03, 0, 0, 0, 1920, 1080);
        assert_eq!(v, Roi { frame: 0, x0: 391, y0: 192, w: 318, h: 256 });
        // a plate as the finder reports it: relative to the vehicle crop
        let rel = bx(100.0, 180.0, 200.0, 210.0);
        let det = offset_box(&rel, v.x0, v.y0);
        assert_eq!((det.x0, det.y0, det.x1, det.y1), (491.0, 372.0, 591.0, 402.0));
        // the read crop: padded 10 % inside the vehicle crop, in frame pixels
        let read = pad_roi(&rel, 0.10, 0, v.x0, v.y0, v.w, v.h);
        assert_eq!(read, Roi { frame: 0, x0: 481, y0: 369, w: 120, h: 36 });
    }

    #[test]
    fn letterbox_inverse_recovers_crop_pixels() {
        // the plate finder's 384 letterbox of vehicle crops of many shapes
        for &(w, h) in &[(318usize, 256usize), (40, 400), (900, 41), (384, 384), (57, 91), (1280, 720)] {
            let (lb, nw, nh) = letterbox_geom(w, h, 384);
            assert!(lb.pad_x + nw <= 384 && lb.pad_y + nh <= 384);
            for &(fx, fy) in &[(0.0f32, 0.0f32), (w as f32 / 3.0, h as f32 / 2.0), (w as f32, h as f32)] {
                let (mx, my) = (fx * lb.scale + lb.pad_x as f32, fy * lb.scale + lb.pad_y as f32);
                let (bx_, by_) = lb.to_frame(mx, my);
                assert!((bx_ - fx).abs() < 1e-2 && (by_ - fy).abs() < 1e-2, "{w}x{h}: ({fx},{fy}) -> ({bx_},{by_})");
            }
            // boxes reaching into the padding are clipped to the crop
            let mut d = vec![bx(-10.0, -10.0, 400.0, 400.0)];
            yolo::to_frame(&mut d, &lb);
            assert_eq!((d[0].x0, d[0].y0, d[0].x1, d[0].y1), (0.0, 0.0, w as f32, h as f32));
        }
    }

    /// A host reference of the 1.25x window can be fed just the frame pixels the window reads:
    /// on that cut, with the box shifted by its origin, the geometry and the input are the same.
    #[test]
    fn window_on_a_cut_region_equals_window_on_the_frame() {
        let (fw, fh, tw, th) = (320usize, 240usize, 192usize, 256usize);
        let rgb: Vec<u8> = (0..fw * fh * 3).map(|i| (i * 7 % 251) as u8).collect();
        let window = Window::Around { scale: 1.25 };
        let norm = ChanNorm::of(OcrNorm::Unit);
        let mut seed = 12345u32;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % n
        };
        for case in 0..3000 {
            let (w, h) = (1 + rnd(120), 1 + rnd(200));
            let (x0, y0) = (rnd(fw - w), rnd(fh - h));
            let b = [x0 as f32, y0 as f32, w as f32, h as f32];
            let g = window_geom(b, fw, fh, tw, th, window);
            let cut = Roi { frame: 0, x0: g.x0, y0: g.y0, w: g.w, h: g.h };
            assert!(cut.x0 <= x0 && cut.y0 <= y0 && cut.x0 + cut.w >= x0 + w && cut.y0 + cut.h >= y0 + h, "{b:?}: {cut:?}");
            let local = [(x0 - cut.x0) as f32, (y0 - cut.y0) as f32, w as f32, h as f32];
            let c = window_geom(local, cut.w, cut.h, tw, th, window);
            assert_eq!((c.x0, c.y0, c.w, c.h, c.nw, c.nh, c.left, c.top), (0, 0, g.w, g.h, g.nw, g.nh, g.left, g.top), "{b:?}");
            // keypoints map to the same frame pixel either way
            let (ax, ay) = g.to_frame(96.0, 128.0);
            let (cx, cy) = c.to_frame(96.0, 128.0);
            assert!((ax - cx - cut.x0 as f32).abs() < 1e-3 && (ay - cy - cut.y0 as f32).abs() < 1e-3);
            if case % 300 == 0 {
                let (mut a, mut z) = (vec![0.0; 3 * tw * th], vec![0.0; 3 * tw * th]);
                window_into(&rgb, fw, fh, &g, tw, th, &norm, 0, false, &mut a);
                window_into(&cut_rgb8(&rgb, fw, &cut), cut.w, cut.h, &c, tw, th, &norm, 0, false, &mut z);
                assert_eq!(a, z);
            }
        }
    }

    #[test]
    fn squat_plates() {
        assert!(is_squat(100, 50));
        assert!(!is_squat(130, 50));
        assert!(!is_squat(200, 40));
        assert!(!is_squat(10, 0));
    }

    #[test]
    fn cut_copies_the_rectangle() {
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| i as u8).collect(); // 4x3
        assert_eq!(cut_rgb8(&rgb, 4, &Roi { frame: 0, x0: 1, y0: 1, w: 2, h: 2 }), [&rgb[15..21], &rgb[27..33]].concat());
    }
}
