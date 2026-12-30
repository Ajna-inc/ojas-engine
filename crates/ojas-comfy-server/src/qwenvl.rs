//! The Qwen2.5-VL picture preprocessing the picture-aware text encoders read: the picture is resized to a
//! multiple of 28 pixels in each direction within a range of areas, normalised, and cut into patches of
//! 14x14 pixels (two frames deep, a picture repeated), ordered so that the 2x2 patches the vision tower merges
//! are neighbours. Written from the model's published preprocessing description; checked against a stock
//! install's own function in `tests/qwenvl.rs`.

use crate::resample::{self, Method};
use crate::value::Image;

pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
pub const TEMPORAL: usize = 2;
/// Values in one patch row: 3 colours x 2 frames x 14 x 14.
pub const ROW: usize = 3 * TEMPORAL * PATCH * PATCH;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// The size the picture is resized to (height, width).
pub fn smart_resize(h: usize, w: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let f = (PATCH * MERGE) as f64;
    let (hf, wf) = (h as f64, w as f64);
    let round = |v: f64| ((v / f).round_ties_even() * f).max(f);
    let (mut hb, mut wb) = (round(hf), round(wf));
    if hb * wb > max_pixels as f64 {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        hb = ((hf / beta / f).floor() * f).max(f);
        wb = ((wf / beta / f).floor() * f).max(f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    (hb as usize, wb as usize)
}

/// Patches of one picture (`[h][w][3]`, 0..1): `grid` is `[t, h, w]` in patches and the rows are `[t*h*w][1176]`.
pub fn patches(img: &Image, min_pixels: usize, max_pixels: usize) -> ([usize; 3], Vec<f32>) {
    let (rh, rw) = smart_resize(img.h, img.w, min_pixels, max_pixels);
    // planes of the first batch item, resized
    let mut planes = vec![0f32; 3 * img.h * img.w];
    for p in 0..img.h * img.w {
        for c in 0..3 {
            planes[c * img.h * img.w + p] = img.data[p * img.c + c.min(img.c - 1)];
        }
    }
    let px = resample::resize(&planes, 3, img.h, img.w, rh, rw, Method::Bilinear);
    let (gh, gw) = (rh / PATCH, rw / PATCH);
    let mut out = Vec::with_capacity(gh * gw * ROW);
    // row order: blocks of 2x2 patches, row-major over the blocks, the patch inside a block row-major
    for by in 0..gh / MERGE {
        for bx in 0..gw / MERGE {
            for my in 0..MERGE {
                for mx in 0..MERGE {
                    let (py, px0) = ((by * MERGE + my) * PATCH, (bx * MERGE + mx) * PATCH);
                    for c in 0..3 {
                        for _t in 0..TEMPORAL {
                            for y in 0..PATCH {
                                for x in 0..PATCH {
                                    out.push((px[(c * rh + py + y) * rw + px0 + x] - MEAN[c]) / STD[c]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    ([1, gh, gw], out)
}
