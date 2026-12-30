//! Resampling of planes (latents, pictures, masks): the interpolation modes of the frontend's
//! upscale nodes. Written from the published definitions of each mode (pixel-centre alignment, no
//! antialiasing) and checked against recorded stock output in `tests/nodes_image.rs`.

use anyhow::{bail, Result};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Method {
    NearestExact,
    Bilinear,
    Area,
    Bicubic,
    /// Lanczos with a window of 3, widened when shrinking, on 8-bit values (the way pictures are resized by the image libraries; used on pictures, not latents).
    Lanczos,
}

impl Method {
    pub fn parse(s: &str) -> Result<Method> {
        Ok(match s {
            "nearest-exact" => Method::NearestExact,
            "bilinear" => Method::Bilinear,
            "area" => Method::Area,
            "bicubic" => Method::Bicubic,
            "lanczos" => Method::Lanczos,
            other => bail!("the upscale method '{other}' is not implemented yet (nearest-exact, bilinear, area, bicubic, lanczos are)"),
        })
    }
}

fn cubic(x: f32) -> f32 {
    // cubic convolution with a = -0.75
    let a = -0.75f32;
    let x = x.abs();
    if x <= 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

/// Resizes `planes` planes of `h x w` to `dh x dw`. `data` is `[planes][h][w]`.
pub fn resize(data: &[f32], planes: usize, h: usize, w: usize, dh: usize, dw: usize, m: Method) -> Vec<f32> {
    if m == Method::Lanczos {
        return lanczos(data, planes, h, w, dh, dw);
    }
    let mut out = vec![0f32; planes * dh * dw];
    let (sy, sx) = (h as f32 / dh as f32, w as f32 / dw as f32);
    for p in 0..planes {
        let src = &data[p * h * w..(p + 1) * h * w];
        let dst = &mut out[p * dh * dw..(p + 1) * dh * dw];
        for y in 0..dh {
            for x in 0..dw {
                dst[y * dw + x] = match m {
                    Method::NearestExact => {
                        let iy = (((y as f32 + 0.5) * sy).floor() as usize).min(h - 1);
                        let ix = (((x as f32 + 0.5) * sx).floor() as usize).min(w - 1);
                        src[iy * w + ix]
                    }
                    Method::Bilinear => {
                        let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
                        let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
                        let (y0, x0) = ((fy.floor() as usize).min(h - 1), (fx.floor() as usize).min(w - 1));
                        let (y1, x1) = ((y0 + 1).min(h - 1), (x0 + 1).min(w - 1));
                        let (ly, lx) = (fy - y0 as f32, fx - x0 as f32);
                        let top = src[y0 * w + x0] * (1.0 - lx) + src[y0 * w + x1] * lx;
                        let bot = src[y1 * w + x0] * (1.0 - lx) + src[y1 * w + x1] * lx;
                        top * (1.0 - ly) + bot * ly
                    }
                    Method::Area => {
                        let (y0, y1) = ((y * h) / dh, ((y + 1) * h + dh - 1) / dh);
                        let (x0, x1) = ((x * w) / dw, ((x + 1) * w + dw - 1) / dw);
                        let mut s = 0.0;
                        for yy in y0..y1 {
                            for xx in x0..x1 {
                                s += src[yy * w + xx];
                            }
                        }
                        s / ((y1 - y0) * (x1 - x0)) as f32
                    }
                    Method::Lanczos => unreachable!(),
                    Method::Bicubic => {
                        let fy = (y as f32 + 0.5) * sy - 0.5;
                        let fx = (x as f32 + 0.5) * sx - 0.5;
                        let (y0, x0) = (fy.floor(), fx.floor());
                        let (ly, lx) = (fy - y0, fx - x0);
                        let mut s = 0.0;
                        for j in -1..=2i32 {
                            let wy = cubic(j as f32 - ly);
                            let yy = (y0 as i32 + j).clamp(0, h as i32 - 1) as usize;
                            for i in -1..=2i32 {
                                let wx = cubic(i as f32 - lx);
                                let xx = (x0 as i32 + i).clamp(0, w as i32 - 1) as usize;
                                s += src[yy * w + xx] * wy * wx;
                            }
                        }
                        s
                    }
                };
            }
        }
    }
    out
}

/// Crops the planes to the aspect ratio of the target, centred (the "center" crop of the upscale nodes):
/// the same number of rows or columns, rounded, is cut from both sides.
pub fn center_crop(data: &[f32], planes: usize, h: usize, w: usize, dh: usize, dw: usize) -> (Vec<f32>, usize, usize) {
    let (old, new) = (w as f64 / h as f64, dw as f64 / dh as f64);
    let (mut x, mut y) = (0usize, 0usize);
    if old > new {
        x = ((w as f64 - w as f64 * (new / old)) / 2.0).round_ties_even() as usize;
    } else if old < new {
        y = ((h as f64 - h as f64 * (old / new)) / 2.0).round_ties_even() as usize;
    }
    let (ch, cw) = (h - 2 * y, w - 2 * x);
    let mut out = Vec::with_capacity(planes * ch * cw);
    for p in 0..planes {
        for yy in y..y + ch {
            out.extend_from_slice(&data[p * h * w + yy * w + x..p * h * w + yy * w + x + cw]);
        }
    }
    (out, ch, cw)
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let p = std::f64::consts::PI * x;
        p.sin() / p
    }
}

/// Weights of each output position over the input positions: (first input index, weights).
fn lanczos_taps(n_in: usize, n_out: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = n_in as f64 / n_out as f64;
    let filter_scale = scale.max(1.0);
    let support = 3.0 * filter_scale;
    (0..n_out)
        .map(|o| {
            let centre = (o as f64 + 0.5) * scale;
            let lo = ((centre - support + 0.5).floor().max(0.0)) as usize;
            let hi = (((centre + support + 0.5).floor()) as usize).min(n_in);
            let mut w: Vec<f64> = (lo..hi)
                .map(|i| {
                    let x = (i as f64 + 0.5 - centre) / filter_scale;
                    if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }
                })
                .collect();
            let sum: f64 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= sum);
            (lo, w)
        })
        .collect()
}

fn lanczos(data: &[f32], planes: usize, h: usize, w: usize, dh: usize, dw: usize) -> Vec<f32> {
    let q = |v: f64| (v * 255.0).clamp(0.0, 255.0);
    let (tx, ty) = (lanczos_taps(w, dw), lanczos_taps(h, dh));
    let mut out = vec![0f32; planes * dh * dw];
    for p in 0..planes {
        let src = &data[p * h * w..(p + 1) * h * w];
        // horizontal pass (rounded to 8 bits like the library's intermediate), then vertical
        let mut mid = vec![0f64; h * dw];
        for y in 0..h {
            for (x, (lo, wt)) in tx.iter().enumerate() {
                let v: f64 = wt.iter().enumerate().map(|(k, wk)| wk * q(src[y * w + lo + k] as f64)).sum();
                mid[y * dw + x] = v.round().clamp(0.0, 255.0);
            }
        }
        for (y, (lo, wt)) in ty.iter().enumerate() {
            for x in 0..dw {
                let v: f64 = wt.iter().enumerate().map(|(k, wk)| wk * mid[(lo + k) * dw + x]).sum();
                out[p * dh * dw + y * dw + x] = (v.round().clamp(0.0, 255.0) / 255.0) as f32;
            }
        }
    }
    out
}
