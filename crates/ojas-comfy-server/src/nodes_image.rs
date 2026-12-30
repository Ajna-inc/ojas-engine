//! Picture and mask nodes: scaling, batching, masks and outpainting. The semantics are those of
//! ComfyUI's public node documentation and observed behaviour (each is checked against recorded
//! stock output in `tests/nodes_image.rs`); no ComfyUI code is used.

use crate::nodes::*;
use crate::resample::{self, Method};
use crate::value::*;
use anyhow::{bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::sync::Arc;

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "LoadImageMask", def: def_load_mask, run: run_load_mask, stamp: Some(stamp_img) },
        Spec { name: "ImageScale", def: def_scale, run: run_scale, stamp: None },
        Spec { name: "ImageScaleBy", def: def_scale_by, run: run_scale_by, stamp: None },
        Spec { name: "ImageScaleToTotalPixels", def: def_total_pixels, run: run_total_pixels, stamp: None },
        Spec { name: "ImageInvert", def: def_invert, run: run_invert, stamp: None },
        Spec { name: "ImageBatch", def: def_batch, run: run_batch, stamp: None },
        Spec { name: "ImageFromBatch", def: def_from_batch, run: run_from_batch, stamp: None },
        Spec { name: "GetImageSize", def: def_size, run: run_size, stamp: None },
        Spec { name: "ImagePadForOutpaint", def: def_pad, run: run_pad, stamp: None },
        Spec { name: "ImageToMask", def: def_to_mask, run: run_to_mask, stamp: None },
        Spec { name: "MaskToImage", def: def_mask_to_image, run: run_mask_to_image, stamp: None },
        Spec { name: "GrowMask", def: def_grow, run: run_grow, stamp: None },
    ]
}

fn stamp_img(env: &Env, inputs: &std::collections::HashMap<String, Json>) -> String {
    inputs.get("image").and_then(|v| v.as_str()).and_then(|n| std::fs::metadata(env.input.join(n)).ok()).map_or(String::new(), |m| format!("{}:{:?}", m.len(), m.modified().ok()))
}

const METHODS: &[&str] = &["nearest-exact", "bilinear", "area", "bicubic", "lanczos"];
pub(crate) fn methods() -> Json {
    combo(METHODS.iter().map(|s| s.to_string()).collect())
}

/// `[b][h][w][c]` to `[b * c][h][w]` planes and back.
fn to_planes(img: &Image) -> Vec<f32> {
    let hw = img.h * img.w;
    let mut out = vec![0f32; img.b * img.c * hw];
    for b in 0..img.b {
        for p in 0..hw {
            for c in 0..img.c {
                out[(b * img.c + c) * hw + p] = img.data[(b * hw + p) * img.c + c];
            }
        }
    }
    out
}
fn from_planes(planes: &[f32], b: usize, c: usize, h: usize, w: usize) -> Image {
    let hw = h * w;
    let mut data = vec![0f32; b * hw * c];
    for bi in 0..b {
        for ch in 0..c {
            for p in 0..hw {
                data[(bi * hw + p) * c + ch] = planes[(bi * c + ch) * hw + p];
            }
        }
    }
    Image { data, b, h, w, c }
}

/// Scales every picture to `dw x dh`; a crop "center" first cuts to the target's aspect ratio.
pub fn scale_image(img: &Image, m: Method, dw: usize, dh: usize, center: bool) -> Image {
    let planes = to_planes(img);
    let n = img.b * img.c;
    let (data, h, w) = if center { resample::center_crop(&planes, n, img.h, img.w, dh, dw) } else { (planes, img.h, img.w) };
    from_planes(&resample::resize(&data, n, h, w, dh, dw, m), img.b, img.c, dh, dw)
}

pub(crate) fn want_image<'a>(i: &'a Inputs, k: &str) -> Result<&'a Arc<Image>> {
    match i.get(k)? {
        Value::Image(img) => Ok(img),
        _ => bail!("{k} is not an image"),
    }
}
pub(crate) fn want_mask<'a>(i: &'a Inputs, k: &str) -> Result<&'a Arc<Image>> {
    match i.get(k)? {
        Value::Mask(m) => Ok(m),
        _ => bail!("{k} is not a mask"),
    }
}
pub(crate) fn image_out(img: Image) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Image(Arc::new(img))])
}
pub(crate) fn mask_out(m: Image) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Mask(Arc::new(m))])
}

// ---- LoadImageMask ----------------------------------------------------------------------------

fn def_load_mask(env: &Env) -> Json {
    D { name: "LoadImageMask", display: "Load Image (as Mask)", category: "mask",
        required: vec![("image", json!([env.list_images(), {"image_upload": true}])), ("channel", combo(["alpha", "red", "green", "blue"].iter().map(|s| s.to_string()).collect()))],
        optional: vec![], outputs: vec![("MASK", "MASK")], output_node: false, description: "" }.json()
}
fn run_load_mask(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let name = i.str("image")?;
    ensure!(!name.contains(".."), "a file name with '..'");
    let img = image::load_from_memory(&std::fs::read(ctx.env.input.join(name))?)?.to_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let ch = ["red", "green", "blue", "alpha"].iter().position(|c| *c == i.str("channel").unwrap_or("alpha")).unwrap_or(3);
    // the alpha channel is a mask of what is transparent, the colour channels of their own brightness
    let data = img.pixels().map(|p| if ch == 3 { 1.0 - p.0[3] as f32 / 255.0 } else { p.0[ch] as f32 / 255.0 }).collect();
    mask_out(Image { data, b: 1, h, w, c: 1 })
}

// ---- scaling ----------------------------------------------------------------------------------

pub(crate) fn target_size(h: usize, w: usize, width: usize, height: usize) -> (usize, usize) {
    // a side of 0 follows the other so that the aspect ratio is kept
    match (width, height) {
        (0, 0) => (w, h),
        (0, hh) => (((w as f64 * hh as f64 / h as f64).round() as usize).max(1), hh),
        (ww, 0) => (ww, ((h as f64 * ww as f64 / w as f64).round() as usize).max(1)),
        (ww, hh) => (ww, hh),
    }
}

fn def_scale(_: &Env) -> Json {
    D { name: "ImageScale", display: "Upscale Image", category: "image/upscaling",
        required: vec![("image", typed("IMAGE")), ("upscale_method", methods()), ("width", int_step(512, 0, 16384, 1)), ("height", int_step(512, 0, 16384, 1)), ("crop", combo(vec!["disabled".into(), "center".into()]))],
        optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_scale(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let (w, h) = target_size(img.h, img.w, i.int("width")? as usize, i.int("height")? as usize);
    image_out(scale_image(img, Method::parse(i.str("upscale_method")?)?, w, h, i.str("crop")? == "center"))
}

fn def_scale_by(_: &Env) -> Json {
    D { name: "ImageScaleBy", display: "Upscale Image By", category: "image/upscaling",
        required: vec![("image", typed("IMAGE")), ("upscale_method", methods()), ("scale_by", float(1.0, 0.01, 8.0, 0.01))],
        optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_scale_by(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let s = i.float("scale_by")?;
    let (w, h) = (((img.w as f64 * s).round() as usize).max(1), ((img.h as f64 * s).round() as usize).max(1));
    image_out(scale_image(img, Method::parse(i.str("upscale_method")?)?, w, h, false))
}

fn def_total_pixels(_: &Env) -> Json {
    D { name: "ImageScaleToTotalPixels", display: "Scale Image to Total Pixels", category: "image/upscaling",
        required: vec![("image", typed("IMAGE")), ("upscale_method", methods()), ("megapixels", float(1.0, 0.01, 16.0, 0.01)), ("resolution_steps", int(1, 1, 256))],
        optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_total_pixels(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let total = i.float("megapixels")? * 1024.0 * 1024.0;
    let steps = i.int("resolution_steps")? as f64;
    let s = (total / (img.w * img.h) as f64).sqrt();
    let (w, h) = (((img.w as f64 * s / steps).round() * steps).max(1.0) as usize, ((img.h as f64 * s / steps).round() * steps).max(1.0) as usize);
    image_out(scale_image(img, Method::parse(i.str("upscale_method")?)?, w, h, false))
}

// ---- batches ----------------------------------------------------------------------------------

fn def_invert(_: &Env) -> Json {
    D { name: "ImageInvert", display: "Invert Image", category: "image",
        required: vec![("image", typed("IMAGE"))], optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_invert(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    image_out(Image { data: img.data.iter().map(|v| 1.0 - v).collect(), b: img.b, h: img.h, w: img.w, c: img.c })
}

fn def_batch(_: &Env) -> Json {
    D { name: "ImageBatch", display: "Batch Images", category: "image",
        required: vec![("image1", typed("IMAGE")), ("image2", typed("IMAGE"))], optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_batch(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (a, b) = (want_image(i, "image1")?, want_image(i, "image2")?);
    ensure!(a.c == b.c, "pictures of {} and {} channels", a.c, b.c);
    // the second is brought to the first's size (bilinear, centred crop) when they differ
    let b2 = if (a.h, a.w) != (b.h, b.w) { scale_image(b, Method::Bilinear, a.w, a.h, true) } else { Image { data: b.data.clone(), b: b.b, h: b.h, w: b.w, c: b.c } };
    let mut data = a.data.clone();
    data.extend_from_slice(&b2.data);
    image_out(Image { data, b: a.b + b2.b, h: a.h, w: a.w, c: a.c })
}

fn def_from_batch(_: &Env) -> Json {
    D { name: "ImageFromBatch", display: "ImageFromBatch", category: "image/batch",
        required: vec![("image", typed("IMAGE")), ("batch_index", int(0, 0, 4095)), ("length", int(1, 1, 4096))], optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_from_batch(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let index = (i.int("batch_index")? as usize).min(img.b - 1);
    let length = (i.int("length")? as usize).min(img.b - index);
    let per = img.h * img.w * img.c;
    image_out(Image { data: img.data[index * per..(index + length) * per].to_vec(), b: length, h: img.h, w: img.w, c: img.c })
}

fn def_size(_: &Env) -> Json {
    D { name: "GetImageSize", display: "Get Image Size", category: "image",
        required: vec![("image", typed("IMAGE"))], optional: vec![], outputs: vec![("INT", "width"), ("INT", "height"), ("INT", "batch_size")], output_node: false, description: "" }.json()
}
fn run_size(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    NodeOut::v(vec![Value::Int(img.w as i64), Value::Int(img.h as i64), Value::Int(img.b as i64)])
}

// ---- outpainting and masks ---------------------------------------------------------------------

fn def_pad(_: &Env) -> Json {
    D { name: "ImagePadForOutpaint", display: "Pad Image for Outpainting", category: "image",
        required: vec![("image", typed("IMAGE")), ("left", int_step(0, 0, 16384, 8)), ("top", int_step(0, 0, 16384, 8)), ("right", int_step(0, 0, 16384, 8)), ("bottom", int_step(0, 0, 16384, 8)), ("feathering", int(40, 0, 16384))],
        optional: vec![], outputs: vec![("IMAGE", "IMAGE"), ("MASK", "MASK")], output_node: false, description: "" }.json()
}
fn run_pad(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let (l, t, r, b) = (i.int("left")? as usize, i.int("top")? as usize, i.int("right")? as usize, i.int("bottom")? as usize);
    let feather = i.int("feathering")? as usize;
    let (nh, nw) = (img.h + t + b, img.w + l + r);
    let mut data = vec![0.5f32; img.b * nh * nw * img.c];
    for bi in 0..img.b {
        for y in 0..img.h {
            let (src, dst) = (((bi * img.h + y) * img.w) * img.c, ((bi * nh + y + t) * nw + l) * img.c);
            data[dst..dst + img.w * img.c].copy_from_slice(&img.data[src..src + img.w * img.c]);
        }
    }
    // the mask is 1 over the new border and inside the picture falls off quadratically towards the sides that were padded
    let mut mask = vec![1f32; nh * nw];
    for y in 0..img.h {
        for x in 0..img.w {
            let mut v = 0.0;
            if feather > 0 && feather * 2 < img.h && feather * 2 < img.w {
                let dt = if t != 0 { y } else { img.h };
                let db = if b != 0 { img.h - y } else { img.h };
                let dl = if l != 0 { x } else { img.w };
                let dr = if r != 0 { img.w - x } else { img.w };
                let d = dt.min(db).min(dl).min(dr);
                if d < feather {
                    let f = (feather - d) as f32 / feather as f32;
                    v = f * f;
                }
            }
            mask[(y + t) * nw + x + l] = v;
        }
    }
    NodeOut::v(vec![Value::Image(Arc::new(Image { data, b: img.b, h: nh, w: nw, c: img.c })), Value::Mask(Arc::new(Image { data: mask, b: 1, h: nh, w: nw, c: 1 }))])
}

fn def_to_mask(_: &Env) -> Json {
    D { name: "ImageToMask", display: "Convert Image to Mask", category: "mask",
        required: vec![("image", typed("IMAGE")), ("channel", combo(["red", "green", "blue", "alpha"].iter().map(|s| s.to_string()).collect()))], optional: vec![], outputs: vec![("MASK", "MASK")], output_node: false, description: "" }.json()
}
fn run_to_mask(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let ch = ["red", "green", "blue", "alpha"].iter().position(|c| *c == i.str("channel").unwrap_or("red")).unwrap_or(0);
    ensure!(ch < img.c, "the picture has no {} channel", i.str("channel")?);
    let data = (0..img.b * img.h * img.w).map(|p| img.data[p * img.c + ch]).collect();
    mask_out(Image { data, b: img.b, h: img.h, w: img.w, c: 1 })
}

fn def_mask_to_image(_: &Env) -> Json {
    D { name: "MaskToImage", display: "Convert Mask to Image", category: "mask",
        required: vec![("mask", typed("MASK"))], optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_mask_to_image(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let m = want_mask(i, "mask")?;
    image_out(Image { data: m.data.iter().flat_map(|v| [*v, *v, *v]).collect(), b: m.b, h: m.h, w: m.w, c: 3 })
}

fn def_grow(_: &Env) -> Json {
    D { name: "GrowMask", display: "GrowMask", category: "mask",
        required: vec![("mask", typed("MASK")), ("expand", int(0, -16384, 16384)), ("tapered_corners", json!(["BOOLEAN", {"default": true}]))],
        optional: vec![], outputs: vec![("MASK", "MASK")], output_node: false, description: "" }.json()
}

/// One grey dilation (or erosion) of a plane by the 3x3 footprint, corners left out when tapered.
fn morph(src: &[f32], h: usize, w: usize, dilate: bool, tapered: bool) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut v = src[y * w + x];
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if tapered && dy != 0 && dx != 0 {
                        continue;
                    }
                    let (yy, xx) = ((y as i32 + dy).clamp(0, h as i32 - 1) as usize, (x as i32 + dx).clamp(0, w as i32 - 1) as usize);
                    let s = src[yy * w + xx];
                    v = if dilate { v.max(s) } else { v.min(s) };
                }
            }
            out[y * w + x] = v;
        }
    }
    out
}

pub fn grow_mask(m: &Image, expand: i64, tapered: bool) -> Image {
    let (h, w) = (m.h, m.w);
    let mut data = Vec::with_capacity(m.data.len());
    for b in 0..m.b {
        let mut plane = m.data[b * h * w..(b + 1) * h * w].to_vec();
        for _ in 0..expand.unsigned_abs() {
            plane = morph(&plane, h, w, expand > 0, tapered);
        }
        data.extend(plane);
    }
    Image { data, b: m.b, h, w, c: 1 }
}
fn run_grow(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let m = want_mask(i, "mask")?;
    let tapered = matches!(i.get("tapered_corners")?, Value::Bool(true));
    mask_out(grow_mask(m, i.int("expand")?, tapered))
}
