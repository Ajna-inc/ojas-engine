//! More picture and mask nodes: resizing by rule, batching, stitching, alpha, edges, and the
//! output nodes that preview or save in another way. The semantics are those of ComfyUI's public
//! node documentation and observed behaviour (each is checked against recorded stock output in
//! `tests/nodes_extra.rs`); no ComfyUI code is used.

use crate::nodes::*;
use crate::nodes_image::*;
use crate::resample::Method;
use crate::value::*;
use anyhow::{bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::sync::Arc;

macro_rules! recorded {
    ($n:literal) => {
        |_: &Env| rec($n)
    };
}

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "InvertMask", def: recorded!("InvertMask"), run: run_invert_mask, stamp: None },
        Spec { name: "EmptyImage", def: recorded!("EmptyImage"), run: run_empty_image, stamp: None },
        Spec { name: "ImageScaleToMaxDimension", def: recorded!("ImageScaleToMaxDimension"), run: run_max_dimension, stamp: None },
        Spec { name: "ResizeImageMaskNode", def: recorded!("ResizeImageMaskNode"), run: run_resize, stamp: None },
        Spec { name: "BatchImagesNode", def: recorded!("BatchImagesNode"), run: run_batch_images, stamp: None },
        Spec { name: "JoinImageWithAlpha", def: recorded!("JoinImageWithAlpha"), run: run_join_alpha, stamp: None },
        Spec { name: "FluxKontextImageScale", def: recorded!("FluxKontextImageScale"), run: run_kontext_scale, stamp: None },
        Spec { name: "ResizeAndPadImage", def: recorded!("ResizeAndPadImage"), run: run_resize_pad, stamp: None },
        Spec { name: "ImageStitch", def: recorded!("ImageStitch"), run: run_stitch, stamp: None },
        Spec { name: "MaskPreview", def: recorded!("MaskPreview"), run: run_mask_preview, stamp: None },
        Spec { name: "ImageCompare", def: recorded!("ImageCompare"), run: run_compare, stamp: None },
        Spec { name: "SaveImageAdvanced", def: recorded!("SaveImageAdvanced"), run: run_save_advanced, stamp: None },
        Spec { name: "Canny", def: recorded!("Canny"), run: run_canny, stamp: None },
    ]
}

fn run_invert_mask(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let m = want_mask(i, "mask")?;
    mask_out(Image { data: m.data.iter().map(|v| 1.0 - v).collect(), b: m.b, h: m.h, w: m.w, c: 1 })
}

fn run_empty_image(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (w, h, b, c) = (i.int("width")? as usize, i.int("height")? as usize, i.int("batch_size")? as usize, i.int("color")? as u32);
    let rgb = [((c >> 16) & 255) as f32 / 255.0, ((c >> 8) & 255) as f32 / 255.0, (c & 255) as f32 / 255.0];
    let data = (0..b * h * w).flat_map(|_| rgb).collect();
    image_out(Image { data, b, h, w, c: 3 })
}

fn method_of(i: &Inputs, k: &str) -> Result<Method> {
    Method::parse(i.str(k)?)
}

fn run_max_dimension(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let largest = i.int("largest_size")? as f64;
    let s = largest / img.w.max(img.h) as f64;
    let (w, h) = (((img.w as f64 * s).round() as usize).max(1), ((img.h as f64 * s).round() as usize).max(1));
    image_out(scale_image(img, method_of(i, "upscale_method")?, w, h, false))
}

// ---- ResizeImageMaskNode ----------------------------------------------------------------------

/// Plane count a picture or a mask is resized as: a mask is a one-channel picture.
fn as_pic(v: &Value) -> Result<(Arc<Image>, bool)> {
    match v {
        Value::Image(i) => Ok((i.clone(), false)),
        Value::Mask(m) => Ok((m.clone(), true)),
        other => bail!("a {} is neither a picture nor a mask", other.type_name()),
    }
}
fn same_kind(img: Image, mask: bool) -> Value {
    if mask { Value::Mask(Arc::new(img)) } else { Value::Image(Arc::new(img)) }
}

fn run_resize(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (img, mask) = as_pic(i.get("input")?)?;
    let m = method_of(i, "scale_method")?;
    let (h, w) = (img.h as f64, img.w as f64);
    let ty = i.str("resize_type")?;
    let q = |k: &str| format!("resize_type.{k}");
    let r = |x: f64| (x.round() as usize).max(1);
    let (nw, nh, crop) = match ty {
        "scale dimensions" => {
            let (nh, nw) = target_size(img.h, img.w, i.int(&q("width"))? as usize, i.int(&q("height"))? as usize);
            (nh, nw, i.str(&q("crop"))? == "center")
        }
        "scale by multiplier" => {
            let s = i.float(&q("multiplier"))?;
            (r(w * s), r(h * s), false)
        }
        "scale longer dimension" => {
            let s = i.int(&q("longer_size"))? as f64 / w.max(h);
            (r(w * s), r(h * s), false)
        }
        "scale shorter dimension" => {
            let s = i.int(&q("shorter_size"))? as f64 / w.min(h);
            (r(w * s), r(h * s), false)
        }
        "scale width" => {
            let nw = i.int(&q("width"))? as f64;
            (r(nw), r(h * nw / w), false)
        }
        "scale height" => {
            let nh = i.int(&q("height"))? as f64;
            (r(w * nh / h), r(nh), false)
        }
        "scale total pixels" => {
            let s = (i.float(&q("megapixels"))? * 1024.0 * 1024.0 / (w * h)).sqrt();
            (r(w * s), r(h * s), false)
        }
        "match size" => {
            let (reference, _) = as_pic(i.get(&q("match"))?)?;
            (reference.w, reference.h, i.str(&q("crop"))? == "center")
        }
        "scale to multiple" => {
            // cut to the multiples from the middle, without resampling
            let k = i.int(&q("multiple"))? as usize;
            let (nw, nh) = ((img.w / k * k).max(k).min(img.w), (img.h / k * k).max(k).min(img.h));
            let (x0, y0) = ((img.w - nw) / 2, (img.h - nh) / 2);
            let mut data = Vec::with_capacity(img.b * nh * nw * img.c);
            for b in 0..img.b {
                for y in 0..nh {
                    let s = ((b * img.h + y0 + y) * img.w + x0) * img.c;
                    data.extend_from_slice(&img.data[s..s + nw * img.c]);
                }
            }
            return NodeOut::v(vec![same_kind(Image { data, b: img.b, h: nh, w: nw, c: img.c }, mask)]);
        }
        "stretch to multiple" => {
            let k = i.int(&q("multiple"))? as f64;
            (((w / k).floor() * k).max(k) as usize, ((h / k).floor() * k).max(k) as usize, false)
        }
        other => bail!("the resize type '{other}' is not known"),
    };
    NodeOut::v(vec![same_kind(scale_image(&img, m, nw, nh, crop), mask)])
}

fn run_batch_images(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let mut parts: Vec<(usize, Arc<Image>, bool)> = i.0.iter().filter_map(|(k, v)| {
        let n = k.strip_prefix("images.image")?.parse::<usize>().ok()?;
        let (img, mask) = as_pic(v).ok()?;
        Some((n, img, mask))
    }).collect();
    ensure!(!parts.is_empty(), "no pictures to batch");
    parts.sort_by_key(|p| p.0);
    let (first, mask) = (parts[0].1.clone(), parts[0].2);
    let mut data = first.data.clone();
    let mut b = first.b;
    for (_, p, _) in &parts[1..] {
        ensure!(p.c == first.c, "pictures of {} and {} channels", first.c, p.c);
        // a later picture is brought to the first one's size (bilinear, centred crop)
        if (p.h, p.w) != (first.h, first.w) {
            data.extend(scale_image(p, Method::Bilinear, first.w, first.h, true).data);
        } else {
            data.extend_from_slice(&p.data);
        }
        b += p.b;
    }
    NodeOut::v(vec![same_kind(Image { data, b, h: first.h, w: first.w, c: first.c }, mask)])
}

fn run_join_alpha(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (img, alpha) = (want_image(i, "image")?, want_mask(i, "alpha")?);
    // the mask is brought to the picture's size; alpha is the mask's opposite
    let a = if (alpha.h, alpha.w) != (img.h, img.w) { scale_image(alpha, Method::Bilinear, img.w, img.h, false) } else { Image { data: alpha.data.clone(), b: alpha.b, h: alpha.h, w: alpha.w, c: 1 } };
    let n = img.h * img.w;
    let mut data = Vec::with_capacity(img.b * n * 4);
    for b in 0..img.b {
        let ab = b.min(a.b - 1);
        for p in 0..n {
            data.extend_from_slice(&img.data[(b * n + p) * img.c..(b * n + p) * img.c + 3]);
            data.push(1.0 - a.data[ab * n + p]);
        }
    }
    image_out(Image { data, b: img.b, h: img.h, w: img.w, c: 4 })
}

/// The sizes (width, height) of the sizes a Kontext model was trained on.
const KONTEXT_SIZES: &[(usize, usize)] = &[
    (672, 1568), (688, 1504), (720, 1456), (752, 1392), (800, 1328), (832, 1248), (880, 1184), (944, 1104), (1024, 1024),
    (1104, 944), (1184, 880), (1248, 832), (1328, 800), (1392, 752), (1456, 720), (1504, 688), (1568, 672),
];
fn run_kontext_scale(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let ar = img.w as f64 / img.h as f64;
    let (w, h) = *KONTEXT_SIZES.iter().min_by(|a, b| (a.0 as f64 / a.1 as f64 - ar).abs().total_cmp(&(b.0 as f64 / b.1 as f64 - ar).abs())).unwrap();
    image_out(scale_image(img, Method::Lanczos, w, h, true))
}

fn run_resize_pad(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    let (tw, th) = (i.int("target_width")? as usize, i.int("target_height")? as usize);
    let s = (tw as f64 / img.w as f64).min(th as f64 / img.h as f64);
    let (nw, nh) = (((img.w as f64 * s).round() as usize).clamp(1, tw), ((img.h as f64 * s).round() as usize).clamp(1, th));
    let scaled = scale_image(img, method_of(i, "interpolation")?, nw, nh, false);
    let fill = if i.str("padding_color")? == "white" { 1.0 } else { 0.0 };
    let (x0, y0) = ((tw - nw) / 2, (th - nh) / 2);
    let mut data = vec![fill; img.b * th * tw * img.c];
    for b in 0..img.b {
        for y in 0..nh {
            let (src, dst) = (((b * nh + y) * nw) * img.c, ((b * th + y + y0) * tw + x0) * img.c);
            data[dst..dst + nw * img.c].copy_from_slice(&scaled.data[src..src + nw * img.c]);
        }
    }
    image_out(Image { data, b: img.b, h: th, w: tw, c: img.c })
}

fn run_stitch(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let a = want_image(i, "image1")?;
    let Some(Value::Image(b)) = i.0.get("image2") else { return image_out(Image { data: a.data.clone(), b: a.b, h: a.h, w: a.w, c: a.c }) };
    let dir = i.str("direction")?;
    let horizontal = dir == "right" || dir == "left";
    let (first, second) = if dir == "left" || dir == "up" { (b, a) } else { (a, b) };
    let spacing = i.int("spacing_width").unwrap_or(0) as usize;
    let color: [f32; 3] = match i.str("spacing_color").unwrap_or("white") {
        "black" => [0.0, 0.0, 0.0],
        "red" => [1.0, 0.0, 0.0],
        "green" => [0.0, 1.0, 0.0],
        "blue" => [0.0, 0.0, 1.0],
        _ => [1.0, 1.0, 1.0],
    };
    let matched = matches!(i.0.get("match_image_size"), Some(Value::Bool(true)));
    // batches are joined by repeating the shorter
    let n = first.b.max(second.b);
    let pick = |img: &Image, k: usize| -> Image {
        let per = img.h * img.w * img.c;
        let k = k.min(img.b - 1);
        Image { data: img.data[k * per..(k + 1) * per].to_vec(), b: 1, h: img.h, w: img.w, c: img.c }
    };
    // the picture is put on black ground of the given size, centred
    let pad_to = |im: Image, h: usize, w: usize| -> Image {
        if (im.h, im.w) == (h, w) {
            return im;
        }
        let (y0, x0) = ((h - im.h) / 2, (w - im.w) / 2);
        let mut data = vec![0f32; h * w * im.c];
        for y in 0..im.h {
            let (src, dst) = (y * im.w * im.c, ((y + y0) * w + x0) * im.c);
            data[dst..dst + im.w * im.c].copy_from_slice(&im.data[src..src + im.w * im.c]);
        }
        Image { data, b: 1, h, w, c: im.c }
    };
    let mut out_data = vec![];
    let (mut oh, mut ow, mut oc) = (0, 0, 3);
    for k in 0..n {
        let (mut p, mut q) = (pick(first, k), pick(second, k));
        // match: image2 takes image1's extent across the join (keeping its own ratio), in whichever order they are joined
        if matched {
            let (r1, r2) = if dir == "left" || dir == "up" { (&mut q, &mut p) } else { (&mut p, &mut q) };
            if horizontal && r2.h != r1.h {
                let nw = ((r2.w as f64 * r1.h as f64 / r2.h as f64).round() as usize).max(1);
                *r2 = scale_image(r2, Method::Lanczos, nw, r1.h, false);
            } else if !horizontal && r2.w != r1.w {
                let nh = ((r2.h as f64 * r1.w as f64 / r2.w as f64).round() as usize).max(1);
                *r2 = scale_image(r2, Method::Lanczos, r1.w, nh, false);
            }
        }
        oc = p.c.min(q.c);
        if horizontal {
            let h = p.h.max(q.h);
            let (pw, qw) = (p.w, q.w);
            p = pad_to(p, h, pw);
            q = pad_to(q, h, qw);
        } else {
            let w = p.w.max(q.w);
            let (ph, qh) = (p.h, q.h);
            p = pad_to(p, ph, w);
            q = pad_to(q, qh, w);
        }
        let px = |im: &Image, y: usize, x: usize| im.data[(y * im.w + x) * im.c..(y * im.w + x) * im.c + oc].to_vec();
        if horizontal {
            oh = p.h;
            ow = p.w + spacing + q.w;
            for y in 0..oh {
                for x in 0..p.w { out_data.extend(px(&p, y, x)); }
                for _ in 0..spacing { out_data.extend_from_slice(&color[..oc.min(3)]); }
                for x in 0..q.w { out_data.extend(px(&q, y, x)); }
            }
        } else {
            ow = p.w;
            oh = p.h + spacing + q.h;
            for y in 0..p.h { for x in 0..ow { out_data.extend(px(&p, y, x)); } }
            for _ in 0..spacing { for _ in 0..ow { out_data.extend_from_slice(&color[..oc.min(3)]); } }
            for y in 0..q.h { for x in 0..ow { out_data.extend(px(&q, y, x)); } }
        }
    }
    image_out(Image { data: out_data, b: n, h: oh, w: ow, c: oc })
}

// ---- output nodes -----------------------------------------------------------------------------

fn image_meta(img: &Image) -> Json {
    json!({"kind": "image", "width": img.w, "height": img.h})
}

fn temp_name(prefix: &str) -> String {
    let tag = crate::new_id();
    format!("{prefix}_temp_{}", &tag[..5])
}

/// Writes pictures as PNG to a folder and lists them as the frontend wants (with the size beside each).
fn written(ctx: &Ctx, img: &Image, dir: &std::path::Path, kind: &str, prefix: &str) -> Result<Vec<Json>> {
    let ui = save_images(ctx, img, dir, kind, prefix, false)?;
    let mut files = ui["images"].as_array().cloned().unwrap_or_default();
    for f in &mut files {
        f["metadata"] = image_meta(img);
    }
    Ok(files)
}

fn mask_as_image(m: &Image) -> Image {
    Image { data: m.data.iter().flat_map(|v| [*v, *v, *v]).collect(), b: m.b, h: m.h, w: m.w, c: 3 }
}

fn run_mask_preview(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let m = want_mask(i, "mask")?;
    let files = written(ctx, &mask_as_image(m), &ctx.env.temp, "temp", &temp_name("ComfyUI"))?;
    Ok(NodeOut { values: vec![Value::Mask(m.clone())], ui: Some(json!({"images": files, "animated": [false]})) })
}

fn run_compare(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let mut ui = serde_json::Map::new();
    for (k, key) in [("image_a", "a_images"), ("image_b", "b_images")] {
        if let Some(Value::Image(img)) = i.0.get(k) {
            ui.insert(key.into(), json!(written(ctx, img, &ctx.env.temp, "temp", &temp_name(&format!("comfy.compare.{}", &k[6..])))?));
        }
    }
    Ok(NodeOut { values: vec![], ui: Some(Json::Object(ui)) })
}

/// A PNG of one picture of the batch: 8 or 16 bits, grey, RGB or RGBA.
pub fn png_advanced(img: &Image, b: usize, bits16: bool, channels: usize, meta: &[(&str, String)]) -> Result<Vec<u8>> {
    let mut out = vec![];
    {
        let mut enc = png::Encoder::new(&mut out, img.w as u32, img.h as u32);
        enc.set_color(match channels {
            1 => png::ColorType::Grayscale,
            3 => png::ColorType::Rgb,
            _ => png::ColorType::Rgba,
        });
        enc.set_depth(if bits16 { png::BitDepth::Sixteen } else { png::BitDepth::Eight });
        for (k, v) in meta {
            if v.chars().all(|c| (c as u32) < 256) { enc.add_text_chunk(k.to_string(), v.clone())?; } else { enc.add_itxt_chunk(k.to_string(), v.clone())?; }
        }
        let mut wr = enc.write_header()?;
        let n = img.h * img.w;
        let max = if bits16 { 65535.0 } else { 255.0 };
        let mut bytes = Vec::with_capacity(n * channels * 2);
        for p in 0..n {
            let px = &img.data[(b * n + p) * img.c..(b * n + p + 1) * img.c];
            let get = |c: usize| if c < img.c { px[c] } else { 1.0 };
            let vals: Vec<f32> = match channels {
                1 => vec![if img.c >= 3 { 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2] } else { px[0] }],
                3 => (0..3).map(|c| get(if img.c == 1 { 0 } else { c })).collect(),
                _ => (0..4).map(|c| if img.c == 1 && c < 3 { px[0] } else { get(c) }).collect(),
            };
            for v in vals {
                let q = (v * max).clamp(0.0, max) as u16;
                if bits16 { bytes.extend_from_slice(&q.to_be_bytes()); } else { bytes.push(q as u8); }
            }
        }
        wr.write_image_data(&bytes)?;
    }
    Ok(out)
}

fn run_save_advanced(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Image(img) = i.get("images")? else { bail!("images is not a picture batch") };
    let format = i.str("format")?;
    ensure!(format == "png", "the format '{format}' is not written by the standalone server yet (png is)");
    let bits16 = i.str("format.bit_depth").unwrap_or("8-bit") == "16-bit";
    let channels = match i.str("format.channels").unwrap_or("auto") {
        "grayscale (1 channel)" => 1,
        "RGB (3 channels)" => 3,
        "RGBA (4 channels)" => 4,
        _ => img.c.min(4).max(1).max(if img.c == 2 { 3 } else { 1 }),
    };
    let prefix = i.str("filename_prefix")?;
    ensure!(!prefix.contains(".."), "a prefix with '..'");
    let (sub, base) = match prefix.rsplit_once('/') {
        Some((s, b)) => (s.to_string(), b.to_string()),
        None => (String::new(), prefix.to_string()),
    };
    let dir = ctx.env.output.join(&sub);
    std::fs::create_dir_all(&dir)?;
    let mut meta = vec![("prompt", ctx.prompt.to_string())];
    if let Some(w) = ctx.extra.get("extra_pnginfo").and_then(|e| e.get("workflow")) {
        meta.push(("workflow", w.to_string()));
    }
    let mut counter = next_counter(&dir, &base);
    let mut files = vec![];
    for b in 0..img.b {
        let name = format!("{base}_{counter:05}.png");
        std::fs::write(dir.join(&name), png_advanced(img, b, bits16, channels, &meta)?)?;
        files.push(json!({"filename": name, "subfolder": sub, "type": "output", "metadata": image_meta(img)}));
        counter += 1;
    }
    Ok(NodeOut { values: vec![], ui: Some(json!({"images": files})) })
}

// ---- Canny ------------------------------------------------------------------------------------

/// Edges of a grey picture, following the documented behaviour of the usual Canny detector: a 5x5
/// Gaussian blur (sigma 1, reflected borders), the unnormalised Sobel gradient, thinning along the
/// gradient (rounded to 45 degrees; on a horizontal or vertical gradient a pixel must be strictly
/// above the left or upper neighbour and at least the right or lower one, on a diagonal strictly
/// above both; no gradient, no edge), then two strict thresholds with hysteresis over the 8
/// neighbours. The thresholds are in units of that Sobel magnitude. The result is 0 or 1.
pub fn canny(gray: &[f32], h: usize, w: usize, low: f32, high: f32) -> Vec<f32> {
    let refl = |v: i32, n: usize| {
        let n = n as i32;
        let mut v = v;
        if v < 0 {
            v = -v;
        }
        if v >= n {
            v = 2 * (n - 1) - v;
        }
        v.clamp(0, n - 1) as usize
    };
    let g1: Vec<f32> = {
        let k: Vec<f32> = (-2i32..=2).map(|d| (-(d * d) as f32 / 2.0).exp()).collect();
        let s: f32 = k.iter().sum();
        k.iter().map(|v| v / s).collect()
    };
    let mut tmp = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (-2i32..=2).map(|d| g1[(d + 2) as usize] * gray[y * w + refl(x as i32 + d, w)]).sum();
        }
    }
    let mut blur = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            blur[y * w + x] = (-2i32..=2).map(|d| g1[(d + 2) as usize] * tmp[refl(y as i32 + d, h) * w + x]).sum();
        }
    }
    let mut mag = vec![0f32; h * w];
    let mut dir = vec![0u8; h * w]; // 0 horizontal, 1 down-right diagonal, 2 vertical, 3 down-left diagonal
    for y in 0..h {
        for x in 0..w {
            let p = |dy: i32, dx: i32| blur[refl(y as i32 + dy, h) * w + refl(x as i32 + dx, w)];
            let gx = -p(-1, -1) + p(-1, 1) - 2.0 * p(0, -1) + 2.0 * p(0, 1) - p(1, -1) + p(1, 1);
            let gy = -p(-1, -1) - 2.0 * p(-1, 0) - p(-1, 1) + p(1, -1) + 2.0 * p(1, 0) + p(1, 1);
            mag[y * w + x] = (gx * gx + gy * gy + 1e-6).sqrt();
            let a = (gy.atan2(gx).to_degrees() / 45.0).round() as i32; // -4..=4
            dir[y * w + x] = match a.rem_euclid(4) { 0 => 0, 1 => 1, 2 => 2, _ => 3 };
        }
    }
    let flat = |k: usize| (0..0).map(|_| 0).sum::<i32>() + (mag[k] * mag[k] - 1e-6 < 1e-12) as i32; // no gradient
    let mut thin = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x;
            if flat(k) != 0 {
                continue;
            }
            let at = |dy: i32, dx: i32| mag[refl(y as i32 + dy, h) * w + refl(x as i32 + dx, w)];
            let m = mag[k];
            let keep = match dir[k] {
                0 => m > at(0, -1) && m >= at(0, 1),
                2 => m > at(-1, 0) && m >= at(1, 0),
                1 => m > at(-1, -1) && m > at(1, 1),
                _ => m > at(-1, 1) && m > at(1, -1),
            };
            if keep {
                thin[k] = m;
            }
        }
    }
    let mut out = vec![0f32; h * w];
    let mut stack: Vec<usize> = (0..h * w).filter(|k| thin[*k] > high).collect();
    for k in &stack {
        out[*k] = 1.0;
    }
    while let Some(k) = stack.pop() {
        let (y, x) = ((k / w) as i32, (k % w) as i32);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (yy, xx) = (y + dy, x + dx);
                if yy < 0 || xx < 0 || yy >= h as i32 || xx >= w as i32 {
                    continue;
                }
                let n = yy as usize * w + xx as usize;
                if out[n] == 0.0 && thin[n] > low {
                    out[n] = 1.0;
                    stack.push(n);
                }
            }
        }
    }
    out
}

fn run_canny(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let img = want_image(i, "image")?;
    ensure!(img.c >= 3, "a picture of {} channels", img.c);
    let (lo, hi) = (i.float("low_threshold")? as f32, i.float("high_threshold")? as f32);
    let n = img.h * img.w;
    let mut data = Vec::with_capacity(img.b * n * 3);
    for b in 0..img.b {
        let gray: Vec<f32> = (0..n).map(|p| { let px = &img.data[(b * n + p) * img.c..]; 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2] }).collect();
        data.extend(canny(&gray, img.h, img.w, lo, hi).iter().flat_map(|v| [*v, *v, *v]));
    }
    image_out(Image { data, b: img.b, h: img.h, w: img.w, c: 3 })
}
