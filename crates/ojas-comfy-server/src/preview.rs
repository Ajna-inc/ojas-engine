//! Previews while sampling: the denoised estimate is projected from its latent channels to colour
//! with a linear map per family (`rgb` in `families.json`), at the latent's own resolution, and sent
//! as a JPEG. No model runs for it.

use crate::families::Family;
use crate::nodes::Ctx;
use crate::value::Latent;

/// A picture `[h][w][3]` in 0..255 from one latent `[c][t][h][w]` (its first frame).
pub fn project(fam: &Family, x: &[f32], c: usize, t: usize, h: usize, w: usize) -> Vec<u8> {
    let hw = h * w;
    let at = |ch: usize, p: usize| x[(ch * t) * hw + p];
    // a packed latent (FLUX.2's 2x2 patches in the channels) is averaged over the packed positions
    let rows = fam.rgb.len();
    let group = if rows > 0 && c % rows == 0 { c / rows } else { 1 };
    let mut out = vec![0u8; hw * 3];
    for p in 0..hw {
        let mut rgb = fam.rgb_bias;
        if rows == 0 {
            // no projection recorded: the first three channels
            for k in 0..3 {
                rgb[k] = at(k.min(c - 1), p);
            }
        } else {
            for r in 0..rows {
                let v = (0..group).map(|g| at(r * group + g, p)).sum::<f32>() / group as f32;
                for k in 0..3 {
                    rgb[k] += v * fam.rgb[r][k];
                }
            }
        }
        for k in 0..3 {
            out[p * 3 + k] = (((rgb[k] + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    out
}

pub fn jpeg(rgb: &[u8], h: usize, w: usize) -> Option<Vec<u8>> {
    let mut out = vec![];
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85).encode(rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8).ok()?;
    Some(out)
}

/// What a sampler step sends: a preview of the first latent of the batch, and a line of text.
pub fn step_preview(ctx: &Ctx, fam: &Family, _x: &[f32], denoised: &[f32], lat: &Latent, step: usize, total: usize) {
    (ctx.text)(&format!("step {step}/{total}"));
    let per = lat.per();
    let rgb = project(fam, &denoised[..per], lat.c, lat.t, lat.h, lat.w);
    if let Some(j) = jpeg(&rgb, lat.h, lat.w) {
        (ctx.preview)(&j);
    }
}
