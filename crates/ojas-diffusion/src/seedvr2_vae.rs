//! SeedVR2's video autoencoder, on the CPU, whole clips at a time: a reference after the reference implementation's
//! the reference implementation (`VideoAutoencoderKLWrapper`) with its memory slicing left out (the caches that carry the
//! causal convolutions' tails between slices change no value).
//!
//! Tensors are `[channels][frames][height][width]`. Every convolution is causal in time: the first frame is repeated
//! `2 * temporal_padding` times in front, nothing is added behind; in space it is zero padded. Groups of the norms run per
//! frame. The encoder halves the picture three times and the frames twice (4n + 1 frames become n + 1); the decoder
//! reverses it, dropping the second of the first block's two frames when it doubles time, so the first frame of a clip
//! stays single. The latent is scaled by 0.9152 outside this module (`decode(z)` divides by it).

use anyhow::{ensure, Context, Result};

use crate::qwen_image_v1::Named;

pub const SCALING: f32 = 0.9152;
pub const GROUPS: usize = 32;
pub const EPS: f32 = 1e-6;

#[derive(Clone, Debug)]
pub struct Video {
    pub c: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Video {
    pub fn new(c: usize, t: usize, h: usize, w: usize, data: Vec<f32>) -> Result<Video> {
        ensure!(data.len() == c * t * h * w, "{} values are not {c}x{t}x{h}x{w}", data.len());
        Ok(Video { c, t, h, w, data })
    }
    fn zeros(c: usize, t: usize, h: usize, w: usize) -> Video {
        Video { c, t, h, w, data: vec![0.0; c * t * h * w] }
    }
}

/// A convolution's weights `[co][ci][kt][kh][kw]` and bias.
struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    co: usize,
    ci: usize,
    k: [usize; 3],
}

fn conv_of(f: &Named, name: &str) -> Result<Conv> {
    let s = f.shape(&format!("{name}.weight"))?;
    ensure!(s.len() == 5, "{name}.weight is {s:?}");
    Ok(Conv { w: f.f32(&format!("{name}.weight"))?, b: f.f32(&format!("{name}.bias"))?, co: s[0], ci: s[1], k: [s[2], s[3], s[4]] })
}

/// Causal convolution: `time_pad` frames (the first one repeated) in front, `space` zeros on every side of the picture and
/// `extra` zeros more right and below, stride `stride` (time, rows, columns).
fn conv(x: &Video, c: &Conv, stride: [usize; 3], time_pad: usize, space: usize, extra: usize) -> Result<Video> {
    ensure!(x.c == c.ci, "{} channels into a convolution of {}", x.c, c.ci);
    let (tp, hp, wp) = (x.t + time_pad, x.h + 2 * space + extra, x.w + 2 * space + extra);
    let mut p = vec![0.0f32; x.c * tp * hp * wp];
    for ch in 0..x.c {
        for t in 0..tp {
            let src_t = t.saturating_sub(time_pad);
            for h in 0..x.h {
                let from = ((ch * x.t + src_t) * x.h + h) * x.w;
                let to = ((ch * tp + t) * hp + h + space) * wp + space;
                p[to..to + x.w].copy_from_slice(&x.data[from..from + x.w]);
            }
        }
    }
    ensure!(tp >= c.k[0] && hp >= c.k[1] && wp >= c.k[2], "a clip too small for the convolution");
    let (to_n, ho_n, wo_n) = ((tp - c.k[0]) / stride[0] + 1, (hp - c.k[1]) / stride[1] + 1, (wp - c.k[2]) / stride[2] + 1);
    let mut out = Video::zeros(c.co, to_n, ho_n, wo_n);
    for co in 0..c.co {
        for t in 0..to_n {
            for h in 0..ho_n {
                for w in 0..wo_n {
                    let mut s = c.b[co];
                    for ci in 0..c.ci {
                        for kt in 0..c.k[0] {
                            for kh in 0..c.k[1] {
                                let wrow = (((co * c.ci + ci) * c.k[0] + kt) * c.k[1] + kh) * c.k[2];
                                let prow = ((ci * tp + t * stride[0] + kt) * hp + h * stride[1] + kh) * wp + w * stride[2];
                                for kw in 0..c.k[2] {
                                    s += c.w[wrow + kw] * p[prow + kw];
                                }
                            }
                        }
                    }
                    out.data[((co * to_n + t) * ho_n + h) * wo_n + w] = s;
                }
            }
        }
    }
    Ok(out)
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
}

/// GroupNorm over each frame (groups of consecutive channels), then an optional SiLU.
fn group_norm(f: &Named, name: &str, x: &Video, act: bool) -> Result<Video> {
    let (w, b) = (f.f32(&format!("{name}.weight"))?, f.f32(&format!("{name}.bias"))?);
    ensure!(x.c % GROUPS == 0 && w.len() == x.c, "{name}: {} channels", x.c);
    let (per, plane) = (x.c / GROUPS, x.h * x.w);
    let mut out = x.clone();
    for t in 0..x.t {
        for g in 0..GROUPS {
            let at = |ch: usize| (ch * x.t + t) * plane;
            let n = (per * plane) as f64;
            let mut mean = 0.0f64;
            for ch in g * per..(g + 1) * per {
                mean += x.data[at(ch)..at(ch) + plane].iter().map(|&v| v as f64).sum::<f64>();
            }
            mean /= n;
            let mut var = 0.0f64;
            for ch in g * per..(g + 1) * per {
                var += x.data[at(ch)..at(ch) + plane].iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>();
            }
            let inv = 1.0 / (var / n + EPS as f64).sqrt();
            for ch in g * per..(g + 1) * per {
                for v in &mut out.data[at(ch)..at(ch) + plane] {
                    *v = ((*v as f64 - mean) * inv) as f32 * w[ch] + b[ch];
                }
            }
        }
    }
    if act {
        silu(&mut out.data);
    }
    Ok(out)
}

fn same_conv(x: &Video, c: &Conv) -> Result<Video> {
    conv(x, c, [1, 1, 1], 2 * (c.k[0] / 2), c.k[1] / 2, 0)
}

fn resnet(f: &Named, p: &str, x: &Video) -> Result<Video> {
    let h = same_conv(&group_norm(f, &format!("{p}.norm1"), x, true)?, &conv_of(f, &format!("{p}.conv1"))?)?;
    let mut h = same_conv(&group_norm(f, &format!("{p}.norm2"), &h, true)?, &conv_of(f, &format!("{p}.conv2"))?)?;
    let skip = if f.has(&format!("{p}.conv_shortcut.weight")) { same_conv(x, &conv_of(f, &format!("{p}.conv_shortcut"))?)? } else { x.clone() };
    h.data.iter_mut().zip(&skip.data).for_each(|(a, b)| *a += b);
    Ok(h)
}

/// `y[row][o] = sum_i x[row][i] w[o][i] + b[o]`.
fn linear(f: &Named, name: &str, x: &[f32], rows: usize) -> Result<Vec<f32>> {
    let (w, b) = (f.f32(&format!("{name}.weight"))?, f.f32(&format!("{name}.bias"))?);
    let (n, k) = (b.len(), w.len() / b.len());
    let mut y = vec![0.0; rows * n];
    for r in 0..rows {
        for o in 0..n {
            y[r * n + o] = b[o] + x[r * k..(r + 1) * k].iter().zip(&w[o * k..(o + 1) * k]).map(|(a, b)| a * b).sum::<f32>();
        }
    }
    Ok(y)
}

/// The mid-block's single-head attention inside every frame, residual included.
fn attention(f: &Named, p: &str, x: &Video) -> Result<Video> {
    let normed = group_norm(f, &format!("{p}.group_norm"), x, false)?;
    let (c, plane) = (x.c, x.h * x.w);
    let mut out = x.clone();
    for t in 0..x.t {
        // rows are pixels
        let mut rows = vec![0.0; plane * c];
        for ch in 0..c {
            for i in 0..plane {
                rows[i * c + ch] = normed.data[(ch * x.t + t) * plane + i];
            }
        }
        let (q, k, v) = (linear(f, &format!("{p}.to_q"), &rows, plane)?, linear(f, &format!("{p}.to_k"), &rows, plane)?, linear(f, &format!("{p}.to_v"), &rows, plane)?);
        let scale = 1.0 / (c as f32).sqrt();
        let mut att = vec![0.0; plane * c];
        for i in 0..plane {
            let s: Vec<f32> = (0..plane).map(|j| (0..c).map(|d| q[i * c + d] * k[j * c + d]).sum::<f32>() * scale).collect();
            let m = s.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
            let z: f32 = e.iter().sum();
            for (j, e) in e.iter().enumerate() {
                for d in 0..c {
                    att[i * c + d] += e / z * v[j * c + d];
                }
            }
        }
        let y = linear(f, &format!("{p}.to_out.0"), &att, plane)?;
        for ch in 0..c {
            for i in 0..plane {
                out.data[(ch * x.t + t) * plane + i] += y[i * c + ch];
            }
        }
    }
    Ok(out)
}

fn mid_block(f: &Named, p: &str, x: &Video) -> Result<Video> {
    let h = resnet(f, &format!("{p}.resnets.0"), x)?;
    let h = attention(f, &format!("{p}.attentions.0"), &h)?;
    resnet(f, &format!("{p}.resnets.1"), &h)
}

/// 2x in space and, when `temporal`, in time: a 1x1 expansion shuffled into pixels (and frames), the second frame of the
/// result dropped when time doubles, then a causal 3x3x3 convolution.
fn upsample(f: &Named, p: &str, x: &Video) -> Result<Video> {
    let up = conv_of(f, &format!("{p}.upscale_conv"))?;
    let c = x.c;
    let tr = up.co / (4 * c);
    ensure!(up.co == c * 4 * tr && (tr == 1 || tr == 2), "{p}.upscale_conv has {} outputs for {c} channels", up.co);
    let e = conv(x, &up, [1, 1, 1], 0, 0, 0)?;
    // output channel = ((i * 2 + j) * tr + t) * c + ch
    let (ft, ho, wo) = (x.t * tr, x.h * 2, x.w * 2);
    let mut y = Video::zeros(c, ft, ho, wo);
    for ch in 0..c {
        for f_in in 0..x.t {
            for t in 0..tr {
                for h in 0..x.h {
                    for w in 0..x.w {
                        for i in 0..2 {
                            for j in 0..2 {
                                let oc = ((i * 2 + j) * tr + t) * c + ch;
                                y.data[((ch * ft + f_in * tr + t) * ho + h * 2 + i) * wo + w * 2 + j] = e.data[((oc * x.t + f_in) * x.h + h) * x.w + w];
                            }
                        }
                    }
                }
            }
        }
    }
    if tr == 2 {
        let keep: Vec<usize> = std::iter::once(0).chain(2..ft).collect();
        let mut z = Video::zeros(c, keep.len(), ho, wo);
        for ch in 0..c {
            for (n, &t) in keep.iter().enumerate() {
                let (from, to) = ((ch * ft + t) * ho * wo, (ch * keep.len() + n) * ho * wo);
                z.data[to..to + ho * wo].copy_from_slice(&y.data[from..from + ho * wo]);
            }
        }
        y = z;
    }
    same_conv(&y, &conv_of(f, &format!("{p}.conv"))?)
}

/// 2x down in space (a zero border right and below, a stride-2 3x3), and in time when the kernel is 3 deep.
fn downsample(f: &Named, p: &str, x: &Video) -> Result<Video> {
    let c = conv_of(f, &format!("{p}.conv"))?;
    let (kt, time_pad) = (c.k[0], if c.k[0] == 3 { 2 } else { 0 });
    conv(x, &c, [if kt == 3 { 2 } else { 1 }, 2, 2], time_pad, 0, 1)
}

fn count(f: &Named, prefix: &str, suffix: &str) -> usize {
    (0..).take_while(|i| f.has(&format!("{prefix}.{i}.{suffix}"))).count()
}

/// The encoder's output: mean and log-variance channels, `[2 * latent][(frames - 1) / 4 + 1][h / 8][w / 8]`.
pub fn encode(f: &Named, pix: &Video) -> Result<Video> {
    ensure!(pix.c == 3 && pix.t % 4 == 1 && pix.h % 8 == 0 && pix.w % 8 == 0, "{}x{}x{}x{} is not a clip of 4n + 1 frames in multiples of 8", pix.c, pix.t, pix.h, pix.w);
    let mut x = same_conv(pix, &conv_of(f, "encoder.conv_in")?)?;
    let blocks = count(f, "encoder.down_blocks", "resnets.0.conv1.weight");
    for b in 0..blocks {
        let p = format!("encoder.down_blocks.{b}");
        for r in 0..count(f, &format!("{p}.resnets"), "conv1.weight") {
            x = resnet(f, &format!("{p}.resnets.{r}"), &x)?;
        }
        if f.has(&format!("{p}.downsamplers.0.conv.weight")) {
            x = downsample(f, &format!("{p}.downsamplers.0"), &x)?;
        }
    }
    x = mid_block(f, "encoder.mid_block", &x)?;
    x = group_norm(f, "encoder.conv_norm_out", &x, true)?;
    same_conv(&x, &conv_of(f, "encoder.conv_out")?)
}

/// The picture of an (unscaled) latent `[latent][frames][h][w]`: `[3][4 * (frames - 1) + 1][8h][8w]`.
pub fn decode(f: &Named, lat: &Video) -> Result<Video> {
    let mut x = same_conv(lat, &conv_of(f, "decoder.conv_in")?)?;
    x = mid_block(f, "decoder.mid_block", &x)?;
    let blocks = count(f, "decoder.up_blocks", "resnets.0.conv1.weight");
    for b in 0..blocks {
        let p = format!("decoder.up_blocks.{b}");
        for r in 0..count(f, &format!("{p}.resnets"), "conv1.weight") {
            x = resnet(f, &format!("{p}.resnets.{r}"), &x)?;
        }
        if f.has(&format!("{p}.upsamplers.0.conv.weight")) {
            x = upsample(f, &format!("{p}.upsamplers.0"), &x)?;
        }
    }
    x = group_norm(f, "decoder.conv_norm_out", &x, true)?;
    same_conv(&x, &conv_of(f, "decoder.conv_out")?).context("the decoder's last convolution")
}

/// Spatial tiling as the reference implementation does it (the temporal slicing there only bounds memory): tiles of `tile` (rows, columns) with
/// `overlap`, in pixels for an encode and in pixels of the picture for a decode (a latent's tiles are an eighth of them), each run through
/// `run` (a whole-clip encode giving the mean channels, or a decode) and blended with cosine ramps over the overlaps.
pub fn tiled(x: &Video, encode: bool, tile: (usize, usize), overlap: (usize, usize), run: &dyn Fn(&Video) -> Result<Video>) -> Result<Video> {
    const SF_S: usize = 8;
    const SF_T: usize = 4;
    let clamp = |o: usize, t: usize| o.min(t.max(1) - 1);
    let (th, tw, oh, ow, blend_h, blend_w, target);
    if encode {
        (th, tw) = tile;
        (oh, ow) = (clamp(overlap.0, th), clamp(overlap.1, tw));
        (blend_h, blend_w) = (oh / SF_S, ow / SF_S);
        target = ((x.t + SF_T - 1) / SF_T, x.h.div_ceil(SF_S), x.w.div_ceil(SF_S));
    } else {
        (th, tw) = ((tile.0 / SF_S).max(1), (tile.1 / SF_S).max(1));
        (oh, ow) = (clamp(overlap.0 / SF_S, th), clamp(overlap.1 / SF_S, tw));
        (blend_h, blend_w) = (oh * SF_S, ow * SF_S);
        target = ((x.t * SF_T - (SF_T - 1)).max(1), x.h * SF_S, x.w * SF_S);
    }
    let crop = |v: &Video| -> Video {
        let (t, h, w) = (v.t.min(target.0), v.h.min(target.1), v.w.min(target.2));
        let mut out = Video::zeros(v.c, t, h, w);
        for c in 0..v.c {
            for a in 0..t {
                for y in 0..h {
                    out.data[((c * t + a) * h + y) * w..][..w].copy_from_slice(&v.data[((c * v.t + a) * v.h + y) * v.w..][..w]);
                }
            }
        }
        out
    };
    if x.h <= th && x.w <= tw {
        return Ok(crop(&run(x)?));
    }
    let (sh, sw) = ((th - oh).max(1), (tw - ow).max(1));
    let sub = |y0: usize, y1: usize, x0: usize, x1: usize| -> Video {
        let (h, w) = (y1 - y0, x1 - x0);
        let mut out = Video::zeros(x.c, x.t, h, w);
        for c in 0..x.c {
            for a in 0..x.t {
                for y in 0..h {
                    out.data[((c * x.t + a) * h + y) * w..][..w].copy_from_slice(&x.data[((c * x.t + a) * x.h + y0 + y) * x.w + x0..][..w]);
                }
            }
        }
        out
    };
    let ramp = |n: usize| -> Vec<f32> { (0..n).map(|i| { let t = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 }; (0.5 - 0.5 * (t * std::f64::consts::PI).cos()) as f32 }).collect() };
    let mut result: Option<(Video, Vec<f32>)> = None;
    for y0 in (0..x.h).step_by(sh) {
        let y1 = (y0 + th).min(x.h);
        if y0 > 0 && y1 - y0 <= oh {
            continue;
        }
        for x0 in (0..x.w).step_by(sw) {
            let x1 = (x0 + tw).min(x.w);
            if x0 > 0 && x1 - x0 <= ow {
                continue;
            }
            let out = run(&sub(y0, y1, x0, x1))?;
            let (res, count) = result.get_or_insert_with(|| (Video::zeros(out.c, target.0, target.1, target.2), vec![0.0; target.1 * target.2]));
            let (ys, xs) = if encode { (y0 / SF_S, x0 / SF_S) } else { (y0 * SF_S, x0 * SF_S) };
            let (cur_h, cur_w) = (blend_h.min(out.h / 2), blend_w.min(out.w / 2));
            let (mut wh, mut ww) = (vec![1.0f32; out.h], vec![1.0f32; out.w]);
            if cur_h > 0 {
                let r = ramp(cur_h);
                if y0 > 0 {
                    wh[..cur_h].copy_from_slice(&r);
                }
                if y1 < x.h {
                    for (i, v) in r.iter().enumerate() {
                        wh[out.h - cur_h + i] = 1.0 - v;
                    }
                }
            }
            if cur_w > 0 {
                let r = ramp(cur_w);
                if x0 > 0 {
                    ww[..cur_w].copy_from_slice(&r);
                }
                if x1 < x.w {
                    for (i, v) in r.iter().enumerate() {
                        ww[out.w - cur_w + i] = 1.0 - v;
                    }
                }
            }
            let valid_t = out.t.min(target.0);
            for c in 0..out.c {
                for a in 0..valid_t {
                    for yy in 0..out.h {
                        for xx in 0..out.w {
                            let wt = wh[yy] * ww[xx];
                            res.data[((c * target.0 + a) * target.1 + ys + yy) * target.2 + xs + xx] += out.data[((c * out.t + a) * out.h + yy) * out.w + xx] * wt;
                        }
                    }
                }
            }
            for yy in 0..out.h {
                for xx in 0..out.w {
                    count[(ys + yy) * target.2 + xs + xx] += wh[yy] * ww[xx];
                }
            }
        }
    }
    let (mut res, count) = result.context("no tiles")?;
    for c in 0..res.c {
        for a in 0..res.t {
            for p in 0..target.1 * target.2 {
                res.data[((c * res.t + a) * target.1 * target.2) + p] /= count[p].max(1e-6);
            }
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    /// `tools/seedvr2/reference_vae.py` writes the directory: `OJAS_SEEDVR_VAE_REF=<dir>`.
    #[test]
    fn matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_SEEDVR_VAE_REF") else { return };
        let ix = SafeIndex::open_file(format!("{dir}/seedvr2_vae.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        let st = SafeTensors::open(&format!("{dir}/seedvr2_vae_io.safetensors")).unwrap();
        for case in 0..3 {
            let video = |n: &str| {
                let s = st.shape(&format!("{case}.{n}")).unwrap().to_vec();
                Video::new(s[0], s[1], s[2], s[3], st.f32(&format!("{case}.{n}")).unwrap()).unwrap()
            };
            let (pix, lat) = (video("pix"), video("lat"));
            let enc = encode(&f, &pix).unwrap();
            let want = video("enc");
            assert_eq!((enc.c, enc.t, enc.h, enc.w), (want.c, want.t, want.h, want.w));
            let (e, d) = (crate::rel_l2(&enc.data, &want.data), crate::rel_l2(&decode(&f, &lat).unwrap().data, &video("dec").data));
            eprintln!("seedvr2 vae case {case}: encoder {e:.2e}, decoder {d:.2e}");
            assert!(e < 1e-4 && d < 1e-4, "{case}: {e} {d}");
        }
    }

    /// The reference implementation over the same tiny model: the directory also holds `tiled_io.safetensors` (`pix`, `enc`, `lat`, `dec`).
    #[test]
    fn tiling_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_SEEDVR_VAE_REF") else { return };
        let ix = SafeIndex::open_file(format!("{dir}/seedvr2_vae.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        let st = SafeTensors::open(&format!("{dir}/seedvr2_vae_tiled.safetensors")).unwrap();
        let video = |n: &str| {
            let s = st.shape(n).unwrap().to_vec();
            Video::new(s[0], s[1], s[2], s[3], st.f32(n).unwrap()).unwrap()
        };
        let (pix, lat) = (video("pix"), video("lat"));
        let mean = |v: Video| -> Video {
            let c = v.c / 2;
            Video { c, t: v.t, h: v.h, w: v.w, data: v.data[..c * v.t * v.h * v.w].to_vec() }
        };
        let enc = tiled(&pix, true, (24, 24), (8, 8), &|t| Ok(mean(encode(&f, t)?))).unwrap();
        let want = video("enc");
        assert_eq!((enc.c, enc.t, enc.h, enc.w), (want.c, want.t, want.h, want.w));
        let e = crate::rel_l2(&enc.data, &want.data);
        let dec = tiled(&lat, false, (24, 24), (8, 8), &|t| decode(&f, t)).unwrap();
        let want = video("dec");
        assert_eq!((dec.c, dec.t, dec.h, dec.w), (want.c, want.t, want.h, want.w));
        let d = crate::rel_l2(&dec.data, &want.data);
        eprintln!("seedvr2 vae tiled: encoder {e:.2e}, decoder {d:.2e}");
        assert!(e < 1e-4 && d < 1e-4, "{e} {d}");
    }
}
