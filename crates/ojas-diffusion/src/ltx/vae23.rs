//! The convolutional video autoencoder of LTX 2.3 (`CausalVideoAutoencoder`) on the host: pixel norm, residual
//! blocks of causal 3-D convolutions, depth-to-space upsamplers in the decoder and space-to-depth downsamplers in the
//! encoder, with the frames of a clip handled whole (the reference implementation's decoder cuts a clip into chunks and carries the
//! convolutions' history across them; the result is the same as running the clip in one piece, which is what this
//! does). Written from the reference implementation's `ldm/lightricks/vae/causal_video_autoencoder.py` and checked against it.
//!
//! A clip is `[channels][frames][height][width]`, pixels in `-1..=1`, a latent has 128 channels.
//!
//! Not read: `timestep_conditioning` (the released 2.3 file has it off), `inject_noise` and the layer-norm kind.

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::safetensors::SafeTensors;
use serde_json::Value;

/// `[channels][frames][height][width]`
#[derive(Clone, Debug)]
pub struct Clip {
    pub c: usize,
    pub f: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Clip {
    pub fn new(c: usize, f: usize, h: usize, w: usize, data: Vec<f32>) -> Clip {
        assert_eq!(data.len(), c * f * h * w, "clip data");
        Clip { c, f, h, w, data }
    }
    fn zeros(c: usize, f: usize, h: usize, w: usize) -> Clip {
        Clip { c, f, h, w, data: vec![0.0; c * f * h * w] }
    }
    fn plane(&self) -> usize {
        self.h * self.w
    }
    /// frames `a..b`
    fn frames(&self, a: usize, b: usize) -> Clip {
        let mut out = Clip::zeros(self.c, b - a, self.h, self.w);
        let n = self.plane();
        for c in 0..self.c {
            out.data[c * (b - a) * n..(c + 1) * (b - a) * n].copy_from_slice(&self.data[(c * self.f + a) * n..(c * self.f + b) * n]);
        }
        out
    }
}

/// One entry of `encoder_blocks` or `decoder_blocks`.
#[derive(Clone, Debug, PartialEq)]
pub enum Block {
    /// `num_layers` residual blocks
    ResX(usize),
    /// down: space-to-depth with a convolution and a grouped-mean shortcut; stride, channel multiplier
    Down { stride: [usize; 3], multiplier: usize },
    /// up: a convolution to `prod(stride) * c / multiplier` channels, then depth-to-space; the input is added when `residual`
    Up { stride: [usize; 3], multiplier: usize, residual: bool },
}

#[derive(Clone, Debug)]
pub struct VaeConfig {
    pub latent_channels: usize,
    pub patch: usize,
    pub encoder: Vec<Block>,
    pub decoder: Vec<Block>,
    pub encoder_base: usize,
    pub decoder_base: usize,
    /// spatial padding of the convolutions: `zeros` or `reflect`
    pub reflect: bool,
}

fn blocks(v: &Value, key: &str, down: bool) -> Result<Vec<Block>> {
    let Some(list) = v.get(key).and_then(Value::as_array) else { return Ok(vec![]) };
    list.iter()
        .map(|b| {
            let name = b[0].as_str().context("a block without a name")?;
            let p = &b[1];
            let get = |k: &str, d: usize| p.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize);
            let layers = if p.is_u64() { p.as_u64().unwrap() as usize } else { get("num_layers", 1) };
            let multiplier = get("multiplier", if down { 2 } else { 1 });
            let residual = p.get("residual").and_then(Value::as_bool).unwrap_or(false);
            if p.get("inject_noise").and_then(Value::as_bool).unwrap_or(false) {
                bail!("{key}: `inject_noise` is not read");
            }
            Ok(match (name, down) {
                ("res_x", _) => Block::ResX(layers),
                ("compress_all_res", true) => Block::Down { stride: [2, 2, 2], multiplier },
                ("compress_space_res", true) => Block::Down { stride: [1, 2, 2], multiplier },
                ("compress_time_res", true) => Block::Down { stride: [2, 1, 1], multiplier },
                ("compress_all", false) => Block::Up { stride: [2, 2, 2], multiplier, residual },
                ("compress_space", false) => Block::Up { stride: [1, 2, 2], multiplier, residual },
                ("compress_time", false) => Block::Up { stride: [2, 1, 1], multiplier, residual },
                (n, _) => bail!("{key}: the block `{n}` is not read"),
            })
        })
        .collect()
}

impl VaeConfig {
    /// From the `vae` entry of a checkpoint's `config` (or the entry itself).
    pub fn from_json(text: &str) -> Result<VaeConfig> {
        let v: Value = serde_json::from_str(text)?;
        let v = v.get("vae").unwrap_or(&v);
        ensure!(v["dims"].as_u64().unwrap_or(3) == 3, "only 3-D autoencoders are read");
        ensure!(v.get("norm_layer").and_then(Value::as_str).unwrap_or("group_norm") == "pixel_norm", "only `pixel_norm` is read");
        ensure!(!v.get("timestep_conditioning").and_then(Value::as_bool).unwrap_or(false), "`timestep_conditioning` is not read");
        ensure!(!v.get("causal_decoder").and_then(Value::as_bool).unwrap_or(false), "a causal decoder is not read");
        let base = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(128) as usize;
        Ok(VaeConfig {
            latent_channels: v["latent_channels"].as_u64().unwrap_or(128) as usize,
            patch: v.get("patch_size").and_then(Value::as_u64).unwrap_or(1) as usize,
            encoder: blocks(v, "encoder_blocks", true)?,
            decoder: blocks(v, "decoder_blocks", false)?,
            encoder_base: base("encoder_base_channels"),
            decoder_base: base("decoder_base_channels"),
            reflect: v.get("spatial_padding_mode").and_then(Value::as_str) == Some("reflect"),
        })
    }

    /// Channels at the decoder's input blocks (the product of its multipliers times the base).
    fn decoder_width(&self) -> usize {
        self.decoder.iter().fold(self.decoder_base, |c, b| match b {
            Block::Up { multiplier, .. } => c * multiplier,
            _ => c,
        })
    }

    /// `(time, space)` the decoder multiplies a latent by (before the patch), and the frames it drops.
    pub fn scale(&self) -> (usize, usize) {
        self.decoder.iter().fold((1, 1), |(t, s), b| match b {
            Block::Up { stride, .. } => (t * stride[0], s * stride[1]),
            _ => (t, s),
        })
    }
}

struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    cout: usize,
    cin: usize,
}

struct Res {
    c1: Conv,
    c2: Conv,
}

enum Stage {
    Res(Vec<Res>),
    Down { conv: Conv, stride: [usize; 3], group: usize },
    Up { conv: Conv, stride: [usize; 3], reduction: usize, residual: bool },
}

pub struct Vae {
    pub config: VaeConfig,
    dec_in: Conv,
    dec: Vec<Stage>,
    dec_out: Conv,
    enc_in: Conv,
    enc: Vec<Stage>,
    enc_out: Conv,
    mean: Vec<f32>,
    std: Vec<f32>,
}

fn load_conv(st: &SafeTensors, p: &str) -> Result<Conv> {
    let s = st.shape(&format!("{p}.weight"))?.to_vec();
    ensure!(s.len() == 5 && s[2..] == [3, 3, 3], "{p}: a convolution of shape {s:?}");
    Ok(Conv { w: st.f32(&format!("{p}.weight"))?, b: st.f32(&format!("{p}.bias"))?, cout: s[0], cin: s[1] })
}

/// A source index for position `p` of `len` after `pad` extra positions are put in front: out of range maps to the
/// edge (`replicate`), is mirrored (`reflect`) or is `None` (zeros).
fn pad_index(p: isize, len: usize, mode: u8) -> Option<usize> {
    let n = len as isize;
    if (0..n).contains(&p) {
        return Some(p as usize);
    }
    match mode {
        0 => None,
        1 => Some(p.clamp(0, n - 1) as usize),
        _ => {
            let q = if p < 0 { -p } else { 2 * (n - 1) - p };
            Some(q.clamp(0, n - 1) as usize)
        }
    }
}

/// A 3x3x3 convolution, stride 1: `front` and `back` frames of the first and last frame repeated in time, one row and
/// column of padding in space (zeros or mirrored).
fn conv3(x: &Clip, c: &Conv, front: usize, back: usize, reflect: bool) -> Clip {
    assert_eq!(x.c, c.cin, "convolution input channels");
    let (f, h, w) = (x.f, x.h, x.w);
    let fo = f + front + back - 2;
    let mut out = Clip::zeros(c.cout, fo, h, w);
    let plane = h * w;
    // the padded input, frame by frame: [cin][f + front + back][h + 2][w + 2]
    let (fp, hp, wp) = (f + front + back, h + 2, w + 2);
    let mut pad = vec![0.0f32; c.cin * fp * hp * wp];
    for i in 0..c.cin {
        for t in 0..fp {
            let src_t = pad_index(t as isize - front as isize, f, 1).unwrap();
            for y in 0..hp {
                let Some(sy) = pad_index(y as isize - 1, h, if reflect { 2 } else { 0 }) else { continue };
                for xx in 0..wp {
                    if let Some(sx) = pad_index(xx as isize - 1, w, if reflect { 2 } else { 0 }) {
                        pad[((i * fp + t) * hp + y) * wp + xx] = x.data[((i * f + src_t) * h + sy) * w + sx];
                    }
                }
            }
        }
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(c.cout.max(1));
    let per = c.cout.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk, o0) in out.data.chunks_mut(per * fo * plane).zip((0..).step_by(per)) {
            let pad = &pad;
            s.spawn(move || {
                for (k, dst) in chunk.chunks_mut(fo * plane).enumerate() {
                    let o = o0 + k;
                    dst.iter_mut().for_each(|v| *v = c.b[o]);
                    for i in 0..c.cin {
                        for dt in 0..3 {
                            for dy in 0..3 {
                                for dx in 0..3 {
                                    let wv = c.w[((o * c.cin + i) * 3 + dt) * 9 + dy * 3 + dx];
                                    for t in 0..fo {
                                        for y in 0..h {
                                            let src = &pad[((i * fp + t + dt) * hp + y + dy) * wp + dx..][..w];
                                            let d = &mut dst[(t * h + y) * w..][..w];
                                            for (d, s) in d.iter_mut().zip(src) {
                                                *d += wv * s;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// `x / sqrt(mean over channels of x^2 + 1e-8)` at every position.
fn pixel_norm(x: &mut Clip) {
    let n = x.f * x.plane();
    for p in 0..n {
        let mut s = 0.0f64;
        for c in 0..x.c {
            let v = x.data[c * n + p] as f64;
            s += v * v;
        }
        let r = 1.0 / (s / x.c as f64 + 1e-8).sqrt();
        for c in 0..x.c {
            x.data[c * n + p] = (x.data[c * n + p] as f64 * r) as f32;
        }
    }
}

fn silu(x: &mut Clip) {
    x.data.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
}

fn add(a: &mut Clip, b: &Clip) {
    assert_eq!((a.c, a.f, a.h, a.w), (b.c, b.f, b.h, b.w), "residual shapes");
    a.data.iter_mut().zip(&b.data).for_each(|(a, b)| *a += b);
}

/// `(c p1 p2 p3) d h w` to `c (d p1) (h p2) (w p3)`
fn depth_to_space(x: &Clip, s: [usize; 3]) -> Clip {
    let k = s[0] * s[1] * s[2];
    let mut out = Clip::zeros(x.c / k, x.f * s[0], x.h * s[1], x.w * s[2]);
    for c in 0..out.c {
        for p1 in 0..s[0] {
            for p2 in 0..s[1] {
                for p3 in 0..s[2] {
                    let ic = c * k + (p1 * s[1] + p2) * s[2] + p3;
                    for d in 0..x.f {
                        for y in 0..x.h {
                            for xx in 0..x.w {
                                out.data[((c * out.f + d * s[0] + p1) * out.h + y * s[1] + p2) * out.w + xx * s[2] + p3] = x.data[((ic * x.f + d) * x.h + y) * x.w + xx];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// `c (d p1) (h p2) (w p3)` to `(c p1 p2 p3) d h w`
fn space_to_depth(x: &Clip, s: [usize; 3]) -> Clip {
    let k = s[0] * s[1] * s[2];
    let mut out = Clip::zeros(x.c * k, x.f / s[0], x.h / s[1], x.w / s[2]);
    for c in 0..x.c {
        for p1 in 0..s[0] {
            for p2 in 0..s[1] {
                for p3 in 0..s[2] {
                    let oc = c * k + (p1 * s[1] + p2) * s[2] + p3;
                    for d in 0..out.f {
                        for y in 0..out.h {
                            for xx in 0..out.w {
                                out.data[((oc * out.f + d) * out.h + y) * out.w + xx] = x.data[((c * x.f + d * s[0] + p1) * x.h + y * s[1] + p2) * x.w + xx * s[2] + p3];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// `[c][frames][h][w]` to `[c patch patch][frames][h / patch][w / patch]`, channel `(c r q)` for column offset `r`
/// and row offset `q`.
pub fn patchify(x: &Clip, p: usize) -> Clip {
    if p == 1 {
        return x.clone();
    }
    let mut out = Clip::zeros(x.c * p * p, x.f, x.h / p, x.w / p);
    for c in 0..x.c {
        for r in 0..p {
            for q in 0..p {
                let oc = (c * p + r) * p + q;
                for t in 0..x.f {
                    for y in 0..out.h {
                        for xx in 0..out.w {
                            out.data[((oc * out.f + t) * out.h + y) * out.w + xx] = x.data[((c * x.f + t) * x.h + y * p + q) * x.w + xx * p + r];
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn unpatchify(x: &Clip, p: usize) -> Clip {
    if p == 1 {
        return x.clone();
    }
    let mut out = Clip::zeros(x.c / (p * p), x.f, x.h * p, x.w * p);
    for c in 0..out.c {
        for r in 0..p {
            for q in 0..p {
                let ic = (c * p + r) * p + q;
                for t in 0..x.f {
                    for y in 0..x.h {
                        for xx in 0..x.w {
                            out.data[((c * out.f + t) * out.h + y * p + q) * out.w + xx * p + r] = x.data[((ic * x.f + t) * x.h + y) * x.w + xx];
                        }
                    }
                }
            }
        }
    }
    out
}

impl Vae {
    pub fn load(st: &SafeTensors, config: VaeConfig) -> Result<Vae> {
        let conv = |p: String| load_conv(st, &format!("{p}.conv"));
        let res_stage = |p: &str, n: usize| -> Result<Stage> {
            Ok(Stage::Res((0..n).map(|i| Ok(Res { c1: conv(format!("{p}.res_blocks.{i}.conv1"))?, c2: conv(format!("{p}.res_blocks.{i}.conv2"))? })).collect::<Result<_>>()?))
        };
        let mut dec = vec![];
        for (i, b) in config.decoder.iter().rev().enumerate() {
            let p = format!("decoder.up_blocks.{i}");
            dec.push(match b {
                Block::ResX(n) => res_stage(&p, *n)?,
                Block::Up { stride, multiplier, residual } => Stage::Up { conv: conv(format!("{p}.conv"))?, stride: *stride, reduction: *multiplier, residual: *residual },
                Block::Down { .. } => bail!("a downsampling block in the decoder"),
            });
        }
        let mut enc = vec![];
        let mut width = config.encoder_base;
        for (i, b) in config.encoder.iter().enumerate() {
            let p = format!("encoder.down_blocks.{i}");
            enc.push(match b {
                Block::ResX(n) => res_stage(&p, *n)?,
                Block::Down { stride, multiplier } => {
                    let out = width * multiplier;
                    let group = width * stride.iter().product::<usize>() / out;
                    width = out;
                    Stage::Down { conv: conv(format!("{p}.conv"))?, stride: *stride, group }
                }
                Block::Up { .. } => bail!("an upsampling block in the encoder"),
            });
        }
        let vae = Vae {
            dec_in: conv("decoder.conv_in".into())?,
            dec,
            dec_out: conv("decoder.conv_out".into())?,
            enc_in: conv("encoder.conv_in".into())?,
            enc,
            enc_out: conv("encoder.conv_out".into())?,
            mean: st.f32("per_channel_statistics.mean-of-means")?,
            std: st.f32("per_channel_statistics.std-of-means")?,
            config,
        };
        ensure!(vae.dec_in.cout == vae.config.decoder_width(), "decoder.conv_in has {} outputs, the blocks say {}", vae.dec_in.cout, vae.config.decoder_width());
        ensure!(vae.mean.len() == vae.config.latent_channels, "{} channel statistics for {} channels", vae.mean.len(), vae.config.latent_channels);
        Ok(vae)
    }

    /// Open `path` (a one-file checkpoint with `vae.` names, or a file of the autoencoder alone) and its `config` entry.
    pub fn open(path: &str) -> Result<Vae> {
        let st = SafeTensors::open_prefixed(path, "vae.")?;
        let config = st.metadata("config").context("the file has no `config` in its header")?;
        Vae::load(&st, VaeConfig::from_json(config)?)
    }

    fn resnet(&self, x: &Clip, r: &Res, front: usize, back: usize) -> Clip {
        let mut h = x.clone();
        pixel_norm(&mut h);
        silu(&mut h);
        let mut h = conv3(&h, &r.c1, front, back, self.config.reflect);
        pixel_norm(&mut h);
        silu(&mut h);
        let mut h = conv3(&h, &r.c2, front, back, self.config.reflect);
        add(&mut h, x);
        h
    }

    /// Latent `[128][f][h][w]` (normalised) to pixels `[3][1 + 8 (f - 1)][32 h][32 w]`.
    pub fn decode(&self, z: &Clip) -> Result<Clip> {
        ensure!(z.c == self.config.latent_channels, "a latent of {} channels", z.c);
        let mut x = z.clone();
        for c in 0..x.c {
            let n = x.f * x.plane();
            x.data[c * n..(c + 1) * n].iter_mut().for_each(|v| *v = *v * self.std[c] + self.mean[c]);
        }
        let rf = self.config.reflect;
        // not causal: one frame of padding at each end
        let mut x = conv3(&x, &self.dec_in, 1, 1, rf);
        for s in &self.dec {
            x = match s {
                Stage::Res(rs) => rs.iter().fold(x, |x, r| self.resnet(&x, r, 1, 1)),
                Stage::Up { conv, stride, reduction, residual } => {
                    let mut y = depth_to_space(&conv3(&x, conv, 1, 1, rf), *stride);
                    let drop = stride[0] == 2;
                    if drop {
                        y = y.frames(1, y.f);
                    }
                    if *residual {
                        let k: usize = stride.iter().product();
                        let mut skip = depth_to_space(&x, *stride);
                        // repeated whole along channels
                        let rep = k / reduction;
                        let mut tiled = Clip::zeros(skip.c * rep, skip.f, skip.h, skip.w);
                        for r in 0..rep {
                            tiled.data[r * skip.data.len()..(r + 1) * skip.data.len()].copy_from_slice(&skip.data);
                        }
                        skip = tiled;
                        if drop {
                            skip = skip.frames(1, skip.f);
                        }
                        add(&mut y, &skip);
                    }
                    y
                }
                Stage::Down { .. } => unreachable!("checked at load"),
            };
        }
        pixel_norm(&mut x);
        silu(&mut x);
        let x = conv3(&x, &self.dec_out, 1, 1, rf);
        Ok(unpatchify(&x, self.config.patch))
    }

    /// Pixels `[3][frames][h][w]` to the normalised latent `[128][1 + (frames - 1) / 8][h / 32][w / 32]`; frames beyond
    /// the last whole group of 8 after the first are not read.
    pub fn encode(&self, clip: &Clip) -> Result<Clip> {
        let keep = 1.max(1 + (clip.f - 1) / 8 * 8);
        let rf = self.config.reflect;
        let mut x = patchify(&clip.frames(0, keep), self.config.patch);
        // causal: two frames of padding in front only
        x = conv3(&x, &self.enc_in, 2, 0, rf);
        for s in &self.enc {
            x = match s {
                Stage::Res(rs) => rs.iter().fold(x, |x, r| self.resnet(&x, r, 2, 0)),
                Stage::Down { conv, stride, group } => {
                    if stride[0] == 2 {
                        // the first frame is doubled so that the frames pair up
                        let first = x.frames(0, 1);
                        let mut y = Clip::zeros(x.c, x.f + 1, x.h, x.w);
                        let n = x.plane();
                        for c in 0..x.c {
                            y.data[c * (x.f + 1) * n..][..n].copy_from_slice(&first.data[c * n..(c + 1) * n]);
                            y.data[c * (x.f + 1) * n + n..(c + 1) * (x.f + 1) * n].copy_from_slice(&x.data[c * x.f * n..(c + 1) * x.f * n]);
                        }
                        x = y;
                    }
                    ensure!(x.f % stride[0] == 0 && x.h % stride[1] == 0 && x.w % stride[2] == 0, "a clip of {}x{}x{} does not divide by {stride:?}", x.f, x.h, x.w);
                    let mut skip = space_to_depth(&x, *stride);
                    // channels in groups of `group` averaged
                    let (cg, n) = (skip.c / group, skip.f * skip.plane());
                    let mut mean = Clip::zeros(cg, skip.f, skip.h, skip.w);
                    for c in 0..cg {
                        for g in 0..*group {
                            for p in 0..n {
                                mean.data[c * n + p] += skip.data[(c * group + g) * n + p] / *group as f32;
                            }
                        }
                    }
                    skip = mean;
                    let mut y = space_to_depth(&conv3(&x, conv, 2, 0, rf), *stride);
                    add(&mut y, &skip);
                    y
                }
                Stage::Up { .. } => unreachable!("checked at load"),
            };
        }
        pixel_norm(&mut x);
        silu(&mut x);
        let x = conv3(&x, &self.enc_out, 2, 0, rf);
        // the first `latent_channels` of the output are the means
        let lc = self.config.latent_channels;
        let n = x.f * x.plane();
        let mut out = Clip::zeros(lc, x.f, x.h, x.w);
        for c in 0..lc {
            for p in 0..n {
                out.data[c * n + p] = (x.data[c * n + p] - self.mean[c]) / self.std[c];
            }
        }
        Ok(out)
    }
}
