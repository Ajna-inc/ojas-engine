//! SeedVR2's transformer ("NaDiT", the 3B layout) on the CPU, one clip at a time: a reference after the reference implementation's
//! the reference implementation (`NaDiT`, `NaMMSRTransformerBlock`, `NaSwinAttention`, `NaMMRotaryEmbedding3d`, `AdaSingle`).
//!
//! The clip's latent (noisy, 16 channels) and its conditioning (17 channels) are joined, cut into 1x2x2 patches and projected
//! to tokens. Every block norms its input without weights and modulates it with `x * (scale + scale_param) + shift +
//! shift_param` (one shift, scale and gate per layer and token width from the noise level's embedding, no "1 +"), attends,
//! gates the result, adds it, and does the same around a SwiGLU feed-forward. Attention is cut into windows over the
//! (frames, rows, columns) of tokens: a clip of tokens is split in 4 x 3 x 3 windows by a rule that depends on the picture's
//! size relative to 720p, and every other block shifts the cut by half a window. Each window attends over its own video
//! tokens and all of the text tokens; the text tokens' results are the mean over the windows. The rotary turns each head's
//! first values by three axes, a video token by its place *inside its window* (the frame counted after the text's length),
//! a text token by its row on all three axes. The last block does not modulate or feed the text (nothing reads it after).
//! The output is the velocity of the clip. The 7B layout (a GELU feed-forward, no text rotary, a pixel rotary over each window's own
//! `-1..1` grid, text kept to the last block) is read when the file has no SwiGLU gate.

use anyhow::{bail, ensure, Context, Result};

use crate::mmdit::rms_norm;
use crate::qwen_image_v1::{lin, Named};

pub const PATCH: usize = 2;
pub const THETA: f64 = 10000.0;
pub const WINDOWS: [usize; 3] = [4, 3, 3];
/// Tokens (rows x columns) in a 720p picture after patching: the window rule scales a picture to this area.
pub const REF_AREA: usize = 45 * 80;
pub const MAX_WINDOW_FRAMES: usize = 30;
pub const SINUSOIDAL: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub dim: usize,
    pub heads: usize,
    pub head: usize,
    pub layers: usize,
    /// Channels of the latent and of the conditioning (the latent's and one more, the mask).
    pub latent: usize,
    pub cond: usize,
    /// Width of a text row before `txt_in`.
    pub text: usize,
    pub eps: f32,
    /// Values of a head the rotary turns: 2 x 3 x (rotary width / 3 / 2).
    pub rot: usize,
    pub rope_dim: usize,
    /// The 7B layout: a GELU feed-forward, a plain 3-D rotary over each window (no text rotary, the window's own `-1..1` grid), the
    /// last block feeds the text too.
    pub seven_b: bool,
}

impl Config {
    pub fn read(f: &Named) -> Result<Config> {
        ensure!(f.has("blocks.0.attn.proj_qkv.vid.weight") || f.has("blocks.0.attn.proj_qkv.all.weight"), "not a SeedVR2 transformer");
        ensure!(f.has("vid_out_ada.out_scale") || !f.has("vid_out_norm.weight"), "an output norm without its modulation");
        let patch_in = f.shape("vid_in.proj.weight")?;
        let (dim, per) = (patch_in[0], patch_in[1] / (PATCH * PATCH));
        let head = f.shape(&format!("blocks.0.attn.norm_q.{}.weight", if f.has("blocks.0.attn.norm_q.vid.weight") { "vid" } else { "all" }))?[0];
        let layers = (0..).take_while(|i| f.has(&format!("blocks.{i}.attn.proj_qkv.vid.weight")) || f.has(&format!("blocks.{i}.attn.proj_qkv.all.weight"))).count();
        let latent = f.shape("vid_out.proj.weight")?[0] / (PATCH * PATCH);
        let text = if f.has("txt_in.weight") { f.shape("txt_in.weight")?[1] } else { dim };
        let freqs = f.shape("blocks.0.attn.rope.rope.freqs").map(|s| s[0]).unwrap_or(0);
        let seven_b = !(f.has("blocks.0.mlp.vid.proj_in_gate.weight") || f.has("blocks.0.mlp.all.proj_in_gate.weight"));
        ensure!(freqs > 0, "the rotary's frequencies (blocks.*.attn.rope.rope.freqs) are missing");
        let inner = f.shape(&format!("blocks.0.attn.proj_qkv.{}.weight", if f.has("blocks.0.attn.proj_qkv.vid.weight") { "vid" } else { "all" }))?[0] / 3;
        ensure!(inner % head == 0 && inner == dim, "attention of width {inner} over a model of {dim}");
        ensure!(6 * freqs <= head, "{freqs} rotary frequencies a axis do not fit a head of {head}");
        Ok(Config { dim, heads: inner / head, head, layers, latent, cond: per - latent, text, eps: 1e-5, rot: 6 * freqs, rope_dim: freqs, seven_b })
    }
}

pub struct Step<'a> {
    /// `[latent][frames][height][width]`, the noisy latent, and the conditioning `[cond][frames][height][width]`.
    pub latent: &'a [f32],
    pub cond: &'a [f32],
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    /// The noise level as the sampler gives it to the network.
    pub timestep: f32,
    /// Text rows `[rows][text]`.
    pub context: &'a [f32],
    /// Tokens in a 720p picture, for the window rule (`REF_AREA`).
    pub window_area: usize,
}

/// A window: ranges of frames, rows and columns of tokens.
pub type Win = [(usize, usize); 3];

fn round_even(v: f64) -> i64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r as i64 % 2 != 0 {
        r as i64 - v.signum() as i64
    } else {
        r as i64
    }
}

/// The windows of a clip of `size` tokens and the order they are listed in (columns, then rows, then frames), after
/// `make_720Pwindows_bysize` or, `shifted`, `make_shifted_720Pwindows_bysize`.
pub fn windows(size: [usize; 3], num: [usize; 3], area: usize, shifted: bool) -> Vec<Win> {
    let [t, h, w] = size;
    let scale = (area as f64 / (h * w) as f64).sqrt();
    let (rh, rw) = (round_even(h as f64 * scale) as usize, round_even(w as f64 * scale) as usize);
    let (wh, ww) = (rh.div_ceil(num[1]), rw.div_ceil(num[2]));
    let wt = t.min(MAX_WINDOW_FRAMES).div_ceil(num[0]);
    let mut out = Vec::new();
    if !shifted {
        let (nt, nh, nw) = (t.div_ceil(wt), h.div_ceil(wh), w.div_ceil(ww));
        for iw in 0..nw {
            for ih in 0..nh {
                for it in 0..nt {
                    out.push([(it * wt, ((it + 1) * wt).min(t)), (ih * wh, ((ih + 1) * wh).min(h)), (iw * ww, ((iw + 1) * ww).min(w))]);
                }
            }
        }
    } else {
        let s = |win: usize, len: usize| if win < len { 0.5f64 } else { 0.0 };
        let (st, sh, sw) = (s(wt, t), s(wh, h), s(ww, w));
        let n = |len: f64, win: usize, shift: f64| {
            let c = ((len - shift) / win as f64).ceil() as usize;
            if shift > 0.0 { c + 1 } else { 1 }
        };
        let (nt, nh, nw) = (n(t as f64, wt, st), n(h as f64, wh, sh), n(w as f64, ww, sw));
        let span = |i: usize, shift: f64, win: usize, len: usize| {
            let lo = (((i as f64 - shift) * win as f64) as i64).max(0) as usize;
            let hi = ((((i as f64 - shift + 1.0) * win as f64) as i64).max(0) as usize).min(len);
            (lo, hi)
        };
        for iw in 0..nw {
            for ih in 0..nh {
                for it in 0..nt {
                    let (a, b, c) = (span(it, st, wt, t), span(ih, sh, wh, h), span(iw, sw, ww, w));
                    if a.1 > a.0 && b.1 > b.0 && c.1 > c.0 {
                        out.push([a, b, c]);
                    }
                }
            }
        }
    }
    out
}

/// The sinusoidal embedding of the noise level: `[sin, cos]` of `t * 10000^(-i / 128)`.
fn time_embedding(t: f32) -> Vec<f32> {
    let half = SINUSOIDAL / 2;
    let a: Vec<f32> = (0..half).map(|i| t * (-(10000f64.ln()) * i as f64 / half as f64).exp() as f32).collect();
    a.iter().map(|v| v.sin()).chain(a.iter().map(|v| v.cos())).collect()
}

fn silu(x: &mut [f32]) {
    x.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
}

/// Angles of a rotary position: `freqs[i] = 1 / theta^(2i / d)` over `d = rotary width / 3`; `pos[axis]` for the three axes.
fn angles(freqs: &[f32], pos: [usize; 3]) -> Vec<f32> {
    pos.iter().flat_map(|&p| freqs.iter().map(move |f| p as f32 * f)).collect()
}

/// Turn the first `2 * angles.len()` values of every head of `x` (`[rows][heads][head]`) pairwise by `angles[row]`.
/// The 7B's angles: `pos` in `-1..1` on each axis, frequencies `linspace(1, 128, n) * pi`.
fn pixel_angles(freqs: &[f32], pos: [f32; 3]) -> Vec<f32> {
    pos.iter().flat_map(|&p| freqs.iter().map(move |f| p * f)).collect()
}

/// `linspace(-1, 1, n)[i]` as the reference framework makes it.
fn lin_pos(i: usize, n: usize) -> f32 {
    if n == 1 { -1.0 } else { (-1.0 + 2.0 * i as f64 / (n - 1) as f64) as f32 }
}

fn rotate(x: &mut [f32], heads: usize, head: usize, ang: &[Vec<f32>]) {
    for (row, a) in x.chunks_exact_mut(heads * head).zip(ang) {
        for h in row.chunks_exact_mut(head) {
            for (i, th) in a.iter().enumerate() {
                let (s, c) = th.sin_cos();
                let (x0, x1) = (h[2 * i], h[2 * i + 1]);
                h[2 * i] = c * x0 - s * x1;
                h[2 * i + 1] = s * x0 + c * x1;
            }
        }
    }
}

fn branch<'a>(f: &Named, block: &str, part: &str, which: &'a str) -> String {
    let shared = f.has(&format!("{block}.attn.proj_qkv.all.weight"));
    format!("{block}.{part}.{}", if shared { "all" } else { which })
}

/// RMS norm without weights, rows of `d`.
fn plain_norm(x: &mut [f32], d: usize, eps: f32) {
    rms_norm(x, &vec![1.0; d], eps);
}

struct Mod {
    shift: Vec<f32>,
    scale: Vec<f32>,
    gate: Vec<f32>,
}

/// The embedding's slice for layer `idx` of 2 plus the parameters of the branch: values are `[dim][layer][3]`.
fn modulation(f: &Named, ada: &str, layer: &str, idx: usize, emb: &[f32], dim: usize, params: bool) -> Result<Mod> {
    let part = |k: usize| (0..dim).map(|d| emb[(d * 2 + idx) * 3 + k]).collect::<Vec<f32>>();
    let (mut shift, mut scale, mut gate) = (part(0), part(1), part(2));
    if params {
        for (v, n) in [(&mut shift, "shift"), (&mut scale, "scale"), (&mut gate, "gate")] {
            if let Ok(p) = f.f32(&format!("{ada}.{layer}_{n}")) {
                v.iter_mut().zip(p).for_each(|(a, b)| *a += b);
            }
        }
    }
    Ok(Mod { shift, scale, gate })
}

fn modulate_in(x: &mut [f32], m: &Mod) {
    let d = m.shift.len();
    for row in x.chunks_exact_mut(d) {
        for (i, v) in row.iter_mut().enumerate() {
            *v = *v * m.scale[i] + m.shift[i];
        }
    }
}

fn modulate_out(x: &mut [f32], m: &Mod) {
    let d = m.gate.len();
    for row in x.chunks_exact_mut(d) {
        row.iter_mut().zip(&m.gate).for_each(|(v, g)| *v *= g);
    }
}

fn feed_forward(f: &Named, p: &str, x: &[f32]) -> Result<Vec<f32>> {
    if !f.has(&format!("{p}.proj_in_gate.weight")) {
        let mut up = lin(f, &format!("{p}.proj_in"), x)?;
        up.iter_mut().for_each(|v| *v = 0.5 * *v * (1.0 + (0.797_884_56 * (*v + 0.044715 * *v * *v * *v)).tanh()));
        return lin(f, &format!("{p}.proj_out"), &up);
    }
    let mut gate = lin(f, &format!("{p}.proj_in_gate"), x)?;
    let up = lin(f, &format!("{p}.proj_in"), x)?;
    silu(&mut gate);
    gate.iter_mut().zip(up).for_each(|(a, b)| *a *= b);
    lin(f, &format!("{p}.proj_out"), &gate)
}

#[allow(clippy::too_many_arguments)]
fn block(f: &Named, i: usize, c: &Config, vid: &mut Vec<f32>, txt: &mut Vec<f32>, grid: [usize; 3], emb: &[f32], area: usize) -> Result<()> {
    let p = format!("blocks.{i}");
    let d = c.dim;
    let last = i == c.layers - 1 && !c.seven_b;
    let (nv, nt) = (vid.len() / d, txt.len() / d);
    let ada = |which: &str| branch(f, &p, "ada", which);

    // attention: norm, modulate, project
    let m_attn_v = modulation(f, &ada("vid"), "attn", 0, emb, d, true)?;
    let mut v_in = vid.clone();
    plain_norm(&mut v_in, d, c.eps);
    modulate_in(&mut v_in, &m_attn_v);
    let mut t_in = txt.clone();
    plain_norm(&mut t_in, d, c.eps);
    if !last {
        modulate_in(&mut t_in, &modulation(f, &ada("txt"), "attn", 0, emb, d, true)?);
    }
    let (qkv_v, qkv_t) = (lin(f, &branch(f, &p, "attn.proj_qkv", "vid"), &v_in)?, lin(f, &branch(f, &p, "attn.proj_qkv", "txt"), &t_in)?);
    let inner = d;
    let split = |qkv: &[f32], rows: usize, which: usize| -> Vec<f32> { (0..rows).flat_map(|r| qkv[r * 3 * inner + which * inner..r * 3 * inner + (which + 1) * inner].iter().copied()).collect() };
    let (mut qv, mut kv, vv) = (split(&qkv_v, nv, 0), split(&qkv_v, nv, 1), split(&qkv_v, nv, 2));
    let (mut qt, mut kt, vt) = (split(&qkv_t, nt, 0), split(&qkv_t, nt, 1), split(&qkv_t, nt, 2));
    for (x, name, which) in [(&mut qv, "norm_q", "vid"), (&mut kv, "norm_k", "vid"), (&mut qt, "norm_q", "txt"), (&mut kt, "norm_k", "txt")] {
        rms_norm(x, &f.f32(&format!("{}.weight", branch(f, &p, &format!("attn.{name}"), which)))?, c.eps);
    }

    // the rotary: a text row on all three axes, a video token by its place in its window, the frames after the text
    let freqs: Vec<f32> = if c.seven_b {
        let n = c.rope_dim;
        (0..n).map(|j| ((1.0 + (128.0 - 1.0) * if n == 1 { 0.0 } else { j as f64 / (n - 1) as f64 }) * std::f64::consts::PI) as f32).collect()
    } else {
        (0..c.rope_dim).map(|j| (1.0 / THETA.powf(2.0 * j as f64 / (2 * c.rope_dim) as f64)) as f32).collect()
    };
    if !c.seven_b {
        let ang_t: Vec<Vec<f32>> = (0..nt).map(|r| angles(&freqs, [r; 3])).collect();
        rotate_rows(&mut qt, c, &ang_t);
        rotate_rows(&mut kt, c, &ang_t);
    }

    let wins = windows(grid, WINDOWS, area, i % 2 == 1);
    let (heads, head) = (c.heads, c.head);
    let mut out_v = vec![0.0f32; nv * inner];
    let mut out_t = vec![0.0f32; nt * inner];
    let scale = 1.0 / (head as f32).sqrt();
    for w in &wins {
        let mut idx = Vec::new();
        let mut local = Vec::new();
        for (a, t) in (w[0].0..w[0].1).enumerate() {
            for (b, h) in (w[1].0..w[1].1).enumerate() {
                for (cc, x) in (w[2].0..w[2].1).enumerate() {
                    idx.push((t * grid[1] + h) * grid[2] + x);
                    local.push(if c.seven_b {
                        pixel_angles(&freqs, [lin_pos(a, w[0].1 - w[0].0), lin_pos(b, w[1].1 - w[1].0), lin_pos(cc, w[2].1 - w[2].0)])
                    } else {
                        angles(&freqs, [nt + a, b, cc])
                    });
                }
            }
        }
        let take = |src: &[f32]| -> Vec<f32> { idx.iter().flat_map(|&r| src[r * inner..(r + 1) * inner].iter().copied()).collect() };
        let (mut wq, mut wk, wv) = (take(&qv), take(&kv), take(&vv));
        rotate_rows(&mut wq, c, &local);
        rotate_rows(&mut wk, c, &local);
        // rows: the window's video tokens, then the text
        let (q, k, v) = ([wq, qt.clone()].concat(), [wk, kt.clone()].concat(), [wv, vt.clone()].concat());
        let rows = idx.len() + nt;
        for h in 0..heads {
            for r in 0..rows {
                let qr = &q[r * inner + h * head..r * inner + (h + 1) * head];
                let s: Vec<f32> = (0..rows).map(|j| qr.iter().zip(&k[j * inner + h * head..j * inner + (h + 1) * head]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let m = s.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                let mut o = vec![0.0f32; head];
                for (j, e) in e.iter().enumerate() {
                    o.iter_mut().zip(&v[j * inner + h * head..j * inner + (h + 1) * head]).for_each(|(o, v)| *o += e / z * v);
                }
                if r < idx.len() {
                    out_v[idx[r] * inner + h * head..idx[r] * inner + (h + 1) * head].copy_from_slice(&o);
                } else {
                    let t = r - idx.len();
                    out_t[t * inner + h * head..t * inner + (h + 1) * head].iter_mut().zip(&o).for_each(|(a, b)| *a += b / wins.len() as f32);
                }
            }
        }
    }
    let mut a_v = lin(f, &branch(f, &p, "attn.proj_out", "vid"), &out_v)?;
    modulate_out(&mut a_v, &m_attn_v);
    vid.iter_mut().zip(&a_v).for_each(|(a, b)| *a += b);
    let a_t = lin(f, &branch(f, &p, "attn.proj_out", "txt"), &out_t)?;
    let mut a_t = a_t;
    if !last {
        modulate_out(&mut a_t, &modulation(f, &ada("txt"), "attn", 0, emb, d, true)?);
        txt.iter_mut().zip(&a_t).for_each(|(a, b)| *a += b);
    }

    // feed-forward
    let m_mlp_v = modulation(f, &ada("vid"), "mlp", 1, emb, d, true)?;
    let mut v_in = vid.clone();
    plain_norm(&mut v_in, d, c.eps);
    modulate_in(&mut v_in, &m_mlp_v);
    let mut y = feed_forward(f, &branch(f, &p, "mlp", "vid"), &v_in)?;
    modulate_out(&mut y, &m_mlp_v);
    vid.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
    if !last {
        let m = modulation(f, &ada("txt"), "mlp", 1, emb, d, true)?;
        let mut t_in = txt.clone();
        plain_norm(&mut t_in, d, c.eps);
        modulate_in(&mut t_in, &m);
        let mut y = feed_forward(f, &branch(f, &p, "mlp", "txt"), &t_in)?;
        modulate_out(&mut y, &m);
        txt.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
    }
    Ok(())
}

fn rotate_rows(x: &mut [f32], c: &Config, ang: &[Vec<f32>]) {
    rotate(x, c.heads, c.head, ang);
}

/// The velocity of the clip, `[latent][frames][height][width]`.
pub fn reference(f: &Named, x: &Step) -> Result<Vec<f32>> {
    let c = Config::read(f)?;
    let d = c.dim;
    let (t, h, w) = (x.frames, x.height, x.width);
    ensure!(h % PATCH == 0 && w % PATCH == 0 && x.latent.len() == c.latent * t * h * w && x.cond.len() == c.cond * t * h * w, "a clip of {}x{t}x{h}x{w} latent and {} conditioning values", c.latent, x.cond.len());
    ensure!(!x.context.is_empty() && x.context.len() % c.text == 0, "text rows of {}", c.text);
    let (gh, gw) = (h / PATCH, w / PATCH);
    let grid = [t, gh, gw];

    // the noise level's embedding
    let mut e = lin(f, "emb_in.proj_in", &time_embedding(x.timestep))?;
    silu(&mut e);
    let mut e = lin(f, "emb_in.proj_hid", &e)?;
    silu(&mut e);
    let emb = lin(f, "emb_in.proj_out", &e)?;

    let mut txt = if f.has("txt_in.weight") { lin(f, "txt_in", x.context)? } else { x.context.to_vec() };

    // tokens: (latent, conditioning) channels joined, 2x2 patches, features (row in patch, column in patch, channel)
    let ch = c.latent + c.cond;
    let at = |frame: usize, ph: usize, pw: usize, k: usize| -> f32 {
        let (row, col) = (ph, pw);
        if k < c.latent { x.latent[((k * t + frame) * h + row) * w + col] } else { x.cond[(((k - c.latent) * t + frame) * h + row) * w + col] }
    };
    let mut tokens = Vec::with_capacity(t * gh * gw * PATCH * PATCH * ch);
    for fr in 0..t {
        for r in 0..gh {
            for cc in 0..gw {
                for py in 0..PATCH {
                    for px in 0..PATCH {
                        for k in 0..ch {
                            tokens.push(at(fr, r * PATCH + py, cc * PATCH + px, k));
                        }
                    }
                }
            }
        }
    }
    let mut vid = lin(f, "vid_in.proj", &tokens)?;
    for i in 0..c.layers {
        block(f, i, &c, &mut vid, &mut txt, grid, &emb, x.window_area).with_context(|| format!("block {i}"))?;
    }
    if f.has("vid_out_norm.weight") {
        rms_norm(&mut vid, &f.f32("vid_out_norm.weight")?, c.eps);
        // the output's modulation takes the attention slice of the embedding (idx 0), as the reference's cache does
        let m = modulation(f, "vid_out_ada", "out", 0, &emb, d, false)?;
        let (shift, scale) = (f.f32("vid_out_ada.out_shift")?, f.f32("vid_out_ada.out_scale")?);
        let m = Mod { shift: m.shift.iter().zip(shift).map(|(a, b)| a + b).collect(), scale: m.scale.iter().zip(scale).map(|(a, b)| a + b).collect(), gate: m.gate };
        modulate_in(&mut vid, &m);
    }
    let y = lin(f, "vid_out.proj", &vid)?;
    // unpatch: features (row in patch, column in patch, channel)
    let mut out = vec![0.0; c.latent * t * h * w];
    for fr in 0..t {
        for r in 0..gh {
            for cc in 0..gw {
                let row = &y[((fr * gh + r) * gw + cc) * PATCH * PATCH * c.latent..][..PATCH * PATCH * c.latent];
                for py in 0..PATCH {
                    for px in 0..PATCH {
                        for k in 0..c.latent {
                            out[((k * t + fr) * h + r * PATCH + py) * w + cc * PATCH + px] = row[(py * PATCH + px) * c.latent + k];
                        }
                    }
                }
            }
        }
    }
    if out.is_empty() {
        bail!("an empty clip");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::{SafeIndex, SafeTensors};

    #[test]
    fn windows_cover_every_token_once() {
        for shifted in [false, true] {
            for size in [[1, 6, 8], [3, 6, 8], [2, 5, 7], [9, 12, 20]] {
                let wins = windows(size, WINDOWS, 48, shifted);
                let mut seen = vec![0u32; size[0] * size[1] * size[2]];
                for w in &wins {
                    for t in w[0].0..w[0].1 {
                        for h in w[1].0..w[1].1 {
                            for x in w[2].0..w[2].1 {
                                seen[(t * size[1] + h) * size[2] + x] += 1;
                            }
                        }
                    }
                }
                assert!(seen.iter().all(|&n| n == 1), "{size:?} shifted {shifted}");
            }
        }
    }

    /// `tools/seedvr2/reference_dit.py` writes the directory: `OJAS_SEEDVR_DIT_REF=<dir>`.
    #[test]
    fn matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_SEEDVR_DIT_REF") else { return };
        // the 3B layout, and the 7B's when its files are there (`reference_dit.py ... 7b`)
        for suffix in ["", "7"] {
            if !std::path::Path::new(&format!("{dir}/seedvr2_dit{suffix}.safetensors")).exists() {
                continue;
            }
            check(&dir, suffix);
        }
    }

    fn check(dir: &str, suffix: &str) {
        let ix = SafeIndex::open_file(format!("{dir}/seedvr2_dit{suffix}.safetensors")).unwrap();
        let f = Named { ix: &ix, prefix: "" };
        assert_eq!(Config::read(&f).unwrap().seven_b, suffix == "7");
        let st = SafeTensors::open(&format!("{dir}/seedvr2_dit{suffix}_io.safetensors")).unwrap();
        for case in 0..3 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, cond, context) = (get("x"), get("cond"), get("context"));
            let step = Step { latent: &x, cond: &cond, frames: s[1], height: s[2], width: s[3], timestep: get("t")[0], context: &context, window_area: 48 };
            let e = crate::rel_l2(&reference(&f, &step).unwrap(), &get("out"));
            eprintln!("seedvr2 dit{suffix} case {case}: rel-L2 {e:.2e}");
            assert!(e < 1e-4, "{case}: {e}");
        }
    }
}
