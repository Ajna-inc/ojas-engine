//! The whole transformer on the CPU: patchify, timestep conditioning, positions, the blocks
//! and the output heads. Blocks are loaded one at a time, so memory stays at one block's
//! dequantised weights; a reference, not a way to generate video.

use std::sync::{Arc, Mutex};

use anyhow::{ensure, Context, Result};
use ojas_formats::gguf::Gguf;

use super::connector::Connector;
use super::block::{AvBlock, BlockIn, Lin};
use super::config::LtxConfig;
use super::embed::AdaSingle;
use super::rope::{self, Pos, RopeTable};

/// Video latents span 8 frames and 32x32 pixels; the first latent frame holds one frame.
const VIDEO_SCALE: [f32; 3] = [8.0, 32.0, 32.0];
/// Audio latent frames span 4 mel hops of 160 samples at 16 kHz.
const AUDIO_DOWN: f32 = 4.0;
const AUDIO_HOP_SEC: f32 = 160.0 / 16000.0;

/// `[start, end)` of every video token on (time in seconds, height, width in pixels).
pub fn video_positions(frames: usize, h: usize, w: usize, fps: f32) -> Vec<Pos> {
    let time = |f: usize| (f as f32 * VIDEO_SCALE[0] + 1.0 - VIDEO_SCALE[0]).max(0.0) / fps;
    let mut out = Vec::with_capacity(frames * h * w);
    for f in 0..frames {
        for y in 0..h {
            for x in 0..w {
                out.push(vec![
                    (time(f), time(f + 1)),
                    (y as f32 * VIDEO_SCALE[1], (y + 1) as f32 * VIDEO_SCALE[1]),
                    (x as f32 * VIDEO_SCALE[2], (x + 1) as f32 * VIDEO_SCALE[2]),
                ]);
            }
        }
    }
    out
}

/// `[start, end)` in seconds of every audio token.
pub fn audio_positions(tokens: usize) -> Vec<Pos> {
    let time = |i: usize| (i as f32 * AUDIO_DOWN + 1.0 - AUDIO_DOWN).max(0.0) * AUDIO_HOP_SEC;
    (0..tokens).map(|i| vec![(time(i), time(i + 1))]).collect()
}

/// The four rotary tables a step needs.
pub struct Positions {
    pub video: RopeTable,
    pub audio: RopeTable,
    /// Time-only tables for audio<->video attention, both at the audio cross width.
    pub video_cross: RopeTable,
    pub audio_cross: RopeTable,
}

pub fn positions(c: &LtxConfig, frames: usize, h: usize, w: usize, audio_tokens: usize, fps: f32, guides: &[[f32; 6]]) -> Result<Positions> {
    let mut v = video_positions(frames, h, w, fps);
    let clip = v.len().checked_sub(guides.len()).context("more guides than tokens")?;
    for (place, g) in v[clip..].iter_mut().zip(guides) {
        *place = vec![(g[0] / fps, g[1] / fps), (g[2], g[3]), (g[4], g[5])];
    }
    let a = audio_positions(audio_tokens);
    let time_only: Vec<Pos> = v.iter().map(|p| vec![p[0]]).collect();
    let cross_max = [c.max_pos[0].max(c.audio_max_pos[0])];
    Ok(Positions {
        video: rope::table(&v, &c.max_pos, c.rope_theta, c.video.width(), c.middle_indices_grid)?,
        audio: rope::table(&a, &c.audio_max_pos, c.rope_theta, c.audio.width(), c.middle_indices_grid)?,
        video_cross: rope::table(&time_only, &cross_max, c.rope_theta, c.audio.width(), true)?,
        audio_cross: rope::table(&a, &cross_max, c.rope_theta, c.audio.width(), true)?,
    })
}

/// LayerNorm without weights, then `x * (1 + scale) + shift`, then the projection.
fn head(x: &[f32], d: usize, table: &[f32], embedded: &[f32], proj: &Lin) -> Vec<f32> {
    let mut y = x.to_vec();
    // `embedded` holds one row per frame of the grid
    let per = (x.len() / d / (embedded.len() / d)).max(1);
    for (t, row) in y.chunks_exact_mut(d).enumerate() {
        let embedded = &embedded[(t / per) * d..];
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let r = 1.0 / (var + 1e-6).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            let shift = table[i] + embedded[i];
            let scale = table[d + i] + embedded[i];
            *v = (*v - mean) * r * (1.0 + scale) + shift;
        }
    }
    proj.apply(&y)
}

/// One denoising step's inputs. Latents are channel-major, as the VAEs produce them:
/// video `[128, frames, h, w]`, audio `[channels, tokens, bins]`.
pub struct StepIn<'a> {
    pub video: &'a [f32],
    pub video_shape: [usize; 3],
    pub audio: &'a [f32],
    pub audio_shape: [usize; 3],
    /// Noise level in [0, 1], the same for every token.
    pub sigma: f32,
    /// Connector output, `[tokens][video width + audio width]`.
    pub context: &'a [f32],
    pub fps: f32,
    /// Share of `sigma` the first latent frame is denoised at: 1 is an ordinary frame,
    /// below 1 the frame holds a picture the clip starts from.
    pub first_frame: f32,
    pub layout: Layout<'a>,
}

/// What masks and keyframes change in a step. The default is an ordinary clip.
#[derive(Clone, Copy, Default)]
pub struct Layout<'a> {
    /// Shares of `sigma`, one a latent frame or one a video token, in place of `first_frame`.
    pub shares: &'a [f32],
    /// The places of the last video tokens, which stand for whole latent frames that are not
    /// part of the clip: start and end in pixel frames, rows and columns.
    pub guides: &'a [[f32; 6]],
    /// Latent frames, as `(first, count)`, that hold a single picture each like the clip's first.
    pub stills: (usize, usize),
}

/// Noise levels a step tells apart in a mask that varies inside a frame. A mask with more has
/// its shares rounded to steps of one in this many.
const LEVELS: usize = 256;

impl StepIn<'_> {
    /// Tokens, as `(first, count)`, that get the mark of a single picture.
    pub fn marked(&self) -> [(usize, usize); 2] {
        let [_, h, w] = self.video_shape;
        let (first, count) = self.layout.stills;
        [(0, h * w), (first * h * w, count * h * w)]
    }

    fn check(&self) -> Result<()> {
        let [frames, h, w] = self.video_shape;
        let (tokens, Layout { shares, guides, stills: (first, count) }) = (frames * h * w, self.layout);
        ensure!((0.0..=1.0).contains(&self.first_frame), "first_frame is not in 0..=1");
        ensure!(shares.is_empty() || shares.len() == frames || shares.len() == tokens, "{} noise levels for {frames} latent frames of {} tokens", shares.len(), h * w);
        ensure!(shares.iter().all(|s| (0.0..=1.0).contains(s)), "a share of the noise level is not in 0..=1");
        ensure!(guides.len() < tokens && guides.len().is_multiple_of(h * w), "{} guide tokens in {frames} latent frames of {}", guides.len(), h * w);
        ensure!(guides.iter().flatten().all(|v| v.is_finite()), "a guide's place is not finite");
        // the first frame is marked already
        ensure!(count == 0 || first > 0 && first.checked_add(count).is_some_and(|end| end <= frames), "{count} single pictures from latent frame {first} of {frames}");
        Ok(())
    }

    /// The distinct shares of `sigma`, and which of them each token has; without the latter the
    /// tokens are split evenly over the shares.
    fn shares(&self) -> (Vec<f32>, Option<Vec<u32>>) {
        let frames = self.video_shape[0];
        let shares = self.layout.shares;
        if shares.is_empty() {
            return match self.first_frame {
                1.0 => (vec![1.0], None),
                first => ((0..frames).map(|f| if f == 0 { first } else { 1.0 }).collect(), None),
            };
        }
        if shares.len() == frames {
            return (shares.to_vec(), None);
        }
        let distinct = |of: &[f32]| {
            let mut v = of.to_vec();
            v.sort_by(f32::total_cmp);
            v.dedup();
            v
        };
        let (mut all, mut levels) = (shares.to_vec(), distinct(shares));
        if levels.len() > LEVELS {
            all.iter_mut().for_each(|s| *s = (*s * LEVELS as f32).round() / LEVELS as f32);
            levels = distinct(&all);
        }
        let of = all.iter().map(|s| levels.partition_point(|l| l < s) as u32).collect();
        (levels, Some(of))
    }
}

pub fn step(g: &mut Gguf, c: &LtxConfig, x: &StepIn) -> Result<(Vec<f32>, Vec<f32>)> {
    step_traced(g, c, x, &mut |_, _, _| {})
}

/// `step`, reporting the two streams as they enter each block, and after the last one.
pub fn step_traced(g: &mut Gguf, c: &LtxConfig, x: &StepIn, trace: &mut dyn FnMut(usize, &[f32], &[f32])) -> Result<(Vec<f32>, Vec<f32>)> {
    let host = Host::load(g, c)?;
    let p = prepare(&host, c, x)?;
    let (mut vx, mut ax) = (p.vx.clone(), p.ax.clone());
    let b = p.block_in();
    for i in 0..c.layers {
        trace(i, &vx, &ax);
        AvBlock::load(g, i, c)?.forward(&mut vx, &mut ax, &b)?;
    }
    trace(c.layers, &vx, &ax);
    finish(&host, c, x, &p, &vx, &ax)
}

/// Everything around the blocks, computed once per step: the two streams entering block 0
/// and what the blocks and output heads read. Both the CPU and the device paths use it.
pub struct Prepared {
    pub vx: Vec<f32>,
    pub ax: Vec<f32>,
    v_context: Vec<f32>,
    a_context: Vec<f32>,
    v_mod: Vec<f32>,
    a_mod: Vec<f32>,
    v_emb: Vec<f32>,
    a_emb: Vec<f32>,
    v_prompt: Vec<f32>,
    a_prompt: Vec<f32>,
    v_cross_ss: Vec<f32>,
    a_cross_ss: Vec<f32>,
    v_gate: Vec<f32>,
    a_gate: Vec<f32>,
    pe: Arc<Positions>,
    v_frames: usize,
    v_level: Option<Vec<u32>>,
}

impl Prepared {
    /// Which row of the video's timestep tables each token uses, if they are not split evenly.
    pub fn video_levels(&self) -> Option<&[u32]> {
        self.v_level.as_deref()
    }

    /// The tables with a row for every token, for the reference, which splits evenly.
    fn spread(&mut self) {
        let Some(of) = self.v_level.take() else { return };
        for table in [&mut self.v_mod, &mut self.v_emb, &mut self.v_cross_ss, &mut self.v_gate] {
            let width = table.len() / self.v_frames;
            *table = of.iter().flat_map(|&l| table[l as usize * width..][..width].iter().copied()).collect();
        }
        self.v_frames = of.len();
    }

    /// The rotary tables, shared by every step over the same grid.
    pub fn positions(&self) -> &Arc<Positions> {
        &self.pe
    }

    pub fn block_in(&self) -> BlockIn<'_> {
        BlockIn {
            v_context: &self.v_context,
            a_context: &self.a_context,
            v_timestep: &self.v_mod,
            a_timestep: &self.a_mod,
            v_prompt_timestep: &self.v_prompt,
            a_prompt_timestep: &self.a_prompt,
            v_cross_scale_shift: &self.v_cross_ss,
            a_cross_scale_shift: &self.a_cross_ss,
            v_cross_gate: &self.v_gate,
            a_cross_gate: &self.a_gate,
            v_pe: &self.pe.video,
            a_pe: &self.pe.audio,
            v_cross_pe: &self.pe.video_cross,
            a_cross_pe: &self.pe.audio_cross,
            v_frames: self.v_frames,
            a_frames: 1,
        }
    }
}

/// The connectors read the text encoder's projections as they are: LTX 2.0's checkpoints, whose transformer projects the
/// caption first (`caption_projection`), are not read.
pub fn check_connectors(g: &Gguf, c: &LtxConfig) -> Result<()> {
    ensure!(!g.tensors.contains_key("caption_projection.linear_1.weight") && !g.tensors.contains_key("audio_caption_projection.linear_1.weight"), "this checkpoint projects the caption inside the transformer (LTX 2.0): not supported");
    ensure!(c.connector_video.width() == c.video.width() && c.connector_audio.width() == c.audio.width(), "the connectors are {} and {} wide, the streams {} and {}", c.connector_video.width(), c.connector_audio.width(), c.video.width(), c.audio.width());
    Ok(())
}

/// The text encoder's features `[tokens][video width + audio width]` through the two
/// connectors: the context every step reads.
pub fn connect(g: &mut Gguf, c: &LtxConfig, features: &[f32]) -> Result<Vec<f32>> {
    check_connectors(g, c)?;
    let (vd, ad) = (c.video.width(), c.audio.width());
    ensure!(!features.is_empty() && features.len().is_multiple_of(vd + ad), "text features are not {}-wide", vd + ad);
    let mut run = |prefix: &str, heads: usize, head_dim: usize, from: usize, width: usize| -> Result<Vec<f32>> {
        let con = Connector::load(g, prefix, c.connector_layers, heads, head_dim, c.rope_theta, c.norm_eps, c.qk_norm_eps)?;
        let part: Vec<f32> = features.chunks_exact(vd + ad).flat_map(|r| r[from..from + width].iter().copied()).collect();
        con.forward(&part)
    };
    let (cv, ca) = (&c.connector_video, &c.connector_audio);
    let v = run("video_embeddings_connector", cv.heads, cv.head_dim, 0, vd)?;
    let a = run("audio_embeddings_connector", ca.heads, ca.head_dim, vd, ad)?;
    Ok(v.chunks_exact(vd).zip(a.chunks_exact(ad)).flat_map(|(x, y)| x.iter().chain(y).copied()).collect())
}

/// The weights outside the blocks, loaded once and reused by every step.
pub struct Host {
    patchify: Lin,
    audio_patchify: Lin,
    keyframe_mark: Option<Vec<f32>>,
    /// video, audio, prompt, audio prompt, audio cross, video cross, a2v gate, v2a gate
    ada: [AdaSingle; 8],
    table: Vec<f32>,
    audio_table: Vec<f32>,
    proj_out: Lin,
    audio_proj_out: Lin,
    /// The rotary tables of the last grid: every step of a stage has the same.
    positions: Mutex<Option<(Grid, Arc<Positions>)>>,
}

/// Frames, height, width, audio tokens, the frame rate's bits and those of the guides' places.
type Grid = (usize, usize, usize, usize, u32, Vec<u32>);

impl Host {
    /// The first-frame mark the video stream gets after patchify, if the model has one.
    pub fn keyframe_mark(&self) -> Option<&[f32]> {
        self.keyframe_mark.as_deref()
    }

    /// The output heads' modulation, video then audio, as `(scale, shift)`.
    pub fn head_modulations(&self, p: &Prepared) -> [(Vec<f32>, Vec<f32>); 2] {
        [head_modulation(&self.table, &p.v_emb, p.v_emb.len() / p.v_frames), head_modulation(&self.audio_table, &p.a_emb, p.a_emb.len())]
    }

    pub fn load(g: &mut Gguf, c: &LtxConfig) -> Result<Self> {
        let mut ada = |g: &mut Gguf, n: &str| AdaSingle::load(g, n);
        Ok(Host {
            patchify: Lin::load(g, "patchify_proj")?,
            audio_patchify: Lin::load(g, "audio_patchify_proj")?,
            keyframe_mark: if c.keyframes_abs_pos { Some(g.read_f32("keyframes_abs_pos_embedding")?) } else { None },
            ada: [
                ada(g, "adaln_single")?,
                ada(g, "audio_adaln_single")?,
                ada(g, "prompt_adaln_single")?,
                ada(g, "audio_prompt_adaln_single")?,
                ada(g, "av_ca_audio_scale_shift_adaln_single")?,
                ada(g, "av_ca_video_scale_shift_adaln_single")?,
                ada(g, "av_ca_a2v_gate_adaln_single")?,
                ada(g, "av_ca_v2a_gate_adaln_single")?,
            ],
            table: g.read_f32("scale_shift_table")?,
            audio_table: g.read_f32("audio_scale_shift_table")?,
            proj_out: Lin::load(g, "proj_out")?,
            audio_proj_out: Lin::load(g, "audio_proj_out")?,
            positions: Mutex::new(None),
        })
    }
}

/// The latents as the patchify projections read them: `[tokens][channels]` video and
/// `[tokens][channels * bins]` audio.
pub fn tokens(c: &LtxConfig, x: &StepIn) -> Result<(Vec<f32>, Vec<f32>)> {
    let [frames, h, w] = x.video_shape;
    let [ach, atok, bins] = x.audio_shape;
    let ch = c.in_channels;
    ensure!(x.video.len() == ch * frames * h * w, "video latent length");
    ensure!(x.audio.len() == ach * atok * bins, "audio latent length");
    let vtok = frames * h * w;

    // [channels, tokens] -> [tokens, channels]; audio [channels, tokens, bins] -> [tokens, channels * bins]
    let mut vin = vec![0.0; vtok * ch];
    for t in 0..vtok {
        for k in 0..ch {
            vin[t * ch + k] = x.video[k * vtok + t];
        }
    }
    let afeat = ach * bins;
    let mut ain = vec![0.0; atok * afeat];
    for t in 0..atok {
        for k in 0..ach {
            for f in 0..bins {
                ain[t * afeat + k * bins + f] = x.audio[(k * atok + t) * bins + f];
            }
        }
    }
    Ok((vin, ain))
}

/// The inverse of [`tokens`], from the output projections' rows to channel-major latents.
pub fn latents(c: &LtxConfig, x: &StepIn, vout: &[f32], aout: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let [frames, h, w] = x.video_shape;
    let [ach, atok, bins] = x.audio_shape;
    let (ch, vtok, afeat) = (c.in_channels, frames * h * w, ach * bins);
    let mut v = vec![0.0; vtok * ch];
    for t in 0..vtok {
        for k in 0..ch {
            v[k * vtok + t] = vout[t * ch + k];
        }
    }
    let mut a = vec![0.0; atok * afeat];
    for t in 0..atok {
        for k in 0..ach {
            for f in 0..bins {
                a[(k * atok + t) * bins + f] = aout[t * afeat + k * bins + f];
            }
        }
    }
    (v, a)
}

/// What the blocks read for a step, and both streams as they enter block 0.
pub fn prepare(host: &Host, c: &LtxConfig, x: &StepIn) -> Result<Prepared> {
    let mut p = condition(host, c, x)?;
    let (vin, ain) = tokens(c, x)?;
    p.vx = host.patchify.apply(&vin);
    p.ax = host.audio_patchify.apply(&ain);
    if let Some(mark) = &host.keyframe_mark {
        for (first, count) in x.marked() {
            for row in p.vx.chunks_exact_mut(c.video.width()).skip(first).take(count) {
                row.iter_mut().zip(mark).for_each(|(a, b)| *a += b);
            }
        }
    }
    p.spread();
    Ok(p)
}

/// [`prepare`] without the streams, for a caller that projects the latents itself.
pub fn condition(host: &Host, c: &LtxConfig, x: &StepIn) -> Result<Prepared> {
    let (vd, ad) = (c.video.width(), c.audio.width());
    let [frames, h, w] = x.video_shape;
    let atok = x.audio_shape[1];

    x.check()?;
    let ts = x.sigma * c.timestep_scale;
    let av = c.av_ca_timestep_scale / c.timestep_scale;
    // One video timestep for the whole grid, one per latent frame, or the distinct ones.
    let (shares, v_level) = x.shares();
    let v_ts: Vec<f32> = shares.iter().map(|s| ts * s).collect();
    let v_frames = v_ts.len();
    let ts_max = v_ts.iter().copied().fold(0.0f32, f32::max);
    // the frames after the first share a timestep: each distinct one goes through once
    let per_frame = |a: &AdaSingle| -> (Vec<f32>, Vec<f32>) {
        let (mut m, mut e) = (Vec::new(), Vec::new());
        let mut last: Option<(f32, (Vec<f32>, Vec<f32>))> = None;
        for &t in &v_ts {
            if last.as_ref().is_none_or(|(at, _)| *at != t) {
                last = Some((t, a.forward(t)));
            }
            let (_, (mm, ee)) = last.as_ref().expect("just made");
            m.extend_from_slice(mm);
            e.extend_from_slice(ee);
        }
        (m, e)
    };
    // eight small networks that share nothing, one product at a time each: a thread apiece
    let [video, audio, prompt, audio_prompt, audio_cross, video_cross, to_video, to_audio] = &host.ada;
    let ((v_mod, v_emb), (a_mod, a_emb), v_prompt, a_prompt, a_cross_ss, v_cross_ss, v_gate, a_gate) = std::thread::scope(|s| {
        let video = s.spawn(|| per_frame(video));
        let audio = s.spawn(|| audio.forward(ts));
        let prompt = s.spawn(|| prompt.forward(ts_max).0);
        let audio_prompt = s.spawn(|| audio_prompt.forward(ts).0);
        let audio_cross = s.spawn(|| audio_cross.forward(ts).0);
        let video_cross = s.spawn(|| per_frame(video_cross).0);
        let to_video = s.spawn(|| to_video.forward(ts * av).0.repeat(v_frames));
        let to_audio = s.spawn(|| to_audio.forward(ts_max * av).0);
        fn of<T>(t: std::thread::ScopedJoinHandle<'_, T>) -> T {
            t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
        }
        (of(video), of(audio), of(prompt), of(audio_prompt), of(audio_cross), of(video_cross), of(to_video), of(to_audio))
    });

    let grid = (frames, h, w, atok, x.fps.to_bits(), x.layout.guides.iter().flatten().map(|v| v.to_bits()).collect());
    let pe = {
        let mut held = host.positions.lock().map_err(|_| anyhow::anyhow!("the positions cache is poisoned"))?;
        match &*held {
            Some((of, pe)) if *of == grid => pe.clone(),
            _ => {
                let pe = Arc::new(positions(c, frames, h, w, atok, x.fps, x.layout.guides)?);
                *held = Some((grid, pe.clone()));
                pe
            }
        }
    };
    let width = vd + ad;
    ensure!(x.context.len() % width == 0, "context is not {width} wide");
    let v_context: Vec<f32> = x.context.chunks_exact(width).flat_map(|r| r[..vd].iter().copied()).collect();
    let a_context: Vec<f32> = x.context.chunks_exact(width).flat_map(|r| r[vd..].iter().copied()).collect();

    Ok(Prepared { vx: Vec::new(), ax: Vec::new(), v_context, a_context, v_mod, a_mod, v_emb, a_emb, v_prompt, a_prompt, v_cross_ss, a_cross_ss, v_gate, a_gate, pe, v_frames, v_level })
}

/// The output heads: the streams leaving the last block to channel-major velocity latents.
pub fn finish(host: &Host, c: &LtxConfig, x: &StepIn, p: &Prepared, vx: &[f32], ax: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    let (vd, ad) = (c.video.width(), c.audio.width());
    let vout = head(vx, vd, &host.table, &p.v_emb, &host.proj_out);
    let aout = head(ax, ad, &host.audio_table, &p.a_emb, &host.audio_proj_out);
    Ok(latents(c, x, &vout, &aout))
}

/// The output heads' modulation, `[rows][d]` scales and shifts with one row per row of
/// `embedded`: the video's holds one per latent frame when the first frame differs.
pub fn head_modulation(table: &[f32], embedded: &[f32], d: usize) -> (Vec<f32>, Vec<f32>) {
    let row = |at: usize| embedded.chunks_exact(d).flat_map(move |e| e.iter().zip(&table[at..at + d]).map(|(e, t)| t + e)).collect();
    (row(d), row(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ltx::connector::Connector;
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length");
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = b.iter().map(|y| y * y).sum();
        (num / den).sqrt()
    }

    #[test]
    fn first_frame_positions_are_one_frame_long() {
        let p = video_positions(2, 1, 1, 1.0);
        assert_eq!((p[0][0], p[1][0]), ((0.0, 1.0), (1.0, 9.0)));
        for (got, want) in audio_positions(2).iter().zip([(0.0f32, 0.01f32), (0.01, 0.05)]) {
            assert!((got[0].0 - want.0).abs() < 1e-6 && (got[0].1 - want.1).abs() < 1e-6, "{got:?} {want:?}");
        }
    }

    #[test]
    fn a_layout_is_checked_and_its_noise_levels_are_told_apart() {
        let video = [0.0; 128 * 12];
        let step = |layout| StepIn { video: &video, video_shape: [3, 2, 2], audio: &[], audio_shape: [128, 0, 1], sigma: 0.5, context: &[], fps: 24.0, first_frame: 1.0, layout };
        assert_eq!(step(Layout::default()).shares(), (vec![1.0], None));
        assert_eq!(step(Layout { shares: &[0.0, 1.0, 0.5], ..Default::default() }).shares(), (vec![0.0, 1.0, 0.5], None));
        let mut mask = [1.0; 12];
        mask[3] = 0.25;
        mask[7] = 0.0;
        let (levels, of) = step(Layout { shares: &mask, ..Default::default() }).shares();
        assert_eq!((levels, of), (vec![0.0, 0.25, 1.0], Some(vec![2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 2])));

        // more levels than are told apart are rounded, by half a step at most
        let soft: Vec<f32> = (0..1000).map(|i| i as f32 / 999.0).collect();
        let long = StepIn { video_shape: [2, 1, 500], ..step(Layout { shares: &soft, ..Default::default() }) };
        let (levels, of) = long.shares();
        assert_eq!(levels.len(), LEVELS + 1);
        assert!(soft.iter().zip(of.unwrap()).all(|(s, l)| (s - levels[l as usize]).abs() <= 0.5 / LEVELS as f32 + 1e-6));

        let refused = |layout| step(layout).check().unwrap_err().to_string();
        assert!(refused(Layout { shares: &[1.0; 5], ..Default::default() }).contains("5 noise levels"));
        assert!(refused(Layout { shares: &[1.0, 1.1, 1.0], ..Default::default() }).contains("0..=1"));
        assert!(refused(Layout { guides: &[[0.0; 6]; 3], ..Default::default() }).contains("3 guide tokens"));
        assert!(refused(Layout { guides: &[[0.0; 6]; 12], ..Default::default() }).contains("12 guide tokens"));
        assert!(refused(Layout { stills: (2, 2), ..Default::default() }).contains("2 single pictures"));
        let made = step(Layout { stills: (2, 1), ..Default::default() });
        made.check().unwrap();
        assert_eq!(made.marked(), [(0, 4), (8, 4)]);
    }

    /// Against a reference dump directory (`OJAS_LTX_DUMP`) with `OJAS_LTX_GGUF`: the computed
    /// rotary tables, then the connectors, then one whole step (all blocks; minutes on a CPU).
    #[test]
    #[ignore]
    fn positions_and_connectors_match_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut g = Gguf::open(&gg).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        let open = |n: &str| SafeTensors::open(&format!("{dir}/{n}.safetensors")).unwrap();
        let b0 = open("dit0.block0");
        // 4 latent frames of 5 x 8 at 24 fps, 26 audio tokens (the dump's stage-1 shapes)
        let pe = positions(&c, 4, 5, 8, 26, 24.0, &[]).unwrap();
        for (name, t, per_head) in [("kw.v_pe.0", &pe.video, 64), ("kw.a_pe.0", &pe.audio, 32), ("kw.v_cross_pe.0", &pe.video_cross, 32), ("kw.a_cross_pe.0", &pe.audio_cross, 32)] {
            let sh = b0.shape(name).unwrap().to_vec();
            let r = RopeTable::from_matrices(&b0.f32(name).unwrap(), sh[1], sh[2], per_head);
            let worst = t.cos.iter().zip(&r.cos).chain(t.sin.iter().zip(&r.sin)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("{name}: max abs diff {worst:.6}");
            assert!(t.cos.len() == r.cos.len() && worst < 0.01, "{name} {worst}");
        }
        let want = open("dit0.in").f32("context").unwrap();
        let (vd, ad) = (c.video.width(), c.audio.width());
        let con_v = Connector::load(&mut g, "video_embeddings_connector", c.connector_layers, 32, 128, c.rope_theta, c.norm_eps, c.qk_norm_eps).unwrap();
        let con_a = Connector::load(&mut g, "audio_embeddings_connector", c.connector_layers, 32, 64, c.rope_theta, c.norm_eps, c.qk_norm_eps).unwrap();
        let mut best = f32::INFINITY;
        for n in ["text0", "text1"] {
            let t = open(n).f32("out").unwrap();
            let v: Vec<f32> = t.chunks_exact(vd + ad).flat_map(|r| r[..vd].iter().copied()).collect();
            let a: Vec<f32> = t.chunks_exact(vd + ad).flat_map(|r| r[vd..].iter().copied()).collect();
            let (v, a) = (con_v.forward(&v).unwrap(), con_a.forward(&a).unwrap());
            let got: Vec<f32> = v.chunks_exact(vd).zip(a.chunks_exact(ad)).flat_map(|(x, y)| x.iter().chain(y).copied()).collect();
            let e = rel_l2(&got, &want);
            eprintln!("connectors on {n}: rel-L2 {e:.5}");
            best = best.min(e);
        }
        assert!(best < 0.03, "connectors {best}");
    }

    #[test]
    #[ignore]
    fn whole_step_matches_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut g = Gguf::open(&gg).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        let i = SafeTensors::open(&format!("{dir}/dit0.in.safetensors")).unwrap();
        let o = SafeTensors::open(&format!("{dir}/dit0.out.safetensors")).unwrap();
        let (video, audio, context) = (i.f32("x.0").unwrap(), i.f32("x.1").unwrap(), i.f32("context").unwrap());
        let (vs, as_) = (i.shape("x.0").unwrap().to_vec(), i.shape("x.1").unwrap().to_vec());
        let x = StepIn {
            video: &video,
            video_shape: [vs[2], vs[3], vs[4]],
            audio: &audio,
            audio_shape: [as_[1], as_[2], as_[3]],
            sigma: i.f32("timestep.0").unwrap()[0],
            context: &context,
            fps: 24.0,
            first_frame: 1.0,
            layout: Default::default(),
        };
        let (v, a) = step_traced(&mut g, &c, &x, &mut |i, vx, ax| {
            let (file, key) = match i {
                0 => ("dit0.block0", "in"),
                47 => ("dit0.block47", "in"),
                48 => ("dit0.block47", "out"),
                _ => return,
            };
            let st = SafeTensors::open(&format!("{dir}/{file}.safetensors")).unwrap();
            let name = |k| if key == "in" { format!("in.0.{k}") } else { format!("out.{k}") };
            eprintln!("before block {i}: video {:.5}, audio {:.5}", rel_l2(vx, &st.f32(&name(0)).unwrap()), rel_l2(ax, &st.f32(&name(1)).unwrap()));
        })
        .unwrap();
        let (rv, ra) = (o.f32("out.0").unwrap(), o.f32("out.1").unwrap());
        assert!(rv.iter().all(|x| x.is_finite()) && rv.iter().any(|x| *x != 0.0), "reference output is empty");
        let (ev, ea) = (rel_l2(&v, &rv), rel_l2(&a, &ra));
        eprintln!("whole step, sigma {}: video rel-L2 {ev:.5}, audio rel-L2 {ea:.5}", x.sigma);
        assert!(ev < 0.05 && ea < 0.05, "video {ev}, audio {ea}");
    }

    /// The output heads alone, on the reference's last-block output.
    #[test]
    #[ignore]
    fn heads_match_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut g = Gguf::open(&gg).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        let open = |n: &str| SafeTensors::open(&format!("{dir}/{n}.safetensors")).unwrap();
        let (b, i, o) = (open("dit0.block47"), open("dit0.in"), open("dit0.out"));
        let ts = i.f32("timestep.0").unwrap()[0] * c.timestep_scale;
        for (stream, table, adaln, proj, width, key) in [
            ("out.0", "scale_shift_table", "adaln_single", "proj_out", c.video.width(), "out.0"),
            ("out.1", "audio_scale_shift_table", "audio_adaln_single", "audio_proj_out", c.audio.width(), "out.1"),
        ] {
            let x = b.f32(stream).unwrap();
            let (_, emb) = AdaSingle::load(&mut g, adaln).unwrap().forward(ts);
            let got = head(&x, width, &g.read_f32(table).unwrap(), &emb, &Lin::load(&mut g, proj).unwrap());
            let want = o.f32(key).unwrap();
            // the model's output is channel-major, the head's token-major
            let shape = o.shape(key).unwrap().to_vec();
            let n = got.len();
            let mut t = vec![0.0; n];
            if shape.len() == 5 {
                let (ch, tok) = (shape[1], n / shape[1]);
                for i in 0..tok {
                    for k in 0..ch {
                        t[k * tok + i] = got[i * ch + k];
                    }
                }
            } else {
                let (ch, tok, bins) = (shape[1], shape[2], shape[3]);
                for i in 0..tok {
                    for k in 0..ch {
                        for f in 0..bins {
                            t[(k * tok + i) * bins + f] = got[i * ch * bins + k * bins + f];
                        }
                    }
                }
            }
            let e = rel_l2(&t, &want);
            eprintln!("head {stream}: rel-L2 {e:.5}");
        }
    }

    /// Everything `prepare` computes for the blocks, against what the reference fed block 0.
    #[test]
    #[ignore]
    fn block_inputs_match_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut g = Gguf::open(&gg).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        let open = |n: &str| SafeTensors::open(&format!("{dir}/{n}.safetensors")).unwrap();
        let (i, b0) = (open("dit0.in"), open("dit0.block0"));
        let (video, audio, context) = (i.f32("x.0").unwrap(), i.f32("x.1").unwrap(), i.f32("context").unwrap());
        let (vs, as_) = (i.shape("x.0").unwrap().to_vec(), i.shape("x.1").unwrap().to_vec());
        let x = StepIn { video: &video, video_shape: [vs[2], vs[3], vs[4]], audio: &audio, audio_shape: [as_[1], as_[2], as_[3]], sigma: i.f32("timestep.0").unwrap()[0], context: &context, fps: 24.0, first_frame: 1.0, layout: Default::default() };
        let p = prepare(&Host::load(&mut g, &c).unwrap(), &c, &x).unwrap();
        let b = p.block_in();
        for (name, got) in [
            ("in.0.0", &p.vx[..]), ("in.0.1", &p.ax[..]),
            ("kw.v_context", b.v_context), ("kw.a_context", b.a_context),
            ("kw.v_timestep", b.v_timestep), ("kw.a_timestep", b.a_timestep),
            ("kw.v_prompt_timestep", b.v_prompt_timestep), ("kw.a_prompt_timestep", b.a_prompt_timestep),
            ("kw.v_cross_scale_shift_timestep", b.v_cross_scale_shift), ("kw.a_cross_scale_shift_timestep", b.a_cross_scale_shift),
            ("kw.v_cross_gate_timestep", b.v_cross_gate), ("kw.a_cross_gate_timestep", b.a_cross_gate),
        ] {
            eprintln!("{name}: rel-L2 {:.5}", rel_l2(got, &b0.f32(name).unwrap()));
        }
    }
}
