//! The video decoder: four stages of neighbourhood-attention transformer blocks with linear
//! pixel-shuffle upsamplers turn a latent into a context volume, and a final stack of the
//! same blocks denoises pixel patches from noise in one step, conditioned on it.

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeTensors;

use super::ops::Tensor;
use super::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Repr};
use crate::CuBuf;

const HD: usize = 64;
const EPS: f32 = 1e-6;
const PATCH: usize = 4;
/// frames, height, width of each upsampler, and by how much it divides the channels
const UPSAMPLES: [([usize; 3], usize); 4] = [([1, 2, 2], 2), ([2, 1, 1], 2), ([2, 2, 2], 1), ([2, 2, 2], 2)];
const KERNELS: [[usize; 3]; 5] = [[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5], [11, 11, 11]];
/// latent frames repeated after the last one, so the first stage sees a full window there
const TRAILING: usize = 2;

struct Block {
    norm1: CuBuf,
    qkv: [GpuLin; 3],
    q_norm: CuBuf,
    k_norm: CuBuf,
    proj: GpuLin,
    norm2: CuBuf,
    up: GpuLin,
    gate: GpuLin,
    down: GpuLin,
}

struct DiffBlock {
    block: Block,
    context: GpuLin,
    table: Vec<f32>,
}

pub struct VideoDecoder {
    conv_in: GpuLin,
    stages: Vec<(Vec<Block>, GpuLin)>,
    conv_in_x_t: GpuLin,
    /// the decoder runs at one timestep, so its modulation is a constant of the weights
    modulation: Vec<f32>,
    diff: Vec<DiffBlock>,
    norm_out: CuBuf,
    conv_out: GpuLin,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

/// `[n, k]` host matrix times a vector plus bias.
fn apply(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).zip(b).map(|(row, b)| row.iter().zip(x).map(|(a, x)| a * x).sum::<f32>() + b).collect()
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
}

/// Run `each` over `jobs` on as many threads as there are cores, a contiguous share each.
pub(super) fn in_parallel<T: Send>(mut jobs: Vec<T>, each: impl Fn(T) + Sync) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = jobs.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        while !jobs.is_empty() {
            let part: Vec<T> = jobs.drain(..share.min(jobs.len())).collect();
            let each = &each;
            s.spawn(move || part.into_iter().for_each(each));
        }
    });
}

/// Tokens a projection of the attention takes at a time.
const PROJECT_TOKENS: usize = 1 << 17;

/// Tokens a feed-forward takes at a time.
const FF_TOKENS: usize = 1 << 16;

impl LtxGpu<'_> {
    fn linear(&self, st: &SafeTensors, prefix: &str) -> Result<GpuLin> {
        let name = format!("{prefix}.weight");
        let s = st.shape(&name)?.to_vec();
        ensure!(s.len() == 2, "{name} is not a matrix");
        let bname = format!("{prefix}.bias");
        let bias = if st.shape(&bname).is_ok() { Some(st.f32(&bname)?) } else { None };
        self.lin_f16(&st.f32(&name)?, s[0], s[1], bias.as_deref())
    }

    fn na_block(&self, st: &SafeTensors, p: &str) -> Result<Block> {
        let weight = |n: &str| -> Result<CuBuf> { self.f32(&st.f32(&format!("{p}.{n}.weight"))?) };
        let name = format!("{p}.attn.qkv.weight");
        let (s, w, b) = (st.shape(&name)?.to_vec(), st.f32(&name)?, st.f32(&format!("{p}.attn.qkv.bias"))?);
        let (d, k) = (s[0] / 3, s[1]);
        let part = |i: usize| self.lin_f16(&w[i * d * k..(i + 1) * d * k], d, k, Some(&b[i * d..(i + 1) * d]));
        Ok(Block {
            norm1: weight("norm1")?,
            qkv: [part(0)?, part(1)?, part(2)?],
            q_norm: weight("attn.q_norm")?,
            k_norm: weight("attn.k_norm")?,
            proj: self.linear(st, &format!("{p}.attn.proj"))?,
            norm2: weight("norm2")?,
            up: self.linear(st, &format!("{p}.mlp.w_up"))?,
            gate: self.linear(st, &format!("{p}.mlp.w_gate"))?,
            down: self.linear(st, &format!("{p}.mlp.w_down"))?,
        })
    }

    pub fn load_video_decoder(&self, path: &str) -> Result<VideoDecoder> {
        let st = SafeTensors::open(path).with_context(|| format!("opening {path}"))?;
        let count = |p: &str| (0..).take_while(|i| st.shape(&format!("{p}.{i}.norm1.weight")).is_ok()).count();
        let mut stages = vec![];
        for s in 0..UPSAMPLES.len() {
            let p = format!("decoder.det_stages.{s}");
            let blocks = (0..count(&p)).map(|i| self.na_block(&st, &format!("{p}.{i}"))).collect::<Result<Vec<_>>>()?;
            stages.push((blocks, self.linear(&st, &format!("decoder.upsamples.{s}.proj"))?));
        }
        let diff = (0..count("decoder.diff_blocks"))
            .map(|i| {
                let p = format!("decoder.diff_blocks.{i}");
                Ok(DiffBlock {
                    block: self.na_block(&st, &p)?,
                    context: self.linear(&st, &format!("{p}.context_proj"))?,
                    table: st.f32(&format!("{p}.scale_shift_table"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let w = |n: &str| st.f32(&format!("decoder.{n}"));
        // t = 1 on a 1000x scale: sinusoid (cos first), two layers, then the shared adaLN
        let sinusoid = ojas_diffusion::ltx::embed::timestep_embedding(1000.0, 256);
        let mut h = apply(&w("t_embedder.mlp.0.weight")?, &w("t_embedder.mlp.0.bias")?, &sinusoid);
        silu(&mut h);
        let mut emb = apply(&w("t_embedder.mlp.2.weight")?, &w("t_embedder.mlp.2.bias")?, &h);
        silu(&mut emb);
        let modulation = apply(&w("shared_adaln.proj.weight")?, &w("shared_adaln.proj.bias")?, &emb);
        Ok(VideoDecoder {
            conv_in: self.linear(&st, "decoder.conv_in")?,
            stages,
            conv_in_x_t: self.linear(&st, "decoder.conv_in_x_t")?,
            modulation,
            diff,
            norm_out: self.f32(&w("norm_out.weight")?)?,
            conv_out: self.linear(&st, "decoder.conv_out")?,
            mean: st.f32("per_channel_statistics.mean-of-means")?,
            std: st.f32("per_channel_statistics.std-of-means")?,
        })
    }

    pub(super) fn map(&self, name: &str, bufs: &[(&CuBuf, u64)], total: usize) -> Result<()> {
        ensure!(total <= u32::MAX as usize, "{name}: {total} elements");
        self.k(name, bufs, &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    fn matmul(&self, x: &CuBuf, l: &GpuLin, rows: usize) -> Result<CuBuf> {
        let y = self.alloc(rows * l.w.n)?;
        self.mm(x, l, &y, rows)?;
        Ok(y)
    }

    /// `y[rows, n] = x[rows, k] · Wᵀ + bias` over an f16 `x`, added to what `y` holds when
    /// `onto` is set; `x` and `y` start at byte offsets into their buffers.
    fn half_product(&self, (x, from_x): (&CuBuf, u64), l: &GpuLin, (y, from_y): (&CuBuf, u64), rows: usize, onto: bool) -> Result<()> {
        let Repr::F16(w) = &l.w.w else { anyhow::bail!("the decoder's weights are held in f16") };
        ensure!(l.w.k % 8 == 0, "an f16 input {} wide", l.w.k);
        let grid = [blocks(l.w.n, 128), blocks(rows, 128), 1];
        let consts = [l.w.k as u32, l.w.n as u32, u32::from(onto), rows as u32];
        match &l.bias {
            Some(bias) => self.k("gemm_mm_f16_h_bias", &[(x, from_x), (w, 0), (y, from_y), (bias, 0)], &consts, grid, [256, 1, 1]),
            None => self.k("gemm_mm_f16_h", &[(x, from_x), (w, 0), (y, from_y)], &consts, grid, [256, 1, 1]),
        }
    }

    /// `x` in f16.
    fn halved(&self, x: &CuBuf, total: usize) -> Result<CuBuf> {
        let out = self.gpu.alloc_uninit(total.div_ceil(2))?;
        self.map("copy_f32_half", &[(x, 0), (&out, 0)], total)?;
        Ok(out)
    }

    /// The rms norm of every row times `w`, then `* (1 + scale) + shift`, one scale and shift
    /// for every token; f16, which is what the multiplies that read it take.
    fn norm_modulate(&self, x: &CuBuf, w: &CuBuf, (scale, shift): (&[f32], &[f32]), d: usize, rows: usize) -> Result<CuBuf> {
        let out = self.gpu.alloc_uninit((rows * d).div_ceil(2))?;
        let (sc, sh) = (self.f32(scale)?, self.f32(shift)?);
        self.k("na_norm_mod", &[(x, 0), (w, 0), (&sc, 0), (&sh, 0), (&out, 0)], &[d as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn row_norm(&self, x: &CuBuf, w: &CuBuf, d: usize, rows: usize) -> Result<CuBuf> {
        let none = vec![0.0f32; d];
        self.norm_modulate(x, w, (&none, &none), d, rows)
    }

    /// `x += proj(attention(pre))`, where `pre` is the block's (modulated) first norm of `x`.
    fn na_attention(&self, b: &Block, x: &Tensor, pre: CuBuf, kernel: [usize; 3]) -> Result<()> {
        let (n, d) = (x.tokens(), x.c);
        let [t, h, w] = x.shape;
        let heads = d / HD;
        // every buffer here is a tile's worth of tokens: each is dropped at its last use.
        // 16 of the head's 64 dimensions turn with the frame, 24 each with row and column
        let (dt, dh) = (16u32, 24u32);
        // each projection a run of tokens at a time, so that only the f16 the attention
        // reads is ever held whole
        let projected = |linear: &GpuLin, norm: Option<&CuBuf>| -> Result<CuBuf> {
            let out = self.gpu.alloc_uninit(n * d / 2)?;
            let src = self.alloc(PROJECT_TOKENS.min(n) * d)?;
            for at in (0..n).step_by(PROJECT_TOKENS) {
                let m = PROJECT_TOKENS.min(n - at);
                self.half_product((&pre, (at * d * 2) as u64), linear, (&src, 0), m, false)?;
                let to = (&out, (at * d * 2) as u64);
                match norm {
                    Some(weight) => {
                        let consts = [heads as u32, h as u32, w as u32, dt, dh, dh, (m * heads) as u32, EPS.to_bits(), at as u32];
                        self.k("na_prep", &[(&src, 0), (weight, 0), to], &consts, [blocks(m * heads, 8), 1, 1], [256, 1, 1])?;
                    }
                    None => self.map("copy_f32_half", &[(&src, 0), to], m * d)?,
                }
            }
            Ok(out)
        };
        let q = projected(&b.qkv[0], Some(&b.q_norm))?;
        let kh = projected(&b.qkv[1], Some(&b.k_norm))?;
        let vh = projected(&b.qkv[2], None)?;
        drop(pre);
        let out = self.alloc(n * d)?;
        // wider boxes want cubic query tiles; the 3-frame ones waste less with flat tiles
        let tile: [usize; 3] = if kernel[0] > 3 { [4, 4, 4] } else { [2, 4, 8] };
        let nblocks: usize = (0..3).map(|i| x.shape[i].div_ceil(tile[i])).product();
        let scale = 1.0 / (HD as f32).sqrt();
        let mut consts = vec![heads as u32, scale.to_bits(), t as u32, h as u32, w as u32];
        consts.extend(kernel.iter().chain(&tile).map(|&v| v as u32));
        self.k("na_attention_64", &[(&q, 0), (&kh, 0), (&vh, 0), (&out, 0)], &consts, [nblocks as u32, heads as u32, 1], [128, 1, 1])?;
        drop((q, kh, vh));
        let out = self.halved(&out, n * d)?;
        self.half_product((&out, 0), &b.proj, (&x.buf, 0), n, true)
    }

    /// `x += down(silu(gate(pre)) * up(pre))`, a run of tokens at a time: the hidden width is
    /// four times the block's, far the largest thing here. Token by token, so no change in
    /// the result.
    fn swiglu(&self, b: &Block, x: &Tensor, pre: CuBuf) -> Result<()> {
        let (n, c) = (x.tokens(), x.c);
        for at in (0..n).step_by(FF_TOKENS) {
            let m = FF_TOKENS.min(n - at);
            let (from, from_half) = ((at * c * 4) as u64, (at * c * 2) as u64);
            let up = self.alloc(m * b.up.w.n)?;
            self.half_product((&pre, from_half), &b.up, (&up, 0), m, false)?;
            // the gate's product takes its silu and meets `up` as it is written
            let Repr::F16(gate) = &b.gate.w.w else { anyhow::bail!("the decoder's weights are held in f16") };
            ensure!(b.gate.bias.is_none() && b.gate.w.n == b.up.w.n, "a gate like this has no kernel");
            let consts = [b.gate.w.k as u32, b.gate.w.n as u32, 0, m as u32];
            let gated = self.gpu.alloc_uninit((m * b.up.w.n).div_ceil(2))?;
            self.k("gemm_mm_f16_h_gate", &[(&pre, from_half), (gate, 0), (&gated, 0), (&up, 0)], &consts, [blocks(b.gate.w.n, 128), blocks(m, 128), 1], [256, 1, 1])?;
            drop(up);
            self.half_product((&gated, 0), &b.down, (&x.buf, from), m, true)?;
        }
        Ok(())
    }

    /// Frames, rows and columns multiplied by `by`, channels taken from the projection.
    fn pixel_shuffle(&self, x: &CuBuf, shape: [usize; 3], cin: usize, by: [usize; 3], drop_first: bool) -> Result<Tensor> {
        let per: usize = by.iter().product();
        let c = cin / per;
        let out = [shape[0] * by[0], shape[1] * by[1], shape[2] * by[2]];
        let first = usize::from(drop_first && by[0] == 2);
        ensure!(shape.iter().product::<usize>() * cin <= i32::MAX as usize, "tensor too large to index");
        let mut off = vec![0i32; (out[0] - first) * out[1] * out[2]];
        in_parallel(off.chunks_exact_mut(out[1] * out[2]).enumerate().collect(), |(i, frame)| {
            let t = first + i;
            for (j, o) in frame.iter_mut().enumerate() {
                let (y, z) = (j / out[2], j % out[2]);
                let src = ((t / by[0]) * shape[1] + y / by[1]) * shape[2] + z / by[2];
                let sub = ((t % by[0]) * by[1] + y % by[1]) * by[2] + z % by[2];
                *o = (src * cin + sub) as i32;
            }
        });
        Ok(Tensor { buf: self.gather(x, &off, c, per)?, shape: [out[0] - first, out[1], out[2]], c })
    }

    /// The deterministic stages: an unnormalised latent `[128, f, h, w]` to the context volume.
    /// `trace` sees each block's output in the first stage and every upsampler's.
    fn context(&self, d: &VideoDecoder, z: &[f32], shape: [usize; 3], (origin, last): (bool, bool), trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>) -> Result<Tensor> {
        let [f, h, w] = shape;
        let n = f * h * w;
        ensure!(n > 0 && z.len().is_multiple_of(n), "latent does not match {shape:?}");
        let c = z.len() / n;
        let trailing = if last { TRAILING } else { 0 };
        let padded = [f + trailing, h, w];
        let mut input = Vec::with_capacity(padded.iter().product::<usize>() * c);
        for t in 0..padded[0] {
            for s in 0..h * w {
                let at = t.min(f - 1) * h * w + s;
                input.extend((0..c).map(|k| z[k * n + at]));
            }
        }
        let buf = self.f32(&input)?;
        let tokens: usize = padded.iter().product();
        let mut x = Tensor { buf: self.matmul(&buf, &d.conv_in, tokens)?, shape: padded, c: d.conv_in.w.n };
        for (s, (stage, up)) in d.stages.iter().enumerate() {
            for (i, b) in stage.iter().enumerate() {
                let pre = self.row_norm(&x.buf, &b.norm1, x.c, x.tokens())?;
                self.na_attention(b, &x, pre, KERNELS[s])?;
                let pre = self.row_norm(&x.buf, &b.norm2, x.c, x.tokens())?;
                self.swiglu(b, &x, pre)?;
                if s == 0 {
                    trace(&format!("stage0.block{i}"), &x)?;
                }
            }
            let (by, _) = UPSAMPLES[s];
            let wide = self.matmul(&x.buf, up, x.tokens())?;
            x = self.pixel_shuffle(&wide, x.shape, up.w.n, by, origin)?;
            if s + 1 < d.stages.len() {
                trace(&format!("stage{s}"), &x)?;
            }
        }
        // the padding frames leave again, at the upsampled frame rate
        let time: usize = UPSAMPLES.iter().map(|u| u.0[0]).product();
        x.shape[0] -= trailing * time;
        trace("context", &x)?;
        Ok(x)
    }

    /// Latent to pixels `[3, frames, height, width]` in -1..1. `noise` has the pixels' size.
    pub fn decode_video(&self, d: &VideoDecoder, z: &[f32], shape: [usize; 3], noise: &[f32], trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>) -> Result<Vec<f32>> {
        self.decode_chunk(d, z, shape, noise, (true, true), trace)
    }

    /// As [`Self::decode_video`] over overlapping tiles of the latent, blended linearly, so
    /// the device holds one tile at a time. A tile that does not start the clip yields
    /// 8 frames per latent frame, ending where that latent frame's pixels end.
    pub fn decode_video_tiled(&self, d: &VideoDecoder, z: &[f32], shape: [usize; 3], noise: &[f32], tile: [usize; 3], overlap: [usize; 3]) -> Result<Vec<f32>> {
        ensure!((0..3).all(|i| tile[i] > overlap[i]), "tile {tile:?} must exceed overlap {overlap:?}");
        let [f, h, w] = shape;
        let c = z.len() / (f * h * w);
        let (frames, hp, wp) = (8 * f - 7, h * 32, w * 32);
        ensure!(noise.len() == 3 * frames * hp * wp, "noise does not match the video");
        // every tile allocates the same sizes: keep them mapped between tiles
        self.gpu.keep_pool_memory()?;
        let starts = |len: usize, size: usize, over: usize| -> Vec<usize> {
            if len <= size {
                return vec![0];
            }
            let mut v: Vec<usize> = (0..len - size).step_by(size - over).collect();
            v.push(len - size);
            v
        };
        let mut sum = vec![0.0f32; noise.len()];
        let mut weight = vec![0.0f32; frames * hp * wp];
        for &t0 in &starts(f, tile[0], overlap[0]) {
            for &y0 in &starts(h, tile[1], overlap[1]) {
                for &x0 in &starts(w, tile[2], overlap[2]) {
                    let [n, th, tw] = [tile[0].min(f), tile[1].min(h), tile[2].min(w)];
                    let mut part = Vec::with_capacity(c * n * th * tw);
                    for k in 0..c {
                        for t in t0..t0 + n {
                            for y in y0..y0 + th {
                                let at = ((k * f + t) * h + y) * w + x0;
                                part.extend_from_slice(&z[at..at + tw]);
                            }
                        }
                    }
                    let origin = t0 == 0;
                    let first = if origin { 0 } else { 8 * t0 - 7 };
                    let count = if origin { 8 * n - 7 } else { 8 * n };
                    let (ph, pw) = (th * 32, tw * 32);
                    let mut cropped = vec![0.0f32; 3 * count * ph * pw];
                    in_parallel(cropped.chunks_exact_mut(ph * pw).enumerate().collect(), |(i, plane)| {
                        let (k, t) = (i / count, first + i % count);
                        for (y, row) in plane.chunks_exact_mut(pw).enumerate() {
                            let at = ((k * frames + t) * hp + y0 * 32 + y) * wp + x0 * 32;
                            row.copy_from_slice(&noise[at..at + pw]);
                        }
                    });
                    let px = self.decode_chunk(d, &part, [n, th, tw], &cropped, (origin, t0 + n == f), &mut |_, _| Ok(()))?;
                    // weights fall off towards every face that has a neighbouring tile
                    let ramp = |i: usize, len: usize, over: usize, low: bool, high: bool| -> f32 {
                        let mut v = 1.0f32;
                        if low && i < over {
                            v = v.min((i + 1) as f32 / (over + 1) as f32);
                        }
                        if high && len - 1 - i < over {
                            v = v.min((len - i) as f32 / (over + 1) as f32);
                        }
                        v
                    };
                    // one job per output frame: its weights and its three colour planes
                    let (red, rest) = sum.split_at_mut(frames * hp * wp);
                    let (green, blue) = rest.split_at_mut(frames * hp * wp);
                    let at = first * hp * wp..(first + count) * hp * wp;
                    let jobs: Vec<_> = weight[at.clone()]
                        .chunks_exact_mut(hp * wp)
                        .zip(red[at.clone()].chunks_exact_mut(hp * wp))
                        .zip(green[at.clone()].chunks_exact_mut(hp * wp))
                        .zip(blue[at].chunks_exact_mut(hp * wp))
                        .enumerate()
                        .collect();
                    in_parallel(jobs, |(t, (((weight, red), green), blue))| {
                        let wt = ramp(t, count, 8 * overlap[0], !origin, t0 + n < f);
                        for y in 0..ph {
                            let wy = wt * ramp(y, ph, 32 * overlap[1], y0 > 0, y0 + th < h);
                            for x in 0..pw {
                                let wx = wy * ramp(x, pw, 32 * overlap[2], x0 > 0, x0 + tw < w);
                                let to = (y0 * 32 + y) * wp + x0 * 32 + x;
                                weight[to] += wx;
                                for (k, plane) in [&mut *red, &mut *green, &mut *blue].into_iter().enumerate() {
                                    plane[to] += wx * px[((k * count + t) * ph + y) * pw + x];
                                }
                            }
                        }
                    });
                }
            }
        }
        in_parallel(sum.chunks_exact_mut(hp * wp).enumerate().collect(), |(i, plane)| {
            let t = i % frames;
            plane.iter_mut().zip(&weight[t * hp * wp..(t + 1) * hp * wp]).for_each(|(v, w)| *v /= w);
        });
        Ok(sum)
    }

    fn decode_chunk(&self, d: &VideoDecoder, z: &[f32], shape: [usize; 3], noise: &[f32], ends: (bool, bool), trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>) -> Result<Vec<f32>> {
        let context = self.context(d, z, shape, ends, trace)?;
        let [f, h, w] = context.shape;
        let (n, c) = (context.tokens(), context.c);
        let (hp, wp) = (h * PATCH, w * PATCH);
        ensure!(noise.len() == 3 * f * hp * wp, "noise holds {} values, the video {}", noise.len(), 3 * f * hp * wp);
        // a patch's channels run colour, then column offset, then row offset
        let cp = 3 * PATCH * PATCH;
        let pixel = |t: usize, y: usize, x: usize, k: usize| {
            let (colour, dx, dy) = (k / 16, (k / 4) % 4, k % 4);
            ((colour * f + t) * hp + y * PATCH + dy) * wp + x * PATCH + dx
        };
        let mut patches = vec![0.0f32; n * cp];
        in_parallel(patches.chunks_exact_mut(h * w * cp).enumerate().collect(), |(t, frame)| {
            for (i, patch) in frame.chunks_exact_mut(cp).enumerate() {
                patch.iter_mut().enumerate().for_each(|(k, v)| *v = noise[pixel(t, i / w, i % w, k)]);
            }
        });
        let buf = self.f32(&patches)?;
        let x = Tensor { buf: self.matmul(&buf, &d.conv_in_x_t, n)?, shape: context.shape, c: d.conv_in_x_t.w.n };
        let held = self.halved(&context.buf, n * c)?;
        drop(context);
        for b in &d.diff {
            let chunk = |i: usize| -> Vec<f32> { (0..c).map(|k| d.modulation[i * c + k] + b.table[i * c + k]).collect() };
            self.half_product((&held, 0), &b.context, (&x.buf, 0), n, true)?;
            let pre = self.norm_modulate(&x.buf, &b.block.norm1, (&chunk(0), &chunk(1)), c, n)?;
            self.na_attention(&b.block, &x, pre, KERNELS[4])?;
            let pre = self.norm_modulate(&x.buf, &b.block.norm2, (&chunk(3), &chunk(4)), c, n)?;
            self.swiglu(&b.block, &x, pre)?;
        }
        let normed = self.row_norm(&x.buf, &d.norm_out, c, n)?;
        let y = self.alloc(n * cp)?;
        self.half_product((&normed, 0), &d.conv_out, (&y, 0), n, false)?;
        let out = self.download(&y, n * cp)?;
        let mut pixels = vec![0.0f32; noise.len()];
        in_parallel(pixels.chunks_exact_mut(hp * wp).enumerate().collect(), |(i, plane)| {
            let (colour, t) = (i / f, i % f);
            for (j, v) in plane.iter_mut().enumerate() {
                let (row, col) = (j / wp, j % wp);
                let at = ((t * h + row / PATCH) * w + col / PATCH) * cp;
                *v = out[at + (colour * PATCH + col % PATCH) * PATCH + row % PATCH];
            }
        });
        Ok(pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
        (n / d).sqrt()
    }

    /// One 704x704 tile of the size a 1280x704 clip is decoded in, timed, with the device
    /// memory it took: `OJAS_LTX_VAE` is the video autoencoder file.
    #[test]
    #[ignore]
    fn decode_tile_cost() {
        let Ok(file) = std::env::var("OJAS_LTX_VAE") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let d = ltx.load_video_decoder(&file).unwrap();
        ltx.gpu.keep_pool_memory().unwrap();
        let shape = [6usize, 22, 22];
        let z: Vec<f32> = (0..128 * 6 * 22 * 22).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let noise: Vec<f32> = (0..3 * 48 * 704 * 704).map(|i| ((i * 29 % 97) as f32 - 48.0) / 48.0).collect();
        let free = ltx.gpu.mem_info().unwrap().0;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let px = ltx.decode_chunk(&d, &z, shape, &noise[..3 * 48 * 704 * 704], (false, false), &mut |_, _| Ok(())).unwrap();
            assert!(px.iter().all(|v| v.is_finite()));
            eprintln!("tile: {:.2?}", t.elapsed());
            ltx.profile.report(ltx.gpu, "tile");
        }
        eprintln!("device memory taken: {:.2} GB", (free - ltx.gpu.mem_info().unwrap().0) as f64 / 1e9);
    }

    /// `OJAS_LTX_VAE` is the video autoencoder file, `OJAS_LTX_DUMP` a folder with
    /// `video_decoder.safetensors` from `tools/ltx/reference_vae.py`.
    #[test]
    #[ignore]
    fn video_decoder_matches_the_reference() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_LTX_VAE"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let t = std::time::Instant::now();
        let d = ltx.load_video_decoder(&file).unwrap();
        eprintln!("loaded in {:.1?}", t.elapsed());
        let r = SafeTensors::open(&format!("{dir}/video_decoder.safetensors")).unwrap();
        let (z, noise, want) = (r.f32("z").unwrap(), r.f32("x_t").unwrap(), r.f32("pixels").unwrap());
        let s = r.shape("z").unwrap().to_vec();
        assert!(want.iter().all(|v| v.is_finite()) && want.iter().any(|v| *v != 0.0), "reference is empty");
        let shape = [s[2], s[3], s[4]];
        ltx.decode_video(&d, &z, shape, &noise, &mut |name, x| {
            if let Ok(w) = r.f32(name) {
                let got = ltx.download(&x.buf, x.tokens() * x.c)?;
                if got.len() == w.len() {
                    eprintln!("{name} {:?}x{}: rel-L2 {:.5}", x.shape, x.c, rel_l2(&got, &w));
                } else {
                    eprintln!("{name}: {} values, the reference {} {:?}", got.len(), w.len(), r.shape(name).unwrap());
                }
            }
            Ok(())
        })
        .unwrap();
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let px = ltx.decode_video(&d, &z, shape, &noise, &mut |_, _| Ok(())).unwrap();
            eprintln!("pixels: rel-L2 {:.5} in {:.2?}", rel_l2(&px, &want), t.elapsed());
        }
    }
}
