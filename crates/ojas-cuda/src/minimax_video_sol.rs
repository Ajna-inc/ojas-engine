//! The non-causal ("Sol") video decoder of MiniMax-H3 on the card: the layers of the clip's tokens and
//! their global rows, the windows' attention one window at a time. The plan of the windows, the
//! rotation ids and the blocks' pixels are `ojas_diffusion::minimax_video_sol`'s, which calls
//! [`LtxGpu::minimax_sol_run`].

use anyhow::{ensure, Context, Result};
use ojas_diffusion::minimax_video::{unpatchify, Video};
use ojas_diffusion::minimax_video_sol::{plan, rope_rows, SolConfig};
use ojas_formats::safetensors::SafeTensors;

use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::minimax_video::Vit;
use crate::qwen35::blocks;
use crate::CuBuf;

const EPS: f32 = 1e-5;
const Z: usize = 24;
const REGISTERS: usize = 4;
const GLOBALS: usize = REGISTERS + 1;
/// Keys the attention kernel holds; a window with more is done on the host.
const KEYS: usize = 4096;
/// Rows of the feed-forward's wide products held at once.
const FF_ROWS: usize = 16384;

pub struct MinimaxSolDecoder {
    post_quant: Dense,
    embed: Dense,
    registers: Vec<f32>,
    blocks: Vec<Vit>,
    norm_out: (CuBuf, CuBuf),
    proj_out: GpuLin,
    ones: CuBuf,
    dim: usize,
    config: SolConfig,
}

impl LtxGpu<'_> {
    fn dense_of(&self, st: &SafeTensors, name: &str) -> Result<Dense> {
        let shape = st.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(shape.len() >= 2 && shape[0] % 4 == 0 && shape[1..].iter().product::<usize>() % 4 == 0, "{name}: {shape:?}");
        Ok(Dense { w: self.f32(&st.f32(&format!("{name}.weight"))?)?, bias: self.f32(&st.f32(&format!("{name}.bias"))?)?, n: shape[0], k: shape[1..].iter().product(), lora: vec![] })
    }

    pub fn load_minimax_sol_decoder(&self, path: &str, config: SolConfig) -> Result<MinimaxSolDecoder> {
        let st = SafeTensors::open(path).with_context(|| format!("opening {path}"))?;
        let embed = self.dense_of(&st, "decoder.x_embedder")?;
        let (dim, dh, heads) = (embed.n, config.dim_head, config.heads);
        ensure!(dim == heads * dh, "a width of {dim} is not {heads} heads of {dh}");
        let layers = (0..).take_while(|i| st.shape(&format!("decoder.blocks.{i}.norm1.weight")).is_ok()).count();
        ensure!(layers > 0, "no blocks in the file");
        let blocks = (0..layers).map(|i| self.load_vit(&st, &format!("decoder.blocks.{i}"), dim, dh, heads)).collect::<Result<Vec<_>>>()?;
        let out_w = st.shape("decoder.proj_out.weight")?.to_vec();
        Ok(MinimaxSolDecoder {
            post_quant: self.dense_of(&st, "post_quant_conv")?,
            embed,
            registers: st.f32("decoder.register_tokens")?,
            blocks,
            norm_out: (self.f32(&st.f32("decoder.norm_out.weight")?)?, self.f32(&st.f32("decoder.norm_out.bias")?)?),
            proj_out: self.lin_f16(&st.f32("decoder.proj_out.weight")?, out_w[0], out_w[1], Some(&st.f32("decoder.proj_out.bias")?))?,
            ones: self.f32(&vec![1.0; dh])?,
            dim,
            config,
        })
    }

    /// The rows `rows` of `x` (`d` wide) as one buffer.
    fn take_rows(&self, x: &CuBuf, rows: &[usize], d: usize) -> Result<CuBuf> {
        let off: Vec<i32> = rows.iter().map(|&r| (r * d) as i32).collect();
        self.gather(x, &off, d, 1)
    }

    /// Raw output `[3][frames][16h][16w]` of the denormalised latents `[24][t][h][w]` of a whole clip.
    pub fn minimax_sol_run(&self, d: &MinimaxSolDecoder, z: &Video) -> Result<Video> {
        let [c, t, h, w] = z.shape;
        ensure!(c == Z, "{c} latent channels");
        let cfg = &d.config;
        let (heads, dh, dim, tb) = (cfg.heads, cfg.dim_head, d.dim, cfg.block);
        let n = t * h * w;
        let nb = t.div_ceil(tb);
        let rows_n = n + nb * GLOBALS;
        ensure!(rows_n * dim <= i32::MAX as usize, "a clip of {rows_n} rows is too large to index");
        let tokens: Vec<f32> = (0..n).flat_map(|i| (0..Z).map(move |ch| (ch, i))).map(|(ch, i)| z.data[ch * n + i]).collect();
        let moved = self.dense(&self.f32(&tokens)?, &d.post_quant, n)?;
        let embedded = self.dense(&moved, &d.embed, n)?;
        let x = self.zeros(rows_n * dim)?;
        let total = n * dim;
        self.k("na_add", &[(&x, 0), (&embedded, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let mut globals = Vec::with_capacity(nb * GLOBALS * dim);
        for _ in 0..nb {
            globals.extend_from_slice(&d.registers);
            globals.extend(std::iter::repeat(0.0).take(dim));
        }
        let g = self.f32(&globals)?;
        self.k("na_add", &[(&x, (total * 4) as u64), (&g, 0)], &[(nb * GLOBALS * dim) as u32], [blocks(nb * GLOBALS * dim, 256), 1, 1], [256, 1, 1])?;
        let grid = |total: usize| [blocks(total, 256), 1, 1];
        let all = rows_n * dim;
        // the windows and the rotations of the two kinds of layer
        let plans: Vec<_> = [false, true].iter().map(|&odd| plan(cfg, [t, h, w], odd)).collect();
        let tables = plans.iter().map(|p| {
            let (pairs, table) = rope_rows(dh, &p.ids);
            Ok((pairs, self.f32(&table)?))
        }).collect::<Result<Vec<_>>>()?;
        let scale = (1.0 / (dh as f32).sqrt()).to_bits();
        for (li, b) in d.blocks.iter().enumerate() {
            let (plan, (pairs, cs)) = (&plans[li % 2], &tables[li % 2]);
            let h1 = self.mm_rms(&x, &b.norm1, dim, rows_n)?;
            let (q, k, v) = (self.alloc(all)?, self.alloc(all)?, self.alloc(all)?);
            self.mm(&h1, &b.q, &q, rows_n)?;
            self.mm(&h1, &b.k, &k, rows_n)?;
            self.mm(&h1, &b.v, &v, rows_n)?;
            drop(h1);
            let (q, k) = (self.mm_rms(&q, &d.ones, dh, rows_n * heads)?, self.mm_rms(&k, &d.ones, dh, rows_n * heads)?);
            for buf in [&q, &k] {
                self.k("mm_rope_part", &[(buf, 0), (cs, 0)], &[heads as u32, dh as u32, *pairs as u32, (rows_n * heads * pairs) as u32], grid(rows_n * heads * pairs), [256, 1, 1])?;
            }
            self.k("te_scale", &[(&q, 0)], &[all as u32, scale], grid(all), [256, 1, 1])?;
            // each window's outputs one after the other; `slot[row]` is where a query row's went
            let cat = self.zeros(all)?;
            let mut slot = vec![0usize; rows_n];
            let mut at = 0usize;
            let empty = self.f32(&[0.0])?;
            for (qs, ks) in &plan.windows {
                for (i, &r) in qs.iter().enumerate() {
                    slot[r] = at + i;
                }
                let (qb, kb, vb) = (self.take_rows(&q, qs, dim)?, self.take_rows(&k, ks, dim)?, self.take_rows(&v, ks, dim)?);
                let part = if ks.len() <= KEYS {
                    let part = self.alloc(qs.len() * dim)?;
                    let consts = [dh, heads, heads, qs.len(), ks.len(), 0, 0].map(|v| v as u32);
                    self.k("te_attention", &[(&qb, 0), (&kb, 0), (&vb, 0), (&empty, 0), (&part, 0)], &consts, [qs.len() as u32, heads as u32, 1], [256, 1, 1])?;
                    part
                } else {
                    self.f32(&host_attention(&self.download(&qb, qs.len() * dim)?, &self.download(&kb, ks.len() * dim)?, &self.download(&vb, ks.len() * dim)?, qs.len(), ks.len(), heads, dh))?
                };
                self.k("na_add", &[(&cat, (at * dim * 4) as u64), (&part, 0)], &[(qs.len() * dim) as u32], grid(qs.len() * dim), [256, 1, 1])?;
                at += qs.len();
            }
            ensure!(at == rows_n, "the windows cover {at} of {rows_n} rows");
            drop((q, k, v));
            let att = self.take_rows(&cat, &slot, dim)?;
            drop(cat);
            let y = self.alloc(all)?;
            self.mm(&att, &b.out, &y, rows_n)?;
            self.k("mm_addcmul", &[(&x, 0), (&y, 0), (&b.scale1, 0)], &[dim as u32, all as u32], grid(all), [256, 1, 1])?;
            drop((att, y));
            // the feed-forward in runs of rows: its products are four times as wide as the stream
            let inner = b.gate.w.n;
            let mut r0 = 0;
            while r0 < rows_n {
                let m = FF_ROWS.min(rows_n - r0);
                let h2 = self.alloc(m * dim)?;
                self.k("rmsnorm_m", &[(&x, (r0 * dim * 4) as u64), (&b.norm2, 0), (&h2, 0)], &[dim as u32, EPS.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
                let (gate, up, hidden) = (self.alloc(m * inner)?, self.alloc(m * inner)?, self.alloc(m * inner)?);
                self.mm(&h2, &b.gate, &gate, m)?;
                self.mm(&h2, &b.up, &up, m)?;
                self.k("dit_silu_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[(m * inner) as u32], grid(m * inner), [256, 1, 1])?;
                let y = self.alloc(m * dim)?;
                self.mm(&hidden, &b.down, &y, m)?;
                self.k("mm_addcmul", &[(&x, (r0 * dim * 4) as u64), (&y, 0), (&b.scale2, 0)], &[dim as u32, (m * dim) as u32], grid(m * dim), [256, 1, 1])?;
                r0 += m;
            }
        }
        // the tokens' rows only, through the head, in runs
        let per = d.proj_out.w.n;
        let mut patches = Vec::with_capacity(n * per);
        let mut r0 = 0;
        while r0 < n {
            let m = FF_ROWS.min(n - r0);
            let normed = self.alloc(m * dim)?;
            self.k("mm_layernorm", &[(&x, (r0 * dim * 4) as u64), (&d.norm_out.0, 0), (&d.norm_out.1, 0), (&normed, 0)], &[dim as u32, EPS.to_bits()], [m as u32, 1, 1], [256, 1, 1])?;
            let out = self.alloc(m * per)?;
            self.mm(&normed, &d.proj_out, &out, m)?;
            patches.extend(self.download(&out, m * per)?);
            r0 += m;
        }
        let mut out: Option<Video> = None;
        for b in 0..nb {
            let (f0, f1) = (b * tb, ((b + 1) * tb).min(t));
            let part = unpatchify(&patches[f0 * h * w * per..f1 * h * w * per], [f1 - f0, h, w]);
            let part = part.slice(1, cfg.frames_to_trim.min(part.shape[1]), part.shape[1]);
            out = Some(match out {
                Some(o) => o.cat(1, &part),
                None => part,
            });
        }
        out.context("a clip without blocks")
    }
}

/// Softmax attention of `nq` rows over `nk` (the windows too long for the kernel); rows `[n][heads * dh]`, q scaled.
fn host_attention(q: &[f32], k: &[f32], v: &[f32], nq: usize, nk: usize, heads: usize, dh: usize) -> Vec<f32> {
    let d = heads * dh;
    let mut out = vec![0.0f32; nq * d];
    for hd in 0..heads {
        for i in 0..nq {
            let qi = &q[i * d + hd * dh..][..dh];
            let scores: Vec<f32> = (0..nk).map(|j| qi.iter().zip(&k[j * d + hd * dh..][..dh]).map(|(a, b)| a * b).sum::<f32>()).collect();
            let top = scores.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum: f32 = e.iter().sum();
            let o = &mut out[i * d + hd * dh..][..dh];
            for (j, wgt) in e.iter().enumerate() {
                for (acc, val) in o.iter_mut().zip(&v[j * d + hd * dh..][..dh]) {
                    *acc += wgt / sum * val;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::minimax_video_sol::SolDecoder;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + f64::from(a - b).powi(2), d + f64::from(*b).powi(2)));
        (n / d).sqrt()
    }

    /// `OJAS_MINIMAX_SOL_REF` is the folder `tools/minimax/sol_decoder_reference.py` wrote.
    #[test]
    #[ignore]
    fn minimax_sol_decoder_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_SOL_REF") else { return };
        let config = SolConfig { heads: 2, dim_head: 16, window: 4, block: 3, time_shift: 2, frames_to_trim: 3 };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let file = format!("{dir}/weights.safetensors");
        let net = ltx.load_minimax_sol_decoder(&file, config).unwrap();
        let tiling = SolDecoder::tiling(&file, config).unwrap();
        let r = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for (input, output) in [("z", "clip"), ("still_z", "still")] {
            let s = r.shape(input).unwrap();
            let z = Video { shape: [s[1], s[2], s[3], s[4]], data: r.f32(input).unwrap() };
            let got = tiling.decode_with(&z, &mut |z| ltx.minimax_sol_run(&net, z)).unwrap();
            let want = r.f32(output).unwrap();
            assert_eq!(got.data.len(), want.len());
            let err = rel_l2(&got.data, &want);
            eprintln!("MiniMax Sol decoder on the card, {output} {:?}: rel-L2 {err:.2e}", got.shape);
            assert!(err < 5e-3, "{err}");
        }
    }
}
