//! The video decoder of MiniMax-H3 on the card: the ViT of one tile of latents. The tiling, the
//! temporal chunks and the blending are `ojas_diffusion::minimax_video`'s, which calls
//! [`LtxGpu::minimax_video_tile`] for each tile.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::minimax_video::{rope_table, unpatchify, Config, Video};
use ojas_formats::safetensors::SafeTensors;

use crate::ltx::{GpuLin, LtxGpu};
use crate::qwen35::blocks;
use crate::CuBuf;

const EPS: f32 = 1e-5;
const Z: usize = 24;
const REGISTERS: usize = 4;

pub(crate) struct Vit {
    pub(crate) norm1: CuBuf,
    pub(crate) q: GpuLin,
    pub(crate) k: GpuLin,
    pub(crate) v: GpuLin,
    pub(crate) out: GpuLin,
    pub(crate) scale1: CuBuf,
    pub(crate) norm2: CuBuf,
    pub(crate) gate: GpuLin,
    pub(crate) up: GpuLin,
    pub(crate) down: GpuLin,
    pub(crate) scale2: CuBuf,
}

/// A small matrix the device's tiles do not suit (24 wide): applied on the host.
struct Small {
    w: Vec<f32>,
    b: Vec<f32>,
    n: usize,
    k: usize,
}

impl Small {
    fn load(st: &SafeTensors, name: &str) -> Result<Small> {
        let shape = st.shape(&format!("{name}.weight"))?.to_vec();
        ensure!(shape.len() >= 2, "{name}: {shape:?}");
        Ok(Small { w: st.f32(&format!("{name}.weight"))?, b: st.f32(&format!("{name}.bias"))?, n: shape[0], k: shape[1..].iter().product() })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len() / self.k * self.n);
        for r in x.chunks_exact(self.k) {
            out.extend((0..self.n).map(|o| self.w[o * self.k..(o + 1) * self.k].iter().zip(r).map(|(a, b)| a * b).sum::<f32>() + self.b[o]));
        }
        out
    }
}

pub struct MinimaxVideoDecoder {
    post_quant: Small,
    embed: Small,
    registers: Vec<f32>,
    blocks: Vec<Vit>,
    norm_out: (CuBuf, CuBuf),
    proj_out: GpuLin,
    ones: CuBuf,
    dim: usize,
    config: Config,
}

impl LtxGpu<'_> {
    pub fn load_minimax_video_decoder(&self, path: &str, config: Config) -> Result<MinimaxVideoDecoder> {
        let st = SafeTensors::open(path).with_context(|| format!("opening {path}"))?;
        let embed = Small::load(&st, "decoder.x_embedder")?;
        let (dim, dh, heads) = (embed.n, config.dim_head, config.heads);
        ensure!(dim == heads * dh, "a width of {dim} is not {heads} heads of {dh}");
        let layers = (0..).take_while(|i| st.shape(&format!("decoder.transformer_blocks.{i}.norm1.weight")).is_ok()).count();
        ensure!(layers > 0, "no transformer blocks in the file");
        let blocks = (0..layers).map(|i| self.load_vit(&st, &format!("decoder.transformer_blocks.{i}"), dim, dh, heads)).collect::<Result<Vec<_>>>()?;
        let out_w = st.shape("decoder.proj_out.weight")?.to_vec();
        Ok(MinimaxVideoDecoder {
            post_quant: Small::load(&st, "post_quant_conv")?,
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

    /// One block of the ViT decoder: `to_qkv`'s rows are, for each head, its query, key and value.
    pub(crate) fn load_vit(&self, st: &SafeTensors, p: &str, dim: usize, dh: usize, heads: usize) -> Result<Vit> {
        let part = |w: &[f32], width: usize, which: usize| -> Vec<f32> { (0..heads).flat_map(|h| w[(h * 3 + which) * dh * width..(h * 3 + which + 1) * dh * width].to_vec()).collect() };
        let w = st.f32(&format!("{p}.attn.to_qkv.weight"))?;
        let b = st.f32(&format!("{p}.attn.to_qkv.bias"))?;
        ensure!(w.len() == 3 * dim * dim && b.len() == 3 * dim, "{p}: to_qkv");
        let lin = |which: usize| self.lin_f16(&part(&w, dim, which), dim, dim, Some(&part(&b, 1, which)));
        let w1 = st.f32(&format!("{p}.ff.w1.weight"))?;
        let b1 = st.f32(&format!("{p}.ff.w1.bias"))?;
        let inner = w1.len() / 2 / dim;
        let f = |name: &str| -> Result<CuBuf> { self.f32(&st.f32(&format!("{p}.{name}"))?) };
        let plain = |name: &str, n: usize, k: usize| -> Result<GpuLin> { self.lin_f16(&st.f32(&format!("{p}.{name}.weight"))?, n, k, Some(&st.f32(&format!("{p}.{name}.bias"))?)) };
        Ok(Vit {
            norm1: f("norm1.weight")?,
            q: lin(0)?,
            k: lin(1)?,
            v: lin(2)?,
            out: plain("attn.to_out", dim, dim)?,
            scale1: f("scale1")?,
            norm2: f("norm2.weight")?,
            gate: self.lin_f16(&w1[..inner * dim], inner, dim, Some(&b1[..inner]))?,
            up: self.lin_f16(&w1[inner * dim..], inner, dim, Some(&b1[inner..]))?,
            down: plain("ff.w2", dim, inner)?,
            scale2: f("scale2")?,
        })
    }

    pub(crate) fn mm_rms(&self, x: &CuBuf, w: &CuBuf, d: usize, rows: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("rmsnorm_m", &[(x, 0), (w, 0), (&out, 0)], &[d as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// Raw decoder output `[3][4t][16h][16w]` for a tile of denormalised latents `[24][t][h][w]`.
    pub fn minimax_video_tile(&self, d: &MinimaxVideoDecoder, z: &Video) -> Result<Video> {
        let [c, t, h, w] = z.shape;
        ensure!(c == Z, "{c} latent channels");
        let n = t * h * w;
        let (dim, heads, dh) = (d.dim, d.config.heads, d.config.dim_head);
        let rows = n + REGISTERS + 1;
        ensure!(rows <= 4096, "{rows} tokens in a tile: the attention holds 4096 keys");
        // the 1x1x1 convolution and the embedding of every token, on the host
        let tokens: Vec<f32> = (0..n).flat_map(|i| (0..Z).map(move |ch| (ch, i))).map(|(ch, i)| z.data[ch * n + i]).collect();
        let mut x = d.embed.apply(&d.post_quant.apply(&tokens));
        x.extend_from_slice(&d.registers);
        x.extend(std::iter::repeat(0.0).take(dim));
        let x = self.f32(&x)?;
        let (pairs, table) = rope_table(dh, [t, h, w]);
        let cs = self.f32(&table)?;
        let total = rows * dim;
        let grid = |total: usize| [blocks(total, 256), 1, 1];
        let rope = |buf: &CuBuf| self.k("mm_rope_part", &[(buf, 0), (&cs, 0)], &[heads as u32, dh as u32, pairs as u32, (rows * heads * pairs) as u32], grid(rows * heads * pairs), [256, 1, 1]);
        let empty = self.f32(&[0.0])?;
        for b in &d.blocks {
            let h1 = self.mm_rms(&x, &b.norm1, dim, rows)?;
            let (q, k, v) = (self.alloc(total)?, self.alloc(total)?, self.alloc(total)?);
            self.mm(&h1, &b.q, &q, rows)?;
            self.mm(&h1, &b.k, &k, rows)?;
            self.mm(&h1, &b.v, &v, rows)?;
            let (q, k) = (self.mm_rms(&q, &d.ones, dh, rows * heads)?, self.mm_rms(&k, &d.ones, dh, rows * heads)?);
            rope(&q)?;
            rope(&k)?;
            self.k("te_scale", &[(&q, 0)], &[total as u32, (1.0 / (dh as f32).sqrt()).to_bits()], grid(total), [256, 1, 1])?;
            let att = self.alloc(total)?;
            let consts = [dh, heads, heads, rows, rows, 0, 0].map(|v| v as u32);
            self.k("te_attention", &[(&q, 0), (&k, 0), (&v, 0), (&empty, 0), (&att, 0)], &consts, [rows as u32, heads as u32, 1], [256, 1, 1])?;
            let y = self.alloc(total)?;
            self.mm(&att, &b.out, &y, rows)?;
            self.k("mm_addcmul", &[(&x, 0), (&y, 0), (&b.scale1, 0)], &[dim as u32, total as u32], grid(total), [256, 1, 1])?;
            let h2 = self.mm_rms(&x, &b.norm2, dim, rows)?;
            let inner = b.gate.w.n;
            let (gate, up, hidden) = (self.alloc(rows * inner)?, self.alloc(rows * inner)?, self.alloc(rows * inner)?);
            self.mm(&h2, &b.gate, &gate, rows)?;
            self.mm(&h2, &b.up, &up, rows)?;
            self.k("dit_silu_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[(rows * inner) as u32], grid(rows * inner), [256, 1, 1])?;
            let y = self.alloc(total)?;
            self.mm(&hidden, &b.down, &y, rows)?;
            self.k("mm_addcmul", &[(&x, 0), (&y, 0), (&b.scale2, 0)], &[dim as u32, total as u32], grid(total), [256, 1, 1])?;
        }
        let normed = self.alloc(n * dim)?;
        self.k("mm_layernorm", &[(&x, 0), (&d.norm_out.0, 0), (&d.norm_out.1, 0), (&normed, 0)], &[dim as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        let out = self.alloc(n * d.proj_out.w.n)?;
        self.mm(&normed, &d.proj_out, &out, n)?;
        Ok(unpatchify(&self.download(&out, n * d.proj_out.w.n)?, [t, h, w]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::minimax_video::VideoDecoder;

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + f64::from(a - b).powi(2), d + f64::from(*b).powi(2)));
        (n / d).sqrt()
    }

    /// `OJAS_MINIMAX_VIDEO_REF` is the folder `tools/minimax/video_decoder_reference.py` wrote.
    #[test]
    #[ignore]
    fn minimax_video_decoder_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_VIDEO_REF") else { return };
        let config = Config { heads: 2, dim_head: 16, tile: 64, tile_overlap: 32 };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let file = format!("{dir}/weights.safetensors");
        let net = ltx.load_minimax_video_decoder(&file, config).unwrap();
        let tiling = VideoDecoder::tiling(&file, config).unwrap();
        let r = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for (input, output) in [("z", "clip"), ("still_z", "still")] {
            let s = r.shape(input).unwrap();
            let z = Video { shape: [s[1], s[2], s[3], s[4]], data: r.f32(input).unwrap() };
            let got = tiling.decode_with(&z, &mut |tile| ltx.minimax_video_tile(&net, tile)).unwrap();
            let want = r.f32(output).unwrap();
            assert_eq!(got.data.len(), want.len());
            let err = rel_l2(&got.data, &want);
            eprintln!("MiniMax video decoder on the card, {output} {:?}: rel-L2 {err:.2e}", got.shape);
            assert!(err < 5e-3, "{err}");
        }
    }
}
