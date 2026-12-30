//! OmniGen2 (text to image) on CUDA: refiner blocks for the text (no modulation) and the picture (modulated), then the
//! blocks over both; every block norms its attention's and feed-forward's results before adding them. Heads are 120 wide with
//! query heads sharing key/value heads: queries, keys and values are laid out in heads of 128 for the tensor-core attention
//! (the pad is zero, which leaves every dot product as it was; see `kernels::pixart`) and the result is cut back.
//! `ojas_diffusion::omnigen2` holds the host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use anyhow::{ensure, Result};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::omnigen2::{self as host, Config, Step, EPS, MAX_REFERENCES, PATCH, TIME, TIME_SCALE};
use ojas_diffusion::qwen_image_v1::Named;
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::{bidir_entry, mma_bidir_launch};
use crate::ltx::LtxGpu;
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

struct Block {
    /// The modulation's product (`[4][dim]`: scale and gate of the attention, scale and gate of the feed-forward), none without one.
    modulation: Option<Lin>,
    /// The norms' weights less one, the kernel multiplies by one plus.
    norm1: CuBuf,
    norm2: CuBuf,
    ffn_norm1: CuBuf,
    ffn_norm2: CuBuf,
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    /// `linear_1`, `linear_2`, `linear_3` of the feed-forward.
    ff: [Lin; 3],
}

/// What the reference pictures need beside the shared blocks (a released file has them, the earliest tiny ones do not).
struct RefParts {
    embedder: Lin,
    /// `image_index_embedding`, `[5][dim]`.
    index: CuBuf,
    refiner: Vec<Block>,
}

pub struct OmniGen2 {
    config: Config,
    refs: Option<RefParts>,
    time: [HostLin; 2],
    caption_norm: CuBuf,
    caption: Lin,
    x_embedder: Lin,
    context_refiner: Vec<Block>,
    noise_refiner: Vec<Block>,
    layers: Vec<Block>,
    norm_out: [Lin; 2],
}

impl OmniGen2 {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        vec![("time_caption_embed.timestep_embedder.linear_1", a), ("time_caption_embed.timestep_embedder.linear_2", b)].into_iter().map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("x_embedder", &mut self.x_embedder), adapt::Part::new("time_caption_embed.caption_embedder.1", &mut self.caption)];
        let mut groups = vec![("context_refiner", &mut self.context_refiner), ("noise_refiner", &mut self.noise_refiner), ("layers", &mut self.layers)];
        if let Some(r) = &mut self.refs {
            out.push(adapt::Part::new("ref_image_patch_embedder", &mut r.embedder));
            groups.push(("ref_image_refiner", &mut r.refiner));
        }
        for (group, blocks) in groups {
            for (i, b) in blocks.iter_mut().enumerate() {
                let p = format!("{group}.{i}");
                let Block { modulation, q, k, v, out: o, ff: [f1, f2, f3], .. } = b;
                if let Some(m) = modulation {
                    out.push(adapt::Part::new(format!("{p}.norm1.linear"), m));
                }
                for (name, l) in [("attn.to_q", q), ("attn.to_k", k), ("attn.to_v", v), ("attn.to_out.0", o), ("feed_forward.linear_1", f1), ("feed_forward.linear_2", f2), ("feed_forward.linear_3", f3)] {
                    out.push(adapt::Part::new(format!("{p}.{name}"), l));
                }
            }
        }
        let [a, b] = &mut self.norm_out;
        out.push(adapt::Part::new("norm_out.linear_1", a));
        out.push(adapt::Part::new("norm_out.linear_2", b));
        out
    }
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
}

impl LtxGpu<'_> {
    /// A transformer from its safetensors file, whole or as a checkpoint's `model.diffusion_model.`.
    pub fn load_omnigen2(&self, path: &str) -> Result<OmniGen2> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let config = Config::read(&f)?;
        ensure!(config.head() <= 128 && config.heads % config.kv_heads == 0, "heads of {} over {} key/value heads", config.head(), config.kv_heads);
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let lin = |name: &str| self.qi_lin(&f, name, false);
        let norm = |name: &str| -> Result<CuBuf> { self.f32(&f.f32(name)?.iter().map(|w| w - 1.0).collect::<Vec<_>>()) };
        let block = |p: &str, modulated: bool| -> Result<Block> {
            Ok(Block {
                modulation: if modulated { Some(lin(&format!("{p}.norm1.linear"))?) } else { None },
                norm1: if modulated { norm(&format!("{p}.norm1.norm.weight"))? } else { norm(&format!("{p}.norm1.weight"))? },
                norm2: norm(&format!("{p}.norm2.weight"))?,
                ffn_norm1: norm(&format!("{p}.ffn_norm1.weight"))?,
                ffn_norm2: norm(&format!("{p}.ffn_norm2.weight"))?,
                q: lin(&format!("{p}.attn.to_q"))?,
                k: lin(&format!("{p}.attn.to_k"))?,
                v: lin(&format!("{p}.attn.to_v"))?,
                out: lin(&format!("{p}.attn.to_out.0"))?,
                q_norm: norm(&format!("{p}.attn.norm_q.weight"))?,
                k_norm: norm(&format!("{p}.attn.norm_k.weight"))?,
                ff: [lin(&format!("{p}.feed_forward.linear_1"))?, lin(&format!("{p}.feed_forward.linear_2"))?, lin(&format!("{p}.feed_forward.linear_3"))?],
            })
        };
        let list = |group: &str, count: usize, modulated: bool| (0..count).map(|i| block(&format!("{group}.{i}"), modulated)).collect::<Result<Vec<_>>>();
        let refs = if f.has("image_index_embedding") {
            Some(RefParts { embedder: lin("ref_image_patch_embedder")?, index: self.f32(&f.f32("image_index_embedding")?)?, refiner: list("ref_image_refiner", config.refiners, true)? })
        } else {
            None
        };
        let model = OmniGen2 {
            config,
            refs,
            time: [host_lin("time_caption_embed.timestep_embedder.linear_1")?, host_lin("time_caption_embed.timestep_embedder.linear_2")?],
            caption_norm: norm("time_caption_embed.caption_embedder.0.weight")?,
            caption: lin("time_caption_embed.caption_embedder.1")?,
            x_embedder: lin("x_embedder")?,
            context_refiner: list("context_refiner", config.refiners, false)?,
            noise_refiner: list("noise_refiner", config.refiners, true)?,
            layers: list("layers", config.layers, true)?,
            norm_out: [lin("norm_out.linear_1")?, self.qi_lin(&f, "norm_out.linear_2", true)?],
        };
        self.sync()?;
        Ok(model)
    }

    /// RMS norm of `rows` rows of `d` with the weights `w` less one; a plain scale when `scale` is given: rows times one plus its `at`-th row of `d`.
    fn om_rms(&self, x: &CuBuf, w: &CuBuf, zero: &CuBuf, rows: usize, d: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("dit_rms_adaln", &[(x, 0), (w, 0), (zero, 0), (&out, 0)], &[d as u32, (rows * d / d) as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// `x * (1 + scale)` for rows of `d`, the scale from `m` at element `at`.
    fn om_scale(&self, x: &CuBuf, m: &CuBuf, at: usize, zero: &CuBuf, rows: usize, d: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("dit_modulate", &[(x, 0), (m, (at * 4) as u64), (zero, 0), (&out, 0)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// Attention of `rows` rows of f32 `x` over themselves, the heads laid out in 128 wide ones.
    fn om_attend(&self, b: &Block, x: &CuBuf, rows: usize, c: &Config, pe: &(CuBuf, CuBuf), zero_head: &CuBuf) -> Result<CuBuf> {
        let (hd, hp, heads, kv) = (c.head(), 128usize, c.heads, c.kv_heads);
        let h = self.qi_half(x, rows, &b.q)?;
        let (q, k, v) = (self.wan_mm(&h, rows, &b.q)?, self.wan_mm(&h, rows, &b.k)?, self.wan_mm(&h, rows, &b.v)?);
        drop(h);
        let head_norm = |t: &CuBuf, w: &CuBuf, n: usize| -> Result<CuBuf> {
            let out = self.alloc(rows * n * hd)?;
            let count = rows * n;
            self.k("dit_rms_adaln", &[(t, 0), (w, 0), (zero_head, 0), (&out, 0)], &[hd as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        let (q, k) = (head_norm(&q, &b.q_norm, heads)?, head_norm(&k, &b.k_norm, kv)?);
        self.mmdit_rope(&q, pe, heads, hd, rows)?;
        self.mmdit_rope(&k, pe, kv, hd, rows)?;
        // queries as f32 heads of hp, keys and values as f16 ones (with the slack the tiled kernel reads into)
        let total = rows * heads * hp;
        let qp = self.alloc(total)?;
        self.k("pixart_pad_heads", &[(&q, 0), (&qp, 0)], &[hd as u32, hp as u32, heads as u32, rows as u32, total as u32], [blocks(total, 256) as u32, 1, 1], [256, 1, 1])?;
        let half = |t: &CuBuf| -> Result<CuBuf> {
            let n = (rows + 64) * kv * hp;
            let out = self.gpu.alloc_bytes(n * 2)?;
            self.k("pixart_pad_heads_half", &[(t, 0), (&out, 0)], &[hd as u32, hp as u32, kv as u32, rows as u32, (kv * hd) as u32, 0, n as u32], [blocks(n, 256) as u32, 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        let (kp, vp) = (half(&k)?, half(&v)?);
        let wide = self.alloc(total)?;
        let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        self.k(&bidir_entry(hp), &[(&qp, 0), (&kp, 0), (&vp, 0), (&wide, 0)], &[hp as u32, (kv * hp) as u32, rows as u32, (heads / kv) as u32, scale, heads as u32, rows as u32], grid, block)?;
        let cut = self.alloc(rows * heads * hd)?;
        self.k("pixart_unpad_heads", &[(&wide, 0), (&cut, 0)], &[hd as u32, hp as u32, heads as u32, (rows * heads * hd) as u32], [blocks(rows * heads * hd, 256) as u32, 1, 1], [256, 1, 1])?;
        self.qi_mm(&cut, rows, &b.out)
    }

    /// One block over `rows` rows of `x` (in place); `s` is the noise level's embedding after a SiLU (f16) for a modulated block.
    #[allow(clippy::too_many_arguments)]
    fn om_block(&self, b: &Block, x: &CuBuf, rows: usize, c: &Config, pe: &(CuBuf, CuBuf), s: &CuBuf, zeros: (&CuBuf, &CuBuf), ones: &CuBuf) -> Result<()> {
        let d = c.dim;
        let (zero_d, zero_head) = zeros;
        let m = match &b.modulation {
            Some(l) => {
                let m = self.wan_mm(s, 1, l)?;
                for gate in [1, 3] {
                    self.k("dit_tanh", &[(&m, (gate * d * 4) as u64)], &[d as u32], [blocks(d, 256) as u32, 1, 1], [256, 1, 1])?;
                }
                Some(m)
            }
            None => None,
        };
        let mut n = self.om_rms(x, &b.norm1, zero_d, rows, d)?;
        if let Some(m) = &m {
            n = self.om_scale(&n, m, 0, zero_d, rows, d)?;
        }
        let a = self.om_attend(b, &n, rows, c, pe, zero_head)?;
        drop(n);
        let y = self.om_rms(&a, &b.norm2, zero_d, rows, d)?;
        drop(a);
        let (gate, gate_at) = m.as_ref().map_or((ones, 0u64), |m| (m, (d * 4) as u64));
        self.k("dit_addcmul", &[(x, 0), (&y, 0), (gate, gate_at)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])?;
        drop(y);

        let mut n = self.om_rms(x, &b.ffn_norm1, zero_d, rows, d)?;
        if let Some(m) = &m {
            n = self.om_scale(&n, m, 2 * d, zero_d, rows, d)?;
        }
        let n = self.qi_half(&n, rows, &b.ff[0])?;
        let (up, gate_in) = (self.wan_mm(&n, rows, &b.ff[0])?, self.wan_mm(&n, rows, &b.ff[2])?);
        drop(n);
        let t = rows * b.ff[0].n;
        self.k("dit_silu_mul", &[(&up, 0), (&gate_in, 0), (&up, 0)], &[t as u32], [blocks(t, 256) as u32, 1, 1], [256, 1, 1])?;
        drop(gate_in);
        let y = self.qi_mm(&up, rows, &b.ff[1])?;
        drop(up);
        let y = self.om_rms(&y, &b.ffn_norm2, zero_d, rows, d)?;
        let (gate, gate_at) = m.as_ref().map_or((ones, 0u64), |m| (m, (3 * d * 4) as u64));
        self.k("dit_addcmul", &[(x, 0), (&y, 0), (gate, gate_at)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])
    }

    /// The negated velocity for the latent at a noise level, `[channels][height][width]`.
    pub fn omnigen2_step(&self, m: &OmniGen2, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let d = c.dim;
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        ensure!(!x.context.is_empty() && x.context.len() % c.context == 0, "caption rows of {}", c.context);
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let (n, words) = (gh * gw, x.context.len() / c.context);
        let half = c.head() / 2;

        let mut t = m.time[0].apply(&timestep_embedding((1.0 - x.sigma) * TIME_SCALE, TIME));
        silu(&mut t);
        let mut temb = m.time[1].apply(&t);
        silu(&mut temb);
        let s = self.wan_half(&self.f32(&temb)?, 0, temb.len())?;

        ensure!(x.references.len() <= MAX_REFERENCES, "{} reference pictures, the model has an index for {MAX_REFERENCES}", x.references.len());
        ensure!(x.references.is_empty() || m.refs.is_some(), "this file has no reference-picture tensors (image_index_embedding)");
        let grids: Vec<(usize, usize)> = x.references.iter().map(|r| (r.height / PATCH, r.width / PATCH)).collect();
        for (j, r) in x.references.iter().enumerate() {
            ensure!(r.height % PATCH == 0 && r.width % PATCH == 0 && r.latent.len() == c.channels * r.height * r.width, "reference {j}: {} values are not {}x{}x{}", r.latent.len(), c.channels, r.height, r.width);
        }
        let refn: usize = grids.iter().map(|g| g.0 * g.1).sum();
        let pe = host::positions_with(words, &grids, gh, gw);
        let upload = |from: usize, rows: usize| -> Result<(CuBuf, CuBuf)> { Ok((self.f32(&pe.0[from * half..(from + rows) * half])?, self.f32(&pe.1[from * half..(from + rows) * half])?)) };
        let (pe_text, pe_img, pe_all) = (upload(0, words)?, upload(words + refn, n)?, upload(0, words + refn + n)?);
        let (zero_d, zero_head, ones) = (self.f32(&vec![0.0; d])?, self.f32(&vec![0.0; c.head()])?, self.f32(&vec![1.0; d])?);

        // the caption through its norm and product, and its refiner blocks
        let words_in = self.f32(x.context)?;
        let zero_text = self.f32(&vec![0.0; c.context])?;
        let normed = self.alloc(words * c.context)?;
        self.k("dit_rms_adaln", &[(&words_in, 0), (&m.caption_norm, 0), (&zero_text, 0), (&normed, 0)], &[c.context as u32, words as u32, EPS.to_bits()], [words as u32, 1, 1], [256, 1, 1])?;
        let all = self.alloc((words + refn + n) * d)?;
        let text = self.qi_mm(&normed, words, &m.caption)?;
        drop(normed);
        for b in &m.context_refiner {
            self.om_block(b, &text, words, &c, &pe_text, &s, (&zero_d, &zero_head), &ones)?;
        }
        let img = self.qi_mm(&self.f32(&ojas_diffusion::hidream::patches(x.latent, c.channels, x.height, x.width))?, n, &m.x_embedder)?;
        for b in &m.noise_refiner {
            self.om_block(b, &img, n, &c, &pe_img, &s, (&zero_d, &zero_head), &ones)?;
        }
        // the reference pictures: patches through their own embedder, plus the picture's index embedding, then their refiner
        if let Some(r) = m.refs.as_ref().filter(|_| refn > 0) {
            let pe_ref = upload(words, refn)?;
            let refs = self.alloc(refn * d)?;
            let mut at = 0;
            for (j, (pic, g)) in x.references.iter().zip(&grids).enumerate() {
                let rows = g.0 * g.1;
                let y = self.qi_mm(&self.f32(&ojas_diffusion::hidream::patches(pic.latent, c.channels, pic.height, pic.width))?, rows, &r.embedder)?;
                self.k("dit_modulate", &[(&y, 0), (&zero_d, 0), (&r.index, (j * d * 4) as u64), (&refs, (at * d * 4) as u64)], &[d as u32, rows as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])?;
                at += rows;
            }
            for b in &r.refiner {
                self.om_block(b, &refs, refn, &c, &pe_ref, &s, (&zero_d, &zero_head), &ones)?;
            }
            self.k("dit_columns", &[(&refs, 0), (&all, (words * d * 4) as u64)], &[(refn * d) as u32, 0, (refn * d) as u32, (refn * d) as u32], [blocks(refn * d, 256) as u32, 1, 1], [256, 1, 1])?;
        }
        self.k("dit_columns", &[(&text, 0), (&all, 0)], &[(words * d) as u32, 0, (words * d) as u32, (words * d) as u32], [blocks(words * d, 256) as u32, 1, 1], [256, 1, 1])?;
        self.k("dit_columns", &[(&img, 0), (&all, ((words + refn) * d * 4) as u64)], &[(n * d) as u32, 0, (n * d) as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;
        drop((text, img));
        let rows = words + refn + n;
        for (i, b) in m.layers.iter().enumerate() {
            self.tick(i, m.layers.len())?;
            self.om_block(b, &all, rows, &c, &pe_all, &s, (&zero_d, &zero_head), &ones)?;
        }

        let e = self.wan_mm(&s, 1, &m.norm_out[0])?;
        let normed = self.alloc(n * d)?;
        self.k("dit_norm_adaln", &[(&all, ((words + refn) * d * 4) as u64), (&e, 0), (&zero_d, 0), (&normed, 0)], &[d as u32, n as u32, 1e-6f32.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.qi_mm(&normed, n, &m.norm_out[1])?, n * m.norm_out[1].n)?;
        let mut out = ojas_diffusion::pixart::unpatch(&out, c.channels, c.channels, x.height, x.width);
        out.iter_mut().for_each(|v| *v = -*v);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference pipeline's on the model `tools/omnigen2/reference.py` writes (`OJAS_OMNI_REF`):
    /// `cargo test -p ojas-cuda --release -- --ignored omnigen2_step --nocapture`
    #[test]
    #[ignore]
    fn omnigen2_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_OMNI_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let model = ltx.load_omnigen2(&format!("{dir}/omnigen2.safetensors")).unwrap();
        let st = SafeTensors::open(&format!("{dir}/omnigen2_io.safetensors")).unwrap();
        for case in 0..4 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context) = (get("x"), get("context"));
            let data: Vec<(Vec<f32>, Vec<usize>)> = (0..).map_while(|j| st.shape(&format!("{case}.ref{j}")).ok().map(|s| (get(&format!("ref{j}")), s.to_vec()))).collect();
            let refs: Vec<ojas_diffusion::mmdit::Reference> = data.iter().map(|(l, s)| ojas_diffusion::mmdit::Reference { latent: l, height: s[1], width: s[2], at: [0; 3] }).collect();
            let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0], context: &context, references: &refs };
            let e = ojas_diffusion::rel_l2(&ltx.omnigen2_step(&model, &step).unwrap(), &get("out"));
            eprintln!("omnigen2 case {case}: rel-L2 {e:.2e} against the reference pipeline");
            assert!(e < 2e-2, "{case}: {e}");
        }
    }
}
