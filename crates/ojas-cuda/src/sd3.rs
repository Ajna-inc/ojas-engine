//! Stable Diffusion 3 and 3.5 on CUDA: joint blocks of a text stream and a picture stream with
//! their own modulation, projections and feed-forward, one attention over all rows (text, then
//! picture; no rotary tables), and 3.5 Medium's second picture-only attention. The block is
//! the double block of `qwen_image_v1`, with fused qkv weights cut into thirds when loaded.
//! `ojas_diffusion::sd3` holds the host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use anyhow::{Context, Result};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image_v1::{patches, Named};
use ojas_diffusion::sd3::{self as host, Config, Step, EPS, HEAD, PATCH, TIME};
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::mma_bidir_launch;
use crate::ltx::LtxGpu;
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

/// One stream of a block.
struct Side {
    modulation: Lin,
    /// q, k and v, a third of the file's fused weight each
    qkv: [Lin; 3],
    norms: Option<(CuBuf, CuBuf)>,
    proj: Option<Lin>,
    mlp: Option<(Lin, Lin)>,
}

struct Second {
    qkv: [Lin; 3],
    norms: Option<(CuBuf, CuBuf)>,
    proj: Lin,
}

struct Joint {
    ctx: Side,
    img: Side,
    second: Option<Second>,
}

pub struct Sd3 {
    config: Config,
    time: [HostLin; 2],
    pooled: [HostLin; 2],
    final_mod: HostLin,
    positions: Vec<f32>,
    x_embedder: Lin,
    context_embedder: Lin,
    blocks: Vec<Joint>,
    final_linear: Lin,
}

impl Sd3 {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        let [c, d] = &mut self.pooled;
        let all = [("t_embedder.mlp.0", a), ("t_embedder.mlp.2", b), ("y_embedder.mlp.0", c), ("y_embedder.mlp.2", d), ("final_layer.adaLN_modulation.1", &mut self.final_mod)];
        all.map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).into()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let d = self.config.dim;
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("x_embedder.proj", &mut self.x_embedder), adapt::Part::new("context_embedder", &mut self.context_embedder), adapt::Part::new("final_layer.linear", &mut self.final_linear)];
        for (i, b) in self.blocks.iter_mut().enumerate() {
            for (side, name) in [(&mut b.ctx, "context_block"), (&mut b.img, "x_block")] {
                let p = format!("joint_blocks.{i}.{name}");
                out.push(adapt::Part::new(format!("{p}.adaLN_modulation.1"), &mut side.modulation));
                for (k, l) in side.qkv.iter_mut().enumerate() {
                    out.push(adapt::Part::new(format!("{p}.attn.qkv"), l).from_row(k * d));
                }
                if let Some(l) = &mut side.proj {
                    out.push(adapt::Part::new(format!("{p}.attn.proj"), l));
                }
                if let Some((a, b)) = &mut side.mlp {
                    out.push(adapt::Part::new(format!("{p}.mlp.fc1"), a));
                    out.push(adapt::Part::new(format!("{p}.mlp.fc2"), b));
                }
            }
            if let Some(s) = &mut b.second {
                let p = format!("joint_blocks.{i}.x_block.attn2");
                for (k, l) in s.qkv.iter_mut().enumerate() {
                    out.push(adapt::Part::new(format!("{p}.qkv"), l).from_row(k * d));
                }
                out.push(adapt::Part::new(format!("{p}.proj"), &mut s.proj));
            }
        }
        out
    }
}

impl LtxGpu<'_> {
    fn sd3_qkv(&self, f: &Named, p: &str, d: usize) -> Result<[Lin; 3]> {
        let one = |k: usize| self.qi_lin_rows(f, &format!("{p}.qkv"), Some(k * d..(k + 1) * d), false);
        Ok([one(0)?, one(1)?, one(2)?])
    }

    fn sd3_norms(&self, f: &Named, c: &Config, p: &str) -> Result<Option<(CuBuf, CuBuf)>> {
        if !c.qk_norm {
            return Ok(None);
        }
        Ok(Some((self.f32(&f.f32(&format!("{p}.ln_q.weight"))?)?, self.f32(&f.f32(&format!("{p}.ln_k.weight"))?)?)))
    }

    fn sd3_side(&self, f: &Named, c: &Config, p: &str) -> Result<Side> {
        let has = |n: &str| f.has(&format!("{p}.{n}.weight"));
        Ok(Side {
            modulation: self.qi_lin(f, &format!("{p}.adaLN_modulation.1"), false)?,
            qkv: self.sd3_qkv(f, &format!("{p}.attn"), c.dim)?,
            norms: self.sd3_norms(f, c, &format!("{p}.attn"))?,
            proj: if has("attn.proj") { Some(self.qi_lin(f, &format!("{p}.attn.proj"), false)?) } else { None },
            mlp: if has("mlp.fc1") { Some((self.qi_lin(f, &format!("{p}.mlp.fc1"), false)?, self.qi_lin(f, &format!("{p}.mlp.fc2"), false)?)) } else { None },
        })
    }

    /// A transformer from its safetensors file, whole or as a checkpoint's `model.diffusion_model.`.
    pub fn load_sd3(&self, path: &str) -> Result<Sd3> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let config = Config::read(&f)?;
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let blocks = (0..config.depth)
            .map(|i| -> Result<Joint> {
                let x = format!("joint_blocks.{i}.x_block");
                let second = if Config::dual(&f, i) {
                    Some(Second { qkv: self.sd3_qkv(&f, &format!("{x}.attn2"), config.dim)?, norms: self.sd3_norms(&f, &config, &format!("{x}.attn2"))?, proj: self.qi_lin(&f, &format!("{x}.attn2.proj"), false)? })
                } else {
                    None
                };
                Ok(Joint { ctx: self.sd3_side(&f, &config, &format!("joint_blocks.{i}.context_block"))?, img: self.sd3_side(&f, &config, &x)?, second })
            })
            .map(|b| b.with_context(|| "loading a joint block"))
            .collect::<Result<Vec<_>>>()?;
        let model = Sd3 {
            config,
            time: [host_lin("t_embedder.mlp.0")?, host_lin("t_embedder.mlp.2")?],
            pooled: [host_lin("y_embedder.mlp.0")?, host_lin("y_embedder.mlp.2")?],
            final_mod: host_lin("final_layer.adaLN_modulation.1")?,
            positions: f.f32("pos_embed")?,
            x_embedder: self.qi_lin(&f, "x_embedder.proj", true)?,
            context_embedder: self.qi_lin(&f, "context_embedder", true)?,
            final_linear: self.qi_lin(&f, "final_layer.linear", true)?,
            blocks,
        };
        self.sync()?;
        Ok(model)
    }

    /// q, k, v of `h` (f16 rows) as f32, each normed per head; k and v also into `keys`/`values`
    /// (f16) from row `first`.
    fn sd3_project(&self, qkv: &[Lin; 3], norms: &Option<(CuBuf, CuBuf)>, h: &CuBuf, rows: usize, c: &Config, keys: (&CuBuf, &CuBuf, usize)) -> Result<CuBuf> {
        let d = c.dim;
        let put = |src: &CuBuf, to: &CuBuf| -> Result<()> {
            let t = rows * d;
            self.k("copy_f32_half", &[(src, 0), (to, (keys.2 * d * 2) as u64)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])
        };
        let (q, k, v) = (self.wan_mm(h, rows, &qkv[0])?, self.wan_mm(h, rows, &qkv[1])?, self.wan_mm(h, rows, &qkv[2])?);
        if let Some((nq, nk)) = norms {
            for (buf, w) in [(&q, nq), (&k, nk)] {
                self.k("rmsnorm_m", &[(buf, 0), (w, 0), (buf, 0)], &[HEAD as u32, EPS.to_bits()], [(rows * c.heads) as u32, 1, 1], [256, 1, 1])?;
            }
        }
        put(&k, keys.0)?;
        put(&v, keys.1)?;
        Ok(q)
    }

    fn sd3_attend(&self, q: &CuBuf, count: usize, keys: (&CuBuf, &CuBuf), total: usize, c: &Config) -> Result<CuBuf> {
        let d = c.dim;
        let out = self.alloc(count * d)?;
        let (grid, block) = mma_bidir_launch(c.heads as u32, count as u32);
        let scale = (1.0 / (HEAD as f32).sqrt()).to_bits();
        self.k(&format!("attention_m_mma_bidir_{HEAD}"), &[(q, 0), (keys.0, 0), (keys.1, 0), (&out, 0)], &[HEAD as u32, d as u32, total as u32, 1, scale, c.heads as u32, count as u32], grid, block)?;
        Ok(out)
    }

    /// The velocity of the latent at a noise level, `[channels][height][width]`.
    pub fn sd3_step(&self, m: &Sd3, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let d = c.dim;
        anyhow::ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        anyhow::ensure!(!x.context.is_empty() && x.context.len() % c.context == 0 && x.pooled.len() == c.pooled, "context rows of {} and a pooled vector of {}", c.context, c.pooled);
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let (ni, nt) = (gh * gw, x.context.len() / c.context);
        let rows = nt + ni;

        // the picture's tokens and positions
        let tokens = self.f32(&patches(x.latent, c.channels, x.height, x.width))?;
        let img = self.qi_mm(&tokens, ni, &m.x_embedder)?;
        let table = {
            let (top, left) = ((c.grid - gh) / 2, (c.grid - gw) / 2);
            let mut t = Vec::with_capacity(ni * d);
            for i in 0..gh {
                for j in 0..gw {
                    let at = ((top + i) * c.grid + left + j) * d;
                    t.extend_from_slice(&m.positions[at..at + d]);
                }
            }
            t
        };
        let (table, ones) = (self.f32(&table)?, self.f32(&vec![1.0; d])?);
        self.k("dit_addcmul", &[(&img, 0), (&table, 0), (&ones, 0)], &[d as u32, ni as u32, (ni * d) as u32], [blocks(ni * d, 256), 1, 1], [256, 1, 1])?;
        let txt = self.qi_mm(&self.f32(x.context)?, nt, &m.context_embedder)?;

        // the conditioning vector
        let silu = |v: &mut [f32]| v.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
        let mut t = m.time[0].apply(&timestep_embedding(x.sigma * 1000.0, TIME));
        silu(&mut t);
        let mut t = m.time[1].apply(&t);
        let mut y = m.pooled[0].apply(x.pooled);
        silu(&mut y);
        t.iter_mut().zip(m.pooled[1].apply(&y)).for_each(|(a, b)| *a += b);
        silu(&mut t);
        let cond = self.wan_half(&self.f32(&t)?, 0, d)?;

        let img_runs = [(0, ni, 0)];
        let txt_runs = [(0, nt, 0)];
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            let last = b.ctx.mlp.is_none();
            let (img_mod, txt_mod) = (self.wan_mm(&cond, 1, &b.img.modulation)?, self.wan_mm(&cond, 1, &b.ctx.modulation)?);
            let keys = (self.gpu.alloc_bytes((rows + 64) * d * 2)?, self.gpu.alloc_bytes((rows + 64) * d * 2)?);
            let (tn, inn) = (self.qi_norm(&txt, d, &txt_runs, &txt_mod, 0)?, self.qi_norm(&img, d, &img_runs, &img_mod, 0)?);
            let (th, ih) = (self.wan_half(&tn, 0, nt * d)?, self.wan_half(&inn, 0, ni * d)?);
            drop((tn, inn));
            let qt = self.sd3_project(&b.ctx.qkv, &b.ctx.norms, &th, nt, &c, (&keys.0, &keys.1, 0))?;
            let qi = self.sd3_project(&b.img.qkv, &b.img.norms, &ih, ni, &c, (&keys.0, &keys.1, nt))?;
            drop(th);
            let out_t = self.sd3_attend(&qt, nt, (&keys.0, &keys.1), rows, &c)?;
            let out_i = self.sd3_attend(&qi, ni, (&keys.0, &keys.1), rows, &c)?;
            drop((qt, qi, keys));

            // the picture's second attention, over the picture alone, from the same normed rows
            // as modulated by the second shift and scale
            let second = match &b.second {
                Some(s) => {
                    let n2 = self.qi_norm(&img, d, &img_runs, &img_mod, 6)?;
                    let h2 = self.wan_half(&n2, 0, ni * d)?;
                    drop(n2);
                    let keys2 = (self.gpu.alloc_bytes((ni + 64) * d * 2)?, self.gpu.alloc_bytes((ni + 64) * d * 2)?);
                    let q2 = self.sd3_project(&s.qkv, &s.norms, &h2, ni, &c, (&keys2.0, &keys2.1, 0))?;
                    let o2 = self.sd3_attend(&q2, ni, (&keys2.0, &keys2.1), ni, &c)?;
                    Some(self.qi_mm(&o2, ni, &s.proj)?)
                }
                None => None,
            };
            drop(ih);
            let y = self.qi_mm(&out_i, ni, b.img.proj.as_ref().context("no proj")?)?;
            self.qi_gate(&img, &y, d, &img_runs, &img_mod, 2)?;
            if let Some(y2) = &second {
                self.qi_gate(&img, y2, d, &img_runs, &img_mod, 8)?;
            }
            let (up, down) = b.img.mlp.as_ref().context("no mlp")?;
            self.qi_ff((up, down), &img, (d, c.mlp), &img_runs, &img_mod)?;
            if !last {
                let y = self.qi_mm(&out_t, nt, b.ctx.proj.as_ref().context("no proj")?)?;
                self.qi_gate(&txt, &y, d, &txt_runs, &txt_mod, 2)?;
                let (up, down) = b.ctx.mlp.as_ref().context("no mlp")?;
                self.qi_ff((up, down), &txt, (d, c.mlp), &txt_runs, &txt_mod)?;
            }
        }

        let emb = m.final_mod.apply(&t);
        let (shift, scale) = (self.f32(&emb[..d])?, self.f32(&emb[d..])?);
        let normed = self.alloc(ni * d)?;
        self.k("dit_norm_adaln", &[(&img, 0), (&scale, 0), (&shift, 0), (&normed, 0)], &[d as u32, ni as u32, EPS.to_bits()], [ni as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.qi_mm(&normed, ni, &m.final_linear)?, ni * c.channels * 4)?;
        Ok(host::unpatch(&out, c.channels, x.height, x.width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference implementation's on the tiny models `tools/sd3/reference.py` writes
    /// (`OJAS_SD3_REF`): `cargo test -p ojas-cuda --release -- --ignored sd3_step --nocapture`
    #[test]
    #[ignore]
    fn sd3_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_SD3_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        for name in ["sd3_large", "sd3_medium"] {
            let model = ltx.load_sd3(&format!("{dir}/{name}.safetensors")).unwrap();
            let st = SafeTensors::open(&format!("{dir}/{name}_io.safetensors")).unwrap();
            for case in 0..2 {
                let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
                let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
                let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
                let step = Step { latent: &x, height: s[1], width: s[2], sigma: get("sigma")[0], context: &context, pooled: &pooled };
                let e = ojas_diffusion::rel_l2(&ltx.sd3_step(&model, &step).unwrap(), &get("out"));
                eprintln!("{name} case {case}: rel-L2 {e:.2e} against the reference implementation");
                assert!(e < 2e-2, "{name} {case}: {e}");
            }
        }
    }
}
