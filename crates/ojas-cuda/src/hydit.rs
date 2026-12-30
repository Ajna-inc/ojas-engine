//! Hunyuan-DiT on CUDA: a self-attention, a cross-attention over the CLIP and T5 rows and a GELU feed-forward in every
//! block, long skips from the first half of the blocks to the second, queries and keys layer-normed per head and turned by
//! the picture tokens' positions; heads of 88 are laid out as 96 for the tensor-core attention (see `kernels::pixart`).
//! The text rows (and the pooled T5 vector) are made on the CPU once for a caption and kept on the device.
//! `ojas_diffusion::hydit` holds the host side and the CPU reference.
//!
//! Weights stay as the file has them (F16, BF16 widened on loading, or `F8_E4M3`).

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use anyhow::{ensure, Context, Result};
use ojas_diffusion::hydit::{self as host, Config, Step, CLIP_ROWS, EPS, PATCH, POOLED, T5_ROWS};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image_v1::{patches, Named};
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::{bidir_entry, mma_bidir_launch};
use crate::ltx::{Dense, LtxGpu};
use crate::qwen35::blocks;
use crate::wan::Lin;
use crate::CuBuf;

/// A LayerNorm's weights less one (the kernel multiplies by one plus) and its bias.
struct Norm {
    scale: CuBuf,
    bias: CuBuf,
}

struct Attn {
    /// Self: the fused `Wqkv`; cross: the query alone.
    q: Lin,
    /// Cross: the fused key and value.
    kv: Option<Lin>,
    out: Lin,
    q_norm: Norm,
    k_norm: Norm,
}

struct Block {
    shift: Lin,
    norm1: Norm,
    norm2: Norm,
    norm3: Norm,
    sa: Attn,
    ca: Attn,
    up: Lin,
    down: Lin,
    /// Blocks past the middle: the skip's norm (weights, bias, over twice the width) and projection.
    skip: Option<(CuBuf, CuBuf, Lin)>,
}

pub struct HunyuanDit {
    config: Config,
    path: String,
    time: [HostLin; 2],
    extra: [HostLin; 2],
    x_embedder: Dense,
    blocks: Vec<Block>,
    /// Absent in a ControlNet's file.
    final_mod: Option<Lin>,
    final_linear: Option<Lin>,
    /// The learned style row (`style_embedder`), joined to the pooled vector when the file has one.
    style: Option<Vec<f32>>,
    /// The last caption's text rows (f16) and pooled T5 vector, by a hash of what made them.
    text: RefCell<Option<(u64, Rc<CuBuf>, Vec<f32>)>>,
}

impl HunyuanDit {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        vec![("t_embedder.mlp.0", a), ("t_embedder.mlp.2", b)].into_iter().map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("x_embedder.proj", &mut self.x_embedder)];
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            out.push(adapt::Part::new(format!("{p}.attn1.Wqkv"), &mut b.sa.q));
            out.push(adapt::Part::new(format!("{p}.attn1.out_proj"), &mut b.sa.out));
            out.push(adapt::Part::new(format!("{p}.attn2.q_proj"), &mut b.ca.q));
            if let Some(kv) = &mut b.ca.kv {
                out.push(adapt::Part::new(format!("{p}.attn2.kv_proj"), kv));
            }
            out.push(adapt::Part::new(format!("{p}.attn2.out_proj"), &mut b.ca.out));
            out.push(adapt::Part::new(format!("{p}.mlp.fc1"), &mut b.up));
            out.push(adapt::Part::new(format!("{p}.mlp.fc2"), &mut b.down));
            if let Some((_, _, l)) = &mut b.skip {
                out.push(adapt::Part::new(format!("{p}.skip_linear"), l));
            }
        }
        if let Some(l) = &mut self.final_linear {
            out.push(adapt::Part::new("final_layer.linear", l));
        }
        out
    }
}

/// Hunyuan-DiT's ControlNet (`HunYuanControlNet`) on the device: the model's own blocks (no skips) over the picture and the hint, and
/// a linear after each.
pub struct HunyuanControl {
    net: HunyuanDit,
    before: Lin,
    after: Vec<Lin>,
    info: ojas_diffusion::control::ControlInfo,
}

impl HunyuanControl {
    pub fn info(&self) -> &ojas_diffusion::control::ControlInfo {
        &self.info
    }
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|a| *a /= 1.0 + (-*a).exp());
}

impl LtxGpu<'_> {
    /// A transformer from its safetensors file, whole or as a checkpoint's `model.diffusion_model.`.
    pub fn load_hydit(&self, path: &str) -> Result<HunyuanDit> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let model = self.hydit_net(&f, path, true)?;
        self.sync()?;
        Ok(model)
    }

    /// A ControlNet file (`info` read from its header) on the device.
    pub fn load_hydit_control_with(&self, info: &ojas_diffusion::control::ControlInfo) -> Result<HunyuanControl> {
        let ix = SafeIndex::open_file(&info.path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let net = self.hydit_net(&f, &info.path, false)?;
        let before = self.qi_lin(&f, "before_proj", false)?;
        let after = (0..info.blocks).map(|i| self.qi_lin(&f, &format!("after_proj_list.{i}"), false)).collect::<Result<Vec<_>>>()?;
        self.sync()?;
        Ok(HunyuanControl { net, before, after, info: info.clone() })
    }

    /// The blocks and first layers; the output layers too when `output` (a ControlNet's file has none).
    fn hydit_net(&self, f: &Named, path: &str, output: bool) -> Result<HunyuanDit> {
        let config = Config::read(f)?;
        let head = config.head();
        ensure!([64, 72, 88, 96, 128].contains(&head), "heads of {head}: the attention takes 64, 72, 88, 96 or 128");
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        let lin = |name: &str| self.qi_lin(f, name, false);
        let norm = |name: &str| -> Result<Norm> {
            Ok(Norm { scale: self.f32(&f.f32(&format!("{name}.weight"))?.iter().map(|w| w - 1.0).collect::<Vec<_>>())?, bias: self.f32(&f.f32(&format!("{name}.bias"))?)? })
        };
        let blocks = (0..config.depth)
            .map(|i| -> Result<Block> {
                let b = format!("blocks.{i}");
                let skip = if i > config.depth / 2 && f.has(&format!("{b}.skip_linear.weight")) {
                    Some((
                        self.f32(&f.f32(&format!("{b}.skip_norm.weight"))?)?,
                        self.f32(&f.f32(&format!("{b}.skip_norm.bias"))?)?,
                        lin(&format!("{b}.skip_linear"))?,
                    ))
                } else {
                    None
                };
                Ok(Block {
                    shift: lin(&format!("{b}.default_modulation.1"))?,
                    norm1: norm(&format!("{b}.norm1"))?,
                    norm2: norm(&format!("{b}.norm2"))?,
                    norm3: norm(&format!("{b}.norm3"))?,
                    sa: Attn { q: lin(&format!("{b}.attn1.Wqkv"))?, kv: None, out: lin(&format!("{b}.attn1.out_proj"))?, q_norm: norm(&format!("{b}.attn1.q_norm"))?, k_norm: norm(&format!("{b}.attn1.k_norm"))? },
                    ca: Attn { q: lin(&format!("{b}.attn2.q_proj"))?, kv: Some(lin(&format!("{b}.attn2.kv_proj"))?), out: lin(&format!("{b}.attn2.out_proj"))?, q_norm: norm(&format!("{b}.attn2.q_norm"))?, k_norm: norm(&format!("{b}.attn2.k_norm"))? },
                    up: lin(&format!("{b}.mlp.fc1"))?,
                    down: lin(&format!("{b}.mlp.fc2"))?,
                    skip,
                })
            })
            .map(|b| b.with_context(|| "loading a block"))
            .collect::<Result<Vec<_>>>()?;
        let shape = f.shape("x_embedder.proj.weight")?;
        let k = shape[1..].iter().product::<usize>();
        ensure!(k % 4 == 0 && shape[0] % 4 == 0, "x_embedder.proj is {shape:?}");
        let x_embedder = Dense { w: self.f32(&f.f32("x_embedder.proj.weight")?)?, bias: self.f32(&f.f32("x_embedder.proj.bias")?)?, n: shape[0], k, lora: vec![] };
        let model = HunyuanDit {
            config,
            path: path.to_string(),
            time: [host_lin("t_embedder.mlp.0")?, host_lin("t_embedder.mlp.2")?],
            extra: [host_lin("extra_embedder.0")?, host_lin("extra_embedder.2")?],
            x_embedder,
            blocks,
            final_mod: if output { Some(lin("final_layer.adaLN_modulation.1")?) } else { None },
            final_linear: if output { Some(self.qi_lin(f, "final_layer.linear", true)?) } else { None },
            style: if config.style { Some(f.f32("style_embedder.weight")?[..config.dim].to_vec()) } else { None },
            text: RefCell::new(None),
        };
        Ok(model)
    }

    /// `rows` of `x` laid out in heads of `hp` (`hd` values, then zeros); f32, or f16 with `out_rows` rows (the rest zero)
    /// from the columns `from..` of rows of `stride`.
    #[allow(clippy::too_many_arguments)]
    fn hy_pad(&self, x: &CuBuf, rows: usize, (stride, from): (usize, usize), (hd, hp): (usize, usize), heads: usize, out_rows: usize, half: bool) -> Result<CuBuf> {
        let total = out_rows * heads * hp;
        let grid = [blocks(total, 256) as u32, 1, 1];
        if half {
            let out = self.gpu.alloc_bytes(total * 2)?;
            self.k("pixart_pad_heads_half", &[(x, 0), (&out, 0)], &[hd as u32, hp as u32, heads as u32, rows as u32, stride as u32, from as u32, total as u32], grid, [256, 1, 1])?;
            return Ok(out);
        }
        let out = self.alloc(total)?;
        self.k("pixart_pad_heads", &[(x, 0), (&out, 0)], &[hd as u32, hp as u32, heads as u32, rows as u32, total as u32], grid, [256, 1, 1])?;
        Ok(out)
    }

    /// Attention of `q` over `k`, `v` (`kv_rows` rows, as columns `0` and `d` of `kv_stride`-wide rows or alone), the result `[rows][d]`.
    #[allow(clippy::too_many_arguments)]
    fn hy_attend(&self, q: &CuBuf, rows: usize, (k, v): (&CuBuf, &CuBuf), (k_at, v_at, stride): (usize, usize, usize), kv_rows: usize, heads: usize, (hd, hp): (usize, usize)) -> Result<CuBuf> {
        let d = heads * hd;
        let qp = self.hy_pad(q, rows, (d, 0), (hd, hp), heads, rows, false)?;
        let (kp, vp) = (self.hy_pad(k, kv_rows, (stride, k_at), (hd, hp), heads, kv_rows + 64, true)?, self.hy_pad(v, kv_rows, (stride, v_at), (hd, hp), heads, kv_rows + 64, true)?);
        let wide = self.alloc(rows * heads * hp)?;
        let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        self.k(&bidir_entry(hp), &[(&qp, 0), (&kp, 0), (&vp, 0), (&wide, 0)], &[hp as u32, (heads * hp) as u32, kv_rows as u32, 1, scale, heads as u32, rows as u32], grid, block)?;
        if hp == hd {
            return Ok(wide);
        }
        let out = self.alloc(rows * d)?;
        self.k("pixart_unpad_heads", &[(&wide, 0), (&out, 0)], &[hd as u32, hp as u32, heads as u32, (rows * d) as u32], [blocks(rows * d, 256) as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// LayerNorm with weight and bias of `rows` rows of `d` (f32 in), as f16 with `shift` (default the norm's bias) in place of the bias.
    fn hy_norm(&self, x: &CuBuf, rows: usize, d: usize, n: &Norm, shift: Option<&CuBuf>) -> Result<CuBuf> {
        let out = self.alloc((rows * d).div_ceil(2))?;
        self.k("dit_norm_adaln_h", &[(x, 0), (&n.scale, 0), (shift.unwrap_or(&n.bias), 0), (&out, 0)], &[d as u32, rows as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// The per-head norm of `x` (`rows` of `heads * hd`), then the turn by the positions when `pe` is given.
    #[allow(clippy::too_many_arguments)]
    fn hy_qk(&self, x: &CuBuf, rows: usize, heads: usize, hd: usize, n: &Norm, pe: Option<&(CuBuf, CuBuf)>, pos_rows: usize) -> Result<CuBuf> {
        let count = rows * heads;
        let out = self.alloc(count * hd)?;
        self.k("dit_norm_adaln", &[(x, 0), (&n.scale, 0), (&n.bias, 0), (&out, 0)], &[hd as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
        if let Some(pe) = pe {
            let total = pos_rows * heads * hd / 2;
            self.k("dit_rope_pairs", &[(&out, 0), (&pe.0, 0), (&pe.1, 0)], &[heads as u32, hd as u32, pos_rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(out)
    }

    /// The vector the blocks' shifts and the last layer read, from the caption's pooled T5 vector.
    fn hy_vector(&self, m: &HunyuanDit, x: &Step, pooled: Vec<f32>) -> Result<CuBuf> {
        let c = m.config;
        let mut t = m.time[0].apply(&timestep_embedding(x.sigma * 1000.0, 256));
        silu(&mut t);
        let mut t = m.time[1].apply(&t);
        let mut extra = pooled;
        if c.size_cond {
            extra.extend(host::meta_embedding(&x.pooled[..6]));
        }
        if let Some(style) = &m.style {
            extra.extend_from_slice(style);
        }
        let mut e = m.extra[0].apply(&extra);
        silu(&mut e);
        let e = m.extra[1].apply(&e);
        t.iter_mut().zip(e).for_each(|(a, b)| *a += b);
        silu(&mut t);
        self.wan_half(&self.f32(&t)?, 0, c.dim)
    }

    fn hy_text(&self, m: &HunyuanDit, x: &Step) -> Result<(Rc<CuBuf>, Vec<f32>)> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        x.context.iter().chain(&x.pooled[6..]).for_each(|v| v.to_bits().hash(&mut h));
        let key = h.finish();
        let mut held = m.text.borrow_mut();
        if held.as_ref().is_none_or(|(k, _, _)| *k != key) {
            let ix = SafeIndex::open_file(&m.path)?;
            let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
            let rows = host::text_rows(&f, x.context, &x.pooled[6..])?;
            let pooled = host::pool(&f, &x.context[CLIP_ROWS * host::T5_WIDTH..])?;
            *held = Some((key, Rc::new(self.wan_half(&self.f32(&rows)?, 0, rows.len())?), pooled));
        }
        let (_, rows, pooled) = held.as_ref().expect("just made");
        Ok((rows.clone(), pooled.clone()))
    }

    /// One block's self attention, cross attention over the text rows and feed-forward, added to `img` in place.
    #[allow(clippy::too_many_arguments)]
    fn hy_block(&self, b: &Block, img: &CuBuf, s: &CuBuf, text: &CuBuf, pe: &(CuBuf, CuBuf), ones: &CuBuf, (n, nt, d, heads, hd, hp): (usize, usize, usize, usize, usize, usize)) -> Result<()> {
        // the shift added after the first norm: the norm's bias plus the block's
        let shift = self.wan_mm(s, 1, &b.shift)?;
        self.k("add_inplace", &[(&shift, 0), (&b.norm1.bias, 0)], &[d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
        let xn = self.hy_norm(img, n, d, &b.norm1, Some(&shift))?;
        let all = self.wan_mm(&xn, n, &b.sa.q)?;
        drop(xn);
        let part = |from: usize| -> Result<CuBuf> {
            let out = self.alloc(n * d)?;
            let total = n * d;
            self.k("dit_columns", &[(&all, 0), (&out, 0)], &[(3 * d) as u32, from as u32, d as u32, total as u32], [blocks(total, 256) as u32, 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        let (q, k, v) = (part(0)?, part(d)?, part(2 * d)?);
        drop(all);
        let (q, k) = (self.hy_qk(&q, n, heads, hd, &b.sa.q_norm, Some(pe), n)?, self.hy_qk(&k, n, heads, hd, &b.sa.k_norm, Some(pe), n)?);
        let a = self.hy_attend(&q, n, (&k, &v), (0, 0, d), n, heads, (hd, hp))?;
        drop((q, k, v));
        let o = self.qi_mm(&a, n, &b.sa.out)?;
        drop(a);
        self.k("dit_addcmul", &[(img, 0), (&o, 0), (ones, 0)], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;

        // the cross-attention over the text rows: the same turn for the queries, none for the keys
        let xn = self.hy_norm(img, n, d, &b.norm3, None)?;
        let q = self.hy_qk(&self.wan_mm(&xn, n, &b.ca.q)?, n, heads, hd, &b.ca.q_norm, Some(pe), n)?;
        drop(xn);
        let kv_lin = b.ca.kv.as_ref().context("a fused key and value")?;
        let kv = self.wan_mm(text, nt, kv_lin)?;
        let part = |from: usize| -> Result<CuBuf> {
            let out = self.alloc(nt * d)?;
            let total = nt * d;
            self.k("dit_columns", &[(&kv, 0), (&out, 0)], &[(2 * d) as u32, from as u32, d as u32, total as u32], [blocks(total, 256) as u32, 1, 1], [256, 1, 1])?;
            Ok(out)
        };
        let (k, v) = (part(0)?, part(d)?);
        drop(kv);
        let k = self.hy_qk(&k, nt, heads, hd, &b.ca.k_norm, None, nt)?;
        let a = self.hy_attend(&q, n, (&k, &v), (0, 0, d), nt, heads, (hd, hp))?;
        drop((q, k, v));
        let o = self.qi_mm(&a, n, &b.ca.out)?;
        drop(a);
        self.k("dit_addcmul", &[(img, 0), (&o, 0), (ones, 0)], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;

        let xn = self.hy_norm(img, n, d, &b.norm2, None)?;
        let h = self.wan_mm(&xn, n, &b.up)?;
        drop(xn);
        self.wan_gelu(&h, n * b.up.n)?;
        let y = self.qi_mm(&h, n, &b.down)?;
        drop(h);
        self.k("dit_addcmul", &[(img, 0), (&y, 0), (ones, 0)], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;
        Ok(())
    }

    /// The noise estimate for the latent, `[channels][height][width]`.
    pub fn hydit_step(&self, m: &HunyuanDit, x: &Step) -> Result<Vec<f32>> {
        let c = m.config;
        let (d, heads, hd) = (c.dim, c.heads, c.head());
        let hp = hd.next_multiple_of(16);
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width, "a latent of {} values is not {}x{}x{}", x.latent.len(), c.channels, x.height, x.width);
        ensure!(x.pooled.len() == POOLED && x.context.len() == (CLIP_ROWS + T5_ROWS) * host::T5_WIDTH, "a caption of {} values and {} pooled", x.context.len(), x.pooled.len());
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let n = gh * gw;
        let nt = CLIP_ROWS + T5_ROWS;
        let (text, pooled) = self.hy_text(m, x)?;

        let s = self.hy_vector(m, x, pooled)?;

        let mut img = self.dense(&self.f32(&patches(x.latent, c.channels, x.height, x.width))?, &m.x_embedder, n)?;
        let (cos, sin) = host::rope(hd, gh, gw);
        let pairs = |v: &[f32]| -> Vec<f32> { v.iter().step_by(2).copied().collect() };
        let pe = (self.f32(&pairs(&cos))?, self.f32(&pairs(&sin))?);
        let ones = self.f32(&vec![1.0; d])?;
        let half = c.depth / 2;
        let mut skips: Vec<CuBuf> = Vec::new();
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            if let Some((w, bias, l)) = &b.skip {
                let skip = skips.pop().context("a skip")?;
                if !x.controls.is_empty() {
                    // a ControlNet's output for this skip (the last is added to the first skip taken)
                    let control = x.controls.get(x.controls.len() - 1 - (i - half - 1)).context("fewer controls than skips")?;
                    ensure!(control.len() == n * d, "a control of {} values for rows of {}", control.len(), n * d);
                    self.k("dit_addcmul", &[(&skip, 0), (&self.f32(control)?, 0), (&ones, 0)], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;
                }
                let normed = self.alloc((n * 2 * d).div_ceil(2))?;
                self.k("hydit_cat_norm_h", &[(&img, 0), (&skip, 0), (w, 0), (bias, 0), (&normed, 0)], &[d as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
                img = self.wan_mm(&normed, n, l)?;
            }
            self.hy_block(b, &img, &s, &text, &pe, &ones, (n, nt, d, heads, hd, hp))?;

            if i + 1 < half {
                // the block's output as it is now: a copy through a no-op product-free add into a fresh buffer
                let copy = self.zeros(n * d)?;
                self.k("dit_addcmul", &[(&copy, 0), (&img, 0), (&ones, 0)], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;
                skips.push(copy);
            }
        }

        let (final_mod, final_linear) = (m.final_mod.as_ref().context("a ControlNet's file has no output layers")?, m.final_linear.as_ref().context("a ControlNet's file has no output layers")?);
        let mm = self.wan_mm(&s, 1, final_mod)?;
        let normed = self.alloc(n * d)?;
        self.k("dit_norm_adaln", &[(&img, 0), (&mm, (d * 4) as u64), (&mm, 0), (&normed, 0)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.qi_mm(&normed, n, final_linear)?, n * final_linear.n)?;
        Ok(host::unpatch(&out, c.written, c.channels, x.height, x.width))
    }

    /// A ControlNet's outputs for a step, one `[tokens][dim]` for each block (not yet scaled by a strength): `hint` is the hint
    /// picture's latent, the shape of `x.latent`.
    pub fn hydit_control_outputs(&self, ctl: &HunyuanControl, x: &Step, hint: &[f32]) -> Result<Vec<Vec<f32>>> {
        let m = &ctl.net;
        let c = m.config;
        let (d, heads, hd) = (c.dim, c.heads, c.head());
        let hp = hd.next_multiple_of(16);
        ensure!(!c.size_cond, "the ControlNet's extra_embedder takes size values, which its forward never passes");
        ensure!(x.height % PATCH == 0 && x.width % PATCH == 0 && x.latent.len() == c.channels * x.height * x.width && hint.len() == x.latent.len(), "a latent of {} values and a hint of {} are not {}x{}x{}", x.latent.len(), hint.len(), c.channels, x.height, x.width);
        ensure!(x.pooled.len() == POOLED && x.context.len() == (CLIP_ROWS + T5_ROWS) * host::T5_WIDTH, "a caption of {} values and {} pooled", x.context.len(), x.pooled.len());
        let (gh, gw) = (x.height / PATCH, x.width / PATCH);
        let n = gh * gw;
        let nt = CLIP_ROWS + T5_ROWS;
        let (text, pooled) = self.hy_text(m, x)?;
        let s = self.hy_vector(m, x, pooled)?;
        let img = self.dense(&self.f32(&patches(x.latent, c.channels, x.height, x.width))?, &m.x_embedder, n)?;
        let cond = self.dense(&self.f32(&patches(hint, c.channels, x.height, x.width))?, &m.x_embedder, n)?;
        let cond = self.qi_mm(&cond, n, &ctl.before)?;
        let ones = self.f32(&vec![1.0; d])?;
        self.k("dit_addcmul", &[(&img, 0), (&cond, 0), (&ones, 0)], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256) as u32, 1, 1], [256, 1, 1])?;
        drop(cond);
        let (cos, sin) = host::rope(hd, gh, gw);
        let pairs = |v: &[f32]| -> Vec<f32> { v.iter().step_by(2).copied().collect() };
        let pe = (self.f32(&pairs(&cos))?, self.f32(&pairs(&sin))?);
        let mut outs = Vec::with_capacity(m.blocks.len());
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            self.hy_block(b, &img, &s, &text, &pe, &ones, (n, nt, d, heads, hd, hp))?;
            let o = self.qi_mm(&img, n, &ctl.after[i])?;
            outs.push(self.download(&o, n * d)?);
        }
        Ok(outs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference pipeline's on the model `tools/hydit/reference.py` writes (`OJAS_HYDIT_REF`):
    /// `cargo test -p ojas-cuda --release -- --ignored hydit_step --nocapture`
    #[test]
    #[ignore]
    fn hydit_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_HYDIT_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let plain = ltx.load_hydit(&format!("{dir}/hydit.safetensors")).unwrap();
        let style = ltx.load_hydit(&format!("{dir}/hydit_style.safetensors")).unwrap();
        let control = ojas_formats::safetensors::SafeIndex::open_file(format!("{dir}/hydit_control.safetensors")).unwrap();
        let st = SafeTensors::open(&format!("{dir}/hydit_io.safetensors")).unwrap();
        // cases 0, 1 the model; 2, 3 with a ControlNet's outputs at 0.7 (made by the host reference); 4, 5 with the style row
        for case in 0..6 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context, pooled) = (get("x"), get("context"), get("pooled"));
            let mut step = Step { latent: &x, height: s[1], width: s[2], sigma: get("t")[0] / 1000.0, context: &context, pooled: &pooled, controls: &[] };
            let controls: Vec<Vec<f32>> = if (2..4).contains(&case) {
                let f = ojas_diffusion::qwen_image_v1::Named { ix: &control, prefix: "" };
                let host_outs = host::control_reference(&f, &step, &get("hint")).unwrap();
                // the ControlNet network on the device against the host reference
                let info = ojas_diffusion::control::ControlInfo::read(&format!("{dir}/hydit_control.safetensors")).unwrap();
                let net = ltx.load_hydit_control_with(&info).unwrap();
                let mut c = ltx.hydit_control_outputs(&net, &step, &get("hint")).unwrap();
                assert_eq!(c.len(), host_outs.len());
                let worst = c.iter().zip(&host_outs).map(|(a, b)| ojas_diffusion::rel_l2(a, b)).fold(0f64, f64::max);
                eprintln!("hydit control outputs on the card against the host: {worst:.2e}");
                assert!(worst < 2e-2, "{worst}");
                c.iter_mut().for_each(|v| v.iter_mut().for_each(|a| *a *= 0.7));
                c
            } else {
                vec![]
            };
            step.controls = &controls;
            let e = ojas_diffusion::rel_l2(&ltx.hydit_step(if case >= 4 { &style } else { &plain }, &step).unwrap(), &get("out"));
            eprintln!("hydit case {case} ({} controls): rel-L2 {e:.2e} against the reference pipeline", controls.len());
            assert!(e < 2e-2, "{case}: {e}");
        }
    }
}
