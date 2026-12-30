//! Control files on the device ("union" ControlNets of Z-Image and Qwen-Image 2.1): a second,
//! shorter stack of the model's own blocks that runs on a stream of its own. The stream starts
//! from the control picture's latents and the main stream; each control block's output, scaled,
//! is added to the main stream after one main block. `ojas_diffusion::control` reads the headers.
//!
//! The blocks are the model's own, so they run through the model's own block functions
//! (`z_forward`, `qwen_block_body`); a control file's matrices go to the device as f16 or
//! int8 as the model's do, its projections included.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::control::{ControlInfo, Family, QWEN_CHANNELS, Z_PATCH};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_formats::gguf::Gguf;

use crate::ltx::{Dense, GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin};
use crate::zimage::Block as ZBlock;
use crate::CuBuf;

/// A Z-Image control block: a block of the model with the projections that carry the stream in
/// (the first only) and out.
pub(crate) struct ZcBlock {
    pub(crate) block: ZBlock,
    before: Option<GpuLin>,
    after: Option<GpuLin>,
}

/// A Z-Image control file on the device.
pub struct ZControl {
    pub info: ControlInfo,
    pub(crate) dim: usize,
    pub(crate) embed: Dense,
    pub(crate) refiner: Vec<ZcBlock>,
    pub(crate) layers: Vec<ZcBlock>,
}

impl ZControl {
    /// Numbers in one of its tokens: 2 x 2 latent pixels of its channels.
    pub fn token(&self) -> usize {
        Z_PATCH * Z_PATCH * self.info.channels
    }
}

/// A control for one Z-Image step: its tokens (see `ojas_diffusion::control::z_patchify`) and the
/// weight its blocks' outputs are added with. A strength of zero does nothing.
pub struct ZRun<'a> {
    pub model: &'a ZControl,
    pub tokens: &'a [f32],
    pub strength: f32,
}

/// One Qwen-Image control block: the model's block, and the projections.
pub(crate) struct QcBlock {
    pub(crate) block: crate::qwen_image::Block,
    pub(crate) before: Option<GpuLin>,
    pub(crate) after: GpuLin,
}

pub struct QControl {
    pub info: ControlInfo,
    pub(crate) dim: usize,
    /// `[dim][132]`: the 129 channels' column count padded to a multiple of four with zeros.
    pub(crate) embed: Dense,
    pub(crate) blocks: Vec<QcBlock>,
}

/// A control for one Qwen-Image step: the control latent as tokens `[height * width][129]`, laid
/// over the target picture's rows.
pub struct QRun<'a> {
    pub model: &'a QControl,
    pub tokens: &'a [f32],
    pub strength: f32,
}

/// A control file of either family.
pub enum Control {
    Z(ZControl),
    Qwen(QControl),
    Flux(crate::flux1::Flux1Control),
    QwenV1(crate::qwen_image_v1::QwenImage1Control),
    Sd3(crate::sd3::Sd3Control),
    Hydit(crate::hydit::HunyuanControl),
}

impl Control {
    pub fn info(&self) -> &ControlInfo {
        match self {
            Control::Z(c) => &c.info,
            Control::Qwen(c) => &c.info,
            Control::Flux(c) => c.info(),
            Control::QwenV1(c) => c.info(),
            Control::Sd3(c) => c.info(),
            Control::Hydit(c) => c.info(),
        }
    }
}

impl LtxGpu<'_> {
    /// The control file `info` names, on the device.
    pub fn load_control(&self, info: &ControlInfo) -> Result<Control> {
        let mut g = Gguf::open_safetensors(&info.path, "")?;
        let control = match info.family {
            Family::ZImage => Control::Z(self.load_z_control(&mut g, info)?),
            Family::QwenImage21 => Control::Qwen(self.load_qwen_control(&mut g, info)?),
            Family::Flux1 => Control::Flux(self.load_flux1_control_with(info)?),
            Family::QwenImage => Control::QwenV1(self.load_qwen_image_v1_control_with(info)?),
            Family::Sd3 => Control::Sd3(self.load_sd3_control_with(info)?),
            Family::HunyuanDit => Control::Hydit(self.load_hydit_control_with(info)?),
        };
        self.sync()?;
        Ok(control)
    }

    fn z_control_block(&self, g: &mut Gguf, p: &str, before: bool, after: bool) -> Result<ZcBlock> {
        let norm = |g: &mut Gguf, n: &str| -> Result<CuBuf> { self.f32(&g.read_f32(&format!("{p}.{n}.weight"))?) };
        // the file keeps query, key and value apart; the model's blocks hold them joined
        let qkv = Lin::load(self.gpu, g, &["to_q", "to_k", "to_v"].map(|n| format!("{p}.attention.{n}.weight")))?;
        let out = self.lin(g, &format!("{p}.attention.to_out.0"))?;
        let out_k = out.w.k;
        let block = ZBlock {
            qkv: GpuLin { w: qkv, bias: None, lora: vec![] },
            out,
            q_norm: norm(g, "attention.norm_q")?,
            k_norm: norm(g, "attention.norm_k")?,
            w1: self.lin(g, &format!("{p}.feed_forward.w1"))?,
            w2: self.lin(g, &format!("{p}.feed_forward.w2"))?,
            w3: self.lin(g, &format!("{p}.feed_forward.w3"))?,
            attention_norm1: norm(g, "attention_norm1")?,
            attention_norm2: norm(g, "attention_norm2")?,
            ffn_norm1: norm(g, "ffn_norm1")?,
            ffn_norm2: norm(g, "ffn_norm2")?,
            modulation: Some(self.lin(g, &format!("{p}.adaLN_modulation.0"))?),
            // Z-Image's controls: heads of 128, one key/value head to a query head
            head: 128,
            kv_heads: out_k / 128,
        };
        Ok(ZcBlock {
            block,
            before: before.then(|| self.lin(g, &format!("{p}.before_proj"))).transpose()?,
            after: after.then(|| self.lin(g, &format!("{p}.after_proj"))).transpose()?,
        })
    }

    fn load_z_control(&self, g: &mut Gguf, info: &ControlInfo) -> Result<ZControl> {
        let l = HostLin::load(g, "control_all_x_embedder.2-1")?;
        ensure!(l.k == info.channels * Z_PATCH * Z_PATCH && l.k % 4 == 0 && l.n % 4 == 0, "the control embedding is {}x{}", l.n, l.k);
        let bias = l.bias.clone().unwrap_or_else(|| vec![0.0; l.n]);
        let embed = Dense { w: self.f32(&l.w)?, bias: self.f32(&bias)?, n: l.n, k: l.k, lora: vec![] };
        let layers = (0..info.blocks).map(|i| self.z_control_block(g, &format!("control_layers.{i}"), i == 0, true).with_context(|| format!("loading control_layers.{i}"))).collect::<Result<_>>()?;
        let refiner = (0..info.refiner)
            .map(|i| self.z_control_block(g, &format!("control_noise_refiner.{i}"), info.refiner_control && i == 0, info.refiner_control).with_context(|| format!("loading control_noise_refiner.{i}")))
            .collect::<Result<_>>()?;
        Ok(ZControl { info: info.clone(), dim: info.dim, embed, refiner, layers })
    }

    fn load_qwen_control(&self, g: &mut Gguf, info: &ControlInfo) -> Result<QControl> {
        let l = HostLin::load(g, "control_img_in")?;
        ensure!(l.k == QWEN_CHANNELS && l.n % 4 == 0, "the control input is {}x{}", l.n, l.k);
        let padded = QWEN_CHANNELS.next_multiple_of(4);
        let mut w = vec![0.0f32; l.n * padded];
        for (row, from) in w.chunks_mut(padded).zip(l.w.chunks(l.k)) {
            row[..l.k].copy_from_slice(from);
        }
        let bias = l.bias.clone().unwrap_or_else(|| vec![0.0; l.n]);
        let embed = Dense { w: self.f32(&w)?, bias: self.f32(&bias)?, n: l.n, k: padded, lora: vec![] };
        let config = ojas_diffusion::qwen_image::Config { dim: info.dim, heads: info.dim / ojas_diffusion::qwen_image::HEAD, layers: info.blocks, channels: QWEN_CHANNELS, text: 0, hidden: info.hidden };
        let blocks = (0..info.blocks)
            .map(|i| {
                let p = format!("control_blocks.{i}");
                let block = self.qwen_block_named(g, &p, &config, !info.fused)?;
                Ok(QcBlock { block, before: (i == 0).then(|| self.lin(g, &format!("{p}.before_proj"))).transpose()?, after: self.lin(g, &format!("{p}.after_proj"))? })
            })
            .collect::<Result<_>>()
            .context("loading control_blocks")?;
        Ok(QControl { info: info.clone(), dim: info.dim, embed, blocks })
    }

    /// `x[at_row..at_row + rows] += y * strength`, `y` and `x` being rows of `d` numbers.
    pub(crate) fn add_scaled(&self, x: &CuBuf, at_row: usize, y: &CuBuf, rows: usize, d: usize, strength: f32) -> Result<()> {
        let gate = self.f32(&vec![strength; d])?;
        let total = rows * d;
        self.k("dit_addcmul", &[(x, (at_row * d * 4) as u64), (y, 0), (&gate, 0)], &[d as u32, rows as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// One Z-Image control block on its stream, in place; the stream's output projected, which
    /// the main stream takes. `entered` is the main stream as it entered the controlled blocks,
    /// which the first block adds to its stream after `before_proj`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn z_control_block_step(&self, cb: &ZcBlock, stream: &mut CuBuf, entered: &CuBuf, rows: usize, pe: &(CuBuf, CuBuf), t: &CuBuf, dim: usize) -> Result<CuBuf> {
        if let Some(before) = &cb.before {
            let y = self.alloc(rows * dim)?;
            self.mm(stream, before, &y, rows)?;
            self.add_scaled(&y, 0, entered, rows, dim, 1.0)?;
            *stream = y;
        }
        self.z_forward(&cb.block, stream, rows, pe, t)?;
        let after = cb.after.as_ref().context("a control block with no after_proj adds nothing")?;
        let skip = self.alloc(rows * dim)?;
        self.mm(stream, after, &skip, rows)?;
        Ok(skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::control::z_patchify;
    use ojas_diffusion::qwen_image::{self as qhost, Picture, Step};
    use ojas_diffusion::rel_l2;
    use ojas_formats::safetensors::SafeTensors;

    /// What the reference script writes: `python scripts/control_reference.py <pipeline> <dir>`.
    fn folder() -> Option<String> {
        std::env::var("OJAS_CONTROL_REF").ok()
    }

    const BAR: f64 = 2e-2;

    /// Z-Image: the reference pipeline's own control patch against ours, for the three kinds of file, two
    /// sizes (one whose tokens do not fill a multiple of 32), both strengths, and none.
    /// `cargo test -p ojas-cuda --release -- --ignored z_image_control --nocapture`
    #[test]
    #[ignore = "needs a CUDA device and OJAS_CONTROL_REF"]
    fn z_image_control_matches_comfyui() {
        let Some(dir) = folder() else { return };
        let dir = format!("{dir}/zimage");
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let model = ltx.load_zimage(&mut Gguf::open_safetensors(&format!("{dir}/model.safetensors"), "").unwrap()).unwrap();
        let st = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for kind in ["first", "big", "lite"] {
            let info = ControlInfo::read(&format!("{dir}/control_{kind}.safetensors")).unwrap();
            let control = ltx.load_control(&info).unwrap();
            let Control::Z(control) = control else { panic!("not a Z-Image control") };
            for case in 0..2 {
                let get = |n: &str| st.f32(&format!("{kind}.{case}.{n}")).unwrap();
                let size = st.shape(&format!("{kind}.{case}.latent")).unwrap().to_vec();
                let (h, w) = (size[1], size[2]);
                let (latent, context, sigma) = (get("latent"), get("context"), get("sigma")[0]);
                let tokens = z_patchify(&get("control"), info.channels, h, w);
                let run = |strength: f32| ltx.zimage_step_with(&model, &latent, h, w, sigma, &context, &[ZRun { model: &control, tokens: &tokens, strength }]).unwrap();
                let plain = ltx.zimage_step(&model, &latent, h, w, sigma, &context).unwrap();
                let base = rel_l2(&plain, &get("base"));
                assert!(base < BAR, "{kind} {case}: no control {base}");
                assert_eq!(run(0.0), plain, "{kind} {case}: a strength of zero changes the step");
                let moved = rel_l2(&run(1.0), &plain);
                for (strength, key) in [(1.0, "s1.0"), (0.6, "s0.6")] {
                    let error = rel_l2(&run(strength), &get(key));
                    eprintln!("z-image {kind} {case} ({h}x{w}) strength {strength}: rel-L2 {error:.5} against the reference pipeline (no control {base:.5}; control moves the step by {moved:.2})");
                    assert!(error < BAR, "{kind} {case} {strength}: {error}");
                }
            }
        }
    }

    /// Qwen-Image 2.1, the same with the feed-forward split and fused, with and without
    /// reference pictures in the sequence.
    /// `cargo test -p ojas-cuda --release -- --ignored qwen_image_control --nocapture`
    #[test]
    #[ignore = "needs a CUDA device and OJAS_CONTROL_REF"]
    fn qwen_image_control_matches_comfyui() {
        let Some(dir) = folder() else { return };
        let dir = format!("{dir}/qwen");
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let model = ltx.load_qwen_image(&mut Gguf::open_safetensors(&format!("{dir}/model.safetensors"), "").unwrap()).unwrap();
        let st = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for kind in ["split", "fused"] {
            let info = ControlInfo::read(&format!("{dir}/control_{kind}.safetensors")).unwrap();
            assert_eq!(info.fused, kind == "fused");
            let Control::Qwen(control) = ltx.load_control(&info).unwrap() else { panic!("not a Qwen-Image control") };
            for case in ["t2i", "edit"] {
                let name = |n: &str| format!("{kind}.{case}.{n}");
                let get = |n: &str| st.f32(&name(n)).unwrap();
                let picture = |n: &str| {
                    let s = st.shape(&name(n)).unwrap();
                    (get(n), s[1], s[2])
                };
                let (x, h, w) = picture("x");
                let refs: Vec<_> = (0..).map(|i| format!("ref{i}")).take_while(|n| st.shape(&name(n)).is_ok()).map(|n| picture(&n)).collect();
                let references: Vec<Picture> = refs.iter().map(|(l, h, w)| Picture { latent: l, height: *h, width: *w }).collect();
                let slots: Vec<usize> = if references.is_empty() { vec![] } else { get("slots").iter().map(|&v| v as usize).collect() };
                let context = get("context");
                let step = Step { target: Picture { latent: &x, height: h, width: w }, sigma: get("sigma")[0], context: &context, references: &references, slots: &slots };
                let tokens = qhost::tokens(&get("control"), 129);
                let run = |strength: f32| ltx.qwen_image_step_with(&model, &step, &[QRun { model: &control, tokens: &tokens, strength }]).unwrap();
                let plain = ltx.qwen_image_step(&model, &step).unwrap();
                let base = rel_l2(&plain, &get("base"));
                assert!(base < BAR, "{kind} {case}: no control {base}");
                assert_eq!(run(0.0), plain, "{kind} {case}: a strength of zero changes the step");
                let moved = rel_l2(&run(1.0), &plain);
                for (strength, key) in [(1.0, "s1.0"), (0.6, "s0.6")] {
                    let error = rel_l2(&run(strength), &get(key));
                    eprintln!("qwen-image {kind} {case} strength {strength}: rel-L2 {error:.5} against the reference pipeline (no control {base:.5}; control moves the step by {moved:.2})");
                    assert!(error < BAR, "{kind} {case} {strength}: {error}");
                }
            }
        }
    }
}
