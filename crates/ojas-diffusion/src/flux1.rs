//! The FLUX.1 transformer (dev and schnell) and the CPU reference of one denoising step. The
//! device pass is `ojas_cuda::flux1`; the reference implementation and `flux/layers.py` are the
//! reference for both.
//!
//! What differs from FLUX.2 (`crate::flux2`): every block has its own modulation, the
//! feed-forward is a plain tanh-GELU, every linear has a bias, a latent is cut into 2x2
//! patches, the rotary axes are `[16, 56, 56]` over (0, row, column), and the noise level is
//! joined by the caption's pooled CLIP vector and, in dev, the guidance scale.
//!
//! Weights are read from the safetensors file by name: BF16, F16, F32, or `F8_E4M3` (one scale
//! a tensor if the file has `<layer>.scale_weight`, none if not).

use anyhow::{ensure, Context, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};
use ojas_formats::safetensors::SafeIndex;

use crate::ltx::embed::timestep_embedding;
use crate::mmdit::{add_gated, apply_rope, attention, grid_positions, layer_norm_mod, rms_norm, rope, silu, threads, Reference};
use crate::wan;

/// Width of an embedded noise level or guidance scale.
pub const TIME: usize = 256;
pub const QK_EPS: f32 = f32::EPSILON;
pub const NORM_EPS: f32 = 1e-6;
pub const THETA: f64 = 10000.0;
pub const AXES: [usize; 3] = [16, 56, 56];
/// A token is a 2x2 patch of latent pixels.
pub const PATCH: usize = 2;

/// The model's shape, read from its weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub head: usize,
    pub mlp: usize,
    /// Width of a caption row (T5-XXL's states).
    pub context: usize,
    /// Width of the pooled CLIP vector.
    pub pooled: usize,
    /// Latent channels in (a fill model takes the masked picture and the mask beside the latent).
    pub channels: usize,
    /// Latent channels out.
    pub out_channels: usize,
    pub double: usize,
    pub single: usize,
    /// Dev takes a guidance scale; schnell has no embedder for one.
    pub guidance: bool,
}

/// What the names of the file begin with.
pub fn prefix_of(ix: &SafeIndex) -> &'static str {
    ["model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.names().any(|n| n.starts_with(p))).unwrap_or("")
}

impl Config {
    pub fn read(ix: &SafeIndex) -> Result<Config> {
        let p = prefix_of(ix);
        let shape = |n: &str| -> Result<Vec<usize>> { Ok(ix.shape(&format!("{p}{n}.weight"))?.to_vec()) };
        let img_in = shape("img_in").context("not a FLUX.1 transformer")?;
        ensure!(img_in.len() == 2 && img_in[1] % (PATCH * PATCH) == 0, "img_in is {img_in:?}");
        let hidden = img_in[0];
        let head = ix.shape(&format!("{p}single_blocks.0.norm.query_norm.scale")).context("not a FLUX.1 transformer: no qk norm in single block 0")?[0];
        ensure!(head == AXES.iter().sum::<usize>() && hidden % head == 0, "heads of {head}: FLUX.1 has heads of {}", AXES.iter().sum::<usize>());
        let count = |stem: &str, of: &str| (0..).take_while(|i| ix.contains(&format!("{p}{stem}.{i}.{of}"))).count();
        let (double, single) = (count("double_blocks", "img_attn.qkv.weight"), count("single_blocks", "linear1.weight"));
        ensure!(double > 0 && single > 0, "{double} double and {single} single blocks");
        let mlp = shape("double_blocks.0.img_mlp.0")?[0];
        ensure!(shape("single_blocks.0.linear1")?[0] == 3 * hidden + mlp, "single_blocks.0.linear1 does not hold q, k, v and the feed-forward");
        Ok(Config {
            hidden,
            heads: hidden / head,
            head,
            mlp,
            context: shape("txt_in")?[1],
            pooled: shape("vector_in.in_layer")?[1],
            channels: img_in[1] / (PATCH * PATCH),
            out_channels: shape("final_layer.linear").map_or(img_in[1] / (PATCH * PATCH), |s| s[0] / (PATCH * PATCH)),
            double,
            single,
            guidance: ix.contains(&format!("{p}guidance_in.in_layer.weight")),
        })
    }

    pub fn rope(&self, positions: &[[u32; 3]]) -> (Vec<f32>, Vec<f32>) {
        rope(positions, &AXES, THETA)
    }
}

/// A tensor as f32: an fp8 weight times its scale.
pub fn read(ix: &SafeIndex, name: &str) -> Result<Vec<f32>> {
    if ix.dtype(name)? == "F8_E4M3" {
        if name.ends_with(".weight") {
            return wan::read(ix, name);
        }
        return Ok(ix.read_raw(name)?.into_iter().map(wan::e4m3).collect());
    }
    ix.read_f32(name)
}

/// The caption's positions: all zero.
pub fn text_positions(tokens: usize) -> Vec<[u32; 3]> {
    vec![[0; 3]; tokens]
}

/// The picture's positions in patches, row by row: (0, row, column).
pub fn picture_positions(rows: usize, cols: usize) -> Vec<[u32; 3]> {
    (0..rows * cols).map(|i| [0, (i / cols) as u32, (i % cols) as u32]).collect()
}

/// The places of a reference picture's tokens as the reference pipeline's FLUX network gives them: `at` is
/// (picture index, row, column) with the offsets in latent pixels, rounded to patches.
pub fn reference_positions(r: &Reference) -> Vec<[u32; 3]> {
    let half = (PATCH / 2) as u32;
    let at = [r.at[0], (r.at[1] + half) / PATCH as u32, (r.at[2] + half) / PATCH as u32];
    grid_positions(r.height / PATCH, r.width / PATCH, at).collect()
}

/// A latent `[channels][height][width]` as `[height / 2 * width / 2][channels * 4]`, a token
/// being a 2x2 patch laid out channel, row, column.
pub fn patches(latent: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (rows, cols) = (height / PATCH, width / PATCH);
    let mut out = Vec::with_capacity(latent.len());
    for t in 0..rows * cols {
        let (r, c) = (t / cols, t % cols);
        for ch in 0..channels {
            for (py, px) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                out.push(latent[(ch * height + r * PATCH + py) * width + c * PATCH + px]);
            }
        }
    }
    out
}

/// The inverse of [`patches`].
pub fn unpatch(tokens: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let (cols, w) = (width / PATCH, channels * PATCH * PATCH);
    let mut out = vec![0.0; channels * height * width];
    for (t, row) in tokens.chunks_exact(w).enumerate() {
        let (r, c) = (t / cols, t % cols);
        for ch in 0..channels {
            for (i, (py, px)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().enumerate() {
                out[(ch * height + r * PATCH + py) * width + c * PATCH + px] = row[ch * 4 + i];
            }
        }
    }
    out
}

pub struct Lin {
    w: Vec<f32>,
    bias: Vec<f32>,
    k: usize,
    n: usize,
}

impl Lin {
    pub(crate) fn load(ix: &SafeIndex, p: &str, stem: &str) -> Result<Lin> {
        let name = format!("{p}{stem}.weight");
        let &[n, k] = ix.shape(&name)? else { anyhow::bail!("{name} is not a matrix") };
        let bias = read(ix, &format!("{p}{stem}.bias"))?;
        ensure!(bias.len() == n, "{stem}.bias holds {} values for {n} rows", bias.len());
        Ok(Lin { w: read(ix, &name)?, bias, k, n })
    }

    pub(crate) fn apply(&self, x: &[f32]) -> Vec<f32> {
        let m = x.len() / self.k;
        let mut out = vec![0.0; m * self.n];
        gemm_nt(x, &self.w, Some(&self.bias), m, self.k, self.n, Act::None, threads(), &mut out);
        out
    }
}

struct Stream {
    modulation: Lin,
    qkv: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    proj: Lin,
    up: Lin,
    down: Lin,
}

struct Single {
    modulation: Lin,
    linear1: Lin,
    linear2: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// A ControlNet's outputs, already scaled by its strength: a block's picture-token addend (`[tokens][hidden]`) after each
/// double block (`input`) and after each single block (`output`); the lists may be shorter than the blocks.
#[derive(Debug, Default, Clone)]
pub struct Controls {
    pub input: Vec<Vec<f32>>,
    pub output: Vec<Vec<f32>>,
}

/// What a ControlNet reads out of the trunk: the picture tokens after each double block and each single block.
#[derive(Default)]
pub struct Taps {
    pub double: Vec<Vec<f32>>,
    pub single: Vec<Vec<f32>>,
}

pub struct Model {
    pub config: Config,
    img_in: Lin,
    txt_in: Lin,
    time: [Lin; 2],
    guidance: Option<[Lin; 2]>,
    vector: [Lin; 2],
    double: Vec<[Stream; 2]>,
    single: Vec<Single>,
    last: Option<[Lin; 2]>,
}

/// `[rows][from .. from + count]` of rows `width` wide.
pub(crate) fn columns(x: &[f32], width: usize, from: usize, count: usize) -> Vec<f32> {
    x.chunks_exact(width).flat_map(|r| r[from..from + count].iter().copied()).collect()
}

pub(crate) fn gelu_tanh(x: &mut [f32]) {
    for v in x {
        *v = 0.5 * *v * (1.0 + (0.797_884_56 * (*v + 0.044715 * *v * *v * *v)).tanh());
    }
}

impl Model {
    pub fn load(ix: &SafeIndex) -> Result<Model> {
        let c = Config::read(ix)?;
        let p = prefix_of(ix);
        let lin = |stem: &str| Lin::load(ix, p, stem);
        let norm = |stem: &str| read(ix, &format!("{p}{stem}"));
        let stream = |i: usize, s: &str| -> Result<Stream> {
            let b = format!("double_blocks.{i}");
            Ok(Stream {
                modulation: lin(&format!("{b}.{s}_mod.lin"))?,
                qkv: lin(&format!("{b}.{s}_attn.qkv"))?,
                q_norm: norm(&format!("{b}.{s}_attn.norm.query_norm.scale"))?,
                k_norm: norm(&format!("{b}.{s}_attn.norm.key_norm.scale"))?,
                proj: lin(&format!("{b}.{s}_attn.proj"))?,
                up: lin(&format!("{b}.{s}_mlp.0"))?,
                down: lin(&format!("{b}.{s}_mlp.2"))?,
            })
        };
        Ok(Model {
            config: c,
            img_in: lin("img_in")?,
            txt_in: lin("txt_in")?,
            time: [lin("time_in.in_layer")?, lin("time_in.out_layer")?],
            guidance: if c.guidance { Some([lin("guidance_in.in_layer")?, lin("guidance_in.out_layer")?]) } else { None },
            vector: [lin("vector_in.in_layer")?, lin("vector_in.out_layer")?],
            double: (0..c.double).map(|i| Ok([stream(i, "img")?, stream(i, "txt")?])).collect::<Result<_>>()?,
            single: (0..c.single)
                .map(|i| {
                    let b = format!("single_blocks.{i}");
                    Ok(Single {
                        modulation: lin(&format!("{b}.modulation.lin"))?,
                        linear1: lin(&format!("{b}.linear1"))?,
                        linear2: lin(&format!("{b}.linear2"))?,
                        q_norm: norm(&format!("{b}.norm.query_norm.scale"))?,
                        k_norm: norm(&format!("{b}.norm.key_norm.scale"))?,
                    })
                })
                .collect::<Result<_>>()?,
            // a ControlNet (`ControlNetFlux`) has no final layer
            last: if ix.contains(&format!("{p}final_layer.linear.weight")) { Some([lin("final_layer.adaLN_modulation.1")?, lin("final_layer.linear")?]) } else { None },
        })
    }

    /// `silu(vec)` for a noise level, the pooled caption vector and, in dev, a guidance scale:
    /// what every modulation is made from.
    pub fn condition(&self, sigma: f32, guidance: Option<f32>, pooled: &[f32]) -> Result<Vec<f32>> {
        ensure!(pooled.len() == self.config.pooled, "a pooled vector of {} values, {} wanted", pooled.len(), self.config.pooled);
        let mlp = |l: &[Lin; 2], x: &[f32]| {
            let mut h = l[0].apply(x);
            silu(&mut h);
            l[1].apply(&h)
        };
        let mut vec = mlp(&self.time, &timestep_embedding(sigma * 1000.0, TIME));
        match (&self.guidance, guidance) {
            (Some(l), Some(g)) => vec.iter_mut().zip(mlp(l, &timestep_embedding(g * 1000.0, TIME))).for_each(|(v, g)| *v += g),
            (Some(_), None) => anyhow::bail!("this is a guidance-distilled model (dev): it needs a guidance scale"),
            // schnell was not trained with one; the reference pipeline ignores it as well
            (None, _) => {}
        }
        vec.iter_mut().zip(mlp(&self.vector, pooled)).for_each(|(v, p)| *v += p);
        silu(&mut vec);
        Ok(vec)
    }

    /// The double and single blocks over the text rows `txt` and picture rows `img`, with a ControlNet's outputs added and,
    /// for a ControlNet, the picture rows after each block taken. Returns the joint rows, text first.
    fn trunk(&self, mut img: Vec<f32>, mut txt: Vec<f32>, vec: &[f32], pe: &(Vec<f32>, Vec<f32>), controls: &Controls, mut taps: Option<&mut Taps>) -> Vec<f32> {
        let (c, d, m, head) = (&self.config, self.config.hidden, self.config.mlp, self.config.head);
        let words = txt.len() / d;
        for (i, block) in self.double.iter().enumerate() {
            // shift, scale, gate of the attention, then of the feed-forward
            let mods = [block[0].modulation.apply(vec), block[1].modulation.apply(vec)];
            let part = |s: usize, i: usize| mods[s][i * d..(i + 1) * d].to_vec();
            let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
            // text rows go first in the joint attention
            for (s, x) in [(1, &txt), (0, &img)] {
                let st = &block[s];
                let qkv = st.qkv.apply(&layer_norm_mod(x, &part(s, 1), &part(s, 0), NORM_EPS));
                let mut sq = columns(&qkv, 3 * d, 0, d);
                let mut sk = columns(&qkv, 3 * d, d, d);
                rms_norm(&mut sq, &st.q_norm, QK_EPS);
                rms_norm(&mut sk, &st.k_norm, QK_EPS);
                q.extend(sq);
                k.extend(sk);
                v.extend(columns(&qkv, 3 * d, 2 * d, d));
            }
            apply_rope(&mut q, pe, c.heads, head);
            apply_rope(&mut k, pe, c.heads, head);
            let out = attention(&q, &k, &v, c.heads, c.heads, head, 0);
            let (txt_out, img_out) = out.split_at(words * d);
            for (s, x, out) in [(0, &mut img, img_out), (1, &mut txt, txt_out)] {
                let st = &block[s];
                add_gated(x, &st.proj.apply(out), &part(s, 2));
                let mut up = st.up.apply(&layer_norm_mod(x, &part(s, 4), &part(s, 3), NORM_EPS));
                gelu_tanh(&mut up);
                add_gated(x, &st.down.apply(&up), &part(s, 5));
            }
            if let Some(add) = controls.input.get(i) {
                img.iter_mut().zip(add).for_each(|(a, b)| *a += b);
            }
            if let Some(t) = taps.as_deref_mut() {
                t.double.push(img.clone());
            }
        }

        let mut x = [txt, img].concat();
        for (i, block) in self.single.iter().enumerate() {
            let modulation = block.modulation.apply(vec);
            let (shift, rest) = modulation.split_at(d);
            let (scale, gate) = rest.split_at(d);
            let y = block.linear1.apply(&layer_norm_mod(&x, scale, shift, NORM_EPS));
            let w = 3 * d + m;
            let (mut q, mut k, v) = (columns(&y, w, 0, d), columns(&y, w, d, d), columns(&y, w, 2 * d, d));
            rms_norm(&mut q, &block.q_norm, QK_EPS);
            rms_norm(&mut k, &block.k_norm, QK_EPS);
            apply_rope(&mut q, pe, c.heads, head);
            apply_rope(&mut k, pe, c.heads, head);
            let out = attention(&q, &k, &v, c.heads, c.heads, head, 0);
            let mut ff = columns(&y, w, 3 * d, m);
            gelu_tanh(&mut ff);
            let joined: Vec<f32> = out.chunks_exact(d).zip(ff.chunks_exact(m)).flat_map(|(a, f)| a.iter().chain(f).copied()).collect();
            add_gated(&mut x, &block.linear2.apply(&joined), gate);
            if let Some(add) = controls.output.get(i) {
                x[words * d..].iter_mut().zip(add).for_each(|(a, b)| *a += b);
            }
            if let Some(t) = taps.as_deref_mut() {
                t.single.push(x[words * d..].to_vec());
            }
        }
        x

    }

    /// The velocity of `latent_in` (`[channels][height][width]`, sides even) at noise level
    /// `sigma`, for the caption's states `[tokens][context]` and pooled vector.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, latent_in: &[f32], height: usize, width: usize, sigma: f32, guidance: Option<f32>, pooled: &[f32], context: &[f32]) -> Result<Vec<f32>> {
        self.step_beside(latent_in, height, width, sigma, guidance, pooled, context, &[])
    }

    /// [`Self::step`] with reference pictures (FLUX.1 Kontext): their tokens follow the picture's in
    /// the joint sequence, under their own places, and give nothing back.
    #[allow(clippy::too_many_arguments)]
    pub fn step_beside(&self, latent_in: &[f32], height: usize, width: usize, sigma: f32, guidance: Option<f32>, pooled: &[f32], context: &[f32], references: &[Reference]) -> Result<Vec<f32>> {
        self.step_controlled(latent_in, height, width, sigma, guidance, pooled, context, references, &Controls::default())
    }

    /// [`Self::step_beside`] with a ControlNet's outputs (scaled by its strength) added after the blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn step_controlled(&self, latent_in: &[f32], height: usize, width: usize, sigma: f32, guidance: Option<f32>, pooled: &[f32], context: &[f32], references: &[Reference], controls: &Controls) -> Result<Vec<f32>> {
        let c = &self.config;
        for r in references {
            ensure!(r.height % PATCH == 0 && r.width % PATCH == 0 && r.latent.len() == c.out_channels * r.height * r.width && !r.latent.is_empty(), "a reference of {} values is not {}x{}x{}", r.latent.len(), c.out_channels, r.height, r.width);
        }
        ensure!(height % PATCH == 0 && width % PATCH == 0, "a latent of {height}x{width}: the sides must be even");
        ensure!(latent_in.len() == c.channels * height * width && !latent_in.is_empty(), "a latent of {} values is not {}x{height}x{width}", latent_in.len(), c.channels);
        ensure!(!context.is_empty() && context.len() % c.context == 0, "the caption is not {} wide", c.context);
        let (d, m, head) = (c.hidden, c.mlp, c.head);
        let words = context.len() / c.context;
        let vec = self.condition(sigma, guidance, pooled)?;

        let images = height / PATCH * (width / PATCH);
        let mut tokens = patches(latent_in, c.channels, height, width);
        let mut positions = [text_positions(words), picture_positions(height / PATCH, width / PATCH)].concat();
        for r in references {
            // a reference is a picture of the latent's own channels, whatever else a fill model takes in
            ensure!(c.channels == c.out_channels, "reference pictures with a model that takes {} channels in and {} out", c.channels, c.out_channels);
            tokens.extend(patches(r.latent, c.channels, r.height, r.width));
            positions.extend(reference_positions(r));
        }
        let mut img = self.img_in.apply(&tokens);
        let mut txt = self.txt_in.apply(context);
        let pe = c.rope(&positions);

        let x = self.trunk(img, txt, &vec, &pe, controls, None);
        let [final_mod, final_linear] = self.last.as_ref().context("this is a ControlNet: it has no final layer")?;
        let last = final_mod.apply(&vec);
        let (shift, scale) = last.split_at(d);
        let out = final_linear.apply(&layer_norm_mod(&x[words * d..(words + images) * d], scale, shift, NORM_EPS));
        Ok(unpatch(&out, c.out_channels, height, width))
    }
}

/// The reference implementation with a latent hint (the union ControlNets, InstantX's, Shakker's): the model's own double and single
/// blocks over the picture plus the hint's tokens, one linear after each block. Its outputs go to a FLUX.1 model's [`Controls`].
pub struct ControlNet {
    pub model: Model,
    blocks: Vec<Lin>,
    singles: Vec<Lin>,
    modes: Option<(Vec<f32>, usize)>,
    pos_embed: Lin,
    /// XLabs' `input_hint_block`; absent when the hint is already a latent.
    hint_block: Option<HintBlock>,
}

/// XLabs' `input_hint_block`: a picture hint through eight convolutions (three of them halve the size) to a latent-sized hint.
pub struct HintBlock(Vec<(Vec<f32>, Vec<f32>, usize, usize)>);

impl HintBlock {
    /// The file's `input_hint_block`, if it has one.
    pub fn load(ix: &SafeIndex) -> Result<Option<HintBlock>> {
        let p = prefix_of(ix);
        if !ix.contains(&format!("{p}input_hint_block.0.weight")) {
            return Ok(None);
        }
        Ok(Some(HintBlock((0..8).map(|i| {
            let name = format!("{p}input_hint_block.{}", 2 * i);
            let s = ix.shape(&format!("{name}.weight"))?.to_vec();
            ensure!(s.len() == 4 && s[2] == 3, "{name} is {s:?}");
            Ok((read(ix, &format!("{name}.weight"))?, read(ix, &format!("{name}.bias"))?, s[1], s[0]))
        }).collect::<Result<Vec<_>>>()?)))
    }

    /// A picture hint `[3][8 * height][8 * width]` in `[0, 1]` as a latent hint `[16][height][width]`.
    pub fn apply(&self, picture: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        use ojas_cpu::cpu_cnn::{conv2d, Act, ConvShape};
        ensure!(picture.len() == 3 * 8 * height * 8 * width, "a hint of {} values is not 3x{}x{}", picture.len(), 8 * height, 8 * width);
        let mut x: Vec<f32> = picture.iter().map(|v| v * 2.0 - 1.0).collect();
        let (mut h, mut w) = (8 * height, 8 * width);
        for (i, (wt, b, cin, cout)) in self.0.iter().enumerate() {
            let stride = if matches!(i, 2 | 4 | 6) { 2 } else { 1 };
            let s = ConvShape { n: 1, cin: *cin, h, w, cout: *cout, kh: 3, kw: 3, group: 1, stride: [stride; 2], pads: [1; 4], dilation: [1; 2] };
            let (oh, ow) = s.out_hw();
            let mut y = vec![0.0; cout * oh * ow];
            conv2d(&x, wt, Some(b), &s, if i + 1 < self.0.len() { Act::Silu } else { Act::None }, threads(), &mut y);
            (x, h, w) = (y, oh, ow);
        }
        Ok(x)
    }
}

/// The main model's block counts a ControlNet's outputs are spread over (FLUX.1 dev and schnell).
pub const MAIN_DOUBLE: usize = 19;
pub const MAIN_SINGLE: usize = 38;

impl ControlNet {
    pub fn load(ix: &SafeIndex) -> Result<ControlNet> {
        let p = prefix_of(ix);
        ensure!(ix.contains(&format!("{p}pos_embed_input.weight")), "not a FLUX.1 ControlNet: no pos_embed_input");
        ensure!(!ix.contains(&format!("{p}input_cond_block.encoder.0.weight")), "Mistoline's condition block is not read");
        let hint_block = HintBlock::load(ix)?;
        let model = Model::load(ix)?;
        let c = model.config;
        let blocks = (0..c.double).map(|i| Lin::load(ix, p, &format!("controlnet_blocks.{i}"))).collect::<Result<Vec<_>>>()?;
        let singles = (0..c.single).map(|i| Lin::load(ix, p, &format!("controlnet_single_blocks.{i}"))).collect::<Result<Vec<_>>>()?;
        let mode_name = format!("{p}controlnet_mode_embedder.weight");
        let modes = if ix.contains(&mode_name) { let n = ix.shape(&mode_name)?[0]; Some((read(ix, &mode_name)?, n)) } else { None };
        Ok(ControlNet { model, blocks, singles, modes, pos_embed: Lin::load(ix, p, "pos_embed_input")?, hint_block })
    }

    /// Latent channels of the hint (17 when the mask rides along; 16 for a picture hint's convolutions).
    pub fn hint_channels(&self) -> usize {
        self.pos_embed.k / (PATCH * PATCH)
    }

    /// Whether the hint is a picture (XLabs' ControlNets: `[3][8 * height][8 * width]` in `[0, 1]`) and not a latent.
    pub fn takes_picture(&self) -> bool {
        self.hint_block.is_some()
    }

    /// A picture hint through `input_hint_block`: `[16][height][width]` for a latent of that size.
    pub fn hint_latent(&self, picture: &[f32], height: usize, width: usize) -> Result<Vec<f32>> {
        self.hint_block.as_ref().context("a latent-hint ControlNet")?.apply(picture, height, width)
    }

    /// The addends for the main model's blocks, before a strength: each of the network's outputs repeated to cover the 19 double and
    /// 38 single blocks. `control_type` is the union mode (none, or one).
    #[allow(clippy::too_many_arguments)]
    pub fn outputs(&self, latent: &[f32], height: usize, width: usize, hint: &[f32], sigma: f32, guidance: Option<f32>, pooled: &[f32], context: &[f32], control_type: &[usize]) -> Result<Controls> {
        let m = &self.model;
        let c = &m.config;
        let d = c.hidden;
        ensure!(height % PATCH == 0 && width % PATCH == 0 && latent.len() == c.channels * height * width, "a latent of {} values is not {}x{height}x{width}", latent.len(), c.channels);
        let hc = self.hint_channels();
        let converted;
        let hint = if self.takes_picture() {
            converted = self.hint_latent(hint, height, width)?;
            &converted[..]
        } else {
            hint
        };
        ensure!(hint.len() == hc * height * width, "a hint of {} values is not {hc}x{height}x{width}", hint.len());
        ensure!(!context.is_empty() && context.len() % c.context == 0, "the caption is not {} wide", c.context);
        ensure!(control_type.len() <= 1, "a union mode list of {} (the reference pipeline gives the text positions one extra row)", control_type.len());
        let vec = m.condition(sigma, guidance, pooled)?;
        let mut img = m.img_in.apply(&patches(latent, c.channels, height, width));
        let cond = self.pos_embed.apply(&patches(hint, hc, height, width));
        img.iter_mut().zip(cond).for_each(|(a, b)| *a += b);
        let mut txt = m.txt_in.apply(context);
        let mut words = context.len() / c.context;
        if let (Some((rows, n)), Some(&t)) = (&self.modes, control_type.first()) {
            ensure!(t < *n, "union mode {t} of {n}");
            txt = [rows[t * d..(t + 1) * d].to_vec(), txt].concat();
            words += 1;
        }
        let positions = [text_positions(words), picture_positions(height / PATCH, width / PATCH)].concat();
        let pe = c.rope(&positions);
        let mut taps = Taps::default();
        m.trunk(img, txt, &vec, &pe, &Controls::default(), Some(&mut taps));
        let latent_input = self.hint_block.is_none();
        let spread = |outs: Vec<Vec<f32>>, to: usize| -> Vec<Vec<f32>> {
            if outs.is_empty() {
                return vec![];
            }
            let repeat = to.div_ceil(outs.len());
            if latent_input {
                // each output repeated in place
                outs.into_iter().flat_map(|o| std::iter::repeat(o).take(repeat)).take(to).collect()
            } else {
                // the whole list repeated
                std::iter::repeat(outs).take(repeat).flatten().take(to).collect()
            }
        };
        Ok(Controls {
            input: spread(taps.double.iter().zip(&self.blocks).map(|(t, l)| l.apply(t)).collect(), MAIN_DOUBLE),
            output: spread(taps.single.iter().zip(&self.singles).map(|(t, l)| l.apply(t)).collect(), MAIN_SINGLE),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_come_back() {
        let x: Vec<f32> = (0..3 * 4 * 6).map(|i| i as f32).collect();
        let t = patches(&x, 3, 4, 6);
        assert_eq!(t.len(), x.len());
        // token 0 is the top left 2x2 of each channel
        assert_eq!(&t[..8], [0.0, 1.0, 6.0, 7.0, 24.0, 25.0, 30.0, 31.0]);
        assert_eq!(unpatch(&t, 3, 4, 6), x);
    }

    #[test]
    fn positions_of_text_and_picture() {
        assert_eq!(text_positions(2)[1], [0, 0, 0]);
        assert_eq!(picture_positions(2, 3)[4], [0, 1, 1]);
    }
}
