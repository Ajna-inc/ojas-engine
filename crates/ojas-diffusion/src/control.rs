//! Control files ("union" ControlNets) for Z-Image and Qwen-Image 2.1: what a file is, from
//! its header, and whether it fits a model. Nothing here reads weights, except that one
//! Z-Image block's `after_proj` is looked at to tell the two kinds of files of 2.1's size apart.
//!
//! Both are the same construction: a second, shorter stack of copies of the model's own blocks,
//! run on a stream that starts from the control picture's latents and the main stream. The
//! output of each control block, scaled, is added to the main stream after one main block.
//! The formats were read from the published files' headers; the behaviour is that of the reference pipeline's
//! `ZImage_Control` and `QwenImage21FunControl`, described here in our own words.

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;

/// Z-Image's main blocks, which the spacing of the control blocks is made for.
pub const Z_IMAGE_LAYERS: usize = 30;
/// Blocks of Z-Image's noise refiner, and so of a control file's `control_noise_refiner`.
pub const Z_IMAGE_REFINER: usize = 2;
/// Qwen-Image 2.1's control input: control latents, a keep mask, masked-picture latents.
pub const QWEN_CHANNELS: usize = 129;
/// A token's patch of Z-Image: 2 x 2 latent pixels.
pub const Z_PATCH: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    ZImage,
    QwenImage21,
    /// FLUX.1's `ControlNetFlux` (union, Union-Pro, InstantX, XLabs).
    Flux1,
    /// Qwen-Image's `QwenImageControlNetModel` (InstantX's union).
    QwenImage,
    /// SD3's own ControlNet class (`cldm.mmdit.ControlNet`).
    Sd3,
    /// Hunyuan-DiT's `HunYuanControlNet`.
    HunyuanDit,
}

impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Family::ZImage => "zimage",
            Family::QwenImage21 => "qwen_image21",
            Family::Flux1 => "flux1",
            Family::QwenImage => "qwen_image",
            Family::Sd3 => "sd3",
            Family::HunyuanDit => "hydit",
        }
    }
}

/// What a control file holds.
#[derive(Clone, Debug)]
pub struct ControlInfo {
    pub family: Family,
    pub path: String,
    /// Width of the model it fits.
    pub dim: usize,
    /// Latent channels it takes: the control picture's, and for the files that also inpaint a
    /// keep or regenerate mask and the masked picture's.
    pub channels: usize,
    /// Control blocks that add to the main stream after main blocks (`control_layers`,
    /// `control_blocks`).
    pub blocks: usize,
    /// Z-Image: the blocks `control_noise_refiner` holds, and whether they add to the main noise
    /// refiner (files of 2.1) or only refine the control stream (1.0).
    pub refiner: usize,
    pub refiner_control: bool,
    /// Qwen-Image: the feed-forward's inner width, and whether gate and up are one tensor.
    pub hidden: usize,
    pub fused: bool,
    /// FLUX.1: the union modes the file knows (0: none), and whether the hint is a picture (XLabs: `[3][8h][8w]` in 0..1) and not a latent.
    pub modes: usize,
    pub picture_hint: bool,
    pub bytes: u64,
}

fn shape2(ix: &SafeIndex, name: &str) -> Result<(usize, usize)> {
    let s = ix.shape(name)?;
    ensure!(s.len() == 2, "{name} is {s:?}, not a matrix");
    Ok((s[0], s[1]))
}

/// The names a tensor of a block may have besides `.weight`: a bias, and the int8 files' scale and marker.
fn allowed(name: &str, wanted: &[String]) -> bool {
    wanted.iter().any(|w| {
        name == w
            || w.strip_suffix(".weight").is_some_and(|stem| [".weight_scale", ".comfy_quant", ".bias"].iter().any(|s| name == format!("{stem}{s}")))
    })
}

impl ControlInfo {
    /// Reads a control file's header and says which model it is for, or why it is not one this
    /// engine runs.
    pub fn read(path: &str) -> Result<ControlInfo> {
        let ix = SafeIndex::open_file(path).with_context(|| format!("reading the header of {path}"))?;
        let bytes = std::fs::metadata(path)?.len();
        let has = |p: &str| ix.names().any(|n| n.starts_with(p));
        if has("control_transformer_blocks.") {
            bail!("{path}: a FLUX.2 control file (it is for FLUX.2 dev, 6144 wide, which is not run); FLUX.2 klein has no control file");
        }
        let flux = ["", "model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.contains(&format!("{p}pos_embed_input.weight")) && ix.contains(&format!("{p}controlnet_blocks.0.weight")));
        let qwen = ["", "model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.contains(&format!("{p}controlnet_x_embedder.weight")) && ix.contains(&format!("{p}controlnet_blocks.0.weight")));
        let sd3 = ["", "model.diffusion_model.", "diffusion_model."].into_iter().find(|p| ix.contains(&format!("{p}pos_embed_input.proj.weight")) && ix.contains(&format!("{p}controlnet_blocks.0.weight")));
        let info = if ix.contains("before_proj.weight") && ix.contains("after_proj_list.0.weight") {
            Self::read_hydit(&ix, path, bytes)?
        } else if let Some(prefix) = sd3 {
            Self::read_sd3(&ix, path, prefix, bytes)?
        } else if let Some(prefix) = qwen {
            Self::read_qwen_image(&ix, path, prefix, bytes)?
        } else if let Some(prefix) = flux {
            Self::read_flux1(&ix, path, prefix, bytes)?
        } else if ix.contains("control_all_x_embedder.2-1.weight") {
            Self::read_z_image(&ix, path, bytes)?
        } else if ix.contains("control_img_in.weight") && has("control_blocks.") {
            Self::read_qwen(&ix, path, bytes)?
        } else if has("control_blocks.") || has("control_layers.") {
            bail!("{path}: a control file of a kind that is not known (neither Z-Image's control_all_x_embedder.2-1 nor Qwen-Image's control_img_in)");
        } else {
            bail!("{path}: not a control file: it has no control_layers or control_blocks");
        };
        Ok(info)
    }

    fn read_flux1(ix: &SafeIndex, path: &str, p: &str, bytes: u64) -> Result<ControlInfo> {
        let (dim, columns) = shape2(ix, &format!("{p}pos_embed_input.weight"))?;
        ensure!(columns % 4 == 0, "{path}: pos_embed_input takes {columns} values, not whole patches");
        let picture_hint = ix.contains(&format!("{p}input_hint_block.0.weight"));
        ensure!(!ix.contains(&format!("{p}input_cond_block.encoder.0.weight")), "{path}: Mistoline's condition block is not read");
        let blocks = (0..).take_while(|i| ix.contains(&format!("{p}controlnet_blocks.{i}.weight"))).count();
        let singles = (0..).take_while(|i| ix.contains(&format!("{p}controlnet_single_blocks.{i}.weight"))).count();
        ensure!(blocks > 0, "{path}: no controlnet_blocks");
        let modes = if ix.contains(&format!("{p}controlnet_mode_embedder.weight")) { shape2(ix, &format!("{p}controlnet_mode_embedder.weight"))?.0 } else { 0 };
        ensure!(!picture_hint || columns / 4 == 16, "{path}: a picture hint file whose pos_embed_input takes {columns} values");
        Ok(ControlInfo { family: Family::Flux1, path: path.to_string(), dim, channels: columns / 4, blocks: blocks + singles, refiner: 0, refiner_control: false, hidden: 0, fused: false, modes, picture_hint, bytes })
    }

    fn read_hydit(ix: &SafeIndex, path: &str, bytes: u64) -> Result<ControlInfo> {
        let shape = ix.shape("x_embedder.proj.weight")?;
        ensure!(shape.len() == 4 && shape[2] == 2 && shape[3] == 2, "{path}: x_embedder.proj is {shape:?}");
        let blocks = (0..).take_while(|i| ix.contains(&format!("after_proj_list.{i}.weight"))).count();
        ensure!(blocks > 0 && ix.contains(&format!("blocks.{}.attn1.Wqkv.weight", blocks - 1)), "{path}: {blocks} outputs and a different number of blocks");
        Ok(ControlInfo { family: Family::HunyuanDit, path: path.to_string(), dim: shape[0], channels: shape[1], blocks, refiner: 0, refiner_control: false, hidden: 0, fused: false, modes: 0, picture_hint: false, bytes })
    }

    fn read_sd3(ix: &SafeIndex, path: &str, p: &str, bytes: u64) -> Result<ControlInfo> {
        let shape = ix.shape(&format!("{p}pos_embed_input.proj.weight"))?;
        ensure!(shape.len() == 4 && shape[2] == 2 && shape[3] == 2, "{path}: pos_embed_input.proj is {shape:?}");
        let blocks = (0..).take_while(|i| ix.contains(&format!("{p}controlnet_blocks.{i}.weight"))).count();
        ensure!(blocks > 0, "{path}: no controlnet_blocks");
        Ok(ControlInfo { family: Family::Sd3, path: path.to_string(), dim: shape[0], channels: shape[1], blocks, refiner: 0, refiner_control: false, hidden: 0, fused: false, modes: 0, picture_hint: false, bytes })
    }

    fn read_qwen_image(ix: &SafeIndex, path: &str, p: &str, bytes: u64) -> Result<ControlInfo> {
        let (dim, columns) = shape2(ix, &format!("{p}controlnet_x_embedder.weight"))?;
        let (_, img) = shape2(ix, &format!("{p}img_in.weight"))?;
        ensure!(columns == img, "{path}: controlnet_x_embedder takes {columns} values and img_in {img}: a ControlNet with extra input channels (its inpainting file) is not run");
        let blocks = (0..).take_while(|i| ix.contains(&format!("{p}controlnet_blocks.{i}.weight"))).count();
        ensure!(blocks > 0, "{path}: no controlnet_blocks");
        Ok(ControlInfo { family: Family::QwenImage, path: path.to_string(), dim, channels: columns / 4, blocks, refiner: 0, refiner_control: false, hidden: 0, fused: false, modes: 0, picture_hint: false, bytes })
    }

    fn read_z_image(ix: &SafeIndex, path: &str, bytes: u64) -> Result<ControlInfo> {
        let (dim, columns) = shape2(ix, "control_all_x_embedder.2-1.weight")?;
        ensure!(columns % (Z_PATCH * Z_PATCH) == 0, "{path}: the control embedding takes {columns} values, not whole patches of {}", Z_PATCH * Z_PATCH);
        let channels = columns / (Z_PATCH * Z_PATCH);
        ensure!(channels == 16 || channels == 33, "{path}: the control picture has {channels} channels; 16 (the first union) and 33 (2.1) are known");
        let count = |stack: &str| (0..).take_while(|i| ix.contains(&format!("{stack}.{i}.attention.to_q.weight"))).count();
        let (blocks, refiner) = (count("control_layers"), count("control_noise_refiner"));
        ensure!(blocks > 0, "{path}: no control_layers");
        ensure!(refiner == Z_IMAGE_REFINER, "{path}: {refiner} control_noise_refiner blocks, {Z_IMAGE_REFINER} expected");
        ensure!(Z_IMAGE_LAYERS % blocks == 0, "{path}: {blocks} control blocks do not divide Z-Image's {Z_IMAGE_LAYERS} blocks evenly");
        let refiner_control = ix.contains("control_noise_refiner.0.after_proj.weight");
        ensure!(refiner_control == (channels == 33), "{path}: {channels} control channels with{} an after_proj in control_noise_refiner", if refiner_control { "" } else { "out" });
        // the fields of one block, all with the model's width
        let block = |stack: &str, i: usize, first_proj: bool, after: bool| -> Vec<String> {
            let p = format!("{stack}.{i}");
            let mut v: Vec<String> = ["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0"].iter().map(|n| format!("{p}.{n}.weight")).collect();
            v.extend(["attention.norm_q", "attention.norm_k", "attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"].iter().map(|n| format!("{p}.{n}.weight")));
            if first_proj {
                v.push(format!("{p}.before_proj.weight"));
            }
            if after {
                v.push(format!("{p}.after_proj.weight"));
            }
            v
        };
        let mut wanted = vec!["control_all_x_embedder.2-1.weight".to_string()];
        for i in 0..blocks {
            wanted.extend(block("control_layers", i, i == 0, true));
        }
        for i in 0..refiner {
            wanted.extend(block("control_noise_refiner", i, refiner_control && i == 0, refiner_control));
        }
        for name in ix.names() {
            ensure!(allowed(name, &wanted), "{path}: the tensor {name} is not part of a Z-Image control file of {blocks} blocks");
        }
        for w in &wanted {
            ensure!(ix.contains(w), "{path}: no tensor {w}");
        }
        for w in wanted.iter().filter(|w| w.ends_with("attention.to_q.weight") || w.ends_with("after_proj.weight") || w.ends_with("w1.weight")) {
            let (n, k) = shape2(ix, w)?;
            ensure!(w.ends_with("w1.weight") && k == dim || !w.ends_with("w1.weight") && (n, k) == (dim, dim), "{path}: {w} is {n}x{k} for a model {dim} wide");
        }
        if refiner_control {
            // a file of 2.1's size whose refiner blocks add nothing is the earlier, broken release
            let after = ix.read_f32("control_noise_refiner.0.after_proj.weight")?;
            ensure!(after.iter().any(|&v| v != 0.0), "{path}: control_noise_refiner.0.after_proj is all zero: this is the 2.0 release of the union, which runs its control layers in the refiner's place and is not supported (use 2.1 or the first union)");
        }
        let (hidden, _) = shape2(ix, "control_layers.0.feed_forward.w1.weight")?;
        Ok(ControlInfo { family: Family::ZImage, path: path.to_string(), dim, channels, blocks, refiner, refiner_control, hidden, fused: false, modes: 0, picture_hint: false, bytes })
    }

    fn read_qwen(ix: &SafeIndex, path: &str, bytes: u64) -> Result<ControlInfo> {
        let (dim, columns) = shape2(ix, "control_img_in.weight")?;
        ensure!(columns == QWEN_CHANNELS, "{path}: the control input is {columns} wide, {QWEN_CHANNELS} expected");
        let blocks = (0..).take_while(|i| ix.contains(&format!("control_blocks.{i}.after_proj.weight"))).count();
        ensure!(blocks > 0, "{path}: no control_blocks with an after_proj");
        let fused = ix.contains("control_blocks.0.img_mlp.gate_up.weight");
        let hidden = if fused { shape2(ix, "control_blocks.0.img_mlp.gate_up.weight")?.0 / 2 } else { shape2(ix, "control_blocks.0.img_mlp.proj.weight")?.0 };
        let mut wanted = vec!["control_img_in.weight".to_string()];
        for i in 0..blocks {
            let p = format!("control_blocks.{i}");
            let mlp: &[&str] = if fused { &["img_mlp.gate_up"] } else { &["img_mlp.gate_layer", "img_mlp.proj"] };
            for n in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.out", "after_proj"].iter().chain(mlp) {
                wanted.push(format!("{p}.{n}.weight"));
            }
            wanted.extend(["attn.norm_q", "attn.norm_k"].iter().map(|n| format!("{p}.{n}.weight")));
            if i == 0 {
                wanted.push(format!("{p}.before_proj.weight"));
            }
        }
        for name in ix.names() {
            ensure!(allowed(name, &wanted), "{path}: the tensor {name} is not part of a Qwen-Image 2.1 control file of {blocks} blocks");
        }
        for w in &wanted {
            ensure!(ix.contains(w), "{path}: no tensor {w}");
        }
        let (n, k) = shape2(ix, "control_blocks.0.attn.to_q.weight")?;
        ensure!((n, k) == (dim, dim), "{path}: control_blocks.0.attn.to_q is {n}x{k} for a model {dim} wide");
        Ok(ControlInfo { family: Family::QwenImage21, path: path.to_string(), dim, channels: QWEN_CHANNELS, blocks, refiner: 0, refiner_control: false, hidden, fused, modes: 0, picture_hint: false, bytes })
    }

    /// Main blocks between the blocks control blocks are added after.
    pub fn spacing(&self, main_layers: usize) -> Result<usize> {
        let layers = match self.family {
            Family::ZImage => Z_IMAGE_LAYERS,
            Family::QwenImage21 => main_layers,
            // spread over the main model's blocks by repeating, whatever the counts
            Family::Flux1 | Family::QwenImage | Family::Sd3 => return Ok(1),
            // each output joins one skip: the blocks past the middle one take them
            Family::HunyuanDit => {
                let taken = main_layers - main_layers / 2 - 1;
                ensure!(self.blocks == taken, "{} control blocks do not fit a Hunyuan-DiT model of {main_layers} blocks, which takes {taken} (one for each skip)", self.blocks);
                return Ok(1);
            }
        };
        ensure!(main_layers >= layers && layers % self.blocks == 0, "{} control blocks do not fit a {} model of {main_layers} blocks", self.blocks, self.family.name());
        Ok(layers / self.blocks)
    }

    /// Whether the file is for this model: its family and width and enough blocks.
    pub fn check_for(&self, family: Family, dim: usize, layers: usize) -> Result<()> {
        ensure!(self.family == family, "{}: a {} control file cannot be used with a {} model", self.path, self.family.name(), family.name());
        ensure!(self.dim == dim, "{}: the control file is for a model {} wide, this one is {dim} wide", self.path, self.dim);
        self.spacing(layers).map(drop)
    }
}

/// A control picture's latent as the control file's tokens: `[channels][height][width]` as
/// `[height/2 * width/2][channels * 4]` for Z-Image, a token's numbers ordered patch row, patch
/// column, channel.
pub fn z_patchify(x: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let token = Z_PATCH * Z_PATCH * channels;
    let w = width / Z_PATCH;
    let mut out = vec![0.0; (height / Z_PATCH) * w * token];
    for c in 0..channels {
        for y in 0..height {
            for xx in 0..width {
                let t = (y / Z_PATCH) * w + xx / Z_PATCH;
                out[t * token + ((y % Z_PATCH) * Z_PATCH + xx % Z_PATCH) * channels + c] = x[(c * height + y) * width + xx];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::serialize;

    fn file(dir: &std::path::Path, name: &str, tensors: &[(String, Vec<usize>)]) -> String {
        let data: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors.iter().map(|(n, s)| (n.as_str(), "BF16", s.clone(), vec![1; 2 * s.iter().product::<usize>()])).collect();
        let path = dir.join(name);
        std::fs::write(&path, serialize(&data)).unwrap();
        path.to_str().unwrap().to_string()
    }

    fn z_file(dir: &std::path::Path, name: &str, dim: usize, columns: usize, blocks: usize, refiner_control: bool) -> String {
        let mut t: Vec<(String, Vec<usize>)> = vec![("control_all_x_embedder.2-1.weight".into(), vec![dim, columns]), ("control_all_x_embedder.2-1.bias".into(), vec![dim])];
        let block = |stack: &str, i: usize, before: bool, after: bool, t: &mut Vec<(String, Vec<usize>)>| {
            let p = format!("{stack}.{i}");
            for n in ["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0"] {
                t.push((format!("{p}.{n}.weight"), vec![dim, dim]));
            }
            for n in ["feed_forward.w1", "feed_forward.w3"] {
                t.push((format!("{p}.{n}.weight"), vec![dim * 2, dim]));
            }
            t.push((format!("{p}.feed_forward.w2.weight"), vec![dim, dim * 2]));
            t.push((format!("{p}.adaLN_modulation.0.weight"), vec![4 * dim, dim.min(256)]));
            t.push((format!("{p}.adaLN_modulation.0.bias"), vec![4 * dim]));
            for n in ["attention.norm_q", "attention.norm_k"] {
                t.push((format!("{p}.{n}.weight"), vec![128]));
            }
            for n in ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"] {
                t.push((format!("{p}.{n}.weight"), vec![dim]));
            }
            for (on, n) in [(before, "before_proj"), (after, "after_proj")] {
                if on {
                    t.push((format!("{p}.{n}.weight"), vec![dim, dim]));
                    t.push((format!("{p}.{n}.bias"), vec![dim]));
                }
            }
        };
        for i in 0..blocks {
            block("control_layers", i, i == 0, true, &mut t);
        }
        for i in 0..2 {
            block("control_noise_refiner", i, refiner_control && i == 0, refiner_control, &mut t);
        }
        file(dir, name, &t)
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ojas-control-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_three_z_image_files_are_told_apart() {
        let dir = scratch("z");
        // 1.0: 16 channels, the refiner only refines; the file's zeros are not looked at there
        let first = ControlInfo::read(&z_file(&dir, "first.safetensors", 256, 64, 6, false)).unwrap();
        assert_eq!((first.channels, first.blocks, first.refiner_control, first.dim), (16, 6, false, 256));
        assert_eq!(first.spacing(30).unwrap(), 5);
        // 2.1 and its lite file: the bytes are 0x0101, not zero
        let big = ControlInfo::read(&z_file(&dir, "big.safetensors", 256, 132, 15, true)).unwrap();
        assert_eq!((big.channels, big.blocks, big.refiner_control, big.spacing(30).unwrap()), (33, 15, true, 2));
        let lite = ControlInfo::read(&z_file(&dir, "lite.safetensors", 256, 132, 3, true)).unwrap();
        assert_eq!((lite.blocks, lite.spacing(30).unwrap()), (3, 10));
        assert!(big.check_for(Family::ZImage, 256, 30).is_ok());
        assert!(big.check_for(Family::ZImage, 3840, 30).unwrap_err().to_string().contains("256 wide"));
        assert!(big.check_for(Family::QwenImage21, 256, 32).is_err());
        assert!(big.check_for(Family::ZImage, 256, 28).is_err(), "fewer blocks than the spacing is made for");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn what_is_not_known_is_refused_by_name() {
        let dir = scratch("refuse");
        let path = z_file(&dir, "a.safetensors", 256, 132, 15, true);
        // an unknown tensor in a good file
        let mut t: Vec<(String, Vec<usize>)> = SafeIndex::open_file(&path).unwrap().names().map(|n| (n.clone(), SafeIndex::open_file(&path).unwrap().shape(n).unwrap().to_vec())).collect();
        t.push(("control_layers.0.mystery.weight".into(), vec![4]));
        let err = ControlInfo::read(&file(&dir, "b.safetensors", &t)).unwrap_err().to_string();
        assert!(err.contains("control_layers.0.mystery.weight"), "{err}");
        // FLUX.2 dev's file
        let flux = file(&dir, "flux.safetensors", &[("control_img_in.weight".into(), vec![6144, 260]), ("control_transformer_blocks.0.attn.to_q.weight".into(), vec![6144, 6144])]);
        let err = ControlInfo::read(&flux).unwrap_err().to_string();
        assert!(err.contains("FLUX.2") && err.contains("not run"), "{err}");
        // 2.0: the refiner's after_proj is zero
        let zero = z_file(&dir, "zero.safetensors", 256, 132, 15, true);
        let mut bytes = std::fs::read(&zero).unwrap();
        let ix = SafeIndex::open_file(&zero).unwrap();
        let (_, range) = ix.span("control_noise_refiner.0.after_proj.weight").unwrap();
        bytes[range].fill(0);
        std::fs::write(&zero, bytes).unwrap();
        let err = ControlInfo::read(&zero).unwrap_err().to_string();
        assert!(err.contains("2.0"), "{err}");
        // not a control file at all
        let other = file(&dir, "other.safetensors", &[("x.weight".into(), vec![2, 2])]);
        assert!(ControlInfo::read(&other).unwrap_err().to_string().contains("not a control file"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_qwen_file_in_either_feed_forward_form() {
        let dir = scratch("q");
        for fused in [false, true] {
            let dim = 256;
            let mut t: Vec<(String, Vec<usize>)> = vec![("control_img_in.weight".into(), vec![dim, 129]), ("control_img_in.bias".into(), vec![dim])];
            for i in 0..2 {
                let p = format!("control_blocks.{i}");
                for n in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "after_proj"] {
                    t.push((format!("{p}.{n}.weight"), vec![dim, dim]));
                }
                t.push((format!("{p}.attn.norm_q.weight"), vec![128]));
                t.push((format!("{p}.attn.norm_k.weight"), vec![128]));
                t.push((format!("{p}.img_mlp.out.weight"), vec![dim, 3 * dim]));
                if fused {
                    t.push((format!("{p}.img_mlp.gate_up.weight"), vec![6 * dim, dim]));
                } else {
                    t.push((format!("{p}.img_mlp.gate_layer.weight"), vec![3 * dim, dim]));
                    t.push((format!("{p}.img_mlp.proj.weight"), vec![3 * dim, dim]));
                }
                if i == 0 {
                    t.push((format!("{p}.before_proj.weight"), vec![dim, dim]));
                    t.push((format!("{p}.before_proj.bias"), vec![dim]));
                }
            }
            let info = ControlInfo::read(&file(&dir, &format!("q{fused}.safetensors"), &t)).unwrap();
            assert_eq!((info.family, info.dim, info.channels, info.blocks, info.hidden, info.fused), (Family::QwenImage21, dim, 129, 2, 3 * dim, fused));
            assert_eq!(info.spacing(32).unwrap(), 16);
            assert!(info.spacing(33).is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn control_tokens_follow_the_pictures_own_order() {
        // 2 channels, 2x4: token 0 is the left patch, its numbers (row, column, channel)
        let x: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let t = z_patchify(&x, 2, 2, 4);
        assert_eq!(&t[..8], [0.0, 8.0, 1.0, 9.0, 4.0, 12.0, 5.0, 13.0]);
        assert_eq!(&t[8..10], [2.0, 10.0]);
    }
}
