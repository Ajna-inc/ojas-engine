//! Loaders, conditioning, latent creation and conversion, the autoencoder nodes and the LoRA and
//! upscale-model nodes. The semantics are those of ComfyUI's public node documentation and observed
//! behaviour; no ComfyUI code is used.

use crate::engine::{Text, VaeCodec};
use crate::families::family_for;
use crate::nodes::*;
use crate::resample::{self, Method};
use crate::value::*;
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "UNETLoader", def: def_unet, run: run_unet, stamp: Some(stamp_file) },
        Spec { name: "CheckpointLoaderSimple", def: def_checkpoint, run: run_checkpoint, stamp: Some(stamp_file) },
        Spec { name: "CLIPLoader", def: def_clip, run: run_clip, stamp: Some(stamp_file) },
        Spec { name: "VAELoader", def: def_vae, run: run_vae, stamp: Some(stamp_file) },
        Spec { name: "LoraLoader", def: def_lora, run: run_lora, stamp: Some(stamp_file) },
        Spec { name: "LoraLoaderModelOnly", def: def_lora_only, run: run_lora_only, stamp: Some(stamp_file) },
        Spec { name: "UpscaleModelLoader", def: def_up_loader, run: run_up_loader, stamp: Some(stamp_file) },
        Spec { name: "ImageUpscaleWithModel", def: def_up_run, run: run_up_run, stamp: None },
        Spec { name: "CLIPTextEncode", def: def_encode, run: run_encode, stamp: None },
        Spec { name: "ConditioningZeroOut", def: def_zero, run: run_zero, stamp: None },
        Spec { name: "ConditioningCombine", def: def_combine, run: run_combine, stamp: None },
        Spec { name: "FluxGuidance", def: def_guidance, run: run_guidance, stamp: None },
        Spec { name: "ReferenceLatent", def: def_reference, run: run_reference, stamp: None },
        Spec { name: "EmptyLatentImage", def: def_empty, run: run_empty, stamp: None },
        Spec { name: "EmptySD3LatentImage", def: def_empty_sd3, run: run_empty_sd3, stamp: None },
        Spec { name: "EmptyFlux2LatentImage", def: def_empty_flux2, run: run_empty_flux2, stamp: None },
        Spec { name: "EmptyHunyuanLatentVideo", def: def_empty_video, run: run_empty_video, stamp: None },
        Spec { name: "VAEEncode", def: def_encode_vae, run: run_encode_vae, stamp: None },
        Spec { name: "VAEDecode", def: def_decode, run: run_decode, stamp: None },
        Spec { name: "VAEDecodeTiled", def: def_decode_tiled, run: run_decode, stamp: None },
        Spec { name: "SetLatentNoiseMask", def: def_noise_mask, run: run_noise_mask, stamp: None },
        Spec { name: "VAEEncodeForInpaint", def: def_encode_inpaint, run: run_encode_inpaint, stamp: None },
        Spec { name: "InpaintModelConditioning", def: def_inpaint_cond, run: run_inpaint_cond, stamp: None },
        Spec { name: "LatentUpscale", def: def_latent_up, run: run_latent_up, stamp: None },
        Spec { name: "LatentUpscaleBy", def: def_latent_up_by, run: run_latent_up_by, stamp: None },
    ]
}

fn opt<'a>(i: &'a Inputs, k: &str) -> Option<&'a Value> {
    i.0.get(k)
}

// ---- loaders ---------------------------------------------------------------------------------

fn model_of(ctx: &Ctx, path: &Path) -> Result<Model> {
    let dit = ctx.engine.open_dit(path)?;
    let info = dit.info();
    let family = family_for(&info.arch, info.out_channels, info.guided).ok_or_else(|| anyhow!("the model architecture '{}' is not supported by the standalone server yet", info.arch))?;
    let sampling = family.sampling.clone();
    Ok(Model { family: Arc::new(family), dit: Arc::new(DitSlot { path: path.to_path_buf(), dit }), sampling, loras: vec![], cfg_norm: None, patches: vec![] })
}

fn def_unet(env: &Env) -> Json {
    D { name: "UNETLoader", display: "Load Diffusion Model", category: "model/loaders",
        required: vec![("unet_name", combo(env.list("diffusion_models"))), ("weight_dtype", json!([["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"], {"advanced": true}]))],
        optional: vec![], outputs: vec![("MODEL", "MODEL")], output_node: false, description: "" }.json()
}
fn run_unet(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let path = ctx.env.resolve("diffusion_models", i.str("unet_name")?)?;
    // the file's header is read here; the weights go to the device with the first step
    NodeOut::v(vec![Value::Model(Arc::new(model_of(ctx, &path)?))])
}

fn def_checkpoint(env: &Env) -> Json {
    D { name: "CheckpointLoaderSimple", display: "Load Checkpoint", category: "model/loaders",
        required: vec![("ckpt_name", combo(env.list("checkpoints")))],
        optional: vec![], outputs: vec![("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")], output_node: false, description: "Loads a Stable Diffusion checkpoint: the UNet, the text encoders and the autoencoder of one file." }.json()
}
fn run_checkpoint(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let path = ctx.env.resolve("checkpoints", i.str("ckpt_name")?)?;
    let model = model_of(ctx, &path)?;
    // the real engine reads these four checkpoint layouts; the stand-in takes any family, to check the wiring
    ensure!(matches!(model.family.id, "sd15" | "sdxl" | "flux1" | "sd3") || ctx.engine.is_stand_in(), "{} checkpoints are not loaded by this node in the standalone server (SD 1.5, SDXL, FLUX.1 and SD3 are)", model.family.title);
    // the text encoders in the file: CLIP for the SD models, T5 and CLIP-L for FLUX.1, all three for SD3
    let target = match model.family.id {
        "flux1" => "flux1",
        "sd3" => "sd3",
        "sd15" | "sdxl" => "sd",
        other => other,
    };
    NodeOut::v(vec![
        Value::Model(Arc::new(model)),
        Value::Clip(Arc::new(Clip { path: path.clone(), extra: vec![], target: target.into(), handle: Mutex::new(None) })),
        Value::Vae(Arc::new(Vae { path, handle: Mutex::new(None) })),
    ])
}

const CLIP_TYPES: &[&str] = &["stable_diffusion", "stable_cascade", "sd3", "stable_audio", "mochi", "ltxv", "pixart", "cosmos", "lumina2", "wan", "hidream", "chroma", "ace", "omnigen2", "qwen_image", "hunyuan_image", "flux2", "ovis", "longcat_image", "cogvideox", "lens", "pixeldit", "ideogram4", "boogu", "krea2", "joyimage", "mage", "minimax", "yue2", "flux3", "moss_image", "fibo2", "pan2"];

fn def_clip(env: &Env) -> Json {
    D { name: "CLIPLoader", display: "Load CLIP", category: "model/loaders",
        required: vec![("clip_name", combo(env.list("text_encoders"))), ("type", combo(CLIP_TYPES.iter().map(|s| s.to_string()).collect()))],
        optional: vec![("device", json!([["default", "cpu"], {"advanced": true}]))],
        outputs: vec![("CLIP", "CLIP")], output_node: false, description: "Recipes:\nlumina2: Qwen3 4B (Z-Image) or Gemma 2 2B (Lumina 2)\nflux2: Qwen3 (FLUX.2 klein)\nqwen_image: Qwen2.5-VL 7B\nwan: UMT5-XXL" }.json()
}

/// The engine's name for the text encoder a CLIP type and file make.
pub fn clip_target(ty: &str, probe: &str) -> Result<&'static str> {
    Ok(match ty {
        "lumina2" if probe.contains("gemma") => "lumina2",
        "lumina2" => "z-image",
        "flux2" => "flux2-klein",
        "qwen_image" => "qwen-image",
        "wan" => "wan",
        "krea2" => "krea2",
        other => bail!("CLIP type '{other}' is not implemented in the standalone server yet (lumina2, flux2, qwen_image, wan are)"),
    })
}

fn run_clip(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let path = ctx.env.resolve("text_encoders", i.str("clip_name")?)?;
    let probe = ctx.engine.probe(&path).unwrap_or_default();
    // a type the engine has no text encoder for is refused, except by the stand-in engine, which takes the type as the target
    let target = match clip_target(i.str("type")?, &probe) {
        Ok(t) => t.to_string(),
        Err(_) if ctx.engine.is_stand_in() => i.str("type")?.to_string(),
        Err(e) => return Err(e),
    };
    NodeOut::v(vec![Value::Clip(Arc::new(Clip { path, extra: vec![], target, handle: Mutex::new(None) }))])
}

fn def_vae(env: &Env) -> Json {
    D { name: "VAELoader", display: "Load VAE", category: "model/loaders",
        required: vec![("vae_name", combo(env.list("vae").into_iter().chain(["pixel_space".to_string()]).collect()))], optional: vec![], outputs: vec![("VAE", "VAE")], output_node: false, description: "" }.json()
}
fn run_vae(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // "pixel_space" is no file: the model works on pictures themselves
    let path = if i.str("vae_name")? == "pixel_space" { std::path::PathBuf::from("pixel_space") } else { ctx.env.resolve("vae", i.str("vae_name")?)? };
    NodeOut::v(vec![Value::Vae(Arc::new(Vae { path, handle: Mutex::new(None) }))])
}

fn with_lora(m: &Model, path: std::path::PathBuf, model_strength: f32, clip_strength: f32) -> Model {
    let mut loras = m.loras.clone();
    loras.push((path, model_strength, clip_strength));
    Model { family: m.family.clone(), dit: m.dit.clone(), sampling: m.sampling.clone(), loras, cfg_norm: m.cfg_norm, patches: m.patches.clone() }
}

fn def_lora(env: &Env) -> Json {
    D { name: "LoraLoader", display: "Load LoRA", category: "model/loaders",
        required: vec![("model", typed("MODEL")), ("clip", typed("CLIP")), ("lora_name", combo(env.list("loras"))), ("strength_model", float(1.0, -100.0, 100.0, 0.01)), ("strength_clip", float(1.0, -100.0, 100.0, 0.01))],
        optional: vec![], outputs: vec![("MODEL", "MODEL"), ("CLIP", "CLIP")], output_node: false, description: "" }.json()
}
fn run_lora(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Model(m), Value::Clip(c)) = (i.get("model")?, i.get("clip")?) else { bail!("LoraLoader inputs of the wrong types") };
    let path = ctx.env.resolve("loras", i.str("lora_name")?)?;
    NodeOut::v(vec![Value::Model(Arc::new(with_lora(m, path, i.float("strength_model")? as f32, i.float("strength_clip")? as f32))), Value::Clip(c.clone())])
}
fn def_lora_only(env: &Env) -> Json {
    D { name: "LoraLoaderModelOnly", display: "LoraLoaderModelOnly", category: "model/loaders",
        required: vec![("model", typed("MODEL")), ("lora_name", combo(env.list("loras"))), ("strength_model", float(1.0, -100.0, 100.0, 0.01))],
        optional: vec![], outputs: vec![("MODEL", "MODEL")], output_node: false, description: "" }.json()
}
fn run_lora_only(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Model(m) = i.get("model")? else { bail!("not a model") };
    let path = ctx.env.resolve("loras", i.str("lora_name")?)?;
    NodeOut::v(vec![Value::Model(Arc::new(with_lora(m, path, i.float("strength_model")? as f32, 0.0)))])
}

fn def_up_loader(env: &Env) -> Json {
    D { name: "UpscaleModelLoader", display: "Load Upscale Model", category: "loaders",
        required: vec![("model_name", combo(env.list("upscale_models")))], optional: vec![], outputs: vec![("UPSCALE_MODEL", "UPSCALE_MODEL")], output_node: false, description: "" }.json()
}
fn run_up_loader(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let path = ctx.env.resolve("upscale_models", i.str("model_name")?)?;
    NodeOut::v(vec![Value::UpscaleModel(Arc::new(UpscaleModel { path, handle: Mutex::new(None) }))])
}
fn def_up_run(_: &Env) -> Json {
    D { name: "ImageUpscaleWithModel", display: "Upscale Image (using Model)", category: "image/upscaling",
        required: vec![("upscale_model", typed("UPSCALE_MODEL")), ("image", typed("IMAGE"))], optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "" }.json()
}
fn run_up_run(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::UpscaleModel(m), Value::Image(img)) = (i.get("upscale_model")?, i.get("image")?) else { bail!("ImageUpscaleWithModel inputs of the wrong types") };
    ensure!(img.c == 3, "a picture of {} channels", img.c);
    let up = {
        let mut slot = m.handle.lock().unwrap();
        if slot.is_none() {
            *slot = Some(ctx.engine.open_upscaler(&m.path)?);
        }
        slot.clone().unwrap()
    };
    let s = up.scale();
    let per = img.h * img.w * 3;
    let mut data = Vec::with_capacity(img.b * per * s * s);
    for b in 0..img.b {
        let out = up.run(&img.data[b * per..(b + 1) * per], img.h, img.w)?;
        data.extend(out.iter().map(|v| v.clamp(0.0, 1.0)));
    }
    NodeOut::v(vec![Value::Image(Arc::new(Image { data, b: img.b, h: img.h * s, w: img.w * s, c: 3 }))])
}

// ---- conditioning ----------------------------------------------------------------------------

fn def_encode(_: &Env) -> Json {
    D { name: "CLIPTextEncode", display: "CLIP Text Encode (Prompt)", category: "model/conditioning",
        required: vec![("text", json!(["STRING", {"multiline": true, "dynamicPrompts": true, "tooltip": "The text to be encoded."}])), ("clip", json!(["CLIP", {"tooltip": "The CLIP model used for encoding the text."}]))],
        optional: vec![], outputs: vec![("CONDITIONING", "CONDITIONING")], output_node: false,
        description: "Encodes a text prompt using a CLIP model into an embedding that can be used to guide the diffusion model towards generating specific images." }.json()
}
pub fn text_of(ctx: &Ctx, clip: &Clip) -> Result<Arc<dyn Text>> {
    let mut slot = clip.handle.lock().unwrap();
    if slot.is_none() {
        *slot = Some(if clip.extra.is_empty() {
            ctx.engine.open_text(&clip.path, &clip.target)?
        } else {
            let paths: Vec<_> = std::iter::once(clip.path.clone()).chain(clip.extra.iter().cloned()).collect();
            ctx.engine.open_text_set(&paths, &clip.target)?
        });
    }
    Ok(slot.clone().unwrap())
}
/// The identity autoencoder of models that work on pictures directly: 3 channels, no scaling.
struct PixelSpace;
impl VaeCodec for PixelSpace {
    fn info(&self) -> (usize, usize, usize) {
        (3, 1, 1)
    }
    fn decode(&self, latent: &[f32], _: usize, _: usize, _: usize) -> Result<Vec<f32>> {
        Ok(latent.to_vec())
    }
    fn encode(&self, pixels: &[f32], _: usize, _: usize, _: usize) -> Result<Vec<f32>> {
        Ok(pixels.to_vec())
    }
}
pub fn vae_of(ctx: &Ctx, vae: &Vae) -> Result<Arc<dyn VaeCodec>> {
    let mut slot = vae.handle.lock().unwrap();
    if slot.is_none() {
        *slot = Some(if vae.path.as_os_str() == "pixel_space" { Arc::new(PixelSpace) } else { ctx.engine.open_vae(&vae.path)? });
    }
    Ok(slot.clone().unwrap())
}
fn run_encode(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Clip(clip) = i.get("clip")? else { bail!("clip is not a CLIP") };
    let e = text_of(ctx, clip)?.encode(i.str("text")?)?;
    let mut item = CondItem::new(e.data, e.rows, e.width);
    item.pooled = e.pooled;
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(vec![item])))])
}

fn def_zero(_: &Env) -> Json {
    D { name: "ConditioningZeroOut", display: "ConditioningZeroOut", category: "model/conditioning/transform",
        required: vec![("conditioning", typed("CONDITIONING"))], optional: vec![], outputs: vec![("CONDITIONING", "CONDITIONING")], output_node: false, description: "" }.json()
}
fn run_zero(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Cond(c) = i.get("conditioning")? else { bail!("not a conditioning") };
    let items = c.0.iter().map(|x| {
        let mut z = x.clone();
        z.data = vec![0.0; x.data.len()];
        z.pooled = x.pooled.as_ref().map(|p| vec![0.0; p.len()]);
        z
    }).collect();
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(items)))])
}

fn def_combine(_: &Env) -> Json {
    D { name: "ConditioningCombine", display: "Conditioning (Combine)", category: "model/conditioning",
        required: vec![("conditioning_1", typed("CONDITIONING")), ("conditioning_2", typed("CONDITIONING"))], optional: vec![], outputs: vec![("CONDITIONING", "CONDITIONING")], output_node: false, description: "" }.json()
}
fn run_combine(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Cond(a), Value::Cond(b)) = (i.get("conditioning_1")?, i.get("conditioning_2")?) else { bail!("not conditionings") };
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(a.0.iter().chain(b.0.iter()).cloned().collect())))])
}

fn def_guidance(_: &Env) -> Json {
    D { name: "FluxGuidance", display: "FluxGuidance", category: "model/conditioning/flux",
        required: vec![("conditioning", typed("CONDITIONING")), ("guidance", float(3.5, 0.0, 100.0, 0.1))], optional: vec![], outputs: vec![("CONDITIONING", "CONDITIONING")], output_node: false, description: "" }.json()
}
fn run_guidance(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Cond(c) = i.get("conditioning")? else { bail!("not a conditioning") };
    let g = i.float("guidance")? as f32;
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(c.0.iter().map(|x| CondItem { guidance: Some(g), ..x.clone() }).collect())))])
}

fn def_reference(_: &Env) -> Json {
    D { name: "ReferenceLatent", display: "ReferenceLatent", category: "advanced/conditioning/edit_models",
        required: vec![("conditioning", typed("CONDITIONING"))], optional: vec![("latent", typed("LATENT"))], outputs: vec![("CONDITIONING", "CONDITIONING")], output_node: false,
        description: "Sets a picture's latent as a reference the model sees beside the one it makes." }.json()
}
fn run_reference(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Cond(c) = i.get("conditioning")? else { bail!("not a conditioning") };
    let Some(Value::Latent(l)) = opt(i, "latent") else { return NodeOut::v(vec![Value::Cond(c.clone())]) };
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(c.0.iter().map(|x| {
        let mut y = x.clone();
        y.refs.push(l.clone());
        y
    }).collect())))])
}

// ---- empty latents ---------------------------------------------------------------------------

fn size_inputs(i: &Inputs, scale: usize) -> Result<(usize, usize, usize)> {
    let (w, h, b) = (i.int("width")? as usize, i.int("height")? as usize, i.int("batch_size")? as usize);
    ensure!(w >= scale && h >= scale, "a size below {scale}");
    Ok((w / scale, h / scale, b))
}

fn def_empty(_: &Env) -> Json {
    D { name: "EmptyLatentImage", display: "Empty Latent Image", category: "model/latent",
        required: vec![("width", int_step(512, 16, 16384, 8)), ("height", int_step(512, 16, 16384, 8)), ("batch_size", int(1, 1, 4096))],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "Create a new batch of empty latent images to be denoised via sampling." }.json()
}
/// 4 channels at an eighth of the size, as the Stable Diffusion models take.
fn run_empty(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (lw, lh, b) = size_inputs(i, 8)?;
    NodeOut::v(vec![Value::Latent(Arc::new(Latent::new(vec![0.0; b * 4 * lh * lw], b, 4, 1, lh, lw)))])
}
fn def_empty_sd3(_: &Env) -> Json {
    D { name: "EmptySD3LatentImage", display: "EmptySD3LatentImage", category: "model/latent/stable diffusion",
        required: vec![("width", int_step(1024, 16, 16384, 16)), ("height", int_step(1024, 16, 16384, 16)), ("batch_size", int(1, 1, 4096))],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
/// 16 channels at an eighth of the size (SD3, Z-Image, Qwen-Image, Krea-2).
fn run_empty_sd3(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (lw, lh, b) = size_inputs(i, 8)?;
    NodeOut::v(vec![Value::Latent(Arc::new(Latent::new(vec![0.0; b * 16 * lh * lw], b, 16, 1, lh, lw)))])
}
fn def_empty_flux2(_: &Env) -> Json {
    D { name: "EmptyFlux2LatentImage", display: "EmptyFlux2LatentImage", category: "model/latent/flux",
        required: vec![("width", int_step(1024, 16, 16384, 16)), ("height", int_step(1024, 16, 16384, 16)), ("batch_size", int(1, 1, 4096))],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
/// 128 channels at a sixteenth of the size (FLUX.2's autoencoder packs 2x2 of its 32).
fn run_empty_flux2(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (lw, lh, b) = size_inputs(i, 16)?;
    NodeOut::v(vec![Value::Latent(Arc::new(Latent::new(vec![0.0; b * 128 * lh * lw], b, 128, 1, lh, lw)))])
}
fn def_empty_video(_: &Env) -> Json {
    D { name: "EmptyHunyuanLatentVideo", display: "EmptyHunyuanLatentVideo", category: "model/latent/video",
        required: vec![("width", int_step(848, 16, 16384, 16)), ("height", int_step(480, 16, 16384, 16)), ("length", int_step(25, 1, 16384, 4)), ("batch_size", int(1, 1, 4096))],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
/// 16 channels, (length - 1) / 4 + 1 latent frames, an eighth of the size (Wan 2.1, Hunyuan video).
fn run_empty_video(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (lw, lh, b) = (i.int("width")? as usize / 8, i.int("height")? as usize / 8, i.int("batch_size")? as usize);
    let t = (i.int("length")? as usize - 1) / 4 + 1;
    NodeOut::v(vec![Value::Latent(Arc::new(Latent::new(vec![0.0; b * 16 * t * lh * lw], b, 16, t, lh, lw)))])
}

// ---- the autoencoder ---------------------------------------------------------------------------

fn def_encode_vae(_: &Env) -> Json {
    D { name: "VAEEncode", display: "VAE Encode", category: "model/latent",
        required: vec![("pixels", typed("IMAGE")), ("vae", typed("VAE"))], optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "Encodes pixel space images into latent space images." }.json()
}

/// Crops a picture batch to multiples of `m` (centred), as the encode nodes do.
pub fn crop_to_multiple(img: &Image, m: usize) -> Image {
    let (h, w) = (img.h / m * m, img.w / m * m);
    let (y0, x0) = ((img.h - h) / 2, (img.w - w) / 2);
    let mut data = Vec::with_capacity(img.b * h * w * img.c);
    for b in 0..img.b {
        for y in 0..h {
            let s = ((b * img.h + y0 + y) * img.w + x0) * img.c;
            data.extend_from_slice(&img.data[s..s + w * img.c]);
        }
    }
    Image { data, b: img.b, h, w, c: img.c }
}

/// `[b][h][w][3]` in 0..1 to the codec's `[3][frames][h][w]` in -1..1 for a run of `frames` pictures from `first`.
fn to_codec(img: &Image, first: usize, frames: usize) -> Vec<f32> {
    let mut out = vec![0f32; 3 * frames * img.h * img.w];
    for f in 0..frames {
        for p in 0..img.h * img.w {
            for c in 0..3 {
                out[(c * frames + f) * img.h * img.w + p] = img.data[((first + f) * img.h * img.w + p) * img.c + c.min(img.c - 1)] * 2.0 - 1.0;
            }
        }
    }
    out
}

pub fn encode_pictures(codec: &dyn VaeCodec, img: &Image) -> Result<Latent> {
    let (z, scale, ts) = codec.info();
    let img = crop_to_multiple(img, scale);
    ensure!(img.h > 0 && img.w > 0, "a picture smaller than the autoencoder's scale of {scale}");
    if ts > 1 {
        // a batch of pictures is a clip: 1 + ts * k frames
        let frames = 1 + (img.b - 1) / ts * ts;
        let l = codec.encode(&to_codec(&img, 0, frames), frames, img.h, img.w)?;
        let lt = (frames - 1) / ts + 1;
        return Ok(Latent::new(l, 1, z, lt, img.h / scale, img.w / scale));
    }
    let mut data = vec![];
    for b in 0..img.b {
        data.extend(codec.encode(&to_codec(&img, b, 1), 1, img.h, img.w)?);
    }
    Ok(Latent::new(data, img.b, z, 1, img.h / scale, img.w / scale))
}

fn run_encode_vae(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Image(img), Value::Vae(vae)) = (i.get("pixels")?, i.get("vae")?) else { bail!("VAEEncode inputs of the wrong types") };
    (ctx.release_text)();
    let codec = vae_of(ctx, vae)?;
    NodeOut::v(vec![Value::Latent(Arc::new(encode_pictures(codec.as_ref(), img)?))])
}

fn def_decode(_: &Env) -> Json {
    D { name: "VAEDecode", display: "VAE Decode", category: "model/latent",
        required: vec![("samples", json!(["LATENT", {"tooltip": "The latent to be decoded."}])), ("vae", json!(["VAE", {"tooltip": "The VAE model used for decoding the latent."}]))],
        optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "Decodes latent images back into pixel space images." }.json()
}
fn def_decode_tiled(_: &Env) -> Json {
    D { name: "VAEDecodeTiled", display: "VAE Decode (Tiled)", category: "model/latent",
        required: vec![("samples", typed("LATENT")), ("vae", typed("VAE")), ("tile_size", int_step(512, 64, 4096, 32)), ("overlap", int_step(64, 0, 4096, 32)), ("temporal_size", int_step(64, 8, 4096, 4)), ("temporal_overlap", int_step(8, 4, 4096, 4))],
        optional: vec![], outputs: vec![("IMAGE", "IMAGE")], output_node: false, description: "The engine decodes the whole latent at once; the tile sizes are read and not needed." }.json()
}
pub fn decode_latent(codec: &dyn VaeCodec, lat: &Latent) -> Result<Image> {
    let per = lat.per();
    let mut data = vec![];
    let (mut oh, mut ow, mut of) = (0, 0, 0);
    for b in 0..lat.b {
        let px = codec.decode(&lat.data[b * per..(b + 1) * per], lat.t, lat.h, lat.w)?;
        let (_, scale, ts) = codec.info();
        of = 1 + ts * (lat.t - 1);
        oh = lat.h * scale;
        ow = lat.w * scale;
        // [3][frames][h][w] in -1..1 to [frames][h][w][3] in 0..1
        let start = data.len();
        data.resize(start + of * oh * ow * 3, 0.0f32);
        for c in 0..3 {
            for f in 0..of {
                for p in 0..oh * ow {
                    data[start + (f * oh * ow + p) * 3 + c] = ((px[(c * of + f) * oh * ow + p] + 1.0) / 2.0).clamp(0.0, 1.0);
                }
            }
        }
    }
    Ok(Image { data, b: lat.b * of, h: oh, w: ow, c: 3 })
}
fn run_decode(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Latent(lat), Value::Vae(vae)) = (i.get("samples")?, i.get("vae")?) else { bail!("VAEDecode inputs of the wrong types") };
    (ctx.release_text)();
    let codec = vae_of(ctx, vae)?;
    let (z, _, _) = codec.info();
    ensure!(lat.c == z, "the autoencoder has {z} latent channels, the latent has {}", lat.c);
    NodeOut::v(vec![Value::Image(Arc::new(decode_latent(codec.as_ref(), lat)?))])
}

// ---- masks on latents, inpainting --------------------------------------------------------------

fn def_noise_mask(_: &Env) -> Json {
    D { name: "SetLatentNoiseMask", display: "Set Latent Noise Mask", category: "model/latent/inpaint",
        required: vec![("samples", typed("LATENT")), ("mask", typed("MASK"))], optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
/// The first mask of a batch at the latent's size.
pub fn mask_at(mask: &Image, lh: usize, lw: usize) -> Vec<f32> {
    resample::resize(&mask.data[..mask.h * mask.w], 1, mask.h, mask.w, lh, lw, Method::Bilinear)
}
fn run_noise_mask(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Latent(l), Value::Mask(m)) = (i.get("samples")?, i.get("mask")?) else { bail!("SetLatentNoiseMask inputs of the wrong types") };
    let nm = Arc::new(mask_at(m, l.h, l.w));
    NodeOut::v(vec![Value::Latent(Arc::new(Latent { data: l.data.clone(), noise_mask: Some(nm), ..Latent::new(vec![], l.b, l.c, l.t, l.h, l.w) }))])
}

/// The mask grown by a square kernel of `grow` pixels: the rounded mask summed over a grow x grow
/// window that starts `grow / 2` pixels before each pixel, clamped to 0..1.
pub fn grow_square(mask: &[f32], h: usize, w: usize, grow: usize) -> Vec<f32> {
    let pad = grow / 2;
    let r: Vec<f32> = mask.iter().map(|v| v.round_ties_even()).collect();
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for dy in 0..grow {
                for dx in 0..grow {
                    let (yy, xx) = (y as isize + dy as isize - pad as isize, x as isize + dx as isize - pad as isize);
                    if yy >= 0 && xx >= 0 && (yy as usize) < h && (xx as usize) < w {
                        s += r[yy as usize * w + xx as usize];
                    }
                }
            }
            out[y * w + x] = s.clamp(0.0, 1.0);
        }
    }
    out
}

fn def_encode_inpaint(_: &Env) -> Json {
    D { name: "VAEEncodeForInpaint", display: "VAE Encode (for Inpainting)", category: "model/latent/inpaint",
        required: vec![("pixels", typed("IMAGE")), ("vae", typed("VAE")), ("mask", typed("MASK")), ("grow_mask_by", int(6, 0, 64))], optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
fn run_encode_inpaint(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Image(img), Value::Vae(vae), Value::Mask(m)) = (i.get("pixels")?, i.get("vae")?, i.get("mask")?) else { bail!("VAEEncodeForInpaint inputs of the wrong types") };
    let codec = vae_of(ctx, vae)?;
    let (_, scale, _) = codec.info();
    let mask_full = resample::resize(&m.data[..m.h * m.w], 1, m.h, m.w, img.h, img.w, Method::Bilinear);
    let grown = if i.int("grow_mask_by")? > 0 { grow_square(&mask_full, img.h, img.w, i.int("grow_mask_by")? as usize) } else { mask_full.iter().map(|v| v.round_ties_even()).collect() };
    // the masked part is greyed out, the encoder sees the rest
    let mut px = Image { data: img.data.clone(), b: img.b, h: img.h, w: img.w, c: img.c };
    for b in 0..px.b {
        for p in 0..px.h * px.w {
            let keep = 1.0 - mask_full[p].round_ties_even();
            for c in 0..px.c {
                let v = &mut px.data[(b * px.h * px.w + p) * px.c + c];
                *v = (*v - 0.5) * keep + 0.5;
            }
        }
    }
    (ctx.release_text)();
    let mut lat = encode_pictures(codec.as_ref(), &px)?;
    let cropped = crop_to_multiple(&Image { data: grown.clone(), b: 1, h: img.h, w: img.w, c: 1 }, scale);
    lat.noise_mask = Some(Arc::new(resample::resize(&cropped.data, 1, cropped.h, cropped.w, lat.h, lat.w, Method::Bilinear)));
    NodeOut::v(vec![Value::Latent(Arc::new(lat))])
}

fn def_inpaint_cond(_: &Env) -> Json {
    D { name: "InpaintModelConditioning", display: "InpaintModelConditioning", category: "model/conditioning/inpaint",
        required: vec![("positive", typed("CONDITIONING")), ("negative", typed("CONDITIONING")), ("vae", typed("VAE")), ("pixels", typed("IMAGE")), ("mask", typed("MASK")), ("noise_mask", json!(["BOOLEAN", {"default": true}]))],
        optional: vec![], outputs: vec![("CONDITIONING", "positive"), ("CONDITIONING", "negative"), ("LATENT", "latent")], output_node: false, description: "" }.json()
}
fn run_inpaint_cond(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Cond(pos), Value::Cond(neg), Value::Vae(vae), Value::Image(img), Value::Mask(m)) = (i.get("positive")?, i.get("negative")?, i.get("vae")?, i.get("pixels")?, i.get("mask")?) else { bail!("InpaintModelConditioning inputs of the wrong types") };
    let codec = vae_of(ctx, vae)?;
    let (_, scale, _) = codec.info();
    let img = crop_to_multiple(img, scale);
    let mask = resample::resize(&m.data[..m.h * m.w], 1, m.h, m.w, img.h, img.w, Method::Bilinear);
    let mut masked = Image { data: img.data.clone(), b: img.b, h: img.h, w: img.w, c: img.c };
    for b in 0..masked.b {
        for p in 0..masked.h * masked.w {
            let keep = 1.0 - mask[p].round_ties_even();
            for c in 0..masked.c {
                let v = &mut masked.data[(b * masked.h * masked.w + p) * masked.c + c];
                *v = (*v - 0.5) * keep + 0.5;
            }
        }
    }
    (ctx.release_text)();
    let concat = encode_pictures(codec.as_ref(), &masked)?;
    let mut orig = encode_pictures(codec.as_ref(), &img)?;
    let lm = resample::resize(&mask, 1, img.h, img.w, orig.h, orig.w, Method::Bilinear);
    if i.0.get("noise_mask").map_or(true, |v| matches!(v, Value::Bool(true))) {
        orig.noise_mask = Some(Arc::new(lm.clone()));
    }
    // what an inpainting model concatenates to its input: the mask, then the masked picture's latent
    let mut cat = lm.clone();
    cat.extend_from_slice(&concat.data[..concat.per()]);
    let cat = Arc::new(cat);
    let with = |c: &Cond| Cond(c.0.iter().map(|x| CondItem { concat: Some((cat.clone(), 1 + concat.c)), ..x.clone() }).collect());
    NodeOut::v(vec![Value::Cond(Arc::new(with(pos))), Value::Cond(Arc::new(with(neg))), Value::Latent(Arc::new(orig))])
}

// ---- latent upscale ----------------------------------------------------------------------------

const METHODS: &[&str] = &["nearest-exact", "bilinear", "area", "bicubic", "bislerp"];

fn upscale_latent(l: &Latent, dh: usize, dw: usize, m: Method, center: bool) -> Latent {
    let planes = l.b * l.c * l.t;
    let (data, h, w) = if center { resample::center_crop(&l.data, planes, l.h, l.w, dh, dw) } else { (l.data.clone(), l.h, l.w) };
    let out = resample::resize(&data, planes, h, w, dh, dw, m);
    Latent::new(out, l.b, l.c, l.t, dh, dw)
}

fn def_latent_up(_: &Env) -> Json {
    D { name: "LatentUpscale", display: "Upscale Latent", category: "model/latent",
        required: vec![("samples", typed("LATENT")), ("upscale_method", combo(METHODS.iter().map(|s| s.to_string()).collect())), ("width", int_step(512, 0, 16384, 8)), ("height", int_step(512, 0, 16384, 8)), ("crop", combo(vec!["disabled".into(), "center".into()]))],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
fn run_latent_up(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Latent(l) = i.get("samples")? else { bail!("not a latent") };
    let (mut w, mut h) = (i.int("width")? as usize, i.int("height")? as usize);
    if w == 0 && h == 0 {
        return NodeOut::v(vec![Value::Latent(l.clone())]);
    }
    // the sides are at least 64 pixels; a side of 0 follows the other so that the shape is kept
    if w == 0 {
        h = h.max(64);
        w = (((l.w * h) as f64 / l.h as f64).round() as usize).max(64);
    } else if h == 0 {
        w = w.max(64);
        h = (((l.h * w) as f64 / l.w as f64).round() as usize).max(64);
    } else {
        w = w.max(64);
        h = h.max(64);
    }
    let (dw, dh) = (w / 8, h / 8);
    NodeOut::v(vec![Value::Latent(Arc::new(upscale_latent(l, dh, dw, Method::parse(i.str("upscale_method")?)?, i.str("crop")? == "center")))])
}
fn def_latent_up_by(_: &Env) -> Json {
    D { name: "LatentUpscaleBy", display: "Upscale Latent By", category: "model/latent",
        required: vec![("samples", typed("LATENT")), ("upscale_method", combo(METHODS.iter().map(|s| s.to_string()).collect())), ("scale_by", float(1.5, 0.01, 8.0, 0.01))],
        optional: vec![], outputs: vec![("LATENT", "LATENT")], output_node: false, description: "" }.json()
}
fn run_latent_up_by(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Latent(l) = i.get("samples")? else { bail!("not a latent") };
    let s = i.float("scale_by")?;
    let (dw, dh) = (((l.w as f64 * s).round() as usize).max(1), ((l.h as f64 * s).round() as usize).max(1));
    NodeOut::v(vec![Value::Latent(Arc::new(upscale_latent(l, dh, dw, Method::parse(i.str("upscale_method")?)?, false)))])
}
