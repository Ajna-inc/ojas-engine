//! Loaders and patches the larger graphs use: text encoders of several files, vision encoders,
//! ControlNet, model patches, and small conditioning and latent nodes. The semantics are those of
//! ComfyUI's public node documentation and observed behaviour; no ComfyUI code is used.
//!
//! What a real engine does not run yet is refused where it matters, by name: a model patch the sampler
//! does not apply stops the sampling (`Model::patches`), a text encoder of several files is opened by
//! `Engine::open_text_set`. The stand-in engine accepts them so a graph's wiring can be run end to end.

use crate::nodes::*;
use crate::value::*;
use anyhow::{bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::sync::{Arc, Mutex};

macro_rules! recorded {
    ($n:literal) => {
        |_: &Env| rec($n)
    };
}

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "DualCLIPLoader", def: def_dual, run: run_dual, stamp: Some(stamp_clips) },
        Spec { name: "TripleCLIPLoader", def: def_triple, run: run_triple, stamp: Some(stamp_clips) },
        Spec { name: "CLIPTextEncodeSD3", def: def_encode_sd3, run: run_encode_sd3, stamp: None },
        Spec { name: "QuadrupleCLIPLoader", def: def_quad, run: run_quad, stamp: Some(stamp_clips) },
        Spec { name: "CLIPVisionLoader", def: def_clip_vision, run: run_clip_vision, stamp: Some(stamp_clips) },
        Spec { name: "CLIPVisionEncode", def: recorded!("CLIPVisionEncode"), run: run_clip_vision_encode, stamp: None },
        Spec { name: "ModelPatchLoader", def: def_patch_loader, run: run_patch_loader, stamp: Some(stamp_clips) },
        Spec { name: "ControlNetLoader", def: def_control_loader, run: run_control_loader, stamp: Some(stamp_clips) },
        Spec { name: "ControlNetApplyAdvanced", def: recorded!("ControlNetApplyAdvanced"), run: run_control_apply, stamp: None },
        Spec { name: "DualCFGGuider", def: recorded!("DualCFGGuider"), run: run_dual_guider, stamp: None },
        Spec { name: "CFGNorm", def: recorded!("CFGNorm"), run: run_cfg_norm, stamp: None },
        Spec { name: "DifferentialDiffusion", def: recorded!("DifferentialDiffusion"), run: run_diff_diffusion, stamp: None },
        Spec { name: "SkipLayerGuidanceDiTSimple", def: recorded!("SkipLayerGuidanceDiTSimple"), run: run_skip_layer, stamp: None },
        Spec { name: "ModelAttentionBackend", def: recorded!("ModelAttentionBackend"), run: run_attention_backend, stamp: None },
        Spec { name: "T5TokenizerOptions", def: recorded!("T5TokenizerOptions"), run: run_t5_options, stamp: None },
        Spec { name: "FluxKontextMultiReferenceLatentMethod", def: recorded!("FluxKontextMultiReferenceLatentMethod"), run: run_ref_method, stamp: None },
        Spec { name: "CLIPTextEncodeFlux", def: recorded!("CLIPTextEncodeFlux"), run: run_encode_flux, stamp: None },
        Spec { name: "TextEncodeQwenImageEditPlus", def: recorded!("TextEncodeQwenImageEditPlus"), run: run_qwen_edit, stamp: None },
        Spec { name: "TextEncodeQwenImageEdit", def: recorded!("TextEncodeQwenImageEdit"), run: run_qwen_edit, stamp: None },
        Spec { name: "EmptyHunyuanVideo15Latent", def: recorded!("EmptyHunyuanVideo15Latent"), run: run_empty_hy15, stamp: None },
        Spec { name: "EmptyChromaRadianceLatentImage", def: recorded!("EmptyChromaRadianceLatentImage"), run: run_empty_chroma, stamp: None },
        Spec { name: "EmptyLTXVLatentVideo", def: recorded!("EmptyLTXVLatentVideo"), run: run_empty_ltx, stamp: None },
        Spec { name: "LTXVConditioning", def: recorded!("LTXVConditioning"), run: run_ltx_conditioning, stamp: None },
        Spec { name: "TextGenerateV2", def: recorded!("TextGenerateV2"), run: run_text_generate, stamp: None },
    ]
}

/// The files a loader names, so that a replaced weights file is not served from the cache.
fn stamp_clips(env: &Env, inputs: &std::collections::HashMap<String, Json>) -> String {
    let mut s = String::new();
    for (k, v) in inputs {
        let folder = match k.as_str() {
            "clip_name1" | "clip_name2" | "clip_name3" | "clip_name4" => "text_encoders",
            "clip_name" => "clip_vision",
            "name" => "model_patches",
            "control_net_name" => "controlnet",
            _ => continue,
        };
        if let Some(Ok(m)) = v.as_str().map(|n| env.resolve(folder, n).and_then(|p| Ok(std::fs::metadata(p)?))) {
            s += &format!("{}:{:?}", m.len(), m.modified().ok());
        }
    }
    s
}

// ---- text encoders of several files -----------------------------------------------------------

fn def_multi(env: &Env, name: &str, n: usize) -> Json {
    let mut d = rec(name);
    for k in 1..=n {
        d = rec_choices(d, &format!("clip_name{k}"), env.list("text_encoders"));
    }
    d
}
fn def_dual(env: &Env) -> Json {
    def_multi(env, "DualCLIPLoader", 2)
}
fn def_triple(env: &Env) -> Json {
    let names = || combo(env.list("text_encoders"));
    D { name: "TripleCLIPLoader", display: "Load CLIP (Triple)", category: "model/loaders",
        required: vec![("clip_name1", names()), ("clip_name2", names()), ("clip_name3", names())], optional: vec![], outputs: vec![("CLIP", "CLIP")], output_node: false, description: "Recipes:\nsd3: clip-l, clip-g, t5" }.json()
}
fn def_quad(env: &Env) -> Json {
    def_multi(env, "QuadrupleCLIPLoader", 4)
}

/// The engine's name for a text-encoder set of a CLIP type.
fn set_target(ty: &str) -> String {
    match ty {
        "flux" => "flux1".into(),
        "sdxl" => "sdxl".into(),
        other => other.into(),
    }
}

fn load_set(ctx: &Ctx, i: &Inputs, n: usize, ty: &str) -> Result<NodeOut> {
    let mut paths = vec![];
    for k in 1..=n {
        paths.push(ctx.env.resolve("text_encoders", i.str(&format!("clip_name{k}"))?)?);
    }
    let path = paths.remove(0);
    NodeOut::v(vec![Value::Clip(Arc::new(Clip { path, extra: paths, target: set_target(ty), handle: Mutex::new(None) }))])
}
fn run_dual(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    load_set(ctx, i, 2, i.str("type")?)
}
fn run_triple(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // SD3's three: CLIP-L, CLIP-G and T5-XXL
    load_set(ctx, i, 3, "sd3")
}
fn run_quad(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // four encoders: HiDream's two CLIPs, T5 and Llama
    load_set(ctx, i, 4, "hidream")
}

fn run_t5_options(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // the minimum padding and length change only how many rows the T5 tokenizer pads to
    let Value::Clip(c) = i.get("clip")? else { bail!("clip is not a CLIP") };
    NodeOut::v(vec![Value::Clip(c.clone())])
}

// ---- vision encoders, model patches ------------------------------------------------------------

fn handle(ty: &'static str, path: std::path::PathBuf, tag: &str) -> Value {
    Value::Handle(Arc::new(Handle { ty, path, tag: tag.into() }))
}

fn def_clip_vision(env: &Env) -> Json {
    D { name: "CLIPVisionLoader", display: "Load CLIP Vision", category: "model/loaders",
        required: vec![("clip_name", combo(env.list("clip_vision")))], optional: vec![], outputs: vec![("CLIP_VISION", "CLIP_VISION")], output_node: false, description: "" }.json()
}
fn run_clip_vision(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![handle("CLIP_VISION", ctx.env.resolve("clip_vision", i.str("clip_name")?)?, "")])
}
fn run_clip_vision_encode(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Handle(h) = i.get("clip_vision")? else { bail!("clip_vision is not a CLIP vision model") };
    ensure!(ctx.engine.is_stand_in(), "the vision encoder {} is not run by the {} engine yet", h.path.display(), ctx.engine.name());
    NodeOut::v(vec![handle("CLIP_VISION_OUTPUT", h.path.clone(), i.str("crop").unwrap_or("center"))])
}

fn def_patch_loader(env: &Env) -> Json {
    D { name: "ModelPatchLoader", display: "Load Model Patch", category: "model/loaders",
        required: vec![("name", combo(env.list("model_patches")))], optional: vec![], outputs: vec![("MODEL_PATCH", "MODEL_PATCH")], output_node: false, description: "" }.json()
}
fn run_patch_loader(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![handle("MODEL_PATCH", ctx.env.resolve("model_patches", i.str("name")?)?, "")])
}

// ---- ControlNet -------------------------------------------------------------------------------

fn def_control_loader(env: &Env) -> Json {
    D { name: "ControlNetLoader", display: "Load ControlNet Model", category: "model/loaders",
        required: vec![("control_net_name", combo(env.list("controlnet")))], optional: vec![], outputs: vec![("CONTROL_NET", "CONTROL_NET")], output_node: false, description: "" }.json()
}
fn run_control_loader(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Control(Arc::new(ControlNet { path: ctx.env.resolve("controlnet", i.str("control_net_name")?)? }))])
}
fn run_control_apply(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Cond(pos), Value::Cond(neg), Value::Control(net), Value::Image(hint)) = (i.get("positive")?, i.get("negative")?, i.get("control_net")?, i.get("image")?) else {
        bail!("ControlNetApplyAdvanced inputs of the wrong types")
    };
    let (strength, start, end) = (i.float("strength")? as f32, i.float("start_percent")? as f32, i.float("end_percent")? as f32);
    let apply = |c: &Cond| -> Arc<Cond> {
        Arc::new(Cond(c.0.iter().map(|x| {
            let mut y = x.clone();
            if strength != 0.0 {
                y.controls.push((net.clone(), hint.clone(), strength, start, end));
            }
            y
        }).collect()))
    };
    NodeOut::v(vec![Value::Cond(apply(pos)), Value::Cond(apply(neg))])
}

// ---- model patches ----------------------------------------------------------------------------

fn patched(i: &Inputs, name: &str, strength: f32) -> Result<Model> {
    let Value::Model(m) = i.get("model")? else { bail!("model is not a MODEL") };
    let mut patches = m.patches.clone();
    patches.push((name.to_string(), strength));
    Ok(Model { family: m.family.clone(), dit: m.dit.clone(), sampling: m.sampling.clone(), loras: m.loras.clone(), cfg_norm: m.cfg_norm, patches })
}
fn run_cfg_norm(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Model(m) = i.get("model")? else { bail!("model is not a MODEL") };
    let pre = matches!(i.0.get("pre_cfg"), Some(Value::Bool(true)));
    let m = Model { family: m.family.clone(), dit: m.dit.clone(), sampling: m.sampling.clone(), loras: m.loras.clone(), cfg_norm: Some((i.float("strength")? as f32, pre)), patches: m.patches.clone() };
    NodeOut::v(vec![Value::Model(Arc::new(m))])
}
fn run_diff_diffusion(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let s = i.float("strength").unwrap_or(1.0) as f32;
    NodeOut::v(vec![Value::Model(Arc::new(patched(i, "DifferentialDiffusion", s)?))])
}
fn run_skip_layer(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    NodeOut::v(vec![Value::Model(Arc::new(patched(i, "SkipLayerGuidanceDiTSimple", 1.0)?))])
}
fn run_attention_backend(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // the backend changes how attention is computed, not what it computes
    let Value::Model(m) = i.get("model")? else { bail!("model is not a MODEL") };
    NodeOut::v(vec![Value::Model(m.clone())])
}

// ---- conditioning -----------------------------------------------------------------------------

fn run_ref_method(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Cond(c) = i.get("conditioning")? else { bail!("not a conditioning") };
    let methods = ["offset", "index", "uxo/uno", "index_timestep_zero", "index_timestep_zero_isolated", "index_timestep_zero_text_start"];
    let k = methods.iter().position(|m| *m == i.str("reference_latents_method").unwrap_or("offset")).unwrap_or(0) as f64;
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(c.0.iter().map(|x| {
        let mut y = x.clone();
        y.extra.retain(|(n, _)| n != "reference_latents_method");
        y.extra.push(("reference_latents_method".into(), k));
        y
    }).collect())))])
}

fn run_encode_flux(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Clip(clip) = i.get("clip")? else { bail!("clip is not a CLIP") };
    // CLIP-L's prompt makes the pooled vector, the T5 prompt the rows
    let (l, t5) = (i.str("clip_l")?, i.str("t5xxl")?);
    let e = crate::nodes_model::text_of(ctx, clip)?.encode_parts(l, l, t5)?;
    let mut item = CondItem::new(e.data, e.rows, e.width);
    item.pooled = e.pooled;
    item.guidance = Some(i.float("guidance")? as f32);
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(vec![item])))])
}

fn def_encode_sd3(_: &Env) -> Json {
    let text = || json!(["STRING", {"multiline": true, "dynamicPrompts": true}]);
    D { name: "CLIPTextEncodeSD3", display: "CLIP Text Encode (SD3)", category: "model/conditioning/stable diffusion",
        required: vec![("clip", typed("CLIP")), ("clip_l", text()), ("clip_g", text()), ("t5xxl", text()), ("empty_padding", json!([["none", "empty_prompt"], {"advanced": true}]))],
        optional: vec![], outputs: vec![("CONDITIONING", "CONDITIONING")], output_node: false, description: "" }.json()
}
fn run_encode_sd3(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Clip(clip) = i.get("clip")? else { bail!("clip is not a CLIP") };
    let (l, g, t5) = (i.str("clip_l")?, i.str("clip_g")?, i.str("t5xxl")?);
    // "none" leaves an empty prompt's rows out; this encoder always reads the empty prompt's
    ensure!(i.str("empty_padding").unwrap_or("none") == "empty_prompt" || ![l, g, t5].iter().any(|t| t.is_empty()) || ctx.engine.is_stand_in(),
        "CLIPTextEncodeSD3 with an empty prompt and empty_padding 'none' is not run by the {} engine yet (choose empty_prompt)", ctx.engine.name());
    let e = crate::nodes_model::text_of(ctx, clip)?.encode_parts(l, g, t5)?;
    let mut item = CondItem::new(e.data, e.rows, e.width);
    item.pooled = e.pooled;
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(vec![item])))])
}

fn run_qwen_edit(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Clip(clip) = i.get("clip")? else { bail!("clip is not a CLIP") };
    let pictures: Vec<&Arc<Image>> = ["image", "image1", "image2", "image3"].iter().filter_map(|k| match i.0.get(*k) { Some(Value::Image(p)) => Some(p), _ => None }).collect();
    let e = if pictures.is_empty() || ctx.engine.is_stand_in() {
        crate::nodes_model::text_of(ctx, clip)?.encode(i.str("prompt")?)?
    } else {
        // the encoder looks at each picture at 384 x 384 pixels of area, cut into patches
        ensure!(clip.target == "qwen-image" || clip.target == "qwen-image-edit", "the picture-aware text encoder is run for the Qwen-Image encoders only, not '{}'", clip.target);
        let pics: Vec<([usize; 3], Vec<f32>)> = pictures
            .iter()
            .map(|p| {
                let scale = ((384.0 * 384.0) / (p.w * p.h) as f64).sqrt();
                let (w, h) = (((p.w as f64 * scale).round() as usize).max(1), ((p.h as f64 * scale).round() as usize).max(1));
                let small = crate::nodes_image::scale_image(p, crate::resample::Method::Area, w, h, false);
                crate::qwenvl::patches(&small, 3136, 12845056)
            })
            .collect();
        let edit = Clip { path: clip.path.clone(), extra: clip.extra.clone(), target: "qwen-image-edit".into(), handle: Mutex::new(None) };
        let text = crate::nodes_model::text_of(ctx, if clip.target == "qwen-image-edit" { clip } else { &edit })?;
        text.encode_pictures(i.str("prompt")?, &pics)?
    };
    let mut item = CondItem::new(e.data, e.rows, e.width);
    item.pooled = e.pooled;
    // with an autoencoder the pictures also go in as reference latents
    if let Some(Value::Vae(vae)) = i.0.get("vae") {
        let codec = crate::nodes_model::vae_of(ctx, vae)?;
        for p in pictures {
            let (z, s, ts) = codec.info();
            let (h, w) = (p.h / s * s, p.w / s * s);
            ensure!(h > 0 && w > 0, "a picture smaller than the autoencoder's step");
            let mut px = vec![0f32; 3 * h * w];
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        px[(c * h + y) * w + x] = p.data[(y * p.w + x) * p.c + c] * 2.0 - 1.0;
                    }
                }
            }
            let lat = codec.encode(&px, 1, h, w)?;
            let _ = (z, ts);
            item.refs.push(Arc::new(Latent::new(lat, 1, codec.info().0, 1, h / s, w / s)));
        }
    }
    NodeOut::v(vec![Value::Cond(Arc::new(Cond(vec![item])))])
}

// ---- latents ----------------------------------------------------------------------------------

fn run_empty_hy15(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // 32 channels, (length - 1) / 4 + 1 frames, a sixteenth of the size
    let (w, h, b) = (i.int("width")? as usize / 16, i.int("height")? as usize / 16, i.int("batch_size")? as usize);
    let t = (i.int("length")? as usize - 1) / 4 + 1;
    NodeOut::v(vec![Value::Latent(Arc::new(Latent::new(vec![0.0; b * 32 * t * h * w], b, 32, t, h, w)))])
}
fn run_empty_chroma(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // a pixel-space model: 3 channels at the full size
    let (w, h, b) = (i.int("width")? as usize, i.int("height")? as usize, i.int("batch_size")? as usize);
    NodeOut::v(vec![Value::Latent(Arc::new(Latent::new(vec![0.0; b * 3 * h * w], b, 3, 1, h, w)))])
}

// ---- text generation --------------------------------------------------------------------------

fn run_text_generate(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Clip(clip) = i.get("clip")? else { bail!("clip is not a CLIP") };
    let max = i.int("max_length").unwrap_or(256).max(1) as usize;
    let text = ctx.engine.generate(&clip.path, i.str("prompt")?, max)?;
    NodeOut::v(vec![Value::Str(text)])
}

// ---- LTX video ----------------------------------------------------------------------------------

fn run_empty_ltx(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    // 128 channels, (length - 1) / 8 + 1 frames, a thirty-second of the size
    let (w, h, b) = (i.int("width")? as usize / 32, i.int("height")? as usize / 32, i.int("batch_size")? as usize);
    let t = (i.int("length")? as usize - 1) / 8 + 1;
    NodeOut::v(vec![Value::Latent(Arc::new(Latent::new(vec![0.0; b * 128 * t * h * w], b, 128, t, h, w)))])
}

fn run_ltx_conditioning(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Cond(pos), Value::Cond(neg)) = (i.get("positive")?, i.get("negative")?) else { bail!("not conditionings") };
    let fps = i.float("frame_rate")?;
    let tag = |c: &Cond| {
        Value::Cond(Arc::new(Cond(c.0.iter().map(|x| {
            let mut y = x.clone();
            y.extra.retain(|(n, _)| n != "frame_rate");
            y.extra.push(("frame_rate".into(), fps));
            y
        }).collect())))
    };
    NodeOut::v(vec![tag(pos), tag(neg)])
}

fn run_dual_guider(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let (Value::Model(m), Value::Cond(c1), Value::Cond(c2), Value::Cond(neg)) = (i.get("model")?, i.get("cond1")?, i.get("cond2")?, i.get("negative")?) else { bail!("DualCFGGuider inputs of the wrong types") };
    NodeOut::v(vec![Value::Guider(Arc::new(Guider {
        model: m.clone(),
        positive: c1.clone(),
        kind: GuiderKind::Dual { cond2: c2.clone(), negative: neg.clone(), cfg_conds: i.float("cfg_conds")? as f32, cfg_cond2_negative: i.float("cfg_cond2_negative")? as f32, nested: i.str("style")? == "nested" },
    }))])
}
