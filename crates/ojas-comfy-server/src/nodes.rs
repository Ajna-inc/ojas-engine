//! The node registry: each node's definition (what `/object_info` reports) and what it runs.
//! The semantics are those of ComfyUI's public node documentation and observed behaviour; no
//! ComfyUI code is used.

use crate::engine::Engine;
use crate::sched;
use crate::value::*;
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub struct Env {
    pub output: PathBuf,
    pub input: PathBuf,
    pub temp: PathBuf,
    pub models: HashMap<String, Vec<PathBuf>>,
}

const MODEL_EXT: &[&str] = &["safetensors", "sft", "gguf", "ckpt", "pt", "pth", "bin"];

impl Env {
    /// Files of a model folder (and its aliases), as the names a combo offers.
    pub fn list(&self, folder: &str) -> Vec<String> {
        let mut out = vec![];
        for dir in self.models.get(folder).into_iter().flatten() {
            walk(dir, dir, &mut out, &|p| p.extension().and_then(|e| e.to_str()).map_or(false, |e| MODEL_EXT.contains(&e)));
        }
        out.sort();
        out.dedup();
        out
    }
    pub fn resolve(&self, folder: &str, name: &str) -> Result<PathBuf> {
        ensure!(!name.contains(".."), "a file name with '..'");
        for dir in self.models.get(folder).into_iter().flatten() {
            let p = dir.join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
        bail!("{name} is not in the {folder} folders")
    }
    pub fn list_videos(&self) -> Vec<String> {
        let mut out = vec![];
        walk(&self.input, &self.input, &mut out, &|p| {
            p.extension().and_then(|e| e.to_str()).map_or(false, |e| ["mp4", "webm", "mkv", "mov", "avi", "m4v"].contains(&e.to_lowercase().as_str()))
        });
        out.sort();
        out
    }
    pub fn list_images(&self) -> Vec<String> {
        let mut out = vec![];
        walk(&self.input, &self.input, &mut out, &|p| {
            p.extension().and_then(|e| e.to_str()).map_or(false, |e| ["png", "jpg", "jpeg", "webp", "bmp"].contains(&e.to_lowercase().as_str()))
        });
        out.sort();
        out
    }
}

pub(crate) fn walk(root: &Path, dir: &Path, out: &mut Vec<String>, keep: &dyn Fn(&Path) -> bool) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(root, &p, out, keep);
        } else if keep(&p) {
            if let Ok(rel) = p.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}

pub struct Ctx<'a> {
    pub engine: &'a dyn Engine,
    pub env: &'a Env,
    pub prompt_id: &'a str,
    pub node_id: &'a str,
    pub prompt: &'a Json,
    pub extra: &'a Json,
    pub interrupted: &'a AtomicBool,
    pub progress: &'a dyn Fn(u64, u64),
    /// Gives back the text encoders' device memory (a node about to load a larger model calls it).
    pub release_text: &'a dyn Fn(),
    /// Sends a preview picture (JPEG bytes) of the sampling in progress to the client that queued the prompt.
    pub preview: &'a dyn Fn(&[u8]),
    /// Sends a line of progress text for the node (shown beside its progress bar).
    pub text: &'a dyn Fn(&str),
}

pub struct Inputs(pub HashMap<String, Value>);

impl Inputs {
    pub fn int(&self, k: &str) -> Result<i64> {
        match self.0.get(k) {
            Some(Value::Int(i)) => Ok(*i),
            Some(Value::Float(f)) => Ok(*f as i64),
            _ => Err(anyhow!("input {k} is not an integer")),
        }
    }
    pub fn float(&self, k: &str) -> Result<f64> {
        match self.0.get(k) {
            Some(Value::Int(i)) => Ok(*i as f64),
            Some(Value::Float(f)) => Ok(*f),
            _ => Err(anyhow!("input {k} is not a number")),
        }
    }
    pub fn str(&self, k: &str) -> Result<&str> {
        match self.0.get(k) {
            Some(Value::Str(s)) => Ok(s),
            _ => Err(anyhow!("input {k} is not a string")),
        }
    }
    pub fn get(&self, k: &str) -> Result<&Value> {
        self.0.get(k).ok_or_else(|| anyhow!("input {k} is missing"))
    }
}

pub struct NodeOut {
    pub values: Vec<Value>,
    /// What the frontend shows for an output node: `{"images": [...]}`
    pub ui: Option<Json>,
}
impl NodeOut {
    pub(crate) fn v(values: Vec<Value>) -> Result<NodeOut> {
        Ok(NodeOut { values, ui: None })
    }
}

pub struct Spec {
    pub name: &'static str,
    pub def: fn(&Env) -> Json,
    pub run: fn(&Ctx, &Inputs) -> Result<NodeOut>,
    /// A key that changes when the node's result may change without its inputs changing
    /// (a file on disk); `None` when the inputs decide.
    pub stamp: Option<fn(&Env, &HashMap<String, Json>) -> String>,
}

// ---- definition helpers ----------------------------------------------------------------------

pub(crate) fn int(default: i64, min: i64, max: i64) -> Json {
    json!(["INT", {"default": default, "min": min, "max": max}])
}
pub(crate) fn int_step(default: i64, min: i64, max: i64, step: i64) -> Json {
    json!(["INT", {"default": default, "min": min, "max": max, "step": step}])
}
pub(crate) fn float(default: f64, min: f64, max: f64, step: f64) -> Json {
    json!(["FLOAT", {"default": default, "min": min, "max": max, "step": step}])
}
pub(crate) fn combo(options: Vec<String>) -> Json {
    json!([options])
}
/// A node definition recorded from a stock server's `/object_info` (`tools/record_defs.py`): for the
/// nodes whose inputs are dynamic (grow with links, change with a choice) and are not worth writing by hand.
pub(crate) fn rec(name: &str) -> Json {
    static T: std::sync::OnceLock<Json> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| serde_json::from_str(include_str!("defs.json")).expect("defs.json"));
    let mut d = t[name].clone();
    assert!(d.is_object(), "no recorded definition of {name}");
    d["python_module"] = json!("ojas_comfy_server");
    d
}
/// Replaces the choices of a recorded combo input (the recorded ones name the recording machine's files).
pub(crate) fn rec_choices(mut def: Json, input: &str, options: Vec<String>) -> Json {
    for sec in ["required", "optional"] {
        if let Some(spec) = def["input"][sec].get_mut(input) {
            match spec {
                Json::Array(a) if a.len() >= 2 && a[1].get("options").is_some() => a[1]["options"] = json!(options),
                _ => *spec = json!([options]),
            }
        }
    }
    def
}

pub(crate) fn typed(t: &str) -> Json {
    json!([t])
}

pub(crate) struct D {
    pub name: &'static str,
    pub display: &'static str,
    pub category: &'static str,
    pub required: Vec<(&'static str, Json)>,
    pub optional: Vec<(&'static str, Json)>,
    pub outputs: Vec<(&'static str, &'static str)>,
    pub output_node: bool,
    pub description: &'static str,
}

impl D {
    pub(crate) fn json(self) -> Json {
        let mut input = serde_json::Map::new();
        let mut order = serde_json::Map::new();
        let mut section = |label: &str, items: &[(&'static str, Json)]| {
            if items.is_empty() {
                return;
            }
            let m: serde_json::Map<String, Json> = items.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
            input.insert(label.into(), Json::Object(m));
            order.insert(label.into(), json!(items.iter().map(|(k, _)| *k).collect::<Vec<_>>()));
        };
        section("required", &self.required);
        section("optional", &self.optional);
        if self.output_node {
            input.insert("hidden".into(), json!({"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}));
            order.insert("hidden".into(), json!(["prompt", "extra_pnginfo"]));
        }
        json!({
            "input": input,
            "input_order": order,
            "is_input_list": false,
            "output": self.outputs.iter().map(|o| o.0).collect::<Vec<_>>(),
            "output_is_list": self.outputs.iter().map(|_| false).collect::<Vec<_>>(),
            "output_name": self.outputs.iter().map(|o| o.1).collect::<Vec<_>>(),
            "name": self.name,
            "display_name": self.display,
            "description": self.description,
            "python_module": "ojas_comfy_server",
            "category": self.category,
            "output_node": self.output_node,
            "has_intermediate_output": false,
            "search_aliases": [],
        })
    }
}

// ---- the registry ----------------------------------------------------------------------------

pub fn registry() -> BTreeMap<&'static str, Spec> {
    let mut specs = vec![
        Spec { name: "SaveImage", def: def_save, run: run_save, stamp: None },
        Spec { name: "PreviewImage", def: def_preview, run: run_preview, stamp: None },
        Spec { name: "LoadImage", def: def_load_image, run: run_load_image, stamp: Some(stamp_image) },
    ];
    specs.extend(crate::nodes_model::specs());
    specs.extend(crate::sampling::specs());
    specs.extend(crate::nodes_image::specs());
    specs.extend(crate::nodes_glue::specs());
    specs.extend(crate::nodes_logic::specs());
    specs.extend(crate::nodes_video::specs());
    specs.extend(crate::nodes_extra::specs());
    specs.extend(crate::nodes_ext::specs());
    specs.extend(crate::nodes_av::specs());
    specs.into_iter().map(|s| (s.name, s)).collect()
}

pub(crate) fn stamp_file(env: &Env, inputs: &HashMap<String, Json>) -> String {
    // the file's size and mtime, so a replaced weights file is not served from the cache
    let mut s = String::new();
    for (k, v) in inputs {
        let folder = match k.as_str() {
            "unet_name" => "diffusion_models",
            "clip_name" => "text_encoders",
            "vae_name" => "vae",
            "ckpt_name" => "checkpoints",
            "lora_name" => "loras",
            "control_net_name" => "controlnet",
            "model_name" => "upscale_models",
            _ => continue,
        };
        if let Some(name) = v.as_str() {
            if let Ok(p) = env.resolve(folder, name) {
                if let Ok(m) = std::fs::metadata(&p) {
                    s += &format!("{}:{:?}", m.len(), m.modified().ok());
                }
            }
        }
    }
    s
}

fn stamp_image(env: &Env, inputs: &HashMap<String, Json>) -> String {
    inputs.get("image").and_then(|v| v.as_str()).and_then(|n| std::fs::metadata(env.input.join(n)).ok()).map_or(String::new(), |m| format!("{}:{:?}", m.len(), m.modified().ok()))
}

fn def_save(_: &Env) -> Json {
    D { name: "SaveImage", display: "Save Image", category: "image",
        required: vec![("images", json!(["IMAGE", {"tooltip": "The images to save."}])), ("filename_prefix", json!(["STRING", {"default": "ComfyUI", "tooltip": "The prefix for the file to save."}]))],
        optional: vec![], outputs: vec![("IMAGE", "images")], output_node: true, description: "Saves the input images to your output directory." }.json()
}
fn def_preview(_: &Env) -> Json {
    D { name: "PreviewImage", display: "Preview Image", category: "image",
        required: vec![("images", typed("IMAGE"))], optional: vec![], outputs: vec![("IMAGE", "images")], output_node: true,
        description: "Preview the images without saving them to the output directory." }.json()
}

pub fn png_bytes(img: &Image, b: usize, metadata: &[(&str, String)]) -> Result<Vec<u8>> {
    let mut out = vec![];
    {
        let mut enc = png::Encoder::new(&mut out, img.w as u32, img.h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        for (k, v) in metadata {
            // tEXt is Latin-1; anything else (a prompt in Chinese, say) goes into an iTXt chunk
            if v.chars().all(|c| (c as u32) < 256) { enc.add_text_chunk(k.to_string(), v.clone())?; } else { enc.add_itxt_chunk(k.to_string(), v.clone())?; }
        }
        let mut wr = enc.write_header()?;
        let n = img.h * img.w * 3;
        // 255 * value, truncated, as the reference output is
        let bytes: Vec<u8> = img.data[b * n..(b + 1) * n].iter().map(|v| (v * 255.0).clamp(0.0, 255.0) as u8).collect();
        wr.write_image_data(&bytes)?;
    }
    Ok(out)
}

pub(crate) fn next_counter(dir: &Path, prefix: &str) -> u64 {
    let mut best = 0;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix(prefix).and_then(|r| r.strip_prefix('_')) {
                if let Some(num) = rest.split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse::<u64>().ok()) {
                    best = best.max(num);
                }
            }
        }
    }
    best + 1
}

pub(crate) fn save_images(ctx: &Ctx, img: &Image, dir: &Path, kind: &str, prefix: &str, with_meta: bool) -> Result<Json> {
    ensure!(!prefix.contains(".."), "a prefix with '..'");
    let (sub, base) = match prefix.rsplit_once('/') {
        Some((s, b)) => (s.to_string(), b.to_string()),
        None => (String::new(), prefix.to_string()),
    };
    let folder = dir.join(&sub);
    std::fs::create_dir_all(&folder)?;
    let mut meta = vec![];
    if with_meta {
        meta.push(("prompt", ctx.prompt.to_string()));
        if let Some(w) = ctx.extra.get("extra_pnginfo").and_then(|e| e.get("workflow")) {
            meta.push(("workflow", w.to_string()));
        }
    }
    let mut counter = next_counter(&folder, &base);
    let mut files = vec![];
    for b in 0..img.b {
        let name = format!("{base}_{counter:05}_.png");
        std::fs::write(folder.join(&name), png_bytes(img, b, &meta)?)?;
        files.push(json!({"filename": name, "subfolder": sub, "type": kind}));
        counter += 1;
    }
    Ok(json!({"images": files}))
}

fn run_save(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Image(img) = i.get("images")? else { bail!("not an image") };
    let ui = save_images(ctx, img, &ctx.env.output, "output", i.str("filename_prefix")?, true)?;
    Ok(NodeOut { values: vec![], ui: Some(ui) })
}
fn run_preview(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Image(img) = i.get("images")? else { bail!("not an image") };
    let tag = crate::new_id();
    let ui = save_images(ctx, img, &ctx.env.temp, "temp", &format!("ComfyUI_temp_{}", &tag[..5]), false)?;
    Ok(NodeOut { values: vec![], ui: Some(ui) })
}

fn def_load_image(env: &Env) -> Json {
    D { name: "LoadImage", display: "Load Image", category: "image",
        required: vec![("image", json!([env.list_images(), {"image_upload": true}]))], optional: vec![],
        outputs: vec![("IMAGE", "IMAGE"), ("MASK", "MASK")], output_node: false, description: "" }.json()
}
fn run_load_image(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let name = i.str("image")?;
    ensure!(!name.contains(".."), "a file name with '..'");
    let dynamic = image::load_from_memory(&std::fs::read(ctx.env.input.join(name))?)?;
    let has_alpha = dynamic.color().has_alpha();
    let img = dynamic.to_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut rgb = Vec::with_capacity(w * h * 3);
    let mut mask = Vec::with_capacity(w * h);
    for p in img.pixels() {
        rgb.extend(p.0[..3].iter().map(|v| *v as f32 / 255.0));
        mask.push(1.0 - p.0[3] as f32 / 255.0);
    }
    // a picture without alpha gives a 64x64 mask of zeros, whatever its size (as the reference does)
    let mask = if has_alpha { Image { data: mask, b: 1, h, w, c: 1 } } else { Image { data: vec![0.0; 64 * 64], b: 1, h: 64, w: 64, c: 1 } };
    NodeOut::v(vec![Value::Image(Arc::new(Image { data: rgb, b: 1, h, w, c: 3 })), Value::Mask(Arc::new(mask))])
}
