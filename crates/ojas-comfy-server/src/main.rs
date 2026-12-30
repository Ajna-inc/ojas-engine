use anyhow::{bail, Result};
use ojas_comfy_server::engine::{ffi::Ffi, mock::Mock, Engine};
use ojas_comfy_server::nodes::Env;
use ojas_comfy_server::server::{serve, Config};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

const HELP: &str = "ojas-comfy-server (the server of the app): ComfyUI's HTTP/WebSocket protocol on the Ojas engine

  --listen ADDR        address (127.0.0.1)
  --port N             port (8188)
  --frontend DIR       the ComfyUI frontend's static files (the comfyui-frontend-package 'static' folder)
  --models DIR         a models folder with diffusion_models/, text_encoders/, vae/, loras/ ... (repeatable)
  --output DIR  --input DIR  --temp DIR  --user DIR
  --lib FILE           libojas_ffi.so (default: next to this program, then the loader's path)
  --clip-merges FILE   CLIP's merges.txt (the Stable Diffusion tokenizer)
  --tokenizer DIR      the Qwen tokenizer files (vocab.json, merges.txt, tokenizer_config.json)
  --device N           CUDA device (0)
  --default-workflow F a workflow JSON served as /default_workflow
  --templates DIR      a folder served under /templates (repeatable; the workflow-templates packages)
  --allow-external     let the page call other hosts (default: only this server)
  --mock               a stand-in engine (protocol tests; makes no real pictures)";

#[tokio::main]
async fn main() -> Result<()> {
    let mut a = std::env::args().skip(1);
    let mut cfg = Config::default();
    let (mut lib, mut tok, mut device, mut mock) = (None::<PathBuf>, None::<PathBuf>, 0i32, false);
    let mut merges: Option<PathBuf> = None;
    let mut models: Vec<PathBuf> = vec![];
    let (mut output, mut input, mut temp) = (PathBuf::from("output"), PathBuf::from("input"), PathBuf::from("temp"));
    while let Some(k) = a.next() {
        let mut val = || a.next().ok_or_else(|| anyhow::anyhow!("{k} needs a value"));
        match k.as_str() {
            "--listen" => cfg.listen = val()?,
            "--port" => cfg.port = val()?.parse()?,
            "--frontend" => cfg.frontend = Some(val()?.into()),
            "--models" => models.push(val()?.into()),
            "--output" => output = val()?.into(),
            "--input" => input = val()?.into(),
            "--temp" => temp = val()?.into(),
            "--user" => cfg.user = val()?.into(),
            "--lib" => lib = Some(val()?.into()),
            "--tokenizer" => tok = Some(val()?.into()),
            "--clip-merges" => merges = Some(val()?.into()),
            "--device" => device = val()?.parse()?,
            "--default-workflow" => cfg.default_workflow = Some(val()?.into()),
            "--templates" => cfg.templates.push(val()?.into()),
            "--mock" => mock = true,
            "--allow-external" => cfg.allow_external = true,
            "-h" | "--help" => return Ok(println!("{HELP}")),
            other => bail!("unknown argument {other}\n{HELP}"),
        }
    }
    let engine: Arc<dyn Engine> = if mock {
        Arc::new(Mock)
    } else {
        let lib = lib.unwrap_or_else(|| {
            let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("libojas_ffi.so")));
            beside.filter(|p| p.exists()).unwrap_or_else(|| "libojas_ffi.so".into())
        });
        let mut ffi = Ffi::open(&lib, tok, device)?;
        if let Some(p) = merges {
            ffi.set_clip_merges(p);
        }
        Arc::new(ffi)
    };
    let mut map: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for root in &models {
        for (folder, alias) in [("diffusion_models", "diffusion_models"), ("diffusion_models", "unet"), ("text_encoders", "text_encoders"), ("text_encoders", "clip"), ("vae", "vae"), ("checkpoints", "checkpoints"), ("loras", "loras"), ("controlnet", "controlnet"), ("upscale_models", "upscale_models"), ("clip_vision", "clip_vision"), ("model_patches", "model_patches"), ("latent_upscale_models", "latent_upscale_models")] {
            let d = root.join(alias);
            if d.is_dir() {
                map.entry(folder.into()).or_default().push(d);
            }
        }
    }
    for d in [&output, &input, &temp] {
        std::fs::create_dir_all(d)?;
    }
    let env = Env { output, input, temp, models: map };
    eprintln!("{}: engine {}", ojas_comfy_server::APP_NAME, engine.name());
    serve(cfg, env, engine).await
}
