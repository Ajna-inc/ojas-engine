//! Video nodes: make a video from pictures (and sound), save it, load one, take it apart. Files are
//! Motion-JPEG AVI (see `video.rs`); the semantics of the nodes are those of ComfyUI's public node
//! documentation and observed behaviour, and no ComfyUI code is used.

use crate::nodes::*;
use crate::value::*;
use crate::video;
use anyhow::{bail, ensure, Result};
use serde_json::{json, Value as Json};
use std::sync::Arc;

macro_rules! recorded {
    ($n:literal) => {
        |_: &Env| rec($n)
    };
}

pub fn specs() -> Vec<Spec> {
    vec![
        Spec { name: "CreateVideo", def: recorded!("CreateVideo"), run: run_create, stamp: None },
        Spec { name: "SaveVideo", def: recorded!("SaveVideo"), run: run_save, stamp: None },
        Spec { name: "LoadVideo", def: def_load, run: run_load, stamp: Some(stamp_video) },
        Spec { name: "GetVideoComponents", def: recorded!("GetVideoComponents"), run: run_components, stamp: None },
    ]
}

/// A zero-length sound counts as no sound.
fn real_audio(a: &Option<Arc<Audio>>) -> Option<Arc<Audio>> {
    a.clone().filter(|a| a.samples > 0)
}

fn run_create(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Image(frames) = i.get("images")? else { bail!("images is not a picture batch") };
    let audio = match i.0.get("audio") {
        Some(Value::Audio(a)) => Some(a.clone()),
        _ => None,
    };
    NodeOut::v(vec![Value::Video(Arc::new(Video { frames: frames.clone(), fps: i.float("fps")?, audio: real_audio(&audio) }))])
}

fn run_save(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Video(v) = i.get("video")? else { bail!("video is not a video") };
    let prefix = i.str("filename_prefix")?;
    ensure!(!prefix.contains(".."), "a prefix with '..'");
    let (sub, base) = match prefix.rsplit_once('/') {
        Some((s, b)) => (s.to_string(), b.to_string()),
        None => (String::new(), prefix.to_string()),
    };
    let dir = ctx.env.output.join(&sub);
    std::fs::create_dir_all(&dir)?;
    // the audio of the first batch item, whatever its length
    let audio = v.audio.as_ref().map(|a| Audio { data: a.data[..a.channels * a.samples].to_vec(), b: 1, channels: a.channels, samples: a.samples, rate: a.rate });
    let bytes = video::encode_avi(&v.frames, v.fps, audio.as_ref(), 92)?;
    let name = format!("{base}_{:05}_.avi", next_counter(&dir, &base));
    std::fs::write(dir.join(&name), bytes)?;
    Ok(NodeOut { values: vec![], ui: Some(json!({"images": [{"filename": name, "subfolder": sub, "type": "output"}], "animated": [true]})) })
}

fn def_load(env: &Env) -> Json {
    rec_choices(rec("LoadVideo"), "file", env.list_videos())
}
fn stamp_video(env: &Env, inputs: &std::collections::HashMap<String, Json>) -> String {
    inputs.get("file").and_then(|v| v.as_str()).and_then(|n| std::fs::metadata(env.input.join(n)).ok()).map_or(String::new(), |m| format!("{}:{:?}", m.len(), m.modified().ok()))
}
fn run_load(ctx: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let name = i.str("file")?;
    ensure!(!name.contains(".."), "a file name with '..'");
    let bytes = std::fs::read(ctx.env.input.join(name))?;
    let d = video::decode_avi(&bytes).map_err(|e| anyhow::anyhow!("{name}: {e:#}"))?;
    let audio = d.audio.map(Arc::new);
    NodeOut::v(vec![Value::Video(Arc::new(Video { frames: Arc::new(d.frames), fps: d.fps, audio }))])
}

fn run_components(_: &Ctx, i: &Inputs) -> Result<NodeOut> {
    let Value::Video(v) = i.get("video")? else { bail!("video is not a video") };
    // a clip without sound gives an empty sound, as a node downstream cannot be handed nothing
    let audio = v.audio.clone().unwrap_or_else(|| Arc::new(Audio { data: vec![], b: 1, channels: 1, samples: 0, rate: 44100 }));
    NodeOut::v(vec![Value::Image(v.frames.clone()), Value::Audio(audio), Value::Float(v.fps), Value::Int(8), Value::Str("sRGB".into())])
}
