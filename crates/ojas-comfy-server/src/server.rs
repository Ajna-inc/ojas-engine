//! The HTTP and WebSocket surface the ComfyUI frontend talks to.

use crate::engine::Engine;
use crate::exec::{self, Cache, Outcome, Run};
use crate::nodes::{registry, Env, Spec};
use anyhow::Result;
use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value as Json_};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use tokio::sync::broadcast;

pub struct Config {
    pub listen: String,
    pub port: u16,
    pub frontend: Option<PathBuf>,
    pub user: PathBuf,
    pub default_workflow: Option<PathBuf>,
    pub templates: Vec<PathBuf>,
    /// Let the page talk to other hosts (the frontend asks cloud and update services at start-up).
    pub allow_external: bool,
}
impl Default for Config {
    fn default() -> Self {
        Config { listen: "127.0.0.1".into(), port: 8188, frontend: None, user: "user".into(), default_workflow: None, templates: vec![], allow_external: false }
    }
}

#[derive(Clone)]
struct Job {
    number: u64,
    id: String,
    prompt: Json_,
    extra: Json_,
    outputs: Vec<String>,
    created: u64,
}
impl Job {
    fn tuple(&self) -> Json_ {
        json!([self.number, self.id, self.prompt, self.extra, self.outputs])
    }
}

struct Finished {
    job: Job,
    outputs: Json_,
    status: Json_,
    started: u64,
    ended: u64,
}

#[derive(Default)]
struct Queue {
    counter: u64,
    pending: VecDeque<Job>,
    running: Option<Job>,
    history: Vec<Finished>,
    stop: bool,
}

#[derive(Clone)]
struct Event {
    /// the client that should get it; `None` for everyone
    to: Option<String>,
    text: String,
    /// a binary frame instead of the text
    bin: Option<Vec<u8>>,
}

pub struct App {
    env: Env,
    engine: Arc<dyn Engine>,
    reg: BTreeMap<&'static str, Spec>,
    cfg: Config,
    queue: Mutex<Queue>,
    wake: Condvar,
    tx: broadcast::Sender<Event>,
    interrupted: AtomicBool,
    boot: String,
}

type S = State<Arc<App>>;

impl App {
    pub fn new(cfg: Config, env: Env, engine: Arc<dyn Engine>) -> Arc<App> {
        let (tx, _) = broadcast::channel(1024);
        Arc::new(App { env, engine, reg: registry(), cfg, queue: Mutex::new(Queue::default()), wake: Condvar::new(), tx, interrupted: AtomicBool::new(false), boot: crate::new_id().replace('-', "") })
    }

    fn send(&self, to: Option<&str>, kind: &str, data: Json_) {
        let _ = self.tx.send(Event { to: to.map(String::from), text: json!({"type": kind, "data": data}).to_string(), bin: None });
    }

    fn send_bin(&self, to: Option<&str>, frame: Vec<u8>) {
        let _ = self.tx.send(Event { to: to.map(String::from), text: String::new(), bin: Some(frame) });
    }

    fn status(&self) {
        let q = self.queue.lock().unwrap();
        let n = q.pending.len() + q.running.iter().count();
        drop(q);
        self.send(None, "status", json!({"status": {"exec_info": {"queue_remaining": n}}}));
    }

    /// The worker: runs queued prompts one at a time, on its own thread.
    pub fn spawn_worker(self: &Arc<Self>) -> std::thread::JoinHandle<()> {
        let app = self.clone();
        std::thread::spawn(move || {
            let mut cache = Cache::default();
            loop {
                let job = {
                    let mut q = app.queue.lock().unwrap();
                    loop {
                        if q.stop {
                            return;
                        }
                        if let Some(j) = q.pending.pop_front() {
                            q.running = Some(j.clone());
                            break j;
                        }
                        q = app.wake.wait(q).unwrap();
                    }
                };
                app.interrupted.store(false, Ordering::Relaxed);
                app.run_job(&job, &mut cache);
            }
        })
    }

    fn run_job(&self, job: &Job, cache: &mut Cache) {
        let client = job.extra.get("client_id").and_then(|c| c.as_str()).map(String::from);
        let messages = Mutex::new(Vec::<Json_>::new());
        let emit = |kind: &str, data: Json_| {
            if matches!(kind, "execution_start" | "execution_cached" | "execution_success" | "execution_error" | "execution_interrupted") {
                messages.lock().unwrap().push(json!([kind, data]));
            }
            self.send(client.as_deref(), kind, data);
        };
        let started = crate::now_ms();
        emit("execution_start", json!({"prompt_id": job.id, "timestamp": started}));
        let emit_bin = |f: Vec<u8>| self.send_bin(client.as_deref(), f);
        let run = Run { reg: &self.reg, env: &self.env, engine: self.engine.as_ref(), prompt: &job.prompt, extra: &job.extra, prompt_id: &job.id, interrupted: &self.interrupted, emit: &emit, emit_bin: &emit_bin };
        let outcome = exec::run(&run, &job.outputs, cache);
        // text encoders are read, used and given back at the end of the prompt
        for c in cache.entries.values() {
            for v in &c.values {
                if let crate::value::Value::Clip(clip) = v {
                    clip.handle.lock().unwrap().take();
                }
            }
        }
        let ended = crate::now_ms();
        let (outputs, status_str) = match outcome {
            Outcome::Success { outputs } => {
                emit("execution_success", json!({"prompt_id": job.id, "timestamp": ended}));
                (Json_::Object(outputs), "success")
            }
            Outcome::Failed { node, class, message, interrupted, executed } => {
                if interrupted {
                    emit("execution_interrupted", json!({"prompt_id": job.id, "node_id": node, "node_type": class, "executed": executed, "timestamp": ended}));
                } else {
                    emit("execution_error", json!({"prompt_id": job.id, "node_id": node, "node_type": class, "executed": executed, "exception_message": message, "exception_type": "RuntimeError", "traceback": [], "current_inputs": {}, "current_outputs": [], "timestamp": ended}));
                }
                (json!({}), "error")
            }
        };
        let status = json!({"status_str": status_str, "completed": status_str == "success", "messages": messages.into_inner().unwrap()});
        {
            let mut q = self.queue.lock().unwrap();
            q.running = None;
            q.history.push(Finished { job: job.clone(), outputs, status, started, ended });
        }
        self.status();
        self.send(client.as_deref(), "executing", json!({"node": null, "prompt_id": job.id}));
    }
}

pub async fn serve(cfg: Config, env: Env, engine: Arc<dyn Engine>) -> Result<()> {
    let addr = format!("{}:{}", cfg.listen, cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!("listening on http://{addr}");
    serve_on(listener, App::new(cfg, env, engine)).await
}

pub async fn serve_on(listener: tokio::net::TcpListener, app: Arc<App>) -> Result<()> {
    app.spawn_worker();
    axum::serve(listener, router(app)).await?;
    Ok(())
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .merge(api())
        .nest("/api", api())
        .route("/ws", get(ws))
        .route("/api/ws", get(ws))
        .fallback(static_file)
        .with_state(app)
}

fn api() -> Router<Arc<App>> {
    Router::new()
        .route("/prompt", get(get_prompt).post(post_prompt))
        .route("/object_info", get(object_info))
        .route("/object_info/{name}", get(object_info_one))
        .route("/queue", get(get_queue).post(post_queue))
        .route("/history", get(get_history).post(post_history))
        .route("/history/{id}", get(get_history_one))
        .route("/jobs", get(get_jobs))
        .route("/jobs/{id}", get(get_job))
        .route("/interrupt", post(interrupt))
        .route("/free", post(ok))
        .route("/system_stats", get(system_stats))
        .route("/features", get(features))
        .route("/embeddings", get(empty_list))
        .route("/extensions", get(empty_list))
        .route("/models", get(models))
        .route("/models/{folder}", get(models_in))
        .route("/experiment/models", get(experiment_models))
        .route("/view", get(view))
        .route("/upload/image", post(upload))
        .route("/users", get(users))
        .route("/settings", get(settings).post(set_settings))
        .route("/settings/{id}", post(set_setting))
        .route("/userdata", get(userdata_list))
        .route("/userdata/{file}", get(userdata_get).post(userdata_post).delete(userdata_delete))
        .route("/userdata/{file}/move/{dest}", post(userdata_move))
        .route("/i18n", get(empty_obj))
        .route("/node_replacements", get(empty_obj))
        .route("/global_subgraphs", get(empty_obj))
        .route("/workflow_templates", get(empty_obj))
        .route("/default_workflow", get(default_workflow))
        .route("/internal/files/input", get(input_files))
        .route("/internal/folder_paths", get(folder_paths))
        .route("/internal/logs/raw", get(logs_raw))
        .route("/internal/logs", get(logs_text))
        .route("/internal/logs/subscribe", delete(ok).patch(ok))
        .route("/internal/logs/{x}", get(empty_obj))
}

// ---- small handlers --------------------------------------------------------------------------

async fn ok() -> Json<Json_> {
    Json(json!({}))
}
async fn empty_list() -> Json<Json_> {
    Json(json!([]))
}
async fn empty_obj() -> Json<Json_> {
    Json(json!({}))
}
async fn users() -> Json<Json_> {
    Json(json!({"storage": "server", "migrated": true}))
}
async fn features(State(a): S) -> Json<Json_> {
    Json(json!({"supports_preview_metadata": true, "max_upload_size": 104857600, "extension": {"manager": {"supports_v4": false}}, "assets": false, "server_boot_id": a.boot, "deploy_to_cloud": false, "show_signin_button": false, "enable_telemetry": false}))
}

async fn system_stats(State(a): S) -> Json<Json_> {
    let ram = std::fs::read_to_string("/proc/meminfo").ok().map(|m| {
        let get = |k: &str| m.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024;
        (get("MemTotal:"), get("MemAvailable:"))
    });
    let (total, free) = ram.unwrap_or((0, 0));
    Json(json!({
        "system": {"os": std::env::consts::OS, "ram_total": total, "ram_free": free, "app_name": crate::APP_NAME, "comfyui_version": "ojas-comfy-server 0.1", "required_frontend_version": "", "python_version": "none (native)", "pytorch_version": "none", "embedded_python": false, "argv": []},
        "devices": [{"name": a.engine.name(), "type": "cuda", "index": 0, "vram_total": 0, "vram_free": 0, "torch_vram_total": 0, "torch_vram_free": 0}]
    }))
}

async fn get_prompt(State(a): S) -> Json<Json_> {
    let q = a.queue.lock().unwrap();
    Json(json!({"exec_info": {"queue_remaining": q.pending.len() + q.running.iter().count()}}))
}

fn err_response(code: StatusCode, error: Json_, node_errors: Json_) -> Response {
    (code, Json(json!({"error": error, "node_errors": node_errors}))).into_response()
}

async fn post_prompt(State(a): S, body: axum::body::Bytes) -> Response {
    let Ok(body): Result<Json_, _> = serde_json::from_slice(&body) else {
        return err_response(StatusCode::BAD_REQUEST, json!({"type": "invalid_json", "message": "The request body is not JSON", "details": "", "extra_info": {}}), json!({}));
    };
    let Some(prompt) = body.get("prompt").filter(|p| p.is_object()).cloned() else {
        return err_response(StatusCode::BAD_REQUEST, json!({"type": "no_prompt", "message": "No prompt provided", "details": "No prompt provided", "extra_info": {}}), json!({}));
    };
    let mut extra = body.get("extra_data").cloned().filter(|e| e.is_object()).unwrap_or(json!({}));
    if let Some(c) = body.get("client_id") {
        extra["client_id"] = c.clone();
    }
    let created = crate::now_ms();
    extra["create_time"] = json!(created);
    match exec::validate(&prompt, &a.reg, &a.env) {
        Err(r) => err_response(StatusCode::BAD_REQUEST, r.error, r.node_errors),
        Ok(v) => {
            let (id, number) = {
                let mut q = a.queue.lock().unwrap();
                let number = q.counter;
                q.counter += 1;
                let id = crate::new_id();
                q.pending.push_back(Job { number, id: id.clone(), prompt, extra, outputs: v.outputs, created });
                (id, number)
            };
            a.wake.notify_one();
            a.status();
            Json(json!({"prompt_id": id, "number": number, "node_errors": v.node_errors})).into_response()
        }
    }
}

async fn object_info(State(a): S) -> Json<Json_> {
    Json(Json_::Object(a.reg.iter().map(|(k, s)| (k.to_string(), (s.def)(&a.env))).collect()))
}
async fn object_info_one(State(a): S, UrlPath(name): UrlPath<String>) -> Json<Json_> {
    match a.reg.get(name.as_str()) {
        Some(s) => Json(json!({ name: (s.def)(&a.env) })),
        None => Json(json!({})),
    }
}

async fn get_queue(State(a): S) -> Json<Json_> {
    let q = a.queue.lock().unwrap();
    Json(json!({"queue_running": q.running.iter().map(|j| j.tuple()).collect::<Vec<_>>(), "queue_pending": q.pending.iter().map(|j| j.tuple()).collect::<Vec<_>>()}))
}
/// A JSON body whatever its content type says (the frontend does not always set it).
fn lenient(b: &axum::body::Bytes) -> Json_ {
    serde_json::from_slice(b).unwrap_or(Json_::Null)
}

async fn post_queue(State(a): S, body: axum::body::Bytes) -> Json<Json_> {
    let b = lenient(&body);
    let mut q = a.queue.lock().unwrap();
    if b["clear"].as_bool() == Some(true) {
        q.pending.clear();
    }
    if let Some(ids) = b["delete"].as_array() {
        q.pending.retain(|j| !ids.iter().any(|i| i.as_str() == Some(&j.id)));
    }
    drop(q);
    a.status();
    Json(json!({}))
}

fn history_entry(f: &Finished) -> Json_ {
    let meta: Map<String, Json_> = f.outputs.as_object().map(|o| o.keys().map(|k| (k.clone(), json!({"node_id": k, "display_node": k, "parent_node": null, "real_node_id": k}))).collect()).unwrap_or_default();
    json!({"prompt": f.job.tuple(), "outputs": f.outputs, "status": f.status, "meta": meta})
}
async fn get_history(State(a): S, Query(p): Query<HashMap<String, String>>) -> Json<Json_> {
    let q = a.queue.lock().unwrap();
    let max = p.get("max_items").and_then(|m| m.parse::<usize>().ok()).unwrap_or(usize::MAX);
    let m: Map<String, Json_> = q.history.iter().rev().take(max).map(|f| (f.job.id.clone(), history_entry(f))).collect();
    Json(Json_::Object(m))
}
async fn get_history_one(State(a): S, UrlPath(id): UrlPath<String>) -> Json<Json_> {
    let q = a.queue.lock().unwrap();
    Json(q.history.iter().find(|f| f.job.id == id).map_or(json!({}), |f| json!({ id: history_entry(f) })))
}
async fn post_history(State(a): S, body: axum::body::Bytes) -> Json<Json_> {
    let b = lenient(&body);
    let mut q = a.queue.lock().unwrap();
    if b["clear"].as_bool() == Some(true) {
        q.history.clear();
    }
    if let Some(ids) = b["delete"].as_array() {
        q.history.retain(|f| !ids.iter().any(|i| i.as_str() == Some(&f.job.id)));
    }
    Json(json!({}))
}

fn preview_of(outputs: &Json_) -> Option<Json_> {
    let o = outputs.as_object()?;
    for (node, v) in o {
        if let Some(first) = v["images"].as_array().and_then(|a| a.first()) {
            let mut p = first.clone();
            p["nodeId"] = json!(node);
            p["mediaType"] = json!("images");
            return Some(p);
        }
    }
    None
}
fn count_outputs(outputs: &Json_) -> usize {
    outputs.as_object().map_or(0, |o| o.values().map(|v| v["images"].as_array().map_or(0, |a| a.len())).sum())
}
fn job_summary(status: &str, j: &Job, started: u64, ended: u64, outputs: &Json_) -> Json_ {
    let n = count_outputs(outputs);
    let mut s = json!({"id": j.id, "status": status, "priority": j.number, "create_time": j.created, "execution_start_time": started, "execution_end_time": ended, "outputs_count": n, "previewable_outputs_count": n});
    if let Some(p) = preview_of(outputs) {
        s["preview_output"] = p;
    }
    s
}
async fn get_jobs(State(a): S, Query(p): Query<HashMap<String, String>>) -> Json<Json_> {
    let q = a.queue.lock().unwrap();
    let mut jobs: Vec<Json_> = vec![];
    for j in &q.pending {
        jobs.push(job_summary("pending", j, 0, 0, &json!({})));
    }
    if let Some(j) = &q.running {
        jobs.push(job_summary("in_progress", j, j.created, 0, &json!({})));
    }
    for f in q.history.iter().rev() {
        let st = if f.status["status_str"] == "success" { "completed" } else { "failed" };
        jobs.push(job_summary(st, &f.job, f.started, f.ended, &f.outputs));
    }
    if let Some(want) = p.get("status") {
        let want: Vec<&str> = want.split(',').collect();
        jobs.retain(|j| want.contains(&j["status"].as_str().unwrap_or("")));
    }
    let total = jobs.len();
    let offset = p.get("offset").and_then(|v| v.parse().ok()).unwrap_or(0usize);
    let limit = p.get("limit").and_then(|v| v.parse().ok()).unwrap_or(total);
    let page: Vec<Json_> = jobs.into_iter().skip(offset).take(limit).collect();
    Json(json!({"jobs": page, "pagination": {"offset": offset, "limit": limit, "total": total, "has_more": offset + limit < total}}))
}
async fn get_job(State(a): S, UrlPath(id): UrlPath<String>) -> Response {
    let q = a.queue.lock().unwrap();
    match q.history.iter().find(|f| f.job.id == id) {
        Some(f) => {
            let mut s = job_summary(if f.status["status_str"] == "success" { "completed" } else { "failed" }, &f.job, f.started, f.ended, &f.outputs);
            s["outputs"] = f.outputs.clone();
            s["execution_status"] = f.status.clone();
            s["workflow"] = json!({"prompt": f.job.prompt, "extra_data": f.job.extra});
            Json(s).into_response()
        }
        None => (StatusCode::NOT_FOUND, Json(json!({"error": "job not found"}))).into_response(),
    }
}
async fn interrupt(State(a): S) -> Json<Json_> {
    a.interrupted.store(true, Ordering::Relaxed);
    Json(json!({}))
}

// ---- models, files ---------------------------------------------------------------------------

const FOLDERS: &[&str] = &["checkpoints", "loras", "vae", "text_encoders", "diffusion_models", "controlnet", "upscale_models", "clip_vision", "embeddings", "model_patches", "latent_upscale_models"];
async fn models() -> Json<Json_> {
    Json(json!(FOLDERS))
}
async fn models_in(State(a): S, UrlPath(f): UrlPath<String>) -> Response {
    if !FOLDERS.contains(&f.as_str()) {
        return StatusCode::NOT_FOUND.into_response();
    }
    Json(json!(a.env.list(&f))).into_response()
}
async fn experiment_models(State(a): S) -> Json<Json_> {
    Json(Json_::Array(FOLDERS.iter().map(|f| json!({"name": f, "folders": a.env.models.get(*f).map(|v| v.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>()).unwrap_or_default(), "extensions": [".safetensors", ".sft", ".gguf", ".ckpt", ".pt"]})).collect()))
}
async fn input_files(State(a): S) -> Json<Json_> {
    Json(json!(a.env.list_images()))
}
async fn folder_paths(State(a): S) -> Json<Json_> {
    let mut m: Map<String, Json_> = a.env.models.iter().map(|(k, v)| (k.clone(), json!(v.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>()))).collect();
    m.insert("output".into(), json!([a.env.output.to_string_lossy()]));
    m.insert("input".into(), json!([a.env.input.to_string_lossy()]));
    m.insert("temp".into(), json!([a.env.temp.to_string_lossy()]));
    Json(Json_::Object(m))
}
async fn logs_raw() -> Json<Json_> {
    Json(json!({"size": {"cols": 80, "rows": 24}, "entries": []}))
}
async fn logs_text() -> &'static str {
    ""
}

fn content_type(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase().as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "wasm" => "application/wasm",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// `base` joined with a client-given relative path, refusing anything that leaves `base`.
fn safe_join(base: &Path, rel: &str) -> Option<PathBuf> {
    let rel = Path::new(rel.trim_start_matches('/'));
    if rel.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
        return None;
    }
    Some(base.join(rel))
}

/// What the page may connect to when the app runs offline: itself, and nothing else. The bundle
/// is not edited; the policy stops its calls to cloud and update services and its checks for model
/// files on a download site.
const OFFLINE_POLICY: &str = "connect-src 'self' ws://127.0.0.1:* ws://localhost:* blob: data:";

async fn file_response(p: &Path, cache: bool) -> Response {
    file_response_with(p, cache, None).await
}

async fn file_response_with(p: &Path, cache: bool, policy: Option<&str>) -> Response {
    match tokio::fs::read(p).await {
        Ok(b) => {
            let mut h = HeaderMap::new();
            h.insert(header::CONTENT_TYPE, content_type(p).parse().unwrap());
            if let Some(pol) = policy {
                h.insert(header::CONTENT_SECURITY_POLICY, pol.parse().unwrap());
            }
            if !cache {
                h.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
            }
            (h, Body::from(b)).into_response()
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn view(State(a): S, Query(p): Query<HashMap<String, String>>) -> Response {
    let Some(name) = p.get("filename") else { return StatusCode::BAD_REQUEST.into_response() };
    let base = match p.get("type").map(|s| s.as_str()).unwrap_or("output") {
        "input" => &a.env.input,
        "temp" => &a.env.temp,
        _ => &a.env.output,
    };
    let dir = match p.get("subfolder").filter(|s| !s.is_empty()) {
        Some(s) => match safe_join(base, s) {
            Some(d) => d,
            None => return StatusCode::BAD_REQUEST.into_response(),
        },
        None => base.clone(),
    };
    match safe_join(&dir, name) {
        Some(f) => file_response(&f, true).await,
        None => StatusCode::BAD_REQUEST.into_response(),
    }
}

async fn upload(State(a): S, headers: HeaderMap, body: axum::body::Bytes) -> Response {
    // multipart/form-data with `image` (file) and optional `subfolder`, `overwrite`, `type`
    let Some(ct) = headers.get(header::CONTENT_TYPE).and_then(|c| c.to_str().ok()) else { return StatusCode::BAD_REQUEST.into_response() };
    let Some(boundary) = ct.split("boundary=").nth(1).map(|b| b.trim_matches('"').to_string()) else { return StatusCode::BAD_REQUEST.into_response() };
    let delim = format!("--{boundary}").into_bytes();
    let (mut file, mut fname, mut sub, mut overwrite) = (None::<Vec<u8>>, String::new(), String::new(), false);
    let data = &body[..];
    let mut pos = 0;
    let find = |from: usize, pat: &[u8]| data[from..].windows(pat.len()).position(|w| w == pat).map(|i| i + from);
    while let Some(start) = find(pos, &delim) {
        let part_start = start + delim.len();
        if data[part_start..].starts_with(b"--") {
            break;
        }
        let Some(head_end) = find(part_start, b"\r\n\r\n") else { break };
        let head = String::from_utf8_lossy(&data[part_start..head_end]).to_string();
        let Some(next) = find(head_end + 4, &delim) else { break };
        let content = &data[head_end + 4..next.saturating_sub(2)];
        let field = head.split("name=\"").nth(1).and_then(|s| s.split('"').next()).unwrap_or("");
        match field {
            "image" => {
                fname = head.split("filename=\"").nth(1).and_then(|s| s.split('"').next()).unwrap_or("").to_string();
                file = Some(content.to_vec());
            }
            "subfolder" => sub = String::from_utf8_lossy(content).to_string(),
            "overwrite" => overwrite = String::from_utf8_lossy(content) == "true",
            _ => {}
        }
        pos = next;
    }
    let (Some(bytes), false) = (file, fname.is_empty()) else { return StatusCode::BAD_REQUEST.into_response() };
    let fname = fname.rsplit(['/', '\\']).next().unwrap_or("").to_string();
    let Some(dir) = safe_join(&a.env.input, &sub) else { return StatusCode::BAD_REQUEST.into_response() };
    let _ = std::fs::create_dir_all(&dir);
    let mut name = fname.clone();
    let mut n = 1;
    while !overwrite && dir.join(&name).exists() {
        let (stem, ext) = fname.rsplit_once('.').unwrap_or((&fname, ""));
        name = format!("{stem} ({n}).{ext}");
        n += 1;
    }
    if std::fs::write(dir.join(&name), bytes).is_err() {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    Json(json!({"name": name, "subfolder": sub, "type": "input"})).into_response()
}

// ---- user data and settings ------------------------------------------------------------------

fn user_dir(a: &App) -> PathBuf {
    a.cfg.user.join("default")
}
async fn settings(State(a): S) -> Response {
    match std::fs::read_to_string(user_dir(&a).join("comfy.settings.json")) {
        Ok(t) => ([(header::CONTENT_TYPE, "application/json")], t).into_response(),
        Err(_) => Json(json!({})).into_response(),
    }
}
fn write_settings(a: &App, f: impl FnOnce(&mut Map<String, Json_>)) {
    let p = user_dir(a).join("comfy.settings.json");
    let mut m: Map<String, Json_> = std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    f(&mut m);
    let _ = std::fs::create_dir_all(user_dir(a));
    let _ = std::fs::write(p, serde_json::to_string_pretty(&m).unwrap_or_default());
}
async fn set_settings(State(a): S, body: axum::body::Bytes) -> Json<Json_> {
    let b = lenient(&body);
    if let Some(o) = b.as_object() {
        write_settings(&a, |m| m.extend(o.clone()));
    }
    Json(json!({}))
}
async fn set_setting(State(a): S, UrlPath(id): UrlPath<String>, body: axum::body::Bytes) -> Json<Json_> {
    let b = lenient(&body);
    write_settings(&a, |m| {
        m.insert(id, b);
    });
    Json(json!({}))
}

fn list_dir(base: &Path, dir: &Path, recurse: bool, out: &mut Vec<(String, u64, f64)>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if recurse {
                list_dir(base, &p, recurse, out);
            }
        } else if let (Ok(rel), Ok(m)) = (p.strip_prefix(base), e.metadata()) {
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64());
            out.push((rel.to_string_lossy().replace('\\', "/"), m.len(), t));
        }
    }
}
async fn userdata_list(State(a): S, Query(p): Query<HashMap<String, String>>) -> Response {
    let Some(dir) = p.get("dir") else { return (StatusCode::BAD_REQUEST, "Directory not provided").into_response() };
    let Some(path) = safe_join(&user_dir(&a), dir) else { return StatusCode::BAD_REQUEST.into_response() };
    if !path.is_dir() {
        return (StatusCode::NOT_FOUND, "Directory not found").into_response();
    }
    let mut files = vec![];
    list_dir(&path, &path, p.get("recurse").map_or(false, |r| r == "true"), &mut files);
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let full = p.get("full_info").map_or(false, |r| r == "true");
    Json(Json_::Array(files.into_iter().map(|(n, s, t)| if full { json!({"path": n, "size": s, "modified": t}) } else { json!(n) }).collect())).into_response()
}
async fn userdata_get(State(a): S, UrlPath(f): UrlPath<String>) -> Response {
    match safe_join(&user_dir(&a), &f) {
        Some(p) if p.is_file() => file_response(&p, false).await,
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}
async fn userdata_post(State(a): S, UrlPath(f): UrlPath<String>, Query(p): Query<HashMap<String, String>>, body: axum::body::Bytes) -> Response {
    let Some(path) = safe_join(&user_dir(&a), &f) else { return StatusCode::BAD_REQUEST.into_response() };
    if path.exists() && p.get("overwrite").map_or(true, |o| o == "false") {
        return StatusCode::CONFLICT.into_response();
    }
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if std::fs::write(&path, &body).is_err() {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    if p.get("full_info").map_or(false, |v| v == "true") {
        let m = std::fs::metadata(&path).ok();
        return Json(json!({"path": f, "size": m.as_ref().map_or(0, |m| m.len()), "modified": 0})).into_response();
    }
    Json(json!(f)).into_response()
}
async fn userdata_delete(State(a): S, UrlPath(f): UrlPath<String>) -> Response {
    match safe_join(&user_dir(&a), &f) {
        Some(p) if p.is_file() => {
            let _ = std::fs::remove_file(p);
            StatusCode::NO_CONTENT.into_response()
        }
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}
async fn userdata_move(State(a): S, UrlPath((f, d)): UrlPath<(String, String)>) -> Response {
    let (Some(from), Some(to)) = (safe_join(&user_dir(&a), &f), safe_join(&user_dir(&a), &d)) else { return StatusCode::BAD_REQUEST.into_response() };
    if let Some(p) = to.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    match std::fs::rename(from, to) {
        Ok(()) => Json(json!(d)).into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}
async fn default_workflow(State(a): S) -> Response {
    match &a.cfg.default_workflow {
        Some(p) => file_response(p, false).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn static_file(State(a): S, uri: Uri) -> Response {
    let path = uri.path();
    if let Some(rest) = path.strip_prefix("/templates/") {
        for t in &a.cfg.templates {
            match safe_join(t, rest) {
                Some(p) if p.is_file() => return file_response(&p, true).await,
                Some(_) => {}
                None => return StatusCode::BAD_REQUEST.into_response(),
            }
        }
        return StatusCode::NOT_FOUND.into_response();
    }
    let Some(root) = &a.cfg.frontend else {
        return (StatusCode::NOT_FOUND, "no frontend directory was given (--frontend)").into_response();
    };
    let rel = if path == "/" { "index.html" } else { path };
    match safe_join(root, rel) {
        Some(p) if p.is_file() => file_response_with(&p, rel != "index.html", if rel == "index.html" && !a.cfg.allow_external { Some(OFFLINE_POLICY) } else { None }).await,
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

// ---- WebSocket -------------------------------------------------------------------------------

async fn ws(State(a): S, Query(p): Query<HashMap<String, String>>, up: WebSocketUpgrade) -> Response {
    let sid = p.get("clientId").cloned().unwrap_or_else(|| crate::new_id().replace('-', ""));
    up.on_upgrade(move |sock| ws_session(a, sock, sid))
}

async fn ws_session(a: Arc<App>, mut sock: WebSocket, sid: String) {
    let mut rx = a.tx.subscribe();
    let n = {
        let q = a.queue.lock().unwrap();
        q.pending.len() + q.running.iter().count()
    };
    let hello = json!({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": n}}, "sid": sid}}).to_string();
    if sock.send(Message::Text(hello.into())).await.is_err() {
        return;
    }
    loop {
        tokio::select! {
            ev = rx.recv() => match ev {
                Ok(e) => {
                    if e.to.as_deref().map_or(true, |t| t == sid) {
                        let m = match e.bin { Some(b) => Message::Binary(b.into()), None => Message::Text(e.text.into()) };
                        if sock.send(m).await.is_err() {
                            return;
                        }
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(_) => return,
            },
            msg = sock.recv() => match msg {
                Some(Ok(Message::Text(t))) => {
                    // the frontend announces its feature flags; answer with ours
                    if serde_json::from_str::<Json_>(&t).map_or(false, |m| m["type"] == "feature_flags") {
                        let reply = json!({"type": "feature_flags", "data": {"supports_preview_metadata": true, "max_upload_size": 104857600}}).to_string();
                        if sock.send(Message::Text(reply.into())).await.is_err() { return; }
                    }
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                _ => {}
            },
        }
    }
}
