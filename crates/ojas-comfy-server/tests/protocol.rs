//! The HTTP and WebSocket surface, end to end, on the stand-in engine: the message sequence of a
//! run, caching, validation errors, history, files.
use futures::StreamExt;
use ojas_comfy_server::engine::mock::Mock;
use ojas_comfy_server::nodes::Env;
use ojas_comfy_server::server::{serve_on, App, Config};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

struct Srv {
    port: u16,
    dir: std::path::PathBuf,
}

async fn start(tag: &str) -> Srv {
    let dir = std::env::temp_dir().join(format!("ojas-comfy-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut models = HashMap::new();
    for (folder, file) in [("diffusion_models", "dit.safetensors"), ("text_encoders", "te.safetensors"), ("vae", "ae.safetensors")] {
        let d = dir.join("models").join(folder);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(file), b"x").unwrap();
        models.insert(folder.to_string(), vec![d]);
    }
    let env = Env { output: dir.join("output"), input: dir.join("input"), temp: dir.join("temp"), models };
    for d in [&env.output, &env.input, &env.temp] {
        std::fs::create_dir_all(d).unwrap();
    }
    let cfg = Config { user: dir.join("user"), ..Config::default() };
    let app = App::new(cfg, env, Arc::new(Mock));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(serve_on(listener, app));
    Srv { port, dir }
}

async fn http(port: u16, method: &str, path: &str, body: Option<&Value>) -> (u16, Vec<u8>) {
    let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let b = body.map(|b| b.to_string()).unwrap_or_default();
    let req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len());
    s.write_all(req.as_bytes()).await.unwrap();
    let mut raw = vec![];
    s.read_to_end(&mut raw).await.unwrap();
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let code: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut body = raw[split + 4..].to_vec();
    if head.to_lowercase().contains("transfer-encoding: chunked") {
        let mut out = vec![];
        let mut rest = &body[..];
        loop {
            let nl = rest.windows(2).position(|w| w == b"\r\n").unwrap();
            let n = usize::from_str_radix(std::str::from_utf8(&rest[..nl]).unwrap().trim(), 16).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&rest[nl + 2..nl + 2 + n]);
            rest = &rest[nl + 2 + n + 2..];
        }
        body = out;
    }
    (code, body)
}

fn workflow(seed: u64) -> Value {
    json!({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "dit.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "te.safetensors", "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["2", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 64, "height": 48, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "t/pic"}}
    })
}

type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn collect_until_idle(ws: &mut Ws) -> Vec<Value> {
    let mut msgs = vec![];
    loop {
        let m = tokio::time::timeout(std::time::Duration::from_secs(20), ws.next()).await.expect("timed out").unwrap().unwrap();
        if let tokio_tungstenite::tungstenite::Message::Text(t) = m {
            let v: Value = serde_json::from_str(t.as_str()).unwrap();
            let done = v["type"] == "executing" && v["data"]["node"].is_null();
            msgs.push(v);
            if done {
                return msgs;
            }
        }
    }
}

fn kinds(msgs: &[Value]) -> Vec<String> {
    msgs.iter().map(|m| m["type"].as_str().unwrap().to_string()).collect()
}

#[tokio::test]
async fn run_emits_the_documented_sequence_and_caches() {
    let s = start("run").await;
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{}/ws?clientId=abc", s.port)).await.unwrap();
    let hello: Value = match ws.next().await.unwrap().unwrap() {
        tokio_tungstenite::tungstenite::Message::Text(t) => serde_json::from_str(t.as_str()).unwrap(),
        m => panic!("{m:?}"),
    };
    assert_eq!(hello["type"], "status");
    assert_eq!(hello["data"]["sid"], "abc");

    let (code, body) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": workflow(1), "client_id": "abc"}))).await;
    assert_eq!(code, 200, "{}", String::from_utf8_lossy(&body));
    let r: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(r["number"], 0);
    let id = r["prompt_id"].as_str().unwrap().to_string();
    let first = collect_until_idle(&mut ws).await;
    let k = kinds(&first);
    let pos = |name: &str| k.iter().position(|x| x == name).unwrap_or_else(|| panic!("no {name} in {k:?}"));
    assert!(pos("status") < pos("execution_start"));
    assert!(pos("execution_start") < pos("execution_cached"));
    assert!(pos("execution_cached") < pos("executing"));
    assert!(pos("executed") < pos("execution_success"));
    assert_eq!(k.last().unwrap(), "executing");
    assert_eq!(k.iter().filter(|x| *x == "progress").count(), 4, "{k:?}");
    let cached = first.iter().find(|m| m["type"] == "execution_cached").unwrap();
    assert_eq!(cached["data"]["nodes"], json!([]));
    let executed = first.iter().find(|m| m["type"] == "executed").unwrap();
    assert_eq!(executed["data"]["node"], "10");
    let img = &executed["data"]["output"]["images"][0];
    assert_eq!(img["filename"], "pic_00001_.png");
    assert_eq!(img["subfolder"], "t");

    // the picture is served, and is a PNG of the asked size
    let (code, png) = http(s.port, "GET", "/view?filename=pic_00001_.png&subfolder=t&type=output", None).await;
    assert_eq!(code, 200);
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(u32::from_be_bytes(png[16..20].try_into().unwrap()), 64 * 1);
    assert_eq!(u32::from_be_bytes(png[20..24].try_into().unwrap()), 48 * 1);
    let (code, _) = http(s.port, "GET", "/view?filename=..%2F..%2Fetc%2Fpasswd&type=output", None).await;
    assert!(code == 400 || code == 404);

    // the same prompt again: everything is cached
    let (_, body) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": workflow(1), "client_id": "abc"}))).await;
    let id2 = serde_json::from_slice::<Value>(&body).unwrap()["prompt_id"].as_str().unwrap().to_string();
    let second = collect_until_idle(&mut ws).await;
    let cached = second.iter().find(|m| m["type"] == "execution_cached").unwrap();
    assert_eq!(cached["data"]["nodes"], json!(["10"]), "only the output node is reached: its key is unchanged");
    assert!(second.iter().any(|m| m["type"] == "executed"), "a cached output node still reports its pictures");
    assert!(!second.iter().any(|m| m["type"] == "executing" && !m["data"]["node"].is_null()));

    // a new seed: the loaders and the text encoding are cached, the sampler and what follows are not
    let (_, body) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": workflow(2), "client_id": "abc"}))).await;
    let id3 = serde_json::from_slice::<Value>(&body).unwrap()["prompt_id"].as_str().unwrap().to_string();
    let third = collect_until_idle(&mut ws).await;
    let cached: Vec<String> = third.iter().find(|m| m["type"] == "execution_cached").unwrap()["data"]["nodes"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    for n in ["3", "4", "5", "6", "7"] {
        assert!(cached.contains(&n.to_string()), "{n} should be cached: {cached:?}");
    }
    for n in ["8", "9", "10"] {
        assert!(!cached.contains(&n.to_string()), "{n} should run: {cached:?}");
    }

    // history
    let (code, body) = http(s.port, "GET", "/history", None).await;
    assert_eq!(code, 200);
    let h: Value = serde_json::from_slice(&body).unwrap();
    for i in [&id, &id2, &id3] {
        assert_eq!(h[i.as_str()]["status"]["status_str"], "success");
    }
    assert_eq!(h[id.as_str()]["prompt"][0], 0);
    assert_eq!(h[id.as_str()]["outputs"]["10"]["images"][0]["filename"], "pic_00001_.png");
    let (_, body) = http(s.port, "GET", "/api/jobs?limit=2", None).await;
    let j: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["jobs"].as_array().unwrap().len(), 2);
    assert_eq!(j["jobs"][0]["status"], "completed");
    let (_, body) = http(s.port, "GET", "/queue", None).await;
    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), json!({"queue_running": [], "queue_pending": []}));
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[tokio::test]
async fn validation_errors_use_the_documented_shapes() {
    let s = start("val").await;
    let (code, body) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": {"1": {"class_type": "Nope", "inputs": {}}}}))).await;
    assert_eq!(code, 400);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], "missing_node_type");
    assert_eq!(v["error"]["extra_info"]["node_id"], "1");

    let mut w = workflow(1);
    w["8"]["inputs"].as_object_mut().unwrap().remove("steps");
    w["7"]["inputs"]["width"] = json!(8);
    w["2"]["inputs"]["clip_name"] = json!("missing.safetensors");
    let (code, body) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": w}))).await;
    assert_eq!(code, 400);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], "prompt_outputs_failed_validation");
    let e8 = &v["node_errors"]["8"];
    assert_eq!(e8["class_type"], "KSampler");
    assert_eq!(e8["errors"][0]["type"], "required_input_missing");
    assert_eq!(e8["errors"][0]["details"], "steps");
    assert_eq!(e8["dependent_outputs"], json!(["10"]));
    assert_eq!(v["node_errors"]["7"]["errors"][0]["type"], "value_smaller_than_min");
    assert_eq!(v["node_errors"]["2"]["errors"][0]["type"], "value_not_in_list");

    let (code, body) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": {"1": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}}}}))).await;
    assert_eq!(code, 400);
    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["error"]["type"], "prompt_no_outputs");

    let (code, body) = http(s.port, "POST", "/prompt", Some(&json!({}))).await;
    assert_eq!(code, 400);
    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["error"]["type"], "no_prompt");
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[tokio::test]
async fn a_node_failure_is_reported_and_the_queue_continues() {
    let s = start("fail").await;
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{}/ws?clientId=c", s.port)).await.unwrap();
    ws.next().await;
    let mut w = workflow(1);
    w["8"]["inputs"]["sampler_name"] = json!("ddim");
    let (code, _) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": w, "client_id": "c"}))).await;
    assert_eq!(code, 200);
    let msgs = collect_until_idle(&mut ws).await;
    let err = msgs.iter().find(|m| m["type"] == "execution_error").expect("an execution_error");
    assert_eq!(err["data"]["node_id"], "8");
    assert!(err["data"]["exception_message"].as_str().unwrap().contains("ddim"));
    let (_, body) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": workflow(3), "client_id": "c"}))).await;
    assert!(serde_json::from_slice::<Value>(&body).unwrap()["prompt_id"].is_string());
    let msgs = collect_until_idle(&mut ws).await;
    assert!(msgs.iter().any(|m| m["type"] == "execution_success"));
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[tokio::test]
async fn object_info_describes_the_nodes_the_frontend_builds_from() {
    let s = start("oi").await;
    let (code, body) = http(s.port, "GET", "/api/object_info", None).await;
    assert_eq!(code, 200);
    let oi: Value = serde_json::from_slice(&body).unwrap();
    let k = &oi["KSampler"];
    assert_eq!(k["output"], json!(["LATENT"]));
    assert_eq!(k["input"]["required"]["model"][0], "MODEL");
    assert_eq!(k["input_order"]["required"][0], "model");
    assert_eq!(k["category"], "model/sampling");
    assert_eq!(oi["UNETLoader"]["input"]["required"]["unet_name"][0], json!(["dit.safetensors"]));
    assert_eq!(oi["SaveImage"]["output_node"], true);
    let (_, one) = http(s.port, "GET", "/object_info/VAEDecode", None).await;
    assert!(serde_json::from_slice::<Value>(&one).unwrap().get("VAEDecode").is_some());
    let (code, _) = http(s.port, "GET", "/api/features", None).await;
    assert_eq!(code, 200);
    let (code, body) = http(s.port, "POST", "/api/settings/Comfy.Test", Some(&json!("v"))).await;
    assert_eq!(code, 200, "{}", String::from_utf8_lossy(&body));
    let (_, body) = http(s.port, "GET", "/api/settings", None).await;
    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["Comfy.Test"], "v");
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[tokio::test]
async fn sampling_sends_preview_and_text_frames_to_the_client_that_queued_it() {
    use tokio_tungstenite::tungstenite::Message;
    let s = start("preview").await;
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{}/ws?clientId=pv", s.port)).await.unwrap();
    let (mut other, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{}/ws?clientId=other", s.port)).await.unwrap();
    ws.next().await;
    other.next().await;
    let (code, _) = http(s.port, "POST", "/prompt", Some(&json!({"prompt": workflow(11), "client_id": "pv"}))).await;
    assert_eq!(code, 200);
    let (mut previews, mut texts) = (vec![], vec![]);
    loop {
        let m = tokio::time::timeout(std::time::Duration::from_secs(20), ws.next()).await.expect("timed out").unwrap().unwrap();
        match m {
            Message::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                if v["type"] == "executing" && v["data"]["node"].is_null() {
                    break;
                }
            }
            Message::Binary(b) => {
                let kind = u32::from_be_bytes(b[..4].try_into().unwrap());
                if kind == 4 {
                    // type 4: a length, that many bytes of JSON metadata, then the picture
                    let n = u32::from_be_bytes(b[4..8].try_into().unwrap()) as usize;
                    let meta: Value = serde_json::from_slice(&b[8..8 + n]).unwrap();
                    assert_eq!(meta["node_id"], "8");
                    assert_eq!(meta["image_type"], "image/jpeg");
                    assert_eq!(&b[8 + n..8 + n + 2], &[0xff, 0xd8]);
                    previews.push(meta);
                } else if kind == 3 {
                    // type 3: the node id with its length, then the text
                    let n = u32::from_be_bytes(b[4..8].try_into().unwrap()) as usize;
                    assert_eq!(&b[8..8 + n], b"8");
                    texts.push(String::from_utf8(b[8 + n..].to_vec()).unwrap());
                } else {
                    panic!("binary frame of type {kind}");
                }
            }
            _ => {}
        }
    }
    assert_eq!(previews.len(), 4);
    assert_eq!(texts, ["step 1/4", "step 2/4", "step 3/4", "step 4/4"]);
    // the other client got none of it
    let got = tokio::time::timeout(std::time::Duration::from_millis(300), async {
        loop {
            if let Some(Ok(Message::Binary(_))) = other.next().await {
                return true;
            }
        }
    })
    .await;
    assert!(got.is_err(), "a preview went to a client that did not queue the prompt");
    let _ = std::fs::remove_dir_all(&s.dir);
}
