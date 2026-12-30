//! Graphs of the logic, text and video nodes through the HTTP surface, on the stand-in engine.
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


async fn run_prompt(srv: &Srv, prompt: Value) -> (u16, Value) {
    let (code, b) = http(srv.port, "POST", "/prompt", Some(&json!({"prompt": prompt, "client_id": "t"}))).await;
    let v: Value = serde_json::from_slice(&b).unwrap();
    if code != 200 {
        return (code, v);
    }
    let id = v["prompt_id"].as_str().unwrap().to_string();
    for _ in 0..200 {
        let (_, h) = http(srv.port, "GET", &format!("/history/{id}"), None).await;
        let h: Value = serde_json::from_slice(&h).unwrap();
        if h.get(&id).is_some() {
            return (200, h[&id].clone());
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("the prompt did not finish");
}

/// The prompt shapes the frontend sends for growing inputs (`values.a`), match-type sockets (a switch
/// takes any type), dynamic choices (`format.codec`), and the outputs of the text and video nodes.
#[tokio::test]
async fn glue_and_video_nodes_run_in_a_graph() {
    let srv = start("glue").await;
    let (code, h) = run_prompt(&srv, json!({
        "1": {"class_type": "PrimitiveInt", "inputs": {"value": 1500}},
        "2": {"class_type": "ComfyMathExpression", "inputs": {"expression": "a > 1024", "values.a": ["1", 0]}},
        "3": {"class_type": "PrimitiveString", "inputs": {"value": "big"}},
        "4": {"class_type": "PrimitiveString", "inputs": {"value": "small"}},
        "5": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["2", 2], "on_true": ["3", 0], "on_false": ["4", 0]}},
        "6": {"class_type": "StringConcatenate", "inputs": {"string_a": "size: ", "string_b": ["5", 0], "delimiter": ""}},
        "7": {"class_type": "PreviewAny", "inputs": {"source": ["6", 0]}},
        "8": {"class_type": "EmptyImage", "inputs": {"width": 32, "height": 32, "batch_size": 3, "color": 255}},
        "9": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": 24, "bit_depth": "auto", "color_space": "sRGB", "chroma_subsampling": "auto", "codec": "none"}},
        "10": {"class_type": "SaveVideo", "inputs": {"video": ["9", 0], "filename_prefix": "video/t", "format": "auto", "format.codec": "auto", "codec": "auto"}},
        "11": {"class_type": "ResolutionSelector", "inputs": {"aspect_ratio": "16:9 (Widescreen)", "megapixels": 1.0, "multiple": 8}},
        "12": {"class_type": "PreviewAny", "inputs": {"source": ["11", 0]}}
    })).await;
    assert_eq!(code, 200, "{h}");
    assert_eq!(h["status"]["status_str"], "success", "{h}");
    assert_eq!(h["outputs"]["7"]["text"][0], "size: big");
    assert_eq!(h["outputs"]["12"]["text"][0], "1368");
    let v = &h["outputs"]["10"]["images"][0];
    assert_eq!((v["filename"].as_str().unwrap(), v["subfolder"].as_str().unwrap(), v["type"].as_str().unwrap()), ("t_00001_.avi", "video", "output"));
    assert_eq!(h["outputs"]["10"]["animated"][0], true);
    // the file can be fetched back through /view
    let (code, bytes) = http(srv.port, "GET", "/view?filename=t_00001_.avi&subfolder=video&type=output", None).await;
    assert_eq!(code, 200);
    assert_eq!(&bytes[..4], b"RIFF");
    let _ = std::fs::remove_dir_all(&srv.dir);
}

#[tokio::test]
async fn a_switch_with_its_chosen_input_unconnected_fails_by_name() {
    let srv = start("switch").await;
    let (code, h) = run_prompt(&srv, json!({
        "1": {"class_type": "PrimitiveString", "inputs": {"value": "x"}},
        "2": {"class_type": "ComfySwitchNode", "inputs": {"switch": false, "on_true": ["1", 0]}},
        "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}}
    })).await;
    assert_eq!(code, 200);
    assert_eq!(h["status"]["status_str"], "error");
    let msg = h["status"]["messages"].as_array().unwrap().iter().find(|m| m[0] == "execution_error").unwrap()[1]["exception_message"].as_str().unwrap().to_string();
    assert!(msg.contains("on_false"), "{msg}");
    let _ = std::fs::remove_dir_all(&srv.dir);
}
