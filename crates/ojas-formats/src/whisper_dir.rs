//! A Hugging Face Whisper checkpoint folder (`config.json`, `model.safetensors`,
//! `tokenizer.json`, `preprocessor_config.json`) described the way the speech loaders read a
//! converted file: tensor names, the `whisper.*` metadata, the vocabulary with its special and
//! placeholder ids, and the mel filter bank computed from the extractor's settings. No file
//! is written and no tensor is copied; the loaders read the checkpoint's own bytes.

use anyhow::{anyhow, ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

/// Whether `dir` holds a Whisper checkpoint (`config.json` with `model_type` `whisper`).
pub fn is_whisper_dir(dir: &str) -> bool {
    let cfg = Path::new(dir).join("config.json");
    std::fs::read_to_string(cfg).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .is_some_and(|v| v["model_type"] == "whisper")
}

/// The checkpoint's weight files: `model.safetensors`, or the shards its index lists.
pub fn weight_files(dir: &Path) -> Result<Vec<String>> {
    let text = |p: std::path::PathBuf| p.to_str().map(str::to_string).ok_or_else(|| anyhow!("{}: path is not text", p.display()));
    let single = dir.join("model.safetensors");
    if single.exists() { return Ok(vec![text(single)?]); }
    let index = dir.join("model.safetensors.index.json");
    let v: Value = serde_json::from_slice(&std::fs::read(&index).with_context(|| format!("{}: no model.safetensors or index", dir.display()))?)?;
    let mut shards: Vec<String> = v["weight_map"].as_object().into_iter().flatten().filter_map(|(_, f)| f.as_str().map(str::to_string)).collect();
    shards.sort();
    shards.dedup();
    ensure!(!shards.is_empty(), "{}: the index lists no shard", index.display());
    shards.into_iter().map(|f| text(dir.join(f))).collect()
}

/// Pairs of (name the loaders read, name in the checkpoint, without its `model.` prefix).
pub fn tensor_names(encoder_layers: usize, decoder_layers: usize) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = Vec::new();
    let mut add = |a: String, b: String| v.push((a, b));
    for (a, b) in [("enc.conv1", "encoder.conv1"), ("enc.conv2", "encoder.conv2")] {
        add(format!("{a}.weight"), format!("{b}.weight"));
        add(format!("{a}.bias"), format!("{b}.bias"));
    }
    add("enc.pos".into(), "encoder.embed_positions.weight".into());
    add("dec.pos".into(), "decoder.embed_positions.weight".into());
    add("dec.tok_embd".into(), "decoder.embed_tokens.weight".into());
    for (pre, hf, count, cross) in [("enc", "encoder", encoder_layers, false), ("dec", "decoder", decoder_layers, true)] {
        for i in 0..count {
            let p = format!("{hf}.layers.{i}.");
            let mut ln = |d: &str, s: &str| {
                add(format!("{pre}.{i}.{d}.weight"), format!("{p}{s}.weight"));
                add(format!("{pre}.{i}.{d}.bias"), format!("{p}{s}.bias"));
            };
            ln("attn_ln", "self_attn_layer_norm");
            if cross { ln("xattn_ln", "encoder_attn_layer_norm"); }
            ln("mlp_ln", "final_layer_norm");
            let mut proj = |d: &str, s: &str, bias: bool| {
                add(format!("{pre}.{i}.{d}.weight"), format!("{p}{s}.weight"));
                if bias { add(format!("{pre}.{i}.{d}.bias"), format!("{p}{s}.bias")); }
            };
            proj("attn_q", "self_attn.q_proj", true);
            proj("attn_k", "self_attn.k_proj", false);
            proj("attn_v", "self_attn.v_proj", true);
            proj("attn_o", "self_attn.out_proj", true);
            if cross {
                proj("xattn_q", "encoder_attn.q_proj", true);
                proj("xattn_k", "encoder_attn.k_proj", false);
                proj("xattn_v", "encoder_attn.v_proj", true);
                proj("xattn_o", "encoder_attn.out_proj", true);
            }
            proj("fc1", "fc1", true);
            proj("fc2", "fc2", true);
        }
    }
    for (a, b) in [("enc_ln", "encoder.layer_norm"), ("dec_ln", "decoder.layer_norm")] {
        v.push((format!("{a}.weight"), format!("{b}.weight")));
        v.push((format!("{a}.bias"), format!("{b}.bias")));
    }
    v
}

/// Slaney-scale, slaney-normalised triangular filters, `[n_mels, n_fft / 2 + 1]` row-major.
pub fn mel_filters(n_mels: usize, sample_rate: usize, n_fft: usize) -> Vec<f32> {
    const MIN_LOG_HZ: f64 = 1000.0;
    let min_log_mel = MIN_LOG_HZ / (200.0 / 3.0);
    let logstep = 6.4f64.ln() / 27.0;
    let hz_to_mel = |f: f64| if f >= MIN_LOG_HZ { min_log_mel + (f.max(1e-10) / MIN_LOG_HZ).ln() / logstep } else { f / (200.0 / 3.0) };
    let mel_to_hz = |m: f64| if m >= min_log_mel { MIN_LOG_HZ * (logstep * (m - min_log_mel)).exp() } else { m * (200.0 / 3.0) };
    let linspace = |a: f64, b: f64, n: usize| -> Vec<f64> {
        let step = (b - a) / (n - 1) as f64;
        (0..n).map(|i| if i + 1 == n { b } else { a + i as f64 * step }).collect()
    };
    let freqs = n_fft / 2 + 1;
    let fft = linspace(0.0, sample_rate as f64 / 2.0, freqs);
    let pts: Vec<f64> = linspace(hz_to_mel(0.0), hz_to_mel(sample_rate as f64 / 2.0), n_mels + 2).into_iter().map(mel_to_hz).collect();
    let fdiff: Vec<f64> = pts.windows(2).map(|w| w[1] - w[0]).collect();
    let mut out = vec![0f32; n_mels * freqs];
    for i in 0..n_mels {
        let norm = 2.0 / (pts[i + 2] - pts[i]);
        for (j, f) in fft.iter().enumerate() {
            let (lo, hi) = (pts[i] - f, pts[i + 2] - f);
            out[i * freqs + j] = ((-lo / fdiff[i]).min(hi / fdiff[i + 1]).max(0.0) * norm) as f32;
        }
    }
    out
}

/// What the tokenizer file gives the loaders.
pub struct Vocab {
    pub tokens: Vec<String>,
    /// 1 normal, 3 added special, 5 placeholder of an id nothing uses
    pub types: Vec<i64>,
    pub merges: Vec<String>,
}

/// The tokenizer as `tokenizer.json` holds it; a folder with only `vocab.json`, `merges.txt` and
/// `added_tokens.json` (a slow-tokenizer export) is put in the same shape.
fn tokenizer_value(dir: &Path) -> Result<Value> {
    let path = dir.join("tokenizer.json");
    if path.exists() { return Ok(serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?)?); }
    let read = |name: &str| std::fs::read(dir.join(name)).with_context(|| format!("{}: no tokenizer.json and no {name}", dir.display()));
    let vocab: Value = serde_json::from_slice(&read("vocab.json")?)?;
    let merges: Vec<Value> = String::from_utf8_lossy(&read("merges.txt")?).lines().filter(|l| !l.starts_with("#version") && !l.is_empty())
        .map(|l| Value::String(l.to_string())).collect();
    let added: Value = std::fs::read(dir.join("added_tokens.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let mut added: Vec<Value> = added.as_object().into_iter().flatten().filter_map(|(t, i)| Some(serde_json::json!({"id": i.as_u64()?, "content": t}))).collect();
    added.sort_by_key(|a| a["id"].as_u64());
    Ok(serde_json::json!({"model": {"vocab": vocab, "merges": merges}, "added_tokens": added}))
}

pub fn read_vocab(dir: &Path, vocab_size: usize) -> Result<Vocab> {
    let tok = tokenizer_value(dir)?;
    let mut tokens: Vec<Option<String>> = vec![None; vocab_size];
    let mut types = vec![1i64; vocab_size];
    for (t, i) in tok["model"]["vocab"].as_object().ok_or_else(|| anyhow!("tokenizer.json has no vocab"))? {
        let i = i.as_u64().ok_or_else(|| anyhow!("bad id for {t}"))? as usize;
        ensure!(i < vocab_size, "token id {i} is outside the model's vocabulary of {vocab_size}");
        tokens[i] = Some(t.clone());
    }
    for a in tok["added_tokens"].as_array().into_iter().flatten() {
        let i = a["id"].as_u64().ok_or_else(|| anyhow!("added token without id"))? as usize;
        ensure!(i < vocab_size, "added token id {i} is outside the model's vocabulary of {vocab_size}");
        tokens[i] = Some(a["content"].as_str().ok_or_else(|| anyhow!("added token without content"))?.to_string());
        types[i] = 3;
    }
    let tokens = tokens.into_iter().enumerate().map(|(i, t)| t.unwrap_or_else(|| { types[i] = 5; format!("<|unused_{i}|>") })).collect();
    let merges = tok["model"]["merges"].as_array().into_iter().flatten().map(|m| match m {
        Value::String(s) => s.clone(),
        Value::Array(p) => p.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "),
        _ => String::new(),
    }).collect();
    Ok(Vocab { tokens, types, merges })
}

/// The checkpoint's `config.json` values the loaders need, by their `whisper.*` key.
pub fn config_dims(dir: &Path) -> Result<(Vec<(&'static str, u32)>, usize, usize)> {
    let path = dir.join("config.json");
    let cfg: Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?)?;
    ensure!(cfg["model_type"] == "whisper", "{} is not a whisper config", path.display());
    let u = |k: &str| cfg[k].as_u64().map(|v| v as u32).ok_or_else(|| anyhow!("config.json has no {k}"));
    let pairs = vec![
        ("d_model", u("d_model")?), ("encoder_layers", u("encoder_layers")?), ("decoder_layers", u("decoder_layers")?),
        ("attention.head_count", u("encoder_attention_heads")?), ("num_mel_bins", u("num_mel_bins")?),
        ("max_source_positions", u("max_source_positions")?), ("max_target_positions", u("max_target_positions")?),
        ("vocab_size", u("vocab_size")?),
    ];
    let (e, d) = (u("encoder_layers")? as usize, u("decoder_layers")? as usize);
    Ok((pairs, e, d))
}

/// The extractor's mel bank size, when `preprocessor_config.json` is there and says one.
pub fn extractor_mels(dir: &Path) -> Option<usize> {
    let v: Value = serde_json::from_slice(&std::fs::read(dir.join("preprocessor_config.json")).ok()?).ok()?;
    v["feature_size"].as_u64().map(|n| n as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Gguf, Meta};

    #[test]
    fn mel_bank_is_slaney_scaled() {
        let f = mel_filters(80, 16000, 400);
        assert_eq!(f.len(), 80 * 201);
        // every filter is a non-negative triangle; the first starts above 0 Hz and the last stays below Nyquist
        assert!(f.iter().all(|v| *v >= 0.0));
        assert_eq!(f[0], 0.0);
        let peak: f32 = f[..201].iter().cloned().fold(0.0, f32::max);
        assert!((peak - 0.0255).abs() < 0.002, "the first filter's peak is {peak}");
        assert_eq!(mel_filters(128, 16000, 400).len(), 128 * 201);
    }

    #[test]
    fn a_checkpoint_folder_reads_like_a_converted_file() {
        let dir = std::env::temp_dir().join(format!("whisper_dir_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (d, mels, vocab) = (4usize, 8usize, 12usize);
        let cfg = serde_json::json!({"model_type": "whisper", "d_model": d, "encoder_layers": 1, "decoder_layers": 1,
            "encoder_attention_heads": 2, "num_mel_bins": mels, "max_source_positions": 6, "max_target_positions": 8, "vocab_size": vocab});
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let toks = ["a", "b", "ab"];
        let added = ["<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>", "<|0.00|>"];
        let tok = serde_json::json!({
            "model": {"vocab": toks.iter().enumerate().map(|(i, t)| (t.to_string(), serde_json::json!(i))).collect::<serde_json::Map<_, _>>(), "merges": [["a", "b"]]},
            "added_tokens": added.iter().enumerate().map(|(i, t)| serde_json::json!({"id": 3 + i, "content": t})).collect::<Vec<_>>()});
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        // every tensor the loaders ask for, in bf16 (1.0 is 0x3F80), shapes irrelevant to the read
        let names = tensor_names(1, 1);
        let data: Vec<(String, Vec<u8>)> = names.iter().map(|(_, hf)| (format!("model.{hf}"), [0x80u8, 0x3F].repeat(6))).collect();
        let rows: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = data.iter().map(|(n, b)| (n.as_str(), "BF16", vec![2, 3], b.clone())).collect();
        std::fs::write(dir.join("model.safetensors"), crate::safetensors::serialize(&rows)).unwrap();
        let mut g = Gguf::open_speech(dir.to_str().unwrap()).unwrap();
        assert_eq!(g.arch(), "whisper");
        assert_eq!(g.meta_u32("whisper.vocab_size"), Some(vocab as u32));
        assert_eq!(g.meta_u32("whisper.token.sot"), Some(4));
        assert_eq!(g.meta_u32("whisper.token.mixedcode"), None);
        assert_eq!(g.str_arr("tokenizer.ggml.tokens").map(Vec::len), Some(vocab));
        assert_eq!(g.str_arr("tokenizer.ggml.tokens").unwrap()[9], "<|unused_9|>");
        assert!(matches!(g.meta.get("tokenizer.ggml.token_type"), Some(Meta::IntArr(t)) if t[9] == 5 && t[3] == 3 && t[0] == 1));
        assert_eq!(g.str_arr("tokenizer.ggml.merges").unwrap(), &vec!["a b".to_string()]);
        // bf16 widens exactly; the mel bank is made, not stored
        assert_eq!(g.read_f32("enc.0.attn_q.weight").unwrap(), vec![1.0; 6]);
        assert_eq!(g.read_f32("mel_filters").unwrap().len(), mels * 201);
        assert!(g.tensors.keys().all(|n| !n.starts_with("encoder.") && !n.starts_with("decoder.")));
        std::fs::remove_dir_all(&dir).ok();
    }
}
