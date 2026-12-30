//! `ojas serve` for an encoder that ends in a classification head: a cross-encoder
//! reranker on `POST /v1/rerank`, a text classifier on `POST /v1/classify`.
//!
//! ```text
//! /v1/rerank    {"query": "...", "documents": ["...", {"text": "..."}], "top_n": N, "return_documents": bool}
//! /v1/classify  {"input": "text" | ["a", "b"]}
//! ```
//!
//! A reranker's head has one output: each (query, document) pair goes through the
//! encoder as one sequence and its logit, through a sigmoid, is the document's
//! relevance. The results come back sorted by it, highest first. A classifier's head
//! has one output per label: each input gets every label with its probability (softmax),
//! highest first. `/v1/classify` on a one-output head reports the sigmoid.
//!
//! An input longer than the model's position table is refused; with `"truncate": true`
//! the document (or the classified text) is cut to fit instead. The query is never cut.
//!
//! Every sequence of the requests that arrived together shares GPU passes.

// The encoders run on Metal. Elsewhere `serve` refuses before loading, and the code
// past the refusal is never reached.
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_variables, unused_imports))]

use super::embed::Specials;
use super::{health, ready, send, send_err, send_json, serve_http_batches, set_shared_headers, Conn, Front, Identity, Loading};
use crate::flags::RunOpts;
use anyhow::{Context, Result};
use ojas_arch::text_encoder::ClassifierSpec;
use ojas_formats::gguf::{Gguf, Meta};
use ojas_tokenize::Unigram;
use serde_json::{json, Value};

/// Most requests answered together.
const MAX_BATCH: usize = 32;

/// Most documents, or inputs, one request may carry.
const MAX_INPUTS: usize = 1024;

/// Most tokens one request may carry over all its sequences.
const MAX_REQUEST_TOKENS: usize = 131072;

/// Tokens the encoder takes in one GPU pass; a sequence longer than this gets a pass
/// to itself.
const PASS_TOKENS: usize = 8192;

/// Whether `path` carries a classification head, read from the header alone. A head
/// that is present and malformed counts, so that loading it reports what is wrong.
pub(crate) fn is_classifier_model(path: &str) -> bool {
    Gguf::open(path).is_ok_and(|g| !matches!(ClassifierSpec::from_gguf(&g), Ok(None)))
}

/// The head's weights, on the host: it runs once per sequence over one vector.
struct Head {
    /// `cls`: `d` rows of `d` weights and a bias, applied before a tanh.
    hidden: Option<(Vec<Vec<f32>>, Vec<f32>)>,
    /// `cls.output`: one row of `d` weights per label, and a bias.
    out: Vec<Vec<f32>>,
    out_bias: Vec<f32>,
    labels: Vec<String>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

impl Head {
    fn load(g: &mut Gguf, spec: ClassifierSpec) -> Result<Head> {
        let d = spec.d as usize;
        let rows = |g: &mut Gguf, name: &str, n: usize| -> Result<Vec<Vec<f32>>> {
            let all = g.read_f32(name)?;
            anyhow::ensure!(all.len() == n * d, "{name} holds {} values, expected {n} rows of {d}", all.len());
            Ok(all.chunks_exact(d).map(<[f32]>::to_vec).collect())
        };
        let bias = |g: &mut Gguf, name: &str, n: usize| -> Result<Vec<f32>> {
            let b = g.read_f32(name)?;
            anyhow::ensure!(b.len() == n, "{name} holds {} values, expected {n}", b.len());
            Ok(b)
        };
        let hidden = if spec.hidden { Some((rows(g, "cls.weight", d)?, bias(g, "cls.bias", d)?)) } else { None };
        let n = spec.labels.len();
        Ok(Head { hidden, out: rows(g, "cls.output.weight", n)?, out_bias: bias(g, "cls.output.bias", n)?, labels: spec.labels })
    }

    /// One logit per label from the first token's final state.
    fn logits(&self, state: &[f32]) -> Vec<f32> {
        let hidden: Option<Vec<f32>> = self.hidden.as_ref()
            .map(|(w, b)| w.iter().zip(b).map(|(row, b)| (dot(row, state) + b).tanh()).collect());
        let x = hidden.as_deref().unwrap_or(state);
        self.out.iter().zip(&self.out_bias).map(|(row, b)| dot(row, x) + b).collect()
    }
}

fn sigmoid(x: f32) -> f64 { 1.0 / (1.0 + (-x as f64).exp()) }

/// Probabilities of `logits`: a softmax, or for a single output its sigmoid.
fn probabilities(logits: &[f32]) -> Vec<f64> {
    if let [one] = logits { return vec![sigmoid(*one)]; }
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = logits.iter().map(|&x| (x as f64 - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

/// A loaded encoder.
trait Encoder {
    /// Longest sequence it takes, in tokens, the special tokens included.
    fn max_tokens(&self) -> usize;
    /// The final state of each sequence's first token.
    fn first_token_states(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>>;
}

/// An error reply: the status and the message.
pub(super) type Refusal = (&'static str, String);

pub(super) fn bad(msg: impl Into<String>) -> Refusal { ("400 Bad Request", msg.into()) }

/// A parsed `/v1/rerank` body.
#[derive(Debug, PartialEq)]
pub(super) struct Rerank {
    pub(super) query: String,
    pub(super) documents: Vec<String>,
    /// Results returned; every document when absent.
    pub(super) top_n: Option<usize>,
    pub(super) return_documents: bool,
    pub(super) truncate: bool,
}

/// A parsed `/v1/classify` body.
#[derive(Debug, PartialEq)]
struct Classify {
    inputs: Vec<String>,
    truncate: bool,
}

pub(super) fn object(body: &[u8]) -> Result<serde_json::Map<String, Value>, Refusal> {
    match serde_json::from_slice(body) {
        Ok(Value::Object(o)) => Ok(o),
        Ok(_) => Err(bad("the request body must be a JSON object")),
        Err(_) => Err(bad("the request body is not valid JSON")),
    }
}

/// An optional boolean field.
pub(super) fn flag(body: &serde_json::Map<String, Value>, key: &str) -> Result<bool, Refusal> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(bad(format!("{key} must be true or false"))),
    }
}

/// Read a rerank body. `model` is accepted and not checked: one model is served.
pub(super) fn parse_rerank(body: &[u8]) -> Result<Rerank, Refusal> {
    let body = object(body)?;
    let query = match body.get("query") {
        Some(Value::String(q)) if !q.is_empty() => q.clone(),
        _ => return Err(bad("query must be a non-empty string")),
    };
    let shape = "documents must be a non-empty array of strings or of objects with a \"text\" string";
    let documents: Vec<String> = match body.get("documents") {
        Some(Value::Array(items)) if !items.is_empty() => {
            if items.len() > MAX_INPUTS {
                return Err(bad(format!("documents has {} entries; at most {MAX_INPUTS} are taken in one request", items.len())));
            }
            items.iter().map(|v| v.as_str().or_else(|| v.get("text").and_then(Value::as_str)).map(str::to_string)
                .ok_or_else(|| bad(shape))).collect::<Result<_, _>>()?
        }
        _ => return Err(bad(shape)),
    };
    let top_n = match body.get("top_n") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64().filter(|n| *n >= 1) {
            Some(n) => Some(n as usize),
            None => return Err(bad(format!("top_n {v} is not a positive integer"))),
        },
    };
    Ok(Rerank { query, documents, top_n, return_documents: flag(&body, "return_documents")?, truncate: flag(&body, "truncate")? })
}

fn parse_classify(body: &[u8]) -> Result<Classify, Refusal> {
    let body = object(body)?;
    let shape = "input must be a string or a non-empty array of strings";
    let inputs: Vec<String> = match body.get("input") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) if !items.is_empty() => {
            if items.len() > MAX_INPUTS {
                return Err(bad(format!("input has {} entries; at most {MAX_INPUTS} are taken in one request", items.len())));
            }
            items.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(|| bad(shape))).collect::<Result<_, _>>()?
        }
        _ => return Err(bad(shape)),
    };
    if let Some(i) = inputs.iter().position(String::is_empty) {
        return Err(bad(format!("input {i} is empty")));
    }
    Ok(Classify { inputs, truncate: flag(&body, "truncate")? })
}

/// The special tokens around one text and between the two texts of a pair.
#[derive(Clone, Copy, Debug)]
struct Framing {
    ends: Specials,
    sep: Option<u32>,
}

impl Framing {
    fn from_gguf(g: &Gguf) -> Result<Framing> {
        let sep = if g.meta_bool("tokenizer.ggml.add_sep_token") == Some(false) { None }
                  else { g.meta_u32("tokenizer.ggml.seperator_token_id") };
        Ok(Framing { ends: Specials::from_gguf(g)?, sep })
    }

    /// Special tokens a pair carries besides its two texts.
    fn pair_overhead(&self) -> usize { self.pair(&[], &[]).len() }

    /// `[bos] a [eos] [sep] b [eos]`, each as the file asks; a file with no end token
    /// closes the pair with its separator.
    fn pair(&self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let close = if self.ends.eos.is_none() { self.sep } else { None };
        self.ends.wrap(a.iter().copied().chain(self.ends.eos).chain(self.sep).chain(b.iter().copied()).chain(close))
    }
}

/// `ids` when it fits `room`; cut to it under `truncate`, refused otherwise.
fn fit(mut ids: Vec<u32>, room: usize, truncate: bool, what: impl Fn() -> String, max: usize) -> Result<Vec<u32>, Refusal> {
    if ids.len() > room {
        if !truncate {
            return Err(bad(format!("{} is {} tokens past what the model takes ({max} with the special tokens); \
                                    send \"truncate\": true to cut it", what(), ids.len() - room)));
        }
        ids.truncate(room);
    }
    Ok(ids)
}

/// The sequences of a request, refusing one that carries more than a request may.
fn within_request(seqs: Vec<Vec<u32>>) -> Result<Vec<Vec<u32>>, Refusal> {
    let total: usize = seqs.iter().map(Vec::len).sum();
    if total > MAX_REQUEST_TOKENS {
        return Err(bad(format!("the request is {total} tokens; at most {MAX_REQUEST_TOKENS} are taken in one request")));
    }
    Ok(seqs)
}

/// One sequence per document: the query and the document as a pair.
fn rerank_sequences(req: &Rerank, tok: &Unigram, framing: Framing, max: usize) -> Result<Vec<Vec<u32>>, Refusal> {
    let query = tok.encode(&req.query);
    let room = max.checked_sub(framing.pair_overhead() + query.len())
        .ok_or_else(|| bad(format!("the query is {} tokens; the model takes {max} with the special tokens", query.len())))?;
    within_request(req.documents.iter().enumerate().map(|(i, text)| {
        Ok(framing.pair(&query, &fit(tok.encode(text), room, req.truncate, || format!("document {i}"), max)?))
    }).collect::<Result<_, Refusal>>()?)
}

fn classify_sequences(req: &Classify, tok: &Unigram, framing: Framing, max: usize) -> Result<Vec<Vec<u32>>, Refusal> {
    let room = max.saturating_sub(framing.ends.wrap(std::iter::empty()).len());
    within_request(req.inputs.iter().enumerate().map(|(i, text)| {
        Ok(framing.ends.wrap(fit(tok.encode(text), room, req.truncate, || format!("input {i}"), max)?.into_iter()))
    }).collect::<Result<_, Refusal>>()?)
}

pub(super) fn usage(tokens: usize) -> Value { json!({"prompt_tokens": tokens, "total_tokens": tokens}) }

pub(super) fn non_finite() -> Refusal { ("500 Internal Server Error", "the model produced a non-finite score".to_string()) }

/// The rerank response: each document's index and relevance, highest first, cut to
/// `top_n`. Equal scores keep the order the documents came in.
pub(super) fn rerank_body(model: &str, req: &Rerank, logits: &[Vec<f32>], tokens: usize) -> Result<String, Refusal> {
    let mut scored: Vec<(usize, f64)> = logits.iter().enumerate().map(|(i, l)| (i, sigmoid(l[0]))).collect();
    if scored.iter().any(|(_, s)| !s.is_finite()) { return Err(non_finite()); }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(req.top_n.unwrap_or(usize::MAX));
    let results: Vec<Value> = scored.into_iter().map(|(i, score)| {
        let mut r = json!({"index": i, "relevance_score": score});
        if req.return_documents { r["document"] = json!({"text": req.documents[i]}); }
        r
    }).collect();
    Ok(json!({"model": model, "results": results, "usage": usage(tokens)}).to_string())
}

/// The classify response: for each input, every label with its probability, highest first.
fn classify_body(model: &str, labels: &[String], logits: &[Vec<f32>], tokens: usize) -> Result<String, Refusal> {
    let results = logits.iter().enumerate().map(|(i, l)| {
        let p = probabilities(l);
        if p.iter().any(|x| !x.is_finite()) { return Err(non_finite()); }
        let mut ranked: Vec<(&String, f64)> = labels.iter().zip(p).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let scores: Vec<Value> = ranked.iter().map(|(label, score)| json!({"label": label, "score": score})).collect();
        Ok(json!({"index": i, "label": ranked[0].0, "score": ranked[0].1, "scores": scores}))
    }).collect::<Result<Vec<Value>, Refusal>>()?;
    Ok(json!({"model": model, "results": results, "usage": usage(tokens)}).to_string())
}

/// Counters `GET /metrics` reports, in the Prometheus text format.
#[derive(Clone, Copy, Debug, Default)]
struct Metrics {
    /// Requests answered.
    requests: u64,
    /// Requests refused or failed.
    errors: u64,
    /// Sequences scored: documents and classified inputs.
    inputs: u64,
    /// Tokens encoded, the special tokens included.
    input_tokens: u64,
    /// Time spent in the encoder and the head, seconds.
    seconds: f64,
}

impl Metrics {
    fn render(&self) -> String {
        let counters: [(&str, &str, String); 5] = [
            ("requests_total", "Rerank and classify requests answered.", self.requests.to_string()),
            ("request_errors_total", "Rerank and classify requests refused or failed.", self.errors.to_string()),
            ("inputs_total", "Sequences scored.", self.inputs.to_string()),
            ("input_tokens_total", "Tokens encoded.", self.input_tokens.to_string()),
            ("seconds_total", "Time spent scoring, in seconds.", format!("{:.6}", self.seconds)),
        ];
        counters.iter().map(|(name, help, value)| {
            format!("# HELP ojas_classifier_{name} {help}\n# TYPE ojas_classifier_{name} counter\nojas_classifier_{name} {value}\n")
        }).collect()
    }
}

/// Write a reply on its own thread, so a client slow to read holds up no one.
pub(super) fn reply(mut stream: Conn, result: Result<String, Refusal>) {
    std::thread::spawn(move || match result {
        Ok(body) => send(&mut stream, "200 OK", "application/json", body.as_bytes()),
        Err((status, msg)) => send_err(&mut stream, status, &msg),
    });
}

/// The first-token states of `seqs`, a pass at a time.
fn states(enc: &dyn Encoder, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(seqs.len());
    let mut from = 0usize;
    while from < seqs.len() {
        let (mut to, mut used) = (from + 1, seqs[from].len());
        while to < seqs.len() && used + seqs[to].len() <= PASS_TOKENS {
            used += seqs[to].len();
            to += 1;
        }
        out.extend(enc.first_token_states(&seqs[from..to])?);
        from = to;
    }
    anyhow::ensure!(out.len() == seqs.len(), "the encoder returned {} states for {} sequences", out.len(), seqs.len());
    Ok(out)
}

/// A request waiting for its scores.
enum Asked {
    Rerank(Rerank),
    Classify,
}

/// What the server says about the model it loaded.
struct About {
    /// The id `/v1/models` and every response carry.
    name: String,
    load_s: f64,
}

/// Serve `enc` and `head` on `front`. Requests that arrive while others are being
/// answered wait, and are then scored together.
#[allow(clippy::too_many_arguments)]
fn serve_classifier(enc: &dyn Encoder, head: &Head, tok: &Unigram, framing: Framing, about: &About, opts: &RunOpts,
                    front: &Front, loading: Loading, identity: &Identity) -> Result<()> {
    let max_tokens = enc.max_tokens();
    let reranker = head.labels.len() == 1;
    let kind = if reranker { "reranker" } else { "classifier" };
    eprintln!("  {} | {kind} | {} output{} | ctx {max_tokens} | loaded in {:.1}s",
        about.name, head.labels.len(), if reranker { "" } else { "s" }, about.load_s);
    eprintln!("  {} sha256 {} | engine {}", identity.file, identity.sha256, super::REVISION);
    eprintln!("  listening on {}  (sequences scored together; {})", front.url(), front.auth.describe());
    eprintln!("  POST /v1/rerank  POST /v1/classify  GET /health  GET /ready  GET /v1/models  GET /props  GET /metrics");
    let props = json!({
        "model": about.name, "kind": kind, "backend": "metal", "labels": head.labels, "n_ctx": max_tokens,
        "max_inputs": MAX_INPUTS, "max_request_tokens": MAX_REQUEST_TOKENS, "max_batch": MAX_BATCH,
        "load_seconds": about.load_s,
    });
    let mut metrics = Metrics::default();
    loading.finish();
    super::drain_on_sigterm(std::time::Duration::from_secs_f64(opts.drain_secs.max(0.0)));
    serve_http_batches(front, MAX_BATCH, |batch| {
        let mut pending: Vec<(Conn, Asked, Vec<Vec<u32>>)> = Vec::new();
        for (mut stream, req, route) in batch {
            let asked = match (req.method.as_str(), route.as_str()) {
                ("POST", "/v1/rerank" | "/rerank") if !reranker => Err(("501 Not Implemented",
                    format!("this model's head has {} outputs; reranking needs a head with one", head.labels.len()))),
                ("POST", "/v1/rerank" | "/rerank") => parse_rerank(&req.body)
                    .and_then(|r| Ok((rerank_sequences(&r, tok, framing, max_tokens)?, Asked::Rerank(r)))),
                ("POST", "/v1/classify" | "/classify") => parse_classify(&req.body)
                    .and_then(|r| Ok((classify_sequences(&r, tok, framing, max_tokens)?, Asked::Classify))),
                ("GET", "/metrics") => { send(&mut stream, "200 OK", "text/plain; version=0.0.4", metrics.render().as_bytes()); continue }
                ("GET", "/props") => { send_json(&mut stream, "200 OK", &props); continue }
                ("GET", "/health") => { health(&mut stream); continue }
                ("GET", "/ready") => { ready(&mut stream); continue }
                ("GET", "/v1/models") => {
                    let mut entry = json!({"id": about.name, "object": "model", "owned_by": "ojas"});
                    identity.describe(&mut entry);
                    send_json(&mut stream, "200 OK", &json!({"object": "list", "data": [entry]}));
                    continue
                }
                _ => { send_err(&mut stream, "404 Not Found", &format!("no route for {} {}", req.method, route)); continue }
            };
            match asked {
                Ok((seqs, asked)) => pending.push((stream, asked, seqs)),
                Err(refused) => {
                    metrics.errors += 1;
                    reply(stream, Err(refused));
                }
            }
        }
        if pending.is_empty() { return; }
        // Every pending request's sequences go to the encoder as one list.
        let all: Vec<Vec<u32>> = pending.iter().flat_map(|(_, _, seqs)| seqs.iter().cloned()).collect();
        let t = std::time::Instant::now();
        let result: Result<Vec<Vec<f32>>> = states(enc, &all).map(|s| s.iter().map(|x| head.logits(x)).collect());
        metrics.seconds += t.elapsed().as_secs_f64();
        let mut at = 0usize;
        for (stream, asked, seqs) in pending {
            let mine = at..at + seqs.len();
            at = mine.end;
            let tokens: usize = seqs.iter().map(Vec::len).sum();
            let body = match (&result, &asked) {
                (Ok(logits), Asked::Rerank(req)) => rerank_body(&about.name, req, &logits[mine], tokens),
                (Ok(logits), Asked::Classify) => classify_body(&about.name, &head.labels, &logits[mine], tokens),
                (Err(e), _) => Err(("500 Internal Server Error", format!("{e:#}"))),
            };
            match &body {
                Ok(_) => {
                    metrics.requests += 1;
                    metrics.inputs += seqs.len() as u64;
                    metrics.input_tokens += tokens as u64;
                }
                Err(_) => metrics.errors += 1,
            }
            reply(stream, body);
        }
    })
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use ojas_models::decoder::DecoderGpu;

    impl Encoder for DecoderGpu<'_> {
        fn max_tokens(&self) -> usize { self.text_encoder_max_positions().unwrap_or(0) }

        fn first_token_states(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
            let states = DecoderGpu::first_token_states(self, seqs)?;
            match ojas_core::device_fault::peek() {
                Some(fault) => Err(anyhow::anyhow!("{fault}")),
                None => Ok(states),
            }
        }
    }

    pub(super) fn serve(path: &str, opts: &RunOpts, front: Front, loading: Loading,
                        hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
        use crate::backend::Device;
        anyhow::ensure!(matches!(opts.device, Device::Auto | Device::Metal),
            "rerankers and classifiers run on Metal; --device {:?} cannot serve one", opts.device);
        let t = std::time::Instant::now();
        let mut g = Gguf::open(path)?;
        let arch = g.arch();
        let spec = ClassifierSpec::from_gguf(&g)?.context("this file carries no classification head")?;
        let tok = Unigram::from_gguf(&g).with_context(|| format!(
            "{arch}: a classification head is served over a unigram vocabulary (tokenizer.ggml.model = \"t5\"); this file's is {:?}",
            g.meta.get("tokenizer.ggml.model")))?;
        let framing = Framing::from_gguf(&g)?;
        let head = Head::load(&mut g, spec)?;
        let name = match g.meta.get("general.name") {
            Some(Meta::Str(s)) if !s.is_empty() => s.clone(),
            _ => std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| arch.clone()),
        };
        g.sidecars = false;
        let gpu = ojas_metal::MetalGpu::new().map_err(|e| anyhow::anyhow!("{e}")).context("opening the Metal GPU")?;
        // A bidirectional encoder keeps no keys or values between requests; the
        // sequence length here sizes only what the loader allocates for a decoder.
        // Weights stay f16 (precision 0) unless asked otherwise: requantized to 8 bits,
        // a 24-layer cross-encoder moved a mid-range score by 0.04.
        let dec = DecoderGpu::load(&gpu, &mut g, 64, opts.precision.unwrap_or(0), None, None)
            .with_context(|| format!("loading {path} as an encoder with a classification head"))?;
        anyhow::ensure!(dec.has_text_encoder(), "{arch}: a classification head over a causal decoder is not implemented");
        anyhow::ensure!(dec.text_encoder_width() == Some(head.out[0].len()) && dec.max_tokens() > framing.pair_overhead(),
            "{arch}: the head does not match the encoder, or the encoder has no room for a pair");
        let identity = Identity::finish(hashing)?;
        set_shared_headers(opts, &identity);
        let about = About { name, load_s: t.elapsed().as_secs_f64() };
        serve_classifier(&dec, &head, &tok, framing, &about, opts, &front, loading, &identity)
    }
}

/// `ojas serve` for a reranker or a classifier. `front` is already listening and
/// `loading` answers its probes until the model is in.
pub(crate) fn serve(path: &str, opts: &RunOpts, front: Front, loading: Loading,
                    hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
    #[cfg(target_os = "macos")]
    return metal::serve(path, opts, front, loading, hashing);
    #[cfg(not(target_os = "macos"))]
    anyhow::bail!("rerankers and classifiers are served on macOS (Metal) only in this build")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rerank(body: &str) -> Result<Rerank, Refusal> { parse_rerank(body.as_bytes()) }

    #[test]
    fn a_rerank_request_takes_strings_or_text_objects() {
        let r = rerank(r#"{"model": "any", "query": "q", "documents": ["a", {"text": "b"}], "top_n": 1, "return_documents": true}"#).unwrap();
        assert_eq!(r, Rerank { query: "q".into(), documents: vec!["a".into(), "b".into()], top_n: Some(1),
                               return_documents: true, truncate: false });
        let plain = rerank(r#"{"query": "q", "documents": [""], "top_n": null, "truncate": true}"#).unwrap();
        assert_eq!((plain.top_n, plain.return_documents, plain.truncate), (None, false, true));
    }

    #[test]
    fn malformed_requests_are_bad_requests() {
        for body in ["not json", "[]", "{}", r#"{"query": "q"}"#, r#"{"query": "", "documents": ["a"]}"#,
                     r#"{"query": 3, "documents": ["a"]}"#, r#"{"query": "q", "documents": []}"#,
                     r#"{"query": "q", "documents": "a"}"#, r#"{"query": "q", "documents": ["a", 1]}"#,
                     r#"{"query": "q", "documents": [{"body": "a"}]}"#, r#"{"query": "q", "documents": ["a"], "top_n": 0}"#,
                     r#"{"query": "q", "documents": ["a"], "top_n": 1.5}"#, r#"{"query": "q", "documents": ["a"], "top_n": "2"}"#,
                     r#"{"query": "q", "documents": ["a"], "return_documents": 1}"#,
                     r#"{"query": "q", "documents": ["a"], "truncate": "yes"}"#] {
            let (status, msg) = rerank(body).expect_err(body);
            assert_eq!(status, "400 Bad Request", "{body}");
            assert!(!msg.is_empty());
        }
        let many = json!({"query": "q", "documents": vec!["a"; MAX_INPUTS + 1]}).to_string();
        assert!(rerank(&many).unwrap_err().1.contains("at most"));
        for body in ["{}", r#"{"input": 3}"#, r#"{"input": []}"#, r#"{"input": ["a", 1]}"#, r#"{"input": ""}"#,
                     r#"{"input": ["a", ""]}"#, r#"{"input": "a", "truncate": 1}"#] {
            assert_eq!(parse_classify(body.as_bytes()).expect_err(body).0, "400 Bad Request", "{body}");
        }
        let many = json!({"input": vec!["a"; MAX_INPUTS + 1]}).to_string();
        assert!(parse_classify(many.as_bytes()).unwrap_err().1.contains("at most"));
    }

    #[test]
    fn a_classify_request_takes_one_string_or_a_list() {
        assert_eq!(parse_classify(br#"{"input": "a cat"}"#).unwrap(), Classify { inputs: vec!["a cat".into()], truncate: false });
        assert_eq!(parse_classify(br#"{"input": ["a", "b"], "truncate": true}"#).unwrap().inputs, ["a", "b"]);
    }

    #[test]
    fn a_pair_is_framed_as_the_file_asks() {
        let framing = |bos, eos, sep| Framing { ends: Specials { bos, eos }, sep };
        // Start, end and separator: the end token closes both texts.
        let both = framing(Some(0), Some(2), Some(2));
        assert_eq!(both.pair(&[7, 8], &[9]), [0, 7, 8, 2, 2, 9, 2]);
        assert_eq!(both.pair_overhead(), 4);
        // No end token: the separator closes each text.
        assert_eq!(framing(Some(101), None, Some(102)).pair(&[7], &[9]), [101, 7, 102, 9, 102]);
        assert_eq!(framing(None, Some(2), None).pair(&[7], &[9]), [7, 2, 9, 2]);
    }

    #[test]
    fn a_long_text_is_refused_or_cut_to_the_room_it_has() {
        let what = || "document 3".to_string();
        assert_eq!(fit(vec![1, 2, 3], 3, false, what, 9).unwrap(), [1, 2, 3]);
        assert_eq!(fit(vec![1, 2, 3, 4, 5], 3, true, what, 9).unwrap(), [1, 2, 3]);
        let (status, msg) = fit(vec![1, 2, 3, 4, 5], 3, false, what, 9).unwrap_err();
        assert_eq!(status, "400 Bad Request");
        assert!(msg.contains("document 3") && msg.contains("2 tokens past") && msg.contains("truncate"), "{msg}");
    }

    #[test]
    fn a_request_past_its_token_budget_is_refused() {
        assert!(within_request(vec![vec![0; MAX_REQUEST_TOKENS]]).is_ok());
        assert!(within_request(vec![vec![0; MAX_REQUEST_TOKENS], vec![0]]).unwrap_err().1.contains("at most"));
    }

    fn head(hidden: bool) -> Head {
        Head {
            hidden: hidden.then(|| (vec![vec![1.0, 0.0], vec![0.0, -1.0]], vec![0.0, 0.5])),
            out: vec![vec![1.0, 1.0], vec![2.0, 0.0]], out_bias: vec![0.25, -1.0],
            labels: vec!["a".into(), "b".into()],
        }
    }

    #[test]
    fn the_head_is_a_linear_map_after_an_optional_tanh_layer() {
        assert_eq!(head(false).logits(&[3.0, 4.0]), [7.25, 5.0]);
        let (h0, h1) = (3.0f32.tanh(), (-4.0f32 + 0.5).tanh());
        let got = head(true).logits(&[3.0, 4.0]);
        assert!((got[0] - (h0 + h1 + 0.25)).abs() < 1e-6 && (got[1] - (2.0 * h0 - 1.0)).abs() < 1e-6, "{got:?}");
    }

    #[test]
    fn probabilities_are_a_softmax_or_one_sigmoid() {
        let p = probabilities(&[0.0, 0.0, 3.0f32.ln()]);
        assert!((p[0] - 0.2).abs() < 1e-6 && (p[2] - 0.6).abs() < 1e-6 && (p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{p:?}");
        assert_eq!(probabilities(&[0.0]), [0.5]);
        // Large logits neither overflow nor lose the winner.
        let big = probabilities(&[1000.0, 999.0]);
        assert!(big.iter().all(|x| x.is_finite()) && big[0] > big[1]);
        assert!(sigmoid(-1000.0) >= 0.0 && sigmoid(1000.0) <= 1.0);
    }

    #[test]
    fn results_are_sorted_by_relevance_and_cut_to_top_n() {
        let mut req = Rerank { query: "q".into(), documents: vec!["a".into(), "b".into(), "c".into()], top_n: None,
                               return_documents: false, truncate: false };
        let logits = [vec![-1.0f32], vec![2.0], vec![0.0]];
        let v: Value = serde_json::from_str(&rerank_body("m", &req, &logits, 30).unwrap()).unwrap();
        assert_eq!(v["model"], "m");
        assert_eq!(v["usage"], json!({"prompt_tokens": 30, "total_tokens": 30}));
        let order: Vec<u64> = v["results"].as_array().unwrap().iter().map(|r| r["index"].as_u64().unwrap()).collect();
        assert_eq!(order, [1, 2, 0]);
        assert_eq!(v["results"][1]["relevance_score"], 0.5);
        assert!(v["results"][0].get("document").is_none());

        req.top_n = Some(2);
        req.return_documents = true;
        let v: Value = serde_json::from_str(&rerank_body("m", &req, &logits, 30).unwrap()).unwrap();
        assert_eq!(v["results"].as_array().unwrap().len(), 2);
        assert_eq!(v["results"][0]["document"], json!({"text": "b"}));
        req.top_n = Some(9);
        assert_eq!(serde_json::from_str::<Value>(&rerank_body("m", &req, &logits, 30).unwrap()).unwrap()["results"].as_array().unwrap().len(), 3);
        assert_eq!(rerank_body("m", &req, &[vec![f32::NAN], vec![0.0], vec![0.0]], 30).unwrap_err().0, "500 Internal Server Error");
    }

    #[test]
    fn each_input_gets_every_label_highest_first() {
        let labels = vec!["neg".to_string(), "pos".to_string()];
        let v: Value = serde_json::from_str(&classify_body("m", &labels, &[vec![0.0, 3.0f32.ln()], vec![5.0, 0.0]], 9).unwrap()).unwrap();
        let first = &v["results"][0];
        assert_eq!((first["index"].as_u64(), first["label"].as_str()), (Some(0), Some("pos")));
        assert!((first["score"].as_f64().unwrap() - 0.75).abs() < 1e-6);
        assert_eq!(first["scores"][1]["label"], "neg");
        assert_eq!(v["results"][1]["label"], "neg");
        assert_eq!(classify_body("m", &labels, &[vec![f32::NAN, 0.0]], 9).unwrap_err().0, "500 Internal Server Error");
    }

    struct Fixed(usize);

    impl Encoder for Fixed {
        fn max_tokens(&self) -> usize { self.0 }
        fn first_token_states(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
            assert!(seqs.len() == 1 || seqs.iter().map(Vec::len).sum::<usize>() <= PASS_TOKENS, "a pass past its token budget");
            Ok(seqs.iter().map(|s| vec![s.len() as f32]).collect())
        }
    }

    #[test]
    fn sequences_are_scored_in_passes_of_bounded_size() {
        let seqs: Vec<Vec<u32>> = [PASS_TOKENS, 5, PASS_TOKENS - 5, 1, 7].iter().map(|&n| vec![0; n]).collect();
        let got = states(&Fixed(PASS_TOKENS), &seqs).unwrap();
        assert_eq!(got.iter().map(|v| v[0] as usize).collect::<Vec<_>>(), [PASS_TOKENS, 5, PASS_TOKENS - 5, 1, 7]);
    }

    #[test]
    fn metrics_render_as_prometheus_counters() {
        let m = Metrics { requests: 3, errors: 1, inputs: 5, input_tokens: 42, seconds: 0.25 };
        let text = m.render();
        for line in ["ojas_classifier_requests_total 3", "ojas_classifier_request_errors_total 1", "ojas_classifier_inputs_total 5",
                     "ojas_classifier_input_tokens_total 42", "ojas_classifier_seconds_total 0.250000",
                     "# TYPE ojas_classifier_requests_total counter"] {
            assert!(text.lines().any(|l| l == line), "missing {line:?} in\n{text}");
        }
    }
}
