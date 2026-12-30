//! `ojas serve` for an embedding model: `POST /v1/embeddings`, in the OpenAI shape.
//!
//! ```text
//! {"input": "text" | ["a", "b"], "model": "...", "encoding_format": "float" | "base64", "dimensions": N}
//! ```
//!
//! Each input becomes one unit-length vector, pooled the way the file declares
//! (`<arch>.pooling_type`). `dimensions` keeps the first N values and normalises
//! again. `base64` returns each vector as little-endian f32 bytes. An input longer
//! than the model's context is refused, not cut.
//!
//! A bidirectional encoder embeds every input of the requests that arrived together
//! in shared GPU passes. A causal decoder that pools its last token runs one input
//! at a time.
//!
//! A two-tower image-text model (both towers in one file, on the CPU) takes images
//! beside texts, as the content parts a chat message carries them in, and puts both
//! in one space, so a text's vector ranks images by cosine:
//!
//! ```text
//! {"input": ["a red truck", {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]}
//! ```
//!
//! An image is inline data; a remote URL is refused, never fetched.

// The sentence encoders run on Metal, and on CUDA in a build with the `cuda` feature.
// Elsewhere `serve` refuses before loading one, and the code past the refusal is never
// reached.
#![cfg_attr(not(any(target_os = "macos", feature = "cuda")), allow(dead_code, unused_variables, unused_imports))]
#![allow(unreachable_code)]

use super::images::{part, Part};
use super::{health, ready, send, send_err, send_json, serve_http_batches, set_shared_headers, Conn, Front, Identity, Loading};
use crate::flags::RunOpts;
use anyhow::{Context, Result};
use ojas_decision::Image;
use ojas_formats::gguf::{Gguf, Meta};
use ojas_tokenize::{Bpe, WordPiece};
use serde_json::{json, Value};
use std::fmt::Write as _;

/// Most requests answered together.
const MAX_BATCH: usize = 32;

/// Most inputs one request may carry.
const MAX_INPUTS: usize = 2048;

/// Tokens a bidirectional encoder takes in one GPU pass; an input longer than this
/// gets a pass to itself.
const PASS_TOKENS: usize = 8192;

/// `<arch>.pooling_type` in the reference's numbering: 1 mean, 2 first token, 3 last
/// token, 4 rank. `None` when the file declares no pooling.
fn pooling_type(g: &Gguf) -> Option<i64> {
    match g.meta.get(&format!("{}.pooling_type", g.arch())) {
        Some(Meta::U32(v)) => Some(*v as i64),
        Some(Meta::I32(v)) => Some(*v as i64),
        _ => None,
    }.filter(|v| *v > 0)
}

/// Whether `path` is an embedding model, read from the header alone: its metadata
/// says how per-token states pool into one vector.
pub(crate) fn is_embedding_model(path: &str) -> bool {
    Gguf::open(path).is_ok_and(|g| pooling_type(&g).is_some())
}

fn pooling_name(kind: i64) -> &'static str {
    match kind {
        1 => "mean",
        2 => "cls",
        3 => "last",
        _ => "rank",
    }
}

/// One input as its encoder takes it.
enum Item {
    /// A text's token ids, the special tokens included.
    Tokens(Vec<u32>),
    /// An image placed into the model's input ([`Encoder::place`]).
    Pixels(Vec<f32>),
}

/// A loaded encoder.
trait Encoder {
    /// Width of the vectors it returns.
    fn width(&self) -> usize;
    /// Longest text it takes, in tokens, the special tokens included.
    fn max_tokens(&self) -> usize;
    /// A text as the token ids the model reads, the special tokens included.
    fn tokens(&self, text: &str) -> Vec<u32>;
    /// Whether an input may be an image.
    fn takes_images(&self) -> bool { false }
    /// An image as the input the model reads, so a request holds that and not the
    /// decoded image.
    fn place(&self, _image: &Image) -> Result<Vec<f32>> { anyhow::bail!("this encoder takes no images") }
    /// Most inputs one request may carry.
    fn max_inputs(&self) -> usize { MAX_INPUTS }
    /// One vector per item, not normalised.
    fn embed(&self, items: &[Item]) -> Result<Vec<Vec<f32>>>;
}

/// The token sequences of a request to an encoder that takes no images.
fn token_seqs(items: &[Item]) -> Result<Vec<Vec<u32>>> {
    items.iter().map(|item| match item {
        Item::Tokens(ids) => Ok(ids.clone()),
        Item::Pixels(_) => Err(anyhow::anyhow!("this encoder takes no images")),
    }).collect()
}

/// One vector per sequence from an encoder that takes several a pass: `pass` is given
/// runs of sequences of at most [`PASS_TOKENS`] tokens together.
fn embed_in_passes(seqs: &[Vec<u32>], pass: impl Fn(&[Vec<u32>]) -> Result<Vec<Vec<f32>>>) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(seqs.len());
    let mut from = 0usize;
    while from < seqs.len() {
        let (mut to, mut used) = (from + 1, seqs[from].len());
        while to < seqs.len() && used + seqs[to].len() <= PASS_TOKENS {
            used += seqs[to].len();
            to += 1;
        }
        out.extend(pass(&seqs[from..to])?);
        from = to;
    }
    Ok(out)
}

/// The special tokens the file asks to surround a text with.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Specials {
    pub(super) bos: Option<u32>,
    pub(super) eos: Option<u32>,
}

impl Specials {
    pub(super) fn from_gguf(g: &Gguf) -> Result<Specials> {
        let flag = |k: &str| g.meta_bool(&format!("tokenizer.ggml.add_{k}_token")) == Some(true);
        let id = |k: &str| g.meta_u32(&format!("tokenizer.ggml.{k}_token_id")).with_context(|| format!("no tokenizer.ggml.{k}_token_id"));
        Ok(Specials {
            bos: if flag("bos") { Some(id("bos")?) } else { None },
            eos: if flag("eos") { Some(id("eos")?) } else { None },
        })
    }

    pub(super) fn wrap(&self, text: impl Iterator<Item = u32>) -> Vec<u32> {
        self.bos.into_iter().chain(text).chain(self.eos).collect()
    }
}

/// How a file's texts become ids: merges, or WordPiece, which frames every text with
/// its own `[CLS]` and `[SEP]`.
pub(super) enum Tok {
    Merges(Bpe, Specials),
    WordPiece(WordPiece),
}

impl Tok {
    pub(super) fn from_gguf(g: &Gguf) -> Result<Tok> {
        match WordPiece::from_gguf(g) {
            Some(w) => Ok(Tok::WordPiece(w)),
            None => Ok(Tok::Merges(Bpe::from_gguf(g), Specials::from_gguf(g)?)),
        }
    }

    pub(super) fn ids(&self, text: &str) -> Vec<u32> {
        match self {
            Tok::Merges(bpe, specials) => specials.wrap(bpe.encode(text).into_iter().map(|t| t as u32)),
            Tok::WordPiece(w) => w.encode_framed(text),
        }
    }
}

/// One input of a request.
#[derive(Debug, PartialEq)]
enum Input {
    Text(String),
    /// A `data:` URL holding an image.
    Image(String),
}

/// A parsed request body.
#[derive(Debug, PartialEq)]
struct Embeddings {
    inputs: Vec<Input>,
    base64: bool,
    /// Values kept of each vector; the model's width when absent.
    dimensions: Option<usize>,
}

/// An error reply: the status and the message.
type Refusal = (&'static str, String);

fn bad(msg: impl Into<String>) -> Refusal { ("400 Bad Request", msg.into()) }

/// What a request may hold, as the encoder serving it allows.
#[derive(Clone, Copy)]
struct Limits {
    /// Width of the model's vectors.
    width: usize,
    max_inputs: usize,
    /// Whether an input may be an image part.
    images: bool,
}

/// Read a request body. `model` is accepted and not checked: one model is served.
fn parse(body: &[u8], limits: Limits) -> Result<Embeddings, Refusal> {
    let Limits { width, max_inputs, images } = limits;
    let body: Value = serde_json::from_slice(body).map_err(|_| bad("the request body is not valid JSON"))?;
    let body = body.as_object().ok_or_else(|| bad("the request body must be a JSON object"))?;
    let shape = if images { "input must be a string, an image part, or a non-empty array of them" }
                else { "input must be a string or a non-empty array of strings" };
    let one = |v: &Value| -> Result<Input, Refusal> {
        match v {
            Value::String(s) => Ok(Input::Text(s.clone())),
            Value::Object(_) if images => match part(v).map_err(|e| bad(format!("{e:#}")))? {
                Part::Text(t) => Ok(Input::Text(t.to_string())),
                Part::Image(url) => Ok(Input::Image(url)),
            },
            _ => Err(bad(shape)),
        }
    };
    let inputs: Vec<Input> = match body.get("input") {
        Some(Value::Array(items)) if !items.is_empty() => {
            if items.len() > max_inputs {
                return Err(bad(format!("input has {} entries; at most {max_inputs} are taken in one request", items.len())));
            }
            items.iter().map(one).collect::<Result<_, _>>()?
        }
        Some(v @ (Value::String(_) | Value::Object(_))) => vec![one(v)?],
        _ => return Err(bad(shape)),
    };
    if let Some(i) = inputs.iter().position(|input| matches!(input, Input::Text(t) if t.is_empty())) {
        return Err(bad(format!("input {i} is empty")));
    }
    let base64 = match body.get("encoding_format") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) if s == "float" => false,
        Some(Value::String(s)) if s == "base64" => true,
        Some(_) => return Err(bad("encoding_format must be \"float\" or \"base64\"")),
    };
    let dimensions = match body.get("dimensions") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64().filter(|n| (1..=width as u64).contains(n)) {
            Some(n) => Some(n as usize),
            None => return Err(bad(format!("dimensions {v} is outside 1..={width}, the model's width"))),
        },
    };
    Ok(Embeddings { inputs, base64, dimensions })
}

/// Each input as its encoder takes it: a text as token ids, refusing one the model
/// has no room for, and an image decoded and placed.
fn prepare(inputs: &[Input], enc: &dyn Encoder) -> Result<Vec<Item>, Refusal> {
    let max = enc.max_tokens();
    inputs.iter().enumerate().map(|(i, input)| match input {
        Input::Text(text) => {
            let ids = enc.tokens(text);
            if ids.len() > max {
                return Err(bad(format!("input {i} is {} tokens; the model takes at most {max}", ids.len())));
            }
            Ok(Item::Tokens(ids))
        }
        Input::Image(url) => Image::from_data_url(url).and_then(|image| enc.place(&image)).map(Item::Pixels)
            .map_err(|e| bad(format!("input {i}: {e:#}"))),
    }).collect()
}

/// Tokens among `items`: what a response reports as used.
fn token_count(items: &[Item]) -> usize {
    items.iter().map(|item| if let Item::Tokens(ids) = item { ids.len() } else { 0 }).sum()
}

/// The first `keep` values of `v`, scaled to unit length.
fn unit(v: &[f32], keep: usize) -> Vec<f32> {
    let v = &v[..keep.min(v.len())];
    let norm = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(1e-12);
    v.iter().map(|&x| (x as f64 / norm) as f32).collect()
}

fn base64_into(out: &mut String, bytes: &[u8]) {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() { out.push(ALPHABET[(n >> shift) as usize & 63] as char) } else { out.push('=') }
        }
    }
}

/// The response body. Written directly: a vector of a thousand floats through a
/// JSON tree costs more than embedding a short text.
fn response_body(model: &str, rows: &[Vec<f32>], base64: bool, tokens: usize) -> String {
    let mut s = String::from("{\"object\":\"list\",\"data\":[");
    for (i, v) in rows.iter().enumerate() {
        if i > 0 { s.push(','); }
        let _ = write!(s, "{{\"object\":\"embedding\",\"index\":{i},\"embedding\":");
        if base64 {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            s.push('"');
            base64_into(&mut s, &bytes);
            s.push('"');
        } else {
            s.push('[');
            for (j, x) in v.iter().enumerate() {
                if j > 0 { s.push(','); }
                let _ = write!(s, "{x}");
            }
            s.push(']');
        }
        s.push('}');
    }
    let _ = write!(s, "],\"model\":{},\"usage\":{{\"prompt_tokens\":{tokens},\"total_tokens\":{tokens}}}}}", json!(model));
    s
}

/// Counters `GET /metrics` reports, in the Prometheus text format.
#[derive(Clone, Copy, Debug, Default)]
struct Metrics {
    /// Requests answered.
    requests: u64,
    /// Requests refused or failed.
    errors: u64,
    /// Inputs embedded, texts and images.
    inputs: u64,
    /// Images among them.
    images: u64,
    /// Tokens embedded, the special tokens included.
    input_tokens: u64,
    /// Time spent embedding, seconds.
    seconds: f64,
}

impl Metrics {
    fn render(&self) -> String {
        let counters: [(&str, &str, String); 6] = [
            ("requests_total", "Embedding requests answered.", self.requests.to_string()),
            ("request_errors_total", "Embedding requests refused or failed.", self.errors.to_string()),
            ("inputs_total", "Inputs embedded.", self.inputs.to_string()),
            ("images_total", "Images embedded.", self.images.to_string()),
            ("input_tokens_total", "Tokens embedded.", self.input_tokens.to_string()),
            ("seconds_total", "Time spent embedding, in seconds.", format!("{:.6}", self.seconds)),
        ];
        counters.iter().map(|(name, help, value)| {
            format!("# HELP ojas_embedding_{name} {help}\n# TYPE ojas_embedding_{name} counter\nojas_embedding_{name} {value}\n")
        }).collect()
    }
}

/// Write a reply on its own thread, so a client slow to read holds up no one.
fn reply(mut stream: Conn, result: Result<String, Refusal>) {
    std::thread::spawn(move || match result {
        Ok(body) => send(&mut stream, "200 OK", "application/json", body.as_bytes()),
        Err((status, msg)) => send_err(&mut stream, status, &msg),
    });
}

/// One request's vectors as its response body.
fn answer(model: &str, req: &Embeddings, vectors: &[Vec<f32>], width: usize, tokens: usize) -> Result<String, Refusal> {
    if vectors.iter().flatten().any(|x| !x.is_finite()) {
        return Err(("500 Internal Server Error", "the model produced a non-finite embedding".to_string()));
    }
    let rows: Vec<Vec<f32>> = vectors.iter().map(|v| unit(v, req.dimensions.unwrap_or(width))).collect();
    Ok(response_body(model, &rows, req.base64, tokens))
}

/// What the server says about the model it loaded.
struct About {
    /// The id `/v1/models` and every response carry.
    name: String,
    /// What it embeds: `embedding` (texts) or `image-text embedding`.
    kind: &'static str,
    backend: &'static str,
    pooling: &'static str,
    /// Whether several inputs share a pass.
    packed: bool,
    load_s: f64,
}

/// The id a model is served under: the file's `general.name`, else its file name.
fn served_name(name: Option<&str>, path: &str) -> String {
    match name {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => std::path::Path::new(path).file_stem().map_or_else(|| "model".to_string(), |s| s.to_string_lossy().into_owned()),
    }
}

/// What a sentence-encoder backend reads from the file before it loads the weights.
struct Header {
    g: Gguf,
    arch: String,
    /// `pooling_type`: 1 mean, 2 first token, 3 last token.
    pooling: i64,
    tok: Tok,
    name: String,
    /// The longest input of a causal decoder, which keeps keys and values for the
    /// positions it has seen: the context it is loaded with. A bidirectional encoder
    /// keeps none.
    causal_context: usize,
}

impl Header {
    fn read(path: &str, context: usize) -> Result<Header> {
        let g = Gguf::open(path)?;
        let arch = g.arch();
        let pooling = pooling_type(&g).context("this file declares no pooling")?;
        anyhow::ensure!(pooling <= 3, "{arch}: rank pooling (a reranker) is not served; /v1/embeddings needs mean, first-token or last-token pooling");
        // The encoder would load, and the merge tokenizer would hand it the wrong ids.
        anyhow::ensure!(ojas_tokenize::Unigram::from_gguf(&g).is_none(),
            "{arch}: embeddings over a unigram vocabulary (tokenizer.ggml.model = \"t5\") are not served");
        let tok = Tok::from_gguf(&g)?;
        let name = served_name(match g.meta.get("general.name") { Some(Meta::Str(s)) => Some(s), _ => None }, path);
        let trained = g.meta_u32(&format!("{arch}.context_length")).map_or(context, |n| n as usize);
        Ok(Header { g, arch, pooling, tok, name, causal_context: context.min(trained).max(1) })
    }
}

/// Serve `enc` on `front`. Requests that arrive while others are being answered
/// wait, and are then embedded together.
fn serve_encoder(enc: &dyn Encoder, about: &About, opts: &RunOpts, front: &Front, loading: Loading, identity: &Identity) -> Result<()> {
    let (width, max_tokens) = (enc.width(), enc.max_tokens());
    let limits = Limits { width, max_inputs: enc.max_inputs(), images: enc.takes_images() };
    eprintln!("  {} | {} model | {} | {} pooling | width {width} | ctx {max_tokens} | loaded in {:.1}s",
        about.name, about.kind, about.backend, about.pooling, about.load_s);
    eprintln!("  {} sha256 {} | engine {}", identity.file, identity.sha256, super::REVISION);
    eprintln!("  listening on {}  ({}; {})", front.url(),
        if about.packed { "inputs embedded together" } else { "one input at a time" }, front.auth.describe());
    eprintln!("  POST /v1/embeddings  GET /health  GET /ready  GET /v1/models  GET /props  GET /metrics");
    let props = json!({
        "model": about.name, "kind": about.kind, "backend": about.backend, "pooling": about.pooling,
        "embedding_length": width, "n_ctx": max_tokens, "max_inputs": limits.max_inputs, "max_batch": MAX_BATCH,
        "images": limits.images, "load_seconds": about.load_s,
    });
    let mut metrics = Metrics::default();
    loading.finish();
    super::drain_on_sigterm(std::time::Duration::from_secs_f64(opts.drain_secs.max(0.0)));
    serve_http_batches(front, MAX_BATCH, |batch| {
        let mut pending: Vec<(Conn, Embeddings, Vec<Item>)> = Vec::new();
        for (mut stream, req, route) in batch {
            match (req.method.as_str(), route.as_str()) {
                ("POST", "/v1/embeddings" | "/embeddings") => {
                    // The inputs go once prepared: an image's base64 is not held while the request waits.
                    match parse(&req.body, limits).and_then(|mut r| Ok((prepare(&std::mem::take(&mut r.inputs), enc)?, r))) {
                        Ok((items, r)) => pending.push((stream, r, items)),
                        Err(refused) => {
                            metrics.errors += 1;
                            reply(stream, Err(refused));
                        }
                    }
                }
                ("GET", "/metrics") => send(&mut stream, "200 OK", "text/plain; version=0.0.4", metrics.render().as_bytes()),
                ("GET", "/props") => send_json(&mut stream, "200 OK", &props),
                ("GET", "/health") => health(&mut stream),
                ("GET", "/ready") => ready(&mut stream),
                ("GET", "/v1/models") => {
                    let mut entry = json!({"id": about.name, "object": "model", "owned_by": "ojas"});
                    identity.describe(&mut entry);
                    send_json(&mut stream, "200 OK", &json!({"object": "list", "data": [entry]}))
                }
                _ => send_err(&mut stream, "404 Not Found", &format!("no route for {} {}", req.method, route)),
            }
        }
        if pending.is_empty() { return; }
        // Every pending request's inputs go to the encoder as one list.
        let (mut all, mut counts) = (Vec::new(), Vec::new());
        let pending: Vec<(Conn, Embeddings)> = pending.into_iter().map(|(stream, req, items)| {
            counts.push((items.len(), token_count(&items), items.iter().filter(|item| matches!(item, Item::Pixels(_))).count()));
            all.extend(items);
            (stream, req)
        }).collect();
        let t = std::time::Instant::now();
        let result = enc.embed(&all).and_then(|v| {
            anyhow::ensure!(v.len() == all.len(), "the encoder returned {} vectors for {} inputs", v.len(), all.len());
            Ok(v)
        });
        metrics.seconds += t.elapsed().as_secs_f64();
        let mut at = 0usize;
        for ((stream, req), (inputs, tokens, images)) in pending.into_iter().zip(counts) {
            let mine = at..at + inputs;
            at = mine.end;
            let body = match &result {
                Ok(vectors) => answer(&about.name, &req, &vectors[mine], width, tokens),
                Err(e) => Err(("500 Internal Server Error", format!("{e:#}"))),
            };
            match &body {
                Ok(_) => {
                    metrics.requests += 1;
                    metrics.inputs += inputs as u64;
                    metrics.images += images as u64;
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
    use ojas_core::Model;
    use ojas_models::decoder::{DecoderGpu, PRECISION_AUTO};

    struct MetalEncoder<'a> {
        dec: DecoderGpu<'a>,
        tok: Tok,
        /// A bidirectional encoder, which pools on the GPU and takes many sequences a
        /// pass; otherwise a causal decoder read at its last token.
        packed: bool,
    }

    impl Encoder for MetalEncoder<'_> {
        fn width(&self) -> usize {
            if self.packed { self.dec.text_embedding_width().unwrap_or(0) } else { self.dec.hidden_dim() }
        }

        fn max_tokens(&self) -> usize {
            if self.packed { self.dec.text_encoder_max_positions().unwrap_or(0) } else { self.dec.max_seq() }
        }

        fn tokens(&self, text: &str) -> Vec<u32> {
            self.tok.ids(text)
        }

        fn embed(&self, items: &[Item]) -> Result<Vec<Vec<f32>>> {
            let seqs = token_seqs(items)?;
            if !self.packed {
                return seqs.iter().map(|s| {
                    let v = self.dec.embed_ids(s).map_err(anyhow::Error::msg)?;
                    match ojas_core::device_fault::peek() {
                        Some(fault) => Err(anyhow::anyhow!("{fault}")),
                        None => Ok(v),
                    }
                }).collect();
            }
            embed_in_passes(&seqs, |pass| self.dec.embed_text(pass))
        }
    }

    pub(super) fn serve(path: &str, opts: &RunOpts, context: usize, front: Front, loading: Loading,
                        hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
        use crate::backend::Device;
        anyhow::ensure!(matches!(opts.device, Device::Auto | Device::Metal),
            "embedding models run on Metal; --device {:?} cannot serve one", opts.device);
        let t = std::time::Instant::now();
        let Header { mut g, arch, pooling, tok, name, causal_context } = Header::read(path, context)?;
        let causal = g.meta_bool(&format!("{arch}.attention.causal")) != Some(false);
        let max_seq = if causal { causal_context } else { 64 };
        g.sidecars = false;
        let gpu = ojas_metal::MetalGpu::new().map_err(|e| anyhow::anyhow!("{e}")).context("opening the Metal GPU")?;
        let dec = DecoderGpu::load(&gpu, &mut g, max_seq, opts.precision.unwrap_or(PRECISION_AUTO), None, None)
            .with_context(|| format!("loading {path} as an embedding model"))?;
        let packed = dec.has_text_encoder();
        anyhow::ensure!(packed || pooling == 3,
            "{arch}: {} pooling over a causal decoder is not implemented; only last-token pooling is", pooling_name(pooling));
        let enc = MetalEncoder { dec, tok, packed };
        anyhow::ensure!(enc.width() > 0 && enc.max_tokens() > 0, "{arch}: the encoder reports no width or context");
        let identity = Identity::finish(hashing)?;
        set_shared_headers(opts, &identity);
        let about = About { name, kind: "embedding", backend: "metal", pooling: pooling_name(pooling), packed, load_s: t.elapsed().as_secs_f64() };
        serve_encoder(&enc, &about, opts, &front, loading, &identity)
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use ojas_core::Model;
    use ojas_cuda::{CudaBert, CudaDecEmbed, CudaSsm};

    /// A bidirectional encoder, which takes many sequences a pass, or a causal decoder
    /// read at its last token.
    enum Net {
        Packed(CudaBert),
        Causal(CudaSsm),
        /// A qwen2 or qwen3 decoder, many sequences a pass.
        Dense(CudaDecEmbed),
    }

    struct CudaEncoder {
        net: Net,
        tok: Tok,
    }

    impl Encoder for CudaEncoder {
        fn width(&self) -> usize {
            match &self.net {
                Net::Packed(enc) => enc.embedding_width(),
                Net::Causal(dec) => dec.hidden_dim(),
                Net::Dense(dec) => dec.width(),
            }
        }

        fn max_tokens(&self) -> usize {
            match &self.net {
                Net::Packed(enc) => enc.max_positions(),
                Net::Causal(dec) => dec.context_capacity(),
                Net::Dense(dec) => dec.max_positions(),
            }
        }

        fn tokens(&self, text: &str) -> Vec<u32> {
            self.tok.ids(text)
        }

        fn embed(&self, items: &[Item]) -> Result<Vec<Vec<f32>>> {
            let seqs = token_seqs(items)?;
            match &self.net {
                Net::Packed(enc) => embed_in_passes(&seqs, |pass| enc.embed_text(pass)),
                Net::Causal(dec) => seqs.iter().map(|s| dec.last_hidden(s)).collect(),
                Net::Dense(dec) => embed_in_passes(&seqs, |pass| dec.last_hidden(pass)),
            }
        }
    }

    pub(super) fn serve(path: &str, opts: &RunOpts, context: usize, front: Front, loading: Loading,
                        hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
        let t = std::time::Instant::now();
        let Header { mut g, arch, pooling, tok, name, causal_context } = Header::read(path, context)?;
        let net = if ojas_cuda::bert::is_text_encoder(&g) {
            Net::Packed(CudaBert::load(0, &mut g).with_context(|| format!("loading {path} as an embedding model"))?)
        } else {
            anyhow::ensure!(pooling == 3,
                "{arch}: {} pooling over a causal decoder is not implemented; only last-token pooling is", pooling_name(pooling));
            anyhow::ensure!(matches!(arch.as_str(), "qwen35" | "qwen2" | "qwen3"),
                "no CUDA embedding decoder for architecture {arch:?} (qwen35, qwen3 and qwen2 only)");
            if arch == "qwen35" {
                Net::Causal(CudaSsm::load(&mut g, causal_context).with_context(|| format!("loading {path} as an embedding model"))?)
            } else {
                Net::Dense(CudaDecEmbed::load(0, &mut g, causal_context.min(8192)).with_context(|| format!("loading {path} as an embedding model"))?)
            }
        };
        let packed = matches!(net, Net::Packed(_) | Net::Dense(_));
        let enc = CudaEncoder { net, tok };
        anyhow::ensure!(enc.width() > 0 && enc.max_tokens() > 0, "{arch}: the encoder reports no width or context");
        let identity = Identity::finish(hashing)?;
        set_shared_headers(opts, &identity);
        let about = About { name, kind: "embedding", backend: "cuda", pooling: pooling_name(pooling), packed, load_s: t.elapsed().as_secs_f64() };
        serve_encoder(&enc, &about, opts, &front, loading, &identity)
    }
}

/// The CPU backend: the post-norm encoders (BERT, bge, e5, nomic-bert) and the qwen
/// decoders read at their last token. One input at a time.
mod cpu {
    use super::*;
    use ojas_cpu::cpu_encoder::CpuEncoder;
    use ojas_cpu::cpu_qwen::CpuQwen;

    enum Net {
        Encoder(CpuEncoder),
        Decoder(CpuQwen),
    }

    struct CpuBackend {
        net: Net,
        tok: Tok,
        width: usize,
        max_tokens: usize,
    }

    impl Encoder for CpuBackend {
        fn width(&self) -> usize { self.width }

        fn max_tokens(&self) -> usize { self.max_tokens }

        fn tokens(&self, text: &str) -> Vec<u32> { self.tok.ids(text) }

        fn embed(&self, items: &[Item]) -> Result<Vec<Vec<f32>>> {
            token_seqs(items)?.iter().map(|s| match &self.net {
                Net::Encoder(e) => e.embed(s),
                Net::Decoder(d) => d.last_hidden(s),
            }).collect()
        }
    }

    pub(super) fn serve(path: &str, opts: &RunOpts, context: usize, front: Front, loading: Loading,
                        hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
        let t = std::time::Instant::now();
        let Header { mut g, arch, pooling, tok, name, causal_context } = Header::read(path, context)?;
        let (net, width, max_tokens) = if ojas_arch::text_encoder::is_text_encoder(&g) {
            let e = CpuEncoder::load(&mut g).with_context(|| format!("loading {path} as an embedding model"))?;
            let (w, m) = (e.width(), e.spec().max_positions as usize);
            (Net::Encoder(e), w, m)
        } else {
            anyhow::ensure!(pooling == 3 && matches!(arch.as_str(), "qwen2" | "qwen3"),
                "{arch}: on the CPU, embeddings come from post-norm encoders and from qwen2 and qwen3 read at their last token");
            let d = CpuQwen::load(&mut g).with_context(|| format!("loading {path} as an embedding model"))?;
            let w = ojas_core::Model::hidden_dim(&d);
            (Net::Decoder(d), w, causal_context)
        };
        let packed = false;
        let enc = CpuBackend { net, tok, width, max_tokens };
        let identity = Identity::finish(hashing)?;
        set_shared_headers(opts, &identity);
        let about = About { name, kind: "embedding", backend: "cpu", pooling: pooling_name(pooling), packed, load_s: t.elapsed().as_secs_f64() };
        serve_encoder(&enc, &about, opts, &front, loading, &identity)
    }
}

/// Most inputs one request to a two-tower model may carry: each is a CPU pass of its own.
const MAX_TOWER_INPUTS: usize = 64;

/// Both towers of an image-text file, on the CPU, one input a pass.
struct Towers(ojas_vision::ImageText);

impl Encoder for Towers {
    fn width(&self) -> usize { self.0.width() }

    fn max_tokens(&self) -> usize { self.0.max_tokens() }

    fn tokens(&self, text: &str) -> Vec<u32> { self.0.tokens(text) }

    fn takes_images(&self) -> bool { true }

    fn max_inputs(&self) -> usize { MAX_TOWER_INPUTS }

    fn place(&self, image: &Image) -> Result<Vec<f32>> {
        self.0.place(&ojas_vision::Frame::Rgb8 { w: image.width, h: image.height, data: &image.rgb })
    }

    fn embed(&self, items: &[Item]) -> Result<Vec<Vec<f32>>> {
        items.iter().map(|item| match item {
            Item::Tokens(ids) => self.0.embed_tokens(ids),
            Item::Pixels(chw) => self.0.embed_pixels(chw),
        }).collect()
    }
}

/// `ojas serve` for a two-tower image-text model (`ojas_vision::is_image_text`): texts
/// and images on `/v1/embeddings`, in one space. `front` is already listening and
/// `loading` answers its probes until the model is in.
pub(crate) fn serve_image_text(path: &str, opts: &RunOpts, front: Front, loading: Loading,
                               hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
    use crate::backend::Device;
    anyhow::ensure!(matches!(opts.device, Device::Auto | Device::Cpu),
        "image-text models run on the CPU; --device {:?} cannot serve one", opts.device);
    let t = std::time::Instant::now();
    let runtime = ojas_vision::Runtime::new(ojas_vision::RuntimeCfg::default())?;
    let enc = Towers(runtime.image_text(path).with_context(|| format!("loading {path} as an image-text model"))?);
    let identity = Identity::finish(hashing)?;
    set_shared_headers(opts, &identity);
    let about = About { name: served_name(enc.0.name(), path), kind: "image-text embedding", backend: "cpu", pooling: "last",
                        packed: false, load_s: t.elapsed().as_secs_f64() };
    serve_encoder(&enc, &about, opts, &front, loading, &identity)
}

/// `ojas serve` for an embedding model. `front` is already listening and `loading`
/// answers its probes until the model is in. `context` bounds a causal encoder's input.
pub(crate) fn serve(path: &str, opts: &RunOpts, context: usize, front: Front, loading: Loading,
                    hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
    if opts.device == crate::backend::Device::Cpu
        || (opts.device == crate::backend::Device::Auto && cfg!(not(any(target_os = "macos", feature = "cuda")))) {
        return cpu::serve(path, opts, context, front, loading, hashing);
    }
    // CUDA when asked for, and for `auto` where there is no Metal.
    #[cfg(feature = "cuda")]
    if opts.device == crate::backend::Device::Cuda || (cfg!(not(target_os = "macos")) && opts.device == crate::backend::Device::Auto) {
        return cuda::serve(path, opts, context, front, loading, hashing);
    }
    #[cfg(target_os = "macos")]
    return metal::serve(path, opts, context, front, loading, hashing);
    #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
    anyhow::bail!("embedding models run on CUDA or the CPU in this build; --device {:?} cannot serve one", opts.device);
    #[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
    anyhow::bail!("embedding models run on the CPU in this build; --device {:?} cannot serve one", opts.device)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXTS: Limits = Limits { width: 8, max_inputs: MAX_INPUTS, images: false };
    const TEXTS_AND_IMAGES: Limits = Limits { width: 8, max_inputs: 3, images: true };

    /// A 2×1 PNG: one red pixel, one blue.
    const PNG_2X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGP4zwAE/wEHAAH/4iOeWQAAAABJRU5ErkJggg==";

    fn parsed(body: &str) -> Result<Embeddings, Refusal> { parse(body.as_bytes(), TEXTS) }

    fn text(s: &str) -> Input { Input::Text(s.into()) }

    fn image_part() -> Value {
        json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{PNG_2X1}")}})
    }

    /// An encoder of three-token contexts: a token per byte, and an image placed as its size.
    struct Bytes;

    impl Encoder for Bytes {
        fn width(&self) -> usize { 2 }
        fn max_tokens(&self) -> usize { 3 }
        fn tokens(&self, text: &str) -> Vec<u32> { text.bytes().map(u32::from).collect() }
        fn takes_images(&self) -> bool { true }
        fn place(&self, image: &Image) -> Result<Vec<f32>> { Ok(vec![image.width as f32, image.height as f32]) }
        fn embed(&self, items: &[Item]) -> Result<Vec<Vec<f32>>> { Ok(items.iter().map(|_| vec![1.0, 0.0]).collect()) }
    }

    #[test]
    fn input_is_one_string_or_a_list_of_them() {
        let one = parsed(r#"{"input": "a cat", "model": "any"}"#).unwrap();
        assert_eq!(one, Embeddings { inputs: vec![text("a cat")], base64: false, dimensions: None });
        let many = parsed(r#"{"input": ["a", "b", "c"], "encoding_format": "float", "dimensions": null}"#).unwrap();
        assert_eq!(many.inputs, [text("a"), text("b"), text("c")]);
        assert!(!many.base64);
    }

    #[test]
    fn an_image_text_model_takes_image_parts_among_the_texts() {
        let url = format!("data:image/png;base64,{PNG_2X1}");
        let body = json!({"input": ["a cat", image_part(), {"type": "text", "text": "a dog"}]}).to_string();
        let r = parse(body.as_bytes(), TEXTS_AND_IMAGES).unwrap();
        assert_eq!(r.inputs, [text("a cat"), Input::Image(url.clone()), text("a dog")]);
        // one part alone, and the Messages API spelling of an image
        let alone = parse(json!({"input": image_part()}).to_string().as_bytes(), TEXTS_AND_IMAGES).unwrap();
        assert_eq!(alone.inputs, [Input::Image(url.clone())]);
        let block = json!({"input": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_2X1}}]});
        assert_eq!(parse(block.to_string().as_bytes(), TEXTS_AND_IMAGES).unwrap().inputs, [Input::Image(url)]);
    }

    #[test]
    fn remote_images_unknown_parts_and_images_for_a_text_model_are_refused() {
        let remote = json!({"input": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]}).to_string();
        let (status, msg) = parse(remote.as_bytes(), TEXTS_AND_IMAGES).unwrap_err();
        assert_eq!(status, "400 Bad Request");
        assert!(msg.contains("remote URLs are not fetched"), "{msg}");
        for body in [json!({"input": [{"type": "audio", "data": "x"}]}), json!({"input": [{"image_url": "data:image/png;base64,AAAA"}]}),
                     json!({"input": [{"type": "text", "text": ""}]}), json!({"input": [["a"]]})] {
            assert_eq!(parse(body.to_string().as_bytes(), TEXTS_AND_IMAGES).unwrap_err().0, "400 Bad Request", "{body}");
        }
        // a model without an image tower takes strings alone
        let (status, msg) = parsed(&json!({"input": [image_part()]}).to_string()).unwrap_err();
        assert_eq!(status, "400 Bad Request");
        assert!(msg.contains("array of strings"), "{msg}");
        assert!(parsed(&json!({"input": image_part()}).to_string()).is_err());
        // the encoder's own bound on inputs
        let many = json!({"input": ["a", "b", "c", "d"]}).to_string();
        assert!(parse(many.as_bytes(), TEXTS_AND_IMAGES).unwrap_err().1.contains("at most 3"));
    }

    #[test]
    fn inputs_become_token_ids_and_placed_images() {
        let enc = Bytes;
        let url = format!("data:image/png;base64,{PNG_2X1}");
        let items = prepare(&[text("ab"), Input::Image(url)], &enc).unwrap();
        assert!(matches!(&items[0], Item::Tokens(ids) if ids == &[97, 98]));
        assert!(matches!(&items[1], Item::Pixels(placed) if placed == &[2.0, 1.0]));
        assert_eq!(token_count(&items), 2, "an image counts no tokens");
        // a text past the context and an image that does not decode are the client's errors
        let (status, msg) = prepare(&[text("ab"), text("abcd")], &enc).err().unwrap();
        assert_eq!(status, "400 Bad Request");
        assert!(msg.contains("input 1 is 4 tokens") && msg.contains("at most 3"), "{msg}");
        let (status, msg) = prepare(&[Input::Image("data:image/png;base64,aGVsbG8=".into())], &enc).err().unwrap();
        assert_eq!(status, "400 Bad Request");
        assert!(msg.starts_with("input 0:"), "{msg}");
    }

    #[test]
    fn malformed_requests_are_bad_requests() {
        for body in ["not json", "[]", "{}", r#"{"input": 3}"#, r#"{"input": []}"#, r#"{"input": ["a", 1]}"#,
                     r#"{"input": [[1, 2]]}"#, r#"{"input": ""}"#, r#"{"input": ["a", ""]}"#,
                     r#"{"input": "a", "encoding_format": "hex"}"#, r#"{"input": "a", "encoding_format": 1}"#,
                     r#"{"input": "a", "dimensions": 0}"#, r#"{"input": "a", "dimensions": 9}"#,
                     r#"{"input": "a", "dimensions": 2.5}"#, r#"{"input": "a", "dimensions": "4"}"#] {
            let (status, msg) = parsed(body).expect_err(body);
            assert_eq!(status, "400 Bad Request", "{body}");
            assert!(!msg.is_empty());
        }
        let many = json!({"input": vec!["a"; MAX_INPUTS + 1]}).to_string();
        assert!(parsed(&many).unwrap_err().1.contains("at most"));
    }

    #[test]
    fn dimensions_up_to_the_width_and_base64_are_read() {
        let r = parsed(r#"{"input": "a", "encoding_format": "base64", "dimensions": 8}"#).unwrap();
        assert_eq!((r.base64, r.dimensions), (true, Some(8)));
        assert!(parsed(r#"{"input": "a", "dimensions": 9}"#).unwrap_err().1.contains("1..=8"));
    }

    #[test]
    fn a_shortened_vector_is_unit_length_again() {
        let v = unit(&[3.0, 4.0, 12.0], 3);
        assert!((v.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(unit(&[3.0, 4.0, 12.0], 2), [0.6, 0.8]);
        assert_eq!(unit(&[0.0, 0.0], 2), [0.0, 0.0]);
    }

    #[test]
    fn base64_pads_to_whole_groups() {
        for (bytes, want) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg=="), ("foobar", "Zm9vYmFy")] {
            let mut s = String::new();
            base64_into(&mut s, bytes.as_bytes());
            assert_eq!(s, want);
        }
    }

    #[test]
    fn the_response_has_the_openai_shape() {
        let rows = vec![vec![0.5f32, -0.25], vec![1.0, 1e-7]];
        let v: Value = serde_json::from_str(&response_body("m \"1\"", &rows, false, 7)).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["model"], "m \"1\"");
        assert_eq!(v["usage"], json!({"prompt_tokens": 7, "total_tokens": 7}));
        let data = v["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);
        for (i, (entry, row)) in data.iter().zip(&rows).enumerate() {
            assert_eq!(entry["object"], "embedding");
            assert_eq!(entry["index"], i);
            let got: Vec<f32> = entry["embedding"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
            assert_eq!(&got, row);
        }
    }

    #[test]
    fn base64_embeddings_are_little_endian_f32() {
        let v: Value = serde_json::from_str(&response_body("m", &[vec![1.0f32, -2.0]], true, 1)).unwrap();
        // 1.0f32 is 00 00 80 3f, -2.0f32 is 00 00 00 c0.
        assert_eq!(v["data"][0]["embedding"], "AACAPwAAAMA=");
    }

    #[test]
    fn an_answer_cuts_then_normalises_and_refuses_non_finite_values() {
        let req = Embeddings { inputs: vec![text("a")], base64: false, dimensions: Some(2) };
        let v: Value = serde_json::from_str(&answer("m", &req, &[vec![3.0, 4.0, 12.0]], 3, 5).unwrap()).unwrap();
        assert_eq!(v["data"][0]["embedding"], json!([0.6, 0.8]));
        assert_eq!(answer("m", &req, &[vec![f32::NAN, 1.0, 0.0]], 3, 5).unwrap_err().0, "500 Internal Server Error");
    }

    #[test]
    fn special_tokens_surround_a_text_as_the_file_asks() {
        let text = || [7u32, 8].into_iter();
        assert_eq!(Specials { bos: None, eos: Some(2) }.wrap(text()), [7, 8, 2]);
        assert_eq!(Specials { bos: Some(1), eos: Some(2) }.wrap(text()), [1, 7, 8, 2]);
        assert_eq!(Specials::default().wrap(text()), [7, 8]);
    }

    #[test]
    fn metrics_render_as_prometheus_counters() {
        let m = Metrics { requests: 3, errors: 1, inputs: 5, images: 2, input_tokens: 42, seconds: 0.25 };
        let text = m.render();
        for line in ["ojas_embedding_requests_total 3", "ojas_embedding_request_errors_total 1", "ojas_embedding_inputs_total 5",
                     "ojas_embedding_images_total 2",
                     "ojas_embedding_input_tokens_total 42", "ojas_embedding_seconds_total 0.250000",
                     "# TYPE ojas_embedding_requests_total counter"] {
            assert!(text.lines().any(|l| l == line), "missing {line:?} in\n{text}");
        }
    }
}
