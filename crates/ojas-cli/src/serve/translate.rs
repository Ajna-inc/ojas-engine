//! `ojas serve` for a translation model: `POST /v1/translate`.
//!
//! ```text
//! {"text": "..." | ["...", ...], "source": "<language tag>", "target": "<language tag>"}
//!
//! {"model": "...", "translations": [{"text": "..."}],
//!  "usage": {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N}}
//! ```
//!
//! The tags are the model's own (`GET /props` lists them). Each text is one
//! segment for the model, normally a sentence: it is normalised, tokenised and
//! tagged here, translated by beam search, and its output detokenised and put
//! back in the target language's script here, so a caller sends and receives
//! plain text. `beams` (default 5) and `max_tokens` narrow the search.
//!
//! A text longer than the model's source window is refused, not cut: the
//! caller splits it into sentences. The model runs on the CPU, one request at
//! a time; `--precision 8` loads its matrices as int8 rows, which is faster
//! and close to the f32 result but not identical.

use super::{health, ready, send, send_err, send_json, serve_http_batches, set_shared_headers, Conn, Front, Identity, Loading};
use crate::flags::RunOpts;
use anyhow::{Context, Result};
use ojas_cpu::seq2seq_beam::BeamOpts;
use ojas_cpu::CpuSeq2Seq;
use ojas_formats::gguf::{Gguf, Meta};
use ojas_tokenize::TranslationText;
use serde_json::{json, Value};

/// Most texts one request may carry.
const MAX_TEXTS: usize = 64;
/// Most characters of one text. A model's source window is a few hundred tokens,
/// so anything near this is refused for its token count anyway; the cap bounds
/// the text rules' work before tokens are counted.
const MAX_CHARS: usize = 8192;
/// Most hypotheses a request may ask the search to keep.
const MAX_BEAMS: usize = 8;
const DEFAULT_BEAMS: usize = 5;

/// Whether `path` is a translation model, read from the header alone: an encoder
/// and a decoder, and the language tags the source is prefixed with.
pub(crate) fn is_translation_model(path: &str) -> bool {
    Gguf::open(path).is_ok_and(|g| {
        let arch = g.arch();
        g.str_arr("translate.languages").is_some()
            && g.meta_u32(&format!("{arch}.encoder.block_count")).is_some()
            && g.meta_u32(&format!("{arch}.decoder.block_count")).is_some()
    })
}

/// An error reply: the status and the message.
type Refusal = (&'static str, String);

fn bad(msg: impl Into<String>) -> Refusal { ("400 Bad Request", msg.into()) }

/// A parsed request body.
#[derive(Debug, PartialEq)]
struct Translation {
    texts: Vec<String>,
    source: String,
    target: String,
    beams: usize,
    /// Most tokens of one translation; the model's window when absent.
    max_tokens: Option<usize>,
}

/// Read a request body. `model` is accepted and not checked: one model is served.
fn parse(body: &[u8]) -> Result<Translation, Refusal> {
    let body: Value = serde_json::from_slice(body).map_err(|_| bad("the request body is not valid JSON"))?;
    let body = body.as_object().ok_or_else(|| bad("the request body must be a JSON object"))?;
    let shape = "text must be a string or a non-empty array of strings";
    let texts: Vec<String> = match body.get("text") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) if !items.is_empty() => {
            if items.len() > MAX_TEXTS {
                return Err(bad(format!("text has {} entries; at most {MAX_TEXTS} are taken in one request", items.len())));
            }
            items.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(|| bad(shape))).collect::<Result<_, _>>()?
        }
        _ => return Err(bad(shape)),
    };
    if let Some(long) = texts.iter().map(|t| t.chars().count()).find(|n| *n > MAX_CHARS) {
        return Err(bad(format!("a text of {long} characters is past the {MAX_CHARS} taken; send it sentence by sentence")));
    }
    let tag = |key: &str| match body.get(key) {
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(s.trim().to_string()),
        _ => Err(bad(format!("{key} must be a language tag, as a string"))),
    };
    let count = |key: &str, most: usize| match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 && n <= most as u64 => Ok(Some(n as usize)),
            _ => Err(bad(format!("{key} must be a whole number from 1 to {most}"))),
        },
    };
    Ok(Translation {
        texts, source: tag("source")?, target: tag("target")?,
        beams: count("beams", MAX_BEAMS)?.unwrap_or(DEFAULT_BEAMS),
        max_tokens: count("max_tokens", u32::MAX as usize)?,
    })
}

/// Counters `GET /metrics` reports, in the Prometheus text format.
#[derive(Clone, Copy, Debug, Default)]
struct Metrics {
    /// Requests answered.
    requests: u64,
    /// Requests refused or failed.
    errors: u64,
    /// Texts translated.
    texts: u64,
    source_tokens: u64,
    output_tokens: u64,
    /// Time spent preparing text and running the model, seconds.
    compute_seconds: f64,
}

impl Metrics {
    fn render(&self) -> String {
        let counters: [(&str, &str, String); 6] = [
            ("requests_total", "Translation requests answered.", self.requests.to_string()),
            ("request_errors_total", "Translation requests refused or failed.", self.errors.to_string()),
            ("texts_total", "Texts translated.", self.texts.to_string()),
            ("source_tokens_total", "Source tokens encoded.", self.source_tokens.to_string()),
            ("output_tokens_total", "Tokens of the translations returned.", self.output_tokens.to_string()),
            ("compute_seconds_total", "Time spent translating, in seconds.", format!("{:.6}", self.compute_seconds)),
        ];
        counters.iter().map(|(name, help, value)| {
            format!("# HELP ojas_translation_{name} {help}\n# TYPE ojas_translation_{name} counter\nojas_translation_{name} {value}\n")
        }).collect()
    }
}

/// The translations of one request and what they cost.
struct Output {
    texts: Vec<String>,
    source_tokens: usize,
    output_tokens: usize,
}

/// A loaded translation model and the text rules around it.
struct Translator {
    model: CpuSeq2Seq,
    words: TranslationText,
    /// The id `/v1/models` carries.
    name: String,
}

impl Translator {
    fn load(path: &str, exact: bool) -> Result<Translator> {
        let mut g = Gguf::open(path).with_context(|| format!("opening {path}"))?;
        let name = match g.meta.get("general.name") {
            Some(Meta::Str(s)) if !s.is_empty() => s.clone(),
            _ => std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| g.arch()),
        };
        let words = TranslationText::from_gguf(&g).with_context(|| format!("reading the vocabularies of {path}"))?;
        let model = CpuSeq2Seq::load(&mut g, exact).with_context(|| format!("loading {path} as a translation model"))?;
        Ok(Translator { model, words, name })
    }

    fn translate(&self, t: &Translation) -> Result<Output, Refusal> {
        // Every text is checked before any is translated: a refusal costs no model time.
        let prepared = t.texts.iter().map(|text| self.words.prepare(text, &t.source, &t.target).map_err(bad))
            .collect::<Result<Vec<_>, Refusal>>()?;
        let opts = BeamOpts { beams: t.beams, max_new: t.max_tokens.unwrap_or(usize::MAX), length_penalty: 1.0 };
        let mut out = Output { texts: Vec::with_capacity(prepared.len()), source_tokens: 0, output_tokens: 0 };
        for ready in &prepared {
            let found = self.model.translate(&ready.ids, &opts).map_err(|e| ("500 Internal Server Error", format!("{e:#}")))?;
            out.source_tokens += ready.ids.len();
            out.output_tokens += found.tokens.len();
            out.texts.push(self.words.finish(&found.tokens, &t.target, ready));
        }
        Ok(out)
    }

}

/// The body of a successful reply.
fn render(model: &str, out: &Output) -> Value {
    json!({
        "model": model,
        "translations": out.texts.iter().map(|text| json!({"text": text})).collect::<Vec<_>>(),
        "usage": {"prompt_tokens": out.source_tokens, "completion_tokens": out.output_tokens,
                  "total_tokens": out.source_tokens + out.output_tokens},
    })
}

/// Write a reply on its own thread, so a client slow to read holds up no one.
fn reply(mut stream: Conn, result: Result<Value, Refusal>) {
    std::thread::spawn(move || match result {
        Ok(body) => send_json(&mut stream, "200 OK", &body),
        Err((status, msg)) => send_err(&mut stream, status, &msg),
    });
}

/// `ojas serve` for a translation model. `front` is already listening and
/// `loading` answers its probes until the model is in.
pub(crate) fn serve(path: &str, opts: &RunOpts, front: Front, loading: Loading,
                    hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
    use crate::backend::Device;
    anyhow::ensure!(matches!(opts.device, Device::Auto | Device::Cpu),
        "translation models run on the CPU; --device {:?} cannot serve one", opts.device);
    let exact = opts.precision != Some(8);
    let t = std::time::Instant::now();
    let translator = Translator::load(path, exact)?;
    let load_s = t.elapsed().as_secs_f64();
    let identity = Identity::finish(hashing)?;
    set_shared_headers(opts, &identity);
    let (m, words) = (&translator.model, &translator.words);
    let weights = if exact { "f32" } else { "int8" };
    eprintln!("  {} | translation model | cpu {weights} | {} encoder + {} decoder layers, width {} | {} languages | loaded in {load_s:.1}s",
        translator.name, m.n_enc, m.n_dec, m.d, words.languages.len());
    eprintln!("  {} sha256 {} | engine {}", identity.file, identity.sha256, super::REVISION);
    eprintln!("  listening on {}  (one request at a time; {})", front.url(), front.auth.describe());
    eprintln!("  POST /v1/translate  GET /health  GET /ready  GET /v1/models  GET /props  GET /metrics");
    let props = json!({
        "model": translator.name, "kind": "translation", "backend": "cpu", "weights": weights,
        "languages": words.languages, "max_source_tokens": m.max_source, "max_output_tokens": m.max_target.saturating_sub(1),
        "max_texts": MAX_TEXTS, "max_characters": MAX_CHARS, "max_beams": MAX_BEAMS, "default_beams": DEFAULT_BEAMS,
        "load_seconds": load_s,
    });
    let mut metrics = Metrics::default();
    loading.finish();
    super::drain_on_sigterm(std::time::Duration::from_secs_f64(opts.drain_secs.max(0.0)));
    serve_http_batches(&front, 1, |batch| {
        for (mut stream, req, route) in batch {
            match (req.method.as_str(), route.as_str()) {
                ("POST", "/v1/translate" | "/translate") => {
                    let t = std::time::Instant::now();
                    let result = parse(&req.body).and_then(|request| translator.translate(&request));
                    let took = t.elapsed().as_secs_f64();
                    match &result {
                        Ok(out) => {
                            metrics.requests += 1;
                            metrics.texts += out.texts.len() as u64;
                            metrics.source_tokens += out.source_tokens as u64;
                            metrics.output_tokens += out.output_tokens as u64;
                            metrics.compute_seconds += took;
                            eprintln!("  translated {} texts, {} -> {} tokens, in {took:.2}s ({:.1} tokens/s)",
                                out.texts.len(), out.source_tokens, out.output_tokens, out.output_tokens as f64 / took.max(1e-9));
                        }
                        Err(_) => metrics.errors += 1,
                    }
                    reply(stream, result.map(|out| render(&translator.name, &out)));
                }
                ("GET", "/metrics") => send(&mut stream, "200 OK", "text/plain; version=0.0.4", metrics.render().as_bytes()),
                ("GET", "/props") => send_json(&mut stream, "200 OK", &props),
                ("GET", "/health") => health(&mut stream),
                ("GET", "/ready") => ready(&mut stream),
                ("GET", "/v1/models") => {
                    let mut entry = json!({"id": translator.name, "object": "model", "owned_by": "ojas"});
                    identity.describe(&mut entry);
                    send_json(&mut stream, "200 OK", &json!({"object": "list", "data": [entry]}))
                }
                _ => send_err(&mut stream, "404 Not Found", &format!("no route for {} {}", req.method, route)),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(v: Value) -> Vec<u8> { v.to_string().into_bytes() }

    #[test]
    fn a_request_gives_its_texts_tags_and_defaults() {
        let one = parse(&body(json!({"text": "Hello.", "source": "eng_Latn", "target": " hin_Deva ", "model": "any"}))).unwrap();
        assert_eq!(one, Translation { texts: vec!["Hello.".into()], source: "eng_Latn".into(), target: "hin_Deva".into(),
                                      beams: DEFAULT_BEAMS, max_tokens: None });
        let many = parse(&body(json!({"text": ["a", "b"], "source": "s", "target": "t", "beams": 2, "max_tokens": 40}))).unwrap();
        assert_eq!((many.texts.len(), many.beams, many.max_tokens), (2, 2, Some(40)));
    }

    #[test]
    fn requests_that_cannot_be_honoured_are_bad_requests() {
        let ok = json!({"text": "a", "source": "s", "target": "t"});
        let with = |key: &str, value: Value| {
            let mut v = ok.clone();
            v[key] = value;
            body(v)
        };
        for bytes in [b"not json".to_vec(), body(json!(["a"])), body(json!({"source": "s", "target": "t"})),
                      with("text", json!([])), with("text", json!(["a", 1])), with("text", json!(vec!["a"; MAX_TEXTS + 1])),
                      with("text", json!("a".repeat(MAX_CHARS + 1))), with("source", json!("")), with("target", json!(3)),
                      with("beams", json!(0)), with("beams", json!(MAX_BEAMS + 1)), with("max_tokens", json!(-1)),
                      with("max_tokens", json!(1.5))] {
            let (status, msg) = parse(&bytes).expect_err(&String::from_utf8_lossy(&bytes[..bytes.len().min(60)]));
            assert_eq!(status, "400 Bad Request");
            assert!(!msg.is_empty());
        }
    }

    #[test]
    fn a_reply_lists_one_translation_per_text() {
        let out = Output { texts: vec!["नमस्ते".into(), "ठीक \"है\"".into()], source_tokens: 9, output_tokens: 7 };
        assert_eq!(render("m", &out), json!({
            "model": "m", "translations": [{"text": "नमस्ते"}, {"text": "ठीक \"है\""}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16},
        }));
    }

    #[test]
    fn metrics_render_as_prometheus_counters() {
        let m = Metrics { requests: 3, errors: 1, texts: 5, source_tokens: 40, output_tokens: 55, compute_seconds: 0.25 };
        let text = m.render();
        for line in ["ojas_translation_requests_total 3", "ojas_translation_request_errors_total 1", "ojas_translation_texts_total 5",
                     "ojas_translation_source_tokens_total 40", "ojas_translation_output_tokens_total 55",
                     "ojas_translation_compute_seconds_total 0.250000", "# TYPE ojas_translation_requests_total counter"] {
            assert!(text.lines().any(|l| l == line), "missing {line:?} in\n{text}");
        }
    }
}
