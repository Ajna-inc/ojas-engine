//! `ojas serve` for a decoder trained as a reranker (the Qwen3 reranker family):
//! `POST /v1/rerank`, in the same shape as a cross-encoder's.
//!
//! ```text
//! {"query": "...", "documents": ["...", {"text": "..."}], "top_n": N, "return_documents": bool,
//!  "instruction": "..."}
//! ```
//!
//! Each (query, document) pair is written into the model's judging prompt, ends with
//! the assistant turn open, and the logits of the last position decide: the document's
//! relevance is the probability of "yes" against "no", `sigmoid(logit_yes - logit_no)`.
//! `instruction` names the task; a default retrieval instruction is used without one.
//!
//! The decoder runs on CUDA, one pair at a time.

#![cfg_attr(not(feature = "cuda"), allow(dead_code, unused_variables, unused_imports))]

use super::classify::{bad, object, parse_rerank, reply, rerank_body, Refusal};
use super::{health, ready, send_err, send_json, serve_http_batches, set_shared_headers, Front, Identity, Loading};
use crate::flags::RunOpts;
use anyhow::{Context, Result};
use ojas_formats::gguf::{Gguf, Meta};
use ojas_tokenize::Bpe;
use serde_json::{json, Value};

/// Most requests answered together.
const MAX_BATCH: usize = 32;

/// The instruction used when a request names none.
const DEFAULT_INSTRUCTION: &str = "Given a web search query, retrieve relevant passages that answer the query";

const PREFIX: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// The text one pair is judged from.
fn prompt(instruction: &str, query: &str, document: &str) -> String {
    format!("{PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}{SUFFIX}")
}

/// Whether `path` is a decoder reranker, from its header: a qwen2 or qwen3 file whose
/// name says it ranks.
pub(crate) fn is_llm_reranker(path: &str) -> bool {
    let Ok(g) = Gguf::open(path) else { return false };
    if !matches!(g.arch().as_str(), "qwen2" | "qwen3") { return false; }
    ["general.name", "general.basename"].iter().any(|k| matches!(g.meta.get(*k), Some(Meta::Str(s)) if s.to_lowercase().contains("rerank")))
}

/// The instruction a request carries, if any.
fn instruction(body: &[u8]) -> Result<String, Refusal> {
    match object(body)?.get("instruction") {
        None | Some(Value::Null) => Ok(DEFAULT_INSTRUCTION.to_string()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(bad("instruction must be a string")),
    }
}

/// Scores pairs: `yes - no` logit of each token sequence.
trait Judge {
    fn max_tokens(&self) -> usize;
    fn margin(&self, ids: &[u32]) -> Result<f32>;
}

fn serve_judge(judge: &dyn Judge, tok: &Bpe, name: &str, backend: &str, load_s: f64, opts: &RunOpts,
               front: &Front, loading: Loading, identity: &Identity) -> Result<()> {
    let max_tokens = judge.max_tokens();
    eprintln!("  {name} | reranker (decoder) | {backend} | ctx {max_tokens} | loaded in {load_s:.1}s");
    eprintln!("  {} sha256 {} | engine {}", identity.file, identity.sha256, super::REVISION);
    eprintln!("  listening on {}  (one pair at a time; {})", front.url(), front.auth.describe());
    eprintln!("  POST /v1/rerank  GET /health  GET /ready  GET /v1/models  GET /props");
    let props = json!({"model": name, "kind": "reranker", "backend": backend, "n_ctx": max_tokens, "load_seconds": load_s});
    loading.finish();
    super::drain_on_sigterm(std::time::Duration::from_secs_f64(opts.drain_secs.max(0.0)));
    serve_http_batches(front, MAX_BATCH, |batch| {
        for (mut stream, req, route) in batch {
            match (req.method.as_str(), route.as_str()) {
                ("POST", "/v1/rerank" | "/rerank") => {
                    let result = parse_rerank(&req.body).and_then(|r| Ok((instruction(&req.body)?, r))).and_then(|(ins, r)| {
                        let mut tokens = 0usize;
                        let mut margins = Vec::with_capacity(r.documents.len());
                        for (i, doc) in r.documents.iter().enumerate() {
                            let ids: Vec<u32> = tok.encode(&prompt(&ins, &r.query, doc)).into_iter().map(|t| t as u32).collect();
                            if ids.len() > max_tokens {
                                return Err(bad(format!("document {i} with the query is {} tokens; the model takes {max_tokens}", ids.len())));
                            }
                            tokens += ids.len();
                            margins.push(vec![judge.margin(&ids).map_err(|e| ("500 Internal Server Error", format!("{e:#}")))?]);
                        }
                        rerank_body(name, &r, &margins, tokens)
                    });
                    reply(stream, result);
                }
                ("GET", "/props") => send_json(&mut stream, "200 OK", &props),
                ("GET", "/health") => health(&mut stream),
                ("GET", "/ready") => ready(&mut stream),
                ("GET", "/v1/models") => {
                    let mut entry = json!({"id": name, "object": "model", "owned_by": "ojas"});
                    identity.describe(&mut entry);
                    send_json(&mut stream, "200 OK", &json!({"object": "list", "data": [entry]}));
                }
                _ => send_err(&mut stream, "404 Not Found", &format!("no route for {} {}", req.method, route)),
            }
        }
    })
}

/// The id of the one token `word` is.
fn word_id(tok: &Bpe, word: &str) -> Result<usize> {
    let ids = tok.encode(word);
    anyhow::ensure!(ids.len() == 1, "{word:?} is {} tokens in this vocabulary, not one", ids.len());
    Ok(ids[0])
}

#[cfg(feature = "cuda")]
struct CudaJudge {
    dense: ojas_cuda::CudaDense,
    yes: usize,
    no: usize,
}

#[cfg(feature = "cuda")]
impl Judge for CudaJudge {
    fn max_tokens(&self) -> usize { ojas_core::Model::context_capacity(&self.dense) }

    fn margin(&self, ids: &[u32]) -> Result<f32> {
        let lg = self.dense.last_logits(ids)?;
        Ok(lg[self.yes] - lg[self.no])
    }
}

/// `ojas serve` for a decoder reranker. `front` is already listening and `loading`
/// answers its probes until the model is in.
pub(crate) fn serve(path: &str, opts: &RunOpts, context: usize, front: Front, loading: Loading,
                    hashing: std::thread::JoinHandle<Result<Identity>>) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        use crate::backend::Device;
        anyhow::ensure!(matches!(opts.device, Device::Auto | Device::Cuda), "decoder rerankers run on CUDA; --device {:?} cannot serve one", opts.device);
        let t = std::time::Instant::now();
        let mut g = Gguf::open(path)?;
        let tok = Bpe::from_gguf(&g);
        let (yes, no) = (word_id(&tok, "yes")?, word_id(&tok, "no")?);
        let name = match g.meta.get("general.name") {
            Some(Meta::Str(s)) if !s.is_empty() => s.clone(),
            _ => std::path::Path::new(path).file_stem().map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned()),
        };
        let dense = ojas_cuda::CudaDense::load(&mut g, context.clamp(2, 4096)).with_context(|| format!("loading {path} as a reranker"))?;
        let identity = Identity::finish(hashing)?;
        set_shared_headers(opts, &identity);
        let judge = CudaJudge { dense, yes, no };
        return serve_judge(&judge, &tok, &name, "cuda", t.elapsed().as_secs_f64(), opts, &front, loading, &identity);
    }
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("decoder rerankers are served on CUDA only in this build")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_wraps_the_pair_and_opens_the_answer() {
        let p = prompt("find it", "q?", "doc");
        assert!(p.starts_with("<|im_start|>system\nJudge whether"));
        assert!(p.contains("<Instruct>: find it\n<Query>: q?\n<Document>: doc<|im_end|>"));
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn the_instruction_is_optional_and_a_string() {
        assert_eq!(instruction(br#"{"query": "q"}"#).unwrap(), DEFAULT_INSTRUCTION);
        assert_eq!(instruction(br#"{"instruction": "x"}"#).unwrap(), "x");
        assert!(instruction(br#"{"instruction": 3}"#).is_err());
    }
}
