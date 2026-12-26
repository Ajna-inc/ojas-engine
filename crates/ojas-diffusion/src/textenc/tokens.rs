//! Prompts to token ids: Qwen's byte-level BPE from the files the reference implementation ships
//! (`vocab.json`, `merges.txt`, `tokenizer_config.json`), and UMT5's SentencePiece
//! model, which its weight file carries.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use ojas_tokenize::{Bpe, Unigram};
use unicode_normalization::UnicodeNormalization;

use super::{Prompt, T5_EOS};

/// Added by the MiniMax-H3 checkpoint's tokenizer to Qwen's.
pub const MINIMAX_TOKENS: [(&str, u32); 7] = [
    ("<d>", 151669), ("</d>", 151670), ("<|cutoff|>", 151671), ("<|lyrics_start|>", 151672),
    ("<|lyrics_end|>", 151673), ("<|caption_start|>", 151674), ("<|caption_end|>", 151675),
];

/// Token ids.
pub type Tokens = Vec<u32>;

pub struct QwenTokenizer {
    bpe: Bpe,
    /// Added tokens: matched in the raw text, before anything else is done to it.
    special: Vec<(String, u32)>,
}

impl QwenTokenizer {
    /// `dir` holds `vocab.json`, `merges.txt` and `tokenizer_config.json`.
    pub fn open(dir: &str) -> Result<QwenTokenizer> {
        let read = |name: &str| -> Result<String> {
            let path = Path::new(dir).join(name);
            std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
        };
        let vocab: serde_json::Value = serde_json::from_str(&read("vocab.json")?)?;
        let vocab = vocab.as_object().context("vocab.json is not an object")?;
        let mut tokens = vec![String::new(); vocab.len()];
        for (text, id) in vocab {
            let id = id.as_u64().context("bad token id")? as usize;
            ensure!(id < tokens.len(), "token id {id} outside the vocabulary");
            tokens[id] = text.clone();
        }
        let merges = read("merges.txt")?
            .lines()
            .filter(|l| !l.starts_with("#version") && !l.is_empty())
            .map(|l| l.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<Result<Vec<_>>>()?;
        let config: serde_json::Value = serde_json::from_str(&read("tokenizer_config.json")?)?;
        let special = config["added_tokens_decoder"]
            .as_object()
            .context("tokenizer_config.json lists no added tokens")?
            .iter()
            .map(|(id, t)| Ok((t["content"].as_str().context("an added token without text")?.to_string(), id.parse()?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(QwenTokenizer { bpe: Bpe::byte_level(tokens, &merges, "qwen2"), special })
    }

    pub fn encode(&self, text: &str) -> Tokens {
        self.encode_with(text, &[])
    }

    /// `extra` are further added tokens.
    pub fn encode_with(&self, text: &str, extra: &[(&str, u32)]) -> Tokens {
        let added = || self.special.iter().map(|(s, id)| (s.as_str(), *id)).chain(extra.iter().copied());
        let mut ids = Vec::new();
        let plain = |s: &str, ids: &mut Vec<u32>| {
            if !s.is_empty() {
                let nfc: String = s.nfc().collect();
                ids.extend(self.bpe.encode(&nfc).into_iter().map(|i| i as u32));
            }
        };
        let mut rest = text;
        loop {
            // the earliest added token, the longest of those starting there
            let hit = added()
                .filter_map(|(s, id)| rest.find(s).map(|at| (at, s.len(), id)))
                .min_by_key(|&(at, len, _)| (at, usize::MAX - len));
            let Some((at, len, id)) = hit else { break };
            plain(&rest[..at], &mut ids);
            ids.push(id);
            rest = &rest[at + len..];
        }
        plain(rest, &mut ids);
        ids
    }
}

/// The reference implementation reads `\(` and `\)` as literal parentheses in every prompt. Textual
/// inversion (`embedding:name`) is not supported.
pub(super) fn plain(text: &str) -> Result<String> {
    ensure!(
        !text.match_indices("embedding:").any(|(at, _)| text[..at].ends_with(char::is_whitespace)),
        "embedding: prompts are not supported"
    );
    Ok(text.replace("\\)", "\0\x01").replace("\\(", "\0\x02").replace("\0\x01", ")").replace("\0\x02", "("))
}

/// The reference implementation's `(text)` and `(text:1.3)` weighting: runs of text with their weights.
pub(super) fn weighted(text: &str, weight: f64, out: &mut Vec<(String, f64)>) {
    let mut groups = Vec::new();
    let (mut current, mut depth) = (String::new(), 0i32);
    for c in text.chars() {
        match c {
            '(' => {
                if depth == 0 {
                    if !current.is_empty() {
                        groups.push(std::mem::take(&mut current));
                    }
                    current = "(".into();
                } else {
                    current.push(c);
                }
                depth += 1;
            }
            ')' => {
                depth -= 1;
                current.push(c);
                if depth == 0 {
                    groups.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(c),
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    for group in groups {
        match group.strip_prefix('(').and_then(|g| g.strip_suffix(')')) {
            Some(mut inner) => {
                let mut w = weight * 1.1;
                if let Some(colon) = inner.rfind(':').filter(|&c| c > 0) {
                    if let Ok(v) = inner[colon + 1..].trim().parse() {
                        w = v;
                        inner = &inner[..colon];
                    }
                }
                weighted(inner, w, out);
            }
            None => out.push((group, weight)),
        }
    }
}

/// UMT5's prompt: each weighted run tokenized on its own, one end-of-sequence token, and
/// padding to 512 rows.
pub(super) fn umt5_prompt(tokenizer: &Unigram, text: &str) -> Result<Prompt> {
    spm_prompt(tokenizer, text, false)
}

/// `<extra_id_N>` is a token of its own in T5-XXL, id 32099 - N; the text around it is
/// tokenized without it, so a space before it leaves no piece behind.
fn encode_t5(tokenizer: &Unigram, run: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut rest = run;
    while let Some(at) = rest.find("<extra_id_") {
        let tail = &rest[at + 10..];
        let digits = tail.bytes().take_while(u8::is_ascii_digit).count();
        match tail[digits..].strip_prefix('>').zip(tail[..digits].parse::<u32>().ok().filter(|&n| n < 100)) {
            Some((after, n)) => {
                ids.extend(tokenizer.encode(&rest[..at]));
                ids.push(32099 - n);
                rest = after;
            }
            None => {
                ids.extend(tokenizer.encode(&rest[..at + 10]));
                rest = tail;
            }
        }
    }
    ids.extend(tokenizer.encode(rest));
    ids
}

fn spm_prompt(tokenizer: &Unigram, text: &str, t5: bool) -> Result<Prompt> {
    let escaped = text.replace("\\)", "\0\x01").replace("\\(", "\0\x02");
    let mut runs = Vec::new();
    weighted(&escaped, 1.0, &mut runs);
    let (mut ids, mut weights) = (Vec::new(), Vec::new());
    for (run, w) in runs {
        let run = run.replace("\0\x01", ")").replace("\0\x02", "(");
        ensure!(
            !run.match_indices("embedding:").any(|(at, _)| run[..at].ends_with(char::is_whitespace)),
            "embedding: prompts are not supported"
        );
        if run.is_empty() {
            continue;
        }
        let run = if t5 { encode_t5(tokenizer, &run) } else { tokenizer.encode(&run) };
        weights.extend(std::iter::repeat_n(w as f32, run.len()));
        ids.extend(run);
    }
    ids.push(T5_EOS);
    weights.push(1.0);
    let real = ids.len();
    let weighted = weights.iter().any(|&w| w != 1.0);
    let rows = real.max(512);
    weights.resize(rows, 1.0);
    Ok(Prompt { ids, real, from: 0, rows, weights: weighted.then_some(weights), start: 0 })
}

/// T5-XXL's prompt as Flux.1 runs it: each weighted run tokenized on its own, one end token,
/// then padding (id 0) to `at_least` tokens (256 for Flux.1, 1: none, for Chroma). Attention reads all of them.
pub(super) fn t5_prompt(tokenizer: &Unigram, text: &str, at_least: usize) -> Result<Prompt> {
    let mut p = spm_prompt(tokenizer, text, true)?;
    let rows = p.ids.len().max(at_least);
    p.ids.resize(rows, 0);
    p.real = rows;
    p.rows = rows;
    if let Some(w) = &mut p.weights {
        w.resize(rows, 1.0);
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parentheses_weigh_the_text_inside_them() {
        let mut runs = Vec::new();
        weighted("a (red) (cat:1.5) x", 1.0, &mut runs);
        let got: Vec<(&str, f64)> = runs.iter().map(|(s, w)| (s.as_str(), *w)).collect();
        assert_eq!(got, [("a ", 1.0), ("red", 1.1), (" ", 1.0), ("cat", 1.5), (" x", 1.0)]);
        assert_eq!(plain("f\\(x\\)").unwrap(), "f(x)");
        assert!(plain("a embedding:x").is_err());
    }
}
