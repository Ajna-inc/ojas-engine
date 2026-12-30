//! WordPiece over a GGUF vocabulary (`tokenizer.ggml.model = "bert"`): the tokenizer of
//! BERT, bge, e5, gte, nomic-embed and MiniLM encoders.
//!
//! A text goes through the basic tokenizer (control characters dropped, whitespace
//! normalised, CJK ideographs set apart, optional lower-casing and accent stripping,
//! punctuation as words of its own), then each word is cut greedily into the longest
//! pieces the vocabulary holds. The file stores a word's first piece with a leading
//! `▁` and a continuation piece bare, where the original vocabulary writes `##`
//! before the continuation; both spellings are read.
//!
//! Whether the model is uncased is not in the file. A vocabulary whose word-start
//! pieces hold no upper-case letter was trained on lower-cased text, so that is how
//! it is told.

use ojas_formats::gguf::{Gguf, Meta};
use std::collections::HashMap;
use unicode_general_category::{get_general_category as category, GeneralCategory as Gc};
use unicode_normalization::UnicodeNormalization;

const SPACE: char = '\u{2581}';

/// Longest word, in characters, that is cut into pieces; a longer one is one unknown.
const MAX_WORD_CHARS: usize = 100;

#[derive(Clone, Debug)]
pub struct WordPiece {
    /// A word's first piece, and a continuation, by text.
    start: HashMap<String, u32>,
    cont: HashMap<String, u32>,
    pub unk: u32,
    pub cls: u32,
    pub sep: u32,
    pub pad: u32,
    lower: bool,
    /// Longest piece, in characters.
    max_piece: usize,
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// Punctuation in BERT's sense: every ASCII symbol and every Unicode `P*` character.
fn is_punct(c: char) -> bool {
    let u = c as u32;
    if matches!(u, 33..=47 | 58..=64 | 91..=96 | 123..=126) { return true; }
    matches!(category(c), Gc::ConnectorPunctuation | Gc::DashPunctuation | Gc::OpenPunctuation | Gc::ClosePunctuation
        | Gc::InitialPunctuation | Gc::FinalPunctuation | Gc::OtherPunctuation)
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r') || category(c) == Gc::SpaceSeparator
}

fn is_control(c: char) -> bool {
    if matches!(c, '\t' | '\n' | '\r') { return false; }
    matches!(category(c), Gc::Control | Gc::Format)
}

impl WordPiece {
    pub fn from_gguf(g: &Gguf) -> Option<WordPiece> {
        if !matches!(g.meta.get("tokenizer.ggml.model"), Some(Meta::Str(m)) if m == "bert") { return None; }
        let tokens = g.str_arr("tokenizer.ggml.tokens")?;
        let id = |k: &str, default: u32| g.meta_u32(&format!("tokenizer.ggml.{k}")).unwrap_or(default);
        let (mut start, mut cont) = (HashMap::new(), HashMap::new());
        let mut max_piece = 1;
        let mut cased = false;
        for (i, t) in tokens.iter().enumerate() {
            let (first, body) = if let Some(b) = t.strip_prefix(SPACE) { (true, b) }
                else if let Some(b) = t.strip_prefix("##") { (false, b) }
                else if t.starts_with('[') && t.ends_with(']') && t.len() > 2 { continue }
                else { (false, t.as_str()) };
            if body.is_empty() { continue; }
            if first && body.chars().any(|c| c.is_ascii_uppercase()) { cased = true; }
            max_piece = max_piece.max(body.chars().count());
            let map = if first { &mut start } else { &mut cont };
            map.entry(body.to_string()).or_insert(i as u32);
        }
        Some(WordPiece {
            start, cont,
            unk: id("unknown_token_id", 100), cls: id("cls_token_id", id("bos_token_id", 101)),
            sep: id("seperator_token_id", id("eos_token_id", 102)), pad: id("padding_token_id", 0),
            lower: !cased, max_piece,
        })
    }

    /// The basic tokenizer: words as strings.
    fn words(&self, text: &str) -> Vec<String> {
        let mut spaced = String::with_capacity(text.len() + 8);
        for c in text.chars() {
            if c == '\0' || c == '\u{FFFD}' || is_control(c) { continue; }
            if is_space(c) { spaced.push(' '); }
            else if is_cjk(c) { spaced.push(' '); spaced.push(c); spaced.push(' '); }
            else { spaced.push(c); }
        }
        let mut words = Vec::new();
        for w in spaced.split_whitespace() {
            let w: String = if self.lower {
                w.to_lowercase().nfd().filter(|&c| category(c) != Gc::NonspacingMark).collect()
            } else {
                w.to_string()
            };
            let mut cur = String::new();
            for c in w.chars() {
                if is_punct(c) {
                    if !cur.is_empty() { words.push(std::mem::take(&mut cur)); }
                    words.push(c.to_string());
                } else {
                    cur.push(c);
                }
            }
            if !cur.is_empty() { words.push(cur); }
        }
        words
    }

    fn piece(&self, word: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > MAX_WORD_CHARS { out.push(self.unk); return; }
        let at = out.len();
        let mut pos = 0;
        while pos < chars.len() {
            let map = if pos == 0 { &self.start } else { &self.cont };
            let mut end = chars.len().min(pos + self.max_piece);
            let mut found = None;
            while end > pos {
                let s: String = chars[pos..end].iter().collect();
                if let Some(&id) = map.get(&s) { found = Some(id); break; }
                end -= 1;
            }
            match found {
                Some(id) => { out.push(id); pos = end; }
                None => { out.truncate(at); out.push(self.unk); return; }
            }
        }
    }

    /// Token ids of `text`, without `[CLS]` and `[SEP]`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for w in self.words(text) { self.piece(&w, &mut out); }
        out
    }

    /// `[CLS] text [SEP]`.
    pub fn encode_framed(&self, text: &str) -> Vec<u32> {
        let mut v = vec![self.cls];
        v.extend(self.encode(text));
        v.push(self.sep);
        v
    }

    /// `[CLS] a [SEP] b [SEP]` and the segment of each token (0 then 1): a pair for a
    /// cross-encoder.
    pub fn encode_pair(&self, a: &str, b: &str) -> (Vec<u32>, Vec<u32>) {
        let mut ids = vec![self.cls];
        ids.extend(self.encode(a));
        ids.push(self.sep);
        let first = ids.len();
        ids.extend(self.encode(b));
        ids.push(self.sep);
        let seg = (0..ids.len()).map(|i| u32::from(i >= first)).collect();
        (ids, seg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wp(tokens: &[&str]) -> WordPiece {
        let (mut start, mut cont) = (HashMap::new(), HashMap::new());
        for (i, t) in tokens.iter().enumerate() {
            match t.strip_prefix(SPACE) {
                Some(b) => { start.insert(b.to_string(), i as u32); }
                None => { cont.insert(t.to_string(), i as u32); }
            }
        }
        WordPiece { start, cont, unk: 0, cls: 1, sep: 2, pad: 3, lower: true, max_piece: 8 }
    }

    #[test]
    fn longest_piece_first_and_continuations() {
        let w = wp(&["[UNK]", "[CLS]", "[SEP]", "[PAD]", "▁un", "aff", "able", "▁unaff", "▁a", "▁.", "▁hello"]);
        assert_eq!(w.encode("unaffable"), [7, 6]);
        assert_eq!(w.encode("Hello."), [10, 9]);
        assert_eq!(w.encode("zzz"), [0]);
        assert_eq!(w.encode("a unaffable xyz"), [8, 7, 6, 0]);
    }

    #[test]
    fn accents_and_cjk_and_framing() {
        let w = wp(&["[UNK]", "[CLS]", "[SEP]", "[PAD]", "▁cafe", "▁中", "▁文"]);
        assert_eq!(w.encode("Café"), [4]);
        assert_eq!(w.encode("中文"), [5, 6]);
        assert_eq!(w.encode_framed("cafe"), [1, 4, 2]);
        let (ids, seg) = w.encode_pair("cafe", "中");
        assert_eq!((ids, seg), (vec![1, 4, 2, 5, 2], vec![0, 0, 0, 1, 1]));
    }
}
