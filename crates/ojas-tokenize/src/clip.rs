//! CLIP's tokenizer (OpenAI's `simple_tokenizer`, MIT, as Hugging Face's `CLIPTokenizer` runs
//! it): lower case, byte-level pairs with the end of a word marked by `</w>`. The vocabulary
//! follows from the list of merges: the 256 bytes, the same with the mark, the merges in order,
//! then the start and end tokens.

use std::collections::HashMap;

use anyhow::{ensure, Context, Result};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

use crate::byte_maps;

const START_TEXT: &str = "<|startoftext|>";
const END_TEXT: &str = "<|endoftext|>";
const WORD_END: &str = "</w>";
/// Tokens the encoder takes at once, the start and end tokens among them.
pub const WINDOW: usize = 77;
/// CLIP's vocabulary; OpenAI's list of merges is longer than what the models use.
const VOCAB: usize = 49408;

pub struct ClipTokenizer {
    ids: HashMap<String, u32>,
    /// the rank of a pair of token ids and the id of the two joined
    pairs: HashMap<(u32, u32), u32>,
    bytes: Vec<char>,
    start: u32,
    end: u32,
}

#[derive(PartialEq, Clone, Copy)]
enum Class {
    Space,
    Letter,
    Number,
    Other,
}

fn class(c: char) -> Class {
    use GeneralCategory::*;
    if c.is_whitespace() {
        return Class::Space;
    }
    match get_general_category(c) {
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter => Class::Letter,
        DecimalNumber | LetterNumber | OtherNumber => Class::Number,
        _ => Class::Other,
    }
}

/// The length in bytes of the word `text` starts with; its first character is no space.
fn word(text: &str) -> usize {
    for fixed in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        if text.starts_with(fixed) {
            return fixed.len();
        }
    }
    let mut chars = text.char_indices();
    let Some((_, first)) = chars.next() else { return 0 };
    let kind = class(first);
    if kind == Class::Number {
        return first.len_utf8();
    }
    chars.find(|&(_, c)| class(c) != kind).map_or(text.len(), |(at, _)| at)
}

impl ClipTokenizer {
    /// From the text of `merges.txt` (or OpenAI's `bpe_simple_vocab_16e6.txt`): a heading, then
    /// a pair a line.
    pub fn from_merges(text: &str) -> Result<Self> {
        let map = byte_maps().0;
        let bytes: Vec<char> = (0..=255u8).map(|b| map[&b]).collect();
        let mut order = bytes.clone();
        // the bytes that stand for themselves come first, then those moved past 255
        order.sort_unstable();
        let mut ids: HashMap<String, u32> = HashMap::with_capacity(VOCAB);
        for end in ["", WORD_END] {
            for c in &order {
                let id = ids.len() as u32;
                ids.insert(format!("{c}{end}"), id);
            }
        }
        let mut pairs = HashMap::with_capacity(VOCAB);
        let merges = VOCAB - 512 - 2;
        for line in text.lines().skip(1).filter(|l| !l.trim().is_empty()).take(merges) {
            let (a, b) = line.trim_end().split_once(' ').with_context(|| format!("not a pair: {line:?}"))?;
            let of = |s: &str| ids.get(s).copied().with_context(|| format!("{s:?} is merged before it is made"));
            let pair = (of(a)?, of(b)?);
            // a merge's id is its rank
            let id = 512 + pairs.len() as u32;
            pairs.insert(pair, id);
            ids.insert(format!("{a}{b}"), id);
        }
        ensure!(pairs.len() == merges, "{} merges, CLIP has {merges}", pairs.len());
        let start = 512 + merges as u32;
        Ok(ClipTokenizer { ids, pairs, bytes, start, end: start + 1 })
    }

    pub fn open(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        Self::from_merges(&text).with_context(|| format!("{path} is not CLIP's list of merges"))
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    pub fn end(&self) -> u32 {
        self.end
    }

    fn merge(&self, word: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = word.bytes().map(|b| self.bytes[b as usize]).collect();
        let last = chars.len() - 1;
        let mut tokens: Vec<u32> = chars
            .iter()
            .enumerate()
            .map(|(i, c)| self.ids[&if i == last { format!("{c}{WORD_END}") } else { c.to_string() }])
            .collect();
        while let Some(id) = tokens.windows(2).filter_map(|p| self.pairs.get(&(p[0], p[1])).copied()).min() {
            let mut joined = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && self.pairs.get(&(tokens[i], tokens[i + 1])) == Some(&id) {
                    joined.push(id);
                    i += 2;
                } else {
                    joined.push(tokens[i]);
                    i += 1;
                }
            }
            tokens = joined;
        }
        out.extend(tokens);
    }

    fn plain(&self, text: &str, out: &mut Vec<u32>) {
        // character by character: the reference has no rule for a final sigma
        let text: String = text.nfc().flat_map(char::to_lowercase).collect();
        let mut rest = text.trim_start();
        while !rest.is_empty() {
            let (word, after) = rest.split_at(word(rest));
            self.merge(word, out);
            rest = after.trim_start();
        }
    }

    /// The tokens of `text`, without the start and end tokens around it.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        // the special tokens written out in a prompt are themselves
        while let Some((at, name, id)) = [(START_TEXT, self.start), (END_TEXT, self.end)].iter().filter_map(|&(n, id)| Some((rest.find(n)?, n, id))).min() {
            self.plain(&rest[..at], &mut out);
            out.push(id);
            rest = &rest[at + name.len()..];
        }
        self.plain(rest, &mut out);
        out
    }

    /// `ids` cut into windows of [`WINDOW`] tokens, each between the start and end tokens and
    /// filled up with `pad`. No tokens make one window.
    pub fn windows(&self, ids: &[u32], pad: u32) -> Vec<Vec<u32>> {
        let window = |part: &[u32]| {
            let mut w = vec![self.start];
            w.extend_from_slice(part);
            w.push(self.end);
            w.resize(WINDOW, pad);
            w
        };
        if ids.is_empty() {
            return vec![window(&[])];
        }
        ids.chunks(WINDOW - 2).map(window).collect()
    }
}

impl ClipTokenizer {
    /// A prompt with weights in it ([`weighted`]) as windows of tokens, each with its weight; the
    /// start, end and `pad` tokens weigh 1. A run of one weight shorter than 8 tokens is not cut
    /// in two: it starts the next window.
    pub fn prompt(&self, text: &str, pad: u32) -> Result<Vec<Vec<(u32, f32)>>> {
        // names of learned vectors, which this cannot read
        ensure!(!text.contains("embedding:"), "textual inversion embeddings in a prompt are not supported");
        let room = WINDOW - 2;
        let mut parts: Vec<Vec<(u32, f32)>> = vec![vec![]];
        for (run, weight) in weighted(text) {
            let ids = self.encode(&run);
            let whole = ids.len() < 8;
            for id in &ids {
                let last = parts.last().map_or(0, Vec::len);
                if last == room {
                    parts.push(vec![]);
                }
                parts.last_mut().expect("a window").push((*id, weight));
            }
            // what of a short run is over the edge takes the rest with it
            let over = parts.last().map_or(0, Vec::len);
            if whole && over < ids.len() && parts.len() > 1 {
                let n = parts.len();
                let head = parts[n - 2].split_off(room - (ids.len() - over));
                parts[n - 1].splice(0..0, head);
            }
        }
        let window = |part: Vec<(u32, f32)>| {
            let mut w = vec![(self.start, 1.0)];
            w.extend(part);
            w.push((self.end, 1.0));
            w.resize(WINDOW, (pad, 1.0));
            w
        };
        Ok(parts.into_iter().map(window).collect())
    }
}

/// The runs of a prompt and how much each weighs: `(red fox)` 1.1 times what is around it,
/// `(red fox:1.3)` 1.3 whatever is around it, `\(` and `\)` themselves. A bracket without its
/// twin is a character like others.
pub fn weighted(text: &str) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    // two characters no text has stand for the escaped brackets
    split(&text.replace("\\)", "\u{1}").replace("\\(", "\u{2}"), 1.0, &mut out);
    for (run, _) in &mut out {
        *run = run.replace('\u{1}', ")").replace('\u{2}', "(");
    }
    out
}

fn split(text: &str, weight: f32, out: &mut Vec<(String, f32)>) {
    let mut push = |run: &str, out: &mut Vec<(String, f32)>| {
        if !run.is_empty() {
            out.push((run.to_string(), weight));
        }
    };
    let (mut depth, mut from) = (0usize, 0);
    for (i, c) in text.char_indices() {
        match c {
            '(' => {
                if depth == 0 {
                    push(&text[from..i], out);
                    from = i;
                }
                depth += 1;
            }
            ')' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    let inner = &text[from + 1..i];
                    let given = inner.rfind(':').filter(|&at| at > 0).and_then(|at| Some((&inner[..at], inner[at + 1..].trim().parse::<f32>().ok()?)));
                    match given {
                        Some((inner, w)) => split(inner, w, out),
                        None => split(inner, weight * 1.1, out),
                    }
                    from = i + 1;
                }
            }
            _ => {}
        }
    }
    push(&text[from..], out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brackets_weigh() {
        let runs = |t: &str| weighted(t).into_iter().map(|(r, w)| (r, (w * 1000.0).round() / 1000.0)).collect::<Vec<_>>();
        let own = |v: &[(&str, f32)]| v.iter().map(|(r, w)| (r.to_string(), *w)).collect::<Vec<_>>();
        assert_eq!(runs("a (red:1.3) ((big)) \\(x\\)"), own(&[("a ", 1.0), ("red", 1.3), (" ", 1.0), ("big", 1.21), (" (x)", 1.0)]));
        assert_eq!(runs("(a (b:1.5) c:0.5) (no end"), own(&[("a ", 0.5), ("b", 1.5), (" c", 0.5), (" ", 1.0), ("(no end", 1.0)]));
        assert_eq!(runs("(a:b) x)"), own(&[("a:b", 1.1), (" x)", 1.0)]));
        assert!(runs("").is_empty());
    }

    /// The weighted windows `tools/unet/clip_tokens.py` writes if it is given the reference implementation.
    #[test]
    #[ignore = "needs the folder tools/unet/clip_tokens.py writes (OJAS_CLIP_REF)"]
    fn weighted_windows_match_the_reference() {
        let dir = std::env::var("OJAS_CLIP_REF").expect("OJAS_CLIP_REF");
        let t = ClipTokenizer::open(&format!("{dir}/merges.txt")).unwrap();
        let cases: Vec<(String, u32, Vec<Vec<(u32, f32)>>)> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/weights.json")).unwrap()).unwrap();
        for (text, pad, want) in &cases {
            let got = t.prompt(text, *pad).unwrap();
            let same = got.len() == want.len() && got.iter().flatten().zip(want.iter().flatten()).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-5);
            assert!(same, "{text:?}: {got:?} not {want:?}");
        }
        eprintln!("{} prompts", cases.len());
    }

    #[test]
    fn words_split_as_the_pattern_does() {
        let mut rest = "it's 42cats!? naïve".trim_start();
        let mut words = vec![];
        while !rest.is_empty() {
            let (w, after) = rest.split_at(word(rest));
            words.push(w);
            rest = after.trim_start();
        }
        assert_eq!(words, ["it", "'s", "4", "2", "cats", "!?", "naïve"]);
    }

    /// `OJAS_CLIP_REF` is the folder `tools/unet/clip_tokens.py` writes: `merges.txt` and
    /// `tokens.json`, a list of `[prompt, ids]`.
    #[test]
    #[ignore = "needs the folder tools/unet/clip_tokens.py writes (OJAS_CLIP_REF)"]
    fn tokens_match_the_reference() {
        let dir = std::env::var("OJAS_CLIP_REF").expect("OJAS_CLIP_REF");
        let t = ClipTokenizer::open(&format!("{dir}/merges.txt")).unwrap();
        let cases: Vec<(String, Vec<u32>)> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/tokens.json")).unwrap()).unwrap();
        let wrong: Vec<_> = cases.iter().filter(|(p, ids)| t.encode(p) != *ids).map(|(p, ids)| (p, ids, t.encode(p))).collect();
        eprintln!("{} prompts, {} differ", cases.len(), wrong.len());
        assert!(cases.len() >= 200 && wrong.is_empty(), "{:?}", &wrong[..wrong.len().min(5)]);
        assert_eq!(t.windows(&vec![5; 80], 0).iter().map(|w| (w.len(), w[76])).collect::<Vec<_>>(), [(77, t.end()), (77, 0)]);
    }
}
