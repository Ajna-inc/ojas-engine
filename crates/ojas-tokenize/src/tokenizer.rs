//! BPE tokenizer (GPT2/Qwen/Llama/SPM families) + chat templates — one
//! implementation shared by every embedder.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Merge ranks (`tokenizer.ggml.merges`), looked up without allocating: a pair whose
/// sides are both vocabulary tokens is keyed by their ids, which is every pair in a
/// well-formed vocabulary; the rest keep their text.
#[derive(Default)]
struct Merges {
    by_id: HashMap<(usize, usize), usize>,
    by_text: HashMap<(String, String), usize>,
}

impl Merges {
    /// `(rank, (left, right))` pairs; a pair listed twice keeps the rank it is given last.
    fn new<'s>(pairs: impl Iterator<Item = (usize, (&'s str, &'s str))>, vocab: &HashMap<String, usize>) -> Merges {
        let mut m = Merges::default();
        for (rank, (a, b)) in pairs {
            match (vocab.get(a), vocab.get(b)) {
                (Some(&x), Some(&y)) => { m.by_id.insert((x, y), rank); }
                _ => { m.by_text.insert((a.to_string(), b.to_string()), rank); }
            }
        }
        m
    }

    fn rank(&self, a: &str, a_id: Option<usize>, b: &str, b_id: Option<usize>) -> Option<usize> {
        match (a_id, b_id) {
            (Some(x), Some(y)) => self.by_id.get(&(x, y)).copied(),
            _ if self.by_text.is_empty() => None,
            _ => self.by_text.get(&(a.to_string(), b.to_string())).copied(),
        }
    }
}

// ---- byte-level tokenizer (GPT2 map) ----
pub fn byte_maps() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut bs: Vec<u16> = Vec::new();
    for r in [(b'!' as u16, b'~' as u16), (0xA1, 0xAC), (0xAE, 0xFF)] {
        for b in r.0..=r.1 {
            bs.push(b);
        }
    }
    let mut cs = bs.clone();
    let mut n = 0u16;
    for b in 0u16..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = HashMap::new();
    let mut dec = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(*c as u32).unwrap();
        enc.insert(*b as u8, ch);
        dec.insert(ch, *b as u8);
    }
    (enc, dec)
}

/// Proper merge-based BPE tokenizer (GPT2/Qwen/Llama family) — greedy
/// longest-match mis-splits vs real BPE, so merges are required.
/// Pipeline: split off special tokens → GPT2 pre-tokenize → byte-encode →
/// apply merges in priority (rank) order within each pre-token.
/// `Default` is the empty tokenizer: no vocabulary, no merges. It encodes and
/// decodes nothing, which makes it a usable stand-in for code paths that take a
/// `&Bpe` without consulting it (a request that supplies token ids directly).
#[derive(Default)]
pub struct Bpe {
    tokens: Vec<String>,
    vocab: HashMap<String, usize>,
    ranks: Merges, // merge pair -> priority (lower = earlier)
    scores: Vec<f32>,               // SPM: per-token score (higher merges first)
    spm: bool,                      // true = SentencePiece score-BPE (model="llama", gemma3)
    g4: bool,                       // gemma-4: SPM-style BPE (▁ spaces, merge-by-rank, <0xXX> fallback)
    /// SPM-style BPE options, as Hugging Face's `Metaspace` pre-tokenizer spells them:
    /// prepend `▁` to each text segment that does not start with one
    /// (`tokenizer.ggml.add_space_prefix`), and split into words before every `▁` so
    /// merges never cross a word (`tokenizer.ggml.pre = "metaspace"`). Both are off for
    /// gemma-4, which does neither.
    g4_prefix: bool,
    g4_split: bool,
    /// mmBERT (`tokenizer.ggml.pre = "mmbert"`): the text is first cut into runs of
    /// newlines and runs of anything else; a newline run is one token when the
    /// vocabulary has it, and every other run takes the metaspace prefix and split.
    newline_runs: bool,
    /// Special tokens that swallow the whitespace before them in raw text (mmBERT's
    /// `<mask>`).
    lstrip: std::collections::HashSet<usize>,
    enc: HashMap<u8, char>,
    dec: HashMap<char, u8>,
    specials: Vec<(String, usize)>, // (literal string, id), longest first
    /// The pre-tokenizer pattern, selected from `tokenizer.ggml.pre`.
    split: PreSplit,
    /// Ids of CONTROL(3)/USER_DEFINED(4) tokens. Their GGUF text is literal UTF-8
    /// rather than gpt2 byte-encoded, so it must not be mapped back through `dec`:
    /// a real 0x20 in the text has no `dec` entry (space is `\u{0120}` there) and is
    /// dropped. One shipped vocab has 71 such tokens, where `<div data-bbox="`
    /// (id 1168) came out as `<divdata-bbox="`. The reference engine's `token_to_piece` copies
    /// USER_DEFINED text raw for the same reason.
    literal: std::collections::HashSet<usize>,
    /// Ids of CONTROL(3) and UNUSED(5) tokens: markers such as `<|im_end|>` that
    /// are never text, which constrained decoding must not produce.
    control: std::collections::HashSet<usize>,
}

impl Bpe {
    /// The gemma-4 rules (spaces as `▁`, merges by rank, `<0xXX>` bytes) over a vocabulary
    /// and merge list that do not come from a GGUF.
    pub fn gemma4(tokens: Vec<String>, merges: &[(String, String)]) -> Self {
        let vocab: HashMap<String, usize> = tokens.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();
        let ranks = Merges::new(merges.iter().enumerate().map(|(rank, (a, b))| (rank, (a.as_str(), b.as_str()))), &vocab);
        Bpe { tokens, vocab, ranks, g4: true, ..Bpe::default() }
    }

    /// Byte-level (GPT-2 alphabet) BPE under the pre-tokenizer `pre` (`"qwen2"`), from a
    /// vocabulary and merge list that do not come from a GGUF. It knows no special
    /// tokens: the caller splits them off.
    pub fn byte_level(tokens: Vec<String>, merges: &[(String, String)], pre: &str) -> Self {
        let vocab: HashMap<String, usize> = tokens.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();
        let ranks = Merges::new(merges.iter().enumerate().map(|(rank, (a, b))| (rank, (a.as_str(), b.as_str()))), &vocab);
        let (enc, dec) = byte_maps();
        Bpe { tokens, vocab, ranks, enc, dec, split: PreSplit::for_pre(pre), ..Bpe::default() }
    }

    pub fn from_gguf(g: &ojas_formats::gguf::Gguf) -> Self {
        let tokens = g.str_arr("tokenizer.ggml.tokens").cloned().unwrap_or_default();
        let vocab: HashMap<String, usize> = tokens.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();
        // "a b" — split on the first space (byte-encoded tokens never contain ' ').
        // A line without one is skipped but keeps its rank slot.
        let ranks = Merges::new(g.str_arr("tokenizer.ggml.merges").into_iter().flatten().enumerate()
            .filter_map(|(rank, m)| m.split_once(' ').map(|pair| (rank, pair))), &vocab);
        // SPM (SentencePiece): tokenizer.ggml.model is "llama"/"gemma*"; uses scores not merges.
        let model = match g.meta.get("tokenizer.ggml.model") {
            Some(ojas_formats::gguf::Meta::Str(s)) => s.clone(),
            _ => String::new(),
        };
        let spm = model == "llama" || model == "gemma" || model == "gemma2"; // score-based SPM
        let pre = match g.meta.get("tokenizer.ggml.pre") {
            Some(ojas_formats::gguf::Meta::Str(p)) => p.clone(),
            _ => String::new(),
        };
        let newline_runs = pre == "mmbert";
        let g4 = model == "gemma4" || newline_runs;                          // rank-based SPM-style BPE
        let g4_prefix = newline_runs
            || g4 && matches!(g.meta.get("tokenizer.ggml.add_space_prefix"), Some(ojas_formats::gguf::Meta::Bool(true)));
        let g4_split = newline_runs || g4 && pre == "metaspace";
        let scores = g.float_arr("tokenizer.ggml.scores").cloned().unwrap_or_default();
        // special tokens: CONTROL(3) / USER_DEFINED(4) — matched atomically in raw text.
        let mut specials: Vec<(String, usize)> = Vec::new();
        let mut literal: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut control: std::collections::HashSet<usize> = std::collections::HashSet::new();
        if let Some(tt) = g.int_arr("tokenizer.ggml.token_type") {
            for (id, &t) in tt.iter().enumerate() {
                if t == 3 || t == 5 { control.insert(id); }
                if (t == 3 || t == 4) && id < tokens.len() && !tokens[id].is_empty() {
                    specials.push((tokens[id].clone(), id));
                    literal.insert(id);
                }
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len())); // longest first
        let (enc, dec) = byte_maps();
        let split = PreSplit::for_pre(&pre);
        let lstrip = if newline_runs { vocab.get("<mask>").copied().into_iter().collect() } else { Default::default() };
        Bpe {
            tokens, vocab, ranks, scores, spm, g4, g4_prefix, g4_split, newline_runs, lstrip, enc, dec, specials, split,
            literal, control,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        let mut rest = text;
        let mut at_start = true; // SPM add_dummy_prefix applies at the very beginning
        while !rest.is_empty() {
            // earliest special-token occurrence in the remaining text
            let mut hit: Option<(usize, usize, usize)> = None; // (byte_pos, len, id)
            for (s, id) in &self.specials {
                if let Some(pos) = rest.find(s.as_str()) {
                    if hit.map_or(true, |(hp, _, _)| pos < hp) { hit = Some((pos, s.len(), *id)); }
                }
            }
            match hit {
                Some((pos, len, id)) => {
                    let before = if self.lstrip.contains(&id) { rest[..pos].trim_end() } else { &rest[..pos] };
                    if !before.is_empty() { self.encode_seg(before, at_start, &mut ids); }
                    ids.push(id);
                    rest = &rest[pos + len..];
                    at_start = false;
                }
                None => { self.encode_seg(rest, at_start, &mut ids); break; }
            }
        }
        ids
    }

    fn encode_seg(&self, text: &str, first: bool, out: &mut Vec<usize>) {
        if self.g4 { self.encode_g4(text, first, out); }
        else if self.spm { self.encode_spm(text, first, out); }
        else { self.encode_ordinary(text, out); }
    }

    /// Gemma-4: SPM-style BPE. ▁ space substitution (plus dummy prefix) like SPM, but
    /// merges by rank (from tokenizer.ggml.merges) on raw UTF-8 chars — no GPT2 byte
    /// encoding, no word pre-splitting — with <0xXX> byte fallback for unknown symbols.
    fn encode_g4(&self, text: &str, _first: bool, out: &mut Vec<usize>) {
        // gemma-4 does not add a dummy ▁ prefix, unlike SPM: "The capital" → "The▁capital"
        // (first word has no ▁; internal spaces become ▁).
        let mut norm = String::new();
        for c in text.chars() { norm.push(if c == ' ' { '\u{2581}' } else { c }); }
        if self.newline_runs { return self.encode_runs(&norm, out); }
        if self.g4_prefix && !norm.starts_with('\u{2581}') { norm.insert(0, '\u{2581}'); }
        if !self.g4_split { return self.bpe_g4_word(&norm, out); }
        // Split before every ▁, each word keeping its leading ▁ ("▁a▁▁b" → "▁a", "▁", "▁b").
        let mut start = 0usize;
        for (i, c) in norm.char_indices() {
            if c == '\u{2581}' && i > start { self.bpe_g4_word(&norm[start..i], out); start = i; }
        }
        if start < norm.len() { self.bpe_g4_word(&norm[start..], out); }
    }

    /// mmBERT: runs of newlines and runs of anything else, the latter prefixed and
    /// split as metaspace words. `norm` has its spaces as `▁` already.
    fn encode_runs(&self, norm: &str, out: &mut Vec<usize>) {
        let mut rest = norm;
        while let Some(first) = rest.chars().next() {
            let newline = first == '\n';
            let end = rest.find(|c: char| (c == '\n') != newline).unwrap_or(rest.len());
            let run = &rest[..end];
            rest = &rest[end..];
            if newline {
                match self.vocab.get(run) {
                    Some(&id) => out.push(id),
                    None => self.bpe_g4_word(run, out),
                }
                continue;
            }
            let word = if run.starts_with('\u{2581}') { run.to_string() } else { format!("\u{2581}{run}") };
            let mut start = 0usize;
            for (i, c) in word.char_indices() {
                if c == '\u{2581}' && i > start { self.bpe_g4_word(&word[start..i], out); start = i; }
            }
            self.bpe_g4_word(&word[start..], out);
        }
    }

    /// Rank-ordered merges over one span of characters, then `<0xXX>` byte fallback
    /// for any piece the vocabulary lacks.
    fn bpe_g4_word(&self, norm: &str, out: &mut Vec<usize>) {
        for (piece, id) in self.merge_ranked(norm) {
            match id {
                Some(id) => out.push(id),
                None => for b in norm[piece].bytes() {
                    if let Some(&id) = self.vocab.get(&format!("<0x{b:02X}>")) { out.push(id); }
                },
            }
        }
    }

    /// Byte-pair merging by rank over the characters of `text`: repeatedly join the
    /// adjacent pair with the lowest merge rank, the leftmost among equal ranks, until
    /// no adjacent pair has one. Returns each final piece's byte range and vocabulary
    /// id. A heap of candidate pairs, invalidated lazily when a neighbour merges, makes
    /// this `O(n log n)` in the characters, against `O(n^2)` for rescanning every pair
    /// after each merge, which is what the order is defined by.
    fn merge_ranked(&self, text: &str) -> Vec<(std::ops::Range<usize>, Option<usize>)> {
        const NONE: usize = usize::MAX;
        struct Sym { start: usize, end: usize, prev: usize, next: usize, id: Option<usize>, live: bool }
        let mut syms: Vec<Sym> = Vec::with_capacity(text.len());
        for (i, (start, c)) in text.char_indices().enumerate() {
            let end = start + c.len_utf8();
            syms.push(Sym { start, end, prev: if i == 0 { NONE } else { i - 1 }, next: i + 1,
                            id: self.vocab.get(&text[start..end]).copied(), live: true });
        }
        let Some(last) = syms.last_mut() else { return Vec::new() };
        last.next = NONE;
        // (rank, left start, left index, right end): the right end tells a stale entry
        // from a live one, since it moves whenever either side merges with another.
        let mut heap: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, syms: &[Sym], l: usize| {
            let r = syms[l].next;
            if r == NONE { return; }
            let (a, b) = (&syms[l], &syms[r]);
            if let Some(rank) = self.ranks.rank(&text[a.start..a.end], a.id, &text[b.start..b.end], b.id) {
                heap.push(Reverse((rank, a.start, l, b.end)));
            }
        };
        for l in 0..syms.len() { push(&mut heap, &syms, l); }
        while let Some(Reverse((_, _, l, right_end))) = heap.pop() {
            let r = syms[l].next;
            if !syms[l].live || r == NONE || syms[r].end != right_end { continue; }
            let (end, next) = (syms[r].end, syms[r].next);
            syms[r].live = false;
            syms[l].end = end;
            syms[l].next = next;
            if next != NONE { syms[next].prev = l; }
            syms[l].id = self.vocab.get(&text[syms[l].start..end]).copied();
            if syms[l].prev != NONE { push(&mut heap, &syms, syms[l].prev); }
            push(&mut heap, &syms, l);
        }
        let mut pieces = Vec::new();
        let mut i = 0;
        while i != NONE {
            pieces.push((syms[i].start..syms[i].end, syms[i].id));
            i = syms[i].next;
        }
        pieces
    }

    /// SentencePiece: normalize spaces to ▁, then greedily merge the adjacent pair
    /// with the highest vocab score (priority queue) until none remain; byte-fallback
    /// (<0xXX>) for symbols not in vocab.
    fn encode_spm(&self, text: &str, first: bool, out: &mut Vec<usize>) {
        let mut norm = String::new();
        if first { norm.push('\u{2581}'); } // add_dummy_prefix
        for c in text.chars() { norm.push(if c == ' ' { '\u{2581}' } else { c }); }
        let mut syms: Vec<String> = norm.chars().map(|c| c.to_string()).collect();
        if syms.is_empty() { return; }
        loop {
            let mut best: Option<(f32, usize)> = None; // (score, index)
            for i in 0..syms.len() - 1 {
                let merged = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&id) = self.vocab.get(&merged) {
                    let sc = self.scores.get(id).copied().unwrap_or(f32::MIN);
                    if best.map_or(true, |(bs, _)| sc > bs) { best = Some((sc, i)); }
                }
            }
            let Some((_, idx)) = best else { break };
            let merged = format!("{}{}", syms[idx], syms[idx + 1]);
            syms.splice(idx..idx + 2, [merged]);
            if syms.len() == 1 { break; }
        }
        for s in &syms {
            if let Some(&id) = self.vocab.get(s.as_str()) { out.push(id); }
            else {
                for b in s.bytes() {
                    if let Some(&id) = self.vocab.get(&format!("<0x{b:02X}>")) { out.push(id); }
                }
            }
        }
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<usize>) {
        for word in pretokenize(text, self.split) {
            // byte-encode the pre-token to the GPT2 byte-char alphabet
            let piece: String = word.bytes().map(|b| self.enc[&b]).collect();
            self.bpe_word(&piece, out);
        }
    }

    fn bpe_word(&self, piece: &str, out: &mut Vec<usize>) {
        // Unknown piece: byte-encoded chars are always in vocab for these models, so a
        // miss is rare; it is dropped.
        out.extend(self.merge_ranked(piece).into_iter().filter_map(|(_, id)| id));
    }

    /// Raw bytes for one token. A multi-byte UTF-8 character is routinely split
    /// across two tokens, so anything streaming token-by-token must concatenate
    /// these and decode at the boundary — `decode` alone turns each half into
    /// U+FFFD. See `Utf8Stream`.
    pub fn decode_bytes(&self, id: usize) -> Vec<u8> {
        let Some(tok) = self.tokens.get(id) else { return Vec::new() };
        if self.literal.contains(&id) { return tok.as_bytes().to_vec(); }
        if self.spm || self.g4 {
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    return vec![b];
                }
            }
            return tok.replace('\u{2581}', " ").into_bytes();
        }
        let mut bytes = Vec::new();
        for ch in tok.chars() {
            if let Some(&b) = self.dec.get(&ch) {
                bytes.push(b);
            }
        }
        bytes
    }

    /// Number of token ids in the vocabulary.
    pub fn len(&self) -> usize { self.tokens.len() }

    pub fn is_empty(&self) -> bool { self.tokens.is_empty() }

    /// Whether `id` is a control marker (`<|im_end|>`, `<|endoftext|>`, unused
    /// slots) rather than text.
    pub fn is_control(&self, id: usize) -> bool { self.control.contains(&id) }

    pub fn decode(&self, id: usize) -> String {
        let Some(tok) = self.tokens.get(id) else { return String::new() };
        if self.literal.contains(&id) { return tok.clone(); }
        if self.spm || self.g4 {
            // SPM tokens are literal UTF-8: ▁ = space; <0xXX> = raw byte fallback.
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    return String::from_utf8_lossy(&[b]).into_owned();
                }
            }
            return tok.replace('\u{2581}', " ");
        }
        // gpt2 BPE: chars are byte-encoded; map back through the byte decoder.
        let mut bytes = Vec::new();
        for ch in tok.chars() {
            if let Some(&b) = self.dec.get(&ch) { bytes.push(b); }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Which BPE pre-tokenizer pattern a vocabulary uses, selected from
/// `tokenizer.ggml.pre`:
///
/// ```text
/// GPT-2    's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
/// Llama-3  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}
///          | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// Qwen2    Llama-3 with \p{N}: one digit per piece
/// Qwen3.5  Qwen2 with [\p{L}\p{M}] wherever Qwen2 has \p{L}
/// ```
///
/// The differences are not cosmetic. Qwen merges were trained on single digits, on a
/// word keeping one leading punctuation character (`-call`) and on newline runs as one
/// piece (`\n\n`); split any other way the model reads token sequences it never saw.
/// Names not listed take the Llama-3 pattern, the common one among recent vocabularies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreSplit {
    Gpt2,
    #[default]
    Llama3,
    Qwen2,
    Qwen35,
    /// The Command / Aya family's pattern: digits in groups of three from the right, words
    /// split by case with combining marks counted as letters of either case.
    Cohere,
}

impl PreSplit {
    const GPT2: &'static [&'static str] = &[
        "gpt-2", "phi-2", "modern-bert", "roberta-bpe", "olmo", "mpt", "jais", "trillion",
        "jina-es", "jina-de", "jina-v1-en", "jina-v2-es", "jina-v2-de", "jina-v2-code",
        "gigachat", "mellum", "exaone4", "a.x-4.0", "granite-docling",
    ];
    const QWEN2: &'static [&'static str] = &[
        "qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "stablelm2", "hunyuan", "solar-open",
    ];

    pub fn for_pre(pre: &str) -> Self {
        if pre == "qwen35" { Self::Qwen35 }
        else if pre == "cohere" { Self::Cohere }
        else if Self::QWEN2.contains(&pre) { Self::Qwen2 }
        else if Self::GPT2.contains(&pre) { Self::Gpt2 }
        else { Self::Llama3 }
    }

    /// `\p{L}`, or `[\p{L}\p{M}]` for Qwen3.5.
    fn letter(self, c: char) -> bool {
        use unicode_general_category::{get_general_category, GeneralCategory as G};
        match get_general_category(c) {
            G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter
            | G::OtherLetter => true,
            G::NonspacingMark | G::SpacingMark | G::EnclosingMark => self == Self::Qwen35,
            _ => false,
        }
    }

    /// `\p{N}`.
    fn number(c: char) -> bool {
        use unicode_general_category::{get_general_category, GeneralCategory as G};
        matches!(get_general_category(c), G::DecimalNumber | G::LetterNumber | G::OtherNumber)
    }

    /// `[^\s\p{L}\p{N}]` (Qwen3.5: `[^\s\p{L}\p{M}\p{N}]`).
    fn other(self, c: char) -> bool { !c.is_whitespace() && !self.letter(c) && !Self::number(c) }

    /// Length in chars of the contraction starting at `ch[i]` (an apostrophe), or 0.
    /// GPT-2 matches lowercase only; the others either case, and the piece keeps the
    /// case it was written in.
    fn contraction_len(self, ch: &[char], i: usize) -> usize {
        let fold = |c: char| if self == Self::Gpt2 { c } else { c.to_ascii_lowercase() };
        let at = |k: usize| ch.get(i + k).copied().map(fold);
        match (at(1), at(2)) {
            (Some('l'), Some('l')) | (Some('r'), Some('e')) | (Some('v'), Some('e')) => 3,
            (Some('s' | 't' | 'm' | 'd'), _) => 2,
            _ => 0,
        }
    }

    /// Length in chars of the piece the pattern matches at `ch[i]`: its alternatives
    /// tried in order, each greedy, as the regex engine would.
    fn piece_len(self, ch: &[char], i: usize) -> usize {
        let n = ch.len();
        let run = |mut k: usize, f: &dyn Fn(char) -> bool| { while k < n && f(ch[k]) { k += 1; } k };
        let newline = |c: char| c == '\r' || c == '\n';
        let c = ch[i];
        if c == '\'' {
            let len = self.contraction_len(ch, i);
            if len > 0 { return len; }
        }
        let letter = |c: char| self.letter(c);
        let other = |c: char| self.other(c);
        let space = |c: char| c.is_whitespace();
        if self == Self::Gpt2 {
            // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`
            let s = if c == ' ' && i + 1 < n { i + 1 } else { i };
            for class in [&letter as &dyn Fn(char) -> bool, &Self::number, &other] {
                if class(ch[s]) { return run(s, class) - i; }
            }
            // `\s+(?!\S)`; a lone space before a word matches nothing and stays
            // its own piece, as unmatched text does.
            let j = run(i, &space);
            return if j == n || j - i < 2 { j - i } else { j - i - 1 };
        }
        // `[^\r\n\p{L}\p{N}]?\p{L}+`: the optional prefix excludes letters and numbers
        // only, so under Qwen3.5 a mark may lead too (it also matches the run itself).
        if letter(c) { return run(i, &letter) - i; }
        let pure_letter = PreSplit::Qwen2.letter(c);
        if !newline(c) && !pure_letter && !Self::number(c) && i + 1 < n && letter(ch[i + 1]) {
            return run(i + 1, &letter) - i;
        }
        // `\p{N}{1,3}` / `\p{N}`
        if Self::number(c) {
            let max = if self == Self::Llama3 { 3 } else { 1 };
            let mut k = i;
            while k < n && k - i < max && Self::number(ch[k]) { k += 1; }
            return k - i;
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let s = if c == ' ' { i + 1 } else { i };
        if s < n && other(ch[s]) {
            let k = run(s, &other);
            return run(k, &newline) - i;
        }
        // Whitespace from here on. `\s*[\r\n]+` backtracks to the last newline in the
        // run; `\s+(?!\S)` leaves the run's last character for the next word; `\s+`.
        let j = run(i, &space);
        if let Some(last) = (i..j).rev().find(|&k| newline(ch[k])) { return last + 1 - i; }
        if j == n || j - i < 2 { j - i } else { j - i - 1 }
    }
}

mod cohere {
    //! The pre-tokenizer of the Command / Aya vocabularies: first digit runs are cut into
    //! groups of three counted from the right (`\d{1,3}(?=(?:\d{3})*\b)`), then each stretch
    //! is cut by
    //! `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
    //! `|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:...)?`
    //! `|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
    //! each alternative tried in order with the engine's backtracking.
    use unicode_general_category::{get_general_category, GeneralCategory as G};

    fn mark(c: char) -> bool { matches!(get_general_category(c), G::NonspacingMark | G::SpacingMark | G::EnclosingMark) }
    fn letter(c: char) -> bool { matches!(get_general_category(c), G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter) }
    fn number(c: char) -> bool { matches!(get_general_category(c), G::DecimalNumber | G::LetterNumber | G::OtherNumber) }
    fn digit(c: char) -> bool { get_general_category(c) == G::DecimalNumber }
    fn upper(c: char) -> bool { matches!(get_general_category(c), G::UppercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter) || mark(c) }
    fn lower(c: char) -> bool { matches!(get_general_category(c), G::LowercaseLetter | G::ModifierLetter | G::OtherLetter) || mark(c) }
    fn word(c: char) -> bool { letter(c) || number(c) || mark(c) || c == '_' }
    fn newline(c: char) -> bool { c == '\r' || c == '\n' }
    /// The optional lead of a word: anything but a newline, a letter or a number.
    fn lead(c: char) -> bool { !newline(c) && !letter(c) && !number(c) }

    fn contraction(ch: &[char], i: usize) -> usize {
        if ch.get(i) != Some(&'\'') { return 0; }
        let at = |k: usize| ch.get(i + k).map(|c| c.to_ascii_lowercase());
        match (at(1), at(2)) {
            (Some('l'), Some('l')) | (Some('r'), Some('e')) | (Some('v'), Some('e')) => 3,
            (Some('s' | 't' | 'm' | 'd'), _) => 2,
            _ => 0,
        }
    }

    fn run(ch: &[char], mut k: usize, f: impl Fn(char) -> bool) -> usize {
        while k < ch.len() && f(ch[k]) { k += 1; }
        k
    }

    /// Length of the piece starting at `ch[i]`.
    fn piece_len(ch: &[char], i: usize) -> usize {
        let n = ch.len();
        // words, with and without the lead character
        let starts: Vec<usize> = if lead(ch[i]) { vec![i + 1, i] } else { vec![i] };
        for &j in &starts {
            // upper* lower+ : give back upper characters until a lower one follows
            let r1 = run(ch, j, upper);
            let mut e1 = r1 + 1;
            while e1 > j {
                e1 -= 1;
                if e1 < n && lower(ch[e1]) {
                    let e2 = run(ch, e1, lower);
                    return e2 + contraction(ch, e2) - i;
                }
            }
        }
        for &j in &starts {
            let e1 = run(ch, j, upper);
            if e1 > j {
                let e2 = run(ch, e1, lower);
                return e2 + contraction(ch, e2) - i;
            }
        }
        if number(ch[i]) { return run(ch, i, number).min(i + 3) - i; }
        let s = if ch[i] == ' ' { i + 1 } else { i };
        if s < n && !ch[s].is_whitespace() && !letter(ch[s]) && !number(ch[s]) {
            let k = run(ch, s, |c| !c.is_whitespace() && !letter(c) && !number(c));
            return run(ch, k, |c| newline(c) || c == '/') - i;
        }
        let j = run(ch, i, char::is_whitespace);
        if let Some(last) = (i..j).rev().find(|&k| newline(ch[k])) { return last + 1 - i; }
        if j == n || j - i < 2 { j - i } else { j - i - 1 }
    }

    /// Split a stretch by the main pattern, leaving what no alternative matches as single characters.
    fn split_main(ch: &[char], out: &mut Vec<String>) {
        let mut i = 0;
        while i < ch.len() {
            let len = piece_len(ch, i).max(1);
            out.push(ch[i..i + len].iter().collect());
            i += len;
        }
    }

    pub fn pretokenize(text: &str) -> Vec<String> {
        let ch: Vec<char> = text.chars().collect();
        let mut out = vec![];
        let (mut start, mut i) = (0, 0);
        while i < ch.len() {
            if !digit(ch[i]) { i += 1; continue; }
            // a digit run [i, b): grouped from the right when a word boundary follows it
            let b = run(&ch, i, digit);
            if b < ch.len() && word(ch[b]) { i = b; continue; }
            if start < i { split_main(&ch[start..i], &mut out); }
            let first = match (b - i) % 3 { 0 => 3, r => r };
            let mut p = i;
            let mut len = first;
            while p < b {
                out.push(ch[p..p + len].iter().collect());
                p += len;
                len = 3;
            }
            start = b;
            i = b;
        }
        if start < ch.len() { split_main(&ch[start..], &mut out); }
        out
    }
}

/// Split `text` into the pieces BPE merges within, by the vocabulary's pattern.
fn pretokenize(text: &str, split: PreSplit) -> Vec<String> {
    if split == PreSplit::Cohere { return cohere::pretokenize(text); }
    let ch: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        let len = split.piece_len(&ch, i).max(1);
        out.push(ch[i..i + len].iter().collect());
        i += len;
    }
    out
}


/// Wrap a user message in Qwen/ChatML so instruct/chat/reasoning models behave
/// (a raw prompt makes them degenerate). The assistant turn is left open.
pub fn chatml(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

/// Arch-aware chat template. Llama3 uses header-id tokens + <|eot_id|>; everyone
/// else (Qwen2/Qwen3) uses ChatML. BOS (if required) is prepended separately.
pub fn chat_template(arch: &str, user: &str) -> String {
    match arch {
        "llama" => format!("<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
        a if a.starts_with("gemma") => format!("<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"),
        // gpt-oss "harmony" format: <|start|>role<|message|>…<|end|>. The assistant
        // header is opened on the `final` channel so the model emits its answer
        // directly (skipping the analysis/reasoning channel) and stops at <|return|>.
        "gpt-oss" => format!("<|start|>user<|message|>{user}<|end|><|start|>assistant<|channel|>final<|message|>"),
        _ => chatml(user),
    }
}

/// The EOS token string that ends an assistant turn for this arch.
pub fn chat_eos(arch: &str) -> &'static str {
    match arch {
        "llama" => "<|eot_id|>",
        a if a.starts_with("gemma") => "<end_of_turn>",
        "gpt-oss" => "<|return|>", // harmony end-of-final-message (GGUF eos = 200002)
        _ => "<|im_end|>",
    }
}


/// Arch-aware multi-turn transcript with an open assistant turn at the end.
/// `turns` are (role, text) with role ∈ user/assistant; other roles are treated
/// as user. ChatML for the Qwen family; Llama3 / Gemma get their own formats.
pub fn chat_transcript(arch: &str, system: &str, turns: &[(String, String)]) -> String {
    let mut s = String::new();
    match arch {
        "llama" => {
            if !system.is_empty() {
                s.push_str(&format!("<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"));
            }
            for (role, text) in turns {
                let r = if role == "assistant" { "assistant" } else { "user" };
                s.push_str(&format!("<|start_header_id|>{r}<|end_header_id|>\n\n{text}<|eot_id|>"));
            }
            s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        a if a.starts_with("gemma") => {
            // Gemma has no system role: fold the system prompt into the first turn.
            let mut sys = if system.is_empty() { None } else { Some(system) };
            for (role, text) in turns {
                let r = if role == "assistant" { "model" } else { "user" };
                let body = match (r, sys.take()) {
                    ("user", Some(sy)) => format!("{sy}\n\n{text}"),
                    _ => text.clone(),
                };
                s.push_str(&format!("<start_of_turn>{r}\n{body}<end_of_turn>\n"));
            }
            s.push_str("<start_of_turn>model\n");
        }
        "gpt-oss" => {
            // Harmony format. gpt-oss requires a system message declaring the reasoning
            // level and valid channels; without it, forcing a channel is out of
            // distribution and the model degenerates, especially with tool text in the
            // prompt. The app's system prompt (including the Hermes tool preamble) goes
            // into a `developer` message. The assistant answers on the `final` channel
            // and stops at <|return|>.
            s.push_str("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nReasoning: low\n# Valid channels: analysis, final. Channel must be included for every message.<|end|>");
            if !system.is_empty() {
                s.push_str(&format!("<|start|>developer<|message|>{system}<|end|>"));
            }
            for (role, text) in turns {
                if role == "assistant" {
                    s.push_str(&format!("<|start|>assistant<|channel|>final<|message|>{text}<|end|>"));
                } else {
                    s.push_str(&format!("<|start|>user<|message|>{text}<|end|>"));
                }
            }
            s.push_str("<|start|>assistant<|channel|>final<|message|>");
        }
        _ => {
            if !system.is_empty() {
                s.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
            }
            for (role, text) in turns {
                let r = if role == "assistant" { "assistant" } else { "user" };
                s.push_str(&format!("<|im_start|>{r}\n{text}<|im_end|>\n"));
            }
            s.push_str("<|im_start|>assistant\n");
        }
    }
    s
}

/// Length of the longest common prefix of two token sequences.
pub fn shared_prefix(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

/// Token positions in `chat_transcript(arch, system, turns)` where a later request
/// is likely to stop matching it: the end of the system prompt, and the start of
/// the assistant turn after each of the last `recent` user turns, where a template
/// may re-render the reply differently. Each is the token prefix the full
/// transcript shares with a shorter rendering, so it holds for any template and any
/// tokenizer; each costs one encoding of the transcript up to it. Ascending,
/// without zeros.
pub fn transcript_boundaries(arch: &str, system: &str, turns: &[(String, String)], recent: usize,
                             encode: impl Fn(&str) -> Vec<u32>) -> Vec<usize> {
    let after_system = |next: &str| encode(&chat_transcript(arch, system, &[("user".into(), next.into())]));
    let full = encode(&chat_transcript(arch, system, turns));
    let mut marks = vec![shared_prefix(&after_system("a"), &after_system("b"))];
    let users: Vec<usize> = (0..turns.len()).filter(|&k| turns[k].0 != "assistant").collect();
    for &k in &users[users.len().saturating_sub(recent)..] {
        marks.push(shared_prefix(&full, &encode(&chat_transcript(arch, system, &turns[..=k]))));
    }
    marks.retain(|&m| m > 0);
    marks.sort_unstable();
    marks.dedup();
    marks
}

/// Token range `[start, end)` of turn `k`'s text in the tokens of
/// `chat_transcript(arch, system, turns)`: where the transcript stops matching one
/// whose turn `k` text has a character added at its start, and at its end. Holds for
/// any template. At the end, a token the text shares with the template is left out;
/// at the start, one is counted in, so the range can begin a token early.
pub fn transcript_span(arch: &str, system: &str, turns: &[(String, String)], k: usize,
                       encode: impl Fn(&str) -> Vec<u32>) -> (usize, usize) {
    let shared = shared_prefix;
    let full = encode(&chat_transcript(arch, system, turns));
    let altered = |text: String| {
        let mut t = turns.to_vec();
        t[k].1 = text;
        encode(&chat_transcript(arch, system, &t))
    };
    let start = shared(&full, &altered(format!("\u{7}{}", turns[k].1)));
    let end = shared(&full, &altered(format!("{}\u{7}", turns[k].1)));
    (start, end.max(start))
}

/// Reassembles a byte stream into valid UTF-8 as tokens arrive.
///
/// Byte-level BPE happily splits one character across token boundaries — a token
/// can end mid-sequence. Decoding each token on its own therefore emits U+FFFD
/// for both halves of, say, a non-breaking space. This holds the incomplete tail
/// back until the continuation bytes show up.
#[derive(Default)]
pub struct Utf8Stream {
    tail: Vec<u8>,
}

impl Utf8Stream {
    /// Feed one token's bytes; get back everything that is now decodable.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.tail.extend_from_slice(bytes);
        let mut out = String::new();
        // Loop rather than handle one error: a chunk can contain an invalid byte
        // followed by valid text, and returning after the first error would defer that
        // text to the next token, which may never come.
        loop {
            match std::str::from_utf8(&self.tail) {
                Ok(s) => {
                    out.push_str(s);
                    self.tail.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&self.tail[..good]) });
                    match e.error_len() {
                        // Truncated: hold the tail for the next token.
                        None => {
                            self.tail.drain(..good);
                            return out;
                        }
                        // Genuinely invalid: emit the replacement char and continue.
                        Some(n) => {
                            out.push('\u{FFFD}');
                            self.tail.drain(..good + n);
                        }
                    }
                }
            }
        }
    }

    /// Flush anything still buffered at end of stream (lossy — it never completed).
    pub fn finish(&mut self) -> String {
        if self.tail.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.tail).into_owned();
        self.tail.clear();
        out
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::{chat_transcript, transcript_boundaries, transcript_span};

    fn chars(s: &str) -> Vec<u32> { s.chars().map(|c| c as u32).collect() }

    #[test]
    fn a_turn_span_covers_exactly_its_text() {
        let turns: Vec<(String, String)> = [("user", "the page"), ("user", "a question")]
            .map(|(r, t)| (r.to_string(), t.to_string())).to_vec();
        let text = chat_transcript("qwen35", "be brief", &turns);
        let (s, e) = transcript_span("qwen35", "be brief", &turns, 0, chars);
        let chars: Vec<char> = text.chars().collect();
        assert_eq!(chars[s..e].iter().collect::<String>(), "the page");
    }

    #[test]
    fn marks_the_system_prompt_end_and_each_assistant_turn_start() {
        let turns: Vec<(String, String)> = [("user", "hi"), ("assistant", "hello"), ("user", "more")]
            .map(|(r, t)| (r.to_string(), t.to_string())).to_vec();
        let text = chat_transcript("qwen35", "be brief", &turns);
        let marks = transcript_boundaries("qwen35", "be brief", &turns, 8, chars);
        let system_end = "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\n".chars().count();
        let first_reply = text.find("hello").unwrap();
        assert_eq!(marks, vec![system_end, first_reply, text.chars().count()]);
        let last_only = transcript_boundaries("qwen35", "be brief", &turns, 1, chars);
        assert_eq!(last_only, vec![system_end, text.chars().count()]);
    }
}

#[cfg(test)]
mod utf8_tests {
    use super::Utf8Stream;

    #[test]
    fn splits_multibyte_across_pushes() {
        let mut s = Utf8Stream::default();
        // "€" is E2 82 AC — arriving one byte per token.
        assert_eq!(s.push(&[0xE2]), "");
        assert_eq!(s.push(&[0x82]), "");
        assert_eq!(s.push(&[0xAC]), "\u{20ac}");
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn passes_ascii_straight_through() {
        let mut s = Utf8Stream::default();
        assert_eq!(s.push(b"ok"), "ok");
    }

    #[test]
    fn drops_genuinely_invalid_rather_than_stalling() {
        let mut s = Utf8Stream::default();
        let out = s.push(&[0xFF, b'a']);
        assert!(out.ends_with('a'), "got {out:?}");
    }
}

/// The model's complete end-of-generation set.
///
/// A model has a set of stop tokens rather than one: the GGUF names some in
/// metadata (`eos`, `eot`, `eom`) and the rest are architecture convention.
/// Treating only `tokenizer.ggml.eos_token_id` as terminal makes Qwen-family
/// generation run past its own ending and degenerate, because the argmax reaches
/// `<|endoftext|>` before `<|im_end|>` and a generator watching one id emits the
/// other and keeps going.
///
/// Two jobs use this, and both need the same set or they disagree: deciding when
/// generation has finished, and (when a caller asks to ignore the ending) deciding
/// which ids may not be selected at all.
pub fn eog_token_ids(g: &ojas_formats::gguf::Gguf, arch: &str) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    let mut push = |v: Option<u32>| {
        if let Some(v) = v {
            if !ids.contains(&v) {
                ids.push(v);
            }
        }
    };
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                "tokenizer.ggml.eom_token_id"] {
        push(g.meta_u32(key));
    }
    // Conventional end markers, resolved through the vocabulary, so a model without
    // one contributes nothing.
    let tokens = g.str_arr("tokenizer.ggml.tokens");
    if let Some(tokens) = tokens {
        let mut by_text = |want: &str| {
            if let Some(i) = tokens.iter().position(|t| t == want) {
                push(Some(i as u32));
            }
        };
        for marker in ["<|im_end|>", "<|endoftext|>", "<|end|>", "<|eot_id|>",
                       "<|end_of_text|>", "<end_of_turn>", "<|return|>"] {
            by_text(marker);
        }
        by_text(chat_eos(arch));
    }
    ids
}

#[cfg(test)]
mod pretokenize_tests {
    use super::{pretokenize, PreSplit};

    #[test]
    fn contractions_keep_their_case() {
        assert_eq!(pretokenize("THEY'RE here", PreSplit::Llama3), ["THEY", "'RE", " here"]);
    }

    #[test]
    fn gpt2_contractions_match_lowercase_only() {
        assert_eq!(pretokenize("THEY'RE", PreSplit::Gpt2), ["THEY", "'", "RE"]);
        assert_eq!(pretokenize("they're", PreSplit::Gpt2), ["they", "'re"]);
        assert_eq!(pretokenize("don't I'll", PreSplit::Gpt2), ["don", "'t", " I", "'ll"]);
    }

    #[test]
    fn gpt2_spaces_attach_only_as_a_literal_space() {
        assert_eq!(pretokenize("a\nb  c ", PreSplit::Gpt2), ["a", "\n", "b", " ", " c", " "]);
        assert_eq!(pretokenize("x 12 -y", PreSplit::Gpt2), ["x", " 12", " -", "y"]);
    }

    #[test]
    fn qwen_keeps_newline_runs_leading_punctuation_and_single_digits() {
        assert_eq!(pretokenize("a-call\n\nb 1440", PreSplit::Qwen2),
            ["a", "-call", "\n\n", "b", " ", "1", "4", "4", "0"]);
        assert_eq!(pretokenize("x  \n  y", PreSplit::Qwen2), ["x", "  \n", " ", " y"]);
        assert_eq!(pretokenize("ok!!\n\tz", PreSplit::Qwen2), ["ok", "!!\n", "\tz"]);
    }

    #[test]
    fn llama3_groups_digits_in_threes() {
        assert_eq!(pretokenize("1440", PreSplit::Llama3), ["144", "0"]);
    }

    #[test]
    fn qwen35_keeps_combining_marks_in_the_word() {
        // नमस्ते: the virama and the vowel sign are marks, not letters.
        assert_eq!(pretokenize("नमस्ते", PreSplit::Qwen35), ["नमस्ते"]);
        assert_eq!(pretokenize("नमस्ते", PreSplit::Qwen2), ["नमस", "्त", "े"]);
    }

    #[test]
    fn pre_names_select_the_pattern() {
        assert_eq!(PreSplit::for_pre("modern-bert"), PreSplit::Gpt2);
        assert_eq!(PreSplit::for_pre("gpt-2"), PreSplit::Gpt2);
        assert_eq!(PreSplit::for_pre("llama-bpe"), PreSplit::Llama3);
        assert_eq!(PreSplit::for_pre("qwen2"), PreSplit::Qwen2);
        assert_eq!(PreSplit::for_pre("qwen35"), PreSplit::Qwen35);
    }
}

#[cfg(test)]
mod metaspace_tests {
    use super::{byte_maps, Bpe, Merges, PreSplit};
    use std::collections::HashMap;

    /// A vocabulary where the merges could join words if nothing stopped them:
    /// `▁▁` exists, so "a  b" without the word split would merge the two spaces.
    fn bpe(prefix: bool, split: bool) -> Bpe {
        let tokens: Vec<String> = ["▁", "a", "b", "▁a", "▁b", "▁▁", "<0x21>"].iter().map(|s| s.to_string()).collect();
        let vocab: HashMap<String, usize> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i)).collect();
        let ranks = Merges::new([("▁", "▁"), ("▁", "a"), ("▁", "b")].into_iter().enumerate(), &vocab);
        let (enc, dec) = byte_maps();
        Bpe {
            tokens, vocab, ranks, scores: Vec::new(), spm: false, g4: true, g4_prefix: prefix, g4_split: split,
            newline_runs: false, lstrip: Default::default(), enc, dec, specials: Vec::new(), split: PreSplit::default(),
            literal: Default::default(), control: Default::default(),
        }
    }

    /// mmBERT's mode: newline runs whole, `<mask>` swallowing the space before it.
    fn mmbert() -> Bpe {
        let mut b = bpe(true, true);
        for t in ["\n", "\n\n", "<mask>"] {
            b.vocab.insert(t.to_string(), b.tokens.len());
            b.tokens.push(t.to_string());
        }
        let mask = b.vocab["<mask>"];
        (b.newline_runs, b.lstrip, b.specials) = (true, [mask].into(), vec![("<mask>".to_string(), mask)]);
        b
    }

    #[test]
    fn mmbert_keeps_newline_runs_whole_and_prefixes_each_line() {
        let b = mmbert();
        assert_eq!(pieces(&b, "a\n\nb"), ["▁a", "\n\n", "▁b"]);
        assert_eq!(pieces(&b, "a  <mask>b"), ["▁a", "<mask>", "▁b"], "the mask strips the spaces before it");
    }

    fn pieces(b: &Bpe, text: &str) -> Vec<String> {
        b.encode(text).into_iter().map(|i| b.tokens[i].clone()).collect()
    }

    #[test]
    fn metaspace_prefixes_and_splits_words() {
        let b = bpe(true, true);
        assert_eq!(pieces(&b, "a  b"), ["▁a", "▁", "▁b"]);
        // An existing leading space is the prefix; no second one is added.
        assert_eq!(pieces(&b, " a"), ["▁a"]);
        // Unknown characters fall back to bytes.
        assert_eq!(pieces(&b, "a!"), ["▁a", "<0x21>"]);
    }

    /// The merge order by definition: rescan every adjacent pair after each merge.
    fn rescan(b: &Bpe, text: &str) -> Vec<String> {
        let mut parts: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| b.ranks.rank(&parts[i], b.vocab.get(&parts[i]).copied(),
                                             &parts[i + 1], b.vocab.get(&parts[i + 1]).copied()).map(|r| (r, i)))
                .min();
            let Some((_, i)) = best else { return parts };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
    }

    #[test]
    fn heap_merging_matches_rescanning() {
        // Overlapping and competing merges, including one whose sides are not tokens.
        let tokens: Vec<String> = ["a", "b", "c", "ab", "bc", "abc", "aa", "aaa", "ca", "cab"].iter().map(|s| s.to_string()).collect();
        let vocab: HashMap<String, usize> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i)).collect();
        let merges = [("b", "c"), ("a", "a"), ("a", "b"), ("aa", "a"), ("ab", "c"), ("c", "a"), ("ca", "b"), ("x", "y"), ("a", "bc")];
        let mut b = bpe(false, false);
        b.ranks = Merges::new(merges.into_iter().enumerate(), &vocab);
        b.vocab = vocab;
        b.tokens = tokens;
        let mut seed = 0x2545F4914F6CDD1Du64;
        for _ in 0..2000 {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            let len = (seed % 24) as usize;
            let text: String = (0..len).map(|i| ['a', 'b', 'c', 'x', 'y', 'é'][((seed >> (i % 20 * 3)) % 6) as usize]).collect();
            let heap: Vec<String> = b.merge_ranked(&text).into_iter().map(|(r, _)| text[r].to_string()).collect();
            assert_eq!(heap, rescan(&b, &text), "{text:?}");
        }
    }

    #[test]
    fn gemma4_mode_is_unchanged() {
        // No prefix and no split: the ranks may merge across the double space.
        let b = bpe(false, false);
        assert_eq!(pieces(&b, "a  b"), ["a", "▁▁", "b"]);
    }
}
