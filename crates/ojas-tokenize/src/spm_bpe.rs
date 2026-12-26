//! A SentencePiece model file (`tokenizer.model`, a `ModelProto`) of the byte-pair kind,
//! which is what Gemma ships: pieces merge in the order of their scores inside each word,
//! user-defined symbols (`<start_of_turn>`) stay whole, and a character no piece covers
//! is spelled in `<0xXX>` byte pieces. The rules are those of SentencePiece's own BPE
//! model, so ids agree with it.

use crate::unigram::{fields, Field, Normalizer};
use std::collections::{BinaryHeap, HashMap};

const SPACE: char = '\u{2581}'; // ▁

const T_NORMAL: i64 = 1;
const T_UNKNOWN: i64 = 2;
const T_USER: i64 = 4;
const T_BYTE: i64 = 6;

pub struct SpmBpe {
    pieces: Vec<String>,
    score: Vec<f32>,
    /// Pieces that may come out of a merge (normal and user-defined).
    id_of: HashMap<String, u32>,
    user: Vec<String>,
    byte_ids: Option<Box<[u32; 256]>>,
    unk: u32,
    norm: Normalizer,
    /// A run of spaces stays one word (`allow_whitespace_only_pieces`).
    ws_runs: bool,
}

#[derive(PartialEq)]
struct Pair {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}
impl Eq for Pair {}
impl PartialOrd for Pair {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) }
}
impl Ord for Pair {
    // the best score first, the leftmost among equals
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.score.partial_cmp(&o.score).unwrap_or(std::cmp::Ordering::Equal).then(o.left.cmp(&self.left))
    }
}

impl SpmBpe {
    /// `None` unless the bytes are a SentencePiece model of the BPE kind.
    pub fn from_spm(model: &[u8]) -> Option<SpmBpe> {
        let (mut pieces, mut score, mut types) = (Vec::new(), Vec::new(), Vec::new());
        let (mut blob, mut prefix, mut squeeze) = (Vec::new(), true, true);
        let (mut kind, mut ws_runs, mut suffix) = (1u64, false, false);
        for (field, value) in fields(model)? {
            match (field, value) {
                (1, Field::Bytes(b)) => {
                    let (mut text, mut s, mut t) = (String::new(), 0.0f32, T_NORMAL);
                    for (field, value) in fields(b)? {
                        match (field, value) {
                            (1, Field::Bytes(b)) => text = String::from_utf8(b.to_vec()).ok()?,
                            (2, Field::Fixed32(v)) => s = f32::from_bits(v),
                            (3, Field::Varint(v)) => t = v as i64,
                            _ => {}
                        }
                    }
                    pieces.push(text);
                    score.push(s);
                    types.push(t);
                }
                (2, Field::Bytes(b)) => {
                    for (field, value) in fields(b)? {
                        match (field, value) {
                            (3, Field::Varint(v)) => kind = v,
                            (24, Field::Varint(v)) => suffix = v != 0,
                            (26, Field::Varint(v)) => ws_runs = v != 0,
                            _ => {}
                        }
                    }
                }
                (3, Field::Bytes(b)) => {
                    for (field, value) in fields(b)? {
                        match (field, value) {
                            (2, Field::Bytes(b)) => blob = b.to_vec(),
                            (3, Field::Varint(v)) => prefix = v != 0,
                            (4, Field::Varint(v)) => squeeze = v != 0,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        // 2 is BPE; a model that puts its spaces at the end of words is not Gemma's
        if pieces.is_empty() || kind != 2 || suffix {
            return None;
        }
        let unk = types.iter().position(|&t| t == T_UNKNOWN)? as u32;
        let mut id_of = HashMap::new();
        let mut user = Vec::new();
        let mut byte_ids = Box::new([unk; 256]);
        let mut spelled = false;
        for (i, p) in pieces.iter().enumerate() {
            match types[i] {
                T_NORMAL | T_USER => {
                    id_of.entry(p.clone()).or_insert(i as u32);
                    if types[i] == T_USER {
                        user.push(p.clone());
                    }
                }
                T_BYTE => {
                    let b = u8::from_str_radix(p.strip_prefix("<0x")?.strip_suffix('>')?, 16).ok()?;
                    byte_ids[b as usize] = i as u32;
                    spelled = true;
                }
                _ => {}
            }
        }
        user.sort_by_key(|p| std::cmp::Reverse(p.len()));
        Some(SpmBpe { pieces, score, id_of, user, byte_ids: spelled.then_some(byte_ids), unk, norm: Normalizer::new(&blob, prefix, squeeze), ws_runs })
    }

    pub fn len(&self) -> usize { self.pieces.len() }

    pub fn is_empty(&self) -> bool { self.pieces.is_empty() }

    /// Id of an exact piece of any kind.
    pub fn piece_id(&self, piece: &str) -> Option<u32> {
        self.pieces.iter().position(|p| p == piece).map(|i| i as u32)
    }

    /// Token ids of `text`, without special tokens added.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let norm = self.norm.normalize(text);
        let mut ids = Vec::new();
        for word in self.words(&norm) {
            self.encode_word(word, &mut ids);
        }
        ids
    }

    /// The text cut where a word starts: at each `▁`, unless the one before it was too and
    /// runs of them are pieces.
    fn words<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let (mut from, mut prev_space) = (0, false);
        for (i, c) in text.char_indices() {
            let space = c == SPACE;
            if space && i > from && !(self.ws_runs && prev_space) {
                out.push(&text[from..i]);
                from = i;
            }
            prev_space = space;
        }
        if from < text.len() {
            out.push(&text[from..]);
        }
        out
    }

    fn encode_word(&self, word: &str, ids: &mut Vec<u32>) {
        // the initial symbols: characters, and each user-defined symbol as one that never merges
        let mut sym: Vec<(usize, usize, bool)> = Vec::new();
        let mut at = 0;
        while at < word.len() {
            let rest = &word[at..];
            if let Some(u) = self.user.iter().find(|u| !u.is_empty() && rest.starts_with(u.as_str())) {
                sym.push((at, at + u.len(), true));
                at += u.len();
            } else {
                let n = rest.chars().next().map_or(1, char::len_utf8);
                sym.push((at, at + n, false));
                at += n;
            }
        }
        let n = sym.len();
        let (mut prev, mut next): (Vec<isize>, Vec<isize>) = ((0..n as isize).map(|i| i - 1).collect(), (0..n as isize).map(|i| if i + 1 < n as isize { i + 1 } else { -1 }).collect());
        let mut agenda = BinaryHeap::new();
        let offer = |agenda: &mut BinaryHeap<Pair>, sym: &[(usize, usize, bool)], l: isize, r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (sym[l as usize], sym[r as usize]);
            if a.2 || b.2 {
                return;
            }
            if let Some(&id) = self.id_of.get(&word[a.0..b.1]) {
                agenda.push(Pair { score: self.score[id as usize], left: l as usize, right: r as usize, size: b.1 - a.0 });
            }
        };
        for i in 0..n.saturating_sub(1) {
            offer(&mut agenda, &sym, i as isize, i as isize + 1);
        }
        while let Some(top) = agenda.pop() {
            let (l, r) = (top.left, top.right);
            // a symbol already merged away is empty; a changed one no longer has the size asked for
            if sym[l].0 == sym[l].1 || sym[r].0 == sym[r].1 || (sym[l].1 - sym[l].0) + (sym[r].1 - sym[r].0) != top.size {
                continue;
            }
            sym[l].1 = sym[r].1;
            sym[r].1 = sym[r].0;
            next[l] = next[r];
            if next[r] >= 0 {
                prev[next[r] as usize] = l as isize;
            }
            offer(&mut agenda, &sym, prev[l], l as isize);
            offer(&mut agenda, &sym, l as isize, next[l]);
        }
        let mut i = 0isize;
        while i >= 0 && (i as usize) < n {
            let (a, b, _) = sym[i as usize];
            if a != b {
                let piece = &word[a..b];
                match self.id_of.get(piece) {
                    Some(&id) => ids.push(id),
                    None => match &self.byte_ids {
                        Some(bytes) => ids.extend(piece.bytes().map(|x| bytes[x as usize])),
                        None => ids.push(self.unk),
                    },
                }
            }
            i = next[i as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SentencePiece's own ids for strings (`tools/gemma/reference.py`, `OJAS_GEMMA_REF`), and the
    /// model it trained: ours must agree on every one.
    #[test]
    fn ids_match_sentencepiece() {
        let Ok(dir) = std::env::var("OJAS_GEMMA_REF") else { return };
        let tok = SpmBpe::from_spm(&std::fs::read(format!("{dir}/gemma.spiece.model")).unwrap()).expect("a BPE model");
        let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/spm.json")).unwrap()).unwrap();
        let mut wrong = Vec::new();
        for c in cases.as_array().unwrap() {
            let text = c["text"].as_str().unwrap();
            let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let got = tok.encode(text);
            if got != want {
                wrong.push(format!("{text:?}: {got:?} != {want:?}"));
            }
        }
        assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), cases.as_array().unwrap().len(), wrong.join("\n"));
    }

    #[test]
    fn a_unigram_model_is_refused() {
        // trainer_spec { model_type: UNIGRAM (1) } and one piece
        let piece = [0x0a, 0x03, b'<', b'u', b'>', 0x18, 0x02];
        let mut m = vec![0x0a, piece.len() as u8];
        m.extend(piece);
        m.extend([0x12, 0x02, 0x18, 0x01]);
        assert!(SpmBpe::from_spm(&m).is_none());
    }
}
