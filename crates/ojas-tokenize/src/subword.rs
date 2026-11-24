//! A subword model read whole from GGUF metadata: its pieces and scores, how it
//! segments (best-scoring path, or merging the best-scoring neighbours), and
//! its own text normalisation as the compiled character map it was trained with.
//!
//! [`Sp`](crate::Sp) reads a language model's vocabulary, where a piece's index
//! is its token id. Here the pieces are only pieces: a translation model keeps
//! separate dictionaries, so [`Subword::encode`] returns text and the caller
//! looks each piece up.

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::gguf::{Gguf, Meta};
use std::collections::{BinaryHeap, HashMap};

/// The piece type of ordinary text; every other type never matches text.
const NORMAL: i64 = 1;
/// How far below the worst piece an unknown character scores.
const UNKNOWN_PENALTY: f32 = 10.0;
const SPACE: &str = "\u{2581}";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// The segmentation with the highest summed score.
    Unigram,
    /// Characters, merged pairwise by the score of the merged piece.
    Bpe,
}

/// The normalisation table: a double-array trie from byte strings to offsets
/// into `replacements`, where each replacement ends at a zero byte.
struct Charsmap {
    trie: Vec<u32>,
    replacements: Vec<u8>,
}

impl Charsmap {
    fn parse(blob: &[u8]) -> Result<Charsmap> {
        let size = blob.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).context("an empty character map")?;
        ensure!(size % 4 == 0 && blob.len() >= 4 + size, "the character map's trie is cut short");
        let trie = blob[4..4 + size].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Charsmap { trie, replacements: blob[4 + size..].to_vec() })
    }

    /// The longest prefix of `input` the table rewrites: its replacement and its length.
    fn longest(&self, input: &[u8]) -> Option<(&[u8], usize)> {
        let offset = |unit: u32| ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize;
        let mut node = offset(*self.trie.first()?);
        let mut best = None;
        for (i, &byte) in input.iter().enumerate() {
            node ^= byte as usize;
            let Some(&unit) = self.trie.get(node) else { break };
            if unit & (1 << 31 | 0xFF) != byte as u32 { break; }
            node ^= offset(unit);
            if unit >> 8 & 1 == 1 {
                let Some(&leaf) = self.trie.get(node) else { break };
                best = Some(((leaf & 0x7FFF_FFFF) as usize, i + 1));
            }
        }
        let (at, length) = best?;
        let tail = self.replacements.get(at..)?;
        let end = tail.iter().position(|b| *b == 0).unwrap_or(tail.len());
        Some((&tail[..end], length))
    }
}

pub struct Subword {
    kind: Kind,
    /// Scores of the pieces that match text.
    scores: HashMap<String, f32>,
    /// The longest piece, in characters.
    longest: usize,
    unknown_score: f32,
    charsmap: Option<Charsmap>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

/// One piece of an encoding: its text, and whether the model knows it.
type Piece = (String, bool);

impl Subword {
    /// Read the model stored under `prefix` (`<prefix>.pieces`, `.scores`, ...).
    pub fn from_gguf(g: &Gguf, prefix: &str) -> Result<Subword> {
        let key = |k: &str| format!("{prefix}.{k}");
        let kind = match g.meta.get(&key("model")) {
            Some(Meta::Str(s)) if s == "unigram" => Kind::Unigram,
            Some(Meta::Str(s)) if s == "bpe" => Kind::Bpe,
            other => bail!("{} is {other:?}; unigram and bpe subword models are built", key("model")),
        };
        let pieces = g.str_arr(&key("pieces")).with_context(|| format!("the file has no {}", key("pieces")))?;
        let scores = g.f32_arr(&key("scores")).with_context(|| format!("the file has no {}", key("scores")))?;
        let types = g.int_arr(&key("types")).with_context(|| format!("the file has no {}", key("types")))?;
        ensure!(pieces.len() == scores.len() && pieces.len() == types.len(), "{prefix}: pieces, scores and types differ in length");
        let charsmap = match g.int_arr(&key("charsmap")) {
            Some(bytes) => Some(Charsmap::parse(&bytes.iter().map(|b| *b as u8).collect::<Vec<u8>>())?),
            None => None,
        };
        let flag = |k: &str| g.meta_bool(&key(k)).unwrap_or(true);
        Ok(Subword::new(kind, pieces.iter().zip(scores).zip(types).filter(|(_, t)| **t == NORMAL).map(|((p, s), _)| (p.clone(), *s)),
            charsmap, [flag("add_dummy_prefix"), flag("remove_extra_whitespaces"), flag("escape_whitespaces")]))
    }

    fn new(kind: Kind, pieces: impl Iterator<Item = (String, f32)>, charsmap: Option<Charsmap>, flags: [bool; 3]) -> Subword {
        let scores: HashMap<String, f32> = pieces.collect();
        let lowest = scores.values().cloned().fold(f32::INFINITY, f32::min);
        Subword {
            kind,
            longest: scores.keys().map(|p| p.chars().count()).max().unwrap_or(1),
            unknown_score: if lowest.is_finite() { lowest - UNKNOWN_PENALTY } else { -UNKNOWN_PENALTY },
            scores, charsmap,
            add_dummy_prefix: flags[0], remove_extra_whitespaces: flags[1], escape_whitespaces: flags[2],
        }
    }

    /// The model's normalisation of the next characters of `input`: what they become and how many bytes they were.
    fn normalize_prefix<'a>(&'a self, input: &'a str) -> (&'a [u8], usize) {
        if let Some(hit) = self.charsmap.as_ref().and_then(|c| c.longest(input.as_bytes())) { return hit; }
        let length = input.chars().next().map_or(0, char::len_utf8);
        (&input.as_bytes()[..length], length)
    }

    /// The text as the model segments it: characters rewritten by its table,
    /// spaces collapsed and written as the space mark, one mark in front.
    pub fn normalize(&self, text: &str) -> String {
        let mut input = text;
        if self.remove_extra_whitespaces {
            while !input.is_empty() {
                let (piece, length) = self.normalize_prefix(input);
                if piece != b" " { break; }
                input = &input[length..];
            }
        }
        if input.is_empty() { return String::new(); }
        let space: &[u8] = if self.escape_whitespaces { SPACE.as_bytes() } else { b" " };
        let mut out: Vec<u8> = Vec::with_capacity(input.len() + 3);
        if self.add_dummy_prefix { out.extend_from_slice(space); }
        let mut after_space = self.remove_extra_whitespaces;
        while !input.is_empty() {
            let (mut piece, length) = self.normalize_prefix(input);
            while after_space && piece.first() == Some(&b' ') { piece = &piece[1..]; }
            if !piece.is_empty() {
                for &b in piece {
                    if b == b' ' { out.extend_from_slice(space); } else { out.push(b); }
                }
                after_space = self.remove_extra_whitespaces && piece.last() == Some(&b' ');
            }
            input = &input[length..];
        }
        if self.remove_extra_whitespaces {
            while out.ends_with(space) { out.truncate(out.len() - space.len()); }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// The pieces of `text`. A run of characters the model does not know comes
    /// back as one piece no dictionary holds.
    pub fn encode(&self, text: &str) -> Vec<String> {
        let normalized = self.normalize(text);
        let pieces = match self.kind {
            Kind::Unigram => self.best_path(&normalized),
            Kind::Bpe => self.merge(&normalized),
        };
        let mut out: Vec<String> = Vec::with_capacity(pieces.len());
        let mut unknown_before = false;
        for (piece, known) in pieces {
            match out.last_mut() {
                Some(last) if unknown_before && !known => last.push_str(&piece),
                _ => out.push(piece),
            }
            unknown_before = !known;
        }
        out
    }

    /// Unigram: the path of pieces with the highest summed score; among equals, the one found first.
    fn best_path(&self, text: &str) -> Vec<Piece> {
        let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
        let n = bounds.len() - 1;
        // Per end position: the best score of a path ending there, where its last piece starts, and whether that piece is known.
        let mut best: Vec<Option<(f32, usize, bool)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, true));
        for start in 0..n {
            let Some((so_far, _, _)) = best[start] else { continue };
            let offer = |end: usize, score: f32, known: bool, best: &mut Vec<Option<(f32, usize, bool)>>| {
                if best[end].is_none_or(|(s, _, _)| so_far + score > s) { best[end] = Some((so_far + score, start, known)); }
            };
            let mut single = false;
            for end in start + 1..=(start + self.longest).min(n) {
                if let Some(score) = self.scores.get(&text[bounds[start]..bounds[end]]) {
                    offer(end, *score, true, &mut best);
                    single |= end == start + 1;
                }
            }
            if !single { offer(start + 1, self.unknown_score, false, &mut best); }
        }
        let mut pieces = Vec::new();
        let mut end = n;
        while end > 0 {
            let (_, start, known) = best[end].expect("every position is reached by a single character");
            pieces.push((text[bounds[start]..bounds[end]].to_string(), known));
            end = start;
        }
        pieces.reverse();
        pieces
    }

    /// BPE: start from characters and keep merging the neighbours whose union is the
    /// best-scoring piece, the leftmost among equals.
    fn merge(&self, text: &str) -> Vec<Piece> {
        /// A candidate merge, ordered so the heap gives the best: higher score, then further left.
        struct Pair { score: f32, left: usize, right: usize, bytes: usize }
        impl PartialEq for Pair { fn eq(&self, o: &Self) -> bool { self.cmp(o).is_eq() } }
        impl Eq for Pair {}
        impl PartialOrd for Pair { fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
        impl Ord for Pair {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering { self.score.total_cmp(&o.score).then(o.left.cmp(&self.left)) }
        }
        // Symbols as byte spans of `text`; an emptied span has been merged into its left neighbour.
        let mut span: Vec<(usize, usize)> = text.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
        let n = span.len();
        let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut next: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
        let mut agenda = BinaryHeap::new();
        let offer = |left: Option<usize>, right: Option<usize>, span: &[(usize, usize)], agenda: &mut BinaryHeap<Pair>| {
            let (Some(left), Some(right)) = (left, right) else { return };
            if let Some(score) = self.scores.get(&text[span[left].0..span[right].1]) {
                agenda.push(Pair { score: *score, left, right, bytes: span[right].1 - span[left].0 });
            }
        };
        for i in 1..n { offer(Some(i - 1), Some(i), &span, &mut agenda); }
        while let Some(Pair { left, right, bytes, .. }) = agenda.pop() {
            let (l, r) = (span[left], span[right]);
            // A pair whose sides have since merged elsewhere is stale.
            if l.0 == l.1 || r.0 == r.1 || r.1 - l.0 != bytes { continue; }
            span[left].1 = r.1;
            span[right] = (r.1, r.1);
            next[left] = next[right];
            if let Some(after) = next[right] { prev[after] = Some(left); }
            offer(prev[left], Some(left), &span, &mut agenda);
            offer(Some(left), next[left], &span, &mut agenda);
        }
        span.into_iter().filter(|(a, b)| a != b).map(|(a, b)| (text[a..b].to_string(), self.scores.contains_key(&text[a..b]))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(kind: Kind, pieces: &[(&str, f32)]) -> Subword {
        Subword::new(kind, pieces.iter().map(|(p, s)| (p.to_string(), *s)), None, [true, true, true])
    }

    #[test]
    fn spaces_collapse_into_marks_with_one_in_front() {
        let m = model(Kind::Unigram, &[]);
        assert_eq!(m.normalize("  two   words "), "▁two▁words");
        assert_eq!(m.normalize("   "), "");
        let raw = Subword::new(Kind::Unigram, std::iter::empty(), None, [false, false, false]);
        assert_eq!(raw.normalize(" a  b "), " a  b ");
    }

    #[test]
    fn the_best_path_beats_the_longest_match() {
        // "▁ab" then "c" scores -1 + -8; "▁a" then "bc" scores -2 + -2.
        let m = model(Kind::Unigram, &[("▁ab", -1.0), ("▁a", -2.0), ("bc", -2.0), ("c", -8.0), ("▁", -3.0), ("a", -5.0), ("b", -5.0)]);
        assert_eq!(m.encode("abc"), vec!["▁a", "bc"]);
        assert_eq!(m.encode("ab"), vec!["▁ab"]);
    }

    #[test]
    fn neighbours_merge_by_score_and_leftmost_first() {
        // "ab" outranks "bc", so "abc" ends as ab + c even though "bc" exists.
        let m = model(Kind::Bpe, &[("▁", 0.0), ("a", 0.0), ("b", 0.0), ("c", 0.0), ("ab", -1.0), ("bc", -2.0), ("▁ab", -3.0), ("aa", -1.0)]);
        assert_eq!(m.encode("abc"), vec!["▁ab", "c"]);
        // Equal scores: the left pair of "aaa" merges first.
        assert_eq!(m.encode("aaa"), vec!["▁", "aa", "a"]);
    }

    #[test]
    fn unknown_characters_come_back_as_one_piece() {
        for kind in [Kind::Unigram, Kind::Bpe] {
            let m = model(kind, &[("▁", -1.0), ("a", -1.0), ("▁a", -1.5)]);
            assert_eq!(m.encode("a ☃☃ a"), vec!["▁a", "▁", "☃☃", "▁a"], "{kind:?}");
        }
    }

    #[test]
    fn the_character_map_rewrites_the_longest_prefix() {
        // A trie holding "a" -> "x" and "ab" -> "yz": root, then 'a' (a leaf, with a child 'b').
        // Built by hand in the double-array layout: unit = offset << 10 | leaf flag << 8 | label.
        let unit = |offset: u32, leaf: bool, label: u32| offset << 10 | (leaf as u32) << 8 | label;
        let mut trie = vec![0u32; 512];
        trie[0] = unit(0, false, 0);
        let a = b'a' as usize;
        trie[a] = unit(256 ^ a as u32, true, b'a' as u32);
        trie[256] = 0;
        trie[256 ^ b'b' as usize] = unit(300 ^ (256 ^ b'b' as u32), true, b'b' as u32);
        trie[300] = 2;
        let map = Charsmap { trie, replacements: b"x\0yz\0".to_vec() };
        assert_eq!(map.longest(b"abc"), Some((&b"yz"[..], 2)));
        assert_eq!(map.longest(b"ac"), Some((&b"x"[..], 1)));
        assert_eq!(map.longest(b"c"), None);
        let m = Subword::new(Kind::Unigram, std::iter::empty(), Some(map), [false, false, false]);
        assert_eq!(m.normalize("abac"), "yzxc");
    }
}
