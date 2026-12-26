//! SentencePiece unigram tokenizer over the GGUF-embedded vocabulary
//! (`tokenizer.ggml.model = "t5"`): what multilingual encoders ship.
//!
//! A text is normalized, then cut into the pieces whose scores sum highest (Viterbi),
//! which is what distinguishes it from [`crate::Sp`]'s pairwise merging: with unigram
//! log-probabilities the best whole segmentation is not the one greedy merges reach.
//!
//! Normalization is the file's own: `tokenizer.ggml.precompiled_charsmap` is the
//! tokenizer's compiled rule table (a double-array trie from source byte sequences to
//! replacements, NFKC and the whitespace rules included), so no Unicode tables live
//! here and every script normalizes exactly as it did in training.

use ojas_formats::gguf::{Gguf, Meta};

const SPACE: &str = "\u{2581}"; // ▁

// `tokenizer.ggml.token_type` values, which are SentencePiece's piece types; the first
// two match text.
const T_NORMAL: i64 = 1;
const T_USER: i64 = 4;
const T_UNKNOWN: i64 = 2;
const T_BYTE: i64 = 6;

/// A protobuf field's value, of the wire types a SentencePiece model uses.
pub(crate) enum Field<'a> {
    Varint(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
}

/// `(field number, value)` of a message; `None` when it is cut short.
pub(crate) fn fields(mut b: &[u8]) -> Option<Vec<(u64, Field<'_>)>> {
    fn varint(b: &mut &[u8]) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = b.split_first()?;
            *b = rest;
            v |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 { return Some(v); }
        }
        None
    }
    let mut out = Vec::new();
    while !b.is_empty() {
        let key = varint(&mut b)?;
        let value = match key & 7 {
            0 => Field::Varint(varint(&mut b)?),
            1 => { b = b.get(8..)?; continue }
            2 => {
                let n = usize::try_from(varint(&mut b)?).ok()?;
                let (head, rest) = (b.get(..n)?, b.get(n..)?);
                b = rest;
                Field::Bytes(head)
            }
            5 => {
                let head = b.first_chunk::<4>()?;
                b = &b[4..];
                Field::Fixed32(u32::from_le_bytes(*head))
            }
            _ => return None,
        };
        out.push((key >> 3, value));
    }
    Some(out)
}

/// What an unknown character costs below the least likely piece.
const UNK_PENALTY: f32 = 10.0;

/// The compiled normalization rules: longest-prefix replacement over a double-array
/// trie, then whitespace handling.
#[derive(Default)]
pub(crate) struct Normalizer {
    /// Double-array units; empty when the file carries no rules.
    trie: Vec<u32>,
    /// Replacement strings, each NUL-terminated, addressed by a trie value.
    replacements: Vec<u8>,
    /// Put a space before the text (`add_space_prefix`).
    prefix: bool,
    /// Drop leading and trailing spaces and collapse runs (`remove_extra_whitespaces`).
    squeeze: bool,
}

impl Normalizer {
    /// `blob` is `[u32 trie bytes][trie units][replacement strings]`, little-endian.
    pub(crate) fn new(blob: &[u8], prefix: bool, squeeze: bool) -> Normalizer {
        let split = blob.first_chunk::<4>().map(|n| u32::from_le_bytes(*n) as usize)
            .filter(|n| n % 4 == 0 && blob.len() >= 4 + n);
        let Some(n) = split else { return Normalizer { prefix, squeeze, ..Default::default() } };
        let trie = blob[4..4 + n].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        Normalizer { trie, replacements: blob[4 + n..].to_vec(), prefix, squeeze }
    }

    /// The longest rule matching a prefix of `input`: its replacement and the bytes
    /// it consumes.
    fn longest_rule(&self, input: &[u8]) -> Option<(&[u8], usize)> {
        let offset = |unit: u32| ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize;
        let mut node = offset(*self.trie.first()?);
        let mut found = None;
        for (i, &byte) in input.iter().enumerate() {
            node ^= byte as usize;
            let unit = *self.trie.get(node)?;
            if unit & 0x8000_00ff != byte as u32 { break; }
            node ^= offset(unit);
            if unit & (1 << 8) != 0 {
                let at = (*self.trie.get(node)? & 0x7fff_ffff) as usize;
                let rest = self.replacements.get(at..)?;
                let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                found = Some((&rest[..end], i + 1));
            }
        }
        found
    }

    /// `text` with the rules applied and every space written as `▁`.
    pub(crate) fn normalize(&self, text: &str) -> String {
        let mut input = text.as_bytes();
        let mut out: Vec<u8> = Vec::with_capacity(input.len() + 3);
        let mut started = false;
        let mut prev_space = self.squeeze;
        while !input.is_empty() {
            let (piece, used) = self.longest_rule(input).unwrap_or_else(|| {
                let n = std::str::from_utf8(input).ok().and_then(|s| s.chars().next()).map_or(1, char::len_utf8);
                (&input[..n], n)
            });
            input = &input[used..];
            let mut piece = piece;
            while prev_space && piece.first() == Some(&b' ') { piece = &piece[1..]; }
            if piece.is_empty() { continue; }
            if !started && self.prefix { out.extend_from_slice(SPACE.as_bytes()); }
            started = true;
            for &b in piece {
                if b == b' ' { out.extend_from_slice(SPACE.as_bytes()) } else { out.push(b) }
            }
            prev_space = self.squeeze && piece.last() == Some(&b' ');
        }
        if self.squeeze {
            while out.ends_with(SPACE.as_bytes()) { out.truncate(out.len() - SPACE.len()); }
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

pub struct Unigram {
    pieces: Vec<String>,
    score: Vec<f32>,
    /// Ids of the text-matchable pieces, ordered by their bytes: a prefix walk narrows
    /// a range of it one byte at a time.
    sorted: Vec<u32>,
    unk: u32,
    unk_score: f32,
    norm: Normalizer,
    /// Ids of the `<0xXX>` pieces, when an unknown character is spelled in bytes.
    byte_ids: Option<Box<[u32; 256]>>,
}

impl Unigram {
    /// `None` unless the file declares a unigram vocabulary with scores.
    pub fn from_gguf(g: &Gguf) -> Option<Unigram> {
        if !matches!(g.meta.get("tokenizer.ggml.model"), Some(Meta::Str(m)) if m == "t5") { return None; }
        let pieces = g.str_arr("tokenizer.ggml.tokens")?.clone();
        let score = g.f32_arr("tokenizer.ggml.scores")?.clone();
        if score.len() != pieces.len() { return None; }
        let types = g.int_arr("tokenizer.ggml.token_type");
        let blob: Vec<u8> = g.int_arr("tokenizer.ggml.precompiled_charsmap")
            .map(|v| v.iter().map(|&b| b as u8).collect()).unwrap_or_default();
        let norm = Normalizer::new(&blob, g.meta_bool("tokenizer.ggml.add_space_prefix") != Some(false),
            g.meta_bool("tokenizer.ggml.remove_extra_whitespaces") == Some(true));
        let unk = g.meta_u32("tokenizer.ggml.unknown_token_id").unwrap_or(0);
        Some(Unigram::new(pieces, score, |i| types.is_none_or(|t| matches!(t.get(i), Some(&(T_NORMAL | T_USER)))), unk, norm))
    }

    fn new(pieces: Vec<String>, score: Vec<f32>, matchable: impl Fn(usize) -> bool, unk: u32, norm: Normalizer) -> Unigram {
        let mut sorted: Vec<u32> = (0..pieces.len()).filter(|&i| matchable(i) && !pieces[i].is_empty()).map(|i| i as u32).collect();
        sorted.sort_by(|&a, &b| pieces[a as usize].as_bytes().cmp(pieces[b as usize].as_bytes()));
        // A piece listed twice matches as its first id.
        sorted.dedup_by(|b, a| pieces[*a as usize] == pieces[*b as usize]);
        let least = sorted.iter().map(|&i| score[i as usize]).fold(f32::INFINITY, f32::min);
        let unk_score = if least.is_finite() { least - UNK_PENALTY } else { -UNK_PENALTY };
        Unigram { pieces, score, sorted, unk, unk_score, norm, byte_ids: None }
    }

    /// A SentencePiece unigram model file (`spiece.model`, a `ModelProto`). `None` when
    /// the bytes are not one. Text is followed by no special token.
    pub fn from_spm(model: &[u8]) -> Option<Unigram> {
        // ModelProto: 1 = repeated piece {1 piece, 2 score, 3 type}, 3 = normalizer
        // {2 precompiled_charsmap, 3 add_dummy_prefix, 4 remove_extra_whitespaces}
        let (mut pieces, mut score, mut types) = (Vec::new(), Vec::new(), Vec::new());
        let (mut blob, mut prefix, mut squeeze) = (Vec::new(), true, true);
        for (field, value) in fields(model)? {
            match (field, value) {
                (1, Field::Bytes(b)) => {
                    let (mut text, mut s, mut kind) = (String::new(), 0.0f32, T_NORMAL);
                    for (field, value) in fields(b)? {
                        match (field, value) {
                            (1, Field::Bytes(b)) => text = String::from_utf8(b.to_vec()).ok()?,
                            (2, Field::Fixed32(v)) => s = f32::from_bits(v),
                            (3, Field::Varint(v)) => kind = v as i64,
                            _ => {}
                        }
                    }
                    pieces.push(text);
                    score.push(s);
                    types.push(kind);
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
        if pieces.is_empty() { return None; }
        let unk = types.iter().position(|&t| t == T_UNKNOWN)? as u32;
        // A user-defined symbol wins over any segmentation of its characters, as
        // SentencePiece scores it: its length times the best piece score, less 0.1.
        let best = score.iter().zip(&types).filter(|(_, &t)| t == T_NORMAL).map(|(&s, _)| s).fold(f32::NEG_INFINITY, f32::max);
        for i in 0..pieces.len() {
            if types[i] == T_USER { score[i] = pieces[i].len() as f32 * best.min(0.0) - 0.1; }
        }
        let mut byte_ids = Box::new([unk; 256]);
        let mut spelled = false;
        for (i, piece) in pieces.iter().enumerate() {
            if types[i] != T_BYTE { continue; }
            let byte = u8::from_str_radix(piece.strip_prefix("<0x")?.strip_suffix('>')?, 16).ok()?;
            byte_ids[byte as usize] = i as u32;
            spelled = true;
        }
        let norm = Normalizer::new(&blob, prefix, squeeze);
        let mut t = Unigram::new(pieces, score, |i| matches!(types[i], T_NORMAL | T_USER), unk, norm);
        t.byte_ids = spelled.then_some(byte_ids);
        Some(t)
    }

    /// Token ids of `text`, without special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let norm = self.norm.normalize(text);
        let bytes = norm.as_bytes();
        let n = bytes.len();
        // Best path ending at each byte: (score, start of its last piece, that piece's id).
        let mut best: Vec<Option<(f32, usize, u32)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, self.unk));
        for start in 0..n {
            let Some((here, ..)) = best[start] else { continue };
            let width = norm[start..].chars().next().map_or(1, char::len_utf8);
            let mut one_char = false;
            let mut offer = |end: usize, score: f32, id: u32| {
                if best[end].is_none_or(|(s, ..)| here + score > s) { best[end] = Some((here + score, start, id)); }
            };
            let (mut lo, mut hi) = (0usize, self.sorted.len());
            for (depth, &byte) in bytes[start..].iter().enumerate() {
                let at = |i: u32| self.pieces[i as usize].as_bytes().get(depth).copied();
                lo += self.sorted[lo..hi].partition_point(|&i| at(i) < Some(byte));
                hi = lo + self.sorted[lo..hi].partition_point(|&i| at(i) <= Some(byte));
                if lo == hi { break; }
                // The shortest piece of the range sorts first; it is the prefix itself
                // when it ends here.
                let id = self.sorted[lo];
                if self.pieces[id as usize].len() == depth + 1 {
                    offer(start + depth + 1, self.score[id as usize], id);
                    one_char |= depth + 1 == width;
                }
            }
            if !one_char { offer(start + width, self.unk_score, self.unk); }
        }
        let mut ids = Vec::new();
        let mut end = n;
        while end > 0 {
            let Some((_, start, id)) = best[end] else { break };
            match &self.byte_ids {
                // Built backwards, so a character's bytes go in last first.
                Some(bytes_of) if id == self.unk => ids.extend(bytes[start..end].iter().rev().map(|&b| bytes_of[b as usize])),
                // A run of unknown characters is one unknown token.
                _ if id == self.unk && ids.last() == Some(&self.unk) => {}
                _ => ids.push(id),
            }
            end = start;
        }
        ids.reverse();
        ids
    }

    pub fn len(&self) -> usize { self.pieces.len() }

    pub fn is_empty(&self) -> bool { self.pieces.is_empty() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(pieces: &[(&str, f32)], norm: Normalizer) -> Unigram {
        let (p, s): (Vec<String>, Vec<f32>) = pieces.iter().map(|(p, s)| (p.to_string(), *s)).unzip();
        // Id 0 is the unknown token and never matches text.
        Unigram::new(p, s, |i| i != 0, 0, norm)
    }

    fn plain() -> Normalizer { Normalizer { prefix: true, squeeze: true, ..Default::default() } }

    #[test]
    fn the_best_scoring_segmentation_wins_over_the_greedy_one() {
        // Greedy longest-match takes "▁ab" then "c"; the pieces "▁a" + "bc" score higher.
        let t = tok(&[("<unk>", 0.0), ("▁ab", -1.0), ("c", -9.0), ("▁a", -2.0), ("bc", -2.0), ("▁", -5.0), ("a", -5.0), ("b", -5.0)], plain());
        assert_eq!(t.encode("abc"), [3, 4]);
    }

    #[test]
    fn spaces_are_squeezed_and_a_prefix_added() {
        let t = tok(&[("<unk>", 0.0), ("▁a", -1.0), ("▁b", -1.0), ("▁", -3.0), ("a", -3.0), ("b", -3.0)], plain());
        assert_eq!(t.norm.normalize("  a   b  "), "▁a▁b");
        assert_eq!(t.encode("  a   b  "), [1, 2]);
        assert!(t.encode("").is_empty());
        assert!(t.encode("   ").is_empty());
        let kept = Normalizer { prefix: false, squeeze: false, ..Default::default() };
        assert_eq!(kept.normalize(" a  b "), "▁a▁▁b▁");
    }

    #[test]
    fn a_run_of_unknown_characters_is_one_unknown_token() {
        let t = tok(&[("<unk>", 0.0), ("▁a", -1.0), ("▁", -3.0), ("a", -3.0)], plain());
        assert_eq!(t.encode("a\u{4e00}\u{4e01}a"), [1, 0, 3]);
        assert_eq!(t.encode("\u{4e00} \u{4e00}"), [2, 0, 2, 0]);
    }

    /// A double-array trie holding the one rule "A" -> "a b", laid out by hand: the
    /// root's children start at unit 0 ^ offset, the leaf unit carries the value.
    fn one_rule() -> Normalizer {
        let (root_offset, child_offset) = (1u32, 3u32);
        let mut trie = vec![0u32; 256];
        trie[0] = root_offset << 10;
        // The child for byte 'A' sits at root_offset ^ 'A'; it has a leaf.
        let child = (root_offset ^ b'A' as u32) as usize;
        trie[child] = (child_offset << 10) | (1 << 8) | b'A' as u32;
        // Its leaf sits at child ^ child_offset and holds the replacement's position.
        trie[child ^ child_offset as usize] = 0x8000_0000 | 2;
        let mut blob = (trie.len() as u32 * 4).to_le_bytes().to_vec();
        blob.extend(trie.iter().flat_map(|u| u.to_le_bytes()));
        blob.extend_from_slice(b"x\0a b\0");
        Normalizer::new(&blob, true, true)
    }

    #[test]
    fn compiled_rules_replace_their_longest_match() {
        let n = one_rule();
        assert_eq!(n.longest_rule(b"Az"), Some((&b"a b"[..], 1)));
        assert_eq!(n.longest_rule(b"zA"), None);
        assert_eq!(n.normalize("AzA"), "▁a▁bza▁b");
        // A truncated table is no table.
        assert!(Normalizer::new(&[9, 0, 0, 0, 1], true, true).trie.is_empty());
    }

    /// A 250002-piece multilingual vocabulary against the ids its original tokenizer
    /// gives (`OJAS_UNIGRAM_GGUF` names a model file that carries it).
    #[test]
    #[ignore = "needs a model file"]
    fn mixed_script_text_matches_the_original_tokenizer() {
        let path = std::env::var("OJAS_UNIGRAM_GGUF").expect("set OJAS_UNIGRAM_GGUF");
        let t = Unigram::from_gguf(&Gguf::open(&path).expect("the model file")).expect("a unigram vocabulary");
        for (text, want) in EXPECTED {
            assert_eq!(&t.encode(text), want, "{text:?}");
        }
    }

    /// Texts and the ids the original tokenizer gives them, special tokens left out.
    const EXPECTED: &[(&str, &[u32])] = &[
        ("What is the capital of France?", &[4865, 83, 70, 10323, 111, 9942, 32]),
        ("  Paris is the capital   and most populous city of France.  ", &[7270, 83, 70, 10323, 136, 2684, 132573, 223, 26349, 111, 9942, 5]),
        ("भारत की राजधानी नई दिल्ली है।", &[3946, 471, 48886, 30124, 14420, 460, 125]),
        ("ગુજરાતની રાજધાની ગાંધીનગર છે.", &[23786, 1167, 59362, 48156, 1167, 218440, 666, 5]),
        ("Mixed: दिल्ली, અમદાવાદ, 東京 and Zürich — naïve café №5 ①②", &[37286, 297, 12, 14420, 4, 69499, 4, 6, 22888, 136, 149172, 292, 24, 9392, 272, 26216, 438, 758, 427]),
        ("क़िला ज़रूर फ़ोन ड़ ढ़", &[6, 58047, 96701, 151987, 235440, 6, 12372, 6, 49749]),
        ("tabs\tand\nnewlines\r\nhere", &[20928, 7, 136, 3525, 59801, 3688]),
        ("ＦＵＬＬｗｉｄｔｈ ㌔ ﬁ ½", &[167765, 146984, 6, 189402, 809, 78660]),
        ("emoji 😀 and unknown 𐍈 glyphs", &[28, 121505, 21119, 136, 51, 69723, 19, 6, 3, 100483, 11727, 7]),
        // Two compatibility jamo compose under one rule here, as in the SentencePiece
        // library; a tokenizer that applies the rules one grapheme at a time keeps them apart.
        ("e\u{301} vs é; ㄱㅏ 한국어 العربية עברית", &[393, 20209, 393, 74, 6081, 193751, 15073, 177034]),
        ("supercalifragilisticexpialidocious antidisestablishmentarianism", &[1601, 52777, 6000, 8726, 48242, 83613, 15403, 3911, 60744, 2874, 71, 40590, 7121, 7088, 19, 92812, 8780]),
        ("price: $1,234.56 (approx.) 10% off!!!", &[27167, 12, 38629, 4, 3742, 104867, 910, 15, 2631, 64101, 5, 16, 10662, 5773, 1564]),
    ];
}
