//! English text to the phoneme string Kokoro reads (American voices), from a pronunciation
//! lexicon file.
//!
//! The lexicon is not part of the source: `scripts/tts/make_lexicon.py` writes `lexicon.tsv`
//! (`word<TAB>phonemes<TAB>G|S`, a curated list then a larger automatic one) next to the
//! model, from the data the model's authors publish (see `docs/TTS_KOKORO.md` for the licence).
//!
//! What is here: tokenising, number words, the lexicon lookup with capitalisation stress, the
//! plural / past / progressive endings, "the" / "to" before vowels, the stress rules, and
//! the phoneme spelling for names that are in no list (letter by letter). What is not: the
//! reference chooses between readings of a heteronym with a part-of-speech tagger and falls
//! back to a system pronunciation engine for words missing from the lists. Here the first
//! reading is taken and a missing word is spelled out, so such words differ from the reference.

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

const PRIMARY: char = 'ˈ';
const SECONDARY: char = 'ˌ';
const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
const CONSONANTS: &str = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
const US_TAUS: &str = "AIOWYiuæɑəɛɪɹʊʌ";
/// marks kept in the phoneme string
const PUNCTS: &str = ";:,.!?—…\"“”";
const NON_QUOTE: &str = ";:,.!?—…";

pub struct G2p {
    gold: HashMap<String, String>,
    silver: HashMap<String, String>,
}

/// A word with the stress marks moved in front of their vowels.
fn restress(ps: &str) -> String {
    let cs: Vec<char> = ps.chars().collect();
    let mut keyed: Vec<(f32, char)> = cs.iter().enumerate().map(|(i, &c)| (i as f32, c)).collect();
    for (i, &c) in cs.iter().enumerate() {
        if c == PRIMARY || c == SECONDARY {
            if let Some(j) = (i..cs.len()).find(|&j| VOWELS.contains(cs[j])) {
                keyed[i].0 = j as f32 - 0.5;
            }
        }
    }
    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    keyed.into_iter().map(|(_, c)| c).collect()
}

fn has_stress(ps: &str) -> bool {
    ps.contains(PRIMARY) || ps.contains(SECONDARY)
}

fn has_vowel(ps: &str) -> bool {
    ps.chars().any(|c| VOWELS.contains(c))
}

/// The reference's `apply_stress`: `None` leaves the word alone, below -1 removes the stress,
/// -1 demotes the primary stress, 0 / 0.5 / 1 / 2 add a secondary or primary one when there is none.
pub fn apply_stress(ps: &str, stress: Option<f32>) -> String {
    let Some(s) = stress else { return ps.to_string() };
    if s < -1.0 {
        ps.replace([PRIMARY, SECONDARY], "")
    } else if s == -1.0 || ((s == 0.0 || s == -0.5) && ps.contains(PRIMARY)) {
        ps.replace(SECONDARY, "").replace(PRIMARY, &SECONDARY.to_string())
    } else if (s == 0.0 || s == 0.5 || s == 1.0) && !has_stress(ps) {
        if !has_vowel(ps) {
            ps.to_string()
        } else {
            restress(&format!("{SECONDARY}{ps}"))
        }
    } else if s >= 1.0 && !ps.contains(PRIMARY) && ps.contains(SECONDARY) {
        ps.replace(SECONDARY, &PRIMARY.to_string())
    } else if s > 1.0 && !has_stress(ps) {
        if !has_vowel(ps) {
            ps.to_string()
        } else {
            restress(&format!("{PRIMARY}{ps}"))
        }
    } else {
        ps.to_string()
    }
}

fn capitalize(w: &str) -> String {
    let mut c = w.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
        None => String::new(),
    }
}

fn grow(d: HashMap<String, String>) -> HashMap<String, String> {
    let mut e = HashMap::new();
    for (k, v) in &d {
        if k.chars().count() < 2 {
            continue;
        }
        if *k == k.to_lowercase() {
            if *k != capitalize(k) {
                e.insert(capitalize(k), v.clone());
            }
        } else if *k == capitalize(&k.to_lowercase()) {
            e.insert(k.to_lowercase(), v.clone());
        }
    }
    e.extend(d);
    e
}

/// The first vowel or consonant of a word's phonemes decides what the word before it sees:
/// `Some(true)` a vowel, `Some(false)` a consonant, `None` a pause mark or nothing.
fn next_vowel(ps: &str, before: Option<bool>) -> Option<bool> {
    for c in ps.chars() {
        if NON_QUOTE.contains(c) {
            return None;
        }
        if VOWELS.contains(c) {
            return Some(true);
        }
        if CONSONANTS.contains(c) {
            return Some(false);
        }
    }
    before
}

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

/// English words for a whole number (no "and").
pub fn cardinal(n: u64) -> Vec<String> {
    let mut out = vec![];
    let scales = [(1_000_000_000_000u64, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")];
    let mut n = n;
    if n == 0 {
        return vec!["zero".into()];
    }
    for (v, name) in scales {
        if n >= v {
            out.extend(cardinal(n / v));
            out.push(name.into());
            n %= v;
        }
    }
    if n >= 100 {
        out.push(ONES[(n / 100) as usize].into());
        out.push("hundred".into());
        n %= 100;
    }
    if n >= 20 {
        out.push(TENS[(n / 10) as usize].into());
        n %= 10;
        if n > 0 {
            out.push(ONES[n as usize].into());
        }
    } else if n > 0 {
        out.push(ONES[n as usize].into());
    }
    out
}

fn ordinal(n: u64) -> Vec<String> {
    let mut w = cardinal(n);
    let last = w.pop().unwrap_or_default();
    let o = match last.as_str() {
        "one" => "first".to_string(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        l if l.ends_with('y') => format!("{}ieth", &l[..l.len() - 1]),
        l => format!("{l}th"),
    };
    w.push(o);
    w
}

fn year(n: u64) -> Vec<String> {
    if (2000..2010).contains(&n) || !(1100..2100).contains(&n) {
        return cardinal(n);
    }
    let (h, l) = (n / 100, n % 100);
    let mut w = cardinal(h);
    match l {
        0 => w.push("hundred".into()),
        1..=9 => {
            w.push("oh".into());
            w.extend(cardinal(l));
        }
        _ => w.extend(cardinal(l)),
    }
    w
}

impl G2p {
    pub fn load(path: &Path) -> Result<G2p> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let (mut gold, mut silver) = (HashMap::new(), HashMap::new());
        for l in text.lines() {
            let mut f = l.split('\t');
            let (Some(w), Some(p), Some(k)) = (f.next(), f.next(), f.next()) else { continue };
            match k {
                "G" => gold.insert(w.to_string(), p.to_string()),
                _ => silver.insert(w.to_string(), p.to_string()),
            };
        }
        Ok(G2p { gold: grow(gold), silver: grow(silver) })
    }

    fn is_known(&self, w: &str) -> bool {
        if self.gold.contains_key(w) || self.silver.contains_key(w) || matches!(w, "%" | "&" | "+" | "@") {
            return true;
        }
        let cs: Vec<char> = w.chars().collect();
        if cs.is_empty() || !cs.iter().all(|c| c.is_ascii_alphabetic() || *c == '\'' || *c == '-') || !w.chars().all(char::is_alphabetic) {
            return false;
        }
        if cs.len() == 1 {
            return true;
        }
        if w == w.to_uppercase() && self.gold.contains_key(&w.to_lowercase()) {
            return true;
        }
        let rest: String = cs[1..].iter().collect();
        rest == rest.to_uppercase()
    }

    fn lookup(&self, word: &str, stress: Option<f32>) -> Option<String> {
        let mut w = word.to_string();
        if w == w.to_uppercase() && !self.gold.contains_key(&w) {
            w = w.to_lowercase();
        }
        let ps = self.gold.get(&w).or_else(|| self.silver.get(&w)).cloned();
        match ps {
            Some(p) => Some(apply_stress(&p, stress)),
            None => self.spell(&w),
        }
    }

    /// A name with no entry: its letters' names, the last primary stress.
    fn spell(&self, w: &str) -> Option<String> {
        let ps: Option<Vec<&String>> = w.chars().filter(|c| c.is_alphabetic()).map(|c| self.gold.get(&c.to_uppercase().to_string())).collect();
        let ps: String = ps?.into_iter().cloned().collect();
        if ps.is_empty() {
            return None;
        }
        let ps = apply_stress(&ps, Some(0.0));
        let at = ps.char_indices().rev().find(|&(_, c)| c == SECONDARY).map(|(i, _)| i);
        Some(match at {
            Some(i) => format!("{}{}{}", &ps[..i], PRIMARY, &ps[i + SECONDARY.len_utf8()..]),
            None => ps,
        })
    }

    fn s_ending(stem: &str) -> Option<String> {
        let l = stem.chars().last()?;
        Some(if "ptkfθ".contains(l) {
            format!("{stem}s")
        } else if "szʃʒʧʤ".contains(l) {
            format!("{stem}ᵻz")
        } else {
            format!("{stem}z")
        })
    }

    fn ed_ending(stem: &str) -> Option<String> {
        let cs: Vec<char> = stem.chars().collect();
        let l = *cs.last()?;
        Some(if "pkfθʃsʧ".contains(l) {
            format!("{stem}t")
        } else if l == 'd' {
            format!("{stem}ᵻd")
        } else if l != 't' {
            format!("{stem}d")
        } else if cs.len() < 2 {
            format!("{stem}ɪd")
        } else if US_TAUS.contains(cs[cs.len() - 2]) {
            let head: String = cs[..cs.len() - 1].iter().collect();
            format!("{head}ɾᵻd")
        } else {
            format!("{stem}ᵻd")
        })
    }

    fn ing_ending(stem: &str) -> Option<String> {
        let cs: Vec<char> = stem.chars().collect();
        if cs.is_empty() {
            return None;
        }
        if cs.len() > 1 && cs[cs.len() - 1] == 't' && US_TAUS.contains(cs[cs.len() - 2]) {
            let head: String = cs[..cs.len() - 1].iter().collect();
            return Some(format!("{head}ɾɪŋ"));
        }
        Some(format!("{stem}ɪŋ"))
    }

    fn stem_s(&self, w: &str, stress: Option<f32>) -> Option<String> {
        let n = w.chars().count();
        if n < 3 || !w.ends_with('s') {
            return None;
        }
        let cut = |k: usize| &w[..w.len() - k];
        let stem = if !w.ends_with("ss") && self.is_known(cut(1)) {
            cut(1).to_string()
        } else if (w.ends_with("'s") || (n > 4 && w.ends_with("es") && !w.ends_with("ies"))) && self.is_known(cut(2)) {
            cut(2).to_string()
        } else if n > 4 && w.ends_with("ies") && self.is_known(&format!("{}y", cut(3))) {
            format!("{}y", cut(3))
        } else {
            return None;
        };
        Self::s_ending(&self.lookup(&stem, stress)?)
    }

    fn stem_ed(&self, w: &str, stress: Option<f32>) -> Option<String> {
        let n = w.chars().count();
        if n < 4 || !w.ends_with('d') {
            return None;
        }
        let cut = |k: usize| &w[..w.len() - k];
        let stem = if !w.ends_with("dd") && self.is_known(cut(1)) {
            cut(1)
        } else if n > 4 && w.ends_with("ed") && !w.ends_with("eed") && self.is_known(cut(2)) {
            cut(2)
        } else {
            return None;
        };
        Self::ed_ending(&self.lookup(stem, stress)?)
    }

    fn stem_ing(&self, w: &str, stress: Option<f32>) -> Option<String> {
        let n = w.chars().count();
        if n < 5 || !w.ends_with("ing") {
            return None;
        }
        let cut = &w[..w.len() - 3];
        let cs: Vec<char> = w.chars().collect();
        let doubled = n > 5 && (w.ends_with("cking") || (cs[n - 4] == cs[n - 5] && "bcdgklmnprstvxz".contains(cs[n - 4])));
        let stem = if n > 5 && self.is_known(cut) {
            cut.to_string()
        } else if self.is_known(&format!("{cut}e")) {
            format!("{cut}e")
        } else if doubled && self.is_known(&w[..w.len() - 4]) {
            w[..w.len() - 4].to_string()
        } else {
            return None;
        };
        Self::ing_ending(&self.lookup(&stem, stress)?)
    }

    /// One word (letters, apostrophes) to phonemes; `vowel` is what follows it.
    fn word(&self, word: &str, vowel: Option<bool>, followed_by_pause: bool) -> Option<String> {
        let word = word.replace(['‘', '’'], "'");
        let stress = if word == word.to_lowercase() { None } else { Some(if word == word.to_uppercase() { 2.0 } else { 0.5 }) };
        match word.as_str() {
            "a" | "A" => return Some(if word == "a" { "ɐ".into() } else { "ˈA".into() }),
            "an" | "An" => return Some("ɐn".into()),
            "I" => return Some(format!("{SECONDARY}I")),
            "the" | "The" => return Some(if vowel == Some(true) { "ði".into() } else { "ðə".into() }),
            "to" | "To" => {
                return Some(match vowel {
                    None => self.gold.get("to")?.clone(),
                    Some(false) => "tə".into(),
                    Some(true) => "tʊ".into(),
                })
            }
            "in" | "In" => return Some(format!("{}ɪn", if followed_by_pause { PRIMARY.to_string() } else { String::new() })),
            "%" => return self.lookup("percent", None),
            "&" => return self.lookup("and", None),
            "+" => return self.lookup("plus", None),
            "@" => return self.lookup("at", None),
            _ => {}
        }
        let wl = word.to_lowercase();
        let mut word = word;
        let alpha = word.replace('\'', "");
        if word.chars().count() > 1
            && !alpha.is_empty()
            && alpha.chars().all(char::is_alphabetic)
            && word != word.to_lowercase()
            && !self.gold.contains_key(&word)
            && !self.silver.contains_key(&word)
            && (word == word.to_uppercase() || word[word.chars().next()?.len_utf8()..] == word[word.chars().next()?.len_utf8()..].to_lowercase())
            && (self.gold.contains_key(&wl) || self.silver.contains_key(&wl) || [self.stem_s(&wl, stress), self.stem_ed(&wl, stress), self.stem_ing(&wl, stress)].iter().any(Option::is_some))
        {
            word = wl;
        }
        if self.is_known(&word) {
            return self.lookup(&word, stress);
        }
        if word.ends_with("s'") && self.is_known(&format!("{}'s", &word[..word.len() - 2])) {
            return self.lookup(&format!("{}'s", &word[..word.len() - 2]), stress);
        }
        if word.ends_with('\'') && self.is_known(&word[..word.len() - 1]) {
            return self.lookup(&word[..word.len() - 1], stress);
        }
        self.stem_s(&word, stress)
            .or_else(|| self.stem_ed(&word, stress))
            .or_else(|| self.stem_ing(&word, Some(stress.unwrap_or(0.5))))
            .or_else(|| self.spell(&word))
    }

    fn number(&self, text: &str) -> Option<String> {
        let (body, suffix) = match text.find(|c: char| c.is_ascii_alphabetic() || c == '\'') {
            Some(i) => (&text[..i], &text[i..]),
            None => (text, ""),
        };
        let clean = body.replace(',', "");
        let words: Vec<String> = if let Some((a, b)) = clean.split_once('.') {
            let mut w = if a.is_empty() { vec![] } else { cardinal(a.parse().ok()?) };
            w.push("point".into());
            for d in b.chars() {
                w.extend(cardinal(u64::from(d.to_digit(10)?)));
            }
            w
        } else {
            let n: u64 = clean.parse().ok()?;
            if matches!(suffix, "st" | "nd" | "rd" | "th") {
                ordinal(n)
            } else if clean.len() == 4 && !body.contains(',') {
                year(n)
            } else {
                cardinal(n)
            }
        };
        let ps: Vec<String> = words.iter().filter_map(|w| self.lookup(w, if w == "point" { Some(-2.0) } else { None })).collect();
        let ps = ps.join(" ");
        Some(match suffix {
            "s" | "'s" => Self::s_ending(&ps)?,
            "ed" | "'d" => Self::ed_ending(&ps)?,
            "ing" => Self::ing_ending(&ps)?,
            _ => ps,
        })
    }

    /// Text to phonemes.
    pub fn phonemes(&self, text: &str) -> String {
        let toks = tokenize(text);
        let mut out: Vec<(String, bool)> = vec![];
        let mut vowel: Option<bool> = None;
        for idx in (0..toks.len()).rev() {
            let (t, is_word, space) = &toks[idx];
            let ps = if *is_word {
                let pause_next = toks.get(idx + 1).map_or(true, |(n, w, _)| !*w && n.chars().all(|c| NON_QUOTE.contains(c)));
                let (cur, dollars) = match t.strip_prefix('$') {
                    Some(r) => (r.to_string(), true),
                    None => (t.clone(), false),
                };
                let base = if cur.chars().any(|c| c.is_ascii_digit()) {
                    match cur.split_once('.').filter(|(a, b)| dollars && !a.is_empty() && b.len() == 2 && b.bytes().all(|d| d.is_ascii_digit())) {
                        // "$249.99": dollars and cents, as the reference reads an amount
                        Some((a, b)) => self.amount(a, b),
                        None => self.number(&cur).map(|p| if dollars { format!("{p} {}", self.dollar(&cur)) } else { p }),
                    }
                } else {
                    self.word(&cur, vowel, pause_next)
                };
                base.unwrap_or_default()
            } else {
                let c = t.chars().next().unwrap_or(' ');
                match c {
                    // quotes alternate, counted from the start of the text
                    '"' => {
                        let before = toks[..idx].iter().filter(|(x, w, _)| !*w && x == "\"").count();
                        if before % 2 == 0 { "“" } else { "”" }.to_string()
                    }
                    '-' | '–' => "—".to_string(),
                    c if PUNCTS.contains(c) => c.to_string(),
                    _ => String::new(),
                }
            };
            vowel = next_vowel(&ps, vowel);
            out.push((ps, *space));
        }
        out.reverse();
        let mut s = String::new();
        for (i, (ps, space)) in out.iter().enumerate() {
            s.push_str(ps);
            if *space && i + 1 < out.len() && !ps.is_empty() {
                s.push(' ');
            }
        }
        s.replace('ɾ', "T").replace('ʔ', "t").trim().to_string()
    }

    /// An amount of dollars and cents: "two hundred forty nine dollars and ninety nine cents"; no cents part when it is 00.
    fn amount(&self, dollars: &str, cents: &str) -> Option<String> {
        let d = format!("{} {}", self.number(dollars)?, self.dollar(dollars));
        if cents == "00" {
            return Some(d);
        }
        let word = if cents.trim_start_matches('0') == "1" { "cent" } else { "cents" };
        Some(format!("{d} {} {} {}", self.lookup("and", None)?, self.number(cents.trim_start_matches('0'))?, self.lookup(word, None)?))
    }

    fn dollar(&self, n: &str) -> String {
        let one = n.trim_start_matches('0') == "1";
        self.lookup(if one { "dollar" } else { "dollars" }, None).unwrap_or_default()
    }
}

/// Text to `(text, is_word, space_after)`. A word is a run of letters and digits with inner
/// apostrophes, with decimal points and thousands commas between digits, and a leading `$`
/// or minus before a digit; a hyphen or underscore between words separates them.
fn tokenize(text: &str) -> Vec<(String, bool, bool)> {
    let mut toks = vec![];
    let apos = |c: char| c == '\'' || c == '‘' || c == '’';
    for chunk in text.split_whitespace() {
        let cs: Vec<char> = chunk.chars().collect();
        let at = |i: usize| cs.get(i).copied().unwrap_or(' ');
        let mut i = 0;
        while i < cs.len() {
            let c = cs[i];
            let sign = (c == '$' || c == '-') && at(i + 1).is_ascii_digit();
            if c.is_alphanumeric() || sign {
                let st = i;
                i += 1;
                while i < cs.len() {
                    let c = cs[i];
                    let inner = (apos(c) && at(i + 1).is_alphanumeric()) || ((c == '.' || c == ',') && cs[i - 1].is_ascii_digit() && at(i + 1).is_ascii_digit());
                    if c.is_alphanumeric() || inner {
                        i += 1;
                    } else {
                        break;
                    }
                }
                let w: String = cs[st..i].iter().collect();
                // a title's full stop belongs to the word
                if matches!(w.as_str(), "Dr" | "Mr" | "Mrs" | "Ms" | "Prof" | "St" | "Jr" | "Sr") && at(i) == '.' && at(i + 1) != ' ' && i + 1 < cs.len() {
                    i += 1;
                } else if matches!(w.as_str(), "Dr" | "Mr" | "Mrs" | "Ms" | "Prof" | "Jr" | "Sr") && at(i) == '.' {
                    i += 1;
                }
                toks.push((w, true, false));
            } else if (c == '-' || c == '_') && i > 0 && cs[i - 1].is_alphanumeric() && at(i + 1).is_alphanumeric() {
                if let Some(t) = toks.last_mut() {
                    t.2 = true;
                }
                i += 1;
            } else {
                toks.push((c.to_string(), false, false));
                i += 1;
            }
        }
        if let Some(t) = toks.last_mut() {
            t.2 = true;
        }
    }
    toks
}

/// The longest phoneme string the model reads in one go (its position table has 512 entries,
/// two of them the start and end markers).
pub const MAX_PHONEMES: usize = 510;

/// Split a phoneme string into pieces of at most `max` characters, cutting at the last sentence
/// end that fits, else at the last other mark, else at the last space.
pub fn chunks(ps: &str, max: usize) -> Vec<String> {
    let cs: Vec<char> = ps.trim().chars().collect();
    let mut out = vec![];
    let mut start = 0;
    while start < cs.len() {
        if cs.len() - start <= max {
            out.push(cs[start..].iter().collect::<String>().trim().to_string());
            break;
        }
        let window = &cs[start..start + max];
        let cut = |marks: &str| window.iter().rposition(|c| marks.contains(*c));
        // cut after a mark that is followed by a space (or the end of the window), or at a space
        let end = [".!?…", ";:", ","]
            .iter()
            .find_map(|m| cut(m).map(|i| i + 1))
            .or_else(|| window.iter().rposition(|c| *c == ' '))
            .unwrap_or(max);
        let piece: String = cs[start..start + end].iter().collect();
        out.push(piece.trim().to_string());
        start += end;
        while start < cs.len() && cs[start] == ' ' {
            start += 1;
        }
    }
    out.retain(|p| !p.is_empty());
    out
}
