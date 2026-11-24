//! The text side of a translation model: from a sentence and two language tags
//! to source token ids, and from target token ids back to a sentence.
//!
//! What the file's metadata says the model was trained on decides the steps:
//!
//! * punctuation given one form and native digits written as ASCII;
//! * links, addresses and long numbers swapped for numbered placeholders the
//!   model copies through, and put back afterwards (`translate.text.placeholders`);
//! * punctuation split off as words, and joined again on the way out
//!   (`translate.text.tokenized`);
//! * related scripts rewritten to one (`translate.script.unified`) and back;
//! * the source prefixed with language tags (`translate.source_prefix`).
//!
//! Every rule is a row of a table: a pattern and what replaces it.

use crate::pattern::Pattern;
use crate::script::Script;
use crate::subword::Subword;
use anyhow::{bail, ensure, Context, Result};
use ojas_formats::gguf::{Gguf, Meta};
use std::collections::HashMap;
use std::sync::OnceLock;

/// A list of substitutions applied in order.
struct Rules(Vec<(Pattern, &'static str)>);

impl Rules {
    fn new(rows: &[(&str, &'static str)]) -> Rules { Rules(rows.iter().map(|(p, t)| (Pattern::new(p), *t)).collect()) }

    fn apply(&self, text: &str) -> String {
        let mut text = text.to_string();
        for (pattern, template) in &self.0 { text = pattern.replace_all(&text, template); }
        text
    }
}

/// Punctuation and spacing given one form, whatever the language.
const PUNCTUATION: &[(&str, &str)] = &[
    (r"\r", ""), (r"\(\s*", "("), (r"\s*\)", ")"), (r"\s:\s?", ":"), (r"\s;\s?", ";"),
    ("[`´‘‚’]", "'"), ("[„“”«»]", "\""), ("[–—]", "-"),
    ("\u{A0}%", "%"), ("nº\u{A0}", "nº "), ("\u{A0}ºC", " ºC"), ("\u{A0}([?!;])", r"\1"), (",\u{A0}", ", "),
    ("[ ]{2,}", " "), (r"\) ([\.!:?;,])", r")\1"), (r"(\d) %", r"\1%"), (r#""([,\.]+)"#, r#"\1""#), ("(\\d)\u{A0}(\\d)", r"\1.\2"),
];

/// The first character of each run of ten native digits, zero first.
const DIGIT_RUNS: &[u32] = &[0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0CE6, 0x06F0, 0xABF0, 0x1C50];
/// Digits read as ASCII outside those runs: a lone zero, and a run that starts at one.
const DIGIT_EXTRA: &[(u32, u32, u32)] = &[(0x0660, 0x0660, 0), (0x0C67, 0x0C6F, 1)];

fn ascii_digits(text: &str) -> String {
    text.chars().map(|c| {
        let u = c as u32;
        let value = DIGIT_RUNS.iter().find(|r| (**r..**r + 10).contains(&u)).map(|r| u - r)
            .or_else(|| DIGIT_EXTRA.iter().find(|(lo, hi, _)| (*lo..=*hi).contains(&u)).map(|(lo, _, first)| u - lo + first));
        value.and_then(|v| char::from_digit(v, 10)).unwrap_or(c)
    }).collect()
}

/// What is taken out of the text before the model, in this order: addresses,
/// links, long numbers, tags. Each with the fewest characters a match must keep
/// once the listed ones are dropped, so `3.5` or `a.b` stay in the text.
const PROTECTED: &[(&str, &str, usize)] = &[
    (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}", "", 0),
    (r"\b(?<![\w/.])(?:(?:https?|ftp)://)?(?:(?:[\w-]+\.)+(?!\.))(?:[\w/\-?#&=%.]+)+(?!\.\w+)\b", ".", 4),
    (r"(~?\d+\.?\d*\s?%?\s?-?\s?~?\d+\.?\d*\s?%|~?\d+%|\d+[-\/.,:']\d+[-\/.,:'+]\d+(?:\.\d+)?|\d+[-\/.:'+]\d+(?:\.\d+)?)", " .:", 4),
    (r"[A-Za-z0-9]*[#|@]\w+", "", 0),
];

/// The shapes a placeholder numbered `{n}` comes back from a model in.
const PLACEHOLDER_SHAPES: &[&str] = &[
    "<ID{n}>", "< ID{n} >", "[ID{n}]", "[ ID{n} ]", "[ID {n}]", "<ID{n}]", "< ID{n}]", "<ID{n} ]",
    "<id{n}>", "< id{n} >", "[id{n}]", "[ id{n} ]", "[id {n}]", "<id{n}]", "< id{n}]", "<id{n} ]",
];
/// The shapes when a model has transliterated the word `{c}` in place of `ID`.
const SPELLED_SHAPES: &[&str] = &[
    "<{c}{n}>", "< {c}{n} >", "< {c} {n} >", "<{c} {n}]", "< {c} {n} ]", "[{c}{n}]", "[{c} {n}]", "[ {c}{n} ]",
    "[ {c} {n} ]", "{c} {n}", "{c}{n}",
];
/// Transliterations of `ID` models have been seen to write.
const SPELLINGS: &[&str] = &[
    "آی ڈی ", "ꯑꯥꯏꯗꯤ", "आईडी", "आई . डी . ", "आई . डी .", "आई. डी. ", "आई. डी.", "आय. डी. ", "आय. डी.", "आय . डी . ",
    "आय . डी .आइ . डी . ", "आइ . डी .", "आइ. डी. ", "आइ. डी.", "ऐटि", "آئی ڈی ", "ᱟᱭᱰᱤ ᱾", "आयडी", "ऐडि", "आइडि", "ᱟᱭᱰᱤ",
];

/// English punctuation given one form: spacing, quotes, dashes, no-break spaces.
const ENGLISH_PUNCTUATION: &[(&str, &str)] = &[
    (r"\r", ""), (r"\(", " ("), (r"\)", ") "), (" +", " "), (r"\) ([.!:?;,])", r")\1"), (r"\( ", "("), (r" \)", ")"),
    (r"(\d) %", r"\1%"), (" :", ":"), (" ;", ";"),
    ("`", "'"), ("''", " \" "),
    ("„", "\""), ("“", "\""), ("”", "\""), ("–", "-"), ("—", " - "), (" +", " "), ("´", "'"),
    ("([a-zA-Z])‘([a-zA-Z])", r"\1'\2"), ("([a-zA-Z])’([a-zA-Z])", r"\1'\2"), ("‘", "'"), ("‚", "'"), ("’", "'"),
    ("''", "\""), ("´´", "\""), ("…", "..."),
    ("\u{A0}«\u{A0}", "\""), ("«\u{A0}", "\""), ("«", "\""), ("\u{A0}»\u{A0}", "\""), ("\u{A0}»", "\""), ("»", "\""),
    ("\u{A0}%", "%"), ("nº\u{A0}", "nº "), ("\u{A0}:", ":"), ("\u{A0}ºC", " ºC"), ("\u{A0}cm", " cm"), ("\u{A0}\\?", "?"),
    ("\u{A0}\\!", "!"), ("\u{A0};", ";"), (",\u{A0}", ", "), (" +", " "),
    (r#""([,.]+)"#, r#"\1""#), ("(\\d)\u{A0}(\\d)", r"\1.\2"),
];

/// English tokenisation, before sentence-final periods are looked at: symbols
/// split off, commas outside numbers split off, apostrophes by what flanks them.
const ENGLISH_SPLIT: &[(&str, &str)] = &[
    (r"([^\p{Alnum}\p{Joiner}\s\.'\`\,\-])", r" \1 "),
    (r"([^\p{N}])[,]", r"\1 , "), (r"[,]([^\p{N}])", r" , \1"), (r"([\p{N}])[,]$", r"\1 , "),
    (r"([^\p{Alpha}\p{Joiner}])[']([^\p{Alpha}\p{Joiner}])", r"\1 ' \2"),
    (r"([^\p{Alpha}\p{Joiner}\p{N}])[']([\p{Alpha}\p{Joiner}])", r"\1 ' \2"),
    (r"([\p{Alpha}\p{Joiner}])[']([^\p{Alpha}\p{Joiner}])", r"\1 ' \2"),
    (r"([\p{Alpha}\p{Joiner}])[']([\p{Alpha}\p{Joiner}])", r"\1 '\2"),
    (r"([\p{N}])[']([s])", r"\1 '\2"),
];

/// Words whose final period is part of them.
const ABBREVIATIONS: &[&str] = &[
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "Adj", "Adm", "Adv", "Asst", "Bart", "Bldg", "Brig", "Bros", "Capt", "Cmdr", "Col", "Comdr", "Con", "Corp", "Cpl", "DR", "Dr",
    "Drs", "Ens", "Gen", "Gov", "Hon", "Hr", "Hosp", "Insp", "Lt", "MM", "MR", "MRS", "MS", "Maj", "Messrs", "Mlle", "Mme", "Mr",
    "Mrs", "Ms", "Msgr", "Op", "Ord", "Pfc", "Ph", "Prof", "Pvt", "Rep", "Reps", "Res", "Rev", "Rt", "Sen", "Sens", "Sfc", "Sgt",
    "Sr", "St", "Supt", "Surg", "v", "vs", "i.e", "rev", "e.g", "Rs", "Nos", "Nr", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec",
];
/// Words whose final period is part of them only before a number.
const NUMBERED_ABBREVIATIONS: &[&str] = &["No", "Art", "pp"];

/// Punctuation a script-neutral tokeniser splits off: ASCII punctuation and the bars and marks of the scripts.
const INDIC_SPLIT: &str = "([!-/:-@\\[\\]-`{-~\u{0964}\u{0965}\u{AAF1}\u{AAF0}\u{ABEB}\u{ABEC}\u{ABED}\u{ABEE}\u{ABEF}\u{1C7E}\u{1C7F}])";
/// Numbers, dates and section numbers the split took apart, to be closed up.
const NUMBER_SEQUENCE: &str = "([0-9]+ [,.:/] )+[0-9]+";
/// Joining on the way out: marks that close up on both sides, to the left, to the right.
const INDIC_JOIN: &[(&str, &str)] = &[
    (r"[ ]([-/\\])[ ]", r"\1"), ("[ ]([!%)\\]},.:;>?\u{0964}\u{0965}])", r"\1"), (r"([#$(\[{<@])[ ]", r"\1"),
];

/// Spacing a subword decoder leaves before punctuation and clitics.
const DECODE_SPACING: &[(&str, &str)] = &[
    (" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"),
    (" 've", "'ve"), (" 're", "'re"),
];
/// Markup escapes a tokenised English target may carry, as the characters they stand for.
const ENGLISH_UNESCAPE: &[(&str, &str)] = &[
    ("&bar;", "|"), ("&#124;", "|"), ("&lt;", "<"), ("&gt;", ">"), ("&bra;", "["), ("&ket;", "]"), ("&quot;", "\""),
    ("&apos;", "'"), ("&#91;", "["), ("&#93;", "]"), ("&amp;", "&"),
];
/// Fixes for right-to-left punctuation a tokenised target leaves spaced.
const ARABIC_SPACING: &[(&str, &str)] = &[(" ؟", "؟"), (" ۔", "۔"), (" ،", "،"), ("ٮ۪", "ؠ")];

/// The compiled tables, built once.
struct Tables {
    punctuation: Rules,
    protected: Vec<Pattern>,
    english_punctuation: Rules,
    english_split: Rules,
    space_run: Pattern,
    control: Pattern,
    dot_run: Pattern,
    dot_marker: Pattern,
    ends_with_period: Pattern,
    starts_with_digit: Pattern,
    trailing_dot_apostrophe: Pattern,
    indic_split: Pattern,
    number_sequence: Pattern,
    indic_join: Rules,
    currency: Pattern,
    closing: Pattern,
    contraction: Pattern,
    quote: Pattern,
    two_spaces: Pattern,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| Tables {
        punctuation: Rules::new(PUNCTUATION),
        protected: PROTECTED.iter().map(|(p, _, _)| Pattern::new(p)).collect(),
        english_punctuation: Rules::new(ENGLISH_PUNCTUATION),
        english_split: Rules::new(ENGLISH_SPLIT),
        space_run: Pattern::new(r"\s+"),
        control: Pattern::new("[\u{0}-\u{1F}]"),
        dot_run: Pattern::new(r"\.{2,}"),
        dot_marker: Pattern::new("(?:DOT)+MULTI"),
        ends_with_period: Pattern::new(r"^(\S+)\.$"),
        starts_with_digit: Pattern::new("^[0-9]+"),
        trailing_dot_apostrophe: Pattern::new(r"\.' ?$"),
        indic_split: Pattern::new(INDIC_SPLIT),
        number_sequence: Pattern::new(NUMBER_SEQUENCE),
        indic_join: Rules::new(INDIC_JOIN),
        currency: Pattern::new(r"^[\p{Sc}\(\[\{¿¡]+$"),
        closing: Pattern::new(r"^[\,\.\?\!\:\;\\\%\}\]\)]+$"),
        contraction: Pattern::new(r"^['][\p{Alpha}]"),
        quote: Pattern::new("^['\"„“`]+$"),
        two_spaces: Pattern::new(" {2,}"),
    })
}

/// What stands in the text for each thing taken out of it: `(as written back by a model, original)`.
pub type Placeholders = Vec<(String, String)>;

/// Take links, addresses and long numbers out of `text`, numbering them.
fn protect(text: &str) -> (String, Placeholders) {
    let mut text = text.to_string();
    let mut map = Placeholders::new();
    let mut serial = 1;
    for (pattern, (_, dropped, least)) in tables().protected.iter().zip(PROTECTED) {
        let mut found = pattern.find_all(&text);
        found.sort();
        found.dedup();
        for original in found {
            if original.chars().filter(|c| !dropped.contains(*c)).count() < *least { continue; }
            let n = serial.to_string();
            map.extend(PLACEHOLDER_SHAPES.iter().map(|s| (s.replace("{n}", &n), original.clone())));
            for spelled in SPELLINGS {
                map.extend(SPELLED_SHAPES.iter().map(|s| (s.replace("{c}", spelled).replace("{n}", &n), original.clone())));
            }
            text = text.replace(&original, &format!("<ID{n}>"));
            serial += 1;
        }
    }
    let text = tables().space_run.replace_all(&text, " ").replace(">/", ">").replace("]/", "]");
    (text, map)
}

/// Close up the numbers a punctuation split took apart. The first sequence of a
/// text is closed only when something precedes it, as in the reference.
fn close_numbers(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let (mut copied, mut from) = (0, 0);
    while let Some(caps) = tables().number_sequence.find(&chars, from) {
        let (start, end) = caps[0].expect("the whole match");
        if start > copied {
            out.extend(&chars[copied..start]);
            out.extend(chars[start..end].iter().filter(|c| **c != ' '));
            copied = end;
        }
        from = end;
    }
    out.extend(&chars[copied..]);
    out
}

/// Split punctuation off as words, whatever the script.
fn indic_tokenize(text: &str) -> String {
    let t = tables();
    let spaced = t.indic_split.replace_all(&text.replace('\t', " "), r" \1 ");
    let single: Vec<&str> = spaced.split(' ').filter(|w| !w.is_empty()).collect();
    close_numbers(&single.join(" "))
}

/// Join punctuation back on, and pair up quotes: odd ones open, even ones close.
fn indic_detokenize(text: &str) -> String {
    let mut s = tables().indic_join.apply(&close_numbers(text));
    for quote in ['\'', '"', '`'] {
        let mut marked = String::with_capacity(s.len());
        let mut seen = 0;
        for c in s.chars() {
            if c == quote {
                marked.push_str(if seen % 2 == 0 { "@RA" } else { "@LA" });
                seen += 1;
            } else {
                marked.push(c);
            }
        }
        let q = quote.to_string();
        s = marked.replace("@RA ", &q).replace(" @LA", &q).replace("@RA", &q).replace("@LA", &q);
    }
    s
}

/// English tokenisation: punctuation as words, clitics split at the apostrophe,
/// a period kept on an abbreviation and split off at the end of a sentence.
fn english_tokenize(text: &str) -> String {
    let t = tables();
    let text = t.control.replace_all(&t.space_run.replace_all(text, " "), "");
    let text = t.english_split.0[0].0.replace_all(text.trim(), t.english_split.0[0].1);
    // A run of periods is one token; it is hidden while single periods are judged.
    let length = text.chars().count();
    let text = t.dot_run.replace_with(&text, |_, caps| {
        let (start, end) = caps[0].expect("the whole match");
        format!(" {}MULTI{}", "DOT".repeat(end - start), if end < length { " " } else { "" })
    });
    let mut text = text;
    for (pattern, template) in &t.english_split.0[1..] { text = pattern.replace_all(&text, template); }

    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    for (i, word) in words.iter().enumerate() {
        let chars: Vec<char> = word.chars().collect();
        let Some(caps) = t.ends_with_period.find(&chars, 0) else {
            out.push(word.to_string());
            continue;
        };
        let (a, b) = caps[1].expect("the word before the period");
        let stem: String = chars[a..b].iter().collect();
        let next = words.get(i + 1);
        let keeps = (stem.contains('.') && stem.chars().any(char::is_alphabetic))
            || ABBREVIATIONS.contains(&stem.as_str())
            || next.is_some_and(|w| w.chars().next().is_some_and(char::is_lowercase))
            || (NUMBERED_ABBREVIATIONS.contains(&stem.as_str()) && next.is_some_and(|w| t.starts_with_digit.is_match(w)));
        out.push(if keeps { word.to_string() } else { format!("{stem} .") });
    }
    let text = out.join(" ");
    let text = t.space_run.replace_all(&text, " ");
    let text = t.trailing_dot_apostrophe.replace_all(text.trim(), " . ' ");
    let text = t.dot_marker.replace_with(&text, |_, caps| {
        let (start, end) = caps[0].expect("the whole match");
        ".".repeat((end - start - 5) / 3)
    });
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// English detokenisation: closing punctuation and clitics join the word before,
/// opening brackets and currency signs the word after, quotes alternate.
fn english_detokenize(text: &str) -> String {
    let t = tables();
    let mut padded = format!(" {text} ").replace(" @-@ ", "-");
    for (from, to) in ENGLISH_UNESCAPE { padded = padded.replace(from, to); }
    let words: Vec<&str> = padded.split_whitespace().collect();
    let mut out = String::with_capacity(text.len());
    let mut gap = " ";
    let mut quotes: HashMap<&str, usize> = HashMap::new();
    for (i, word) in words.iter().enumerate() {
        if t.currency.is_match(word) {
            out.push_str(gap);
            out.push_str(word);
            gap = "";
        } else if t.closing.is_match(word) || (i > 0 && t.contraction.is_match(word)) {
            out.push_str(word);
            gap = " ";
        } else if t.quote.is_match(word) {
            let kind = if word.chars().all(|c| "„“”".contains(c)) { "\"" } else { word };
            let seen = quotes.entry(kind).or_insert(0);
            if *seen % 2 == 0 {
                // An apostrophe after a word ending in s is a possessive, not an opening quote.
                if *word == "'" && i > 0 && words[i - 1].ends_with('s') {
                    out.push_str(word);
                    gap = " ";
                } else {
                    out.push_str(gap);
                    out.push_str(word);
                    gap = "";
                    *seen += 1;
                }
            } else {
                out.push_str(word);
                gap = " ";
                *seen += 1;
            }
        } else {
            out.push_str(gap);
            out.push_str(word);
            gap = " ";
        }
    }
    t.two_spaces.replace_all(&out, " ").trim().to_string()
}

/// Which tag a position of the source prefix holds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    Source,
    Target,
}

/// A sentence ready for the encoder, and what brings its translation back to plain text.
pub struct Prepared {
    pub ids: Vec<u32>,
    pub placeholders: Placeholders,
}

pub struct TranslationText {
    /// Source dictionary: piece or tag to id.
    source: HashMap<String, u32>,
    /// Target dictionary: id to piece.
    target: Vec<String>,
    subword: Subword,
    /// The language tags the source dictionary holds.
    pub languages: Vec<String>,
    prefix: Vec<Role>,
    unified: Option<&'static Script>,
    tokenized: bool,
    placeholders: bool,
    eos: u32,
    unk: u32,
    /// Target ids that are not text.
    special: Vec<u32>,
    /// Most source tokens the model takes, tags and end token included.
    pub max_source: usize,
}

/// A tag's script: the part after its underscore.
fn script_code(tag: &str) -> &str { tag.split_once('_').map_or("", |(_, s)| s) }

impl TranslationText {
    pub fn from_gguf(g: &Gguf) -> Result<TranslationText> {
        let arch = g.arch();
        let num = |k: &str| g.meta_u32(&format!("{arch}.{k}")).with_context(|| format!("the file has no {arch}.{k}"));
        let strings = |k: &str| g.str_arr(k).with_context(|| format!("the file has no {k}"));
        let tokens = strings("tokenizer.source.tokens")?;
        let source = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let languages = strings("translate.languages")?.clone();
        let prefix = strings("translate.source_prefix")?.iter().map(|r| match r.as_str() {
            "source" => Ok(Role::Source),
            "target" => Ok(Role::Target),
            other => bail!("translate.source_prefix names {other:?}; source and target are known"),
        }).collect::<Result<Vec<Role>>>()?;
        let unified = match g.meta.get("translate.script.unified") {
            Some(Meta::Str(code)) => Some(Script::named(code).with_context(|| format!("the unified script {code:?} has no table"))?),
            _ => None,
        };
        let (eos, unk) = (num("token.eos")?, num("token.unk")?);
        let text = TranslationText {
            source, target: strings("tokenizer.target.tokens")?.clone(),
            subword: Subword::from_gguf(g, "tokenizer.source.subword")?,
            languages, prefix, unified,
            tokenized: g.meta_bool("translate.text.tokenized").unwrap_or(false),
            placeholders: g.meta_bool("translate.text.placeholders").unwrap_or(false),
            eos, unk, special: vec![num("token.bos")?, num("token.pad")?, eos, unk],
            max_source: num("encoder.context_length")? as usize,
        };
        for tag in &text.languages { ensure!(text.source.contains_key(tag), "the language tag {tag} is not in the source dictionary"); }
        Ok(text)
    }

    /// Why `tag` cannot be a source or target language, if it cannot.
    fn check(&self, tag: &str, as_source: bool) -> Result<(), String> {
        if !self.languages.iter().any(|l| l == tag) {
            return Err(format!("language {tag:?} is not one this model knows; it knows {}", self.languages.join(", ")));
        }
        let code = script_code(tag);
        let known = code == "Latn" || Script::named(code).is_some() || (code == "Arab" && !as_source);
        if (self.tokenized || self.unified.is_some()) && !known {
            return Err(format!("text in the script of {tag} cannot be {} here: there are no rules for it",
                if as_source { "prepared for the model" } else { "restored from the model's output" }));
        }
        Ok(())
    }

    /// The sentence as the model's subword model should see it, and the placeholders taken out of it.
    pub fn preprocess(&self, text: &str, source: &str) -> (String, Placeholders) {
        let t = tables();
        let text = ascii_digits(t.punctuation.apply(text).trim());
        let (text, placeholders) = if self.placeholders { protect(&text) } else { (text, Placeholders::new()) };
        if !self.tokenized { return (text.trim().to_string(), placeholders); }
        let script = Script::named(script_code(source));
        let text = match script {
            None => english_tokenize(t.english_punctuation.apply(text.trim()).trim()),
            Some(script) => {
                let split = indic_tokenize(&script.normalize(text.trim()));
                match self.unified.filter(|_| script.unifies) {
                    Some(unified) => {
                        let joiner = unified.joiner();
                        script.rewrite(&split, unified).replace(&format!(" {joiner} "), &joiner.to_string())
                    }
                    None => split,
                }
            }
        };
        (text.trim().to_string(), placeholders)
    }

    /// Token ids of `text` for the encoder: the tags the model expects, the pieces, the end token.
    pub fn prepare(&self, text: &str, source: &str, target: &str) -> Result<Prepared, String> {
        self.check(source, true)?;
        self.check(target, false)?;
        let (prepared, placeholders) = self.preprocess(text, source);
        let mut ids: Vec<u32> = self.prefix.iter().map(|role| self.source[match role {
            Role::Source => source,
            Role::Target => target,
        }]).collect();
        ids.extend(self.subword.encode(&prepared).iter().map(|piece| self.source.get(piece).copied().unwrap_or(self.unk)));
        ids.push(self.eos);
        if ids.len() > self.max_source {
            return Err(format!("the text is {} tokens with its tags; this model takes {} at a time: send it sentence by sentence",
                ids.len(), self.max_source));
        }
        Ok(Prepared { ids, placeholders })
    }

    /// Target tokens as text, pieces joined and spacing before punctuation closed.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let joined: String = tokens.iter().filter(|t| !self.special.contains(t))
            .filter_map(|t| self.target.get(*t as usize)).map(String::as_str).collect();
        let mut text = joined.replace('\u{2581}', " ").trim().to_string();
        for (from, to) in DECODE_SPACING { text = text.replace(from, to); }
        text
    }

    /// Decoded model output as a sentence in the target language's own script.
    pub fn postprocess(&self, decoded: &str, target: &str, placeholders: &Placeholders) -> String {
        let code = script_code(target);
        let mut text = decoded.to_string();
        if code == "Arab" {
            for (from, to) in ARABIC_SPACING { text = text.replace(from, to); }
        }
        for (written, original) in placeholders {
            if text.contains(written.as_str()) { text = text.replace(written.as_str(), original); }
        }
        if !self.tokenized { return text; }
        if target.starts_with("eng_") { return english_detokenize(&text); }
        let native = match (self.unified, Script::named(code)) {
            (Some(unified), Some(script)) => unified.rewrite(&text, script),
            _ => text,
        };
        indic_detokenize(&native)
    }

    /// The translation's tokens as a sentence.
    pub fn finish(&self, tokens: &[u32], target: &str, prepared: &Prepared) -> String {
        self.postprocess(&self.decode(tokens), target, &prepared.placeholders)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_table_compiles() {
        let t = tables();
        assert_eq!(t.punctuation.0.len(), PUNCTUATION.len());
        assert_eq!(t.protected.len(), 4);
    }

    #[test]
    fn punctuation_and_digits_take_one_form() {
        let t = tables();
        assert_eq!(t.punctuation.apply("a ( b ) ; c : d “q” – 5 %"), "a (b);c:d \"q\" - 5%");
        assert_eq!(ascii_digits("૧૨૩ ४५ ৬৭ 89 ౧"), "123 45 67 89 1");
    }

    #[test]
    fn links_addresses_and_long_numbers_become_placeholders() {
        let (text, map) = protect("mail a@b.org or see https://example.com/x?y=1 on 15/08/2024, 3.5 kg");
        assert_eq!(text, "mail <ID1> or see <ID2> on <ID3>, 3.5 kg");
        let original = |written: &str| map.iter().find(|(w, _)| w == written).map(|(_, o)| o.as_str());
        assert_eq!(original("<ID1>"), Some("a@b.org"));
        assert_eq!(original("< ID2 >"), Some("https://example.com/x?y=1"));
        assert_eq!(original("[ID 3]"), Some("15/08/2024"));
        assert_eq!(original("आईडी3"), Some("15/08/2024"));
        assert_eq!(protect("no such thing here").1.len(), 0);
    }

    #[test]
    fn english_splits_punctuation_and_keeps_abbreviations() {
        for (text, want) in [
            ("Hello, world!", "Hello , world !"),
            ("I don't know what he said.", "I don 't know what he said ."),
            ("Mr. Shah bought 1,000 kg at 8 a.m. today.", "Mr. Shah bought 1,000 kg at 8 a.m. today ."),
            ("U.S. sales... are up.", "U.S. sales ... are up ."),
            ("See No. 5 and No. x.", "See No. 5 and No. x ."),
            ("the dogs' bowls (all 3) cost $5", "the dogs ' bowls ( all 3 ) cost $ 5"),
            ("He said 'no'.", "He said ' no ' ."),
        ] {
            assert_eq!(english_tokenize(text), want, "{text}");
        }
    }

    #[test]
    fn english_joins_punctuation_back() {
        for (tokens, want) in [
            ("Hello , world !", "Hello, world!"),
            ("I don 't know what he said .", "I don't know what he said."),
            ("She said , \" We will meet again , \" and left .", "She said, \"We will meet again,\" and left."),
            ("the dogs ' bowls ( all 3 ) cost $ 5", "the dogs' bowls (all 3) cost $5"),
        ] {
            assert_eq!(english_detokenize(tokens), want, "{tokens}");
        }
    }

    #[test]
    fn indic_text_splits_and_joins_around_its_punctuation() {
        assert_eq!(indic_tokenize("नमस्ते, आप कैसे हैं? ठीक।"), "नमस्ते , आप कैसे हैं ? ठीक ।");
        // A number taken apart is closed up again, except at the very start of the text.
        assert_eq!(indic_tokenize("समय 10:45 है"), "समय 10:45 है");
        assert_eq!(indic_tokenize("10:45 बजे"), "10 : 45 बजे");
        assert_eq!(indic_detokenize("नमस्ते , आप ( सब ) कैसे हैं ? \" ठीक \" ।"), "नमस्ते, आप (सब) कैसे हैं? \"ठीक\"।");
    }

    #[test]
    fn decoding_spacing_and_placeholders_restore() {
        let mut text = "it 's here , at <ID1> .".to_string();
        for (from, to) in DECODE_SPACING { text = text.replace(from, to); }
        assert_eq!(text, "it's here, at <ID1>.");
    }
}
