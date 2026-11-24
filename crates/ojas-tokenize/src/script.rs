//! The Brahmi-derived scripts of India, as tables.
//!
//! Unicode gives each of them a 128-code-point block laid out alike: the same
//! sound sits at the same offset in every block. A multilingual model can
//! therefore be trained on one script, with every related script rewritten to
//! it by moving each character to the same offset of another block, and its
//! output rewritten back the same way. Each script also has a few spellings
//! that are written more than one way; a list of replacements settles on one.
//!
//! Scripts are named by their ISO 15924 code, the part after the underscore in
//! a language tag such as `guj_Gujr`.

/// The offsets every block shares: letters, signs and digits.
const SHARED: std::ops::RangeInclusive<u32> = 0..=0x6F;
/// The two sentence-ending bars, which every script borrows from the first block and keeps.
const BARS: [char; 2] = ['\u{0964}', '\u{0965}'];

pub struct Script {
    pub code: &'static str,
    /// First code point of the block its text is written in.
    block: u32,
    /// Whether its text moves to the unified script going into a model. A script
    /// that only borrows a block for its output does not.
    pub unifies: bool,
    /// Offsets with no letter in this script, and the offset that stands in for each.
    folds: &'static [(u32, u32)],
    /// Spellings replaced before the common clean-up, each `(from, to)`.
    before: &'static [(&'static str, &'static str)],
    /// Spellings replaced after it.
    after: &'static [(&'static str, &'static str)],
}

/// Invisible characters dropped or spaced, then punctuation given one form: common to every script.
const COMMON: &[(&str, &str)] = &[
    ("\u{FEFF}", ""), ("\u{FFFE}", ""), ("\u{2060}", ""), ("\u{00AD}", ""), ("\u{200B}", " "), ("\u{00A0}", " "),
    ("\u{200C}", ""), ("\u{200D}", ""),
    ("„", "\""), ("“", "\""), ("”", "\""), ("–", "-"), ("—", " - "), ("´", "'"), ("‘", "'"), ("‚", "'"), ("’", "'"),
    ("''", "\""), ("…", "..."),
];

const DEVA: &[(&str, &str)] = &[
    ("\u{0972}", "\u{090F}"), ("\u{0929}", "\u{0928}\u{093C}"), ("\u{0931}", "\u{0930}\u{093C}"), ("\u{0934}", "\u{0933}\u{093C}"),
    ("\u{0958}", "\u{0915}\u{093C}"), ("\u{0959}", "\u{0916}\u{093C}"), ("\u{095A}", "\u{0917}\u{093C}"),
    ("\u{095B}", "\u{091C}\u{093C}"), ("\u{095C}", "\u{0921}\u{093C}"), ("\u{095D}", "\u{0922}\u{093C}"),
    ("\u{095E}", "\u{092B}\u{093C}"), ("\u{095F}", "\u{092F}\u{093C}"), ("|", "\u{0964}"),
];
const BENG: &[(&str, &str)] = &[
    ("\u{09DC}", "\u{09A1}\u{09BC}"), ("\u{09DD}", "\u{09A2}\u{09BC}"), ("\u{09DF}", "\u{09AF}\u{09BC}"),
    ("\u{09E4}", "\u{0964}"), ("\u{09E5}", "\u{0965}"), ("|", "\u{0964}"), ("\u{09F7}", "\u{0964}"),
    ("\u{09C7}\u{09BE}", "\u{09CB}"), ("\u{09C7}\u{09D7}", "\u{09CC}"),
];
const GURU_BEFORE: &[(&str, &str)] = &[
    ("\u{0A05}\u{0A3E}", "\u{0A06}"), ("\u{0A72}\u{0A3F}", "\u{0A07}"), ("\u{0A72}\u{0A40}", "\u{0A08}"),
    ("\u{0A73}\u{0A41}", "\u{0A09}"), ("\u{0A73}\u{0A42}", "\u{0A0A}"), ("\u{0A72}\u{0A47}", "\u{0A0F}"),
    ("\u{0A05}\u{0A48}", "\u{0A10}"), ("\u{0A73}\u{0A4B}", "\u{0A13}"), ("\u{0A05}\u{0A4C}", "\u{0A14}"),
];
const GURU: &[(&str, &str)] = &[
    ("\u{0A33}", "\u{0A32}\u{0A3C}"), ("\u{0A36}", "\u{0A38}\u{0A3C}"), ("\u{0A59}", "\u{0A16}\u{0A3C}"),
    ("\u{0A5A}", "\u{0A17}\u{0A3C}"), ("\u{0A5B}", "\u{0A1C}\u{0A3C}"), ("\u{0A5E}", "\u{0A2B}\u{0A3C}"),
    ("\u{0A64}", "\u{0964}"), ("\u{0A65}", "\u{0965}"), ("|", "\u{0964}"),
];
const GUJR: &[(&str, &str)] = &[("\u{0AE4}", "\u{0964}"), ("\u{0AE5}", "\u{0965}")];
const ORYA: &[(&str, &str)] = &[
    ("\u{0B05}\u{0B3E}", "\u{0B06}"), ("\u{0B0F}\u{0B57}", "\u{0B10}"), ("\u{0B13}\u{0B57}", "\u{0B14}"),
    ("\u{0B5C}", "\u{0B21}\u{0B3C}"), ("\u{0B5D}", "\u{0B22}\u{0B3C}"),
    ("\u{0B64}", "\u{0964}"), ("\u{0B65}", "\u{0965}"), ("\u{0B7C}", "\u{0964}"), ("\u{0B35}", "\u{0B2C}"),
    ("\u{0B47}\u{0B56}", "\u{0B58}"), ("\u{0B47}\u{0B3E}", "\u{0B4B}"), ("\u{0B47}\u{0B57}", "\u{0B4C}"),
];
const TAML: &[(&str, &str)] = &[
    ("\u{0BE4}", "\u{0964}"), ("\u{0BE5}", "\u{0965}"), ("\u{0B92}\u{0BD7}", "\u{0B94}"),
    ("\u{0BC6}\u{0BBE}", "\u{0BCA}"), ("\u{0BC7}\u{0BBE}", "\u{0BCB}"), ("\u{0BC6}\u{0BD7}", "\u{0BCC}"),
];
const TELU: &[(&str, &str)] = &[("\u{0C64}", "\u{0964}"), ("\u{0C65}", "\u{0965}"), ("\u{0C46}\u{0C56}", "\u{0C48}")];
const KNDA: &[(&str, &str)] = &[
    ("\u{0CE4}", "\u{0964}"), ("\u{0CE5}", "\u{0965}"), ("\u{0CBF}\u{0CD5}", "\u{0CC0}"), ("\u{0CC6}\u{0CD5}", "\u{0CC7}"),
    ("\u{0CC6}\u{0CD6}", "\u{0CC8}"), ("\u{0CC6}\u{0CC2}", "\u{0CCA}"), ("\u{0CCA}\u{0CD5}", "\u{0CCB}"),
];
const MLYM_BEFORE: &[(&str, &str)] = &[
    ("\u{0D23}\u{0D4D}\u{200D}", "\u{0D7A}"), ("\u{0D28}\u{0D4D}\u{200D}", "\u{0D7B}"), ("\u{0D30}\u{0D4D}\u{200D}", "\u{0D7C}"),
    ("\u{0D32}\u{0D4D}\u{200D}", "\u{0D7D}"), ("\u{0D33}\u{0D4D}\u{200D}", "\u{0D7E}"), ("\u{0D15}\u{0D4D}\u{200D}", "\u{0D7F}"),
];
const MLYM: &[(&str, &str)] = &[
    ("\u{0D64}", "\u{0964}"), ("\u{0D65}", "\u{0965}"), ("\u{0D46}\u{0D3E}", "\u{0D4A}"), ("\u{0D47}\u{0D3E}", "\u{0D4B}"),
    ("\u{0D46}\u{0D57}", "\u{0D4C}"), ("\u{0D57}", "\u{0D4C}"),
];
/// Tamil writes one letter for each row of stops and has fewer sibilants.
const TAML_FOLDS: &[(u32, u32)] = &[
    (0x16, 0x15), (0x17, 0x15), (0x18, 0x15), (0x1B, 0x1A), (0x1D, 0x1A), (0x20, 0x1F), (0x21, 0x1F), (0x22, 0x1F),
    (0x25, 0x24), (0x26, 0x24), (0x27, 0x24), (0x2B, 0x2A), (0x2C, 0x2A), (0x2D, 0x2A), (0x36, 0x37),
];

const fn script(code: &'static str, block: u32, before: &'static [(&'static str, &'static str)],
                after: &'static [(&'static str, &'static str)]) -> Script {
    Script { code, block, unifies: true, folds: &[], before, after }
}

pub const SCRIPTS: &[Script] = &[
    script("Deva", 0x0900, &[], DEVA),
    script("Beng", 0x0980, &[], BENG),
    script("Guru", 0x0A00, GURU_BEFORE, GURU),
    script("Gujr", 0x0A80, &[], GUJR),
    script("Orya", 0x0B00, &[], ORYA),
    Script { folds: TAML_FOLDS, ..script("Taml", 0x0B80, &[], TAML) },
    script("Telu", 0x0C00, &[], TELU),
    script("Knda", 0x0C80, &[], KNDA),
    script("Mlym", 0x0D00, MLYM_BEFORE, MLYM),
    // Scripts with blocks of their own layout: their text is cleaned up with a
    // neighbour's rules and passes the model as it is.
    Script { unifies: false, ..script("Mtei", 0x0900, &[], DEVA) },
    Script { unifies: false, ..script("Olck", 0x0B00, &[], ORYA) },
];

impl Script {
    pub fn named(code: &str) -> Option<&'static Script> { SCRIPTS.iter().find(|s| s.code == code) }

    fn at(&self, offset: u32) -> char { char::from_u32(self.block + offset).expect("a block holds only characters") }

    /// Settle spellings: the script's own replacements around the common ones,
    /// then a colon after one of its letters read as its end-of-word breath sign.
    pub fn normalize(&self, text: &str) -> String {
        let mut text = text.to_string();
        for (from, to) in self.before.iter().chain(COMMON).chain(self.after) {
            if text.contains(from) { text = text.replace(from, to); }
        }
        let (letters, breath) = (self.block..self.block + 0x80, self.at(0x03));
        let mut out = String::with_capacity(text.len());
        let mut after_letter = false;
        for c in text.chars() {
            out.push(if c == ':' && after_letter { breath } else { c });
            after_letter = letters.contains(&(c as u32));
        }
        out
    }

    /// Rewrite the characters of this script as `to`'s: each to the same offset of the other block.
    pub fn rewrite(&self, text: &str, to: &Script) -> String {
        text.chars().map(|c| {
            let Some(offset) = (c as u32).checked_sub(self.block).filter(|o| SHARED.contains(o) && !BARS.contains(&c)) else { return c };
            to.at(to.folds.iter().find(|(from, _)| *from == offset).map_or(offset, |(_, into)| *into))
        }).collect()
    }

    /// The sign that removes a consonant's vowel, which glues it to the next one.
    pub fn joiner(&self) -> char { self.at(0x4D) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(code: &str) -> &'static Script { Script::named(code).unwrap() }

    #[test]
    fn another_indic_script_goes_to_devanagari_and_back() {
        let (gujr, deva) = (s("Gujr"), s("Deva"));
        for text in ["કેમ છો? હું ઠીક છું.", "અમદાવાદ જતી ટ્રેન ૧૦:૪૫ વાગ્યે ઉપડે છે।", "શ્રી શાહે ચોખા ખરીદ્યા, mixed with English 123."] {
            let unified = gujr.rewrite(text, deva);
            assert!(!unified.chars().any(|c| (0x0A80..0x0B00).contains(&(c as u32))), "{unified}");
            assert_eq!(deva.rewrite(&unified, gujr), text);
        }
        assert_eq!(gujr.rewrite("કેમ છો", deva), "केम छो");
        assert_eq!(deva.rewrite("नमस्ते", gujr), "નમસ્તે");
    }

    #[test]
    fn every_block_script_round_trips_its_own_letters() {
        // Offsets 0x05..=0x39 hold the vowels and consonants; a script lacking a letter still maps the slot back.
        let deva = s("Deva");
        for script in SCRIPTS.iter().filter(|s| s.unifies && s.folds.is_empty()) {
            let text: String = (0x05..=0x39).map(|o| script.at(o)).collect();
            assert_eq!(deva.rewrite(&script.rewrite(&text, deva), script), text, "{}", script.code);
        }
    }

    #[test]
    fn the_bars_and_foreign_text_stay() {
        assert_eq!(s("Deva").rewrite("राम। a-b 12 ॥", s("Beng")), "রাম। a-b 12 ॥");
        assert_eq!(s("Gujr").rewrite("plain text", s("Deva")), "plain text");
    }

    #[test]
    fn tamil_takes_the_letter_it_has() {
        // kha, ga and gha are written with ka; sha with ssa.
        assert_eq!(s("Deva").rewrite("कखगघ", s("Taml")), "கககக");
        assert_eq!(s("Deva").rewrite("श", s("Taml")), "ஷ");
        assert_eq!(s("Deva").rewrite("ज", s("Taml")), "ஜ");
    }

    #[test]
    fn spellings_settle_on_one_form() {
        // A precomposed dotted letter becomes letter + dot; a bar typed as a pipe becomes the bar;
        // a colon after a letter becomes the breath sign, elsewhere it stays.
        assert_eq!(s("Deva").normalize("क़ानून | दुःख: 10:30"), "क\u{093C}ानून \u{0964} दुःख\u{0903} 10:30");
        assert_eq!(s("Gujr").normalize("દુ\u{200D}ખ\u{00A0}છે\u{0AE4} “હા”"), "દુખ છે\u{0964} \"હા\"");
        assert_eq!(s("Beng").normalize("\u{09C7}\u{09BE}"), "\u{09CB}");
        assert_eq!(s("Mlym").normalize("\u{0D28}\u{0D4D}\u{200D}"), "\u{0D7B}");
        assert_eq!(s("Guru").normalize("\u{0A05}\u{0A3E}"), "\u{0A06}");
    }
}
