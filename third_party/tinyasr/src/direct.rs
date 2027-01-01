//! One-pass recognition of a single utterance (added by Ojas; not in upstream tinyasr).
//!
//! For callers that already cut the audio into utterances (a voice assistant with its own end-pointer): the
//! recording goes through the recognizer once, with the same padding the full-context pass gets, and the words come
//! back. No voice-activity model runs, no pauses are cut, and the end-of-turn head is not asked, so the closing mark
//! is whatever the model wrote (the recording's own sentence ends are unchanged). The words are the ones the
//! full-context pass writes for a recording that holds one sentence piece; where a recording holds several
//! sentences or long pauses, [`crate::Transcription`] decides the pieces and is the right tool.

use alloc::string::String;
use alloc::vec::Vec;

use crate::session::{CAP, FR, TAIL};
use crate::text::{balance_quotes, cap, show_quotes, spans, units};
use crate::{Models, Word};

impl Models {
    /// Recognize one utterance: 16 kHz mono samples, at most 20 s, in language `lang`; `beam` as in
    /// [`crate::Transcription::new`]. Words carry times in seconds from the start of `pcm`.
    pub fn recognize_utterance(&self, pcm: &[f32], lang: &str, beam: usize) -> Result<Vec<Word>, String> {
        let lang = self.one_lang(lang)?;
        if pcm.len() as i64 > CAP {
            return Err(String::from("an utterance is at most 20 s; use Transcription for longer recordings"));
        }
        let mut x = Vec::with_capacity(pcm.len() + FR as usize + TAIL);
        x.extend_from_slice(pcm);
        let rem = x.len() % FR as usize;
        if rem != 0 {
            x.resize(x.len() + FR as usize - rem, 0.0);
        }
        x.resize(x.len() + TAIL, 0.0);
        let tk = self.with_threads(|| self.asr.full(&x, lang, beam.max(1), false, None));
        let mut ws = crate::text::words(&self.asr.pieces, &tk, 0.0);
        if let Some(first) = ws.first_mut() {
            first.w = cap(&first.w);
        }
        let ws = units(balance_quotes(ws), self.asr.langs[lang].units);
        let sp = spans(&ws, 0.0, |_| None);
        Ok(ws
            .into_iter()
            .zip(sp)
            .map(|(w, (start, end))| Word { text: show_quotes(w.w, &self.asr.langs[lang]), start, end, join: w.join })
            .collect())
    }
}
