//! Rumik-OSS-1 text to speech (`ojas tts-llm <rumik dir>`): the language model writes the speech as
//! flattened Mimi codec tokens, eight per frame in codebook order; frames are decoded by the Mimi
//! decoder in pieces as they complete, the decoder keeping its state between pieces, so the first sound
//! is out after a few frames and a stop lands within one token step.
//!
//! The model's weights are CC BY-NC 4.0 (non-commercial, evaluation use); the codec is CC BY 4.0. Everything
//! model-specific lives in this file, `ojas-cuda`'s `tts_llm` (the Cohere-style block) and the `config.json`
//! it reads, so the model can be replaced.

use crate::tts_llm::StreamStats;
use anyhow::{ensure, Context, Result};
use std::path::Path;
use std::time::Instant;

/// The token layout of the checkpoint, from its `config.json`.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub first_unit: usize,
    pub last_unit: usize,
    pub audio_end: usize,
    pub quantizers: usize,
}

impl Layout {
    pub fn load(dir: &Path) -> Result<Layout> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        let n = |k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("config.json: {k}"));
        Ok(Layout { first_unit: n("first_unit_id")?, last_unit: n("last_unit_id")?, audio_end: n("audio_end_token_id")?, quantizers: n("num_quantizers")? })
    }

    /// The ids the output head covers: the audio units up to and including the end token.
    pub fn head(&self) -> (usize, usize) {
        (self.first_unit, self.audio_end + 1 - self.first_unit)
    }
}

/// Regroups the tokens as the reference does: a token must continue the round robin of codebooks; one
/// that does not drops the partial frame (and starts a new one if it is the first codebook's), so a stray
/// token costs one frame, not the rest of the speech.
pub struct Frames {
    layout: Layout,
    frame: Vec<i32>,
}

impl Frames {
    pub fn new(layout: Layout) -> Frames {
        Frames { layout, frame: vec![] }
    }

    /// Takes a token; returns the frame it completes.
    pub fn push(&mut self, tok: usize) -> Option<Vec<i32>> {
        let l = self.layout;
        if !(l.first_unit..=l.last_unit).contains(&tok) {
            self.frame.clear();
            return None;
        }
        let (code, q) = ((tok - l.first_unit) / l.quantizers, (tok - l.first_unit) % l.quantizers);
        if q == self.frame.len() {
            self.frame.push(code as i32);
            if self.frame.len() == l.quantizers {
                return Some(std::mem::take(&mut self.frame));
            }
        } else {
            self.frame = if q == 0 { vec![code as i32] } else { vec![] };
        }
        None
    }
}

/// Speak `ids`: generate the audio tokens and hand the waveform to `sink` in pieces, the first after `chunk0`
/// frames and later ones every `chunk` frames. `cancel` is read before every token and `sink` returning false also
/// ends the run.
#[cfg(feature = "cuda")]
pub fn stream_rumik(
    llm: &mut ojas_cuda::tts_llm::TtsLlm,
    mimi: &ojas_cuda::mimi::CudaMimi,
    layout: Layout,
    ids: &[usize],
    sp: &ojas_cuda::tts_llm::Sampling,
    max_new: usize,
    frames_cfg: (usize, usize),
    cancel: &std::sync::atomic::AtomicBool,
    sink: &mut dyn FnMut(&[f32]) -> bool,
) -> Result<StreamStats> {
    use std::sync::atomic::Ordering;
    let (chunk0, chunk) = frames_cfg;
    let t1 = Instant::now();
    llm.prefill(ids, sp)?;
    let prefill = t1.elapsed().as_secs_f64();
    crate::tts_llm::probe_mark("rumik");
    let mut st = mimi.new_state()?;
    let mut asm = Frames::new(layout);
    let mut pending: Vec<Vec<i32>> = vec![];
    let (mut first, mut n_tok, mut stopped, mut sent) = (None, 0usize, false, false);
    let mut flush = |pending: &mut Vec<Vec<i32>>, st: &mut ojas_cuda::mimi::CudaMimiState| -> Result<bool> {
        if pending.is_empty() {
            return Ok(true);
        }
        let codes: Vec<Vec<i32>> = (0..layout.quantizers).map(|q| pending.iter().map(|f| f[q]).collect()).collect();
        pending.clear();
        let pcm = mimi.decode_chunk(st, &codes)?;
        Ok(sink(&pcm))
    };
    loop {
        if cancel.load(Ordering::Relaxed) {
            stopped = true;
            break;
        }
        let tok = crate::tts_llm::probe_step(llm, sp)? as usize;
        n_tok += 1;
        let end = tok == layout.audio_end || n_tok >= max_new;
        if let Some(f) = asm.push(tok) {
            pending.push(f);
        }
        let want = if sent { chunk } else { chunk0 };
        if !end && pending.len() >= want {
            let keep = flush(&mut pending, &mut st)?;
            sent = true;
            first.get_or_insert(t1.elapsed().as_secs_f64());
            if !keep {
                stopped = true;
                break;
            }
        }
        if end {
            break;
        }
    }
    if !stopped && !pending.is_empty() {
        flush(&mut pending, &mut st)?;
        first.get_or_insert(t1.elapsed().as_secs_f64());
    }
    ensure!(n_tok > 0, "no token was written");
    Ok(StreamStats { prefill, tokens: n_tok, first_audio: first, stopped })
}

/// The speaker name as the model's prompt spells it (`ira` is `Ira`).
pub fn speaker_name(voice: Option<&str>) -> String {
    let v = voice.unwrap_or("Ira");
    let mut c = v.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: Layout = Layout { first_unit: 100, last_unit: 100 + 8 * 4 - 1, audio_end: 140, quantizers: 8 };

    fn tok(code: usize, q: usize) -> usize {
        100 + code * 8 + q
    }

    #[test]
    fn frames_follow_the_round_robin() {
        let mut f = Frames::new(L);
        let mut got = vec![];
        for q in 0..8 {
            got.extend(f.push(tok(3, q)));
        }
        assert_eq!(got, vec![vec![3; 8]]);
    }

    #[test]
    fn a_stray_token_costs_one_frame() {
        let mut f = Frames::new(L);
        let mut got = vec![];
        for q in 0..4 {
            got.extend(f.push(tok(1, q)));
        }
        got.extend(f.push(7)); // text id: resync
        for q in 0..8 {
            got.extend(f.push(tok(2, q)));
        }
        assert_eq!(got, vec![vec![2; 8]]);
        // off the round robin but a first codebook: a new frame starts
        for q in 0..3 {
            f.push(tok(1, q));
        }
        let mut again = vec![];
        for q in 0..8 {
            again.extend(f.push(tok(3, q)));
        }
        assert_eq!(again, vec![vec![3; 8]]);
    }

    #[test]
    fn speakers_are_capitalised() {
        assert_eq!(speaker_name(Some("zOYA")), "Zoya");
        assert_eq!(speaker_name(None), "Ira");
    }
}
