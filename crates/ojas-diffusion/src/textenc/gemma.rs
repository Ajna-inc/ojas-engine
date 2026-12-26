//! Gemma stacks as the reference implementation runs them for text conditioning: Gemma-2 2B (Lumina-Image 2) and
//! Gemma 3 (4B, 12B). This is the part that is not the forward pass: the SentencePiece
//! tokenizer with the reference implementation's own handling of special tokens and weights, which rows attention
//! reads, the rotary tables and the layer plan. [`super::reference::gemma`] is the forward
//! pass on the CPU.
//!
//! What the reference implementation's configuration gives (no soft caps, which the released Gemma-2 has):
//!
//! * Gemma-2: attention over the whole prefix in every layer, rotary base 1e4, heads of 256,
//!   no norms on queries and keys.
//! * Gemma 3: norms (with the `+1`) on each head's queries and keys, rotary base 1e6 with the
//!   positions divided by 8 in the global layers, 1e4 in the local ones, which see 1024 keys
//!   each; every sixth layer (the 6th, 12th, ...) is global.
//! * Both: embeddings times `sqrt(d)`, four norms a block (each with the `+1`), a GeGLU with the
//!   tanh GELU, queries scaled by `1 / sqrt(head width)`.

use anyhow::{ensure, Result};
use ojas_tokenize::SpmBpe;

use super::tokens::{plain, weighted};
use super::{Prompt, Target, MAX_TOKENS};

/// The start-of-sequence token; also what the reference implementation's empty prompt starts with.
pub const BOS: u32 = 2;
/// The padding token.
pub const PAD: u32 = 0;
/// Rows LTX pads a Gemma 3 prompt to, on the left.
pub const LTX_ROWS: usize = 1024;
/// Keys a local layer of Gemma 3 reads.
pub const WINDOW: usize = 1024;
/// A Gemma 3 layer `l` is global when `l % PATTERN == PATTERN - 1`.
pub const PATTERN: usize = 6;

/// How a layer attends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerPlan {
    /// Keys read, counting the query's own: 0 is all of the prefix.
    pub window: usize,
    pub theta: f64,
    /// The positions are divided by this.
    pub scale: f64,
}

/// The layer plan of a stack; `gemma3` says whether it has norms on queries and keys.
/// `window` is the local layers' window and `pattern` the period of the global ones, which
/// are the file's own (1024 and 6) except in tests.
pub fn layer_plan(gemma3: bool, layer: usize, window: usize, pattern: usize) -> LayerPlan {
    if !gemma3 {
        return LayerPlan { window: 0, theta: 1e4, scale: 1.0 };
    }
    if layer % pattern == pattern - 1 {
        LayerPlan { window: 0, theta: 1e6, scale: 8.0 }
    } else {
        LayerPlan { window, theta: 1e4, scale: 1.0 }
    }
}

/// Rotary angles of `rows` positions, `(cos, sin)` as `[rows][hd / 2]`, split-half. The
/// frequencies are in f32 and divided by `scale` there, as the reference computes them.
pub fn rotary(rows: usize, hd: usize, theta: f64, scale: f64) -> (Vec<f32>, Vec<f32>) {
    let freq: Vec<f32> = (0..hd / 2)
        .map(|j| {
            let f = 1.0 / (theta as f32).powf((2 * j) as f32 / hd as f32);
            f / scale as f32
        })
        .collect();
    (0..rows).flat_map(|p| freq.iter().map(move |f| (p as f32 * f).sin_cos())).map(|(s, c)| (c, s)).unzip()
}

/// The reference implementation's SentencePiece wrapper and the Gemma tokenizers around it.
pub struct GemmaTokenizer {
    spm: SpmBpe,
}

impl GemmaTokenizer {
    pub fn new(spm: SpmBpe) -> GemmaTokenizer {
        GemmaTokenizer { spm }
    }

    /// The tokenizer the weight file carries (`spiece_model`).
    pub fn from_model(bytes: &[u8]) -> Result<GemmaTokenizer> {
        Ok(GemmaTokenizer::new(SpmBpe::from_spm(bytes).ok_or_else(|| anyhow::anyhow!("spiece_model is not a SentencePiece model of the BPE kind"))?))
    }

    /// The strings the reference implementation replaces by an id before SentencePiece sees the text.
    fn specials(target: Target) -> &'static [(&'static str, u32)] {
        match target {
            Target::Lumina2 => &[("<end_of_turn>", 107)],
            _ => &[("<image_soft_token>", 262144), ("<end_of_turn>", 106)],
        }
    }

    /// `SPieceTokenizer.__call__`: the ids of `text` with a start token when no special
    /// string is in it, and without one when there is (the parts are encoded on their own).
    fn call(&self, target: Target, text: &str) -> Vec<u32> {
        let specials = Self::specials(target);
        if !specials.iter().any(|(s, _)| text.contains(s)) {
            let mut ids = vec![BOS];
            ids.extend(self.spm.encode(text));
            return ids;
        }
        let mut ids = Vec::new();
        let mut rest = text;
        loop {
            // the earliest special string, the longest of those starting there
            let hit = specials.iter().filter_map(|(s, id)| rest.find(s).map(|at| (at, s.len(), *id))).min_by_key(|&(at, len, _)| (at, usize::MAX - len));
            let Some((at, len, id)) = hit else { break };
            if at > 0 {
                ids.extend(self.spm.encode(&rest[..at]));
            }
            ids.push(id);
            rest = &rest[at + len..];
        }
        if !rest.is_empty() {
            ids.extend(self.spm.encode(rest));
        }
        ids
    }

    /// What the reference implementation's `SDTokenizer` makes of `text` for a Gemma encoder: each weighted run is
    /// tokenized on its own and loses its first token (the start token, or, when the run holds a
    /// special string, whatever came first), and one start token leads them all.
    pub fn prompt(&self, target: Target, text: &str) -> Result<Prompt> {
        let unescaped = plain(text)?;
        let mut runs = Vec::new();
        if target == Target::Lumina2 {
            let escaped = text.replace("\\)", "\0\x01").replace("\\(", "\0\x02");
            weighted(&escaped, 1.0, &mut runs);
        } else {
            // the Gemma 3 tokenizers read no weights: parentheses are text
            runs.push((unescaped, 1.0));
        }
        let (mut ids, mut weights) = (vec![BOS], vec![1.0f32]);
        for (run, w) in runs {
            let run = run.replace("\0\x01", ")").replace("\0\x02", "(");
            if run.is_empty() {
                continue;
            }
            let tokens = self.call(target, &run);
            let kept = tokens.get(1..).unwrap_or(&[]);
            weights.extend(std::iter::repeat_n(w as f32, kept.len()));
            ids.extend_from_slice(kept);
        }
        let mut start = 0;
        if target == Target::Gemma3All && ids.len() < LTX_ROWS {
            start = LTX_ROWS - ids.len();
            ids.splice(0..0, std::iter::repeat_n(PAD, start));
            weights.splice(0..0, std::iter::repeat_n(1.0, start));
        }
        ensure!(ids.len() <= MAX_TOKENS, "a prompt of {} tokens is longer than {MAX_TOKENS}", ids.len());
        // attention reads everything up to the first padding token after the text: the reference implementation
        // treats it as the end of the prompt and masks it and what follows
        let real = ids.iter().enumerate().skip(start).find(|&(i, &t)| t == PAD && i >= start).map_or(ids.len(), |(i, _)| i);
        let weighted = weights.iter().any(|&w| w != 1.0);
        ensure!(!weighted || target != Target::Gemma3All, "weighted prompts are not supported for {}", target.name());
        let rows = ids.len();
        Ok(Prompt { ids, real, from: 0, rows, weights: weighted.then_some(weights), start })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_and_global_layers_alternate_in_gemma3_and_do_not_in_gemma2() {
        let g3: Vec<usize> = (0..12).filter(|&l| layer_plan(true, l, 1024, 6).window == 0).collect();
        assert_eq!(g3, [5, 11]);
        assert!((0..8).all(|l| layer_plan(false, l, 1024, 6) == LayerPlan { window: 0, theta: 1e4, scale: 1.0 }));
        assert_eq!(layer_plan(true, 5, 1024, 6).scale, 8.0);
    }

    #[test]
    fn rotary_divides_the_positions() {
        let (c1, _) = rotary(16, 8, 1e6, 8.0);
        let (c2, _) = rotary(4, 8, 1e6, 1.0);
        // position 8 scaled is position 1 unscaled
        assert!(c1[8 * 4..9 * 4].iter().zip(&c2[4..8]).all(|(a, b)| (a - b).abs() < 1e-6));
    }

    use crate::rel_l2;
    use crate::textenc::weights::Weights;
    use crate::textenc::{arrange, reference, Tokenizer};
    use ojas_formats::safetensors::SafeTensors;

    /// What the reference implementation made of prompts on the files of `tools/gemma/reference.py` (`OJAS_GEMMA_REF`):
    /// its token ids, and its hidden states against this reference on the CPU.
    #[test]
    fn host_reference_matches_reference() {
        let Ok(dir) = std::env::var("OJAS_GEMMA_REF") else { return };
        let mut wrong = Vec::new();
        for (name, target) in [("lumina2", Target::Lumina2), ("lumina2-int8", Target::Lumina2), ("gemma3", Target::Gemma3), ("gemma3-all", Target::Gemma3All)] {
            let w = Weights::open(&format!("{dir}/{name}.safetensors")).unwrap();
            let tokenizer = w.gemma_spiece().unwrap();
            let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap()).unwrap();
            let outputs = SafeTensors::open(&format!("{dir}/{name}.out.safetensors")).unwrap();
            let mut kept = 0;
            for (i, case) in cases.as_array().unwrap().iter().enumerate() {
                let text = case["prompt"].as_str().unwrap();
                let p = crate::textenc::prompt(target, &Tokenizer::Gemma(&tokenizer), text).unwrap();
                let ids: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
                if p.ids != ids {
                    wrong.push(format!("{name} prompt {i}: ids {:?} != {:?}", &p.ids[..p.ids.len().min(12)], &ids[..ids.len().min(12)]));
                    continue;
                }
                let weights: Vec<f32> = case["weights"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
                let mine = p.weights.clone().unwrap_or_else(|| vec![1.0; ids.len()]);
                assert!(mine.iter().zip(&weights).all(|(a, b)| (a - b).abs() < 1e-6), "{name} prompt {i}: weights");
                let mask: Vec<u64> = case["mask"].as_array().map(|m| m.iter().map(|v| v.as_u64().unwrap()).collect()).unwrap_or_default();
                if !mask.is_empty() {
                    let attended = mask.iter().sum::<u64>() as usize;
                    assert_eq!(p.real - p.start, attended, "{name} prompt {i}: attended rows");
                }
                if case.get("encoded").is_none() {
                    continue;
                }
                let want = outputs.f32(&format!("out{kept}")).unwrap();
                kept += 1;
                let got = reference::encode(&w, target, &p).unwrap();
                assert_eq!(got.len(), want.len(), "{name} prompt {i}");
                // the rows of left padding are whatever attention made of them
                let width = got.len() / p.rows;
                let err = rel_l2(&got[p.start * width..], &want[p.start * width..]);
                println!("{name} prompt {i}: {} tokens, rel-L2 {err:.2e}", ids.len());
                if !(err < 2e-3) {
                    wrong.push(format!("{name} prompt {i}: rel-L2 {err}"));
                }
                // the arrangement is the model's own
                let _ = arrange;
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
