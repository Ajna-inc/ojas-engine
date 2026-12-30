//! Text encoders of several files on the card: CLIP-L, CLIP-bigG and T5-XXL put together as
//! `ojas_diffusion::textenc::set` describes (FLUX.1, SD3, SDXL). The reference is the same assembly over the host's
//! towers.

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use ojas_diffusion::source::Source;
use ojas_diffusion::textenc::clip::{self as host, Encoded, Tap};
use ojas_diffusion::textenc::set::{compose, Conditioning, Parts, Prompts, Recipe, Role};
use ojas_diffusion::textenc::{prompt, Tokenizer};
use ojas_formats::safetensors::SafeIndex;
use ojas_tokenize::{ClipTokenizer, Unigram};

use crate::clip::ClipText;
use crate::ltx::LtxGpu;
use crate::textenc::TextEncoder;

/// What a checkpoint's text encoders' names start with.
const EMBEDDED: &str = "text_encoders.";

/// The files of one encoder, opened. The CLIP towers are on the card; the T5 stack is read from its file as the
/// single-file encoders are.
pub struct TextSet {
    pub recipe: Recipe,
    clip: [Option<(Source, ClipText)>; 2],
    pub t5: Option<(TextEncoder, Unigram)>,
    tokenizer: Option<ClipTokenizer>,
}

impl TextSet {
    /// `merges` is CLIP's list of merges (`merges.txt`), `spiece` the T5 SentencePiece model for a T5 file that has none.
    pub fn open(ltx: &LtxGpu, recipe: Recipe, files: &[&str], merges: Option<&str>, spiece: Option<&str>) -> Result<TextSet> {
        ensure!(!files.is_empty(), "no text encoder files");
        let mut set = TextSet { recipe, clip: [None, None], t5: None, tokenizer: merges.map(ClipTokenizer::open).transpose()? };
        for path in files {
            let file = Arc::new(SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?);
            // a checkpoint that carries its encoders (FLUX.1, SD3 with the encoders in) keeps each under its own prefix
            let embedded = file.names().any(|n| n.starts_with(EMBEDDED));
            let parts: Vec<(Role, &str)> = if embedded {
                [(Role::L, "text_encoders.clip_l.transformer."), (Role::G, "text_encoders.clip_g.transformer."), (Role::T5, "text_encoders.t5xxl.transformer.")]
                    .into_iter()
                    .filter(|(r, p)| recipe.allows(*r) && file.contains(&format!("{p}{}", if *r == Role::T5 { "shared.weight" } else { "text_model.embeddings.token_embedding.weight" })))
                    .collect()
            } else if file.contains("shared.weight") {
                vec![(Role::T5, "")]
            } else {
                let w = host::source(file.clone(), "").with_context(|| format!("{path} is not a CLIP or T5 text encoder"))?;
                let d = host::shape(&w)?.d;
                vec![(Role::of_width(d).with_context(|| format!("{path}: a CLIP text encoder {d} wide is neither CLIP-L (768) nor CLIP-bigG (1280)"))?, "")]
            };
            ensure!(!parts.is_empty(), "{path} holds no text encoder {} takes", recipe.name());
            for (role, prefix) in parts {
                ensure!(recipe.allows(role), "{} takes no {} file ({path})", recipe.name(), role.name());
                if role == Role::T5 {
                    let target = recipe.t5_target().with_context(|| format!("{} takes no T5 file ({path})", recipe.name()))?;
                    ensure!(set.t5.is_none(), "two T5 files");
                    let encoder = TextEncoder::open_prefixed(path, prefix)?;
                    ensure!(encoder.is_umt5() && target.is_t5(), "{path} is not a T5 encoder");
                    let unigram = if encoder.has_spiece() { encoder.spiece()? } else { ojas_diffusion::textenc::weights::Weights::spiece_file(spiece.context("this T5 file has no SentencePiece model: pass spiece.model in the tokenizer directory")?)? };
                    set.t5 = Some((encoder, unigram));
                } else {
                    let w = host::source(file.clone(), prefix)?;
                    let slot = &mut set.clip[(role == Role::G) as usize];
                    ensure!(slot.is_none(), "two {} files", role.name());
                    let tower = ltx.load_clip(&w)?;
                    *slot = Some((w, tower));
                }
            }
        }
        for role in recipe.needs() {
            ensure!(Parts::has(&Run { ltx, set: &mut set }, *role), "{} needs a {} file", recipe.name(), role.name());
        }
        Ok(set)
    }

    /// What the model reads for `prompts`.
    pub fn encode(&mut self, ltx: &LtxGpu, prompts: &Prompts) -> Result<Conditioning> {
        let recipe = self.recipe;
        compose(recipe, &mut Run { ltx, set: self }, prompts)
    }
}

struct Run<'a, 'g> {
    ltx: &'a LtxGpu<'g>,
    set: &'a mut TextSet,
}

impl Parts for Run<'_, '_> {
    fn has(&self, role: Role) -> bool {
        match role {
            Role::L => self.set.clip[0].is_some(),
            Role::G => self.set.clip[1].is_some(),
            Role::T5 => self.set.t5.is_some(),
        }
    }

    fn tokenizer(&self) -> Result<&ClipTokenizer> {
        self.set.tokenizer.as_ref().context("no merges.txt was given to read prompts with (put it in the tokenizer directory)")
    }

    fn clip(&mut self, role: Role, ids: &[u32], tap: Tap, project: bool) -> Result<Encoded> {
        let (w, tower) = self.set.clip[(role == Role::G) as usize].as_ref().with_context(|| format!("no {} file", role.name()))?;
        self.ltx.encode_clip_with(tower, w, ids, tap, project)
    }

    fn t5(&mut self, text: &str) -> Result<(Vec<f32>, usize)> {
        let target = self.set.recipe.t5_target().context("this recipe takes no T5 file")?;
        let (encoder, unigram) = self.set.t5.as_ref().context("no T5 file")?;
        let p = prompt(target, &Tokenizer::Umt5(unigram), text)?;
        self.ltx.encode_prompt(encoder, target, &p)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use ojas_diffusion::rel_l2;
    use ojas_formats::safetensors::SafeTensors;

    use super::*;
    use crate::CudaGpu;

    /// The sets on the card against the reference implementation, `SD3ClipModel`, `SDXLClipModel` and `SD1ClipModel`, on the
    /// files `scripts/textenc_set_reference.py` writes (`OJAS_TE_SET_REF`).
    #[test]
    #[ignore = "needs a CUDA device and OJAS_TE_SET_REF"]
    fn sets_match_comfyui_on_the_card() {
        let dir = std::env::var("OJAS_TE_SET_REF").expect("OJAS_TE_SET_REF");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
        let golden = SafeTensors::open(&format!("{dir}/golden.safetensors")).unwrap();
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let (merges, spiece) = (format!("{dir}/merges.txt"), format!("{dir}/spiece.model"));
        let mut sets: HashMap<String, TextSet> = HashMap::new();
        let mut wrong = Vec::new();
        for case in &cases {
            let name = case["case"].as_str().unwrap();
            let recipe = Recipe::from_name(case["recipe"].as_str().unwrap()).unwrap();
            let files: Vec<String> = case["files"].as_array().unwrap().iter().map(|f| format!("{dir}/{}.safetensors", f.as_str().unwrap())).collect();
            let key = format!("{}:{}", recipe.name(), files.join(","));
            if !sets.contains_key(&key) {
                let refs: Vec<&str> = files.iter().map(String::as_str).collect();
                sets.insert(key.clone(), TextSet::open(&ltx, recipe, &refs, Some(&merges), Some(&spiece)).unwrap());
            }
            let p = &case["prompts"];
            let out = sets.get_mut(&key).unwrap().encode(&ltx, &Prompts { l: p["l"].as_str().unwrap(), g: p["g"].as_str().unwrap(), t5: p["t5"].as_str().unwrap() }).unwrap();
            let shape: Vec<usize> = case["rows"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            assert_eq!((out.rows, out.width), (shape[0], shape[1]), "{name}");
            let (rows, pooled) = (rel_l2(&out.data, &golden.f32(&format!("{name}.rows")).unwrap()), rel_l2(&out.pooled, &golden.f32(&format!("{name}.pooled")).unwrap()));
            eprintln!("{name}: rows rel-L2 {rows:.2e}, pooled {pooled:.2e}");
            if rows > 2e-2 || pooled > 2e-2 {
                wrong.push(format!("{name}: rows {rows}, pooled {pooled}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
