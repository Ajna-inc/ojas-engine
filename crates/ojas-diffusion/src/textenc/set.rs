//! Text encoders made of several files, put together as the families that read them take them: FLUX.1's CLIP-L and
//! T5-XXL, SD3's CLIP-L, CLIP-bigG and T5-XXL, SDXL's two CLIP towers, and the single CLIP towers of SD 1.5 and SDXL's
//! refiner.
//!
//! The rows and the pooled vector are what the reference implementation, `SD3ClipModel` and `SDXLClipModel` return for a
//! prompt. The towers and the T5 stack run behind [`Parts`], so that the reference on the host and the one on the card
//! share this assembly.

use anyhow::{ensure, Context, Result};
use ojas_tokenize::ClipTokenizer;

use super::clip::{Encoded, Tap, END, SD15, SDXL};

/// Width SD3 pads CLIP's rows to, and so the width of a T5-XXL row.
pub const SD3_WIDTH: usize = 4096;
/// CLIP-L's pooled width and CLIP-bigG's.
pub const POOLED_L: usize = 768;
pub const POOLED_G: usize = 1280;

/// How the files of an encoder are put together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recipe {
    /// CLIP-L alone, as SD 1.5 reads it: the last state through the final norm, the pooled state not projected (the reference pipeline's SD1CheckpointClipModel).
    ClipL,
    /// CLIP-bigG alone, as SDXL's refiner reads it: the next-to-last state, the pooled state projected.
    ClipG,
    /// FLUX.1: T5-XXL's rows, CLIP-L's pooled state (not projected).
    Flux1,
    /// SD3 and SD3.5: CLIP-L's and bigG's next-to-last states side by side, padded to 4096 and followed by T5-XXL's rows;
    /// the pooled vector is CLIP-L's (not projected) and bigG's side by side. Any of the three may be left out.
    Sd3,
    /// SDXL: CLIP-L's and bigG's next-to-last states side by side, bigG's pooled state.
    Sdxl,
}

impl Recipe {
    pub fn name(self) -> &'static str {
        match self {
            Recipe::ClipL => "clip-l",
            Recipe::ClipG => "clip-g",
            Recipe::Flux1 => "flux1",
            Recipe::Sd3 => "sd3",
            Recipe::Sdxl => "sdxl",
        }
    }

    pub fn from_name(name: &str) -> Option<Recipe> {
        [Recipe::ClipL, Recipe::ClipG, Recipe::Flux1, Recipe::Sd3, Recipe::Sdxl].into_iter().find(|r| r.name() == name)
    }

    /// The target of the T5 stack in this recipe.
    pub fn t5_target(self) -> Option<super::Target> {
        match self {
            Recipe::Flux1 => Some(super::Target::Flux1),
            Recipe::Sd3 => Some(super::Target::Sd3T5),
            _ => None,
        }
    }

    /// The parts a file may be, and which of them are needed.
    pub fn needs(self) -> &'static [Role] {
        match self {
            Recipe::ClipL => &[Role::L],
            Recipe::ClipG => &[Role::G],
            Recipe::Flux1 => &[Role::L, Role::T5],
            Recipe::Sd3 => &[],
            Recipe::Sdxl => &[Role::L, Role::G],
        }
    }

    pub fn allows(self, role: Role) -> bool {
        match self {
            Recipe::ClipL => role == Role::L,
            Recipe::ClipG => role == Role::G,
            Recipe::Flux1 => role != Role::G,
            Recipe::Sd3 => true,
            Recipe::Sdxl => role != Role::T5,
        }
    }

    /// The layer read from a tower and whether its pooled state is projected.
    fn tower(self, role: Role) -> (Tap, bool) {
        match (self, role) {
            (Recipe::ClipL, _) | (Recipe::Flux1, _) => (SD15, false),
            (_, Role::G) => (SDXL, true),
            _ => (SDXL, false),
        }
    }
}

/// A file's part in an encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// CLIP-L: 768 wide
    L,
    /// CLIP-bigG: 1280 wide
    G,
    /// T5-XXL
    T5,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::L => "CLIP-L",
            Role::G => "CLIP-G",
            Role::T5 => "T5-XXL",
        }
    }

    /// The tower of a CLIP file of this width.
    pub fn of_width(d: usize) -> Option<Role> {
        match d {
            POOLED_L => Some(Role::L),
            POOLED_G => Some(Role::G),
            _ => None,
        }
    }

    /// The token that fills a window: CLIP-L's own end token, bigG's zero.
    pub fn pad(self) -> u32 {
        if self == Role::L {
            END
        } else {
            0
        }
    }
}

/// What each part of an encoder reads. SD3's node takes three prompts; the others give one prompt to every part.
#[derive(Clone, Copy, Debug)]
pub struct Prompts<'a> {
    pub l: &'a str,
    pub g: &'a str,
    pub t5: &'a str,
}

impl<'a> Prompts<'a> {
    pub fn same(text: &'a str) -> Self {
        Prompts { l: text, g: text, t5: text }
    }
}

/// The towers and the stack of an encoder.
pub trait Parts {
    fn has(&self, role: Role) -> bool;
    fn tokenizer(&self) -> Result<&ClipTokenizer>;
    /// One window of CLIP tokens through the tower of `role`.
    fn clip(&mut self, role: Role, ids: &[u32], tap: Tap, project: bool) -> Result<Encoded>;
    /// T5-XXL's rows of a prompt, `[rows][width]`, and the width.
    fn t5(&mut self, text: &str) -> Result<(Vec<f32>, usize)>;
}

/// What an encoder gives the model: rows `[rows][width]`, the rows the attention may read, the pooled vector.
#[derive(Clone, Debug, PartialEq)]
pub struct Conditioning {
    pub data: Vec<f32>,
    pub rows: usize,
    pub width: usize,
    pub attended: usize,
    pub pooled: Vec<f32>,
}

/// A tower's states for a prompt: every window, one after the other, and the pooled state of the first.
struct Tower {
    rows: Vec<f32>,
    d: usize,
    pooled: Vec<f32>,
}

impl Tower {
    fn tokens(&self) -> usize {
        self.rows.len() / self.d
    }
}

fn tower(parts: &mut dyn Parts, role: Role, recipe: Recipe, text: &str) -> Result<Tower> {
    let (tap, project) = recipe.tower(role);
    let windows = parts.tokenizer()?.prompt(text, role.pad())?;
    let (mut rows, mut pooled, mut d) = (Vec::new(), Vec::new(), 0);
    for (i, window) in windows.iter().enumerate() {
        let ids: Vec<u32> = window.iter().map(|t| t.0).collect();
        let mut e = parts.clip(role, &ids, tap, project)?;
        d = e.hidden.len() / ids.len();
        if i == 0 {
            pooled = std::mem::take(&mut e.pooled);
        }
        if window.iter().any(|t| t.1 != 1.0) {
            // a weight moves a row away from an empty prompt's: the start and end tokens, then padding
            let mut empty = vec![role.pad(); ids.len()];
            (empty[0], empty[1]) = (END - 1, END);
            let empty = parts.clip(role, &empty, tap, project)?.hidden;
            for ((row, base), t) in e.hidden.chunks_exact_mut(d).zip(empty.chunks_exact(d)).zip(window) {
                if t.1 != 1.0 {
                    row.iter_mut().zip(base).for_each(|(v, b)| *v = (*v - b) * t.1 + b);
                }
            }
        }
        rows.extend(e.hidden);
    }
    Ok(Tower { rows, d, pooled })
}

/// Two towers' states for prompts of different lengths: the shorter is followed by windows of an empty prompt, as the
/// SD3 and SDXL text nodes do, so that both give the same number of rows.
fn balance(parts: &mut dyn Parts, recipe: Recipe, a: &mut Tower, role_a: Role, b: &mut Tower, role_b: Role) -> Result<()> {
    let (na, nb) = (a.tokens(), b.tokens());
    for (short, role, have, want) in [(a, role_a, na, nb), (b, role_b, nb, na)] {
        if have < want {
            let empty = tower(parts, role, recipe, "")?;
            while short.tokens() < want {
                short.rows.extend_from_slice(&empty.rows);
            }
        }
    }
    Ok(())
}

/// `recipe`'s conditioning for `prompts`.
pub fn compose(recipe: Recipe, parts: &mut dyn Parts, prompts: &Prompts) -> Result<Conditioning> {
    for role in recipe.needs() {
        ensure!(parts.has(*role), "{} needs a {} file", recipe.name(), role.name());
    }
    for role in [Role::L, Role::G, Role::T5] {
        ensure!(!parts.has(role) || recipe.allows(role), "{} takes no {} file", recipe.name(), role.name());
    }
    let (l, g) = (parts.has(Role::L), parts.has(Role::G));
    let one = |t: Tower| Conditioning { rows: t.tokens(), attended: t.tokens(), width: t.d, pooled: t.pooled, data: t.rows };
    match recipe {
        Recipe::ClipL => Ok(one(tower(parts, Role::L, recipe, prompts.l)?)),
        Recipe::ClipG => Ok(one(tower(parts, Role::G, recipe, prompts.g)?)),
        Recipe::Flux1 => {
            let (rows, width) = parts.t5(prompts.t5)?;
            let pooled = tower(parts, Role::L, recipe, prompts.l)?.pooled;
            ensure!(width > 0 && rows.len() % width == 0, "T5 rows of an odd shape");
            let n = rows.len() / width;
            Ok(Conditioning { data: rows, rows: n, width, attended: n, pooled })
        }
        Recipe::Sdxl => {
            let (mut lt, mut gt) = (tower(parts, Role::L, recipe, prompts.l)?, tower(parts, Role::G, recipe, prompts.g)?);
            balance(parts, recipe, &mut lt, Role::L, &mut gt, Role::G)?;
            let n = lt.tokens().min(gt.tokens());
            let width = lt.d + gt.d;
            let data = (0..n).flat_map(|i| lt.rows[i * lt.d..(i + 1) * lt.d].iter().chain(&gt.rows[i * gt.d..(i + 1) * gt.d])).copied().collect();
            Ok(Conditioning { data, rows: n, width, attended: n, pooled: gt.pooled })
        }
        Recipe::Sd3 => {
            ensure!(l || g || parts.has(Role::T5), "an SD3 encoder needs at least one file");
            let (mut lt, mut gt) = (l.then(|| tower(parts, Role::L, recipe, prompts.l)).transpose()?, g.then(|| tower(parts, Role::G, recipe, prompts.g)).transpose()?);
            if let (Some(a), Some(b)) = (&mut lt, &mut gt) {
                balance(parts, recipe, a, Role::L, b, Role::G)?;
            } else if lt.is_some() || gt.is_some() {
                // the node pads the prompts' windows whichever files are loaded: a lone tower still follows the other's count
                let (t, role, other, other_role) = match (&mut lt, &mut gt) {
                    (Some(t), None) => (t, Role::L, prompts.g, Role::G),
                    (None, Some(t)) => (t, Role::G, prompts.l, Role::L),
                    _ => unreachable!(),
                };
                let want = parts.tokenizer()?.prompt(other, other_role.pad())?.len() * ojas_tokenize::clip::WINDOW;
                if t.tokens() < want {
                    let empty = tower(parts, role, recipe, "")?;
                    while t.tokens() < want {
                        t.rows.extend_from_slice(&empty.rows);
                    }
                }
            }
            let mut data = Vec::new();
            let mut rows = 0;
            if lt.is_some() || gt.is_some() {
                let n = match (&lt, &gt) {
                    (Some(a), Some(b)) => a.tokens().min(b.tokens()),
                    (Some(t), None) | (None, Some(t)) => t.tokens(),
                    _ => unreachable!(),
                };
                for i in 0..n {
                    let at = data.len();
                    // bigG without CLIP-L starts after the 768 values CLIP-L would take
                    if let (None, Some(_)) = (&lt, &gt) {
                        data.resize(at + POOLED_L, 0.0);
                    }
                    if let Some(t) = &lt {
                        data.extend_from_slice(&t.rows[i * t.d..(i + 1) * t.d]);
                    }
                    if let Some(t) = &gt {
                        data.extend_from_slice(&t.rows[i * t.d..(i + 1) * t.d]);
                    }
                    ensure!(data.len() - at <= SD3_WIDTH, "CLIP rows wider than {SD3_WIDTH}");
                    data.resize(at + SD3_WIDTH, 0.0);
                }
                rows = n;
            }
            if parts.has(Role::T5) {
                let (t5, width) = parts.t5(prompts.t5)?;
                ensure!(width == SD3_WIDTH, "T5 rows {width} wide, SD3 reads {SD3_WIDTH}");
                rows += t5.len() / width;
                data.extend(t5);
            }
            let mut pooled = lt.map_or_else(|| vec![0.0; POOLED_L], |t| t.pooled);
            pooled.extend(gt.map_or_else(|| vec![0.0; POOLED_G], |t| t.pooled));
            Ok(Conditioning { data, rows, width: SD3_WIDTH, attended: rows, pooled })
        }
    }
}

/// The reference: the files of an encoder run on the host.
pub struct HostSet {
    clip: [Option<crate::source::Source>; 2],
    t5: Option<(super::weights::Weights, ojas_tokenize::Unigram, super::Target)>,
    tokenizer: Option<ClipTokenizer>,
}

impl HostSet {
    /// `files` are the paths of the encoder's files; `merges` CLIP's list of merges and `spiece` the T5 SentencePiece
    /// model, if the T5 file carries none.
    pub fn open(recipe: Recipe, files: &[&str], merges: Option<&str>, spiece: Option<&str>) -> Result<HostSet> {
        use ojas_formats::safetensors::SafeIndex;
        let mut set = HostSet { clip: [None, None], t5: None, tokenizer: merges.map(ClipTokenizer::open).transpose()? };
        for path in files {
            let file = std::sync::Arc::new(SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?);
            let has = |n: &str| file.contains(n);
            if has("shared.weight") {
                let weights = super::weights::Weights::open(path)?;
                let unigram = if weights.has_spiece() { weights.spiece()? } else { super::weights::Weights::spiece_file(spiece.context("a T5 file with no SentencePiece model needs one")?)? };
                ensure!(set.t5.is_none(), "two T5 files");
                set.t5 = Some((weights, unigram, recipe.t5_target().context("this recipe takes no T5 file")?));
            } else {
                let w = super::clip::source(file.clone(), "")?;
                let role = Role::of_width(super::clip::shape(&w)?.d).with_context(|| format!("{path} is neither CLIP-L nor CLIP-bigG"))?;
                let slot = &mut set.clip[(role == Role::G) as usize];
                ensure!(slot.is_none(), "two {} files", role.name());
                *slot = Some(w);
            }
        }
        Ok(set)
    }
}

impl Parts for HostSet {
    fn has(&self, role: Role) -> bool {
        match role {
            Role::L => self.clip[0].is_some(),
            Role::G => self.clip[1].is_some(),
            Role::T5 => self.t5.is_some(),
        }
    }

    fn tokenizer(&self) -> Result<&ClipTokenizer> {
        self.tokenizer.as_ref().context("no merges.txt was given to read prompts with")
    }

    fn clip(&mut self, role: Role, ids: &[u32], tap: Tap, project: bool) -> Result<Encoded> {
        let w = self.clip[(role == Role::G) as usize].as_ref().with_context(|| format!("no {} file", role.name()))?;
        super::clip::encode_with(w, ids, tap, project)
    }

    fn t5(&mut self, text: &str) -> Result<(Vec<f32>, usize)> {
        let (weights, unigram, target) = self.t5.as_ref().context("no T5 file")?;
        let p = super::prompt(*target, &super::Tokenizer::Umt5(unigram), text)?;
        Ok((super::reference::encode(weights, *target, &p)?, weights.shape.d))
    }
}
