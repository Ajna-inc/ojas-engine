//! A model's tensors in an open file, under the model's own names, with adapters added to them
//! as they are read. A layer built from a [`Source`] so never knows of an adapter: changing one
//! is reading the layers it touches again ([`Source::set_adapters`] says which).

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ojas_formats::safetensors::{SafeIndex, STensor};

use crate::lora::{Adapter, LoraFile};

/// Where a tensor of the model is in the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Place {
    pub name: String,
    /// rows of the file's tensor: several matrices may be stored as one
    pub rows: Option<Range<usize>>,
    /// the file holds the transpose
    pub turned: bool,
}

impl Place {
    pub fn whole(name: impl Into<String>) -> Self {
        Place { name: name.into(), rows: None, turned: false }
    }
}

/// A tensor's numbers, in half precision where the file has them so and nothing was added.
pub enum Values {
    Half(Vec<u8>),
    Float(Vec<f32>),
}

/// Adapters by the tensor they change, each with its strength.
pub type Patches = HashMap<String, Vec<(Arc<Adapter>, f32)>>;

pub struct Source {
    file: Arc<SafeIndex>,
    places: HashMap<String, Place>,
    patches: Patches,
}

impl Source {
    /// The tensors of `file` that `places` names.
    pub fn new(file: Arc<SafeIndex>, places: HashMap<String, Place>) -> Result<Self> {
        for (name, p) in &places {
            let shape = file.shape(&p.name)?;
            let rows = shape.first().copied().unwrap_or(1);
            ensure!(p.rows.as_ref().is_none_or(|r| r.start < r.end && r.end <= rows), "{name}: rows {:?} of {}, which is {shape:?}", p.rows, p.name);
            ensure!(!p.turned || (shape.len() == 2 && p.rows.is_none()), "{name}: the transpose of {}, which is {shape:?}", p.name);
        }
        Ok(Source { file, places, patches: Patches::new() })
    }

    /// The tensors whose names start with `prefix`, which their names here leave out.
    pub fn under(file: Arc<SafeIndex>, prefix: &str) -> Result<Self> {
        let places = file.names().filter_map(|n| Some((n.strip_prefix(prefix)?.to_string(), Place::whole(n.as_str())))).collect();
        Self::new(file, places)
    }

    fn at(&self, name: &str) -> Result<(&Place, &STensor)> {
        let p = self.places.get(name).with_context(|| format!("the file has no {name}"))?;
        Ok((p, self.file.get(&p.name).with_context(|| format!("the file has no {}", p.name))?))
    }

    pub fn place(&self, name: &str) -> Result<&Place> {
        Ok(self.at(name)?.0)
    }

    pub fn has(&self, name: &str) -> bool {
        self.places.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.places.keys().map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        let (p, t) = self.at(name)?;
        let mut shape = t.shape.clone();
        if let Some(r) = &p.rows {
            shape[0] = r.len();
        }
        if p.turned {
            shape.reverse();
        }
        Ok(shape)
    }

    /// How many of `{prefix}.0`, `{prefix}.1`, ... exist.
    pub fn count(&self, prefix: &str) -> usize {
        let dot = format!("{prefix}.");
        let seen: BTreeSet<usize> = self.names().filter_map(|n| n.strip_prefix(&dot)?.split('.').next()?.parse().ok()).collect();
        seen.iter().enumerate().take_while(|(i, &n)| *i == n).count()
    }

    fn raw(&self, name: &str) -> Result<(Vec<u8>, &str)> {
        let (p, t) = self.at(name)?;
        let bytes = match &p.rows {
            None => self.file.read_raw(&p.name)?,
            Some(r) => {
                let row = t.nbytes() / t.shape[0];
                self.file.read_slice(&p.name, r.start * row, r.len() * row)?
            }
        };
        Ok((bytes, &t.dtype))
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (b, dtype) = self.raw(name)?;
        let mut v: Vec<f32> = match dtype {
            "F32" => b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
            "F16" => halves(&b),
            "BF16" => b.as_chunks::<2>().0.iter().map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16)).collect(),
            t => bail!("{name}: weights of dtype {t} are not supported"),
        };
        if self.at(name)?.0.turned {
            let shape = self.shape(name)?;
            let (n, k) = (shape[0], shape[1]);
            v = (0..n * k).map(|i| v[i % k * n + i / k]).collect();
        }
        for (adapter, strength) in self.patches.get(name).into_iter().flatten() {
            adapter.apply(&mut v, *strength).with_context(|| format!("an adapter on {name}"))?;
        }
        Ok(v)
    }

    /// The numbers as the file has them if those are halves and no adapter is on them.
    pub fn values(&self, name: &str) -> Result<Values> {
        let (p, t) = self.at(name)?;
        if t.dtype == "F16" && !p.turned && self.patches.get(name).is_none_or(Vec::is_empty) {
            return Ok(Values::Half(self.raw(name)?.0));
        }
        Ok(Values::Float(self.f32(name)?))
    }

    /// Take `patches` in place of the adapters there were. Returns the tensors that now read
    /// differently.
    pub fn set_adapters(&mut self, mut patches: Patches) -> Result<BTreeSet<String>> {
        patches.retain(|_, list| {
            list.retain(|(a, strength)| *strength != 0.0 || matches!(**a, Adapter::Set(_)));
            !list.is_empty()
        });
        if let Some(name) = patches.keys().find(|n| !self.has(n)) {
            bail!("an adapter on {name}, which the model does not have");
        }
        let same = |a: &[(Arc<Adapter>, f32)], b: &[(Arc<Adapter>, f32)]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| Arc::ptr_eq(&a.0, &b.0) && a.1 == b.1);
        let none = Vec::new();
        let changed = self
            .patches
            .keys()
            .chain(patches.keys())
            .filter(|n| !same(self.patches.get(*n).unwrap_or(&none), patches.get(*n).unwrap_or(&none)))
            .cloned()
            .collect();
        self.patches = patches;
        Ok(changed)
    }
}

fn halves(b: &[u8]) -> Vec<f32> {
    // every half's value, looked up: quicker than converting each
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| (0..=u16::MAX).map(half).collect());
    b.as_chunks::<2>().0.iter().map(|&c| table[u16::from_le_bytes(c) as usize]).collect()
}

pub(crate) fn half(h: u16) -> f32 {
    let (sign, exp, man) = (u32::from(h >> 15) << 31, u32::from(h >> 10) & 31, u32::from(h) & 1023);
    f32::from_bits(match exp {
        0 => sign | (man as f32 * 2f32.powi(-24)).to_bits(),
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    })
}

/// An adapter file's changes to the tensors of several models, one [`Patches`] each. `names`
/// gives, for each model, what the files call its layers and the layers' names here (without
/// `.weight`). A module that matches nothing is an error: a half-applied adapter is worse than
/// none.
pub fn patches(file: &LoraFile, names: &[HashMap<String, String>]) -> Result<Vec<HashMap<String, Arc<Adapter>>>> {
    let mut out: Vec<HashMap<String, Arc<Adapter>>> = names.iter().map(|_| HashMap::new()).collect();
    let mut missing = Vec::new();
    for (module, m) in &file.modules {
        let Some((model, layer)) = names.iter().enumerate().find_map(|(i, n)| Some((i, n.get(module)?))) else {
            missing.push(module.as_str());
            continue;
        };
        if let Some(a) = &m.weight {
            out[model].insert(format!("{layer}.weight"), Arc::new(a.clone()));
        }
        if let Some(b) = &m.bias_diff {
            out[model].insert(format!("{layer}.bias"), Arc::new(Adapter::Diff(b.clone())));
        }
    }
    ensure!(missing.is_empty(), "{} adapter modules match no layer of the model, for example: {}", missing.len(), missing[..missing.len().min(10)].join(", "));
    Ok(out)
}
