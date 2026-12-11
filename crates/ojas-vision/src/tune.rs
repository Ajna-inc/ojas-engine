//! The host side of conv autotuning: which of the timed variants to take, and the record of
//! picks that lets two runs (or two drivers) use identical kernels (`OJAS_TUNE_PICKS=<file>`).
//!
//! The variants round fp16 differently (they accumulate in fp32 in different orders), so runs
//! with different picks give slightly different outputs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, bail, ensure, Context, Result};

/// How much slower than the fastest, in percent, a preferred variant may time and still be
/// taken (GPU-timed tuning; `OJAS_TUNE_MARGIN` overrides).
const MARGIN_PERCENT: f64 = 3.0;

/// `OJAS_TUNE_MARGIN` as a fraction.
pub(crate) fn margin(var: Option<&str>) -> Result<f64> {
    let percent = match var {
        None => MARGIN_PERCENT,
        Some(v) => v.parse().ok().filter(|p: &f64| p.is_finite() && *p >= 0.0).with_context(|| format!("OJAS_TUNE_MARGIN is a percentage, not '{v}'"))?,
    };
    Ok(percent / 100.0)
}

/// Whether to time with GPU events where the backend has them (`OJAS_TUNE_CLOCK`: `gpu`, the
/// default, or `host` for the wall clock around each submit and the plain fastest median).
pub(crate) fn gpu_clock(var: Option<&str>) -> Result<bool> {
    match var {
        None | Some("gpu") => Ok(true),
        Some("host") => Ok(false),
        Some(v) => bail!("OJAS_TUNE_CLOCK is gpu or host, not '{v}'"),
    }
}

pub(crate) fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// Index of the variant to take from `(time, rank)` pairs: of those within `margin` of the
/// fastest, the lowest rank, then the first listed. With no margin and equal ranks this is the
/// first fastest.
pub(crate) fn choose(timed: &[(f64, u32)], margin: f64) -> usize {
    let best = timed.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
    (0..timed.len())
        .filter(|&i| timed[i].0 <= best * (1.0 + margin))
        .min_by_key(|&i| timed[i].1)
        .unwrap_or(0)
}

/// One conv of a plan: what it is (the same on every driver) and the variant picked for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pick {
    pub conv: String,
    pub variant: String,
}

/// FNV-1a over the descriptions of a plan's convolutions, in order.
fn plan_id(convs: &[String]) -> u64 {
    convs.iter().flat_map(|c| c.bytes().chain([0])).fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

const HEADER: &str = "# ojas conv picks v1: plan, conv, variant, description";

struct Store {
    /// The file was there when first asked for: it is only read.
    replay: bool,
    plans: BTreeMap<u64, Vec<Pick>>,
}

impl Store {
    fn open(path: &Path) -> Result<Store> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Store { replay: false, plans: BTreeMap::new() }),
            Err(e) => return Err(e).with_context(|| format!("reading the picks file {}", path.display())),
        };
        let mut lines = text.lines();
        ensure!(lines.next() == Some(HEADER), "{} is not a picks file", path.display());
        let mut plans: BTreeMap<u64, Vec<Pick>> = BTreeMap::new();
        for line in lines {
            let bad = || anyhow!("{}: bad line '{line}'", path.display());
            let mut f = line.splitn(4, '\t');
            let (Some(id), Some(i), Some(variant), Some(conv)) = (f.next(), f.next(), f.next(), f.next()) else { return Err(bad()) };
            let id = u64::from_str_radix(id, 16).map_err(|_| bad())?;
            let picks = plans.entry(id).or_default();
            ensure!(i.parse() == Ok(picks.len()), bad());
            picks.push(Pick { conv: conv.into(), variant: variant.into() });
        }
        Ok(Store { replay: true, plans })
    }

    fn write(&self, path: &Path) -> Result<()> {
        let mut text = format!("{HEADER}\n");
        for (id, picks) in &self.plans {
            for (i, p) in picks.iter().enumerate() {
                text += &format!("{id:016x}\t{i}\t{}\t{}\n", p.variant, p.conv);
            }
        }
        let mut part = path.as_os_str().to_owned();
        part.push(".part");
        std::fs::write(&part, text).and_then(|()| std::fs::rename(&part, path)).with_context(|| format!("writing the picks file {}", path.display()))
    }
}

/// The picks files this process has used. Whether one is read or written is settled the first
/// time it is asked for, so the plans after the first still record into a new file.
static STORES: Mutex<Vec<(PathBuf, Store)>> = Mutex::new(Vec::new());

fn with_store<T>(path: &Path, f: impl FnOnce(&mut Store) -> Result<T>) -> Result<T> {
    let mut stores = STORES.lock().map_err(|_| anyhow!("picks files left in an unknown state by an earlier panic"))?;
    let at = match stores.iter().position(|s| s.0 == path) {
        Some(at) => at,
        None => {
            let store = Store::open(path)?;
            let what = if store.replay { "reading conv picks from" } else { "recording conv picks to" };
            eprintln!("ojas tune: {what} {} (outputs match bit for bit only between runs with the same picks)", path.display());
            stores.push((path.to_path_buf(), store));
            stores.len() - 1
        }
    };
    f(&mut stores[at].1)
}

/// The recorded variants for a plan of these convolutions. `None`: not recorded yet, and the
/// file is being written, so tune and [`record`]. A file that is being read must have the plan.
pub(crate) fn recorded(path: &Path, convs: &[String]) -> Result<Option<Vec<String>>> {
    if convs.is_empty() {
        return Ok(Some(Vec::new()));
    }
    with_store(path, |store| match store.plans.get(&plan_id(convs)) {
        Some(picks) => {
            ensure!(picks.len() == convs.len() && picks.iter().zip(convs).all(|(p, c)| &p.conv == c),
                    "{}: the picks are for other convolutions than this plan's", path.display());
            Ok(Some(picks.iter().map(|p| p.variant.clone()).collect()))
        }
        None if store.replay => bail!("{} has no picks for this plan ({} convolutions, first '{}'): another model, batch or build; \
                                       record into a new file", path.display(), convs.len(), convs.first().map_or("", String::as_str)),
        None => Ok(None),
    })
}

/// Add a tuned plan to a file being written. Returns the variants to run: those given, or the
/// ones another executor recorded for the same convolutions in the meantime.
pub(crate) fn record(path: &Path, picks: Vec<Pick>) -> Result<Vec<String>> {
    let convs: Vec<String> = picks.iter().map(|p| p.conv.clone()).collect();
    with_store(path, |store| {
        ensure!(!store.replay, "{} is being read", path.display());
        let kept = store.plans.entry(plan_id(&convs)).or_insert(picks).iter().map(|p| p.variant.clone()).collect();
        store.write(path)?;
        Ok(kept)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_fastest_without_margin_or_ranks() {
        assert_eq!(choose(&[(3.0, 0), (2.0, 0), (2.0, 0), (2.1, 0)], 0.0), 1);
    }

    #[test]
    fn near_ties_go_to_the_preferred_variant_either_way_round() {
        // (split, fused): the fused one ranks first and wins inside the margin whichever is ahead
        assert_eq!(choose(&[(10.0, 4), (10.2, 0)], 0.03), 1);
        assert_eq!(choose(&[(10.2, 4), (10.0, 0)], 0.03), 1);
        // clearly faster wins over rank
        assert_eq!(choose(&[(10.0, 4), (10.4, 0)], 0.03), 0);
    }

    #[test]
    fn settings() {
        assert_eq!(margin(None).unwrap(), 0.03);
        assert_eq!(margin(Some("0")).unwrap(), 0.0);
        assert!(margin(Some("-1")).is_err() && margin(Some("nan")).is_err());
        assert!(gpu_clock(None).unwrap() && !gpu_clock(Some("host")).unwrap());
        assert!(gpu_clock(Some("wall")).is_err());
        assert_eq!(median(&mut [5.0, 1.0, 9.0, 2.0, 3.0]), 3.0);
    }

    fn picks(of: &[(&str, &str)]) -> Vec<Pick> {
        of.iter().map(|&(conv, variant)| Pick { conv: conv.into(), variant: variant.into() }).collect()
    }

    fn scratch(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("ojas-picks-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    #[test]
    fn a_new_file_records_several_plans_and_reads_back() {
        let path = scratch("record");
        let (a, b) = (vec!["conv a".to_string(), "conv b".to_string()], vec!["conv c".to_string()]);
        assert_eq!(recorded(&path, &a).unwrap(), None);
        record(&path, picks(&[("conv a", "Gemm(32)"), ("conv b", "DirectSplit")])).unwrap();
        // still being written, although the file is there now
        assert_eq!(recorded(&path, &b).unwrap(), None);
        record(&path, picks(&[("conv c", "DirectFused")])).unwrap();
        // the same convolutions again get the first picks
        assert_eq!(record(&path, picks(&[("conv c", "Gemm(64)")])).unwrap(), ["DirectFused"]);
        // as another process would see it
        let copy = scratch("replay");
        std::fs::copy(&path, &copy).unwrap();
        assert_eq!(recorded(&copy, &a).unwrap().unwrap(), ["Gemm(32)", "DirectSplit"]);
        assert_eq!(recorded(&copy, &b).unwrap().unwrap(), ["DirectFused"]);
        assert!(recorded(&copy, &["conv d".to_string()]).is_err());
        assert!(record(&copy, picks(&[("conv d", "Gemm(32)")])).is_err());
        let _ = (std::fs::remove_file(path), std::fs::remove_file(copy));
    }

    #[test]
    fn another_file_is_refused() {
        let path = scratch("junk");
        std::fs::write(&path, "tune n1\n").unwrap();
        assert!(recorded(&path, &["conv".to_string()]).is_err());
        let _ = std::fs::remove_file(path);
    }
}
