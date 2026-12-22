//! Calibration trace: which experts each layer picked for each token, recorded by a model runner
//! through [`RoutingSink`] and replayed by the offline simulator and the hot-set planner.
//!
//! File: `"OJTRACE1"`, `n_layers u16`, `k u8`, `n_labels u8`, labels (`len u8` + bytes each), then one
//! fixed-size record per token-layer: `token u32, phase u8, label u8, layer u8, ids[k] u8`.
//! Expert ids are bytes, so a model has at most 256 experts per layer.
use super::sim::Trace;
use anyhow::{bail, ensure, Result};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase { Prefill = 0, Decode = 1 }

/// What a model runner calls after routing a layer.
pub trait RoutingSink {
    fn record(&mut self, token: u32, phase: Phase, label: u8, layer: u8, experts: &[u8]) -> Result<()>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record { pub token: u32, pub phase: Phase, pub label: u8, pub layer: u8, pub experts: Vec<u8> }

pub struct TraceWriter { w: BufWriter<std::fs::File>, n_layers: u16, k: u8, n_labels: u8, pub records: u64 }

impl TraceWriter {
    pub fn create(path: &Path, n_layers: u16, k: u8, labels: &[&str]) -> Result<Self> {
        ensure!(labels.len() <= 255 && labels.iter().all(|l| l.len() <= 255), "labels too long");
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        w.write_all(b"OJTRACE1")?;
        w.write_all(&n_layers.to_le_bytes())?;
        w.write_all(&[k, labels.len() as u8])?;
        for l in labels { w.write_all(&[l.len() as u8])?; w.write_all(l.as_bytes())?; }
        Ok(Self { w, n_layers, k, n_labels: labels.len() as u8, records: 0 })
    }
    pub fn finish(mut self) -> Result<u64> { self.w.flush()?; Ok(self.records) }
}

impl RoutingSink for TraceWriter {
    fn record(&mut self, token: u32, phase: Phase, label: u8, layer: u8, experts: &[u8]) -> Result<()> {
        ensure!(experts.len() == self.k as usize, "expected {} experts, got {}", self.k, experts.len());
        ensure!((layer as u16) < self.n_layers, "layer {layer} out of range");
        ensure!(label < self.n_labels.max(1), "label {label} out of range");
        self.w.write_all(&token.to_le_bytes())?;
        self.w.write_all(&[phase as u8, label, layer])?;
        self.w.write_all(experts)?;
        self.records += 1;
        Ok(())
    }
}

pub struct TraceFile { pub n_layers: u16, pub k: u8, pub labels: Vec<String>, pub records: Vec<Record> }

impl TraceFile {
    pub fn read(path: &Path) -> Result<Self> {
        let b = std::fs::read(path)?;
        ensure!(b.len() >= 12 && &b[..8] == b"OJTRACE1", "not a routing trace");
        let (n_layers, k, nl) = (u16::from_le_bytes([b[8], b[9]]), b[10], b[11] as usize);
        let mut at = 12;
        let mut labels = Vec::new();
        for _ in 0..nl {
            ensure!(at < b.len(), "trace header is truncated");
            let n = b[at] as usize;
            ensure!(at + 1 + n <= b.len(), "trace header is truncated");
            labels.push(String::from_utf8_lossy(&b[at + 1..at + 1 + n]).into_owned());
            at += 1 + n;
        }
        let rec = 7 + k as usize;
        ensure!((b.len() - at) % rec == 0, "trace body is not a whole number of records ({} trailing bytes)", (b.len() - at) % rec);
        let mut records = Vec::with_capacity((b.len() - at) / rec);
        while at < b.len() {
            let phase = match b[at + 4] { 0 => Phase::Prefill, 1 => Phase::Decode, p => bail!("bad phase byte {p}") };
            ensure!((b[at + 6] as u16) < n_layers, "record layer out of range");
            records.push(Record { token: u32::from_le_bytes(b[at..at + 4].try_into().unwrap()), phase, label: b[at + 5], layer: b[at + 6], experts: b[at + 7..at + rec].to_vec() });
            at += rec;
        }
        Ok(Self { n_layers, k, labels, records })
    }

    /// `[layer][expert]` counts; with `phase`/`label` filters.
    pub fn histogram(&self, n_experts: usize, phase: Option<Phase>, label: Option<u8>) -> Vec<Vec<u64>> {
        let mut h = vec![vec![0u64; n_experts]; self.n_layers as usize];
        for r in self.records.iter().filter(|r| phase.is_none_or(|p| p == r.phase) && label.is_none_or(|l| l == r.label)) {
            for &e in &r.experts { h[r.layer as usize][e as usize] += 1; }
        }
        h
    }

    /// Simulator trace: one step per (label, phase, token) run, one access per record; key = layer * n_experts + expert.
    pub fn to_sim(&self, n_experts: usize, phase: Option<Phase>, label: Option<u8>) -> Trace {
        let mut out: Trace = Vec::new();
        let mut cur: Option<(u8, u8, u32)> = None;
        for r in self.records.iter().filter(|r| phase.is_none_or(|p| p == r.phase) && label.is_none_or(|l| l == r.label)) {
            let id = (r.label, r.phase as u8, r.token);
            if cur != Some(id) { out.push(Vec::new()); cur = Some(id); }
            out.last_mut().unwrap().push(r.experts.iter().map(|e| r.layer as u32 * n_experts as u32 + *e as u32).collect());
        }
        out
    }
}

/// In-memory sink that only counts, for tools that do not need the whole trace.
pub struct HistSink { pub counts: Vec<Vec<u64>>, pub tokens_layers: u64 }
impl HistSink { pub fn new(n_layers: usize, n_experts: usize) -> Self { Self { counts: vec![vec![0; n_experts]; n_layers], tokens_layers: 0 } } }
impl RoutingSink for HistSink {
    fn record(&mut self, _t: u32, _p: Phase, _l: u8, layer: u8, experts: &[u8]) -> Result<()> {
        for &e in experts { self.counts[layer as usize][e as usize] += 1; }
        self.tokens_layers += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_stream::blob::test_util::dir;

    #[test]
    fn trace_round_trips_and_histogram_sums_to_tokens_times_k() {
        let d = dir("calib");
        let p = d.join("t.trace");
        let (layers, k, tokens) = (5u8, 6usize, 40u32);
        let mut w = TraceWriter::create(&p, layers as u16, k as u8, &["code", "prose"]).unwrap();
        let mut want = Vec::new();
        for t in 0..tokens {
            for l in 0..layers {
                let ex: Vec<u8> = (0..k).map(|i| ((t as usize * 7 + l as usize * 3 + i * 11) % 192) as u8).collect();
                let (phase, label) = (if t < 10 { Phase::Prefill } else { Phase::Decode }, (t % 2) as u8);
                w.record(t, phase, label, l, &ex).unwrap();
                want.push(Record { token: t, phase, label, layer: l, experts: ex });
            }
        }
        assert_eq!(w.finish().unwrap(), (tokens * layers as u32) as u64);
        let f = TraceFile::read(&p).unwrap();
        assert_eq!((f.n_layers, f.k, f.labels.clone()), (5, 6, vec!["code".to_string(), "prose".to_string()]));
        assert_eq!(f.records, want);
        let h = f.histogram(192, None, None);
        for l in 0..layers as usize { assert_eq!(h[l].iter().sum::<u64>(), tokens as u64 * k as u64, "layer {l}"); }
        let dec = f.histogram(192, Some(Phase::Decode), None);
        assert_eq!(dec[0].iter().sum::<u64>(), 30 * 6);
        let sim = f.to_sim(192, Some(Phase::Decode), Some(1));
        assert_eq!(sim.len(), 15);
        assert!(sim.iter().all(|tok| tok.len() == layers as usize && tok.iter().all(|a| a.len() == k)));
        assert!(sim[0][2].iter().all(|key| *key / 192 == 2));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn writer_and_reader_reject_bad_input() {
        let d = dir("calib2");
        let p = d.join("t.trace");
        let mut w = TraceWriter::create(&p, 2, 3, &[]).unwrap();
        assert!(w.record(0, Phase::Decode, 0, 0, &[1, 2]).is_err(), "wrong k");
        assert!(w.record(0, Phase::Decode, 0, 9, &[1, 2, 3]).is_err(), "layer out of range");
        w.record(0, Phase::Decode, 0, 1, &[1, 2, 3]).unwrap();
        w.finish().unwrap();
        let mut b = std::fs::read(&p).unwrap();
        b.push(0);
        std::fs::write(&p, &b).unwrap();
        assert!(TraceFile::read(&p).is_err(), "trailing partial record");
        std::fs::write(&p, b"nonsense").unwrap();
        assert!(TraceFile::read(&p).is_err());
        let mut h = HistSink::new(2, 8);
        h.record(0, Phase::Decode, 0, 1, &[1, 1, 3]).unwrap();
        assert_eq!(h.counts[1][1], 2);
        std::fs::remove_dir_all(&d).ok();
    }
}
