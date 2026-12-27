//! SNAC 24 kHz decoder on the host: three levels of codebook indices to a 24 kHz waveform.
//!
//! The quantiser sums the three levels' projected codebook entries (each level repeated to
//! the finest rate); the decoder is a depthwise convolution, a pointwise convolution and four
//! blocks of Snake activation, transposed convolution, noise injection and three dilated
//! residual units. This file is the reference the card's kernels are tested against; the noise
//! comes from the caller so a run can be repeated exactly.

use crate::cpu_tts::{conv1d, conv_transpose1d, ConvSpec};
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub const SAMPLE_RATE: u32 = 24_000;
/// Samples of audio per finest-level code.
pub const HOP: usize = 512;

/// The decoder's shape, read from the model's `config.json`.
#[derive(Clone, Debug)]
pub struct SnacConfig {
    pub decoder_dim: usize,
    pub latent_dim: usize,
    pub rates: Vec<usize>,
    pub strides: Vec<usize>,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub noise: bool,
    pub depthwise: bool,
    pub attn_window: Option<usize>,
}

impl SnacConfig {
    pub fn from_json(text: &str) -> Result<SnacConfig> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let list = |k: &str| -> Result<Vec<usize>> {
            v[k].as_array().ok_or_else(|| anyhow!("{k} missing"))?.iter().map(|x| x.as_u64().map(|n| n as usize).ok_or_else(|| anyhow!("{k}: not a number"))).collect()
        };
        let enc = list("encoder_rates")?;
        let latent_dim = v["latent_dim"].as_u64().map_or(v["encoder_dim"].as_u64().unwrap_or(64) as usize * (1 << enc.len()), |n| n as usize);
        let cfg = SnacConfig {
            decoder_dim: v["decoder_dim"].as_u64().ok_or_else(|| anyhow!("decoder_dim missing"))? as usize,
            latent_dim,
            rates: list("decoder_rates")?,
            strides: list("vq_strides")?,
            codebook_size: v["codebook_size"].as_u64().unwrap_or(4096) as usize,
            codebook_dim: v["codebook_dim"].as_u64().unwrap_or(8) as usize,
            noise: v["noise"].as_bool().unwrap_or(false),
            depthwise: v["depthwise"].as_bool().unwrap_or(false),
            attn_window: v["attn_window_size"].as_u64().map(|n| n as usize),
        };
        ensure!(cfg.attn_window.is_none(), "SNAC with local attention (window {:?}) is not supported; the 24 kHz model has none", cfg.attn_window);
        ensure!(cfg.depthwise, "only the depthwise SNAC variant is supported");
        ensure!(cfg.rates.iter().product::<usize>() == HOP, "decoder rates must multiply to {HOP}");
        Ok(cfg)
    }
}

/// A source of the noise the decoder adds after each upsampling.
pub enum Noise {
    /// seeded standard-normal numbers
    Seed(u64),
    /// one vector per noise block, in order (as the reference drew them)
    Fixed(Vec<Vec<f32>>),
    /// no noise: the noise blocks add nothing
    Off,
    /// numbers drawn from (seed, stage, absolute position), the way the card draws them: a piece of an utterance decoded
    /// with some frames of context sees the noise the whole utterance would. The second field is the index of the first
    /// frame of the codes in the utterance.
    Keyed(u32, usize),
}

impl Noise {
    pub fn draw(&self, idx: usize, n: usize) -> Option<Vec<f32>> {
        match self {
            Noise::Off => None,
            Noise::Fixed(v) => Some(v[idx].clone()),
            Noise::Seed(s) => {
                let mut r = Gauss::new(s.wrapping_add(idx as u64 * 0x9E37_79B9_7F4A_7C15));
                Some((0..n).map(|_| r.next()).collect())
            }
            Noise::Keyed(..) => self.draw_at(idx, n, 0),
        }
    }

    /// The noise of stage `idx` for `n` positions starting at `per_frame` samples per code frame.
    pub fn draw_at(&self, idx: usize, n: usize, per_frame: usize) -> Option<Vec<f32>> {
        let Noise::Keyed(seed, first) = self else { return self.draw(idx, n) };
        let t0 = first * per_frame;
        let mix = |mut z: u64| {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Some(
            (0..n)
                .map(|t| {
                    let k = (u64::from(*seed) << 40) ^ ((idx as u64) << 36) ^ (t0 + t) as u64;
                    let r1 = mix(k);
                    let r2 = mix(r1);
                    let u1 = ((r1 >> 40) as f32 + 0.5) * (1.0 / 16_777_216.0);
                    let u2 = ((r2 >> 40) as f32 + 0.5) * (1.0 / 16_777_216.0);
                    (-2.0 * u1.ln()).sqrt() * (6.283_185_3 * u2).cos()
                })
                .collect(),
        )
    }
}

/// xorshift64* with Box-Muller.
pub struct Gauss {
    s: u64,
    spare: Option<f32>,
}

impl Gauss {
    pub fn new(seed: u64) -> Gauss {
        Gauss { s: seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1, spare: None }
    }
    fn u(&mut self) -> f64 {
        self.s ^= self.s >> 12;
        self.s ^= self.s << 25;
        self.s ^= self.s >> 27;
        ((self.s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn next(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let (a, b) = (self.u(), self.u());
        let r = (-2.0 * a.ln()).sqrt();
        self.spare = Some((r * (std::f64::consts::TAU * b).sin()) as f32);
        (r * (std::f64::consts::TAU * b).cos()) as f32
    }
}

/// Weight-normalised tensors folded to plain weights.
pub struct SnacWeights {
    pub map: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SnacWeights {
    /// From the codec's flat pack (`snac_24khz.ojpk`, beside the checkpoint or in `OJAS_PACK_DIR`) when there is one
    /// for this checkpoint, else from the pickle.
    pub fn load(dir: &Path) -> Result<SnacWeights> {
        let path = dir.join("pytorch_model.bin");
        if let Some(pack) = ojas_formats::flat::locate(dir, "snac_24khz") {
            let flat = ojas_formats::flat::Flat::open(&pack)?;
            let len = std::fs::metadata(&path).map(|m| m.len().to_string()).ok();
            if len.is_none() || flat.meta("source_bytes") == len.as_deref() {
                flat.read_ahead();
                let mut map = HashMap::new();
                for name in flat.names() {
                    map.insert(name.clone(), (flat.entry(name)?.shape.clone(), flat.f32(name)?));
                }
                return Ok(SnacWeights { map });
            }
            tracing::warn!("{} is not the pack of {}: reading the checkpoint", pack.display(), path.display());
        }
        Self::from_pickle(dir)
    }

    /// Writes the weights, folded as they are used, to a flat pack of the checkpoint in `dir`.
    pub fn write_pack(&self, dir: &Path, out: &Path) -> Result<()> {
        let mut w = ojas_formats::flat::FlatWriter::create(out)?;
        w.meta("kind", "snac");
        w.meta("source_bytes", &std::fs::metadata(dir.join("pytorch_model.bin"))?.len().to_string());
        let mut names: Vec<&String> = self.map.keys().collect();
        names.sort();
        for n in names {
            let (shape, data) = &self.map[n];
            w.f32(n, shape, data)?;
        }
        w.finish()
    }

    pub fn from_pickle(dir: &Path) -> Result<SnacWeights> {
        let path = dir.join("pytorch_model.bin");
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for (name, t) in ojas_formats::pth::load(&bytes)? {
            map.insert(name, (t.shape, t.data));
        }
        let gs: Vec<String> = map.keys().filter(|k| k.ends_with(".parametrizations.weight.original0")).cloned().collect();
        for g in gs {
            let base = g.trim_end_matches(".parametrizations.weight.original0").to_string();
            let Some((_, gd)) = map.remove(&g) else { bail!("{g}") };
            let Some((shape, mut w)) = map.remove(&format!("{base}.parametrizations.weight.original1")) else { bail!("{g} without a direction tensor") };
            let per = w.len() / shape[0];
            for (i, row) in w.chunks_mut(per).enumerate() {
                let n = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
                let s = (f64::from(gd[i]) / n) as f32;
                row.iter_mut().for_each(|x| *x *= s);
            }
            map.insert(format!("{base}.weight"), (shape, w));
        }
        Ok(SnacWeights { map })
    }
    pub fn get(&self, name: &str) -> Result<&[f32]> {
        self.map.get(name).map(|t| t.1.as_slice()).ok_or_else(|| anyhow!("SNAC weight {name} missing"))
    }
}

pub struct Snac {
    pub cfg: SnacConfig,
    pub w: SnacWeights,
}

fn snake(x: &mut [f32], alpha: &[f32], t: usize) {
    for (c, row) in x.chunks_mut(t).enumerate() {
        let a = alpha[c];
        let inv = 1.0 / (a + 1e-9);
        for v in row {
            let s = (a * *v).sin();
            *v += inv * s * s;
        }
    }
}

impl Snac {
    pub fn load(dir: &Path) -> Result<Snac> {
        let cfg = SnacConfig::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
        Ok(Snac { cfg, w: SnacWeights::load(dir)? })
    }

    /// The summed projected codebook entries: `[latent_dim][frames]`, where `codes[i]` holds
    /// `frames / strides[i]` indices.
    pub fn from_codes(&self, codes: &[Vec<i32>]) -> Result<(Vec<f32>, usize)> {
        let nq = self.cfg.strides.len();
        ensure!(codes.len() == nq, "{} code levels, the model has {nq}", codes.len());
        let frames = codes[0].len() * self.cfg.strides[0];
        let ld = self.cfg.latent_dim;
        let cd = self.cfg.codebook_dim;
        let mut z = vec![0f32; ld * frames];
        for (i, &stride) in self.cfg.strides.iter().enumerate() {
            ensure!(codes[i].len() * stride == frames, "level {i} has {} codes, expected {}", codes[i].len(), frames / stride);
            let cb = self.w.get(&format!("quantizer.quantizers.{i}.codebook.weight"))?;
            let ow = self.w.get(&format!("quantizer.quantizers.{i}.out_proj.weight"))?;
            let ob = self.w.get(&format!("quantizer.quantizers.{i}.out_proj.bias"))?;
            for (t, &c) in codes[i].iter().enumerate() {
                ensure!((0..self.cfg.codebook_size as i32).contains(&c), "code {c} out of range");
                let e = &cb[c as usize * cd..(c as usize + 1) * cd];
                for o in 0..ld {
                    let mut s = ob[o];
                    for (j, &ev) in e.iter().enumerate() {
                        s += ow[o * cd + j] * ev;
                    }
                    for r in 0..stride {
                        z[o * frames + t * stride + r] += s;
                    }
                }
            }
        }
        Ok((z, frames))
    }

    fn residual(&self, p: &str, x: &mut [f32], t: usize, c: usize, dil: usize) -> Result<()> {
        let mut y = x.to_vec();
        snake(&mut y, self.w.get(&format!("{p}.block.0.alpha"))?, t);
        let sp = ConvSpec { cin: c, cout: c, k: 7, stride: 1, pad: 3 * dil, dil, groups: c };
        let (mut y, _) = conv1d(&y, t, self.w.get(&format!("{p}.block.1.weight"))?, Some(self.w.get(&format!("{p}.block.1.bias"))?), sp);
        snake(&mut y, self.w.get(&format!("{p}.block.2.alpha"))?, t);
        let sp = ConvSpec { cin: c, cout: c, k: 1, stride: 1, pad: 0, dil: 1, groups: 1 };
        let (y, _) = conv1d(&y, t, self.w.get(&format!("{p}.block.3.weight"))?, Some(self.w.get(&format!("{p}.block.3.bias"))?), sp);
        x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        Ok(())
    }

    /// Decode codebook indices (`codes[level]`, finest level last) to 24 kHz samples.
    pub fn decode(&self, codes: &[Vec<i32>], noise: Noise) -> Result<Vec<f32>> {
        let (z, mut t) = self.from_codes(codes)?;
        let ld = self.cfg.latent_dim;
        let sp = ConvSpec { cin: ld, cout: ld, k: 7, stride: 1, pad: 3, dil: 1, groups: ld };
        let (x, _) = conv1d(&z, t, self.w.get("decoder.model.0.weight")?, Some(self.w.get("decoder.model.0.bias")?), sp);
        let d = self.cfg.decoder_dim;
        let sp = ConvSpec { cin: ld, cout: d, k: 1, stride: 1, pad: 0, dil: 1, groups: 1 };
        let (mut x, _) = conv1d(&x, t, self.w.get("decoder.model.1.weight")?, Some(self.w.get("decoder.model.1.bias")?), sp);
        let mut c = d;
        let mut per_frame = 1usize;
        for (i, &s) in self.cfg.rates.iter().enumerate() {
            let p = format!("decoder.model.{}", i + 2);
            let co = c / 2;
            snake(&mut x, self.w.get(&format!("{p}.block.0.alpha"))?, t);
            let sp = ConvSpec { cin: c, cout: co, k: 2 * s, stride: s, pad: s.div_ceil(2), dil: 1, groups: 1 };
            let (y, tn) = conv_transpose1d(&x, t, self.w.get(&format!("{p}.block.1.weight"))?, Some(self.w.get(&format!("{p}.block.1.bias"))?), sp, s % 2);
            x = y;
            t = tn;
            per_frame *= s;
            if self.cfg.noise {
                let sp = ConvSpec { cin: co, cout: co, k: 1, stride: 1, pad: 0, dil: 1, groups: 1 };
                let (h, _) = conv1d(&x, t, self.w.get(&format!("{p}.block.2.linear.weight"))?, None, sp);
                if let Some(nz) = noise.draw_at(i, t, per_frame) {
                    for ch in 0..co {
                        for j in 0..t {
                            x[ch * t + j] += nz[j] * h[ch * t + j];
                        }
                    }
                }
            }
            for (r, dil) in [1usize, 3, 9].into_iter().enumerate() {
                self.residual(&format!("{p}.block.{}", 3 + r), &mut x, t, co, dil)?;
            }
            c = co;
        }
        let n = self.cfg.rates.len() + 2;
        snake(&mut x, self.w.get(&format!("decoder.model.{n}.alpha"))?, t);
        let sp = ConvSpec { cin: c, cout: 1, k: 7, stride: 1, pad: 3, dil: 1, groups: 1 };
        let (mut y, _) = conv1d(&x, t, self.w.get(&format!("decoder.model.{}.weight", n + 1))?, Some(self.w.get(&format!("decoder.model.{}.bias", n + 1))?), sp);
        y.iter_mut().for_each(|v| *v = v.tanh());
        Ok(y)
    }
}
