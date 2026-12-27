//! SNAC 24 kHz decoder on the card: the network of `ojas_cpu::snac` on the kernels in
//! `crate::snac_kernels`. Convolutions are implicit GEMMs, transposed convolutions a GEMM
//! followed by an overlap-add, depthwise convolutions and Snake activations their own kernels.

use crate::qwen35::{blocks, f32_bytes};
use crate::snac_kernels::SRC;
use crate::{CuBuf, CudaGpu};
use anyhow::{anyhow, ensure, Context, Result};
use ojas_cpu::snac::{Noise, SnacConfig, SnacWeights};
use std::collections::HashMap;
use std::path::Path;

type Pipe = crate::CuPipeline;

const ENTRIES: [&str; 8] = ["snac_gemm", "snac_conv", "snac_col2im", "snac_dw", "snac_snake", "snac_noise_add", "snac_quant", "snac_tanh"];

/// A device buffer with the number of floats it holds.
struct Dev {
    buf: CuBuf,
    n: usize,
}

pub struct CudaSnac {
    gpu: CudaGpu,
    pub cfg: SnacConfig,
    w: HashMap<String, CuBuf>,
    pipes: HashMap<&'static str, Pipe>,
    dummy: CuBuf,
    pub weight_bytes: usize,
}

fn bits(v: f32) -> u32 {
    v.to_bits()
}

impl CudaSnac {
    pub fn new(dir: &Path) -> Result<CudaSnac> {
        Self::on(CudaGpu::new(0)?, dir)
    }

    pub fn on(gpu: CudaGpu, dir: &Path) -> Result<CudaSnac> {
        let cfg = SnacConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        ensure!(cfg.strides.len() == 3, "the card path takes the three-level model");
        let hw = SnacWeights::load(dir)?;
        let mut pipes = HashMap::new();
        for e in ENTRIES {
            if !pipes.contains_key(e) {
                pipes.insert(e, gpu.kept_pipeline(SRC, e).with_context(|| format!("compiling {e}"))?);
            }
        }
        let mut s = CudaSnac { dummy: gpu.alloc_bytes(64)?, gpu, cfg, w: HashMap::new(), pipes, weight_bytes: 0 };
        let mut cb = vec![];
        let (mut ow, mut ob) = (vec![], vec![]);
        for (name, t) in &hw.map {
            if name.starts_with("quantizer.") || name.starts_with("encoder.") {
                continue;
            }
            s.up(name, &t.1)?;
        }
        for i in 0..3 {
            cb.extend_from_slice(hw.get(&format!("quantizer.quantizers.{i}.codebook.weight"))?);
            ow.extend_from_slice(hw.get(&format!("quantizer.quantizers.{i}.out_proj.weight"))?);
            ob.extend_from_slice(hw.get(&format!("quantizer.quantizers.{i}.out_proj.bias"))?);
        }
        s.up("cb", &cb)?;
        s.up("ow", &ow)?;
        s.up("ob", &ob)?;
        Ok(s)
    }

    fn up(&mut self, name: &str, data: &[f32]) -> Result<()> {
        let b = self.gpu.upload_bytes(f32_bytes(data))?;
        self.weight_bytes += data.len() * 4;
        self.w.insert(name.to_string(), b);
        Ok(())
    }

    pub fn gpu(&self) -> &CudaGpu {
        &self.gpu
    }

    fn dev(&self, n: usize) -> Result<Dev> {
        Ok(Dev { buf: self.gpu.alloc_uninit(n)?, n })
    }

    fn wt(&self, name: &str) -> Result<&CuBuf> {
        self.w.get(name).ok_or_else(|| anyhow!("weight {name} missing"))
    }

    fn launch(&self, name: &'static str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: u32) -> Result<()> {
        self.gpu.dispatch_pipeline(&self.pipes[name], bufs, consts, grid, [block, 1, 1], 0)
    }

    /// A dense convolution (`snac_conv`): `x` `[cin][t]` through `w`, with an optional Snake on
    /// the input channels, bias and residual, into `out` `[cout][t]`.
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: &Dev, name: &str, bias: bool, alpha: Option<&str>, res: Option<&Dev>, out: &Dev, cin: usize, cout: usize, kw: usize, pad: usize, t: usize) -> Result<()> {
        let flags = u32::from(bias) | if res.is_some() { 2 } else { 0 };
        let b = if bias { self.wt(&format!("{name}.bias"))? } else { &self.dummy };
        let al = match alpha {
            Some(a) => self.wt(a)?,
            None => &self.dummy,
        };
        let rb = res.map_or(&self.dummy, |r| &r.buf);
        let consts = [
            cin as u32, cout as u32, kw as u32, 1, pad as u32, 1, t as u32, t as u32, t as u32, t as u32, t as u32, 1, flags,
            if alpha.is_some() { 2 } else { 0 }, bits(1.0), bits(1.0),
        ];
        self.launch(
            "snac_conv",
            &[(&x.buf, 0), (self.wt(&format!("{name}.weight"))?, 0), (&out.buf, 0), (b, 0), (rb, 0), (&self.dummy, 0), (&self.dummy, 0), (al, 0)],
            &consts,
            [blocks(t, 64), blocks(cout, 64), 1],
            256,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dw(&self, x: &Dev, name: &str, alpha: Option<&str>, out: &Dev, c: usize, t: usize, kw: usize, dil: usize) -> Result<()> {
        let al = match alpha {
            Some(a) => self.wt(a)?,
            None => &self.dummy,
        };
        self.launch(
            "snac_dw",
            &[(&x.buf, 0), (self.wt(&format!("{name}.weight"))?, 0), (self.wt(&format!("{name}.bias"))?, 0), (al, 0), (&out.buf, 0)],
            &[c as u32, t as u32, kw as u32, dil as u32, (dil * (kw - 1) / 2) as u32, u32::from(alpha.is_some())],
            [blocks(c * t, 256), 1, 1],
            256,
        )
    }

    fn fetch(&self, d: &Dev) -> Result<Vec<f32>> {
        let mut out = vec![0u8; d.n * 4];
        self.gpu.read_bytes(&d.buf, 0, &mut out)?;
        Ok(out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Decode `codes[level]` to samples. `first_frame` is the index of the first frame in the
    /// whole utterance, which keys the seeded noise so chunks of one utterance agree.
    pub fn decode(&self, codes: &[Vec<i32>], noise: &Noise, first_frame: usize) -> Result<Vec<f32>> {
        let out = self.decode_dev(codes, noise, first_frame)?;
        let mut y = self.fetch(&out)?;
        y.truncate(out.n);
        Ok(y)
    }

    fn decode_dev(&self, codes: &[Vec<i32>], noise: &Noise, first_frame: usize) -> Result<Dev> {
        let st = &self.cfg.strides;
        ensure!(codes.len() == 3, "three code levels expected");
        let frames = codes[0].len() * st[0];
        for (i, c) in codes.iter().enumerate() {
            ensure!(c.len() * st[i] == frames, "level {i} has {} codes, expected {}", c.len(), frames / st[i]);
            ensure!(c.iter().all(|&v| (0..self.cfg.codebook_size as i32).contains(&v)), "code out of range in level {i}");
        }
        let flat: Vec<u8> = codes.iter().flatten().flat_map(|&v| (v as u32).to_le_bytes()).collect();
        let cbuf = self.gpu.upload_bytes(&flat)?;
        let (ld, cd, cs) = (self.cfg.latent_dim, self.cfg.codebook_dim, self.cfg.codebook_size);
        let z = self.dev(ld * frames)?;
        let (o1, o2) = (codes[0].len(), codes[0].len() + codes[1].len());
        self.launch(
            "snac_quant",
            &[(&cbuf, 0), (self.wt("cb")?, 0), (self.wt("ow")?, 0), (self.wt("ob")?, 0), (&z.buf, 0)],
            &[ld as u32, frames as u32, cd as u32, cs as u32, st[0] as u32, st[1] as u32, st[2] as u32, o1 as u32, o2 as u32],
            [blocks(ld * frames, 256), 1, 1],
            256,
        )?;
        let mut t = frames;
        let x0 = self.dev(ld * t)?;
        self.dw(&z, "decoder.model.0", None, &x0, ld, t, 7, 1)?;
        let d = self.cfg.decoder_dim;
        let mut x = self.dev(d * t)?;
        self.conv(&x0, "decoder.model.1", true, None, None, &x, ld, d, 1, 0, t)?;
        let mut c = d;
        let mut per_frame = 1usize;
        for (i, &s) in self.cfg.rates.iter().enumerate() {
            let p = format!("decoder.model.{}", i + 2);
            let co = c / 2;
            let k = 2 * s;
            let pad = s.div_ceil(2);
            self.launch("snac_snake", &[(&x.buf, 0), (self.wt(&format!("{p}.block.0.alpha"))?, 0)], &[c as u32, t as u32], [blocks(c * t, 256), 1, 1], 256)?;
            // transposed convolution: cols [co * k][t] = W^T x, then the overlap-add
            let cols = self.dev(co * k * t)?;
            self.launch(
                "snac_gemm",
                &[(self.wt(&format!("{p}.block.1.weight"))?, 0), (&x.buf, 0), (&cols.buf, 0), (&self.dummy, 0)],
                &[(co * k) as u32, t as u32, c as u32, 1, (co * k) as u32, t as u32, 1, t as u32, 0, 0, bits(1.0)],
                [blocks(t, 64), blocks(co * k, 64), 1],
                256,
            )?;
            let tn = t * s;
            let y = self.dev(co * tn)?;
            self.launch(
                "snac_col2im",
                &[(&cols.buf, 0), (self.wt(&format!("{p}.block.1.bias"))?, 0), (&self.dummy, 0), (&y.buf, 0)],
                &[co as u32, k as u32, s as u32, pad as u32, t as u32, tn as u32, 0, 0],
                [blocks(co * tn, 256), 1, 1],
                256,
            )?;
            per_frame *= s;
            t = tn;
            if self.cfg.noise && !matches!(noise, Noise::Off) {
                let h = self.dev(co * t)?;
                self.conv(&y, &format!("{p}.block.2.linear"), false, None, None, &h, co, co, 1, 0, t)?;
                let (fixed, seed, nz) = match noise {
                    Noise::Fixed(v) => (1u32, 0u32, Some(self.gpu.upload_bytes(f32_bytes(&v[i]))?)),
                    Noise::Seed(sd) => (0, *sd as u32, None),
                    Noise::Keyed(sd, _) => (0, *sd, None),
                    Noise::Off => unreachable!(),
                };
                self.launch(
                    "snac_noise_add",
                    &[(&y.buf, 0), (&h.buf, 0), (nz.as_ref().unwrap_or(&self.dummy), 0)],
                    &[co as u32, t as u32, seed, i as u32, (first_frame * per_frame) as u32, fixed],
                    [blocks(co * t, 256), 1, 1],
                    256,
                )?;
            }
            let a = self.dev(co * t)?;
            for (r, dil) in [1usize, 3, 9].into_iter().enumerate() {
                let u = format!("{p}.block.{}", 3 + r);
                self.dw(&y, &format!("{u}.block.1"), Some(&format!("{u}.block.0.alpha")), &a, co, t, 7, dil)?;
                self.conv(&a, &format!("{u}.block.3"), true, Some(&format!("{u}.block.2.alpha")), Some(&y), &y, co, co, 1, 0, t)?;
            }
            x = y;
            c = co;
        }
        let n = self.cfg.rates.len() + 2;
        self.launch("snac_snake", &[(&x.buf, 0), (self.wt(&format!("decoder.model.{n}.alpha"))?, 0)], &[c as u32, t as u32], [blocks(c * t, 256), 1, 1], 256)?;
        let out = self.dev(t)?;
        self.conv(&x, &format!("decoder.model.{}", n + 1), true, None, None, &out, c, 1, 7, 3, t)?;
        self.launch("snac_tanh", &[(&out.buf, 0)], &[t as u32], [blocks(t, 256), 1, 1], 256)?;
        Ok(out)
    }
}
