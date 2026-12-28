//! MioCodec 25 Hz / 24 kHz decoder on the card: the network of `ojas_cpu::miocodec` on the kernels in
//! `crate::miocodec_kernels`. Weights are read from the codec's safetensors and held as f32; a voice
//! vector is turned into the decoder's modulation vectors once (`set_voice`); `decode` takes a window of
//! codes and returns its samples, and the pieces of a stream are cut and joined by `ojas_cpu::miocodec::Joiner`.

use crate::qwen35::{blocks, f32_bytes};
use crate::miocodec_kernels::SRC;
use crate::{CuBuf, CudaGpu};
use anyhow::{anyhow, ensure, Context, Result};
use ojas_cpu::miocodec::{fixed_stats, priming_codes, MioCodec, Norm, StackCfg, SAMPLES_PER_CODE};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

type Pipe = crate::CuPipeline;

const ENTRIES: [&str; 11] = ["mio_gemm", "mio_ln", "mio_rope", "mio_attn", "mio_swiglu", "mio_copy", "mio_im2col3", "mio_gn", "mio_content", "mio_spec", "mio_istft"];

fn bits(v: f32) -> u32 {
    v.to_bits()
}

struct Work {
    cap: usize,
    codes: CuBuf,
    a: CuBuf,
    b: CuBuf,
    qkv: CuBuf,
    att: CuBuf,
    ff: CuBuf,
    cols: CuBuf,
    h1: CuBuf,
    head: CuBuf,
    re: CuBuf,
    im: CuBuf,
    out: CuBuf,
}

/// Where the residual blocks' group norms take their statistics from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GnMode {
    /// The rows being decoded (the reference decoder's behaviour for a whole utterance).
    Own,
    /// The fixed statistics shipped with the engine.
    Fixed,
    /// Statistics of the piece so far: the fixed ones as a prior worth `prior` codes, plus the codes `[lo, hi)` of this window
    /// added to those of the earlier windows of the utterance (see `reset_running`).
    Running { lo: usize, hi: usize, prior: f32 },
}

pub struct CudaMio {
    gpu: CudaGpu,
    host: MioCodec,
    pipes: HashMap<&'static str, Pipe>,
    w: HashMap<String, CuBuf>,
    dummy: CuBuf,
    cond: RefCell<Vec<CuBuf>>,
    fixed_mean: CuBuf,
    fixed_var: CuBuf,
    /// Running group-norm sums (count, mean, squared deviations; three doubles per group of each of the eight norms).
    gn_state: CuBuf,
    inv_freq: CuBuf,
    tc: CuBuf,
    ts: CuBuf,
    win: CuBuf,
    work: RefCell<Option<Work>>,
    pub weight_bytes: usize,
}

impl CudaMio {
    pub fn new(dir: &Path) -> Result<CudaMio> {
        Self::on(CudaGpu::new(0)?, dir)
    }

    pub fn on(gpu: CudaGpu, dir: &Path) -> Result<CudaMio> {
        let host = MioCodec::load(dir)?;
        let mut pipes = HashMap::new();
        for e in ENTRIES {
            if !pipes.contains_key(e) {
                pipes.insert(e, gpu.kept_pipeline(SRC, e).with_context(|| format!("compiling {e}"))?);
            }
        }
        let mut s = CudaMio {
            dummy: gpu.alloc_bytes(64)?,
            cond: RefCell::new(vec![]),
            fixed_mean: gpu.alloc_bytes(8 * 32 * 4)?,
            fixed_var: gpu.alloc_bytes(8 * 32 * 4)?,
            gn_state: gpu.alloc_bytes(8 * 32 * 3 * 8)?,
            inv_freq: gpu.alloc_bytes(256)?,
            tc: gpu.alloc_bytes(4)?,
            ts: gpu.alloc_bytes(4)?,
            win: gpu.alloc_bytes(4)?,
            work: RefCell::new(None),
            gpu,
            host,
            pipes,
            w: HashMap::new(),
            weight_bytes: 0,
        };
        s.upload_all()?;
        Ok(s)
    }

    pub fn gpu(&self) -> &CudaGpu {
        &self.gpu
    }

    fn up(&mut self, name: &str, data: &[f32]) -> Result<()> {
        let b = self.gpu.upload_bytes(f32_bytes(data))?;
        self.weight_bytes += data.len() * 4;
        self.w.insert(name.to_string(), b);
        Ok(())
    }

    fn hw(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.host.w.get(name)?.to_vec())
    }

    fn cat(&self, names: &[String]) -> Result<Vec<f32>> {
        let mut v = vec![];
        for n in names {
            v.extend_from_slice(self.host.w.get(n)?);
        }
        Ok(v)
    }

    fn upload_stack(&mut self, p: &str, cfg: &StackCfg) -> Result<()> {
        for l in 0..cfg.layers {
            let lp = format!("{p}.layers.{l}");
            let qkv = self.cat(&["wq", "wk", "wv"].map(|n| format!("{lp}.attention.{n}.weight")))?;
            self.up(&format!("{lp}.qkv"), &qkv)?;
            let wo = self.hw(&format!("{lp}.attention.wo.weight"))?;
            self.up(&format!("{lp}.wo"), &wo)?;
            let w13 = self.cat(&["w1", "w3"].map(|n| format!("{lp}.feed_forward.{n}.weight")))?;
            self.up(&format!("{lp}.w13"), &w13)?;
            let w2 = self.hw(&format!("{lp}.feed_forward.w2.weight"))?;
            self.up(&format!("{lp}.w2"), &w2)?;
            if !cfg.adaln {
                for n in ["attention_norm", "ffn_norm"] {
                    for k in ["weight", "bias"] {
                        let v = self.hw(&format!("{lp}.{n}.{k}"))?;
                        self.up(&format!("{lp}.{n}.{k}"), &v)?;
                    }
                }
            }
        }
        if !cfg.adaln {
            for k in ["norm.weight", "norm.bias", "output_proj.weight", "output_proj.bias"] {
                let v = self.hw(&format!("{p}.{k}"))?;
                self.up(&format!("{p}.{k}"), &v)?;
            }
        }
        Ok(())
    }

    fn upload_all(&mut self) -> Result<()> {
        let (pre, dec) = (self.host.cfg.prenet.clone(), self.host.cfg.decoder.clone());
        self.upload_stack("wave_prenet", &pre)?;
        self.upload_stack("wave_decoder", &dec)?;
        for k in ["weight", "bias"] {
            let v = self.hw(&format!("local_quantizer.proj_out.{k}"))?;
            self.up(&format!("proj_out.{k}"), &v)?;
            let v = self.hw(&format!("istft_head.out.{k}"))?;
            self.up(&format!("head.{k}"), &v)?;
        }
        // the transposed convolution as one product: rows (j, co), columns ci
        let c = 512;
        let wu = self.hw("wave_conv_upsample.weight")?;
        let bu = self.hw("wave_conv_upsample.bias")?;
        let mut wr = vec![0f32; 2 * c * c];
        for ci in 0..c {
            for co in 0..c {
                for j in 0..2 {
                    wr[(j * c + co) * c + ci] = wu[(ci * c + co) * 2 + j];
                }
            }
        }
        let mut b2 = vec![0f32; 2 * c];
        for j in 0..2 {
            b2[j * c..(j + 1) * c].copy_from_slice(&bu);
        }
        self.up("up.weight", &wr)?;
        self.up("up.bias", &b2)?;
        for stack in ["wave_prior_net", "wave_post_net"] {
            for i in 0..self.host.cfg.res_blocks {
                let bp = format!("{stack}.blocks.{i}");
                for n in ["1", "2"] {
                    for k in ["weight", "bias"] {
                        let v = self.hw(&format!("{bp}.norm{n}.{k}"))?;
                        self.up(&format!("{bp}.norm{n}.{k}"), &v)?;
                    }
                    let cw = self.hw(&format!("{bp}.conv{n}.weight"))?;
                    let mut r = vec![0f32; c * 3 * c];
                    for co in 0..c {
                        for ci in 0..c {
                            for tap in 0..3 {
                                r[co * 3 * c + tap * c + ci] = cw[(co * c + ci) * 3 + tap];
                            }
                        }
                    }
                    self.up(&format!("{bp}.conv{n}.weight"), &r)?;
                    let v = self.hw(&format!("{bp}.conv{n}.bias"))?;
                    self.up(&format!("{bp}.conv{n}.bias"), &v)?;
                }
            }
        }
        self.set_fixed(&fixed_stats())?;
        let hd = pre_hd(&self.host.cfg.prenet);
        let inv: Vec<f32> = (0..hd / 2).map(|i| (1.0 / self.host.cfg.prenet.theta.powf(2.0 * i as f64 / hd as f64)) as f32).collect();
        self.inv_freq = self.gpu.upload_bytes(f32_bytes(&inv))?;
        let n = 1920;
        let tc: Vec<f32> = (0..n).map(|i| (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos() as f32).collect();
        let ts: Vec<f32> = (0..n).map(|i| (2.0 * std::f64::consts::PI * i as f64 / n as f64).sin() as f32).collect();
        let win: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos() as f32).collect();
        self.tc = self.gpu.upload_bytes(f32_bytes(&tc))?;
        self.ts = self.gpu.upload_bytes(f32_bytes(&ts))?;
        self.win = self.gpu.upload_bytes(f32_bytes(&win))?;
        Ok(())
    }

    /// Takes the voice: the decoder's modulation vectors for it are computed and uploaded, and the fixed group-norm
    /// statistics become those the voice gives on a few spoken sentences (`priming_codes`), since the later norms see
    /// activations that depend on the voice.
    pub fn set_voice(&mut self, voice: &[f32]) -> Result<()> {
        self.set_voice_only(voice)?;
        let stats = self.own_stats(&priming_codes())?;
        self.set_fixed(&stats)
    }

    /// Takes the voice without priming: the fixed statistics stay as they are.
    pub fn set_voice_only(&self, voice: &[f32]) -> Result<()> {
        let v = self.host.cond_vectors(voice)?;
        let mut bufs = vec![];
        for c in &v {
            bufs.push(self.gpu.upload_bytes(f32_bytes(c))?);
        }
        *self.cond.borrow_mut() = bufs;
        Ok(())
    }

    fn work(&self, codes: usize) -> Result<std::cell::RefMut<'_, Option<Work>>> {
        let mut w = self.work.borrow_mut();
        if w.as_ref().is_none_or(|x| x.cap < codes) {
            let cap = codes.max(160);
            let g = &self.gpu;
            let t2 = 2 * cap;
            *w = Some(Work {
                cap,
                codes: g.alloc_bytes(cap * 4)?,
                a: g.alloc_uninit(t2 * 768)?,
                b: g.alloc_uninit(t2 * 768)?,
                qkv: g.alloc_uninit(t2 * 3 * 768)?,
                // also holds the feed-forward's activations (`t2 * hid`, hid = 2048), not only the attention output
                att: g.alloc_uninit(t2 * 2048)?,
                ff: g.alloc_uninit(t2 * 2 * 2048)?,
                cols: g.alloc_uninit(t2 * 3 * 512)?,
                h1: g.alloc_uninit(t2 * 512)?,
                head: g.alloc_uninit(t2 * 1922)?,
                re: g.alloc_uninit(t2 * 961)?,
                im: g.alloc_uninit(t2 * 961)?,
                out: g.alloc_uninit(t2 * 480)?,
            });
        }
        Ok(w)
    }

    fn launch(&self, name: &'static str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: u32) -> Result<()> {
        self.gpu.dispatch_pipeline(&self.pipes[name], bufs, consts, grid, [block, 1, 1], 0)
    }

    fn wt(&self, name: &str) -> Result<&CuBuf> {
        self.w.get(name).ok_or_else(|| anyhow!("weight {name} missing"))
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, a: &CuBuf, w: &CuBuf, bias: Option<&CuBuf>, gate: Option<&CuBuf>, res: Option<&CuBuf>, c: &CuBuf, m: usize, n: usize, k: usize, ep: u32) -> Result<()> {
        self.launch(
            "mio_gemm",
            &[(a, 0), (w, 0), (bias.unwrap_or(&self.dummy), 0), (gate.unwrap_or(&self.dummy), 0), (res.unwrap_or(&self.dummy), 0), (c, 0)],
            &[m as u32, n as u32, k as u32, ep, u32::from(bias.is_some()), u32::from(gate.is_some())],
            [blocks(n, 64), blocks(m, 64), 1],
            256,
        )
    }

    /// One transformer stack over `t` rows of `x` (in place, width `cfg.dim`); the result is in `x`, or in `proj` when the
    /// stack narrows its output (`out_dim`).
    #[allow(clippy::too_many_arguments)]
    fn stack(&self, p: &str, cfg: &StackCfg, x: &CuBuf, xn: &CuBuf, wk: &Work, t: usize, out: &CuBuf) -> Result<()> {
        let (d, hd) = (cfg.dim, cfg.dim / cfg.heads);
        let cond = self.cond.borrow();
        for l in 0..cfg.layers {
            let lp = format!("{p}.layers.{l}");
            // attention
            if cfg.adaln {
                let c = &cond[2 * l];
                self.launch("mio_ln", &[(x, 0), (xn, 0), (&self.dummy, 0), (&self.dummy, 0), (c, 0), (c, (d * 4) as u64)], &[d as u32, bits(1e-5), 0, 1], [t as u32, 1, 1], 256)?;
            } else {
                self.launch("mio_ln", &[(x, 0), (xn, 0), (self.wt(&format!("{lp}.attention_norm.weight"))?, 0), (self.wt(&format!("{lp}.attention_norm.bias"))?, 0), (&self.dummy, 0), (&self.dummy, 0)], &[d as u32, bits(1e-5), 1, 0], [t as u32, 1, 1], 256)?;
            }
            self.gemm(xn, self.wt(&format!("{lp}.qkv"))?, None, None, None, &wk.qkv, t, 3 * d, d, 0)?;
            self.launch("mio_rope", &[(&wk.qkv, 0), (&self.inv_freq, 0)], &[t as u32, d as u32, hd as u32], [blocks(t * d, 256), 1, 1], 256)?;
            self.launch("mio_attn", &[(&wk.qkv, 0), (&wk.att, 0)], &[t as u32, d as u32, hd as u32, (cfg.window / 2) as u32, bits((hd as f32).powf(-0.5))], [t as u32, cfg.heads as u32, 1], 128)?;
            let gate = if cfg.adaln { Some((&cond[2 * l], (2 * d * 4) as u64)) } else { None };
            self.gemm_gate(&wk.att, self.wt(&format!("{lp}.wo"))?, gate, x, t, d, d)?;
            // feed-forward
            if cfg.adaln {
                let c = &cond[2 * l + 1];
                self.launch("mio_ln", &[(x, 0), (xn, 0), (&self.dummy, 0), (&self.dummy, 0), (c, 0), (c, (d * 4) as u64)], &[d as u32, bits(1e-5), 0, 1], [t as u32, 1, 1], 256)?;
            } else {
                self.launch("mio_ln", &[(x, 0), (xn, 0), (self.wt(&format!("{lp}.ffn_norm.weight"))?, 0), (self.wt(&format!("{lp}.ffn_norm.bias"))?, 0), (&self.dummy, 0), (&self.dummy, 0)], &[d as u32, bits(1e-5), 1, 0], [t as u32, 1, 1], 256)?;
            }
            let hid = self.host.w.get(&format!("{lp}.feed_forward.w1.weight"))?.len() / d;
            self.gemm(xn, self.wt(&format!("{lp}.w13"))?, None, None, None, &wk.ff, t, 2 * hid, d, 0)?;
            self.launch("mio_swiglu", &[(&wk.ff, 0), (&wk.att, 0)], &[t as u32, hid as u32], [blocks(t * hid, 256), 1, 1], 256)?;
            let gate = if cfg.adaln { Some((&cond[2 * l + 1], (2 * d * 4) as u64)) } else { None };
            self.gemm_gate(&wk.att, self.wt(&format!("{lp}.w2"))?, gate, x, t, d, hid)?;
        }
        if cfg.adaln {
            let c = &cond[2 * cfg.layers];
            self.launch("mio_ln", &[(x, 0), (out, 0), (&self.dummy, 0), (&self.dummy, 0), (c, 0), (c, (d * 4) as u64)], &[d as u32, bits(1e-5), 0, 1], [t as u32, 1, 1], 256)?;
        } else {
            self.launch("mio_ln", &[(x, 0), (xn, 0), (self.wt(&format!("{p}.norm.weight"))?, 0), (self.wt(&format!("{p}.norm.bias"))?, 0), (&self.dummy, 0), (&self.dummy, 0)], &[d as u32, bits(1e-5), 1, 0], [t as u32, 1, 1], 256)?;
            self.gemm(xn, self.wt(&format!("{p}.output_proj.weight"))?, Some(self.wt(&format!("{p}.output_proj.bias"))?), None, None, out, t, cfg.out_dim, d, 0)?;
        }
        Ok(())
    }

    /// x += gate * (a . w^T), the gate a vector at a byte offset in a buffer, or 1.
    fn gemm_gate(&self, a: &CuBuf, w: &CuBuf, gate: Option<(&CuBuf, u64)>, x: &CuBuf, t: usize, n: usize, k: usize) -> Result<()> {
        self.launch(
            "mio_gemm",
            &[(a, 0), (w, 0), (&self.dummy, 0), (gate.map_or(&self.dummy, |g| g.0), gate.map_or(0, |g| g.1)), (x, 0), (x, 0)],
            &[t as u32, n as u32, k as u32, 1, 0, u32::from(gate.is_some())],
            [blocks(n, 64), blocks(t, 64), 1],
            256,
        )
    }

    fn res_stack(&self, p: &str, fixed_from: usize, norm: GnMode, x: &CuBuf, wk: &Work, t: usize) -> Result<()> {
        let c = 512usize;
        let g = self.host.cfg.groups as u32;
        // the rows are twice the codes (the transposed convolution doubles them)
        let (mode, lo, hi, n0) = match norm {
            GnMode::Own => (0u32, 0u32, t as u32, 0u32),
            GnMode::Fixed => (1, 0, t as u32, 0),
            GnMode::Running { lo, hi, prior } => (2, 2 * lo as u32, 2 * hi as u32, (2.0 * prior).to_bits()),
        };
        for i in 0..self.host.cfg.res_blocks {
            let bp = format!("{p}.blocks.{i}");
            // h1 = conv1(silu(gn1(x))); x += conv2(silu(gn2(h1)))
            self.launch("mio_copy", &[(&wk.h1, 0), (x, 0)], &[(t * c) as u32], [blocks(t * c, 256), 1, 1], 256)?;
            for (n, which) in [("1", 0usize), ("2", 1)] {
                let off = ((fixed_from + 2 * i + which) * 32 * 4) as u64;
                self.launch(
                    "mio_gn",
                    &[(&wk.h1, 0), (self.wt(&format!("{bp}.norm{n}.weight"))?, 0), (self.wt(&format!("{bp}.norm{n}.bias"))?, 0), (&self.fixed_mean, off), (&self.fixed_var, off), (&self.gn_state, 6 * off)],
                    &[t as u32, c as u32, g, mode, lo, hi, n0],
                    [g, 1, 1],
                    256,
                )?;
                self.launch("mio_im2col3", &[(&wk.h1, 0), (&wk.cols, 0)], &[t as u32, c as u32], [blocks(t * 3 * c, 256), 1, 1], 256)?;
                let cw = self.wt(&format!("{bp}.conv{n}.weight"))?;
                let cb = self.wt(&format!("{bp}.conv{n}.bias"))?;
                if which == 0 {
                    self.gemm(&wk.cols, cw, Some(cb), None, None, &wk.h1, t, c, 3 * c, 0)?;
                } else {
                    self.gemm(&wk.cols, cw, Some(cb), None, Some(x), x, t, c, 3 * c, 3)?;
                }
            }
        }
        Ok(())
    }

    /// Codes to samples (`960 * codes.len()`).
    pub fn decode(&self, codes: &[u32], norm: Norm) -> Result<Vec<f32>> {
        self.decode_with(codes, match norm {
            Norm::Own => GnMode::Own,
            Norm::Fixed => GnMode::Fixed,
        })
    }

    /// Replace the fixed group-norm statistics: eight (mean, variance) pairs of 32 numbers each.
    pub fn set_fixed(&mut self, fx: &[(Vec<f32>, Vec<f32>)]) -> Result<()> {
        ensure!(fx.len() == 8 && fx.iter().all(|p| p.0.len() == 32 && p.1.len() == 32), "eight norms of 32 groups");
        let (m, v): (Vec<f32>, Vec<f32>) = (fx.iter().flat_map(|p| p.0.clone()).collect(), fx.iter().flat_map(|p| p.1.clone()).collect());
        self.fixed_mean = self.gpu.upload_bytes(f32_bytes(&m))?;
        self.fixed_var = self.gpu.upload_bytes(f32_bytes(&v))?;
        Ok(())
    }

    /// The group-norm statistics a whole-utterance decode of `codes` (this voice) uses: eight (mean, variance) pairs of 32 numbers.
    pub fn own_stats(&mut self, codes: &[u32]) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        self.decode_dev(codes, GnMode::Own)?;
        let mut raw = vec![0u8; 8 * 32 * 3 * 8];
        self.gpu.read_bytes(&self.gn_state, 0, &mut raw)?;
        let d: Vec<f64> = raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
        self.reset_running()?;
        Ok((0..8).map(|l| ((0..32).map(|g| d[(l * 32 + g) * 3 + 1] as f32).collect(), (0..32).map(|g| d[(l * 32 + g) * 3 + 2] as f32).collect())).collect())
    }

    /// Forget the running group-norm sums: the next piece decoded with `GnMode::Running` starts a new utterance.
    pub fn reset_running(&mut self) -> Result<()> {
        self.gpu.write_bytes(&mut self.gn_state, 0, &[0u8; 8 * 32 * 3 * 8])
    }

    /// Codes to samples with the group-norm statistics given by `mode`.
    pub fn decode_with(&self, codes: &[u32], norm: GnMode) -> Result<Vec<f32>> {
        self.decode_dev(codes, norm)?;
        let n = codes.len() * SAMPLES_PER_CODE;
        let mut out = vec![0u8; n * 4];
        let w = self.work.borrow();
        self.gpu.read_bytes(&w.as_ref().expect("work").out, 0, &mut out)?;
        Ok(out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn decode_dev(&self, codes: &[u32], norm: GnMode) -> Result<()> {
        ensure!(!codes.is_empty(), "no codes");
        ensure!(self.cond.borrow().len() == 2 * self.host.cfg.decoder.layers + 1, "no voice was set");
        ensure!(codes.iter().all(|&c| c < 12800), "a code outside the codebook of 12800");
        let t = codes.len();
        let t2 = 2 * t;
        let mut wg = self.work(t)?;
        let wk = wg.as_mut().expect("work");
        let raw: Vec<u8> = codes.iter().flat_map(|c| c.to_le_bytes()).collect();
        self.gpu.write_bytes(&mut wk.codes, 0, &raw)?;
        let wk = &*wk;
        self.launch("mio_content", &[(&wk.codes, 0), (self.wt("proj_out.weight")?, 0), (self.wt("proj_out.bias")?, 0), (&wk.a, 0)], &[t as u32, 768], [blocks(t * 768, 256), 1, 1], 256)?;
        // prenet: the stream in `a`, the normalised rows in `b`, the narrowed result in `h1`
        self.stack("wave_prenet", &self.host.cfg.prenet, &wk.a, &wk.b, wk, t, &wk.h1)?;
        // upsample: [t][512] -> [2t][512] by one product
        self.gemm(&wk.h1, self.wt("up.weight")?, Some(self.wt("up.bias")?), None, None, &wk.a, t, 1024, 512, 0)?;
        self.res_stack("wave_prior_net", 0, norm, &wk.a, wk, t2)?;
        self.stack("wave_decoder", &self.host.cfg.decoder, &wk.a, &wk.b, wk, t2, &wk.a)?;
        self.res_stack("wave_post_net", 2 * self.host.cfg.res_blocks, norm, &wk.a, wk, t2)?;
        self.gemm(&wk.a, self.wt("head.weight")?, Some(self.wt("head.bias")?), None, None, &wk.head, t2, 1922, 512, 0)?;
        self.launch("mio_spec", &[(&wk.head, 0), (&wk.re, 0), (&wk.im, 0)], &[t2 as u32], [blocks(t2 * 961, 256), 1, 1], 256)?;
        let n_out = t2 * 480;
        self.launch("mio_istft", &[(&wk.re, 0), (&wk.im, 0), (&self.tc, 0), (&self.ts, 0), (&self.win, 0), (&wk.out, 0)], &[t2 as u32, n_out as u32], [blocks(n_out, 256), 1, 1], 256)?;
        Ok(())
    }
}

fn pre_hd(c: &StackCfg) -> usize {
    c.dim / c.heads
}
