//! Kokoro-82M text to speech on CUDA: the network of `ojas_cpu::cpu_tts`, on the kernels in
//! `crate::tts_kernels`. Every tensor stays on the card from the phoneme ids to the samples,
//! except the durations, which come back once per utterance piece: they set the length of
//! everything after them.
//!
//! Convolutions are implicit GEMMs over channel-major tensors with the style normalisation,
//! the activation and the residual folded into the kernel's loads and stores; transposed
//! convolutions are a GEMM followed by an overlap-add; the recurrent layers are one block per
//! direction.

use crate::qwen35::{blocks, f32_bytes};
use crate::tts_kernels::SRC;
use crate::kernels::cnn;
use crate::vae::cv_search;
use crate::{CuBuf, CudaGpu};
use anyhow::{anyhow, ensure, Context, Result};
use ojas_cpu::cpu_tts::{round_even, Config, Noise, Stages, Weights, T};
use std::collections::HashMap;
use std::path::Path;

type Pipe = crate::CuPipeline;

/// A device buffer with the number of floats it holds.
pub struct Dev {
    pub buf: CuBuf,
    pub n: usize,
}

/// One convolution launch.
struct Cv<'a> {
    x: &'a Dev,
    w: &'a CuBuf,
    out: &'a Dev,
    bias: Option<&'a CuBuf>,
    r: Option<(&'a Dev, usize, usize)>,
    affine: Option<&'a Dev>,
    /// the input already prepared (f16, through the affine map and activation) by `stats_prep`
    xh: Option<&'a Dev>,
    alpha: Option<&'a CuBuf>,
    cin: usize,
    cout: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    dil: usize,
    tin: usize,
    tout: usize,
    act: u32,
    slope: f32,
    oscale: f32,
    accum: bool,
    /// ask for the per-channel sums of the output (for the normalisation that follows), where the kernel can make them
    want_stats: bool,
}

pub struct CudaKokoro {
    gpu: CudaGpu,
    pub cfg: Config,
    w: HashMap<String, CuBuf>,
    pipes: HashMap<&'static str, Pipe>,
    dummy: CuBuf,
    /// the concatenated style projections of the prosody predictor and of the decoder, and where
    /// each layer's `[gamma | beta]` starts in the result
    fc_w: Vec<CuBuf>,
    fc_b: Vec<CuBuf>,
    fc_rows: [usize; 2],
    fc_at: HashMap<String, (usize, usize)>,
    pub weight_bytes: usize,
    /// convolutions on the tensor cores (f16 operands, f32 sums); `OJAS_TTS_SUMS=f32` turns it off
    tensor: bool,
    /// f16 copies of the convolution weights (rows padded to 32), keyed by the address of the f32 copy
    w16: HashMap<usize, CuBuf>,
    /// products of the dense layers carry both halves of each f16-split operand (`OJAS_TTS_SUMS=f16` drops it)
    split: bool,
    /// the product tiles of the image-and-video convolutions (`cnn_cv`) carry the convolutions their cost rule
    /// picks them for; `OJAS_TTS_CV=off` leaves them all to the kernels of this file
    cv: bool,
    /// products without a split of K write their output from the tile's epilogue (`OJAS_TTS_CV=split` goes through the parts)
    direct: bool,
    /// the product tiles add the products of every 128 inputs in f16 before they join the f32 sums (`OJAS_TTS_HSUM=off` keeps f32 throughout)
    hsum: bool,
    /// host staging area of `fetch`
    stage: std::cell::RefCell<Vec<u8>>,
    /// the weights of matrix products as `[hi | hi | lo]` f16 rows (3 x k), keyed by the address of the f32 copy
    w3: std::cell::RefCell<HashMap<usize, CuBuf>>,
    /// f16 weights in tap-major order (`[cout][tap][cin padded to 8]`, rows padded to 32) and the padded input channels
    w16t: HashMap<usize, (CuBuf, usize)>,
    /// the distinct convolutions of the passes run since `record_convs(true)`, with how often each ran
    seen: std::cell::RefCell<Option<Vec<(ConvKey, usize)>>>,
}

/// What makes two convolutions the same work: the shape and the weights (by address).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ConvKey {
    pub cin: usize,
    pub cout: usize,
    pub kw: usize,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
    pub tin: usize,
    pub tout: usize,
    pub residual: bool,
    pub bias: bool,
    w: usize,
}

const ENTRIES: [&str; 45] = [
    "tts_gemm", "tts_gemm_mma", "tts_softmax", "tts_conv", "tts_conv_mma", "tts_conv_mma2", "tts_prep", "tts_stats", "tts_stats_prep", "tts_affine_act", "tts_dw_convt", "tts_col2im", "tts_ln", "tts_ln_cm",
    "tts_gather", "tts_transpose", "tts_copy2d", "tts_fill_cols", "tts_expand_rows", "tts_expand_cols",
    "tts_duration", "tts_attn", "tts_lstm", "tts_lstm_coop", "tts_src_phase", "tts_source", "tts_stft", "tts_istft",
    "tts_prep_t", "tts_cv_fin", "tts_cv64x64s4", "tts_cv64x128s3", "tts_cv128x64s3", "tts_cv128x128s3", "tts_cv64x64s4h", "tts_cv64x128s3h", "tts_cv128x64s3h", "tts_cv128x128s3h", "tts_cv64x64s4p", "tts_cv64x128s3p", "tts_cv128x64s3p", "tts_cv128x128s3p", "tts_stats_fin", "tts_split3", "tts_dense_fin",
];

/// The product tile of `bm` x `bn` (stages by size): sums of 128 inputs in f16 (`half`), or the parts of a split K (`part`).
fn tile_entry(bm: u16, bn: u16, half: bool, part: bool) -> &'static str {
    match (bm, bn, half, part) {
        (64, 64, false, false) => "tts_cv64x64s4",
        (64, 128, false, false) => "tts_cv64x128s3",
        (128, 64, false, false) => "tts_cv128x64s3",
        (128, 128, false, false) => "tts_cv128x128s3",
        (64, 64, true, _) => "tts_cv64x64s4h",
        (64, 128, true, _) => "tts_cv64x128s3h",
        (128, 64, true, _) => "tts_cv128x64s3h",
        (128, 128, true, _) => "tts_cv128x128s3h",
        (64, 64, _, true) => "tts_cv64x64s4p",
        (64, 128, _, true) => "tts_cv64x128s3p",
        (128, 64, _, true) => "tts_cv128x64s3p",
        _ => "tts_cv128x128s3p",
    }
}

fn bits(v: f32) -> u32 {
    v.to_bits()
}

impl CudaKokoro {
    pub fn new(dir: &Path) -> Result<CudaKokoro> {
        let gpu = CudaGpu::new(0)?;
        // buffers freed during a pass stay in the stream-ordered pool: without it each synchronisation hands
        // the memory back to the driver and the next pass maps it again, about 10 ms for the 24 s text
        gpu.keep_pool_memory()?;
        let cfg = Config::from_json(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        let hw = Weights::load(&dir.join("kokoro-v1_0.pth"))?;
        let mut pipes = HashMap::new();
        for e in ENTRIES {
            if !pipes.contains_key(e) {
                pipes.insert(e, gpu.kept_pipeline(SRC, e).with_context(|| format!("compiling {e}"))?);
            }
        }
        let mut k = CudaKokoro {
            dummy: gpu.alloc_bytes(64)?,
            gpu,
            cfg,
            w: HashMap::new(),
            pipes,
            w16: HashMap::new(),
            fc_w: vec![],
            fc_b: vec![],
            fc_rows: [0, 0],
            fc_at: HashMap::new(),
            weight_bytes: 0,
            tensor: std::env::var("OJAS_TTS_SUMS").map_or(true, |v| v != "f32"),
            split: std::env::var("OJAS_TTS_SUMS").map_or(true, |v| v != "f16"),
            seen: std::cell::RefCell::new(None),
            cv: std::env::var("OJAS_TTS_CV").map_or(true, |v| v != "off"),
            direct: std::env::var("OJAS_TTS_CV").map_or(true, |v| v != "split"),
            hsum: std::env::var("OJAS_TTS_HSUM").map_or(true, |v| v != "off"),
            w3: std::cell::RefCell::new(HashMap::new()),
            stage: std::cell::RefCell::new(Vec::new()),
            w16t: HashMap::new(),
        };
        k.upload_weights(&hw)?;
        Ok(k)
    }

    fn up(&mut self, name: &str, data: &[f32]) -> Result<()> {
        let b = self.gpu.upload_bytes(f32_bytes(data))?;
        self.weight_bytes += data.len() * 4;
        self.w.insert(name.to_string(), b);
        Ok(())
    }

    fn upload_weights(&mut self, hw: &Weights) -> Result<()> {
        let mut skip: Vec<String> = vec![];
        // recurrent layers: both directions' input weights stacked, both biases summed, the
        // recurrent weights transposed (input index major) so a warp reads them contiguously
        let lstm: Vec<String> = hw.map.keys().filter(|k| k.ends_with(".weight_ih_l0")).map(|k| k.trim_end_matches(".weight_ih_l0").to_string()).collect();
        for p in lstm {
            let (mut wih, mut bias, mut whht) = (vec![], vec![], vec![]);
            for suf in ["", "_reverse"] {
                let g = |n: &str| hw.get(&format!("{p}.{n}_l0{suf}"));
                wih.extend_from_slice(g("weight_ih")?);
                bias.extend(g("bias_ih")?.iter().zip(g("bias_hh")?).map(|(a, b)| a + b));
                let hh = g("weight_hh")?; // [1024][256]
                let mut t = vec![0f32; 256 * 1024];
                for j in 0..1024 {
                    for kk in 0..256 {
                        t[kk * 1024 + j] = hh[j * 256 + kk];
                    }
                }
                whht.extend(t);
                for n in ["weight_ih", "bias_ih", "weight_hh", "bias_hh"] {
                    skip.push(format!("{p}.{n}_l0{suf}"));
                }
            }
            self.up(&format!("{p}.wih"), &wih)?;
            self.up(&format!("{p}.bg"), &bias)?;
            self.up(&format!("{p}.whht"), &whht)?;
        }
        // style projections, grouped by who feeds them: the predictor reads the second half of
        // the style, the decoder the first
        let mut names: Vec<&String> = hw.map.keys().filter(|k| k.ends_with(".fc.weight")).collect();
        names.sort();
        let mut groups: [(Vec<f32>, Vec<f32>); 2] = [(vec![], vec![]), (vec![], vec![])];
        for n in names {
            let g = usize::from(n.starts_with("decoder."));
            let base = n.trim_end_matches(".weight").to_string();
            self.fc_at.insert(base.trim_end_matches(".fc").to_string(), (g, groups[g].1.len()));
            groups[g].0.extend_from_slice(hw.get(n)?);
            groups[g].1.extend_from_slice(hw.get(&format!("{base}.bias"))?);
            skip.push(n.clone());
            skip.push(format!("{base}.bias"));
        }
        for g in 0..2 {
            self.fc_rows[g] = groups[g].1.len();
            self.fc_w.push(self.gpu.upload_bytes(f32_bytes(&groups[g].0))?);
            self.fc_b.push(self.gpu.upload_bytes(f32_bytes(&groups[g].1))?);
            self.weight_bytes += (groups[g].0.len() + groups[g].1.len()) * 4;
        }
        // attention: query, key and value projections as one
        let l = "bert.encoder.albert_layer_groups.0.albert_layers.0.attention";
        let (mut qkv, mut qkvb) = (vec![], vec![]);
        for n in ["query", "key", "value"] {
            qkv.extend_from_slice(hw.get(&format!("{l}.{n}.weight"))?);
            qkvb.extend_from_slice(hw.get(&format!("{l}.{n}.bias"))?);
            skip.push(format!("{l}.{n}.weight"));
            skip.push(format!("{l}.{n}.bias"));
        }
        self.up("qkv.weight", &qkv)?;
        self.up("qkv.bias", &qkvb)?;
        let skip: std::collections::HashSet<&String> = skip.iter().collect();
        let mut convs: Vec<(&String, &T)> = vec![];
        for (n, t) in &hw.map {
            if !skip.contains(n) && n != "bert.pooler.weight" && n != "bert.pooler.bias" {
                self.up(n, &t.data)?;
                if n.ends_with(".weight") && t.shape.len() == 3 {
                    convs.push((n, t));
                }
            }
        }
        // the f16 copies of the convolution weights (rows, and taps outermost for the product tiles), made on every core
        let made = |&(n, t): &(&String, &T)| -> (String, Vec<u8>, Vec<u8>, usize) {
            let sh = &t.shape;
            let (rows, k) = (sh[0], sh[1] * sh[2]);
            let kp = k.div_ceil(32) * 32;
            let mut bytes = vec![0u8; rows * kp * 2];
            for r in 0..rows {
                for (i, v) in t.data[r * k..(r + 1) * k].iter().enumerate() {
                    bytes[(r * kp + i) * 2..(r * kp + i) * 2 + 2].copy_from_slice(&half::f16::from_f32(*v).to_le_bytes());
                }
            }
            let (cin, kw) = (sh[1], sh[2]);
            let cp = cin.div_ceil(8) * 8;
            let kt = (kw * cp).div_ceil(32) * 32;
            let mut tb = vec![0u8; rows * kt * 2];
            for r in 0..rows {
                for ci in 0..cin {
                    for tap in 0..kw {
                        let o = (r * kt + tap * cp + ci) * 2;
                        tb[o..o + 2].copy_from_slice(&half::f16::from_f32(t.data[(r * cin + ci) * kw + tap]).to_le_bytes());
                    }
                }
            }
            (n.clone(), bytes, tb, cp)
        };
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut done: Vec<(String, Vec<u8>, Vec<u8>, usize)> = std::thread::scope(|sc| {
            let workers: Vec<_> = (0..threads).map(|_| sc.spawn(|| {
                let mut mine = vec![];
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(c) = convs.get(i) else { break };
                    mine.push((i, made(c)));
                }
                mine
            })).collect();
            let mut all: Vec<(usize, (String, Vec<u8>, Vec<u8>, usize))> = workers.into_iter().flat_map(|w| w.join().unwrap()).collect();
            all.sort_by_key(|(i, _)| *i);
            all.into_iter().map(|(_, v)| v).collect()
        });
        let (mut half_rows, mut tap_rows) = (vec![], vec![]);
        for (n, bytes, tb, cp) in done.drain(..) {
            half_rows.push((n.clone(), bytes));
            tap_rows.push((n, tb, cp));
        }
        for (n, bytes) in half_rows {
            let b = self.gpu.upload_bytes(&bytes)?;
            self.weight_bytes += bytes.len();
            let addr = self.w.get(&n).map(|b| b as *const CuBuf as usize).ok_or_else(|| anyhow!("weight {n} missing"))?;
            self.w16.insert(addr, b);
        }
        for (n, bytes, cp) in tap_rows {
            let b = self.gpu.upload_bytes(&bytes)?;
            self.weight_bytes += bytes.len();
            let addr = self.w.get(&n).map(|b| b as *const CuBuf as usize).ok_or_else(|| anyhow!("weight {n} missing"))?;
            self.w16t.insert(addr, (b, cp));
        }
        Ok(())
    }

    /// Start (or stop) listing the distinct convolutions the passes run.
    pub fn record_convs(&self, on: bool) {
        *self.seen.borrow_mut() = on.then(Vec::new);
    }

    /// Time every recorded convolution on its own, `reps` launches between two syncs, and return
    /// `(shape, runs per pass, microseconds per launch)`. The input is prepared f16 data, so the
    /// figure is the convolution kernel alone.
    pub fn bench_convs(&self, reps: usize) -> Result<Vec<(ConvKey, usize, f64)>> {
        let seen = self.seen.borrow().clone().ok_or_else(|| anyhow!("record_convs(true) and run a pass first"))?;
        let mut rows = vec![];
        for (k, runs) in seen {
            let host: Vec<f32> = (0..k.cin * k.tin).map(|i| ((i as u32).wrapping_mul(2654435761) >> 8) as f32 / 16777216.0 - 0.5).collect();
            let x = self.put(&host)?;
            let out = self.dev(k.cout * k.tout)?;
            let r = self.dev(k.cout * k.tout)?;
            let (name, w) = self.w.iter().find(|(_, b)| *b as *const CuBuf as usize == k.w).ok_or_else(|| anyhow!("weights gone"))?;
            let _ = name;
            let cv = Cv {
                x: &x, w, out: &out, bias: k.bias.then_some(w), r: k.residual.then_some((&r, k.tout, 1)), affine: None, xh: Some(&x), alpha: None,
                cin: k.cin, cout: k.cout, kw: k.kw, stride: k.stride, pad: k.pad, dil: k.dil, tin: k.tin, tout: k.tout, act: 0, slope: 1.0, oscale: 1.0, accum: false, want_stats: false,
            };
            for _ in 0..3 {
                self.conv(&cv)?;
            }
            self.gpu.sync()?;
            let mut best = f64::MAX;
            for _ in 0..25 {
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    self.conv(&cv)?;
                }
                self.gpu.sync()?;
                best = best.min(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
            }
            rows.push((k, runs, best));
        }
        Ok(rows)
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

    fn launch(&self, name: &'static str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: u32, smem: u32) -> Result<()> {
        self.gpu.dispatch_pipeline(&self.pipes[name], bufs, consts, grid, [block, 1, 1], smem)
    }

    fn launch_t(&self, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3]) -> Result<()> {
        self.gpu.dispatch_pipeline(&self.pipes["tts_transpose"], bufs, consts, grid, [32, 8, 1], 0)
    }

    /// `n` floats of `src` (from float `so`) to `dst` (from float `d0`).
    fn copy(&self, src: &Dev, so: usize, dst: &Dev, d0: usize, n: usize) -> Result<()> {
        self.launch("tts_copy2d", &[(&src.buf, so as u64 * 4), (&dst.buf, d0 as u64 * 4)], &[n as u32, 1, 1, 1, 0, 0], [blocks(n, 256), 1, 1], 256, 0)
    }

    /// `C[m][n] = A . B` with strides, see `tts_gemm`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, a: &CuBuf, a_off: u64, b: &CuBuf, b_off: u64, c: &CuBuf, c_off: u64, bias: Option<&CuBuf>, m: usize, n: usize, k: usize, sa: (usize, usize), sb: (usize, usize), ldc: usize, bias_mode: u32, act: u32, bslope: f32) -> Result<()> {
        self.gemm_batched(a, a_off, b, b_off, c, c_off, bias, m, n, k, sa, sb, ldc, bias_mode, act, bslope, 1, (0, 0, 0))
    }

    /// `gemm` repeated `batch` times, the operands advancing by `bs` (A, B, C) elements.
    #[allow(clippy::too_many_arguments)]
    fn gemm_batched(&self, a: &CuBuf, a_off: u64, b: &CuBuf, b_off: u64, c: &CuBuf, c_off: u64, bias: Option<&CuBuf>, m: usize, n: usize, k: usize, sa: (usize, usize), sb: (usize, usize), ldc: usize, bias_mode: u32, act: u32, bslope: f32, batch: usize, bs: (usize, usize, usize)) -> Result<()> {
        let bias = bias.unwrap_or(&self.dummy);
        let mut consts = vec![m as u32, n as u32, k as u32, sa.0 as u32, sa.1 as u32, sb.0 as u32, sb.1 as u32, ldc as u32, bias_mode, act, bits(bslope)];
        let bufs = [(a, a_off), (b, b_off), (c, c_off), (bias, 0)];
        if self.tensor {
            consts.extend([bs.0 as u32, bs.1 as u32, bs.2 as u32, u32::from(self.split)]);
            return self.launch("tts_gemm_mma", &bufs, &consts, [blocks(n, 64), blocks(m, 64), batch as u32], 128, 0);
        }
        for i in 0..batch {
            let bufs = [(a, a_off + (i * bs.0) as u64 * 4), (b, b_off + (i * bs.1) as u64 * 4), (c, c_off + (i * bs.2) as u64 * 4), (bias, 0)];
            self.launch("tts_gemm", &bufs, &consts, [blocks(n, 64), blocks(m, 64), 1], 256, 0)?;
        }
        Ok(())
    }

    /// `Y[t][n] = X[t][:] . W[n][:] + b`, with a row stride on the output.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, x: &Dev, w: &str, bias: Option<&str>, t: usize, k: usize, n: usize, y: &Dev, y_col: usize, ldy: usize, act: u32) -> Result<()> {
        let wb = self.wt(w)?;
        let bb = bias.map(|b| self.wt(b)).transpose()?;
        if self.tensor && self.cv && self.split && k % 32 == 0 && n >= 64 {
            return self.linear_cv(x, wb, bb, t, k, n, y, y_col, ldy, act);
        }
        self.gemm(&x.buf, 0, wb, 0, &y.buf, y_col as u64 * 4, bb, t, n, k, (k, 1), (1, k), ldy, if bias.is_some() { 2 } else { 0 }, act, 1.0)
    }

    /// `linear` on the product tiles with every operand carried as a high and a low f16 part: one product of
    /// 3k inputs, `[hi | lo | hi]` against `[hi | hi | lo]`, with f32 sums (about 20 bits of each factor).
    #[allow(clippy::too_many_arguments)]
    fn linear_cv(&self, x: &Dev, w: &CuBuf, bias: Option<&CuBuf>, t: usize, k: usize, n: usize, y: &Dev, y_col: usize, ldy: usize, act: u32) -> Result<()> {
        let key = w as *const CuBuf as usize;
        if !self.w3.borrow().contains_key(&key) {
            let mut raw = vec![0u8; n * k * 4];
            self.gpu.read_bytes(w, 0, &mut raw)?;
            let mut out = vec![0u8; n * 3 * k * 2];
            for r in 0..n {
                for c in 0..k {
                    let v = f32::from_le_bytes(raw[(r * k + c) * 4..(r * k + c) * 4 + 4].try_into().expect("four bytes"));
                    let hi = half::f16::from_f32(v);
                    let lo = half::f16::from_f32(v - hi.to_f32());
                    let o = (r * 3 * k + c) * 2;
                    out[o..o + 2].copy_from_slice(&hi.to_le_bytes());
                    out[o + 2 * k..o + 2 * k + 2].copy_from_slice(&hi.to_le_bytes());
                    out[o + 4 * k..o + 4 * k + 2].copy_from_slice(&lo.to_le_bytes());
                }
            }
            let b = self.gpu.upload_bytes(&out)?;
            self.w3.borrow_mut().insert(key, b);
        }
        let w3m = self.w3.borrow();
        let w3 = &w3m[&key];
        let kk = 3 * k;
        let xh = self.dev((t * kk).div_ceil(2))?;
        self.launch("tts_split3", &[(&x.buf, 0), (&xh.buf, 0)], &[t as u32, k as u32], [blocks(t * k, 256), 1, 1], 256, 0)?;
        let (_, (bm, bn, stages, parts)) = cv_search(t, n, kk, false, &[(64, 64, 4), (64, 128, 3), (128, 64, 3), (128, 128, 3)]).unwrap_or((0.0, (64, 64, 4, 1)));
        let flags = u32::from(bias.is_some()) | 64 | if act == 1 { 128 } else { 0 };
        let splits = usize::from(parts);
        let out_at = (&y.buf, y_col as u64 * 4);
        let grid_of = |parts: usize| {
            let mut g = cnn::igemm_grid(t, n, bm, bn);
            g[2] = parts as u32;
            g
        };
        if splits == 1 {
            let key = tile_entry(bm, bn, false, false);
            let shared = (u32::from(stages) * u32::from(bm + bn) * 64).max(u32::from(bn) * (u32::from(bm) + 4) * 4);
            let consts = [0, 0, t, n, kk, kk, kk, 1, ldy, 0, 1, flags as usize].map(|v| v as u32);
            let mut consts = consts.to_vec();
            consts.push(bits(1.0));
            consts.push(1);
            return self.launch(
                key,
                &[(&xh.buf, 0), (w3, 0), out_at, (bias.unwrap_or(&self.dummy), 0), (&self.dummy, 0), (&self.dummy, 0)],
                &consts,
                grid_of(1),
                u32::from(bm / 32 * bn / 64 * 32),
                shared,
            );
        }
        let part = self.gpu.alloc_uninit(splits * t * n)?;
        let shared = u32::from(stages) * u32::from(bm + bn) * 64;
        let mut consts = [0, 0, t, n, kk, kk, kk, 1, 0, 0, 1, 0].map(|v| v as u32).to_vec();
        consts.push(bits(1.0));
        consts.push(splits as u32);
        self.launch(
            tile_entry(bm, bn, false, true),
            &[(&xh.buf, 0), (w3, 0), (&part, 0), (&self.dummy, 0), (&self.dummy, 0), (&self.dummy, 0)],
            &consts,
            grid_of(splits),
            u32::from(bm / 32 * bn / 64 * 32),
            shared,
        )?;
        self.launch(
            "tts_dense_fin",
            &[(&part, 0), (bias.unwrap_or(&self.dummy), 0), out_at],
            &[t as u32, n as u32, splits as u32, ldy as u32, flags],
            [blocks(t * n, 256), 1, 1],
            256,
            0,
        )
    }

    fn conv(&self, c: &Cv) -> Result<()> {
        self.conv_s(c).map(|_| ())
    }

    /// `conv`; with `want_stats`, the sums of the output's values and of their squares per channel (f64, the sums
    /// first) when the kernel made them.
    fn conv_s(&self, c: &Cv) -> Result<Option<CuBuf>> {
        if let Some(seen) = self.seen.borrow_mut().as_mut() {
            let key = ConvKey { cin: c.cin, cout: c.cout, kw: c.kw, stride: c.stride, pad: c.pad, dil: c.dil, tin: c.tin, tout: c.tout, residual: c.r.is_some(), bias: c.bias.is_some(), w: c.w as *const CuBuf as usize };
            match seen.iter_mut().find(|(k, _)| *k == key) {
                Some((_, n)) => *n += 1,
                None => seen.push((key, 1)),
            }
        }
        let mut flags = 0u32;
        if c.bias.is_some() {
            flags |= 1;
        }
        if c.r.is_some() {
            flags |= 2;
        }
        if c.affine.is_some() {
            flags |= 4;
        }
        if c.accum {
            flags |= 16;
        }
        let (rb, rld, rdiv) = c.r.map_or((&self.dummy, 0, 1), |(d, ld, div)| (&d.buf, ld, div));
        if self.tensor && self.cv {
            if let Some(done) = self.conv_cv(c, flags, rb, rld, rdiv)? {
                return Ok(done);
            }
        }
        self.conv_old(c, flags, rb, rld, rdiv)?;
        Ok(None)
    }

    fn conv_old(&self, c: &Cv, flags: u32, rb: &CuBuf, rld: usize, rdiv: usize) -> Result<()> {
        let (sc, sh) = match c.affine {
            Some(a) => ((&a.buf, 0u64), (&a.buf, (a.n / 2) as u64 * 4)),
            None => ((&self.dummy, 0), (&self.dummy, 0)),
        };
        let consts = [
            c.cin as u32, c.cout as u32, c.kw as u32, c.stride as u32, c.pad as u32, c.dil as u32, c.tin as u32, c.tout as u32,
            c.tin as u32, c.tout as u32, rld as u32, rdiv as u32, flags, c.act, bits(c.slope), bits(c.oscale),
        ];
        if self.tensor {
            let own;
            let xh = match c.xh {
                Some(h) => h,
                None => {
                    own = self.dev((c.cin * c.tin).div_ceil(2))?;
                    self.launch(
                        "tts_prep",
                        &[(&c.x.buf, 0), sc, sh, (c.alpha.unwrap_or(&self.dummy), 0), (&own.buf, 0)],
                        &[c.cin as u32, c.tin as u32, c.affine.is_some() as u32, c.act, bits(c.slope)],
                        [blocks(c.cin * c.tin, 256), 1, 1],
                        256,
                        0,
                    )?;
                    &own
                }
            };
            let consts = [
                c.cin as u32, c.cout as u32, c.kw as u32, c.stride as u32, c.pad as u32, c.dil as u32, c.tin as u32, c.tout as u32,
                c.tout as u32, rld as u32, rdiv as u32, flags, bits(c.oscale),
            ];
            if let Some(w16) = self.w16.get(&(c.w as *const CuBuf as usize)).filter(|_| c.cin * c.kw <= 4096 && c.cin * c.tin < (1 << 31)) {
                let mut consts = consts.to_vec();
                consts.push((c.cin * c.kw).div_ceil(32) as u32 * 32);
                return self.launch(
                    "tts_conv_mma2",
                    &[(&xh.buf, 0), (w16, 0), (&c.out.buf, 0), (c.bias.unwrap_or(&self.dummy), 0), (rb, 0)],
                    &consts,
                    [blocks(c.tout, 64), blocks(c.cout, 128), 1],
                    256,
                    (c.cin * c.kw * 8) as u32,
                );
            }
            return self.launch(
                "tts_conv_mma",
                &[(&xh.buf, 0), (c.w, 0), (&c.out.buf, 0), (c.bias.unwrap_or(&self.dummy), 0), (rb, 0)],
                &consts,
                [blocks(c.tout, 64), blocks(c.cout, 64), 1],
                128,
                0,
            );
        }
        self.launch(
            "tts_conv",
            &[(&c.x.buf, 0), (c.w, 0), (&c.out.buf, 0), (c.bias.unwrap_or(&self.dummy), 0), (rb, 0), sc, sh, (c.alpha.unwrap_or(&self.dummy), 0)],
            &consts,
            [blocks(c.tout, 64), blocks(c.cout, 64), 1],
            256,
            0,
        )
    }

    /// The convolution on the `cnn_cv` tiles: the input prepared channel-last with a zero border, the product of
    /// `cout` columns by `tout` rows with its tile and split of K by the fitted rule, then the epilogue.
    /// `None` where the shape is not theirs (few channels, short K, or no weights of that layout).
    fn conv_cv(&self, c: &Cv, flags: u32, rb: &CuBuf, rld: usize, rdiv: usize) -> Result<Option<Option<CuBuf>>> {
        let Some((w16, cp)) = self.w16t.get(&(c.w as *const CuBuf as usize)) else { return Ok(None) };
        let cp = *cp;
        let k = c.kw * cp;
        if c.kw == 1 && (c.stride != 1 || c.pad != 0) {
            return Ok(None);
        }
        let Some((_, (bm, bn, stages, parts))) = cv_search(c.tout, c.cout, k, false, &[(64, 64, 4), (64, 128, 3), (128, 64, 3), (128, 128, 3)]) else { return Ok(None) };
        let rows = c.tin + 2 * c.pad;
        let xh = self.dev((rows * cp).div_ceil(2))?;
        let (sc, sh) = match c.affine {
            Some(a) => ((&a.buf, 0u64), (&a.buf, (a.n / 2) as u64 * 4)),
            None => ((&self.dummy, 0), (&self.dummy, 0)),
        };
        self.launch(
            "tts_prep_t",
            &[(&c.x.buf, 0), sc, sh, (c.alpha.unwrap_or(&self.dummy), 0), (&xh.buf, 0)],
            &[c.cin as u32, c.tin as u32, cp as u32, c.pad as u32, c.affine.is_some() as u32, c.act, bits(c.slope)],
            [cp.div_ceil(64) as u32, rows.div_ceil(64) as u32, 1],
            256,
            0,
        )?;
        let (m, n) = (c.tout, c.cout);
        let kpad = k.div_ceil(32) * 32;
        let splits = usize::from(parts);
        if splits == 1 && self.direct {
            let sums = if c.want_stats {
                let b = self.gpu.alloc_bytes(16 * n)?;
                Some(b)
            } else {
                None
            };
            let name = format!("tts_cv{bm}x{bn}s{stages}");
            let grid = cnn::igemm_grid(m, n, bm, bn);
            let shared = (u32::from(stages) * u32::from(bm + bn) * 64).max(u32::from(bn) * (u32::from(bm) + 4) * 4);
            let consts = [c.stride * cp, c.dil * cp, m, n, k, kpad, cp, c.kw, c.tout, rld, rdiv, (flags | if sums.is_some() { 32 } else { 0 }) as usize].map(|v| v as u32);
            let mut consts = consts.to_vec();
            consts.push(bits(c.oscale));
            consts.push(1);
            let st = sums.as_ref().unwrap_or(&self.dummy);
            let h = self.hsum && k >= 256;
            let key = tile_entry(bm, bn, h, false);
            let _ = name;
            self.launch(
                key,
                &[(&xh.buf, 0), (w16, 0), (&c.out.buf, 0), (c.bias.unwrap_or(&self.dummy), 0), (rb, 0), (st, 0)],
                &consts,
                grid,
                u32::from(bm / 32 * bn / 64 * 32),
                shared,
            )?;
            return Ok(Some(sums));
        }
        let part = self.gpu.alloc_uninit(splits * m * n)?;
        let mut consts = [c.stride * cp, c.dil * cp, m, n, k, kpad, cp, c.kw, c.tout, 0, 1, 0].map(|v| v as u32).to_vec();
        consts.push(bits(1.0));
        consts.push(splits as u32);
        let mut grid = cnn::igemm_grid(m, n, bm, bn);
        grid[2] = splits as u32;
        let shared = u32::from(stages) * u32::from(bm + bn) * 64;
        self.launch(
            tile_entry(bm, bn, false, true),
            &[(&xh.buf, 0), (w16, 0), (&part, 0), (&self.dummy, 0), (&self.dummy, 0), (&self.dummy, 0)],
            &consts,
            grid,
            u32::from(bm / 32 * bn / 64 * 32),
            shared,
        )?;
        self.launch(
            "tts_cv_fin",
            &[(&part, 0), (c.bias.unwrap_or(&self.dummy), 0), (rb, 0), (&c.out.buf, 0)],
            &[m as u32, n as u32, splits as u32, c.tout as u32, rld as u32, rdiv as u32, flags, bits(c.oscale)],
            [n.div_ceil(32) as u32, m.div_ceil(32) as u32, 1],
            256,
            0,
        )?;
        Ok(Some(None))
    }

    /// A plain convolution of `name`'s weights.
    #[allow(clippy::too_many_arguments)]
    fn conv_of(&self, name: &str, x: &Dev, cin: usize, cout: usize, kw: usize, stride: usize, pad: usize, dil: usize, tin: usize, tout: usize, bias: bool) -> Result<Dev> {
        let out = self.dev(cout * tout)?;
        let b = if bias { Some(self.wt(&format!("{name}.bias"))?) } else { None };
        self.conv(&Cv { x, w: self.wt(&format!("{name}.weight"))?, out: &out, bias: b, r: None, xh: None, affine: None, alpha: None, cin, cout, kw, stride, pad, dil, tin, tout, act: 0, slope: 1.0, oscale: 1.0, accum: false, want_stats: false })?;
        Ok(out)
    }

    /// Scale and shift of `x [c][t]` normalised per channel and styled by `fc_name`.
    fn stats(&self, x: &Dev, c: usize, t: usize, fc: &[Dev; 2], fc_name: &str) -> Result<Dev> {
        let (g, off) = *self.fc_at.get(fc_name).ok_or_else(|| anyhow!("style projection {fc_name} missing"))?;
        let out = self.dev(2 * c)?;
        self.launch("tts_stats", &[(&x.buf, 0), (&fc[g].buf, 0), (&out.buf, 0)], &[c as u32, t as u32, t as u32, off as u32], [c as u32, 1, 1], 256, 0)?;
        Ok(out)
    }

    /// `stats` for a layer whose output feeds a tensor-core convolution: also returns the input
    /// prepared for it. Without tensor cores the second value is `None`.
    #[allow(clippy::too_many_arguments)]
    fn stats_prep(&self, x: &Dev, c: usize, t: usize, fc: &[Dev; 2], fc_name: &str, act: u32, slope: f32, alpha: Option<&CuBuf>) -> Result<(Dev, Option<Dev>)> {
        if !self.tensor || self.cv {
            return Ok((self.stats(x, c, t, fc, fc_name)?, None));
        }
        let (g, off) = *self.fc_at.get(fc_name).ok_or_else(|| anyhow!("style projection {fc_name} missing"))?;
        let out = self.dev(2 * c)?;
        let xh = self.dev((c * t).div_ceil(2))?;
        self.launch(
            "tts_stats_prep",
            &[(&x.buf, 0), (&fc[g].buf, 0), (&out.buf, 0), (alpha.unwrap_or(&self.dummy), 0), (&xh.buf, 0)],
            &[c as u32, t as u32, t as u32, off as u32, act, bits(slope)],
            [c as u32, 1, 1],
            512,
            0,
        )?;
        Ok((out, Some(xh)))
    }

    /// Scale and shift of `x [c][t]` from the sums its producing convolution made, or from `x` itself where it made none.
    fn norm_stats(&self, sums: Option<CuBuf>, x: &Dev, c: usize, t: usize, fc: &[Dev; 2], fc_name: &str) -> Result<Dev> {
        let Some(sums) = sums else { return self.stats(x, c, t, fc, fc_name) };
        let (g, off) = *self.fc_at.get(fc_name).ok_or_else(|| anyhow!("style projection {fc_name} missing"))?;
        let out = self.dev(2 * c)?;
        self.launch("tts_stats_fin", &[(&sums, 0), (&fc[g].buf, 0), (&out.buf, 0)], &[c as u32, t as u32, off as u32], [blocks(c, 128), 1, 1], 128, 0)?;
        Ok(out)
    }

    fn affine_act(&self, x: &Dev, ss: &Dev, c: usize, t: usize, act: u32, slope: f32, alpha: Option<&CuBuf>) -> Result<Dev> {
        let out = self.dev(c * t)?;
        let half = (ss.n / 2) as u64 * 4;
        self.launch("tts_affine_act", &[(&x.buf, 0), (&ss.buf, 0), (&ss.buf, half), (alpha.unwrap_or(&self.dummy), 0), (&out.buf, 0)], &[c as u32, t as u32, act, bits(slope)], [blocks(c * t, 256), 1, 1], 256, 0)?;
        Ok(out)
    }

    /// `AdainResBlk1d`.
    #[allow(clippy::too_many_arguments)]
    fn res_blk(&self, p: &str, x: &Dev, din: usize, dout: usize, t: usize, up: bool, fc: &[Dev; 2]) -> Result<(Dev, usize)> {
        let (ss1, xh1) = if up { (self.stats(x, din, t, fc, &format!("{p}.norm1"))?, None) } else { self.stats_prep(x, din, t, fc, &format!("{p}.norm1"), 1, 0.2, None)? };
        let tt = if up { 2 * t } else { t };
        let c1 = self.dev(dout * tt)?;
        let w1 = self.wt(&format!("{p}.conv1.weight"))?;
        let b1 = Some(self.wt(&format!("{p}.conv1.bias"))?);
        let sums1 = if up {
            let a = self.affine_act(x, &ss1, din, t, 1, 0.2, None)?;
            let pool = self.dev(din * tt)?;
            self.launch("tts_dw_convt", &[(&a.buf, 0), (self.wt(&format!("{p}.pool.weight"))?, 0), (self.wt(&format!("{p}.pool.bias"))?, 0), (&pool.buf, 0)], &[din as u32, t as u32], [blocks(din * tt, 256), 1, 1], 256, 0)?;
            self.conv_s(&Cv { x: &pool, w: w1, out: &c1, bias: b1, r: None, xh: None, affine: None, alpha: None, cin: din, cout: dout, kw: 3, stride: 1, pad: 1, dil: 1, tin: tt, tout: tt, act: 0, slope: 1.0, oscale: 1.0, accum: false, want_stats: true })?
        } else {
            self.conv_s(&Cv { x, w: w1, out: &c1, bias: b1, r: None, xh: xh1.as_ref(), affine: Some(&ss1), alpha: None, cin: din, cout: dout, kw: 3, stride: 1, pad: 1, dil: 1, tin: t, tout: t, act: 1, slope: 0.2, oscale: 1.0, accum: false, want_stats: true })?
        };
        let (ss2, xh2) = if self.cv && self.tensor { (self.norm_stats(sums1, &c1, dout, tt, fc, &format!("{p}.norm2"))?, None) } else { self.stats_prep(&c1, dout, tt, fc, &format!("{p}.norm2"), 1, 0.2, None)? };
        let sc: Option<Dev> = if din != dout {
            Some(self.conv_of(&format!("{p}.conv1x1"), x, din, dout, 1, 1, 0, 1, t, t, false)?)
        } else {
            None
        };
        let rdiv = if up { 2 } else { 1 };
        let out = self.dev(dout * tt)?;
        let (rsrc, rld) = match &sc {
            Some(s) => (s, t),
            None => (x, t),
        };
        self.conv(&Cv {
            x: &c1, w: self.wt(&format!("{p}.conv2.weight"))?, out: &out, bias: Some(self.wt(&format!("{p}.conv2.bias"))?), r: Some((rsrc, rld, rdiv)), xh: xh2.as_ref(), affine: Some(&ss2), alpha: None,
            cin: dout, cout: dout, kw: 3, stride: 1, pad: 1, dil: 1, tin: tt, tout: tt, act: 1, slope: 0.2, oscale: std::f32::consts::FRAC_1_SQRT_2, accum: false, want_stats: false,
        })?;
        Ok((out, tt))
    }

    /// `AdaINResBlock1` over `x_in` into `dst` (scaled by `scale`, added when `accum`); `x_in` stays.
    #[allow(clippy::too_many_arguments)]
    fn snake_blk(&self, p: &str, x_in: &Dev, ch: usize, t: usize, k: usize, dil: &[usize], fc: &[Dev; 2], dst: &Dev, scale: f32, accum: bool) -> Result<()> {
        let r = self.dev(ch * t)?;
        let mut cur: &Dev = x_in;
        let mut carried: Option<CuBuf> = None;
        for i in 0..3 {
            let (a1, a2) = (self.wt(&format!("{p}.alpha1.{i}"))?, self.wt(&format!("{p}.alpha2.{i}"))?);
            let (ss1, xh1) = if self.cv && self.tensor { (self.norm_stats(carried.take(), cur, ch, t, fc, &format!("{p}.adain1.{i}"))?, None) } else { self.stats_prep(cur, ch, t, fc, &format!("{p}.adain1.{i}"), 2, 1.0, Some(a1))? };
            let mid = self.dev(ch * t)?;
            let sums = self.conv_s(&Cv {
                x: cur, w: self.wt(&format!("{p}.convs1.{i}.weight"))?, out: &mid, bias: Some(self.wt(&format!("{p}.convs1.{i}.bias"))?), r: None, xh: xh1.as_ref(), affine: Some(&ss1), alpha: Some(a1),
                cin: ch, cout: ch, kw: k, stride: 1, pad: (k * dil[i] - dil[i]) / 2, dil: dil[i], tin: t, tout: t, act: 2, slope: 1.0, oscale: 1.0, accum: false, want_stats: true,
            })?;
            let (ss2, xh2) = if self.cv && self.tensor { (self.norm_stats(sums, &mid, ch, t, fc, &format!("{p}.adain2.{i}"))?, None) } else { self.stats_prep(&mid, ch, t, fc, &format!("{p}.adain2.{i}"), 2, 1.0, Some(a2))? };
            let last = i == 2;
            let (out, os, ac) = if last { (dst, scale, accum) } else { (&r, 1.0, false) };
            carried = self.conv_s(&Cv {
                x: &mid, w: self.wt(&format!("{p}.convs2.{i}.weight"))?, out, bias: Some(self.wt(&format!("{p}.convs2.{i}.bias"))?), r: Some((cur, t, 1)), xh: xh2.as_ref(), affine: Some(&ss2), alpha: Some(a2),
                cin: ch, cout: ch, kw: k, stride: 1, pad: (k - 1) / 2, dil: 1, tin: t, tout: t, act: 2, slope: 1.0, oscale: os, accum: ac, want_stats: !last,
            })?;
            cur = &r;
        }
        Ok(())
    }

    fn fetch(&self, d: &Dev) -> Result<Vec<f32>> {
        // one staging area kept between passes: a fresh buffer of megabytes is page-faulted inside the copy
        let mut stage = self.stage.borrow_mut();
        if stage.len() < d.n * 4 {
            stage.resize(d.n * 4, 0);
        }
        self.gpu.read_bytes(&d.buf, 0, &mut stage[..d.n * 4])?;
        Ok(stage[..d.n * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn put(&self, data: &[f32]) -> Result<Dev> {
        Ok(Dev { buf: self.gpu.upload_bytes(f32_bytes(data))?, n: data.len() })
    }

    fn put_u32(&self, data: &[u32]) -> Result<Dev> {
        let b: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Dev { buf: self.gpu.upload_bytes(&b)?, n: data.len() })
    }

    /// A bidirectional layer of `p` over `x [t][input]`; `[t][512]` rows, or `[512][t]` when `cm`.
    fn bilstm(&self, p: &str, x: &Dev, t: usize, input: usize, cm: bool) -> Result<Dev> {
        let gx = self.dev(t * 2048)?;
        self.linear(x, &format!("{p}.wih"), Some(&format!("{p}.bg")), t, input, 2048, &gx, 0, 2048, 0)?;
        let out = self.dev(t * 512)?;
        if self.tensor {
            let sync = self.dev(2048)?;
            self.gpu.zero_bytes(&sync.buf, 0, 2048 * 4)?;
            self.launch("tts_lstm_coop", &[(&gx.buf, 0), (self.wt(&format!("{p}.whht"))?, 0), (&out.buf, 0), (&sync.buf, 0)], &[t as u32, 512, u32::from(cm)], [64, 1, 1], 256, 0)?;
        } else {
            self.launch("tts_lstm", &[(&gx.buf, 0), (self.wt(&format!("{p}.whht"))?, 0), (&out.buf, 0)], &[t as u32, 512, u32::from(cm)], [2, 1, 1], 1024, 0)?;
        }
        Ok(out)
    }

    fn ln(&self, x: &Dev, r: Option<&Dev>, gamma: Option<(&CuBuf, u64)>, beta: Option<(&CuBuf, u64)>, gplus: bool, rows: usize, c: usize, ldx: usize, out: &Dev, ldo: usize, eps: f32) -> Result<()> {
        let mut flags = 0;
        if r.is_some() {
            flags |= 1;
        }
        if gamma.is_some() {
            flags |= 2;
        }
        if gplus {
            flags |= 4;
        }
        let rb = r.map_or(&self.dummy, |d| &d.buf);
        let g = gamma.unwrap_or((&self.dummy, 0));
        let b = beta.unwrap_or((&self.dummy, 0));
        self.launch("tts_ln", &[(&x.buf, 0), (rb, 0), g, b, (&out.buf, 0)], &[c as u32, ldx as u32, ldo as u32, flags, bits(eps)], [rows as u32, 1, 1], 256, 0)
    }

    /// The ALBERT encoder: ids to `[t][768]`.
    fn bert(&self, ids: &Dev, t: usize) -> Result<Dev> {
        let c = &self.cfg;
        let (h, ffn) = (c.bert_hidden, c.bert_ffn);
        let emb = self.dev(t * 128)?;
        self.launch("tts_gather", &[(self.wt("bert.embeddings.word_embeddings.weight")?, 0), (&ids.buf, 0), (self.wt("bert.embeddings.position_embeddings.weight")?, 0), (self.wt("bert.embeddings.token_type_embeddings.weight")?, 0), (&emb.buf, 0)], &[t as u32, 128, 1], [blocks(t * 128, 256), 1, 1], 256, 0)?;
        let e2 = self.dev(t * 128)?;
        self.ln(&emb, None, Some((self.wt("bert.embeddings.LayerNorm.weight")?, 0)), Some((self.wt("bert.embeddings.LayerNorm.bias")?, 0)), false, t, 128, 128, &e2, 128, 1e-12)?;
        let mut x = self.dev(t * h)?;
        self.linear(&e2, "bert.encoder.embedding_hidden_mapping_in.weight", Some("bert.encoder.embedding_hidden_mapping_in.bias"), t, 128, h, &x, 0, h, 0)?;
        let l = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let qkv = self.dev(t * 3 * h)?;
        let ctx = self.dev(t * h)?;
        let dense = self.dev(t * h)?;
        let f = self.dev(t * ffn)?;
        let fo = self.dev(t * h)?;
        for _ in 0..c.bert_layers {
            self.linear(&x, "qkv.weight", Some("qkv.bias"), t, h, 3 * h, &qkv, 0, 3 * h, 0)?;
            let ld = (3 * h) as u32;
            if self.tensor {
                // scores S_h = Q_h K_h^T for every head, softmax, then ctx_h = P_h V_h
                let hd = h / c.bert_heads;
                let sc = self.dev(c.bert_heads * t * t)?;
                self.gemm_batched(&qkv.buf, 0, &qkv.buf, h as u64 * 4, &sc.buf, 0, None, t, t, hd, (ld as usize, 1), (1, ld as usize), t, 0, 0, 1.0, c.bert_heads, (hd, hd, t * t))?;
                self.launch("tts_softmax", &[(&sc.buf, 0)], &[t as u32, bits(1.0 / (hd as f32).sqrt())], [(c.bert_heads * t) as u32, 1, 1], 128, 0)?;
                self.gemm_batched(&sc.buf, 0, &qkv.buf, 2 * h as u64 * 4, &ctx.buf, 0, None, t, hd, t, (t, 1), (ld as usize, 1), h, 0, 0, 1.0, c.bert_heads, (t * t, hd, hd))?;
            } else {
                self.launch("tts_attn", &[(&qkv.buf, 0), (&qkv.buf, h as u64 * 4), (&qkv.buf, 2 * h as u64 * 4), (&ctx.buf, 0)], &[t as u32, ld, h as u32], [t as u32, c.bert_heads as u32, 1], 128, ((t + 64) * 4) as u32)?;
            }
            self.linear(&ctx, &format!("{l}.attention.dense.weight"), Some(&format!("{l}.attention.dense.bias")), t, h, h, &dense, 0, h, 0)?;
            let a = self.dev(t * h)?;
            self.ln(&dense, Some(&x), Some((self.wt(&format!("{l}.attention.LayerNorm.weight"))?, 0)), Some((self.wt(&format!("{l}.attention.LayerNorm.bias"))?, 0)), false, t, h, h, &a, h, 1e-12)?;
            self.linear(&a, &format!("{l}.ffn.weight"), Some(&format!("{l}.ffn.bias")), t, h, ffn, &f, 0, ffn, 1)?;
            self.linear(&f, &format!("{l}.ffn_output.weight"), Some(&format!("{l}.ffn_output.bias")), t, ffn, h, &fo, 0, h, 0)?;
            let nx = self.dev(t * h)?;
            self.ln(&fo, Some(&a), Some((self.wt(&format!("{l}.full_layer_layer_norm.weight"))?, 0)), Some((self.wt(&format!("{l}.full_layer_layer_norm.bias"))?, 0)), false, t, h, h, &nx, h, 1e-12)?;
            x = nx;
        }
        Ok(x)
    }

    /// Text encoder: ids to `[512][t]`.
    fn text_encoder(&self, ids: &Dev, t: usize) -> Result<Dev> {
        let c = &self.cfg;
        let hid = c.hidden;
        let rows = self.dev(t * hid)?;
        self.launch("tts_gather", &[(self.wt("text_encoder.embedding.weight")?, 0), (&ids.buf, 0), (&self.dummy, 0), (&self.dummy, 0), (&rows.buf, 0)], &[t as u32, hid as u32, 0], [blocks(t * hid, 256), 1, 1], 256, 0)?;
        let mut x = self.dev(t * hid)?;
        self.launch_t(&[(&rows.buf, 0), (&x.buf, 0)], &[t as u32, hid as u32, hid as u32, t as u32], [blocks(hid, 32), blocks(t, 32), 1])?;
        for l in 0..c.n_layer {
            let y = self.conv_of(&format!("text_encoder.cnn.{l}.0"), &x, hid, hid, c.text_kernel, 1, (c.text_kernel - 1) / 2, 1, t, t, true)?;
            self.launch("tts_ln_cm", &[(&y.buf, 0), (self.wt(&format!("text_encoder.cnn.{l}.1.gamma"))?, 0), (self.wt(&format!("text_encoder.cnn.{l}.1.beta"))?, 0)], &[hid as u32, t as u32, bits(0.2)], [blocks(t, 128), 1, 1], 128, 0)?;
            x = y;
        }
        let r = self.dev(t * hid)?;
        self.launch_t(&[(&x.buf, 0), (&r.buf, 0)], &[hid as u32, t as u32, t as u32, hid as u32], [blocks(t, 32), blocks(hid, 32), 1])?;
        self.bilstm("text_encoder.lstm", &r, t, hid, true)
    }

    /// Phoneme ids and a style row to audio and the durations.
    pub fn forward(&self, ids: &[usize], style: &[f32], speed: f32, noise: &Noise, taps: Option<&mut Stages>) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        ensure!(style.len() == 256 && ids.len() >= 3 && ids.len() <= 512, "ids {} style {}", ids.len(), style.len());
        let (t, hid, sd) = (ids.len(), c.hidden, c.style_dim);
        let dim = hid + sd;
        let mut st = Stages::default();
        let ids_d = self.put_u32(&ids.iter().map(|&i| i as u32).collect::<Vec<_>>())?;
        let s_dec = self.put(&style[..128])?;
        let s_pred = self.put(&style[128..])?;
        // style projections of every normalisation, in two launches
        let fcb = |g: usize, s: &Dev| -> Result<Dev> {
            let out = self.dev(self.fc_rows[g])?;
            self.gemm(&self.fc_w[g], 0, &s.buf, 0, &out.buf, 0, Some(&self.fc_b[g]), self.fc_rows[g], 1, 128, (128, 1), (1, 0), 1, 1, 0, 1.0)?;
            Ok(out)
        };
        let fc = [fcb(0, &s_pred)?, fcb(1, &s_dec)?];

        // prosody text features and the duration encoder
        let bert = self.bert(&ids_d, t)?;
        let cat = self.dev(t * dim)?;
        self.linear(&bert, "bert_encoder.weight", Some("bert_encoder.bias"), t, c.bert_hidden, hid, &cat, 0, dim, 0)?;
        self.launch("tts_fill_cols", &[(&cat.buf, 0), (&s_pred.buf, 0)], &[t as u32, dim as u32, hid as u32, sd as u32], [blocks(t * sd, 256), 1, 1], 256, 0)?;
        for l in 0..c.n_layer {
            let x = self.bilstm(&format!("predictor.text_encoder.lstms.{}", 2 * l), &cat, t, dim, false)?;
            let fcn = format!("predictor.text_encoder.lstms.{}", 2 * l + 1);
            let (g, off) = *self.fc_at.get(&fcn).ok_or_else(|| anyhow!("{fcn}"))?;
            let gamma = (&fc[g].buf, off as u64 * 4);
            let beta = (&fc[g].buf, (off + hid) as u64 * 4);
            self.ln(&x, None, Some(gamma), Some(beta), true, t, hid, hid, &cat, dim, 1e-5)?;
        }
        // `cat` now holds d [t][640]
        let xl = self.bilstm("predictor.lstm", &cat, t, dim, false)?;
        let dp = self.dev(t * 50)?;
        self.linear(&xl, "predictor.duration_proj.linear_layer.weight", Some("predictor.duration_proj.linear_layer.bias"), t, hid, 50, &dp, 0, 50, 0)?;
        let dur_d = self.dev(t)?;
        self.launch("tts_duration", &[(&dp.buf, 0), (&dur_d.buf, 0)], &[t as u32, 50, bits(1.0 / speed)], [blocks(t, 128), 1, 1], 128, 0)?;
        let duration = self.fetch(&dur_d)?;
        let pred_dur: Vec<usize> = duration.iter().map(|&v| (round_even(v) as i64).max(1) as usize).collect();
        let frames: usize = pred_dur.iter().sum();
        let mut token_of = Vec::with_capacity(frames);
        for (i, &n) in pred_dur.iter().enumerate() {
            token_of.extend(std::iter::repeat(i as u32).take(n));
        }
        let tok = self.put_u32(&token_of)?;
        // en rows [frames][640] feed the shared LSTM
        let en_rows = self.dev(frames * dim)?;
        self.launch("tts_expand_rows", &[(&cat.buf, 0), (&tok.buf, 0), (&en_rows.buf, 0)], &[frames as u32, dim as u32, dim as u32, dim as u32], [blocks(frames * dim, 256), 1, 1], 256, 0)?;
        let sh_c = self.bilstm("predictor.shared", &en_rows, frames, dim, true)?; // [512][frames]
        let branch = |name: &str| -> Result<Dev> {
            let dims = [(hid, hid, false), (hid, hid / 2, true), (hid / 2, hid / 2, false)];
            let mut cur: Option<(Dev, usize)> = None;
            for (i, &(a, b, up)) in dims.iter().enumerate() {
                let (r, n) = match &cur {
                    None => self.res_blk(&format!("predictor.{name}.{i}"), &sh_c, a, b, frames, up, &fc)?,
                    Some((y, n)) => self.res_blk(&format!("predictor.{name}.{i}"), y, a, b, *n, up, &fc)?,
                };
                cur = Some((r, n));
            }
            let (y, n) = cur.expect("three blocks");
            self.conv_of(&format!("predictor.{name}_proj"), &y, hid / 2, 1, 1, 1, 0, 1, n, n, true)
        };
        let f0 = branch("F0")?;
        let nrg = branch("N")?;
        // text features at frame rate
        let t_en = self.text_encoder(&ids_d, t)?;
        let asr = self.dev(hid * frames)?;
        self.launch("tts_expand_cols", &[(&t_en.buf, 0), (&tok.buf, 0), (&asr.buf, 0)], &[frames as u32, hid as u32, t as u32], [blocks(hid * frames, 256), 1, 1], 256, 0)?;

        // decoder
        let f0c = self.conv_of("decoder.F0_conv", &f0, 1, 1, 3, 2, 1, 1, 2 * frames, frames, true)?;
        let nc = self.conv_of("decoder.N_conv", &nrg, 1, 1, 3, 2, 1, 1, 2 * frames, frames, true)?;
        let x0 = self.dev((hid + 2) * frames)?;
        self.copy(&asr, 0, &x0, 0, hid * frames)?;
        self.copy(&f0c, 0, &x0, hid * frames, frames)?;
        self.copy(&nc, 0, &x0, (hid + 1) * frames, frames)?;
        let (enc, _) = self.res_blk("decoder.encode", &x0, hid + 2, 1024, frames, false, &fc)?;
        let asr_res = self.conv_of("decoder.asr_res.0", &asr, hid, 64, 1, 1, 0, 1, frames, frames, true)?;
        // two input volumes [1090][frames]: the block's own channels, then asr_res, F0 and N
        let cats = [self.dev(1090 * frames)?, self.dev(1090 * frames)?];
        for cb in &cats {
            self.copy(&asr_res, 0, cb, 1024 * frames, 64 * frames)?;
            self.copy(&f0c, 0, cb, 1088 * frames, frames)?;
            self.copy(&nc, 0, cb, 1089 * frames, frames)?;
        }
        self.copy(&enc, 0, &cats[0], 0, 1024 * frames)?;
        let mut cur = 0;
        let mut xout: Option<(Dev, usize)> = None;
        for i in 0..4 {
            let (dout, up) = if i == 3 { (512, true) } else { (1024, false) };
            let (r, n) = self.res_blk(&format!("decoder.decode.{i}"), &cats[cur], 1090, dout, frames, up, &fc)?;
            if i < 3 {
                cur ^= 1;
                self.copy(&r, 0, &cats[cur], 0, 1024 * frames)?;
            } else {
                xout = Some((r, n));
            }
        }
        let (x, n) = xout.expect("four blocks");
        let audio = self.generator(&x, n, &f0, frames, noise, &fc, &mut st)?;
        if taps.is_some() {
            st.duration = duration;
            st.pred_dur = pred_dur;
            st.f0 = self.fetch(&f0)?;
            st.n = self.fetch(&nrg)?;
            st.bert = self.fetch(&bert)?;
            st.d = self.fetch(&cat)?;
            st.t_en = self.fetch(&t_en)?;
            st.asr = self.fetch(&asr)?;
            st.dec_encode = self.fetch(&enc)?;
            st.dec_decode = self.fetch(&x)?;
            if let Some(o) = taps {
                *o = st;
            }
        }
        Ok(audio)
    }

    #[allow(clippy::too_many_arguments)]
    fn generator(&self, x: &Dev, n0: usize, f0: &Dev, frames: usize, noise: &Noise, fc: &[Dev; 2], st: &mut Stages) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (nf, bins) = (c.n_fft, c.n_fft / 2 + 1);
        let m = 2 * frames; // pitch curve length
        let n = m * 300;
        // excitation
        let (ini, given): (Vec<f32>, Option<Vec<f32>>) = match noise {
            Noise::Off => (vec![0.0; 9], Some(vec![0.0; n * 9])),
            Noise::Seed(s) => {
                let mut r = *s | 1;
                let mut ini = vec![0.0; 9];
                for v in ini.iter_mut().skip(1) {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    *v = (r >> 40) as f32 / (1u64 << 24) as f32;
                }
                (ini, None)
            }
            Noise::Given { ini, sine } => (ini.clone(), Some(sine.clone())),
        };
        let ini_d = self.put(&ini)?;
        let phase = self.dev(9 * m)?;
        self.launch("tts_src_phase", &[(&f0.buf, 0), (&ini_d.buf, 0), (&phase.buf, 0)], &[m as u32], [9, 1, 1], 32, 0)?;
        let giv = match &given {
            Some(g) => self.put(g)?,
            None => self.dev(1)?,
        };
        let har = self.dev(n)?;
        let seed = match noise {
            Noise::Seed(s) => *s as u32,
            _ => 0,
        };
        self.launch("tts_source", &[(&f0.buf, 0), (&phase.buf, 0), (self.wt("decoder.generator.m_source.l_linear.weight")?, 0), (self.wt("decoder.generator.m_source.l_linear.bias")?, 0), (&giv.buf, 0), (&har.buf, 0)], &[m as u32, n as u32, u32::from(given.is_some()), seed], [blocks(n, 256), 1, 1], 256, 0)?;
        let fh = n / c.hop + 1;
        let hs = self.dev(2 * bins * fh)?;
        self.launch("tts_stft", &[(&har.buf, 0), (&hs.buf, 0)], &[n as u32, fh as u32], [blocks(bins * fh, 128), 1, 1], 128, 0)?;
        st.har_source = if st.pred_dur.is_empty() { self.fetch(&har)? } else { vec![] };
        let g = |name: &str| format!("decoder.generator.{name}");
        let nup = c.up_rates.len();
        let mut cur_x: Option<Dev> = None;
        let (mut ch, mut t) = (c.up_channels, n0);
        for i in 0..nup {
            let xin: &Dev = cur_x.as_ref().unwrap_or(x);
            let cout = c.up_channels >> (i + 1);
            let rest: usize = c.up_rates[i + 1..].iter().product();
            let (kk, stride, pad) = if i + 1 < nup { (rest * 2, rest, (rest + 1) / 2) } else { (1, 1, 0) };
            let tn = (fh + 2 * pad - kk) / stride + 1;
            let xs0 = self.conv_of(&g(&format!("noise_convs.{i}")), &hs, 2 * bins, cout, kk, stride, pad, 1, fh, tn, true)?;
            let xs = self.dev(cout * tn)?;
            let nk = if i + 1 < nup { 7 } else { 11 };
            self.snake_blk(&g(&format!("noise_res.{i}")), &xs0, cout, tn, nk, &[1, 3, 5], fc, &xs, 1.0, false)?;
            // upsampling transposed convolution: GEMM, then overlap-add (with the reflection and the noise branch added)
            let (k, u) = (c.up_kernels[i], c.up_rates[i]);
            let mrows = cout * k;
            let cols = self.dev(mrows * t)?;
            self.gemm(self.wt(&g(&format!("ups.{i}.weight")))?, 0, &xin.buf, 0, &cols.buf, 0, None, mrows, t, ch, (1, mrows), (t, 1), t, 0, 0, 0.1)?;
            let tout = (t - 1) * u + k - 2 * ((k - u) / 2);
            let lp = usize::from(i == nup - 1);
            ensure!(tout + lp == tn, "noise branch {tn} against {}", tout + lp);
            let y = self.dev(cout * tn)?;
            self.launch("tts_col2im", &[(&cols.buf, 0), (self.wt(&g(&format!("ups.{i}.bias")))?, 0), (&xs.buf, 0), (&y.buf, 0)], &[cout as u32, k as u32, u as u32, ((k - u) / 2) as u32, t as u32, tout as u32, lp as u32, 1], [blocks(cout * tn, 256), 1, 1], 256, 0)?;
            let acc = self.dev(cout * tn)?;
            let nkern = c.res_kernels.len();
            for j in 0..nkern {
                self.snake_blk(&g(&format!("resblocks.{}", i * nkern + j)), &y, cout, tn, c.res_kernels[j], &c.res_dilations[j], fc, &acc, 1.0 / nkern as f32, j > 0)?;
            }
            cur_x = Some(acc);
            ch = cout;
            t = tn;
        }
        let xf = cur_x.expect("two stages");
        let post = self.dev((nf + 2) * t)?;
        self.conv(&Cv {
            x: &xf, w: self.wt(&g("conv_post.weight"))?, out: &post, bias: Some(self.wt(&g("conv_post.bias"))?), r: None, xh: None, affine: None, alpha: None,
            cin: ch, cout: nf + 2, kw: 7, stride: 1, pad: 3, dil: 1, tin: t, tout: t, act: 1, slope: 0.01, oscale: 1.0, accum: false, want_stats: false,
        })?;
        let samples = c.hop * (t - 1);
        let audio = self.dev(samples)?;
        self.launch("tts_istft", &[(&post.buf, 0), (&audio.buf, 0)], &[t as u32, samples as u32], [blocks(samples, 256), 1, 1], 256, 0)?;
        self.fetch(&audio)
    }
}
