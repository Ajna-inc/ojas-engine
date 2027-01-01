//! TinyASR's Zipformer2 encoder on CUDA. The host gives it fbank features (frames x 80) and gets the encoder
//! output (frames at 25 Hz x the encoder width) back: the front end, all stacks with their down- and up-sampling,
//! and the output combination run on the card (`kernels::tinyasr`). Weights come from `tinyasr::export` and are
//! held in f16 (an int4 or int8 code times its scale, rounded once); rows between the matmuls are f32 with an f16
//! copy for the next matmul.
//!
//! [`TinyAsrGpu`] runs one encoder on a thread of its own so that a host with a recogniser that is shared
//! between threads can hand the work over through a channel.

use crate::{CuBuf, CudaGpu, KernelProfile};
use anyhow::{bail, ensure, Context, Result};
use ojas_core::KernelRuntime;
use std::cell::RefCell;
use tinyasr::export as ex;

/// Most feature frames (10 ms each) one call takes: 40 s.
pub const MAX_FRAMES: usize = 4096;

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn blocks(n: usize, b: usize) -> u32 {
    n.div_ceil(b) as u32
}

/// A linear layer on the card: `[n, k]` f16 and an optional f32 bias.
struct W {
    w: CuBuf,
    b: Option<CuBuf>,
    n: usize,
    k: usize,
}

struct ConvW {
    inp: W,
    out: W,
    cw: CuBuf,
    cb: CuBuf,
    kw: CuBuf,
    kb: CuBuf,
    scale: CuBuf,
    kernel: usize,
}

struct LayerW {
    attn_in: W,
    attn_pos: W,
    ff: [(W, W); 3],
    nl_in: W,
    nl_out: W,
    sa: [(W, W); 2],
    conv: [ConvW; 2],
    norm_bias: CuBuf,
    norm_scale: f32,
    bypass: CuBuf,
    bypass_mid: CuBuf,
    heads: usize,
    qd: usize,
    pd: usize,
    hid: usize,
    sa_heads: usize,
}

struct StackW {
    layers: Vec<LayerW>,
    dim: usize,
    ds: usize,
    down: CuBuf,
    combine: CuBuf,
}

struct FrontW {
    c0: W,
    c1: W,
    c2: W,
    dw_w: CuBuf,
    dw_b: CuBuf,
    pw1: W,
    pw2: W,
    out: W,
    norm_bias: CuBuf,
    norm_scale: f32,
}

/// Work buffers for inputs of up to `MAX_FRAMES` frames.
struct Bufs {
    col0: CuBuf,
    a0: CuBuf,
    col1: CuBuf,
    a1: CuBuf,
    col2: CuBuf,
    r2: CuBuf,
    dwo: CuBuf,
    h1: CuBuf,
    zz: CuBuf,
    xf: CuBuf,
    /// a stack's input (f32, f16), its layers' ping-pong rows, the working rows
    cin: CuBuf,
    cinh: CuBuf,
    p: [CuBuf; 2],
    h: [CuBuf; 2],
    x: CuBuf,
    xh: CuBuf,
    outs: Vec<CuBuf>,
    hidden: CuBuf,
    y: CuBuf,
    pos: CuBuf,
    pe: CuBuf,
    att: CuBuf,
    z: CuBuf,
    xs: CuBuf,
    v: CuBuf,
    o16: CuBuf,
    zc: CuBuf,
    g: CuBuf,
    full: CuBuf,
    result: CuBuf,
    zero: CuBuf,
}

/// One intermediate read back for [`CudaTinyEncoder::encode_probed`].
pub struct Probe {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

pub struct CudaTinyEncoder {
    gpu: CudaGpu,
    front: FrontW,
    stacks: Vec<StackW>,
    out_down: CuBuf,
    langs: Vec<CuBuf>,
    pos_dim: usize,
    enc_dim: usize,
    bufs: Bufs,
    feats: RefCell<CuBuf>,
    out_ds: usize,
    sms: usize,
    trace: bool,
    launches: std::cell::Cell<usize>,
    probes: RefCell<Option<Vec<Probe>>>,
    profile: KernelProfile,
    /// wall time of the launches that carry a shared-memory size, when profiling
    timed: RefCell<std::collections::BTreeMap<String, (f64, usize)>>,
}

impl CudaTinyEncoder {
    pub fn new(ordinal: usize, w: &ex::EncoderWeights) -> Result<CudaTinyEncoder> {
        let mut gpu = CudaGpu::new(ordinal)?;
        let gpu_sms = gpu.properties().map(|p| p.multiprocessors).unwrap_or(80);
        gpu.ensure_family("tinyasr").context("compiling CUDA family tinyasr")?;
        let up = |v: &[f32]| gpu.upload_bytes(&f32_bytes(v));
        let lin = |l: &ex::Lin, pad_k: usize| -> Result<W> {
            ensure!(l.w.len() == l.n * l.k, "weights of {} x {} hold {} values", l.n, l.k, l.w.len());
            let kp = pad_k.max(l.k);
            ensure!(kp % 8 == 0 && l.n % 2 == 0, "matrix {} x {} does not fit the matmul kernels", l.n, kp);
            let mut h = Vec::with_capacity(l.n * kp);
            for r in 0..l.n {
                h.extend_from_slice(&l.w[r * l.k..(r + 1) * l.k]);
                h.resize((r + 1) * kp, 0.0);
            }
            Ok(W { w: gpu.upload_bytes(&f16_bytes(&h))?, b: l.b.as_ref().map(|b| up(b)).transpose()?, n: l.n, k: kp })
        };
        let f = &w.front;
        let front = FrontW {
            c0: lin(&f.c0, 16)?,
            c1: lin(&f.c1, 0)?,
            c2: lin(&f.c2, 0)?,
            dw_w: up(&f.dw_w)?,
            dw_b: up(&f.dw_b)?,
            pw1: lin(&f.pw1, 0)?,
            pw2: lin(&f.pw2, 0)?,
            out: lin(&f.out, 0)?,
            norm_bias: up(&f.norm_bias)?,
            norm_scale: f.norm_scale,
        };
        let conv = |c: &ex::Conv| -> Result<ConvW> {
            Ok(ConvW { inp: lin(&c.inp, 0)?, out: lin(&c.out, 0)?, cw: up(&c.causal_w)?, cb: up(&c.causal_b)?, kw: up(&c.chunk_w)?, kb: up(&c.chunk_b)?, scale: up(&c.scale)?, kernel: c.kernel })
        };
        let mut stacks = Vec::new();
        for s in &w.stacks {
            let mut layers = Vec::new();
            for l in &s.layers {
                ensure!(l.qd <= 64 && l.pd <= 8 && l.qd % 4 == 0, "attention head sizes {} / {} are not supported", l.qd, l.pd);
                ensure!(l.hid <= 384 && l.sa[0].inp.n / l.sa[0].heads <= 384, "value width too large");
                let ff = |f: &ex::FeedForward| -> Result<(W, W)> { Ok((lin(&f.inp, 0)?, lin(&f.out, 0)?)) };
                layers.push(LayerW {
                    attn_in: lin(&l.attn_in, 0)?,
                    attn_pos: lin(&l.attn_pos, 0)?,
                    ff: [ff(&l.ff[0])?, ff(&l.ff[1])?, ff(&l.ff[2])?],
                    nl_in: lin(&l.nonlin_in, 0)?,
                    nl_out: lin(&l.nonlin_out, 0)?,
                    sa: [(lin(&l.sa[0].inp, 0)?, lin(&l.sa[0].out, 0)?), (lin(&l.sa[1].inp, 0)?, lin(&l.sa[1].out, 0)?)],
                    conv: [conv(&l.conv[0])?, conv(&l.conv[1])?],
                    norm_bias: up(&l.norm_bias)?,
                    norm_scale: l.norm_scale,
                    bypass: up(&l.bypass)?,
                    bypass_mid: up(&l.bypass_mid)?,
                    heads: l.heads,
                    qd: l.qd,
                    pd: l.pd,
                    hid: l.hid,
                    sa_heads: l.sa[0].heads,
                });
            }
            stacks.push(StackW { layers, dim: s.dim, ds: s.ds, down: up(&s.down)?, combine: up(&s.combine)? });
        }
        let out_down = up(&w.out_down)?;
        let langs = w.lang_vec.iter().map(|v| up(v)).collect::<Result<Vec<_>>>()?;
        // work buffers for the longest input
        let t0 = MAX_FRAMES - 2;
        let t1 = (t0 - 3) / 2 + 1;
        let tc = t1 - 2;
        let mut mx = |f: &dyn Fn(usize, &StackW, &LayerW) -> usize| -> usize {
            stacks.iter().map(|s| { let t = tc.div_ceil(s.ds); s.layers.iter().map(|l| f(t, s, l)).max().unwrap_or(0) }).max().unwrap_or(0)
        };
        let max_dim = stacks.iter().map(|s| s.dim).max().unwrap_or(0);
        let rows = mx(&|t, s, _| t * s.dim).max(tc * max_dim);
        let hidden = mx(&|t, _, l| t * l.ff.iter().map(|f| f.0.n).max().unwrap_or(0));
        let ywid = mx(&|t, _, l| t * l.attn_in.n);
        let posn = mx(&|t, _, l| (2 * t) * l.attn_pos.n);
        let pen = mx(&|t, _, _| 2 * t * w.pos_dim);
        let att = mx(&|t, _, l| l.heads * t * ((t + 7) & !7));
        let zn = mx(&|t, _, l| t * l.nl_in.n);
        let xsn = mx(&|t, _, l| t * l.hid);
        let vn = mx(&|t, _, l| t * l.sa[0].0.n);
        let on = mx(&|t, _, l| t * l.hid.max(l.sa[0].1.k));
        let zcn = mx(&|t, s, _| t * 2 * s.dim);
        let gn = mx(&|t, s, _| t * s.dim);
        let fl = |n: usize| gpu.alloc_bytes(n * 4);
        let hf = |n: usize| gpu.alloc_bytes(n * 2);
        let enc_dim = w.enc_dim;
        let bufs = Bufs {
            col0: hf(t0 * 80 * 16)?,
            a0: hf(t0 * 80 * 8)?,
            col1: hf(t1 * 39 * 72)?,
            a1: hf(t1 * 39 * 32)?,
            col2: hf(tc * 19 * 288)?,
            r2: hf(tc * 19 * 128)?,
            dwo: hf(tc * 19 * 128)?,
            h1: hf(tc * 19 * front.pw1.n)?,
            zz: hf(tc * 19 * 128)?,
            xf: fl(tc * front.out.n)?,
            cin: fl(rows)?,
            cinh: hf(rows)?,
            p: [fl(rows)?, fl(rows)?],
            h: [hf(rows)?, hf(rows)?],
            x: fl(rows)?,
            xh: hf(rows)?,
            outs: stacks.iter().map(|s| fl(tc * s.dim)).collect::<Result<Vec<_>>>()?,
            hidden: hf(hidden)?,
            y: fl(ywid)?,
            pos: fl(posn)?,
            pe: hf(pen)?,
            att: hf(att)?,
            z: fl(zn)?,
            xs: hf(xsn)?,
            v: hf(vn)?,
            o16: hf(on)?,
            zc: fl(zcn)?,
            g: fl(gn)?,
            full: fl(tc * enc_dim)?,
            result: fl((tc / 2 + 1) * enc_dim)?,
            zero: fl(16)?,
        };
        gpu.sync()?;
        let feats = RefCell::new(fl(MAX_FRAMES * 80)?);
        Ok(CudaTinyEncoder { gpu, front, stacks, out_down, langs, pos_dim: w.pos_dim, enc_dim, bufs, feats, out_ds: w.out_down.len(), sms: gpu_sms, trace: std::env::var_os("OJAS_TINYASR_TRACE").is_some(), launches: Default::default(), probes: RefCell::new(None), profile: KernelProfile::from_env(), timed: RefCell::new(Default::default()) })
    }

    /// Prints the per-kernel GPU times gathered so far (`OJAS_CUDA_PROFILE=1`).
    pub fn report(&self) {
        self.profile.report(&self.gpu, "tinyasr encoder");
        for (k, (ms, n)) in self.timed.borrow().iter() {
            eprintln!("  {k:24} {ms:8.2} ms {n:5} launches (wall, synchronised)");
        }
    }

    /// Encoder width.
    pub fn width(&self) -> usize {
        self.enc_dim
    }

    fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        self.launches.set(self.launches.get() + 1);
        self.gpu.dispatch_profiled(&self.profile, name, bufs, consts, grid, block).with_context(|| format!("launching {name}"))
    }

    fn k_shared(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3], shared: usize) -> Result<()> {
        if !self.profile.on() {
            return self.gpu.dispatch_dyn_shared(name, bufs, consts, grid, block, shared as u32).with_context(|| format!("launching {name}"));
        }
        self.gpu.sync()?;
        let t0 = std::time::Instant::now();
        self.gpu.dispatch_dyn_shared(name, bufs, consts, grid, block, shared as u32).with_context(|| format!("launching {name}"))?;
        self.gpu.sync()?;
        let e = &mut *self.timed.borrow_mut();
        let v = e.entry(name.to_string()).or_insert((0.0, 0));
        v.0 += t0.elapsed().as_secs_f64() * 1e3;
        v.1 += 1;
        Ok(())
    }

    /// `o0 = x . w^T + bias` with the epilogue of `entry`; `o1`, `o2` as the entry takes them.
    fn gemm(&self, entry: &str, x: &CuBuf, w: &W, o0: &CuBuf, o1: &CuBuf, o2: &CuBuf, m: usize) -> Result<()> {
        let b = w.b.as_ref().unwrap_or(&self.bufs.zero);
        // too few 128 x 128 tiles to fill the card: 64 x 64 ones
        let wide = blocks(w.n, 128) as usize * blocks(m, 128) as usize >= self.sms * 2;
        let entry = if wide { entry.to_string() } else { format!("{entry}_s") };
        let (bm, bn, thr) = if wide { (128, 128, 256) } else { (64, 64, 128) };
        self.k(&entry, &[(x, 0), (&w.w, 0), (o0, 0), (o1, 0), (o2, 0), (b, 0)],
            &[w.k as u32, w.n as u32, m as u32, w.b.is_some() as u32], [blocks(w.n, bn), blocks(m, bm), 1], [thr, 1, 1])
    }

    fn tap(&self, name: &str, buf: &CuBuf, rows: usize, cols: usize, half: bool) -> Result<()> {
        if self.probes.borrow().is_none() { return Ok(()); }
        let n = rows * cols;
        let data = if half {
            let mut raw = vec![0u8; n * 2];
            self.gpu.read_bytes(buf, 0, &mut raw)?;
            raw.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
        } else {
            let mut raw = vec![0u8; n * 4];
            self.gpu.read_bytes(buf, 0, &mut raw)?;
            bytes_f32(&raw)
        };
        if let Some(p) = self.probes.borrow_mut().as_mut() { p.push(Probe { name: name.to_string(), rows, cols, data }); }
        Ok(())
    }

    /// Head 0 of the attention weights as `t x t` f32.
    fn tap_att(&self, name: &str, t: usize) -> Result<()> {
        if self.probes.borrow().is_none() { return Ok(()); }
        let tp = (t + 7) & !7;
        let mut raw = vec![0u8; t * tp * 2];
        self.gpu.read_bytes(&self.bufs.att, 0, &mut raw)?;
        let all: Vec<f32> = raw.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect();
        let data = (0..t).flat_map(|i| all[i * tp..i * tp + t].to_vec()).collect();
        if let Some(p) = self.probes.borrow_mut().as_mut() { p.push(Probe { name: name.to_string(), rows: t, cols: t, data }); }
        Ok(())
    }

    /// Encode `feats` (t x 80): the frames at 25 Hz and their count.
    pub fn encode(&self, feats: &[f32], t: usize, lang: usize) -> Result<(Vec<f32>, usize)> {
        ensure!(feats.len() >= t * 80 && (16..=MAX_FRAMES).contains(&t), "{t} feature frames are outside 16..={MAX_FRAMES}");
        ensure!(lang < self.langs.len(), "language {lang} of {}", self.langs.len());
        self.run(feats, t, lang)
    }

    /// [`Self::encode`] keeping the front end's and every layer's rows for a comparison with the reference.
    pub fn encode_probed(&self, feats: &[f32], t: usize, lang: usize) -> Result<((Vec<f32>, usize), Vec<Probe>)> {
        *self.probes.borrow_mut() = Some(Vec::new());
        let r = self.run(feats, t, lang);
        let p = self.probes.borrow_mut().take().unwrap_or_default();
        Ok((r?, p))
    }

    fn run(&self, feats: &[f32], t: usize, lang: usize) -> Result<(Vec<f32>, usize)> {
        let t_start = std::time::Instant::now();
        let b = &self.bufs;
        let fw = &self.front;
        let (t0, rows0) = (t - 2, (t - 2) * 80);
        let t1 = (t0 - 3) / 2 + 1;
        let tc = t1 - 2;
        self.gpu.write_bytes(&mut self.feats.borrow_mut(), 0, &f32_bytes(&feats[..t * 80]))?;
        let fb = self.feats.borrow();
        // convolutions
        self.k("ta_im2col0", &[(&fb, 0), (&b.col0, 0)], &[rows0 as u32, t as u32], [blocks(rows0, 256), 1, 1], [256, 1, 1])?;
        self.gemm("ta_gemm_swr", &b.col0, &fw.c0, &b.a0, &b.zero, &b.zero, rows0)?;
        self.tap("conv0", &b.a0, rows0, 8, true)?;
        let (rows1, rows2) = (t1 * 39, tc * 19);
        self.k("ta_im2col", &[(&b.a0, 0), (&b.col1, 0)], &[t0 as u32, 80, 8, 2, 2, 0, t1 as u32, 39], [blocks(rows1 * 9, 256), 1, 1], [256, 1, 1])?;
        self.gemm("ta_gemm_swr", &b.col1, &fw.c1, &b.a1, &b.zero, &b.zero, rows1)?;
        self.k("ta_im2col", &[(&b.a1, 0), (&b.col2, 0)], &[t1 as u32, 39, 32, 1, 2, 0, tc as u32, 19], [blocks(rows2 * 9 * 4, 256), 1, 1], [256, 1, 1])?;
        self.gemm("ta_gemm_swr", &b.col2, &fw.c2, &b.r2, &b.zero, &b.zero, rows2)?;
        self.tap("conv3", &b.r2, tc, 19 * 128, true)?;
        // ConvNeXt
        self.k("ta_dw7", &[(&b.r2, 0), (&b.dwo, 0), (&fw.dw_w, 0), (&fw.dw_b, 0)], &[tc as u32], [rows2 as u32, 1, 1], [128, 1, 1])?;
        self.gemm("ta_gemm_swl", &b.dwo, &fw.pw1, &b.h1, &b.zero, &b.zero, rows2)?;
        self.gemm("ta_gemm_resid_h", &b.h1, &fw.pw2, &b.zz, &b.r2, &b.zero, rows2)?;
        self.tap("convnext", &b.zz, tc, 19 * 128, true)?;
        self.gemm("ta_gemm_f32", &b.zz, &fw.out, &b.xf, &b.zero, &b.zero, tc)?;
        let d0 = self.stacks[0].dim;
        self.k("ta_norm_in", &[(&b.xf, 0), (&fw.norm_bias, 0), (&self.langs[lang], 0), (&b.cin, 0), (&b.cinh, 0)],
            &[d0 as u32, fw.norm_scale.to_bits()], [tc as u32, 1, 1], [256, 1, 1])?;
        self.tap("front", &b.cin, tc, d0, false)?;
        // stacks: `cin` is the input of each (f32 and f16) at the width of the one before
        let mut cd = d0;
        for (s, st) in self.stacks.iter().enumerate() {
            let d = st.dim;
            // the previous output (in outs[s - 1]) at this stack's width
            if s > 0 {
                self.k("ta_convert_dim", &[(&b.outs[s - 1], 0), (&b.cin, 0), (&b.cinh, 0)], &[tc as u32, cd as u32, d as u32], [blocks(tc * d, 256), 1, 1], [256, 1, 1])?;
            } else if d != cd {
                bail!("the first stack is not the front end's width");
            }
            cd = d;
            let dt = tc.div_ceil(st.ds);
            let (mut cur_f, mut cur_h): (&CuBuf, &CuBuf) = (&b.cin, &b.cinh);
            if st.ds > 1 {
                self.k("ta_down", &[(&b.cin, 0), (&st.down, 0), (&b.p[0], 0), (&b.h[0], 0)], &[tc as u32, d as u32, st.ds as u32, dt as u32, 1],
                    [blocks(dt * d, 256), 1, 1], [256, 1, 1])?;
                cur_f = &b.p[0];
                cur_h = &b.h[0];
            }
            let np = 2 * dt - 1;
            self.k("ta_pe", &[(&b.pe, 0)], &[np as u32, dt as u32, self.pos_dim as u32], [blocks(np * (self.pos_dim / 2), 256), 1, 1], [256, 1, 1])?;
            self.tap(&format!("s{s}.in"), cur_f, dt, d, false)?;
            let mut flip = if st.ds > 1 { 1 } else { 0 }; // the ping-pong slot a layer writes
            let n_layers = st.layers.len();
            for (l, ly) in st.layers.iter().enumerate() {
                let last_direct = st.ds == 1 && l + 1 == n_layers;
                let (of, oh): (&CuBuf, &CuBuf) = if last_direct { (&b.outs[s], &b.xh) } else { (&b.p[flip], &b.h[flip]) };
                // The layer reads (cur_f, cur_h); a layer that goes straight into the stack's output overwrites `xh` last.
                self.layer(ly, dt, d, cur_f, cur_h, of, oh, &format!("s{s}.l{l}"))?;
                if !last_direct {
                    cur_f = of;
                    cur_h = oh;
                    flip ^= 1;
                }
            }
            if st.ds > 1 {
                self.k("ta_up_combine", &[(&b.cin, 0), (cur_f, 0), (&st.combine, 0), (&b.outs[s], 0)], &[tc as u32, d as u32, st.ds as u32],
                    [blocks(tc * d, 256), 1, 1], [256, 1, 1])?;
            }
            self.tap(&format!("s{s}.out"), &b.outs[s], tc, d, false)?;
        }
        // the output: the last stack, then the extra channels of the wider ones before it
        let last = self.stacks.len() - 1;
        let mut od = self.stacks[last].dim;
        let mut pieces = vec![(last, 0usize, od)];
        for i in (0..last).rev() {
            let d = self.stacks[i].dim;
            if d > od {
                pieces.push((i, od, d));
                od = d;
            }
        }
        ensure!(od == self.enc_dim, "output width {od} against {}", self.enc_dim);
        let mut off = 0;
        for &(s, a, e) in &pieces {
            let sd = self.stacks[s].dim;
            self.k("ta_copy_cols", &[(&b.outs[s], 0), (&b.full, 0)], &[tc as u32, sd as u32, a as u32, e as u32, od as u32, off as u32],
                [blocks(tc * (e - a), 256), 1, 1], [256, 1, 1])?;
            off += e - a;
        }
        let ds = self.out_ds;
        let te = tc.div_ceil(ds);
        self.k("ta_down", &[(&b.full, 0), (&self.out_down, 0), (&b.result, 0), (&b.zero, 0)], &[tc as u32, od as u32, ds as u32, te as u32, 0],
            [blocks(te * od, 256), 1, 1], [256, 1, 1])?;
        let mut raw = vec![0u8; te * od * 4];
        if self.trace {
            eprintln!("tinyasr: {} launches queued in {:.2} ms", self.launches.get(), t_start.elapsed().as_secs_f64() * 1e3);
            self.launches.set(0);
        }
        self.gpu.read_bytes(&b.result, 0, &mut raw)?;
        if self.trace { eprintln!("tinyasr: done after {:.2} ms", t_start.elapsed().as_secs_f64() * 1e3); }
        Ok((bytes_f32(&raw), te))
    }

    /// One encoder layer over `t` rows of width `d`: reads (`inf`, `inh`) and writes the layer's output rows to (`of`, `oh`).
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, ly: &LayerW, t: usize, d: usize, inf: &CuBuf, inh: &CuBuf, of: &CuBuf, oh: &CuBuf, name: &str) -> Result<()> {
        let b = &self.bufs;
        let (x, xh) = (&b.x, &b.xh);
        let grid1 = |n: usize| [blocks(n, 256), 1, 1];
        // attention weights of all heads
        self.gemm("ta_gemm_f32", inh, &ly.attn_in, &b.y, &b.zero, &b.zero, t)?;
        let np = 2 * t - 1;
        self.gemm("ta_gemm_f32", &b.pe, &ly.attn_pos, &b.pos, &b.zero, &b.zero, np)?;
        self.k_shared("ta_attn_w", &[(&b.y, 0), (&b.pos, 0), (&b.att, 0)], &[t as u32, ly.heads as u32, ly.qd as u32, ly.pd as u32, ly.attn_in.n as u32],
            [blocks(t, 4), ly.heads as u32, 1], [256, 1, 1], 4 * t * 4)?;
        self.tap_att(&format!("{name}.attn_h0"), t)?;
        // feed-forward 1 (its residual reads the layer's input rows)
        self.ff(&ly.ff[0], t, inh, inf, x, xh)?;
        self.tap(&format!("{name}.ff1"), x, t, d, false)?;
        // nonlinear attention
        let hid = ly.hid;
        self.gemm("ta_gemm_f32", xh, &ly.nl_in, &b.z, &b.zero, &b.zero, t)?;
        self.k("ta_nl_prep", &[(&b.z, 0), (&b.xs, 0)], &[t as u32, hid as u32], grid1(t * hid), [256, 1, 1])?;
        self.k("ta_wv", &[(&b.att, 0), (&b.xs, 0), (&b.z, (2 * hid * 4) as u64), (&b.o16, 0)],
            &[t as u32, hid as u32, hid as u32, 0, (3 * hid) as u32, 1, 1], [blocks(t, 64), 1, blocks(hid, 64)], [128, 1, 1])?;
        self.gemm("ta_gemm_resid", &b.o16, &ly.nl_out, x, x, xh, t)?;
        self.tap(&format!("{name}.nonlin"), x, t, d, false)?;
        self.self_attn(ly, 0, t, d)?;
        self.tap(&format!("{name}.sa1"), x, t, d, false)?;
        self.conv(&ly.conv[0], t, d)?;
        self.tap(&format!("{name}.conv1"), x, t, d, false)?;
        self.ff(&ly.ff[1], t, xh, x, x, xh)?;
        self.tap(&format!("{name}.ff2"), x, t, d, false)?;
        self.k("ta_bypass", &[(inf, 0), (x, 0), (&ly.bypass_mid, 0), (xh, 0)], &[t as u32, d as u32], grid1(t * d), [256, 1, 1])?;
        self.tap(&format!("{name}.mid"), x, t, d, false)?;
        self.self_attn(ly, 1, t, d)?;
        self.tap(&format!("{name}.sa2"), x, t, d, false)?;
        self.conv(&ly.conv[1], t, d)?;
        self.tap(&format!("{name}.conv2"), x, t, d, false)?;
        self.ff(&ly.ff[2], t, xh, x, x, xh)?;
        self.tap(&format!("{name}.ff3"), x, t, d, false)?;
        self.k("ta_norm_bypass", &[(x, 0), (inf, 0), (&ly.norm_bias, 0), (&ly.bypass, 0), (of, 0), (oh, 0)], &[d as u32, ly.norm_scale.to_bits()],
            [t as u32, 1, 1], [256, 1, 1])?;
        self.tap(&format!("{name}.out"), of, t, d, false)
    }

    /// x = residual + FF(input): the hidden rows are Swoosh-L of the first product.
    fn ff(&self, f: &(W, W), t: usize, inh: &CuBuf, resid: &CuBuf, x: &CuBuf, xh: &CuBuf) -> Result<()> {
        let b = &self.bufs;
        self.gemm("ta_gemm_swl", inh, &f.0, &b.hidden, &b.zero, &b.zero, t)?;
        self.gemm("ta_gemm_resid", &b.hidden, &f.1, x, resid, xh, t)
    }

    /// x += SelfAttn(x) with the layer's attention weights.
    fn self_attn(&self, ly: &LayerW, which: usize, t: usize, _d: usize) -> Result<()> {
        let b = &self.bufs;
        let (inp, out) = &ly.sa[which];
        let h = ly.sa_heads;
        let dv = inp.n / h;
        self.gemm("ta_gemm_h", &b.xh, inp, &b.v, &b.zero, &b.zero, t)?;
        self.k("ta_wv", &[(&b.att, 0), (&b.v, 0), (&b.zero, 0), (&b.o16, 0)],
            &[t as u32, dv as u32, inp.n as u32, 0, 0, 0, h as u32], [blocks(t, 64), h as u32, blocks(dv, 64)], [128, 1, 1])?;
        self.gemm("ta_gemm_resid", &b.o16, out, &b.x, &b.x, &b.xh, t)
    }

    /// x += ConvModule(x).
    fn conv(&self, c: &ConvW, t: usize, d: usize) -> Result<()> {
        let b = &self.bufs;
        self.gemm("ta_gemm_f32", &b.xh, &c.inp, &b.zc, &b.zero, &b.zero, t)?;
        self.k("ta_glu", &[(&b.zc, 0), (&b.g, 0)], &[t as u32, d as u32], [blocks(t * d, 256), 1, 1], [256, 1, 1])?;
        self.k("ta_dwconv", &[(&b.g, 0), (&c.cw, 0), (&c.cb, 0), (&c.kw, 0), (&c.kb, 0), (&c.scale, 0), (&b.o16, 0)],
            &[t as u32, d as u32, c.kernel as u32], [t as u32, 1, 1], [d.min(512) as u32, 1, 1])?;
        self.gemm("ta_gemm_resid", &b.o16, &c.out, &b.x, &b.x, &b.xh, t)
    }
}


/// One request to the encoder's thread.
struct Job {
    feats: Vec<f32>,
    t: usize,
    lang: usize,
    reply: std::sync::mpsc::Sender<Result<(Vec<f32>, usize), String>>,
}

/// A [`CudaTinyEncoder`] on a thread of its own, callable from any thread. Calls run one at a time in the order
/// they arrive.
pub struct TinyAsrGpu {
    jobs: std::sync::Mutex<std::sync::mpsc::Sender<Job>>,
    /// where the encoder runs
    pub device: String,
}

impl TinyAsrGpu {
    /// Loads the encoder on device `ordinal`; the weights are copied to the card before this returns.
    pub fn spawn(ordinal: usize, weights: &ex::EncoderWeights) -> Result<TinyAsrGpu> {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<String, String>>();
        // the encoder is built on its thread (it holds the card's context); the weights move in by value
        let w = weights.clone();
        std::thread::Builder::new().name("tinyasr-gpu".into()).spawn(move || {
            let enc = match CudaTinyEncoder::new(ordinal, &w) {
                Ok(e) => e,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("{e:#}")));
                    return;
                }
            };
            drop(w);
            let name = enc.gpu.properties().map(|p| p.name).unwrap_or_default();
            let _ = ready_tx.send(Ok(name));
            if !ojas_core::config::flag("OJAS_STT_SPIN") {
                enc.gpu.set_blocking_sync();
            }
            while let Ok(job) = rx.recv() {
                let r = enc.encode(&job.feats, job.t, job.lang).map_err(|e| format!("{e:#}"));
                let _ = job.reply.send(r);
            }
        }).context("starting the encoder thread")?;
        let device = ready_rx.recv().context("the encoder thread ended before it was ready")?.map_err(|e| anyhow::anyhow!(e))?;
        Ok(TinyAsrGpu { jobs: std::sync::Mutex::new(tx), device })
    }

    /// The encoder output for `feats` (t x 80) and its frame count; an error where the input is out of the card's range
    /// or the card fails.
    pub fn encode(&self, feats: &[f32], t: usize, lang: usize) -> Result<(Vec<f32>, usize)> {
        ensure!((16..=MAX_FRAMES).contains(&t), "{t} feature frames are outside 16..={MAX_FRAMES}");
        let (reply, rx) = std::sync::mpsc::channel();
        self.jobs.lock().map_err(|_| anyhow::anyhow!("the encoder thread is gone"))?
            .send(Job { feats: feats[..t * 80].to_vec(), t, lang, reply })
            .map_err(|_| anyhow::anyhow!("the encoder thread is gone"))?;
        rx.recv().map_err(|_| anyhow::anyhow!("the encoder thread is gone"))?.map_err(|e| anyhow::anyhow!(e))
    }
}
