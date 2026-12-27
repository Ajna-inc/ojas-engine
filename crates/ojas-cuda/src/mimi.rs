//! Mimi codec decoder on the card: the network of `ojas_cpu::mimi` on the kernels of
//! `crate::mimi_kernels` and the dense convolution and product of `crate::snac_kernels`.
//! A stream keeps its convolution histories, transposed-convolution tails and the transformer's
//! key/value rings on the card ([`CudaMimiState`]), so chunks join exactly as one pass would.
//! The codec is CC BY 4.0 (Kyutai).

use crate::qwen35::{blocks, f32_bytes};
use crate::{CuBuf, CudaGpu};
use anyhow::{anyhow, ensure, Context, Result};
use ojas_cpu::mimi::{Mimi, MimiConfig};
use std::collections::HashMap;
use std::path::Path;

type Pipe = crate::CuPipeline;

const ENTRIES: [&str; 15] = [
    "snac_gemm", "snac_conv", "mimi_lookup", "mimi_upsample", "mimi_ln", "mimi_rope_store", "mimi_attn", "mimi_resid", "mimi_gelu", "mimi_to_cm", "mimi_pack",
    "mimi_save_hist", "mimi_elu", "mimi_col2im", "mimi_copy",
];
/// Positions the key/value rings hold: the window plus the largest chunk.
const RING: usize = 1024;
/// Frames decoded per launch sequence; longer chunks are split.
const MAX_FRAMES: usize = 128;

struct Dev {
    buf: CuBuf,
    n: usize,
}

pub struct CudaMimiState {
    pub frames: usize,
    up_prev: CuBuf,
    kc: Vec<CuBuf>,
    vc: Vec<CuBuf>,
    hist: Vec<Option<CuBuf>>,
    tails: Vec<Option<CuBuf>>,
}

pub struct CudaMimi {
    gpu: CudaGpu,
    pub cfg: MimiConfig,
    w: HashMap<String, CuBuf>,
    pipes: HashMap<&'static str, Pipe>,
    dummy: CuBuf,
    pub weight_bytes: usize,
}

fn bits(v: f32) -> u32 {
    v.to_bits()
}

impl CudaMimi {
    pub fn new(dir: &Path, num_quantizers: Option<usize>) -> Result<CudaMimi> {
        Self::on(CudaGpu::new(0)?, dir, num_quantizers)
    }

    pub fn on(gpu: CudaGpu, dir: &Path, num_quantizers: Option<usize>) -> Result<CudaMimi> {
        let host = Mimi::load(dir, num_quantizers)?;
        let src = format!("{}\n{}", crate::snac_kernels::SRC, crate::mimi_kernels::SRC);
        let mut pipes = HashMap::new();
        for e in ENTRIES {
            if !pipes.contains_key(e) {
                pipes.insert(e, gpu.kept_pipeline(&src, e).with_context(|| format!("compiling {e}"))?);
            }
        }
        let cfg = host.cfg.clone();
        let mut m = CudaMimi { dummy: gpu.alloc_bytes(64)?, gpu, cfg, w: HashMap::new(), pipes, weight_bytes: 0 };
        for (name, data) in &host.w.map {
            if name.starts_with("decoder") || name.starts_with("upsample") {
                m.up(name, data)?;
            }
        }
        let (d, hs) = (m.cfg.codebook_dim, m.cfg.hidden);
        m.up("books", &host.books.concat())?;
        // both output projections side by side: [hidden][2 * d]
        let mut proj = vec![0f32; hs * 2 * d];
        for (g, name) in ["semantic", "acoustic"].iter().enumerate() {
            let p = host.w.get(&format!("quantizer.{name}_residual_vector_quantizer.output_proj.weight"))?;
            for o in 0..hs {
                proj[o * 2 * d + g * d..o * 2 * d + (g + 1) * d].copy_from_slice(&p[o * d..(o + 1) * d]);
            }
        }
        m.up("proj", &proj)?;
        for l in 0..m.cfg.layers {
            let p = format!("decoder_transformer.layers.{l}.self_attn");
            let qkv: Vec<f32> = ["q", "k", "v"].iter().flat_map(|n| host.w.get(&format!("{p}.{n}_proj.weight")).map(<[f32]>::to_vec)).flatten().collect();
            m.up(&format!("l{l}.qkv"), &qkv)?;
        }
        Ok(m)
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

    pub fn new_state(&self) -> Result<CudaMimiState> {
        let c = &self.cfg;
        let ring = RING * c.heads * c.head_dim * 4;
        let mut kc = vec![];
        let mut vc = vec![];
        for _ in 0..c.layers {
            kc.push(self.gpu.alloc_bytes(ring)?);
            vc.push(self.gpu.alloc_bytes(ring)?);
        }
        Ok(CudaMimiState {
            frames: 0,
            up_prev: self.gpu.alloc_bytes(c.hidden * 4)?,
            kc,
            vc,
            hist: (0..2 + c.ratios.len() * 2).map(|_| None).collect(),
            tails: (0..c.ratios.len()).map(|_| None).collect(),
        })
    }

    fn dev(&self, n: usize) -> Result<Dev> {
        Ok(Dev { buf: self.gpu.alloc_uninit(n)?, n })
    }

    fn wt(&self, name: &str) -> Result<&CuBuf> {
        self.w.get(name).ok_or_else(|| anyhow!("codec weight {name} missing"))
    }

    fn launch(&self, name: &'static str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: u32) -> Result<()> {
        self.gpu.dispatch_pipeline(&self.pipes[name], bufs, consts, grid, [block, 1, 1], 0)
    }

    /// `c[m][n] = sum_k a[m*sam + k*sak] * b[k*sbk + n*sbn]` into `ldc`-strided rows.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, a: &CuBuf, b: &CuBuf, c: &CuBuf, m: usize, n: usize, k: usize, sam: usize, sak: usize, sbk: usize, sbn: usize, ldc: usize) -> Result<()> {
        self.launch(
            "snac_gemm",
            &[(a, 0), (b, 0), (c, 0), (&self.dummy, 0)],
            &[m as u32, n as u32, k as u32, sam as u32, sak as u32, sbk as u32, sbn as u32, ldc as u32, 0, 0, bits(1.0)],
            [blocks(n, 64), blocks(m, 64), 1],
            256,
        )
    }

    /// `y[t][o] = x[t][:] . w[o][:]` for row-major `x`.
    fn linear(&self, x: &CuBuf, w: &CuBuf, y: &CuBuf, t: usize, cin: usize, cout: usize) -> Result<()> {
        self.gemm(x, w, y, t, cout, cin, cin, 1, 1, cin, cout)
    }

    fn elu(&self, x: &Dev) -> Result<()> {
        self.launch("mimi_elu", &[(&x.buf, 0)], &[x.n as u32], [blocks(x.n, 256), 1, 1], 256)
    }

    /// A causal convolution with history: `x` `[cin][t]`, optionally ELU first; returns `[cout][t]`.
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, st: &mut CudaMimiState, slot: usize, x: &Dev, t: usize, name: &str, cin: usize, cout: usize, k: usize, elu: bool, res: Option<&Dev>) -> Result<Dev> {
        let h = k - 1;
        let te = h + t;
        let xe = self.dev(cin * te)?;
        if st.hist[slot].is_none() {
            st.hist[slot] = Some(self.gpu.alloc_bytes((cin * h).max(1) * 4)?);
        }
        let hist = st.hist[slot].as_ref().ok_or_else(|| anyhow!("history"))?;
        self.launch("mimi_pack", &[(&x.buf, 0), (hist, 0), (&xe.buf, 0)], &[cin as u32, t as u32, h as u32, u32::from(elu)], [blocks(cin * te, 256), 1, 1], 256)?;
        if h > 0 {
            self.launch("mimi_save_hist", &[(&xe.buf, 0), (hist, 0)], &[cin as u32, t as u32, h as u32], [blocks(cin * h, 256), 1, 1], 256)?;
        }
        let out = self.dev(cout * t)?;
        let flags = 1 | if res.is_some() { 2 } else { 0 };
        let rb = res.map_or(&self.dummy, |r| &r.buf);
        let consts = [cin as u32, cout as u32, k as u32, 1, 0, 1, te as u32, t as u32, te as u32, t as u32, t as u32, 1, flags, 0, bits(1.0), bits(1.0)];
        self.launch(
            "snac_conv",
            &[(&xe.buf, 0), (self.wt(&format!("{name}.weight"))?, 0), (&out.buf, 0), (self.wt(&format!("{name}.bias"))?, 0), (rb, 0), (&self.dummy, 0), (&self.dummy, 0), (&self.dummy, 0)],
            &consts,
            [blocks(t, 64), blocks(cout, 64), 1],
            256,
        )?;
        Ok(out)
    }

    /// The transformer over rows `[t][hidden]`, in place.
    fn transformer(&self, st: &mut CudaMimiState, x: &Dev, t: usize) -> Result<()> {
        let c = &self.cfg;
        let (hs, nh, hd) = (c.hidden, c.heads, c.head_dim);
        let w = nh * hd;
        let pos0 = st.frames * 2;
        ensure!(t + c.window <= RING, "chunk too long for the key/value ring");
        for l in 0..c.layers {
            let p = format!("decoder_transformer.layers.{l}");
            let h = self.dev(t * hs)?;
            self.launch(
                "mimi_ln",
                &[(&x.buf, 0), (self.wt(&format!("{p}.input_layernorm.weight"))?, 0), (self.wt(&format!("{p}.input_layernorm.bias"))?, 0), (&h.buf, 0)],
                &[hs as u32, bits(c.norm_eps)],
                [t as u32, 1, 1],
                128,
            )?;
            let qkv = self.dev(t * 3 * w)?;
            self.linear(&h.buf, self.wt(&format!("l{l}.qkv"))?, &qkv.buf, t, hs, 3 * w)?;
            self.launch(
                "mimi_rope_store",
                &[(&qkv.buf, 0), (&st.kc[l], 0), (&st.vc[l], 0)],
                &[pos0 as u32, t as u32, RING as u32, nh as u32, hd as u32, bits(c.rope_theta)],
                [blocks(t * nh * hd / 2, 128), 1, 1],
                128,
            )?;
            let att = self.dev(t * w)?;
            self.launch(
                "mimi_attn",
                &[(&qkv.buf, 0), (&st.kc[l], 0), (&st.vc[l], 0), (&att.buf, 0)],
                &[pos0 as u32, RING as u32, nh as u32, hd as u32, c.window as u32, bits(1.0 / (hd as f32).sqrt())],
                [t as u32, nh as u32, 1],
                hd as u32,
            )?;
            let o = self.dev(t * hs)?;
            self.linear(&att.buf, self.wt(&format!("{p}.self_attn.o_proj.weight"))?, &o.buf, t, w, hs)?;
            self.launch("mimi_resid", &[(&x.buf, 0), (&o.buf, 0), (self.wt(&format!("{p}.self_attn_layer_scale.scale"))?, 0)], &[(t * hs) as u32, hs as u32], [blocks(t * hs, 256), 1, 1], 256)?;
            self.launch(
                "mimi_ln",
                &[(&x.buf, 0), (self.wt(&format!("{p}.post_attention_layernorm.weight"))?, 0), (self.wt(&format!("{p}.post_attention_layernorm.bias"))?, 0), (&h.buf, 0)],
                &[hs as u32, bits(c.norm_eps)],
                [t as u32, 1, 1],
                128,
            )?;
            let f = self.dev(t * c.inter)?;
            self.linear(&h.buf, self.wt(&format!("{p}.mlp.fc1.weight"))?, &f.buf, t, hs, c.inter)?;
            self.launch("mimi_gelu", &[(&f.buf, 0)], &[f.n as u32], [blocks(f.n, 256), 1, 1], 256)?;
            self.linear(&f.buf, self.wt(&format!("{p}.mlp.fc2.weight"))?, &o.buf, t, c.inter, hs)?;
            self.launch("mimi_resid", &[(&x.buf, 0), (&o.buf, 0), (self.wt(&format!("{p}.mlp_layer_scale.scale"))?, 0)], &[(t * hs) as u32, hs as u32], [blocks(t * hs, 256), 1, 1], 256)?;
        }
        Ok(())
    }

    fn decode_part(&self, st: &mut CudaMimiState, codes: &[Vec<i32>]) -> Result<Dev> {
        let c = &self.cfg;
        let q = c.num_quantizers;
        ensure!(codes.len() == q, "{} code rows given, the decoder takes {q}", codes.len());
        let t = codes[0].len();
        for (i, r) in codes.iter().enumerate() {
            ensure!(r.len() == t, "code rows differ in length");
            ensure!(r.iter().all(|&v| (0..c.codebook_size as i32).contains(&v)), "code out of range in row {i}");
        }
        let (d, hs) = (c.codebook_dim, c.hidden);
        let flat: Vec<u8> = codes.iter().flatten().flat_map(|&v| (v as u32).to_le_bytes()).collect();
        let cbuf = self.gpu.upload_bytes(&flat)?;
        let z = self.dev(2 * d * t)?;
        self.launch("mimi_lookup", &[(&cbuf, 0), (self.wt("books")?, 0), (&z.buf, 0)], &[q as u32, t as u32, d as u32, c.codebook_size as u32], [blocks(2 * d * t, 256), 1, 1], 256)?;
        let lat = self.dev(hs * t)?;
        self.gemm(self.wt("proj")?, &z.buf, &lat.buf, hs, t, 2 * d, 2 * d, 1, t, 1, t)?;
        let t2 = 2 * t;
        let rows = self.dev(t2 * hs)?;
        self.launch("mimi_upsample", &[(&lat.buf, 0), (self.wt("upsample.conv.weight")?, 0), (&st.up_prev, 0), (&rows.buf, 0)], &[hs as u32, t as u32], [blocks(hs, 128), 1, 1], 128)?;
        self.transformer(st, &rows, t2)?;
        let cm = self.dev(hs * t2)?;
        self.launch("mimi_to_cm", &[(&rows.buf, 0), (&cm.buf, 0)], &[hs as u32, t2 as u32], [blocks(hs * t2, 256), 1, 1], 256)?;
        // SEANet
        let mut slot = 0;
        let mut tt = t2;
        let mut ch = c.filters * (1 << c.ratios.len());
        let mut x = self.conv(st, slot, &cm, tt, "decoder.layers.0.conv", hs, ch, c.kernel, false, None)?;
        slot += 1;
        let mut li = 1;
        for (i, &r) in c.ratios.iter().enumerate() {
            self.elu(&x)?;
            li += 1;
            let co = ch / 2;
            let k = 2 * r;
            let name = format!("decoder.layers.{li}.conv");
            let cols = self.dev(co * k * tt)?;
            self.gemm(self.wt(&format!("{name}.weight"))?, &x.buf, &cols.buf, co * k, tt, ch, 1, co * k, tt, 1, tt)?;
            let tn = tt * r;
            let y = self.dev(co * tn)?;
            if st.tails[i].is_none() {
                st.tails[i] = Some(self.gpu.alloc_bytes(co * (k - r) * 4)?);
            }
            let tail = st.tails[i].as_ref().ok_or_else(|| anyhow!("tail"))?;
            let next = self.dev(co * (k - r))?;
            self.launch(
                "mimi_col2im",
                &[(&cols.buf, 0), (self.wt(&format!("{name}.bias"))?, 0), (tail, 0), (&y.buf, 0), (&next.buf, 0)],
                &[co as u32, k as u32, r as u32, tt as u32, u32::from(st.frames > 0)],
                [blocks(co * (tn + k - r), 256), 1, 1],
                256,
            )?;
            self.launch("mimi_copy", &[(&next.buf, 0), (tail, 0)], &[next.n as u32], [blocks(next.n, 256), 1, 1], 256)?;
            tt = tn;
            ch = co;
            li += 1;
            let rn = format!("decoder.layers.{li}.block");
            let h1 = self.conv(st, slot, &y, tt, &format!("{rn}.1.conv"), ch, ch / c.compress, c.residual_kernel, true, None)?;
            slot += 1;
            self.elu(&h1)?;
            // the second convolution's input is ELU(h1), applied above; it adds the unit's input
            x = self.conv(st, slot, &h1, tt, &format!("{rn}.3.conv"), ch / c.compress, ch, 1, false, Some(&y))?;
            slot += 1;
            li += 1;
        }
        let y = self.conv(st, slot, &x, tt, &format!("decoder.layers.{}.conv", li + 1), ch, 1, c.last_kernel, true, None)?;
        st.frames += t;
        Ok(y)
    }

    fn fetch(&self, d: &Dev) -> Result<Vec<f32>> {
        let mut out = vec![0u8; d.n * 4];
        self.gpu.read_bytes(&d.buf, 0, &mut out)?;
        Ok(out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Decode the next frames of a stream: `codes[q][t]` to `t * samples_per_frame` samples.
    pub fn decode_chunk(&self, st: &mut CudaMimiState, codes: &[Vec<i32>]) -> Result<Vec<f32>> {
        let t = codes.first().map_or(0, Vec::len);
        let mut out = Vec::with_capacity(t * self.cfg.samples_per_frame());
        let mut at = 0;
        while at < t {
            let n = MAX_FRAMES.min(t - at);
            let part: Vec<Vec<i32>> = codes.iter().map(|r| r[at..at + n].to_vec()).collect();
            let y = self.decode_part(st, &part)?;
            out.extend(self.fetch(&y)?);
            at += n;
        }
        Ok(out)
    }

    pub fn decode(&self, codes: &[Vec<i32>]) -> Result<Vec<f32>> {
        let mut st = self.new_state()?;
        self.decode_chunk(&mut st, codes)
    }
}
