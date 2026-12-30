//! The original Qwen-Image transformer, and its Edit variants, on CUDA: 60 double blocks, each
//! with a text stream and a picture stream that have their own modulation, projections and
//! feed-forward and meet in one attention over all rows (text first, then the target's
//! picture tokens, then each reference's). `ojas_diffusion::qwen_image_v1` holds the host
//! side and the CPU reference.
//!
//! Weights stay as the file has them: `F8_E4M3` (the files the reference pipeline ships have it in every
//! tensor, with no scales), BF16 or F16. An fp8 weight is widened to f16 just before the
//! product that reads it, as for Wan, so the model takes its file's size on the card: 20.4 GB for
//! the fp8 files.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image_v1::{self as host, Config, Named, Sequence, Step, EPS, HEAD, TIME};
use ojas_formats::safetensors::SafeIndex;

use crate::adapt;
use crate::kernels::attn_bidir::mma_bidir_launch;
use crate::ltx::LtxGpu;
use crate::qwen35::blocks;
use crate::wan::{Lin, Weight};
use crate::CuBuf;

const ACT_GELU_TANH: u32 = 1;
/// Rows the feed-forward takes at a time.
const CNN_GELU_TANH: u32 = 14;
const FF_ROWS: usize = 8192;

/// One stream's weights in a block.
struct Stream {
    modulation: Lin,
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    up: Lin,
    down: Lin,
}

struct Block {
    img: Stream,
    txt: Stream,
}

pub struct QwenImage1 {
    config: Config,
    time: [HostLin; 2],
    /// Absent in a ControlNet's file, which has no output layers.
    norm_out: Option<HostLin>,
    txt_norm: CuBuf,
    txt_in: Lin,
    img_in: Lin,
    proj_out: Option<Lin>,
    blocks: Vec<Block>,
}

/// A ControlNet's outputs for one step on the device: one buffer for each of its blocks (`[target picture tokens][dim]`, f32), each
/// repeated to cover the main model's 60 blocks.
pub struct QwenImage1ControlOut {
    outs: Vec<CuBuf>,
    repeat: usize,
}

/// Qwen-Image's union ControlNet (`QwenImageControlNetModel`) on the device: its own short stack of blocks, run on the picture plus
/// the hint, and one linear after each block.
pub struct QwenImage1Control {
    net: QwenImage1,
    embed: Lin,
    outs: Vec<Lin>,
    info: ojas_diffusion::control::ControlInfo,
}

impl QwenImage1Control {
    pub fn info(&self) -> &ojas_diffusion::control::ControlInfo {
        &self.info
    }
}

impl QwenImage1 {
    pub fn config(&self) -> Config {
        self.config
    }

    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        let mut all = vec![("time_text_embed.timestep_embedder.linear_1", a), ("time_text_embed.timestep_embedder.linear_2", b)];
        if let Some(n) = &mut self.norm_out {
            all.push(("norm_out.linear", n));
        }
        all.into_iter().map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).collect()
    }

    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = vec![adapt::Part::new("txt_in", &mut self.txt_in), adapt::Part::new("img_in", &mut self.img_in)];
        if let Some(l) = &mut self.proj_out {
            out.push(adapt::Part::new("proj_out", l));
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = format!("transformer_blocks.{i}");
            let img = [("img_mod.1", &mut b.img.modulation), ("attn.to_q", &mut b.img.q), ("attn.to_k", &mut b.img.k), ("attn.to_v", &mut b.img.v), ("attn.to_out.0", &mut b.img.out), ("img_mlp.net.0.proj", &mut b.img.up), ("img_mlp.net.2", &mut b.img.down)];
            let txt = [("txt_mod.1", &mut b.txt.modulation), ("attn.add_q_proj", &mut b.txt.q), ("attn.add_k_proj", &mut b.txt.k), ("attn.add_v_proj", &mut b.txt.v), ("attn.to_add_out", &mut b.txt.out), ("txt_mlp.net.0.proj", &mut b.txt.up), ("txt_mlp.net.2", &mut b.txt.down)];
            for (name, l) in img.into_iter().chain(txt) {
                out.push(adapt::Part::new(format!("{p}.{name}"), l));
            }
        }
        out
    }
}

/// What every block of one step reads besides its weights.
struct Frame {
    text: usize,
    /// The picture rows in runs `(first, count, row of the modulation table)`.
    runs: Vec<(usize, usize, usize)>,
    images: usize,
    pe: (CuBuf, CuBuf),
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

/// Set once a traced block's stages have been shown.
static FF_TRACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl LtxGpu<'_> {
    /// The matrix `<name>.weight` and its bias from a file whose tensors may be fp8.
    pub(crate) fn qi_lin(&self, f: &Named, name: &str, exact: bool) -> Result<Lin> {
        self.qi_lin_rows(f, name, None, exact)
    }

    /// Some rows of the matrix `<name>.weight` (a fused projection's third, say) and their bias.
    /// The weight may have trailing dimensions (a convolution's), read as one.
    pub(crate) fn qi_lin_rows(&self, f: &Named, name: &str, rows: Option<std::ops::Range<usize>>, exact: bool) -> Result<Lin> {
        let wname = f.name(&format!("{name}.weight"));
        let shape = f.ix.shape(&wname)?.to_vec();
        ensure!(shape.len() >= 2, "{wname} is {shape:?}");
        let (all, k) = (shape[0], shape[1..].iter().product::<usize>());
        let rows = rows.unwrap_or(0..all);
        ensure!(rows.end <= all, "{wname}: rows {rows:?} of {all}");
        let n = rows.len();
        ensure!(n % 4 == 0, "{wname} is {n}x{k}");
        let dtype = f.ix.dtype(&wname)?.to_string();
        let size = if dtype == "F8_E4M3" { 1 } else { ojas_formats::safetensors::dtype_size(&dtype).context("a weight of an unknown type")? };
        let raw = f.ix.read_raw(&wname)?;
        let raw = &raw[rows.start * k * size..rows.end * k * size];
        // an inner dimension that is not a multiple of 32 (OmniGen2's 2520) is padded with zero columns: the product then wants
        // its input rows padded the same way (`narrow` is the file's width, `k` the padded one)
        let (narrow, k) = (k, k.next_multiple_of(32));
        let padded;
        let raw = if k == narrow {
            raw
        } else {
            padded = raw.chunks_exact(narrow * size).flat_map(|r| r.iter().copied().chain(std::iter::repeat(0u8).take((k - narrow) * size))).collect::<Vec<u8>>();
            &padded[..]
        };
        let w = match dtype.as_str() {
            "F8_E4M3" => Weight::E4m3 { bytes: self.gpu.upload_bytes(raw)?, scale: ojas_diffusion::wan::weight_scale(f.ix, &f.name(name))? },
            "F16" => Weight::F16(self.gpu.upload_bytes(raw)?),
            "BF16" => Weight::F16(self.gpu.upload_bytes(&raw.chunks_exact(2).flat_map(|c| half::f16::from_f32(f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).to_le_bytes()).collect::<Vec<u8>>())?),
            "F32" => Weight::F16(self.gpu.upload_bytes(&raw.chunks_exact(4).flat_map(|c| half::f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes()).collect::<Vec<u8>>())?),
            t => anyhow::bail!("{wname}: weights of type {t}"),
        };
        let bias = if f.has(&format!("{name}.bias")) { f.f32(&format!("{name}.bias"))?[rows.clone()].to_vec() } else { vec![0.0; n] };
        // OJAS_GEMM_EXACT=1 keeps every product's sums in f32
        Ok(Lin { w, bias: self.f32(&bias)?, n, k, narrow, exact: exact || crate::conv::exact_sums(), lora: vec![] })
    }

    fn qi_stream(&self, f: &Named, p: &str, who: [&str; 6], modulation: &str, mlp: &str) -> Result<Stream> {
        let [q, k, v, out, qn, kn] = who;
        Ok(Stream {
            modulation: self.qi_lin(f, &format!("{p}.{modulation}.1"), false)?,
            q: self.qi_lin(f, &format!("{p}.attn.{q}"), false)?,
            k: self.qi_lin(f, &format!("{p}.attn.{k}"), false)?,
            v: self.qi_lin(f, &format!("{p}.attn.{v}"), false)?,
            out: self.qi_lin(f, &format!("{p}.attn.{out}"), false)?,
            q_norm: self.f32(&f.f32(&format!("{p}.attn.{qn}.weight"))?)?,
            k_norm: self.f32(&f.f32(&format!("{p}.attn.{kn}.weight"))?)?,
            // f32 sums: the feed-forward makes values of 1e7 in a few places, and a half sum of them overflows
            up: self.qi_lin(f, &format!("{p}.{mlp}.net.0.proj"), true)?,
            down: self.qi_lin(f, &format!("{p}.{mlp}.net.2"), true)?,
        })
    }

    fn qi_block(&self, f: &Named, i: usize) -> Result<Block> {
        let p = format!("transformer_blocks.{i}");
        Ok(Block {
            img: self.qi_stream(f, &p, ["to_q", "to_k", "to_v", "to_out.0", "norm_q", "norm_k"], "img_mod", "img_mlp")?,
            txt: self.qi_stream(f, &p, ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "norm_added_q", "norm_added_k"], "txt_mod", "txt_mlp")?,
        })
    }

    /// A transformer from its safetensors file, whole or as a checkpoint's `model.diffusion_model.`.
    pub fn load_qwen_image_v1(&self, path: &str) -> Result<QwenImage1> {
        let ix = SafeIndex::open_file(path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let model = self.qi_net(&f, true)?;
        self.sync()?;
        Ok(model)
    }

    /// The blocks and the first layers; the output layers too when `output` (a ControlNet's file has none).
    fn qi_net(&self, f: &Named, output: bool) -> Result<QwenImage1> {
        let config = Config::read(f)?;
        let host_lin = |name: &str| -> Result<HostLin> {
            let shape = f.shape(&format!("{name}.weight"))?;
            let bias = if f.has(&format!("{name}.bias")) { Some(f.f32(&format!("{name}.bias"))?) } else { None };
            Ok(HostLin { w: f.f32(&format!("{name}.weight"))?, bias, k: shape[1], n: shape[0] })
        };
        Ok(QwenImage1 {
            config,
            time: [host_lin("time_text_embed.timestep_embedder.linear_1")?, host_lin("time_text_embed.timestep_embedder.linear_2")?],
            norm_out: if output { Some(host_lin("norm_out.linear")?) } else { None },
            txt_norm: self.f32(&f.f32("txt_norm.weight")?)?,
            txt_in: self.qi_lin(f, "txt_in", true)?,
            img_in: self.qi_lin(f, "img_in", true)?,
            proj_out: if output { Some(self.qi_lin(f, "proj_out", true)?) } else { None },
            blocks: (0..config.layers).map(|i| self.qi_block(f, i).with_context(|| format!("loading transformer_blocks.{i}"))).collect::<Result<_>>()?,
        })
    }

    /// A ControlNet file (`info` read from its header) on the device.
    pub fn load_qwen_image_v1_control_with(&self, info: &ojas_diffusion::control::ControlInfo) -> Result<QwenImage1Control> {
        let ix = SafeIndex::open_file(&info.path)?;
        let f = Named { ix: &ix, prefix: Named::prefix_of(&ix) };
        let net = self.qi_net(&f, false)?;
        let embed = self.qi_lin(&f, "controlnet_x_embedder", true)?;
        let outs = (0..info.blocks).map(|i| self.qi_lin(&f, &format!("controlnet_blocks.{i}"), true)).collect::<Result<Vec<_>>>()?;
        self.sync()?;
        Ok(QwenImage1Control { net, embed, outs, info: info.clone() })
    }

    /// `x` (f32, `rows` of `l.k`) through `l`.
    pub(crate) fn qi_mm(&self, x: &CuBuf, rows: usize, l: &Lin) -> Result<CuBuf> {
        let half = self.qi_half(x, rows, l)?;
        self.wan_mm(&half, rows, l)
    }

    /// The f32 rows `x` (as wide as the file's matrix, `l.narrow`) as the f16 rows the product reads (`l.k` wide, the extra
    /// columns zero when the file's width was not a multiple of 32).
    pub(crate) fn qi_half(&self, x: &CuBuf, rows: usize, l: &Lin) -> Result<CuBuf> {
        if l.k == l.narrow {
            return self.wan_half(x, 0, rows * l.k);
        }
        let total = rows * l.k;
        let out = self.gpu.alloc_bytes(total * 2)?;
        self.k("pixart_pad_heads_half", &[(x, 0), (&out, 0)], &[l.narrow as u32, l.k as u32, 1, rows as u32, l.narrow as u32, 0, total as u32], [blocks(total, 256) as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// LayerNorm of the rows of `x`, modulated by `modulation`'s row `row` (`scale` and `shift` are
    /// parts 1 and 0 of 6 in `first`'s half).
    pub(crate) fn qi_norm(&self, x: &CuBuf, d: usize, runs: &[(usize, usize, usize)], modulation: &CuBuf, part: usize) -> Result<CuBuf> {
        let rows: usize = runs.iter().map(|r| r.1).sum();
        let out = self.alloc(rows * d)?;
        for &(first, count, row) in runs {
            let (at, table) = ((first * d * 4) as u64, |p: usize| ((row * 6 + p) * d * 4) as u64);
            self.k("dit_norm_adaln", &[(x, at), (modulation, table(part + 1)), (modulation, table(part)), (&out, at)], &[d as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
        }
        Ok(out)
    }

    /// [`Self::qi_norm`] with the result as f16, what the products that follow read.
    pub(crate) fn qi_norm_h(&self, x: &CuBuf, d: usize, runs: &[(usize, usize, usize)], modulation: &CuBuf, part: usize) -> Result<CuBuf> {
        let rows: usize = runs.iter().map(|r| r.1).sum();
        let out = self.alloc((rows * d).div_ceil(2))?;
        for &(first, count, row) in runs {
            let (at, table) = ((first * d * 4) as u64, |p: usize| ((row * 6 + p) * d * 4) as u64);
            self.k("dit_norm_adaln_h", &[(x, at), (modulation, table(part + 1)), (modulation, table(part)), (&out, (first * d * 2) as u64)], &[d as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
        }
        Ok(out)
    }

    /// `x += y * gate` with part `part` of the modulation.
    pub(crate) fn qi_gate(&self, x: &CuBuf, y: &CuBuf, d: usize, runs: &[(usize, usize, usize)], modulation: &CuBuf, part: usize) -> Result<()> {
        for &(first, count, row) in runs {
            let (at, total) = ((first * d * 4) as u64, count * d);
            let table = ((row * 6 + part) * d * 4) as u64;
            self.k("dit_addcmul", &[(x, at), (y, at), (modulation, table)], &[d as u32, count as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    /// `x . Wᵀ + bias` for rows that hold values of 1e7 in a few places and results that pass f16's range: the rows are
    /// split in what lies within +-16 and the rest over 8192, the rest goes through a second product (when there is any)
    /// and comes back times 8192, and the sums are kept in f32.
    pub(crate) fn qi_split_mm(&self, x: &CuBuf, rows: usize, l: &Lin, w: &CuBuf) -> Result<CuBuf> {
        let len = rows * l.k;
        if std::env::var("OJAS_QI_PROBE").is_ok() {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let i = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let v = self.download(x, len)?;
            let (mut big, mut over16, mut over_half) = (0f32, 0usize, 0usize);
            for a in v.iter().map(|a| a.abs()) { big = big.max(a); over16 += (a > 16.0) as usize; over_half += (a > 65504.0) as usize; }
            eprintln!("PROBE call {i} rows {rows} k {} n {} max {big:e} over16 {over16} overhalf {over_half}", l.k, l.n);
        }
        if std::env::var("OJAS_QI_SPLIT").is_err() {
            // the product keeps its f32 sums and writes them as f32: no split is needed for values past f16's range
            let half = self.wan_half(x, 0, len)?;
            let y = self.alloc(rows * l.n)?;
            crate::conv::matmul_half_summed(self.gpu, &half, w, &y, Some(&l.bias), rows, l.n, l.k, true)?;
            self.lora_add_half(&l.lora, &half, (&y, l.n), l.k, rows)?;
            return Ok(y);
        }
        let (lo, hi, flag) = (self.alloc(len.div_ceil(2))?, self.alloc(len.div_ceil(2))?, self.zeros(1)?);
        self.k("wan_clamp_split", &[(x, 0), (&lo, 0), (&hi, 0), (&flag, 0)], &[len as u32], [blocks(len, 256), 1, 1], [256, 1, 1])?;
        let y = self.alloc(rows * l.n)?;
        crate::conv::matmul_half_summed(self.gpu, &lo, w, &y, Some(&l.bias), rows, l.n, l.k, true)?;
        self.lora_add_half(&l.lora, &lo, (&y, l.n), l.k, rows)?;
        if self.download(&flag, 1)?[0].to_bits() != 0 {
            let more = self.alloc(rows * l.n)?;
            crate::conv::matmul_half_summed(self.gpu, &hi, w, &more, None, rows, l.n, l.k, true)?;
            let scale = self.f32(&vec![8192.0; l.n])?;
            self.k("dit_addcmul", &[(&y, 0), (&more, 0), (&scale, 0)], &[l.n as u32, rows as u32, (rows * l.n) as u32], [blocks(rows * l.n, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(y)
    }

    /// `x . Wᵀ + bias` of a few f16 rows (the modulation's: one or two) by a fp8 weight read as it lies, without widening it first.
    pub(crate) fn qi_mod_mm(&self, half: &CuBuf, rows: usize, l: &Lin) -> Result<CuBuf> {
        if let Weight::E4m3 { bytes, scale } = &l.w {
            if rows <= 4 && l.k % 512 == 0 && l.n % 8 == 0 && l.lora.is_empty() && std::env::var("OJAS_QI_NOGEMV").is_err() {
                let y = self.alloc(rows * l.n)?;
                self.k("qi_gemv_e4m3", &[(half, 0), (bytes, 0), (&l.bias, 0), (&y, 0)], &[scale.to_bits(), l.k as u32, l.n as u32, rows as u32], [(l.n / 8) as u32, 1, 1], [256, 1, 1])?;
                return Ok(y);
            }
        }
        self.wan_product(half, rows, l, &*self.wan_weights(l)?)
    }

    /// `x . Wᵀ + bias` for rows already in f16: f32 sums, an f32 result (so a result past f16's range is kept).
    pub(crate) fn qi_half_mm(&self, half: &CuBuf, rows: usize, l: &Lin, w: &CuBuf) -> Result<CuBuf> {
        let y = self.alloc(rows * l.n)?;
        let parts = if std::env::var("OJAS_QI_NOSPLITK").is_ok() { 1 } else { crate::conv::split_parts(rows, l.n, l.k) };
        if parts > 1 {
            let scratch = self.alloc(parts * rows * l.n)?;
            self.profile.span(self.gpu, &format!("gemm_splitk{parts} {rows}x{}x{}", l.k, l.n), || crate::conv::matmul_half_split(self.gpu, half, w, &scratch, Some(&l.bias), rows, l.n, l.k, parts))?;
            self.k("qi_add_parts", &[(&y, 0), (&scratch, 0)], &[(rows * l.n) as u32, parts as u32], [blocks(rows * l.n, 256), 1, 1], [256, 1, 1])?;
        } else {
            self.profile.span(self.gpu, &format!("gemm {rows}x{}x{}", l.k, l.n), || crate::conv::matmul_half_summed(self.gpu, half, w, &y, Some(&l.bias), rows, l.n, l.k, true))?;
        }
        self.lora_add_half(&l.lora, half, (&y, l.n), l.k, rows)?;
        Ok(y)
    }

    /// `x += (attn . Wᵀ + bias) * gate`, by [`Self::qi_split_mm`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qi_out_gate(&self, x: &CuBuf, attn: &CuBuf, rows: usize, l: &Lin, d: usize, runs: &[(usize, usize, usize)], modulation: &CuBuf) -> Result<()> {
        let half = self.wan_half(attn, 0, rows * l.k)?;
        let y = self.qi_half_mm(&half, rows, l, &*self.wan_weights(l)?)?;
        self.qi_gate(x, &y, d, runs, modulation, 2)
    }

    /// `x += gate * ff(norm(x))` over runs of at most [`FF_ROWS`].
    pub(crate) fn qi_ff(&self, (s_up, s_down): (&Lin, &Lin), x: &CuBuf, (d, hidden): (usize, usize), runs: &[(usize, usize, usize)], modulation: &CuBuf) -> Result<()> {
        let (up, down) = (self.wan_weights(s_up)?, self.wan_weights(s_down)?);
        for &(first, count, row) in runs {
            for from in (0..count).step_by(FF_ROWS) {
                let n = FF_ROWS.min(count - from);
                let part = [(first + from, n, row)];
                let at = ((first + from) * d * 4) as u64;
                // the run is normed in place of its own rows
                let normed = self.alloc((n * d).div_ceil(2))?;
                let table = |p: usize| ((row * 6 + p) * d * 4) as u64;
                self.k("dit_norm_adaln_h", &[(x, at), (modulation, table(4)), (modulation, table(3)), (&normed, 0)], &[d as u32, n as u32, EPS.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
                let half = normed;
                let probe = FF_TRACED.swap(false, std::sync::atomic::Ordering::Relaxed);
                let y = if s_up.lora.is_empty() && hidden % 8 == 0 && crate::conv::split_parts(n, hidden, d) == 1 {
                    // the up product's sums are f32 and the GELU is applied to them before they are narrowed to the f16 the down product reads
                    let wide = self.alloc((n * hidden).div_ceil(2))?;
                    self.profile.span(self.gpu, &format!("gemm_gelu {n}x{d}x{hidden}"), || crate::conv::matmul_half_act16_summed(self.gpu, &half, &up, &wide, Some(&s_up.bias), n, hidden, d, CNN_GELU_TANH, true))?;
                    drop(half);
                    self.qi_half_mm(&wide, n, s_down, &*down)?
                } else {
                    // an adapter on the up product adds to its sum before the GELU
                    let wide = self.qi_half_mm(&half, n, s_up, &*up)?;
                    drop(half);
                    self.wan_gelu(&wide, n * hidden)?;
                    let wide_half = self.wan_half(&wide, 0, n * hidden)?;
                    drop(wide);
                    self.qi_half_mm(&wide_half, n, s_down, &*down)?
                };
                self.k("dit_addcmul", &[(x, at), (&y, 0), (modulation, table(5))], &[d as u32, n as u32, (n * d) as u32], [blocks(n * d, 256), 1, 1], [256, 1, 1])?;
                if probe {
                    let v = self.download(&y, n * d)?;
                    let big = v.iter().cloned().fold(0f32, |a, x| if x.is_finite() { a.max(x.abs()) } else { a });
                    eprintln!("    feed-forward down: first non-finite at {:?}, largest {big:e}", v.iter().position(|x| !x.is_finite()));
                }
                let _ = part;
            }
        }
        Ok(())
    }

    fn qi_block_forward(&self, b: &Block, c: &Config, f: &Frame, img: &CuBuf, txt: &CuBuf, cond: &CuBuf, cond_rows: usize, cond_txt: &CuBuf) -> Result<()> {
        let d = c.dim;
        let (nt, ni) = (f.text, f.images);
        let rows = nt + ni;
        let img_mod = self.qi_mod_mm(cond, cond_rows, &b.img.modulation)?;
        let txt_mod = self.qi_mod_mm(cond_txt, 1, &b.txt.modulation)?;
        let txt_runs = [(0, nt, 0)];

        let img_n = self.qi_norm_h(img, d, &f.runs, &img_mod, 0)?;
        let txt_n = self.qi_norm_h(txt, d, &txt_runs, &txt_mod, 0)?;

        let keys = |label: &CuBuf| -> Result<CuBuf> { let _ = label; self.gpu.alloc_bytes((rows + 64) * d * 2) };
        let (kh, vh) = (keys(&img_n)?, keys(&txt_n)?);
        let put = |src: &CuBuf, to: &CuBuf, first: usize, count: usize| -> Result<()> {
            let t = count * d;
            self.k("copy_f32_half", &[(src, 0), (to, (first * d * 2) as u64)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])
        };
        let turn = |q: &CuBuf, w: &CuBuf, first: usize, count: usize| -> Result<()> {
            self.k("rmsnorm_m", &[(q, 0), (w, 0), (q, 0)], &[HEAD as u32, EPS.to_bits()], [(count * c.heads) as u32, 1, 1], [256, 1, 1])?;
            let (pairs, at) = (count * d / 2, (first * HEAD / 2 * 4) as u64);
            self.k("dit_rope_pairs", &[(q, 0), (&f.pe.0, at), (&f.pe.1, at)], &[c.heads as u32, HEAD as u32, count as u32], [blocks(pairs, 256), 1, 1], [256, 1, 1])
        };
        let mut queries = Vec::new();
        for (s, h, count, first) in [(&b.txt, &txt_n, nt, 0), (&b.img, &img_n, ni, nt)] {
            // split products: the normed rows of the streams' large rows give results beyond f16's range
            let hh = h;
            let q = self.qi_half_mm(&hh, count, &s.q, &*self.wan_weights(&s.q)?)?;
            let k = self.qi_half_mm(&hh, count, &s.k, &*self.wan_weights(&s.k)?)?;
            let v = self.qi_half_mm(&hh, count, &s.v, &*self.wan_weights(&s.v)?)?;
            turn(&q, &s.q_norm, first, count)?;
            turn(&k, &s.k_norm, first, count)?;
            put(&k, &kh, first, count)?;
            put(&v, &vh, first, count)?;
            queries.push((q, count, first));
        }
        drop((img_n, txt_n));
        let scale = (1.0 / (HEAD as f32).sqrt()).to_bits();
        let mut attended = Vec::new();
        for (q, count, _) in &queries {
            let out = self.alloc(count * d)?;
            let (grid, block) = mma_bidir_launch(c.heads as u32, *count as u32);
            self.k(&format!("attention_m_mma_bidir_{HEAD}"), &[(q, 0), (&kh, 0), (&vh, 0), (&out, 0)], &[HEAD as u32, d as u32, rows as u32, 1, scale, c.heads as u32, *count as u32], grid, block)?;
            attended.push(out);
        }
        drop((queries, kh, vh));
        let [out_txt, out_img] = <[CuBuf; 2]>::try_from(attended).map_err(|_| anyhow::anyhow!("two attention outputs"))?;
        self.qi_out_gate(img, &out_img, ni, &b.img.out, d, &f.runs, &img_mod)?;
        self.qi_out_gate(txt, &out_txt, nt, &b.txt.out, d, &txt_runs, &txt_mod)?;
        drop((out_img, out_txt));
        // OJAS_QWEN_IMAGE1_TRACE_BLOCK=n: the stages of block n of the first step
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let trace = std::env::var("OJAS_QWEN_IMAGE1_TRACE_BLOCK").ok().and_then(|v| v.parse::<usize>().ok()) == Some(call);
        FF_TRACED.store(trace, std::sync::atomic::Ordering::Relaxed);
        let show = |what: &str| -> Result<()> {
            if trace {
                let (hi, ht) = (self.download(img, ni * d)?, self.download(txt, nt * d)?);
                let stat = |v: &[f32]| (v.iter().filter(|x| !x.is_finite()).count(), v.iter().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs())), v.iter().position(|x| !x.is_finite()).map(|i| (i / d, i % d)));
                eprintln!("  {what}: picture {:?}, text {:?} (non-finite, largest); modulation {:?}", stat(&hi), stat(&ht), stat(&self.download(&img_mod, 6 * d)?));
            }
            Ok(())
        };
        show("after attention")?;
        self.qi_ff((&b.img.up, &b.img.down), img, (d, c.hidden), &f.runs, &img_mod)?;
        self.qi_ff((&b.txt.up, &b.txt.down), txt, (d, c.hidden), &txt_runs, &txt_mod)?;
        show("after feed-forward")
    }

    /// The velocity of the target latent at a noise level, `[channels][height][width]`.
    pub fn qwen_image_v1_step(&self, m: &QwenImage1, x: &Step) -> Result<Vec<f32>> {
        self.qwen_image_v1_step_controlled(m, x, &[])
    }

    /// [`Self::qwen_image_v1_step`] with ControlNets' outputs, each scaled by its strength, added to the target's rows after the main
    /// blocks they cover.
    pub fn qwen_image_v1_step_controlled(&self, m: &QwenImage1, x: &Step, controls: &[(&QwenImage1ControlOut, f32)]) -> Result<Vec<f32>> {
        let c = m.config;
        let d = c.dim;
        let (img, target, now) = self.qi_stack(m, x, None, controls, None)?;
        let (norm_out, proj_out) = (m.norm_out.as_ref().context("a ControlNet's file has no output layers")?, m.proj_out.as_ref().context("a ControlNet's file has no output layers")?);
        let emb = norm_out.apply(&now);
        let (scale, shift) = (self.f32(&emb[..d])?, self.f32(&emb[d..])?);
        let normed = self.alloc(target * d)?;
        self.k("dit_norm_adaln", &[(&img, 0), (&scale, 0), (&shift, 0), (&normed, 0)], &[d as u32, target as u32, EPS.to_bits()], [target as u32, 1, 1], [256, 1, 1])?;
        let out = self.qi_mm(&normed, target, proj_out)?;
        let out = self.download(&out, target * c.channels * 4)?;
        self.profile.report(self.gpu, "qwen-image step");
        Ok(host::unpatch(&out, c.channels, x.target.height, x.target.width))
    }

    /// A ControlNet's outputs for a step: `hint` is a latent `[channels][height][width]` of the target's size, `x` the target with no
    /// references.
    pub fn qwen_image_v1_control_outputs(&self, ctl: &QwenImage1Control, x: &Step, hint: &[f32]) -> Result<QwenImage1ControlOut> {
        ensure!(x.references.is_empty(), "a Qwen-Image ControlNet takes the target alone");
        ensure!(hint.len() == x.target.latent.len(), "a hint of {} values for a latent of {}", hint.len(), x.target.latent.len());
        let mut taps = Vec::new();
        let (_, target, _) = self.qi_stack(&ctl.net, x, Some((&ctl.embed, hint)), &[], Some(&mut taps))?;
        let outs = taps.iter().zip(&ctl.outs).map(|(t, l)| self.qi_mm(t, target, l)).collect::<Result<Vec<_>>>()?;
        self.sync()?;
        Ok(QwenImage1ControlOut { outs, repeat: host::MAIN_LAYERS.div_ceil(ctl.outs.len().max(1)) })
    }

    /// The streams' first rows and the blocks: the picture rows after the last block, how many of them are the target's, and the
    /// noise level's conditioning. With `hint` the hint's embedding joins the picture's (a ControlNet); `taps` takes a copy of the
    /// target's rows after each block.
    fn qi_stack(&self, m: &QwenImage1, x: &Step, hint: Option<(&Lin, &[f32])>, controls: &[(&QwenImage1ControlOut, f32)], mut taps: Option<&mut Vec<CuBuf>>) -> Result<(CuBuf, usize, Vec<f32>)> {
        let c = m.config;
        host::check(&c, x)?;
        let d = c.dim;
        let words = x.context.len() / c.text;
        let pictures: Vec<_> = [&x.target].into_iter().chain(x.references).collect();
        let sides: Vec<_> = pictures.iter().map(|p| (p.height, p.width, p.at)).collect();
        let seq = Sequence::new(words, &sides);
        let (cos, sin) = seq.rope();
        let ni = seq.rows - words;

        // the streams' first rows
        let ctx = self.f32(x.context)?;
        let normed = self.alloc(words * c.text)?;
        self.k("rmsnorm_m", &[(&ctx, 0), (&m.txt_norm, 0), (&normed, 0)], &[c.text as u32, EPS.to_bits()], [words as u32, 1, 1], [256, 1, 1])?;
        let txt = self.qi_mm(&normed, words, &m.txt_in)?;
        drop((ctx, normed));
        let mut tokens = Vec::with_capacity(ni * c.channels * 4);
        for p in &pictures {
            tokens.extend(host::patches(p.latent, c.channels, p.height, p.width));
        }
        let img = self.qi_mm(&self.f32(&tokens)?, ni, &m.img_in)?;
        if let Some((embed, hint)) = hint {
            let add = self.qi_mm(&self.f32(&host::patches(hint, c.channels, x.target.height, x.target.width))?, ni, embed)?;
            let ones = self.f32(&vec![1.0; d])?;
            self.k("dit_addcmul", &[(&img, 0), (&add, 0), (&ones, 0)], &[d as u32, ni as u32, (ni * d) as u32], [blocks(ni * d, 256), 1, 1], [256, 1, 1])?;
        }

        // the noise level's conditioning, and level zero's for references that count as clean
        let level = |sigma: f32| -> Vec<f32> {
            let mut t = m.time[0].apply(&timestep_embedding(sigma * 1000.0, TIME));
            silu(&mut t);
            let mut t = m.time[1].apply(&t);
            silu(&mut t);
            t
        };
        let now = level(x.sigma);
        let zero = x.zero_references && !x.references.is_empty();
        let both = if zero { [now.clone(), level(0.0)].concat() } else { now.clone() };
        let cond_rows = if zero { 2 } else { 1 };
        let cond = self.wan_half(&self.f32(&both)?, 0, both.len())?;
        let cond_txt = self.wan_half(&self.f32(&now)?, 0, d)?;

        let target = seq.pictures[0];
        let mut runs = vec![(0, target, 0)];
        if ni > target {
            runs.push((target, ni - target, usize::from(zero)));
        }
        let frame = Frame { text: words, runs, images: ni, pe: (self.f32(&cos)?, self.f32(&sin)?) };
        // OJAS_QWEN_IMAGE1_TRACE=1: after every block, the count of non-finite values and the largest one of each stream
        let trace = std::env::var("OJAS_QWEN_IMAGE1_TRACE").is_ok_and(|v| v == "1");
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            self.qi_block_forward(b, &c, &frame, &img, &txt, &cond, cond_rows, &cond_txt)?;
            for (out, strength) in controls {
                if let Some(add) = out.outs.get(i / out.repeat) {
                    let scale = self.f32(&vec![*strength; d])?;
                    self.k("dit_addcmul", &[(&img, 0), (add, 0), (&scale, 0)], &[d as u32, target as u32, (target * d) as u32], [blocks(target * d, 256), 1, 1], [256, 1, 1])?;
                }
            }
            if let Some(t) = taps.as_deref_mut() {
                let copy = self.alloc(target * d)?;
                self.mmdit_copy((&img, 0, d), (&copy, 0, d), d, target)?;
                t.push(copy);
            }
            if trace {
                let (hi, ht) = (self.download(&img, frame.images * d)?, self.download(&txt, frame.text * d)?);
                let stat = |v: &[f32]| (v.iter().filter(|x| !x.is_finite()).count(), v.iter().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs())));
                eprintln!("block {i}: picture rows {:?}, text rows {:?} (non-finite, largest)", stat(&hi), stat(&ht));
            }
        }

        Ok((img, target, now))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::qwen_image_v1::Picture;
    use ojas_formats::safetensors::SafeTensors;

    /// The device pass against the reference pipeline's on the tiny model (`OJAS_QWEN_IMAGE1_REF`, written by
    /// `tools/qwen_image/reference.py`):
    /// `cargo test -p ojas-cuda --release -- --ignored qwen_image_v1_step --nocapture`
    #[test]
    #[ignore]
    fn qwen_image_v1_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_QWEN_IMAGE1_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let model = ltx.load_qwen_image_v1(&format!("{dir}/weights.safetensors")).unwrap();
        let st = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in ["t2i", "edit", "zero"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let picture = |n: &str| {
                let s = st.shape(&format!("{case}.{n}")).unwrap();
                (get(n), s[1], s[2])
            };
            let (x, h, w) = picture("x");
            let refs: Vec<_> = (0..).map(|i| format!("ref{i}")).take_while(|n| st.shape(&format!("{case}.{n}")).is_ok()).map(|n| picture(&n)).collect();
            let references: Vec<Picture> = refs.iter().enumerate().map(|(i, (l, h, w))| Picture { latent: l, height: *h, width: *w, at: [i as i32 + 1, 0, 0] }).collect();
            let context = get("context");
            let step = Step { target: Picture { latent: &x, height: h, width: w, at: [0; 3] }, sigma: get("sigma")[0], context: &context, references: &references, zero_references: case == "zero" };
            let ours = ltx.qwen_image_v1_step(&model, &step).unwrap();
            let error = ojas_diffusion::rel_l2(&ours, &get("out"));
            eprintln!("{case}: rel-L2 {error:.5} against the reference pipeline");
            assert!(error < 2e-2, "{case}: {error}");
        }
    }

    /// ControlNet outputs and the model with them against the reference pipeline's (`OJAS_QWEN_CONTROL_REF`, written by
    /// `tools/qwen_image/reference_control.py`):
    /// `cargo test -p ojas-cuda --release -- --ignored qwen_image_v1_control --nocapture`
    #[test]
    #[ignore]
    fn qwen_image_v1_control_matches_comfyui() {
        let Ok(dir) = std::env::var("OJAS_QWEN_CONTROL_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let model = ltx.load_qwen_image_v1(&format!("{dir}/weights.safetensors")).unwrap();
        let info = ojas_diffusion::control::ControlInfo::read(&format!("{dir}/control.safetensors")).unwrap();
        let control = ltx.load_qwen_image_v1_control_with(&info).unwrap();
        let st = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in 0..2 {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let s = st.shape(&format!("{case}.x")).unwrap().to_vec();
            let (x, context, hint) = (get("x"), get("context"), get("hint"));
            let step = Step { target: Picture { latent: &x, height: s[1], width: s[2], at: [0; 3] }, sigma: get("sigma")[0], context: &context, references: &[], zero_references: false };
            let out = ltx.qwen_image_v1_control_outputs(&control, &step, &hint).unwrap();
            let first = ltx.download(&out.outs[0], get("in.0").len()).unwrap();
            let e_out = ojas_diffusion::rel_l2(&first, &get("in.0"));
            let ours = ltx.qwen_image_v1_step_controlled(&model, &step, &[(&out, 0.7)]).unwrap();
            let e = ojas_diffusion::rel_l2(&ours, &get("out"));
            eprintln!("case {case}: control output {e_out:.2e}, model with control {e:.2e}");
            assert!(e_out < 2e-2 && e < 2e-2, "case {case}: {e_out} {e}");
        }
    }

    /// Seconds a step of the real model at 1024x1024 (`OJAS_QWEN_IMAGE1_FILE`), on noise.
    /// `cargo test -p ojas-cuda --release -- --ignored qwen_image_v1_speed --nocapture`
    #[test]
    #[ignore]
    fn qwen_image_v1_speed() {
        let Ok(file) = std::env::var("OJAS_QWEN_IMAGE1_FILE") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let t = std::time::Instant::now();
        let model = ltx.load_qwen_image_v1(&file).unwrap();
        eprintln!("loaded in {:.1?}", t.elapsed());
        let c = model.config();
        let noise = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 12.9898).sin()).collect() };
        let (latent, context) = (noise(c.channels * 128 * 128), noise(256 * c.text));
        let step = Step { target: Picture { latent: &latent, height: 128, width: 128, at: [0; 3] }, sigma: 0.75, context: &context, references: &[], zero_references: false };
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let out = ltx.qwen_image_v1_step(&model, &step).unwrap();
            assert!(out.iter().all(|v| v.is_finite()));
            eprintln!("step {:.3} s", t.elapsed().as_secs_f64());
        }
    }

    /// A product whose results are beyond f16's range stays finite, with half sums and with f32 sums.
    #[test]
    #[ignore]
    fn products_beyond_half_range() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let gpu = ltx.gpu;
        let (m, n, k) = (8usize, 32usize, 64usize);
        let h = |v: f32| half::f16::from_f32(v).to_le_bytes();
        let x = gpu.upload_bytes(&(0..m * k).flat_map(|_| h(1.0)).collect::<Vec<u8>>()).unwrap();
        let w = gpu.upload_bytes(&(0..n * k).flat_map(|_| h(2000.0)).collect::<Vec<u8>>()).unwrap();
        for exact in [false, true] {
            let y = gpu.alloc_bytes(m * n * 4).unwrap();
            crate::conv::matmul_half_summed(gpu, &x, &w, &y, None, m, n, k, exact).unwrap();
            let v = ltx.download(&y, m * n).unwrap();
            eprintln!("exact {exact}: first {} last {} (want {})", v[0], v[m * n - 1], 2000.0 * k as f32);
        }
    }

    /// A product cut along k (the text stream's) and the fp8 gemv give what the plain product gives; sums past f16's range stay.
    /// `cargo test -p ojas-cuda --release --lib -- --ignored split_and_gemv_match --nocapture`
    #[test]
    #[ignore]
    fn split_and_gemv_match() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let g = ltx.gpu;
        let mut seed = 12345u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5 };
        let h = |v: f32| half::f16::from_f32(v).to_le_bytes();
        for (m, n, k, parts) in [(256usize, 384usize, 3072usize, 3usize), (200, 256, 12288, 6), (256, 512, 3072, 2)] {
            // x up to 3000 and w up to 30: sums beyond 65504
            let xs: Vec<f32> = (0..m * k).map(|_| next() * 6000.0).collect();
            let ws: Vec<f32> = (0..n * k).map(|_| next() * 60.0).collect();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();
            let up = |v: &[f32]| g.upload_bytes(&v.iter().flat_map(|&a| h(a)).collect::<Vec<u8>>()).unwrap();
            let (x, w, b) = (up(&xs), up(&ws), ltx.f32(&bias).unwrap());
            let plain = ltx.alloc(m * n).unwrap();
            crate::conv::matmul_half_summed(g, &x, &w, &plain, Some(&b), m, n, k, true).unwrap();
            let out = ltx.alloc(parts * m * n).unwrap();
            crate::conv::matmul_half_split(g, &x, &w, &out, Some(&b), m, n, k, parts).unwrap();
            let y = ltx.alloc(m * n).unwrap();
            ltx.k("qi_add_parts", &[(&y, 0), (&out, 0)], &[(m * n) as u32, parts as u32], [blocks(m * n, 256), 1, 1], [256, 1, 1]).unwrap();
            let (a, c) = (ltx.download(&plain, m * n).unwrap(), ltx.download(&y, m * n).unwrap());
            let e = ojas_diffusion::rel_l2(&c, &a);
            let big = a.iter().cloned().fold(0f32, |p, v| p.max(v.abs()));
            eprintln!("split {parts} of {m}x{k}x{n}: rel-L2 {e:e} against the plain product, largest {big:e}");
            assert!(big > 65504.0 && e < 1e-4 && c.iter().all(|v| v.is_finite()));
        }
        // fp8 gemv against widening first
        let (k, n, rows) = (3072usize, 256usize, 2usize);
        let bytes: Vec<u8> = (0..n * k).map(|_| (next() * 255.0 + 127.0) as u8 & 0x7f | ((next() > 0.0) as u8) << 7).map(|b| if b & 0x78 == 0x78 { b & 0x87 } else { b }).collect();
        let w8 = g.upload_bytes(&bytes).unwrap();
        let scale = 0.5f32;
        let xs: Vec<f32> = (0..rows * k).map(|_| next() * 4.0).collect();
        let bias: Vec<f32> = (0..n).map(|_| next()).collect();
        let x = g.upload_bytes(&xs.iter().flat_map(|&a| h(a)).collect::<Vec<u8>>()).unwrap();
        let lin = Lin { w: Weight::E4m3 { bytes: w8, scale }, bias: ltx.f32(&bias).unwrap(), n, k, narrow: k, exact: true, lora: vec![] };
        let fast = ltx.qi_mod_mm(&x, rows, &lin).unwrap();
        let wide = ltx.wan_weights(&lin).unwrap();
        let slow = ltx.qi_half_mm(&x, rows, &lin, &*wide).unwrap();
        let (a, c) = (ltx.download(&slow, rows * n).unwrap(), ltx.download(&fast, rows * n).unwrap());
        let e = ojas_diffusion::rel_l2(&c, &a);
        eprintln!("fp8 gemv: rel-L2 {e:e} against the widened product");
        assert!(e < 1e-4);
    }

    /// The exact product over odd shapes against the host's.
    /// `cargo test -p ojas-cuda --release --lib -- --ignored exact_product_shapes --nocapture`
    #[test]
    #[ignore]
    fn exact_product_shapes() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let g = ltx.gpu;
        let mut seed = 99u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5 };
        let h = |v: f32| half::f16::from_f32(v).to_le_bytes();
        for m in [1usize, 5, 200, 256, 300] {
            for n in [4usize, 12, 36, 64, 132, 260] {
                for k in [32usize, 64, 96, 3072] {
                    for with_bias in [false, true] {
                        let xs: Vec<f32> = (0..m * k).map(|_| half::f16::from_f32(next()).to_f32()).collect();
                        let ws: Vec<f32> = (0..n * k).map(|_| half::f16::from_f32(next()).to_f32()).collect();
                        let bias: Vec<f32> = (0..n).map(|_| next()).collect();
                        let up = |v: &[f32]| g.upload_bytes(&v.iter().flat_map(|&a| h(a)).collect::<Vec<u8>>()).unwrap();
                        let (x, w, b) = (up(&xs), up(&ws), ltx.f32(&bias).unwrap());
                        let y = ltx.alloc(m * n).unwrap();
                        crate::conv::matmul_half_summed(g, &x, &w, &y, with_bias.then_some(&b), m, n, k, true).unwrap();
                        let got = ltx.download(&y, m * n).unwrap();
                        let mut want = vec![0f32; m * n];
                        for r in 0..m { for c in 0..n {
                            let mut a = if with_bias { bias[c] as f64 } else { 0.0 };
                            for t in 0..k { a += xs[r * k + t] as f64 * ws[c * k + t] as f64; }
                            want[r * n + c] = a as f32;
                        } }
                        let e = ojas_diffusion::rel_l2(&got, &want);
                        assert!(e < 1e-5 && got.iter().all(|v| v.is_finite()), "m {m} n {n} k {k} bias {with_bias}: rel-L2 {e}");
                    }
                }
            }
        }
        eprintln!("all shapes agree");
    }

    /// A released file's pass against the reference pipeline's dump (`tools/qwen_image/real.py`): `OJAS_QWEN_IMAGE1_FILE` and
    /// `OJAS_QWEN_IMAGE1_DUMP` (the directory). `OJAS_QWEN_IMAGE1_EXACT=1` keeps every product's sums in f32.
    /// `cargo test -p ojas-cuda --release -- --ignored qwen_image_v1_real --nocapture`
    #[test]
    #[ignore]
    fn qwen_image_v1_real() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_QWEN_IMAGE1_FILE"), std::env::var("OJAS_QWEN_IMAGE1_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let t = std::time::Instant::now();
        let model = ltx.load_qwen_image_v1(&file).unwrap();
        eprintln!("loaded in {:.1?}", t.elapsed());
        let st = SafeTensors::open(&format!("{dir}/qwen_image_dump.safetensors")).unwrap();
        let get = |n: &str| st.f32(&format!("0.{n}")).unwrap();
        let s = st.shape("0.latent").unwrap().to_vec();
        let (x, context) = (get("latent"), get("context"));
        let refs: Vec<_> = (0..).map(|i| format!("ref{i}")).take_while(|n| st.shape(&format!("0.{n}")).is_ok()).map(|n| get(&n)).collect();
        let references: Vec<Picture> = refs.iter().enumerate().map(|(i, l)| Picture { latent: l, height: s[1], width: s[2], at: [i as i32 + 1, 0, 0] }).collect();
        let step = Step { target: Picture { latent: &x, height: s[1], width: s[2], at: [0; 3] }, sigma: get("sigma")[0], context: &context, references: &references, zero_references: false };
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let out = ltx.qwen_image_v1_step(&model, &step).unwrap();
            let e = ojas_diffusion::rel_l2(&out, &get("out"));
            eprintln!("step {:.3} s, rel-L2 {e:.4} against the reference pipeline", t.elapsed().as_secs_f64());
        }
    }
}
