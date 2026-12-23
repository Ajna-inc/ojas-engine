//! The Wan 2.x video transformers on CUDA: self-attention over the whole clip, cross-attention
//! over the caption and a feed-forward, each block's norms modulated by the noise level. It
//! shares the norms and attention kernels of the LTX path. `ojas_diffusion::wan` holds the
//! host side and the CPU reference.
//!
//! Weights stay as the file has them, F16 or `F8_E4M3`. An fp8 weight is widened to f16
//! times its scale just before the product that reads it (the cards this runs on have no fp8
//! tensor cores), so an expert takes its file's size on the device.
//!
//! The 14B text-to-video model is two such experts, one for high noise and one for low, and
//! a 24 GB card holds one: [`WanSlot`] drops the one before loading the other.

use anyhow::{ensure, Context, Result};
use ojas_core::KernelRuntime;
use ojas_diffusion::wan::{self as host, WanConfig, EPS, HEAD, PATCH};
use ojas_formats::safetensors::SafeIndex;

use crate::kernels::attn_bidir::mma_bidir_launch;
use crate::adapt::{Adapted, Beside, Part};
use crate::ltx::LtxGpu;
use crate::qwen35::blocks;
use crate::{CuBuf, CudaGpu};

const ACT_GELU_TANH: u32 = 1;
/// Tokens the feed-forward takes at a time: its hidden rows are the step's largest buffer.
const FFN_ROWS: usize = 8192;

enum Weight {
    F16(CuBuf),
    E4m3 { bytes: CuBuf, scale: f32 },
}

/// A `[n][k]` matmul and its bias.
struct Lin {
    w: Weight,
    bias: CuBuf,
    n: usize,
    k: usize,
    /// The file's width; the rest of `k` is zeros.
    narrow: usize,
    /// Adapters whose products are added to this one's.
    lora: Vec<Beside>,
}

/// A weight as the f16 the product reads.
enum Half<'a> {
    Held(&'a CuBuf),
    Made(CuBuf),
}

impl std::ops::Deref for Half<'_> {
    type Target = CuBuf;
    fn deref(&self) -> &CuBuf {
        match self {
            Half::Held(b) => b,
            Half::Made(b) => b,
        }
    }
}

struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: CuBuf,
    k_norm: CuBuf,
}

struct Block {
    own: Attn,
    text: Attn,
    up: Lin,
    down: Lin,
    /// The norm before cross-attention: its weight less one, and its bias.
    norm3: (CuBuf, CuBuf),
    modulation: Vec<f32>,
}

/// One transformer on the device.
pub struct Wan {
    pub config: WanConfig,
    /// Tokens the feed-forward takes at a time.
    pub ffn_rows: usize,
    patch: Lin,
    text: [Lin; 2],
    time: [Lin; 2],
    projection: Lin,
    blocks: Vec<Block>,
    head: Lin,
    head_modulation: Vec<f32>,
}

/// What every block of one step reads.
struct Step {
    rows: usize,
    /// Noise levels, and the tokens under each.
    levels: usize,
    per_level: usize,
    pe: (CuBuf, CuBuf),
    /// The embedded caption, f16.
    context: CuBuf,
    words: usize,
    /// The time projection, `[levels][6 * dim]`.
    given: Vec<f32>,
    ones: CuBuf,
}

/// The expert on the device, if any: at most one, so that a pair whose files together exceed
/// the card's memory can take turns. Loading one costs reading and uploading its file.
#[derive(Default)]
pub struct WanSlot {
    held: Option<(String, Wan)>,
}

impl WanSlot {
    /// The model of the file at `path`, dropping any other first.
    pub fn get(&mut self, gpu: &LtxGpu, path: &str) -> Result<&Wan> {
        if self.held.as_ref().is_none_or(|(held, _)| held != path) {
            self.release(gpu)?;
            self.held = Some((path.to_string(), gpu.load_wan(path)?));
        }
        Ok(&self.held.as_ref().expect("just loaded").1)
    }

    /// Free the held model's device memory.
    pub fn release(&mut self, gpu: &LtxGpu) -> Result<()> {
        if self.held.is_some() {
            gpu.sync()?;
            self.held = None;
            gpu.sync()?;
        }
        Ok(())
    }
}

impl Adapted for Lin {
    fn slots(&mut self) -> &mut Vec<Beside> {
        &mut self.lora
    }
    fn size(&self) -> (usize, usize, usize) {
        (self.n, self.narrow, self.k)
    }
}

impl Wan {
    /// Every matrix by its weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        let mut out: Vec<Part> = Vec::new();
        out.push(Part::new("patch_embedding", &mut self.patch));
        for (i, l) in [0, 2].into_iter().zip(&mut self.text) {
            out.push(Part::new(format!("text_embedding.{i}"), l));
        }
        for (i, l) in [0, 2].into_iter().zip(&mut self.time) {
            out.push(Part::new(format!("time_embedding.{i}"), l));
        }
        out.push(Part::new("time_projection.1", &mut self.projection));
        for (i, b) in self.blocks.iter_mut().enumerate() {
            for (name, a) in [("self_attn", &mut b.own), ("cross_attn", &mut b.text)] {
                for (part, l) in [("q", &mut a.q), ("k", &mut a.k), ("v", &mut a.v), ("o", &mut a.o)] {
                    out.push(Part::new(format!("blocks.{i}.{name}.{part}"), l));
                }
            }
            out.push(Part::new(format!("blocks.{i}.ffn.0"), &mut b.up));
            out.push(Part::new(format!("blocks.{i}.ffn.2"), &mut b.down));
        }
        out.push(Part::new("head.head", &mut self.head));
        out
    }
}

impl<'a> LtxGpu<'a> {
    /// [`LtxGpu::new`] with the Wan kernels compiled as well.
    pub fn for_wan(gpu: &'a mut CudaGpu) -> Result<Self> {
        gpu.ensure_family("wan").context("compiling CUDA family wan")?;
        LtxGpu::new(gpu)
    }

    /// The `[n][k]` weight `<prefix>.weight` with its bias. `row` pads the weight's rows with
    /// zeros to that width.
    fn wan_lin(&self, ix: &SafeIndex, prefix: &str, row: Option<usize>) -> Result<Lin> {
        let name = format!("{prefix}.weight");
        let shape = ix.shape(&name)?.to_vec();
        ensure!(shape.len() >= 2, "{name} is {shape:?}");
        let (n, narrow): (usize, usize) = (shape[0], shape[1..].iter().product());
        let k = row.unwrap_or(narrow);
        ensure!(n % 4 == 0 && k % 32 == 0 && k >= narrow, "{name} is {n}x{k}");
        let widen = |bytes: Vec<u8>, size: usize| -> Vec<u8> {
            if k == narrow {
                return bytes;
            }
            let mut out = vec![0; n * k * size];
            for (to, from) in out.chunks_exact_mut(k * size).zip(bytes.chunks_exact(narrow * size)) {
                to[..from.len()].copy_from_slice(from);
            }
            out
        };
        let w = match ix.dtype(&name)? {
            "F8_E4M3" => Weight::E4m3 { bytes: self.gpu.upload_bytes(&widen(ix.read_raw(&name)?, 1))?, scale: host::weight_scale(ix, prefix)? },
            "F16" => Weight::F16(self.gpu.upload_bytes(&widen(ix.read_raw(&name)?, 2))?),
            _ => {
                let bytes = ix.read_f32(&name)?.into_iter().flat_map(|v| half::f16::from_f32(v).to_le_bytes()).collect();
                Weight::F16(self.gpu.upload_bytes(&widen(bytes, 2))?)
            }
        };
        let bias = ix.read_f32(&format!("{prefix}.bias"))?;
        ensure!(bias.len() == n, "{prefix}.bias holds {} values for {n} rows", bias.len());
        Ok(Lin { w, bias: self.f32(&bias)?, n, k, narrow, lora: vec![] })
    }

    fn wan_attn(&self, ix: &SafeIndex, p: &str) -> Result<Attn> {
        let norm = |n: &str| -> Result<CuBuf> { self.f32(&ix.read_f32(&format!("{p}.{n}.weight"))?) };
        Ok(Attn {
            q: self.wan_lin(ix, &format!("{p}.q"), None)?,
            k: self.wan_lin(ix, &format!("{p}.k"), None)?,
            v: self.wan_lin(ix, &format!("{p}.v"), None)?,
            o: self.wan_lin(ix, &format!("{p}.o"), None)?,
            q_norm: norm("norm_q")?,
            k_norm: norm("norm_k")?,
        })
    }

    fn wan_block(&self, ix: &SafeIndex, i: usize) -> Result<Block> {
        let p = format!("blocks.{i}");
        let mut weight = ix.read_f32(&format!("{p}.norm3.weight"))?;
        weight.iter_mut().for_each(|w| *w -= 1.0);
        Ok(Block {
            own: self.wan_attn(ix, &format!("{p}.self_attn"))?,
            text: self.wan_attn(ix, &format!("{p}.cross_attn"))?,
            up: self.wan_lin(ix, &format!("{p}.ffn.0"), None)?,
            down: self.wan_lin(ix, &format!("{p}.ffn.2"), None)?,
            norm3: (self.f32(&weight)?, self.f32(&ix.read_f32(&format!("{p}.norm3.bias"))?)?),
            modulation: ix.read_f32(&format!("{p}.modulation"))?,
        })
    }

    /// A transformer from its safetensors file.
    pub fn load_wan(&self, path: &str) -> Result<Wan> {
        let ix = SafeIndex::open_file(path)?;
        let config = WanConfig::read(&ix)?;
        let lin = |p: &str| self.wan_lin(&ix, p, None);
        let patch_row = (config.in_dim * PATCH * PATCH).next_multiple_of(32);
        let model = Wan {
            ffn_rows: FFN_ROWS,
            patch: self.wan_lin(&ix, "patch_embedding", Some(patch_row))?,
            text: [lin("text_embedding.0")?, lin("text_embedding.2")?],
            time: [lin("time_embedding.0")?, lin("time_embedding.2")?],
            projection: lin("time_projection.1")?,
            blocks: (0..config.layers).map(|i| self.wan_block(&ix, i).with_context(|| format!("loading blocks.{i}"))).collect::<Result<_>>()?,
            head: lin("head.head")?,
            head_modulation: ix.read_f32("head.modulation")?,
            config,
        };
        self.sync()?;
        Ok(model)
    }

    fn wan_weights<'w>(&self, l: &'w Lin) -> Result<Half<'w>> {
        Ok(match &l.w {
            Weight::F16(w) => Half::Held(w),
            Weight::E4m3 { bytes, scale } => {
                let total = l.n * l.k;
                let out = self.alloc(total / 2)?;
                self.k("wan_unpack_e4m3", &[(bytes, 0), (&out, 0)], &[scale.to_bits(), total as u32], [blocks(total / 4, 256), 1, 1], [256, 1, 1])?;
                Half::Made(out)
            }
        })
    }

    /// `len` f32 values from byte `at` as f16.
    fn wan_half(&self, x: &CuBuf, at: u64, len: usize) -> Result<CuBuf> {
        let out = self.alloc(len.div_ceil(2))?;
        self.k("copy_f32_half", &[(x, at), (&out, 0)], &[len as u32], [blocks(len, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// `y[rows, n] = x . Wᵀ + bias`, `x` f16, `w` the weight from [`Self::wan_weights`].
    fn wan_product(&self, x: &CuBuf, rows: usize, l: &Lin, w: &CuBuf) -> Result<CuBuf> {
        let y = self.alloc(rows * l.n)?;
        crate::conv::matmul_half(self.gpu, x, w, &y, Some(&l.bias), rows, l.n, l.k)?;
        self.lora_add_half(&l.lora, x, (&y, l.n), l.k, rows)?;
        Ok(y)
    }

    fn wan_mm(&self, x: &CuBuf, rows: usize, l: &Lin) -> Result<CuBuf> {
        self.wan_product(x, rows, l, &*self.wan_weights(l)?)
    }

    fn wan_gelu(&self, x: &CuBuf, len: usize) -> Result<()> {
        self.k("act_m", &[(x, 0), (x, 0)], &[len as u32, ACT_GELU_TANH], [blocks(len, 256), 1, 1], [256, 1, 1])
    }

    /// Layer norm of the rows from byte `x.1` of `x.0`, then `* (1 + scale) + shift` with the
    /// tables from byte `table_at`, a row of them for every `per_row` rows of `x`.
    #[allow(clippy::too_many_arguments)]
    fn wan_norm(&self, x: (&CuBuf, u64), scale: &CuBuf, shift: &CuBuf, table_at: u64, rows: usize, per_row: usize, dim: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * dim)?;
        self.k("dit_norm_adaln", &[x, (scale, table_at), (shift, table_at), (&out, 0)], &[dim as u32, per_row as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    /// `x += y * gate`, rows and tables as in [`Self::wan_norm`].
    #[allow(clippy::too_many_arguments)]
    fn wan_add(&self, x: (&CuBuf, u64), y: &CuBuf, gate: &CuBuf, table_at: u64, rows: usize, per_row: usize, dim: usize) -> Result<()> {
        let total = rows * dim;
        self.k("dit_addcmul", &[x, (y, 0), (gate, table_at)], &[dim as u32, per_row as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// Attention of the rows `x` over the rows of `context`, both f16 and `dim` wide; with no
    /// context, over `x` itself under the rotary tables. Each projection is made, normed and
    /// narrowed before the next, so no more than one is held in f32 beside the queries.
    fn wan_attention(&self, a: &Attn, x: CuBuf, rows: usize, context: Option<(&CuBuf, usize)>, pe: Option<&(CuBuf, CuBuf)>, heads: usize) -> Result<CuBuf> {
        let dim = heads * HEAD;
        let (source, keys) = context.unwrap_or((&x, rows));
        let normed = |y: &CuBuf, w: &CuBuf, count: usize| -> Result<()> {
            self.k("rmsnorm_m", &[(y, 0), (w, 0), (y, 0)], &[dim as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
            if let Some((cos, sin)) = pe {
                let pairs = count * dim / 2;
                self.k("dit_rope_pairs", &[(y, 0), (cos, 0), (sin, 0)], &[heads as u32, HEAD as u32, count as u32], [blocks(pairs, 256), 1, 1], [256, 1, 1])?;
            }
            Ok(())
        };
        // K and V as f16, with the slack the tiled attention kernels read into
        let held = |src: &CuBuf| -> Result<CuBuf> {
            let t = keys * dim;
            let dst = self.gpu.alloc_bytes((keys + 64) * dim * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let v = held(&self.wan_mm(source, keys, &a.v)?)?;
        let k = {
            let k = self.wan_mm(source, keys, &a.k)?;
            normed(&k, &a.k_norm, keys)?;
            held(&k)?
        };
        let q = self.wan_mm(&x, rows, &a.q)?;
        normed(&q, &a.q_norm, rows)?;
        drop(x);
        let attended = self.alloc(rows * dim)?;
        let (grid, block) = mma_bidir_launch(heads as u32, rows as u32);
        let scale = 1.0 / (HEAD as f32).sqrt();
        self.k(&format!("attention_m_mma_bidir_{HEAD}"), &[(&q, 0), (&k, 0), (&v, 0), (&attended, 0)], &[HEAD as u32, dim as u32, keys as u32, 1, scale.to_bits(), heads as u32, rows as u32], grid, block)?;
        drop((q, k, v));
        let narrow = self.wan_half(&attended, 0, rows * dim)?;
        drop(attended);
        self.wan_mm(&narrow, rows, &a.o)
    }

    /// One block, updating `x` (`[rows, dim]`) in place.
    fn wan_forward(&self, c: &WanConfig, b: &Block, x: &CuBuf, s: &Step, ffn_rows: usize) -> Result<()> {
        let (dim, rows) = (c.dim, s.rows);
        let [shift, scale, gate, ff_shift, ff_scale, ff_gate] = host::tables::<6>(&b.modulation, &s.given, dim, false);
        let (shift, scale, gate) = (self.f32(&shift)?, self.f32(&scale)?, self.f32(&gate)?);

        let h = self.wan_norm((x, 0), &scale, &shift, 0, rows, s.per_level, dim)?;
        let narrow = self.wan_half(&h, 0, rows * dim)?;
        drop(h);
        let y = self.wan_attention(&b.own, narrow, rows, None, Some(&s.pe), c.heads)?;
        self.wan_add((x, 0), &y, &gate, 0, rows, s.per_level, dim)?;
        drop(y);

        // the norm's weight and bias are one row for every token
        let h = self.wan_norm((x, 0), &b.norm3.0, &b.norm3.1, 0, rows, rows, dim)?;
        let narrow = self.wan_half(&h, 0, rows * dim)?;
        drop(h);
        let y = self.wan_attention(&b.text, narrow, rows, Some((&s.context, s.words)), None, c.heads)?;
        self.wan_add((x, 0), &y, &s.ones, 0, rows, rows, dim)?;
        drop(y);

        let (ff_shift, ff_scale, ff_gate) = (self.f32(&ff_shift)?, self.f32(&ff_scale)?, self.f32(&ff_gate)?);
        let (up, down) = (self.wan_weights(&b.up)?, self.wan_weights(&b.down)?);
        // a chunk under several noise levels is whole levels, so that the tables line up
        let step = if s.levels == 1 { ffn_rows.max(1) } else { (ffn_rows / s.per_level).max(1) * s.per_level };
        for first in (0..rows).step_by(step) {
            let count = step.min(rows - first);
            let level = if s.levels == 1 { 0 } else { first / s.per_level };
            let per_row = if s.levels == 1 { count } else { s.per_level };
            let (at, table_at) = ((first * dim * 4) as u64, (level * dim * 4) as u64);
            let h = self.wan_norm((x, at), &ff_scale, &ff_shift, table_at, count, per_row, dim)?;
            let narrow = self.wan_half(&h, 0, count * dim)?;
            drop(h);
            let wide = self.wan_product(&narrow, count, &b.up, &up)?;
            self.wan_gelu(&wide, count * c.ffn)?;
            let narrow = self.wan_half(&wide, 0, count * c.ffn)?;
            drop(wide);
            let y = self.wan_product(&narrow, count, &b.down, &down)?;
            self.wan_add((x, at), &y, &ff_gate, table_at, count, per_row, dim)?;
        }
        Ok(())
    }

    /// The velocity of `latent` (`[in_dim][frames][height][width]`, sides even) at noise level
    /// `sigmas` in `[0, 1]` (one for all, or one a latent frame, as a clip that starts from a
    /// picture has it), for a caption's hidden states `[tokens][text_dim]`. The result is
    /// `[out_dim][frames][height][width]`.
    #[allow(clippy::too_many_arguments)]
    pub fn wan_step(&self, m: &Wan, latent: &[f32], frames: usize, height: usize, width: usize, sigmas: &[f32], caption: &[f32]) -> Result<Vec<f32>> {
        let c = &m.config;
        host::check(c, latent, frames, height, width, sigmas, caption)?;
        let dim = c.dim;
        let (gh, gw) = (height / PATCH, width / PATCH);
        let rows = frames * gh * gw;
        let levels = sigmas.len();

        let upload_half = |v: &[f32]| -> Result<CuBuf> { self.wan_half(&self.f32(v)?, 0, v.len()) };
        let silu = |mut v: Vec<f32>| -> Vec<f32> {
            v.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
            v
        };
        let row = m.patch.k;
        let x = self.wan_mm(&upload_half(&host::patchify(latent, c.in_dim, frames, height, width, row))?, rows, &m.patch)?;

        let words = caption.len() / c.text_dim;
        let hidden = self.wan_mm(&upload_half(caption)?, words, &m.text[0])?;
        self.wan_gelu(&hidden, words * m.text[0].n)?;
        let context = self.wan_mm(&self.wan_half(&hidden, 0, words * m.text[0].n)?, words, &m.text[1])?;
        let context = self.wan_half(&context, 0, words * dim)?;

        let inputs = upload_half(&host::time_inputs(sigmas, c.freq_dim))?;
        let h = silu(self.download(&self.wan_mm(&inputs, levels, &m.time[0])?, levels * dim)?);
        let embedded = self.download(&self.wan_mm(&upload_half(&h)?, levels, &m.time[1])?, levels * dim)?;
        let projected = self.wan_mm(&upload_half(&silu(embedded.clone()))?, levels, &m.projection)?;

        let (cos, sin) = host::rope(frames, gh, gw);
        let s = Step {
            rows,
            levels,
            per_level: rows / levels,
            pe: (self.f32(&cos)?, self.f32(&sin)?),
            context,
            words,
            given: self.download(&projected, levels * 6 * dim)?,
            ones: self.f32(&vec![1.0; dim])?,
        };
        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            self.wan_forward(c, b, &x, &s, m.ffn_rows)?;
        }

        let [shift, scale] = host::tables::<2>(&m.head_modulation, &embedded, dim, true);
        let h = self.wan_norm((&x, 0), &self.f32(&scale)?, &self.f32(&shift)?, 0, rows, s.per_level, dim)?;
        let out = self.wan_mm(&self.wan_half(&h, 0, rows * dim)?, rows, &m.head)?;
        let out = self.download(&out, rows * m.head.n)?;
        Ok(host::unpatchify(&out, c.out_dim, frames, height, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length");
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = b.iter().map(|y| y * y).sum();
        (num / den).sqrt()
    }

    /// The kernels through NVRTC alone, which needs no device: `OJAS_NVRTC=1` with
    /// `CUDA_PATH` set.
    #[test]
    fn kernels_compile() {
        if std::env::var_os("OJAS_NVRTC").is_none() {
            return;
        }
        let include = format!("{}/include", std::env::var("CUDA_PATH").expect("CUDA_PATH"));
        for family in ["wan", "dit", "ops", "bert", "vision", "attn_bidir"] {
            let source = crate::kernels::family_source(family).expect("a family");
            let binary = crate::compile_cubin(source, "sm_86", std::slice::from_ref(&include)).unwrap();
            assert!(!binary.is_empty());
        }
    }

    /// Every fp8 byte on the device against the host's reading of it.
    /// `cargo test -p ojas-cuda --release -- --ignored wan_unpack`
    #[test]
    #[ignore = "needs a CUDA device"]
    fn wan_unpack_matches_the_host() {
        let mut gpu = CudaGpu::new(0).unwrap();
        let g = LtxGpu::for_wan(&mut gpu).unwrap();
        let bytes: Vec<u8> = (0..=255).collect();
        for scale in [1.0f32, 0.000_310_238_6] {
            let l = Lin { w: Weight::E4m3 { bytes: g.gpu.upload_bytes(&bytes).unwrap(), scale }, bias: g.f32(&[0.0]).unwrap(), n: 4, k: 64, narrow: 64, lora: vec![] };
            let half = g.wan_weights(&l).unwrap();
            let mut got = [0u8; 512];
            g.gpu.read_bytes(&half, 0, &mut got).unwrap();
            for (&b, h) in bytes.iter().zip(got.chunks_exact(2)) {
                let want = half::f16::from_f32(host::e4m3(b) * scale);
                let got = half::f16::from_le_bytes([h[0], h[1]]);
                assert!(want.is_nan() && got.is_nan() || want == got, "byte {b}: {got} for {want}");
            }
        }
    }

    /// Small models on the GPU against the CPU reference and the reference implementation's outputs. Make them
    /// with `scripts/wan_reference.py <the reference implementation> <dir>`, then
    /// `OJAS_WAN_TINY=<dir> cargo test -p ojas-cuda --release -- --ignored wan_tiny --nocapture`
    #[test]
    #[ignore = "needs a CUDA device"]
    fn wan_tiny_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_WAN_TINY") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let g = LtxGpu::for_wan(&mut gpu).unwrap();
        for tag in ["f16", "fp8"] {
            let path = format!("{dir}/wan_{tag}.safetensors");
            let mut model = g.load_wan(&path).unwrap();
            let cpu = host::Reference::open(&path).unwrap();
            let r = SafeTensors::open(&format!("{dir}/wan_{tag}.ref.safetensors")).unwrap();
            let f = |n: &str| r.f32(n).unwrap();
            let shape = r.shape("latent").unwrap().to_vec();
            let (frames, height, width) = (shape[1], shape[2], shape[3]);
            let (latent, sigmas, caption, want) = (f("latent"), f("sigmas"), f("caption"), f("out"));
            let host_out = cpu.forward(&latent, frames, height, width, &sigmas, &caption).unwrap();
            // the whole feed-forward at once, and in runs that split the clip
            for ffn_rows in [FFN_ROWS, 32] {
                model.ffn_rows = ffn_rows;
                let out = g.wan_step(&model, &latent, frames, height, width, &sigmas, &caption).unwrap();
                let (a, b) = (rel_l2(&out, &host_out), rel_l2(&out, &want));
                eprintln!("{tag}, feed-forward by {ffn_rows}: rel-L2 {a:.5} against the CPU, {b:.5} against the reference implementation");
                assert!(a < 0.02 && b < 0.02, "{a}, {b}");
            }
        }
    }

    /// The released transformer against the reference implementation in float32 on the same file: `OJAS_WAN` is
    /// the file, `OJAS_WAN_REF` what `tools/wan/dump_step.py ... step` wrote.
    #[test]
    #[ignore = "needs a CUDA device, the released model and the dump of tools/wan/dump_step.py"]
    fn released_wan_matches_reference() {
        let (Ok(path), Ok(reference)) = (std::env::var("OJAS_WAN"), std::env::var("OJAS_WAN_REF")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let g = LtxGpu::for_wan(&mut gpu).unwrap();
        let model = g.load_wan(&path).unwrap();
        let r = SafeTensors::open(&reference).unwrap();
        let caption = r.f32("caption").unwrap();
        let mut wrong = Vec::new();
        let cases = (0..).take_while(|i| r.shape(&format!("latent{i}")).is_ok()).count();
        assert!(cases > 0, "no cases in {reference}");
        for i in 0..cases {
            let shape = r.shape(&format!("latent{i}")).unwrap().to_vec();
            let (latent, sigmas, want) = (r.f32(&format!("latent{i}")).unwrap(), r.f32(&format!("sigmas{i}")).unwrap(), r.f32(&format!("out{i}")).unwrap());
            let out = g.wan_step(&model, &latent, shape[1], shape[2], shape[3], &sigmas, &caption).unwrap();
            let err = rel_l2(&out, &want);
            eprintln!("case {i} {shape:?} at {sigmas:?}: rel-L2 {err:.2e}");
            // not `err >= 0.01`: NaN has to fail
            if !(err < 0.01) {
                wrong.push(format!("case {i}: {err}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// Seconds a step of a real model: `OJAS_WAN` is the transformer, `OJAS_WAN_SIZE` the
    /// latent as `frames,height,width` (31,44,80 is 1280x704x121 for the 5B model).
    /// `OJAS_WAN=<file> cargo test -p ojas-cuda --release -- --ignored wan_step_time --nocapture`
    #[test]
    #[ignore = "needs a CUDA device and a model"]
    fn wan_step_time() {
        let Ok(path) = std::env::var("OJAS_WAN") else { return };
        let size: Vec<usize> = std::env::var("OJAS_WAN_SIZE").unwrap_or_else(|_| "13,44,80".into()).split(',').map(|v| v.parse().unwrap()).collect();
        let (frames, height, width) = (size[0], size[1], size[2]);
        let mut gpu = CudaGpu::new(0).unwrap();
        let g = LtxGpu::for_wan(&mut gpu).unwrap();
        let t = std::time::Instant::now();
        let model = g.load_wan(&path).unwrap();
        eprintln!("loaded {} blocks in {:.1?}", model.config.layers, t.elapsed());
        let c = &model.config;
        let latent: Vec<f32> = (0..c.in_dim * frames * height * width).map(|i| (i as f32 * 0.7).sin()).collect();
        let caption: Vec<f32> = (0..512 * c.text_dim).map(|i| (i as f32 * 0.3).cos() * 0.2).collect();
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let out = g.wan_step(&model, &latent, frames, height, width, &[0.9], &caption).unwrap();
            let (free, total) = g.gpu.mem_info().unwrap();
            eprintln!("step {:.2?}; {:.1} GB of {:.1} in use after it", t.elapsed(), (total - free) as f64 / 1e9, total as f64 / 1e9);
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}
