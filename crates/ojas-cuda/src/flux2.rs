//! The FLUX.2 transformer (klein) on CUDA: double blocks that keep the caption and the
//! picture apart and attend over both, then single blocks over the two joined. BF16 weights
//! are held in f16. `ojas_diffusion::flux2` is the CPU reference, operation for operation.

use std::cell::RefCell;

use anyhow::{ensure, Context, Result};
use ojas_diffusion::flux2::{self as host, Config, NORM_EPS, QK_EPS, TIME};
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::mmdit::{grid_positions, Reference};
use ojas_formats::gguf::Gguf;

use crate::adapt::Part;
use crate::ltx::{int8_at_load, int8_target, Dense, GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::{CuBuf, Recorded};

/// One stream of a double block.
struct Stream {
    qkv: GpuLin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    proj: GpuLin,
    up: GpuLin,
    down: GpuLin,
}

struct Single {
    linear1: GpuLin,
    linear2: GpuLin,
    q_norm: CuBuf,
    k_norm: CuBuf,
}

pub struct Flux2 {
    pub config: Config,
    img_in: Dense,
    txt_in: GpuLin,
    time: [GpuLin; 2],
    /// FLUX.2 dev's guidance embedding.
    guidance: Option<[GpuLin; 2]>,
    double_mod: [GpuLin; 2],
    single_mod: GpuLin,
    /// `[picture, caption]` of each double block.
    double: Vec<[Stream; 2]>,
    single: Vec<Single>,
    final_mod: GpuLin,
    final_linear: Dense,
    /// The step recorded for the sizes the last steps had; see [`StepGraph`].
    graph: RefCell<Option<StepGraph>>,
    /// The blocks that are not on the device (`double` and `single` hold the first of each only): kept as int8 rows in host memory,
    /// made from the file when a step first needs them, and uploaded for each step. `None` when every block is resident.
    spill: Option<RefCell<Spill>>,
}

/// An int8 matrix in host memory, as `LtxGpu::lin` makes it for the device.
struct HostLin {
    codes: Vec<u8>,
    scale: Vec<f32>,
    bias: Option<Vec<f32>>,
    n: usize,
    k: usize,
}

struct HostStream {
    qkv: HostLin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    proj: HostLin,
    up: HostLin,
    down: HostLin,
}

struct HostSingle {
    linear1: HostLin,
    linear2: HostLin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// Where the blocks beyond the resident ones come from, and what was made of them.
struct Spill {
    file: Gguf,
    double: Vec<Option<[HostStream; 2]>>,
    single: Vec<Option<HostSingle>>,
}

/// How much of the transformer's blocks stay on the device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Keep {
    /// All of them.
    All,
    /// As many blocks, doubles first, as their int8 weights fill this many bytes; the rest are streamed from the file through host
    /// memory for every step. The weights are quantised to int8 as they are read, so `int8_at_load` must be on.
    Bytes(u64),
}

/// The int8 bytes of a double block and of a single block.
pub fn block_bytes(c: &Config) -> (u64, u64) {
    let (d, m) = (c.hidden as u64, c.mlp as u64);
    (2 * (4 * d * d + 3 * d * m), d * (3 * d + 2 * m) + (d + m) * d)
}

/// A step's launches recorded once and replayed: what changes from step to step (the noise
/// level, the picture's tokens, the caption's rows) is written into buffers the recording reads,
/// so a replay is one launch where the step was some hundreds. The first step of a size runs
/// as it always does, the second is recorded and replayed, the rest are replayed. The matrices
/// are the recording's: whatever changes them (adapters) drops it.
struct StepGraph {
    /// What the recording depends on besides the buffers: the places of the rows.
    positions: Vec<[u32; 4]>,
    words: usize,
    /// Whether the reference pictures are modulated as at noise level zero.
    zero: bool,
    /// The rows of the caption, the noise level embedded (and at zero), the tokens, the
    /// rotary tables and the output of the step.
    text: CuBuf,
    emb: CuBuf,
    emb0: CuBuf,
    tokens: CuBuf,
    pe: (CuBuf, CuBuf),
    out: CuBuf,
    /// A step of this size has run as it always does, so the kernels are compiled.
    seen: bool,
    tokens_len: usize,
    recorded: Option<Recorded>,
}

impl StepGraph {
    fn tokens_len(&self) -> usize {
        self.tokens_len
    }
}

/// Steps replayed from a recording unless `OJAS_DIT_GRAPH=0`; the recording cannot time the
/// kernels one by one, so `OJAS_CUDA_PROFILE` turns it off.
fn graphs_on() -> bool {
    std::env::var("OJAS_DIT_GRAPH").map_or(true, |v| v != "0") && std::env::var_os("OJAS_CUDA_PROFILE").is_none()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// What a step's launches depend on besides the buffers they read.
struct Shape {
    words: usize,
    target: usize,
    beside: usize,
    /// Reference pictures are modulated as at noise level zero.
    zero: bool,
}

impl Flux2 {
    /// Whether an adapter is beside any of the matrices. Its products take scratch space and
    /// launches of their own: a step with adapters runs as it always does.
    fn adapted(&self) -> bool {
        let lins = [&self.txt_in, &self.time[0], &self.time[1], &self.double_mod[0], &self.double_mod[1], &self.single_mod, &self.final_mod];
        lins.iter().any(|l| !l.lora.is_empty())
            || !self.img_in.lora.is_empty()
            || !self.final_linear.lora.is_empty()
            || self.double.iter().flatten().any(|b| [&b.qkv, &b.proj, &b.up, &b.down].iter().any(|l| !l.lora.is_empty()))
            || self.single.iter().any(|b| !b.linear1.lora.is_empty() || !b.linear2.lora.is_empty())
    }

    /// Every matrix by its weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<Part<'_>> {
        // the matrices are about to change: a recording of the step is of the old ones
        self.graph.get_mut().take();
        let mut out: Vec<Part> = Vec::new();
        out.push(Part::new("img_in", &mut self.img_in));
        out.push(Part::new("txt_in", &mut self.txt_in));
        for (name, l) in ["time_in.in_layer", "time_in.out_layer"].into_iter().zip(&mut self.time) {
            out.push(Part::new(name, l));
        }
        for (name, l) in ["double_stream_modulation_img.lin", "double_stream_modulation_txt.lin"].into_iter().zip(&mut self.double_mod) {
            out.push(Part::new(name, l));
        }
        if let Some(guidance) = &mut self.guidance {
            for (name, l) in ["guidance_in.in_layer", "guidance_in.out_layer"].into_iter().zip(guidance) {
                out.push(Part::new(name, l));
            }
        }
        out.push(Part::new("single_stream_modulation.lin", &mut self.single_mod));
        for (i, pair) in self.double.iter_mut().enumerate() {
            for (s, b) in ["img", "txt"].into_iter().zip(pair) {
                for (part, l) in [("attn.qkv", &mut b.qkv), ("attn.proj", &mut b.proj), ("mlp.0", &mut b.up), ("mlp.2", &mut b.down)] {
                    out.push(Part::new(format!("double_blocks.{i}.{s}_{part}"), l));
                }
            }
        }
        for (i, b) in self.single.iter_mut().enumerate() {
            out.push(Part::new(format!("single_blocks.{i}.linear1"), &mut b.linear1));
            out.push(Part::new(format!("single_blocks.{i}.linear2"), &mut b.linear2));
        }
        out.push(Part::new("final_layer.adaLN_modulation.1", &mut self.final_mod));
        out.push(Part::new("final_layer.linear", &mut self.final_linear));
        out
    }
}

/// A caption ready for the blocks: it does not depend on the noise level.
pub struct Flux2Text {
    rows: CuBuf,
    words: usize,
}

/// Consecutive rows and the modulation they take: reference pictures may have that of a clean
/// picture while the rest has the noise level's.
type Runs<'a> = &'a [(usize, &'a CuBuf)];

impl LtxGpu<'_> {
    /// Everything the model needs, from its safetensors file opened with
    /// `model.diffusion_model.` stripped.
    pub fn load_flux2(&self, g: &mut Gguf) -> Result<Flux2> {
        self.load_flux2_keeping(g, "", "", Keep::All)
    }

    /// [`Self::load_flux2`] with only the blocks that fit `keep` on the device; `path` and `strip` open the file again for the rest
    /// (they are as `Gguf::open_safetensors` takes them).
    pub fn load_flux2_keeping(&self, g: &mut Gguf, path: &str, strip: &str, keep: Keep) -> Result<Flux2> {
        let c = Config::from_weights(g)?;
        let (double_bytes, single_bytes) = block_bytes(&c);
        let (resident_double, resident_single) = match keep {
            Keep::All => (c.double, c.single),
            Keep::Bytes(budget) => {
                ensure!(int8_at_load(), "streaming the blocks needs int8 at load (the weights are quantised as they are read)");
                let doubles = ((budget / double_bytes) as usize).min(c.double);
                let left = budget.saturating_sub(doubles as u64 * double_bytes);
                (doubles, if doubles == c.double { ((left / single_bytes) as usize).min(c.single) } else { 0 })
            }
        };
        let spilled = resident_double < c.double || resident_single < c.single;
        ensure!(c.head == 64 || c.head == 128, "no attention kernel for heads of {}", c.head);
        let norm = |g: &mut Gguf, n: String| -> Result<CuBuf> { self.f32(&g.read_f32(&n)?) };
        let stream = |g: &mut Gguf, i: usize, s: &str| -> Result<Stream> {
            let p = format!("double_blocks.{i}.{s}");
            Ok(Stream {
                qkv: self.lin(g, &format!("{p}_attn.qkv"))?,
                q_norm: norm(g, format!("{p}_attn.norm.query_norm.scale"))?,
                k_norm: norm(g, format!("{p}_attn.norm.key_norm.scale"))?,
                proj: self.lin(g, &format!("{p}_attn.proj"))?,
                up: self.lin(g, &format!("{p}_mlp.0"))?,
                down: self.lin(g, &format!("{p}_mlp.2"))?,
            })
        };
        let double = (0..resident_double)
            .map(|i| Ok([stream(g, i, "img")?, stream(g, i, "txt")?]))
            .enumerate()
            .map(|(i, b): (usize, Result<_>)| b.with_context(|| format!("loading double block {i}")))
            .collect::<Result<_>>()?;
        let single = (0..resident_single)
            .map(|i| {
                let p = format!("single_blocks.{i}");
                Ok(Single {
                    linear1: self.lin(g, &format!("{p}.linear1"))?,
                    linear2: self.lin(g, &format!("{p}.linear2"))?,
                    q_norm: norm(g, format!("{p}.norm.query_norm.scale"))?,
                    k_norm: norm(g, format!("{p}.norm.key_norm.scale"))?,
                })
            })
            .collect::<Result<_>>()?;
        let model = Flux2 {
            img_in: self.mmdit_dense(g, "img_in")?,
            txt_in: self.lin(g, "txt_in")?,
            time: [self.lin(g, "time_in.in_layer")?, self.lin(g, "time_in.out_layer")?],
            guidance: if g.tensors.contains_key("guidance_in.in_layer.weight") { Some([self.lin(g, "guidance_in.in_layer")?, self.lin(g, "guidance_in.out_layer")?]) } else { None },
            double_mod: [self.lin(g, "double_stream_modulation_img.lin")?, self.lin(g, "double_stream_modulation_txt.lin")?],
            single_mod: self.lin(g, "single_stream_modulation.lin")?,
            double,
            single,
            final_mod: self.lin(g, "final_layer.adaLN_modulation.1")?,
            final_linear: self.mmdit_dense(g, "final_layer.linear")?,
            graph: RefCell::new(None),
            spill: if spilled {
                Some(RefCell::new(Spill {
                    file: Gguf::open_safetensors(path, strip)?,
                    double: (0..c.double - resident_double).map(|_| None).collect(),
                    single: (0..c.single - resident_single).map(|_| None).collect(),
                }))
            } else {
                None
            },
            config: c,
        };
        self.sync()?;
        Ok(model)
    }

    /// A matrix of the file quantised to int8 as `lin` does it, kept in host memory.
    fn host_lin(g: &mut Gguf, prefix: &str) -> Result<HostLin> {
        let name = format!("{prefix}.weight");
        let t = g.tensors.get(&name).with_context(|| format!("no tensor {name}"))?;
        let (ty, dims) = (t.ggml_type, t.dims.clone());
        ensure!(int8_target(ty, &dims), "{name}: a matrix of this type or shape cannot be streamed as int8");
        let (k, n) = (dims[0] as usize, dims[1] as usize);
        let (codes, scale) = ojas_diffusion::convrot::quantise_matrix(&g.read_f32(&name)?, n, k);
        let bname = format!("{prefix}.bias");
        let bias = if g.tensors.contains_key(&bname) { Some(g.read_f32(&bname)?) } else { None };
        Ok(HostLin { codes, scale, bias, n, k })
    }

    fn device_lin(&self, h: &HostLin) -> Result<GpuLin> {
        let w = Lin { w: Repr::S8 { w: self.gpu.upload_bytes(&h.codes)?, scale: self.f32(&h.scale)? }, n: h.n, k: h.k };
        Ok(GpuLin { w, bias: h.bias.as_ref().map(|b| self.f32(b)).transpose()?, lora: vec![] })
    }

    fn device_stream(&self, h: &HostStream) -> Result<Stream> {
        Ok(Stream {
            qkv: self.device_lin(&h.qkv)?,
            q_norm: self.f32(&h.q_norm)?,
            k_norm: self.f32(&h.k_norm)?,
            proj: self.device_lin(&h.proj)?,
            up: self.device_lin(&h.up)?,
            down: self.device_lin(&h.down)?,
        })
    }

    /// Double block `i` of a model whose later blocks are streamed: from host memory, made from the file the first time.
    fn streamed_double(&self, f: &Flux2, i: usize) -> Result<[Stream; 2]> {
        let mut spill = f.spill.as_ref().context("a block that is not on the device, and no file to read it from")?.borrow_mut();
        let at = i - f.double.len();
        if spill.double[at].is_none() {
            let stream = |g: &mut Gguf, s: &str| -> Result<HostStream> {
                let p = format!("double_blocks.{i}.{s}");
                Ok(HostStream {
                    qkv: Self::host_lin(g, &format!("{p}_attn.qkv"))?,
                    q_norm: g.read_f32(&format!("{p}_attn.norm.query_norm.scale"))?,
                    k_norm: g.read_f32(&format!("{p}_attn.norm.key_norm.scale"))?,
                    proj: Self::host_lin(g, &format!("{p}_attn.proj"))?,
                    up: Self::host_lin(g, &format!("{p}_mlp.0"))?,
                    down: Self::host_lin(g, &format!("{p}_mlp.2"))?,
                })
            };
            let made = [stream(&mut spill.file, "img")?, stream(&mut spill.file, "txt")?];
            spill.double[at] = Some(made);
        }
        let [a, b] = spill.double[at].as_ref().expect("just made");
        Ok([self.device_stream(a)?, self.device_stream(b)?])
    }

    fn streamed_single(&self, f: &Flux2, i: usize) -> Result<Single> {
        let mut spill = f.spill.as_ref().context("a block that is not on the device, and no file to read it from")?.borrow_mut();
        let at = i - f.single.len();
        if spill.single[at].is_none() {
            let p = format!("single_blocks.{i}");
            let g = &mut spill.file;
            let made = HostSingle {
                linear1: Self::host_lin(g, &format!("{p}.linear1"))?,
                linear2: Self::host_lin(g, &format!("{p}.linear2"))?,
                q_norm: g.read_f32(&format!("{p}.norm.query_norm.scale"))?,
                k_norm: g.read_f32(&format!("{p}.norm.key_norm.scale"))?,
            };
            spill.single[at] = Some(made);
        }
        let h = spill.single[at].as_ref().expect("just made");
        Ok(Single { linear1: self.device_lin(&h.linear1)?, linear2: self.device_lin(&h.linear2)?, q_norm: self.f32(&h.q_norm)?, k_norm: self.f32(&h.k_norm)? })
    }

    /// The caption's rows from the text encoder's states `[tokens][context]`, to be kept for
    /// every step of a picture.
    pub fn flux2_text(&self, f: &Flux2, context: &[f32]) -> Result<Flux2Text> {
        let k = f.config.context;
        ensure!(!context.is_empty() && context.len() % k == 0, "the caption is not {k} wide");
        let words = context.len() / k;
        let rows = self.mmdit_mm((&self.f32(context)?, 0), &f.txt_in, words)?;
        Ok(Flux2Text { rows, words })
    }

    /// `layernorm(x) * (1 + scale) + shift` for rows of width `d` from `at` values into `x`;
    /// `shift` and `scale` say which parts of the modulation those are.
    fn flux2_norm(&self, x: &CuBuf, at: usize, runs: Runs, [shift, scale]: [usize; 2], d: usize) -> Result<CuBuf> {
        let out = self.alloc(runs.iter().map(|(n, _)| n).sum::<usize>() * d)?;
        let mut first = 0;
        for &(rows, m) in runs {
            let part = |i: usize| (m, (i * d * 4) as u64);
            let (from, to) = (((at + first * d) * 4) as u64, (first * d * 4) as u64);
            self.k("dit_norm_adaln", &[(x, from), part(scale), part(shift), (&out, to)], &[d as u32, rows as u32, NORM_EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
            first += rows;
        }
        Ok(out)
    }

    /// `x += y * gate`, the gate being part `gate` of each run's modulation.
    fn flux2_gated(&self, x: &CuBuf, y: &CuBuf, runs: Runs, gate: usize, d: usize) -> Result<()> {
        let mut first = 0;
        for &(rows, m) in runs {
            let (at, total) = ((first * d * 4) as u64, rows * d);
            self.k("dit_addcmul", &[(x, at), (y, at), (m, (gate * d * 4) as u64)], &[d as u32, rows as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            first += rows;
        }
        Ok(())
    }

    /// One double block on the caption and the picture in place. The modulations are shift,
    /// scale and gate, twice over.
    fn flux2_double(&self, c: &Config, block: &[Stream; 2], (img, img_runs): (&CuBuf, Runs), (txt, txt_runs): (&CuBuf, Runs), pe: &(CuBuf, CuBuf)) -> Result<()> {
        let count = |runs: Runs| runs.iter().map(|(n, _)| n).sum::<usize>();
        let (images, words) = (count(img_runs), count(txt_runs));
        let (d, m, rows) = (c.hidden, c.mlp, words + images);
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        // caption rows go first in the joint attention
        let streams = [(txt, &block[1], txt_runs, 0, words), (img, &block[0], img_runs, words, images)];
        for &(x, s, runs, first, n) in &streams {
            let h = self.flux2_norm(x, 0, runs, [0, 1], d)?;
            let qkv = self.mmdit_mm((&h, 0), &s.qkv, n)?;
            for (i, to) in [&q, &k, &v].into_iter().enumerate() {
                self.mmdit_copy((&qkv, i * d, 3 * d), (to, first * d, d), d, n)?;
            }
            self.mmdit_rms(&q, first * d, &s.q_norm, &q, n * c.heads, c.head, QK_EPS)?;
            self.mmdit_rms(&k, first * d, &s.k_norm, &k, n * c.heads, c.head, QK_EPS)?;
        }
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        for &(x, s, runs, first, n) in streams.iter().rev() {
            let o = self.mmdit_mm((&attended, (first * d * 4) as u64), &s.proj, n)?;
            self.flux2_gated(x, &o, runs, 2, d)?;
            let h = self.flux2_norm(x, 0, runs, [3, 4], d)?;
            let up = self.mmdit_mm((&h, 0), &s.up, n)?;
            let gated = self.alloc(n * m)?;
            self.mmdit_gate((&up, 0, 2 * m), (&gated, 0, m), m, n)?;
            let down = self.mmdit_mm((&gated, 0), &s.down, n)?;
            self.flux2_gated(x, &down, runs, 5, d)?;
        }
        Ok(())
    }

    /// One single block on the joined rows in place; the modulations are shift, scale, gate.
    fn flux2_single(&self, c: &Config, b: &Single, x: &CuBuf, runs: Runs, pe: &(CuBuf, CuBuf)) -> Result<()> {
        let (d, m, rows) = (c.hidden, c.mlp, runs.iter().map(|(n, _)| n).sum::<usize>());
        let width = 3 * d + 2 * m;
        let h = self.flux2_norm(x, 0, runs, [0, 1], d)?;
        let y = self.mmdit_mm((&h, 0), &b.linear1, rows)?;
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        for (i, to) in [&q, &k, &v].into_iter().enumerate() {
            self.mmdit_copy((&y, i * d, width), (to, 0, d), d, rows)?;
        }
        self.mmdit_rms(&q, 0, &b.q_norm, &q, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rms(&k, 0, &b.k_norm, &k, rows * c.heads, c.head, QK_EPS)?;
        self.mmdit_rope(&q, pe, c.heads, c.head, rows)?;
        self.mmdit_rope(&k, pe, c.heads, c.head, rows)?;
        let attended = self.mmdit_attention(&q, &k, &v, rows, c.heads, c.heads, c.head, None)?;
        // the attention and the gated feed-forward side by side into the second projection
        let joined = self.alloc(rows * (d + m))?;
        self.mmdit_copy((&attended, 0, d), (&joined, 0, d + m), d, rows)?;
        self.mmdit_gate((&y, 3 * d, width), (&joined, d, d + m), m, rows)?;
        let o = self.mmdit_mm((&joined, 0), &b.linear2, rows)?;
        self.flux2_gated(x, &o, runs, 2, d)
    }

    /// The velocity of `latent` (`[channels][height][width]`) at noise level `sigma`, for a
    /// caption from [`LtxGpu::flux2_text`].
    pub fn flux2_step(&self, f: &Flux2, latent: &[f32], height: usize, width: usize, sigma: f32, text: &Flux2Text) -> Result<Vec<f32>> {
        self.flux2_step_beside(f, latent, height, width, sigma, text, &[], false)
    }

    /// [`Self::flux2_step`] with reference pictures beside the one being made; with `clean`
    /// they are modulated as at noise level zero.
    #[allow(clippy::too_many_arguments)]
    pub fn flux2_step_beside(&self, f: &Flux2, latent: &[f32], height: usize, width: usize, sigma: f32, text: &Flux2Text, references: &[Reference], clean: bool) -> Result<Vec<f32>> {
        self.flux2_step_guided(f, latent, height, width, sigma, None, text, references, clean)
    }

    /// [`Self::flux2_step_beside`] with the guidance value of the distilled-guidance model
    /// (FLUX.2 dev), which is added to the noise level's embedding.
    #[allow(clippy::too_many_arguments)]
    pub fn flux2_step_guided(&self, f: &Flux2, latent: &[f32], height: usize, width: usize, sigma: f32, guidance: Option<f32>, text: &Flux2Text, references: &[Reference], clean: bool) -> Result<Vec<f32>> {
        let c = &f.config;
        for (len, h, w) in references.iter().map(|r| (r.latent.len(), r.height, r.width)).chain([(latent.len(), height, width)]) {
            ensure!(len == c.channels * h * w && len > 0, "a latent of {len} values is not {}x{h}x{w}", c.channels);
        }
        let (d, target, words) = (c.hidden, height * width, text.words);
        let beside: usize = references.iter().map(|r| r.height * r.width).sum();
        let shape = Shape { words, target, beside, zero: clean && beside > 0 };

        let mut tokens = host::tokens(latent, c.channels);
        let mut positions = [host::text_positions(words), host::picture_positions(height, width)].concat();
        for r in references {
            tokens.extend(host::tokens(r.latent, c.channels));
            positions.extend(grid_positions(r.height, r.width, r.at).map(|[i, y, x]| [i, y, x, 0]));
        }
        let emb = timestep_embedding(sigma * 1000.0, TIME);
        let emb0 = if shape.zero { timestep_embedding(0.0, TIME) } else { emb.clone() };
        let out_width = f.final_linear.n;

        // the guidance's embedding (FLUX.2 dev); such a step is not recorded
        let guide = match (&f.guidance, guidance) {
            (Some(_), Some(g)) => Some(self.f32(&timestep_embedding(g * 1000.0, TIME))?),
            _ => None,
        };
        if !graphs_on() || f.adapted() || f.spill.is_some() || guide.is_some() {
            let (emb, emb0, tokens) = (self.f32(&emb)?, self.f32(&emb0)?, self.f32(&tokens)?);
            let (cos, sin) = c.rope(&positions);
            let pe = (self.f32(&cos)?, self.f32(&sin)?);
            let out = self.alloc(target * out_width)?;
            self.flux2_body(f, &shape, &text.rows, (&emb, &emb0), guide.as_ref(), &tokens, &pe, &out, true)?;
            return Ok(host::latent(&self.download(&out, target * out_width)?, out_width));
        }

        let mut slot = f.graph.borrow_mut();
        let fits = |g: &StepGraph| g.words == words && g.zero == shape.zero && g.positions == positions && g.tokens_len() == tokens.len();
        if !slot.as_ref().is_some_and(fits) {
            let (cos, sin) = c.rope(&positions);
            *slot = Some(StepGraph {
                positions: positions.clone(),
                words,
                zero: shape.zero,
                text: self.alloc(words * d)?,
                emb: self.f32(&emb)?,
                emb0: self.f32(&emb0)?,
                tokens: self.f32(&tokens)?,
                pe: (self.f32(&cos)?, self.f32(&sin)?),
                out: self.alloc(target * out_width)?,
                seen: false,
                tokens_len: tokens.len(),
                recorded: None,
            });
        }
        let g = slot.as_mut().expect("just made");
        self.gpu.write_bytes(&mut g.emb, 0, &bytes(&emb))?;
        self.gpu.write_bytes(&mut g.emb0, 0, &bytes(&emb0))?;
        self.gpu.write_bytes(&mut g.tokens, 0, &bytes(&tokens))?;
        self.mmdit_copy((&text.rows, 0, d), (&g.text, 0, d), d, words)?;
        match &g.recorded {
            Some(r) => self.gpu.replay(r)?,
            None if g.seen => {
                let g = &*g;
                let made = self.gpu.capture(&mut |_| self.flux2_body(f, &shape, &g.text, (&g.emb, &g.emb0), None, &g.tokens, &g.pe, &g.out, false))?;
                let Some(r) = made else { anyhow::bail!("recording the step made no graph") };
                self.gpu.replay(&r)?;
                slot.as_mut().expect("there").recorded = Some(r);
            }
            None => {
                self.flux2_body(f, &shape, &g.text, (&g.emb, &g.emb0), None, &g.tokens, &g.pe, &g.out, true)?;
                g.seen = true;
            }
        }
        let g = slot.as_ref().expect("there");
        Ok(host::latent(&self.download(&g.out, target * out_width)?, out_width))
    }

    /// The step's launches from the caption's rows to `out` (`[target][out width]`), reading the
    /// noise level only through `emb` (and `emb0`, the zero's, for clean references), the
    /// picture only through `tokens`. Nothing in it waits for the device when `tick` is false,
    /// so it can be recorded.
    #[allow(clippy::too_many_arguments)]
    fn flux2_body(&self, f: &Flux2, s: &Shape, text: &CuBuf, (emb, emb0): (&CuBuf, &CuBuf), guide: Option<&CuBuf>, tokens: &CuBuf, pe: &(CuBuf, CuBuf), out: &CuBuf, tick: bool) -> Result<()> {
        let c = &f.config;
        let (d, target, words, beside) = (c.hidden, s.target, s.words, s.beside);
        let (images, rows) = (target + beside, words + target + beside);

        // silu of the embedded noise level, which every modulation is made from
        let silu = |v: CuBuf| -> Result<CuBuf> {
            self.k("dit_add_silu", &[(&v, 0), (&v, 0), (&v, 0)], &[0, d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
            Ok(v)
        };
        let condition = |embedded: &CuBuf| -> Result<CuBuf> {
            let h = silu(self.mmdit_mm((embedded, 0), &f.time[0], 1)?)?;
            let out = self.mmdit_mm((&h, 0), &f.time[1], 1)?;
            // the guidance's embedding goes in before the silu (never while a step is recorded)
            if let (Some([a, b]), Some(g)) = (&f.guidance, guide) {
                let h = silu(self.mmdit_mm((g, 0), a, 1)?)?;
                let y = self.mmdit_mm((&h, 0), b, 1)?;
                let sum = self.download(&out, d)?.iter().zip(self.download(&y, d)?).map(|(a, b)| a + b).collect::<Vec<f32>>();
                return silu(self.f32(&sum)?);
            }
            silu(out)
        };
        // the modulations stay on the device: every block reads parts of them
        let modulation = |condition: &CuBuf, l: &GpuLin| -> Result<CuBuf> { self.mmdit_mm((condition, 0), l, 1) };
        let now = condition(emb)?;
        let (img_mod, txt_mod) = (modulation(&now, &f.double_mod[0])?, modulation(&now, &f.double_mod[1])?);
        let single_mod = modulation(&now, &f.single_mod)?;
        let last = modulation(&now, &f.final_mod)?;
        let zero = if s.zero {
            let zero = condition(emb0)?;
            Some((modulation(&zero, &f.double_mod[0])?, modulation(&zero, &f.single_mod)?))
        } else {
            None
        };
        let (img_runs, single_runs) = match &zero {
            Some((img, single)) => (vec![(target, &img_mod), (beside, img)], vec![(words + target, &single_mod), (beside, single)]),
            None => (vec![(images, &img_mod)], vec![(rows, &single_mod)]),
        };

        let img = self.dense(tokens, &f.img_in, images)?;
        let txt = self.alloc(words * d)?;
        self.mmdit_copy((text, 0, d), (&txt, 0, d), d, words)?;

        let blocks = c.double + c.single;
        for i in 0..c.double {
            if tick {
                self.tick(i, blocks)?;
            }
            match f.double.get(i) {
                Some(block) => self.flux2_double(c, block, (&img, &img_runs), (&txt, &[(words, &txt_mod)]), pe)?,
                // the block is on the device for this one block only
                None => self.flux2_double(c, &self.streamed_double(f, i)?, (&img, &img_runs), (&txt, &[(words, &txt_mod)]), pe)?,
            }
        }
        let x = self.alloc(rows * d)?;
        self.mmdit_copy((&txt, 0, d), (&x, 0, d), d, words)?;
        self.mmdit_copy((&img, 0, d), (&x, words * d, d), d, images)?;
        for i in 0..c.single {
            if tick {
                self.tick(c.double + i, blocks)?;
            }
            match f.single.get(i) {
                Some(block) => self.flux2_single(c, block, &x, &single_runs, pe)?,
                None => self.flux2_single(c, &self.streamed_single(f, i)?, &x, &single_runs, pe)?,
            }
        }

        let normed = self.flux2_norm(&x, words * d, &[(target, &last)], [0, 1], d)?;
        let velocity = self.dense(&normed, &f.final_linear, target)?;
        let n = f.final_linear.n;
        self.mmdit_copy((&velocity, 0, n), (out, 0, n), n, target)
    }
}
