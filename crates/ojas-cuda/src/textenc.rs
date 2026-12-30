//! The picture and video models' text encoders on CUDA: Qwen3, the text path of Qwen3-VL,
//! and UMT5. `ojas_diffusion::textenc` turns a prompt into tokens and is the CPU
//! reference, operation for operation.
//!
//! The weight file stays mapped and a layer goes to the device straight from the mapping,
//! one at a time, so neither host memory nor device memory has to hold the encoder. An int8
//! matrix is multiplied as the file has it, its row scales applied in f32 to the sums: with
//! scales and scaled weights rounded to f16 (Q8_0 blocks), UMT5's error on a long prompt
//! passes 1e-2. Layers that fit a byte budget can instead be kept on the device between
//! prompts.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::textenc::weights::{Gemma, Kind, Weights};
use ojas_diffusion::textenc::cache::{Entry, Key, PromptCache};
use ojas_diffusion::textenc::{arrange, relative_bias, rotary, token_tags, vision25, Picture, Prompt, Target, EPS, MAX_TOKENS};
use ojas_tokenize::Unigram;

use crate::ltx::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::CuBuf;

/// `act_m`'s `gelu_pytorch_tanh`.
const GELU_TANH: u32 = 1;

struct Matrix {
    lin: GpuLin,
    /// its inputs are rotated to meet it
    rotated: bool,
}

struct Layer {
    before_attention: CuBuf,
    before_ff: CuBuf,
    /// Qwen's per-head norms of Q and K; Q's carries the `1 / sqrt(hd)` of the logits.
    head_norms: Option<(CuBuf, CuBuf)>,
    /// q, k, v, o, gate, up, down; a Qwen3.5 gated delta-rule layer has its own mixer in `linear` and
    /// gate, up, down only
    lin: Vec<Matrix>,
    /// Qwen3.5's gated delta-rule mixer, in place of the attention matrices.
    linear: Option<LinearMixer>,
    /// UMT5's relative position table, `[32][heads]`.
    bias: Option<Vec<f32>>,
    /// Gemma's norms after attention and after the feed-forward.
    after: Option<(CuBuf, CuBuf)>,
}

/// What a Qwen3.5 gated delta-rule layer holds besides its feed-forward.
struct LinearMixer {
    qkv: Matrix,
    z: Matrix,
    out: Matrix,
    /// the gate projections, `[value heads][d]`: too narrow for the GEMMs
    a: CuBuf,
    b: CuBuf,
    /// `-exp(A_log)` and the bias of the decay's softplus, `[value heads]`
    neg_exp_a: CuBuf,
    dt_bias: CuBuf,
    /// the depthwise convolution, `[channels][kernel]`
    conv: CuBuf,
    /// the gated norm of each head's row
    norm: CuBuf,
}

/// An encoder file, mapped.
pub struct TextEncoder {
    weights: Weights,
    file: memmap2::Mmap,
    /// The first layers, kept on the device.
    held: Vec<Layer>,
}

impl TextEncoder {
    pub fn open(path: &str) -> Result<TextEncoder> {
        TextEncoder::open_prefixed(path, "")
    }

    /// An encoder a checkpoint keeps under `prefix` (`text_encoders.t5xxl.transformer.`).
    pub fn open_prefixed(path: &str, prefix: &str) -> Result<TextEncoder> {
        let weights = Weights::open_prefixed(path, prefix)?;
        // SAFETY: a model file, read only, that nothing rewrites while it is in use
        let file = unsafe { memmap2::Mmap::map(&std::fs::File::open(path)?) }.with_context(|| format!("mapping {path}"))?;
        Ok(TextEncoder { weights, file, held: Vec::new() })
    }

    /// The shape of its stack.
    pub fn shape(&self) -> ojas_diffusion::textenc::weights::Shape {
        self.weights.shape
    }

    pub fn is_umt5(&self) -> bool {
        self.weights.umt5
    }

    pub fn is_gemma(&self) -> bool {
        self.weights.gemma.is_some()
    }

    /// Gemma's tokenizer, which the file carries.
    pub fn gemma_spiece(&self) -> Result<ojas_diffusion::textenc::gemma::GemmaTokenizer> {
        self.weights.gemma_spiece()
    }

    pub fn has_spiece(&self) -> bool {
        self.weights.has_spiece()
    }

    /// UMT5's tokenizer, which its file carries.
    pub fn spiece(&self) -> Result<Unigram> {
        self.weights.spiece()
    }

    /// Give back the device memory of the held layers.
    pub fn release(&mut self) {
        self.held.clear();
    }

    /// A tensor's bytes in the mapping.
    fn mapped(&self, name: &str) -> Result<&[u8]> {
        let (_, span) = self.weights.st.span(name)?;
        self.file.get(span).with_context(|| format!("{name} ends past the file"))
    }

    /// What the names of layer `i`'s tensors start with.
    fn layer_prefix(&self, i: usize) -> String {
        if self.weights.umt5 {
            format!("encoder.block.{i}.")
        } else {
            format!("{}layers.{i}.", self.weights.prefix)
        }
    }

    /// Tell the kernel that layer `i`'s pages in the mapping are about to be read (`coming`) or
    /// will not be again for this prompt. A layer that streams through leaves the page cache
    /// as it passes, so a file larger than host memory costs no memory; it is a hint, and a
    /// refusal changes nothing.
    fn advise_layer(&self, i: usize, coming: bool) {
        const PAGE: usize = 4096;
        let prefix = self.layer_prefix(i);
        for name in self.weights.st.names().filter(|n| n.starts_with(&prefix)) {
            let Ok((_, span)) = self.weights.st.span(name) else { continue };
            // whole pages inside the tensor
            let (from, to) = (span.start.next_multiple_of(PAGE), span.end / PAGE * PAGE);
            if to <= from || to > self.file.len() {
                continue;
            }
            if coming {
                let _ = self.file.advise_range(memmap2::Advice::WillNeed, from, to - from);
            } else {
                // SAFETY: a read-only mapping of a file: the pages are read from the file again if they are touched
                let _ = unsafe { self.file.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, from, to - from) };
            }
        }
    }

    /// Device bytes a run over `rows` tokens needs besides the weights, at most.
    pub fn activation_bytes(&self, rows: usize) -> u64 {
        let s = self.weights.shape;
        let floats = rows * (4 * s.d + 2 * s.heads * s.hd + 2 * s.kv_heads * s.hd + 3 * s.ffn);
        floats as u64 * 4 + (64 << 20)
    }

    /// How many of the first layers can stay on the device within `budget` bytes of the device
    /// for a run over `rows` tokens, and the most the device then holds: the held layers, one
    /// layer that streams through (with the conversion of its largest matrix) and the
    /// activations. An error says what the least is.
    pub fn plan_hold(&self, budget: u64, rows: usize) -> Result<HoldPlan> {
        let layers = self.weights.shape.layers;
        let sizes = (0..layers).map(|i| self.layer_bytes(i)).collect::<Result<Vec<u64>>>()?;
        let streaming = sizes.iter().copied().max().unwrap_or(0) * 5 / 4;
        let work = self.activation_bytes(rows);
        let all: u64 = sizes.iter().sum();
        // every layer held needs no streaming slot
        if all + work <= budget {
            return Ok(HoldPlan { layers, held_bytes: all, peak: all + work });
        }
        ensure!(streaming + work <= budget, "a budget of {budget} bytes is under the least a run takes: {} for one layer on its way through and the activations of {rows} tokens", streaming + work);
        let (mut held, mut n) = (0, 0);
        for size in &sizes {
            if held + size + streaming + work > budget {
                break;
            }
            held += size;
            n += 1;
        }
        Ok(HoldPlan { layers: n, held_bytes: held, peak: held + streaming + work })
    }
}

/// What [`TextEncoder::plan_hold`] decided.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoldPlan {
    /// Layers kept on the device between prompts.
    pub layers: usize,
    pub held_bytes: u64,
    /// The most device memory a run takes.
    pub peak: u64,
}

impl TextEncoder {
    /// The device bytes of layer `i`'s matrices.
    fn layer_bytes(&self, i: usize) -> Result<u64> {
        let mut total = 0;
        for name in self.weights.matrices(i) {
            let values: usize = self.weights.st.shape(&format!("{name}.weight"))?.iter().product();
            total += match self.weights.kind(&name)? {
                Kind::Int8 { .. } => values as u64,
                Kind::Float => values as u64 * 2,
            };
        }
        Ok(total)
    }
}

impl LtxGpu<'_> {
    fn te_matrix(&self, e: &TextEncoder, name: &str) -> Result<Matrix> {
        let weight = format!("{name}.weight");
        let st = &e.weights.st;
        let [n, k] = st.shape(&weight)?[..] else { anyhow::bail!("{weight} is not a matrix") };
        ensure!(k % 32 == 0, "{weight}: a width of {k} is not a multiple of 32");
        let raw = self.gpu.upload_bytes(e.mapped(&weight)?)?;
        let (w, rotated) = match e.weights.kind(name)? {
            Kind::Int8 { rotated } => {
                let scales = format!("{name}.weight_scale");
                ensure!(st.dtype(&scales)? == "F32" && st.shape(&scales)?.first() == Some(&n), "{scales}: not a float per row");
                ensure!(!rotated || k % 256 == 0, "{weight}: a width of {k} cannot be rotated in runs of 256");
                let scale = self.gpu.upload_bytes(e.mapped(&scales)?)?;
                (Repr::S8 { w: raw, scale }, rotated)
            }
            Kind::Float => match st.dtype(&weight)? {
                "F16" => (Repr::F16(raw), false),
                "BF16" => {
                    let out = self.gpu.alloc_bytes(n * k * 2)?;
                    self.k("na_bf16_half", &[(&raw, 0), (&out, 0)], &[(n * k) as u32], [blocks(n * k, 256), 1, 1], [256, 1, 1])?;
                    (Repr::F16(out), false)
                }
                "F8_E4M3" => {
                    // widened to f16 times its scale (1 when the file has none), once, here
                    let out = self.gpu.alloc_bytes(n * k * 2)?;
                    let scale = ojas_diffusion::wan::weight_scale(st, name)?;
                    self.k("wan_unpack_e4m3", &[(&raw, 0), (&out, 0)], &[scale.to_bits(), (n * k) as u32], [blocks(n * k / 4, 256), 1, 1], [256, 1, 1])?;
                    (Repr::F16(out), false)
                }
                t => anyhow::bail!("{weight}: dtype {t} is not supported"),
            },
        };
        let bias = st.contains(&format!("{name}.bias")).then(|| self.f32(&e.weights.floats(&format!("{name}.bias"))?)).transpose()?;
        Ok(Matrix { lin: GpuLin { w: Lin { w, n, k }, bias, lora: vec![] }, rotated })
    }

    /// A Gemma block: norms with their `+1` folded in, and on Gemma 3 the head norms.
    fn te_layer_gemma(&self, e: &TextEncoder, i: usize) -> Result<Layer> {
        let w = &e.weights;
        let plus = |name: &String| -> Result<CuBuf> { self.f32(&w.plus_one(name)?) };
        let [n_in, n_post_attn, n_pre_ff, n_post_ff] = w.gemma_norms(i);
        let head_norms = (w.gemma == Some(Gemma::Three))
            .then(|| -> Result<(CuBuf, CuBuf)> {
                let norm = |which: &str| plus(&format!("{}layers.{i}.self_attn.{which}_norm.weight", w.prefix));
                Ok((norm("q")?, norm("k")?))
            })
            .transpose()?;
        let m = |which: &str| self.te_matrix(e, &w.linear(i, which));
        Ok(Layer {
            before_attention: plus(&n_in)?,
            before_ff: plus(&n_pre_ff)?,
            head_norms,
            lin: vec![m("q")?, m("k")?, m("v")?, m("o")?, m("gate")?, m("up")?, m("down")?],
            linear: None,
            bias: None,
            after: Some((plus(&n_post_attn)?, plus(&n_post_ff)?)),
        })
    }

    fn te_layer(&self, e: &TextEncoder, i: usize) -> Result<Layer> {
        let w = &e.weights;
        if w.gemma.is_some() {
            return self.te_layer_gemma(e, i);
        }
        let hybrid = w.shape.hybrid;
        // Qwen3.5 stores its norms zero-centred: the scale is `1 + w`
        let float = |name: &str| -> Result<CuBuf> {
            let mut v = w.floats(name)?;
            if hybrid.is_some() && !name.ends_with("linear_attn.norm.weight") {
                v.iter_mut().for_each(|x| *x += 1.0);
            }
            self.f32(&v)
        };
        let [before_attention, before_ff] = w.norms(i);
        let norm_name = |which: &str| format!("{}layers.{i}.self_attn.{which}_norm.weight", w.prefix);
        let head_norms = (!w.umt5 && w.st.contains(&norm_name("q")))
            .then(|| -> Result<(CuBuf, CuBuf)> {
                let plus = f32::from(u8::from(hybrid.is_some()));
                let norm = |which: &str| -> Result<Vec<f32>> { Ok(w.floats(&norm_name(which))?.into_iter().map(|v| v + plus).collect()) };
                let scale = 1.0 / (w.shape.hd as f32).sqrt();
                let q: Vec<f32> = norm("q")?.iter().map(|v| v * scale).collect();
                Ok((self.f32(&q)?, self.f32(&norm("k")?)?))
            })
            .transpose()?;
        let names = w.matrices(i);
        let lin = if w.shape.is_linear(i) { &names[3..] } else { &names[..] };
        let lin = lin.iter().map(|name| self.te_matrix(e, name)).collect::<Result<Vec<_>>>()?;
        let linear = match hybrid.filter(|_| w.shape.is_linear(i)) {
            Some(_) => {
                let p = format!("{}layers.{i}.linear_attn.", w.prefix);
                let neg_exp: Vec<f32> = w.floats(&format!("{p}A_log"))?.iter().map(|v| -v.exp()).collect();
                Some(LinearMixer {
                    qkv: self.te_matrix(e, &names[0])?,
                    z: self.te_matrix(e, &names[1])?,
                    out: self.te_matrix(e, &names[2])?,
                    a: self.f32(&w.matrix(&format!("{p}in_proj_a"))?)?,
                    b: self.f32(&w.matrix(&format!("{p}in_proj_b"))?)?,
                    neg_exp_a: self.f32(&neg_exp)?,
                    dt_bias: self.f32(&w.floats(&format!("{p}dt_bias"))?)?,
                    conv: self.f32(&w.floats(&format!("{p}conv1d.weight"))?)?,
                    norm: float(&format!("{p}norm.weight"))?,
                })
            }
            None => None,
        };
        Ok(Layer {
            before_attention: float(&before_attention)?,
            before_ff: float(&before_ff)?,
            head_norms,
            lin,
            linear,
            bias: w.umt5.then(|| w.floats(&w.relative_bias(i))).transpose()?,
            after: None,
        })
    }

    /// Keep as many of the first layers on the device as `budget` bytes hold; returns how
    /// many are held.
    pub fn hold_text_layers(&self, e: &mut TextEncoder, budget: u64) -> Result<usize> {
        e.held.clear();
        let mut used = 0;
        for i in 0..e.weights.shape.layers {
            used += e.layer_bytes(i)?;
            if used > budget {
                break;
            }
            let layer = self.te_layer(e, i)?;
            e.held.push(layer);
        }
        Ok(e.held.len())
    }

    /// [`Self::hold_text_layers`] with as many layers as a device budget allows for runs over
    /// up to `rows` tokens (see [`TextEncoder::plan_hold`]); the others stream through.
    pub fn hold_text_layers_within(&self, e: &mut TextEncoder, budget: u64, rows: usize) -> Result<HoldPlan> {
        let plan = e.plan_hold(budget, rows)?;
        let held = self.hold_text_layers(e, plan.held_bytes)?;
        ensure!(held == plan.layers, "{held} layers held, {} planned", plan.layers);
        Ok(plan)
    }

    fn te_mm(&self, x: &CuBuf, m: &Matrix, rows: usize) -> Result<CuBuf> {
        let (n, k) = (m.lin.w.n, m.lin.w.k);
        let y = self.alloc(rows * n)?;
        let Repr::S8 { w, scale } = &m.lin.w.w else {
            self.mm(x, &m.lin, &y, rows)?;
            return Ok(y);
        };
        // int8 weights by float inputs: `LtxGpu::mm` would make the inputs int8 too
        let turned;
        let x = if m.rotated {
            turned = self.alloc(rows * k)?;
            self.k("dit_hadamard256", &[(x, 0), (&turned, 0)], &[], [blocks(rows * k, 256), 1, 1], [256, 1, 1])?;
            &turned
        } else {
            x
        };
        self.k("gemm_mm_q8", &[(x, 0), (w, 0), (&y, 0), (scale, 0)], &[k as u32, n as u32, 0, rows as u32], [blocks(n, 128), blocks(rows, 64), 1], [256, 1, 1])?;
        Ok(y)
    }

    fn te_rms(&self, x: &CuBuf, w: &CuBuf, d: usize, rows: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("rmsnorm_m", &[(x, 0), (w, 0), (&out, 0)], &[d as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn te_add(&self, x: &CuBuf, y: &CuBuf, total: usize) -> Result<()> {
        self.k("na_add", &[(x, 0), (y, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// A gated delta-rule layer's output (before its residual) for the normed rows `h`: the projections,
    /// the causal convolution, the recurrence over the rows, the gated norm and the output projection.
    fn te_linear_mixer(&self, m: &LinearMixer, h: &CuBuf, s: ojas_diffusion::textenc::weights::Shape, rows: usize, i: usize) -> Result<CuBuf> {
        let hy = s.hybrid.context("a delta-rule layer in a stack without them")?;
        ensure!(hy.key_dim == 128 && hy.value_dim == 128, "layer {i}: delta-rule heads of {}x{} (the kernel runs 128x128)", hy.key_dim, hy.value_dim);
        let (hv, channels) = (hy.value_heads, hy.conv_channels());
        let proj = self.te_mm(h, &m.qkv, rows)?;
        let z = self.te_mm(h, &m.z, rows)?;
        let (a, b) = (self.alloc(rows * hv)?, self.alloc(rows * hv)?);
        for (w, y) in [(&m.a, &a), (&m.b, &b)] {
            self.k("te_small_mm", &[(h, 0), (w, 0), (y, 0)], &[s.d as u32, hv as u32], [rows as u32, 1, 1], [256, 1, 1])?;
        }
        let conv = self.alloc(rows * channels)?;
        self.k("te_gdn_conv", &[(&proj, 0), (&m.conv, 0), (&conv, 0)], &[rows as u32, channels as u32, hy.conv_kernel as u32], [blocks(rows * channels, 256), 1, 1], [256, 1, 1])?;
        let core = self.alloc(rows * hv * 128)?;
        self.k("te_gdn_delta", &[(&conv, 0), (&a, 0), (&b, 0), (&m.neg_exp_a, 0), (&m.dt_bias, 0), (&core, 0)],
            &[rows as u32, hy.key_heads as u32, hv as u32, channels as u32], [hv as u32, 1, 1], [128, 1, 1])?;
        self.k("te_gated_rms", &[(&core, 0), (&z, 0), (&m.norm, 0)], &[128, EPS.to_bits()], [(rows * hv) as u32, 1, 1], [128, 1, 1])?;
        self.te_mm(&core, &m.out, rows)
    }

    /// The states numbered in `taps` over `ids`: state `i` is what layer `i` takes in,
    /// state `layers` the last one's output.
    fn te_run(&self, e: &TextEncoder, target: Target, ids: &[u32], real: usize, taps: &[usize], pictures: &[Picture]) -> Result<Vec<Vec<f32>>> {
        let s = e.weights.shape;
        let (rows, d, inner) = (ids.len(), s.d, s.heads * s.hd);
        ensure!(rows <= MAX_TOKENS && real <= rows, "{rows} tokens");
        let mut embedded = e.weights.embed(ids)?;
        for pic in pictures {
            ensure!(pic.index + pic.size() <= rows && pic.rows.len() == pic.size() * d, "a picture of {} rows at {} in {rows} tokens", pic.size(), pic.index);
            embedded[pic.index * d..(pic.index + pic.size()) * d].copy_from_slice(&pic.rows);
        }
        let x = self.f32(&embedded)?;
        drop(embedded);
        // the tower's DeepStack rows, one buffer per layer and picture
        let deepstack: Vec<Vec<CuBuf>> = (0..pictures.iter().map(|p| p.deepstack.len()).max().unwrap_or(0))
            .map(|i| pictures.iter().map(|p| self.f32(p.deepstack.get(i).map_or(&[][..], |v| &v[..]))).collect::<Result<Vec<_>>>())
            .collect::<Result<_>>()?;
        if self.vram.get().is_some() {
            let used = self.gpu.mem_info().map(|(free, total)| total - free)?;
            self.vram.set(Some((used, used)));
        }
        // Qwen: rotary tables repeated for each query head and each key head
        let pe = (!e.weights.umt5 && s.hybrid.is_none())
            .then(|| -> Result<[(CuBuf, CuBuf); 2]> {
                let (cos, sin) = if pictures.is_empty() { rotary(rows, s.hd, target.rope_theta()) } else { target.picture_rotary(pictures, rows, s.hd) };
                let table = |heads: usize| -> Result<(CuBuf, CuBuf)> {
                    let tile = |t: &[f32]| -> Vec<f32> { t.chunks_exact(s.hd / 2).flat_map(|row| row.repeat(heads)).collect() };
                    Ok((self.f32(&tile(&cos))?, self.f32(&tile(&sin))?))
                };
                Ok([table(s.heads)?, table(s.kv_heads)?])
            })
            .transpose()?;
        // Qwen3.5 turns the first quarter of a head: the angles of each row, cosines then sines
        let partial = s.hybrid.map(|_| -> Result<CuBuf> {
            let rot = s.hd / 4;
            let (cos, sin) = rotary(rows, rot, target.rope_theta());
            let table: Vec<f32> = (0..rows).flat_map(|r| cos[r * rot / 2..(r + 1) * rot / 2].iter().chain(&sin[r * rot / 2..(r + 1) * rot / 2]).copied().collect::<Vec<_>>()).collect();
            self.f32(&table)
        }).transpose()?;
        let empty = self.f32(&[0.0])?;
        let mut states = Vec::with_capacity(taps.len());
        for i in 0..s.layers {
            if taps.contains(&i) {
                states.push(self.download(&x, rows * d)?);
            }
            let made;
            let l = match e.held.get(i) {
                Some(l) => l,
                None => {
                    // the next layer is read from the file while this one runs
                    if i + 1 < s.layers && e.held.get(i + 1).is_none() {
                        e.advise_layer(i + 1, true);
                    }
                    made = self.te_layer(e, i)?;
                    e.advise_layer(i, false);
                    &made
                }
            };
            let h = self.te_rms(&x, &l.before_attention, d, rows)?;
            let (to_gate, to_up, to_down) = match &l.linear {
                Some(m) => {
                    let o = self.te_linear_mixer(m, &h, s, rows, i)?;
                    self.te_add(&x, &o, rows * d)?;
                    (&l.lin[0], &l.lin[1], &l.lin[2])
                }
                None => {
                    let [to_q, to_k, to_v, to_o, to_gate, to_up, to_down] = &l.lin[..] else { anyhow::bail!("layer {i}: {} matrices", l.lin.len()) };
                    let gated = e.weights.shape.hybrid.is_some();
                    let (mut q, gate) = if gated {
                        // each head's query is followed by its gate
                        let qg = self.te_mm(&h, to_q, rows)?;
                        let (q, gate) = (self.alloc(rows * inner)?, self.alloc(rows * inner)?);
                        self.k("te_split_gate", &[(&qg, 0), (&q, 0), (&gate, 0)], &[s.hd as u32, (rows * inner) as u32], [blocks(rows * inner, 256), 1, 1], [256, 1, 1])?;
                        (q, Some(gate))
                    } else {
                        (self.te_mm(&h, to_q, rows)?, None)
                    };
                    let mut k = self.te_mm(&h, to_k, rows)?;
                    let v = self.te_mm(&h, to_v, rows)?;
                    if let Some((qn, kn)) = &l.head_norms {
                        // Q's norm carries the logits' scale
                        q = self.te_rms(&q, qn, s.hd, rows * s.heads)?;
                        k = self.te_rms(&k, kn, s.hd, rows * s.kv_heads)?;
                    } else if !e.weights.umt5 {
                        // Qwen2 has no norm of the heads: the logits' scale is applied to Q (T5's are not scaled)
                        let total = rows * inner;
                        self.k("te_scale", &[(&q, 0)], &[total as u32, (1.0 / (s.hd as f32).sqrt()).to_bits()], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                    }
                    if let Some(pe) = &pe {
                        for (buf, (cos, sin), heads) in [(&q, &pe[0], s.heads), (&k, &pe[1], s.kv_heads)] {
                            let total = rows * heads * s.hd / 2;
                            self.k("dit_rope_split", &[(buf, 0), (cos, 0), (sin, 0)], &[heads as u32, s.hd as u32, rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                        }
                    }
                    if let Some(table) = &partial {
                        // a quarter of each head turns
                        for (buf, heads) in [(&q, s.heads), (&k, s.kv_heads)] {
                            let pairs = s.hd / 8;
                            let total = rows * heads * pairs;
                            self.k("mm_rope_part", &[(buf, 0), (table, 0)], &[heads as u32, s.hd as u32, pairs as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                        }
                    }
                    let bias = l.bias.as_ref().map(|t| self.f32(&relative_bias(t, s.heads, rows))).transpose()?;
                    let out = self.alloc(rows * inner)?;
                    let causal = !e.weights.umt5;
                    let consts = [s.hd, s.heads, s.kv_heads, rows, real, usize::from(causal), usize::from(bias.is_some())].map(|v| v as u32);
                    self.k("te_attention", &[(&q, 0), (&k, 0), (&v, 0), (bias.as_ref().unwrap_or(&empty), 0), (&out, 0)], &consts, [rows as u32, s.heads as u32, 1], [256, 1, 1])?;
                    if let Some(gate) = &gate {
                        self.k("te_sigmoid_mul", &[(&out, 0), (gate, 0)], &[(rows * inner) as u32], [blocks(rows * inner, 256), 1, 1], [256, 1, 1])?;
                    }
                    let o = self.te_mm(&out, to_o, rows)?;
                    self.te_add(&x, &o, rows * d)?;
                    (to_gate, to_up, to_down)
                }
            };

            let h = self.te_rms(&x, &l.before_ff, d, rows)?;
            let gate = self.te_mm(&h, to_gate, rows)?;
            let up = self.te_mm(&h, to_up, rows)?;
            let total = rows * s.ffn;
            let hidden = self.alloc(total)?;
            let grid = [blocks(total, 256), 1, 1];
            if e.weights.umt5 {
                self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, GELU_TANH], grid, [256, 1, 1])?;
                self.k("dit_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[total as u32], grid, [256, 1, 1])?;
            } else {
                self.k("dit_silu_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[total as u32], grid, [256, 1, 1])?;
            }
            let y = self.te_mm(&hidden, to_down, rows)?;
            self.te_add(&x, &y, rows * d)?;
            if let Some((base, peak)) = self.vram.get() {
                // every buffer of the layer is still alive here
                self.sync()?;
                let used = self.gpu.mem_info().map(|(free, total)| total - free)?;
                self.vram.set(Some((base, peak.max(used))));
            }
            for (pic, rows_of) in pictures.iter().zip(deepstack.get(i).into_iter().flatten()) {
                if i < pic.deepstack.len() {
                    let total = pic.size() * d;
                    self.k("na_add", &[(&x, (pic.index * d * 4) as u64), (rows_of, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                }
            }
        }
        if taps.contains(&s.layers) {
            // UMT5's output is normalized, and the Qwen targets' that read the last layer as the reference implementation
            let last = if e.weights.umt5 {
                let w = self.f32(&e.weights.floats("encoder.final_layer_norm.weight")?)?;
                self.te_rms(&x, &w, d, rows)?
            } else if target.final_norm() {
                let mut v = e.weights.floats(&format!("{}norm.weight", e.weights.prefix))?;
                if s.hybrid.is_some() {
                    v.iter_mut().for_each(|x| *x += 1.0);
                }
                let w = self.f32(&v)?;
                self.te_rms(&x, &w, d, rows)?
            } else {
                x
            };
            states.push(self.download(&last, rows * d)?);
        }
        Ok(states)
    }

    /// The states numbered in `taps` of a Gemma stack over `ids` (see [`Self::te_run`]); the state
    /// `layers` is the last output after the final norm.
    fn te_run_gemma(&self, e: &TextEncoder, target: Target, ids: &[u32], start: usize, real: usize, taps: &[usize]) -> Result<Vec<Vec<f32>>> {
        use ojas_diffusion::textenc::gemma::{layer_plan, rotary as gemma_rotary, PATTERN, WINDOW};
        let s = e.weights.shape;
        let (rows, d, inner) = (ids.len(), s.d, s.heads * s.hd);
        ensure!(rows <= MAX_TOKENS && real <= rows && start <= rows, "{rows} tokens");
        ensure!(target.is_gemma() && e.weights.gemma.is_some(), "{} does not run on this encoder", target.name());
        let three = e.weights.gemma == Some(Gemma::Three);
        let x = self.f32(&e.weights.embed_scaled(ids)?)?;
        // rotary tables for each kind of layer, repeated for each query head and each key head
        let mut tables: Vec<((u64, u64), [(CuBuf, CuBuf); 2])> = Vec::new();
        let scale = 1.0 / (s.hd as f32).sqrt();
        let mut states = Vec::with_capacity(taps.len());
        for i in 0..s.layers {
            if taps.contains(&i) {
                states.push(self.download(&x, rows * d)?);
            }
            let plan = layer_plan(three, i, WINDOW, PATTERN);
            let key = (plan.theta.to_bits(), plan.scale.to_bits());
            if !tables.iter().any(|(k, _)| *k == key) {
                let (cos, sin) = gemma_rotary(rows, s.hd, plan.theta, plan.scale);
                let table = |heads: usize| -> Result<(CuBuf, CuBuf)> {
                    let tile = |t: &[f32]| -> Vec<f32> { t.chunks_exact(s.hd / 2).flat_map(|row| row.repeat(heads)).collect() };
                    Ok((self.f32(&tile(&cos))?, self.f32(&tile(&sin))?))
                };
                tables.push((key, [table(s.heads)?, table(s.kv_heads)?]));
            }
            let pe = &tables.iter().find(|(k, _)| *k == key).context("rotary table")?.1;
            let made;
            let l = match e.held.get(i) {
                Some(l) => l,
                None => {
                    if i + 1 < s.layers && e.held.get(i + 1).is_none() {
                        e.advise_layer(i + 1, true);
                    }
                    made = self.te_layer(e, i)?;
                    e.advise_layer(i, false);
                    &made
                }
            };
            let [to_q, to_k, to_v, to_o, to_gate, to_up, to_down] = l.lin.as_slice() else { anyhow::bail!("a Gemma layer holds {} matrices", l.lin.len()) };
            let (after_attention, after_ff) = l.after.as_ref().context("a Gemma layer without its post norms")?;
            let h = self.te_rms(&x, &l.before_attention, d, rows)?;
            let mut q = self.te_mm(&h, to_q, rows)?;
            let mut k = self.te_mm(&h, to_k, rows)?;
            let v = self.te_mm(&h, to_v, rows)?;
            if let Some((qn, kn)) = &l.head_norms {
                q = self.te_rms(&q, qn, s.hd, rows * s.heads)?;
                k = self.te_rms(&k, kn, s.hd, rows * s.kv_heads)?;
            }
            for (buf, (cos, sin), heads) in [(&q, &pe[0], s.heads), (&k, &pe[1], s.kv_heads)] {
                let total = rows * heads * s.hd / 2;
                self.k("dit_rope_split", &[(buf, 0), (cos, 0), (sin, 0)], &[heads as u32, s.hd as u32, rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            }
            let out = self.alloc(rows * inner)?;
            let consts = [s.hd as u32, s.heads as u32, s.kv_heads as u32, rows as u32, start as u32, real as u32, plan.window as u32, scale.to_bits()];
            self.k("te_gemma_attention", &[(&q, 0), (&k, 0), (&v, 0), (&out, 0)], &consts, [rows as u32, s.heads as u32, 1], [256, 1, 1])?;
            let o = self.te_mm(&out, to_o, rows)?;
            let o = self.te_rms(&o, after_attention, d, rows)?;
            self.te_add(&x, &o, rows * d)?;

            let h = self.te_rms(&x, &l.before_ff, d, rows)?;
            let gate = self.te_mm(&h, to_gate, rows)?;
            let up = self.te_mm(&h, to_up, rows)?;
            let total = rows * s.ffn;
            let hidden = self.alloc(total)?;
            let grid = [blocks(total, 256), 1, 1];
            self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, GELU_TANH], grid, [256, 1, 1])?;
            self.k("dit_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[total as u32], grid, [256, 1, 1])?;
            let y = self.te_mm(&hidden, to_down, rows)?;
            let y = self.te_rms(&y, after_ff, d, rows)?;
            self.te_add(&x, &y, rows * d)?;
        }
        if taps.contains(&s.layers) {
            let w = self.f32(&e.weights.plus_one(&format!("{}norm.weight", e.weights.prefix))?)?;
            let last = self.te_rms(&x, &w, d, rows)?;
            states.push(self.download(&last, rows * d)?);
        }
        Ok(states)
    }

    /// What `target`'s model is given for `p`: `[p.rows][width]`, and the width.
    pub fn encode_prompt(&self, e: &TextEncoder, target: Target, p: &Prompt) -> Result<(Vec<f32>, usize)> {
        ensure!(e.weights.umt5 == target.is_t5() && e.weights.gemma.is_some() == target.is_gemma(), "{} does not run on this encoder", target.name());
        let taps = target.taps(e.weights.shape.layers)?;
        let run = |ids: &[u32], start: usize, real: usize| if target.is_gemma() { self.te_run_gemma(e, target, ids, start, real, &taps) } else { self.te_run(e, target, ids, real, &taps, &[]) };
        let states = run(&p.ids, p.start, p.real)?;
        let d = e.weights.shape.d;
        let mut out = arrange(p, &states, d);
        if let Some(weights) = &p.weights {
            let (ids, real) = ojas_diffusion::textenc::empty_ids(target, p);
            let empty = run(&ids, 0, real)?;
            ojas_diffusion::textenc::weigh_for(target, &mut out, weights, &empty[0], d);
        }
        Ok((out, taps.len() * d))
    }
}

impl LtxGpu<'_> {
    /// A matrix of the vision tower from the host, zero-padded to `n_to` rows and `k_to` columns (the GEMMs want the
    /// inputs' width a multiple of 32), in f16, with its bias.
    fn te_padded(&self, e: &TextEncoder, name: &str, n_to: usize, k_to: usize) -> Result<Matrix> {
        let w = &e.weights;
        let values = w.matrix(name)?;
        let k = values.len() / w.st.shape(&format!("{name}.weight"))?[0];
        let n = values.len() / k;
        let mut bytes = Vec::with_capacity(n_to * k_to * 2);
        for r in 0..n_to {
            for c in 0..k_to {
                let v = if r < n && c < k { values[r * k + c] } else { 0.0 };
                bytes.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        let bias = match w.st.contains(&format!("{name}.bias")) {
            true => {
                let mut b = w.floats(&format!("{name}.bias"))?;
                b.resize(n_to, 0.0);
                Some(self.f32(&b)?)
            }
            false => None,
        };
        Ok(Matrix { lin: GpuLin { w: Lin::f16(self.gpu, &bytes, n_to, k_to)?, bias, lora: vec![] }, rotated: false })
    }

    /// Qwen2.5-VL's vision tower over the patches of one picture (`[t * h * w][PATCH_VALUES]`): the rows the language
    /// model takes in its place, `[t * h * w / 4][out]`. The weights go through the card one layer at a time.
    pub fn encode_vision25(&self, e: &TextEncoder, patches: &[f32], grid: [usize; 3]) -> Result<Vec<f32>> {
        let w = &e.weights;
        let s = vision25::shape(w)?;
        let seq: usize = grid.iter().product();
        ensure!(grid[0] == 1 && grid[1] % 2 == 0 && grid[2] % 2 == 0 && patches.len() == seq * vision25::PATCH_VALUES, "a picture of grid {grid:?} with {} values", patches.len());
        let (order, segments) = vision25::windows(grid);
        let unit = 4;
        let regroup = |rows: &[f32], width: usize| -> Vec<f32> { order.iter().flat_map(|&u| rows[u * unit * width..(u + 1) * unit * width].iter().copied()).collect() };
        let (d, hd, heads) = (s.d, vision25::HEAD, s.heads);
        // the patches in window order, their rows padded to a multiple of 32 values
        let k_in = vision25::PATCH_VALUES.next_multiple_of(32);
        let grouped = regroup(patches, vision25::PATCH_VALUES);
        let padded: Vec<f32> = grouped.chunks_exact(vision25::PATCH_VALUES).flat_map(|r| r.iter().copied().chain(std::iter::repeat(0.0).take(k_in - vision25::PATCH_VALUES))).collect();
        let input = self.f32(&padded)?;
        drop(padded);
        let mut x = self.te_mm(&input, &self.te_padded(e, "visual.patch_embed.proj", d, k_in)?, seq)?;
        let half = hd / 2;
        let (cos, sin): (Vec<f32>, Vec<f32>) = regroup(&vision25::angles(grid), half).iter().map(|a| a.sin_cos()).map(|(s, c)| (c, s)).unzip();
        let tile = |t: &[f32]| -> Vec<f32> { t.chunks_exact(half).flat_map(|row| row.repeat(heads)).collect() };
        let (cos, sin) = (self.f32(&tile(&cos))?, self.f32(&tile(&sin))?);
        let seg = |ranges: &[(usize, usize)]| -> Result<CuBuf> {
            let mut v = Vec::with_capacity(seq * 8);
            for &(from, to) in ranges {
                for _ in from..to {
                    v.extend((from as u32).to_le_bytes());
                    v.extend((to as u32).to_le_bytes());
                }
            }
            self.gpu.upload_bytes(&v)
        };
        let (windowed, whole) = (seg(&segments)?, seg(&[(0, seq)])?);
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        let ffn = s.ffn.next_multiple_of(32);
        for i in 0..s.layers {
            let p = format!("visual.blocks.{i}.");
            let norm = |name: &str| -> Result<CuBuf> { self.f32(&w.floats(&format!("{p}{name}.weight"))?) };
            let h = self.te_rms(&x, &norm("norm1")?, d, seq)?;
            // the fused projection's three parts, one product each
            let name = format!("{p}attn.qkv");
            let (all, all_bias) = (w.matrix(&name)?, w.floats(&format!("{name}.bias"))?);
            let part = |which: usize| -> Result<CuBuf> {
                let mut bytes = Vec::with_capacity(d * d * 2);
                bytes.extend(all[which * d * d..(which + 1) * d * d].iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()));
                let bias = self.f32(&all_bias[which * d..(which + 1) * d])?;
                let m = Matrix { lin: GpuLin { w: Lin::f16(self.gpu, &bytes, d, d)?, bias: Some(bias), lora: vec![] }, rotated: false };
                self.te_mm(&h, &m, seq)
            };
            let (q, k, v) = (part(0)?, part(1)?, part(2)?);
            for buf in [&q, &k] {
                self.k("dit_rope_split", &[(buf, 0), (&cos, 0), (&sin, 0)], &[heads as u32, hd as u32, seq as u32], [blocks(seq * heads * hd / 2, 256), 1, 1], [256, 1, 1])?;
            }
            self.k("te_scale", &[(&q, 0)], &[(seq * d) as u32, scale], [blocks(seq * d, 256), 1, 1], [256, 1, 1])?;
            let a = self.alloc(seq * d)?;
            self.k("te_attention_seg", &[(&q, 0), (&k, 0), (&v, 0), (if s.is_full(i) { &whole } else { &windowed }, 0), (&a, 0)], &[hd as u32, heads as u32], [seq as u32, heads as u32, 1], [128, 1, 1])?;
            let o = self.te_mm(&a, &self.te_padded(e, &format!("{p}attn.proj"), d, d)?, seq)?;
            self.te_add(&x, &o, seq * d)?;
            let h = self.te_rms(&x, &norm("norm2")?, d, seq)?;
            let gate = self.te_mm(&h, &self.te_padded(e, &format!("{p}mlp.gate_proj"), ffn, d)?, seq)?;
            let up = self.te_mm(&h, &self.te_padded(e, &format!("{p}mlp.up_proj"), ffn, d)?, seq)?;
            let hidden = self.alloc(seq * ffn)?;
            self.k("dit_silu_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[(seq * ffn) as u32], [blocks(seq * ffn, 256), 1, 1], [256, 1, 1])?;
            let y = self.te_mm(&hidden, &self.te_padded(e, &format!("{p}mlp.down_proj"), d, ffn)?, seq)?;
            self.te_add(&x, &y, seq * d)?;
            self.sync()?;
        }
        // the merger: four patches' rows side by side through two layers with a GELU between
        let normed = self.te_rms(&x, &self.f32(&w.floats("visual.merger.ln_q.weight")?)?, d, seq)?;
        let wide = unit * d;
        let hidden = self.te_mm(&normed, &self.te_padded(e, "visual.merger.mlp.0", wide, wide)?, seq / unit)?;
        self.k("act_m", &[(&hidden, 0), (&hidden, 0)], &[(seq / unit * wide) as u32, 3], [blocks(seq / unit * wide, 256), 1, 1], [256, 1, 1])?;
        let merged = self.te_mm(&hidden, &self.te_padded(e, "visual.merger.mlp.2", s.out, wide)?, seq / unit)?;
        let merged = self.download(&merged, seq / unit * s.out)?;
        let mut out = vec![0.0f32; merged.len()];
        for (at, &u) in order.iter().enumerate() {
            out[u * s.out..(u + 1) * s.out].copy_from_slice(&merged[at * s.out..(at + 1) * s.out]);
        }
        Ok(out)
    }

    /// [`Self::encode_prompt`] with pictures spliced into the prompt (Qwen-Image-Edit): `pictures` hold the rows of
    /// [`Self::encode_vision25`] at their places in `p.ids` ([`ojas_diffusion::textenc::prompt_with_pictures`]).
    pub fn encode_prompt_pictures(&self, e: &TextEncoder, target: Target, p: &Prompt, pictures: &[Picture]) -> Result<(Vec<f32>, usize)> {
        ensure!(target.sectioned_positions() && !e.weights.umt5, "{} does not take pictures", target.name());
        let taps = target.taps(e.weights.shape.layers)?;
        let states = self.te_run(e, target, &p.ids, p.real, &taps, pictures)?;
        let d = e.weights.shape.d;
        Ok((arrange(p, &states, d), taps.len() * d))
    }
}

impl TextEncoder {
    /// The width of its rows.
    pub fn width(&self) -> usize {
        self.weights.shape.d
    }
}

impl LtxGpu<'_> {
    /// Count the card's memory while text runs: `(used before, most used while a layer's buffers were alive)`,
    /// both read from the card's own counter (`cuMemGetInfo`), so other users of the card show in them.
    pub fn measure_text_vram(&self, on: bool) {
        // the pool keeps what was freed: give it back, so that what it holds afterwards is what the run needed
        if on {
            let _ = self.gpu.release_pool_memory();
            // then keep what the run frees, so that the process's memory afterwards is the run's high-water mark
            let _ = self.gpu.keep_pool_memory();
        } else {
            let _ = self.gpu.release_pool_memory();
        }
        self.vram.set(on.then_some((0, 0)));
    }

    pub fn text_vram_peak(&self) -> Option<(usize, usize)> {
        self.vram.get()
    }

    /// MiniMax-H3's text conditioning of `ids` with pictures spliced in (the places of their rows hold any
    /// token): the last layer's rows `[ids.len()][d]` and each token's adaLN tag. With a `cache` and the
    /// content of the prompt (`text` and the pictures' own rows), a repeat reads the file of the last pass.
    /// The second value says the cache answered.
    pub fn encode_minimax(&self, e: &TextEncoder, ids: &[u32], pictures: &[Picture], cache: Option<(&PromptCache, &str)>) -> Result<(Entry, bool)> {
        ensure!(!e.weights.umt5, "MiniMax-H3 does not run on UMT5");
        let target = Target::MiniMaxH3;
        let d = e.weights.shape.d;
        let make = || -> Result<Entry> {
            let taps = target.taps(e.weights.shape.layers)?;
            let states = self.te_run(e, target, ids, ids.len(), &taps, pictures)?;
            Ok(Entry { rows: ids.len(), width: d, values: states.into_iter().next().context("no state")?, tags: token_tags(ids.len(), pictures) })
        };
        let Some((cache, file)) = cache else { return Ok((make()?, false)) };
        let mut key = Key::new("minimax-h3-text").file(file)?.ids(ids);
        for p in pictures {
            key = key.text(&format!("{}:{:?}", p.index, p.grid)).floats(&p.rows);
            for f in &p.deepstack {
                key = key.floats(f);
            }
        }
        cache.get_or_make(&key.hex(), make)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::textenc::{prompt, QwenTokenizer, Tokenizer};
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        let (n, d) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(n, d), (&a, &b)| (n + f64::from(a - b).powi(2), d + f64::from(b).powi(2)));
        (n / d.max(1e-30)).sqrt()
    }

    /// Device against the reference pipeline on the files of `tools/gemma/reference.py` (`OJAS_GEMMA_REF`), streamed
    /// and with the layers held: Gemma-2 in bf16 and int8, Gemma 3 with local layers, and Gemma 3
    /// read at every layer with its prompt padded on the left.
    #[test]
    #[ignore = "needs a CUDA device and OJAS_GEMMA_REF"]
    fn gemma_encoders_match_comfyui() {
        use ojas_diffusion::textenc::gemma::GemmaTokenizer;
        let Ok(dir) = std::env::var("OJAS_GEMMA_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let mut wrong = Vec::new();
        for (name, target) in [("lumina2", Target::Lumina2), ("lumina2-int8", Target::Lumina2), ("gemma3", Target::Gemma3), ("gemma3-all", Target::Gemma3All)] {
            let mut e = TextEncoder::open(&format!("{dir}/{name}.safetensors")).unwrap();
            let tokenizer: GemmaTokenizer = e.gemma_spiece().unwrap();
            let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap()).unwrap();
            let outputs = SafeTensors::open(&format!("{dir}/{name}.out.safetensors")).unwrap();
            for held in [false, true] {
                if held {
                    let layers = ltx.hold_text_layers(&mut e, u64::MAX).unwrap();
                    eprintln!("{name}: {layers} layers held");
                }
                let mut kept = 0;
                for (i, case) in cases.as_array().unwrap().iter().enumerate() {
                    if case.get("encoded").is_none() {
                        continue;
                    }
                    let want = outputs.f32(&format!("out{kept}")).unwrap();
                    kept += 1;
                    let p = prompt(target, &Tokenizer::Gemma(&tokenizer), case["prompt"].as_str().unwrap()).unwrap();
                    let (got, width) = ltx.encode_prompt(&e, target, &p).unwrap();
                    assert_eq!(got.len(), want.len(), "{name} prompt {i}");
                    let err = rel_l2(&got[p.start * width..], &want[p.start * width..]);
                    eprintln!("{name} prompt {i} (held {held}): {} tokens, rel-L2 {err:.2e}", p.ids.len());
                    if !(err < 2e-2) {
                        wrong.push(format!("{name} prompt {i} (held {held}): rel-L2 {err}"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Device against the reference pipeline on the files of `scripts/textenc_reference.py`
    /// (`OJAS_TE_REF`, `OJAS_TE_TOKENIZER`), streamed and with the layers held.
    #[test]
    #[ignore = "needs a CUDA device, OJAS_TE_REF and OJAS_TE_TOKENIZER"]
    fn encoders_match_the_reference() {
        let (Ok(dir), Ok(tokenizer)) = (std::env::var("OJAS_TE_REF"), std::env::var("OJAS_TE_TOKENIZER")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let qwen = QwenTokenizer::open(&tokenizer).unwrap();
        let mut wrong = Vec::new();
        // the Qwen3.5 and Qwen2.5-VL targets have a test of their own
        let files = Target::ALL.map(|t| (t, t.name())).into_iter().filter(|(t, _)| !matches!(t, Target::Moss | Target::QwenImage | Target::QwenImageEdit)).chain([(Target::Flux1, "flux1-f16")]);
        for (target, name) in files {
            let mut e = TextEncoder::open(&format!("{dir}/{name}.safetensors")).unwrap();
            let spiece = e.is_umt5().then(|| {
                if e.has_spiece() {
                    e.spiece().unwrap()
                } else {
                    ojas_diffusion::textenc::weights::Weights::spiece_file(&format!("{dir}/t5.spiece.model")).unwrap()
                }
            });
            let tokenizer = spiece.as_ref().map_or(Tokenizer::Qwen(&qwen), Tokenizer::Umt5);
            let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap()).unwrap();
            let outputs = SafeTensors::open(&format!("{dir}/{name}.out.safetensors")).unwrap();
            for held in [false, true] {
                if held {
                    let layers = ltx.hold_text_layers(&mut e, u64::MAX).unwrap();
                    eprintln!("{name}: {layers} layers held");
                }
                for (i, case) in cases.as_array().unwrap().iter().enumerate() {
                    let Ok(want) = outputs.f32(&format!("out{i}")) else { continue };
                    let p = prompt(target, &tokenizer, case["prompt"].as_str().unwrap()).unwrap();
                    let (got, _) = ltx.encode_prompt(&e, target, &p).unwrap();
                    assert_eq!(got.len(), want.len(), "{name} prompt {i}");
                    let err = rel_l2(&got, &want);
                    eprintln!("{name} prompt {i}: {} tokens, rel-L2 {err:.2e}", p.ids.len());
                    if !(err < 2e-2) {
                        wrong.push(format!("{name} prompt {i} (held {held}): rel-L2 {err}"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Device against the reference pipeline for Qwen3.5 (MOSS-Image) and Qwen2.5-VL (Qwen-Image, Qwen-Image-Edit; text only), on
    /// the files of `scripts/textenc_reference_qwen.py` (`OJAS_TE_REF_QWEN`; `OJAS_TE_COMFY_ENCODERS` is the reference pipeline's
    /// the reference implementation, streamed and with the layers held.
    #[test]
    #[ignore = "needs a CUDA device, OJAS_TE_REF_QWEN and OJAS_TE_COMFY_ENCODERS"]
    fn qwen_family_matches_comfyui() {
        let (Ok(dir), Ok(encoders)) = (std::env::var("OJAS_TE_REF_QWEN"), std::env::var("OJAS_TE_COMFY_ENCODERS")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let mut wrong = Vec::new();
        for (target, file, vocabulary) in [(Target::Moss, "moss-image", "qwen35_tokenizer"), (Target::QwenImage, "qwen-image", "qwen25_tokenizer"), (Target::QwenImageEdit, "qwen-image", "qwen25_tokenizer")] {
            let name = target.name();
            let qwen = QwenTokenizer::open(&format!("{encoders}/{vocabulary}")).unwrap();
            let mut e = TextEncoder::open(&format!("{dir}/{file}.safetensors")).unwrap();
            let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap()).unwrap();
            let outputs = SafeTensors::open(&format!("{dir}/{name}.out.safetensors")).unwrap();
            for held in [false, true] {
                if held {
                    let layers = ltx.hold_text_layers(&mut e, u64::MAX).unwrap();
                    eprintln!("{name}: {layers} layers held");
                }
                for (i, case) in cases.as_array().unwrap().iter().enumerate() {
                    let want = outputs.f32(&format!("out{i}")).unwrap();
                    let p = prompt(target, &Tokenizer::Qwen(&qwen), case["prompt"].as_str().unwrap()).unwrap();
                    let (got, _) = ltx.encode_prompt(&e, target, &p).unwrap();
                    assert_eq!(got.len(), want.len(), "{name} prompt {i}");
                    let err = rel_l2(&got, &want);
                    eprintln!("{name} prompt {i} (held {held}): {} tokens, rel-L2 {err:.2e}", p.ids.len());
                    if !(err < 2e-2) {
                        wrong.push(format!("{name} prompt {i} (held {held}): rel-L2 {err}"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The Qwen2.5-VL vision tower and the encoder with pictures on the device against the reference pipeline's, on the files of
    /// `scripts/textenc_reference_qwen.py` (`qwen-image-vl.*`).
    #[test]
    #[ignore = "needs a CUDA device, OJAS_TE_REF_QWEN and OJAS_TE_COMFY_ENCODERS"]
    fn qwen_pictures_match_comfyui() {
        let (Ok(dir), Ok(encoders)) = (std::env::var("OJAS_TE_REF_QWEN"), std::env::var("OJAS_TE_COMFY_ENCODERS")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let tokenizer = QwenTokenizer::open(&format!("{encoders}/qwen25_tokenizer")).unwrap();
        let mut e = TextEncoder::open(&format!("{dir}/qwen-image-vl.safetensors")).unwrap();
        let io = SafeTensors::open(&format!("{dir}/qwen-image-vl.out.safetensors")).unwrap();
        let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/qwen-image-vl.json")).unwrap()).unwrap();
        let d = e.shape().d;
        for held in [false, true] {
            if held {
                ltx.hold_text_layers(&mut e, u64::MAX).unwrap();
            }
            let mut towers = Vec::new();
            for i in 0..2 {
                let grid: Vec<usize> = io.f32(&format!("vision{i}.grid")).unwrap().iter().map(|&v| v as usize).collect();
                let grid = [grid[0], grid[1], grid[2]];
                let rows = ltx.encode_vision25(&e, &io.f32(&format!("vision{i}.patches")).unwrap(), grid).unwrap();
                let want = io.f32(&format!("vision{i}.rows")).unwrap();
                assert_eq!(rows.len(), want.len());
                let err = rel_l2(&rows, &want);
                eprintln!("vision tower {i} (held {held}): grid {grid:?}, rel-L2 {err:.2e}");
                assert!(err < 2e-2, "tower {i}: {err}");
                towers.push((rows, grid));
            }
            for case in cases.as_array().unwrap() {
                let name = case["name"].as_str().unwrap();
                let which: Vec<usize> = case["pictures"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let target = if case["plus"].as_bool().unwrap() { Target::QwenImageEdit } else { Target::QwenImage };
                let sizes: Vec<usize> = which.iter().map(|&j| towers[j].0.len() / d).collect();
                let (p, places) = ojas_diffusion::textenc::prompt_with_pictures(target, &tokenizer, case["text"].as_str().unwrap(), &sizes).unwrap();
                let pictures: Vec<Picture> = which.iter().zip(&places).map(|(&j, &index)| Picture { index, rows: towers[j].0.clone(), grid: towers[j].1, deepstack: Vec::new() }).collect();
                let (got, _) = ltx.encode_prompt_pictures(&e, target, &p, &pictures).unwrap();
                let want = io.f32(&format!("{name}.out")).unwrap();
                assert_eq!(got.len(), want.len(), "{name}");
                let err = rel_l2(&got, &want);
                eprintln!("{name} (held {held}): {} rows, rel-L2 {err:.2e}", p.rows);
                assert!(err < 2e-2, "{name}: {err}");
            }
        }
    }

    /// The released UMT5 file against the reference pipeline's output on it (`tools/wan/dump_umt5.py`):
    /// `OJAS_TE_FILE` is the encoder file, `OJAS_TE_REF` the script's output directory.
    #[test]
    #[ignore = "needs a CUDA device, the released UMT5 file and the dump of tools/wan/dump_umt5.py"]
    fn released_umt5_matches_comfyui() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_TE_FILE"), std::env::var("OJAS_TE_REF")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let mut e = TextEncoder::open(&file).unwrap();
        assert!(e.is_umt5());
        // with OJAS_TE_HOLD_GB=8 the file is read once, not once a prompt
        if let Some(gb) = std::env::var("OJAS_TE_HOLD_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
            let held = ltx.hold_text_layers(&mut e, (gb * 1e9) as u64).unwrap();
            eprintln!("{held} layers held");
        }
        let spiece = e.spiece().unwrap();
        let tokenizer = Tokenizer::Umt5(&spiece);
        // OJAS_TE_SUFFIX=.fp32 picks the dump whose weights were widened to f32, not f16
        let suffix = std::env::var("OJAS_TE_SUFFIX").unwrap_or_default();
        let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/wan{suffix}.json")).unwrap()).unwrap();
        let outputs = SafeTensors::open(&format!("{dir}/wan{suffix}.out.safetensors")).unwrap();
        let mut wrong = Vec::new();
        for (i, case) in cases.as_array().unwrap().iter().enumerate() {
            let want = outputs.f32(&format!("out{i}")).unwrap();
            let p = prompt(Target::Wan, &tokenizer, case["prompt"].as_str().unwrap()).unwrap();
            let ids: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            assert_eq!(&ids[..p.real], &p.ids[..], "prompt {i}: token ids");
            let clock = std::time::Instant::now();
            let (got, width) = ltx.encode_prompt(&e, Target::Wan, &p).unwrap();
            let took = clock.elapsed();
            // The reference pipeline keeps the rows of the padding that exist; the target says how many
            let rows = want.len() / width;
            let err = rel_l2(&got[..want.len().min(got.len())], &want);
            eprintln!("prompt {i}: {} tokens, {rows} rows ({} ours), rel-L2 {err:.2e}, {took:.2?}", p.ids.len(), got.len() / width);
            if std::env::var_os("OJAS_TE_ROWS").is_some() {
                // where the error sits: per row, and in the columns with the most of it
                let total: f64 = got.iter().zip(&want).map(|(a, b)| f64::from(a - b).powi(2)).sum();
                let mut by_row: Vec<(usize, f64)> = (0..rows).map(|r| (r, (0..width).map(|c| f64::from(got[r * width + c] - want[r * width + c]).powi(2)).sum::<f64>() / total)).collect();
                let mut by_col: Vec<(usize, f64)> = (0..width).map(|c| (c, (0..rows).map(|r| f64::from(got[r * width + c] - want[r * width + c]).powi(2)).sum::<f64>() / total)).collect();
                by_row.sort_by(|a, b| b.1.total_cmp(&a.1));
                by_col.sort_by(|a, b| b.1.total_cmp(&a.1));
                eprintln!("  share of the squared error, top rows {:?}, top columns {:?}", &by_row[..5], &by_col[..5]);
            }
            if got.len() < want.len() || !(err < 1e-2) {
                wrong.push(format!("prompt {i}: {} values for {}, rel-L2 {err}", got.len(), want.len()));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Time one prompt on a real encoder file: `OJAS_TE_FILE`, `OJAS_TE_TARGET` (a target's
    /// name), `OJAS_TE_TOKENIZER`; `OJAS_TE_HOLD_GB` keeps layers on the device.
    #[test]
    #[ignore = "needs a CUDA device and an encoder file"]
    fn real_encoder_runs() {
        let (Ok(file), Ok(target)) = (std::env::var("OJAS_TE_FILE"), std::env::var("OJAS_TE_TARGET")) else { return };
        let target = Target::from_name(&target).expect("a target name");
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let mut e = TextEncoder::open(&file).unwrap();
        let spiece = e.is_umt5().then(|| e.spiece().unwrap());
        let qwen = std::env::var("OJAS_TE_TOKENIZER").ok().map(|d| QwenTokenizer::open(&d).unwrap());
        let tokenizer = spiece.as_ref().map_or_else(|| Tokenizer::Qwen(qwen.as_ref().expect("OJAS_TE_TOKENIZER")), Tokenizer::Umt5);
        if let Ok(gb) = std::env::var("OJAS_TE_HOLD_GB") {
            let layers = ltx.hold_text_layers(&mut e, (gb.parse::<f64>().unwrap() * 1e9) as u64).unwrap();
            eprintln!("{layers} layers held");
        }
        let p = prompt(target, &tokenizer, "A red ceramic mug on a wooden table, steam rising, soft window light").unwrap();
        for _ in 0..3 {
            let clock = std::time::Instant::now();
            let (out, width) = ltx.encode_prompt(&e, target, &p).unwrap();
            assert!(out.iter().all(|v| v.is_finite()));
            let rms = (out.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / out.len() as f64).sqrt();
            eprintln!("{} tokens -> {} x {width}, rms {rms:.3}, {:.2?}", p.ids.len(), p.rows, clock.elapsed());
        }
    }

    fn minimax_file() -> Option<(String, String)> {
        let dir = std::env::var("OJAS_TE_REF").ok()?;
        Some((format!("{dir}/minimax-h3.safetensors"), dir))
    }

    /// No card needed: what a device budget holds.
    #[test]
    fn the_budget_decides_how_many_layers_stay() {
        let Some((file, _)) = minimax_file() else { return };
        let e = TextEncoder::open(&file).unwrap();
        let layers = e.weights.shape.layers;
        let rows = 64;
        let all = e.plan_hold(u64::MAX, rows).unwrap();
        assert_eq!(all.layers, layers);
        // the least budget streams every layer; each layer more that fits is held
        let least = e.plan_hold(all.peak, rows).unwrap();
        assert_eq!(least, all);
        let mut last = None;
        for budget in (0..=all.peak).step_by((all.peak / 64).max(1) as usize) {
            match e.plan_hold(budget, rows) {
                Ok(plan) => {
                    assert!(plan.peak <= budget, "{plan:?} over {budget}");
                    assert!(plan.layers >= last.unwrap_or(0), "fewer layers held for more room");
                    last = Some(plan.layers);
                }
                Err(err) => assert!(last.is_none(), "{err:#}"),
            }
        }
        assert_eq!(last, Some(layers));
        let message = format!("{:#}", e.plan_hold(1 << 20, rows).unwrap_err());
        assert!(message.contains("under the least"), "{message}");
        // more tokens, more activations: the same budget holds no more layers
        let wide = e.plan_hold(all.peak, 600);
        assert!(wide.is_err() || wide.unwrap().layers <= layers);
    }

    /// A budget that holds some layers and streams the rest gives the same states as holding
    /// all of them or none (`OJAS_TE_REF`, `OJAS_TE_TOKENIZER`).
    #[test]
    #[ignore = "needs a CUDA device, OJAS_TE_REF and OJAS_TE_TOKENIZER"]
    fn a_bounded_budget_streams_the_rest() {
        let (Some((file, _)), Ok(tokenizer)) = (minimax_file(), std::env::var("OJAS_TE_TOKENIZER")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let qwen = QwenTokenizer::open(&tokenizer).unwrap();
        let mut e = TextEncoder::open(&file).unwrap();
        let target = Target::MiniMaxH3;
        let p = prompt(target, &Tokenizer::Qwen(&qwen), "A red ceramic mug on a wooden table, steam rising, soft window light").unwrap();
        let rss = || std::fs::read_to_string("/proc/self/status").unwrap().lines().find(|l| l.starts_with("RssFile:")).map(str::to_string).unwrap_or_default();
        let (none, _) = ltx.encode_prompt(&e, target, &p).unwrap();
        eprintln!("streamed only: {} after", rss());
        let all = e.plan_hold(u64::MAX, p.ids.len()).unwrap();
        // room for one layer held and one passing through
        let sizes: Vec<u64> = (0..e.weights.shape.layers).map(|i| e.layer_bytes(i).unwrap()).collect();
        let budget = sizes[0] + sizes.iter().max().unwrap() * 5 / 4 + e.activation_bytes(p.ids.len());
        let plan = ltx.hold_text_layers_within(&mut e, budget, p.ids.len()).unwrap();
        eprintln!("{} of {} layers held in {budget} bytes (peak {}, all held {})", plan.layers, e.weights.shape.layers, plan.peak, all.peak);
        assert!(plan.layers >= 1 && plan.layers < e.weights.shape.layers);
        let (some, _) = ltx.encode_prompt(&e, target, &p).unwrap();
        ltx.hold_text_layers(&mut e, u64::MAX).unwrap();
        let (every, _) = ltx.encode_prompt(&e, target, &p).unwrap();
        assert!(none == some && some == every, "the states depend on what is held");
    }

    /// The card's number for the memory of the tiny 50-layer MiniMax encoder under three budgets, against
    /// the plan's computed bound (`OJAS_TE_REF`, `OJAS_TE_TOKENIZER`). The counter is the whole card's, so
    /// another user's allocations show in it: each configuration runs five times, the least peak counts.
    /// This process's device memory in bytes as the driver's own tool reports it (`nvidia-smi`, the card's counter).
    fn process_used() -> Option<u64> {
        let out = std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        text.lines().find_map(|l| {
            let (pid, mb) = l.split_once(',')?;
            (pid.trim() == std::process::id().to_string()).then(|| mb.trim().parse::<u64>().ok().map(|m| m << 20)).flatten()
        })
    }

    #[test]
    #[ignore = "needs a CUDA device, OJAS_TE_REF and OJAS_TE_TOKENIZER"]
    fn the_peak_memory_is_measured_on_the_card() {
        let (Some((file, _)), Ok(tokenizer)) = (minimax_file(), std::env::var("OJAS_TE_TOKENIZER")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let qwen = QwenTokenizer::open(&tokenizer).unwrap();
        let mut e = TextEncoder::open(&file).unwrap();
        let target = Target::MiniMaxH3;
        let p = prompt(target, &Tokenizer::Qwen(&qwen), "A red ceramic mug on a wooden table, steam rising, soft window light").unwrap();
        let layers = e.weights.shape.layers;
        let sizes: Vec<u64> = (0..layers).map(|i| e.layer_bytes(i).unwrap()).collect();
        let rows = p.ids.len();
        let all = e.plan_hold(u64::MAX, rows).unwrap();
        let one = sizes[0] + sizes.iter().max().unwrap() * 5 / 4 + e.activation_bytes(rows);
        // warm up: kernels compile and the allocator settles
        let (reference, _) = ltx.encode_prompt(&e, target, &p).unwrap();
        for (name, budget) in [("none held", 0u64), ("one held", one), ("all held", u64::MAX)] {
            e.release();
            let plan = if budget == 0 { None } else { Some(ltx.hold_text_layers_within(&mut e, budget, rows).unwrap()) };
            let mut deltas = Vec::new();
            let mut starts = Vec::new();
            ltx.measure_text_vram(true);
            let before = process_used();
            for _ in 0..5 {
                let (got, _) = ltx.encode_prompt(&e, target, &p).unwrap();
                let (base, peak) = ltx.text_vram_peak().unwrap();
                assert!(got == reference, "{name}: the states changed");
                deltas.push(peak.saturating_sub(base));
                starts.push(base);
            }
            let after = process_used();
            ltx.measure_text_vram(false);
            eprintln!("{name}: the process's memory by nvidia-smi: {:?} MB before, {:?} MB after five runs (the pool kept every freed block)", before.map(|b| b >> 20), after.map(|b| b >> 20));
            deltas.sort_unstable();
            eprintln!(
                "{name}: {} layers held, card in use at the start {:.1} MB (all of it counts, the context included), peak over the start {:.1} MB (least of five; all five {:?} MB), the plan's bound for the run {:.1} MB",
                plan.as_ref().map_or(0, |pl| pl.layers),
                starts.iter().min().copied().unwrap_or(0) as f64 / 1e6,
                deltas[0] as f64 / 1e6,
                deltas.iter().map(|d| (*d as f64 / 1e6).round()).collect::<Vec<_>>(),
                plan.as_ref().map_or(0, |pl| pl.peak) as f64 / 1e6
            );
        }
        eprintln!("all held: the plan's peak {:.1} MB", all.peak as f64 / 1e6);
    }

    /// MiniMax-H3 with pictures on the card, and the prompt cache (`OJAS_MINIMAX_VISION_REF`, the folder
    /// `tools/minimax/vision_reference.py` wrote).
    #[test]
    #[ignore = "needs a CUDA device and OJAS_MINIMAX_VISION_REF"]
    fn minimax_pictures_match_comfyui_on_the_card() {
        let Ok(dir) = std::env::var("OJAS_MINIMAX_VISION_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let file = format!("{dir}/weights.safetensors");
        let e = TextEncoder::open(&file).unwrap();
        let d = e.weights.shape.d;
        let io = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
        let cache = PromptCache::new(std::env::temp_dir().join(format!("ojas-pe-card-{}", std::process::id())));
        for name in ["fl2va", "ref2va"] {
            let c = &cases[name];
            let (mut ids, mut pictures) = (Vec::new(), Vec::new());
            for id in c["ids"].as_array().unwrap() {
                let id = id.as_i64().unwrap();
                if id >= 0 {
                    ids.push(id as u32);
                    continue;
                }
                let i = pictures.len();
                let g: Vec<usize> = c["pictures"][i]["grid"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let key = |s: &str| format!("{name}.pic{i}.{s}");
                let rows = io.f32(&key("merged")).unwrap();
                let deepstack = (0..3).map(|j| io.f32(&key(&format!("deepstack{j}"))).unwrap()).collect();
                let size = rows.len() / d;
                pictures.push(Picture { index: ids.len(), rows, grid: [g[0], g[1], g[2]], deepstack });
                ids.extend(std::iter::repeat(151643).take(size));
            }
            let want = io.f32(&format!("{name}.out")).unwrap();
            let clock = std::time::Instant::now();
            let (got, cached) = ltx.encode_minimax(&e, &ids, &pictures, Some((&cache, &file))).unwrap();
            let first = clock.elapsed();
            assert!(!cached);
            let err = rel_l2(&got.values, &want);
            eprintln!("MiniMax encoder with pictures on the card, {name} ({} tokens): rel-L2 {err:.2e}, {first:.2?}", ids.len());
            assert!(err < 2e-2, "{err}");
            let tags: Vec<f32> = got.tags.iter().map(|&t| f32::from(t)).collect();
            assert_eq!(tags, io.f32(&format!("{name}.tags")).unwrap());
            let clock = std::time::Instant::now();
            let (again, cached) = ltx.encode_minimax(&e, &ids, &pictures, Some((&cache, &file))).unwrap();
            eprintln!("  the same prompt again: cached {cached}, {:.2?}", clock.elapsed());
            assert!(cached && again == got);
        }
    }
}
