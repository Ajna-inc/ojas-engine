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
use ojas_diffusion::textenc::weights::{Kind, Weights};
use ojas_diffusion::textenc::cache::{Entry, Key, PromptCache};
use ojas_diffusion::textenc::{arrange, mrope_positions, relative_bias, rotary, rotary_mrope, token_tags, weigh, Picture, Prompt, Target, EPS, MAX_TOKENS, MROPE_SECTIONS};
use ojas_tokenize::Unigram;

use crate::ltx::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::CuBuf;

/// `act_m`'s `gelu_pytorch_tanh`.
const GELU_TANH: u32 = 1;
const LINEARS: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];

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
    /// q, k, v, o, gate, up, down
    lin: [Matrix; 7],
    /// UMT5's relative position table, `[32][heads]`.
    bias: Option<Vec<f32>>,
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
        let weights = Weights::open(path)?;
        // SAFETY: a model file, read only, that nothing rewrites while it is in use
        let file = unsafe { memmap2::Mmap::map(&std::fs::File::open(path)?) }.with_context(|| format!("mapping {path}"))?;
        Ok(TextEncoder { weights, file, held: Vec::new() })
    }

    pub fn is_umt5(&self) -> bool {
        self.weights.umt5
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
        for which in LINEARS {
            let name = self.weights.linear(i, which);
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
        Ok(Matrix { lin: GpuLin { w: Lin { w, n, k }, bias: None, lora: vec![] }, rotated })
    }

    fn te_layer(&self, e: &TextEncoder, i: usize) -> Result<Layer> {
        let w = &e.weights;
        let float = |name: &str| -> Result<CuBuf> { self.f32(&w.floats(name)?) };
        let [before_attention, before_ff] = w.norms(i);
        let head_norms = (!w.umt5)
            .then(|| -> Result<(CuBuf, CuBuf)> {
                let norm = |which: &str| w.floats(&format!("{}layers.{i}.self_attn.{which}_norm.weight", w.prefix));
                let scale = 1.0 / (w.shape.hd as f32).sqrt();
                let q: Vec<f32> = norm("q")?.iter().map(|v| v * scale).collect();
                Ok((self.f32(&q)?, self.f32(&norm("k")?)?))
            })
            .transpose()?;
        let m = |which: &str| self.te_matrix(e, &w.linear(i, which));
        Ok(Layer {
            before_attention: float(&before_attention)?,
            before_ff: float(&before_ff)?,
            head_norms,
            lin: [m("q")?, m("k")?, m("v")?, m("o")?, m("gate")?, m("up")?, m("down")?],
            bias: w.umt5.then(|| w.floats(&w.relative_bias(i))).transpose()?,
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
        let pe = (!e.weights.umt5)
            .then(|| -> Result<[(CuBuf, CuBuf); 2]> {
                let (cos, sin) = if pictures.is_empty() { rotary(rows, s.hd, target.rope_theta()) } else { rotary_mrope(&mrope_positions(pictures, rows), s.hd, target.rope_theta(), MROPE_SECTIONS) };
                let table = |heads: usize| -> Result<(CuBuf, CuBuf)> {
                    let tile = |t: &[f32]| -> Vec<f32> { t.chunks_exact(s.hd / 2).flat_map(|row| row.repeat(heads)).collect() };
                    Ok((self.f32(&tile(&cos))?, self.f32(&tile(&sin))?))
                };
                Ok([table(s.heads)?, table(s.kv_heads)?])
            })
            .transpose()?;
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
            let [to_q, to_k, to_v, to_o, to_gate, to_up, to_down] = &l.lin;
            let h = self.te_rms(&x, &l.before_attention, d, rows)?;
            let mut q = self.te_mm(&h, to_q, rows)?;
            let mut k = self.te_mm(&h, to_k, rows)?;
            let v = self.te_mm(&h, to_v, rows)?;
            if let (Some((qn, kn)), Some(pe)) = (&l.head_norms, &pe) {
                q = self.te_rms(&q, qn, s.hd, rows * s.heads)?;
                k = self.te_rms(&k, kn, s.hd, rows * s.kv_heads)?;
                for (buf, (cos, sin), heads) in [(&q, &pe[0], s.heads), (&k, &pe[1], s.kv_heads)] {
                    let total = rows * heads * s.hd / 2;
                    self.k("dit_rope_split", &[(buf, 0), (cos, 0), (sin, 0)], &[heads as u32, s.hd as u32, rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                }
            }
            let bias = l.bias.as_ref().map(|t| self.f32(&relative_bias(t, s.heads, rows))).transpose()?;
            let out = self.alloc(rows * inner)?;
            let causal = !e.weights.umt5;
            let consts = [s.hd, s.heads, s.kv_heads, rows, real, usize::from(causal), usize::from(bias.is_some())].map(|v| v as u32);
            self.k("te_attention", &[(&q, 0), (&k, 0), (&v, 0), (bias.as_ref().unwrap_or(&empty), 0), (&out, 0)], &consts, [rows as u32, s.heads as u32, 1], [256, 1, 1])?;
            let o = self.te_mm(&out, to_o, rows)?;
            self.te_add(&x, &o, rows * d)?;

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
            // only UMT5's output is normalized
            let last = if e.weights.umt5 {
                let w = self.f32(&e.weights.floats("encoder.final_layer_norm.weight")?)?;
                self.te_rms(&x, &w, d, rows)?
            } else {
                x
            };
            states.push(self.download(&last, rows * d)?);
        }
        Ok(states)
    }

    /// What `target`'s model is given for `p`: `[p.rows][width]`, and the width.
    pub fn encode_prompt(&self, e: &TextEncoder, target: Target, p: &Prompt) -> Result<(Vec<f32>, usize)> {
        ensure!(e.weights.umt5 == target.is_t5(), "{} does not run on this encoder", target.name());
        let taps = target.taps(e.weights.shape.layers)?;
        let states = self.te_run(e, target, &p.ids, p.real, &taps, &[])?;
        let d = e.weights.shape.d;
        let mut out = arrange(p, &states, d);
        if let Some(weights) = &p.weights {
            let (ids, real) = ojas_diffusion::textenc::empty_ids(target, p);
            let empty = self.te_run(e, target, &ids, real, &taps, &[])?;
            ojas_diffusion::textenc::weigh_for(target, &mut out, weights, &empty[0], d);
        }
        Ok((out, taps.len() * d))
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

    /// Device against the reference implementation on the files of `scripts/textenc_reference.py`
    /// (`OJAS_TE_REF`, `OJAS_TE_TOKENIZER`), streamed and with the layers held.
    #[test]
    #[ignore = "needs a CUDA device, OJAS_TE_REF and OJAS_TE_TOKENIZER"]
    fn encoders_match_the_reference() {
        let (Ok(dir), Ok(tokenizer)) = (std::env::var("OJAS_TE_REF"), std::env::var("OJAS_TE_TOKENIZER")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::for_wan(&mut gpu).unwrap();
        let qwen = QwenTokenizer::open(&tokenizer).unwrap();
        let mut wrong = Vec::new();
        let files = Target::ALL.map(|t| (t, t.name())).into_iter().chain([(Target::Flux1, "flux1-f16")]);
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

    /// The released UMT5 file against the reference implementation's output on it (`tools/wan/dump_umt5.py`):
    /// `OJAS_TE_FILE` is the encoder file, `OJAS_TE_REF` the script's output directory.
    #[test]
    #[ignore = "needs a CUDA device, the released UMT5 file and the dump of tools/wan/dump_umt5.py"]
    fn released_umt5_matches_reference() {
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
            // The reference implementation keeps the rows of the padding that exist; the target says how many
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
    fn minimax_pictures_match_reference_on_the_card() {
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
