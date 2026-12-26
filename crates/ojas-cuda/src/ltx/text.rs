//! The text encoder: Gemma 4 12B (unified), every layer's hidden state, and the dual linear
//! projection to the two connector widths. Weights are int8 with a scale per output row and
//! a Hadamard rotation of the input; the device repacks them to Q8_0 blocks, which run
//! through the shared GEMM, and one layer is on the device at a time.

use anyhow::{ensure, Context, Result};
use ojas_formats::safetensors::SafeIndex;
use ojas_tokenize::tokenizer::Bpe;

use super::{GpuLin, LtxGpu};
use crate::qwen35::{blocks, Lin, Repr};
use crate::CuBuf;

const D: usize = 3840;
const LAYERS: usize = 48;
const HEADS: usize = 16;
const EPS: f32 = 1e-6;
const BOS: usize = 2;
/// keys a sliding-attention layer reaches back to, itself included
const WINDOW: usize = 1024;
const VIDEO: usize = 4096;
const AUDIO: usize = 2048;

fn bf16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect()
}

/// The encoder file, mapped, and its tokenizer. A layer's weights go to the device straight
/// from the mapping and are repacked there, so none of them is held in process memory: while
/// the system's file cache has the file, a layer costs a copy and no disk.
pub struct TextEncoder {
    pub(super) st: SafeIndex,
    pub(super) bpe: Bpe,
    file: memmap2::Mmap,
    path: String,
}

impl TextEncoder {
    pub fn open(path: &str) -> Result<TextEncoder> {
        let st = SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?;
        let bpe = tokenizer(&st)?;
        // SAFETY: a model file, read only, that nothing rewrites while it is in use
        let file = unsafe { memmap2::Mmap::map(&std::fs::File::open(path)?) }.with_context(|| format!("mapping {path}"))?;
        Ok(TextEncoder { st, bpe, file, path: path.to_string() })
    }

    /// A tensor's bytes in the mapping.
    fn mapped(&self, name: &str) -> Result<&[u8]> {
        let (_, span) = self.st.span(name)?;
        self.file.get(span).with_context(|| format!("{name} ends past the file"))
    }

    /// Read the file through once, in order, so the first prompt finds it in the file cache.
    pub fn warm(&self) -> Result<()> {
        std::io::copy(&mut std::fs::File::open(&self.path)?, &mut std::io::sink())?;
        Ok(())
    }

    pub(super) fn floats(&self, name: &str) -> Result<Vec<f32>> {
        Ok(bf16(&self.st.read_raw(name)?))
    }
}

fn tokenizer(st: &SafeIndex) -> Result<Bpe> {
    let j: serde_json::Value = serde_json::from_slice(&st.read_raw("tokenizer_json")?)?;
    let model = &j["model"];
    let vocab = model["vocab"].as_object().context("tokenizer has no vocabulary")?;
    let mut tokens = vec![String::new(); vocab.len()];
    for (text, id) in vocab {
        let id = id.as_u64().context("bad token id")? as usize;
        ensure!(id < tokens.len(), "token id {id} outside the vocabulary");
        tokens[id] = text.clone();
    }
    let merges = model["merges"]
        .as_array()
        .context("tokenizer has no merges")?
        .iter()
        .map(|m| {
            let pair = match m.as_array() {
                Some(a) => a.first().and_then(|a| a.as_str()).zip(a.get(1).and_then(|b| b.as_str())),
                None => m.as_str().and_then(|s| s.split_once(' ')),
            };
            pair.map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge")
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Bpe::gemma4(tokens, &merges))
}

/// Head width of a sliding-window layer and of a full-window one.
const HEAD: [usize; 2] = [256, 512];

/// One layer's weights on the device.
pub(super) struct Layer {
    /// attends over the whole sequence, with the other rotary base
    pub global: bool,
    /// hidden width
    pub d: usize,
    /// query heads, and key heads
    pub heads: usize,
    pub kv_heads: usize,
    /// keys a query reaches back to, itself included
    pub window: usize,
    /// input, q, k, after attention, before and after the feed-forward
    pub norms: [CuBuf; 6],
    pub q: GpuLin,
    /// None where the layer reads an earlier layer's keys and values
    pub k: Option<GpuLin>,
    /// None where V is the raw K projection
    pub v: Option<GpuLin>,
    pub o: GpuLin,
    pub gate: GpuLin,
    pub up: GpuLin,
    pub down: GpuLin,
    /// per-layer input: gate, projection, norm
    pub ple: Option<(GpuLin, GpuLin, CuBuf)>,
    pub scale: f32,
}

/// One layer's keys and values, `[capacity][key heads][head width]`.
pub(super) struct Cache {
    k: CuBuf,
    v: CuBuf,
    capacity: usize,
}

/// `(cos, sin)` for queries and for keys.
struct Rotation {
    q: (CuBuf, CuBuf),
    kv: (CuBuf, CuBuf),
}

/// A run of tokens: where it starts, and what every layer needs to know about that.
pub(super) struct Positions {
    pub pos: usize,
    pub rows: usize,
    block: (usize, usize),
    /// sliding, then full-window
    rot: [Rotation; 2],
}

impl LtxGpu<'_> {
    pub(super) fn int8_lin(&self, e: &TextEncoder, name: &str) -> Result<GpuLin> {
        let st = &e.st;
        let weight = format!("{name}.weight");
        let s = st.shape(&weight)?.to_vec();
        ensure!(s.len() == 2 && s[1] % 256 == 0 && st.dtype(&weight)? == "I8", "{weight}: {s:?} is not a rotated int8 matrix");
        let (n, k) = (s[0], s[1]);
        let raw = self.gpu.upload_bytes(e.mapped(&weight)?)?;
        let scale = self.gpu.upload_bytes(e.mapped(&format!("{name}.weight_scale"))?)?;
        let total = n * k / 32;
        let out = self.gpu.alloc_bytes(total * 34)?;
        let consts = [(k / 32) as u32, total as u32];
        self.k("na_q8_blocks", &[(&raw, 0), (&scale, 0), (&out, 0)], &consts, [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(GpuLin { w: Lin { w: Repr::Q80(out), n, k }, bias: None, lora: vec![] })
    }

    /// A BF16 `[n][k]` matrix as half.
    pub(super) fn half_lin(&self, e: &TextEncoder, name: &str, n: usize, k: usize) -> Result<GpuLin> {
        ensure!(e.st.dtype(name)? == "BF16" && e.st.shape(name)? == [n, k], "{name}: not a BF16 {n}x{k}");
        let raw = self.gpu.upload_bytes(e.mapped(name)?)?;
        let out = self.gpu.alloc_bytes(n * k * 2)?;
        self.k("na_bf16_half", &[(&raw, 0), (&out, 0)], &[(n * k) as u32], [blocks(n * k, 256), 1, 1], [256, 1, 1])?;
        Ok(GpuLin { w: Lin { w: Repr::F16(out), n, k }, bias: None, lora: vec![] })
    }

    pub(super) fn weighted_rms(&self, x: &CuBuf, w: &CuBuf, d: usize, rows: usize) -> Result<CuBuf> {
        let out = self.alloc(rows * d)?;
        self.k("rmsnorm_m", &[(x, 0), (w, 0), (&out, 0)], &[d as u32, EPS.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    pub(super) fn sum_into(&self, x: &CuBuf, y: &CuBuf, total: usize) -> Result<()> {
        self.k("na_add", &[(x, 0), (y, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
    }

    /// Layer `i` of the encoder's model on the device.
    fn text_layer(&self, e: &TextEncoder, i: usize) -> Result<Layer> {
        // five sliding-window layers, then one over the whole prompt
        let global = i % 6 == 5;
        let p = format!("model.layers.{i}");
        let norm = |n: &str| -> Result<CuBuf> { self.f32(&e.floats(&format!("{p}.{n}.weight"))?) };
        let lin = |n: &str| self.int8_lin(e, &format!("{p}.{n}"));
        Ok(Layer {
            global,
            d: D,
            heads: HEADS,
            kv_heads: if global { 1 } else { 8 },
            window: if global { usize::MAX } else { WINDOW },
            norms: [norm("input_layernorm")?, norm("self_attn.q_norm")?, norm("self_attn.k_norm")?, norm("post_attention_layernorm")?, norm("pre_feedforward_layernorm")?, norm("post_feedforward_layernorm")?],
            q: lin("self_attn.q_proj")?,
            k: Some(lin("self_attn.k_proj")?),
            // the full-window layers take V from the unnormalised, unrotated K
            v: if global { None } else { Some(lin("self_attn.v_proj")?) },
            o: lin("self_attn.o_proj")?,
            gate: lin("mlp.gate_proj")?,
            up: lin("mlp.up_proj")?,
            down: lin("mlp.down_proj")?,
            ple: None,
            scale: e.floats(&format!("{p}.layer_scalar"))?[0],
        })
    }

    /// `x` through an int8 matrix, in the basis it was quantised in; one row takes the
    /// matrix-vector kernel.
    pub(super) fn text_mm(&self, x: &CuBuf, l: &GpuLin, rows: usize) -> Result<CuBuf> {
        let turned = self.turn(x, rows * l.w.k)?;
        let y = self.alloc(rows * l.w.n)?;
        match &l.w.w {
            Repr::Q80(w) if rows == 1 => {
                let half = self.gpu.alloc_bytes(l.w.k * 2)?;
                self.k("copy_f32_half", &[(&turned, 0), (&half, 0)], &[l.w.k as u32], [blocks(l.w.k, 256), 1, 1], [256, 1, 1])?;
                self.k("gemv_q8_0", &[(&half, 0), (w, 0), (&y, 0)], &[l.w.k as u32, l.w.n as u32, 0], [blocks(l.w.n, 8), 1, 1], [256, 1, 1])?;
            }
            _ => self.mm(&turned, l, &y, rows)?,
        }
        Ok(y)
    }

    /// The Hadamard rotation of every run of 256 values; its own inverse.
    pub(super) fn turn(&self, x: &CuBuf, total: usize) -> Result<CuBuf> {
        let turned = self.alloc(total)?;
        self.k("dit_hadamard256", &[(x, 0), (&turned, 0)], &[], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        Ok(turned)
    }

    /// One layer over the tokens `at`; `x` changes in place. `cache` is this layer's, or the
    /// one it reads. `per_layer` holds `[rows][width]` of per-layer input.
    pub(super) fn run_layer(&self, l: &Layer, x: &CuBuf, at: &Positions, cache: &Cache, per_layer: Option<&CuBuf>) -> Result<()> {
        let (rows, pos, d) = (at.rows, at.pos, l.d);
        let (hd, kv_heads) = (HEAD[usize::from(l.global)], l.kv_heads);
        let [input, q_norm, k_norm, post_attention, pre_ff, post_ff] = &l.norms;
        ensure!(pos + rows <= cache.capacity, "the sequence outgrew its cache");
        let rot = &at.rot[usize::from(l.global)];
        let turn = |buf: &CuBuf, heads: usize, (cs, sn): &(CuBuf, CuBuf)| -> Result<()> {
            let total = rows * heads * hd / 2;
            self.k("dit_rope_split", &[(buf, 0), (cs, 0), (sn, 0)], &[heads as u32, hd as u32, rows as u32], [blocks(total, 256), 1, 1], [256, 1, 1])
        };

        let h = self.weighted_rms(x, input, d, rows)?;
        let q = self.text_mm(&h, &l.q, rows)?;
        let q = self.weighted_rms(&q, q_norm, hd, rows * l.heads)?;
        turn(&q, l.heads, &rot.q)?;
        if let Some(to_k) = &l.k {
            let k = self.text_mm(&h, to_k, rows)?;
            let v = l.v.as_ref().map(|v| self.text_mm(&h, v, rows)).transpose()?;
            let ones = self.f32(&vec![1.0; hd])?;
            let v = self.weighted_rms(v.as_ref().unwrap_or(&k), &ones, hd, rows * kv_heads)?;
            let k = self.weighted_rms(&k, k_norm, hd, rows * kv_heads)?;
            turn(&k, kv_heads, &rot.kv)?;
            // the cache starts zeroed, so adding the new keys writes them
            let wide = kv_heads * hd;
            for (new, held) in [(&k, &cache.k), (&v, &cache.v)] {
                self.map("na_add", &[(held, (pos * wide * 4) as u64), (new, 0)], rows * wide)?;
            }
        }
        let out = self.alloc(rows * l.heads * hd)?;
        let window = l.window.min(cache.capacity);
        let consts = [hd, l.heads, kv_heads, window, pos, at.block.0, at.block.1].map(|v| v as u32);
        self.k("dit_causal_attention", &[(&q, 0), (&cache.k, 0), (&cache.v, 0), (&out, 0)], &consts, [rows as u32, l.heads as u32, 1], [256, 1, 1])?;
        let o = self.text_mm(&out, &l.o, rows)?;
        let o = self.weighted_rms(&o, post_attention, d, rows)?;
        self.sum_into(x, &o, rows * d)?;

        let h = self.weighted_rms(x, pre_ff, d, rows)?;
        let gate = self.text_mm(&h, &l.gate, rows)?;
        let up = self.text_mm(&h, &l.up, rows)?;
        let total = rows * l.gate.w.n;
        self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, super::ACT_GELU_TANH], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let hidden = self.alloc(total)?;
        self.k("dit_mul", &[(&gate, 0), (&up, 0), (&hidden, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let y = self.text_mm(&hidden, &l.down, rows)?;
        let y = self.weighted_rms(&y, post_ff, d, rows)?;
        self.sum_into(x, &y, rows * d)?;

        if let (Some((to_gate, project, norm)), Some(input)) = (&l.ple, per_layer) {
            let gate = self.text_mm(x, to_gate, rows)?;
            let total = rows * to_gate.w.n;
            self.k("act_m", &[(&gate, 0), (&gate, 0)], &[total as u32, super::ACT_GELU_TANH], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let gated = self.alloc(total)?;
            self.k("dit_mul", &[(&gate, 0), (input, 0), (&gated, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            let y = self.text_mm(&gated, project, rows)?;
            let y = self.weighted_rms(&y, norm, d, rows)?;
            self.sum_into(x, &y, rows * d)?;
        }
        if l.scale != 1.0 {
            self.k("dit_scale_clamp", &[(x, 0)], &[l.scale.to_bits(), f32::MIN.to_bits(), f32::MAX.to_bits(), (rows * d) as u32], [blocks(rows * d, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    /// Empty keys and values for `capacity` tokens of a layer.
    pub(super) fn cache(&self, l: &Layer, capacity: usize) -> Result<Cache> {
        let bytes = capacity * l.kv_heads * HEAD[usize::from(l.global)] * 4;
        Ok(Cache { k: self.gpu.alloc_bytes(bytes)?, v: self.gpu.alloc_bytes(bytes)?, capacity })
    }

    /// The rotations of `rows` tokens from position `pos`, for `heads` query heads and the
    /// key heads of both kinds of layer. Keys and queries in `block` see the whole of it (a
    /// picture's tokens).
    pub(super) fn positions(&self, pos: usize, rows: usize, block: (usize, usize), heads: usize, kv_heads: [usize; 2]) -> Result<Positions> {
        let table = |global: bool, heads: usize| -> Result<(CuBuf, CuBuf)> {
            let hd = HEAD[usize::from(global)];
            // split-half rotary; the full-window layers turn only the first quarter of the pairs
            let (theta, turning) = if global { (1.0e6f64, hd / 8) } else { (1.0e4, hd / 2) };
            let mut cs = Vec::with_capacity(rows * heads * hd / 2);
            let mut sn = Vec::with_capacity(rows * heads * hd / 2);
            for p in pos..pos + rows {
                let row: Vec<(f32, f32)> = (0..hd / 2)
                    .map(|j| {
                        let angle = if j < turning { p as f64 / theta.powf((2 * j) as f64 / hd as f64) } else { 0.0 };
                        (angle.cos() as f32, angle.sin() as f32)
                    })
                    .collect();
                for _ in 0..heads {
                    cs.extend(row.iter().map(|r| r.0));
                    sn.extend(row.iter().map(|r| r.1));
                }
            }
            Ok((self.f32(&cs)?, self.f32(&sn)?))
        };
        let rot = |global: bool| -> Result<Rotation> { Ok(Rotation { q: table(global, heads)?, kv: table(global, kv_heads[usize::from(global)])? }) };
        Ok(Positions { pos, rows, block, rot: [rot(false)?, rot(true)?] })
    }

    /// The prompt's features `[tokens][6144]`: what the connectors read.
    pub fn encode_text(&self, e: &TextEncoder, prompt: &str) -> Result<Vec<f32>> {
        let mut ids = vec![BOS];
        ids.extend(e.bpe.encode(prompt));
        let t = ids.len();
        ensure!(t <= 4096, "prompt of {t} tokens is too long");

        let scale = (D as f32).sqrt();
        let mut x0 = Vec::with_capacity(t * D);
        for &id in &ids {
            let row = e.st.read_slice("model.embed_tokens.weight", id * D * 2, D * 2)?;
            x0.extend(bf16(&row).iter().map(|v| v * scale));
        }
        let x = self.f32(&x0)?;
        let at = self.positions(0, t, (0, 0), HEADS, [8, 1])?;
        let mut states = Vec::with_capacity(LAYERS + 1);
        let weight = |n: &str| e.floats(n);
        for i in 0..LAYERS {
            states.push(self.download(&x, t * D)?);
            let layer = self.text_layer(e, i)?;
            self.run_layer(&layer, &x, &at, &self.cache(&layer, t)?, None)?;
        }
        let last = self.weighted_rms(&x, &self.f32(&weight("model.norm.weight")?)?, D, t)?;
        states.push(self.download(&last, t * D)?);

        // each layer's state of each token to unit RMS, the layers interleaved per channel
        let n = states.len();
        let mut features = vec![0.0f32; t * D * n];
        for (l, state) in states.iter().enumerate() {
            for (token, row) in state.chunks_exact(D).enumerate() {
                let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / D as f32 + EPS).sqrt();
                for (c, v) in row.iter().enumerate() {
                    features[(token * D + c) * n + l] = v * inv;
                }
            }
        }
        let project = |name: &str, width: usize| -> Result<Vec<f32>> {
            let prefix = format!("text_embedding_projection.{name}");
            let mut lin = self.half_lin(e, &format!("{prefix}.weight"), width, D * n)?;
            lin.bias = Some(self.f32(&weight(&format!("{prefix}.bias"))?)?);
            let gain = (width as f32 / D as f32).sqrt();
            let input: Vec<f32> = features.iter().map(|v| v * gain).collect();
            let y = self.alloc(t * width)?;
            self.mm(&self.f32(&input)?, &lin, &y, t)?;
            self.download(&y, t * width)
        };
        let video = project("video_aggregate_embed", VIDEO)?;
        let audio = project("audio_aggregate_embed", AUDIO)?;
        Ok(video.chunks_exact(VIDEO).zip(audio.chunks_exact(AUDIO)).flat_map(|(v, a)| v.iter().chain(a).copied()).collect())
    }
}

/// A file that holds LTX 2.3's two feature projections (`text_embedding_projection.*_aggregate_embed`): the one-file
/// checkpoint or a text-encoder file that carries them. The weights go to the device from the mapping for each prompt, so
/// none of them is held in process memory.
pub struct ProjectionFile {
    st: SafeIndex,
    file: memmap2::Mmap,
    /// the video width, the audio width, the inputs
    pub widths: (usize, usize, usize),
}

impl ProjectionFile {
    pub fn open(path: &str) -> Result<ProjectionFile> {
        let st = SafeIndex::open_file(path).with_context(|| format!("opening {path}"))?;
        let widths = ojas_diffusion::textenc::ltx::shapes(&st)?;
        // SAFETY: a model file, read only, that nothing rewrites while it is in use
        let file = unsafe { memmap2::Mmap::map(&std::fs::File::open(path)?) }.with_context(|| format!("mapping {path}"))?;
        Ok(ProjectionFile { st, file, widths })
    }

    fn mapped(&self, name: &str) -> Result<&[u8]> {
        let (_, span) = self.st.span(name)?;
        self.file.get(span).with_context(|| format!("{name} ends past the file"))
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        self.st.read_f32(name)
    }
}

impl LtxGpu<'_> {
    /// A `[n][k]` matrix of the projection file as half, from BF16, F16 or F32.
    fn projection_lin(&self, p: &ProjectionFile, name: &str, n: usize, k: usize) -> Result<GpuLin> {
        let weight = format!("{name}.weight");
        ensure!(p.st.shape(&weight)? == [n, k], "{weight}: not {n}x{k}");
        let out = match p.st.dtype(&weight)? {
            "BF16" => {
                let raw = self.gpu.upload_bytes(p.mapped(&weight)?)?;
                let out = self.gpu.alloc_bytes(n * k * 2)?;
                self.k("na_bf16_half", &[(&raw, 0), (&out, 0)], &[(n * k) as u32], [blocks(n * k, 256), 1, 1], [256, 1, 1])?;
                out
            }
            "F16" => self.gpu.upload_bytes(p.mapped(&weight)?)?,
            "F32" => {
                let half: Vec<u8> = p.floats(&weight)?.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
                self.gpu.upload_bytes(&half)?
            }
            other => anyhow::bail!("{weight} is {other}: only BF16, F16 and F32 projections are read"),
        };
        let mut lin = GpuLin { w: Lin { w: Repr::F16(out), n, k }, bias: None, lora: vec![] };
        lin.bias = Some(self.f32(&p.floats(&format!("{name}.bias"))?)?);
        Ok(lin)
    }

    /// LTX 2.3's feature extractor on the device: `states` `[rows][layers][width]` (the Gemma 3 states of the attended rows)
    /// to `[rows][video + audio]`, see `ojas_diffusion::textenc::ltx`.
    pub fn project_ltx(&self, p: &ProjectionFile, states: &[f32], rows: usize, layers: usize, width: usize) -> Result<Vec<f32>> {
        let (video, audio, k) = p.widths;
        ensure!(k == layers * width, "the projections read {k} values, the encoder gives {layers} states of {width}");
        ensure!(states.len() == rows * k && rows > 0, "{} values for {rows} rows of {k}", states.len());
        let x = ojas_diffusion::textenc::ltx::normalised(states, rows, layers, width);
        let mut parts = Vec::new();
        for (key, n) in [(ojas_diffusion::textenc::ltx::VIDEO_KEY, video), (ojas_diffusion::textenc::ltx::AUDIO_KEY, audio)] {
            let lin = self.projection_lin(p, key, n, k)?;
            let gain = ojas_diffusion::textenc::ltx::gain(n, width);
            let input: Vec<f32> = x.iter().map(|v| v * gain).collect();
            let y = self.alloc(rows * n)?;
            self.mm(&self.f32(&input)?, &lin, &y, rows)?;
            parts.push(self.download(&y, rows * n)?);
        }
        Ok(parts[0].chunks_exact(video).zip(parts[1].chunks_exact(audio)).flat_map(|(v, a)| v.iter().chain(a).copied()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_formats::safetensors::SafeTensors;

    /// `OJAS_LTX_TEXT` is the encoder file, `OJAS_LTX_DUMP` a folder with the reference's
    /// `text0.safetensors` / `text1.safetensors` for the two prompts below.
    #[test]
    #[ignore]
    fn text_features_match_the_reference() {
        let (Ok(file), Ok(dir)) = (std::env::var("OJAS_LTX_TEXT"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let encoder = TextEncoder::open(&file).unwrap();
        for (tag, prompt) in [("text1", "A red ceramic mug on a wooden table, steam rising, soft window light, static camera"), ("text0", "pc game, console game, video game, cartoon, childish, ugly")] {
            let want = SafeTensors::open(&format!("{dir}/{tag}.safetensors")).unwrap().f32("out").unwrap();
            let clock = std::time::Instant::now();
            let got = ltx.encode_text(&encoder, prompt).unwrap();
            eprintln!("{tag}: {} tokens (reference {}) in {:.1?}", got.len() / (VIDEO + AUDIO), want.len() / (VIDEO + AUDIO), clock.elapsed());
            assert_eq!(got.len(), want.len());
            let rel = |a: &[f32], b: &[f32]| {
                let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                (n / d).sqrt()
            };
            let e = rel(&got, &want);
            eprintln!("{tag}: rel-L2 {e:.5}");
        }
    }

    /// LTX 2.3's feature extractor and connectors on the card against the reference implementation's (`tools/ltx/text23_reference.py`: its folder
    /// is `OJAS_LTX23_TEXT_REF`, the one of `tools/gemma/reference.py` `OJAS_GEMMA_REF`); the Gemma states are the host
    /// reference's (checked against the reference implementation in `ojas-diffusion`, and on the card in `textenc`):
    /// `cargo test -p ojas-cuda --release --lib -- --ignored ltx23_text --nocapture`
    #[test]
    #[ignore]
    fn ltx23_text_features_and_connectors_match_reference_on_the_card() {
        use ojas_diffusion::ltx::LtxConfig;
        use ojas_diffusion::textenc::{prompt, reference, weights::Weights, Target, Tokenizer};
        let (Ok(dir), Ok(gemma)) = (std::env::var("OJAS_LTX23_TEXT_REF"), std::env::var("OJAS_GEMMA_REF")) else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let w = Weights::open(&format!("{gemma}/gemma3-all.safetensors")).unwrap();
        let tokenizer = w.gemma_spiece().unwrap();
        let checkpoint = format!("{dir}/ltx23_checkpoint.safetensors");
        let file = ProjectionFile::open(&checkpoint).unwrap();
        let mut g = LtxConfig::open_weights(&checkpoint).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        let connectors = ltx.load_connectors(&mut g, &c).unwrap();
        let io = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        let prompts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/prompts.json")).unwrap()).unwrap();
        let rel = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
            (n / d).sqrt()
        };
        let d = w.shape.d;
        for (i, text) in prompts.iter().enumerate() {
            let p = prompt(Target::Gemma3All, &Tokenizer::Gemma(&tokenizer), text).unwrap();
            let states = reference::encode(&w, Target::Gemma3All, &p).unwrap();
            let attended = p.real - p.start;
            let tail = ojas_diffusion::textenc::ltx::attended_rows(&states, p.rows, attended);
            let clock = std::time::Instant::now();
            let got = ltx.project_ltx(&file, tail, attended, states.len() / p.rows / d, d).unwrap();
            let want = io.f32(&format!("proj{i}")).unwrap();
            let (e, took) = (rel(&got, &want), clock.elapsed());
            let connected = ltx.connect_with(&connectors, &c, &got).unwrap();
            let ec = rel(&connected, &io.f32(&format!("conn{i}")).unwrap());
            eprintln!("prompt {i}: {attended} rows, projections rel-L2 {e:.2e} ({took:.1?}), connectors {ec:.2e}");
            assert!(e < 2e-2 && ec < 2e-2, "prompt {i}: {e} {ec}");
        }
    }
}
