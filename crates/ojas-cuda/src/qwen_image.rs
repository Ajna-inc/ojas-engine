//! The Qwen-Image 2.1 transformer on CUDA: single-stream blocks with one modulation shared by
//! all of them, and block-causal attention (text rows see themselves and what came before,
//! a picture's rows see all of their picture and what came before). It runs on the int8
//! products, norms and attention kernels of the LTX path. `ojas_diffusion::qwen_image` holds
//! the host side and the CPU reference.

use anyhow::{ensure, Context, Result};
use ojas_diffusion::convrot::shape;
use ojas_diffusion::ltx::block::Lin as HostLin;
use ojas_diffusion::ltx::embed::timestep_embedding;
use ojas_diffusion::qwen_image::{self as host, Config, Part, Sequence, Step, EPS, HEAD, TIME};
use ojas_formats::gguf::Gguf;

use crate::kernels::attn_bidir::{mma_bidir_launch, MMA_SPAN_BQ};
use crate::adapt;
use crate::control::QRun;
use ojas_diffusion::control::{Family as ControlFamily, QWEN_CHANNELS};
use crate::ltx::{Dense, GpuLin, LtxGpu, ACT_GELU_TANH};
use crate::qwen35::{blocks, u32s_bytes};
use crate::CuBuf;

pub(crate) struct Block {
    q: GpuLin,
    k: GpuLin,
    v: GpuLin,
    q_norm: CuBuf,
    k_norm: CuBuf,
    out: GpuLin,
    /// the two halves of the file's fused `gate_up`
    gate: GpuLin,
    up: GpuLin,
    down: GpuLin,
}

pub struct QwenImage {
    config: Config,
    time: [HostLin; 2],
    modulation: HostLin,
    norm_out: HostLin,
    text_norm: CuBuf,
    text_in: [Dense; 2],
    img_in: Dense,
    proj_out: Dense,
    blocks: Vec<Block>,
}

impl QwenImage {
    pub fn config(&self) -> Config {
        self.config
    }

    /// The noise level's matrices, which are applied on the host.
    pub(crate) fn small(&mut self) -> Vec<adapt::Small<'_>> {
        let [a, b] = &mut self.time;
        let all = [("time_text_embed.timestep_embedder.linear_1", a), ("time_text_embed.timestep_embedder.linear_2", b), ("modulation.1", &mut self.modulation), ("norm_out.linear", &mut self.norm_out)];
        all.map(|(name, l)| adapt::Small { name, held: adapt::Held::Host(&mut l.w) }).into()
    }

    /// The matrices held on the device by their weight's name in the file.
    pub(crate) fn parts(&mut self) -> Vec<adapt::Part<'_>> {
        let mut out: Vec<adapt::Part> = Vec::new();
        for (name, l) in ["txt_in.in_layer", "txt_in.out_layer"].into_iter().zip(&mut self.text_in) {
            out.push(adapt::Part::new(name, l));
        }
        out.push(adapt::Part::new("img_in", &mut self.img_in));
        out.push(adapt::Part::new("proj_out", &mut self.proj_out));
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let p = format!("transformer_blocks.{i}");
            for (name, l) in [("attn.to_q", &mut b.q), ("attn.to_k", &mut b.k), ("attn.to_v", &mut b.v), ("attn.to_out.0", &mut b.out), ("img_mlp.out", &mut b.down)] {
                out.push(adapt::Part::new(format!("{p}.{name}"), l));
            }
            let half = b.gate.w.n;
            out.push(adapt::Part::new(format!("{p}.img_mlp.gate_up"), &mut b.gate));
            out.push(adapt::Part::new(format!("{p}.img_mlp.gate_up"), &mut b.up).from_row(half));
        }
        out
    }
}

/// What every block of one step reads besides its weights.
struct Joint {
    rows: usize,
    prefix: usize,
    pe: (CuBuf, CuBuf),
    /// the rows of the pictures, as `(first, count)`
    pictures: Vec<(usize, usize)>,
    /// for the text rows: their tiles and every row's key span
    tiles: CuBuf,
    n_tiles: usize,
    spans: CuBuf,
}

/// `(scale, gate, scale, gate)` of one noise level.
struct Modulation {
    scale_attention: Vec<f32>,
    gate_attention: Vec<f32>,
    scale_ff: Vec<f32>,
    gate_ff: Vec<f32>,
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

impl LtxGpu<'_> {
    fn qwen_block(&self, g: &mut Gguf, i: usize, c: &Config) -> Result<Block> {
        self.qwen_block_named(g, &format!("transformer_blocks.{i}"), c, false)
    }

    /// The block whose tensors are named `{p}.attn...`; its gate and up matrices are the rows of
    /// one `gate_up`, or with `separate` the two tensors `gate_layer` and `proj`.
    pub(crate) fn qwen_block_named(&self, g: &mut Gguf, p: &str, c: &Config, separate: bool) -> Result<Block> {
        let (gate, up) = if separate {
            let (gate, up) = (format!("{p}.img_mlp.gate_layer"), format!("{p}.img_mlp.proj"));
            for n in [&gate, &up] {
                ensure!(shape(g, n)?.1 == c.hidden, "{n} is not {} wide", c.hidden);
            }
            (self.matrix_lin(g, &gate, None)?, self.matrix_lin(g, &up, None)?)
        } else {
            let gate_up = format!("{p}.img_mlp.gate_up");
            ensure!(shape(g, &gate_up)?.1 == 2 * c.hidden, "{gate_up} is not {} wide", 2 * c.hidden);
            (self.matrix_lin(g, &gate_up, Some(0..c.hidden))?, self.matrix_lin(g, &gate_up, Some(c.hidden..2 * c.hidden))?)
        };
        Ok(Block {
            q: self.matrix_lin(g, &format!("{p}.attn.to_q"), None)?,
            k: self.matrix_lin(g, &format!("{p}.attn.to_k"), None)?,
            v: self.matrix_lin(g, &format!("{p}.attn.to_v"), None)?,
            q_norm: self.f32(&g.read_f32(&format!("{p}.attn.norm_q.weight"))?)?,
            k_norm: self.f32(&g.read_f32(&format!("{p}.attn.norm_k.weight"))?)?,
            out: self.matrix_lin(g, &format!("{p}.attn.to_out.0"), None)?,
            gate,
            up,
            down: self.matrix_lin(g, &format!("{p}.img_mlp.out"), None)?,
        })
    }

    /// Everything the model needs, from its safetensors file opened with no prefix stripped.
    pub fn load_qwen_image(&self, g: &mut Gguf) -> Result<QwenImage> {
        let config = Config::read(g)?;
        let norm: Vec<f32> = g.read_f32("txt_in.text_norm.weight")?.iter().map(|w| w + 1.0).collect();
        let model = QwenImage {
            config,
            time: [HostLin::load(g, "time_text_embed.timestep_embedder.linear_1")?, HostLin::load(g, "time_text_embed.timestep_embedder.linear_2")?],
            modulation: HostLin::load(g, "modulation.1")?,
            norm_out: HostLin::load(g, "norm_out.linear")?,
            text_norm: self.f32(&norm)?,
            text_in: [self.matrix_dense(g, "txt_in.in_layer")?, self.matrix_dense(g, "txt_in.out_layer")?],
            img_in: self.matrix_dense(g, "img_in")?,
            proj_out: self.matrix_dense(g, "proj_out")?,
            blocks: (0..config.layers).map(|i| self.qwen_block(g, i, &config).with_context(|| format!("loading block {i}"))).collect::<Result<_>>()?,
        };
        self.sync()?;
        Ok(model)
    }

    /// LayerNorm and scale: rows before `prefix` take `zero`'s, the rest `level`'s.
    fn qwen_norm(&self, x: &CuBuf, d: usize, j: &Joint, zero: &CuBuf, level: &CuBuf, shift: &CuBuf) -> Result<CuBuf> {
        let out = self.alloc(j.rows * d)?;
        for (first, count, scale) in [(0, j.prefix, zero), (j.prefix, j.rows - j.prefix, level)] {
            if count > 0 {
                let at = (first * d * 4) as u64;
                self.k("dit_norm_adaln", &[(x, at), (scale, 0), (shift, 0), (&out, at)], &[d as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
            }
        }
        Ok(out)
    }

    /// `x += y * gate`, the gate by the rows' noise level.
    fn qwen_gated(&self, x: &CuBuf, y: &CuBuf, d: usize, j: &Joint, zero: &CuBuf, level: &CuBuf) -> Result<()> {
        for (first, count, gate) in [(0, j.prefix, zero), (j.prefix, j.rows - j.prefix, level)] {
            if count > 0 {
                let (at, total) = ((first * d * 4) as u64, count * d);
                self.k("dit_addcmul", &[(x, at), (y, at), (gate, 0)], &[d as u32, count as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            }
        }
        Ok(())
    }

    fn qwen_attention(&self, b: &Block, x: &CuBuf, heads: usize, j: &Joint) -> Result<CuBuf> {
        let (rows, d) = (j.rows, heads * HEAD);
        let (q, k, v) = (self.alloc(rows * d)?, self.alloc(rows * d)?, self.alloc(rows * d)?);
        self.mm_shared(x, &[(&b.q, &q), (&b.k, &k), (&b.v, &v)], rows)?;
        for (buf, weight) in [(&q, &b.q_norm), (&k, &b.k_norm)] {
            // over one head, in place
            self.k("rmsnorm_m", &[(buf, 0), (weight, 0), (buf, 0)], &[HEAD as u32, EPS.to_bits()], [(rows * heads) as u32, 1, 1], [256, 1, 1])?;
            let pairs = rows * d / 2;
            self.k("dit_rope_pairs", &[(buf, 0), (&j.pe.0, 0), (&j.pe.1, 0)], &[heads as u32, HEAD as u32, rows as u32], [blocks(pairs, 256), 1, 1], [256, 1, 1])?;
        }
        // K and V as f16, with the slack the tiled attention kernels read into
        let half = |src: &CuBuf| -> Result<CuBuf> {
            let total = rows * d;
            let dst = self.gpu.alloc_bytes((rows + 64) * d * 2)?;
            self.k("copy_f32_half", &[(src, 0), (&dst, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
            Ok(dst)
        };
        let (kh, vh) = (half(&k)?, half(&v)?);
        let out = self.alloc(rows * d)?;
        let scale = (1.0 / (HEAD as f32).sqrt()).to_bits();
        if j.n_tiles > 0 {
            self.k(
                &format!("attention_m_mma_span_{HEAD}"),
                &[(&q, 0), (&kh, 0), (&vh, 0), (&out, 0), (&j.tiles, 0), (&j.spans, 0)],
                &[HEAD as u32, d as u32, rows as u32, 1, scale, heads as u32, rows as u32],
                [j.n_tiles as u32, heads as u32, 1],
                [128, 1, 1],
            )?;
        }
        for &(first, count) in &j.pictures {
            let at = (first * d * 4) as u64;
            let (grid, block) = mma_bidir_launch(heads as u32, count as u32);
            let keys = (first + count) as u32;
            self.k(&crate::kernels::attn_bidir::bidir_entry(HEAD), &[(&q, at), (&kh, 0), (&vh, 0), (&out, at)], &[HEAD as u32, d as u32, keys, 1, scale, heads as u32, count as u32], grid, block)?;
        }
        let y = self.alloc(rows * d)?;
        self.mm(&out, &b.out, &y, rows)?;
        Ok(y)
    }

    fn qwen_joint(&self, seq: &Sequence) -> Result<Joint> {
        let (cos, sin) = seq.rope();
        let spans: Vec<u32> = seq.spans().iter().flat_map(|&(lo, hi)| [lo, hi]).collect();
        let (mut tiles, mut pictures) = (Vec::new(), Vec::new());
        for &(part, first, count) in &seq.parts {
            match part {
                Part::Picture(_) => pictures.push((first, count)),
                Part::Text(..) => {
                    for q0 in (first..first + count).step_by(MMA_SPAN_BQ) {
                        let n = MMA_SPAN_BQ.min(first + count - q0);
                        tiles.extend_from_slice(&[q0 as u32, n as u32, 0, (q0 + n) as u32]);
                    }
                }
            }
        }
        Ok(Joint {
            rows: seq.rows,
            prefix: seq.prefix,
            pe: (self.f32(&cos)?, self.f32(&sin)?),
            pictures,
            n_tiles: tiles.len() / 4,
            tiles: self.gpu.upload_bytes(&u32s_bytes(&tiles))?,
            spans: self.gpu.upload_bytes(&u32s_bytes(&spans))?,
        })
    }

    /// One block, adding to `h` (the joint sequence) in place.
    #[allow(clippy::too_many_arguments)]
    fn qwen_block_body(&self, b: &Block, h: &CuBuf, joint: &Joint, heads: usize, hidden: usize, d: usize, zero: &[CuBuf; 4], now: &[CuBuf; 4], shift: &CuBuf) -> Result<()> {
        let n = self.qwen_norm(h, d, joint, &zero[0], &now[0], shift)?;
        let y = self.qwen_attention(b, &n, heads, joint)?;
        self.qwen_gated(h, &y, d, joint, &zero[1], &now[1])?;

        let n = self.qwen_norm(h, d, joint, &zero[2], &now[2], shift)?;
        let (gate, up) = (self.alloc(joint.rows * hidden)?, self.alloc(joint.rows * hidden)?);
        self.mm_shared(&n, &[(&b.gate, &gate), (&b.up, &up)], joint.rows)?;
        let total = joint.rows * hidden;
        self.k("dit_silu_mul", &[(&gate, 0), (&up, 0), (&gate, 0)], &[total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let y = self.alloc(joint.rows * d)?;
        self.mm(&gate, &b.down, &y, joint.rows)?;
        self.qwen_gated(h, &y, d, joint, &zero[3], &now[3])
    }

    /// The velocity of the target latent at a noise level, `[channels][height][width]`.
    pub fn qwen_image_step(&self, m: &QwenImage, x: &Step) -> Result<Vec<f32>> {
        self.qwen_image_step_with(m, x, &[])
    }

    /// [`Self::qwen_image_step`] with control files: each adds to the joint sequence after the
    /// main blocks it belongs to.
    pub fn qwen_image_step_with(&self, m: &QwenImage, x: &Step, controls: &[QRun]) -> Result<Vec<f32>> {
        let c = m.config;
        host::check(&c, x)?;
        let (d, words) = (c.dim, x.context.len() / c.text);
        let seq = host::sequence(&c, x)?;
        let joint = self.qwen_joint(&seq)?;

        // the projected text
        let normed = self.alloc(words * c.text)?;
        self.k("rmsnorm_m", &[(&self.f32(x.context)?, 0), (&m.text_norm, 0), (&normed, 0)], &[c.text as u32, EPS.to_bits()], [words as u32, 1, 1], [256, 1, 1])?;
        let text = self.dense(&normed, &m.text_in[0], words)?;
        let total = words * d;
        self.k("act_m", &[(&text, 0), (&text, 0)], &[total as u32, ACT_GELU_TANH], [blocks(total, 256), 1, 1], [256, 1, 1])?;
        let text = self.download(&self.dense(&text, &m.text_in[1], words)?, total)?;

        // the joint sequence
        let pictures: Vec<_> = x.references.iter().chain([&x.target]).collect();
        let mut joined = Vec::with_capacity(joint.rows * d);
        for &(part, _, count) in &seq.parts {
            match part {
                Part::Text(a, b) => joined.extend_from_slice(&text[a * d..b * d]),
                Part::Picture(i) => {
                    let tokens = self.f32(&host::tokens(pictures[i].latent, c.channels))?;
                    joined.extend(self.download(&self.dense(&tokens, &m.img_in, count)?, count * d)?);
                }
            }
        }
        let h = self.f32(&joined)?;
        let entered = if controls.iter().any(|c| c.strength != 0.0) { Some(self.f32(&joined)?) } else { None };

        // one modulation for every block: the noise level's and, for the prefix, level zero's
        let condition = |level: f32| -> Vec<f32> {
            let mut t = m.time[0].apply(&timestep_embedding(level * 1000.0, TIME));
            silu(&mut t);
            let mut t = m.time[1].apply(&t);
            silu(&mut t);
            t
        };
        let parts = |condition: &[f32]| -> Modulation {
            let mut all = m.modulation.apply(condition);
            let mut gate_ff = all.split_off(3 * d);
            let scale_ff = all.split_off(2 * d);
            let mut gate_attention = all.split_off(d);
            gate_attention.iter_mut().chain(&mut gate_ff).for_each(|g| *g = g.tanh());
            Modulation { scale_attention: all, gate_attention, scale_ff, gate_ff }
        };
        let level = condition(x.sigma);
        let (now, zero) = (parts(&level), parts(&condition(0.0)));
        let upload = |m: &Modulation| -> Result<[CuBuf; 4]> { Ok([self.f32(&m.scale_attention)?, self.f32(&m.gate_attention)?, self.f32(&m.scale_ff)?, self.f32(&m.gate_ff)?]) };
        let (now, zero) = (upload(&now)?, upload(&zero)?);
        let shift = self.f32(&vec![0.0; d])?;

        // the control streams: each starts from the joint sequence as it enters block 0 and the
        // control picture's tokens laid over the target's rows
        let controls: Vec<&QRun> = controls.iter().filter(|c| c.strength != 0.0).collect();
        let mut streams = Vec::with_capacity(controls.len());
        for c in &controls {
            c.model.info.check_for(ControlFamily::QwenImage21, d, m.blocks.len())?;
            let count = joint.rows - joint.prefix;
            ensure!(c.tokens.len() == count * QWEN_CHANNELS, "a control of {} values for a target of {count} tokens of {QWEN_CHANNELS}", c.tokens.len());
            let mut padded = vec![0.0f32; count * c.model.embed.k];
            for (to, from) in padded.chunks_mut(c.model.embed.k).zip(c.tokens.chunks(QWEN_CHANNELS)) {
                to[..QWEN_CHANNELS].copy_from_slice(from);
            }
            let mut rows = vec![0.0f32; joint.prefix * d];
            rows.extend(self.download(&self.dense(&self.f32(&padded)?, &c.model.embed, count)?, count * d)?);
            let first = c.model.blocks.first().and_then(|b| b.before.as_ref()).context("the first control block has no before_proj")?;
            let stream = self.alloc(joint.rows * d)?;
            self.mm(&self.f32(&rows)?, first, &stream, joint.rows)?;
            self.add_scaled(&stream, 0, entered.as_ref().expect("controls"), joint.rows, d, 1.0)?;
            streams.push(stream);
        }

        for (i, b) in m.blocks.iter().enumerate() {
            self.tick(i, m.blocks.len())?;
            self.qwen_block_body(b, &h, &joint, c.heads, c.hidden, d, &zero, &now, &shift)?;
            for (control, stream) in controls.iter().zip(&streams) {
                let spacing = control.model.info.spacing(m.blocks.len())?;
                let j = i / spacing;
                if i % spacing == 0 && j < control.model.blocks.len() {
                    let cb = &control.model.blocks[j];
                    self.qwen_block_body(&cb.block, stream, &joint, c.heads, c.hidden, d, &zero, &now, &shift)?;
                    let skip = self.alloc(joint.rows * d)?;
                    self.mm(stream, &cb.after, &skip, joint.rows)?;
                    self.add_scaled(&h, 0, &skip, joint.rows, d, control.strength)?;
                }
            }
        }

        let count = joint.rows - joint.prefix;
        let scale = self.f32(&m.norm_out.apply(&level))?;
        let normed = self.alloc(count * d)?;
        self.k("dit_norm_adaln", &[(&h, (joint.prefix * d * 4) as u64), (&scale, 0), (&shift, 0), (&normed, 0)], &[d as u32, count as u32, EPS.to_bits()], [count as u32, 1, 1], [256, 1, 1])?;
        let out = self.download(&self.dense(&normed, &m.proj_out, count)?, count * c.channels)?;
        Ok(host::latent(&out, c.channels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaGpu;
    use ojas_diffusion::qwen_image::Picture;
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length");
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        (num / b.iter().map(|y| y * y).sum::<f32>()).sqrt()
    }

    /// The device pass against the reference implementation's on the tiny model (`OJAS_QWEN_IMAGE_REF`, written by
    /// `scripts/qwen_image21_reference.py`):
    /// `cargo test -p ojas-cuda --release -- --ignored qwen_image_step --nocapture`
    #[test]
    #[ignore]
    fn qwen_image_step_matches_the_reference() {
        let Ok(dir) = std::env::var("OJAS_QWEN_IMAGE_REF") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut g = Gguf::open_safetensors(&format!("{dir}/weights.safetensors"), "").unwrap();
        let model = ltx.load_qwen_image(&mut g).unwrap();
        let st = SafeTensors::open(&format!("{dir}/io.safetensors")).unwrap();
        for case in ["t2i", "edit"] {
            let get = |n: &str| st.f32(&format!("{case}.{n}")).unwrap();
            let picture = |n: &str| {
                let s = st.shape(&format!("{case}.{n}")).unwrap();
                (get(n), s[1], s[2])
            };
            let (x, h, w) = picture("x");
            let refs: Vec<_> = (0..).map(|i| format!("ref{i}")).take_while(|n| st.shape(&format!("{case}.{n}")).is_ok()).map(|n| picture(&n)).collect();
            let references: Vec<Picture> = refs.iter().map(|(l, h, w)| Picture { latent: l, height: *h, width: *w }).collect();
            let slots: Vec<usize> = if references.is_empty() { vec![] } else { get("slots").iter().map(|&v| v as usize).collect() };
            let context = get("context");
            let step = Step { target: Picture { latent: &x, height: h, width: w }, sigma: get("sigma")[0], context: &context, references: &references, slots: &slots };
            let ours = ltx.qwen_image_step(&model, &step).unwrap();
            let theirs = get("out");
            let cpu = host::reference(&mut g, &step).unwrap();
            let (error, against_cpu) = (rel_l2(&ours, &theirs), rel_l2(&ours, &cpu));
            eprintln!("{case}: rel-L2 {error:.5} against the reference implementation, {against_cpu:.5} against the CPU");
            assert!(error < 2e-2, "{case}: {error}");
        }
    }

    /// Seconds a step of the real model at 1024x1024 (`OJAS_QWEN_IMAGE_FILE`), on noise.
    /// `cargo test -p ojas-cuda --release -- --ignored qwen_image_speed --nocapture`
    #[test]
    #[ignore]
    fn qwen_image_speed() {
        let Ok(file) = std::env::var("OJAS_QWEN_IMAGE_FILE") else { return };
        let mut gpu = CudaGpu::new(0).unwrap();
        let ltx = LtxGpu::new(&mut gpu).unwrap();
        let mut g = Gguf::open_safetensors(&file, "").unwrap();
        let t = std::time::Instant::now();
        let model = ltx.load_qwen_image(&mut g).unwrap();
        eprintln!("loaded in {:.1?}", t.elapsed());
        let c = model.config();
        let noise = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 12.9898).sin()).collect() };
        let (latent, context) = (noise(c.channels * 64 * 64), noise(300 * c.text));
        let step = Step { target: Picture { latent: &latent, height: 64, width: 64 }, sigma: 0.75, context: &context, references: &[], slots: &[] };
        for _ in 0..4 {
            let t = std::time::Instant::now();
            let out = ltx.qwen_image_step(&model, &step).unwrap();
            assert!(out.iter().all(|v| v.is_finite()));
            eprintln!("step {:.3} s", t.elapsed().as_secs_f64());
        }
    }
}
