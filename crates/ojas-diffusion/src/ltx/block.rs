//! One audio-video transformer block on the CPU, from dequantised weights.
//!
//! This is the oracle a device block is checked against, and the first end-to-end check of the
//! weights: block 0 of a checkpoint, run on the inputs a reference run fed it, has to give the
//! reference's outputs. Any GGUF weight type the reader can decode (Q4_K, Q5_K, Q6_K, Q8_0,
//! F16, F32) works, since weights are decoded to f32 on load.
//!
//! Order inside a block (video and audio streams side by side): self-attention, text
//! cross-attention with its own modulation, audio-to-video then video-to-audio attention (the
//! second sees the first's update of the video stream), and the feed-forwards. Each sub-layer
//! adds `out * gate` to the residual.

use anyhow::{ensure, Result};
use ojas_cpu::cpu_cnn::{gemm_nt, Act};
use ojas_formats::gguf::Gguf;

use super::config::LtxConfig;
use super::ops::{addcmul_frame, gelu_tanh, head_gate, rms_adaln, rms_norm, rms_row};
use super::rope::{apply_split, RopeTable};

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// `y = x · wᵀ (+ bias)`, `w` stored `[n][k]`.
pub struct Lin {
    pub w: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub k: usize,
    pub n: usize,
}

impl Lin {
    pub fn load(g: &mut Gguf, prefix: &str) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let dims = g.tensors.get(&name).map(|t| t.dims.clone()).ok_or_else(|| anyhow::anyhow!("no tensor {name}"))?;
        ensure!(dims.len() == 2, "{name} is {dims:?}");
        let (k, n) = (dims[0] as usize, dims[1] as usize);
        let w = g.read_f32(&name)?;
        let bname = format!("{prefix}.bias");
        let bias = if g.tensors.contains_key(&bname) { Some(g.read_f32(&bname)?) } else { None };
        Ok(Lin { w, bias, k, n })
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let m = x.len() / self.k;
        let mut out = vec![0.0; m * self.n];
        gemm_nt(x, &self.w, self.bias.as_deref(), m, self.k, self.n, Act::None, threads(), &mut out);
        out
    }
}

pub struct Attn {
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub to_q: Lin,
    pub to_k: Lin,
    pub to_v: Lin,
    pub to_out: Lin,
    pub gate: Option<Lin>,
    pub heads: usize,
    pub head_dim: usize,
}

impl Attn {
    pub fn load(g: &mut Gguf, p: &str, heads: usize, head_dim: usize) -> Result<Self> {
        let gate = if g.tensors.contains_key(&format!("{p}.to_gate_logits.weight")) {
            Some(Lin::load(g, &format!("{p}.to_gate_logits"))?)
        } else {
            None
        };
        Ok(Attn {
            q_norm: g.read_f32(&format!("{p}.q_norm.weight"))?,
            k_norm: g.read_f32(&format!("{p}.k_norm.weight"))?,
            to_q: Lin::load(g, &format!("{p}.to_q"))?,
            to_k: Lin::load(g, &format!("{p}.to_k"))?,
            to_v: Lin::load(g, &format!("{p}.to_v"))?,
            to_out: Lin::load(g, &format!("{p}.to_out.0"))?,
            gate,
            heads,
            head_dim,
        })
    }

    /// `x` is the query stream `[tq][dq]`, `ctx` the key/value stream (`x` itself for
    /// self-attention). `pe_q` / `pe_k` rotate q and k when given.
    pub fn forward(&self, x: &[f32], ctx: &[f32], pe_q: Option<&RopeTable>, pe_k: Option<&RopeTable>, eps: f32) -> Vec<f32> {
        let inner = self.heads * self.head_dim;
        let mut q = self.to_q.apply(x);
        let mut k = self.to_k.apply(ctx);
        let v = self.to_v.apply(ctx);
        rms_norm(&mut q, &self.q_norm, eps);
        rms_norm(&mut k, &self.k_norm, eps);
        if let Some(t) = pe_q {
            apply_split(&mut q, t, self.heads, self.head_dim);
        }
        if let Some(t) = pe_k {
            apply_split(&mut k, t, self.heads, self.head_dim);
        }
        let (tq, tk, hd) = (q.len() / inner, k.len() / inner, self.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; tq * inner];
        let heads = self.heads;
        let per = tq.div_ceil(threads().min(tq).max(1));
        std::thread::scope(|s| {
            for (ci, chunk) in out.chunks_mut(per * inner).enumerate() {
                let (q, k, v) = (&q, &k, &v);
                s.spawn(move || {
                    let mut sc = vec![0.0f32; tk];
                    for (lt, orow) in chunk.chunks_exact_mut(inner).enumerate() {
                        let t = ci * per + lt;
                        for h in 0..heads {
                            let qv = &q[t * inner + h * hd..t * inner + (h + 1) * hd];
                            let mut mx = f32::NEG_INFINITY;
                            for (u, s_) in sc.iter_mut().enumerate() {
                                let kv = &k[u * inner + h * hd..u * inner + (h + 1) * hd];
                                *s_ = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                                mx = mx.max(*s_);
                            }
                            let mut den = 0.0;
                            for s_ in sc.iter_mut() {
                                *s_ = (*s_ - mx).exp();
                                den += *s_;
                            }
                            let o = &mut orow[h * hd..(h + 1) * hd];
                            for (u, p) in sc.iter().enumerate() {
                                let vv = &v[u * inner + h * hd..u * inner + (h + 1) * hd];
                                for (a, b) in o.iter_mut().zip(vv) {
                                    *a += p / den * b;
                                }
                            }
                        }
                    }
                });
            }
        });
        if let Some(g) = &self.gate {
            let logits = g.apply(x);
            head_gate(&mut out, &logits, self.heads, self.head_dim);
        }
        self.to_out.apply(&out)
    }
}

pub struct Ff {
    pub up: Lin,
    pub down: Lin,
}

impl Ff {
    pub fn load(g: &mut Gguf, p: &str) -> Result<Self> {
        Ok(Ff { up: Lin::load(g, &format!("{p}.net.0.proj"))?, down: Lin::load(g, &format!("{p}.net.2"))? })
    }
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut h = self.up.apply(x);
        for v in &mut h {
            *v = gelu_tanh(*v);
        }
        self.down.apply(&h)
    }
}

/// Everything a block reads besides its two streams. Timestep tables are `[frames][n * dim]`
/// (`n` modulation vectors of the stream width, concatenated), as the reference builds them.
pub struct BlockIn<'a> {
    pub v_context: &'a [f32],
    pub a_context: &'a [f32],
    pub v_timestep: &'a [f32],
    pub a_timestep: &'a [f32],
    pub v_prompt_timestep: &'a [f32],
    pub a_prompt_timestep: &'a [f32],
    pub v_cross_scale_shift: &'a [f32],
    pub a_cross_scale_shift: &'a [f32],
    pub v_cross_gate: &'a [f32],
    pub a_cross_gate: &'a [f32],
    pub v_pe: &'a RopeTable,
    pub a_pe: &'a RopeTable,
    pub v_cross_pe: &'a RopeTable,
    pub a_cross_pe: &'a RopeTable,
    /// Latent frames the timestep tables are indexed by (tokens are split evenly over them).
    pub v_frames: usize,
    pub a_frames: usize,
}

pub struct AvBlock {
    pub attn1: Attn,
    pub attn2: Attn,
    pub audio_attn1: Attn,
    pub audio_attn2: Attn,
    pub a2v: Attn,
    pub v2a: Attn,
    pub ff: Ff,
    pub audio_ff: Ff,
    pub scale_shift: Vec<f32>,
    pub audio_scale_shift: Vec<f32>,
    pub prompt_scale_shift: Vec<f32>,
    pub audio_prompt_scale_shift: Vec<f32>,
    pub ca_audio: Vec<f32>,
    pub ca_video: Vec<f32>,
    pub vd: usize,
    pub ad: usize,
    pub norm_eps: f32,
    pub qk_eps: f32,
}

/// Modulation vector `idx` of `n` for every frame: `table[idx] + timestep[frame][idx]`.
fn ada(table: &[f32], ts: &[f32], frames: usize, n: usize, d: usize, idx: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * d);
    for f in 0..frames {
        let t = &ts[f * n * d + idx * d..f * n * d + (idx + 1) * d];
        out.extend(table[idx * d..(idx + 1) * d].iter().zip(t).map(|(a, b)| a + b));
    }
    out
}

fn rms_plain(x: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut o = vec![0.0; x.len()];
    for (xr, or) in x.chunks_exact(d).zip(o.chunks_exact_mut(d)) {
        rms_row(xr, eps, or);
    }
    o
}

impl AvBlock {
    pub fn load(g: &mut Gguf, i: usize, c: &LtxConfig) -> Result<Self> {
        let p = format!("transformer_blocks.{i}");
        let (v, a) = (&c.video, &c.audio);
        Ok(AvBlock {
            attn1: Attn::load(g, &format!("{p}.attn1"), v.heads, v.head_dim)?,
            attn2: Attn::load(g, &format!("{p}.attn2"), v.heads, v.head_dim)?,
            audio_attn1: Attn::load(g, &format!("{p}.audio_attn1"), a.heads, a.head_dim)?,
            audio_attn2: Attn::load(g, &format!("{p}.audio_attn2"), a.heads, a.head_dim)?,
            a2v: Attn::load(g, &format!("{p}.audio_to_video_attn"), a.heads, a.head_dim)?,
            v2a: Attn::load(g, &format!("{p}.video_to_audio_attn"), a.heads, a.head_dim)?,
            ff: Ff::load(g, &format!("{p}.ff"))?,
            audio_ff: Ff::load(g, &format!("{p}.audio_ff"))?,
            scale_shift: g.read_f32(&format!("{p}.scale_shift_table"))?,
            audio_scale_shift: g.read_f32(&format!("{p}.audio_scale_shift_table"))?,
            prompt_scale_shift: g.read_f32(&format!("{p}.prompt_scale_shift_table"))?,
            audio_prompt_scale_shift: g.read_f32(&format!("{p}.audio_prompt_scale_shift_table"))?,
            ca_audio: g.read_f32(&format!("{p}.scale_shift_table_a2v_ca_audio"))?,
            ca_video: g.read_f32(&format!("{p}.scale_shift_table_a2v_ca_video"))?,
            vd: v.width(),
            ad: a.width(),
            norm_eps: c.norm_eps,
            qk_eps: c.qk_norm_eps,
        })
    }

    /// Text cross-attention with the query modulated by table rows 6..9 and the context by the
    /// prompt table: `attn(rms_adaln(x), ctx * (1 + scale_kv) + shift_kv) * gate`.
    #[allow(clippy::too_many_arguments)]
    fn text_ca(&self, attn: &Attn, x: &[f32], ctx: &[f32], table: &[f32], ptable: &[f32], ts: &[f32], pts: &[f32], d: usize, frames: usize) -> Vec<f32> {
        let tpf = x.len() / d / frames;
        let shift_q = ada(table, ts, frames, 9, d, 6);
        let scale_q = ada(table, ts, frames, 9, d, 7);
        let gate = ada(table, ts, frames, 9, d, 8);
        let shift_kv = ada(ptable, pts, frames, 2, d, 0);
        let scale_kv = ada(ptable, pts, frames, 2, d, 1);
        let mut q = vec![0.0; x.len()];
        rms_adaln(x, &scale_q, &shift_q, d, tpf, self.norm_eps, &mut q);
        // the context is modulated per frame of the *query* grid: the tables hold one row per
        // frame and the reference broadcasts them over the context tokens (1 frame here)
        let mut kv = ctx.to_vec();
        let ctpf = ctx.len() / d / frames.max(1);
        for (t, row) in kv.chunks_exact_mut(d).enumerate() {
            let f = (t / ctpf.max(1)).min(frames - 1);
            for (i, v) in row.iter_mut().enumerate() {
                *v = *v * (1.0 + scale_kv[f * d + i]) + shift_kv[f * d + i];
            }
        }
        let mut out = attn.forward(&q, &kv, None, None, self.qk_eps);
        for (t, row) in out.chunks_exact_mut(d).enumerate() {
            let f = t / tpf;
            for (i, v) in row.iter_mut().enumerate() {
                *v *= gate[f * d + i];
            }
        }
        out
    }

    pub fn forward(&self, vx: &mut [f32], ax: &mut [f32], b: &BlockIn) -> Result<()> {
        self.forward_traced(vx, ax, b, &mut |_, _| {})
    }

    /// `forward`, reporting the input every sub-layer is fed (by the sub-layer's tensor name).
    pub fn forward_traced(&self, vx: &mut [f32], ax: &mut [f32], b: &BlockIn, trace: &mut dyn FnMut(&str, &[f32])) -> Result<()> {
        let (vd, ad, e, qe) = (self.vd, self.ad, self.norm_eps, self.qk_eps);
        let (vf, af) = (b.v_frames, b.a_frames);
        let (vt, at) = (vx.len() / vd / vf, ax.len() / ad / af);

        // video self-attention
        let (sh, sc, ga) = (ada(&self.scale_shift, b.v_timestep, vf, 9, vd, 0), ada(&self.scale_shift, b.v_timestep, vf, 9, vd, 1), ada(&self.scale_shift, b.v_timestep, vf, 9, vd, 2));
        let mut n = vec![0.0; vx.len()];
        rms_adaln(vx, &sc, &sh, vd, vt, e, &mut n);
        trace("attn1", &n);
        let o = self.attn1.forward(&n, &n, Some(b.v_pe), Some(b.v_pe), qe);
        addcmul_frame(vx, &o, &ga, vd, vt);
        trace("attn2", vx);
        let o = self.text_ca(&self.attn2, vx, b.v_context, &self.scale_shift, &self.prompt_scale_shift, b.v_timestep, b.v_prompt_timestep, vd, vf);
        vx.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

        // audio self-attention
        let (sh, sc, ga) = (ada(&self.audio_scale_shift, b.a_timestep, af, 9, ad, 0), ada(&self.audio_scale_shift, b.a_timestep, af, 9, ad, 1), ada(&self.audio_scale_shift, b.a_timestep, af, 9, ad, 2));
        let mut n = vec![0.0; ax.len()];
        rms_adaln(ax, &sc, &sh, ad, at, e, &mut n);
        trace("audio_attn1", &n);
        let o = self.audio_attn1.forward(&n, &n, Some(b.a_pe), Some(b.a_pe), qe);
        addcmul_frame(ax, &o, &ga, ad, at);
        trace("audio_attn2", ax);
        let o = self.text_ca(&self.audio_attn2, ax, b.a_context, &self.audio_scale_shift, &self.audio_prompt_scale_shift, b.a_timestep, b.a_prompt_timestep, ad, af);
        ax.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

        // audio <-> video
        let ax_norm = rms_plain(ax, ad, e);
        // a2v: video queries, audio keys
        let a_ss = |i| ada(&self.ca_audio, b.a_cross_scale_shift, af, 4, ad, i);
        let v_ss = |i| ada(&self.ca_video, b.v_cross_scale_shift, vf, 4, vd, i);
        let (sc_a, sh_a) = (a_ss(0), a_ss(1));
        let (sc_v, sh_v) = (v_ss(0), v_ss(1));
        let mut vs = vec![0.0; vx.len()];
        rms_adaln(vx, &sc_v, &sh_v, vd, vt, e, &mut vs);
        let mut as_ = ax_norm.clone();
        scale_shift_rows(&mut as_, &sc_a, &sh_a, ad, at);
        trace("audio_to_video_attn", &vs);
        let o = self.a2v.forward(&vs, &as_, Some(b.v_cross_pe), Some(b.a_cross_pe), qe);
        // the gate is row 4 of the 5-row table
        let g = ada(&self.ca_video[4 * vd..], b.v_cross_gate, vf, 1, vd, 0);
        addcmul_frame(vx, &o, &g, vd, vt);
        // v2a: audio queries, video keys (sees the updated video stream)
        let (sc_a, sh_a) = (a_ss(2), a_ss(3));
        let (sc_v, sh_v) = (v_ss(2), v_ss(3));
        let mut as_ = ax_norm;
        scale_shift_rows(&mut as_, &sc_a, &sh_a, ad, at);
        let mut vs = vec![0.0; vx.len()];
        rms_adaln(vx, &sc_v, &sh_v, vd, vt, e, &mut vs);
        trace("video_to_audio_attn", &as_);
        let o = self.v2a.forward(&as_, &vs, Some(b.a_cross_pe), Some(b.v_cross_pe), qe);
        let g = ada(&self.ca_audio[4 * ad..], b.a_cross_gate, af, 1, ad, 0);
        addcmul_frame(ax, &o, &g, ad, at);

        // feed-forwards
        let (sh, sc, ga) = (ada(&self.scale_shift, b.v_timestep, vf, 9, vd, 3), ada(&self.scale_shift, b.v_timestep, vf, 9, vd, 4), ada(&self.scale_shift, b.v_timestep, vf, 9, vd, 5));
        let mut n = vec![0.0; vx.len()];
        rms_adaln(vx, &sc, &sh, vd, vt, e, &mut n);
        trace("ff", &n);
        let o = self.ff.forward(&n);
        addcmul_frame(vx, &o, &ga, vd, vt);
        let (sh, sc, ga) = (ada(&self.audio_scale_shift, b.a_timestep, af, 9, ad, 3), ada(&self.audio_scale_shift, b.a_timestep, af, 9, ad, 4), ada(&self.audio_scale_shift, b.a_timestep, af, 9, ad, 5));
        let mut n = vec![0.0; ax.len()];
        rms_adaln(ax, &sc, &sh, ad, at, e, &mut n);
        trace("audio_ff", &n);
        let o = self.audio_ff.forward(&n);
        addcmul_frame(ax, &o, &ga, ad, at);
        Ok(())
    }
}

/// `x = x * (1 + scale) + shift` per frame, on an already normalised stream.
fn scale_shift_rows(x: &mut [f32], scale: &[f32], shift: &[f32], d: usize, tpf: usize) {
    for (t, row) in x.chunks_exact_mut(d).enumerate() {
        let f = t / tpf;
        for (i, v) in row.iter_mut().enumerate() {
            *v = *v * (1.0 + scale[f * d + i]) + shift[f * d + i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ltx::rope::RopeTable;
    use ojas_formats::safetensors::SafeTensors;

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = b.iter().map(|y| y * y).sum();
        (num / den).sqrt()
    }

    /// Block `OJAS_LTX_BLOCK` (default 0) against a reference dump: `OJAS_LTX_GGUF` is the
    /// checkpoint, `OJAS_LTX_GOLDEN` a file such as `dit0.block0.safetensors`.
    /// `cargo test -p ojas-diffusion --release -- --ignored block_matches`
    #[test]
    #[ignore]
    fn block_matches_the_reference() {
        let (Ok(gg), Ok(gold)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_GOLDEN")) else { return };
        let idx: usize = std::env::var("OJAS_LTX_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut g = Gguf::open(&gg).unwrap();
        let cfg = LtxConfig::from_gguf(&g).unwrap();
        let blk = AvBlock::load(&mut g, idx, &cfg).unwrap();
        let st = SafeTensors::open(&gold).unwrap();
        let f = |n: &str| st.f32(n).unwrap();
        let mut vx = f("in.0.0");
        let mut ax = f("in.0.1");
        let (vt, at) = (vx.len() / cfg.video.width(), ax.len() / cfg.audio.width());
        let tab = |n: &str, t: usize, heads: usize, hd: usize| RopeTable::from_matrices(&f(n), t, heads, hd / 2);
        let (v_pe, a_pe) = (tab("kw.v_pe.0", vt, 32, 128), tab("kw.a_pe.0", at, 32, 64));
        let (vc, ac) = (tab("kw.v_cross_pe.0", vt, 32, 64), tab("kw.a_cross_pe.0", at, 32, 64));
        let (v_ctx, a_ctx) = (f("kw.v_context"), f("kw.a_context"));
        let (vts, ats, vpt, apt) = (f("kw.v_timestep"), f("kw.a_timestep"), f("kw.v_prompt_timestep"), f("kw.a_prompt_timestep"));
        let (vss, ass, vg, ag) = (f("kw.v_cross_scale_shift_timestep"), f("kw.a_cross_scale_shift_timestep"), f("kw.v_cross_gate_timestep"), f("kw.a_cross_gate_timestep"));
        let b = BlockIn {
            v_context: &v_ctx, a_context: &a_ctx, v_timestep: &vts, a_timestep: &ats,
            v_prompt_timestep: &vpt, a_prompt_timestep: &apt, v_cross_scale_shift: &vss, a_cross_scale_shift: &ass,
            v_cross_gate: &vg, a_cross_gate: &ag, v_pe: &v_pe, a_pe: &a_pe, v_cross_pe: &vc, a_cross_pe: &ac,
            v_frames: 1, a_frames: 1,
        };
        let subs = std::env::var("OJAS_LTX_SUBS").ok().filter(|_| idx == 0);
        blk.forward_traced(&mut vx, &mut ax, &b, &mut |name, x| {
            // text cross-attention takes the stream before its own modulation
            if name.ends_with("attn2") {
                return;
            }
            if let Some(dir) = &subs {
                let st = SafeTensors::open(&format!("{dir}/dit0.b0.{name}.safetensors")).unwrap();
                eprintln!("input of {name}: rel-L2 {:.5}", rel_l2(x, &st.f32("in.0").unwrap()));
            }
        })
        .unwrap();
        let (rv, ra) = (f("out.0"), f("out.1"));
        assert!(rv.iter().all(|x| x.is_finite()) && rv.iter().any(|x| *x != 0.0), "reference output is empty");
        let (ev, ea) = (rel_l2(&vx, &rv), rel_l2(&ax, &ra));
        eprintln!("block {idx}: video rel-L2 {ev:.5}, audio rel-L2 {ea:.5}");
        assert!(ev < 0.02 && ea < 0.02, "video {ev}, audio {ea}");
    }

    /// Each sub-layer of block 0 on the reference's own inputs: `OJAS_LTX_SUBS` is the
    /// directory holding `dit0.b0.<name>.safetensors`.
    #[test]
    #[ignore]
    fn sublayers_match_the_reference() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_SUBS")) else { return };
        let mut g = Gguf::open(&gg).unwrap();
        let cfg = LtxConfig::from_gguf(&g).unwrap();
        let blk = AvBlock::load(&mut g, 0, &cfg).unwrap();
        let mut worst = 0.0f32;
        let names = [("attn1", &blk.attn1), ("attn2", &blk.attn2), ("audio_attn1", &blk.audio_attn1), ("audio_attn2", &blk.audio_attn2), ("audio_to_video_attn", &blk.a2v), ("video_to_audio_attn", &blk.v2a)];
        for (name, a) in names {
            let st = SafeTensors::open(&format!("{dir}/dit0.b0.{name}.safetensors")).unwrap();
            let x = st.f32("in.0").unwrap();
            let ctx = st.f32("kw.context").unwrap_or_else(|_| x.clone());
            let tab = |n: &str| {
                let sh = st.shape(n).ok()?.to_vec();
                Some(RopeTable::from_matrices(&st.f32(n).unwrap(), sh[1], sh[2], sh[3]))
            };
            let pe = tab("kw.pe.0");
            let k_pe = tab("kw.k_pe.0");
            let out = a.forward(&x, &ctx, pe.as_ref(), k_pe.as_ref().or(pe.as_ref()), cfg.qk_norm_eps);
            let e = rel_l2(&out, &st.f32("out").unwrap());
            eprintln!("{name}: rel-L2 {e:.5}");
            worst = worst.max(e);
        }
        for (name, f) in [("ff", &blk.ff), ("audio_ff", &blk.audio_ff)] {
            let st = SafeTensors::open(&format!("{dir}/dit0.b0.{name}.safetensors")).unwrap();
            let e = rel_l2(&f.forward(&st.f32("in.0").unwrap()), &st.f32("out").unwrap());
            eprintln!("{name}: rel-L2 {e:.5}");
            worst = worst.max(e);
        }
        assert!(worst < 0.02, "worst {worst}");
    }

    /// Every block on the reference's own input, so each one's error is its own:
    /// `OJAS_LTX_DUMP` holds `dit0.block0` (the inputs all blocks share) and
    /// `dit0.streams<i>`, the streams entering block i.
    #[test]
    #[ignore]
    fn every_block_matches_on_its_own_input() {
        let (Ok(gg), Ok(dir)) = (std::env::var("OJAS_LTX_GGUF"), std::env::var("OJAS_LTX_DUMP")) else { return };
        let mut g = Gguf::open(&gg).unwrap();
        let cfg = LtxConfig::from_gguf(&g).unwrap();
        let open = |n: String| SafeTensors::open(&format!("{dir}/{n}.safetensors")).unwrap();
        let st = open("dit0.block0".into());
        let f = |n: &str| st.f32(n).unwrap();
        let (vt, at) = (st.shape("in.0.0").unwrap()[1], st.shape("in.0.1").unwrap()[1]);
        let tab = |n: &str, t: usize, hd: usize| RopeTable::from_matrices(&f(n), t, 32, hd / 2);
        let (v_pe, a_pe) = (tab("kw.v_pe.0", vt, 128), tab("kw.a_pe.0", at, 64));
        let (vc, ac) = (tab("kw.v_cross_pe.0", vt, 64), tab("kw.a_cross_pe.0", at, 64));
        let (v_ctx, a_ctx) = (f("kw.v_context"), f("kw.a_context"));
        let (vts, ats, vpt, apt) = (f("kw.v_timestep"), f("kw.a_timestep"), f("kw.v_prompt_timestep"), f("kw.a_prompt_timestep"));
        let (vss, ass, vg, ag) = (f("kw.v_cross_scale_shift_timestep"), f("kw.a_cross_scale_shift_timestep"), f("kw.v_cross_gate_timestep"), f("kw.a_cross_gate_timestep"));
        let b = BlockIn {
            v_context: &v_ctx, a_context: &a_ctx, v_timestep: &vts, a_timestep: &ats,
            v_prompt_timestep: &vpt, a_prompt_timestep: &apt, v_cross_scale_shift: &vss, a_cross_scale_shift: &ass,
            v_cross_gate: &vg, a_cross_gate: &ag, v_pe: &v_pe, a_pe: &a_pe, v_cross_pe: &vc, a_cross_pe: &ac,
            v_frames: 1, a_frames: 1,
        };
        // the error relative to what the block changed, which is the harsher measure
        let change = |got: &[f32], want: &[f32], from: &[f32]| -> f32 {
            let num: f32 = got.iter().zip(want).map(|(x, y)| (x - y) * (x - y)).sum();
            let den: f32 = want.iter().zip(from).map(|(y, x)| (y - x) * (y - x)).sum();
            (num / den).sqrt()
        };
        let mut worst = (0usize, 0.0f32);
        for i in 0..cfg.layers - 1 {
            let (a, z) = (open(format!("dit0.streams{i}")), open(format!("dit0.streams{}", i + 1)));
            let (v0, a0) = (a.f32("v").unwrap(), a.f32("a").unwrap());
            let (mut vx, mut ax) = (v0.clone(), a0.clone());
            AvBlock::load(&mut g, i, &cfg).unwrap().forward(&mut vx, &mut ax, &b).unwrap();
            let (rv, ra) = (z.f32("v").unwrap(), z.f32("a").unwrap());
            let (ev, ea) = (rel_l2(&vx, &rv), rel_l2(&ax, &ra));
            let (cv, ca) = (change(&vx, &rv, &v0), change(&ax, &ra, &a0));
            eprintln!("block {i:2}: video {ev:.5} (of change {cv:.4}), audio {ea:.5} (of change {ca:.4})");
            if cv.max(ca) > worst.1 {
                worst = (i, cv.max(ca));
            }
        }
        eprintln!("worst: block {} at {:.4} of its change", worst.0, worst.1);
    }
}
