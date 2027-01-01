//! The encoder's weights as plain f32 arrays, and a hook that lets a host run the full-context encoder elsewhere
//! (a graphics card). Added to the upstream sources; see CHANGES.

use super::*;
use crate::Models;

/// A linear layer: `w` is n x k row-major, `b` the bias (n) if any.
#[derive(Clone)]
pub struct Lin {
    pub n: usize,
    pub k: usize,
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
}

fn lin(l: &Linear, k: usize) -> Lin {
    let n = l.n();
    Lin { n, k, w: l.dense(), b: l.b.clone() }
}

#[derive(Clone)]
pub struct FeedForward {
    pub inp: Lin,
    pub out: Lin,
}

#[derive(Clone)]
pub struct SelfAttn {
    pub inp: Lin,
    pub out: Lin,
    pub heads: usize,
}

#[derive(Clone)]
pub struct Conv {
    pub inp: Lin,
    /// tap-major, (kernel / 2 + 1) x dim
    pub causal_w: Vec<f32>,
    pub causal_b: Vec<f32>,
    /// tap-major, kernel x dim
    pub chunk_w: Vec<f32>,
    pub chunk_b: Vec<f32>,
    /// 2 x kernel x dim: the left-edge rows, then the right-edge rows
    pub scale: Vec<f32>,
    pub out: Lin,
    pub dim: usize,
    pub kernel: usize,
}

#[derive(Clone)]
pub struct Layer {
    pub attn_in: Lin,
    pub attn_pos: Lin,
    pub heads: usize,
    pub qd: usize,
    pub pd: usize,
    pub ff: [FeedForward; 3],
    pub nonlin_in: Lin,
    pub nonlin_out: Lin,
    pub hid: usize,
    pub sa: [SelfAttn; 2],
    pub conv: [Conv; 2],
    pub norm_bias: Vec<f32>,
    /// exp(log_scale)
    pub norm_scale: f32,
    pub bypass: Vec<f32>,
    pub bypass_mid: Vec<f32>,
}

#[derive(Clone)]
pub struct Stack {
    pub layers: Vec<Layer>,
    pub dim: usize,
    pub ds: usize,
    /// softmax of the downsample bias (empty for ds 1)
    pub down: Vec<f32>,
    pub combine: Vec<f32>,
}

#[derive(Clone)]
pub struct Front {
    pub c0: Lin,
    pub c1: Lin,
    pub c2: Lin,
    /// tap-major, 49 x 128
    pub dw_w: Vec<f32>,
    pub dw_b: Vec<f32>,
    pub pw1: Lin,
    pub pw2: Lin,
    pub out: Lin,
    pub norm_bias: Vec<f32>,
    pub norm_scale: f32,
}

#[derive(Clone)]
pub struct EncoderWeights {
    pub front: Front,
    pub stacks: Vec<Stack>,
    pub out_down: Vec<f32>,
    pub pos_dim: usize,
    /// one vector (stack 0's width) per language, added to the front end's output
    pub lang_vec: Vec<Vec<f32>>,
    /// width of the encoder output (the widest stack)
    pub enc_dim: usize,
}

fn conv(c: &super::Conv) -> Conv {
    Conv {
        inp: lin(&c.inp, c.dim),
        causal_w: c.causal_w.clone(),
        causal_b: c.causal_b.clone(),
        chunk_w: c.chunk_w.clone(),
        chunk_b: c.chunk_b.clone(),
        scale: c.scale.clone(),
        out: lin(&c.out, c.dim),
        dim: c.dim,
        kernel: c.kernel,
    }
}

impl Model {
    /// The Zipformer encoder's weights; None for a Zapformer model.
    pub fn encoder_weights(&self) -> Option<EncoderWeights> {
        let e = self.embed.as_ref()?;
        let d0 = self.stacks[0].dim;
        let front = Front {
            c0: lin(&e.c0, 9),
            c1: lin(&e.c1, 72),
            c2: lin(&e.c2, 288),
            dw_w: e.dw_w.clone(),
            dw_b: e.dw_b.clone(),
            pw1: lin(&e.pw1, C3),
            pw2: lin(&e.pw2, e.pw1.n()),
            out: lin(&e.out, FW * C3),
            norm_bias: e.norm.bias.clone(),
            norm_scale: e.norm.scale,
        };
        let stacks = self.stacks.iter().map(|s| Stack {
            dim: s.dim,
            ds: s.ds,
            down: s.down.clone(),
            combine: s.combine.clone(),
            layers: s.layers.iter().map(|l| {
                let ff = |f: &super::FeedForward| FeedForward { inp: lin(&f.inp, s.dim), out: lin(&f.out, f.inp.n()) };
                let sa = |a: &super::SelfAttn| SelfAttn { inp: lin(&a.inp, s.dim), out: lin(&a.out, a.inp.n() / a.heads * a.heads), heads: a.heads };
                Layer {
                    attn_in: lin(&l.attn.in_proj, s.dim),
                    attn_pos: lin(&l.attn.pos, self.pos_dim),
                    heads: l.attn.heads,
                    qd: l.attn.qd,
                    pd: l.attn.pd,
                    ff: [ff(&l.ff1), ff(&l.ff2), ff(&l.ff3)],
                    nonlin_in: lin(&l.nonlin.inp, s.dim),
                    nonlin_out: lin(&l.nonlin.out, l.nonlin.hid),
                    hid: l.nonlin.hid,
                    sa: [sa(&l.sa1), sa(&l.sa2)],
                    conv: [conv(&l.conv1), conv(&l.conv2)],
                    norm_bias: l.norm.bias.clone(),
                    norm_scale: l.norm.scale,
                    bypass: l.bypass.clone(),
                    bypass_mid: l.bypass_mid.clone(),
                }
            }).collect(),
        }).collect();
        let enc_dim = self.stacks.iter().map(|s| s.dim).max().unwrap_or(d0);
        Some(EncoderWeights { front, stacks, out_down: self.out_down.clone(), pos_dim: self.pos_dim, lang_vec: self.lang_vec.clone(), enc_dim })
    }

    /// Run the full-context encoder through `hook` (fbank features, their count, the language) instead of here:
    /// it returns the frames at 25 Hz and their count, or None to let this crate do it.
    pub fn set_encoder_hook(&mut self, hook: Option<Hook>) {
        self.enc_hook = hook;
    }
}

/// One named intermediate of [`Model::encode_trace`]: rows x cols.
pub struct Probe {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Model {
    /// [`Model::encode_full`] keeping what it passes between the steps, for checking another implementation against
    /// this one: the front end, and in every layer the attention weights (head 0 only) and the rows after each step.
    pub fn encode_trace(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<Probe>, Vec<f32>, usize) {
        let mut probes = Vec::new();
        let mut push = |name: String, data: &[f32], rows: usize| probes.push(Probe { name, rows, cols: data.len() / rows.max(1), data: data.to_vec() });
        let emb = self.embed.as_ref().expect("a Zipformer model");
        let (rows, tc) = emb.convs(feats, t, 3);
        push("conv3".into(), &rows[3 * FW * C3..(3 + tc) * FW * C3], tc);
        let x = emb.convnext(&rows, tc + 6);
        push("convnext".into(), &x, tc);
        let mut e = emb.finish(&x, tc);
        push("front".into(), &e, tc);
        let lv = &self.lang_vec[lang];
        e.chunks_exact_mut(lv.len()).for_each(|r| add(r, lv));
        let mut cur = e;
        let mut cd = self.stacks[0].dim;
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for (s, st) in self.stacks.iter().enumerate() {
            if st.dim != cd {
                let mut y = zeros(tc * st.dim);
                let m = st.dim.min(cd);
                for i in 0..tc {
                    y[i * st.dim..i * st.dim + m].copy_from_slice(&cur[i * cd..i * cd + m]);
                }
                cur = y;
                cd = st.dim;
            }
            let d = st.dim;
            let (mut y, dt, orig) = if st.ds == 1 {
                (cur.clone(), tc, Vec::new())
            } else {
                let (y, dt) = downsample(&cur, tc, d, &st.down);
                (y, dt, cur.clone())
            };
            push(format!("s{s}.in"), &y, dt);
            let np = 2 * dt - 1;
            let mut pe = vec![0.0; np * self.pos_dim];
            for (i, row) in pe.chunks_exact_mut(self.pos_dim).enumerate() {
                rel_pe(i as f32 - (dt - 1) as f32, self.pos_dim, row);
            }
            for (l, ly) in st.layers.iter().enumerate() {
                let p = format!("s{s}.l{l}");
                let layer_orig = y.clone();
                let w = ly.attn.apply(&y, dt, None, 0, &vec![false; dt], &pe);
                push(format!("{p}.attn_h0"), &w[..dt * dt], dt);
                ly.ff1.add_to(&mut y, dt);
                push(format!("{p}.ff1"), &y, dt);
                ly.nonlin.add_to(&mut y, dt, &w, dt, None);
                push(format!("{p}.nonlin"), &y, dt);
                ly.sa1.add_to(&mut y, dt, &w, dt, None);
                push(format!("{p}.sa1"), &y, dt);
                ly.conv1.add_to(&mut y, dt, None);
                push(format!("{p}.conv1"), &y, dt);
                ly.ff2.add_to(&mut y, dt);
                push(format!("{p}.ff2"), &y, dt);
                bypass(&layer_orig, &mut y, &ly.bypass_mid);
                push(format!("{p}.mid"), &y, dt);
                ly.sa2.add_to(&mut y, dt, &w, dt, None);
                push(format!("{p}.sa2"), &y, dt);
                ly.conv2.add_to(&mut y, dt, None);
                push(format!("{p}.conv2"), &y, dt);
                ly.ff3.add_to(&mut y, dt);
                push(format!("{p}.ff3"), &y, dt);
                ly.norm.apply(&mut y);
                bypass(&layer_orig, &mut y, &ly.bypass);
                push(format!("{p}.out"), &y, dt);
            }
            if st.ds != 1 {
                let mut up = zeros(tc * d);
                for i in 0..tc {
                    up[i * d..(i + 1) * d].copy_from_slice(&y[(i / st.ds) * d..(i / st.ds + 1) * d]);
                }
                bypass(&orig, &mut up, &st.combine);
                y = up;
            }
            push(format!("s{s}.out"), &y, tc);
            cur = y.clone();
            outs.push(y);
        }
        let last = self.stacks.len() - 1;
        let mut pieces = vec![(last, 0, self.stacks[last].dim)];
        let mut od = self.stacks[last].dim;
        for i in (0..last).rev() {
            let d = self.stacks[i].dim;
            if d > od {
                pieces.push((i, od, d));
                od = d;
            }
        }
        let mut full = zeros(tc * od);
        for i in 0..tc {
            let mut o = 0;
            for &(s, a, b) in &pieces {
                let sd = self.stacks[s].dim;
                full[i * od + o..i * od + o + b - a].copy_from_slice(&outs[s][i * sd + a..i * sd + b]);
                o += b - a;
            }
        }
        let (r, n) = downsample(&full, tc, od, &self.out_down);
        (probes, r, n)
    }
}

impl Models {
    /// The fbank features of 16 kHz audio (frames x 80) and their count: what the encoder takes.
    pub fn features(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let t = Fbank::num_frames(audio.len());
        (Fbank::new().frames(audio, 0, t), t)
    }

    /// See [`Model::encode_trace`]: the audio's features are computed here.
    pub fn encode_trace(&self, audio: &[f32], lang: usize) -> Option<(Vec<Probe>, Vec<f32>, usize)> {
        let t = Fbank::num_frames(audio.len());
        if t < 16 {
            return None;
        }
        let feats = Fbank::new().frames(audio, 0, t);
        Some(self.asr.encode_trace(&feats, t, lang))
    }
}
