//! Pure-CPU text encoder-decoder (translation): a bidirectional Transformer
//! encoder over source tokens and a causal decoder with cross-attention, each
//! with its own vocabulary, sinusoidal positions, and layer norms before or
//! after each sub-layer as the file says.
//!
//! The encoder runs once per sentence and each decoder layer's cross-attention
//! keys and values are projected from its output once ([`Encoded`]). Decoding
//! keeps a key-value cache per hypothesis ([`Decoding`]), so a step costs one
//! token per hypothesis whatever the length so far; every hypothesis of a step
//! goes through each weight matrix together.
//!
//! Weights are f32 as stored (the exact tier) or per-row int8 for the big
//! matrices, which is faster and close but not identical.

use crate::cpu_math::{dot_f32, gelu_erf, layernorm, matmul as mm, parallel, quant_row_i8, W};
use crate::seq2seq_beam::{beam_search, BeamOpts, BeamOutput};
use anyhow::{bail, ensure, Context, Result};
use ojas_formats::gguf::{Gguf, Meta};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A layer norm's weight and bias.
type Norm = (Vec<f32>, Vec<f32>);
/// A projection's weight and bias.
type Proj = (W, Vec<f32>);

struct Attention {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    norm: Norm,
}

struct Layer {
    attn: Attention,
    /// Decoder layers only: attention over the encoder's output.
    cross: Option<Attention>,
    fc1: Proj,
    fc2: Proj,
    mlp_norm: Norm,
}

struct Stack {
    /// Token embeddings, always f32: rows are read as they are.
    embd: W,
    embd_norm: Option<Norm>,
    layers: Vec<Layer>,
    /// The norm after the last layer, present when layers normalise first.
    final_norm: Option<Norm>,
    heads: usize,
    /// Each sub-layer normalises its input (true) or its output (false).
    pre_norm: bool,
}

#[derive(Clone, Copy)]
enum Activation {
    Gelu,
    Relu,
}

pub struct CpuSeq2Seq {
    pub d: usize,
    pub n_enc: usize,
    pub n_dec: usize,
    pub src_vocab: usize,
    pub tgt_vocab: usize,
    /// Most source tokens, end token included.
    pub max_source: usize,
    /// Most decoder positions, start token included.
    pub max_target: usize,
    pub pad: u32,
    pub eos: u32,
    /// The token the decoder is started with.
    pub start: u32,
    enc: Stack,
    dec: Stack,
    /// The output projection; `None` when it is the decoder's embedding matrix, kept f32.
    out: Option<W>,
    /// What token embeddings are multiplied by.
    embd_scale: f32,
    /// Sinusoidal rows, `[positions × d]`; row `pos_offset + i` is position `i`.
    positions: Vec<f32>,
    pos_offset: usize,
    act: Activation,
    eps: f32,
    threads: usize,
    dotprod: bool,
}

/// One encoded sentence: per decoder layer, the cross-attention keys and values `[len × d]`.
pub struct Encoded {
    cross: Vec<(Vec<f32>, Vec<f32>)>,
    len: usize,
}

/// The decoder state of the hypotheses being extended over one encoded sentence.
pub struct Decoding<'a> {
    model: &'a CpuSeq2Seq,
    memory: &'a Encoded,
    /// Per hypothesis, per layer: self-attention keys and values `[steps × d]`.
    cache: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    steps: usize,
}

/// Run `f(i)` for every `i < n` across the shared pool; `f` writes row `i` of `out`.
fn par_rows(n: usize, width: usize, threads: usize, out: &mut [f32], f: impl Fn(usize, &mut [f32]) + Sync) {
    let addr = out.as_mut_ptr() as usize;
    let next = AtomicUsize::new(0);
    parallel(threads.min(n.max(1)), &|_, _| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n { break; }
        // SAFETY: each row index is claimed by exactly one thread, and rows are disjoint.
        let row = unsafe { std::slice::from_raw_parts_mut((addr as *mut f32).add(i * width), width) };
        f(i, row);
    });
}

/// One query over `n` keys and values `[n × d]`, per head: softmax(q·k / sqrt(hd)) · v.
fn attend(q: &[f32], keys: &[f32], vals: &[f32], n: usize, heads: usize, out: &mut [f32]) {
    let d = q.len();
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut sc = vec![0f32; n];
    for h in 0..heads {
        let span = h * hd..(h + 1) * hd;
        let qh = &q[span.clone()];
        let mut mx = f32::NEG_INFINITY;
        for (u, s) in sc.iter_mut().enumerate() {
            *s = dot_f32(qh, &keys[u * d + span.start..u * d + span.end]) * scale;
            mx = mx.max(*s);
        }
        let mut den = 0.0;
        for s in sc.iter_mut() { *s = (*s - mx).exp(); den += *s; }
        let o = &mut out[span.clone()];
        o.fill(0.0);
        for (u, s) in sc.iter().enumerate() {
            let w = s / den;
            for (a, b) in o.iter_mut().zip(&vals[u * d + span.start..u * d + span.end]) { *a += w * b; }
        }
    }
}

fn rows(x: &[f32], d: usize) -> Vec<&[f32]> { x.chunks_exact(d).collect() }

/// The values of an embedding matrix.
fn embedding(w: &W) -> &[f32] {
    match w {
        W::F32(v) => v,
        _ => unreachable!("embeddings are kept f32"),
    }
}

impl CpuSeq2Seq {
    /// Load the model. `exact` keeps every weight f32; otherwise the projection
    /// matrices become per-row int8.
    pub fn load(g: &mut Gguf, exact: bool) -> Result<CpuSeq2Seq> {
        let arch = g.arch();
        let key = |k: &str| format!("{arch}.{k}");
        let num = |g: &Gguf, k: &str| -> Result<usize> {
            g.meta_u32(&key(k)).map(|v| v as usize).with_context(|| format!("the file has no {}", key(k)))
        };
        let flag = |g: &Gguf, k: &str| g.meta_bool(&key(k)).unwrap_or(false);
        let d = num(g, "embedding_length")?;
        let (n_enc, n_dec) = (num(g, "encoder.block_count")?, num(g, "decoder.block_count")?);
        let (enc_heads, dec_heads) = (num(g, "encoder.attention.head_count")?, num(g, "decoder.attention.head_count")?);
        let (src_vocab, tgt_vocab) = (num(g, "encoder.vocab_size")?, num(g, "decoder.vocab_size")?);
        let (max_source, max_target) = (num(g, "encoder.context_length")?, num(g, "decoder.context_length")?);
        ensure!(d > 0 && enc_heads > 0 && dec_heads > 0 && d % enc_heads == 0 && d % dec_heads == 0,
            "width {d} does not divide into {enc_heads} encoder and {dec_heads} decoder heads");
        match g.meta.get(&key("position.kind")) {
            Some(Meta::Str(s)) if s == "sinusoidal" => {}
            other => bail!("positions of kind {other:?} are not built; only sinusoidal ones are"),
        }
        let act = match g.meta.get(&key("activation")) {
            Some(Meta::Str(s)) if s == "gelu" => Activation::Gelu,
            Some(Meta::Str(s)) if s == "relu" => Activation::Relu,
            other => bail!("activation {other:?} is neither gelu nor relu"),
        };
        let tok = |g: &Gguf, k: &str| num(g, &format!("token.{k}")).map(|v| v as u32);
        let (pad, eos, start) = (tok(g, "pad")?, tok(g, "eos")?, tok(g, "decoder_start")?);
        ensure!((eos as usize) < tgt_vocab && (start as usize) < tgt_vocab, "the end or start token is outside the target vocabulary");
        let pos_offset = num(g, "position.offset")?;
        let eps = g.meta_f32(&key("layer_norm_epsilon")).unwrap_or(1e-5);
        let embd_scale = if flag(g, "embedding.scale") { (d as f32).sqrt() } else { 1.0 };
        let (enc_pre, dec_pre) = (flag(g, "encoder.normalize_before"), flag(g, "decoder.normalize_before"));
        let (embd_ln, tied) = (flag(g, "embedding.layer_norm"), flag(g, "decoder.tied_output"));

        let dotprod = crate::cpu_math::fast_i8();
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        tracing::info!(target: "cpu:seq2seq", "d={d} enc={n_enc} dec={n_dec} vocab={src_vocab}/{tgt_vocab} | {}",
            if exact { "f32".to_string() } else { format!("q8 sdot={dotprod}") });

        let readf = |g: &mut Gguf, n: &str, len: usize| -> Result<Vec<f32>> {
            let (_, ty, b) = g.read_tensor(n)?;
            ensure!(ty == 0, "{n}: expected f32 (type {ty})");
            ensure!(b.len() == len * 4, "{n}: {} values where {len} are expected", b.len() / 4);
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let weight = |f: Vec<f32>, cols: usize| -> W {
            if exact { return W::F32(f); }
            let mut q = Vec::with_capacity(f.len());
            let mut scale = Vec::with_capacity(f.len() / cols);
            for row in f.chunks_exact(cols) {
                let (qr, sc) = quant_row_i8(row);
                q.extend_from_slice(&qr);
                scale.push(sc);
            }
            W::Q8 { q, scale }
        };
        let norm = |g: &mut Gguf, n: &str| -> Result<Norm> {
            Ok((readf(g, &format!("{n}.weight"), d)?, readf(g, &format!("{n}.bias"), d)?))
        };
        let proj = |g: &mut Gguf, n: &str, rows: usize, cols: usize| -> Result<Proj> {
            Ok((weight(readf(g, &format!("{n}.weight"), rows * cols)?, cols), readf(g, &format!("{n}.bias"), rows)?))
        };
        let attention = |g: &mut Gguf, p: &str| -> Result<Attention> {
            Ok(Attention {
                q: proj(g, &format!("{p}_q"), d, d)?, k: proj(g, &format!("{p}_k"), d, d)?,
                v: proj(g, &format!("{p}_v"), d, d)?, o: proj(g, &format!("{p}_o"), d, d)?,
                norm: norm(g, &format!("{p}_ln"))?,
            })
        };
        let stack = |g: &mut Gguf, pre: &str, n: usize, ffn: usize, vocab: usize, heads: usize, pre_norm: bool, cross: bool| -> Result<Stack> {
            let embd = W::F32(readf(g, &format!("{pre}.tok_embd"), vocab * d)?);
            let embd_norm = if embd_ln { Some(norm(g, &format!("{pre}.embd_ln"))?) } else { None };
            let mut layers = Vec::with_capacity(n);
            for i in 0..n {
                layers.push(Layer {
                    attn: attention(g, &format!("{pre}.{i}.attn"))?,
                    cross: if cross { Some(attention(g, &format!("{pre}.{i}.xattn"))?) } else { None },
                    fc1: proj(g, &format!("{pre}.{i}.fc1"), ffn, d)?,
                    fc2: proj(g, &format!("{pre}.{i}.fc2"), d, ffn)?,
                    mlp_norm: norm(g, &format!("{pre}.{i}.mlp_ln"))?,
                });
            }
            let final_norm = if pre_norm { Some(norm(g, &format!("{pre}_ln"))?) } else { None };
            Ok(Stack { embd, embd_norm, layers, final_norm, heads, pre_norm })
        };
        let enc_ffn = num(g, "encoder.feed_forward_length")?;
        let dec_ffn = num(g, "decoder.feed_forward_length")?;
        let enc = stack(g, "enc", n_enc, enc_ffn, src_vocab, enc_heads, enc_pre, false)?;
        let dec = stack(g, "dec", n_dec, dec_ffn, tgt_vocab, dec_heads, dec_pre, true)?;
        let out = match (tied, exact) {
            (true, true) => None,
            (true, false) => Some(weight(embedding(&dec.embd).to_vec(), d)),
            (false, _) => Some(weight(readf(g, "dec.out", tgt_vocab * d)?, d)),
        };

        // The reference's table, in its float32 steps: half sines then half cosines,
        // at frequencies 10000^(-i / (half - 1)).
        let half = d / 2;
        let n_pos = pos_offset + max_source.max(max_target) + 1;
        let step = (10000f64.ln() / (half.max(2) - 1) as f64) as f32;
        let mut positions = vec![0f32; n_pos * d];
        for p in 0..n_pos {
            for i in 0..half {
                let angle = p as f32 * (i as f32 * -step).exp();
                positions[p * d + i] = angle.sin();
                positions[p * d + half + i] = angle.cos();
            }
        }
        Ok(CpuSeq2Seq {
            d, n_enc, n_dec, src_vocab, tgt_vocab, max_source, max_target, pad, eos, start, enc, dec, out,
            embd_scale, positions, pos_offset, act, eps, threads, dotprod,
        })
    }

    fn norm(&self, x: &mut [f32], n: &Norm) {
        for row in x.chunks_exact_mut(self.d) {
            let y = layernorm(row, &n.0, &n.1, self.eps);
            row.copy_from_slice(&y);
        }
    }

    /// `x · wᵀ + b` for every row of `x`, flat.
    fn project(&self, p: &Proj, x: &[f32], cols: usize) -> Vec<f32> {
        let rows_out = p.1.len();
        let xs: Vec<&[f32]> = x.chunks_exact(cols).collect();
        let mut out = vec![vec![0f32; rows_out]; xs.len()];
        mm(&p.0, rows_out, cols, &xs, Some(&p.1), &mut out, self.threads, self.dotprod);
        out.concat()
    }

    /// A token's embedding plus its position. A padding token gets no position.
    fn embed(&self, stack: &Stack, tok: u32, index: usize, out: &mut [f32]) {
        let (d, t) = (self.d, tok as usize);
        for (o, e) in out.iter_mut().zip(&embedding(&stack.embd)[t * d..(t + 1) * d]) { *o = e * self.embd_scale; }
        if tok != self.pad {
            let p = self.pos_offset + index;
            for (o, e) in out.iter_mut().zip(&self.positions[p * d..(p + 1) * d]) { *o += e; }
        }
    }

    /// The feed-forward sub-layer over rows of `x`, residual and norms included.
    fn feed_forward(&self, ly: &Layer, pre_norm: bool, x: &mut [f32]) {
        let d = self.d;
        let mut h = x.to_vec();
        if pre_norm { self.norm(&mut h, &ly.mlp_norm); }
        let mut a = self.project(&ly.fc1, &h, d);
        match self.act {
            Activation::Gelu => for v in a.iter_mut() { *v = gelu_erf(*v); },
            Activation::Relu => for v in a.iter_mut() { *v = v.max(0.0); },
        }
        let f = self.project(&ly.fc2, &a, ly.fc1.1.len());
        for (a, b) in x.iter_mut().zip(&f) { *a += b; }
        if !pre_norm { self.norm(x, &ly.mlp_norm); }
    }

    /// Encode source tokens (tags and end token included, as the model was trained).
    pub fn encode(&self, ids: &[u32]) -> Result<Encoded> {
        let (d, n) = (self.d, ids.len());
        ensure!(n > 0 && n <= self.max_source, "{n} source tokens where 1 to {} are taken", self.max_source);
        if let Some(bad) = ids.iter().find(|t| **t as usize >= self.src_vocab) {
            bail!("source token {bad} is outside the vocabulary of {}", self.src_vocab);
        }
        let mut x = vec![0f32; n * d];
        // Positions count the tokens that are not padding.
        let mut seen = 0;
        for (t, row) in x.chunks_exact_mut(d).enumerate() {
            self.embed(&self.enc, ids[t], seen, row);
            if ids[t] != self.pad { seen += 1; }
        }
        if let Some(ln) = &self.enc.embd_norm { self.norm(&mut x, ln); }
        let (heads, pre) = (self.enc.heads, self.enc.pre_norm);
        for ly in &self.enc.layers {
            let mut h = x.clone();
            if pre { self.norm(&mut h, &ly.attn.norm); }
            let (q, k, v) = (self.project(&ly.attn.q, &h, d), self.project(&ly.attn.k, &h, d), self.project(&ly.attn.v, &h, d));
            let mut mixed = vec![0f32; n * d];
            par_rows(n, d, self.threads, &mut mixed, |t, row| attend(&q[t * d..(t + 1) * d], &k, &v, n, heads, row));
            let o = self.project(&ly.attn.o, &mixed, d);
            for (a, b) in x.iter_mut().zip(&o) { *a += b; }
            if !pre { self.norm(&mut x, &ly.attn.norm); }
            self.feed_forward(ly, pre, &mut x);
        }
        if let Some(ln) = &self.enc.final_norm { self.norm(&mut x, ln); }
        let cross = self.dec.layers.iter().map(|ly| {
            let c = ly.cross.as_ref().expect("decoder layers attend to the encoder");
            (self.project(&c.k, &x, d), self.project(&c.v, &x, d))
        }).collect();
        Ok(Encoded { cross, len: n })
    }

    /// A decoder over `memory` with no tokens fed yet.
    pub fn decoding<'a>(&'a self, memory: &'a Encoded) -> Decoding<'a> {
        Decoding { model: self, memory, cache: vec![vec![(Vec::new(), Vec::new()); self.n_dec]], steps: 0 }
    }

    /// Encode `ids` and beam-search the translation's tokens.
    pub fn translate(&self, ids: &[u32], opts: &BeamOpts) -> Result<BeamOutput> {
        let memory = self.encode(ids)?;
        let mut decoding = self.decoding(&memory);
        let most = self.max_target.saturating_sub(1);
        let opts = BeamOpts { max_new: opts.max_new.min(most), ..*opts };
        Ok(beam_search(&opts, self.start, self.eos, |parents, tokens| decoding.step(parents, tokens)))
    }
}

impl Decoding<'_> {
    /// Feed one token per hypothesis and return each one's vocabulary logits.
    /// `parents[i]` is the hypothesis of the previous step that hypothesis `i`
    /// continues; the first step has the one parent 0.
    pub fn step(&mut self, parents: &[usize], tokens: &[u32]) -> Vec<Vec<f32>> {
        let m = self.model;
        let (d, n) = (m.d, tokens.len());
        assert!(n == parents.len() && n > 0 && self.steps < m.max_target, "a decoder step past the model's positions");
        // Each hypothesis takes over its parent's cache; a parent continued twice is copied.
        let mut left = vec![0usize; self.cache.len()];
        for p in parents { left[*p] += 1; }
        self.cache = parents.iter().map(|&p| {
            left[p] -= 1;
            if left[p] == 0 { std::mem::take(&mut self.cache[p]) } else { self.cache[p].clone() }
        }).collect();

        let mut x = vec![0f32; n * d];
        for (b, row) in x.chunks_exact_mut(d).enumerate() { m.embed(&m.dec, tokens[b], self.steps, row); }
        if let Some(ln) = &m.dec.embd_norm { m.norm(&mut x, ln); }
        self.steps += 1;
        let (heads, pre, seq) = (m.dec.heads, m.dec.pre_norm, self.steps);
        for (l, ly) in m.dec.layers.iter().enumerate() {
            // Self-attention over the tokens so far: causal through the cache.
            let mut h = x.clone();
            if pre { m.norm(&mut h, &ly.attn.norm); }
            let (q, k, v) = (m.project(&ly.attn.q, &h, d), m.project(&ly.attn.k, &h, d), m.project(&ly.attn.v, &h, d));
            let mut mixed = vec![0f32; n * d];
            for b in 0..n {
                let (kc, vc) = &mut self.cache[b][l];
                kc.extend_from_slice(&k[b * d..(b + 1) * d]);
                vc.extend_from_slice(&v[b * d..(b + 1) * d]);
                attend(&q[b * d..(b + 1) * d], kc, vc, seq, heads, &mut mixed[b * d..(b + 1) * d]);
            }
            let o = m.project(&ly.attn.o, &mixed, d);
            for (a, b) in x.iter_mut().zip(&o) { *a += b; }
            if !pre { m.norm(&mut x, &ly.attn.norm); }

            // Cross-attention over the encoded sentence.
            let c = ly.cross.as_ref().expect("decoder layers attend to the encoder");
            let mut h = x.clone();
            if pre { m.norm(&mut h, &c.norm); }
            let q = m.project(&c.q, &h, d);
            let (ck, cv) = &self.memory.cross[l];
            for b in 0..n {
                attend(&q[b * d..(b + 1) * d], ck, cv, self.memory.len, heads, &mut mixed[b * d..(b + 1) * d]);
            }
            let o = m.project(&c.o, &mixed, d);
            for (a, b) in x.iter_mut().zip(&o) { *a += b; }
            if !pre { m.norm(&mut x, &c.norm); }

            m.feed_forward(ly, pre, &mut x);
        }
        if let Some(ln) = &m.dec.final_norm { m.norm(&mut x, ln); }
        let mut logits = vec![vec![0f32; m.tgt_vocab]; n];
        mm(m.out.as_ref().unwrap_or(&m.dec.embd), m.tgt_vocab, d, &rows(&x, d), None, &mut logits, m.threads, m.dotprod);
        logits
    }
}
