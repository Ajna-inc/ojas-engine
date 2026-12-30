//! A qwen2 or qwen3 decoder as a sentence embedder on CUDA: the hidden state of each
//! sequence's last token after the final norm.
//!
//! The stack runs over a packed batch of sequences like [`crate::CudaBert`]: weights are
//! f16 (a quantized file is dequantized on load), activations f32 with every matmul one
//! tensor-core pass, attention causal through per-row key spans, so many sequences share
//! a pass and nothing is processed one token at a time. Token rows are gathered on the
//! host from the embedding table, which therefore never sits on the card.

use crate::qwen35::{blocks, bytes_f32, f32_bytes, u32s_bytes};
use crate::{CuBuf, CudaGpu};
use anyhow::{bail, ensure, Context, Result};
use ojas_arch::ArchSpec;
use ojas_core::KernelRuntime;
use ojas_formats::gguf::Gguf;
use std::cell::RefCell;

struct Mat {
    w: CuBuf,
    n: usize,
    k: usize,
}

struct Layer {
    attn_norm: CuBuf,
    ffn_norm: CuBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    bq: Option<CuBuf>,
    bk: Option<CuBuf>,
    bv: Option<CuBuf>,
    qk_norm: Option<(CuBuf, CuBuf)>,
    o: Mat,
    /// `[gate; up]`, `2 * ffn` rows.
    gu: Mat,
    down: Mat,
}

struct Arena {
    cap: usize,
    x: CuBuf,
    h: CuBuf,
    q: CuBuf,
    kb: CuBuf,
    vb: CuBuf,
    kh: CuBuf,
    vh: CuBuf,
    att: CuBuf,
    gu: CuBuf,
    ffn: CuBuf,
    pos: CuBuf,
    span: CuBuf,
}

pub struct CudaDecEmbed {
    gpu: CudaGpu,
    d: usize,
    ffn: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    rope_base: f32,
    max_positions: usize,
    vocab: usize,
    /// `[vocab, d]` f16 on the host.
    embd: Vec<u16>,
    out_norm: Vec<f32>,
    layers: Vec<Layer>,
    arena: RefCell<Option<Arena>>,
}

fn f16_of(g: &mut Gguf, name: &str) -> Result<Vec<u8>> {
    let v = g.read_f32(name).with_context(|| format!("reading {name}"))?;
    Ok(v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect())
}

impl CudaDecEmbed {
    pub fn load(ordinal: usize, g: &mut Gguf, max_positions: usize) -> Result<CudaDecEmbed> {
        let a = ArchSpec::from_gguf(g)?;
        ensure!(matches!(a.arch.as_str(), "qwen2" | "qwen3"), "this embedder runs qwen2 and qwen3; got {}", a.arch);
        a.require_dense(&["qkv_bias", "qk_norm"])?;
        let (d, ffn, vocab, eps) = (a.d, a.ffn, a.vocab, a.eps);
        let l0 = a.layers[0];
        let (n_head, n_kv, hd) = (l0.n_head as usize, l0.n_kv as usize, l0.head_dim as usize);
        ensure!(a.layers.iter().all(|l| l.n_head as usize == n_head && l.n_kv as usize == n_kv && l.head_dim as usize == hd),
            "per-layer head shapes differ");
        ensure!(hd <= 512 && hd % 32 == 0 && hd % 2 == 0, "head width {hd} is not supported by the attention kernels");
        let mut gpu = CudaGpu::new(ordinal)?;
        for fam in ["ops", "gemm_f16", "vision", "bert", "attn_bidir"] {
            gpu.ensure_family(fam).with_context(|| format!("compiling CUDA family {fam}"))?;
        }
        let (qdim, kvdim) = (n_head * hd, n_kv * hd);
        let mat = |g: &mut Gguf, names: &[String], n: usize, k: usize| -> Result<Mat> {
            let mut bytes = Vec::new();
            for name in names { bytes.extend(f16_of(g, name)?); }
            ensure!(bytes.len() == n * k * 2, "{}: {} values, expected {n} x {k}", names[0], bytes.len() / 2);
            Ok(Mat { w: gpu.upload_bytes(&bytes)?, n, k })
        };
        let vec_f32 = |g: &mut Gguf, name: &str| -> Result<CuBuf> { gpu.upload_bytes(&f32_bytes(&g.read_f32(name)?)) };
        let opt = |g: &mut Gguf, name: &str| -> Result<Option<CuBuf>> {
            if g.tensors.contains_key(name) { Ok(Some(vec_f32(g, name)?)) } else { Ok(None) }
        };
        let t0 = std::time::Instant::now();
        let mut layers = Vec::with_capacity(a.n_layers);
        for l in 0..a.n_layers {
            let p = |t: &str| format!("blk.{l}.{t}");
            layers.push(Layer {
                attn_norm: vec_f32(g, &p("attn_norm.weight"))?, ffn_norm: vec_f32(g, &p("ffn_norm.weight"))?,
                q: mat(g, &[p("attn_q.weight")], qdim, d)?, k: mat(g, &[p("attn_k.weight")], kvdim, d)?,
                v: mat(g, &[p("attn_v.weight")], kvdim, d)?,
                bq: opt(g, &p("attn_q.bias"))?, bk: opt(g, &p("attn_k.bias"))?, bv: opt(g, &p("attn_v.bias"))?,
                qk_norm: if a.qk_norm { Some((vec_f32(g, &p("attn_q_norm.weight"))?, vec_f32(g, &p("attn_k_norm.weight"))?)) } else { None },
                o: mat(g, &[p("attn_output.weight")], d, qdim)?,
                gu: mat(g, &[p("ffn_gate.weight"), p("ffn_up.weight")], 2 * ffn, d)?,
                down: mat(g, &[p("ffn_down.weight")], d, ffn)?,
            });
        }
        let embd: Vec<u16> = f16_of(g, "token_embd.weight")?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        ensure!(embd.len() == vocab * d, "token_embd.weight holds {} values, expected {vocab} x {d}", embd.len());
        let out_norm = g.read_f32("output_norm.weight")?;
        gpu.sync()?;
        tracing::info!(target: "cuda:embed", "loaded {} decoder blocks as f16 in {:.1}s | d={d} heads={n_head}/{n_kv} hd={hd}",
            layers.len(), t0.elapsed().as_secs_f64());
        Ok(CudaDecEmbed { gpu, d, ffn, n_head, n_kv, hd, eps, rope_base: l0.rope_base, max_positions, vocab, embd, out_norm, layers,
                          arena: RefCell::new(None) })
    }

    pub fn width(&self) -> usize { self.d }
    pub fn max_positions(&self) -> usize { self.max_positions }

    fn k(&self, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        self.gpu.dispatch_profiled(&crate::KernelProfile::from_env(), name, bufs, consts, grid, block).with_context(|| format!("launching {name}"))
    }

    fn mm(&self, x: &CuBuf, w: &Mat, y: &CuBuf, rows: usize, accum: bool) -> Result<()> {
        self.k("gemm_mm_f16", &[(x, 0), (&w.w, 0), (y, 0)], &[w.k as u32, w.n as u32, accum as u32, rows as u32],
               [blocks(w.n, 128), blocks(rows, 128), 1], [256, 1, 1])
    }

    fn bias(&self, y: &CuBuf, b: &Option<CuBuf>, n: usize, rows: usize) -> Result<()> {
        let Some(b) = b else { return Ok(()) };
        let t = n * rows;
        self.k("add_rowbias_m", &[(y, 0), (b, 0)], &[n as u32, t as u32], [blocks(t, 256), 1, 1], [256, 1, 1])
    }

    fn alloc(&self, cap: usize) -> Result<Arena> {
        let (d, qdim, kvdim) = (self.d, self.n_head * self.hd, self.n_kv * self.hd);
        let f = |n: usize| self.gpu.alloc_bytes(n * 4);
        Ok(Arena {
            cap, x: f(cap * d)?, h: f(cap * d)?, q: f(cap * qdim)?, kb: f(cap * kvdim)?, vb: f(cap * kvdim)?,
            kh: self.gpu.alloc_bytes((cap + 64) * kvdim * 2)?, vh: self.gpu.alloc_bytes((cap + 64) * kvdim * 2)?,
            att: f(cap * qdim)?, gu: f(cap * 2 * self.ffn)?, ffn: f(cap * self.ffn)?, pos: f(cap)?, span: f(2 * cap)?,
        })
    }

    /// The last token's hidden state after the final norm, per sequence.
    pub fn last_hidden(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let (d, qdim, kvdim, hd) = (self.d, self.n_head * self.hd, self.n_kv * self.hd, self.hd);
        ensure!(!seqs.is_empty() && seqs.iter().all(|s| !s.is_empty()), "every sequence needs at least one token");
        for (i, s) in seqs.iter().enumerate() {
            ensure!(s.len() <= self.max_positions, "sequence {i} has {} tokens, past the {} this embedder takes", s.len(), self.max_positions);
            ensure!(s.iter().all(|&t| (t as usize) < self.vocab), "sequence {i} holds a token id outside the {}-token vocabulary", self.vocab);
        }
        let m: usize = seqs.iter().map(Vec::len).sum();
        let mut slot = self.arena.borrow_mut();
        if slot.as_ref().is_none_or(|a| a.cap < m) {
            let cap = m.max(slot.as_ref().map_or(0, |a| a.cap * 2)).div_ceil(32) * 32;
            *slot = None;
            *slot = Some(self.alloc(cap)?);
        }
        let a = slot.as_mut().expect("allocated above");
        let (mut x, mut pos, mut span) = (Vec::with_capacity(m * d), Vec::with_capacity(m), Vec::with_capacity(2 * m));
        let mut start = 0usize;
        for s in seqs {
            for (j, &t) in s.iter().enumerate() {
                x.extend(self.embd[t as usize * d..(t as usize + 1) * d].iter().map(|&b| half::f16::from_bits(b).to_f32()));
                pos.push(j as u32);
                span.extend_from_slice(&[start as u32, (start + j + 1) as u32]);
            }
            start += s.len();
        }
        self.gpu.write_bytes(&mut a.x, 0, &f32_bytes(&x))?;
        self.gpu.write_bytes(&mut a.pos, 0, &u32s_bytes(&pos))?;
        self.gpu.write_bytes(&mut a.span, 0, &u32s_bytes(&span))?;
        let a = &*a;
        let (m32, d32) = (m as u32, d as u32);
        let el = |t: usize| [blocks(t, 256), 1, 1];
        let scale = 1.0 / (hd as f32).sqrt();
        let group = (self.n_head / self.n_kv.max(1)) as u32;
        let eps = self.eps.to_bits();
        for l in &self.layers {
            self.k("bert_rmsnorm_m", &[(&a.x, 0), (&l.attn_norm, 0), (&a.h, 0)], &[d32, eps], [m32, 1, 1], [256, 1, 1])?;
            self.mm(&a.h, &l.q, &a.q, m, false)?;
            self.mm(&a.h, &l.k, &a.kb, m, false)?;
            self.mm(&a.h, &l.v, &a.vb, m, false)?;
            self.bias(&a.q, &l.bq, qdim, m)?;
            self.bias(&a.kb, &l.bk, kvdim, m)?;
            self.bias(&a.vb, &l.bv, kvdim, m)?;
            if let Some((qn, kn)) = &l.qk_norm {
                self.k("bert_headnorm_m", &[(&a.q, 0), (qn, 0)], &[hd as u32, qdim as u32, eps], [(m * self.n_head) as u32, 1, 1], [128, 1, 1])?;
                self.k("bert_headnorm_m", &[(&a.kb, 0), (kn, 0)], &[hd as u32, kvdim as u32, eps], [(m * self.n_kv) as u32, 1, 1], [128, 1, 1])?;
            }
            self.k("bert_rope_m", &[(&a.q, 0), (&a.pos, 0)], &[hd as u32, self.rope_base.to_bits(), qdim as u32, m32], el(m * qdim / 2), [256, 1, 1])?;
            self.k("bert_rope_m", &[(&a.kb, 0), (&a.pos, 0)], &[hd as u32, self.rope_base.to_bits(), kvdim as u32, m32], el(m * kvdim / 2), [256, 1, 1])?;
            self.k("copy_f32_half", &[(&a.kb, 0), (&a.kh, 0)], &[(m * kvdim) as u32], el(m * kvdim), [256, 1, 1])?;
            self.k("copy_f32_half", &[(&a.vb, 0), (&a.vh, 0)], &[(m * kvdim) as u32], el(m * kvdim), [256, 1, 1])?;
            self.k("attention_m_bidir_span", &[(&a.q, 0), (&a.kh, 0), (&a.vh, 0), (&a.att, 0), (&a.span, 0)],
                   &[hd as u32, kvdim as u32, m32, group, scale.to_bits(), self.n_head as u32], [(m * self.n_head) as u32, 1, 1], [256, 1, 1])?;
            self.mm(&a.att, &l.o, &a.x, m, true)?;
            self.k("bert_rmsnorm_m", &[(&a.x, 0), (&l.ffn_norm, 0), (&a.h, 0)], &[d32, eps], [m32, 1, 1], [256, 1, 1])?;
            self.mm(&a.h, &l.gu, &a.gu, m, false)?;
            let t = m * self.ffn;
            self.k("ffn_gu_rows", &[(&a.gu, 0), (&a.ffn, 0)], &[self.ffn as u32, t as u32, 2], el(t), [256, 1, 1])?;
            self.mm(&a.ffn, &l.down, &a.x, m, true)?;
        }
        self.gpu.sync()?;
        let mut out = Vec::with_capacity(seqs.len());
        let mut end = 0usize;
        for s in seqs {
            end += s.len();
            let mut b = vec![0u8; d * 4];
            self.gpu.read_bytes(&a.x, (end - 1) * d * 4, &mut b)?;
            let row = bytes_f32(&b);
            let ms = row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (ms + self.eps as f64).sqrt();
            out.push(row.iter().zip(&self.out_norm).map(|(v, w)| (*v as f64 * inv) as f32 * w).collect());
        }
        if !out.iter().all(|r: &Vec<f32>| r.iter().all(|v| v.is_finite())) { bail!("the decoder produced a non-finite hidden state"); }
        Ok(out)
    }
}
