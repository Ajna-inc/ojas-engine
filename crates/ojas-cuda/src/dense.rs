//! A dense GQA decoder on CUDA for the qwen2 and qwen3 families, as a library type that
//! implements [`ojas_core::Model`].
//!
//! It is the `decode_fast` example's graph made into a model: `block_q8_0` weights read as the
//! file stores them with `__dp4a`, an f16 KV cache, and a token step whose launch arguments never
//! change, so it records once as a CUDA graph and replays. The token id and the position live in
//! a two-int device buffer (`ctl`). Qwen3's per-head q/k RMSNorm is added.
//!
//! Limits, each refused at load rather than ignored:
//! * every projection and the embedding must be `Q8_0` (the other formats have GEMV/GEMM kernels
//!   in `gemm_q.rs`, but no dp4a decode path is wired here yet);
//! * `qwen2` and `qwen3` only: interleaved RoPE (llama), sandwich norms, GELU, experts and
//!   recurrent layers are refused by `ArchSpec::require_dense`;
//! * the hidden size is at most 4096 (`rmsnorm_q8` staging) and the context at most 4096
//!   (`attention_short_g` keeps one score per position in shared memory);
//! * prefill runs one token at a time through the decode graph: correct, not fast.
use std::cell::RefCell;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_arch::ArchSpec;
use ojas_core::{Device, KernelRuntime, Model};
use ojas_formats::gguf::Gguf;

use crate::{CuBuf, CudaGpu, Recorded};

const Q8_0: u32 = 8;
/// `attention_short_g`'s shared score array.
const MAX_SEQ: usize = 4096;

struct Q80 {
    w: CuBuf,
    rows: usize,
    k: usize,
}

fn q80(gpu: &CudaGpu, g: &mut Gguf, name: &str) -> Result<Q80> {
    let (dims, ty, bytes) = g.read_tensor_raw(name)?;
    ensure!(ty == Q8_0, "{name} is {} ({ty}), not Q8_0: the CUDA dense decoder has no kernel for it yet",
            ojas_formats::gguf::gguf_type_name(ty));
    let k = dims[0] as usize;
    ensure!(k % 32 == 0, "{name}: K={k} is not a multiple of 32");
    let rows = dims.iter().product::<u64>() as usize / k;
    Ok(Q80 { w: gpu.upload_bytes(&bytes)?, rows, k })
}

fn f32_tensor(g: &mut Gguf, name: &str) -> Result<Vec<f32>> {
    let (_, ty, bytes) = g.read_tensor(name)?;
    Ok(match ty {
        0 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        1 => bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        other => bail!("tensor '{name}': unexpected type {other}"),
    })
}

struct Layer {
    attn_norm: CuBuf,
    ffn_norm: CuBuf,
    qkv_bias: Option<CuBuf>,
    qk_norm: Option<(CuBuf, CuBuf)>,
    wq: Q80,
    wk: Q80,
    wv: Q80,
    wo: Q80,
    wg: Q80,
    wu: Q80,
    wd: Q80,
}

pub struct CudaDense {
    gpu: CudaGpu,
    d: usize,
    ffn: usize,
    vocab: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    rope_base: f32,
    context: usize,
    layers: Vec<Layer>,
    embd: Q80,
    /// `None` = tied: the embedding table is the head.
    head: Option<Q80>,
    out_norm: CuBuf,
    x: CuBuf,
    q: CuBuf,
    kvec: CuBuf,
    vvec: CuBuf,
    att: CuBuf,
    hb: CuBuf,
    logits: CuBuf,
    xq: CuBuf,
    d8: CuBuf,
    d8sum: CuBuf,
    zero_bias: CuBuf,
    kcache: Vec<CuBuf>,
    vcache: Vec<CuBuf>,
    ctl: RefCell<CuBuf>,
    graph: RefCell<Option<Recorded>>,
    /// The step without the final norm and the head: what an embedding reads.
    trunk: RefCell<Option<Recorded>>,
    /// `output_norm.weight` on the host, for the embedding's final norm.
    out_norm_host: Vec<f32>,
    /// The last error from a `Model` method (the trait cannot return one); see [`CudaDense::take_error`].
    last_error: RefCell<Option<String>>,
}

impl CudaDense {
    pub fn load(g: &mut Gguf, context: usize) -> Result<Self> {
        let a = ArchSpec::from_gguf(g)?;
        ensure!(matches!(a.arch.as_str(), "qwen2" | "qwen3"),
                "CudaDense runs qwen2 and qwen3; got {}", a.arch);
        a.require_dense(&["qkv_bias", "qk_norm"])?;
        let (n_layer, d, ffn, vocab, eps) = (a.n_layers, a.d, a.ffn, a.vocab, a.eps);
        let l0 = a.layers[0];
        let (n_head, n_kv, hd) = (l0.n_head as usize, l0.n_kv as usize, l0.head_dim as usize);
        ensure!(d <= 4096, "d={d} exceeds rmsnorm_q8's 4096-float staging");
        ensure!(hd <= 512 && hd % 2 == 0, "head_dim {hd} unsupported by attention_short_g");
        ensure!(a.layers.iter().all(|l| l.n_head as usize == n_head && l.n_kv as usize == n_kv
                && l.head_dim as usize == hd), "per-layer head shapes differ");
        ensure!(context >= 2, "context {context} is too small: need at least 2 positions");
        let context = if context > MAX_SEQ {
            eprintln!("CudaDense: requested context {context} exceeds the kernel limit of {MAX_SEQ}; \
                       using {MAX_SEQ} (positions past it are refused with an error)");
            MAX_SEQ
        } else { context };

        let mut gpu = CudaGpu::new(0)?;
        for fam in ["ops", "gemv", "gemv_q8", "attn_core"] {
            gpu.ensure_family(fam).with_context(|| format!("compiling CUDA family {fam}"))?;
        }
        let embd = q80(&gpu, g, "token_embd.weight")?;
        ensure!(embd.rows == vocab, "token_embd has {} rows, vocabulary is {vocab}", embd.rows);
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let m = |g: &mut Gguf, n: &str| q80(&gpu, g, &format!("blk.{l}.{n}.weight"));
            let b = |g: &mut Gguf, n: &str| f32_tensor(g, &format!("blk.{l}.{n}.bias")).ok();
            let qkv_bias = match (b(g, "attn_q"), b(g, "attn_k"), b(g, "attn_v")) {
                (Some(mut x), Some(y), Some(z)) => { x.extend(y); x.extend(z); Some(gpu.upload(&x)) }
                (None, None, None) => None,
                _ => bail!("blk.{l}: some but not all of attn_q/k/v.bias are present"),
            };
            let qk_norm = if a.qk_norm {
                let qn = f32_tensor(g, &format!("blk.{l}.attn_q_norm.weight"))?;
                let kn = f32_tensor(g, &format!("blk.{l}.attn_k_norm.weight"))?;
                ensure!(qn.len() == hd && kn.len() == hd, "blk.{l}: q/k norm length is not head_dim {hd}");
                Some((gpu.upload(&qn), gpu.upload(&kn)))
            } else { None };
            let lay = Layer {
                attn_norm: gpu.upload(&f32_tensor(g, &format!("blk.{l}.attn_norm.weight"))?),
                ffn_norm: gpu.upload(&f32_tensor(g, &format!("blk.{l}.ffn_norm.weight"))?),
                qkv_bias, qk_norm,
                wq: m(g, "attn_q")?, wk: m(g, "attn_k")?, wv: m(g, "attn_v")?, wo: m(g, "attn_output")?,
                wg: m(g, "ffn_gate")?, wu: m(g, "ffn_up")?, wd: m(g, "ffn_down")?,
            };
            ensure!(lay.wq.rows == n_head * hd && lay.wk.rows == n_kv * hd && lay.wv.rows == n_kv * hd,
                    "blk.{l}: q/k/v row counts disagree with {n_head} heads, {n_kv} kv heads of {hd}");
            ensure!(lay.wq.k == d && lay.wk.k == d && lay.wv.k == d && lay.wg.k == d && lay.wu.k == d,
                    "blk.{l}: an input projection's K is not d={d}");
            ensure!(lay.wo.k == lay.wq.rows && lay.wo.rows == d, "blk.{l}: attn_output shape");
            ensure!(lay.wg.rows == ffn && lay.wu.rows == ffn && lay.wd.k == ffn && lay.wd.rows == d,
                    "blk.{l}: ffn shapes disagree with feed_forward_length {ffn}");
            layers.push(lay);
        }
        let out_norm_host = f32_tensor(g, "output_norm.weight")?;
        let out_norm = gpu.upload(&out_norm_host);
        let head = if a.tied_head() { None } else { Some(q80(&gpu, g, &a.lm_head)?) };
        let hrows = head.as_ref().unwrap_or(&embd);
        ensure!(hrows.k == d && hrows.rows == vocab, "lm_head shape");

        let kvdim = n_kv * hd;
        let qdim = n_head * hd;
        let qmax = d.max(ffn).max(qdim);
        let kcache = (0..n_layer).map(|_| gpu.alloc(context * kvdim / 2)).collect();
        let vcache = (0..n_layer).map(|_| gpu.alloc(context * kvdim / 2)).collect();
        let zero_bias = gpu.alloc(qdim + 2 * kvdim);
        let ctl_init: Vec<u8> = [1i32, 0i32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let ctl = gpu.upload_bytes(&ctl_init)?;
        Ok(CudaDense {
            d, ffn, vocab, n_head, n_kv, hd, eps, rope_base: l0.rope_base, context,
            embd, head, out_norm, layers, kcache, vcache, zero_bias,
            x: gpu.alloc(d), q: gpu.alloc(qdim), kvec: gpu.alloc(kvdim), vvec: gpu.alloc(kvdim),
            att: gpu.alloc(qdim), hb: gpu.alloc(ffn), logits: gpu.alloc(vocab),
            xq: gpu.alloc_bytes(qmax)?, d8: gpu.alloc(qmax / 32), d8sum: gpu.alloc(qmax / 32),
            ctl: RefCell::new(ctl), graph: RefCell::new(None), trunk: RefCell::new(None), out_norm_host, last_error: RefCell::new(None), gpu,
        })
    }

    fn step(&self, enc: &<CudaGpu as Device>::Enc, ctl: &CuBuf, head_too: bool) -> Result<()> {
        let gpu = &self.gpu;
        let (d, ffn, hd, eps) = (self.d, self.ffn, self.hd, self.eps);
        let (nh, nkv) = (self.n_head, self.n_kv);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let group = nh / nkv.max(1);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let rows_grid = |n: usize| [(n as u32).div_ceil(8), 1, 1];
        let (nq_rope, nk_rope) = ((qdim / 2) as u32, (kvdim / 2) as u32);
        gpu.dispatch(enc, "embed_q80_g", &[(&self.embd.w, 0), (&self.x, 0), (ctl, 0)], &[d as u32],
                     [8, 1, 1], [128, 1, 1])?;
        for (li, l) in self.layers.iter().enumerate() {
            gpu.dispatch(enc, "rmsnorm_q8",
                         &[(&self.x, 0), (&l.attn_norm, 0), (&self.xq, 0), (&self.d8, 0), (&self.d8sum, 0)],
                         &[d as u32, eps.to_bits()], [1, 1, 1], [256, 1, 1])?;
            let bias = l.qkv_bias.as_ref().unwrap_or(&self.zero_bias);
            gpu.dispatch(enc, "qkv_q80_dp4a",
                         &[(&l.wq.w, 0), (&l.wk.w, 0), (&l.wv.w, 0), (&self.xq, 0), (&self.d8, 0),
                           (&self.q, 0), (&self.kvec, 0), (&self.vvec, 0), (bias, 0)],
                         &[d as u32, qdim as u32, kvdim as u32],
                         rows_grid(qdim + 2 * kvdim), [256, 1, 1])?;
            if let Some((qn, kn)) = &l.qk_norm {
                gpu.dispatch(enc, "qk_rmsnorm",
                             &[(&self.q, 0), (&self.kvec, 0), (qn, 0), (kn, 0)],
                             &[hd as u32, nh as u32, nkv as u32, eps.to_bits()],
                             [(nh + nkv) as u32, 1, 1], [32, 1, 1])?;
            }
            gpu.dispatch(enc, "rope_qk_g", &[(&self.q, 0), (&self.kvec, 0), (ctl, 0)],
                         &[hd as u32, hd as u32, self.rope_base.to_bits(), nq_rope, nk_rope],
                         [(nq_rope + nk_rope).div_ceil(128), 1, 1], [128, 1, 1])?;
            gpu.dispatch(enc, "store_kv2_g",
                         &[(&self.kcache[li], 0), (&self.vcache[li], 0), (&self.kvec, 0), (&self.vvec, 0), (ctl, 0)],
                         &[kvdim as u32, kvdim as u32], [(kvdim as u32).div_ceil(256), 1, 1], [256, 1, 1])?;
            gpu.dispatch(enc, "attention_short_g",
                         &[(&self.q, 0), (&self.kcache[li], 0), (&self.vcache[li], 0), (&self.att, 0), (ctl, 0)],
                         &[hd as u32, kvdim as u32, group as u32, scale.to_bits()],
                         [nh as u32, 1, 1], [256, 1, 1])?;
            gpu.dispatch(enc, "quantize_q8_1", &[(&self.att, 0), (&self.xq, 0), (&self.d8, 0), (&self.d8sum, 0)],
                         &[qdim as u32], [(qdim / 32) as u32, 1, 1], [32, 1, 1])?;
            gpu.dispatch(enc, "gemv_q80_dp4a_accum",
                         &[(&l.wo.w, 0), (&self.xq, 0), (&self.d8, 0), (&self.x, 0)],
                         &[qdim as u32, d as u32], rows_grid(d), [256, 1, 1])?;
            gpu.dispatch(enc, "rmsnorm_q8",
                         &[(&self.x, 0), (&l.ffn_norm, 0), (&self.xq, 0), (&self.d8, 0), (&self.d8sum, 0)],
                         &[d as u32, eps.to_bits()], [1, 1, 1], [256, 1, 1])?;
            gpu.dispatch(enc, "ffn_gu_q80_dp4a",
                         &[(&l.wg.w, 0), (&l.wu.w, 0), (&self.xq, 0), (&self.d8, 0), (&self.hb, 0)],
                         &[d as u32, ffn as u32, 0], rows_grid(ffn), [256, 1, 1])?;
            gpu.dispatch(enc, "quantize_q8_1", &[(&self.hb, 0), (&self.xq, 0), (&self.d8, 0), (&self.d8sum, 0)],
                         &[ffn as u32], [(ffn / 32) as u32, 1, 1], [32, 1, 1])?;
            gpu.dispatch(enc, "gemv_q80_dp4a_accum",
                         &[(&l.wd.w, 0), (&self.xq, 0), (&self.d8, 0), (&self.x, 0)],
                         &[ffn as u32, d as u32], rows_grid(d), [256, 1, 1])?;
        }
        if !head_too { return Ok(()); }
        gpu.dispatch(enc, "rmsnorm_q8",
                     &[(&self.x, 0), (&self.out_norm, 0), (&self.xq, 0), (&self.d8, 0), (&self.d8sum, 0)],
                     &[d as u32, eps.to_bits()], [1, 1, 1], [256, 1, 1])?;
        let head = self.head.as_ref().unwrap_or(&self.embd);
        gpu.dispatch(enc, "gemv_q80_dp4a", &[(&head.w, 0), (&self.xq, 0), (&self.d8, 0), (&self.logits, 0)],
                     &[d as u32, self.vocab as u32], rows_grid(self.vocab), [256, 1, 1])?;
        gpu.dispatch(enc, "argmax_ctl", &[(&self.logits, 0), (ctl, 0)], &[self.vocab as u32],
                     [1, 1, 1], [256, 1, 1])?;
        Ok(())
    }

    /// Run the recorded step for `token` at `pos`; leaves the argmax in `ctl[0]`.
    fn run(&self, token: u32, pos: usize) -> Result<()> { self.run_graph(token, pos, true) }

    fn run_graph(&self, token: u32, pos: usize, head_too: bool) -> Result<()> {
        ensure!(pos < self.context, "position {pos} is past the CUDA context of {}", self.context);
        ensure!((token as usize) < self.vocab, "token {token} is outside the vocabulary");
        {
            let mut ctl = self.ctl.borrow_mut();
            let b: Vec<u8> = [token as i32, pos as i32].iter().flat_map(|v| v.to_le_bytes()).collect();
            self.gpu.write_bytes(&mut ctl, 0, &b)?;
        }
        let mut graph = if head_too { self.graph.borrow_mut() } else { self.trunk.borrow_mut() };
        if graph.is_none() {
            let ctl = self.ctl.borrow();
            let rec = self.gpu.capture(&mut |_| {
                let enc = self.gpu.begin();
                self.step(&enc, &ctl, head_too)
            })?;
            *graph = Some(rec.ok_or_else(|| anyhow!("stream capture produced no graph"))?);
        }
        self.gpu.replay(graph.as_ref().unwrap())
    }

    fn argmax(&self) -> Result<u32> {
        let mut b = [0u8; 8];
        self.gpu.read_bytes(&self.ctl.borrow(), 0, &mut b)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32)
    }
}

impl CudaDense {
    /// Feed `tokens` from `base_pos` without sampling; errors instead of panicking.
    pub fn try_prefill(&self, tokens: &[u32], base_pos: usize) -> Result<()> {
        for (i, &t) in tokens.iter().enumerate() {
            self.run(t, base_pos + i)?;
        }
        self.gpu.sync()
    }

    /// The last token's hidden state after the final norm, f32, for a sequence read
    /// from position 0: what a last-token-pooled embedding model returns. The stack
    /// runs on the file's Q8_0 weights; the residual is read back in f32 and the final
    /// RMSNorm is applied on the host.
    pub fn last_hidden(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "an embedding needs at least one token");
        for (i, &t) in tokens.iter().enumerate() {
            self.run_graph(t, i, false)?;
        }
        self.gpu.sync()?;
        let mut x = vec![0f32; self.d];
        self.gpu.read(&self.x, &mut x);
        let ms = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / self.d as f64;
        let inv = 1.0 / (ms + self.eps as f64).sqrt();
        Ok(x.iter().zip(&self.out_norm_host).map(|(v, w)| (*v as f64 * inv) as f32 * w).collect())
    }

    /// The logits after the last of `tokens`, read from position 0: what a decoder used
    /// as a reranker scores. Every earlier token runs without the head.
    pub fn last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "a score needs at least one token");
        let (last, head) = tokens.split_last().expect("checked above");
        for (i, &t) in head.iter().enumerate() {
            self.run_graph(t, i, false)?;
        }
        self.try_forward_logits(*last, head.len())
    }

    /// One step; the argmax token.
    pub fn try_forward_id(&self, token: u32, pos: usize) -> Result<u32> {
        self.run(token, pos)?;
        self.argmax()
    }

    /// One step; the full logits.
    pub fn try_forward_logits(&self, token: u32, pos: usize) -> Result<Vec<f32>> {
        self.run(token, pos)?;
        let mut lg = vec![0f32; self.vocab];
        self.gpu.read(&self.logits, &mut lg);
        Ok(lg)
    }

    /// The error recorded by the last failing `Model` call (`Model` has no way to return one).
    /// `forward_id` returns `u32::MAX` (outside any vocabulary) when it fails.
    pub fn take_error(&self) -> Option<String> { self.last_error.borrow_mut().take() }

    fn note<T>(&self, what: &str, r: Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                let msg = format!("CudaDense {what}: {e:#}");
                eprintln!("{msg}");
                *self.last_error.borrow_mut() = Some(msg);
                None
            }
        }
    }
}

impl Model for CudaDense {
    fn context_capacity(&self) -> usize { self.context }
    fn n_layers(&self) -> usize { self.layers.len() }
    fn hidden_dim(&self) -> usize { self.d }

    fn prefill(&self, tokens: &[u32], base_pos: usize) {
        self.note("prefill", self.try_prefill(tokens, base_pos));
    }

    fn reset_session(&self) {}

    fn forward_id(&self, token: u32, pos: usize) -> u32 {
        self.note("decode", self.try_forward_id(token, pos)).unwrap_or(u32::MAX)
    }

    fn forward_logits(&self, token: u32, pos: usize) -> Option<Vec<f32>> {
        self.note("decode", self.try_forward_logits(token, pos))
    }
}
