//! Pure-CPU qwen-family decoder — the CPU tier, no GPU required. Plugged into
//! the shared engine as a [`DecoderModel`], so `Engine::load_with(mode:"cpu")`
//! (or the automatic no-Metal fallback) chats through the same
//! tokenizer/template/cancel/session frontend as the GPU paths.
//!
//! Supports any GGUF the reader can decode (F32/F16/BF16/Q4_0/Q8_0/Q4_K/
//! Q5_K/Q6_K — quantized tensors are dequanted to f16 at load), dense
//! qwen2/qwen3/llama archs (RMSNorm, optional QKV bias, optional per-head
//! QK-norm, NeoX RoPE, GQA, SwiGLU, tied/untied head).
//!
//! Performance shape:
//! - hot dot: per-row f16→f32 hardware slice conversion (half's slice API)
//!   + unrolled f32 FMA that LLVM autovectorizes (NEON fmla).
//! - decode matvecs: deterministic row-parallel across threads.
//! - prefill: chunked — each weight row is converted/read once per chunk of
//!   M prompt tokens instead of once per token (the same weights-read-once
//!   approach as the GPU batched prefill; otherwise prefill is M×
//!   weight-bandwidth bound).

use crate::cpu_math::{argmax, matmul as mm, matvec as mv, dot_f32, rmsnorm, rmsnorm_inplace, silu, gelu, W, quant_row_i8};
use ojas_core::cancel::STREAM_CANCEL;
use ojas_core::Model as DecoderModel;
use ojas_formats::gguf::Gguf;
use anyhow::{bail, Result};
use half::f16;
use half::slice::HalfFloatSliceExt;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

/// Prompt tokens processed per prefill chunk (bounds scratch memory: a chunk
/// holds M×ffn f32 activations — 64×11008×4 ≈ 2.8 MB on a 2B model).
const CHUNK: usize = 64;

struct Kv {
    k: Vec<Vec<f32>>, // [layer] -> flat [pos * (n_kv*head_dim)]
    v: Vec<Vec<f32>>,
}

/// The first `rows[0]` rows of `w` (`k` wide), then the next `rows[1]`, and so on.
fn split_rows(w: W, k: usize, rows: &[usize]) -> Result<Vec<W>> {
    let mut at = 0usize;
    let mut out = Vec::new();
    for &r in rows {
        out.push(match &w {
            W::F32(v) => W::F32(v[at * k..(at + r) * k].to_vec()),
            W::F16(v) => W::F16(v[at * k..(at + r) * k].to_vec()),
            W::Q8 { q, scale } => W::Q8 { q: q[at * k..(at + r) * k].to_vec(), scale: scale[at..at + r].to_vec() },
            W::Q20 { .. } => bail!("a stacked ternary weight cannot be split"),
        });
        at += r;
    }
    Ok(out)
}

struct GemmaCfg {
    rope_local: ojas_arch::rope::RopeTable,
    window: usize,
    embed_scale: f32,
}

pub struct CpuQwen {
    d: usize,
    n_layers: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    ffn: usize,
    vocab: usize,
    rope: ojas_arch::rope::RopeTable,
    /// Gemma 3: the table of its local layers (five of every six), their window, the embedding
    /// scale, the attention scale, and whether each branch is closed by its own norm.
    gemma: Option<GemmaCfg>,
    attn_scale: f32,
    eps: f32,
    qk_norm: bool,
    w: HashMap<String, W>,           // big weights (f32 fast path or f16)
    f32w: HashMap<String, Vec<f32>>, // norms/biases (f32)
    threads: usize,
    dotprod: bool,
    kv: RefCell<Kv>,
    /// Set while [`CpuQwen::last_hidden`] runs: the normed last row is kept, not the logits.
    hidden_only: std::cell::Cell<bool>,
    hidden: RefCell<Vec<f32>>,
    /// Granite's multipliers: embedding, branches before the residual add, logits (divisor)
    scales: (f32, f32, f32),
    /// Mixture-of-experts files: the routing and each layer's experts (`None` for a dense layer).
    moe: Option<(crate::cpu_moe::CpuMoe, Vec<Option<crate::cpu_moe::MoeLayer>>)>,
}

impl CpuQwen {
    pub fn load(g: &mut Gguf) -> Result<CpuQwen> {
        let arch = g.arch();
        if !matches!(arch.as_str(), "qwen2" | "qwen3" | "llama" | "gemma3" | "phi3" | "qwen3moe" | "olmoe" | "granitemoe") {
            bail!("CPU mode supports qwen2/qwen3/qwen3moe/olmoe/llama/gemma3/phi3 GGUFs for now (got {arch})");
        }
        let moe_spec = ojas_arch::MoeSpec::from_gguf(g, &arch, g.meta_u32(&format!("{arch}.feed_forward_length")).unwrap_or(0) as usize);
        let mu = |k: &str| g.meta_u32(&format!("{arch}.{k}")).unwrap_or(0) as usize;
        let d = mu("embedding_length");
        let n_layers = mu("block_count");
        let n_head = mu("attention.head_count");
        let n_kv = mu("attention.head_count_kv");
        let ffn = mu("feed_forward_length");
        // Qwen3 sets attention.key_length independent of d/n_head (128 vs 64); honor it
        // like the GPU path, else fall back to d/n_head (qwen2/llama).
        let key_len = mu("attention.key_length");
        let head_dim = if key_len > 0 { key_len } else { d / n_head.max(1) };
        let rope_base = g.meta_f32(&format!("{arch}.rope.freq_base")).unwrap_or(1e6);
        let eps = g.meta_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        // Llama's GGUF weights are permuted for interleaved pairs; the file may carry `rope_freqs.weight`
        let rope = ojas_arch::rope::table(g, &arch, head_dim, rope_base, !matches!(arch.as_str(), "llama" | "granite" | "granitemoe"), true, 0)?;
        let gemma = if arch == "gemma3" {
            let local = g.meta_f32(&format!("{arch}.rope.local.freq_base")).unwrap_or(10000.0);
            Some(GemmaCfg {
                rope_local: ojas_arch::rope::table(g, &arch, head_dim, local, true, false, 0)?,
                window: g.meta_u32(&format!("{arch}.attention.sliding_window")).unwrap_or(512) as usize,
                embed_scale: (d as f32).sqrt(),
            })
        } else { None };
        let attn_scale = g.meta_f32(&format!("{arch}.attention.scale")).unwrap_or_else(|| {
            match (&gemma, g.meta_f32(&format!("{arch}.attention.query_pre_attn_scalar"))) {
                (Some(_), Some(s)) => 1.0 / s.sqrt(),
                (Some(_), None) if n_layers == 62 => 1.0 / ((d / n_head) as f32).sqrt(),
                _ => 1.0 / (head_dim as f32).sqrt(),
            }
        });
        let vocab = g.str_arr("tokenizer.ggml.tokens").map(|t| t.len()).unwrap_or(1).max(1);

        // Precision ladder (OJAS_CPU_PREC=q8|f32|f16): default q8 where the CPU
        // has int8 dot-product instructions (fewest bytes/token = fastest on a
        // byte-bound decode; per-row scales, same requant as the GPU q8 path);
        // f32 = exact tier when it fits OJAS_CPU_F32_GB; f16 = half-RAM fallback.
        let dotprod = crate::cpu_math::fast_i8();
        let f32_budget = ojas_core::config::var("OJAS_CPU_F32_GB").ok()
            .and_then(|v| v.parse::<f64>().ok()).unwrap_or(16.0) * 1e9;
        let approx_params = (n_layers * (2 * d * d + 2 * d * (n_kv * head_dim) + 3 * d * ffn) + vocab * d) as f64;
        let prec = ojas_core::config::var("OJAS_CPU_PREC").unwrap_or_else(|_|
            if dotprod { "q8".into() } else if approx_params * 4.0 <= f32_budget { "f32".into() } else { "f16".into() });
        let store_f32 = prec == "f32" && approx_params * 4.0 <= f32_budget;
        // OJAS_CPU_NO_Q20=1 forces ternary weights through the dequant+requant
        // ladder instead (for A/B-ing the native path).
        let native_q2 = ojas_core::config::var("OJAS_CPU_NO_Q20").is_err();
        let mut w: HashMap<String, W> = HashMap::new();
        let mut f32w = HashMap::new();
        // biases (qwen2) and per-head qk-norms (qwen3) are optional per arch
        let mut want: Vec<(String, bool)> =
            vec![("token_embd.weight".into(), false), ("output_norm.weight".into(), false)];
        for i in 0..n_layers {
            for (s, opt) in [
                ("attn_norm.weight", false), ("attn_q.weight", true), ("attn_qkv.weight", true), ("attn_q.bias", true),
                ("attn_k.weight", true), ("attn_k.bias", true), ("attn_v.weight", true),
                ("attn_v.bias", true), ("attn_output.weight", false),
                ("attn_q_norm.weight", true), ("attn_k_norm.weight", true),
                ("post_attention_norm.weight", true), ("post_ffw_norm.weight", true),
                ("ffn_norm.weight", false), ("ffn_gate.weight", true),
                ("ffn_up.weight", moe_spec.is_some()), ("ffn_down.weight", moe_spec.is_some()),
            ] {
                want.push((format!("blk.{i}.{s}"), opt));
            }
        }
        want.push(("output.weight".into(), true)); // untied head if present
        let n_want = want.len();
        for (name, optional) in &want {
            // Ternary Q2_0 (type 42) stays in its raw GGUF form: 2.125 bits/weight
            // resident instead of the 8 the q8 ladder would expand it to. Decode is
            // byte-bound, so this is ~3.8x fewer bytes/token and ~4x less RAM, which
            // is what lets an 8B model fit on a phone.
            if native_q2 && g.tensor_meta(name).is_some_and(|m| m.3 == 42) {
                match g.read_tensor_raw(name) {
                    Ok((_dims, _ty, raw)) => { w.insert(name.clone(), W::Q20 { raw }); continue; }
                    Err(e) => { if *optional { continue; } bail!("{name}: {e}"); }
                }
            }
            let Ok((dims, ty, bytes)) = g.read_tensor(name) else {
                if *optional { continue; }
                bail!("missing tensor {name}");
            };
            match ty {
                1 => {
                    let v: Vec<f16> = bytes.chunks_exact(2)
                        .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]]))).collect();
                    // norm-sized tensors stay f32-exact even under q8 (they're tiny)
                    let is_norm = name.ends_with("_norm.weight");
                    if prec == "q8" && !is_norm {
                        let mut f = vec![0f32; v.len()];
                        v.convert_to_f32_slice(&mut f);
                        // dims: [cols(K), rows(N)] for a matmul weight
                        let cols = dims.first().copied().unwrap_or(f.len() as u64) as usize;
                        let rows = f.len() / cols.max(1);
                        let mut q = Vec::with_capacity(f.len());
                        let mut scale = Vec::with_capacity(rows);
                        for r in 0..rows {
                            let (qr, sc) = quant_row_i8(&f[r * cols..(r + 1) * cols]);
                            q.extend_from_slice(&qr);
                            scale.push(sc);
                        }
                        w.insert(name.clone(), W::Q8 { q, scale });
                    } else if store_f32 && !is_norm {
                        let mut f = vec![0f32; v.len()];
                        v.convert_to_f32_slice(&mut f);
                        w.insert(name.clone(), W::F32(f));
                    } else {
                        w.insert(name.clone(), W::F16(v));
                    }
                }
                0 => {
                    let v: Vec<f32> = bytes.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    f32w.insert(name.clone(), v);
                }
                t => bail!("unsupported GGUF type {t} for {name}"),
            }
        }
        // Phi-3 stacks q, k and v in one tensor, and gate and up in `ffn_up`
        for i in 0..n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            if let Some(qkv) = w.remove(&p("attn_qkv.weight")) {
                let parts = split_rows(qkv, d, &[n_head * head_dim, n_kv * head_dim, n_kv * head_dim])?;
                for (n, part) in ["attn_q.weight", "attn_k.weight", "attn_v.weight"].iter().zip(parts) { w.insert(p(n), part); }
            }
            let routed = g.tensors.contains_key(&p("ffn_gate_exps.weight"));
            if !routed && !w.contains_key(&p("ffn_gate.weight")) {
                let up = w.remove(&p("ffn_up.weight")).ok_or_else(|| anyhow::anyhow!("missing tensor {}", p("ffn_up.weight")))?;
                let mut parts = split_rows(up, d, &[ffn, ffn])?;
                w.insert(p("ffn_up.weight"), parts.pop().unwrap());
                w.insert(p("ffn_gate.weight"), parts.pop().unwrap());
            }
            for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                if !w.contains_key(&p(n)) { bail!("missing tensor {}", p(n)); }
            }
        }
        let qk_norm = f32w.contains_key("blk.0.attn_q_norm.weight") || w.contains_key("blk.0.attn_q_norm.weight");
        // OJAS_CPU_THREADS pins the worker count. Defaults to all cores, but on
        // big.LITTLE phones the little cores gate every row-block join, so being
        // able to dial this to the big-core count matters.
        let threads = ojas_core::config::var("OJAS_CPU_THREADS").ok().and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .or_else(crate::cpu_math::perf_cores)
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
        tracing::info!(target: "cpu", "loaded {n_want} tensors ({d} dim, {n_layers} layers, {n_head}/{n_kv} heads, ffn {ffn}, vocab {vocab}, qk_norm={qk_norm}, prec={prec}, dotprod={dotprod}, {threads} threads)");
        let moe = match moe_spec {
            Some(spec) => {
                let m = crate::cpu_moe::CpuMoe::new(spec, d);
                let layers = (0..n_layers).map(|l| m.load_layer(g, l)).collect::<Result<Vec<_>>>()?;
                Some((m, layers))
            }
            None => None,
        };
        let sc = |k: &str| g.meta_f32(&format!("{arch}.{k}")).filter(|&s| s > 0.0).unwrap_or(1.0);
        let scales = (sc("embedding_scale"), sc("residual_scale"), sc("logit_scale"));
        Ok(CpuQwen {
            scales, moe,
            d, n_layers, n_head, n_kv, head_dim, ffn, vocab, rope, gemma, attn_scale, eps, qk_norm, w, f32w, threads, dotprod,
            kv: RefCell::new(Kv { k: vec![Vec::new(); n_layers], v: vec![Vec::new(); n_layers] }),
            hidden_only: std::cell::Cell::new(false), hidden: RefCell::new(Vec::new()),
        })
    }

    fn norm_w(&self, name: &str) -> Vec<f32> {
        // per-head norm weights may be stored f16 or f32 depending on the GGUF
        if let Some(v) = self.f32w.get(name) { return v.clone(); }
        match &self.w[name] {
            W::F32(v) => v.clone(),
            W::F16(v) => v.iter().map(|h| h.to_f32()).collect(),
            // norms are F32 in every ternary GGUF observed; safety net only
            W::Q20 { raw } => crate::cpu_math::dequant_q2_0_row(raw, raw.len() / 34 * 128),
            W::Q8 { q, scale } => {
                // norms are stored exact; this path is only a safety net
                let cols = q.len() / scale.len();
                q.iter().enumerate().map(|(i, &b)| b as f32 * scale[i / cols]).collect()
            }
        }
    }

    /// Run `m` tokens through all layers, filling KV. `logits_last` returns
    /// the final token's logits (decode); prefill passes false.
    fn forward_batch(&self, tokens: &[u32], base_pos: usize, logits_last: bool) -> Option<Vec<f32>> {
        let (d, hd) = (self.d, self.head_dim);
        let kvdim = self.n_kv * hd;
        let qdim = self.n_head * hd;   // == d on qwen2/llama, but n_head*key_length on qwen3
        let m = tokens.len();
        let mut xs: Vec<Vec<f32>> = tokens.iter()
            .map(|&t| { let t = t as usize; match &self.w["token_embd.weight"] {
                W::F32(v) => v[t * d..(t + 1) * d].to_vec(),
                W::F16(v) => (0..d).map(|i| v[t * d + i].to_f32()).collect(),
                W::Q8 { q, scale } => q[t * d..(t + 1) * d].iter().map(|&b| b as f32 * scale[t]).collect(),
                W::Q20 { raw } => {
                    let rb = d / 128 * 34;
                    crate::cpu_math::dequant_q2_0_row(&raw[t * rb..(t + 1) * rb], d)
                }
            } })
            .collect();
        if let Some(gm) = &self.gemma {
            for x in xs.iter_mut() { for v in x.iter_mut() { *v *= gm.embed_scale; } }
        }
        let (embed_mul, res, logit_div) = self.scales;
        if embed_mul != 1.0 { for x in xs.iter_mut() { for v in x.iter_mut() { *v *= embed_mul; } } }
        let kv = &mut *self.kv.borrow_mut();
        // Attention reads rows 0..base_pos+t by position, so the cache must hold exactly
        // base_pos rows before this batch appends. Rows past base_pos belong to whatever
        // sequence ran before (another request with a different prefix) and would be
        // attended to as if they were this one's. Same rule as `CpuSsm`.
        for l in 0..self.n_layers {
            assert!(kv.k[l].len() >= base_pos * kvdim, "KV holds {} rows, forward at {base_pos}", kv.k[l].len() / kvdim);
            kv.k[l].truncate(base_pos * kvdim);
            kv.v[l].truncate(base_pos * kvdim);
        }
        let mut q = vec![vec![0f32; qdim]; m];
        let mut k = vec![vec![0f32; kvdim]; m];
        let mut v = vec![vec![0f32; kvdim]; m];
        let mut attn = vec![vec![0f32; qdim]; m];
        let mut o = vec![vec![0f32; d]; m];
        let mut gate = vec![vec![0f32; self.ffn]; m];
        let mut up = vec![vec![0f32; self.ffn]; m];
        let mut down = vec![vec![0f32; d]; m];

        for l in 0..self.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            // Gemma 3: five local layers (window, own rotary base) to every global one
            let local = self.gemma.is_some() && (l + 1) % 6 != 0;
            let rope = match (&self.gemma, local) { (Some(gm), true) => &gm.rope_local, _ => &self.rope };
            let window = match (&self.gemma, local) { (Some(gm), true) => gm.window, _ => usize::MAX };
            // ---- attention ----
            let hs: Vec<Vec<f32>> = xs.iter().map(|x| rmsnorm(x, &self.f32w[&p("attn_norm.weight")], self.eps)).collect();
            let hrefs: Vec<&[f32]> = hs.iter().map(|h| h.as_slice()).collect();
            mm(&self.w[&p("attn_q.weight")], qdim, d, &hrefs, self.f32w.get(&p("attn_q.bias")).map(|b| b.as_slice()), &mut q, self.threads, self.dotprod);
            mm(&self.w[&p("attn_k.weight")], kvdim, d, &hrefs, self.f32w.get(&p("attn_k.bias")).map(|b| b.as_slice()), &mut k, self.threads, self.dotprod);
            mm(&self.w[&p("attn_v.weight")], kvdim, d, &hrefs, self.f32w.get(&p("attn_v.bias")).map(|b| b.as_slice()), &mut v, self.threads, self.dotprod);
            let (qn, kn) = if self.qk_norm {
                (Some(self.norm_w(&p("attn_q_norm.weight"))), Some(self.norm_w(&p("attn_k_norm.weight"))))
            } else { (None, None) };
            for (t, tok_pos) in (base_pos..base_pos + m).enumerate() {
                // a norm weight as wide as the whole q (or k) row is one norm over the row (OLMoE), else one per head
                if let Some(w) = qn.as_ref().filter(|w| w.len() == qdim && qdim != hd) { rmsnorm_inplace(&mut q[t], w, self.eps); }
                if let Some(w) = kn.as_ref().filter(|w| w.len() == kvdim && qdim != hd) { rmsnorm_inplace(&mut k[t], w, self.eps); }
                let per_head = |w: &Option<Vec<f32>>| w.as_ref().filter(|w| w.len() == hd).cloned();
                for hh in 0..self.n_head {
                    let qv = &mut q[t][hh * hd..(hh + 1) * hd];
                    if let Some(w) = per_head(&qn) { rmsnorm_inplace(qv, &w, self.eps); }
                    rope.apply(qv, tok_pos);
                }
                for hh in 0..self.n_kv {
                    let kvv = &mut k[t][hh * hd..(hh + 1) * hd];
                    if let Some(w) = per_head(&kn) { rmsnorm_inplace(kvv, &w, self.eps); }
                    rope.apply(kvv, tok_pos);
                }
                kv.k[l].extend_from_slice(&k[t]);
                kv.v[l].extend_from_slice(&v[t]);
            }
            // causal attention: token t sees positions 0..=base_pos+t
            let t_attn = std::time::Instant::now();
            let scale = self.attn_scale;
            let group = self.n_head / self.n_kv;
            // One job per (token, head): each writes a disjoint hd-slice of attn,
            // so this parallelizes with no coordination beyond the row counter.
            // Its cost grows with context while the matmuls' does not, so a serial
            // version degrades on long prompts.
            let n_head = self.n_head;
            let jobs = m * n_head;
            let attn_addr = attn.as_mut_ptr() as usize;
            let (kk, vv) = (&kv.k[l], &kv.v[l]);
            let qref = &q;
            let next = std::sync::atomic::AtomicUsize::new(0);
            let body = |_id: usize, _nt: usize| {
                let mut scores = Vec::new();
                loop {
                    let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if j >= jobs { break; }
                    let (t, hh) = (j / n_head, j % n_head);
                    let seq = base_pos + t + 1;
                    let kvh = hh / group;
                    let qh = &qref[t][hh * hd..(hh + 1) * hd];
                    scores.clear();
                    scores.resize(seq, 0.0f32);
                    let first = seq.saturating_sub(window);
                    for (tt, s) in scores.iter_mut().enumerate().skip(first) {
                        let kt = &kk[tt * kvdim + kvh * hd..tt * kvdim + kvh * hd + hd];
                        *s = dot_f32(qh, kt) * scale;
                    }
                    scores.drain(..first);
                    let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let mut denom = 0.0;
                    for s in scores.iter_mut() { *s = (*s - mx).exp(); denom += *s; }
                    for i in 0..hd {
                        let mut acc = 0.0;
                        for (j, s) in scores.iter().enumerate() {
                            acc += s * vv[(first + j) * kvdim + kvh * hd + i];
                        }
                        // SAFETY: (t,hh) is claimed by exactly one worker, and
                        // heads write disjoint hd-wide slices of row t.
                        unsafe {
                            let av = &mut *(attn_addr as *mut Vec<f32>).add(t);
                            av[hh * hd + i] = acc / denom;
                        }
                    }
                }
            };
            crate::cpu_math::parallel(self.threads, &body);
            if crate::cpu_math::PROF.load(std::sync::atomic::Ordering::Relaxed) {
                crate::cpu_math::T_ATTN.fetch_add(t_attn.elapsed().as_nanos() as u64,
                                                  std::sync::atomic::Ordering::Relaxed);
            }
            let arefs: Vec<&[f32]> = attn.iter().map(|a| a.as_slice()).collect();
            mm(&self.w[&p("attn_output.weight")], d, qdim, &arefs, None, &mut o, self.threads, self.dotprod);
            if self.gemma.is_some() {
                let pw = self.norm_w(&p("post_attention_norm.weight"));
                for t in 0..m { o[t] = rmsnorm(&o[t], &pw, self.eps); }
            }
            for t in 0..m { for i in 0..d { xs[t][i] += res * o[t][i]; } }
            // ---- FFN (SwiGLU) ----
            let h2s: Vec<Vec<f32>> = xs.iter().map(|x| rmsnorm(x, &self.f32w[&p("ffn_norm.weight")], self.eps)).collect();
            let h2refs: Vec<&[f32]> = h2s.iter().map(|h| h.as_slice()).collect();
            if let Some((cm, layers)) = &self.moe {
                if let Some(lay) = &layers[l] {
                    match cm.forward(lay, &h2s) {
                        Ok(ys) => { for t in 0..m { for i in 0..d { xs[t][i] += res * ys[t][i]; } } }
                        Err(e) => { eprintln!("CpuQwen experts: {e:#}"); return None; }
                    }
                    continue;
                }
            }
            mm(&self.w[&p("ffn_gate.weight")], self.ffn, d, &h2refs, None, &mut gate, self.threads, self.dotprod);
            mm(&self.w[&p("ffn_up.weight")], self.ffn, d, &h2refs, None, &mut up, self.threads, self.dotprod);
            let act = if self.gemma.is_some() { gelu } else { silu };
            let acts: Vec<Vec<f32>> = (0..m).map(|t| (0..self.ffn).map(|i| act(gate[t][i]) * up[t][i]).collect()).collect();
            let actrefs: Vec<&[f32]> = acts.iter().map(|a| a.as_slice()).collect();
            mm(&self.w[&p("ffn_down.weight")], d, self.ffn, &actrefs, None, &mut down, self.threads, self.dotprod);
            if self.gemma.is_some() {
                let pw = self.norm_w(&p("post_ffw_norm.weight"));
                for t in 0..m { down[t] = rmsnorm(&down[t], &pw, self.eps); }
            }
            for t in 0..m { for i in 0..d { xs[t][i] += res * down[t][i]; } }
        }
        if !logits_last { return None; }
        let xn = rmsnorm(&xs[m - 1], &self.f32w["output_norm.weight"], self.eps);
        if self.hidden_only.get() { *self.hidden.borrow_mut() = xn; return Some(Vec::new()); }
        let head = self.w.get("output.weight").unwrap_or(&self.w["token_embd.weight"]);
        let mut lg = mv(head, self.vocab, self.d, &xn, None, self.threads, self.dotprod);
        if logit_div != 1.0 { for v in lg.iter_mut() { *v /= logit_div; } }
        Some(lg)
    }
}

impl CpuQwen {
    /// The last token's hidden state after the final norm, for a sequence read from
    /// position 0: what a last-token-pooled embedding model returns. With
    /// `OJAS_CPU_PREC=f32` the weights and every activation are float32.
    pub fn last_hidden(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() { bail!("an embedding needs at least one token"); }
        self.reset_session();
        let (head, tail) = tokens.split_at(tokens.len() - 1);
        let mut pos = 0;
        for chunk in head.chunks(CHUNK) {
            self.forward_batch(chunk, pos, false);
            pos += chunk.len();
        }
        self.hidden_only.set(true);
        self.forward_batch(tail, pos, true);
        self.hidden_only.set(false);
        Ok(std::mem::take(&mut *self.hidden.borrow_mut()))
    }
}

impl DecoderModel for CpuQwen {
    fn n_layers(&self) -> usize { self.n_layers }
    fn hidden_dim(&self) -> usize { self.d }
    fn prefill(&self, tokens: &[u32], base_pos: usize) {
        let mut pos = base_pos;
        for chunk in tokens.chunks(CHUNK) {
            // CPU prefill takes real time — honor Stop between chunks
            if STREAM_CANCEL.load(Ordering::Relaxed) { return; }
            self.forward_batch(chunk, pos, false);
            pos += chunk.len();
        }
    }
    fn forward_id(&self, token: u32, pos: usize) -> u32 {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return u32::MAX; }
        argmax(&self.forward_batch(&[token], pos, true).unwrap()) as u32
    }
    fn forward_logits(&self, token: u32, pos: usize) -> Option<Vec<f32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return None; }
        self.forward_batch(&[token], pos, true)
    }
    fn reset_session(&self) {
        let kv = &mut *self.kv.borrow_mut();
        kv.k.iter_mut().chain(kv.v.iter_mut()).for_each(Vec::clear);
    }
}
