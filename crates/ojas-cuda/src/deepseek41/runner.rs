//! `CudaDs41`: the `deepseek41` model on CUDA, everything but the attention kernels.
//!
//! Per layer (see docs/plans/WP01): Engram injection on the layers that have it, four-stream
//! hyper-connection mix (single-pass: the collapse weights lag one sublayer), attention, router,
//! shared expert plus routed experts streamed through `experts::ExpertPools`, post-mix. The
//! attention layer is behind `Ds41AttnLayer::run_chunk` (the interface this runner needs from the
//! attention side: normed input `[n][d]` f32, chunk start position, optional source layer rows;
//! output `[n][d]` f32 plus the layer's selection for its consumers).
//!
//! Dense matrices stay in their file formats (Q8_0 / Q5_K / Q6_K) and are read in place by the
//! quantised GEMV and GEMM kernels. The attention weights are still uploaded as f32 (the layer
//! driver takes the CPU oracle's structures), so a run holds about 0.5 GB of attention weights
//! per layer: enough for a prefix of layers, not for all 40 on a 24 GB card.

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_arch::deepseek41::{Ds41Config, LayerMode};
use ojas_core::{Device, KernelRuntime};
use ojas_cpu::cpu_ds41_attn::{CompWeights, Dims, IndexWeights, LayerSpec, LayerWeights, RopeParams};
use std::time::Instant;

use super::attn::{ChunkOut, Ds41AttnLayer, FileComp, FileIndex, FileWeights, RawMat, Source};
use super::engram::EngramHost;
use super::experts::{ExpertPools, PoolConfig, PoolStats};
use super::load::Ds41Layout;
use crate::{CuBuf, CudaGpu};

fn blocks(n: usize, b: usize) -> u32 {
    n.div_ceil(b) as u32
}

/// A dense matrix kept in its file format, `y[m][n] = x[m][k] . W[n][k]`.
pub struct QLin {
    pub w: CuBuf,
    pub k: usize,
    pub n: usize,
    pub ty: u32,
}

impl QLin {
    pub fn load(g: &CudaGpu, l: &mut Ds41Layout, name: &str) -> Result<Self> {
        let loc = l.loc(name)?.clone();
        ensure!(loc.dims.len() == 2, "{name}: not a matrix");
        ensure!(matches!(loc.ggml_type, 8 | 13 | 14), "{name}: type {} has no dense kernel", loc.ggml_type);
        let bytes = l.read_raw(name)?;
        Ok(Self { w: g.upload_bytes(&bytes)?, k: loc.dims[0] as usize, n: loc.dims[1] as usize, ty: loc.ggml_type })
    }

    /// Queue `y = x . W^T` for `m` rows. `x` and `y` are `(buffer, byte offset)`.
    pub fn apply(&self, g: &CudaGpu, enc: &<CudaGpu as Device>::Enc, x: (&CuBuf, u64), m: usize, y: (&CuBuf, u64)) -> Result<()> {
        let (k, n, mu) = (self.k as u32, self.n as u32, m as u32);
        if m == 1 && self.k % 32 == 0 {
            let xh = g.alloc_bytes(self.k * 2)?;
            g.dispatch(enc, "copy_f32_half", &[(x.0, x.1), (&xh, 0)], &[k], [blocks(self.k, 256), 1, 1], [256, 1, 1])?;
            let name = match self.ty {
                8 => "gemv_q8_0",
                13 => "gemv_q5k",
                _ => "gemv_q6k",
            };
            return g.dispatch(enc, name, &[(&xh, 0), (&self.w, 0), (y.0, y.1)], &[k, n, 0], [blocks(self.n, 8), 1, 1], [256, 1, 1]);
        }
        let name = match self.ty {
            8 => "gemm_mm_q8_0",
            13 => "gemm_mm_q5k",
            _ => "gemm_mm_q6k",
        };
        g.dispatch(enc, name, &[(x.0, x.1), (&self.w, 0), (y.0, y.1)], &[k, n, 0, mu], [blocks(self.n, 128), blocks(m, 64), 1], [256, 1, 1])
    }
}

struct Mix {
    pre: CuBuf,
    post: CuBuf,
    comb: CuBuf,
}

struct HcW {
    fnw: CuBuf,
    scale: CuBuf,
    base: CuBuf,
}

struct EngramLayer {
    ei: usize,
    kv: QLin,
    gate: CuBuf,
}

struct LayerRt {
    attn: Ds41AttnLayer,
    attn_norm: CuBuf,
    ffn_norm: CuBuf,
    hc_attn: HcW,
    hc_ffn: HcW,
    router: CuBuf,
    router_bias: CuBuf,
    sh_gate: QLin,
    sh_up: QLin,
    sh_down: QLin,
    engram: Option<EngramLayer>,
}

#[derive(Clone, Debug)]
pub struct Ds41Opts {
    /// Layers to run (a prefix of the model); 0 = all.
    pub layers: usize,
    /// Largest chunk of tokens one pass handles.
    pub max_chunk: usize,
    /// Longest sequence the attention state is sized for.
    pub max_ctx: usize,
    /// Load the output head (needed for logits).
    pub with_head: bool,
    /// Card arena bytes for routed experts (0 = what is free minus `reserve`).
    pub arena_bytes: u64,
    pub reserve: u64,
    pub pool: Option<PoolConfig>,
    pub engram_cache_bytes: usize,
}

impl Default for Ds41Opts {
    fn default() -> Self {
        let layers = std::env::var("OJAS_DS41_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        Self {
            layers,
            max_chunk: std::env::var("OJAS_DS_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v >= 1).unwrap_or(32),
            max_ctx: 2048,
            with_head: true,
            arena_bytes: std::env::var("OJAS_DS_ARENA_GB").ok().and_then(|v| v.parse::<f64>().ok()).map_or(0, |g| (g * (1u64 << 30) as f64) as u64),
            reserve: 2 << 30,
            pool: None,
            engram_cache_bytes: 1 << 30,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Timing {
    pub embed: f64,
    pub engram: f64,
    pub engram_late: f64,
    pub attn: f64,
    pub moe_router: f64,
    pub moe_fetch: f64,
    pub moe_compute: f64,
    pub moe_setup: f64,
    pub head: f64,
}

pub struct CudaDs41 {
    pub g: CudaGpu,
    pub cfg: Ds41Config,
    pub layout: Ds41Layout,
    layers: Vec<LayerRt>,
    nl: usize,
    pub pools: ExpertPools,
    pub engram: Option<EngramHost>,
    out_norm: Option<CuBuf>,
    head: Option<QLin>,
    opts: Ds41Opts,
    /// Tokens seen so far (the Engram hash looks back over them).
    pub toks: Vec<u32>,
    pos: usize,
    /// Layers of router look-ahead in decode (`OJAS_DS_LOOK`, default 0 = off: measured no faster, see the notes).
    look: usize,
    pub t: Timing,
    /// Keep the residual (`[n][4][d]`) after every layer of the last chunk in `hidden`.
    pub keep_hidden: bool,
    pub hidden: Vec<Vec<f32>>,
}

fn rope_for(cfg: &Ds41Config, ratio: u32) -> RopeParams {
    if ratio == 0 {
        return RopeParams::plain(cfg.rope_base);
    }
    match &cfg.yarn {
        Some(y) => RopeParams::yarn(cfg.compress_rope_base, y.factor, y.original_context, y.beta_fast, y.beta_slow),
        None => RopeParams::plain(cfg.compress_rope_base),
    }
}

impl CudaDs41 {
    pub fn dims(cfg: &Ds41Config) -> Dims {
        Dims {
            d: cfg.n_embd,
            n_head: cfg.n_head,
            hd: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            q_rank: cfg.q_lora_rank,
            o_groups: cfg.o_groups,
            o_rank: cfg.o_lora_rank,
            window: cfg.sliding_window,
            idx_heads: cfg.indexer_n_head,
            idx_dim: cfg.indexer_head_dim,
            top_k: cfg.indexer_top_k,
            rms_eps: cfg.rms_eps,
        }
    }

    pub fn layer_spec(cfg: &Ds41Config, il: usize) -> LayerSpec {
        let ratio = cfg.compress_ratios[il];
        LayerSpec {
            mode: cfg.mode(il),
            ratio,
            rope: rope_for(cfg, ratio),
            make_candidates: cfg.candidate.as_ref().filter(|c| c.source_layer == il).map(|c| (c.block_size as usize, c.top_k_blocks as usize)),
        }
    }

    /// The attention weights of layer `il` as the oracle's f32 structures.
    pub fn attn_weights(l: &mut Ds41Layout, il: usize) -> Result<LayerWeights> {
        let cfg = l.cfg.clone();
        let mut f = |s: &str| -> Result<Vec<f32>> {
            let n = format!("blk.{il}.{s}");
            l.gguf_mut().read_f32(&n).with_context(|| format!("reading {n}"))
        };
        let comp = if cfg.is_kv_source(il) {
            Some(CompWeights {
                wkv: f("attn_compressor_kv.weight")?,
                wgate: if cfg.compress_ratios[il] > 1 { Some(f("attn_compressor_gate.weight")?) } else { None },
                norm: f("attn_compressor_norm.weight")?,
                ik_w: f("indexer.attn_k.weight")?,
                ik_norm: f("indexer.k_norm.weight")?,
            })
        } else {
            None
        };
        let index = if cfg.is_index_source(il) {
            Some(IndexWeights { wq_b: f("indexer.attn_q_b.weight")?, proj: f("indexer.proj.weight")? })
        } else {
            None
        };
        Ok(LayerWeights {
            wq_a: f("attn_q_a.weight")?,
            q_norm: f("attn_q_a_norm.weight")?,
            wq_b: f("attn_q_b.weight")?,
            wkv: f("attn_kv.weight")?,
            kv_norm: f("attn_kv_a_norm.weight")?,
            sinks: f("attn_sinks.weight")?,
            wo_a: f("attn_output_a.weight")?,
            wo_b: f("attn_output_b.weight")?,
            comp,
            index,
        })
    }

    /// The attention weights of layer `il` in the file's own formats (what the card keeps).
    pub fn attn_file_weights(l: &mut Ds41Layout, il: usize) -> Result<FileWeights> {
        let cfg = l.cfg.clone();
        let mut raw = |l: &mut Ds41Layout, s: &str| -> Result<RawMat> {
            let n = format!("blk.{il}.{s}");
            let loc = l.loc(&n)?.clone();
            ensure!(loc.dims.len() == 2, "{n}: not a matrix");
            let bytes = l.read_raw(&n).with_context(|| format!("reading {n}"))?;
            Ok(RawMat { ty: loc.ggml_type, k: loc.dims[0] as usize, n: loc.dims[1] as usize, bytes })
        };
        let vec = |l: &mut Ds41Layout, s: &str| -> Result<Vec<f32>> {
            let n = format!("blk.{il}.{s}");
            l.gguf_mut().read_f32(&n).with_context(|| format!("reading {n}"))
        };
        let comp = if cfg.is_kv_source(il) {
            Some(FileComp {
                wkv: raw(l, "attn_compressor_kv.weight")?,
                wgate: if cfg.compress_ratios[il] > 1 { Some(raw(l, "attn_compressor_gate.weight")?) } else { None },
                norm: vec(l, "attn_compressor_norm.weight")?,
                ik_w: vec(l, "indexer.attn_k.weight")?,
                ik_norm: vec(l, "indexer.k_norm.weight")?,
            })
        } else {
            None
        };
        let index = if cfg.is_index_source(il) {
            Some(FileIndex { wq_b: raw(l, "indexer.attn_q_b.weight")?, proj: raw(l, "indexer.proj.weight")? })
        } else {
            None
        };
        Ok(FileWeights {
            wq_a: raw(l, "attn_q_a.weight")?,
            q_norm: vec(l, "attn_q_a_norm.weight")?,
            wq_b: raw(l, "attn_q_b.weight")?,
            wkv: raw(l, "attn_kv.weight")?,
            kv_norm: vec(l, "attn_kv_a_norm.weight")?,
            sinks: vec(l, "attn_sinks.weight")?,
            wo_a: raw(l, "attn_output_a.weight")?,
            wo_b: raw(l, "attn_output_b.weight")?,
            comp,
            index,
        })
    }

    /// Refuse, with the numbers, when the card cannot hold the dense weights, the attention state
    /// and a minimal expert cache.
    fn check_memory(layout: &Ds41Layout, g: &CudaGpu, nl: usize, opts: &Ds41Opts) -> Result<()> {
        let cfg = &layout.cfg;
        let dense: u64 = layout.tensors.values().filter(|t| {
            let il = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok());
            il.is_none_or(|i| i < nl) && !t.name.contains("_exps.") && t.name != "token_embd.weight" && t.name != "per_layer_token_embd.weight"
        }).map(|t| t.bytes).sum();
        // attention state: window ring, compressed rows and index keys at the longest context
        let state: u64 = (0..nl).map(|il| {
            let r = cfg.compress_ratios[il].max(1) as u64;
            let rows = opts.max_ctx as u64 / r + 8;
            let ring = (cfg.sliding_window as u64 + opts.max_chunk as u64) * 1024;
            let comp = if cfg.is_kv_source(il) { rows * (1024 + 256) } else { 0 };
            ring + comp
        }).sum();
        let blob = layout.experts.first().map_or(0, |t| t.iter().map(|x| x.expert_bytes()).sum::<u64>());
        let min_arena = (opts.max_chunk.min(8) as u64 * cfg.n_expert_used as u64 * blob).min(2 << 30).max(1 << 30);
        let need = dense + state + opts.reserve + min_arena;
        let (free, total) = g.mem_info()?;
        ensure!(
            free as u64 >= need,
            "deepseek41 on CUDA needs about {:.1} GB of free card memory ({:.1} GB dense weights for {nl} layers + {:.1} GB attention state + {:.1} GB for a minimal expert cache + {:.1} GB reserve); {:.1} GB of {:.1} GB are free. Use a card of 24 GB or more with nothing else on it, or lower the context.",
            need as f64 / 1e9, dense as f64 / 1e9, state as f64 / 1e9, min_arena as f64 / 1e9, opts.reserve as f64 / 1e9, free as f64 / 1e9, total as f64 / 1e9
        );
        Ok(())
    }

    pub fn load(path: &str, opts: Ds41Opts) -> Result<Self> {
        let mut layout = Ds41Layout::open(path)?;
        let cfg = layout.cfg.clone();
        let nl = if opts.layers == 0 { cfg.n_layer } else { opts.layers.min(cfg.n_layer) };
        let mut g = CudaGpu::new(0)?;
        for fam in ["deepseek41", "deepseek41_attn", "gemm_f16", "gemm_q", "vision", "moe_iqg"] {
            g.ensure_family(fam).with_context(|| format!("compiling CUDA family {fam}"))?;
        }
        let t0 = Instant::now();
        Self::check_memory(&layout, &g, nl, &opts)?;
        let dims = Self::dims(&cfg);
        let vecf = |l: &mut Ds41Layout, n: &str| -> Result<Vec<f32>> { l.gguf_mut().read_f32(n).with_context(|| format!("reading {n}")) };
        let mut layers = Vec::with_capacity(nl);
        for il in 0..nl {
            let spec = Self::layer_spec(&cfg, il);
            let aw = Self::attn_file_weights(&mut layout, il)?;
            let ratio = spec.ratio.max(1) as usize;
            let attn = Ds41AttnLayer::from_file(&g, &dims, &spec, &aw, opts.max_chunk, opts.max_ctx / ratio + 8, Default::default())?;
            drop(aw);
            let n = |s: &str| format!("blk.{il}.{s}");
            let hc = |l: &mut Ds41Layout, which: &str| -> Result<HcW> {
                Ok(HcW {
                    fnw: g.upload(&vecf(l, &n(&format!("hc_{which}_fn.weight")))?),
                    scale: g.upload(&vecf(l, &n(&format!("hc_{which}_scale.weight")))?),
                    base: g.upload(&vecf(l, &n(&format!("hc_{which}_base.weight")))?),
                })
            };
            let hc_attn = hc(&mut layout, "attn")?;
            let hc_ffn = hc(&mut layout, "ffn")?;
            let engram = match cfg.engram.as_ref().and_then(|e| e.index_of(il)) {
                Some(ei) => Some(EngramLayer {
                    ei,
                    kv: QLin::load(&g, &mut layout, &n("engram_kv.weight"))?,
                    gate: g.upload(&vecf(&mut layout, &n("engram_gate.weight"))?),
                }),
                None => None,
            };
            layers.push(LayerRt {
                attn,
                attn_norm: g.upload(&vecf(&mut layout, &n("attn_norm.weight"))?),
                ffn_norm: g.upload(&vecf(&mut layout, &n("ffn_norm.weight"))?),
                hc_attn,
                hc_ffn,
                router: g.upload(&vecf(&mut layout, &n("ffn_gate_inp.weight"))?),
                router_bias: g.upload(&vecf(&mut layout, &n("exp_probs_b.bias"))?),
                sh_gate: QLin::load(&g, &mut layout, &n("ffn_gate_shexp.weight"))?,
                sh_up: QLin::load(&g, &mut layout, &n("ffn_up_shexp.weight"))?,
                sh_down: QLin::load(&g, &mut layout, &n("ffn_down_shexp.weight"))?,
                engram,
            });
        }
        let (out_norm, head) = if opts.with_head {
            (Some(g.upload(&vecf(&mut layout, "output_norm.weight")?)), Some(QLin::load(&g, &mut layout, "output.weight")?))
        } else {
            (None, None)
        };
        let engram = if cfg.engram.as_ref().is_some_and(|e| e.layers.iter().any(|l| *l < nl)) { Some(EngramHost::open(&layout, opts.engram_cache_bytes)?) } else { None };
        // arena: what is free now minus the reserve for activations, graphs and the driver
        let (free, _total) = g.mem_info()?;
        let total_experts = ExpertPools::total_expert_bytes(&layout, nl);
        let arena = if opts.arena_bytes > 0 { opts.arena_bytes } else { (free as u64).saturating_sub(opts.reserve).min(total_experts) };
        let pcfg = opts.pool.clone().unwrap_or_else(|| PoolConfig::from_env(arena, total_experts));
        let mut pools = ExpertPools::new(&g, &layout, nl, pcfg)?;
        if pools.cfg.pin_top > 0 {
            let n = pools.cfg.pin_top;
            let done = pools.pin_top(&g, n)?;
            eprintln!("ds41: pinned {done} of the most counted experts in the arena");
        }
        eprintln!(
            "ds41: {nl} layers loaded in {:.1}s; arena {:.2} GB, host tier {:.2} GB ({:?}), experts {:.2} GB",
            t0.elapsed().as_secs_f64(),
            pools.arena_total() as f64 / 1e9,
            pools.cfg.host_bytes as f64 / 1e9,
            pools.cfg.residency,
            total_experts as f64 / 1e9
        );
        Ok(Self { g, cfg, layout, layers, nl, pools, engram, out_norm, head, opts, toks: Vec::new(), pos: 0, look: std::env::var("OJAS_DS_LOOK").ok().and_then(|v| v.parse().ok()).unwrap_or(0), t: Timing::default(), keep_hidden: false, hidden: Vec::new() })
    }

    pub fn n_layers(&self) -> usize {
        self.nl
    }

    /// Start a new sequence at position 0 (weights, expert pools and the Engram cache stay).
    pub fn reset(&mut self) {
        self.toks.clear();
        self.pos = 0;
        for l in &mut self.layers {
            l.attn.reset_state();
        }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn mix(&self, enc: &<CudaGpu as Device>::Enc, x: &CuBuf, w: &HcW, n: usize) -> Result<Mix> {
        let d = self.cfg.n_embd;
        let pre = self.g.alloc_bytes(n * 16)?;
        let post = self.g.alloc_bytes(n * 16)?;
        let comb = self.g.alloc_bytes(n * 64)?;
        self.g.dispatch(
            enc,
            "ds41_hc_mix",
            &[(x, 0), (&w.fnw, 0), (&w.scale, 0), (&w.base, 0), (&pre, 0), (&post, 0), (&comb, 0)],
            &[(4 * d) as u32, self.cfg.rms_eps.to_bits(), self.cfg.hc_eps.to_bits()],
            [n as u32, 1, 1],
            [256, 1, 1],
        )?;
        self.g.dispatch(enc, "ds41_sinkhorn", &[(&comb, 0)], &[n as u32, self.cfg.hc_sinkhorn_iters, self.cfg.hc_eps.to_bits()], [blocks(n, 4), 1, 1], [128, 1, 1])?;
        Ok(Mix { pre, post, comb })
    }

    fn collapse(&self, enc: &<CudaGpu as Device>::Enc, x: &CuBuf, pre: &CuBuf, n: usize) -> Result<CuBuf> {
        let d = self.cfg.n_embd;
        let out = self.g.alloc_bytes(n * d * 4)?;
        self.g.dispatch(enc, "ds41_collapse", &[(x, 0), (pre, 0), (&out, 0)], &[d as u32, n as u32], [blocks(n * d, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn post(&self, enc: &<CudaGpu as Device>::Enc, y: &CuBuf, x: &CuBuf, m: &Mix, n: usize) -> Result<CuBuf> {
        let d = self.cfg.n_embd;
        let out = self.g.alloc_bytes(n * 4 * d * 4)?;
        self.g.dispatch(enc, "ds41_post", &[(y, 0), (x, 0), (&m.post, 0), (&m.comb, 0), (&out, 0)], &[d as u32, n as u32], [blocks(n * 4 * d, 256), 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn norm(&self, enc: &<CudaGpu as Device>::Enc, x: &CuBuf, w: &CuBuf, n: usize) -> Result<CuBuf> {
        let d = self.cfg.n_embd;
        let out = self.g.alloc_bytes(n * d * 4)?;
        self.g.dispatch(enc, "ds41_rmsnorm_rows", &[(x, 0), (w, 0), (&out, 0)], &[d as u32, self.cfg.rms_eps.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
        Ok(out)
    }

    fn read_f32(&self, b: &CuBuf, n: usize) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; n * 4];
        self.g.read_bytes(b, 0, &mut raw)?;
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Router, shared expert, routed experts of layer `il` on the normed rows `f` (`[n][d]`).
    fn moe(&mut self, il: usize, f: &CuBuf, n: usize) -> Result<CuBuf> {
        let (d, ff, ks) = (self.cfg.n_embd, self.cfg.n_ff_exp, self.cfg.n_expert_used);
        let g = &self.g;
        let t0 = Instant::now();
        let ids = g.alloc_bytes(n * ks * 4)?;
        let wgt = g.alloc_bytes(n * ks * 4)?;
        let enc = g.begin();
        g.dispatch(
            &enc,
            "ds41_router",
            &[(f, 0), (&self.layers[il].router, 0), (&self.layers[il].router_bias, 0), (&ids, 0), (&wgt, 0)],
            &[d as u32, self.cfg.n_expert as u32, ks as u32, self.cfg.expert_weights_scale.to_bits(), self.cfg.expert_weights_norm as u32],
            [n as u32, 1, 1],
            [256, 1, 1],
        )?;
        // router look-ahead (decode only): the next layers' routers applied to this layer's input
        // name the experts they will probably pick; those blobs are read into the host tier while
        // this layer computes. A wrong guess costs a read, never a different output.
        let look = if n == 1 { self.look.min(self.nl.saturating_sub(il + 1)) } else { 0 };
        let ids_ahead = if look > 0 { Some(g.alloc_bytes(look * ks * 4)?) } else { None };
        if let Some(ia) = &ids_ahead {
            let wg2 = g.alloc_bytes(ks * 4)?;
            for j in 0..look {
                let nl_ = &self.layers[il + 1 + j];
                g.dispatch(
                    &enc,
                    "ds41_router",
                    &[(f, 0), (&nl_.router, 0), (&nl_.router_bias, 0), (ia, (j * ks * 4) as u64), (&wg2, 0)],
                    &[d as u32, self.cfg.n_expert as u32, ks as u32, self.cfg.expert_weights_scale.to_bits(), self.cfg.expert_weights_norm as u32],
                    [1, 1, 1],
                    [256, 1, 1],
                )?;
            }
        }
        // the shared expert runs while the host looks at the ids
        let lay = &self.layers[il];
        let sh = lay.sh_gate.n;
        let (gs, us, act_s) = (g.alloc_bytes(n * sh * 4)?, g.alloc_bytes(n * sh * 4)?, g.alloc_bytes(n * sh * 4)?);
        let fo = g.alloc_bytes(n * d * 4)?;
        lay.sh_gate.apply(g, &enc, (f, 0), n, (&gs, 0))?;
        lay.sh_up.apply(g, &enc, (f, 0), n, (&us, 0))?;
        g.dispatch(&enc, "ds41_swiglu", &[(&gs, 0), (&us, 0), (&act_s, 0)], &[(n * sh) as u32, self.cfg.swiglu_clamp_shexp[il].to_bits()], [blocks(n * sh, 256), 1, 1], [256, 1, 1])?;
        lay.sh_down.apply(g, &enc, (&act_s, 0), n, (&fo, 0))?;
        g.submit(enc)?;
        let mut raw = vec![0u8; n * ks * 4];
        g.read_bytes(&ids, 0, &mut raw)?;
        let sel: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        ensure!(sel.iter().all(|e| (*e as usize) < self.cfg.n_expert), "layer {il}: router produced an expert id out of range");
        self.t.moe_router += t0.elapsed().as_secs_f64();

        if let Some(ia) = &ids_ahead {
            let mut r2 = vec![0u8; look * ks * 4];
            g.read_bytes(ia, 0, &mut r2)?;
            let pred: Vec<u32> = r2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            for j in 0..look {
                let e = &pred[j * ks..(j + 1) * ks];
                if e.iter().all(|x| (*x as usize) < self.cfg.n_expert) {
                    self.pools.prefetch_predicted(il + 1 + j, e);
                }
            }
            self.pools.note_prediction(il + 1, &pred[..ks]);
        }
        self.pools.check_prediction(il, &sel[(n - 1) * ks..n * ks]);
        // the previous token's choices are the guess for the next layers' prefetch
        self.pools.note_and_prefetch(il, &sel[(n - 1) * ks..n * ks]);

        let (offs, fmt) = self.pools.layout(il);
        let (tg, td) = self.pools.kernel_tags(il);
        let _ = fmt;
        let max_keys = self.pools.max_keys();
        ensure!(max_keys >= ks, "the arena holds {max_keys} experts, one token needs {ks}");
        // groups of tokens whose distinct experts fit the arena at once
        let mut start = 0;
        while start < n {
            let mut set: Vec<u32> = Vec::new();
            let mut end = start;
            while end < n {
                let mut add: Vec<u32> = sel[end * ks..(end + 1) * ks].iter().copied().filter(|e| !set.contains(e)).collect();
                add.sort_unstable();
                add.dedup();
                if set.len() + add.len() > max_keys {
                    break;
                }
                set.extend(add);
                end += 1;
            }
            ensure!(end > start, "no token fits the arena");
            let m = end - start;
            let t1 = Instant::now();
            let lease = self.pools.acquire(&self.g, il, &set)?;
            self.t.moe_fetch += t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let pos_of = |e: u32| lease.offsets[set.iter().position(|s| *s == e).unwrap()];
            let slot = |part: usize| -> Vec<u8> { sel[start * ks..end * ks].iter().flat_map(|e| (pos_of(*e) + offs[part] as u64).to_le_bytes()).collect() };
            let (og, ou, od) = (self.g.upload_bytes(&slot(0))?, self.g.upload_bytes(&slot(1))?, self.g.upload_bytes(&slot(2))?);
            let act = self.g.alloc_bytes(m * ks * ff * 4)?;
            self.t.moe_setup += t2.elapsed().as_secs_f64();
            let enc = self.g.begin();
            let lim = self.cfg.swiglu_clamp_exp[il].to_bits();
            self.g.dispatch(
                &enc,
                &format!("moe_gu_{tg}_slots"),
                &[(f, (start * d * 4) as u64), (self.pools.arena(), 0), (self.pools.arena(), 0), (&act, 0), (&og, 0), (&ou, 0)],
                &[d as u32, ff as u32, ks as u32, lim, 0],
                [blocks(ff, 8), (m * ks) as u32, 1],
                [128, 1, 1],
            )?;
            self.g.dispatch(
                &enc,
                &format!("moe_down_{td}_slots"),
                &[(&act, 0), (self.pools.arena(), 0), (&fo, (start * d * 4) as u64), (&od, 0), (&wgt, (start * ks * 4) as u64)],
                &[ff as u32, d as u32, ks as u32],
                [blocks(d, 8), m as u32, 1],
                [128, 1, 1],
            )?;
            self.g.submit(enc)?;
            self.g.sync()?;
            self.pools.release(lease);
            self.t.moe_compute += t2.elapsed().as_secs_f64();
            start = end;
        }
        Ok(fo)
    }

    /// Run `tokens` at the next positions. Returns the logits of the last token, or of every
    /// token when `all` is set.
    pub fn forward(&mut self, tokens: &[u32], all: bool) -> Result<Vec<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "no tokens");
        let mut out = Vec::new();
        if let Some(eh) = &self.engram {
            // every token of the prompt is known now: the Engram rows of all its chunks are asked
            // for in order, so the table's disk reads run while earlier chunks compute
            let mut full = self.toks.clone();
            full.extend_from_slice(tokens);
            let mut a = 0;
            while a < tokens.len() {
                let b = (a + self.opts.max_chunk).min(tokens.len());
                eh.prefetch(&full, self.pos + a, self.pos + b);
                a = b;
            }
        }
        let mut i = 0;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(self.opts.max_chunk);
            let last = i + n == tokens.len();
            let r = self.chunk(&tokens[i..i + n], all || last, all)?;
            if all {
                out.extend(r);
            } else if last {
                out = r;
            }
            i += n;
        }
        Ok(out)
    }

    /// Run `tokens` (one chunk) without the head; the per-layer residuals are kept when `keep_hidden`.
    pub fn forward_hidden(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(tokens.len() <= self.opts.max_chunk, "verify runs are one chunk");
        self.chunk(tokens, false, false)?;
        Ok(())
    }

    /// Greedy continuation of `prompt` by `n` tokens; returns the generated ids.
    pub fn generate(&mut self, prompt: &[u32], n: usize) -> Result<Vec<u32>> {
        let mut logits = self.forward(prompt, false)?.pop().unwrap();
        let mut out = Vec::new();
        for _ in 0..n {
            let next = argmax(&logits);
            out.push(next);
            logits = self.forward(&[next], false)?.pop().unwrap();
        }
        Ok(out)
    }

    fn chunk(&mut self, tokens: &[u32], want_logits: bool, all: bool) -> Result<Vec<Vec<f32>>> {
        let n = tokens.len();
        let (d, p0) = (self.cfg.n_embd, self.pos);
        let eps = self.cfg.rms_eps.to_bits();
        let t0 = Instant::now();
        // the Engram hash looks back over every token so far
        self.toks.extend_from_slice(tokens);
        let rows = self.layout.gguf_mut().read_rows("token_embd.weight", &tokens.iter().map(|t| *t as usize).collect::<Vec<_>>())?;
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        let e = self.g.upload(&flat);
        let mut x = self.g.alloc_bytes(n * 4 * d * 4)?;
        {
            let enc = self.g.begin();
            self.g.dispatch(&enc, "ds41_spread", &[(&e, 0), (&x, 0)], &[d as u32, n as u32], [blocks(n * d, 256), 1, 1], [256, 1, 1])?;
            self.g.submit(enc)?;
        }
        self.t.embed += t0.elapsed().as_secs_f64();
        if let Some(eh) = &self.engram {
            // the next chunk's rows are wanted soon; ahead of use when the tokens are known
            eh.prefetch(&self.toks, p0, p0 + 2 * n);
        }
        self.hidden.clear();
        let mut pre_prev: Option<CuBuf> = None;
        let mut outs: Vec<Option<ChunkOut>> = (0..self.nl).map(|_| None).collect();
        let unit: Vec<u8> = (0..n).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0].into_iter().flat_map(f32::to_le_bytes)).collect();
        let unit_pre = self.g.upload_bytes(&unit)?;
        for il in 0..self.nl {
            // Engram
            if let (Some(eh), Some(el)) = (&self.engram, &self.layers[il].engram) {
                let t1 = Instant::now();
                let cols = eh.cfg.n_heads();
                let r = eh.vectors(el.ei, &self.toks, p0, n)?;
                let rb = self.g.upload(&r);
                let kv = self.g.alloc_bytes(n * el.kv.n * 4)?;
                let enc = self.g.begin();
                el.kv.apply(&self.g, &enc, (&rb, 0), n, (&kv, 0))?;
                self.g.dispatch(&enc, "ds41_engram_gate", &[(&x, 0), (&kv, 0), (&el.gate, 0)], &[d as u32, 1e-20f32.to_bits()], [n as u32, 1, 1], [256, 1, 1])?;
                self.g.submit(enc)?;
                let _ = cols;
                if el.ei == 0 { self.t.engram += t1.elapsed().as_secs_f64(); } else { self.t.engram_late += t1.elapsed().as_secs_f64(); }
            }
            let t1 = Instant::now();
            // attention sublayer
            let enc = self.g.begin();
            let attn_mix = self.mix(&enc, &x, &self.layers[il].hc_attn, n)?;
            let attn_in = match &pre_prev {
                Some(p) => self.collapse(&enc, &x, p, n)?,
                None => self.collapse(&enc, &x, &unit_pre, n)?,
            };
            let a = self.norm(&enc, &attn_in, &self.layers[il].attn_norm, n)?;
            self.g.submit(enc)?;
            let _ = eps;
            let (lo, hi) = self.layers.split_at_mut(il);
            let src_l = self.cfg.kv_src[il];
            let topk_l = self.cfg.topk_src[il];
            let cand_l = self.cfg.candidate.as_ref().filter(|_| self.cfg.uses_candidates(il)).map(|c| (c.source_layer, c.block_size as usize));
            let o = {
                let source = if matches!(self.cfg.mode(il), LayerMode::Window | LayerMode::Full) {
                    None
                } else {
                    ensure!(src_l >= 0 && (src_l as usize) < il, "layer {il} has no source layer for its compressed rows");
                    let (comp, ik) = lo[src_l as usize].attn.stores().ok_or_else(|| anyhow!("layer {src_l} has no compressed rows"))?;
                    let topk = if topk_l >= 0 { outs[topk_l as usize].as_ref().and_then(|o| o.topk.as_ref()) } else { None };
                    let cand = cand_l.and_then(|(sl, bs)| outs[sl].as_ref().and_then(|o| o.cand.as_ref()).map(|b| (b, bs)));
                    Some(Source { comp, ik, topk, cand })
                };
                hi[0].attn.run_chunk(&self.g, &a, p0, n, source.as_ref())?
            };
            let enc = self.g.begin();
            x = self.post(&enc, &o.y, &x, &attn_mix, n)?;
            self.g.submit(enc)?;
            outs[il] = Some(ChunkOut { y: o.y, attn: self.g.alloc_bytes(4)?, topk: o.topk, cand: o.cand });
            self.t.attn += t1.elapsed().as_secs_f64();

            // routed feed-forward sublayer
            let enc = self.g.begin();
            let ffn_mix = self.mix(&enc, &x, &self.layers[il].hc_ffn, n)?;
            let ffn_in = self.collapse(&enc, &x, &attn_mix.pre, n)?;
            let f = self.norm(&enc, &ffn_in, &self.layers[il].ffn_norm, n)?;
            self.g.submit(enc)?;
            let m = self.moe(il, &f, n)?;
            let enc = self.g.begin();
            x = self.post(&enc, &m, &x, &ffn_mix, n)?;
            self.g.submit(enc)?;
            pre_prev = Some(ffn_mix.pre);
            if self.keep_hidden {
                self.hidden.push(self.read_f32(&x, n * 4 * d)?);
            }
        }
        self.pos += n;
        if !want_logits {
            self.g.sync()?;
            return Ok(Vec::new());
        }
        let t1 = Instant::now();
        let (Some(on), Some(head)) = (&self.out_norm, &self.head) else { bail!("the output head was not loaded") };
        let enc = self.g.begin();
        let cur = self.collapse(&enc, &x, pre_prev.as_ref().unwrap(), n)?;
        let normed = self.norm(&enc, &cur, on, n)?;
        let (rows, off) = if all { (n, 0u64) } else { (1, ((n - 1) * d * 4) as u64) };
        let lg = self.g.alloc_bytes(rows * head.n * 4)?;
        head.apply(&self.g, &enc, (&normed, off), rows, (&lg, 0))?;
        self.g.submit(enc)?;
        let flat = self.read_f32(&lg, rows * head.n)?;
        self.t.head += t1.elapsed().as_secs_f64();
        Ok(flat.chunks(head.n).map(|c| c.to_vec()).collect())
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pools.stats()
    }

    pub fn engram_report(&self) -> String {
        match &self.engram {
            Some(e) => {
                let (s, hr) = e.stats();
                format!("engram rows asked {} cache {:.1}% read {} in {} disk reads ({:.2} MB)", s.rows_asked, 100.0 * hr, s.rows_read, s.disk_reads, s.disk_bytes as f64 / 1e6)
            }
            None => "engram: none".into(),
        }
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut b = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b as u32
}
