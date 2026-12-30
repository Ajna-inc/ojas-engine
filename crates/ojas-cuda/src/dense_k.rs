//! One dense GQA decoder on CUDA for GGUF files in any of the block formats the matmul kernels
//! read in place: Q4_K, Q5_K, Q6_K, Q8_0 (and IQ4_XS / IQ4_NL, F16), whatever mix a file holds.
//! Architectures: `llama` (Llama 3.x, Mistral 7B and the other files that use that id), `qwen2`,
//! `qwen3`, `gemma3` and `phi3`; and with routed experts in place of the dense feed-forward, per layer as the
//! file's tensors say: `qwen3moe` (Qwen3-30B-A3B, Qwen3-Coder), `olmoe`, and `llama` files with
//! `expert_count` (Mixtral-style; the routed-expert kernels take an expert up to 8,192 wide).
//!
//! # Experts
//!
//! A layer whose file holds `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` (stacked, one tensor for all
//! experts) runs `crate::experts::ExpertLayer` after the same attention as the dense layers: the router
//! scores come from `ffn_gate_inp`, the choice, its weights (softmax or sigmoid, normalised or not, with a
//! factor) and the shared expert from the file's metadata ([`ojas_arch::MoeSpec`]). Where the experts are
//! is [`MoeOpts`]: all on the card, or in per-layer pools filled from the file as the router asks
//! (`Residency::Streamed`, the pools of `experts::cache`; a step with a pool runs layer by layer without the
//! recorded graph, as the host must see the choice).
//!
//! The step is `crate::qwen35`'s matmul stack (GEMV with f16 activations for one row, the
//! tensor-core GEMMs for a prompt chunk) around the kernels of `kernels/dense.rs`:
//!
//! * prefill is real: a chunk of up to 512 prompt rows goes through every layer at once;
//! * a one-token step has launch arguments that never change (token and position live in a
//!   two-int device buffer), so it records once as a CUDA graph and replays;
//! * the same row pass answers a verify of several drafted tokens at consecutive positions.
//!
//! What the arithmetic needs from the file is read once, here, and refused where it is not
//! implemented: rotary scaling types other than the file's own factor table and linear scaling,
//! a Gemma-style sliding window of any shape but "every sixth layer sees all".
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_arch::rope::{self, RopeTable};
use ojas_arch::ArchSpec;
use ojas_core::{Device, KernelRuntime, Model};
use ojas_formats::gguf::Gguf;

use crate::experts::{ExpertCfg, ExpertLayer, ExpertScratch, Router};
use crate::qwen35::{blocks, gemm_rows, read_f32_tensor, Lin, Repr};
pub use crate::qwen4_run::{ExpertCacheOpts, Residency};
use crate::{CuBuf, CudaGpu, Recorded};

/// Rows of a prompt chunk, and of a verify.
const CHUNK: usize = 512;
const VERIFY_MAX: usize = 16;
/// Most runs a row's keys are cut into.
const MAX_SPLIT: usize = 16;
const OPT_POST: u32 = 1;
const OPT_ATTN: u32 = 2;
const OPT_FLASH: u32 = 4;
const OPT_GATE: u32 = 8;
const OPT_MULTI: u32 = 16;
const OPT_PLANES: u32 = 32;
const OPT_Q6_FAST: u32 = 64;
const OPT_TALL: u32 = 128;
const OPT_TILE: u32 = 256;
const OPT_ROWS: u32 = 512;
const OPT_ALL: u32 = 639; // all but 128 (four-row Q4_K matvec: sums in another order, which breaks identical text under speculation) and 256 (slower tiles)

enum Embd {
    /// `None`: the token table is the f16 weight `embd_lin` holds.
    F16(Option<CuBuf>),
    Q80,
    Q6K,
}

struct Layer {
    attn_norm: CuBuf,
    ffn_norm: CuBuf,
    post_attn: Option<CuBuf>,
    post_ffn: Option<CuBuf>,
    /// the q and k norm weights, and whether each is one norm over the whole q (k) row instead of one per head
    qk_norm: Option<(CuBuf, CuBuf, bool)>,
    /// The q, k and v biases one after the other.
    bias: Option<CuBuf>,
    /// q, k and v rows stacked: one matmul when the three share a format, else one each.
    qkv: Cat,
    wo: Lin,
    ffn: Ffn,
    /// Keys seen, 0 = all.
    window: usize,
    /// Index into `CudaDenseK::ropes`.
    rope: usize,
}

/// The feed-forward of a layer.
enum Ffn {
    /// gate and up rows stacked (as `qkv`), then down
    Dense { gu: Cat, wd: Lin },
    Moe(ExpertLayer),
}

/// Where the routed experts of a mixture-of-experts file are.
#[derive(Clone, Debug)]
pub struct MoeOpts {
    /// `Resident`: on the card from the load. `Streamed`: in pools (`cache`) filled from the file as
    /// the router asks. `Layers(n)` is not offered here.
    pub residency: Residency,
    /// The pools of `Streamed`; `None` takes [`ExpertCacheOpts::from_env`], else half of the card's free bytes.
    pub cache: Option<ExpertCacheOpts>,
    /// Bytes of the card to leave free of weights and pools.
    pub headroom: usize,
}

impl Default for MoeOpts {
    fn default() -> Self { MoeOpts { residency: Residency::Resident, cache: None, headroom: 1 << 30 } }
}

impl MoeOpts {
    /// `Streamed` where `OJAS_MOE_STREAM=1` (pools from `OJAS_Q4_EXPERT_GB` and its companions), else `Resident`.
    pub fn from_env() -> MoeOpts {
        let streamed = std::env::var("OJAS_MOE_STREAM").is_ok_and(|v| v == "1");
        MoeOpts { residency: if streamed { Residency::Streamed } else { Residency::Resident }, cache: None, headroom: 1 << 30 }
    }
}

/// Several `[n_i, k]` weights whose outputs lie side by side in one row of `sum n_i`.
enum Cat {
    One(Lin),
    Parts(Vec<Lin>),
}

impl Cat {
    fn load(gpu: &CudaGpu, g: &mut Gguf, names: &[String]) -> Result<Cat> {
        let lin = Lin::load(gpu, g, names).with_context(|| names.join("|"))?;
        Ok(match lin.w {
            Repr::Multi(parts) => Cat::Parts(parts),
            w => Cat::One(Lin { w, n: lin.n, k: lin.k }),
        })
    }
    fn n(&self) -> usize { match self { Cat::One(l) => l.n, Cat::Parts(p) => p.iter().map(|l| l.n).sum() } }
    fn k(&self) -> usize { match self { Cat::One(l) => l.k, Cat::Parts(p) => p[0].k } }
}

struct Rope {
    n_rot: usize,
    neox: bool,
    mscale: f32,
    inv_freq: CuBuf,
}

pub struct CudaDenseK {
    gpu: CudaGpu,
    arch: String,
    d: usize,
    ffn: usize,
    vocab: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    act: u32,
    embed_scale: f32,
    /// Granite: every branch is multiplied by this before it joins the residual (1 elsewhere)
    residual_scale: f32,
    attn_scale: f32,
    logit_softcap: f32,
    context: usize,
    chunk: usize,
    layers: Vec<Layer>,
    ropes: Vec<Rope>,
    /// room for the expert layers, where there are some
    experts: Option<ExpertScratch>,
    /// some layer has a pool of experts: its choice goes through the host, so a step cannot be recorded
    pooled: bool,
    /// the shared source of the pools (kept so the file stays open and the counters can be read)
    shared: Option<std::sync::Arc<crate::experts::cache::Shared>>,
    embd_lin: Lin,
    embd: Embd,
    head: Option<Lin>,
    out_norm: CuBuf,
    x: CuBuf,
    xn: CuBuf,
    xnh: CuBuf,
    /// q, k and v rows side by side
    qkv: CuBuf,
    att: CuBuf,
    atth: CuBuf,
    /// gate and up rows side by side
    gu: CuBuf,
    mid: CuBuf,
    midh: CuBuf,
    tmp: CuBuf,
    /// one part of a stacked matmul of mixed formats, before it joins its row
    stage: CuBuf,
    logits: CuBuf,
    kcache: Vec<CuBuf>,
    vcache: Vec<CuBuf>,
    slots: usize,
    /// the slot the sequence methods address ([`Model::with_slot`])
    cur_slot: Cell<usize>,
    /// zeros: the slot of every row of the recorded one-token step
    zero_slot: CuBuf,
    slot_ids: RefCell<CuBuf>,
    arg: CuBuf,
    /// partial answers of key splits
    part: CuBuf,
    batch_graphs: RefCell<HashMap<usize, Recorded>>,
    ctl: RefCell<CuBuf>,
    ids: RefCell<CuBuf>,
    pos: RefCell<CuBuf>,
    graph: RefCell<Option<Recorded>>,
    last_error: RefCell<Option<String>>,
    profile: crate::KernelProfile,
    /// f16 partial sums in the Q4_K and Q8_0 prompt matmuls (`OJAS_DENSE_GEMM=fast`)
    fast_gemm: bool,
    /// Fusions and kernel choices (`OJAS_DENSE_OPT`, a bit mask, default 639): 1 bias, head norms, rotation and cache write in one
    /// launch, 2 attention of a whole group of heads in a block, 4 prompt attention on tensor cores, 8 the feed-forward gate in
    /// the matvec, 16 one launch for the matvecs of q, k and v when their formats differ, 32 Q6_K weights also held in planes for
    /// the one-row matvecs, 64 and read by the half-precision kernel, 128 four rows to a warp in the Q4_K matvecs of 4096 columns and up, 256 prompt matmuls of 256 rows and up in tiles of 128 rows, 512 two to eight rows in one matvec launch.
    opt: u32,
    /// Q6_K weights relaid in planes for the one-row matvecs, by the device address of the file's blocks
    planes: HashMap<u64, CuBuf>,
}

fn expert_cfg(d: usize, m: &ojas_arch::MoeSpec) -> ExpertCfg {
    ExpertCfg { d, experts: m.experts, used: m.used, ffn: m.ffn, ffn_shared: m.ffn_shared,
                router: if m.sigmoid { Router::Sigmoid } else { Router::Softmax }, norm: m.norm, scale: m.scale }
}

/// The pools of a `Streamed` file: the source every layer reads through and the card bytes they share.
#[derive(Clone)]
struct Pools {
    shared: std::sync::Arc<crate::experts::cache::Shared>,
    card_bytes: usize,
    n_moe: usize,
}

struct Plan {
    pools: Option<Pools>,
}

/// Where the experts go, and whether that fits: the weights outside the experts, the keys and values, the scratch
/// and the headroom are counted, then the experts whole (`Resident`) or what is left for the pools (`Streamed`).
fn plan_pools(gpu: &CudaGpu, g: &Gguf, a: &ArchSpec, moe: &MoeOpts, n_moe: usize, context: usize, slots: usize) -> Result<Plan> {
    let routed: usize = (0..a.n_layers).map(|l| ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter()
        .filter_map(|t| g.tensor_bytes(&format!("blk.{l}.{t}.weight"))).sum::<u64>() as usize).sum();
    let all: usize = g.tensors.keys().filter_map(|n| g.tensor_bytes(n)).sum::<u64>() as usize;
    let kv = a.n_layers * 2 * 2 * slots * context * a.layers[0].kvdim as usize;
    let rest = all.saturating_sub(routed) + kv + (256 << 20);
    let (free, total) = gpu.mem_info()?;
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    match moe.residency {
        Residency::Resident => {
            let need = rest + routed + moe.headroom;
            ensure!(need <= free, "{} needs memory: {:.1} GiB of the card (experts {:.1}, the rest {:.1}, {:.1} left for the system) and {:.1} of {:.1} GiB are free; \
                   run it with the experts streamed (Residency::Streamed, OJAS_MOE_STREAM=1 with OJAS_Q4_EXPERT_GB) or a smaller file",
                   a.arch, gib(need), gib(routed), gib(rest), gib(moe.headroom), gib(free), gib(total));
            Ok(Plan { pools: None })
        }
        Residency::Streamed => {
            let opts = moe.cache.clone().or_else(ExpertCacheOpts::from_env).unwrap_or_else(|| {
                // what is left of the card after the rest, up to every expert
                ExpertCacheOpts { card_bytes: free.saturating_sub(rest + moe.headroom).min(routed), host_bytes: 0, direct: false, lru: false }
            });
            ensure!(rest + opts.card_bytes + moe.headroom <= free,
                    "{} needs memory: {:.1} GiB for the rest of the model and {:.1} for the pools, {:.1} of {:.1} GiB are free", a.arch, gib(rest + moe.headroom), gib(opts.card_bytes), gib(free), gib(total));
            let policy = if opts.lru { crate::experts::cache::Policy::Lru } else { crate::experts::cache::Policy::Lfu };
            let shared = std::sync::Arc::new(crate::experts::cache::Shared::new(Gguf::open(&g.path)?, opts.host_bytes, opts.direct, policy));
            Ok(Plan { pools: Some(Pools { shared, card_bytes: opts.card_bytes, n_moe }) })
        }
        Residency::Layers(_) => bail!("{}: Residency::Layers is not offered for the experts of a dense runner; use Resident or Streamed", a.arch),
    }
}

/// The expert feed-forward of layer `l`.
fn moe_layer(gpu: &CudaGpu, g: &mut Gguf, l: usize, d: usize, m: &ojas_arch::MoeSpec, pools: Option<&Pools>) -> Result<Ffn> {
    let cfg = expert_cfg(d, m);
    let prefix = format!("blk.{l}.");
    Ok(Ffn::Moe(match pools {
        None => ExpertLayer::load(gpu, g, &prefix, cfg).with_context(|| format!("blk.{l} experts"))?,
        Some(p) => {
            let eb = crate::experts::cache::expert_bytes(&p.shared, l, &cfg)?;
            let slots = (p.card_bytes / p.n_moe / eb.max(1)).clamp(cfg.used, cfg.experts);
            ExpertLayer::load_cached(gpu, g, &prefix, cfg, p.shared.clone(), l, slots).with_context(|| format!("blk.{l} experts"))?
        }
    }))
}

/// What a row pass leaves: nothing (prefill), or the logits of the last row, or of every row.
#[derive(Clone, Copy, PartialEq)]
enum Out { None, Last, All }

fn gate_features() -> &'static [&'static str] {
    &["qkv_bias", "qk_norm", "sandwich", "embed_scale", "gelu", "interleaved_rope"]
}

impl CudaDenseK {
    /// Whether this runner takes a file of architecture `arch`.
    pub fn supports(arch: &str) -> bool { matches!(arch, "llama" | "qwen2" | "qwen3" | "gemma3" | "phi3" | "qwen3moe" | "olmoe" | "granitemoe") }

    pub fn load(g: &mut Gguf, context: usize) -> Result<Self> { Self::load_with(g, context, 1) }

    /// `slots` independent sequences, each with `context` positions of its own.
    pub fn load_with(g: &mut Gguf, context: usize, slots: usize) -> Result<Self> { Self::load_moe(g, context, slots, MoeOpts::from_env()) }

    /// [`load_with`](Self::load_with), the routed experts of a mixture-of-experts file as `moe` says.
    pub fn load_moe(g: &mut Gguf, context: usize, slots: usize, moe: MoeOpts) -> Result<Self> {
        let slots = slots.clamp(1, VERIFY_MAX);
        let a = ArchSpec::from_gguf(g)?;
        ensure!(Self::supports(&a.arch), "CudaDenseK runs llama, qwen2, qwen3, qwen3moe, olmoe, granitemoe, gemma3 and phi3; got {}", a.arch);
        a.require_dense_or_moe(gate_features())?;
        if let Some(m) = &a.moe {
            ensure!(!a.sandwich, "{}: expert layers between sandwich norms are not implemented", a.arch);
            ensure!(m.ffn % 256 == 0 && a.d % 256 == 0, "{}: expert width {} / model width {} are not multiples of 256", a.arch, m.ffn, a.d);
        }
        let (n_layer, d, ffn, vocab, eps) = (a.n_layers, a.d, a.ffn, a.vocab, a.eps);
        let l0 = a.layers[0];
        let (n_head, n_kv, hd) = (l0.n_head as usize, l0.n_kv as usize, l0.head_dim as usize);
        ensure!(hd <= 256 && hd % 2 == 0, "head_dim {hd} is not an even size up to 256");
        ensure!(d % 32 == 0 && ffn % 32 == 0, "d={d} / ffn={ffn} are not multiples of 32");
        ensure!(context >= 2, "context {context} is too small: need at least 2 positions");
        let arch = a.arch.clone();
        let key = |k: &str| format!("{arch}.{k}");

        // layer kinds: Gemma 3 runs five local layers, then one global, with a rotary base each
        let gemma = arch == "gemma3";
        let window_n = if gemma || arch == "phi3" { g.meta_u32(&key("attention.sliding_window")).unwrap_or(if gemma { 512 } else { 0 }) as usize } else { 0 };
        let mut ropes_host: Vec<RopeTable> = Vec::new();
        ropes_host.push(rope::table(g, &arch, hd, l0.rope_base, a.rope_neox, true, context)?);
        if gemma {
            let local_base = g.meta_f32(&key("rope.local.freq_base"))
                .or_else(|| g.meta_f32(&key("rope.freq_base_swa")))
                .unwrap_or(10000.0);
            ropes_host.push(rope::table(g, &arch, hd, local_base, a.rope_neox, false, context)?);
        }
        let attn_scale = match g.meta_f32(&key("attention.scale")) {
            Some(s) => s,
            None => match (gemma, g.meta_f32(&key("attention.query_pre_attn_scalar"))) {
                (true, Some(s)) => 1.0 / s.sqrt(),
                // the 62-layer Gemma 3 scales by the width its heads would have had
                (true, None) if n_layer == 62 => 1.0 / ((d / n_head) as f32).sqrt(),
                _ => 1.0 / (hd as f32).sqrt(),
            },
        };
        let logit_softcap = g.meta_f32(&key("final_logit_softcapping")).unwrap_or(0.0);
        // Granite's own multipliers: the embedding, the branches before they join the residual, and (below) the logits
        let embed_scale = g.meta_f32(&key("embedding_scale")).filter(|&s| s > 0.0).unwrap_or(a.embed_scale);
        let residual_scale = g.meta_f32(&key("residual_scale")).filter(|&s| s > 0.0).unwrap_or(1.0);
        let logit_scale = g.meta_f32(&key("logit_scale")).filter(|&s| s > 0.0).unwrap_or(1.0);
        ensure!(g.meta_f32(&key("attn_logit_softcapping")).unwrap_or(0.0) == 0.0,
                "{arch}: attention logit soft-capping is not implemented");

        let mut gpu = CudaGpu::new(0)?;
        for fam in ["ops", "gemm_f16", "gemm_q", "dense"].into_iter().chain(if a.moe.is_some() { vec!["pq", "pq_few", "pq_wide", "experts", "experts_prompt"] } else { vec![] }) {
            gpu.ensure_family(fam).with_context(|| format!("compiling CUDA family {fam}"))?;
        }
        let chunk = std::env::var("OJAS_DENSE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK).clamp(VERIFY_MAX, 2048);

        let embd_lin = Lin::load(&gpu, g, &["token_embd.weight".to_string()])?;
        ensure!(embd_lin.n == vocab && embd_lin.k == d, "token_embd is [{}, {}], expected [{vocab}, {d}]", embd_lin.n, embd_lin.k);
        let embd = match &embd_lin.w {
            Repr::F16(_) => Embd::F16(None),
            Repr::Q80(_) => Embd::Q80,
            Repr::Q6K(_) if d % 256 == 0 => Embd::Q6K,
            _ => Embd::F16(Some(match Lin::load_f16(&gpu, g, "token_embd.weight")?.w {
                Repr::F16(b) => b, _ => bail!("token_embd did not dequantize to f16"),
            })),
        };

        // where the routed experts go
        let n_moe = (0..n_layer).filter(|l| g.tensors.contains_key(&format!("blk.{l}.ffn_gate_exps.weight"))).count();
        ensure!(n_moe == 0 || a.moe.is_some(), "{arch}: the file has expert tensors but declares no experts");
        let plan = if n_moe == 0 { None } else { Some(plan_pools(&gpu, g, &a, &moe, n_moe, context, slots)?) };
        let pooled = plan.as_ref().and_then(|p| p.pools.clone());
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let t = |n: &str| format!("blk.{l}.{n}.weight");
            let lin = |g: &mut Gguf, n: &str| -> Result<Lin> { Lin::load(&gpu, g, &[t(n)]).with_context(|| t(n)) };
            let norm = |g: &mut Gguf, n: &str| -> Result<CuBuf> { Ok(gpu.upload(&read_f32_tensor(g, &t(n))?)) };
            let bias = if a.qkv_bias {
                let mut all = Vec::new();
                for n in ["attn_q", "attn_k", "attn_v"] { all.extend(read_f32_tensor(g, &format!("blk.{l}.{n}.bias"))?); }
                Some(gpu.upload(&all))
            } else { None };
            let qk_norm = if a.qk_norm {
                let (qn, kn) = (read_f32_tensor(g, &t("attn_q_norm"))?, read_f32_tensor(g, &t("attn_k_norm"))?);
                // one weight per head dimension (Qwen3, Gemma), or one over the whole q and k rows (OLMoE)
                ensure!((qn.len() == hd && kn.len() == hd) || (qn.len() == n_head * hd && kn.len() == n_kv * hd),
                        "blk.{l}: q/k norm lengths {} / {} fit neither head_dim {hd} nor the q and k rows", qn.len(), kn.len());
                Some((gpu.upload(&qn), gpu.upload(&kn), qn.len() != hd))
            } else { None };
            let local = gemma && (l + 1) % 6 != 0;
            let lay = Layer {
                attn_norm: norm(g, "attn_norm")?,
                ffn_norm: norm(g, "ffn_norm")?,
                post_attn: if a.sandwich { Some(norm(g, "post_attention_norm")?) } else { None },
                post_ffn: if a.sandwich { Some(norm(g, "post_ffw_norm")?) } else { None },
                qk_norm, bias,
                qkv: Cat::load(&gpu, g, &if g.tensors.contains_key(&t("attn_qkv")) { vec![t("attn_qkv")] } else { vec![t("attn_q"), t("attn_k"), t("attn_v")] })?,
                wo: lin(g, "attn_output")?,
                ffn: if g.tensors.contains_key(&t("ffn_gate_exps")) {
                    let m = a.moe.as_ref().with_context(|| format!("blk.{l} has experts but the file declares none"))?;
                    moe_layer(&gpu, g, l, d, m, pooled.as_ref())?
                } else {
                    // Phi-3 holds gate and up stacked in `ffn_up`
                    let gu = Cat::load(&gpu, g, &if g.tensors.contains_key(&t("ffn_gate")) { vec![t("ffn_gate"), t("ffn_up")] } else { vec![t("ffn_up")] })?;
                    let wd = lin(g, "ffn_down")?;
                    ensure!(gu.k() == d, "blk.{l}: an input projection's K is not d={d}");
                    ensure!(gu.n() == 2 * ffn && wd.k == ffn && wd.n == d, "blk.{l}: ffn shapes");
                    Ffn::Dense { gu, wd }
                },
                window: if local || arch == "phi3" { window_n } else { 0 },
                rope: if local { 1 } else { 0 },
            };
            ensure!(lay.qkv.n() == (n_head + 2 * n_kv) * hd,
                    "blk.{l}: q/k/v rows disagree with {n_head} heads, {n_kv} kv heads of {hd}");
            ensure!(lay.qkv.k() == d, "blk.{l}: an input projection's K is not d={d}");
            ensure!(lay.wo.k == n_head * hd && lay.wo.n == d, "blk.{l}: attn_output shape");
            layers.push(lay);
        }
        // logits divided by `logit_scale` are the head's product with a norm weight divided by it
        let out_norm = gpu.upload(&read_f32_tensor(g, "output_norm.weight")?.iter().map(|w| w / logit_scale).collect::<Vec<f32>>());
        let head = if a.tied_head() { None } else { Some(Lin::load(&gpu, g, &[a.lm_head.clone()])?) };
        let hl = head.as_ref().unwrap_or(&embd_lin);
        ensure!(hl.k == d && hl.n == vocab, "lm_head shape [{}, {}]", hl.n, hl.k);

        let ropes = ropes_host.iter().map(|r| Rope { n_rot: r.n_rot, neox: r.neox, mscale: r.mscale, inv_freq: gpu.upload(&r.inv_freq) }).collect();
        let (qdim, kvdim) = (n_head * hd, n_kv * hd);
        // the dense feed-forward's scratch, for the layers that have one
        let dffn = if layers.iter().any(|l| matches!(l.ffn, Ffn::Dense { .. })) { ffn } else { 32 };
        let expert_scratch = match (&a.moe, n_moe) {
            (Some(m), n) if n > 0 => Some(ExpertScratch::alloc(&gpu, &expert_cfg(d, m), chunk)?),
            _ => None,
        };
        let half = |n: usize| gpu.alloc_bytes(n * 2);
        let ints = |v: &[i32]| gpu.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        let mut kcache = Vec::new();
        let mut vcache = Vec::new();
        for _ in 0..n_layer {
            kcache.push(half(slots * context * kvdim).context("KV cache (K): needs memory")?);
            vcache.push(half(slots * context * kvdim).context("KV cache (V): needs memory")?);
        }
        let mut me = CudaDenseK {
            arch: arch.clone(), d, ffn, vocab, n_head, n_kv, hd, eps,
            act: a.act.kernel_code(), embed_scale, residual_scale, attn_scale, logit_softcap, context, chunk,
            layers, ropes, embd_lin, embd, head, out_norm, experts: expert_scratch, pooled: pooled.is_some(), shared: pooled.map(|p| p.shared),
            x: gpu.alloc(chunk * d), xn: gpu.alloc(chunk * d), xnh: half(chunk * d)?,
            qkv: gpu.alloc(chunk * (qdim + 2 * kvdim)),
            att: gpu.alloc(chunk * qdim), atth: half(chunk * qdim)?,
            gu: gpu.alloc(chunk * 2 * dffn), mid: gpu.alloc(chunk * dffn), midh: half(chunk * dffn)?,
            tmp: gpu.alloc(chunk * d.max(1)), stage: gpu.alloc(chunk * dffn.max(qdim)), logits: gpu.alloc(VERIFY_MAX * vocab),
            kcache, vcache, slots, cur_slot: Cell::new(0),
            zero_slot: ints(&vec![0; chunk])?, slot_ids: RefCell::new(ints(&vec![0; chunk])?),
            arg: gpu.alloc(VERIFY_MAX), part: gpu.alloc(VERIFY_MAX * n_head * MAX_SPLIT * (hd + 2)), batch_graphs: RefCell::new(HashMap::new()),
            ctl: RefCell::new(ints(&[0, 0])?),
            ids: RefCell::new(ints(&vec![0; chunk])?), pos: RefCell::new(ints(&vec![0; chunk])?),
            graph: RefCell::new(None), last_error: RefCell::new(None), profile: crate::KernelProfile::from_env(), fast_gemm: std::env::var("OJAS_DENSE_GEMM").is_ok_and(|v| v == "fast"),
            opt: std::env::var("OJAS_DENSE_OPT").ok().and_then(|v| v.parse().ok()).unwrap_or(OPT_ALL), planes: HashMap::new(), gpu,
        };
        if me.opt & OPT_PLANES != 0 { me.build_planes()?; }
        Ok(me)
    }

    /// A copy of every Q6_K weight in planes (`gq_q6_planes`), for the one-row matvecs; the prompt matmuls read the file's blocks.
    fn build_planes(&mut self) -> Result<()> {
        let mut lins: Vec<&Lin> = vec![&self.embd_lin];
        lins.extend(self.head.iter());
        for l in &self.layers {
            let mut cats = vec![&l.qkv];
            if let Ffn::Dense { gu, .. } = &l.ffn { cats.push(gu); }
            for c in cats {
                match c { Cat::One(w) => lins.push(w), Cat::Parts(p) => lins.extend(p.iter()) }
            }
            lins.push(&l.wo);
            if let Ffn::Dense { wd, .. } = &l.ffn { lins.push(wd); }
        }
        let mut pending: Vec<(&CuBuf, usize, usize)> = Vec::new();
        for w in lins {
            if let Repr::Q6K(b) = &w.w {
                if w.k % 256 == 0 && w.k % 64 == 0 { pending.push((b, w.n, w.k)); }
            }
        }
        let mut made = Vec::new();
        for (b, n, k) in pending {
            let key = self.gpu.device_ptr(b);
            if self.planes.contains_key(&key) || made.iter().any(|(kk, _)| *kk == key) { continue; }
            let out = self.gpu.alloc_bytes(n * k / 256 * 210).context("Q6_K planes: needs memory")?;
            let enc = self.gpu.begin();
            self.gpu.dispatch_profiled(&self.profile, "gq_q6_planes", &[(b, 0), (&out, 0)], &[k as u32, n as u32], [(n * (k / 256)).div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
            self.gpu.submit(enc)?;
            made.push((key, out));
        }
        self.gpu.sync()?;
        self.planes.extend(made);
        Ok(())
    }

    pub fn arch(&self) -> &str { &self.arch }

    /// What the expert pools did since the load (`Residency::Streamed`).
    pub fn expert_stats(&self) -> Option<crate::experts::cache::CacheSnapshot> { self.shared.as_ref().map(|s| s.stats.snapshot()) }

    /// GPU time per kernel of a prompt fed from position 0, printed to stderr, most expensive first.
    pub fn profile_prefill(&self, tokens: &[u32]) -> Result<()> {
        self.profile.enable(true);
        self.try_prefill(tokens, 0)?;
        self.profile.report(&self.gpu, &format!("a prompt of {} tokens", tokens.len()));
        self.profile.enable(false);
        Ok(())
    }

    /// GPU time per kernel of `reps` one-token steps run one launch at a time (not as the recorded graph),
    /// printed to stderr, most expensive first.
    pub fn profile_decode(&self, token: u32, pos: usize, reps: usize) -> Result<()> {
        self.profile.enable(true);
        for i in 0..reps {
            self.put_ints(&self.ctl, &[token as i32, (pos + i) as i32])?;
            let enc = self.gpu.begin();
            let ctl = self.ctl.borrow();
            self.rows(&enc, 1, (&*ctl, 0), (&*ctl, 4), (&self.zero_slot, 0), Out::Last, false)?;
            self.k(&enc, "argmax_ctl", &[(&self.logits, 0), (&*ctl, 0)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
        }
        self.gpu.sync()?;
        self.profile.report(&self.gpu, &format!("{reps} decode steps"));
        self.profile.enable(false);
        Ok(())
    }
    pub fn vocab(&self) -> usize { self.vocab }

    fn k(&self, enc: &<CudaGpu as Device>::Enc, name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]) -> Result<()> {
        let _ = enc;
        self.gpu.dispatch_profiled(&self.profile, name, bufs, consts, grid, block).with_context(|| format!("launching {name}"))
    }

    /// `y (+)= x · Wᵀ` for `m` rows: x as f32 `xf` and f16 `xh` rows of `w.k`, y rows of `w.n`.
    fn mm(&self, enc: &<CudaGpu as Device>::Enc, w: &Lin, xf: (&CuBuf, u64), xh: (&CuBuf, u64), y: (&CuBuf, u64), m: usize, accum: bool) -> Result<()> {
        let (k, n) = (w.k as u32, w.n as u32);
        if m == 1 {
            let grid = [blocks(w.n, 8), 1, 1];
            let consts = [k, n, accum as u32];
            let name = match &w.w {
                Repr::Q4L { w4, qa, qb } if self.opt & OPT_TALL != 0 && w.k >= 4096 && w.k % 64 == 0 =>
                    return self.k(enc, "gemv_q4l4", &[xh, (w4, 0), y, (qa, 0), (qb, 0)], &consts, [(w.n as u32).div_ceil(32), 1, 1], [256, 1, 1]),
                Repr::Q4L { w4, qa, qb } => return self.k(enc, "gemv_q4l", &[xh, (w4, 0), y, (qa, 0), (qb, 0)], &consts, grid, [256, 1, 1]),
                Repr::F16(wb) => {
                    let dst = if accum { (&self.stage, 0) } else { y };
                    self.k(enc, "gemv_f16", &[xf, (wb, 0), dst], &[k, n], grid, [256, 1, 1])?;
                    if accum {
                        self.k(enc, "add_inplace", &[y, (&self.stage, 0)], &[n], [blocks(w.n, 256), 1, 1], [256, 1, 1])?;
                    }
                    return Ok(());
                }
                Repr::Q6K(wb) => match self.planes.get(&self.gpu.device_ptr(wb)) {
                    Some(p) if self.opt & OPT_Q6_FAST != 0 => return self.k(enc, "gemv_q6pf", &[xh, (p, 0), y], &consts, [(w.n as u32).div_ceil(16), 1, 1], [256, 1, 1]),
                    Some(p) => ("gemv_q6p", p),
                    None => ("gemv_q6k", wb),
                },
                Repr::Q80(wb) => ("gemv_q8_0", wb),
                Repr::Q5K(wb) => ("gemv_q5k", wb),
                Repr::Iq4Xs(wb) => ("gemv_iq4xs", wb),
                Repr::Iq4Nl(wb) => ("gemv_iq4nl", wb),
                _ => bail!("a weight in a format this runner does not read"),
            };
            return self.k(enc, name.0, &[xh, (name.1, 0), y], &consts, grid, [256, 1, 1]);
        }
        ensure!(!matches!(w.w, Repr::Pq(_) | Repr::Nv4(_) | Repr::Multi(_) | Repr::S8 { .. }), "a weight in a format this runner does not read");
        ensure!(y.1 == 0, "a GEMM writes from the start of its buffer");
        // a few rows (a verify, slots side by side): the weights read once, each row's answer that of the one-row matvec
        if self.opt & OPT_ROWS != 0 && (2..=8).contains(&m) && w.k % 32 == 0 {
            let nr = if m <= 2 { 2 } else if m <= 4 { 4 } else { 8 };
            let args = [k, n, accum as u32, m as u32];
            let grid = [blocks(w.n, 8), 1, 1];
            let one = |name: String, wb: &CuBuf| self.k(enc, &name, &[xh, (wb, 0), y], &args, grid, [256, 1, 1]);
            match &w.w {
                Repr::Q4L { w4, qa, qb } => return self.k(enc, &format!("gvr{nr}_q4l"), &[xh, (w4, 0), y, (qa, 0), (qb, 0)], &args, grid, [256, 1, 1]),
                Repr::Q6K(wb) => return match self.planes.get(&self.gpu.device_ptr(wb)) {
                    Some(p) => one(format!("gvr{nr}_q6p"), p),
                    None => one(format!("gvr{nr}_q6k"), wb),
                },
                Repr::Q80(wb) => return one(format!("gvr{nr}_q8_0"), wb),
                Repr::Q5K(wb) => return one(format!("gvr{nr}_q5k"), wb),
                _ => {}
            }
        }
        // 128-row tiles where the chunk has the rows and the matrix the columns to keep the card busy with them
        if self.opt & OPT_TILE != 0 && m >= 256 && w.n >= 4096 && !self.fast_gemm {
            let args = [k, n, accum as u32, m as u32];
            let grid = [(w.n as u32).div_ceil(128), (m as u32).div_ceil(128), 1];
            match &w.w {
                Repr::Q4L { w4, qa, qb } => return self.k(enc, "gemm_mm_q4l_t128", &[xf, (w4, 0), y, (qa, 0), (qb, 0)], &args, grid, [256, 1, 1]),
                Repr::Q6K(wb) => return self.k(enc, "gemm_mm_q6k_t128", &[xf, (wb, 0), y], &args, grid, [256, 1, 1]),
                _ => {}
            }
        }
        gemm_rows(w, xf, y.0, m, accum as u32, if self.fast_gemm { "_h" } else { "" }, &|name, bufs, consts, grid, block| self.k(enc, name, bufs, consts, grid, block))
    }

    /// What the one-launch matvec of several weights takes of one: its bytes (three buffers, the same one where a format has
    /// one) and the format's number there.
    fn part_args<'a>(&'a self, w: &'a Lin) -> Option<(&'a CuBuf, &'a CuBuf, &'a CuBuf, u32)> {
        match &w.w {
            Repr::Q4L { w4, qa, qb } => Some((w4, qa, qb, 0)),
            Repr::Q6K(b) => Some(match self.planes.get(&self.gpu.device_ptr(b)) { Some(p) => (p, p, p, 4), None => (b, b, b, 1) }),
            Repr::Q80(b) => Some((b, b, b, 2)),
            Repr::Q5K(b) => Some((b, b, b, 3)),
            _ => None,
        }
    }

    /// One-row feed-forward gate in one launch: `mid = act(gate) * up` of `xh` against stacked `[gate; up]` rows. False, with nothing
    /// launched, for formats without such a kernel.
    fn mv_gate(&self, enc: &<CudaGpu as Device>::Enc, c: &Cat) -> Result<bool> {
        let Cat::One(w) = c else { return Ok(false) };
        let ffn = self.ffn;
        if self.opt & OPT_GATE == 0 || w.k % 32 != 0 || w.n != 2 * ffn || ffn % 4 != 0 { return Ok(false) }
        let (k, f) = (w.k as u32, ffn as u32);
        let grid = [f.div_ceil(4), 1, 1];
        let tail = [k, f, self.act];
        let (mid, midh, xh) = ((&self.mid, 0u64), (&self.midh, 0u64), (&self.xnh, 0u64));
        match &w.w {
            Repr::Q4L { w4, qa, qb } => self.k(enc, "gvu_q4l", &[xh, (w4, 0), mid, midh, (qa, 0), (qb, 0)], &tail, grid, [256, 1, 1])?,
            Repr::Q80(wb) => self.k(enc, "gvu_q8_0", &[xh, (wb, 0), mid, midh], &tail, grid, [256, 1, 1])?,
            Repr::Q5K(wb) => self.k(enc, "gvu_q5k", &[xh, (wb, 0), mid, midh], &tail, grid, [256, 1, 1])?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// `x += residual_scale * tmp` over `n` values: a branch the multiplier applies to.
    fn axpy(&self, enc: &<CudaGpu as Device>::Enc, n: usize) -> Result<()> {
        self.k(enc, "dk_axpy", &[(&self.tmp, 0), (&self.x, 0)], &[self.residual_scale.to_bits(), n as u32], [blocks(n, 256), 1, 1], [256, 1, 1])
    }

    /// A stacked matmul into rows of width `c.n()` of `y`: one launch, or one per part where the parts differ in format.
    fn mm_cat(&self, enc: &<CudaGpu as Device>::Enc, c: &Cat, xf: (&CuBuf, u64), xh: (&CuBuf, u64), y: &CuBuf, m: usize) -> Result<()> {
        match c {
            Cat::One(w) => self.mm(enc, w, xf, xh, (y, 0), m, false),
            Cat::Parts(parts) if m == 1 && self.opt & OPT_MULTI != 0 && parts.len() <= 3 && parts.iter().all(|w| self.part_args(w).is_some()) => {
                // one launch for all parts: blocks are handed to them in turn
                let a: Vec<_> = parts.iter().map(|w| self.part_args(w).unwrap()).collect();
                let at = |i: usize| a[i.min(a.len() - 1)];
                let n = |i: usize| parts.get(i).map_or(0, |w| w.n as u32);
                let blocks: u32 = parts.iter().map(|w| (w.n as u32).div_ceil(8)).sum();
                self.k(enc, "gvm", &[xh, (y, 0), (at(0).0, 0), (at(0).1, 0), (at(0).2, 0), (at(1).0, 0), (at(1).1, 0), (at(1).2, 0), (at(2).0, 0), (at(2).1, 0), (at(2).2, 0)],
                       &[parts[0].k as u32, at(0).3, at(1).3, at(2).3, n(0), n(1), n(2)], [blocks, 1, 1], [256, 1, 1])?;
                Ok(())
            }
            Cat::Parts(parts) => {
                let ntot = c.n();
                let mut off = 0usize;
                for w in parts {
                    if m == 1 {
                        self.mm(enc, w, xf, xh, (y, 4 * off as u64), 1, false)?;
                    } else {
                        self.mm(enc, w, xf, xh, (&self.stage, 0), m, false)?;
                        let total = m * w.n;
                        self.k(enc, "dk_cols", &[(&self.stage, 0), (y, 0)], &[w.n as u32, ntot as u32, off as u32, total as u32], [blocks(total, 256), 1, 1], [256, 1, 1])?;
                    }
                    off += w.n;
                }
                Ok(())
            }
        }
    }

    /// Run `m` rows (ids and positions as device int arrays) through every layer.
    ///
    /// `seq`: the rows are one sequence at consecutive positions (a prompt chunk), so that attention may take them in tiles.
    fn rows(&self, enc: &<CudaGpu as Device>::Enc, m: usize, ids: (&CuBuf, u64), pos: (&CuBuf, u64), slot: (&CuBuf, u64), out: Out, seq: bool) -> Result<()> {
        let (d, ffn, hd, eps) = (self.d, self.ffn, self.hd, self.eps);
        let (nh, nkv) = (self.n_head, self.n_kv);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let mu = m as u32;
        let (xf, xh) = ((&self.xn, 0u64), (&self.xnh, 0u64));
        match &self.embd {
            Embd::F16(own) => {
                let t = match (own, &self.embd_lin.w) {
                    (Some(b), _) | (None, Repr::F16(b)) => b,
                    _ => unreachable!("an f16 token table is held one way or the other"),
                };
                self.k(enc, "dk_embed_f16", &[(t, 0), ids, (&self.x, 0)], &[d as u32, self.embed_scale.to_bits(), mu], [mu, 1, 1], [256, 1, 1])?
            }
            Embd::Q80 | Embd::Q6K => {
                let (name, b) = match (&self.embd, &self.embd_lin.w) {
                    (Embd::Q80, Repr::Q80(b)) => ("dk_embed_q8", b),
                    (Embd::Q6K, Repr::Q6K(b)) => ("dk_embed_q6k", b),
                    _ => unreachable!(),
                };
                self.k(enc, name, &[(b, 0), ids, (&self.x, 0)], &[d as u32, self.embed_scale.to_bits(), mu], [mu, 1, 1], [256, 1, 1])?
            }
        }
        for (li, l) in self.layers.iter().enumerate() {
            let qkvd = qdim + 2 * kvdim;
            let cstride = (self.context * kvdim) as u32;
            self.k(enc, "dk_rmsnorm", &[(&self.x, 0), (&l.attn_norm, 0), (&self.xn, 0), (&self.xnh, 0)], &[d as u32, eps.to_bits()], [mu, 1, 1], [256, 1, 1])?;
            self.mm_cat(enc, &l.qkv, xf, xh, &self.qkv, m)?;
            let (qa, ka, va) = ((&self.qkv, 0u64), (&self.qkv, 4 * qdim as u64), (&self.qkv, 4 * (qdim + kvdim) as u64));
            let r = &self.ropes[l.rope];
            // the fused launch norms per head; a norm over the whole q and k rows (OLMoE) takes the separate launches
            if self.opt & OPT_POST != 0 && !l.qk_norm.as_ref().is_some_and(|n| n.2) {
                let (qn, kn) = match &l.qk_norm { Some((a, b, _)) => (a, b), None => (&self.out_norm, &self.out_norm) };
                let bias = l.bias.as_ref().unwrap_or(&self.out_norm);
                self.k(enc, "dk_qkv_post", &[(&self.qkv, 0), (bias, 0), (qn, 0), (kn, 0), (&r.inv_freq, 0), pos, slot, (&self.kcache[li], 0), (&self.vcache[li], 0)],
                       &[hd as u32, nh as u32, nkv as u32, r.n_rot as u32, r.neox as u32, r.mscale.to_bits(), eps.to_bits(), qkvd as u32, cstride,
                         l.qk_norm.is_some() as u32, l.bias.is_some() as u32],
                       [(nh + 2 * nkv) as u32, mu, 1], [128, 1, 1])?;
            } else {
                if let Some(bias) = &l.bias {
                    let total = (m * qkvd) as u32;
                    self.k(enc, "dk_bias", &[(&self.qkv, 0), (bias, 0)], &[qkvd as u32, total], [blocks(m * qkvd, 256), 1, 1], [256, 1, 1])?;
                }
                if let Some((qn, kn, whole)) = &l.qk_norm {
                    // a weight of `qdim` values is one norm over the whole row of q (and of k): one "head" as wide as the row
                    let (qw, kw, qh, kh) = if *whole { (qdim, kvdim, 1, 1) } else { (hd, hd, nh, nkv) };
                    self.k(enc, "dk_headnorm", &[qa, (qn, 0)], &[qw as u32, qkvd as u32, eps.to_bits()], [qh as u32, mu, 1], [128, 1, 1])?;
                    self.k(enc, "dk_headnorm", &[ka, (kn, 0)], &[kw as u32, qkvd as u32, eps.to_bits()], [kh as u32, mu, 1], [128, 1, 1])?;
                }
                self.k(enc, "dk_rope2", &[qa, ka, (&r.inv_freq, 0), pos], &[hd as u32, r.n_rot as u32, qkvd as u32, qkvd as u32, nh as u32, r.neox as u32, r.mscale.to_bits()],
                       [(nh + nkv) as u32, mu, 1], [(r.n_rot / 2) as u32, 1, 1])?;
                self.k(enc, "dk_kv_store", &[ka, va, (&self.kcache[li], 0), (&self.vcache[li], 0), pos, slot], &[kvdim as u32, qkvd as u32, cstride], [mu, 1, 1], [256, 1, 1])?;
            }
            if seq && m >= 32 && self.opt & OPT_FLASH != 0 && matches!(hd, 64 | 96 | 128 | 256) {
                let name = match hd { 64 => "dk_flash_64", 96 => "dk_flash_96", 128 => "dk_flash_128", _ => "dk_flash_256" };
                self.k(enc, name, &[qa, (&self.kcache[li], 0), (&self.vcache[li], 0), (&self.att, 0), (&self.atth, 0), pos, slot],
                       &[cstride, kvdim as u32, (nh / nkv) as u32, self.attn_scale.to_bits(), l.window as u32, qkvd as u32, qdim as u32, mu],
                       [mu.div_ceil(32), nh as u32, 1], [64, 1, 1])?;
            } else if self.opt & OPT_ATTN != 0 && nh / nkv <= 8 && hd % 8 == 0 && hd <= 256 {
                // a block a key/value head; few blocks (a decode step, a verify) cut each row's keys so that the card has work
                // the split of a row's keys depends on the pass only for a prompt, so a verified row sums as a plain step's does
                let nsplit = 164usize.div_ceil(nkv * if seq { m } else { 1 }).clamp(1, MAX_SPLIT);
                self.k(enc, "dk_attn_g", &[qa, (&self.kcache[li], 0), (&self.vcache[li], 0), (&self.att, 0), (&self.atth, 0), pos, slot, (&self.part, 0)],
                       &[cstride, hd as u32, kvdim as u32, (nh / nkv) as u32, self.attn_scale.to_bits(), l.window as u32, 0f32.to_bits(), qkvd as u32, qdim as u32, nsplit as u32, nh as u32],
                       [nkv as u32, mu, nsplit as u32], [128, 1, 1])?;
                if nsplit > 1 {
                    self.k(enc, "dk_attn_merge", &[(&self.part, 0), (&self.att, 0), (&self.atth, 0)], &[hd as u32, nsplit as u32, qdim as u32], [nh as u32, mu, 1], [128, 1, 1])?;
                }
            } else {
                // few blocks (a decode step, a verify) cut each row's keys so that the card has work
                let nsplit = 128usize.div_ceil(nh * if seq { m } else { 1 }).clamp(1, MAX_SPLIT);
                self.k(enc, "dk_attn", &[qa, (&self.kcache[li], 0), (&self.vcache[li], 0), (&self.att, 0), (&self.atth, 0), pos, slot, (&self.part, 0)],
                       &[cstride, hd as u32, kvdim as u32, (nh / nkv) as u32, self.attn_scale.to_bits(), l.window as u32, 0f32.to_bits(), qkvd as u32, qdim as u32, nsplit as u32],
                       [nh as u32, mu, nsplit as u32], [128, 1, 1])?;
                if nsplit > 1 {
                    self.k(enc, "dk_attn_merge", &[(&self.part, 0), (&self.att, 0), (&self.atth, 0)], &[hd as u32, nsplit as u32, qdim as u32], [nh as u32, mu, 1], [128, 1, 1])?;
                }
            }
            match &l.post_attn {
                Some(pn) => {
                    self.mm(enc, &l.wo, (&self.att, 0), (&self.atth, 0), (&self.tmp, 0), m, false)?;
                    self.k(enc, "dk_norm_add", &[(&self.tmp, 0), (pn, 0), (&self.x, 0)], &[d as u32, eps.to_bits()], [mu, 1, 1], [256, 1, 1])?;
                }
                None if self.residual_scale != 1.0 => {
                    self.mm(enc, &l.wo, (&self.att, 0), (&self.atth, 0), (&self.tmp, 0), m, false)?;
                    self.axpy(enc, m * d)?;
                }
                None => self.mm(enc, &l.wo, (&self.att, 0), (&self.atth, 0), (&self.x, 0), m, true)?,
            }
            self.k(enc, "dk_rmsnorm", &[(&self.x, 0), (&l.ffn_norm, 0), (&self.xn, 0), (&self.xnh, 0)], &[d as u32, eps.to_bits()], [mu, 1, 1], [256, 1, 1])?;
            match &l.ffn {
                Ffn::Dense { gu, wd } => {
                    let gated = m == 1 && self.mv_gate(enc, gu)?;
                    if !gated {
                        self.mm_cat(enc, gu, xf, xh, &self.gu, m)?;
                        let tot = (m * ffn) as u32;
                        self.k(enc, "dk_glu_f", &[(&self.gu, 0), (&self.mid, 0), (&self.midh, 0)], &[ffn as u32, tot, self.act], [blocks(m * ffn, 256), 1, 1], [256, 1, 1])?;
                    }
                    match &l.post_ffn {
                        Some(pn) => {
                            self.mm(enc, wd, (&self.mid, 0), (&self.midh, 0), (&self.tmp, 0), m, false)?;
                            self.k(enc, "dk_norm_add", &[(&self.tmp, 0), (pn, 0), (&self.x, 0)], &[d as u32, eps.to_bits()], [mu, 1, 1], [256, 1, 1])?;
                        }
                        None if self.residual_scale != 1.0 => {
                            self.mm(enc, wd, (&self.mid, 0), (&self.midh, 0), (&self.tmp, 0), m, false)?;
                            self.axpy(enc, m * d)?;
                        }
                        None => self.mm(enc, wd, (&self.mid, 0), (&self.midh, 0), (&self.x, 0), m, true)?,
                    }
                }
                // the routed experts of the normalised row, summed into the residual
                Ffn::Moe(e) => {
                    let es = self.experts.as_ref().context("an expert layer without its scratch")?;
                    let launch = |name: &str, bufs: &[(&CuBuf, u64)], consts: &[u32], grid: [u32; 3], block: [u32; 3]| self.k(enc, name, bufs, consts, grid, block);
                    // a residual multiplier takes the branch apart from the stream first
                    let (out, accum) = if self.residual_scale != 1.0 { ((&self.tmp, 0u64), false) } else { ((&self.x, 0u64), true) };
                    if m >= crate::experts::PROMPT_ROWS && !e.is_cached() {
                        e.forward_prompt(es, (&self.xn, 0), out, m, accum, crate::experts::PromptActs::from_env(m), &launch)?;
                    } else {
                        e.run(&self.gpu, es, (&self.xn, 0), out, m, accum, &launch)?;
                    }
                    if !accum { self.axpy(enc, m * d)?; }
                }
            }
        }
        if out == Out::None { return Ok(()); }
        // the rows whose logits are wanted: the last, or all
        let (first, rows) = if out == Out::Last { (m - 1, 1) } else { (0, m) };
        let off = (first * d * 4) as u64;
        self.k(enc, "dk_rmsnorm", &[(&self.x, off), (&self.out_norm, 0), (&self.xn, 0), (&self.xnh, 0)], &[d as u32, eps.to_bits()], [rows as u32, 1, 1], [256, 1, 1])?;
        let head = self.head.as_ref().unwrap_or(&self.embd_lin);
        self.mm(enc, head, xf, xh, (&self.logits, 0), rows, false)?;
        if self.logit_softcap > 0.0 {
            let tot = rows * self.vocab;
            self.k(enc, "dk_softcap", &[(&self.logits, 0)], &[tot as u32, self.logit_softcap.to_bits()], [blocks(tot, 256), 1, 1], [256, 1, 1])?;
        }
        Ok(())
    }

    fn put_ints(&self, buf: &RefCell<CuBuf>, v: &[i32]) -> Result<()> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.gpu.write_bytes(&mut buf.borrow_mut(), 0, &b)
    }

    /// Run `tokens` from `base` through every layer in chunks; the last chunk's `out` rows stay in `logits`.
    fn feed(&self, tokens: &[u32], base: usize, slot: usize, out: Out) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(base + tokens.len() <= self.context, "positions {}..{} are past the CUDA context of {}", base, base + tokens.len(), self.context);
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.vocab) { bail!("token {t} is outside the vocabulary"); }
        let n_chunks = tokens.len().div_ceil(self.chunk);
        for (ci, ch) in tokens.chunks(self.chunk).enumerate() {
            let at = base + ci * self.chunk;
            self.put_ints(&self.ids, &ch.iter().map(|&t| t as i32).collect::<Vec<_>>())?;
            self.put_ints(&self.pos, &(0..ch.len()).map(|i| (at + i) as i32).collect::<Vec<_>>())?;
            let enc = self.gpu.begin();
            let o = if ci + 1 == n_chunks { out } else { Out::None };
            self.put_ints(&self.slot_ids, &vec![slot as i32; ch.len()])?;
            let (ids, pos, sl) = (self.ids.borrow(), self.pos.borrow(), self.slot_ids.borrow());
            self.rows(&enc, ch.len(), (&*ids, 0), (&*pos, 0), (&*sl, 0), o, true)?;
            self.gpu.submit(enc)?;
        }
        Ok(())
    }

    /// Run the recorded one-token step for `token` at `pos`; leaves the argmax in `ctl[0]`.
    fn run(&self, token: u32, pos: usize) -> Result<()> {
        ensure!(pos < self.context, "position {pos} is past the CUDA context of {}", self.context);
        ensure!((token as usize) < self.vocab, "token {token} is outside the vocabulary");
        self.put_ints(&self.ctl, &[token as i32, pos as i32])?;
        if self.pooled {
            // the experts a row asks for are read by the host between the layers: one launch at a time
            let enc = self.gpu.begin();
            let ctl = self.ctl.borrow();
            self.rows(&enc, 1, (&*ctl, 0), (&*ctl, 4), (&self.zero_slot, 0), Out::Last, false)?;
            self.k(&enc, "argmax_ctl", &[(&self.logits, 0), (&*ctl, 0)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
            return self.gpu.sync();
        }
        let mut graph = self.graph.borrow_mut();
        if graph.is_none() {
            let ctl = self.ctl.borrow();
            let rec = self.gpu.capture(&mut |_| {
                let enc = self.gpu.begin();
                self.rows(&enc, 1, (&*ctl, 0), (&*ctl, 4), (&self.zero_slot, 0), Out::Last, false)?;
                self.k(&enc, "argmax_ctl", &[(&self.logits, 0), (&*ctl, 0)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])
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

    /// Feed `tokens` from `base_pos` without sampling.
    pub fn try_prefill(&self, tokens: &[u32], base_pos: usize) -> Result<()> {
        if tokens.is_empty() { return Ok(()); }
        self.feed(tokens, base_pos, self.cur_slot.get(), Out::None)?;
        self.gpu.sync()
    }

    /// [`CudaDenseK::try_prefill`] into slot `s`.
    pub fn try_prefill_slot(&self, s: usize, tokens: &[u32], base_pos: usize) -> Result<()> {
        ensure!(s < self.slots, "slot {s} of {}", self.slots);
        if tokens.is_empty() { return Ok(()); }
        self.feed(tokens, base_pos, s, Out::None)?;
        self.gpu.sync()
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

    /// `tokens` at consecutive positions from `base_pos`: the logits of every row (the verify of drafts).
    pub fn try_batch_logits(&self, tokens: &[u32], base_pos: usize) -> Result<Vec<Vec<f32>>> {
        ensure!(tokens.len() <= VERIFY_MAX, "a verify takes at most {VERIFY_MAX} rows");
        self.feed(tokens, base_pos, 0, Out::All)?;
        self.gpu.sync()?;
        let mut all = vec![0f32; tokens.len() * self.vocab];
        self.gpu.read(&self.logits, &mut all);
        Ok(all.chunks(self.vocab).map(<[f32]>::to_vec).collect())
    }

    /// The argmax of every row of a verify, taken on the card.
    pub fn try_batch_ids(&self, tokens: &[u32], base_pos: usize) -> Result<Vec<u32>> {
        ensure!(tokens.len() <= VERIFY_MAX, "a verify takes at most {VERIFY_MAX} rows");
        let m = tokens.len();
        let at = |i: usize| (base_pos + i) as i32;
        self.put_ints(&self.ids, &tokens.iter().map(|&t| t as i32).collect::<Vec<_>>())?;
        self.put_ints(&self.pos, &(0..m).map(at).collect::<Vec<_>>())?;
        self.put_ints(&self.slot_ids, &vec![0; m])?;
        self.argmax_rows(m)
    }

    /// The rows already put in `ids`, `pos` and `slot_ids` through every layer, then the argmax of each.
    fn argmax_rows(&self, m: usize) -> Result<Vec<u32>> {
        ensure!(m >= 1 && m <= VERIFY_MAX, "{m} rows");
        if self.pooled {
            let enc = self.gpu.begin();
            let (ids, pos, sl) = (self.ids.borrow(), self.pos.borrow(), self.slot_ids.borrow());
            self.rows(&enc, m, (&*ids, 0), (&*pos, 0), (&*sl, 0), Out::All, false)?;
            for i in 0..m {
                self.k(&enc, "argmax", &[(&self.logits, (4 * i * self.vocab) as u64), (&self.arg, 4 * i as u64)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
            }
            self.gpu.sync()?;
        } else {
            let mut graphs = self.batch_graphs.borrow_mut();
            if !graphs.contains_key(&m) {
                let (ids, pos, sl) = (self.ids.borrow(), self.pos.borrow(), self.slot_ids.borrow());
                let rec = self.gpu.capture(&mut |_| {
                    let enc = self.gpu.begin();
                    self.rows(&enc, m, (&*ids, 0), (&*pos, 0), (&*sl, 0), Out::All, false)?;
                    for i in 0..m {
                        self.k(&enc, "argmax", &[(&self.logits, (4 * i * self.vocab) as u64), (&self.arg, 4 * i as u64)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
                    }
                    Ok(())
                })?;
                graphs.insert(m, rec.ok_or_else(|| anyhow!("stream capture produced no graph"))?);
            }
            self.gpu.replay(&graphs[&m])?;
        }
        let mut b = vec![0u8; 4 * m];
        self.gpu.read_bytes(&self.arg, 0, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// One token for each of several sequences, each in its own slot: `(slot, token, position)`.
    pub fn try_decode_slots(&self, steps: &[(usize, u32, usize)]) -> Result<Vec<u32>> {
        ensure!(!steps.is_empty() && steps.len() <= VERIFY_MAX, "{} sequences in one step", steps.len());
        for &(s, t, p) in steps {
            ensure!(s < self.slots, "slot {s} of {}", self.slots);
            ensure!(p < self.context, "position {p} is past the CUDA context of {}", self.context);
            ensure!((t as usize) < self.vocab, "token {t} is outside the vocabulary");
        }
        self.put_ints(&self.ids, &steps.iter().map(|s| s.1 as i32).collect::<Vec<_>>())?;
        self.put_ints(&self.pos, &steps.iter().map(|s| s.2 as i32).collect::<Vec<_>>())?;
        self.put_ints(&self.slot_ids, &steps.iter().map(|s| s.0 as i32).collect::<Vec<_>>())?;
        self.argmax_rows(steps.len())
    }

    /// The error recorded by the last failing `Model` call; `forward_id` returns `u32::MAX` then.
    pub fn take_error(&self) -> Option<String> { self.last_error.borrow_mut().take() }

    fn note<T>(&self, what: &str, r: Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                let msg = format!("CudaDenseK {what}: {e:#}");
                eprintln!("{msg}");
                *self.last_error.borrow_mut() = Some(msg);
                None
            }
        }
    }
}

impl Model for CudaDenseK {
    fn context_capacity(&self) -> usize { self.context }
    fn n_layers(&self) -> usize { self.layers.len() }
    fn hidden_dim(&self) -> usize { self.d }
    fn prefill_step(&self) -> usize { self.chunk }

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

    fn forward_batch_logits(&self, tokens: &[u32], base_pos: usize) -> Option<Vec<Vec<f32>>> {
        self.note("verify", self.try_batch_logits(tokens, base_pos))
    }

    fn forward_batch_ids(&self, tokens: &[u32], base_pos: usize) -> Option<Vec<u32>> {
        self.note("verify", self.try_batch_ids(tokens, base_pos))
    }

    fn max_slots(&self) -> usize { self.slots }
    fn decode_slots_most(&self) -> usize { VERIFY_MAX }
    fn decode_slots(&self, steps: &[(usize, u32, usize)]) -> Option<Vec<u32>> {
        self.note("decode_slots", self.try_decode_slots(steps))
    }
    fn slot_logits(&self, i: usize) -> Option<Vec<f32>> {
        if i >= VERIFY_MAX { return None; }
        let mut b = vec![0u8; 4 * self.vocab];
        self.gpu.read_bytes(&self.logits, 4 * i * self.vocab, &mut b).ok()?;
        Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn prefill_slot(&self, s: usize, tokens: &[u32], base_pos: usize) -> bool {
        s < self.slots && self.note("prefill", self.try_prefill_slot(s, tokens, base_pos)).is_some()
    }
    fn with_slot(&self, s: usize, f: &mut dyn FnMut()) -> bool {
        if s >= self.slots { return false; }
        let before = self.cur_slot.replace(s);
        f();
        self.cur_slot.set(before);
        true
    }
}
