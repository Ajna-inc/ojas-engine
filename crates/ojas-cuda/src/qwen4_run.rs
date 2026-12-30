//! The decode runner of the Qwen4 family (`qwen4exp`): embedding, the n-gram embedding of the second layer, forty layers
//! (recurrent or sparse-attention mixers by the file's own layout, each between two hyper-connection reads, then the
//! routed experts), the output mixer, the head and the greedy choice.
//!
//! The layers are those of `crate::qwen4` (mixers and reads) and `crate::experts`; this module is the order they run in
//! and where their weights are.
//!
//! # Where the weights are ([`Residency`])
//!
//! * `Resident`: every layer's weights are on the card from the load on. A step walks the layers; each layer takes all the rows of
//!   the step.
//! * `Streamed`: a layer's weights are read from the file (a memory map or the disk) onto the card when the step gets to
//!   it and freed after it. The step is layer-major for that: all rows of the step (a prompt, in chunks of
//!   [`ROWS`]) go through a layer before the next layer is read, so a prompt reads each weight once. A single token
//!   reads the whole model: this is for tests and for hosts with the memory but no card to hold the file.
//!
//! Both run the same code, so a row has the same bits in both. What stays on the card in both: the states of the layers
//! (recurrent state, caches), the small tensors of the n-gram layer, the head's weights; in `Resident` the layers.
//! The n-gram table (10.7 GiB) never goes to the card: its rows are read from the file for each token.
use crate::experts::{ExpertCfg, ExpertLayer, ExpertScratch, Router};
use crate::pq::{matmul_act, PqAct, PqGroup, PqPrec};
use crate::qwen4::{eager, hc_init, GdnLayer, GdnScratch, GdnState, HcMix, HcScratch, QsaLayer, QsaScratch, QsaState, HC_D, HC_STREAMS};
use crate::{CuBuf, CudaGpu};
use anyhow::{bail, ensure, Context, Result};
use ojas_core::cancel::STREAM_CANCEL;
use ojas_core::KernelRuntime;
use ojas_formats::gguf::Gguf;
use std::sync::atomic::Ordering;

#[path = "qwen4_mtp.rs"]
pub mod mtp;
#[path = "qwen4_run_prompt.rs"]
pub mod prompt;

/// Rows a pass takes at most (the layers' own limit).
pub const ROWS: usize = 16;
const EPS: f32 = 9.999999974752427e-07;

/// Where the layers' weights are between steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    Resident,
    Streamed,
    /// The first `n` layers stay on the card, the others are read from the file for each step.
    Layers(usize),
}

/// With [`Residency::Streamed`]: the routed experts are read from the file as the router asks and kept in pools on the card (a pool
/// a layer, `card_bytes` in all) and in host memory (`host_bytes`), the rest of every layer stays on the card. See `experts::cache`.
#[derive(Clone, Debug)]
pub struct ExpertCacheOpts {
    pub card_bytes: usize,
    pub host_bytes: usize,
    /// read the file without the page cache (`O_DIRECT`)
    pub direct: bool,
    /// evict the least recently used expert (else the least used)
    pub lru: bool,
}

impl ExpertCacheOpts {
    /// From `OJAS_Q4_EXPERT_GB` (card, GiB; unset: none), `OJAS_Q4_HOST_GB` (default 0), `OJAS_Q4_DIRECT=1`, `OJAS_Q4_CACHE_POLICY=lru`.
    pub fn from_env() -> Option<ExpertCacheOpts> {
        let gb = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
        let card = gb("OJAS_Q4_EXPERT_GB")?;
        Some(ExpertCacheOpts { card_bytes: (card * (1u64 << 30) as f64) as usize, host_bytes: (gb("OJAS_Q4_HOST_GB").unwrap_or(0.0) * (1u64 << 30) as f64) as usize,
                               direct: std::env::var("OJAS_Q4_DIRECT").is_ok_and(|v| v == "1"), lru: std::env::var("OJAS_Q4_CACHE_POLICY").is_ok_and(|v| v == "lru") })
    }
}

#[derive(Clone, Debug)]
pub struct Qwen4Opts {
    pub residency: Residency,
    /// With `Streamed`: keep the experts in pools (see [`ExpertCacheOpts`]) instead of reading whole layers for every step.
    pub expert_cache: Option<ExpertCacheOpts>,
    /// Cells of context (multiple of 64, at most 36,864).
    pub context: usize,
    /// The layers to run, in order; `None`: all of the file's. A subset is a smaller model with the same layers (for tests).
    pub layers: Option<Vec<usize>>,
    /// Bytes of the card to leave free of weights (for the states, the scratch and what the system uses).
    pub headroom: usize,
}

impl Default for Qwen4Opts {
    fn default() -> Self { Qwen4Opts { residency: Residency::Resident, expert_cache: None, context: 4096, layers: None, headroom: 2 << 30 } }
}

/// The n-gram embedding's shape and hash constants, from the file's metadata.
#[derive(Clone, Debug)]
pub struct PleCfg {
    /// The layer whose streams it is added to (before the layer's first read).
    pub layer: usize,
    pub ngram: usize,
    pub per_gram: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos: u32,
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
}

impl PleCfg {
    pub fn heads(&self) -> usize { (self.ngram - 1) * self.per_gram }

    /// The table's rows (one per head) for the token `tok` at position `pos` of a sequence of which `hist[..pos]` came
    /// before. A predecessor that is the end-of-sequence token, or does not exist, cuts the context there: it and
    /// the ones before read as the end-of-sequence token.
    pub fn rows(&self, tok: u32, pos: usize, hist: &[u32]) -> Vec<u32> {
        let mut ctx = vec![self.eos; self.ngram];
        ctx[0] = tok;
        let mut cut = false;
        for s in 1..self.ngram {
            if !cut { ctx[s] = pos.checked_sub(s).and_then(|p| hist.get(p)).copied().unwrap_or(self.eos); }
            if ctx[s] == self.eos { cut = true; }
        }
        let mut rows = vec![0u32; self.heads()];
        for n in 2..=self.ngram {
            let mut mixed = (tok as u64).wrapping_mul(self.mult[0]);
            for j in 1..n { mixed ^= (ctx[j] as u64).wrapping_mul(self.mult[j]); }
            for h in (n - 2) * self.per_gram..(n - 1) * self.per_gram {
                rows[h] = (mixed % self.sizes[h] + self.offsets[h]) as u32;
            }
        }
        rows
    }
}

/// What the file says about the model.
#[derive(Clone, Debug)]
pub struct Qwen4Cfg {
    /// Layers of the trunk (the file's last block is the draft head and is not one).
    pub n_layer: usize,
    /// per layer of the trunk: whether the mixer is the recurrent one (else sparse attention)
    pub recurrent: Vec<bool>,
    pub vocab: usize,
    pub experts: ExpertCfg,
    pub ple: Option<PleCfg>,
}

pub const PLE_TABLE: &str = "per_layer_token_embd.weight";

impl Qwen4Cfg {
    pub fn from_gguf(g: &Gguf) -> Result<Qwen4Cfg> {
        ensure!(g.arch() == "qwen4exp", "the architecture is {:?}, not qwen4exp", g.arch());
        let get = |k: &str| g.meta_u32(&format!("qwen4exp.{k}")).with_context(|| format!("no qwen4exp.{k}"));
        let blocks = get("block_count")? as usize;
        let n_layer = blocks - g.meta_u32("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let d = get("embedding_length")? as usize;
        ensure!(d == HC_D, "a width of {d}, not {HC_D}");
        ensure!(get("hyper_connection.count")? as usize == HC_STREAMS, "not four streams");
        let interval = g.meta_u32("qwen4exp.full_attention_interval").map(|v| v as usize);
        // the kind of a layer is what it has: a recurrent layer has its output projection, an attention layer its q
        let recurrent: Vec<bool> = (0..n_layer).map(|l| g.tensors.contains_key(&format!("blk.{l}.ssm_out.weight"))).collect();
        for (l, &r) in recurrent.iter().enumerate() {
            if !r { ensure!(g.tensors.contains_key(&format!("blk.{l}.attn_q.weight")), "layer {l} is neither recurrent nor attention"); }
            if let Some(i) = interval { ensure!(r == ((l + 1) % i != 0), "layer {l}: the file's tensors and its full_attention_interval {i} disagree"); }
        }
        let vocab = g.tensors.get("output.weight").context("no output.weight")?.dims[1] as usize;
        let experts = ExpertCfg {
            d, experts: get("expert_count")? as usize, used: get("expert_used_count")? as usize, ffn: get("expert_feed_forward_length")? as usize,
            ffn_shared: g.meta_u32("qwen4exp.expert_shared_feed_forward_length").unwrap_or(0) as usize, router: Router::Softmax, norm: true, scale: 1.0,
        };
        let ple = match g.int_arr("qwen4exp.ple.layers").and_then(|v| v.first().copied()) {
            None => None,
            Some(layer) => {
                let ints = |k: &str| -> Result<Vec<u64>> { Ok(g.int_arr(&format!("qwen4exp.ple.{k}")).with_context(|| format!("no qwen4exp.ple.{k}"))?.iter().map(|v| *v as u64).collect()) };
                let c = PleCfg { layer: layer as usize, ngram: get("ple.ngram_size")? as usize, per_gram: get("ple.heads_per_ngram")? as usize,
                    head_dim: get("embedding_length_per_layer_input")? as usize, conv_kernel: get("ple.conv_kernel")? as usize,
                    eos: get("ple.eos_token_id")?, mult: ints("layer_multipliers")?, offsets: ints("head_offsets")?, sizes: ints("head_vocab_sizes")? };
                ensure!(c.ngram >= 2 && c.mult.len() == c.ngram && c.offsets.len() == c.heads() && c.sizes.len() == c.heads(), "the n-gram metadata disagree");
                ensure!(c.head_dim * c.heads() == d, "the n-gram heads do not span the width");
                ensure!(c.conv_kernel == 4 && c.ngram == 3, "the n-gram convolution is built for 4 taps dilated by 3, not {} by {}", c.conv_kernel, c.ngram);
                Some(c)
            }
        };
        Ok(Qwen4Cfg { n_layer, recurrent, vocab, experts, ple })
    }
}

enum Mixer {
    Gdn(GdnLayer),
    Qsa(QsaLayer),
}

/// What one layer holds of weights.
struct LayerW {
    hc_a: HcMix,
    mixer: Mixer,
    hc_f: HcMix,
    ffn: ExpertLayer,
}

impl LayerW {
    fn load(gpu: &CudaGpu, g: &mut Gguf, cfg: &Qwen4Cfg, l: usize) -> Result<LayerW> { Self::load_with(gpu, g, cfg, l, None) }

    /// With `pool`: the experts in a pool of that many slots read through the shared file handle.
    fn load_with(gpu: &CudaGpu, g: &mut Gguf, cfg: &Qwen4Cfg, l: usize, pool: Option<(&std::sync::Arc<crate::experts::cache::Shared>, usize)>) -> Result<LayerW> {
        let mixer = if cfg.recurrent[l] {
            let mut gdn = GdnLayer::load(gpu, g, l)?;
            // a check of the file's layout: with this set the rows of `ssm_beta_alpha` are read as alpha first
            if std::env::var_os("OJAS_Q4_ALPHA_FIRST").is_some() { gdn.beta_first = false; }
            Mixer::Gdn(gdn)
        } else { Mixer::Qsa(QsaLayer::load(gpu, g, l)?) };
        Ok(LayerW { hc_a: HcMix::load_layer(gpu, g, l, false)?, mixer, hc_f: HcMix::load_layer(gpu, g, l, true)?,
                    ffn: match pool {
                        None => ExpertLayer::load(gpu, g, &format!("blk.{l}."), cfg.experts.clone())?,
                        Some((sh, slots)) => ExpertLayer::load_cached(gpu, g, &format!("blk.{l}."), cfg.experts.clone(), sh.clone(), l, slots)?,
                    } })
    }

    fn bytes(&self) -> usize {
        self.hc_a.bytes() + self.hc_f.bytes() + self.ffn.bytes() + match &self.mixer { Mixer::Gdn(l) => l.bytes(), Mixer::Qsa(l) => l.bytes() }
    }
}

enum LayerState {
    Gdn(GdnState),
    Qsa(QsaState),
}

/// The n-gram layer's tensors, always on the card (about 45 MB), and what it works in.
struct Ple {
    cfg: PleCfg,
    key: CuBuf,
    value: CuBuf,
    norm_key: CuBuf,
    norm_query: CuBuf,
    norm_conv: CuBuf,
    conv: CuBuf,
    /// the last 9 normed rows of the sequence, and the place for the next 9 (they trade places each step)
    hist: [CuBuf; 2],
    cur: usize,
    emb: CuBuf,
    kproj: CuBuf,
    vproj: CuBuf,
    gated: CuBuf,
    normed: CuBuf,
    /// where the table is: part, offset, row bytes
    table: (usize, u64, usize),
    /// The whole table in memory, once [`Qwen4Run::table_to_memory`] has read it: a row is then a slice, with no seek and no call.
    mem: Option<std::sync::Arc<Vec<u8>>>,
}

const HIST_ROWS: usize = 9;

/// The values of an `IQ4_NL` block's 16 codes.
const IQ4_NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The values of `n` `IQ4_NL` blocks of 18 bytes (a half scale, 16 bytes of codes): the low codes are the first 16 values of a block,
/// the high ones the last 16.
pub fn iq4_nl(b: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(b.len() / 18 * 32);
    for blk in b.chunks_exact(18) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        out.extend(blk[2..].iter().map(|q| d * IQ4_NL[(q & 15) as usize] as f32));
        out.extend(blk[2..].iter().map(|q| d * IQ4_NL[(q >> 4) as usize] as f32));
    }
    out
}

impl Ple {
    fn load(gpu: &CudaGpu, g: &mut Gguf, cfg: &PleCfg) -> Result<Ple> {
        let l = cfg.layer;
        let raw = |g: &mut Gguf, n: &str, ty: u32, dims: &[u64]| -> Result<CuBuf> {
            let (d, t, b) = g.read_tensor_raw(&format!("blk.{l}.{n}")).with_context(|| format!("blk.{l}.{n}"))?;
            ensure!(t == ty && d == dims, "blk.{l}.{n}: type {t}, dims {d:?}");
            gpu.upload_bytes(&b)
        };
        let width = (HC_D * HC_STREAMS) as u64;
        let (key, value) = (raw(g, "ple_key.weight", 30, &[HC_D as u64, width])?, raw(g, "ple_value.weight", 30, &[HC_D as u64, HC_D as u64])?);
        let (norm_key, norm_query, norm_conv) = (raw(g, "ple_norm_key.weight", 0, &[width])?, raw(g, "ple_norm_query.weight", 0, &[width])?, raw(g, "ple_norm_conv.weight", 0, &[width])?);
        let conv = raw(g, "ple_conv1d.weight", 1, &[4, width])?;
        let zero = |n: usize| -> Result<CuBuf> { let b = gpu.alloc_bytes(n)?; gpu.zero_bytes(&b, 0, n)?; Ok(b) };
        let (part, off, _, ty) = g.tensor_meta(PLE_TABLE).context("no n-gram table")?;
        ensure!(ty == 20, "the n-gram table is of type {ty}, not IQ4_NL");
        let info = &g.tensors[PLE_TABLE];
        ensure!(info.dims[0] as usize == cfg.head_dim && info.dims[1] >= cfg.offsets.iter().zip(&cfg.sizes).map(|(o, s)| o + s).max().unwrap(), "the n-gram table is too small");
        Ok(Ple { cfg: cfg.clone(), key, value, norm_key, norm_query, norm_conv, conv, hist: [zero(4 * HIST_ROWS * HC_D * HC_STREAMS)?, zero(4 * HIST_ROWS * HC_D * HC_STREAMS)?], cur: 0,
                 emb: gpu.alloc_bytes(4 * ROWS * HC_D)?, kproj: gpu.alloc_bytes(4 * ROWS * HC_D * HC_STREAMS)?, vproj: gpu.alloc_bytes(4 * ROWS * HC_D)?,
                 gated: gpu.alloc_bytes(4 * ROWS * HC_D * HC_STREAMS)?, normed: gpu.alloc_bytes(4 * ROWS * HC_D * HC_STREAMS)?,
                 table: (part, off, cfg.head_dim / 32 * 18), mem: None })
    }

    fn reset(&mut self, gpu: &CudaGpu) -> Result<()> {
        for h in &self.hist { gpu.zero_bytes(h, 0, h.len())?; }
        self.cur = 0;
        Ok(())
    }

    /// The rows `list` of the table, f32 `[row][128]`, read by up to 16 threads at once so that the disk can order its seeks.
    fn read_rows_par(g: &Gguf, table: (usize, u64, usize), mem: Option<&[u8]>, list: &[u32]) -> Result<Vec<f32>> {
        let (part, off, rb) = table;
        if let Some(m) = mem { return Ok(list.iter().flat_map(|&r| iq4_nl(&m[r as usize * rb..(r as usize + 1) * rb])).collect()); }
        let threads = list.len().clamp(1, 16);
        let mut bufs: Vec<Vec<u8>> = vec![vec![0u8; rb]; list.len()];
        let mut err: Option<anyhow::Error> = None;
        std::thread::scope(|sc| {
            let hs: Vec<_> = bufs.chunks_mut(list.len().div_ceil(threads)).zip(list.chunks(list.len().div_ceil(threads)))
                .map(|(bs, rs)| sc.spawn(move || -> Result<()> {
                    for (b, r) in bs.iter_mut().zip(rs) { g.read_at(part, off + *r as u64 * rb as u64, b).with_context(|| format!("reading row {r} of the n-gram table"))?; }
                    Ok(())
                })).collect();
            for h in hs { if let Err(e) = h.join().unwrap() { err.get_or_insert(e); } }
        });
        if let Some(e) = err { return Err(e); }
        Ok(bufs.iter().flat_map(|b| iq4_nl(b)).collect())
    }

    /// [`Self::gather`] of many tokens, by threads.
    fn gather_par(&self, g: &Gguf, tokens: &[u32], pos0: usize, hist: &[u32]) -> Result<Vec<f32>> {
        let list: Vec<u32> = tokens.iter().enumerate().flat_map(|(i, &t)| self.cfg.rows(t, pos0 + i, hist)).collect();
        Self::read_rows_par(g, self.table, self.mem.as_deref().map(|m| m.as_slice()), &list)
    }

    /// The table's rows of `tokens` (at positions `pos0 ..`; `hist` is the sequence before them, then them), as f32 `[row][heads * 128]`.
    fn gather(&self, g: &Gguf, tokens: &[u32], pos0: usize, hist: &[u32]) -> Result<Vec<f32>> {
        let (part, off, rb) = self.table;
        let mut out = Vec::with_capacity(tokens.len() * HC_D);
        let mut buf = vec![0u8; rb];
        let rows: Vec<u32> = tokens.iter().enumerate().flat_map(|(i, &t)| self.cfg.rows(t, pos0 + i, hist)).collect();
        if let Some(m) = &self.mem {
            for r in rows { out.extend(iq4_nl(&m[r as usize * rb..(r as usize + 1) * rb])); }
            return Ok(out);
        }
        // rows that are not in memory: the disk gets all of them at once
        #[cfg(target_os = "linux")]
        for &r in &rows {
            // SAFETY: the file is open as long as `g`; the call only advises
            unsafe { libc::posix_fadvise(std::os::fd::AsRawFd::as_raw_fd(g.file(part)), (off + r as u64 * rb as u64) as i64, rb as i64, libc::POSIX_FADV_WILLNEED); }
        }
        for r in rows {
            g.read_at(part, off + r as u64 * rb as u64, &mut buf).with_context(|| format!("reading row {r} of the n-gram table"))?;
            out.extend(iq4_nl(&buf));
        }
        Ok(out)
    }
}

/// Pieces a row of logits is looked through in (`q4m_top`).
const PARTS: usize = 64;

/// What a pass of up to [`ROWS`] rows of the sequence keeps from layer to layer.
struct Chunk {
    m: usize,
    pos0: usize,
    /// the streams, and where the next read puts them
    res: [CuBuf; 2],
    cur: usize,
    /// the output of the mixer, and of the experts, with the injections of the two reads
    blk: CuBuf,
    ffn: CuBuf,
    inj_a: CuBuf,
    inj_b: CuBuf,
    mixed: CuBuf,
    act: PqAct,
    /// the rows of the n-gram table, for the chunk, when its layer has not run yet
    ple_emb: Option<Vec<f32>>,
    /// the last layer's output is waiting in `ffn`/`inj_b` to be written into the streams
    pending: bool,
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

pub struct Qwen4Run {
    pub gpu: CudaGpu,
    /// Times launches one by one (`OJAS_CUDA_PROFILE=1`; nothing is recorded then).
    pub prof: crate::device::KernelProfile,
    g: Gguf,
    pub cfg: Qwen4Cfg,
    pub opts: Qwen4Opts,
    /// the layers that run, as the file's numbers
    ids: Vec<usize>,
    resident: Vec<Option<LayerW>>,
    states: Vec<LayerState>,
    ple: Option<Ple>,
    out_hc: HcMix,
    head: PqGroup,
    hs: HcScratch,
    gs: GdnScratch,
    qs: QsaScratch,
    es: ExpertScratch,
    logits: CuBuf,
    amax: CuBuf,
    /// what the pieces of the rows' logits come to, `[row][PARTS][4]`
    parts: CuBuf,
    /// the tokens of the sequence so far
    tokens: Vec<u32>,
    /// bytes of weights read onto the card by the last step, and the time it took (streamed layers)
    pub last_loaded: usize,
    /// milliseconds of the last step that went to reading the n-gram rows and the embeddings from the file
    /// Time of the last `forward` spent waiting for the n-gram rows (after the layers before theirs), and the time the reads took in all.
    pub last_gather_ms: f64,
    pub last_gather_total_ms: f64,
    /// A second handle on the file for the reader threads of the n-gram rows.
    rows_g: Option<std::sync::Arc<Gguf>>,
    last_rows: usize,
    /// For tests: where set, a prompt's streams after every layer are put here, `[layer][row][4][2048]`.
    #[doc(hidden)]
    pub tap: Option<Vec<Vec<f32>>>,
    /// For tests: where set, every layer's routing of a prompt is put here (rows in order, `[layer]` of (chosen experts a row, scores a row)).
    #[doc(hidden)]
    pub route: Option<Vec<(Vec<i32>, Vec<f32>)>>,
    /// What the pools of the experts share, with `Streamed` and an expert cache.
    shared: Option<std::sync::Arc<crate::experts::cache::Shared>>,
    /// For tests: where set, what each layer's parts made, `[layer][block output, experts' input, experts' output]`, each `[row][2048]`.
    #[doc(hidden)]
    pub probe: Option<Vec<[Vec<f32>; 3]>>,
}

/// The streams `res` with the output that waits in `ffn`/`inj` added, on the host.
fn tapped(gpu: &CudaGpu, res: Vec<f32>, wait: Option<(&CuBuf, &CuBuf)>) -> Result<Vec<f32>> {
    let mut r = res;
    if let Some((ffn, inj)) = wait {
        let m = r.len() / (HC_D * HC_STREAMS);
        let get = |b: &CuBuf, n: usize| -> Result<Vec<f32>> { let mut v = vec![0u8; 4 * n]; gpu.read_bytes(b, 0, &mut v)?; Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()) };
        let (f, j) = (get(ffn, m * HC_D)?, get(inj, m * HC_STREAMS)?);
        for (i, v) in r.iter_mut().enumerate() {
            let (row, c, k) = (i / (HC_D * HC_STREAMS), i / HC_D % HC_STREAMS, i % HC_D);
            *v += f[row * HC_D + k] * 2.0 / (1.0 + (-j[row * HC_STREAMS + c] * 0.25).exp());
        }
    }
    Ok(r)
}

impl Qwen4Run {
    /// Bytes of weights that stay on the card for the layers `ids` in `Resident`, and (second) the most one layer holds.
    pub fn weight_bytes(g: &Gguf, cfg: &Qwen4Cfg, ids: &[usize]) -> (usize, usize) {
        let of = |prefix: &str| -> usize { g.tensors.keys().filter(|n| n.starts_with(prefix)).filter_map(|n| g.tensor_bytes(n)).sum::<u64>() as usize };
        let per: Vec<usize> = ids.iter().map(|l| of(&format!("blk.{l}.")) - if cfg.ple.as_ref().is_some_and(|p| p.layer == *l) { of(&format!("blk.{l}.ple_")) } else { 0 }).collect();
        (per.iter().sum(), per.iter().copied().max().unwrap_or(0))
    }

    /// Bytes the sequence's state takes for the layers `ids` with `context` cells.
    pub fn state_bytes(cfg: &Qwen4Cfg, ids: &[usize], context: usize) -> usize {
        ids.iter().map(|&l| if cfg.recurrent[l] { 4 * 32 * 128 * 128 + 4 * 3 * crate::qwen4::GDN_CH + 4 * 32 * crate::kernels::step::KEPT }
                            else { 2 * 2 * 2 * context * 256 + 4 * context * 128 + 4 * (context / 4) * 128 }).sum()
    }

    pub fn load(mut gpu: CudaGpu, mut g: Gguf, opts: Qwen4Opts) -> Result<Qwen4Run> {
        let cfg = Qwen4Cfg::from_gguf(&g)?;
        for f in ["ops", "qwen4", "qwen4run", "pq", "pq_few", "pq_wide", "step", "experts", "experts_prompt", "qwen4_prompt", "qwen4_exact", "gdn"] { gpu.ensure_family(f)?; }
        let ids = opts.layers.clone().unwrap_or_else(|| (0..cfg.n_layer).collect());
        ensure!(!ids.is_empty() && ids.iter().all(|&l| l < cfg.n_layer), "layers {ids:?} of {}", cfg.n_layer);
        ensure!(opts.context % 64 == 0 && (64..=36864).contains(&opts.context), "{} cells of context: in multiples of 64, at most 36,864", opts.context);
        // does it fit?
        let (all, biggest) = Self::weight_bytes(&g, &cfg, &ids);
        let head_bytes = ["output.weight", "output_hc_down.weight", "output_hc_up.weight"].iter().filter_map(|n| g.tensor_bytes(n)).sum::<u64>() as usize + (48 << 20);
        let states = Self::state_bytes(&cfg, &ids, opts.context);
        let (free, total) = gpu.mem_info()?;
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let pooled = opts.residency == Residency::Streamed && opts.expert_cache.is_some();
        let n_res = match opts.residency { Residency::Resident => ids.len(), Residency::Streamed if pooled => ids.len(), Residency::Streamed => 0, Residency::Layers(n) => n.min(ids.len()) };
        let routed_total: usize = ids.iter().map(|l| ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().filter_map(|t| g.tensor_bytes(&format!("blk.{l}.{t}.weight"))).sum::<u64>() as usize).sum();
        let held = if pooled { all - routed_total + opts.expert_cache.as_ref().unwrap().card_bytes } else if n_res == ids.len() { all } else { Self::weight_bytes(&g, &cfg, &ids[..n_res]).0 + biggest + (biggest >> 3) };
        let need = head_bytes + states + opts.headroom + held;
        if need > free {
            bail!("qwen4exp needs memory: {:.1} GiB of the card ({} layers {:.1} GiB, the head {:.1} GiB, states for {} cells {:.2} GiB, {:.1} GiB left over for the system) \
                   and {:.1} of {:.1} GiB are free. Use a card of 32 GiB or more, fewer layers, or the streamed layers (they read each layer from the file for every step: for tests, not for decoding)",
                  gib(need), ids.len(), gib(held), gib(head_bytes), opts.context, gib(states), gib(opts.headroom), gib(free), gib(total));
        }
        let ple = match &cfg.ple { Some(p) if ids.contains(&p.layer) => Some(Ple::load(&gpu, &mut g, p)?), _ => None };
        let mut resident = Vec::new();
        let mut states_v = Vec::new();
        let shared = match (&opts.expert_cache, pooled) {
            (Some(o), true) => Some(std::sync::Arc::new(crate::experts::cache::Shared::new(Gguf::open(&g.path)?, o.host_bytes, o.direct,
                if o.lru { crate::experts::cache::Policy::Lru } else { crate::experts::cache::Policy::Lfu }))),
            _ => None,
        };
        for (n, &l) in ids.iter().enumerate() {
            resident.push(if n < n_res {
                Some(match (&shared, &opts.expert_cache) {
                    (Some(sh), Some(o)) => {
                        let per_layer = o.card_bytes / ids.len();
                        let eb = crate::experts::cache::expert_bytes(sh, l, &cfg.experts)?;
                        LayerW::load_with(&gpu, &mut g, &cfg, l, Some((sh, (per_layer / eb).max(cfg.experts.used))))?
                    }
                    _ => LayerW::load(&gpu, &mut g, &cfg, l)?,
                })
            } else { None });
            states_v.push(if cfg.recurrent[l] { LayerState::Gdn(GdnState::alloc(&gpu, 1)?) } else { LayerState::Qsa(QsaState::alloc(&gpu, opts.context)?) });
        }
        if let Some(sh) = &shared { if std::env::var("OJAS_Q4_HOST_FILL").is_ok_and(|v| v == "1") { sh.start_host_fill(6 << 30); } }
        let out_hc = HcMix::load_output(&gpu, &mut g)?;
        let mut head = PqGroup::load(&gpu, &mut g, &["output.weight".to_string()])?.context("the head has no planar form")?;
        let head = head.remove(0);
        ensure!(head.k == HC_D && head.n == cfg.vocab, "the head: {} rows of {}", head.n, head.k);
        let zero = |n: usize| -> Result<CuBuf> { let b = gpu.alloc_bytes(n)?; gpu.zero_bytes(&b, 0, n)?; Ok(b) };
        Ok(Qwen4Run {
            hs: HcScratch::alloc(&gpu, ROWS)?, gs: GdnScratch::alloc(&gpu, ROWS)?, qs: QsaScratch::alloc(&gpu, ROWS, opts.context)?,
            es: ExpertScratch::alloc(&gpu, &cfg.experts, ROWS)?, logits: gpu.alloc_bytes(4 * ROWS * cfg.vocab)?, amax: zero(16)?, parts: gpu.alloc_bytes(16 * ROWS * PARTS)?,
            gpu, prof: crate::device::KernelProfile::from_env(), g, cfg, opts, ids, resident, states: states_v, ple, out_hc, head, tokens: Vec::new(), last_loaded: 0, last_gather_ms: 0.0, last_gather_total_ms: 0.0, rows_g: None, last_rows: 0, tap: None, route: None, shared, probe: None,
        })
    }

    /// Reads the n-gram table into memory of the engine's own, once, before the model is offered. (A token needs sixteen rows from anywhere
    /// in it: a disk's seeks would take longer than the step, and the system's file cache, shared with the weights' 35 GB and everything
    /// else on the machine, did not keep it: a prompt of new tokens waited 2 to 20 s for the rows it missed.) A row is then a slice of
    /// memory, with no call. The file cache's copy of the range is let go of, so that the table is not held twice. It takes the disk's
    /// pace once at start, as the weights do. Not done where `MemAvailable` has no room for it and a few GB more: the rows are then read
    /// from the file, as before.
    fn table_to_memory(&mut self) -> Result<()> {
        let (Some(_), Some((part, off, len, _))) = (&self.ple, self.g.tensor_meta(PLE_TABLE)) else { return Ok(()) };
        if std::env::var("OJAS_QWEN4_TABLE").is_ok_and(|v| v == "disk") { return Ok(()); }
        let free = std::fs::read_to_string("/proc/meminfo").ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())).unwrap_or(0) << 10;
        if free < len + (4 << 30) { return Ok(()); }
        let g = Gguf::open(&self.g.path)?;
        let t0 = std::time::Instant::now();
        let mut mem = vec![0u8; len as usize];
        #[cfg(target_os = "linux")]
        // SAFETY: the file is open as long as `g`; the calls only advise, and the buffer is `len` bytes
        unsafe {
            libc::posix_fadvise(std::os::fd::AsRawFd::as_raw_fd(g.file(part)), off as i64, len as i64, libc::POSIX_FADV_SEQUENTIAL);
            libc::madvise(mem.as_mut_ptr().cast(), mem.len(), libc::MADV_HUGEPAGE);
        }
        let mut at = 0usize;
        while at < mem.len() {
            let n = (64usize << 20).min(mem.len() - at);
            if g.read_at(part, off + at as u64, &mut mem[at..at + n]).is_err() { return Ok(()); }
            at += n;
        }
        #[cfg(target_os = "linux")]
        // SAFETY: as above
        unsafe { libc::posix_fadvise(std::os::fd::AsRawFd::as_raw_fd(g.file(part)), off as i64, len as i64, libc::POSIX_FADV_DONTNEED); }
        eprintln!("qwen4exp: the n-gram table ({} MiB) is in memory, read in {:.1}s", len >> 20, t0.elapsed().as_secs_f64());
        if let Some(p) = self.ple.as_mut() { p.mem = Some(std::sync::Arc::new(mem)); }
        Ok(())
    }

    /// Bytes of weights now on the card.
    pub fn resident_bytes(&self) -> usize { self.resident.iter().flatten().map(|l| l.bytes()).sum() }

    pub fn tokens(&self) -> &[u32] { &self.tokens }

    /// Free and total bytes of the card.
    pub fn gpu_mem(&self) -> Result<(usize, usize)> { self.gpu.mem_info() }

    /// What the expert pools did since the load, with `Streamed` and an expert cache.
    pub fn expert_stats(&self) -> Option<crate::experts::cache::CacheSnapshot> { self.shared.as_ref().map(|s| s.stats.snapshot()) }

    /// Host bytes the experts' host tier holds.
    pub fn expert_host_bytes(&self) -> usize { self.shared.as_ref().map_or(0, |s| s.host_bytes()) }

    /// Write every layer's use counts (`layers * experts` u32) for a later run's warm start (`OJAS_Q4_FREQ_LOAD`).
    pub fn save_expert_uses(&self, path: &str) -> Result<()> {
        let mut out = Vec::new();
        for lw in self.resident.iter().flatten() { if let Some(c) = lw.ffn.cached() { out.extend(c.uses().iter().flat_map(|v| v.to_le_bytes())); } }
        std::fs::write(path, out)?;
        Ok(())
    }

    /// A new sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.tokens.clear();
        for (s, &l) in self.states.iter_mut().zip(&self.ids) {
            *s = if self.cfg.recurrent[l] { LayerState::Gdn(GdnState::alloc(&self.gpu, 1)?) } else { LayerState::Qsa(QsaState::alloc(&self.gpu, self.opts.context)?) };
        }
        self.last_rows = 0;
        if let Some(p) = &mut self.ple { p.reset(&self.gpu)?; }
        Ok(())
    }

    /// Feed `tokens` to the sequence; the logits of the last one are on the card and its greedy successor is returned.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<u32> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(self.tokens.len() + tokens.len() <= self.opts.context, "{} cells of context, {} wanted", self.opts.context, self.tokens.len() + tokens.len());
        ensure!(tokens.iter().all(|&t| (t as usize) < self.cfg.vocab), "a token outside the vocabulary");
        let (gpu, cfg) = (&self.gpu, &self.cfg);
        let launch = eager(gpu);
        let pos0 = self.tokens.len();
        self.tokens.extend_from_slice(tokens);
        let seq: &[u32] = &self.tokens;
        // the n-gram rows are read by a thread of their own from here on, while the layers before the n-gram layer run
        let ple_on = self.ple.is_some();
        let mut reader = None;
        if let (Some(p), Some(pc)) = (&self.ple, &cfg.ple) {
            if self.rows_g.is_none() { self.rows_g = Some(std::sync::Arc::new(Gguf::open(&self.g.path)?)); }
            let g2 = self.rows_g.clone().unwrap();
            let list: Vec<u32> = tokens.iter().enumerate().flat_map(|(i, &t)| pc.rows(t, pos0 + i, seq)).collect();
            let (table, mem) = (p.table, p.mem.clone());
            reader = Some(std::thread::spawn(move || { let t = std::time::Instant::now(); Ple::read_rows_par(&g2, table, mem.as_deref().map(|m| m.as_slice()), &list).map(|v| (v, t.elapsed().as_secs_f64() * 1e3)) }));
        }
        // the chunks, with their embeddings
        let mut chunks: Vec<Chunk> = Vec::new();
        let mut at = 0;
        while at < tokens.len() {
            let m = (tokens.len() - at).min(ROWS);
            let emb = self.g.read_rows("token_embd.weight", &tokens[at..at + m].iter().map(|&t| t as usize).collect::<Vec<_>>())?;
            let flat: Vec<f32> = emb.into_iter().flatten().collect();
            let e = gpu.upload_bytes(&f32_bytes(&flat))?;
            let c = Chunk { m, pos0: pos0 + at, res: [gpu.alloc_bytes(4 * m * HC_D * HC_STREAMS)?, gpu.alloc_bytes(4 * m * HC_D * HC_STREAMS)?], cur: 0,
                blk: gpu.alloc_bytes(4 * m * HC_D)?, ffn: gpu.alloc_bytes(4 * m * HC_D)?, inj_a: gpu.alloc_bytes(4 * m * HC_STREAMS)?, inj_b: gpu.alloc_bytes(4 * m * HC_STREAMS)?,
                mixed: gpu.alloc_bytes(4 * m * HC_D)?, act: PqAct::alloc(gpu, ROWS * HC_D)?, ple_emb: None, pending: false };
            c.act.wide.set(true);
            hc_init((&e, 0), (&c.res[0], 0), m, &launch)?;
            chunks.push(c);
            at += m;
        }
        let _ = ple_on;
        self.last_gather_ms = 0.0;
        self.last_gather_total_ms = 0.0;
        let mut loaded = 0usize;
        for (i, &l) in self.ids.iter().enumerate() {
            let streamed;
            let lw: &LayerW = match &self.resident[i] {
                Some(w) => w,
                None => { streamed = LayerW::load(gpu, &mut self.g, cfg, l)?; loaded += streamed.bytes(); &streamed }
            };
            if reader.is_some() && cfg.ple.as_ref().is_some_and(|p| p.layer == l) {
                    if let Some(h) = reader.take() {
                        let t = std::time::Instant::now();
                        // the card has to be through the layers before this one
                        let (rows, total) = h.join().map_err(|_| anyhow::anyhow!("the reader of the n-gram rows failed"))??;
                        self.last_gather_ms = t.elapsed().as_secs_f64() * 1e3;
                        self.last_gather_total_ms = total;
                        let mut o = 0;
                        for c in chunks.iter_mut() { c.ple_emb = Some(rows[o * HC_D..(o + c.m) * HC_D].to_vec()); o += c.m; }
                    }
            }
            for c in &mut chunks {
                if let (Some(p), true) = (&mut self.ple, cfg.ple.as_ref().is_some_and(|p| p.layer == l)) {
                    run_ple(gpu, p, c, &launch)?;
                }
                run_layer(gpu, cfg, lw, &mut self.states[i], &self.hs, &self.gs, &self.qs, &self.es, c, &launch)?;
                if let Some(r) = &mut self.route {
                    let (ids, keys) = lw.ffn.route_probe(gpu, &self.es, (&c.mixed, 0), c.m, false, &launch)?;
                    if r.len() <= i { r.push((Vec::new(), Vec::new())); }
                    r[i].0.extend(ids); r[i].1.extend(keys);
                }
            }
            if let Some(pr) = &mut self.probe {
                let mut three: [Vec<f32>; 3] = Default::default();
                for c in &chunks {
                    for (k, buf) in [&c.blk, &c.mixed, &c.ffn].into_iter().enumerate() {
                        let mut b = vec![0u8; 4 * c.m * HC_D];
                        gpu.read_bytes(buf, 0, &mut b)?;
                        three[k].extend(b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())));
                    }
                }
                pr.push(three);
            }
            if let Some(t) = &mut self.tap {
                let mut all = Vec::new();
                for c in &chunks {
                    let mut b = vec![0u8; 4 * c.m * HC_D * HC_STREAMS];
                    gpu.read_bytes(&c.res[c.cur], 0, &mut b)?;
                    all.extend(tapped(gpu, b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), c.pending.then_some((&c.ffn, &c.inj_b)))?);
                }
                t.push(all);
            }
        }
        self.last_loaded = loaded;
        // the output mixer and the head, on the last chunk only
        let last = chunks.last_mut().unwrap();
        let m = last.m;
        self.out_hc.read(&self.hs, (&last.res[last.cur], 0), last.pending.then_some(((&last.ffn, 0), (&last.inj_b, 0))), (&last.res[1 - last.cur], 0),
                         (&last.mixed, 0), (&last.inj_a, 0), Some(&last.act), m, &launch)?;
        matmul_act(std::slice::from_ref(&self.head), &last.act, (&self.logits, 0), m, cfg.vocab, false, PqPrec::Int16, &launch)?;
        launch("argmax", &[(&self.logits, (4 * (m - 1) * cfg.vocab) as u64), (&self.amax, 0)], &[cfg.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
        gpu.sync()?;
        let mut b = [0u8; 4];
        gpu.read_bytes(&self.amax, 0, &mut b)?;
        self.last_rows = m;
        Ok(u32::from_le_bytes(b))
    }

    /// The logits of the last row of the last `forward`.
    pub fn last_logits(&self) -> Result<Vec<f32>> {
        ensure!(self.last_rows > 0, "no step yet");
        let mut b = vec![0u8; 4 * self.cfg.vocab];
        self.gpu.read_bytes(&self.logits, 4 * (self.last_rows - 1) * self.cfg.vocab, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Greedy generation: feed `prompt`, then `n` more tokens each from the one before. Stops at a token of `stop`.
    pub fn generate(&mut self, prompt: &[u32], n: usize, stop: &[u32]) -> Result<Vec<u32>> {
        self.reset()?;
        let mut out = Vec::new();
        let mut next = self.forward(prompt)?;
        for _ in 0..n {
            out.push(next);
            if stop.contains(&next) { break; }
            next = self.forward(&[next])?;
        }
        Ok(out)
    }
}

impl Qwen4Run {
    /// For tests: the n-gram layer alone on `tokens` (appended to the sequence) over the streams `res` (`[row][4][2048]` f32), as the
    /// runner does it before the layer's first read. Returns the streams after it and the table's values the rows took.
    #[doc(hidden)]
    pub fn test_ple(&mut self, tokens: &[u32], res: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let m = tokens.len();
        ensure!(m >= 1 && m <= ROWS && res.len() == m * HC_D * HC_STREAMS, "{m} rows");
        let pos0 = self.tokens.len();
        self.tokens.extend_from_slice(tokens);
        let gpu = &self.gpu;
        let p = self.ple.as_mut().context("no n-gram layer among the layers")?;
        let emb = p.gather(&self.g, tokens, pos0, &self.tokens)?;
        let mut c = Chunk { m, pos0, res: [gpu.upload_bytes(&f32_bytes(res))?, gpu.alloc_bytes(4 * res.len())?], cur: 0, blk: gpu.alloc_bytes(4)?, ffn: gpu.alloc_bytes(4)?,
            inj_a: gpu.alloc_bytes(4)?, inj_b: gpu.alloc_bytes(4)?, mixed: gpu.alloc_bytes(4)?, act: PqAct::alloc(gpu, 256)?, ple_emb: Some(emb.clone()), pending: false };
        let launch = eager(gpu);
        run_ple(gpu, p, &mut c, &launch)?;
        gpu.sync()?;
        let mut b = vec![0u8; 4 * res.len()];
        gpu.read_bytes(&c.res[c.cur], 0, &mut b)?;
        Ok((b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect(), emb))
    }
}

/// The n-gram embedding of a chunk: `streams += gated value + silu(conv(normed))`.
fn run_ple(gpu: &CudaGpu, p: &mut Ple, c: &mut Chunk, launch: &crate::experts::Launch) -> Result<()> {
    let _ = gpu;
    let m = c.m as u32;
    if c.pending {
        let src = (&c.res[c.cur], 0u64);
        launch("q4r_combine", &[src, (&c.ffn, 0), (&c.inj_b, 0), (&c.res[1 - c.cur], 0)], &[m], [(c.m * HC_D * HC_STREAMS / 4).div_ceil(256) as u32, 1, 1], [256, 1, 1])?;
        c.cur = 1 - c.cur;
        c.pending = false;
    }
    let emb = c.ple_emb.take().context("the n-gram rows of the chunk are gone")?;
    ensure!(emb.len() == c.m * HC_D, "{} n-gram values for {} rows", emb.len(), c.m);
    gpu.write_bytes(&mut p.emb, 0, &f32_bytes(&emb))?;
    launch("q4r_gemv_bf16", &[(&p.emb, 0), (&p.key, 0), (&p.kproj, 0)], &[HC_D as u32, (HC_D * HC_STREAMS) as u32, m], [(HC_D * HC_STREAMS / 8) as u32, 1, 1], [256, 1, 1])?;
    launch("q4r_gemv_bf16", &[(&p.emb, 0), (&p.value, 0), (&p.vproj, 0)], &[HC_D as u32, HC_D as u32, m], [(HC_D / 8) as u32, 1, 1], [256, 1, 1])?;
    launch("q4r_ple_gate", &[(&c.res[c.cur], 0), (&p.kproj, 0), (&p.vproj, 0), (&p.norm_key, 0), (&p.norm_query, 0), (&p.norm_conv, 0), (&p.gated, 0), (&p.normed, 0)],
           &[EPS.to_bits()], [m, 1, 1], [1024, 1, 1])?;
    let (h_in, h_out) = (&p.hist[p.cur], &p.hist[1 - p.cur]);
    launch("q4r_ple_conv", &[(&c.res[c.cur], 0), (&p.gated, 0), (&p.normed, 0), (h_in, 0), (&p.conv, 0), (&c.res[1 - c.cur], 0), (h_out, 0)], &[m],
           [m, (HC_D * HC_STREAMS / 256) as u32, 1], [256, 1, 1])?;
    p.cur = 1 - p.cur;
    c.cur = 1 - c.cur;
    Ok(())
}

/// One layer on one chunk: read, mixer, read, experts; the experts' output waits in `c.ffn` for the next read.
#[allow(clippy::too_many_arguments)]
fn run_layer(gpu: &CudaGpu, cfg: &Qwen4Cfg, lw: &LayerW, st: &mut LayerState, hs: &HcScratch, gs: &GdnScratch, qs: &QsaScratch, es: &ExpertScratch,
             c: &mut Chunk, launch: &crate::experts::Launch) -> Result<()> {
    let m = c.m;
    let _ = cfg;
    let prev = c.pending.then_some(((&c.ffn, 0u64), (&c.inj_b, 0u64)));
    lw.hc_a.read(hs, (&c.res[c.cur], 0), prev, (&c.res[1 - c.cur], 0), (&c.mixed, 0), (&c.inj_a, 0), Some(&c.act), m, launch)?;
    c.cur = 1 - c.cur;
    match (&lw.mixer, st) {
        (Mixer::Gdn(l), LayerState::Gdn(s)) => {
            s.feed(gpu, m, None)?;
            l.forward(gs, s, &c.act, (&c.blk, 0), m, None, launch)?;
        }
        (Mixer::Qsa(l), LayerState::Qsa(s)) => {
            s.feed(gpu, c.pos0, m)?;
            l.forward(qs, s, &c.act, (&c.mixed, 0), (&c.blk, 0), m, launch)?;
        }
        _ => bail!("a layer and its state are of different kinds"),
    }
    lw.hc_f.read(hs, (&c.res[c.cur], 0), Some(((&c.blk, 0), (&c.inj_a, 0))), (&c.res[1 - c.cur], 0), (&c.mixed, 0), (&c.inj_b, 0), Some(&c.act), m, launch)?;
    c.cur = 1 - c.cur;
    lw.ffn.run(gpu, es, (&c.mixed, 0), (&c.ffn, 0), m, false, launch)?;
    c.pending = true;
    Ok(())
}

// ---- as a model of the engine ------------------------------------------------------------------------------

/// The runner as the engine's [`ojas_core::Model`]: a sequence at a time, by recorded steps, with drafts from the file's own draft block
/// for greedy text.
///
/// `OJAS_QWEN4_MTP`: `0` no drafts (the block is not loaded), a number that many a round, else as many as the text allows.
/// `OJAS_QWEN4_TABLE=disk`: the n-gram table is not read into the engine's memory at the load; its rows are read from the file.
/// `OJAS_QWEN4_PROMPT=0`: prompts are read by the sixteen-row kernels; otherwise (the default) pieces of [`MANY_ROW_PROMPT`] tokens and more by the many-row
/// kernels in their exact mode (the bits of one token at a time; `OJAS_Q4_EXACT_PARTS=none` for the faster inexact many-row kernels).
pub struct CudaQwen4 {
    run: std::cell::RefCell<Qwen4Run>,
    steps: std::cell::RefCell<mtp::Qwen4Draft>,
    /// drafts a round, `None`: as many as the text allows
    drafts: std::cell::Cell<Option<usize>>,
    last_error: std::cell::RefCell<Option<String>>,
    /// a call failed in the middle of the sequence
    broken: std::cell::Cell<bool>,
    /// What the reuse of the sequence in place did for the prompts so far (`Model::prefix_cache_stats`).
    reuse: std::cell::Cell<ojas_core::PrefixCacheStats>,
}

/// Tokens from which a piece of a prompt is read by the many-row kernels (unless `OJAS_QWEN4_PROMPT=0`; how far its
/// last-row logits are from the sixteen-row path's is in the note).
pub const MANY_ROW_PROMPT: usize = 64;

/// Memory the draft block, its embeddings and its recordings take beside the target's.
const DRAFT_BYTES: usize = 1100 << 20;

fn many_rows() -> bool { !std::env::var("OJAS_QWEN4_PROMPT").is_ok_and(|v| v == "0") }

impl CudaQwen4 {
    /// Greedy generation of up to `n` tokens after `prompt`, with drafts where they are on. The tokens are those of plain greedy decoding.
    pub fn generate(&self, prompt: &[u32], n: usize, stop: &[u32]) -> Result<Vec<u32>> {
        let (mut r, mut d) = (self.run.borrow_mut(), self.steps.borrow_mut());
        let k = if d.has_block() { self.drafts.get() } else { Some(0) };
        Ok(r.generate_drafted(&mut d, prompt, n, stop, k)?.0)
    }

    /// Load the model of the file `path` (first part) with all layers resident, or, with `OJAS_QWEN4_STREAM=1`, read from the file for each step.
    /// Fails with a message that starts "qwen4exp needs memory" if the card cannot hold them. A card without room for the draft block
    /// decodes without drafts.
    pub fn load(path: &str, context: usize) -> Result<CudaQwen4> {
        let g = Gguf::open(path)?;
        let residency = if std::env::var("OJAS_QWEN4_STREAM").is_ok_and(|v| v != "0") { Residency::Streamed } else { Residency::Resident };
        let expert_cache = if residency == Residency::Streamed { ExpertCacheOpts::from_env() } else { None };
        let context = context.clamp(64, 36864).next_multiple_of(64).min(36864);
        let mut run = Qwen4Run::load(CudaGpu::new(0)?, g, Qwen4Opts { residency, expert_cache, context, headroom: 1 << 30, ..Default::default() })?;
        let drafts = std::env::var("OJAS_QWEN4_MTP").ok().and_then(|v| v.parse::<usize>().ok()).map(|k| k.min(ROWS - 1));
        let block = drafts != Some(0) && mtp::Qwen4Draft::in_file(&run) && {
            let free = run.gpu.mem_info()?.0;
            if free < DRAFT_BYTES { eprintln!("qwen4exp: no drafts, their block takes {} MiB of the card and {} are free", DRAFT_BYTES >> 20, free >> 20); }
            free >= DRAFT_BYTES
        };
        let mut steps = if block { mtp::Qwen4Draft::load(&mut run)? } else { mtp::Qwen4Draft::steps_only(&mut run)? };
        if residency == Residency::Resident { run.table_to_memory()?; }
        run.rehearse(&mut steps)?;
        Ok(CudaQwen4 { run: std::cell::RefCell::new(run), steps: std::cell::RefCell::new(steps), drafts: std::cell::Cell::new(drafts), last_error: Default::default(), broken: Default::default(), reuse: Default::default() })
    }

    /// Drafts a round from the next sequence on: 0 none, `None` as many as the text allows.
    pub fn set_drafts(&self, k: Option<usize>) { self.drafts.set(k.map(|k| k.min(ROWS - 1))); }

    /// For timing: when a round stops drafting.
    #[doc(hidden)]
    pub fn set_sure(&self, s: mtp::Sure) { self.steps.borrow_mut().sure = s; }

    /// How many leading tokens of `full_prompt` the sequence in place already holds: all of them, or none. A round may have committed
    /// a few tokens past the text its reader got (a stop or the length asked for fell inside its window); where the prompt parts from
    /// the sequence inside that window, those rows are taken back.
    fn kept_prefix(&self, full_prompt: &[u32]) -> usize {
        if self.broken.get() || std::env::var("OJAS_QWEN4_REUSE").is_ok_and(|v| v == "0") { return 0; }
        let on = self.drafting();
        let (mut r, mut d) = (self.run.borrow_mut(), self.steps.borrow_mut());
        if d.began_drafting() != on { return 0; }
        let t = r.tokens();
        let l = t.iter().zip(full_prompt).take_while(|(a, b)| a == b).count();
        if l == 0 { return 0; }
        let drop = t.len() - l;
        if drop > 0 && !r.trim_window(&mut d, drop).unwrap_or(false) { return 0; }
        l
    }

    fn drafting(&self) -> bool { self.drafts.get() != Some(0) && self.steps.borrow().has_block() }

    pub fn take_error(&self) -> Option<String> { self.last_error.borrow_mut().take() }

    /// Print the kernels' times since the last report, where they are taken.
    pub fn profile_report(&self, what: &str) { let r = self.run.borrow(); r.prof.report(&r.gpu, what); }

    /// What the rounds of the last sequence did.
    pub fn draft_stats(&self) -> mtp::DraftStats { self.steps.borrow().stats.clone() }

    fn note<T>(&self, what: &str, r: Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                let msg = format!("CudaQwen4 {what}: {e:#}");
                eprintln!("{msg}");
                *self.last_error.borrow_mut() = Some(msg);
                None
            }
        }
    }

    /// `f` with the sequence at `pos`: at 0 it is a new one; the layers keep recurrent state, so a position before the end of the
    /// sequence cannot be taken back. What fails part of the way leaves the states between two tokens: nothing goes on from there.
    fn at<T>(&self, pos: usize, f: impl FnOnce(&mut Qwen4Run, &mut mtp::Qwen4Draft) -> Result<T>) -> Result<T> {
        let on = self.drafting();
        let (mut r, mut d) = (self.run.borrow_mut(), self.steps.borrow_mut());
        if pos == 0 { r.begin(&mut d, on)?; self.broken.set(false); }
        ensure!(!self.broken.get(), "the sequence failed before");
        ensure!(pos == r.tokens().len(), "position {pos} in a sequence of {} tokens: the recurrent layers cannot take tokens back", r.tokens().len());
        let got = f(&mut r, &mut d);
        self.broken.set(got.is_err());
        got
    }
}

impl ojas_core::Model for CudaQwen4 {
    fn context_capacity(&self) -> usize { self.run.borrow().opts.context }
    fn n_layers(&self) -> usize { self.run.borrow().cfg.n_layer }
    fn hidden_dim(&self) -> usize { HC_D }
    fn prefill_step(&self) -> usize { if many_rows() { prompt::PROMPT_CHUNK } else { 512 } }
    fn prefill(&self, tokens: &[u32], base_pos: usize) {
        self.note("prefill", self.at(base_pos, |r, d| {
            let many = (tokens.len() >= MANY_ROW_PROMPT && many_rows()).then(prompt::PromptOpts::default);
            r.read(d, tokens, many)
        }));
    }
    /// The tokens of the sequence in place, when the prompt goes on from all of them: a turn of a conversation, or the next step of an
    /// agent, whose prompt is the text before, its answer and what comes next. The recurrent layers cannot take tokens back, so nothing
    /// short of the whole sequence can be kept; a prompt that parts from it earlier is read from the start. The state a sequence leaves
    /// is bit for bit what a prompt of the same tokens would (the rows of the many-row path equal those of the steps).
    fn reuse_prefix_len(&self, full_prompt: &[u32]) -> usize {
        let n = self.kept_prefix(full_prompt);
        let mut st = self.reuse.get();
        st.lookups += 1;
        st.last = ojas_core::PrefixRestore { matched_tokens: n, reused_tokens: n, ..Default::default() };
        if n > 0 { st.hits += 1; st.reused_tokens += n as u64; }
        self.reuse.set(st);
        n
    }
    fn prefix_cache_stats(&self) -> Option<ojas_core::PrefixCacheStats> { Some(self.reuse.get()) }
    fn reset_session(&self) { self.note("reset", self.at(0, |_, _| Ok(()))); }
    fn forward_id(&self, token: u32, pos: usize) -> u32 {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return u32::MAX; }
        self.note("decode", self.at(pos, |r, d| r.step(d, token))).unwrap_or(u32::MAX)
    }
    fn forward_logits(&self, token: u32, pos: usize) -> Option<Vec<f32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) { return None; }
        self.note("decode", self.at(pos, |r, d| { r.step(d, token)?; r.last_logits() }))
    }
    fn has_mtp(&self) -> bool { self.drafting() }
    fn mtp_step_committed(&self, cur: u32, pos: usize) -> Option<Vec<u32>> {
        if STREAM_CANCEL.load(Ordering::Relaxed) || !self.has_mtp() { return None; }
        self.note("drafted step", self.at(pos, |r, d| r.round(d, cur, self.drafts.get(), usize::MAX, &[], 0)))
    }
}
