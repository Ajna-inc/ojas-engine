//! Reading a prompt with the many-row kernels (`crate::qwen4::prompt`): chunks of up to [`PROMPT_CHUNK`] rows take each layer
//! together, the recurrent layers run their delta rule sixteen tokens at a time
//! on 16-bit activations, and the experts take the prompt path from [`PROMPT_ROWS`] rows (the exact path below that).
//!
//! The attention layers make their projections for many rows together, and choose and read their cells for sixteen at a time (their
//! kernels' limit); the n-gram layer takes sixteen rows at a time. A prompt read so is not the same bits as one read by [`Qwen4Run::forward`] (the chunked delta rule,
//! the experts' f16 rounding), and the same whatever the chunk size from 16 rows on. Only the last row's logits are made.
use super::*;
use crate::experts::{ExpertScratch, PromptActs, PROMPT_ROWS};
use crate::qwen4::exact::HcExactRoom;
use crate::qwen4::prompt::{exact_part, hc_init_many, GdnRoom, HcRoom, QsaRoom, LastRoom, ACT16, F32, HC_ROW};

/// Rows of a chunk at most (a multiple of 16: the delta rule's chunks begin at multiples of 16 rows).
pub const PROMPT_CHUNK: usize = 4096;

struct PChunk {
    m: usize,
    pos0: usize,
    res: CuBuf,
    /// the streams' second buffer, for the step kernels' reads (they do not work in place)
    res2: Option<CuBuf>,
    blk: CuBuf,
    ffn: CuBuf,
    inj_a: CuBuf,
    inj_b: CuBuf,
    /// the n-gram rows of the chunk (f32, `[row][2048]`) until the layer that takes them has run
    ple_emb: Option<Vec<f32>>,
    pending: bool,
}

/// How a prompt is read.
#[derive(Clone, Copy, Debug)]
pub struct PromptOpts {
    /// The experts take the exact path (the bits of the sixteen-row and one-row steps) whatever the number of rows, on large tiles from
    /// 256 rows, rather than the f16 tile of `ExpertLayer::forward_prompt` from 1,024 rows, which is a little faster and not exact.
    pub exact_experts: bool,
}

impl Default for PromptOpts {
    /// Exact experts; `OJAS_Q4_PROMPT_EXPERTS=f16` takes the f16 tile.
    fn default() -> Self { PromptOpts { exact_experts: !std::env::var("OJAS_Q4_PROMPT_EXPERTS").is_ok_and(|v| v == "f16") } }
}

/// Rows of the n-gram layer's products and norms done together.
const PLE_SLICE: usize = 512;

/// What the n-gram layer's many-row read works in.
struct PleRoom { emb: CuBuf, kproj: CuBuf, vproj: CuBuf, gated: CuBuf, normed: CuBuf }

impl PleRoom {
    fn alloc(gpu: &CudaGpu, rows: usize) -> Result<PleRoom> {
        let (c, d) = (HC_D * HC_STREAMS, HC_D);
        Ok(PleRoom { emb: gpu.alloc_bytes(4 * rows * d)?, kproj: gpu.alloc_bytes(4 * rows * c)?, vproj: gpu.alloc_bytes(4 * rows * d)?,
                     gated: gpu.alloc_bytes(4 * rows * c)?, normed: gpu.alloc_bytes(4 * rows * c)? })
    }
}

/// The n-gram embedding of the `m` rows `emb` (f32, `[row][2048]`) added to the streams at `res` (in place), as `run_ple` does it for sixteen
/// rows: the products of a slice of rows together, the norms and gates, the convolution over the rows before.
fn run_ple_many(gpu: &CudaGpu, p: &mut Ple, room: &mut PleRoom, res: (&CuBuf, u64), m: usize, emb: &[f32], launch: &crate::experts::Launch) -> Result<()> {
    ensure!(emb.len() == m * HC_D, "{} n-gram values for {m} rows", emb.len());
    let mut r0 = 0;
    while r0 < m {
        let n = (m - r0).min(PLE_SLICE);
        gpu.write_bytes(&mut room.emb, 0, &f32_bytes(&emb[r0 * HC_D..(r0 + n) * HC_D]))?;
        if exact_part("plex") {
            crate::qwen4::prompt::xw_exact((&room.emb, 0), (&p.key, 0), (&room.kproj, 0), HC_D * HC_STREAMS, n, launch)?;
            crate::qwen4::prompt::xw_exact((&room.emb, 0), (&p.value, 0), (&room.vproj, 0), HC_D, n, launch)?;
        } else if exact_part("ple") {
            for g in (0..n).step_by(16) {
                let k = (n - g).min(16) as u32;
                launch("q4r_gemv_bf16", &[(&room.emb, (4 * g * HC_D) as u64), (&p.key, 0), (&room.kproj, (4 * g * HC_D * HC_STREAMS) as u64)], &[HC_D as u32, (HC_D * HC_STREAMS) as u32, k], [(HC_D * HC_STREAMS / 8) as u32, 1, 1], [256, 1, 1])?;
                launch("q4r_gemv_bf16", &[(&room.emb, (4 * g * HC_D) as u64), (&p.value, 0), (&room.vproj, (4 * g * HC_D) as u64)], &[HC_D as u32, HC_D as u32, k], [(HC_D / 8) as u32, 1, 1], [256, 1, 1])?;
            }
        } else {
            crate::qwen4::prompt::xw_bf16((&room.emb, 0), (&p.key, 0), (&room.kproj, 0), HC_D, HC_D * HC_STREAMS, n, launch)?;
            crate::qwen4::prompt::xw_bf16((&room.emb, 0), (&p.value, 0), (&room.vproj, 0), HC_D, HC_D, n, launch)?;
        }
        let at = (res.0, res.1 + (r0 * HC_ROW) as u64);
        launch("q4r_ple_gate", &[at, (&room.kproj, 0), (&room.vproj, 0), (&p.norm_key, 0), (&p.norm_query, 0), (&p.norm_conv, 0), (&room.gated, 0), (&room.normed, 0)],
               &[EPS.to_bits()], [n as u32, 1, 1], [1024, 1, 1])?;
        let (h_in, h_out) = (&p.hist[p.cur], &p.hist[1 - p.cur]);
        launch("q4r_ple_conv", &[at, (&room.gated, 0), (&room.normed, 0), (h_in, 0), (&p.conv, 0), at, (h_out, 0)], &[n as u32], [n as u32, (HC_D * HC_STREAMS / 256) as u32, 1], [256, 1, 1])?;
        p.cur = 1 - p.cur;
        r0 += n;
    }
    Ok(())
}

/// Memory a reading takes for each row (measured: 192 MiB for 517 rows, 384 for 1,024), and what stays free beside it.
const ROW_BYTES: usize = 384 << 10;
const FIXED_BYTES: usize = 128 << 20;

impl Qwen4Run {
    /// Rows the free memory of the card has room for in one reading: [`PROMPT_CHUNK`] or a half, a quarter ... of it, at least 128.
    pub(super) fn many_rows_now(&self) -> Result<usize> {
        let free = self.gpu.mem_info()?.0;
        let mut rows = PROMPT_CHUNK;
        while rows > 128 && FIXED_BYTES + rows * ROW_BYTES > free { rows /= 2; }
        Ok(rows)
    }

    /// Feed `tokens` (a prompt, more than a few rows) to the sequence by the many-row kernels; the logits of the last one are made
    /// and its greedy successor returned. Keeps the sequence's states as [`Qwen4Run::forward`] does, so decoding goes on from them.
    pub fn forward_prompt(&mut self, tokens: &[u32], o: PromptOpts) -> Result<u32> { self.read_many(tokens, o, None, true) }

    /// [`Self::forward_prompt`]; the rows' streams go to the draft block of `d` if it drafts. Without `head` no choice is made (0).
    pub(super) fn read_many(&mut self, tokens: &[u32], o: PromptOpts, d: Option<&mut mtp::Qwen4Draft>, head: bool) -> Result<u32> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(self.tokens.len() + tokens.len() <= self.opts.context, "{} cells of context, {} wanted", self.opts.context, self.tokens.len() + tokens.len());
        ensure!(tokens.iter().all(|&t| (t as usize) < self.cfg.vocab), "a token outside the vocabulary");
        let pos0 = self.tokens.len();
        self.tokens.extend_from_slice(tokens);
        let (gpu, cfg) = (&self.gpu, &self.cfg);
        let trace = std::env::var("OJAS_Q4_TRACE").is_ok_and(|v| v == "1");
        let t_start = std::time::Instant::now();
        let launch = mtp::queued(gpu, &self.prof);
        let rows = tokens.len().min(PROMPT_CHUNK);
        let (hroom, groom) = (HcRoom::alloc(gpu, rows)?, GdnRoom::alloc(gpu, rows)?);
        let last_room = LastRoom::alloc(gpu)?;
        let act = PqAct::alloc(gpu, rows * HC_D)?;
        let mixed = gpu.alloc_bytes(4 * rows * HC_D)?;
        // the experts: the exact path takes up to the rows the prompt path starts at, else the prompt path
        let exact_rows = if o.exact_experts { rows } else { rows.min(PROMPT_ROWS - 1) };
        let es_exact = ExpertScratch::alloc(gpu, &cfg.experts, exact_rows)?;
        let es_prompt = if o.exact_experts || rows < PROMPT_ROWS { None } else { Some(ExpertScratch::alloc_prompt(gpu, &cfg.experts, rows)?) };
        let qroom = QsaRoom::alloc(gpu, rows)?;
        // attention layers take their rows in groups of `QSA_GROUP` (their kernels' row limit does not bind the many-row ones)
        let group = std::env::var("OJAS_Q4_QSA_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::qwen4::prompt::QSA_GROUP).clamp(1, rows.max(1));
        let qsm = crate::qwen4::QsaScratch::alloc_many(gpu, group, self.opts.context)?;
        // the n-gram layer's room: its rows go through in slices of [`PLE_SLICE`]
        let mut ple_room = PleRoom::alloc(gpu, if self.ple.is_some() { PLE_SLICE } else { 1 })?;
        let mut chunks: Vec<PChunk> = Vec::new();
        let mut at = 0;
        while at < tokens.len() {
            let m = (tokens.len() - at).min(PROMPT_CHUNK);
            let e = match &d {
                Some(d) => {
                    let (ids, e) = (gpu.upload_bytes(&mtp::words(&tokens[at..at + m]))?, gpu.alloc_bytes(4 * m * HC_D)?);
                    mtp::embed(d.table(), &ids, &e, m, &launch)?;
                    e
                }
                None => {
                    let emb = self.g.read_rows("token_embd.weight", &tokens[at..at + m].iter().map(|&t| t as usize).collect::<Vec<_>>())?;
                    gpu.upload_bytes(&f32_bytes(&emb.into_iter().flatten().collect::<Vec<f32>>()))?
                }
            };
            let res = gpu.alloc_bytes(m * HC_ROW)?;
            hc_init_many((&e, 0), (&res, 0), m, &launch)?;
            let ple_emb = match &self.ple { Some(p) => Some(p.gather_par(&self.g, &tokens[at..at + m], pos0 + at, &self.tokens)?), None => None };
            chunks.push(PChunk { m, pos0: pos0 + at, res, res2: if exact_part("hc") || exact_part("hcx") { Some(gpu.alloc_bytes(m * HC_ROW)?) } else { None }, blk: gpu.alloc_bytes(4 * m * HC_D)?, ffn: gpu.alloc_bytes(4 * m * HC_D)?,
                                 inj_a: gpu.alloc_bytes(4 * m * HC_STREAMS)?, inj_b: gpu.alloc_bytes(4 * m * HC_STREAMS)?, ple_emb, pending: false });
            at += m;
        }
        let mut segs = gpu.alloc_bytes(16)?;
        let gdn_exact = exact_part("gdn");
        let hs_exact = if exact_part("hc") { Some(HcScratch::alloc(gpu, rows)?) } else { None };
        let hx_exact = if exact_part("hcx") { Some(HcExactRoom::alloc(gpu, rows)?) } else { None };
        let mut loaded = 0usize;
        let t_layers = std::time::Instant::now();
        if trace { eprintln!("trace: {} rows, {} chunk(s), host preparation {:.1} ms", tokens.len(), chunks.len(), t_start.elapsed().as_secs_f64() * 1e3); }
        for (i, &l) in self.ids.iter().enumerate() {
            let streamed;
            let lw: &LayerW = match &self.resident[i] {
                Some(w) => w,
                None => { streamed = LayerW::load(gpu, &mut self.g, cfg, l)?; loaded += streamed.bytes(); &streamed }
            };
            for c in &mut chunks {
                let m = c.m;
                let n = (m * HC_D * HC_STREAMS) as u32;
                // the n-gram layer: the write that waits, then sixteen rows at a time through the f32 kernels
                if let (Some(p), true) = (&mut self.ple, cfg.ple.as_ref().is_some_and(|p| p.layer == l)) {
                    if c.pending {
                        launch("q4r_combine", &[(&c.res, 0), (&c.ffn, 0), (&c.inj_b, 0), (&c.res, 0)], &[m as u32], [(n / 4).div_ceil(256), 1, 1], [256, 1, 1])?;
                        c.pending = false;
                    }
                    let emb = c.ple_emb.take().context("the n-gram rows are gone")?;
                    run_ple_many(gpu, p, &mut ple_room, (&c.res, 0), m, &emb, &launch)?;
                }
                let prev = c.pending.then_some(((&c.ffn, 0u64), (&c.inj_b, 0u64)));
                let gdn = matches!(lw.mixer, Mixer::Gdn(_));
                let (flags, mx) = if gdn { (ACT16, None) } else { (ACT16 | F32, Some((&mixed, 0u64))) };
                if let (Some(hx), true) = (&hx_exact, lw.hc_a.exact_many_ok()) {
                    lw.hc_a.read_exact_many(hx, (&c.res, 0), prev, (c.res2.as_ref().unwrap(), 0), (&mixed, 0), (&c.inj_a, 0), Some(&act), m, &launch)?;
                    std::mem::swap(&mut c.res, c.res2.as_mut().unwrap());
                } else if let Some(hs) = &hs_exact {
                    lw.hc_a.read(hs, (&c.res, 0), prev, (c.res2.as_ref().unwrap(), 0), (&mixed, 0), (&c.inj_a, 0), Some(&act), m, &launch)?;
                    std::mem::swap(&mut c.res, c.res2.as_mut().unwrap());
                } else {
                    lw.hc_a.read_many(&hroom, (&c.res, 0), prev, (&c.inj_a, 0), &act, mx, flags, m, &launch)?;
                }
                match (&lw.mixer, &mut self.states[i]) {
                    (Mixer::Gdn(g), LayerState::Gdn(s)) => {
                        gpu.write_bytes(&mut segs, 0, &[0u32, m as u32, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                        if gdn_exact { g.forward_many_exact(gpu, &groom, s, &act, &mut segs, (&c.blk, 0), m, &launch)?; }
                        else { g.forward_many(&groom, s, &act, (&segs, 0), (&c.blk, 0), m, &launch)?; }
                    }
                    (Mixer::Qsa(q), LayerState::Qsa(s)) => {
                        q.forward_many(gpu, &qroom, &qsm, s, &act, &mixed, &c.blk, c.pos0, m, &launch)?;
                    }
                    _ => bail!("a layer and its state are of different kinds"),
                }
                if let (Some(hx), true) = (&hx_exact, lw.hc_f.exact_many_ok()) {
                    lw.hc_f.read_exact_many(hx, (&c.res, 0), Some(((&c.blk, 0), (&c.inj_a, 0))), (c.res2.as_ref().unwrap(), 0), (&mixed, 0), (&c.inj_b, 0), None, m, &launch)?;
                    std::mem::swap(&mut c.res, c.res2.as_mut().unwrap());
                } else if let Some(hs) = &hs_exact {
                    lw.hc_f.read(hs, (&c.res, 0), Some(((&c.blk, 0), (&c.inj_a, 0))), (c.res2.as_ref().unwrap(), 0), (&mixed, 0), (&c.inj_b, 0), None, m, &launch)?;
                    std::mem::swap(&mut c.res, c.res2.as_mut().unwrap());
                } else {
                    lw.hc_f.read_many(&hroom, (&c.res, 0), Some(((&c.blk, 0), (&c.inj_a, 0))), (&c.inj_b, 0), &act, Some((&mixed, 0)), F32, m, &launch)?;
                }
                if let Some(r) = &mut self.route {
                    let (ids, keys) = match &es_prompt {
                        Some(es) if m >= PROMPT_ROWS => lw.ffn.route_probe(gpu, es, (&mixed, 0), m, true, &launch)?,
                        _ => lw.ffn.route_probe(gpu, &es_exact, (&mixed, 0), m, false, &launch)?,
                    };
                    if r.len() <= i { r.push((Vec::new(), Vec::new())); }
                    r[i].0.extend(ids); r[i].1.extend(keys);
                }
                match &es_prompt {
                    Some(es) if m >= PROMPT_ROWS => lw.ffn.forward_prompt(es, (&mixed, 0), (&c.ffn, 0), m, false, PromptActs::from_env(m), &launch)?,
                    _ => lw.ffn.run(gpu, &es_exact, (&mixed, 0), (&c.ffn, 0), m, false, &launch)?,
                }
                c.pending = true;
            }
            // before its weights go
            if self.resident[i].is_none() { gpu.sync()?; }
            if let Some(pr) = &mut self.probe {
                let mut three: [Vec<f32>; 3] = Default::default();
                for c in &chunks {
                    for (k, buf) in [&c.blk, &mixed, &c.ffn].into_iter().enumerate() {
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
                    let mut b = vec![0u8; c.m * HC_ROW];
                    gpu.read_bytes(&c.res, 0, &mut b)?;
                    all.extend(tapped(gpu, b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), c.pending.then_some((&c.ffn, &c.inj_b)))?);
                }
                t.push(all);
            }
        }
        self.last_loaded = loaded;
        if trace { eprintln!("trace: layers queued in {:.1} ms", t_layers.elapsed().as_secs_f64() * 1e3); }
        if let Some(d) = d {
            let n = chunks.len();
            for (i, c) in chunks.iter_mut().enumerate() {
                if !d.drafts() { break; }
                if c.pending {
                    launch("q4r_combine", &[(&c.res, 0), (&c.ffn, 0), (&c.inj_b, 0), (&c.res, 0)], &[c.m as u32], [((c.m * HC_D * HC_STREAMS / 4) as u32).div_ceil(256), 1, 1], [256, 1, 1])?;
                    c.pending = false;
                }
                self.hand_over(d, &c.res, c.pos0, c.m, i + 1 == n)?;
            }
        }
        if !head {
            gpu.sync()?;
            if trace { eprintln!("trace: layers done at {:.1} ms", t_layers.elapsed().as_secs_f64() * 1e3); }
            self.last_rows = 0;
            return Ok(0);
        }
        // the output mixer reads the last row; the head makes its logits
        let c = chunks.last().unwrap();
        let (mixed1, act1) = (gpu.alloc_bytes(4 * HC_D)?, PqAct::alloc(gpu, ROWS * HC_D)?);
        act1.wide.set(true);
        let at = c.m - 1;
        self.out_hc.read_last(&last_room, (&c.res, (at * HC_ROW) as u64), c.pending.then_some(((&c.ffn, (4 * at * HC_D) as u64), (&c.inj_b, (4 * at * HC_STREAMS) as u64))), (&mixed1, 0), Some(&act1), &launch)?;
        matmul_act(std::slice::from_ref(&self.head), &act1, (&self.logits, 0), 1, cfg.vocab, false, PqPrec::Int16, &launch)?;
        launch("argmax", &[(&self.logits, 0), (&self.amax, 0)], &[cfg.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
        gpu.sync()?;
        let mut b = [0u8; 4];
        gpu.read_bytes(&self.amax, 0, &mut b)?;
        self.last_rows = 1;
        Ok(u32::from_le_bytes(b))
    }
}
