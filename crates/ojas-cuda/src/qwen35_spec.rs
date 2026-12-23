//! Drafted-and-verified decoding on the qwen35 decoder: the batched verify step, the
//! per-row recurrent-state snapshots it leaves behind, and the lazy rollback that puts the
//! state after the accepted prefix back before the next step.
//!
//! The engine hands `forward_batch_ids(tokens, base)` the rows `[cur, drafts..]` and then
//! commits however many of them matched; it never tells the model how many. The next call
//! carries the position it resumes at, which is the count: `pos == base + accepted + 1`. So the
//! model keeps the last verify as `pending` and settles it at the top of every entry point
//! ([`CudaSsm::settle`]). Attention keys and values are addressed by position, so rows past the
//! accepted ones are simply overwritten; only the recurrent layers (conv taps and the DeltaNet
//! state) need a copy-back, from the snapshot of the last accepted row.

use super::*;

/// Per-layer snapshot buffers of the recurrent state of slot 0: row `t` of a verify step holds
/// the state after input row `t`, for `t < rows - 1` (the last row's state is the live one).
pub(super) struct SnapBufs {
    pub conv: Vec<Option<CuBuf>>,
    pub ssm: Vec<Option<CuBuf>>,
    /// the LM head's output for every verify row, `rows * vocab` f32
    logits: CuBuf,
}

/// Counters of the verify path, for the benchmark.
#[derive(Clone, Copy, Debug, Default)]
pub struct VerifyStats {
    pub steps: u64,
    pub rows: u64,
    pub restores: u64,
    pub seconds: f64,
}

/// Whether the engine may use prompt-lookup speculation on this decoder (`OJAS_SPEC_CUDA=1`).
/// Off by default: the engine tries it before the NextN chain, which gains on every kind of text
/// while lookup only does on text that repeats itself.
pub(super) fn lookup_wanted() -> bool {
    std::env::var("OJAS_SPEC_CUDA").map_or(false, |v| v != "0")
}

/// Most rows of one verify step (`OJAS_SPEC_ROWS`, default 8, at most 16).
pub(super) fn max_rows() -> usize {
    std::env::var("OJAS_SPEC_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).clamp(2, 16)
}

impl CudaSsm {
    fn ensure_snaps(&self) -> Result<()> {
        if self.snap.borrow().is_some() {
            return Ok(());
        }
        let rows = max_rows();
        let (cb, sb, _) = self.slot_bytes();
        let st = self.st.borrow();
        let mut conv = Vec::new();
        let mut ssm = Vec::new();
        for l in 0..self.layers.len() {
            if st.conv[l].is_some() {
                conv.push(Some(self.gpu.alloc_bytes((rows - 1) * cb)?));
                ssm.push(Some(self.gpu.alloc_bytes((rows - 1) * sb)?));
            } else {
                conv.push(None);
                ssm.push(None);
            }
        }
        *self.snap.borrow_mut() = Some(SnapBufs { conv, ssm, logits: self.gpu.alloc_bytes(rows * self.vocab * 4)? });
        Ok(())
    }

    /// Put the recurrent state back to what it was after the last accepted row of the previous
    /// verify step, given that the next token to feed sits at `pos`. No-op without a pending
    /// verify, when every row was accepted, or when `pos` rewinds to the verify's own start
    /// (a new sequence: the state is reset by the caller).
    pub(super) fn settle(&self, pos: usize) -> Result<()> {
        let Some((base, rows)) = self.pending.take() else { return Ok(()) };
        if pos <= base || pos >= base + rows {
            return Ok(());
        }
        let a = pos - base - 1;
        let snap = self.snap.borrow();
        let sn = snap.as_ref().context("a verify is pending but no snapshots exist")?;
        let (cb, sb, _) = self.slot_bytes();
        let st = &mut *self.st.borrow_mut();
        let mut tab: Vec<u64> = Vec::new();
        let mut longest = 0usize;
        for l in 0..self.layers.len() {
            if let (Some(c), Some(s), Some(sc), Some(ss)) = (&st.conv[l], &st.ssm[l], &sn.conv[l], &sn.ssm[l]) {
                tab.extend([self.gpu.device_ptr(c), self.gpu.device_ptr(sc) + (a * cb) as u64, (cb / 4) as u64]);
                tab.extend([self.gpu.device_ptr(s), self.gpu.device_ptr(ss) + (a * sb) as u64, (sb / 4) as u64]);
                longest = longest.max(sb / 4).max(cb / 4);
            }
        }
        if tab.is_empty() {
            return Ok(());
        }
        let bytes: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.gpu.write_bytes(&mut st.copytab, 0, &bytes)?;
        self.k("copy_regions", &[(&st.copytab, 0)], &[], [blocks(longest, 256).min(256), (tab.len() / 3) as u32, 1], [256, 1, 1])?;
        let mut vs = self.vstats.borrow_mut();
        vs.restores += 1;
        Ok(())
    }

    pub fn verify_stats(&self) -> VerifyStats { *self.vstats.borrow() }

    /// The argmax after every input row: `tokens[i]` is fed at `base + i`, and the answer `i` is
    /// the greedy token that follows it. The recurrent state is left after the last row, and a
    /// snapshot of the earlier ones lets [`settle`](Self::settle) rewind it when only a prefix
    /// of the rows is committed (the next call's position says how many).
    pub fn verify_ids(&self, tokens: &[u32], base: usize) -> Result<Vec<u32>> {
        self.one_pass.set(true);
        let r = self.verify_rows(tokens, base);
        self.one_pass.set(false);
        r
    }

    fn verify_rows(&self, tokens: &[u32], base: usize) -> Result<Vec<u32>> {
        let m = tokens.len();
        ensure!(m >= 1, "verify_ids: no rows");
        if m == 1 {
            return Ok(vec![self.decode_id(tokens[0], base)?]);
        }
        self.settle(base)?;
        ensure!(m <= max_rows() && m <= self.opts.chunk, "verify_ids: {m} rows, at most {}", max_rows());
        ensure!(base + m <= self.opts.context, "verify rows {base}..{} exceed the CUDA context of {}", base + m, self.opts.context);
        ensure!(tokens.iter().all(|&t| (t as usize) < self.vocab), "verify_ids: a token id is outside the vocabulary");
        self.ensure_snaps()?;
        let t0 = std::time::Instant::now();
        let d = self.d;
        let out = {
            let st = &mut *self.st.borrow_mut();
            let p4: Vec<u32> = (0..m).flat_map(|i| { let p = (base + i) as u32; [p, p, p, 0] }).collect();
            self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&p4))?;
            self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&[base as u32, (base + m) as u32, 0, 0]))?;
            self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(tokens))?;
            self.embed(st, m)?;
            let st: &State = st;
            let one = [Seg { rows: 0..m, slot: 0, base, ctl: (&st.ctl, 0) }];
            self.snap_on.set(true);
            let r = self.run_layers(st, m, 0, false, &one, &mut |_| Ok(()));
            self.snap_on.set(false);
            r?;
            self.mtp_capture(st, base, m, Some(tokens))?;
            // the head reads its weights once for all rows
            let snap = self.snap.borrow();
            let logits = &snap.as_ref().context("no verify buffers")?.logits;
            self.rmsnorm(&st.x, 0, &self.output_norm, &st.h, 0, m)?;
            match (&self.head, &self.embd) {
                (Some(h), _) => self.mm(st, &st.h, h, logits, m, false)?,
                (None, Embd::F16(w)) => {
                    for r0 in (0..m).step_by(8) {
                        let n = (m - r0).min(8);
                        self.k("gemv_m_f16", &[(&st.h, (r0 * d * 4) as u64), (w, 0), (logits, (r0 * self.vocab * 4) as u64)],
                               &[d as u32, self.vocab as u32, n as u32], [blocks(self.vocab, 8), 1, 1], [256, 1, 1])?;
                    }
                }
                (None, Embd::Q4K(_)) => bail!("a tied LM head over a Q4_K token table is not implemented"),
            }
            self.k("spec_argmax_rows", &[(logits, 0), (&st.ids, 0)], &[self.vocab as u32, self.vocab as u32], [m as u32, 1, 1], [1024, 1, 1])?;
            let mut b = vec![0u8; 4 * m];
            self.gpu.read_bytes(&st.ids, 0, &mut b)?;
            b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>()
        };
        self.pending.set(Some((base, m)));
        let mut vs = self.vstats.borrow_mut();
        vs.steps += 1;
        vs.rows += m as u64;
        vs.seconds += t0.elapsed().as_secs_f64();
        Ok(out)
    }
}

// ======================================================================== NextN draft block
//
// The checkpoint's `blk.{n}.nextn.*` block is one more gated-attention layer with a dense FFN,
// fed `eh_proj([rmsnorm(embed(token)) * enorm | rmsnorm(h_prev) * hnorm])`, where `token` is the
// token being fed at position `p` and `h_prev` the target's pre-norm hidden of position `p - 1`.
// Its head (shared head norm, then the trunk's LM head) predicts the token the target will pick
// after `token`, which is what a verify row `[cur, draft]` checks.
//
// The block keeps its own KV cache, and the hidden of every fed position is kept in `hist`
// (row `p + 1` holds position `p`, row 0 is zeros), so the draft cache is brought up to date
// lazily (`mtp_sync`): positions below `synced` hold valid draft keys and values. A position
// that is re-fed (a rejected row) rewrites its `hist` row and token before anything reads it.

pub(super) struct Mtp {
    attn_norm: CuBuf,
    post_norm: CuBuf,
    q_norm: CuBuf,
    k_norm: CuBuf,
    wqkv: Lin,
    wo: Lin,
    gate_up: Lin,
    down: Lin,
    eh: Lin,
    enorm: CuBuf,
    hnorm: CuBuf,
    head_norm: CuBuf,
    kc: CuBuf,
    vc: CuBuf,
    pub hist: CuBuf,
    en: CuBuf,
    hn: CuBuf,
    cat: CuBuf,
    synced: std::cell::Cell<usize>,
    toks: RefCell<Vec<u32>>,
    /// false once a row without a known token id was fed (embedding prompts)
    ok: std::cell::Cell<bool>,
    stats: RefCell<MtpStats>,
    /// fixed number of drafts per step; None = `pace` picks it before every step
    depth: std::cell::Cell<Option<usize>>,
    pace: RefCell<Pace>,
}

/// Draft counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct MtpStats {
    pub steps: u64,
    pub accepted: u64,
    pub draft_seconds: f64,
    pub sync_seconds: f64,
    pub sync_rows: u64,
    /// per draft position: how often it was reached with every earlier draft accepted, and how
    /// often it was then right
    pub reached: [u64; 16],
    pub right: [u64; 16],
}

/// Whether a decoder whose file carries a NextN block drafts with it when `OJAS_MTP` is not set.
const MTP_DEFAULT: bool = true;

/// Device memory that has to stay free for the block to be loaded without being asked for.
const MTP_LEAVE_FREE: usize = 1536 << 20;

/// A fixed number of drafts per step (`OJAS_MTP_DRAFT=n`); unset or 0 lets [`Pace`] choose.
fn mtp_depth() -> Option<usize> {
    std::env::var("OJAS_MTP_DRAFT").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).map(|n| n.min(max_rows() - 1))
}

/// Chooses the draft chain's length from what the run has measured: the time of a draft, the
/// time of a verify as a line in its rows, and how often the draft at each position is right
/// once all before it were. The choice changes speed only, never what is committed.
#[derive(Clone, Debug, Default)]
struct Pace {
    /// decayed counts per draft position
    reached: [f64; 16],
    right: [f64; 16],
    /// decayed sums of the verify samples: weight, rows, rows^2, seconds, rows * seconds
    fit: [f64; 5],
    /// decayed drafts and seconds spent on them
    drafts: f64,
    draft_s: f64,
}

impl Pace {
    const KEEP: f64 = 0.97;
    /// A position's own record counts against this many samples of its predecessor's rate.
    const PRIOR: f64 = 4.0;

    fn note(&mut self, n: usize, right: usize, draft_s: f64, verify_s: f64) {
        for v in self.reached.iter_mut().chain(&mut self.right).chain(&mut self.fit) { *v *= Self::KEEP; }
        self.drafts = self.drafts * Self::KEEP + n as f64;
        self.draft_s = self.draft_s * Self::KEEP + draft_s;
        for j in 0..n.min(right + 1) {
            self.reached[j] += 1.0;
            self.right[j] += (j < right) as u32 as f64;
        }
        let m = (n + 1) as f64;
        for (s, v) in self.fit.iter_mut().zip([1.0, m, m * m, verify_s, m * verify_s]) { *s += v; }
    }

    /// `(fixed, per row)` seconds of a verify.
    fn verify_line(&self) -> (f64, f64) {
        let [w, m, mm, t, mt] = self.fit;
        let (mean_m, mean_t) = (m / w, t / w);
        let var = mm / w - mean_m * mean_m;
        // samples of one width only say nothing about the slope: assume a small one
        let b = if var > 0.05 { ((mt / w - mean_m * mean_t) / var).max(0.0) } else { 0.03 * mean_t };
        ((mean_t - b * mean_m).max(0.0), b)
    }

    /// The length in `1..=most` with the most expected tokens per second.
    fn depth(&self, most: usize) -> usize {
        if self.fit[0] == 0.0 { return most.min(3); }
        let (fixed, row) = self.verify_line();
        let draft = self.draft_s / self.drafts;
        let (mut p, mut all, mut tokens) = (0.8, 1.0, 1.0);
        let (mut best, mut best_rate) = (1, 0.0);
        for k in 1..=most.min(16) {
            p = (self.right[k - 1] + Self::PRIOR * p) / (self.reached[k - 1] + Self::PRIOR);
            all *= p;
            tokens += all;
            let rate = tokens / (k as f64 * draft + fixed + (k + 1) as f64 * row);
            if rate > best_rate { (best, best_rate) = (k, rate); }
        }
        best
    }
}

#[cfg(test)]
mod pace_tests {
    use super::Pace;

    /// A verify that hardly grows with its rows is worth a long chain when drafts are right,
    /// and a short one when they are not.
    #[test]
    fn chain_length_follows_the_acceptance_rate() {
        let run = |right: usize| {
            let mut p = Pace::default();
            for i in 0..60 {
                let n = if i % 2 == 0 { 3 } else { 5 };
                p.note(n, right.min(n), 0.0025 * n as f64, 0.068 + 0.002 * (n + 1) as f64);
            }
            p.depth(7)
        };
        assert_eq!(run(7), 7);
        assert_eq!(run(0), 1);
        assert!(run(1) <= 2);
    }

    /// When every row costs a full step, a half-right chain is kept to one draft.
    #[test]
    fn costly_rows_shorten_the_chain() {
        let mut p = Pace::default();
        for i in 0..60 {
            let n = 1 + i % 3;
            p.note(n, if i % 2 == 0 { n } else { 0 }, 0.0025 * n as f64, 0.030 * (n + 1) as f64);
        }
        assert_eq!(p.depth(7), 1);
    }

    #[test]
    fn the_verify_line_is_recovered_and_the_first_choice_needs_no_sample() {
        let mut p = Pace::default();
        assert_eq!((p.depth(7), p.depth(2)), (3, 2));
        for n in [1usize, 3, 7, 5] { p.note(n, 1, 0.001, 0.05 + 0.004 * (n + 1) as f64); }
        let (a, b) = p.verify_line();
        assert!((a - 0.05).abs() < 1e-6 && (b - 0.004).abs() < 1e-6, "{a} {b}");
    }
}

/// Rows the draft pass takes along with the token it drafts from; a longer backlog (a prompt) is
/// brought in by [`CudaSsm::mtp_sync`] first.
const CATCH_UP: usize = 32;

impl Mtp {
    /// The block `blk.{n_layers}.*` when the file carries it (`nextn_predict_layers >= 1`).
    pub(super) fn load(gpu: &CudaGpu, g: &mut Gguf, n_layers: usize, context: usize, d: usize, chunk: usize,
                       n_kv: usize, hd: usize, kv_elem: usize) -> Result<Option<Mtp>> {
        let p = |s: &str| format!("blk.{n_layers}.{s}");
        if !g.tensors.contains_key(&p("nextn.eh_proj.weight")) {
            return Ok(None);
        }
        let f32buf = |g: &mut Gguf, n: &str| -> Result<CuBuf> { gpu.upload_bytes(&f32_bytes(&read_f32_tensor(g, n)?)) };
        let kvb = context * n_kv * hd * kv_elem;
        let hist = gpu.alloc_bytes((context + 1) * d * 4)?;
        gpu.zero_bytes(&hist, 0, (context + 1) * d * 4)?;
        Ok(Some(Mtp {
            attn_norm: f32buf(g, &p("attn_norm.weight"))?,
            post_norm: f32buf(g, &p("post_attention_norm.weight"))?,
            q_norm: f32buf(g, &p("attn_q_norm.weight"))?,
            k_norm: f32buf(g, &p("attn_k_norm.weight"))?,
            wqkv: Lin::load(gpu, g, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")])?,
            wo: Lin::load(gpu, g, &[p("attn_output.weight")])?,
            gate_up: Lin::load(gpu, g, &[p("ffn_gate.weight"), p("ffn_up.weight")])?,
            down: Lin::load(gpu, g, &[p("ffn_down.weight")])?,
            eh: Lin::load(gpu, g, &[p("nextn.eh_proj.weight")])?,
            enorm: f32buf(g, &p("nextn.enorm.weight"))?,
            hnorm: f32buf(g, &p("nextn.hnorm.weight"))?,
            head_norm: f32buf(g, &p("nextn.shared_head_norm.weight"))?,
            kc: gpu.alloc_bytes(kvb)?,
            vc: gpu.alloc_bytes(kvb)?,
            hist,
            en: gpu.alloc_bytes(chunk * d * 4)?,
            hn: gpu.alloc_bytes(chunk * d * 4)?,
            cat: gpu.alloc_bytes(chunk * 2 * d * 4)?,
            synced: std::cell::Cell::new(0),
            toks: RefCell::new(vec![0; context]),
            ok: std::cell::Cell::new(true),
            stats: RefCell::new(MtpStats::default()),
            depth: std::cell::Cell::new(mtp_depth()),
            pace: RefCell::new(Pace::default()),
        }))
    }
}

impl CudaSsm {
    /// The file's NextN block: `OJAS_MTP=1` insists on it, `0` leaves it out. Otherwise, where it
    /// is on by default, a single-sequence decoder takes it if the card has the room.
    pub(super) fn load_mtp(&self, g: &mut Gguf, n_layers: usize) -> Result<Option<Mtp>> {
        let asked = std::env::var("OJAS_MTP").ok().map(|v| v != "0");
        if !asked.unwrap_or(MTP_DEFAULT && self.opts.slots == 1 && self.opts.gemm != GemmMode::Exact) { return Ok(None); }
        let o = &self.opts;
        let block = Mtp::load(&self.gpu, g, n_layers, o.context, self.d, o.chunk, self.n_kv, self.hd, self.kv_elem())
            .and_then(|b| { if b.is_some() { self.ensure_snaps()?; } self.gpu.sync()?; Ok(b) });
        if asked == Some(true) { return block; }
        let why = match block {
            Ok(None) => return Ok(None),
            Ok(Some(b)) => match self.gpu.mem_info() {
                Ok((free, _)) if free >= MTP_LEAVE_FREE => return Ok(Some(b)),
                Ok((free, _)) => format!("{} MiB would stay free", free >> 20),
                Err(e) => format!("{e:#}"),
            },
            Err(e) => format!("{e:#}"),
        };
        *self.snap.borrow_mut() = None;
        tracing::info!(target: "cuda:qwen35", "no draft block: {why} (OJAS_MTP=1 loads it regardless)");
        Ok(None)
    }

    pub fn mtp_stats(&self) -> MtpStats { self.mtp.as_ref().map(|m| *m.stats.borrow()).unwrap_or_default() }

    /// Record what the trunk just fed: the tokens at `base..` (None = rows without ids) and, from
    /// `st.x`, their pre-norm hidden rows. Call right after the layers ran.
    pub(super) fn mtp_capture(&self, st: &State, base: usize, m: usize, ids: Option<&[u32]>) -> Result<()> {
        let Some(mt) = &self.mtp else { return Ok(()) };
        if base == 0 {
            mt.synced.set(0);
            mt.ok.set(true);
        }
        // rows fed again invalidate the draft keys computed from them
        mt.synced.set(mt.synced.get().min(base));
        match ids {
            Some(ids) => mt.toks.borrow_mut()[base..base + m].copy_from_slice(ids),
            None => mt.ok.set(false),
        }
        let n = (m * self.d) as u32;
        self.k("spec_copy_f32", &[(&mt.hist, ((base + 1) * self.d * 4) as u64), (&st.x, 0)], &[n], [blocks(n as usize, 256).min(4096), 1, 1], [256, 1, 1])
    }

    /// The draft block over `m` rows at positions `base..`: tokens in `st.ids`, previous hiddens
    /// are `hist` rows `base..base + m`. Leaves the block's output in `st.x`; with `head`, the
    /// argmax of its head over the last row lands in `st.amax`.
    fn mtp_block(&self, mt: &Mtp, st: &mut State, m: usize, base: usize, head: bool) -> Result<()> {
        let (d, mu) = (self.d, m as u32);
        let p4: Vec<u32> = (0..m).flat_map(|i| { let p = (base + i) as u32; [p, p, p, 0] }).collect();
        self.gpu.write_bytes(&mut st.mpos, 0, &u32s_bytes(&p4))?;
        self.gpu.write_bytes(&mut st.ctl, 0, &u32s_bytes(&[base as u32, (base + m) as u32, 0, 0]))?;
        let st: &State = st;
        self.embed(st, m)?;
        self.rmsnorm(&st.x, 0, &mt.enorm, &mt.en, 0, m)?;
        self.rmsnorm(&mt.hist, (base * d * 4) as u64, &mt.hnorm, &mt.hn, 0, m)?;
        self.k("spec_cat2", &[(&mt.en, 0), (&mt.hn, 0), (&mt.cat, 0)], &[d as u32, mu], [blocks(m * 2 * d, 256).min(4096), 1, 1], [256, 1, 1])?;
        self.mm(st, &mt.cat, &mt.eh, &st.x, m, false)?;
        // the gated-attention layer
        let qdim = self.n_head * self.hd;
        let kvdim = self.n_kv * self.hd;
        self.rmsnorm(&st.x, 0, &mt.attn_norm, &st.h, 0, m)?;
        self.mm(st, &st.h, &mt.wqkv, &st.comb, m, false)?;
        let (qf, kin, vin) = if m == 1 {
            ((&st.comb, 0u64), (&st.comb, 4 * (2 * qdim) as u64), (&st.comb, 4 * (2 * qdim + kvdim) as u64))
        } else {
            let tot = m * mt.wqkv.n;
            self.k("q35_unpack4", &[(&st.comb, 0), (&st.qfull, 0), (&st.kb, 0), (&st.vb, 0), (&st.vb, 0)],
                   &[(2 * qdim) as u32, kvdim as u32, kvdim as u32, 0, mu], [blocks(tot, 256), 1, 1], [256, 1, 1])?;
            ((&st.qfull, 0), (&st.kb, 0), (&st.vb, 0))
        };
        let [s0, s1, s2, s3] = self.mrope_sections;
        let warps = m * (self.n_head + 2 * self.n_kv);
        self.k(if self.kv_elem() == 2 { "q35_qk_prep_h" } else { "q35_qk_prep" },
               &[qf, kin, vin, (&mt.q_norm, 0), (&mt.k_norm, 0), (&st.mpos, 0),
                 (&st.q, 0), (&mt.kc, 0), (&mt.vc, 0), (&st.ctl, 0)],
               &[self.hd as u32, self.n_head as u32, self.n_kv as u32, self.n_rot as u32, m as u32,
                 s0, s1, s2, s3, 0, self.rope_base.to_bits(), self.eps.to_bits()],
               [blocks(warps, 4), 1, 1], [128, 1, 1])?;
        let seg = Seg { rows: 0..m, slot: 0, base, ctl: (&st.ctl, 0) };
        self.attention(st, &mt.kc, &mt.vc, &seg, false)?;
        self.k("gate_mul_sigmoid", &[(&st.att, 0), qf], &[self.hd as u32, qdim as u32, mu], [blocks(m * qdim, 256), 1, 1], [256, 1, 1])?;
        self.mm(st, &st.att, &mt.wo, &st.x, m, true)?;
        // the dense FFN
        self.rmsnorm(&st.x, 0, &mt.post_norm, &st.h, 0, m)?;
        self.mm(st, &st.h, &mt.gate_up, &st.comb, m, false)?;
        self.k("q35_swiglu_rows", &[(&st.comb, 0), (&st.g, 0)], &[self.ffn as u32, mu], [blocks(m * self.ffn, 256), 1, 1], [256, 1, 1])?;
        self.mm(st, &st.g, &mt.down, &st.x, m, true)?;
        if head {
            self.rmsnorm(&st.x, ((m - 1) * d * 4) as u64, &mt.head_norm, &st.h, 0, 1)?;
            self.head_logits(st)?;
            self.k("argmax", &[(&st.logits, 0), (&st.amax, 0)], &[self.vocab as u32], [1, 1, 1], [1024, 1, 1])?;
        }
        Ok(())
    }

    /// Bring the draft cache up to date for every position below `upto`.
    fn mtp_sync(&self, mt: &Mtp, upto: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut done = 0u64;
        while mt.synced.get() < upto {
            let s = mt.synced.get();
            let m = (upto - s).min(self.opts.chunk);
            {
                let st = &mut *self.st.borrow_mut();
                let ids = mt.toks.borrow()[s..s + m].to_vec();
                self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(&ids))?;
                self.mtp_block(mt, st, m, s, false)?;
            }
            mt.synced.set(s + m);
            done += m as u64;
        }
        if done > 0 {
            self.gpu.sync()?;
            let mut s = mt.stats.borrow_mut();
            s.sync_seconds += t0.elapsed().as_secs_f64();
            s.sync_rows += done;
        }
        Ok(())
    }

    /// The draft block's guesses for the `n` tokens after `cur` (fed at `pos`). The first pass
    /// also takes the rows committed since the last draft, so its keys and hiddens are the
    /// target's; each further guess feeds the block its own output and its own token.
    fn mtp_draft(&self, mt: &Mtp, cur: u32, pos: usize, n: usize) -> Result<Vec<u32>> {
        if pos + 1 - mt.synced.get().min(pos) > CATCH_UP.min(self.opts.chunk) { self.mtp_sync(mt, pos)?; }
        let t0 = std::time::Instant::now();
        mt.toks.borrow_mut()[pos] = cur;
        let first = mt.synced.get().min(pos);
        self.one_pass.set(true);
        let out = self.mtp_chain(mt, first, pos, n);
        self.one_pass.set(false);
        mt.stats.borrow_mut().draft_seconds += t0.elapsed().as_secs_f64();
        out
    }

    /// The draft passes of [`mtp_draft`](Self::mtp_draft): rows `first..=pos`, then one row a guess.
    fn mtp_chain(&self, mt: &Mtp, first: usize, pos: usize, n: usize) -> Result<Vec<u32>> {
        let d = self.d;
        let mut out: Vec<u32> = Vec::with_capacity(n);
        for j in 0..n {
            let st = &mut *self.st.borrow_mut();
            let (ids, base) = match out.last() {
                None => (mt.toks.borrow()[first..=pos].to_vec(), first),
                Some(&t) => (vec![t], pos + j),
            };
            self.gpu.write_bytes(&mut st.ids, 0, &u32s_bytes(&ids))?;
            self.mtp_block(mt, st, ids.len(), base, true)?;
            if j + 1 < n {
                // the block's output stands in for the target's hidden of this position; the
                // verify overwrites it with the real one
                self.k("spec_copy_f32", &[(&mt.hist, ((pos + j + 1) * d * 4) as u64), (&st.x, ((ids.len() - 1) * d * 4) as u64)],
                       &[d as u32], [blocks(d, 256), 1, 1], [256, 1, 1])?;
            }
            let mut b = [0u8; 4];
            self.gpu.read_bytes(&st.amax, 0, &mut b)?;
            out.push(u32::from_le_bytes(b));
        }
        Ok(out)
    }

    pub fn has_mtp_block(&self) -> bool { self.mtp.as_ref().is_some_and(|m| m.ok.get()) }

    /// Drafts per step from here on, at most the verify width less one; 0 = chosen by measurement.
    pub fn set_mtp_depth(&self, n: usize) {
        if let Some(mt) = &self.mtp { mt.depth.set((n > 0).then(|| n.min(max_rows() - 1))); }
    }

    /// One self-speculative step from `cur` at `pos`: draft a chain with the NextN block, verify
    /// `[cur, drafts..]` in one pass, commit the longest right prefix and the target's own token
    /// after it.
    pub fn mtp_step(&self, cur: u32, pos: usize) -> Result<Vec<u32>> {
        let mt = self.mtp.as_ref().context("no NextN block loaded")?;
        ensure!(pos + 2 <= self.opts.context, "mtp_step: position {pos} leaves no room for two rows");
        ensure!((cur as usize) < self.vocab, "mtp_step: token outside the vocabulary");
        self.settle(pos)?;
        let most = (max_rows() - 1).min(self.opts.context - pos - 1).min(self.opts.chunk - 1).max(1);
        let n = mt.depth.get().unwrap_or_else(|| mt.pace.borrow().depth(most)).min(most);
        let caught_up = pos + 1 - mt.synced.get().min(pos) <= CATCH_UP;
        let t0 = std::time::Instant::now();
        let mut rows = vec![cur];
        rows.extend(self.mtp_draft(mt, cur, pos, n)?);
        let t1 = std::time::Instant::now();
        let mut ids = self.verify_ids(&rows, pos)?;
        let (draft_s, verify_s) = ((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
        // the draft pass saw the target's hidden and token of every row up to `pos`
        mt.synced.set(pos + 1);
        let right = rows[1..].iter().zip(&ids).take_while(|(a, b)| a == b).count();
        let mut s = mt.stats.borrow_mut();
        // the first step warms up, and a step that took in a whole prompt says nothing about drafts
        if s.steps > 0 && caught_up { mt.pace.borrow_mut().note(n, right, draft_s, verify_s); }
        s.steps += 1;
        s.accepted += right as u64;
        for j in 0..n.min(right + 1) {
            s.reached[j] += 1;
            s.right[j] += (j < right) as u64;
        }
        ids.truncate(right + 1);
        Ok(ids)
    }
}

impl CudaSsm {
    /// The token fed at `pos` by a plain decode step (its hidden is stored by the recorded graph).
    pub(super) fn mtp_note_token(&self, pos: usize, token: u32) {
        if let Some(mt) = &self.mtp {
            if pos == 0 { mt.ok.set(true); }
            mt.synced.set(mt.synced.get().min(pos));
            mt.toks.borrow_mut()[pos] = token;
        }
    }
}

impl CudaSsm {
    /// Print the per-kernel GPU time since the last report (`OJAS_CUDA_PROFILE=1`).
    pub fn profile_report(&self, what: &str) { self.profile.report(&self.gpu, what); }
}
