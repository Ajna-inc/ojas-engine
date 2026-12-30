//! The mixers of [`super`] for the many rows of a prompt (`kernels::qwen4_prompt`): products on the
//! tensor cores with activations of sixteen bits, and the delta rule sixteen tokens at a time (`kernels::gdn`).
//!
//! A row gets the same bits in a chunk of any size and at any place in it; the delta net's chunks begin at
//! multiples of sixteen rows of a sequence for that. They are not the bits of the few rows of a step.
use super::*;
use crate::kernels::gdn::COEF;
use crate::qwen35::blocks;

/// The families whose kernels these launch.
pub const FAMILIES: &[&str] = &["qwen4_prompt", "qwen4_exact", "qwen4", "pq", "gdn"];

/// Whether the many-row kernels of `part` are replaced by the step kernels' arithmetic (`OJAS_Q4_EXACT_PARTS`: a list, `,` or `+`, of
/// `gdn`, `prod`, `idx`, `hc`, `ple`, `all` (the step kernels themselves, slow: for finding which kernels part from the sixteen-row
/// bits) or `exact`: the many-row kernels made to sum as the steps do, `gdn`, `prod`, `idxx`, `plex`, `hcx`, and the attention's
/// narrow kernels. Its prompt reads equal one token at a time bit for bit).
pub fn exact_part(part: &str) -> bool {
    // unset: the exact mode (`none` or `off`: the faster many-row kernels whose bits part from a step's)
    std::env::var("OJAS_Q4_EXACT_PARTS").or_else(|_| Ok::<_, ()>("exact".to_string())).is_ok_and(|v| {
        let all = v.split([',', '+']).any(|p| p == "all");
        v.split([',', '+']).any(|p| p == part || (p == "exact" && matches!(part, "gdn" | "prod" | "idxx" | "plex" | "hcx")) || (all && !matches!(part, "idxx" | "plex" | "hcx")))
    })
}

/// Whether attention reads in blocks of 128 cells (`q4a_attn_w`), or of 32 (`OJAS_Q4_ATTN_W=0` or the exact mode: the step kernels').
pub fn attn_wide() -> bool {
    !std::env::var("OJAS_Q4_ATTN_W").is_ok_and(|v| v == "0") && !exact_part("hcx") && !std::env::var("OJAS_Q4_EXACT_PARTS").is_ok_and(|v| v.split([',', '+']).any(|p| p == "all"))
}

/// `flags` of [`HcMix::read_many`]: what is made of the row for the block.
pub const ACT16: u32 = 2;
pub const F32: u32 = 4;

/// What reads of up to `rows` rows work in.
pub struct HcRoom {
    rows: usize,
    inv: CuBuf,
    /// the normed streams in 16 bits, and their scales
    x: CuBuf,
    xl: CuBuf,
    xm: CuBuf,
    /// the down product's sums, a part a stream
    part: CuBuf,
    low: CuBuf,
    lowl: CuBuf,
    lowm: CuBuf,
}

impl HcRoom {
    pub fn alloc(gpu: &CudaGpu, rows: usize) -> Result<HcRoom> {
        let k = HC_STREAMS * HC_D;
        Ok(HcRoom { rows, inv: gpu.alloc_bytes(4 * rows * HC_STREAMS)?, x: gpu.alloc_bytes(rows * k)?, xl: gpu.alloc_bytes(rows * k)?, xm: gpu.alloc_bytes(rows * k / 4)?,
                    part: gpu.alloc_bytes(4 * rows * HC_RANK * HC_STREAMS)?, low: gpu.alloc_bytes(rows * HC_RANK)?, lowl: gpu.alloc_bytes(rows * HC_RANK)?, lowm: gpu.alloc_bytes(rows * HC_RANK / 4)? })
    }

    pub fn bytes(&self) -> usize { [&self.inv, &self.x, &self.xl, &self.xm, &self.part, &self.low, &self.lowl, &self.lowm].iter().map(|b| b.len()).sum() }
}

/// Bytes of the streams of a row.
pub const HC_ROW: usize = 4 * HC_STREAMS * HC_D;

impl HcMix {
    /// [`HcMix::read`] of `m` rows of a prompt. `res`: the streams ([`HC_ROW`]), updated in place. `out` is
    /// made in the forms `flags` names: `act` in 16 bits, `mixed` as f32.
    #[allow(clippy::too_many_arguments)]
    pub fn read_many(&self, s: &HcRoom, res: (&CuBuf, u64), prev: Option<((&CuBuf, u64), (&CuBuf, u64))>, inject: (&CuBuf, u64),
                     act: &PqAct, mixed: Option<(&CuBuf, u64)>, flags: u32, m: usize, launch: &Launch) -> Result<()> {
        ensure!((1..=s.rows).contains(&m), "{m} rows in room for {}", s.rows);
        ensure!(self.injects(), "the output's mixer reads a prompt's last row, by read_last");
        ensure!(m * HC_D <= act.hi.len() && flags & !(ACT16 | F32) == 0 && (flags & F32 != 0) == mixed.is_some(), "the forms {flags} of {m} rows");
        let (mu, d, u) = (m as u32, planes(&self.down), planes(&self.up));
        let (blk, jp) = prev.unwrap_or((res, res));
        launch("q4p_hc_read", &[res, blk, jp, res, (&self.gamma, 0), d[0], d[2], (&s.inv, 0), (&s.x, 0), (&s.xl, 0), (&s.xm, 0), inject],
               &[mu, prev.is_some() as u32 | (self.injects() as u32) << 1, EPS.to_bits()], [blocks(m, 2), 1, 1], [256, 1, 1])?;
        // the first rows of the matrix are the low rank's; the injection's few would be a round of blocks of their own
        launch("pq_gemm64pw_q80", &[(&s.x, 0), (&s.xl, 0), (&s.xm, 0), d[0], d[1], d[2], d[3], (&s.part, 0)],
               &[self.down.k as u32, HC_RANK as u32, mu, HC_RANK as u32, 0], [blocks(m, 64), blocks(HC_RANK, 128), HC_STREAMS as u32], [256, 1, 1])?;
        launch("q4p_hc_low", &[(&s.part, 0), (&s.low, 0), (&s.lowl, 0), (&s.lowm, 0)], &[mu], [blocks(m * HC_RANK / 4, 256), 1, 1], [256, 1, 1])?;
        launch("q4p_hc_up", &[res, (&self.gamma, 0), (&s.inv, 0), (&s.low, 0), (&s.lowl, 0), (&s.lowm, 0), u[0], u[2], mixed.unwrap_or((&s.low, 0)),
                              (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[mu, flags], [blocks(HC_D, 32), blocks(m, 64), 1], [128, 1, 1])
    }
}

/// What [`HcMix::read_last`] works in.
pub struct LastRoom { s: HcScratch, sum: CuBuf, none: CuBuf }

impl LastRoom {
    pub fn alloc(gpu: &CudaGpu) -> Result<LastRoom> {
        Ok(LastRoom { s: HcScratch::alloc(gpu, 1)?, sum: gpu.alloc_bytes(HC_ROW)?, none: gpu.alloc_bytes(4 * HC_STREAMS)? })
    }
}

impl HcMix {
    /// The output's read after a prompt: of the one row whose streams are at `res` (left as they are), by a step's
    /// kernels. `prev`, `mixed` and `act` as for [`HcMix::read`].
    pub fn read_last(&self, s: &LastRoom, res: (&CuBuf, u64), prev: Option<((&CuBuf, u64), (&CuBuf, u64))>, mixed: (&CuBuf, u64), act: Option<&PqAct>, launch: &Launch) -> Result<()> {
        self.read(&s.s, res, prev, (&s.sum, 0), mixed, (&s.none, 0), act, 1, launch)
    }
}

/// `res[m]` as four copies of `emb[m]`.
pub fn hc_init_many(emb: (&CuBuf, u64), res: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
    launch("q4p_hc_init", &[emb, res], &[m as u32], [blocks(m * HC_D / 8, 256), 1, 1], [256, 1, 1])
}

/// What the delta net of up to `rows` rows works in.
pub struct GdnRoom {
    rows: usize,
    y: CuBuf,
    qkv: CuBuf,
    alpha: CuBuf,
    beta: CuBuf,
    coef: CuBuf,
    o: CuBuf,
    mid: CuBuf,
    midl: CuBuf,
    midm: CuBuf,
}

impl GdnRoom {
    pub fn alloc(gpu: &CudaGpu, rows: usize) -> Result<GdnRoom> {
        let f = |n: usize| gpu.alloc_bytes(4 * rows * n);
        Ok(GdnRoom { rows, y: f(GDN_PROJ.next_multiple_of(GDN_S))?, qkv: f(GDN_CH)?, alpha: f(GDN_HV)?, beta: f(GDN_HV)?, coef: gpu.alloc_bytes(4 * rows.div_ceil(16) * GDN_HV * COEF)?,
                     o: f(GDN_Z)?, mid: gpu.alloc_bytes(rows * GDN_Z)?, midl: gpu.alloc_bytes(rows * GDN_Z)?, midm: gpu.alloc_bytes(rows * GDN_Z / 4)? })
    }

    pub fn bytes(&self) -> usize { [&self.y, &self.qkv, &self.alpha, &self.beta, &self.coef, &self.o, &self.mid, &self.midl, &self.midm].iter().map(|b| b.len()).sum() }
}

/// `y = act . w` of sixteen-bit activations in the one tile whose sums do not depend on the number of rows.
fn product(w: &PqGroup, act: [&CuBuf; 3], y: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> { product_at(w, act.map(|b| (b, 0)), y, m, launch) }

fn product_at(w: &PqGroup, act: [(&CuBuf, u64); 3], y: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
    let p = planes(w);
    launch(&format!("pq_gemm128tw_{}", w.fmt.tag()), &[act[0], act[1], act[2], p[0], p[1], p[2], p[3], y],
           &[w.k as u32, w.n as u32, m as u32, w.n as u32, 0], [blocks(m, 128), blocks(w.n, 128), 1], [128, 1, 1])
}

/// [`product_at`] by the step's kernels, sixteen rows at a time: the bits of a step.
fn product_steps(gpu: &CudaGpu, w: &PqGroup, act: [(&CuBuf, u64); 3], y: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
    if m > 16 && !std::env::var("OJAS_Q4_STEP_PRODUCT").is_ok_and(|v| v == "16") {
        return crate::pq::matmul_rows_many(w, act, y, m, w.n, launch);
    }
    product_steps_16(gpu, w, act, y, m, launch)
}

/// [`product_steps`] a launch of up to sixteen rows at a time (the kernels of a step's verify).
pub fn product_steps_16(gpu: &CudaGpu, w: &PqGroup, act: [(&CuBuf, u64); 3], y: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
    let bw = gpu.is_blackwell();
    for q in (0..m).step_by(16) {
        let k = (m - q).min(16);
        let a = [(act[0].0, act[0].1 + (q * w.k) as u64), (act[1].0, act[1].1 + (q * w.k) as u64), (act[2].0, act[2].1 + (q * w.k / 4) as u64)];
        crate::pq::matmul_rows_at(w, a, (y.0, y.1 + (4 * q * w.n) as u64), k, w.n, bw, launch)?;
    }
    Ok(())
}

impl GdnLayer { pub fn products(&self) -> [&PqGroup; 2] { [&self.win, &self.wout] } }
impl QsaLayer { pub fn products(&self) -> [&PqGroup; 2] { [&self.qkv, &self.wo] } }

impl GdnLayer {
    /// The `m` rows of `act` (in 16 bits, as [`HcMix::read_many`] leaves them) of the sequence in `slot`: `out` gets their
    /// `[row][d]` block outputs, the state is the one after them. Rows but a prompt's last are a multiple of 16.
    /// `segs`: four words that hold `[0, m, slot, 0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_many(&self, s: &GdnRoom, st: &GdnState, act: &PqAct, segs: (&CuBuf, u64), out: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
        ensure!((1..=s.rows).contains(&m), "{m} rows in room for {}", s.rows);
        let w = planes(&self.win);
        launch("q4p_gemm", &[(&act.hi, 0), (&act.lo, 0), (&act.meta, 0), w[0], w[2], (&s.y, 0)], &[HC_D as u32, GDN_PROJ as u32, m as u32], [blocks(m, 128), blocks(GDN_PROJ, 256), 1], [256, 1, 1])?;
        let [mu, hk, hv, ch, sf] = [m, GDN_HK, GDN_HV, GDN_CH, GDN_HV * GDN_S * GDN_S].map(|v| v as u32);
        let (y, qkv, al, be, coef, taps, cw) = ((&s.y, 0), (&s.qkv, 0), (&s.alpha, 0), (&s.beta, 0), (&s.coef, 0), (&st.conv, 0), (&self.conv_w, 0));
        launch("q4p_gdn_ab", &[(&s.y, (4 * m * (GDN_CH + GDN_Z)) as u64), al, be, (&self.dt, 0), (&self.a, 0)], &[hv, mu, GDN_S as u32, self.beta_first as u32], [blocks(m * GDN_HV, 256), 1, 1], [256, 1, 1])?;
        launch("q4p_gdn_conv", &[y, qkv, taps, cw, segs], &[ch], [blocks(GDN_CH, 128), blocks(m, 32), 1], [128, 1, 1])?;
        // the taps are those before these rows until here
        launch("q4p_gdn_keep", &[y, taps, segs], &[ch], [blocks(GDN_CH, 128), 1, 1], [128, 1, 1])?;
        launch("gdn_prep", &[qkv, al, be, coef, segs], &[GDN_S as u32, hk, hv, ch, self.eps.to_bits()], [blocks(m.div_ceil(16) * GDN_HV, 4), 1, 1], [128, 1, 1])?;
        launch("gdn_run", &[(&st.ssm, 0), qkv, coef, (&s.o, 0), segs], &[GDN_S as u32, hk, hv, ch, sf], [GDN_S as u32 / 32, hv, 1], [64, 1, 1])?;
        launch("q4p_gdn_out", &[(&s.o, 0), (&self.norm, 0), (&s.y, (4 * m * GDN_CH) as u64), (&s.mid, 0), (&s.midl, 0), (&s.midm, 0)], &[hv, self.eps.to_bits(), mu], [blocks(m * GDN_HV, 8), 1, 1], [256, 1, 1])?;
        product(&self.wout, [&s.mid, &s.midl, &s.midm], out, m, launch)
    }
}

impl GdnLayer {
    /// [`Self::forward_many`] with the step kernel's arithmetic: the projection by the row-count-independent tile, then the rows sixteen at a
    /// time through `gdn_step_q4` (the delta rule row by row, as a step makes it).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_many_exact(&self, gpu: &CudaGpu, s: &GdnRoom, st: &GdnState, act: &PqAct, segs: &mut CuBuf, out: (&CuBuf, u64), m: usize, launch: &Launch) -> Result<()> {
        ensure!((1..=s.rows).contains(&m), "{m} rows in room for {}", s.rows);
        let steps = exact_part("prod");
        if steps { product_steps(gpu, &self.win, [(&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], (&s.y, 0), m, launch)?; }
        else { product_at(&self.win, [(&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], (&s.y, 0), m, launch)?; }
        let (conv, ssm) = ((GDN_TAPS * GDN_CH) as u32, (GDN_HV * GDN_S * GDN_S) as u32);
        let mode = 1 | if self.beta_first { 2 } else { 0 };
        for q in (0..m).step_by(GDN_ROWS) {
            let k = GDN_ROWS.min(m - q);
            gpu.write_bytes(segs, 0, &[0u32, k as u32, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            let bufs = [(&s.y, (4 * q * GDN_PROJ) as u64), (&st.ssm, 0), (&st.conv, 0), (&self.conv_w, 0), (&self.dt, 0), (&self.a, 0), (&self.norm, 0),
                        (&s.mid, (q * GDN_Z) as u64), (&s.midl, (q * GDN_Z) as u64), (&s.midm, (q * GDN_Z / 4) as u64), (&*segs, 0), (&st.cnt, 0)];
            launch("gdn_step_q4", &bufs, &[GDN_HK as u32, GDN_HV as u32, conv, ssm, self.eps.to_bits(), mode], [GDN_HV as u32, 1, 1], [1024, 1, 1])?;
        }
        if steps { product_steps(gpu, &self.wout, [(&s.mid, 0), (&s.midl, 0), (&s.midm, 0)], out, m, launch) }
        else { product(&self.wout, [&s.mid, &s.midl, &s.midm], out, m, launch) }
    }
}

/// `y[m][n] = x[m] . w[n]` for `m` rows of `k` f32 values and `n` rows of bf16 weights, the sums in f32 in the order of `k` (`q4p_xw_bf16`).
pub fn xw_bf16(x: (&CuBuf, u64), w: (&CuBuf, u64), y: (&CuBuf, u64), k: usize, n: usize, m: usize, launch: &Launch) -> Result<()> {
    ensure!(k % 32 == 0 && n % 4 == 0, "a product of {k} by {n}");
    launch("q4p_xw_bf16", &[x, w, y], &[k as u32, n as u32, m as u32], [blocks(m, 64), blocks(n, 64), 1], [256, 1, 1])
}

/// [`xw_bf16`] with the sums of a step's (`q4a_idx`, `q4r_gemv_bf16`): for rows of 2,048 values and `n` a multiple of 64.
pub fn xw_exact(x: (&CuBuf, u64), w: (&CuBuf, u64), y: (&CuBuf, u64), n: usize, m: usize, launch: &Launch) -> Result<()> {
    ensure!(n % 64 == 0, "a product of {n} outputs");
    launch("q4x_xw_bf16", &[x, w, y], &[n as u32, m as u32], [blocks(m, 64), (n / 64) as u32, 1], [256, 1, 1])
}

/// Rows whose projections an attention layer makes together.
const QSA_MANY: usize = 512;

/// Rows an attention layer's cells are chosen and read for in one go (fewer launches; a row's bits do not depend on the others in its group).
pub const QSA_GROUP: usize = 128;

/// What an attention layer's projections of up to [`QSA_MANY`] rows are kept in.
pub struct QsaRoom {
    rows: usize,
    y: CuBuf,
    /// the indexer's projections of the rows `y` has, `[row][640]`
    iy: CuBuf,
    mid: [CuBuf; 3],
}

impl QsaRoom {
    pub fn alloc(gpu: &CudaGpu, rows: usize) -> Result<QsaRoom> {
        let rows = rows.min(QSA_MANY);
        let v = rows * QSA_HQ * QSA_D;
        Ok(QsaRoom { rows, y: gpu.alloc_bytes(4 * rows * QSA_YW)?, iy: gpu.alloc_bytes(4 * rows * QSA_IW)?, mid: [gpu.alloc_bytes(v)?, gpu.alloc_bytes(v)?, gpu.alloc_bytes(v / 4)?] })
    }
}

impl QsaLayer {
    /// The `m` rows of `act` (in 16 bits) and `x` (the same as f32) of a sequence, at the positions from `pos0` on: `out` gets their
    /// `[row][d]` block outputs, the caches their keys and values. The projections are products of many rows; between them the
    /// rows go sixteen at a time through the kernels of [`QsaLayer::forward`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_many(&self, gpu: &CudaGpu, room: &QsaRoom, sc: &QsaScratch, st: &mut QsaState, act: &PqAct, x: &CuBuf, out: &CuBuf, pos0: usize, m: usize, launch: &Launch) -> Result<()> {
        ensure!(sc.cap == st.cap, "scratch for {} cells, state of {}", sc.cap, st.cap);
        let (cap, eps, mid) = (st.cap as u32, EPS.to_bits(), QSA_HQ * QSA_D);
        // blocks of 128 cells a row (`q4a_attn_w`), or of 32 (`OJAS_Q4_ATTN_W=0`, the sixteen-row kernels)
        let wide = attn_wide();
        for r in (0..m).step_by(room.rows) {
            let n = room.rows.min(m - r);
            let steps = exact_part("prod");
            let aq = [(&act.hi, (r * HC_D) as u64), (&act.lo, (r * HC_D) as u64), (&act.meta, (r * HC_D / 4) as u64)];
            if steps { product_steps(gpu, &self.qkv, aq, (&room.y, 0), n, launch)?; } else { product_at(&self.qkv, aq, (&room.y, 0), n, launch)?; }
            // the indexer's projections of all the rows together: f32 sums, as the sixteen-row kernel makes them but for their order
            let idx_step = exact_part("idx") && !exact_part("idxx");
            if exact_part("idxx") { xw_exact((x, (4 * r * HC_D) as u64), (&self.idx, 0), (&room.iy, 0), QSA_IW, n, launch)?; }
            else if !idx_step { xw_bf16((x, (4 * r * HC_D) as u64), (&self.idx, 0), (&room.iy, 0), HC_D, QSA_IW, n, launch)?; }
            let group = if wide { sc.rows } else { sc.rows.min(crate::qwen4::QSA_ROWS) };
            for q in (0..n).step_by(group) {
                let k = group.min(n - q);
                let (k32, y) = (k as u32, (&room.y, (4 * q * QSA_YW) as u64));
                let (iy, mids) = ((&room.iy, (4 * q * QSA_IW) as u64), [(&room.mid[0], (q * mid) as u64), (&room.mid[1], (q * mid) as u64), (&room.mid[2], (q * mid / 4) as u64)]);
                if idx_step { launch("q4a_idx", &[(x, (4 * (r + q) * HC_D) as u64), (&self.idx, 0), (&room.iy, (4 * q * QSA_IW) as u64)], &[k32], [(QSA_IW / 4) as u32, 1, 1], [128, 1, 1])?; }
                if wide { self.look_many(gpu, sc, st, pos0 + r + q, y, iy, mids, k, launch)?; }
                else {
                    st.feed(gpu, pos0 + r + q, k)?;
                    self.look(sc, st, y, iy, mids, (cap, eps, k32), wide, launch)?;
                }
            }
            if steps { product_steps(gpu, &self.wo, [(&room.mid[0], 0), (&room.mid[1], 0), (&room.mid[2], 0)], (out, (4 * r * HC_D) as u64), n, launch)?; }
            else { product(&self.wo, [&room.mid[0], &room.mid[1], &room.mid[2]], (out, (4 * r * HC_D) as u64), n, launch)?; }
        }
        Ok(())
    }
}
