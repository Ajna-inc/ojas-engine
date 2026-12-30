//! The state-carrying kernels of a step whose rows belong to different sequences: the bodies of
//! `kernels::step`, run for one sequence's rows at a time, each at the state its line of a table
//! names. What a row gets is what a step of its sequence alone gives, to the bit.
//!
//! | entry | stands for | grid, block |
//! |---|---|---|
//! | `gdn_step_slots`  | `gdn_step` and `gdn_step_keep`, a run of rows a sequence | `[heads, rows]`, 1024 |
//! | `q35_attn_slots_h` | `q35_attn_step_h`, each row's keys split by their own number | `[rows, kv heads, splits]`, 32 * group |
//!
//! A row's line has [`LINE`] words. The first eight are its run's: cache rows from and to, slot, the
//! kept rows that count, those of the last run in its place at word 4 as `gdn_step_keep` has them,
//! and whether the rows are kept at all at word 3. The others are the row's: the run's first cache
//! row, the row's own plus one, slot, and its number within the run. A run's rows are kept in a pool of
//! all slots: word 7 has the place of the keys and errors it reads, 12 of those it writes, 13 and 14 the
//! same for the taps, and 15 how many rows of the slot's last run count. The launches depend on the
//! number of rows alone, not on whose they are.

/// Words of a row's line in the table.
pub const LINE: usize = 16;
/// Floats of a kept row's line of updates, and of its line of inputs.
pub const KEY: usize = 260;
pub const TAP: usize = 384;

/// The bodies, with what they need of other families.
pub fn shared() -> String {
    let part = |from: &str, to: &str| {
        let body = super::step::BODY;
        let at = body.find(from).unwrap_or_else(|| panic!("no '{from}'"));
        &body[at..at + body[at..].find(to).unwrap_or_else(|| panic!("no '{to}'"))]
    };
    [
        &super::step::shared()[..],
        part("#define GS_ROWS 16", "extern \"C\" __global__ void __launch_bounds__(1024) gdn_step("),
        part("// A head vector's values", "// RMSNorm of a row of d values"),
        part("// Causal attention, online softmax", "extern \"C\" __global__ void __launch_bounds__(768) q35_attn_step_h("),
    ].join("\n")
}

pub const BODY: &str = r#"
#define SLOT_LINE 16
#define SLOT_KEY 260
extern "C" __global__ void __launch_bounds__(1024) gdn_step_slots(const float* src, float* state, float* cstate, const float* cw, const float* dt,
    const float* a, const float* nw, signed char* hi, signed char* lo, float2* meta, const unsigned* tab, unsigned* cnt, float* pool,
    int Hk, int Hv, int conv_slot, int ssm_slot, float eps, int size) {
    const long long r = blockIdx.y, nz = Hv * 128, rs = (2 * Hk + Hv) * 128 + nz + 2 * Hv;
    const unsigned* line = tab + r * SLOT_LINE;
    if (line[11]) return;       // the run's first row takes them all
    pool += (long long)blockIdx.x * size;
    const float* k = pool + line[7];
    float* to = pool + line[12];
    const gs_place p = {k, k + 256, pool + line[13], to, to + 256, pool + line[14], SLOT_KEY, SLOT_KEY, (int)line[15], 0, true};
    gdn_step_body(line[3] != 0u, src + r * rs, state, cstate, cw, dt, a, nw, hi + r * nz, lo + r * nz, meta + r * (nz / 32),
                  line, cnt + r * Hk, p, Hk, Hv, conv_slot, ssm_slot, eps, 0);
}
// The state and the taps of a slot after tab[2] of its kept rows, tab[3] of them of its last run: `gdn_step_settle`
// for a pool, tab[0] and tab[1] being the places of the two kinds of lines.
extern "C" __global__ void __launch_bounds__(1024) gdn_slots_settle(float* state, float* cstate, const float* pool, const unsigned* tab, int Hk, int Hv, int size) {
    constexpr int S = 128;
    const int P = (int)tab[2], h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n_ch = (2 * Hk + Hv) * S;
    pool += (long long)h * size;
    const float *keys = pool + tab[0], *kx = pool + tab[1] + tab[3] * 3 * S;
    if (tid < 3 * S && (tid >= 2 * S || h < Hk)) {
        const int c = ((tid / S) * Hk + h) * S + tid % S;
        #pragma unroll
        for (int j = 0; j < 3; j++) cstate[j * n_ch + c] = kx[j * 3 * S + tid];
    }
    if (P == 0) return;
    float* sb = state + (long long)(h * S + warp * 4) * S;
    float ls[4][4];
    #pragma unroll
    for (int c = 0; c < 4; c++)
        #pragma unroll
        for (int j = 0; j < 4; j++) ls[c][j] = sb[c * S + j * 32 + lane];
    #pragma unroll 1
    for (int t = 0; t < P; t++) {
        const float* row = keys + t * SLOT_KEY;
        float k[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) k[j] = row[j * 32 + lane];
        gs_decay(ls, row[256]);
        gs_learn(ls, k, *(const float4*)(row + S + warp * 4));
    }
    #pragma unroll
    for (int c = 0; c < 4; c++)
        #pragma unroll
        for (int j = 0; j < 4; j++) sb[c * S + j * 32 + lane] = ls[c][j];
}
// `kv_slot`: values of a slot's keys. The partial results of a row's splits lie together, row after row.
extern "C" __global__ void __launch_bounds__(768) q35_attn_slots_h(const float* src, const float* qw, const float* kw, const float2* rot,
    __half* kc, __half* vc, float* po, float* pml, const unsigned* tab, unsigned* cnt, signed char* hi, signed char* lo, float2* meta,
    unsigned nh, unsigned nkv, unsigned kv_slot, unsigned chunk, float eps, float scale) {
    const unsigned long long r = blockIdx.x, qdim = nh * 256u, rs = 2u * (nh + nkv) * 256u;
    const unsigned* line = tab + r * SLOT_LINE + 8;
    const unsigned long long kv = (unsigned long long)line[2] * kv_slot;
    // the rows of the run up to this one, whose keys it sees
    const unsigned j = line[3];
    const unsigned long long r0 = r - j;
    q35_attn_step_body(true, j, src + r0 * rs, qw, kw, rot + 32u * r0, kc + kv, vc + kv, po + r * gridDim.z * qdim, pml + r * gridDim.z * nh * 2u,
                       line, cnt + r * nkv, hi + r0 * qdim, lo + r0 * qdim, meta + r0 * (qdim / 32u), nh, nkv, j + 1u, chunk, 0u, eps, scale);
}
"#;

pub const NAMES: &[&str] = &["gdn_step_slots", "gdn_slots_settle", "q35_attn_slots_h"];
