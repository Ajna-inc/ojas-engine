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
//! row, the row's own plus one, slot, and its number within the run. The launches depend on the
//! number of rows alone, not on whose they are.

/// Words of a row's line in the table.
pub const LINE: usize = 16;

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
extern "C" __global__ void __launch_bounds__(1024) gdn_step_slots(const float* src, float* state, float* cstate, const float* cw, const float* dt,
    const float* a, const float* nw, signed char* hi, signed char* lo, float2* meta, const unsigned* tab, unsigned* cnt, float* kept,
    int Hk, int Hv, int conv_slot, int ssm_slot, float eps) {
    const long long r = blockIdx.y, nz = Hv * 128, rs = (2 * Hk + Hv) * 128 + nz + 2 * Hv;
    const unsigned* line = tab + r * SLOT_LINE;
    if (line[11]) return;       // the run's first row takes them all
    gdn_step_body(line[3] != 0u, src + r * rs, state, cstate, cw, dt, a, nw, hi + r * nz, lo + r * nz, meta + r * (nz / 32),
                  line, cnt + r * Hk, kept + (long long)line[2] * Hv * GS_KEPT, Hk, Hv, conv_slot, ssm_slot, eps);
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

pub const NAMES: &[&str] = &["gdn_step_slots", "q35_attn_slots_h"];
