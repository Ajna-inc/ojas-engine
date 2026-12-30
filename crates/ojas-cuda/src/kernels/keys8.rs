//! Attention over keys and values of eight bits: the kernels of `step`, `slots` and `qwen35` with
//! other loads and stores. A cache row has one signed byte a value and then one f16 for every 64 of them,
//! what a code of 1 stands for: the largest of the 64 over 127. [`row_bytes`] is its length, a multiple of 16.
//!
//! | entry | stands for |
//! |---|---|
//! | `q35_qk_prep_k8` | `q35_qk_prep_h` |
//! | `q35_attn_pack_k8` | `q35_attn_pack_256`, whose products stay those of f16: a tile is made f16 as it is loaded |
//! | `q35_attn_step_k8` | `q35_attn_step_h` |
//! | `q35_attn_slots_k8` | `q35_attn_slots_h`, `kv_slot` in bytes |
//! | `dflash_heads_k8`, `dflash_qkv_k8`, both with `_slots` too | the draft model's, whose caches are written |
//! | `q35_attn_128_w8_k8`, `dflash_attn_slots_k8` | the draft model's attention, over a word of four codes a lane |
//!
//! The NVFP4 attention steps have no eight-bit form since their kernel became the tensor-core `nv_attn_body`; a model
//! with 4-bit weights refuses `OJAS_KV=int8` at load.
//!
//! Buffers, constants and launches are those of the originals.

use super::{dflash, nv4, qwen35, slots, step};

pub const NAMES: &[&str] = &["q35_qk_prep_k8", "q35_attn_pack_k8", "q35_attn_step_k8", "q35_attn_slots_k8",
    "dflash_heads_k8", "dflash_heads_slots_k8", "dflash_qkv_k8", "dflash_qkv_slots_k8", "dflash_attn_slots_k8", "q35_attn_128_w8_k8"];

/// Bytes of a cache row of `kvdim` values.
pub const fn row_bytes(kvdim: usize) -> usize { (kvdim + kvdim / 32).next_multiple_of(16) }

fn part<'a>(s: &'a str, from: &str, to: &str) -> &'a str {
    let at = s.find(from).unwrap_or_else(|| panic!("no '{from}'"));
    if to.is_empty() { return &s[at..]; }
    &s[at..at + s[at..].find(to).unwrap_or_else(|| panic!("no '{to}'"))]
}

/// `s` with every text replaced that is there as many times as it says.
fn with(s: &str, changes: &[(usize, &str, &str)]) -> String {
    changes.iter().fold(s.to_string(), |s, (n, from, to)| { assert_eq!(s.matches(from).count(), *n, "{from}"); s.replace(from, to) })
}

/// The few-row attention of a source that has `step` and `slots` in it.
fn few(s: &str, own: [&str; 3], names: [&str; 3]) -> String {
    let s = format!("{}\n{}", part(s, "// Causal attention, online softmax", "#define SLOT_LINE 16"), part(s, "// `kv_slot`: values of a slot's keys", ""));
    // a body of its own for either way to store what comes out
    let s = own.iter().zip(names).fold(s, |s, (from, to)| s.replace(&format!("{from}("), &format!("{to}(")));
    let sums = part(&s, "                unsigned w[8][4];\n                float v[8];", "                #pragma unroll\n                for (int x = 4; x > 0; x >>= 1)").to_string();
    let adds = part(&s, "                unsigned w[8][4];\n                #pragma unroll", "            }\n        }\n        const unsigned long long pi =").to_string();
    with(&s, &[
        (1, &sums, SUMS), (1, &adds, ADDS),
        (3, "__half* kc, __half* vc,", "signed char* kc, signed char* vc,"),
        (1, "unsigned* ck = (unsigned*)kc + kv_off / 2u + lane;", "const unsigned* ck = (const unsigned*)(kc + kv_off) + lane;\n    const unsigned row8 = k8_row(kvdim);\n    const long long scales = (long long)kvdim - kv_off + kvh * (HD / 32) - 4 * (long long)lane;"),
        (1, "unsigned* cv = (unsigned*)vc + kv_off / 2u + lane;", "const unsigned* cv = (const unsigned*)(vc + kv_off) + lane;"),
        (1, "(base + m) * pitch;", "(base + m) * row8;"),
        (1, "const __half2 a = __floats2half2_rn(k[2 * i], k[2 * i + 1]), b = __floats2half2_rn(f.x, f.y);", "k8_put(kc + to, kvdim, kv_off, i, k[2 * i], k[2 * i + 1]);"),
        (1, "ck[to + 32 * i] = *(const unsigned*)&a; cv[to + 32 * i] = *(const unsigned*)&b;", "k8_put(vc + to, kvdim, kv_off, i, f.x, f.y);"),
        (1, "q35_norm_rope(q, qw, lane, rot + 32u * r, eps);", "q35_norm_rope(q, qw, lane, rot + 32u * r, eps);\n        k8_turn(q, lane);"),
        (1, "for (int i = 0; i < 4; i++) ((float2*)(po + pi * HD))[lane + 32 * i] = make_float2(acc[2 * i], acc[2 * i + 1]);",
            "for (int j = 0; j < 2; j++) ((float4*)(po + pi * HD))[lane + 32 * j] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);"),
    ])
}

/// The draft model's kernels that write its caches or read them.
fn draft() -> String {
    let store = |s: &str, names: &[&str]| names.iter().fold(s.replace("__half*", "signed char*"), |s, n| s.replace(&format!("{n}("), &format!("{n}_k8(")));
    let heads = with(part(dflash::BODY, "#define DF_ROPE 1", "// Attention of one head of one row of a block"), &[
        (1, "const size_t at = row * heads * hd + h * hd;", "const size_t at = row * heads * hd + h * hd;\n    float o[8];"),
        (1, "{ cache[at + j] = __float2half_rn(a); cache[at + j + half] = __float2half_rn(b); }", "{ o[j >> 5] = a; o[(j + half) >> 5] = b; }"),
        (1, "        else { dst[at + j] = a; dst[at + j + half] = b; }\n    }", "        else { dst[at + j] = a; dst[at + j + half] = b; }\n    }\n    if (flags & DF_CACHE) k8_lanes(cache + row * k8_row(heads * hd), heads * hd, h * hd, hd, lane, o);"),
    ]);
    let qkv = with(part(dflash::BODY, "// The three launches of dflash_heads", "// Two taps over the rows of a block, the kernel"), &[
        (1, "const size_t at = isq ? row * heads * hd + h * hd : row * kv * hd + (h - heads - (isv ? kv : 0u)) * hd;", "const size_t at = row * heads * hd + h * hd;\n    float o[8];"),
        (1, "else { __half* o = isv ? vc : kc; o[at + j] = __float2half_rn(a); o[at + j + half] = __float2half_rn(b); }\n    }",
            "else { o[j >> 5] = a; o[(j + half) >> 5] = b; }\n    }\n    if (!isq) k8_lanes((isv ? vc : kc) + row * k8_row(kv * hd), kv * hd, (h - heads - (isv ? kv : 0u)) * hd, hd, lane, o);"),
    ]);
    // a lane has four neighbours here, not every 32nd value
    let slots = with(part(dflash::BODY, "// Attention of one head of one row of a block", "// The rows a layer leaves of a step"), &[
        (1, "const size_t from = ((size_t)line[2] * slot_rows + line[3]) * kvdim + (h / group) * 128u + lane;", "const size_t from = ((size_t)line[2] * slot_rows + line[3]) * k8_row(kvdim);\n    const unsigned col = (h / group) * 128u + 4u * lane;"),
        (1, "* 128u + lane;\n    float qv[4]", "* 128u + 4u * lane;\n    float qv[4]"),
        (1, "qv[i] = qp[32 * i];", "qv[i] = qp[i];"),
        (1, "const __half *k = kc + from + (size_t)t * kvdim, *v = vc + from + (size_t)t * kvdim;", "float k[4], v[4];\n        k8_four(kc + from + (size_t)t * k8_row(kvdim), kvdim, col, k);\n        k8_four(vc + from + (size_t)t * k8_row(kvdim), kvdim, col, v);"),
        (1, "__half2float(k[32 * i])", "k[i]"),
        (1, "__half2float(v[32 * i])", "v[i]"),
        (1, "part[warp][lane + 32 * i] = acc[i];", "part[warp][4 * lane + i] = acc[i];"),
    ]);
    let warp = with(part(qwen35::BODY, "// Attention of a few rows over a long f16 cache.", "#define QA_WARP(HD, NP)"), &[
        (1, "q35_attn_warp(", "q35_attn_warp8("),
        (1, "float kv[8];", "float kv[4];"),
        (1, "q35_half8(kc + (unsigned long long)t * kvdim + (at & ~7u), kv);", "k8_four(kc + (unsigned long long)t * k8_row(kvdim), kvdim, at, kv);"),
        (1, "DPL == 8 ? kv[i] : kv[(at & 7u) + i]", "kv[i]"),
        (1, "float vv[8];", "float vv[4];"),
        (1, "q35_half8(vc + (unsigned long long)min(t0 + kk, khi - 1u) * kvdim + (at & ~7u), vv);", "k8_four(vc + (unsigned long long)min(t0 + kk, khi - 1u) * k8_row(kvdim), kvdim, at, vv);"),
        (1, "DPL == 8 ? vv[i] : vv[(at & 7u) + i]", "vv[i]"),
    ]).replace("__half*", "signed char*");
    let sums = part(qwen35::BODY, "// Fold 32 per-lane partials", "\n}\n").to_string() + "\n}\n";
    [DRAFT, &store(&heads, &["dflash_heads", "dflash_heads_slots"]), &store(&qkv, &["dflash_qkv", "dflash_qkv_slots"]), &store(&slots, &["dflash_attn_slots"]), &sums, &warp, WARP].join("\n")
}

pub fn body() -> String {
    let mine = format!("{}\n{}", step::BODY, slots::BODY);
    let four = nv4::step_body();
    let prep = part(qwen35::BODY, "// Gated-attention prologue", "extern \"C\" __global__ void q35_qk_prep(");
    let prep = with(prep, &[
        (1, "q35_qk_prep_core(", "q35_qk_prep8(" ),
        (1, "template <class KVT>\n", ""),
        (1, "KVT* kc, KVT* vc,", "signed char* kc, signed char* vc,"),
        (1, "(base + m) * kvdim;", "(base + m) * k8_row(kvdim);"),
        (1, "for (unsigned i = lane; i < hd; i += 32u) q35_st(vc + crow + h * hd + i, src[i]);", "k8_head(vc + crow, kvdim, h * hd, hd, lane, src);"),
        (1, "KVT* dst = kc + crow + (s - nh) * hd;", "k8_head(kc + crow, kvdim, (s - nh) * hd, hd, lane, v);"),
        (1, "for (unsigned i = lane; i < hd; i += 32u) q35_st(dst + i, v[i]);", ""),
    ]);
    let copy = part(qwen35::BODY, "            #pragma unroll\n            for (int e = tid; e < 32 * 32; e += 128) {\n                const unsigned t = t0", "    };\n    tile(ks, kc, 0);");
    let pack = with(part(qwen35::BODY, "extern \"C\" __global__ void __launch_bounds__(128) q35_attn_pack_256(", "extern \"C\" __global__ void __launch_bounds__(128) q35_attn_64("), &[
        (1, "q35_attn_pack_256(", "q35_attn_pack_k8("),
        (1, "const __half* kc, const __half* vc,", "const signed char* kc, const signed char* vc,"),
        (1, "auto tile = [&](unsigned* sm, const __half* src, unsigned t0) {", "auto tile = [&](unsigned* sm, const signed char* src, unsigned t0) {"),
        (1, copy, TILE),
        (2, "asm volatile(\"cp.async.wait_group 1;\" ::);", ""),
    ]);
    [
        part(&four, "", "#define GS_ROWS 16"), "#define SLOT_LINE 16", part(step::BODY, "// A head vector's values", "// RMSNorm of a row of d values"), CODES,
        &few(&mine, ["q35_attn_step_body", "q35_attn_step_h", "q35_attn_slots_h"], ["q35_attn_step8", "q35_attn_step_k8", "q35_attn_slots_k8"]),
        &prep, PREP,
        part(qwen35::BODY, "#define QM_ROW 132", "extern \"C\" __global__ void __launch_bounds__(64) q35_attn_mma_256("), &pack, &draft(),
    ].join("\n")
}

const CODES: &str = r#"
__device__ __forceinline__ unsigned k8_row(unsigned kvdim) { return (kvdim + kvdim / 32u + 15u) & ~15u; }
// What a code of 1 stands for among 64 values whose largest is `mx`, as the cache has it.
__device__ __forceinline__ __half k8_scale(float mx) { return __float2half_rn(mx * (1.0f / 127.0f)); }
__device__ __forceinline__ int k8_code(float x, float s) {
    return s > 0.0f ? (int)fminf(fmaxf(rintf(x / s), -127.0f), 127.0f) : 0;
}
__device__ __forceinline__ float k8_largest(float x) {
    #pragma unroll
    for (int d = 1; d < 32; d += d) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    return x;
}
// Values 2 (lane + 32 i) and the next of the head at `col` go to a cache row. All lanes of a warp.
__device__ __forceinline__ void k8_put(signed char* row, unsigned kvdim, unsigned col, int i, float x, float y) {
    const unsigned lane = threadIdx.x & 31u;
    const __half h = k8_scale(k8_largest(fmaxf(fabsf(x), fabsf(y))));
    const float s = __half2float(h);
    ((unsigned short*)(row + col))[lane + 32 * i] = (unsigned short)((k8_code(x, s) & 255) | ((k8_code(y, s) & 255) << 8));
    if (lane == 0u) ((__half*)(row + kvdim))[col / 64u + i] = h;
}
// A lane that had values 2 (lane + 32 i) + e, i < 4, gets 4 (lane + 32 j) + e, j < 2: a word of codes each.
__device__ __forceinline__ void k8_turn(float (&q)[8], unsigned lane) {
    float t[8];
    const unsigned from = 2u * (lane & 15u);
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        const int j = n >> 2, e = n & 3;
        const float a = __shfl_sync(0xffffffffu, q[4 * j + (e & 1)], from + (e >> 1)), b = __shfl_sync(0xffffffffu, q[4 * j + 2 + (e & 1)], from + (e >> 1));
        t[n] = lane < 16u ? a : b;
    }
    #pragma unroll
    for (int n = 0; n < 8; n++) q[n] = t[n];
}
// The scales of a lane's two words, of a head's four.
__device__ __forceinline__ float2 k8_per(uint2 u, unsigned lane) {
    const unsigned at = lane & 16u, w = ((u.x >> at) & 0xffffu) | ((u.y >> at) << 16);
    return __half22float2(*(const __half2*)&w);
}
// The two codes in the low half of `w`. With a sign bit turned over, a code is the low byte of an f16 between
// 1024 and 2048, whose steps are 1: no conversion of integers, which a card does few of at a time.
__device__ __forceinline__ __half2 k8_pair(unsigned w) {
    const unsigned u = (((w & 0xffu) | ((w & 0xff00u) << 8)) ^ 0x00800080u) | 0x64006400u;
    return __hsub2(*(const __half2*)&u, __half2half2(__float2half_rn(1152.0f)));
}
// The `hd` values from `v` on go to column `col` of a cache row, a lane every 32nd.
__device__ __forceinline__ void k8_head(signed char* row, unsigned kvdim, unsigned col, unsigned hd, unsigned lane, const float* v) {
    for (unsigned at = 0; at < hd; at += 64u) {
        const float x = v[at + lane], y = v[at + 32u + lane];
        const __half h = k8_scale(k8_largest(fmaxf(fabsf(x), fabsf(y))));
        const float s = __half2float(h);
        row[col + at + lane] = (signed char)k8_code(x, s);
        row[col + at + 32u + lane] = (signed char)k8_code(y, s);
        if (lane == 0u) ((__half*)(row + kvdim))[(col + at) / 64u] = h;
    }
}
"#;

// Eight keys' sums with the query, a scale taken into the sum of a word's four products.
const SUMS: &str = r#"                unsigned w[8][2]; uint2 u[8];
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const unsigned* at = (const unsigned*)((const char*)ck + (unsigned long long)min(t0 + k0 + k, end - 1u) * row8);
                    w[k][0] = at[0]; w[k][1] = at[32]; u[k] = *(const uint2*)((const char*)at + scales);
                }
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float2 s = k8_per(u[k], lane);
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const float2 a = __half22float2(k8_pair(w[k][j])), b = __half22float2(k8_pair(w[k][j] >> 16));
                        const float t = fmaf(q[4 * j], a.x, fmaf(q[4 * j + 1], a.y, fmaf(q[4 * j + 2], b.x, q[4 * j + 3] * b.y)));
                        v[k] = j == 0 ? t * s.x : fmaf(t, s.y, v[k]);
                    }
                }
"#;

// Eight values by their probabilities, which take in the scales.
const ADDS: &str = r#"                unsigned w[8][2]; uint2 u[8];
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const unsigned* at = (const unsigned*)((const char*)cv + (unsigned long long)min(t0 + k0 + k, end - 1u) * row8);
                    w[k][0] = at[0]; w[k][1] = at[32]; u[k] = *(const uint2*)((const char*)at + scales);
                }
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float p = __shfl_sync(0xffffffffu, pr, k0 + k);
                    const float2 s = k8_per(u[k], lane);
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const float2 a = __half22float2(k8_pair(w[k][j])), b = __half22float2(k8_pair(w[k][j] >> 16));
                        const float ps = p * (j == 0 ? s.x : s.y);
                        acc[4 * j] = fmaf(ps, a.x, acc[4 * j]); acc[4 * j + 1] = fmaf(ps, a.y, acc[4 * j + 1]);
                        acc[4 * j + 2] = fmaf(ps, b.x, acc[4 * j + 2]); acc[4 * j + 3] = fmaf(ps, b.y, acc[4 * j + 3]);
                    }
                }
"#;

const DRAFT: &str = r#"
// The `hd` values of which a lane has o[i], the one at 32 i + lane, go to column `col` of a cache row.
__device__ __forceinline__ void k8_lanes(signed char* row, unsigned kvdim, unsigned col, unsigned hd, unsigned lane, const float* o) {
    for (unsigned b = 0; b < hd / 64u; b++) {
        const float x = o[2u * b], y = o[2u * b + 1u];
        const __half h = k8_scale(k8_largest(fmaxf(fabsf(x), fabsf(y))));
        const float s = __half2float(h);
        row[col + 64u * b + lane] = (signed char)k8_code(x, s);
        row[col + 64u * b + 32u + lane] = (signed char)k8_code(y, s);
        if (lane == 0u) ((__half*)(row + kvdim))[col / 64u + b] = h;
    }
}
// The four values from column `at`, a multiple of 4, on.
__device__ __forceinline__ void k8_four(const signed char* row, unsigned kvdim, unsigned at, float (&o)[4]) {
    const unsigned w = *(const unsigned*)(row + at);
    const float s = __half2float(((const __half*)(row + kvdim))[at / 64u]);
    const float2 a = __half22float2(k8_pair(w)), b = __half22float2(k8_pair(w >> 16));
    o[0] = a.x * s; o[1] = a.y * s; o[2] = b.x * s; o[3] = b.y * s;
}
"#;

const WARP: &str = r#"
extern "C" __global__ void __launch_bounds__(256) q35_attn_128_w8_k8(const float* q, const signed char* kc, const signed char* vc,
    float* out, float* po, float* pml, const unsigned* ctl, unsigned kvdim,
    unsigned M, unsigned group, unsigned n_head, unsigned chunk, unsigned causal, float scale) {
    q35_attn_warp8<128, 8>(q, kc, vc, out, po, pml, ctl, kvdim, M, group, n_head, chunk, causal, scale);
}
"#;

const PREP: &str = r#"
extern "C" __global__ void q35_qk_prep_k8(const float* qfull, const float* kin, const float* vin,
    const float* qw, const float* kw, const unsigned* mpos, float* q, signed char* kc, signed char* vc,
    const unsigned* ctl, unsigned hd, unsigned nh, unsigned nkv, unsigned rd, unsigned M,
    unsigned s0, unsigned s1, unsigned s2, unsigned s3, unsigned mode, float theta, float eps) {
    q35_qk_prep8(qfull, kin, vin, qw, kw, mpos, q, kc, vc, ctl, hd, nh, nkv, rd, M, s0, s1, s2, s3, mode, theta, eps);
}
"#;

// sixteen values a turn; rows past the last key are zero, and all loads of a thread are under way at once
const TILE: &str = r#"        {
            uint4 w[4]; __half per[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned e = tid + 128 * i, t = t0 + (e >> 4), col = kv + 16 * (e & 15u);
                const signed char* row = src + (long long)(t < keys ? t : t0) * k8_row(kvdim);
                w[i] = *(const uint4*)(row + col);
                per[i] = ((const __half*)(row + kvdim))[col / 64u];
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned e = tid + 128 * i;
                const __half2 s = __half2half2(t0 + (e >> 4) < keys ? per[i] : __float2half_rn(0.0f));
                const auto two = [&](unsigned c) { const __half2 h = __hmul2(k8_pair(c), s); return *(const unsigned*)&h; };
                uint4* to = (uint4*)(sm + (e >> 4) * QM_ROW + 8 * (e & 15u));
                to[0] = make_uint4(two(w[i].x), two(w[i].x >> 16), two(w[i].y), two(w[i].y >> 16));
                to[1] = make_uint4(two(w[i].z), two(w[i].z >> 16), two(w[i].w), two(w[i].w >> 16));
            }
        }
"#;

#[cfg(test)]
mod tests {
    /// NVRTC needs no device, so this runs anywhere the compiler library is.
    #[test]
    #[ignore = "needs libnvrtc (CUDA_PATH)"]
    fn the_kernels_compile_without_a_device() {
        let include = [format!("{}/include", std::env::var("CUDA_PATH").expect("CUDA_PATH"))];
        for arch in ["sm_86", "sm_89", "sm_120"] { crate::compile_cubin(super::super::family_source("keys8").unwrap(), arch, &include).unwrap_or_else(|e| panic!("{arch}: {e:#}")); }
    }
}
