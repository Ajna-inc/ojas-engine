//! NVFP4 matmuls for compute capability 12.0 (`sm_120a`): 4-bit floats (E2M1) with an 8-bit
//! unsigned scale (UE4M3) for every 16 values and an f32 scale a tensor.
//!
//! Weights and rounded activations share one storage, "lines" being rows of W or tokens:
//!
//! - codes `[64 lines][step of 256 values][8 slices of 32][64 lines][16 B]`, low nibble first
//! - scales `[64 lines][step][64 lines][16 B]`, one for 16 values
//!
//! Eight neighbouring lines of a slice fill one 128-byte row of shared memory, so a matrix load
//! touches every bank once; with whole lines 128 bytes apart the prefill ran at half the speed.
//!
//! - `nv4_*_quant`, `nv4_*_half`: a step before a matmul (`plain`: none) that leaves its result as
//!   codes and scales, with the tensor's static input scale, or as f16.
//! - `nv4_gemm*`: many rows, both sides NVFP4, scales applied in the tensor unit; `nv4_gemm_glu` takes a gated
//!   feed-forward's first weight and leaves the activations of its second.
//! - `nv4_few8`, `nv4_ring8` to `nv4_ring32`: a few, up to 8, 16, 24 or 32 rows, activations in f16, weights exact in f16. A row's result has the
//!   same bits however many run together.
//! - `nv4_few8_glu`: the first with the rows [gate | up] of a feed-forward, eight of each a block, leaving silu(gate) * up
//!   in f16, the bits of the plain product and `nv4_swiglu_half` after it. Its last blocks read the next weight ahead.
/// Kernels that wait for the launch before them before they read or write anything but weights, so they may be launched
/// with [`crate::CudaGpu::overlap_next`] where [`super::overlapping`].
pub fn waits(name: &str) -> bool {
    STEP_NAMES.contains(&name) || name.starts_with("nv4_ring") || name.starts_with("nv4_few8")
        || ["plain", "norm", "swiglu", "gate", "gated_norm"].iter().any(|s| name.strip_prefix("nv4_").and_then(|n| n.strip_suffix("_half")) == Some(s))
}

/// The `step` kernels that end in a matmul's activations, leaving them as f16 for them.
pub const STEP_NAMES: &[&str] = &["nv4_gdn_step", "nv4_gdn_step_keep", "nv4_attn_step", "nv4_gdn_step_slots", "nv4_attn_slots"];

/// The recurrence is that of `kernels::step` with another store; the attention is its own.
pub fn step_body() -> String {
    use super::step;
    let find = |s: &str, what: &str| s.find(what).unwrap_or_else(|| panic!("no '{what}'"));
    let cut = |s: &str, from: &str, to: &str| {
        let at = find(s, from);
        format!("{}{}", &s[..at], &s[at + find(&s[at..], to)..])
    };
    let body = &step::BODY[..find(step::BODY, "// Causal attention, online softmax")];
    // the Qwen4 family's entries of the step kernel are `step`'s alone (entry names are global)
    let body = &cut(body, "// The same with a sigmoid in place of the silu", "// The state and the taps after the first seg[4] rows");
    let body = cut(body, "// The state and the taps after the first seg[4] rows", "// A head vector's values 2");
    let body = body[..find(&body, "// pq_store_quad for two values a lane")].replace("pq_store_quad<2>(", "nv_store_quad(");
    let named = [("void __launch_bounds__(1024) gdn_step(", "void __launch_bounds__(1024) nv4_gdn_step("),
                 ("void __launch_bounds__(1024) gdn_step_keep(", "void __launch_bounds__(1024) nv4_gdn_step_keep(")];
    let body = named.iter().fold(body, |b, (from, to)| { assert_eq!(b.matches(from).count(), 1, "{from}"); b.replace(from, to) });
    // a step of several sequences: the recurrence of `kernels::slots`, two bytes a value where the quantised rows have one in each of two planes
    // up to the settle of the kept pools, which stays in `slots` alone (entry names are global)
    let slots = &super::slots::BODY[..find(super::slots::BODY, "// The state and the taps of a slot after tab[2]")];
    let slots = [("gdn_step_slots(", "nv4_gdn_step_slots("), ("hi + r * nz,", "hi + r * nz * 2,")]
        .iter().fold(slots.to_string(), |b, (from, to)| { assert_eq!(b.matches(from).count(), 1, "{from}"); b.replace(from, to) });
    // each starts by waiting for the launch before it
    let begin = "LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(src);";
    // `gdn_step` goes straight to the body; `gdn_step_keep` first points `kept` at its head's rows
    let calls = |b: String| {
        let (a, k) = (") {\n    gdn_step_body(", ") {\n    kept += (long long)blockIdx.x * GS_KEPT;");
        assert!(b.matches(a).count() == 1 && b.matches(k).count() == 1);
        b.replace(a, &format!(") {{\n    {begin}\n    gdn_step_body(")).replace(k, &format!(") {{\n    {begin}\n    kept += (long long)blockIdx.x * GS_KEPT;"))
    };
    let (body, slots) = (calls(body), slots.replace(") {\n    const long long r = blockIdx.y,", &format!(") {{\n    {begin}\n    const long long r = blockIdx.y,")));
    assert_eq!(slots.matches(begin).count(), 1);
    format!("{}\n{STORES}\n{body}\n{slots}\n{ATTENTION}", step::shared())
}

const STORES: &str = r#"
__device__ __forceinline__ unsigned nv_h2(float a, float b) {
    __half2 h = __halves2half2(__float2half_rn(fminf(fmaxf(a, -65504.f), 65504.f)), __float2half_rn(fminf(fmaxf(b, -65504.f), 65504.f)));
    return *(unsigned*)&h;
}
__device__ __forceinline__ void nv_store_quad(const float* v, bool in, long long b, signed char* hi, signed char*, float2*) {
    if (in) ((uint2*)(hi + b * 64))[threadIdx.x & 7] = make_uint2(nv_h2(v[0], v[1]), nv_h2(v[2], v[3]));
}
"#;

/// Keys a block of `nv4_attn_step` takes at a time, and the most splits of a cache.
pub const ATTN_KEYS: usize = 256;
pub const ATTN_SPLITS: usize = 32;

const ATTENTION: &str = r#"
#define NV_KEYS 256
__device__ __forceinline__ void nv_mma16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float nv_quad_max(float v) { v = fmaxf(v, __shfl_xor_sync(~0u, v, 1)); return fmaxf(v, __shfl_xor_sync(~0u, v, 2)); }
__device__ __forceinline__ float nv_quad_sum(float v) { v += __shfl_xor_sync(~0u, v, 1); return v + __shfl_xor_sync(~0u, v, 2); }
// Causal attention of up to sixteen rows, with what comes before it (norm and rope of q and k, the rows' own keys and
// values into the cache) and after it (the merge of the splits, the gate). A block has one query head and `chunk` keys, and
// takes them 256 at a time: a warp scores 32 keys for all rows, and with the largest score of each row known
// a warp sums 32 columns of the values over the 256 keys. Rows share the reads of keys and values. What a row does not see
// adds zero to it, so its bits do not depend on the rows beside it. Grid [heads, splits of the whole cache], 256 threads;
// splits past the last key do nothing. The last block of a head merges its splits; `cnt` counts them, zero between launches.
// The partial results of a split lie `rows` rows after those of the one before.
__device__ __forceinline__ void nv_attn_body(const float* src, const float* qw, const float* kw, const float2* rot,
    __half* kc, __half* vc, float* po, float2* pml, const unsigned* ctl, unsigned* cnt, __half* act,
    unsigned nh, unsigned nkv, unsigned M, unsigned rows, unsigned chunk, float eps, float scale) {
    constexpr int HD = 256, R = 16, WP = 8;
    __shared__ __align__(16) __half qs[R][HD], ps[R][NV_KEYS];
    __shared__ float part[WP][R];
    __shared__ int last;
    const unsigned base = ctl[0], total = ctl[1], active = (total + chunk - 1u) / chunk, h = blockIdx.x, z = blockIdx.y;
    if (z >= active) return;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, q = lane & 3u, kvh = h / (nh / nkv);
    const unsigned qdim = nh * HD, kvdim = nkv * HD, rs = 2u * qdim + 2u * kvdim, klo = z * chunk, khi = min(klo + chunk, total);
    __half *ck = kc + kvh * HD, *cv = vc + kvh * HD;

    #pragma unroll 1
    for (unsigned m = warp; m < R; m += WP) {
        if (m >= M) {
            #pragma unroll
            for (int i = 0; i < 4; i++) ((unsigned*)qs[m])[lane + 32 * i] = 0u;
            continue;
        }
        const float* row = src + (unsigned long long)m * rs;
        const float2 *qp = (const float2*)(row + h * 2u * HD) + lane, *kp = (const float2*)(row + 2u * qdim + kvh * HD) + lane, *vp = kp + kvdim / 2u;
        const bool mine = base + m >= klo && base + m < khi;
        float v[8], k[8];
        float2 f[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 a = qp[32 * i], b = mine ? kp[32 * i] : make_float2(0.f, 0.f);
            v[2 * i] = a.x; v[2 * i + 1] = a.y; k[2 * i] = b.x; k[2 * i + 1] = b.y;
            f[i] = mine ? vp[32 * i] : make_float2(0.f, 0.f);
        }
        q35_norm_rope(v, qw, lane, rot + 32u * m, eps);
        #pragma unroll
        for (int i = 0; i < 4; i++) ((unsigned*)qs[m])[lane + 32 * i] = nv_h2(v[2 * i], v[2 * i + 1]);
        if (!mine) continue;
        q35_norm_rope(k, kw, lane, rot + 32u * m, eps);
        const unsigned long long to = (unsigned long long)(base + m) * kvdim;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const __half2 a = __floats2half2_rn(k[2 * i], k[2 * i + 1]), b = __floats2half2_rn(f[i].x, f[i].y);
            ((unsigned*)(ck + to))[lane + 32 * i] = *(const unsigned*)&a; ((unsigned*)(cv + to))[lane + 32 * i] = *(const unsigned*)&b;
        }
    }
    __threadfence_block();
    __syncthreads();

    // a lane's rows are g and g + 8
    const unsigned end[2] = {g < M ? min(khi, base + g + 1u) : 0u, g + 8u < M ? min(khi, base + g + 9u) : 0u};
    float mrun[2] = {QA_NEG, QA_NEG}, lrun[2] = {0.f, 0.f}, acc[4][4] = {};
    #pragma unroll 1
    for (unsigned c0 = klo; c0 < khi; c0 += NV_KEYS) {
        const unsigned t0 = c0 + warp * 32u;
        float sc[4][4] = {}, top[2] = {QA_NEG, QA_NEG};
        if (t0 < khi) {
            // of a key, or a row, a lane has eight values in every 32
            uint4 k[4][8];
            #pragma unroll
            for (int b = 0; b < 4; b++)
                #pragma unroll
                for (int i = 0; i < 8; i++) k[b][i] = *(const uint4*)(ck + (unsigned long long)min(t0 + 8 * b + g, khi - 1u) * kvdim + i * 32 + q * 8);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint4 u = *(const uint4*)(qs[g] + i * 32 + q * 8), w = *(const uint4*)(qs[g + 8] + i * 32 + q * 8);
                const unsigned a[2][4] = {{u.x, w.x, u.y, w.y}, {u.z, w.z, u.w, w.w}};
                #pragma unroll
                for (int b = 0; b < 4; b++) { nv_mma16(sc[b], a[0], k[b][i].x, k[b][i].y); nv_mma16(sc[b], a[1], k[b][i].z, k[b][i].w); }
            }
            #pragma unroll
            for (int b = 0; b < 4; b++)
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    sc[b][i] = t0 + 8 * b + 2 * q + (i & 1) < end[i >> 1] ? sc[b][i] * scale : QA_NEG;
                    top[i >> 1] = fmaxf(top[i >> 1], sc[b][i]);
                }
            top[0] = nv_quad_max(top[0]); top[1] = nv_quad_max(top[1]);
        }
        if (!q) { part[warp][g] = top[0]; part[warp][g + 8] = top[1]; }
        __syncthreads();
        float corr[2], sum[2] = {0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float mx = mrun[r];
            #pragma unroll
            for (int w = 0; w < WP; w++) mx = fmaxf(mx, part[w][g + 8 * r]);
            corr[r] = expf(mrun[r] - mx);
            mrun[r] = mx;
        }
        #pragma unroll
        for (int b = 0; b < 4; b++)
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                float p[2];
                #pragma unroll
                for (int e = 0; e < 2; e++) p[e] = t0 + 8 * b + 2 * q + e < end[r] ? expf(sc[b][2 * r + e] - mrun[r]) : 0.f;
                const __half2 f = __floats2half2_rn(p[0], p[1]);
                ((unsigned*)(ps[g + 8 * r] + warp * 32 + 8 * b))[q] = *(const unsigned*)&f;
                const float2 as = __half22float2(f);
                sum[r] += as.x; sum[r] += as.y;
            }
        sum[0] = nv_quad_sum(sum[0]); sum[1] = nv_quad_sum(sum[1]);
        __syncthreads();   // all have read `part`
        if (!q) { part[warp][g] = sum[0]; part[warp][g + 8] = sum[1]; }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float l = 0.f;
            #pragma unroll
            for (int w = 0; w < WP; w++) l += part[w][g + 8 * r];
            lrun[r] = lrun[r] * corr[r] + l;
        }
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] *= corr[i >> 1];
        // eight keys of every 32 a lane, and four of the warp's 32 columns
        uint2 v[8][8];
        #pragma unroll
        for (int t = 0; t < 8; t++)
            #pragma unroll
            for (int k = 0; k < 8; k++) v[t][k] = *(const uint2*)(cv + (unsigned long long)min(c0 + t * 32 + q * 8 + k, khi - 1u) * kvdim + warp * 32 + g * 4);
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const uint4 u = *(const uint4*)(ps[g] + t * 32 + q * 8), w = *(const uint4*)(ps[g + 8] + t * 32 + q * 8);
            const unsigned a[2][4] = {{u.x, w.x, u.y, w.y}, {u.z, w.z, u.w, w.w}};
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                const uint2* n = v[t] + 4 * s;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const unsigned x[4] = {j & 2 ? n[0].y : n[0].x, j & 2 ? n[1].y : n[1].x, j & 2 ? n[2].y : n[2].x, j & 2 ? n[3].y : n[3].x};
                    const unsigned b0 = j & 1 ? x[0] >> 16 | (x[1] & 0xFFFF0000u) : (x[0] & 0xFFFFu) | x[1] << 16;
                    const unsigned b1 = j & 1 ? x[2] >> 16 | (x[3] & 0xFFFF0000u) : (x[2] & 0xFFFFu) | x[3] << 16;
                    nv_mma16(acc[j], a[s], b0, b1);
                }
            }
        }
        __syncthreads();   // `ps` and `part` are free again
    }
    const unsigned long long step = (unsigned long long)rows * nh;
    #pragma unroll
    for (int r = 0; r < 2; r++) if (g + 8 * r < M) {
        const unsigned long long pi = (unsigned long long)(g + 8 * r) * nh + h + z * step;
        #pragma unroll
        for (int e = 0; e < 2; e++)
            *(float4*)(po + pi * HD + warp * 32 + (2 * q + e) * 4) = make_float4(acc[0][2 * r + e], acc[1][2 * r + e], acc[2][2 * r + e], acc[3][2 * r + e]);
        if (!warp && !q) pml[pi] = make_float2(mrun[r], lrun[r]);
    }

    // out = sum_z po_z e^(m_z - m) / sum_z l_z e^(m_z - m), then the gate, two rows a warp
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) { last = atomicAdd(cnt + h, 1u) == active - 1u; if (last) cnt[h] = 0u; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    #pragma unroll 1
    for (unsigned r = warp; r < M; r += WP) {
        const unsigned long long p0 = (unsigned long long)r * nh + h;
        const float2* gate = (const float2*)(src + (unsigned long long)r * rs + h * 2u * HD) + lane + HD / 2;
        float mx = QA_NEG, den = 0.f, num[8] = {};
        #pragma unroll 1
        for (unsigned y = lane; y < active; y += 32u) mx = fmaxf(mx, pml[p0 + y * step].x);
        #pragma unroll
        for (int x = 1; x < 32; x += x) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, x));
        #pragma unroll 1
        for (unsigned y0 = 0; y0 < active; y0 += 4u) {
            float2 ml[4], f[4][4];
            #pragma unroll
            for (int y = 0; y < 4; y++) {
                const unsigned long long at = p0 + min(y0 + y, active - 1u) * step;
                ml[y] = pml[at];
                #pragma unroll
                for (int i = 0; i < 4; i++) f[y][i] = ((const float2*)(po + at * HD))[lane + 32 * i];
            }
            #pragma unroll
            for (int y = 0; y < 4; y++) {
                const float w = y0 + y < active ? expf(ml[y].x - mx) : 0.f;
                den += ml[y].y * w;
                #pragma unroll
                for (int i = 0; i < 4; i++) { num[2 * i] += f[y][i].x * w; num[2 * i + 1] += f[y][i].y * w; }
            }
        }
        const float per = 1.f / den;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = gate[32 * i];
            ((unsigned*)(act + (unsigned long long)r * qdim + h * HD))[lane + 32 * i] = nv_h2(num[2 * i] * per / (1.f + expf(-f.x)), num[2 * i + 1] * per / (1.f + expf(-f.y)));
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) nv4_attn_step(const float* src, const float* qw, const float* kw, const float2* rot,
    __half* kc, __half* vc, float* po, float2* pml, const unsigned* ctl, unsigned* cnt, __half* act,
    unsigned nh, unsigned nkv, unsigned M, unsigned chunk, float eps, float scale) {
    LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(src); AFTER_WAIT(rot);
    nv_attn_body(src, qw, kw, rot, kc, vc, po, pml, ctl, cnt, act, nh, nkv, M, M, chunk, eps, scale);
}
// The same for a run of rows a sequence, each at its slot's keys: `tab` has a line a row (`kernels::slots`), and the blocks of
// a run's first row take them all. `kv_slot`: values of a slot's keys. Grid [heads, splits of the whole cache, rows].
extern "C" __global__ void __launch_bounds__(256, 1) nv4_attn_slots(const float* src, const float* qw, const float* kw, const float2* rot,
    __half* kc, __half* vc, float* po, float2* pml, const unsigned* tab, unsigned* cnt, __half* act,
    unsigned nh, unsigned nkv, unsigned kv_slot, unsigned chunk, float eps, float scale) {
    LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(src); AFTER_WAIT(rot);
    const unsigned long long r = blockIdx.z;
    const unsigned* line = tab + r * SLOT_LINE;
    if (line[11] || blockIdx.y * chunk >= line[1]) return;
    const unsigned long long kv = (unsigned long long)line[2] * kv_slot;
    nv_attn_body(src + r * (2u * (nh + nkv) * 256u), qw, kw, rot + 32u * r, kc + kv, vc + kv, po + r * nh * 256u, pml + r * nh,
                 line, cnt + r * nh, act + r * nh * 256u, nh, nkv, line[1] - line[0], gridDim.z, chunk, eps, scale);
}
"#;

pub const NAMES: &[&str] = &[
    "nv4_plain_half", "nv4_norm_half", "nv4_swiglu_half", "nv4_gate_half", "nv4_gated_norm_half",
    "nv4_plain_quant", "nv4_norm_quant", "nv4_swiglu_quant", "nv4_gate_quant", "nv4_gated_norm_quant",
    "nv4_gemm", "nv4_gemm_wide", "nv4_gemm_wide_h", "nv4_gemm_256", "nv4_gemm_glu", "nv4_swiglu_quant_h", "nv4_few8", "nv4_ring8", "nv4_ring16", "nv4_ring24", "nv4_ring32", "nv4_few8_glu",
];

/// Dynamic shared memory of `nv4_gemm` and `nv4_gemm_wide`: buffers x groups of 64 lines x (slices + one of scales) x 1 KB.
pub const GEMM_SHARED: [u32; 2] = [2 * 4 * 9 * 1024, 3 * 6 * 5 * 1024];
/// Dynamic shared memory of `nv4_ring8`, 16, 24 and 32: two pieces of weights with their activations.
pub const RING_SHARED: [u32; 4] = [2 * (128 * 144 + 4096), 2 * (128 * 144 + 8192), 2 * (128 * 144 + 12288), 2 * (128 * 144 + 16384)];
/// Blocks of `nv4_ring*` at most, one for each SM of the largest card.
pub const RING_BLOCKS: usize = 170;
/// Bytes of sums the ring's blocks leave for each other, for as many blocks and up to `n` weight rows.
pub const fn ring_sums(n: usize) -> usize { RING_BLOCKS * 2 * 8 * 128 * 16 + n.div_ceil(128) * 8 * 4 }

pub const BODY: &str = r#"
#define NV_GL 64
__device__ __forceinline__ float nv_ue4m3(unsigned b) { return __uint_as_float(b << 20) * 0x1p120f; }

__device__ __forceinline__ __half nv_h(float v) { return __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)); }
__device__ __forceinline__ unsigned nv_h2(float a, float b) { __half2 h = __halves2half2(nv_h(a), nv_h(b)); return *(unsigned*)&h; }

// Sixteen activations, number `k` of `line`, for the matmul that follows. Q: codes and scales, with
// scale = largest of 16 / 6, times the tensor's input scale gs, rounded to UE4M3. Else f16 rows.
template <bool Q>
__device__ __forceinline__ void nv_put(const float* v, int line, int k, int K, unsigned char* codes, unsigned char* scales, float gs) {
    if (!Q) {
        uint4* o = (uint4*)(codes + ((size_t)line * K + k * 16) * 2);
        #pragma unroll
        for (int i = 0; i < 2; i++) { const float* a = v + 8 * i; o[i] = make_uint4(nv_h2(a[0], a[1]), nv_h2(a[2], a[3]), nv_h2(a[4], a[5]), nv_h2(a[6], a[7])); }
        return;
    }
    float mx = 0;
    #pragma unroll
    for (int j = 0; j < 16; j++) mx = fmaxf(mx, fabsf(v[j]));
    float s = mx * gs * (1.f / 6); unsigned short sc;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(sc) : "f"(s));
    unsigned b = sc & 127; if (!b) b = 1;
    float r = gs / nv_ue4m3(b);
    unsigned out[2] = {0, 0};
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned short c;
        asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u16.u8 %0, q;}" : "=h"(c) : "f"(v[2 * j + 1] * r), "f"(v[2 * j] * r));
        out[j >> 2] |= (unsigned)(c & 255) << (j & 3) * 8;
    }
    size_t st = (size_t)(line / NV_GL) * (K / 256) + k / 16; int ln = line % NV_GL;
    ((uint2*)(codes + (st * 8 + k % 16 / 2) * NV_GL * 16 + ln * 16))[k & 1] = make_uint2(out[0], out[1]);
    scales[st * NV_GL * 16 + ln * 16 + k % 16] = (unsigned char)b;
}
struct Nv16 { float4 q[4]; };
__device__ __forceinline__ Nv16 nv_get(const float* p) {
    Nv16 r;
    #pragma unroll
    for (int j = 0; j < 4; j++) r.q[j] = ((const float4*)p)[j];
    return r;
}
__device__ __forceinline__ void nv_flat(float* v, const Nv16& a) {
    #pragma unroll
    for (int j = 0; j < 4; j++) { v[4 * j] = a.q[j].x; v[4 * j + 1] = a.q[j].y; v[4 * j + 2] = a.q[j].z; v[4 * j + 3] = a.q[j].w; }
}

// The steps before a matmul, each writing what the matmul reads. A thread has 16 values.
// x as it is; 1-D over M * K / 16
template <bool Q>
__device__ __forceinline__ void nv_plain(const float* x, unsigned char* codes, unsigned char* scales, int K, int M, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (K / 16);
    if (line >= M) return;
    float v[16]; nv_flat(v, nv_get(x + (size_t)i * 16));
    nv_put<Q>(v, line, i % (K / 16), K, codes, scales, gs);
}
// rmsnorm; grid M, block d / 16
template <bool Q>
__device__ __forceinline__ void nv_norm(const float* x, const float* w, unsigned char* codes, unsigned char* scales, int d, float eps, float gs) {
    __shared__ float part[32];
    const int t = threadIdx.x, m = blockIdx.x;
    const Nv16 a = nv_get(x + (size_t)m * d + t * 16), c = nv_get(w + t * 16);
    float v[16], g[16], s = 0; nv_flat(v, a); nv_flat(g, c);
    #pragma unroll
    for (int i = 0; i < 16; i++) s += v[i] * v[i];
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_down_sync(~0u, s, o);
    if (!(t & 31)) part[t >> 5] = s;
    __syncthreads();
    float all = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) all += part[i];
    const float inv = rsqrtf(all / (float)d + eps);
    #pragma unroll
    for (int i = 0; i < 16; i++) v[i] = v[i] * inv * g[i];
    nv_put<Q>(v, m, t, d, codes, scales, gs);
}
__device__ __forceinline__ void nv_row16(float* v, const float* p) { nv_flat(v, nv_get(p)); }
__device__ __forceinline__ void nv_row16(float* v, const __half* p) {
    const uint4 a[2] = {((const uint4*)p)[0], ((const uint4*)p)[1]};
    #pragma unroll
    for (int j = 0; j < 8; j++) { const float2 f = __half22float2(((const __half2*)a)[j]); v[2 * j] = f.x; v[2 * j + 1] = f.y; }
}
// silu(gate) * up from rows [gate | up], f32 or f16; 1-D over M * ffn / 16
template <bool Q, class T>
__device__ __forceinline__ void nv_swiglu(const T* gu, unsigned char* codes, unsigned char* scales, int ffn, int M, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (ffn / 16), k = i % (ffn / 16);
    if (line >= M) return;
    const T* p = gu + (size_t)line * 2 * ffn + k * 16;
    float v[16], u[16]; nv_row16(v, p); nv_row16(u, p + ffn);
    #pragma unroll
    for (int j = 0; j < 16; j++) v[j] = v[j] / (1.f + expf(-v[j])) * u[j];
    nv_put<Q>(v, line, k, ffn, codes, scales, gs);
}
// attention * sigmoid(gate), the gate being each head's second half in `qf`; 1-D over M * qdim / 16
template <bool Q>
__device__ __forceinline__ void nv_gate(const float* at, const float* qf, unsigned char* codes, unsigned char* scales, int hd, int qdim, int M, int qs, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (qdim / 16), k = i % (qdim / 16), h = k * 16 / hd;
    if (line >= M) return;
    const Nv16 a = nv_get(at + (size_t)i * 16), c = nv_get(qf + (size_t)line * qs + h * 2 * hd + hd + k * 16 % hd);
    float v[16], u[16]; nv_flat(v, a); nv_flat(u, c);
    #pragma unroll
    for (int j = 0; j < 16; j++) v[j] = v[j] / (1.f + expf(-u[j]));
    nv_put<Q>(v, line, k, qdim, codes, scales, gs);
}
// a norm over each head of 128, times silu(z), z in rows zs apart; 1-D over M * rs / 16
template <bool Q>
__device__ __forceinline__ void nv_gated_norm(const float* x, const float* w, const float* z, unsigned char* codes, unsigned char* scales,
                                              float eps, int rs, int zs, int M, float gs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; const int line = i / (rs / 16), k = i % (rs / 16);
    float v[16] = {}, g[16] = {}, u[16] = {}, s = 0;
    if (line < M) { const Nv16 a = nv_get(x + (size_t)i * 16), c = nv_get(w + k % 8 * 16), e = nv_get(z + (size_t)line * zs + k * 16); nv_flat(v, a); nv_flat(g, c); nv_flat(u, e); }
    #pragma unroll
    for (int j = 0; j < 16; j++) s += v[j] * v[j];
    #pragma unroll
    for (int o = 1; o < 8; o += o) s += __shfl_xor_sync(~0u, s, o);
    if (line >= M) return;
    const float inv = rsqrtf(s / 128.f + eps);
    #pragma unroll
    for (int j = 0; j < 16; j++) v[j] = v[j] * inv * g[j] * (u[j] / (1.f + expf(-u[j])));
    nv_put<Q>(v, line, k, rs, codes, scales, gs);
}
#define NV_STEPS(S, Q) \
extern "C" __global__ void nv4_plain_##S(const float* x, unsigned char* c, unsigned char* s, int K, int M, float gs) { LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(x); nv_plain<Q>(x, c, s, K, M, gs); } \
extern "C" __global__ void nv4_norm_##S(const float* x, const float* w, unsigned char* c, unsigned char* s, int d, float eps, float gs) { LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(x); nv_norm<Q>(x, w, c, s, d, eps, gs); } \
extern "C" __global__ void nv4_swiglu_##S(const float* gu, unsigned char* c, unsigned char* s, int ffn, int M, float gs) { LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(gu); nv_swiglu<Q, float>(gu, c, s, ffn, M, gs); } \
extern "C" __global__ void nv4_gate_##S(const float* at, const float* qf, unsigned char* c, unsigned char* s, int hd, int qdim, int M, int qs, float gs) { LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(at); AFTER_WAIT(qf); nv_gate<Q>(at, qf, c, s, hd, qdim, M, qs, gs); } \
extern "C" __global__ void nv4_gated_norm_##S(const float* x, const float* w, const float* z, unsigned char* c, unsigned char* s, float eps, int rs, int zs, int M, float gs) { LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(x); AFTER_WAIT(z); nv_gated_norm<Q>(x, w, z, c, s, eps, rs, zs, M, gs); }
NV_STEPS(half, false)
NV_STEPS(quant, true)
extern "C" __global__ void nv4_swiglu_quant_h(const __half* gu, unsigned char* c, unsigned char* s, int ffn, int M, float gs) { LET_NEXT_START(); WAIT_FOR_LAST(); AFTER_WAIT(gu); nv_swiglu<true, __half>(gu, c, s, ffn, M, gs); }

__device__ __forceinline__ void nv_ldm(unsigned* r, unsigned p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
}
// 16 rows x 8 tokens x 64 values; TA, TB: the lanes of a quad that supply the scales
template <int TA, int TB>
__device__ __forceinline__ void nv_mma(float* d, const unsigned* a, const unsigned* b, unsigned sa, unsigned sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %12}, %11, {0, %13};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(TA), "n"(TB));
}

__device__ __forceinline__ unsigned nv_sh(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void nv_bar_init(void* b, unsigned n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(nv_sh(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void nv_bar_expect(void* b, unsigned bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(nv_sh(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void nv_bar_wait(void* b, unsigned parity) {
    unsigned ok;
    do asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(ok) : "r"(nv_sh(b)), "r"(parity) : "memory"); while (!ok);
}
// into the block's own memory: a copy to `shared::cluster` brings a system call along, whose stack is 3.4 GB of the card
__device__ __forceinline__ void nv_bulk(void* d, const void* s, unsigned bytes, void* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(nv_sh(d)), "l"(s), "r"(bytes), "r"(nv_sh(b)) : "memory");
}
__device__ __forceinline__ void nv_words(unsigned* w, uint4 v) { w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }
// A warp hands a piece back once the reads of all its lanes are done: without that the next piece was copied over the
// last reads in one product of a hundred, and the sums of one warp were wrong. The compiler lets the arrival overtake a
// read, whatever its order and with the fence too, unless it needs what was read: `seen` depends on every read, and
// `none` is 0 without the compiler knowing.
__device__ __forceinline__ void nv_hand_back(void* b, unsigned seen, unsigned none) {
    __threadfence_block();
    __syncwarp();
    if (!(threadIdx.x & 31)) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(nv_sh(b) + (seen & none)) : "memory");
}
// A prompt's tokens. One long-lived block an SM takes tiles of 128 rows of W by GB x 64 tokens one after another, its
// last warp bringing pieces of SL slices of 32 of K into NB buffers by turns; 16 warps take 32 rows by 16 GB tokens each.
// Of a tile that reaches beyond N or M only the groups of 64 lines that are there are brought, and nothing is written.
__device__ __forceinline__ void nv_out(float* o, float v, int accum) { *o = accum ? *o + v : v; }
__device__ __forceinline__ void nv_out(__half* o, float v, int) { *o = nv_h(v); }
template <class Y, int GB, int SL, int NB>
__device__ __forceinline__ void nv_prompt(const unsigned char* W, const unsigned char* SW, const float* rowScale,
        const unsigned char* X, const unsigned char* SX, Y* y, int K, int N, int M, int ldy, int accum, float xScale) {
    extern __shared__ __align__(128) unsigned char ring[];
    __shared__ __align__(8) unsigned long long full[NB], empty[NB];
    // shared: [group][slice][64 lines][16 B], then the group's scales, one row of 16 B a line for a step of 256
    const int WP = 16, WT = 16 * GB, T = WT / 32, GS = (SL + 1) * 1024, SB = (2 + GB) * GS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3, l = lane & 7, m = lane >> 3;
    const int steps = K / 256, pieces = steps * 8 / SL, ta = (N + 127) / 128, tb = (M + 64 * GB - 1) / (64 * GB);
    const unsigned u0 = (unsigned long long)ta * tb * blockIdx.x / gridDim.x, u1 = (unsigned long long)ta * tb * (blockIdx.x + 1) / gridDim.x;
    if (!threadIdx.x) for (int i = 0; i < NB; i++) { nv_bar_init(full + i, 1); nv_bar_init(empty + i, WP); }
    __syncthreads();
    int h = 0;
    unsigned round = 0;
    if (warp == WP) {
        if (lane) return;
        for (unsigned u = u0; u < u1; u++) {
            const int ti = u % ta, tj = u / ta;
            int groups = 0;
            for (int i = 0; i < 2 + GB; i++) groups += i < 2 ? (ti * 2 + i) * 64 < N : (tj * GB + i - 2) * 64 < M;
            for (int p = 0; p < pieces; p++) {
                if (round) nv_bar_wait(empty + h, (round - 1) & 1);
                nv_bar_expect(full + h, groups * GS);
                for (int i = 0; i < 2 + GB; i++) {
                    const bool a = i < 2;
                    const int group = a ? ti * 2 + i : tj * GB + i - 2;
                    if (group * 64 >= (a ? N : M)) continue;
                    unsigned char* d = ring + h * SB + i * GS;
                    nv_bulk(d, (a ? W : X) + ((size_t)group * steps * 8 + p * SL) * 1024, SL * 1024, full + h);
                    nv_bulk(d + SL * 1024, (a ? SW : SX) + ((size_t)group * steps + p * SL / 8) * 1024, 1024, full + h);
                }
                if (++h == NB) { h = 0; round++; }
            }
        }
        return;
    }
    const int wa = (warp & 3) * 32, wb = (warp >> 2) * WT, a0 = (wa >> 6) * GS, b0 = (2 + (wb >> 6)) * GS;
    const unsigned oa = nv_sh(ring) + a0 + (m >> 1) * 1024 + ((wa & 63) + l + (m & 1) * 8) * 16;
    const unsigned ob = nv_sh(ring) + b0 + (m & 1) * 1024 + ((wb & 63) + l + (m >> 1) * 8) * 16;
    const int za = a0 + SL * 1024 + ((wa & 63) + q * 8 + g) * 16, zb = b0 + SL * 1024 + ((wb & 63) + q * 8 + g) * 16;
    for (unsigned u = u0; u < u1; u++) {
        const int ti = u % ta, tj = u / ta;
        float acc[T][2][4][4] = {};
        for (int p = 0; p < pieces; p++) {
            nv_bar_wait(full + h, round & 1);
            __syncwarp();
            const int at = h * SB, late = SL == 8 ? 0 : (p & 1) * 2;
            unsigned ca[4], cb[T][4];
            nv_words(ca, *(const uint4*)(ring + at + za));
            #pragma unroll
            for (int j = 0; j < T; j++) nv_words(cb[j], *(const uint4*)(ring + at + zb + j * 512));
            #pragma unroll
            for (int C = 0; C < SL / 2; C++) {
                unsigned a[2][4], b[T][2][4];
                #pragma unroll
                for (int i = 0; i < 2; i++) nv_ldm(a[i], oa + at + C * 2048 + i * 256);
                #pragma unroll
                for (int i = 0; i < 2 * T; i++) nv_ldm(b[i >> 1][i & 1], ob + at + C * 2048 + i * 256);
                const unsigned xa = late ? ca[(2 + C) & 3] : ca[C];
                #pragma unroll
                for (int j = 0; j < T; j++) {
                    const unsigned xb = late ? cb[j][(2 + C) & 3] : cb[j][C];
                    nv_mma<0, 0>(acc[j][0][0], a[0], b[j][0], xa, xb); nv_mma<0, 1>(acc[j][0][1], a[0], b[j][0] + 2, xa, xb);
                    nv_mma<0, 2>(acc[j][0][2], a[0], b[j][1], xa, xb); nv_mma<0, 3>(acc[j][0][3], a[0], b[j][1] + 2, xa, xb);
                    nv_mma<1, 0>(acc[j][1][0], a[1], b[j][0], xa, xb); nv_mma<1, 1>(acc[j][1][1], a[1], b[j][0] + 2, xa, xb);
                    nv_mma<1, 2>(acc[j][1][2], a[1], b[j][1], xa, xb); nv_mma<1, 3>(acc[j][1][3], a[1], b[j][1] + 2, xa, xb);
                }
            }
            // every read of the piece went into these sums
            unsigned seen = 0;
            #pragma unroll
            for (int j = 0; j < T; j++) seen |= __float_as_uint(acc[j][0][0][0]) | __float_as_uint(acc[j][1][2][0]);
            nv_hand_back(empty + h, seen, K & 255);
            if (++h == NB) { h = 0; round++; }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int r = ti * 128 + wa + (i >> 1) * 16 + g + 8 * (i & 1);
            if (r >= N) continue;
            const float rs = rowScale[r] * xScale;
            #pragma unroll
            for (int j = 0; j < 8 * T; j++) {
                const int tok = tj * GB * 64 + wb + (j >> 1) * 8 + q * 2 + (j & 1);
                if (tok >= M) continue;
                nv_out(y + (size_t)tok * ldy + r, acc[j >> 3][i >> 1][(j >> 1) & 3][2 * (i & 1) + (j & 1)] * rs, accum);
            }
        }
    }
}
// A prompt's tokens, most of them. One block an SM takes tiles of 128 rows of W by 256 tokens in turn, so blocks at work
// together share their rows of W. Of the last four warps one brings pieces of 128 of K into three buffers by turns; they
// hand their registers to the eight that multiply 64 rows by 64 tokens each and keep 128 sums.
// GLU: a tile is 64 rows of the gate and the same 64 of the other half, and what is left is silu(gate) * up in 4 bits,
// the bits of the plain product and `nv_swiglu` after it. Else rows of W from c1 on go to y1 and from c2 on to y2, there
// a token's next to the last one's.
template <bool GLU>
__device__ __forceinline__ void nv_deal(const unsigned char* W, const unsigned char* SW, const float* rowScale, const unsigned char* X, const unsigned char* SX,
        float* y, float* y1, float* y2, int c1, int c2, unsigned char* codes, unsigned char* scales, int K, int N, int M, int ldy, int accum, float xScale, float gs) {
    extern __shared__ __align__(128) unsigned char ring[];
    __shared__ __align__(8) unsigned long long full[3], empty[3];
    // shared: three buffers of [6 groups][4 slices][64 lines][16 B], then two of the groups' scales, a row of 16 B a
    // line for a step of 256: two pieces share them, and of three pieces at hand only two have scales of their own
    const int WP = 8, GS = 4096, SB = 6 * GS, SCALES = 3 * SB;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3, l = lane & 7, m = lane >> 3;
    const int steps = K / 256, ffn = N / 2, ta = GLU ? ffn / 64 : (N + 127) / 128, tb = (M + 255) / 256, tiles = ta * tb, pieces = steps * 2;
    if (!threadIdx.x) for (int i = 0; i < 3; i++) { nv_bar_init(full + i, 1); nv_bar_init(empty + i, WP); }
    __syncthreads();
    int h = 0;
    unsigned round = 0, turn = 0;   // buffers filled three by three, and steps
    if (warp >= WP) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (warp > WP || lane) return;
        for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
            const int ti = tile / tb, tj = tile % tb;
            int group[6], groups = 0;
            for (int i = 0; i < 6; i++) {
                group[i] = i > 1 ? tj * 4 + i - 2 : GLU ? ti + i * (ffn / 64) : ti * 2 + i;
                if (group[i] * 64 >= (i < 2 ? N : M)) group[i] = -1; else groups++;
            }
            for (int p = 0; p < pieces; p++) {
                if (round) nv_bar_wait(empty + h, (round - 1) & 1);
                nv_bar_expect(full + h, groups * (p & 1 ? GS : GS + 1024));
                for (int i = 0; i < 6; i++) {
                    if (group[i] < 0) continue;
                    nv_bulk(ring + h * SB + i * GS, (i < 2 ? W : X) + ((size_t)group[i] * steps * 8 + p * 4) * 1024, 4096, full + h);
                    if (!(p & 1)) nv_bulk(ring + SCALES + ((turn & 1) * 6 + i) * 1024, (i < 2 ? SW : SX) + ((size_t)group[i] * steps + p / 2) * 1024, 1024, full + h);
                }
                turn += p & 1;
                if (++h == 3) { h = 0; round++; }
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    const unsigned none = K & 255;
    // rows of W: two times 32, one after the other or one of each half; tokens: two times 32
    const int half = warp & 1, a0 = GLU ? half * 512 : half * GS, a1 = GLU ? GS : 512, b0 = (2 + (warp >> 1)) * GS;
    const unsigned oa = nv_sh(ring) + a0 + (m >> 1) * 1024 + (l + (m & 1) * 8) * 16, ob = nv_sh(ring) + b0 + (m & 1) * 1024 + (l + (m >> 1) * 8) * 16;
    const int za = SCALES + (GLU ? half * 512 : half * 1024) + (q * 8 + g) * 16, z1 = GLU ? 1024 : 512, zb = SCALES + (2 + (warp >> 1)) * 1024 + (q * 8 + g) * 16;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int ti = tile / tb, tj = tile % tb;
        float acc[2][2][2][4][4] = {};
        for (int p = 0; p < pieces; p++) {
            nv_bar_wait(full + h, round & 1);
            __syncwarp();
            const int at = h * SB, zt = (turn & 1) * 6 * 1024, late = (p & 1) * 2;
            unsigned ca[2][4], cb[2][4];
            #pragma unroll
            for (int j = 0; j < 2; j++) { nv_words(ca[j], *(const uint4*)(ring + zt + za + j * z1)); nv_words(cb[j], *(const uint4*)(ring + zt + zb + j * 512)); }
            #pragma unroll
            for (int C = 0; C < 2; C++) {
                unsigned a[2][2][4], b[2][2][4];
                #pragma unroll
                for (int j = 0; j < 4; j++) { nv_ldm(a[j >> 1][j & 1], oa + at + C * 2048 + (j >> 1) * a1 + (j & 1) * 256); nv_ldm(b[j >> 1][j & 1], ob + at + C * 2048 + j * 256); }
                #pragma unroll
                for (int r = 0; r < 2; r++)
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const unsigned xa = late ? ca[r][2 + C] : ca[r][C], xb = late ? cb[j][2 + C] : cb[j][C];
                        auto& A = acc[r][j];
                        nv_mma<0, 0>(A[0][0], a[r][0], b[j][0], xa, xb); nv_mma<0, 1>(A[0][1], a[r][0], b[j][0] + 2, xa, xb);
                        nv_mma<0, 2>(A[0][2], a[r][0], b[j][1], xa, xb); nv_mma<0, 3>(A[0][3], a[r][0], b[j][1] + 2, xa, xb);
                        nv_mma<1, 0>(A[1][0], a[r][1], b[j][0], xa, xb); nv_mma<1, 1>(A[1][1], a[r][1], b[j][0] + 2, xa, xb);
                        nv_mma<1, 2>(A[1][2], a[r][1], b[j][1], xa, xb); nv_mma<1, 3>(A[1][3], a[r][1], b[j][1] + 2, xa, xb);
                    }
            }
            // four sums that every read of the piece went into
            nv_hand_back(empty + h, __float_as_uint(acc[0][0][0][0][0]) | __float_as_uint(acc[0][0][1][2][0]) | __float_as_uint(acc[1][1][0][0][0]) | __float_as_uint(acc[1][1][1][2][0]), none);
            turn += p & 1;
            if (++h == 3) { h = 0; round++; }
        }
        const int tok0 = tj * 256 + (warp >> 1) * 64 + q * 2;
        // the value of row 16 (k >> 1) + 8 (k & 1) + g of half r, token 8 (j >> 1) + (j & 1) + tok0
        auto sum = [&](int r, int k, int j) { return acc[r][j >> 3][k >> 1][(j >> 1) & 3][2 * (k & 1) + (j & 1)]; };
        if (!GLU) {
            // what is added to is read 32 values at a time: a read after each write would wait for every one of them
            #pragma unroll
            for (int k = 0; k < 8; k += 2) {
                float old[2][16], rs[2], *o[2]; int r[2], ld[2];
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    r[e] = ti * 128 + half * 64 + (k >> 1) * 16 + g + 8 * e;
                    rs[e] = r[e] < N ? rowScale[r[e]] * xScale : 0;
                    o[e] = r[e] < c1 ? y + r[e] : r[e] < c2 ? y1 + (r[e] - c1) : y2 + (r[e] - c2);
                    ld[e] = r[e] < c1 ? ldy : r[e] < c2 ? c2 - c1 : N - c2;
                    #pragma unroll
                    for (int j = 0; j < 16; j++) { const int tok = tok0 + (j >> 1) * 8 + (j & 1); old[e][j] = accum && r[e] < N && tok < M ? o[e][(size_t)tok * ld[e]] : 0; }
                }
                #pragma unroll
                for (int e = 0; e < 2; e++)
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        const int tok = tok0 + (j >> 1) * 8 + (j & 1);
                        const float v = sum(k >> 2, k & 3 | e, j) * rs[e];
                        if (r[e] < N && tok < M) o[e][(size_t)tok * ld[e]] = accum ? old[e][j] + v : v;
                    }
            }
        } else {
            // per lane two values of each of 32 groups (16 tokens x 2 times 16 rows) that share a scale. E4M3 keeps the
            // order of values, so a group's scale is the largest of its lanes' own: four to a word, halved and
            // brought together again among the eight lanes. The codes, a byte a group, are transposed the same way.
            float v[32][2]; unsigned big[8] = {}, code[8] = {};
            const int r = ti * 64 + half * 32;
            float rs[2][4];
            #pragma unroll
            for (int k = 0; k < 8; k++) rs[k >> 2][k & 3] = rowScale[(k >> 2) * ffn + r + g + 8 * (k & 3)] * xScale;
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    const int kk = (j >> 4) * 2 + k;
                    const float a = sum(0, kk, j & 15) * rs[0][kk], b = sum(1, kk, j & 15) * rs[1][kk];
                    v[j][k] = a / (1.f + expf(-a)) * b;
                }
            }
            #pragma unroll
            for (int j = 0; j < 32; j += 2) {
                unsigned short sc;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(sc) : "f"(fmaxf(fabsf(v[j + 1][0]), fabsf(v[j + 1][1])) * gs * (1.f / 6)), "f"(fmaxf(fabsf(v[j][0]), fabsf(v[j][1])) * gs * (1.f / 6)));
                big[j >> 2] |= (unsigned)sc << 8 * (j & 2);
            }
            auto most = [](unsigned a, unsigned b) { unsigned d = ((a | 0x80808080u) - b) & 0x80808080u, k = (d >> 7) * 255u; return (a & k) | (b & ~k); };
            // after a round of e lanes apart a lane answers for the words whose bit e is its own
            #pragma unroll
            for (int e = 4; e; e >>= 1)
                #pragma unroll
                for (int w = 0; w < e; w++) {
                    const unsigned a = big[w], b = big[w + e], in = __shfl_xor_sync(~0u, g & e ? a : b, 4 * e);
                    big[w] = most(g & e ? b : a, in);
                }
            #pragma unroll
            for (int e = 1; e < 8; e *= 2)
                #pragma unroll
                for (int w = 0; w < e; w++) {
                    const unsigned a = big[w], in = __shfl_xor_sync(~0u, a, 4 * e);
                    big[w] = g & e ? in : a; big[w + e] = g & e ? a : in;
                }
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                unsigned b = big[j >> 2] >> 8 * (j & 3) & 127; if (!b) b = 1;
                const float f = gs / nv_ue4m3(b);
                unsigned short c;
                asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u16.u8 %0, q;}" : "=h"(c) : "f"(v[j][1] * f), "f"(v[j][0] * f));
                code[j >> 2] |= (c & 255u) << 8 * (j & 3);
            }
            #pragma unroll
            for (int e = 4; e; e >>= 1)
                #pragma unroll
                for (int w = 0; w < 8; w++) if (!(w & e)) {
                    const unsigned a = code[w], b = code[w + e], in = __shfl_xor_sync(~0u, g & e ? a : b, 4 * e);
                    code[w] = g & e ? in : a; code[w + e] = g & e ? b : in;
                }
            // now word w is lane w's part of groups 4 g to 4 g + 3
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const int j = 4 * g + n, tok = tok0 + (j >> 1 & 7) * 8 + (j & 1), at = r / 16 + (j >> 4);
                unsigned lo = 0, hi = 0, b = big[g] >> 8 * n & 127;
                #pragma unroll
                for (int w = 0; w < 8; w++) { const unsigned c = code[w] >> 8 * n; lo |= (c & 15) << 4 * w; hi |= (c >> 4 & 15) << 4 * w; }
                if (tok >= M) continue;
                const size_t st = (size_t)(tok / 64) * (ffn / 256) + at / 16;
                ((uint2*)(codes + (st * 8 + at % 16 / 2) * 1024 + tok % 64 * 16))[at & 1] = make_uint2(lo, hi);
                scales[st * 1024 + tok % 64 * 16 + at % 16] = b ? b : 1;
            }
        }
    }
}
#define NV_WIDE const unsigned char* W, const unsigned char* SW, const float* rowScale, const unsigned char* X, const unsigned char* SX
extern "C" __global__ void __maxnreg__(168) nv4_gemm_256(NV_WIDE, float* y, float* y1, float* y2, int K, int N, int M, int ldy, int accum, float xScale, int c1, int c2) {
    nv_deal<false>(W, SW, rowScale, X, SX, y, y1, y2, c1, c2, 0, 0, K, N, M, ldy, accum, xScale, 0); }
extern "C" __global__ void __maxnreg__(168) nv4_gemm_glu(NV_WIDE, unsigned char* codes, unsigned char* scales, int K, int N, int M, float xScale, float gs) {
    nv_deal<true>(W, SW, rowScale, X, SX, 0, 0, 0, 0, 0, codes, scales, K, N, M, 0, 0, xScale, gs); }
// `_h`: f16 out, no `accum`
#define NV_GEMM(NAME, Y, GB, SL, NB) \
extern "C" __global__ void __launch_bounds__(32 * 17, 1) NAME(const unsigned char* W, const unsigned char* SW, const float* rowScale, \
        const unsigned char* X, const unsigned char* SX, Y* y, int K, int N, int M, int ldy, int accum, float xScale) { \
    nv_prompt<Y, GB, SL, NB>(W, SW, rowScale, X, SX, y, K, N, M, ldy, accum, xScale); }
NV_GEMM(nv4_gemm, float, 2, 8, 2)
NV_GEMM(nv4_gemm_wide, float, 4, 4, 3)
NV_GEMM(nv4_gemm_wide_h, __half, 4, 4, 3)

// Asks for `n` lines of 128 bytes of a weight's codes, the i-th such share, and of its scales to be in the L2.
__device__ __forceinline__ void nv_ahead(const unsigned char* c, const unsigned char* s, size_t i, int n) {
    for (int l = 0; l < n; l++) asm volatile("prefetch.global.L2 [%0];" :: "l"(c + (i * n + l) * 128));
    for (int l = 0; l < n; l += 8) asm volatile("prefetch.global.L2 [%0];" :: "l"(s + (i * n + l) * 16));
}
// 16 rows of W a block, a warp for a part of K. The four lanes of a quad take four slices of the
// same row; which value sits in which column of the tensor unit is free as long as both operands
// agree, so a lane keeps its 32 values as they lie in memory. e2m1 x ue4m3 x 2^-7 is exact in f16.
// The products of a tile's sixteen rows with the activations at hand, for a slice of 32 values a lane.
template <int MT>
__device__ __forceinline__ void nv_tile(float (*to)[4], const unsigned (*pa)[4], const unsigned short* ps, const unsigned (*rx)[4][4]) {
    __half2 f[2][2];
    #pragma unroll
    for (int r = 0; r < 2; r++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float v = __uint_as_float((unsigned)(ps[r] >> (8 * h) & 255) << 20) * 0x1p127f;
            f[r][h] = __float2half2_rn(v);
        }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned a[2][2];
        #pragma unroll
        for (int r = 0; r < 2; r++)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                // two codes s ee m to f16 pairs of value x 2^-14: the exponent field takes ee, so 0.5 is a subnormal
                unsigned c = pa[r][j >> 1] >> (8 * (2 * (j & 1) + h)) & 255;
                unsigned u = ((c * 0x00200200u) & 0x0E000E00u) | ((c * 0x01001000u) & 0x80008000u);
                __half2 v; *(unsigned*)&v = u;
                v = __hmul2(v, f[r][j >> 2]);
                a[r][h] = *(unsigned*)&v;
            }
        #pragma unroll
        for (int t = 0; t < MT; t++) {
            float* d = to[t];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a[0][0]), "r"(a[1][0]), "r"(a[0][1]), "r"(a[1][1]), "r"(rx[t][j >> 1][2 * (j & 1)]), "r"(rx[t][j >> 1][2 * (j & 1) + 1]));
        }
    }
}
// A row's result, the same operations wherever its sum was made.
__device__ __forceinline__ void nv_put(float* o, float old, float v, float scale, int accum) { *o = accum ? __fmaf_rn(v, scale * 128.f, old) : v * (scale * 128.f); }
// K is cut into S parts, summed one by one from zero. The parts of all tiles of 128 rows, in order, are dealt to
// blocks of `nv_ring`, `per` a block; a block's parts of a tile are added in order, then the blocks' sums.
// One to a few rows: a block takes 16 weight rows, a warp a part of K, and the sums are added as `nv_ring` adds them.
template <bool GLU>
__device__ __forceinline__ void nv_few(const unsigned char* W, const unsigned char* SW, const float* rowScale, const __half* x, float* y, __half* act,
        const unsigned char* W2, const unsigned char* SW2, int K, int N, int M, int ldy, int accum, int S, int per) {
    __shared__ float part[17][32][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, q = lane & 3, steps = K / 256, r0 = blockIdx.x * (GLU ? 8 : 16), in = r0 % NV_GL, end = 2 * ((warp + 1) * steps / S);
    // the second eight rows are the next ones, or the up rows that go with the first; `off`: lines of 16 B between them
    const int apart = GLU ? N / 2 : 8;
    const size_t grp = (size_t)(r0 / NV_GL) * steps, off = GLU ? (size_t)(apart / NV_GL) * steps * NV_GL : 8;
    struct Piece { unsigned a[2][4], x[1][4][4]; unsigned short s[2]; };
    // `what`: 1 the weights, 2 the activations, 3 both
    auto load = [&](Piece& p, int it, int what) {
        int st = it >> 1, sl = (it & 1) * 4 + q;
        if (what & 1) {
            const unsigned char *c = W + ((grp + st) * 8 + sl) * NV_GL * 16 + (in + g) * 16, *z = SW + (grp + st) * NV_GL * 16 + (in + g) * 16 + sl * 2;
            #pragma unroll
            for (int i = 0; i < 2; i++) { nv_words(p.a[i], *(const uint4*)(c + i * off * (GLU ? 128 : 16))); p.s[i] = *(const unsigned short*)(z + i * off * 16); }
        }
        if (what & 2) {
            const uint4* v = (const uint4*)(x + (size_t)g * K + st * 256 + sl * 32);
            #pragma unroll
            for (int i = 0; i < 4; i++) nv_words(p.x[0][i], g < M ? v[i] : make_uint4(0, 0, 0, 0));
        }
    };
    float acc[1][4] = {};
    Piece cur, nxt;
    int it = 2 * (warp * steps / S);
#if OVERLAPS
    // the first weights are on their way while the launch before this one ends
    LET_NEXT_START();
    load(cur, it, 1);
    WAIT_FOR_LAST();
    AFTER_WAIT(x);
    load(cur, it, 2);
#else
    load(cur, it, 3);
#endif
    for (; it < end; it++) {
        // the next piece is always set: with it left undefined after the last step, the compiler
        // dropped three quarters of a load
        if (it + 1 < end) load(nxt, it + 1, 3); else nxt = cur;
        nv_tile<1>(acc, cur.a, cur.s, cur.x);
        cur = nxt;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) part[warp][lane][i] = acc[0][i];
    __syncthreads();
    if (warp) return;
    if (GLU) { const int b = blockIdx.x - gridDim.x / 4 * 3; if (b >= 0) nv_ahead(W2, SW2, (size_t)b * 32 + lane, 4); }
    float v[4] = {}, sum[4] = {};
    int left[2] = {per - r0 / 128 * S % per, per - (r0 + apart) / 128 * S % per};
    for (int s = 0; s < S; s++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (!left[i >> 1]) { v[i] += sum[i]; sum[i] = 0; }
            sum[i] += part[s][lane][i];
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) { if (!left[i]) left[i] = per; left[i]--; }
    }
    if (GLU) {
        // as `nv_put` and `nv_swiglu` have it
        const float sg = rowScale[r0 + g], su = rowScale[apart + r0 + g];
        #pragma unroll
        for (int i = 0; i < 2; i++) if (2 * q + i < M) {
            const float t = (v[i] + sum[i]) * (sg * 128.f), u = (v[i + 2] + sum[i + 2]) * (su * 128.f);
            act[(size_t)(2 * q + i) * apart + r0 + g] = nv_h(t / (1.f + expf(-t)) * u);
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int tok = 2 * q + (i & 1), r = r0 + g + 8 * (i >> 1);
        if (tok >= M || r >= N) continue;
        float* o = y + (size_t)tok * ldy + r;
        nv_put(o, accum ? *o : 0, v[i] + sum[i], rowScale[r], accum);
    }
}

extern "C" __global__ void __launch_bounds__(32 * 17, 1) nv4_few8(const unsigned char* W, const unsigned char* SW, const float* rowScale, const __half* x, float* y, float4*,
        int K, int N, int M, int ldy, int accum, int S, int per) { nv_few<false>(W, SW, rowScale, x, y, 0, 0, 0, K, N, M, ldy, accum, S, per); }
extern "C" __global__ void __launch_bounds__(32 * 17, 1) nv4_few8_glu(const unsigned char* W, const unsigned char* SW, const float* rowScale, const __half* x, __half* act,
        const unsigned char* W2, const unsigned char* SW2, int K, int N, int M, int S, int per) { nv_few<true>(W, SW, rowScale, x, 0, act, W2, SW2, K, N, M, 0, 0, S, per); }

// One long-lived block an SM. The ninth warp brings pieces of 128 weight rows by 256 of K, and the tokens' activations
// for them, into two halves of shared memory by turns; eight warps take 16 weight rows each. The activations are read
// once for 128 rows, and no warp waits for memory between two pieces. Where a tile is dealt to several blocks, each
// leaves its sum in `P`, and the last one there (counted for each 16 rows, behind the sums) adds them up.
#define NV_RING_BLOCKS 170
template <int MT>
__device__ __forceinline__ void nv_ring(const unsigned char* W, const unsigned char* SW, const float* rowScale, const __half* x, float* y, float4* P,
                                        int K, int N, int M, int ldy, int accum, int S, int per) {
    extern __shared__ __align__(128) unsigned char ring[];
    __shared__ __align__(8) unsigned long long full[2], empty[2];
    const int WP = 8, PIECE = 128 * 128, SCALES = 128 * 16, WB = PIECE + SCALES, SB = WB + MT * 4096;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3, me = blockIdx.x;
    const int steps = K / 256, units = (N + 127) / 128 * S, c0 = me * per, c1 = min(units, c0 + per);
    const int f0 = c0 / S, last = (c1 - 1) / S;
    unsigned* const count = (unsigned*)(P + NV_RING_BLOCKS * 2 * WP * 128);
    if (!threadIdx.x) for (int i = 0; i < 2; i++) { nv_bar_init(full + i, 1); nv_bar_init(empty + i, WP); }
    __syncthreads();
    int tile = f0, st = (c0 - f0 * S) * steps / S;
    const int stop = (c1 - last * S) * steps / S;   // of the last tile
    const unsigned pieces = (last - f0) * steps + stop - st;
    if (warp == WP) {
        if (lane) return;
        // a piece's weights and what its barrier waits for, the activations with them
#define NV_WEIGHTS(h, tile, st) \
            unsigned char* d = ring + h * SB; \
            const int groups = tile * 128 + 64 < N ? 2 : 1; \
            nv_bar_expect(full + h, groups * (WB / 2) + M * 512); \
            for (int i = 0; i < groups; i++) { \
                const size_t at = (size_t)(tile * 2 + i) * steps + st; \
                nv_bulk(d + i * (WB / 2), W + at * (PIECE / 2), PIECE / 2, full + h); \
                nv_bulk(d + i * (WB / 2) + PIECE / 2, SW + at * (SCALES / 2), SCALES / 2, full + h); \
            }
#define NV_ACTIVATIONS(d, h, st) for (int t = 0; t < M; t++) nv_bulk(d + WB + t * 512, x + (size_t)t * K + st * 256, 512, full + h);
        unsigned n = 0;
#if OVERLAPS
        // both halves' weights are on their way while the launch before this one ends, which may still write the activations
        const unsigned early = min(2u, pieces);
        for (int e = 0; e < (int)early; e++) { const int t1 = tile + (st + e) / steps, s1 = (st + e) % steps; NV_WEIGHTS(e, t1, s1) }
        WAIT_FOR_LAST();
        for (; n < early; n++) { NV_ACTIVATIONS(ring + n * SB, n, st) if (++st == steps) { st = 0; tile++; } }
#endif
        for (; n < pieces; n++) {
            const int h = n & 1;
            if (n > 1) nv_bar_wait(empty + h, (n / 2 - 1) & 1);
            NV_WEIGHTS(h, tile, st)
            NV_ACTIVATIONS(d, h, st)
            if (++st == steps) { st = 0; tile++; }
        }
        LET_NEXT_START();
        return;
    }
    // where a value of `acc` belongs
    auto tok = [&](int k) { return 8 * (k >> 2) + 2 * q + (k & 1); };
    auto row = [&](int t, int k) { return t * 128 + warp * 16 + g + 8 * ((k >> 1) & 1); };
    // what the end of a tile needs from memory is asked for a tile ahead
    struct End { float scale[2], old[4 * MT]; };
    auto ask = [&](End& e, int t) {
        #pragma unroll
        for (int h = 0; h < 2; h++) e.scale[h] = row(t, 2 * h) < N ? rowScale[row(t, 2 * h)] : 0;
        #pragma unroll
        for (int k = 0; k < 4 * MT; k++) e.old[k] = accum && tok(k) < M && row(t, k) < N ? y[(size_t)tok(k) * ldy + row(t, k)] : 0;
    };
    auto put = [&](const End& e, int t, const float* v) {
        #pragma unroll
        for (int k = 0; k < 4 * MT; k++) if (tok(k) < M && row(t, k) < N) nv_put(y + (size_t)tok(k) * ldy + row(t, k), e.old[k], v[k], e.scale[(k >> 1) & 1], accum);
    };
    auto slot = [&](int b, bool second) { return P + ((size_t)(b * 2 + second) * WP + warp) * 128 + lane; };
    End now, next, first;
    WAIT_FOR_LAST();   // for `y`, `P` and the counts
    ask(now, tile);
    if (tile < last) ask(next, tile + 1); else next = now;
    float acc[1][MT][4] = {}, sum[4 * MT] = {};
    const int in = (warp & 3) * 16 + g;
    int part = c0 - f0 * S, cut = (part + 1) * steps / S;
    for (unsigned n = 0; n < pieces; n++) {
        const int h = n & 1;
        nv_bar_wait(full + h, (n / 2) & 1);
        __syncwarp();
        const unsigned char *d = ring + h * SB, *w = d + (warp >> 2) * (WB / 2);
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const int sl = half * 4 + q;
            unsigned a[2][4], xr[MT][4][4];
            unsigned short z[2];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                nv_words(a[i], *(const uint4*)(w + sl * 1024 + (in + 8 * i) * 16));
                z[i] = *(const unsigned short*)(w + PIECE / 2 + (in + 8 * i) * 16 + sl * 2);
            }
            #pragma unroll
            for (int i = 0; i < MT; i++)
                #pragma unroll
                for (int k = 0; k < 4; k++) nv_words(xr[i][k], ((const uint4*)(d + WB + (g + 8 * i) * 512 + sl * 64))[k]);
            nv_tile<MT>(acc[0], a, z, xr);
        }
        // every read of the piece went into the sums
        unsigned seen = 0;
        #pragma unroll
        for (int i = 0; i < MT; i++) seen |= __float_as_uint(acc[0][i][0]);
        nv_hand_back(empty + h, seen, K & 255);
        if (++st != cut) continue;
        #pragma unroll
        for (int k = 0; k < 4 * MT; k++) { sum[k] += acc[0][k >> 2][k & 3]; acc[0][k >> 2][k & 3] = 0; }
        cut = (++part + 1) * steps / S;
        if (part != S && !(tile == last && st == stop)) continue;
        // a tile that is whole here goes to y, a share of one to P
        if (part != S || (tile == f0 && c0 != f0 * S)) {
            float4* o = slot(me, tile != f0);
            #pragma unroll
            for (int t = 0; t < MT; t++) o[32 * t] = make_float4(sum[4 * t], sum[4 * t + 1], sum[4 * t + 2], sum[4 * t + 3]);
            if (tile == f0) first = now;
        } else {
            #pragma unroll
            for (int k = 0; k < 4 * MT; k++) sum[k] = 0.f + sum[k];
            put(now, tile, sum);
        }
        if (part != S) break;
        #pragma unroll
        for (int k = 0; k < 4 * MT; k++) sum[k] = 0;
        st = 0; part = 0; cut = steps / S;
        if (++tile > last) break;
        now = next;
        if (tile < last) ask(next, tile + 1);
    }
    const bool open = c1 != (last + 1) * S, shared[2] = {c0 != f0 * S || (f0 == last && open), f0 != last && open};
    if (!shared[0] && !shared[1]) return;
    int b0[2], b1[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) { const int t = i ? last : f0; b0[i] = t * S / per; b1[i] = (t * S + S - 1) / per; }
    __threadfence();
    __syncwarp();
    unsigned mine = 0;
    if (!lane)
        #pragma unroll
        for (int i = 0; i < 2; i++) if (shared[i]) {
            unsigned* c = count + (i ? last : f0) * WP + warp;
            if ((int)atomicAdd(c, 1u) == b1[i] - b0[i]) { *c = 0; mine |= 1u << i; }
        }
    mine = __shfl_sync(~0u, mine, 0);
    if (!mine) return;
    __threadfence();
    #pragma unroll
    for (int i = 0; i < 2; i++) if (mine >> i & 1) {
        const int t = i ? last : f0;
        float v[4 * MT] = {};
        for (int b = b0[i]; b <= b1[i]; b++) {
            const float4* o = slot(b, b * per / S != t);
            #pragma unroll
            for (int k = 0; k < MT; k++) { float4 f = o[32 * k]; v[4 * k] += f.x; v[4 * k + 1] += f.y; v[4 * k + 2] += f.z; v[4 * k + 3] += f.w; }
        }
        put(i ? now : first, t, v);
    }
}
#define NV_RING(NAME, MT) \
extern "C" __global__ void __launch_bounds__(32 * 9, 1) NAME(const unsigned char* W, const unsigned char* SW, const float* rowScale, const __half* x, float* y, float4* P, \
        int K, int N, int M, int ldy, int accum, int S, int per) { nv_ring<MT>(W, SW, rowScale, x, y, P, K, N, M, ldy, accum, S, per); }
NV_RING(nv4_ring8, 1)
NV_RING(nv4_ring16, 2)
NV_RING(nv4_ring24, 3)
NV_RING(nv4_ring32, 4)
"#;
