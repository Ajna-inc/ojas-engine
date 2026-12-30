//! Whole stretches of a decode step between two matmuls, for the one to sixteen rows of a plain step
//! or a verify: what comes out of the layer's input projection goes in, the quantised input of its
//! output projection comes out. Both take the rows of one sequence straight from the fused
//! projection's output, `rs` floats apart, and give a row the same bits however many run together.
//!
//! | entry | stands for | grid, block |
//! |---|---|---|
//! | `gdn_step`      | `q35_unpack4`, `ssm_ab`, `conv1d_prefill`, `deltanet_fused`, `pq_gated_rmsnorm_quant2` | `[heads]`, 1024 |
//! | `gdn_step_keep` | the same for rows that may be taken back: they are kept beside the state, which is written every few launches | as above |
//! | `gdn_step_q4`, `gdn_step_keep_q4` | the same with a sigmoid on the gate and either order of the last two rows of the projection (`mode`): the Qwen4 family's | as above |
//! | `gdn_step_settle` | the write of the kept rows into the state | as above |
//! | `q35_attn_step_h` | `q35_unpack4`, `q35_qk_prep_h`, `q35_attn_256_h`, `q35_attn_merge`, `pq_gate_quant2` | `[ceil(M / R), kv heads, splits]`, R <= 4 rows of 32 * group |
//! | `step_norm_quant` | `pq_rmsnorm_quant2` | `[M]`, d / 8 threads |
//! | `q35_rope_rows` | the rope angles in `q35_qk_prep_h`, once a step | 1-D over 32 M |
//!
//! Work that needs all blocks (the convolution's taps, which every block reads before one may
//! shift them; the merge of the attention's splits) is done by the last block to get there. `cnt`
//! counts them; it is zero between launches.

/// The parts of other families' sources used here.
pub fn shared() -> String {
    use super::part;
    [
        super::pq::quantisers(),
        part(super::qwen35::BODY, "// cpu_ssm::mrope_sel", "// Gated-attention prologue").to_string(),
        part(super::qwen35::BODY, "#define QA_BK 32", "template <int HD, class KVT>").to_string(),
    ].join("\n")
}

/// Floats that `gdn_step_keep` keeps for a value head, and the rows it has room for.
pub const KEPT: usize = KEPT_ROWS * (2 * 128 + 1) + (KEPT_ROWS + 3) * 3 * 128;
pub const KEPT_ROWS: usize = 16;

pub const BODY: &str = r#"
#define GS_ROWS 16
// The sums over the warp of s[0..3], sum c in the lanes with lane % 4 == c.
__device__ __forceinline__ float gs_fold(const float (&s)[4]) {
    const unsigned lane = threadIdx.x & 31u;
    const bool b0 = lane & 1u, b1 = lane & 2u;
    const float u = (b0 ? s[1] : s[0]) + __shfl_xor_sync(0xffffffffu, b0 ? s[0] : s[1], 1);
    const float w = (b0 ? s[3] : s[2]) + __shfl_xor_sync(0xffffffffu, b0 ? s[2] : s[3], 1);
    float x = (b1 ? w : u) + __shfl_xor_sync(0xffffffffu, b1 ? u : w, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    return x + __shfl_xor_sync(0xffffffffu, x, 16);
}
// A row's update of a lane's state: decay by `g`, then the unit key times column c's error.
__device__ __forceinline__ void gs_decay(float (&ls)[4][4], float g) {
    #pragma unroll
    for (int c = 0; c < 4; c++)
        #pragma unroll
        for (int j = 0; j < 4; j++) ls[c][j] = ls[c][j] * g;
}
__device__ __forceinline__ void gs_learn(float (&ls)[4][4], const float (&k)[4], float4 d) {
    const float e[4] = {d.x, d.y, d.z, d.w};
    #pragma unroll
    for (int c = 0; c < 4; c++)
        #pragma unroll
        for (int j = 0; j < 4; j++) ls[c][j] = fmaf(k[j], e[c], ls[c][j]);
}
// What a value head keeps of up to GS_ROWS rows fed since its state was last written, in floats: a
// row's unit key and its columns' errors, S each; the decays; the taps before the first of them and
// then every row's inputs, 3 S (q, k, v) a line. All of it is the head's own, the key head's too.
#define GS_KEPT (GS_ROWS * (2 * 128 + 1) + (GS_ROWS + 3) * 3 * 128)

// A block has one value head: its 128 x 128 state in registers, four columns a warp. The
// convolution of a key head is done by each of the value heads that share it.
// KEEP: the state is read as it was some rows ago, brought up to date by the kept rows
// (seg[4] of them), and the new rows' updates are kept in their turn; it is written only when
// there would be no room for them (seg[5]). The taps are in `cstate` at first (seg[6]), then kept.
// Where kept rows lie: a line of `row` floats for each one's key and errors, its decay at `kg`; the taps' lines at
// `kx`, those before the first new row from line `taps` on. A slot's new rows may go elsewhere than its last.
struct gs_place { const float *k, *kg, *kx; float *to, *gto, *xto; int row, grow, taps, xat; bool lead; };
__device__ __forceinline__ void gdn_step_body(const bool KEEP, const float* src, float* state, float* cstate, const float* cw, const float* dt,
    const float* a, const float* nw, signed char* hi, signed char* lo, float2* meta, const unsigned* seg, unsigned* cnt, const gs_place& at_,
    int Hk, int Hv, int conv_slot, int ssm_slot, float eps, int mode) {
    constexpr int S = 128, K = 4, taps = K - 1;
    __shared__ __align__(16) float cv[GS_ROWS][3 * S];      // a row's q, k and v after the convolution
    __shared__ __align__(16) float room[GS_ROWS][2 * S];    // the kept rows; then the new rows' answers and errors
    __shared__ float gb[GS_ROWS][2], og[GS_ROWS];
    const int M = (int)(seg[1] - seg[0]), h = blockIdx.x, hk = h % Hk, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_ch = (2 * Hk + Hv) * S, nz = Hv * S, rs = n_ch + nz + 2 * Hv;
    const int P = KEEP ? (int)seg[4] : 0, at = KEEP && !seg[5] ? P : 0;      // kept rows; where the new ones go
    const bool write = KEEP && seg[5], fresh = !KEEP || seg[6];
    cstate += (long long)seg[2] * conv_slot;
    float* sb = state + (long long)seg[2] * ssm_slot + (long long)(h * S + warp * 4) * S;
    float ls[4][4];
    #pragma unroll
    for (int c = 0; c < 4; c++)
        #pragma unroll
        for (int j = 0; j < 4; j++) ls[c][j] = sb[c * S + j * 32 + lane];
    if (KEEP) {
        #pragma unroll
        for (int i = 0; i < 2 * GS_ROWS * S / 1024; i++) {
            const int e = i * 1024 + tid;
            if (e < P * 2 * S) room[0][e] = at_.k[e / (2 * S) * at_.row + e % (2 * S)];
        }
        if (tid < P) og[tid] = at_.kg[tid * at_.grow];
    }

    float ring[taps];
    int c = 0;
    if (tid < 3 * S) {
        const int part = tid / S, r = tid % S;
        c = (part == 0 ? hk : part == 1 ? Hk + hk : 2 * Hk + h) * S + r;
        float w[K];
        #pragma unroll
        for (int j = 0; j < K; j++) w[j] = cw[c * K + j];
        #pragma unroll
        for (int j = 0; j < taps; j++) ring[j] = fresh ? cstate[j * n_ch + c] : at_.kx[(at_.taps + j) * 3 * S + tid];
        // all rows' loads at once, held in shared memory until their turn
        #pragma unroll
        for (int t = 0; t < GS_ROWS; t++) if (t < M) cv[t][tid] = src[(long long)t * rs + c];
        if (KEEP && at_.lead)
            #pragma unroll
            for (int j = 0; j < taps; j++) at_.xto[j * 3 * S + tid] = ring[j];
        #pragma unroll 1
        for (int t = 0; t < M; t++) {
            const float xin = cv[t][tid];
            float acc = w[taps] * xin;
            #pragma unroll
            for (int j = 0; j < taps; j++) acc += w[j] * ring[j];
            #pragma unroll
            for (int j = 0; j + 1 < taps; j++) ring[j] = ring[j + 1];
            ring[taps - 1] = xin;
            cv[t][tid] = acc / (1.0f + expf(-acc));
            if (KEEP) at_.xto[(taps + at_.xat + t) * 3 * S + tid] = xin;
        }
        // a value head's taps are this block's alone
        if (!KEEP && part == 2)
            #pragma unroll
            for (int j = 0; j < taps; j++) cstate[j * n_ch + c] = ring[j];
    } else if (tid - 3 * S < M) {
        const int t = tid - 3 * S;
        const float* row = src + (long long)t * rs + n_ch + nz;
        // the rows after the values: alpha then beta, or with `mode & 2` beta then alpha
        const float x = row[(mode & 2) ? Hv + h : h] + dt[h], sp = x > 20.0f ? x : logf(1.0f + expf(x));
        gb[t][0] = expf(sp * a[h]); gb[t][1] = 1.0f / (1.0f + expf(-row[(mode & 2) ? h : Hv + h]));
    }
    __syncthreads();
    // the key head's have been read by all that share it when the last of them is here
    __shared__ int last;
    unsigned seen = 0u;
    if (!KEEP && tid == 0) { __threadfence(); seen = atomicAdd(cnt + hk, 1u); }
    // q and k to unit length, a warp each, q with the 1 / sqrt(S) of the answer
    if (warp < 2 * M) {
        const int t = warp >> 1, isk = warp & 1;
        float* x = cv[t] + isk * S + lane;
        float v[4], ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) { v[j] = x[32 * j]; ss += v[j] * v[j]; }
        const float n = rsqrtf(warp_all_sum(ss) + eps) * (isk ? 1.0f : rsqrtf((float)S));
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            x[32 * j] = v[j] * n;
            if (KEEP && isk) at_.to[(at + t) * at_.row + 32 * j + lane] = v[j] * n;
        }
        if (KEEP && isk && lane == 0) at_.gto[(at + t) * at_.grow] = gb[t][0];
    }
    if (KEEP) {
        #pragma unroll 1
        for (int t = 0; t < P; t++) {
            float k[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) k[j] = room[t][32 * j + lane];
            gs_decay(ls, og[t]);
            gs_learn(ls, k, *(const float4*)&room[t][S + warp * 4]);
        }
        if (write)
            #pragma unroll
            for (int c = 0; c < 4; c++)
                #pragma unroll
                for (int j = 0; j < 4; j++) sb[c * S + j * 32 + lane] = ls[c][j];
    }
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < M; t++) {
        float qv[4], kv[4], y[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) { qv[j] = cv[t][j * 32 + lane]; kv[j] = cv[t][S + j * 32 + lane]; }
        gs_decay(ls, gb[t][0]);
        #pragma unroll
        for (int c = 0; c < 4; c++) y[c] = ls[c][0] * kv[0] + ls[c][1] * kv[1] + ls[c][2] * kv[2] + ls[c][3] * kv[3];
        const float sk = gs_fold(y);
        if (lane < 4) room[t][S + warp * 4 + lane] = (cv[t][2 * S + warp * 4 + lane] - sk) * gb[t][1];
        __syncwarp();
        gs_learn(ls, kv, *(const float4*)&room[t][S + warp * 4]);
        #pragma unroll
        for (int c = 0; c < 4; c++) y[c] = ls[c][0] * qv[0] + ls[c][1] * qv[1] + ls[c][2] * qv[2] + ls[c][3] * qv[3];
        const float a = gs_fold(y);
        if (lane < 4) room[t][warp * 4 + lane] = a;
    }
    if (!KEEP) {
        #pragma unroll
        for (int c = 0; c < 4; c++)
            #pragma unroll
            for (int j = 0; j < 4; j++) sb[c * S + j * 32 + lane] = ls[c][j];
        if (tid == 0) {
            last = seen == (unsigned)((Hv - hk + Hk - 1) / Hk) - 1u;
            if (last) cnt[hk] = 0u;
        }
    }
    __syncthreads();
    if (!KEEP && last && tid < 2 * S)
        #pragma unroll
        for (int j = 0; j < taps; j++) cstate[j * n_ch + c] = ring[j];

    if (KEEP && warp >= GS_ROWS && warp - GS_ROWS < M) {
        const int t = warp - GS_ROWS;
        ((float4*)(at_.to + (at + t) * at_.row + S))[lane] = ((const float4*)(room[t] + S))[lane];
    }
    // the head's norm, gate and quantiser, a warp a row
    if (warp >= M) return;
    const float* x = room[warp];
    const float* z = src + (long long)warp * rs + n_ch + h * S;
    float ss = 0.0f;
    for (int i = lane; i < S; i += 32) { const float v = x[i]; ss += v * v; }
    ss = warp_all_sum(ss);
    const float inv = rsqrtf(ss / (float)S + eps);
    const float4 zq = ((const float4*)z)[lane], wq = ((const float4*)nw)[lane], xq = ((const float4*)x)[lane];
    const float zv[4] = {zq.x, zq.y, zq.z, zq.w}, wv[4] = {wq.x, wq.y, wq.z, wq.w}, xv[4] = {xq.x, xq.y, xq.z, xq.w};
    float v[4];
    #pragma unroll
    for (int e = 0; e < 4; e++) v[e] = xv[e] * inv * wv[e] * (((mode & 1) ? 1.0f : zv[e]) / (1.0f + expf(-zv[e])));
    pq_store_quad<2>(v, true, ((long long)warp * nz + h * S) / 32 + (lane >> 3), hi, lo, meta);
}

extern "C" __global__ void __launch_bounds__(1024) gdn_step(const float* src, float* state, float* cstate, const float* cw, const float* dt,
    const float* a, const float* nw, signed char* hi, signed char* lo, float2* meta, const unsigned* seg, unsigned* cnt,
    int Hk, int Hv, int conv_slot, int ssm_slot, float eps) {
    gdn_step_body(false, src, state, cstate, cw, dt, a, nw, hi, lo, meta, seg, cnt, gs_place{}, Hk, Hv, conv_slot, ssm_slot, eps, 0);
}
extern "C" __global__ void __launch_bounds__(1024) gdn_step_keep(const float* src, float* state, float* cstate, const float* cw, const float* dt,
    const float* a, const float* nw, signed char* hi, signed char* lo, float2* meta, const unsigned* seg, float* kept,
    int Hk, int Hv, int conv_slot, int ssm_slot, float eps) {
    kept += (long long)blockIdx.x * GS_KEPT;
    float *kg = kept + GS_ROWS * 256, *kx = kg + GS_ROWS;
    const gs_place p = {kept, kg, kx, kept, kg, kx, 256, 1, (int)seg[4], seg[5] ? 0 : (int)seg[4], seg[6] || seg[5]};
    gdn_step_body(true, src, state, cstate, cw, dt, a, nw, hi, lo, meta, seg, nullptr, p, Hk, Hv, conv_slot, ssm_slot, eps, 0);
}
// The same with a sigmoid in place of the silu on the gate (mode & 1) and the order of the last rows (mode & 2).
extern "C" __global__ void __launch_bounds__(1024) gdn_step_q4(const float* src, float* state, float* cstate, const float* cw, const float* dt,
    const float* a, const float* nw, signed char* hi, signed char* lo, float2* meta, const unsigned* seg, unsigned* cnt,
    int Hk, int Hv, int conv_slot, int ssm_slot, float eps, int mode) {
    gdn_step_body(false, src, state, cstate, cw, dt, a, nw, hi, lo, meta, seg, cnt, gs_place{}, Hk, Hv, conv_slot, ssm_slot, eps, mode);
}
extern "C" __global__ void __launch_bounds__(1024) gdn_step_keep_q4(const float* src, float* state, float* cstate, const float* cw, const float* dt,
    const float* a, const float* nw, signed char* hi, signed char* lo, float2* meta, const unsigned* seg, float* kept,
    int Hk, int Hv, int conv_slot, int ssm_slot, float eps, int mode) {
    kept += (long long)blockIdx.x * GS_KEPT;
    float *kg = kept + GS_ROWS * 256, *kx = kg + GS_ROWS;
    const gs_place p = {kept, kg, kx, kept, kg, kx, 256, 1, (int)seg[4], seg[5] ? 0 : (int)seg[4], seg[6] || seg[5]};
    gdn_step_body(true, src, state, cstate, cw, dt, a, nw, hi, lo, meta, seg, nullptr, p, Hk, Hv, conv_slot, ssm_slot, eps, mode);
}
// The state and the taps after the first seg[4] rows that `gdn_step_keep` kept, for a reader that
// knows nothing of them. Only for taps that are no longer in `cstate`.
extern "C" __global__ void __launch_bounds__(1024) gdn_step_settle(float* state, float* cstate, const float* kept, const unsigned* seg, int Hk, int Hv) {
    constexpr int S = 128;
    const int P = (int)seg[4], h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n_ch = (2 * Hk + Hv) * S;
    kept += (long long)h * GS_KEPT;
    const float* kg = kept + GS_ROWS * 2 * S;
    const float* kx = kg + GS_ROWS;
    if (tid < 3 * S && (tid >= 2 * S || h < Hk)) {
        const int c = ((tid / S) * Hk + h) * S + tid % S;
        #pragma unroll
        for (int j = 0; j < 3; j++) cstate[j * n_ch + c] = kx[(P + j) * 3 * S + tid];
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
        const float* row = kept + t * 2 * S;
        float k[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) k[j] = row[j * 32 + lane];
        gs_decay(ls, kg[t]);
        gs_learn(ls, k, *(const float4*)(row + S + warp * 4));
    }
    #pragma unroll
    for (int c = 0; c < 4; c++)
        #pragma unroll
        for (int j = 0; j < 4; j++) sb[c * S + j * 32 + lane] = ls[c][j];
}

// A head vector's values 2 (lane + 32 i) + e, i < 4, in v[2 i + e]: RMSNorm with weights w, then rope
// by the cosines and sines `rot` over its first 64, value j of which turns with j + 32, sixteen lanes on.
__device__ __forceinline__ void q35_norm_rope(float (&v)[8], const float* w, unsigned lane, const float2* rot, float eps) {
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) ss += v[i] * v[i];
    ss = warp_all_sum(ss);
    const float inv = 1.0f / sqrtf(ss / 256.0f + eps);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 f = ((const float2*)w)[lane + 32 * i];
        v[2 * i] *= inv * f.x; v[2 * i + 1] *= inv * f.y;
    }
    #pragma unroll
    for (int e = 0; e < 2; e++) {
        const float cs = rot[2u * (lane & 15u) + e].x, sn = rot[2u * (lane & 15u) + e].y;
        const float other = __shfl_xor_sync(0xffffffffu, v[e], 16);
        v[e] = lane < 16u ? v[e] * cs - other * sn : other * sn + v[e] * cs;
    }
}

// pq_store_quad for two values a lane, sixteen lanes a 32-block
__device__ __forceinline__ void pq_store_two(float v0, float v1, long long b, signed char* hi, signed char* lo, float2* meta) {
    const int l = threadIdx.x & 15;
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int x = 1; x < 16; x += x) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
    const float inv = mx > 0.f ? 32512.f / mx : 0.f, s = mx / 32512.f;
    const int q0 = __float2int_rn(v0 * inv), q1 = __float2int_rn(v1 * inv), h0 = (q0 + 128) >> 8, h1 = (q1 + 128) >> 8;
    int sum = q0 + q1;
    #pragma unroll
    for (int x = 1; x < 16; x += x) sum += __shfl_xor_sync(0xffffffffu, sum, x);
    ((unsigned short*)(hi + b * 32))[l] = (unsigned short)((h0 & 255) | ((h1 & 255) << 8));
    ((unsigned short*)(lo + b * 32))[l] = (unsigned short)(((q0 - (h0 << 8)) & 255) | (((q1 - (h1 << 8)) & 255) << 8));
    if (l == 0) pq_put_factors(meta, b, s, s * (float)sum);
}

// RMSNorm of a row of d values with weights w, quantised as `pq_quant2` does; a block a row. A
// thread has eight values, so that all it waits for in memory is one round of loads: a launch of a
// few rows is nothing but waiting. The sum is in another order than that of `pq_rmsnorm_quant2`.
extern "C" __global__ void __launch_bounds__(1024) step_norm_quant(const float* x, const float* w, signed char* hi, signed char* lo, float2* meta,
    int d, float eps) {
    __shared__ float part[32];
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, ts = blockDim.x, nq = d >> 2;
    const float4* xr = (const float4*)(x + (long long)m * d);
    float4 a[2], c[2];
    float ss = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        const int q = tid + u * ts;
        a[u] = q < nq ? xr[q] : make_float4(0.f, 0.f, 0.f, 0.f);
        c[u] = q < nq ? ((const float4*)w)[q] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (tid < 32) part[tid] = 0.0f;
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 2; u++) ss += a[u].x * a[u].x + a[u].y * a[u].y + a[u].z * a[u].z + a[u].w * a[u].w;
    ss = warp_all_sum(ss);
    if (lane == 0) part[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf(warp_all_sum(part[lane]) / (float)d + eps);
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        const int q = tid + u * ts;
        const float v[4] = {a[u].x * inv * c[u].x, a[u].y * inv * c[u].y, a[u].z * inv * c[u].z, a[u].w * inv * c[u].w};
        pq_store_quad<2>(v, q < nq, (long long)m * (d >> 5) + (q >> 3), hi, lo, meta);
    }
}

// cos and sin of the 32 rope angles of each of M rows, the same for every layer: rot[m][j]
extern "C" __global__ void q35_rope_rows(const unsigned* mpos, float2* rot, unsigned M, unsigned s0, unsigned s1, unsigned s2, unsigned s3,
    unsigned mode, float theta) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32u * M) return;
    unsigned p, je;
    q35_sel(mpos + 4u * (i >> 5), s0, s1, s2, s3, mode, i & 31u, &p, &je);
    const float freq = 1.0f / powf(theta, 2.0f * (float)je / 64.0f);
    float sn, cs;
    sincosf((float)p * freq, &sn, &cs);
    rot[i] = make_float2(cs, sn);
}

// Causal attention, online softmax over 32 keys at a time. A block has one KV head, a split of
// `chunk` keys and up to four rows, each query head of a row a warp, which reads keys and values
// straight from the cache. The rows' own are put there first by every block that reads them: they
// all write the same bits. `chunk` 0 leaves the split to `q35_keys_per_split`, for a recorded step;
// `first` is the rows of the step before these. Splits past a block's last key do nothing.
// A launch runs most of this once, so its time is the fetching of code as much as anything: short
// code that loops beats unrolled code here.
// `LONE`: the last of the M rows alone (`bx` = M - 1, a block of `group` warps), its partial results
// and its count at the start of `po`, `pml` and `cnt`.
__device__ __forceinline__ void q35_attn_step_body(const bool LONE, unsigned bx, const float* src, const float* qw, const float* kw, const float2* rot,
    __half* kc, __half* vc, float* po, float* pml, const unsigned* ctl, unsigned* cnt, signed char* hi, signed char* lo, float2* meta,
    unsigned nh, unsigned nkv, unsigned M, unsigned chunk, unsigned first, float eps, float scale) {
    constexpr int HD = 256;
    __shared__ int last;
    const unsigned base = ctl[0] + first, total = ctl[1], group = nh / nkv, rpt = blockDim.x / (32u * group);
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, kvh = blockIdx.y, z = blockIdx.z;
    const unsigned q0 = bx * rpt, rlast = min(q0 + rpt, M), kend = min(total, base + rlast);
    if (chunk == 0u) chunk = q35_keys_per_split(total, gridDim.z);
    const unsigned active = (kend + chunk - 1u) / chunk;
    if (z >= active) return;
    const unsigned qdim = nh * HD, kvdim = nkv * HD, rs = 2u * qdim + 2u * kvdim, kv_off = kvh * HD, pitch = kvdim / 2u;
    const unsigned klo = z * chunk, khi = min(klo + chunk, kend);
    // word i of a lane: values 2 (lane + 32 i) and the next
    unsigned* ck = (unsigned*)kc + kv_off / 2u + lane;
    unsigned* cv = (unsigned*)vc + kv_off / 2u + lane;

    if (khi > base) {
        #pragma unroll 1
        for (unsigned m = warp; m < rlast; m += blockDim.x >> 5) {
            if (base + m < klo || base + m >= khi) continue;
            const float2* kp = (const float2*)(src + (unsigned long long)m * rs + 2u * qdim + kv_off) + lane;
            float k[8];
            #pragma unroll
            for (int i = 0; i < 4; i++) { const float2 a = kp[32 * i]; k[2 * i] = a.x; k[2 * i + 1] = a.y; }
            q35_norm_rope(k, kw, lane, rot + 32u * m, eps);
            const unsigned long long to = (unsigned long long)(base + m) * pitch;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = kp[pitch + 32 * i];
                const __half2 a = __floats2half2_rn(k[2 * i], k[2 * i + 1]), b = __floats2half2_rn(f.x, f.y);
                ck[to + 32 * i] = *(const unsigned*)&a; cv[to + 32 * i] = *(const unsigned*)&b;
            }
        }
        __threadfence_block();
        __syncthreads();
    }

    const unsigned r = q0 + warp / group, h = kvh * group + warp % group;
    const bool on = r < M;
    const float2* qp = (const float2*)(src + (unsigned long long)r * rs + h * 2u * HD) + lane;
    const unsigned long long p0 = (LONE ? 0ull : (unsigned long long)r * nh) + h, step = LONE ? nh : (unsigned long long)M * nh;
    if (on) {
        float q[8], acc[8];
        #pragma unroll
        for (int i = 0; i < 4; i++) { const float2 a = qp[32 * i]; q[2 * i] = a.x; q[2 * i + 1] = a.y; acc[2 * i] = acc[2 * i + 1] = 0.0f; }
        q35_norm_rope(q, qw, lane, rot + 32u * r, eps);
        const unsigned end = min(khi, base + r + 1u);            // keys this row sees
        float mrun = QA_NEG, lrun = 0.0f;
        #pragma unroll 1
        for (unsigned t0 = klo; t0 < end; t0 += QA_BK) {
            // eight keys at a time: their sums fold over the lanes of a group of eight, then the
            // four groups' over the groups, and lane l has the score of key l. Keys past the end
            // read the last one and count nothing.
            float eight[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll 1
            for (unsigned k0 = 0; k0 < QA_BK; k0 += 8) {
                unsigned w[8][4];
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const unsigned* at = ck + (unsigned long long)min(t0 + k0 + k, end - 1u) * pitch;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) w[k][i] = at[32 * i];
                }
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    v[k] = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 f = __half22float2(*(const __half2*)&w[k][i]);
                        v[k] = fmaf(q[2 * i], f.x, v[k]); v[k] = fmaf(q[2 * i + 1], f.y, v[k]);
                    }
                }
                #pragma unroll
                for (int x = 4; x > 0; x >>= 1) {
                    const bool up = (lane & x) != 0u;
                    #pragma unroll
                    for (int k = 0; k < x; k++) v[k] = (up ? v[k + x] : v[k]) + __shfl_xor_sync(0xffffffffu, up ? v[k] : v[k + x], x);
                }
                eight[0] = eight[1]; eight[1] = eight[2]; eight[2] = eight[3]; eight[3] = v[0];
            }
            #pragma unroll
            for (int x = 2; x > 0; x >>= 1) {
                const bool up = (lane & (8 * x)) != 0u;
                #pragma unroll
                for (int k = 0; k < x; k++) eight[k] = (up ? eight[k + x] : eight[k]) + __shfl_xor_sync(0xffffffffu, up ? eight[k] : eight[k + x], 8 * x);
            }
            const float sc = eight[0] * scale;
            const bool seen = t0 + lane < end;
            float mnew = seen ? sc : QA_NEG;
            #pragma unroll
            for (int x = 1; x < 32; x += x) mnew = fmaxf(mnew, __shfl_xor_sync(0xffffffffu, mnew, x));
            mnew = fmaxf(mnew, mrun);
            const float corr = expf(mrun - mnew), pr = seen ? expf(sc - mnew) : 0.0f;
            lrun = lrun * corr + warp_all_sum(pr);
            mrun = mnew;
            #pragma unroll
            for (int i = 0; i < 8; i++) acc[i] *= corr;
            #pragma unroll 1
            for (unsigned k0 = 0; k0 < QA_BK; k0 += 8) {
                unsigned w[8][4];
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const unsigned* at = cv + (unsigned long long)min(t0 + k0 + k, end - 1u) * pitch;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) w[k][i] = at[32 * i];
                }
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float p = __shfl_sync(0xffffffffu, pr, k0 + k);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 f = __half22float2(*(const __half2*)&w[k][i]);
                        acc[2 * i] = fmaf(p, f.x, acc[2 * i]); acc[2 * i + 1] = fmaf(p, f.y, acc[2 * i + 1]);
                    }
                }
            }
        }
        const unsigned long long pi = p0 + z * step;
        #pragma unroll
        for (int i = 0; i < 4; i++) ((float2*)(po + pi * HD))[lane + 32 * i] = make_float2(acc[2 * i], acc[2 * i + 1]);
        if (lane == 0u) ((float2*)pml)[pi] = make_float2(mrun, lrun);
    }

    // the last split of these rows and this KV head merges them all: out = sum_z po_z e^(m_z - m) /
    // sum_z l_z e^(m_z - m), then the gate and the quantiser
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        unsigned* mine = cnt + (LONE ? 0u : bx * nkv) + kvh;
        last = atomicAdd(mine, 1u) == active - 1u;
        if (last) *mine = 0u;
    }
    __syncthreads();
    if (!last || !on) return;
    float mx = QA_NEG, den = 0.0f, num[8];
    // a lane takes every 32nd split's maximum
    #pragma unroll 1
    for (unsigned y = lane; y < active; y += 32u) mx = fmaxf(mx, pml[2 * (p0 + y * step)]);
    #pragma unroll
    for (int x = 1; x < 32; x += x) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
    #pragma unroll
    for (int i = 0; i < 8; i++) num[i] = 0.0f;
    #pragma unroll 1
    for (unsigned y0 = 0; y0 < active; y0 += 4u) {
        float2 ml[4], f[4][4];
        #pragma unroll
        for (int y = 0; y < 4; y++) {
            const unsigned long long at = p0 + min(y0 + y, active - 1u) * step;
            ml[y] = ((const float2*)pml)[at];
            #pragma unroll
            for (int i = 0; i < 4; i++) f[y][i] = ((const float2*)(po + at * HD))[lane + 32 * i];
        }
        #pragma unroll
        for (int y = 0; y < 4; y++) {
            const float w = y0 + y < active ? expf(ml[y].x - mx) : 0.0f;
            den += ml[y].y * w;
            #pragma unroll
            for (int i = 0; i < 4; i++) { num[2 * i] += f[y][i].x * w; num[2 * i + 1] += f[y][i].y * w; }
        }
    }
    const float per = 1.0f / den;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 g = qp[HD / 2 + 32 * i];
        pq_store_two(num[2 * i] * per / (1.0f + expf(-g.x)), num[2 * i + 1] * per / (1.0f + expf(-g.y)),
                     ((long long)r * qdim + h * HD) / 32 + 2 * i + (lane >> 4), hi, lo, meta);
    }
}
extern "C" __global__ void __launch_bounds__(768) q35_attn_step_h(const float* src, const float* qw, const float* kw, const float2* rot,
    __half* kc, __half* vc, float* po, float* pml, const unsigned* ctl, unsigned* cnt, signed char* hi, signed char* lo, float2* meta,
    unsigned nh, unsigned nkv, unsigned M, unsigned chunk, unsigned first, float eps, float scale) {
    q35_attn_step_body(false, blockIdx.x, src, qw, kw, rot, kc, vc, po, pml, ctl, cnt, hi, lo, meta, nh, nkv, M, chunk, first, eps, scale);
}
"#;

pub const NAMES: &[&str] = &["gdn_step", "gdn_step_keep", "gdn_step_settle", "gdn_step_q4", "gdn_step_keep_q4", "q35_rope_rows", "step_norm_quant", "q35_attn_step_h"];
