//! The small kernels the Qwen4 runner (`crate::qwen4_run`) needs between the layers: the write of a block's
//! output into the four streams where no read follows at once, and the n-gram embedding of the model's
//! second layer.
//!
//! | entry           | does                                                                                   | launch |
//! |-----------------|----------------------------------------------------------------------------------------|--------|
//! | `q4r_combine`   | `R' = R + B * 2 sigmoid(j / 4)` in every stream (what a read does first)                | 1-D over M * 2048 float4 |
//! | `q4r_gemv_bf16` | `y[m][n] = x[m] . w[n]`, bf16 weights, f32 rows, up to 16 rows                         | `[n / 8]`, 256 |
//! | `q4r_ple_gate`  | the n-gram embedding's norms, the gate of each stream and the gated value               | `[M]`, 1024 |
//! | `q4r_ple_conv`  | the dilated causal convolution over the normed rows, its silu, and the add into the streams | `[M, 32]`, 256 |
//!
//! | `q4r_copy`      | `n` values from one place to another                                                    | 1-D over n / 4 |
//!
//! A row's bits do not depend on the other rows: every sum is in an order that nothing else sets.

pub const BODY: &str = r#"
#define QR_D 2048
#define QR_S 4
#define QR_C (QR_D * QR_S)
#define QR_HIST 9

__device__ __forceinline__ float qr_wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

extern "C" __global__ void q4r_combine(const float* res, const float* blk, const float* jp, float* out, unsigned m) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;       // float4 of a row's four streams
    if (i >= m * (QR_C / 4)) return;
    const unsigned r = i / (QR_C / 4), c = (i / (QR_D / 4)) & 3u, k = i % (QR_D / 4);
    const float w = 2.0f / (1.0f + expf(-jp[r * QR_S + c] * 0.25f));
    const float4 a = ((const float4*)res)[i], b = ((const float4*)blk)[r * (QR_D / 4) + k];
    ((float4*)out)[i] = make_float4(a.x + b.x * w, a.y + b.y * w, a.z + b.z * w, a.w + b.w * w);
}

__device__ __forceinline__ float qr_bf(unsigned u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }

// A warp a row of the weights (k a multiple of 256); the rows' sums are each in the lanes' order.
extern "C" __global__ void __launch_bounds__(256) q4r_gemv_bf16(const float* __restrict__ x, const uint4* __restrict__ w, float* y,
    unsigned k, unsigned n, unsigned m) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + warp;
    if (row >= (int)n) return;
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; r++) acc[r] = 0.0f;
    const uint4* wr = w + (long long)row * (k / 8);
    for (unsigned c = lane; c < k / 8; c += 32) {
        const uint4 q = __ldg(wr + c);
        const float wv[8] = {qr_bf(q.x, 0), qr_bf(q.x, 1), qr_bf(q.y, 0), qr_bf(q.y, 1), qr_bf(q.z, 0), qr_bf(q.z, 1), qr_bf(q.w, 0), qr_bf(q.w, 1)};
        #pragma unroll
        for (int r = 0; r < 16; r++) {
            if (r < (int)m) {
                const float4 a = ((const float4*)(x + (long long)r * k))[2 * c], b = ((const float4*)(x + (long long)r * k))[2 * c + 1];
                float s = acc[r];
                s = fmaf(wv[0], a.x, s); s = fmaf(wv[1], a.y, s); s = fmaf(wv[2], a.z, s); s = fmaf(wv[3], a.w, s);
                s = fmaf(wv[4], b.x, s); s = fmaf(wv[5], b.y, s); s = fmaf(wv[6], b.z, s); s = fmaf(wv[7], b.w, s);
                acc[r] = s;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; r++) {
        const float t = qr_wsum(acc[r]);
        if (lane == 0 && r < (int)m) y[(long long)r * n + row] = t;
    }
}

// A block a row; 256 threads a stream. `key` (the key projection of the embedding) and `res` (the streams, the
// query) are normed per stream with their gains, `s = key . query / sqrt(2048)` per stream, the gate of the
// stream is `sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`; `gated = value * gate`; `normed` is `gated` normed per
// stream with its own gains.
extern "C" __global__ void __launch_bounds__(1024) q4r_ple_gate(const float* res, const float* key, const float* value, const float* wk,
    const float* wq, const float* wc, float* gated, float* normed, float eps) {
    __shared__ float red[4][4][8];
    const int tid = threadIdx.x, g = tid >> 8, lt = tid & 255, warp = lt >> 5, lane = tid & 31;
    const long long row = blockIdx.x;
    const float* kp = key + row * QR_C + g * QR_D;
    const float* rp = res + row * QR_C + g * QR_D;
    float kv[8], rv[8], ks = 0.0f, rs = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) { kv[j] = kp[lt + 256 * j]; rv[j] = rp[lt + 256 * j]; ks += kv[j] * kv[j]; rs += rv[j] * rv[j]; }
    ks = qr_wsum(ks); rs = qr_wsum(rs);
    if (lane == 0) { red[0][g][warp] = ks; red[1][g][warp] = rs; }
    __syncthreads();
    float kt = 0.0f, rt = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) { kt += red[0][g][j]; rt += red[1][g][j]; }
    const float ik = 1.0f / sqrtf(kt / QR_D + eps), iq = 1.0f / sqrtf(rt / QR_D + eps);
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int i = lt + 256 * j;
        dot += (kv[j] * ik * wk[g * QR_D + i]) * (rv[j] * iq * wq[g * QR_D + i]);
    }
    dot = qr_wsum(dot);
    if (lane == 0) red[2][g][warp] = dot;
    __syncthreads();
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) s += red[2][g][j];
    s *= rsqrtf((float)QR_D);
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float gate = 1.0f / (1.0f + expf(-(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)))));
    float gv[8], gs = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) { gv[j] = value[row * QR_D + lt + 256 * j] * gate; gs += gv[j] * gv[j]; }
    gs = qr_wsum(gs);
    if (lane == 0) red[3][g][warp] = gs;
    __syncthreads();
    float gt = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) gt += red[3][g][j];
    const float ig = 1.0f / sqrtf(gt / QR_D + eps);
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int i = lt + 256 * j;
        gated[row * QR_C + g * QR_D + i] = gv[j];
        normed[row * QR_C + g * QR_D + i] = gv[j] * ig * wc[g * QR_D + i];
    }
}

// Channel c = blockIdx.y * 256 + tid of row t: `conv = sum over k < 4 of w[c][k] * x[t - (3 - k) * 3][c]` where the rows
// before this step's are the 9 kept in `hist` (the 9 last rows of the sequence so far, oldest first; zeros at its
// start); `out = res + gated + silu(conv)`. Block row 0 writes the 9 last rows of the sequence now to `hist_out`.
extern "C" __global__ void __launch_bounds__(256) q4r_ple_conv(const float* res, const float* gated, const float* normed, const float* hist,
    const unsigned short* cw, float* out, float* hist_out, unsigned m) {
    const int c = blockIdx.y * 256 + threadIdx.x;
    const int t = blockIdx.x;
    auto at = [&](int tt) -> float { return tt >= 0 ? normed[(long long)tt * QR_C + c] : hist[(QR_HIST + tt) * QR_C + c]; };
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++) acc += __half2float(__ushort_as_half(cw[c * 4 + k])) * at(t - (3 - k) * 3);
    const float sl = acc / (1.0f + expf(-acc));
    const long long o = (long long)t * QR_C + c;
    out[o] = res[o] + (gated[o] + sl);
    if (t == 0) {
        #pragma unroll
        for (int j = 0; j < QR_HIST; j++) {
            const int q = (int)m + j - QR_HIST;       // the row of this step, or before it
            hist_out[j * QR_C + c] = at(q);
        }
    }
}

extern "C" __global__ void q4r_copy(const float* src, float* dst, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 4) ((float4*)dst)[i] = ((const float4*)src)[i];
}
"#;

pub const NAMES: &[&str] = &["q4r_combine", "q4r_gemv_bf16", "q4r_ple_gate", "q4r_ple_conv", "q4r_copy"];
