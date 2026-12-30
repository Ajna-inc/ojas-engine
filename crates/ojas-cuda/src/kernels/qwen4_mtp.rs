//! The small kernels of drafting with the Qwen4 draft block (`crate::qwen4_run::mtp`).
//!
//! | entry      | does                                                                                     | launch |
//! |------------|------------------------------------------------------------------------------------------|--------|
//! | `q4m_embed` | rows of the embedding table (`Q5_K`, as the file holds it) by token ids on the card, rounded to f16 as the file reader does | `[M, 8]`, 256 |
//! | `q4m_ctl`  | a step's eight control words to up to sixteen layers                                     | `[1]`, 32 |
//! | `q4m_pick` | ... every row's largest column (the lowest of equals); of one row its share of the softmax too | `[M]`, 32 |
//! | `q4m_next` | a draft: its column as a token, as the next pass' token, whose place follows, with its share beside it | `[1]`, 32 |
//! | `q4m_top`  | the logits of a row in 64 pieces: the largest of each, its column, the sum of the exponentials | `[64, M]`, 256 |
//! | `q4m_in`   | the input of the block's first projection: the normed embedding, then the normed stream, a row for each stream | `[M, 4]`, 256 |
//! | `q4m_norm` | a read of the streams, its matrices in any planar format: `R' = R + B * 2 sigmoid(j / 4)`, and its norm with the gains | `[M, 4]`, 256 |
//! | `q4m_low`  | ... `silu(z / 4)` of the 256 low-rank sums; the four after them are the injection          | `[M]`, 256 |
//! | `q4m_mix`  | ... the streams' mean, each value by the sigmoid of its gate                               | `[M]`, 256 |
//! | `q4m_hist` | the normed rows the n-gram convolution looks back on, after only the first `r` rows of a step counted | `[288]`, 256 |

pub const BODY: &str = r#"
#define QM_D 2048
#define QM_S 4
#define QM_C (QM_D * QM_S)
#define QM_HIST 9

// 1 / rms of x[QM_D]: each thread's sum of 8, then the warps' and the block's, always in this order
__device__ __forceinline__ float qm_inv(const float* x, float* ws, float eps) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) { const float v = x[i * 256 + threadIdx.x]; s += v * v; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) t += ws[i];
    return 1.0f / sqrtf(t / (float)QM_D + eps);
}

extern "C" __global__ void __launch_bounds__(256) q4m_in(const float* emb, const float* h, const float* enorm, const float* hnorm, float* out, unsigned eps_bits) {
    __shared__ float wa[8], wb[8];
    const int m = blockIdx.x, c = blockIdx.y;
    const float eps = __uint_as_float(eps_bits);
    const float* e = emb + (long long)m * QM_D;
    const float* s = h + (long long)m * QM_C + c * QM_D;
    const float* g = hnorm + c * QM_D;
    float* o = out + ((long long)m * QM_S + c) * (2 * QM_D);
    const float ie = qm_inv(e, wa, eps), is = qm_inv(s, wb, eps);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int k = i * 256 + threadIdx.x;
        o[k] = e[k] * ie * enorm[k];
        o[QM_D + k] = s[k] * is * g[k];
    }
}

extern "C" __global__ void __launch_bounds__(256) q4m_norm(const float* res, const float* blk, const float* jp, const float* gain, float* out, float* xn,
    unsigned prev, unsigned eps_bits) {
    __shared__ float ws[8];
    const int m = blockIdx.x, c = blockIdx.y;
    const long long at = (long long)m * QM_C + c * QM_D;
    const float w = prev ? 2.0f / (1.0f + expf(-jp[m * QM_S + c] * 0.25f)) : 0.0f;
    float* o = out + at;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int k = i * 256 + threadIdx.x;
        o[k] = prev ? fmaf(blk[(long long)m * QM_D + k], w, res[at + k]) : res[at + k];
    }
    __syncthreads();
    const float inv = qm_inv(o, ws, __uint_as_float(eps_bits));
    #pragma unroll
    for (int i = 0; i < 8; i++) { const int k = i * 256 + threadIdx.x; xn[at + k] = o[k] * inv * gain[c * QM_D + k]; }
}

extern "C" __global__ void __launch_bounds__(256) q4m_low(const float* z, float* low, float* inject, unsigned n) {
    const int m = blockIdx.x, i = threadIdx.x;
    const float v = z[(long long)m * n + i] * 0.25f;
    low[m * 256 + i] = v / (1.0f + expf(-v));
    if (n > 256 && i < QM_S) inject[m * QM_S + i] = z[(long long)m * n + 256 + i];
}

extern "C" __global__ void __launch_bounds__(256) q4m_mix(const float* xn, const float* gate, float* mixed) {
    const long long at = (long long)blockIdx.x * QM_C;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int k = i * 256 + threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (int c = 0; c < QM_S; c++) s += xn[at + c * QM_D + k] / (1.0f + expf(-gate[at + c * QM_D + k]));
        mixed[(long long)blockIdx.x * QM_D + k] = s * 0.25f;
    }
}

extern "C" __global__ void __launch_bounds__(256) q4m_embed(const unsigned char* table, const unsigned* ids, float* out) {
    const int e = threadIdx.x, run = e >> 5, i = e & 31;
    const unsigned char* b = table + ((long long)ids[blockIdx.x] * 8 + blockIdx.y) * 176;
    const __half* f = (const __half*)b;
    const unsigned char* s = b + 4;
    const int sc = run < 4 ? s[run] & 63 : (s[4 + run] & 15) | (s[run - 4] >> 6) << 4;
    const int mn = run < 4 ? s[4 + run] & 63 : (s[4 + run] >> 4) | (s[run] >> 6) << 4;
    const int q = ((b[48 + 32 * (run >> 1) + i] >> (4 * (run & 1))) & 15) | ((b[16 + i] >> run) & 1) << 4;
    // every product is exact in f32: one rounding here, one to f16
    const float v = __half2float(f[0]) * (float)sc * (float)q - __half2float(f[1]) * (float)mn;
    out[((long long)blockIdx.x * 8 + blockIdx.y) * 256 + e] = __half2float(__float2half_rn(v));
}

extern "C" __global__ void q4m_ctl(const unsigned* src, unsigned* d0, unsigned* d1, unsigned* d2, unsigned* d3, unsigned* d4, unsigned* d5, unsigned* d6, unsigned* d7,
    unsigned* d8, unsigned* d9, unsigned* d10, unsigned* d11, unsigned* d12, unsigned* d13, unsigned* d14, unsigned* d15) {
    unsigned* d[16] = {d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15};
    const int i = threadIdx.x;
    if (i < 16) for (int j = 0; j < 8; j++) d[i][j] = src[j];
}

extern "C" __global__ void q4m_next(const unsigned* col, unsigned* last, unsigned* ctl, unsigned near, unsigned jump) {
    if (threadIdx.x) return;
    const unsigned t = col[0] < near ? col[0] : col[0] + jump;
    last[0] = t;
    last[1] = col[1];
    ctl[0] += ctl[1];
    ctl[1] = 1;
}

// A row's logits in QM_PARTS pieces: each piece's largest value and its place (the lowest of equals), and the sum of exp(value - largest).
#define QM_PARTS 64
extern "C" __global__ void __launch_bounds__(256) q4m_top(const float* logits, float* part, unsigned n) {
    __shared__ float sv[256]; __shared__ unsigned si[256];
    const unsigned per = ((n + QM_PARTS - 1) / QM_PARTS + 255) & ~255u, at = blockIdx.x * per, end = min(at + per, n);
    const float* l = logits + (long long)blockIdx.y * n;
    float* o = part + ((long long)blockIdx.y * QM_PARTS + blockIdx.x) * 4;
    const int tid = threadIdx.x;
    float bv = -3.4e38f; unsigned bi = 0xffffffffu;
    for (unsigned i = at + tid; i < end; i += 256) { const float x = l[i]; if (x > bv) { bv = x; bi = i; } }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (tid < k && (sv[tid + k] > sv[tid] || (sv[tid + k] == sv[tid] && si[tid + k] < si[tid]))) { sv[tid] = sv[tid + k]; si[tid] = si[tid + k]; }
        __syncthreads();
    }
    const float top = sv[0]; const unsigned where = si[0];
    __syncthreads();
    float s = 0.0f;
    for (unsigned i = at + tid; i < end; i += 256) s += expf(l[i] - top);
    sv[tid] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (tid < k) sv[tid] += sv[tid + k];
        __syncthreads();
    }
    if (tid == 0) { o[0] = top; o[1] = __uint_as_float(where); o[2] = sv[0]; }
}

// The pieces together: every row's largest column; `share` (one row's) gets its part of the softmax
extern "C" __global__ void q4m_pick(const float* part, unsigned* out, float* share, unsigned one) {
    if (threadIdx.x) return;
    const float* p = part + (long long)blockIdx.x * QM_PARTS * 4;
    int b = 0;
    for (int k = 1; k < QM_PARTS; k++) if (p[4 * k] > p[4 * b]) b = k;
    out[blockIdx.x] = __float_as_uint(p[4 * b + 1]);
    if (!one) return;
    float s = 0.0f;
    for (int k = 0; k < QM_PARTS; k++) if (p[4 * k + 2] > 0.0f) s += p[4 * k + 2] * expf(p[4 * k] - p[4 * b]);
    share[0] = 1.0f / s;
}

// `hist` is what the step began with; `out` may not be it
extern "C" __global__ void __launch_bounds__(256) q4m_hist(const float* hist, const float* normed, float* out, unsigned r) {
    const int i = blockIdx.x * 256 + threadIdx.x, j = i / QM_C, c = i % QM_C;
    if (j >= QM_HIST) return;
    const int q = (int)r + j - QM_HIST;
    out[i] = q >= 0 ? normed[(long long)q * QM_C + c] : hist[(QM_HIST + q) * QM_C + c];
}
"#;

pub const NAMES: &[&str] = &["q4m_embed", "q4m_ctl", "q4m_next", "q4m_top", "q4m_pick", "q4m_in", "q4m_norm", "q4m_low", "q4m_mix", "q4m_hist"];
